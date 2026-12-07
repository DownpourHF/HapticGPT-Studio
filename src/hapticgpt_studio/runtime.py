"""Local asynchronous generation and independent score and analysis caches."""
from copy import deepcopy
from concurrent.futures import Future
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from queue import Empty, Queue
from shutil import copyfile
from threading import Lock, RLock, Thread
from time import perf_counter
from uuid import uuid4

import numpy as np
import scipy

from hapticgpt.audio_generation import GENERATORS
from hapticgpt.signals import MAX_WAV_BYTES, decode, to_canonical
from hapticgpt.text_cli import sampling_config, text_request
from hapticgpt_v3.analysis import analyze

from .cache import Cache, file_sha, identity
from .config import VERSION, settings
from .transport import ProcessWorker, WorkerError
from .worker import publish
from .resources import CUDA_START_FREE_MIB, GIB, cuda_free_mib, memory

TERMINAL = frozenset({"completed", "partial", "cancelled", "failed"})


class GenerationRuntime:
    """One runtime owns its running jobs. Checkpoint and interpreter paths are trusted configuration."""

    def __init__(self, config, run_root, cache_path):
        self.run_root = Path(run_root).resolve()
        self.run_root.mkdir(parents=True, exist_ok=False)
        self.config, self.definitions, self.sampling, reward, self.reward_id = settings(config, Path(cache_path).resolve())
        self.cache = Cache(cache_path, self.config["cache_bytes"])
        self.reward_worker = ProcessWorker(self.run_root / "workers/reward", reward)
        self.models = {}
        self.current = None
        self.lock = RLock()
        self.reward_lock = RLock()
        self.scheduler = Lock()
        self.recent_job = None
        self.active_job = None
        self.submitted_times = {}
        self.policy = {"mode": "economy", "idle_seconds": self.config["idle_seconds"],
                       "keep_cuda": True, "keep_audio": True, "keep_reward": True}
        self.last_eviction = None
        self.queue = Queue(maxsize=32)
        self.jobs = {}
        self.closed = False
        self.processor = Thread(target=self._serve, name="hapticgpt-studio", daemon=True)
        self.processor.start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            for record in self.jobs.values():
                if record["status"] not in TERMINAL:
                    record["cancellation_requested"] = True
        self.queue.put(None)
        self.processor.join()
        with self.reward_lock:
            self.reward_worker.stop()
            self.cache.close()

    def get_worker_status(self):
        with self.lock:
            all_workers = {**self.models, "reward": self.reward_worker}
            return {key: worker.status for key, worker in all_workers.items()}

    def set_policy(self, *, mode, idle_seconds=None, keep_cuda=True, keep_audio=True, keep_reward=True):
        defaults = {"economy": self.config["idle_seconds"], "balanced": 600, "performance": 1200}
        if mode not in defaults or idle_seconds is not None and not 1 <= idle_seconds <= 3600:
            raise ValueError("Invalid residency policy or idle timeout")
        with self.lock:
            self.policy = {"mode": mode, "idle_seconds": defaults[mode] if idle_seconds is None else idle_seconds,
                           "keep_cuda": keep_cuda, "keep_audio": keep_audio, "keep_reward": keep_reward}

    def _release(self, reason=None):
        released = []
        policy = self.policy
        for key, worker in list(self.models.items()):
            idle = worker.status["idle_s"]
            if idle is None:
                continue
            retain = policy["keep_cuda"] if key.startswith("text_cuda") else (
                policy["keep_audio"] if key.startswith("audio_") else True)
            if (reason or not retain or idle >= policy["idle_seconds"]
                    or policy["mode"] == "economy" and worker is not self.current):
                worker.stop()
                released.append(key)
        if self.reward_lock.acquire(blocking=False):
            try:
                idle = self.reward_worker.status["idle_s"]
                if idle is not None and (reason or not policy["keep_reward"] or idle >= policy["idle_seconds"]):
                    self.reward_worker.stop()
                    released.append("reward")
            finally:
                self.reward_lock.release()
        if released:
            self.last_eviction = {"workers": released, "reason": reason or "idle_policy"}
        return released

    def release_idle(self):
        if not self.scheduler.acquire(blocking=False):
            return {"busy": True, "released": []}
        try:
            return {"busy": False, "released": self._release("manual")}
        finally:
            self.scheduler.release()

    def preload(self, task="text", *, backend="cpu", precision=None, timeout_s=150, on_start=None):
        """Load a generator in scheduler order and return its measured Ready receipt."""
        precision = ("fp32" if backend == "cpu" else "fp16") if precision is None else precision
        if (task, backend) not in {("text", "cpu"), ("text", "cuda"), ("audio", "cpu"), ("reward", "cpu")}:
            raise ValueError("unsupported task/backend for preload")
        if precision not in {"fp32", "fp16", "bf16"} or backend == "cpu" and precision != "fp32":
            raise ValueError("unsupported precision for preload")
        if type(timeout_s) not in (int, float) or not .1 <= timeout_s <= 600:
            raise ValueError("preload timeout must be in [0.1, 600] seconds")
        future = Future()
        deadline = perf_counter() + timeout_s
        with self.lock:
            if self.closed or self.queue.full():
                raise RuntimeError("runtime is closed or generation queue is full")
            self.queue.put_nowait((future, task, backend, precision, deadline, on_start))
        return future.result(timeout_s + 6)

    def submit_text(self, text, *, duration_s=2, seeds=None, sampling=None, **options):
        mode = options.get("mode", "fast")
        seeds = [11, 47, 23] if seeds is None and mode == "fast" else (
            [11, 47, 23, 59, 71, 97] if seeds is None else seeds)
        self._seeds(seeds)
        sampling = sampling_config(dict(self.sampling if sampling is None else sampling))
        condition = text_request(text, duration_s, seeds, sampling)
        return self._submit("text", sha256(text.encode()).hexdigest(),
                            {"text": text, "duration_s": condition["duration_s"], "sampling": sampling},
                            [("hapticgen_text_audiogen", seed) for seed in seeds], **options)

    def submit_audio(self, path, *, seeds=None, generators=None, **options):
        path = Path(path).resolve(strict=True)
        if not path.is_file() or path.suffix.casefold() != ".wav" or path.stat().st_size > MAX_WAV_BYTES:
            raise ValueError("audio input must be a WAV file of at most 64 MiB")
        seeds = [11] if seeds is None else seeds
        self._seeds(seeds)
        generators = list(GENERATORS) if generators is None else generators
        if not isinstance(generators, (list, tuple)) or not generators or len(set(generators)) != len(generators):
            raise ValueError("provide a nonempty distinct list of generators")
        if any(name not in GENERATORS for name in generators):
            raise ValueError("unknown Sound2Hap generator")
        return self._submit("audio", file_sha(path), {"input_path": str(path)},
                            [(name, seed) for seed in seeds for name in generators], **options)

    @staticmethod
    def _seeds(seeds):
        if (not isinstance(seeds, (list, tuple)) or not 1 <= len(seeds) <= 16
                or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
                or len(set(seeds)) != len(seeds)):
            raise ValueError("provide 1–16 distinct integer seeds in [0, 4294967295]")

    def _submit(self, task, input_sha, condition, attempts, *, mode="fast", target=None,
                max_attempts=None, backend="cpu", precision=None, fallback=False, regenerate=False,
                score=True, timeout_s=None):
        if mode not in {"fast", "standard"} or backend not in {"cpu", "cuda"}:
            raise ValueError("invalid mode or backend")
        if task == "audio" and backend != "cpu":
            raise ValueError("Sound2Hap is configured for CPU")
        precision = ("fp32" if backend == "cpu" else "fp16") if precision is None else precision
        if precision not in {"fp32", "fp16", "bf16"} or backend == "cpu" and precision != "fp32":
            raise ValueError("unsupported backend/precision pair")
        if any(type(value) is not bool for value in (fallback, regenerate, score)):
            raise ValueError("fallback, regenerate and score must be booleans")
        count = min(16, len(attempts)) if max_attempts is None else max_attempts
        target = (1 if mode == "fast" else 3) if target is None else target
        if (type(count) is not int or type(target) is not int
                or not 1 <= target <= count <= min(16, len(attempts))):
            raise ValueError("require 1 <= target <= maximum attempts <= available attempts (at most 16)")
        timeout_s = self.config["default_timeout_s"] if timeout_s is None else timeout_s
        if type(timeout_s) not in (int, float) or not 0.1 <= timeout_s <= 600:
            raise ValueError("timeout must be in [0.1, 600] seconds")
        submitted = perf_counter()
        job_id = uuid4().hex
        request_id = f"{task}/{identity([VERSION, input_sha, condition.get('duration_s'), condition.get('sampling'), attempts[:count], target, backend, precision])}"
        record = {"job_id": job_id, "request_id": request_id, "task": task, "backend": backend,
                  "precision": precision, "submitted_at_utc": datetime.now(timezone.utc).isoformat(),
                  "status": "queued", "stage": "queued", "events": [{"stage": "queued", "elapsed_s": 0.0}],
                  "cancellation_requested": False, "target_candidates": target, "completed_attempts": 0,
                  "candidate_count": 0, "max_attempts": count, "failure": None,
                  "candidates": [], "fallbacks": [], "input_sha256": input_sha,
                  "condition": {k: v for k, v in condition.items() if k != "input_path"}, "runtime_version": VERSION}
        with self.lock:
            if self.closed:
                raise RuntimeError("runtime is closed")
            if self.queue.full():
                raise RuntimeError("generation queue is full")
            self.jobs[job_id] = record
            self.submitted_times[job_id] = submitted
            self.queue.put_nowait((job_id, submitted, timeout_s, condition, attempts[:count], fallback, regenerate, score))
        return job_id

    def get_job_status(self, job_id):
        with self.lock:
            record = deepcopy(self.jobs[job_id])
            record["can_cancel"] = record["status"] not in TERMINAL
            if record["can_cancel"]:
                record["elapsed_s"] = perf_counter()-self.submitted_times[job_id]
            return record

    get_result = get_job_status

    def cancel_job(self, job_id):
        with self.lock:
            record = self.jobs[job_id]
            if record["status"] not in TERMINAL:
                record["cancellation_requested"] = True
            return self.get_job_status(job_id)

    def _phase(self, job_id, stage, started):
        with self.lock:
            row = self.jobs[job_id]
            row["status"] = row["stage"] = stage
            row["elapsed_s"] = perf_counter() - started
            row["events"].append({"stage": stage, "elapsed_s": row["elapsed_s"]})

    def _cancelled(self, job_id):
        with self.lock:
            return self.jobs[job_id]["cancellation_requested"]

    def _serve(self):
        try:
            while True:
                with self.scheduler:
                    self._release()
                try:
                    job = self.queue.get(timeout=min(1, self.policy["idle_seconds"]))
                except Empty:
                    continue
                if job is None:
                    return
                with self.scheduler:
                    if isinstance(job[0], Future):
                        self._run_preload(*job)
                    else:
                        self._run(*job)
        finally:
            for worker in self.models.values():
                worker.stop()

    def _run_preload(self, future, task, backend, precision, deadline, on_start):
        try:
            if self.closed or perf_counter() >= deadline:
                raise WorkerError("preload", "runtime closed or preload budget expired")
            if on_start:
                on_start()
            if task == "reward":
                with self.reward_lock:
                    receipt = self.reward_worker.start(deadline)
            else:
                worker, _ = self._worker(task, backend, precision)
                self._activate(worker, task, backend)
                receipt = worker.start(deadline)
            future.set_result(deepcopy(receipt))
        except Exception as exc:
            future.set_exception(exc)

    def _worker(self, task, backend, precision):
        label = f"{task}_{backend}"
        model_key = f"{label}_{precision}"
        if label not in self.definitions:
            raise WorkerError("configure", f"{label} worker is not configured")
        spec, signature = self.definitions[label]
        with self.lock:
            if model_key not in self.models:
                variant = replace(spec, settings={**spec.settings, "precision": precision})
                self.models[model_key] = ProcessWorker(self.run_root / "workers" / model_key, variant)
            return self.models[model_key], signature

    def _activate(self, worker, task, backend):
        policy = self.policy
        evicted = []
        for key, resident in self.models.items():
            if resident is worker or resident.status["idle_s"] is None:
                continue
            if policy["mode"] == "economy" or key.startswith(task + "_"):
                resident.stop()
                evicted.append(key)
        if evicted:
            self.last_eviction = {"workers": evicted, "reason": "switch"}
        if worker.status["state"] == "stopped":
            # Retention is conditional on physical memory headroom. The actual worker retains
            # its own CUDA readiness check; this preflight can skip a doomed process spawn.
            if policy["mode"] != "economy" and memory()["available_bytes"] < (4 if task == "audio" else 10)*GIB:
                self._release("memory_pressure")
            if backend == "cuda":
                free = cuda_free_mib()
                if free is not None and free < CUDA_START_FREE_MIB:
                    raise WorkerError("resources", f"CUDA startup requires {CUDA_START_FREE_MIB} MiB free; {free} MiB available")
        self.current = worker

    def _cache_key(self, sig, generator, seed, row):
        locks = sig["locks"]
        return identity({"runtime": VERSION, "canonical": "raw_to_canonical_v1",
                         "worker": {k: v for k, v in sig.items() if k != "locks"},
                         "versions_and_weights": locks, "generator": generator, "seed": seed,
                         "backend": row["backend"], "precision": row["precision"],
                         "input_sha256": row["input_sha256"], **row["condition"]})

    def _attempt(self, row, condition, generator, seed, directory, deadline, started, regenerate):
        job_id = row["job_id"]
        lookup = perf_counter()
        worker, signature = self._worker(row["task"], row["backend"], row["precision"])
        key = self._cache_key(signature, generator, seed, row)
        cached, status = (None, "bypassed") if regenerate else self.cache.get("generation", key)
        if cached is not None:
            item, raw, canonical = cached
            if (sha256(raw).hexdigest() != item["raw_sha256"]
                    or sha256(canonical).hexdigest() != item["canonical_wav_sha256"]):
                self.cache.invalidate("generation", key)
                cached, status = None, "invalidated_corrupt"
        lookup_s = perf_counter() - lookup
        directory.mkdir()
        if cached is not None:
            self._phase(job_id, "validating", started)
            export = perf_counter()
            timing_fields = ("timings", "timing_s", "worker_request_s", "input_decode_s")
            item["original_run_timings"] = {key: item.pop(key) for key in timing_fields if key in item}
            for field, blob in (("raw_path", raw), ("canonical_path", canonical)):
                path = directory / (field.removesuffix("_path") + ".wav")
                path.write_bytes(blob)
                item[field] = str(path)
            item["cached_export_s"] = perf_counter() - export
            resources = None
        else:
            self._activate(worker, row["task"], row["backend"])
            if worker.status["state"] == "stopped":
                self._phase(job_id, "loading", started)
            ready = worker.start(deadline)
            with self.lock:
                row["model_instance"] = {"pid": ready["pid"], "model_loads": ready["model_loads"],
                                         "starts": worker.starts, "preload_s": ready["preload_s"],
                                         "worker_startup_s": ready["worker_startup_s"], "timings": ready.get("timings")}
            if self._cancelled(job_id):
                return None
            self._phase(job_id, "generating", started)
            result = worker.request(deadline, lambda stage: self._phase(job_id, stage, started),
                                    **condition, directory=str(directory), request_id=row["request_id"],
                                    generator_id=generator, seed=seed)
            if result["status"] != "ok":
                raise WorkerError(result["stage"], result["error"])
            item = result["candidate"]
            resources = result["resource_usage"]
            item["worker_request_s"] = result["worker_request_s"]
            if item["status"] == "valid":
                raw = Path(item["raw_path"]).read_bytes()
                canonical = Path(item["canonical_path"]).read_bytes()
                if (sha256(raw).hexdigest() != item["raw_sha256"]
                        or sha256(canonical).hexdigest() != item["canonical_wav_sha256"]):
                    raise WorkerError("validating", "worker WAV file identity changed")
                self.cache.put("generation", key, {k: v for k, v in item.items() if not k.endswith("_path")}, raw, canonical)
        return {**item, "cache_key": key, "cache_status": status, "cache_lookup_s": lookup_s,
                "generation_source": "cached" if cached is not None else "actual_generated" if item["status"] == "valid"
                else "actual_attempt_failed", "resource_usage": resources, "seed": seed, "generator_id": generator,
                "origin": "generated_unrated", "backend": row["backend"], "precision": row["precision"],
                "input_sha256": row["input_sha256"]}

    def _run(self, job_id, started, budget, condition, attempts, fallback, regenerate, score):
        directory = self.run_root / job_id
        row = self.jobs[job_id]
        with self.lock:
            row["queue_s"] = perf_counter()-started
            self.active_job = job_id
        terminal = "failed"
        deadline = started + budget
        seen = {}
        problem = None
        values = []
        try:
            directory.mkdir()
            if not self._cancelled(job_id) and "input_path" in condition:
                source = condition["input_path"]
                target = directory / "input.wav"
                copyfile(source, target)
                if file_sha(target) != row["input_sha256"]:
                    raise WorkerError("input", "source WAV changed since submission")
                condition = {**condition, "input_path": str(target)}
            for ordinal, (generator, seed) in enumerate(attempts):
                if self._cancelled(job_id):
                    break
                if perf_counter() >= deadline:
                    raise WorkerError("timeout", "job budget elapsed")
                attempt = directory / f"attempt-{ordinal:02d}"
                backend = row["backend"]
                try:
                    item = self._attempt(row, condition, generator, seed, attempt, deadline, started, regenerate)
                except (WorkerError, OSError) as exc:
                    interrupted = list(attempt.rglob("*.wav")) if attempt.is_dir() else []
                    for wave in interrupted:
                        if wave.resolve().is_relative_to(attempt.resolve()):
                            wave.unlink(missing_ok=True)
                    stage = getattr(exc, "stage", "worker_io")
                    if backend != "cuda" or not fallback or values or self._cancelled(job_id) or stage == "timeout":
                        raise
                    with self.lock:
                        row["fallbacks"].append({"backend": backend, "precision": row["precision"], "stage": stage,
                                                 "reason": str(exc), "next_backend": "cpu"})
                        row.update(backend="cpu", precision="fp32")
                    item = self._attempt(row, condition, generator, seed, directory / f"fallback-{ordinal:02d}",
                                         deadline, started, regenerate)
                if item is None:
                    break
                candidate_id = f"{row['request_id']}/{job_id}/{ordinal}"
                item.update(id=candidate_id, candidate_id=candidate_id, request_id=row["request_id"], ordinal=ordinal,
                            human_perception_verified=False)
                if item["status"] == "valid":
                    dedup_start = perf_counter()
                    digest = item["canonical_sha256"]
                    item["duplicate_of"] = seen.get(digest)
                    seen.setdefault(digest, candidate_id)
                    item["deduplicate_s"] = perf_counter() - dedup_start
                    if item["duplicate_of"] is None:
                        values.append(item)
                with self.lock:
                    row["candidates"].append(item)
                    row["completed_attempts"] += 1
                    row["candidate_count"] = len(values)
                if len(values) >= row["target_candidates"]:
                    break
            if values and score and not self._cancelled(job_id):
                self._phase(job_id, "scoring", started)
                evaluation = self.evaluate_preference(row["task"], condition, values, row["input_sha256"], deadline)
                with self.lock:
                    row["preference"] = evaluation
            if values and not self._cancelled(job_id):
                self._phase(job_id, "analyzing", started)
                analyses = []
                for item in values:
                    if self._cancelled(job_id):
                        break
                    if perf_counter() >= deadline:
                        raise WorkerError("timeout", "job budget elapsed during analysis")
                    analyses.append(self.analyze_candidate(item))
                with self.lock:
                    row["analyses"] = analyses
            if len(values) < row["target_candidates"]:
                problem = {"stage": "generating", "reason": "unique candidate target not met"}
            elif any(x["status"] == "failed" for x in row["candidates"]):
                problem = {"stage": "generating", "reason": "one or more candidate attempts failed"}
            terminal = "completed" if problem is None else "partial" if values else "failed"
        except Exception as exc:
            problem = {"stage": getattr(exc, "stage", row["stage"]), "reason": f"{type(exc).__name__}: {exc}"}
            terminal = "partial" if values else "failed"
        finally:
            with self.lock:
                if row["cancellation_requested"]:
                    terminal = "partial" if values else "cancelled"
                    problem = {"stage": "cancellation", "reason": "cancelled at a safe stage boundary",
                               "previous_failure": problem}
                row["failure"] = problem
                row["output_manifest"] = str(directory / "job.json")
                self._phase(job_id, terminal, started)
                try:
                    publish(directory / "job.json", row)
                except OSError as exc:
                    row["failure"] = {"stage": "export", "reason": str(exc)}
                    row["output_manifest"] = None
                    self._phase(job_id, "partial" if values else "failed", started)
                last = next(iter(row["candidates"]), {})
                self.recent_job = {key: row.get(key) for key in
                                   ("task", "status", "backend", "precision", "queue_s", "elapsed_s", "model_instance")}
                self.recent_job.update(generation_source=last.get("generation_source"),
                    generation=last.get("timings") or last.get("timing_s"),
                    resource_usage=last.get("resource_usage"),
                    scoring_s=row.get("preference", {}).get("elapsed_s"),
                    reward_instance=row.get("preference", {}).get("worker_instance"),
                    analysis_s=sum(item["elapsed_s"] for item in row["analyses"]) if "analyses" in row else None)
                self.active_job = None
                self.submitted_times.pop(job_id, None)

    def active_status(self):
        with self.lock:
            job_id = self.active_job
            if job_id is None:
                return None
            row = self.jobs[job_id]
            return {**{name: row[name] for name in ("task", "stage", "backend", "precision", "candidate_count")},
                    "elapsed_s": perf_counter()-self.submitted_times[job_id]}

    def analyze_candidate(self, item):
        start = perf_counter()
        key = identity([item["canonical_sha256"], "v3-analysis", np.__version__, scipy.__version__,
                        file_sha(Path(analyze.__code__.co_filename))])
        path = Path(item["canonical_path"])
        if file_sha(path) != item["canonical_wav_sha256"]:
            raise ValueError("analysis WAV identity differs")
        cached, status = self.cache.get("analysis", key)
        if cached is None:
            wave, _ = to_canonical(decode(path))
            if wave.canonical_sha256 != item["canonical_sha256"]:
                raise ValueError("analysis canonical identity differs")
            result = analyze(wave)
            self.cache.put("analysis", key, result)
        else:
            result = cached[0]
        return {"canonical_sha256": item["canonical_sha256"], "physical_properties": result,
                "cache_status": status, "elapsed_s": perf_counter() - start}

    def evaluate_preference(self, task, condition, candidates, input_sha, deadline=None):
        if task not in {"audio", "text"} or not 1 <= len(candidates) <= 16:
            raise ValueError("provide 1–16 candidates for an audio or text reward")
        hashes = [item["canonical_sha256"] for item in candidates]
        paths = [item["canonical_path"] for item in candidates]
        for path, item in zip(paths, candidates, strict=True):
            if file_sha(path) != item["canonical_wav_sha256"]:
                raise ValueError("reward WAV identity differs")
        if task == "text":
            if sha256(condition["text"].encode()).hexdigest() != input_sha:
                raise ValueError("reward prompt identity differs")
        elif file_sha(condition["input_path"]) != input_sha:
            raise ValueError("reward audio identity differs")
        key = identity([task, input_sha, hashes, self.reward_id])
        start = perf_counter()
        cached, status = self.cache.get("reward", key)
        worker_instance = None
        if cached is None:
            with self.reward_lock:
                result = self.reward_worker.request(start + 60 if deadline is None else deadline,
                                                    paths=paths, wave_hashes=hashes, input_sha256=input_sha,
                                                    task=task, **condition)
                worker_instance = {name: self.reward_worker.ready.get(name)
                                   for name in ("pid", "preload_s", "worker_startup_s", "load_s")}
            if result["status"] != "ok":
                raise WorkerError(result["stage"], result["error"])
            self.cache.put("reward", key, result)
        else:
            result = cached[0]
        predictions = result["predictions"]
        order = sorted(range(len(hashes)), key=lambda index: -predictions["means"][index])
        return {**result, "cache_status": status, "elapsed_s": perf_counter() - start, "worker_instance": worker_instance,
                "ranking": [{"canonical_sha256": hashes[i], "candidate_id": candidates[i].get("candidate_id"),
                             "score": predictions["means"][i], "rank": rank}
                            for rank, i in enumerate(order, 1)]}

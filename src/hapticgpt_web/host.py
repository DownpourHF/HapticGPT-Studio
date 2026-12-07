"""Own the Agent, reusable runtime and persistent browser-facing resources."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from importlib.util import find_spec
import json
import os
from pathlib import Path
from secrets import randbelow
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Lock, RLock
from time import perf_counter
from uuid import uuid4
from shutil import copyfile

import numpy as np
import psutil

from hapticgpt.audio_generation import GENERATORS
from hapticgpt.signals import decode, write_float_wav
from hapticgpt_agent import DesignAgent
from hapticgpt_agent.compare import profile_probe
from hapticgpt_agent.probe import run_probe
from hapticgpt_agent.provider_config import PROFILES, provider_config
from hapticgpt_agent.providers import make_provider
from hapticgpt_agent.schemas import bounded_json
from hapticgpt_agent.session import identifier
from hapticgpt_prompt import PromptError, VERSION as PROMPT_VERSION, adapt, printable
from hapticgpt_dsp import MAX_FRAMES, VERSION, Signal, execute_recipe
from hapticgpt_studio.cache import file_sha
from hapticgpt_studio.runtime import TERMINAL, GenerationRuntime
from hapticgpt_studio.resources import cpu_name, gpu_memory, memory
from hapticgpt_studio.worker import publish
from hapticgpt_v3.service import UnderstandingService

from . import previews
from .demos import SavedDemos, build_offline_demos
from .device import DeviceAdapter
from .schemas import Settings

REPO = Path(__file__).resolve().parents[2]
UNKNOWN = {"hard_constraints": "unknown", "checks": []}
UPLOAD_LIMIT = 24 * 1024 * 1024


def read(path, default=None):
    return json.loads(path.read_bytes()) if path.is_file() else default


def v3_result(envelope):
    status = envelope["status"]
    if status == "not_found":
        raise KeyError(envelope["error"]["detail"])
    if status == "protected":
        raise PermissionError(envelope["error"]["detail"])
    if status == "conflict":
        raise FileExistsError(envelope["error"]["detail"])
    if status not in {"ok", "no_match", "no_signal"}:
        raise ValueError(envelope.get("error", {}).get("detail", status))
    return envelope["result"]


def public(value):
    """Keep provenance, while removing filesystem locations from API records."""
    if isinstance(value, dict):
        private = {"root", "path", "paths", "worker_python", "upstream", "output_manifest", "cwd", "executable"}
        return {key: public(item) for key, item in value.items()
                if key not in private and not key.endswith(("_path", "_dir", "_directory"))}
    if isinstance(value, (tuple, list)):
        return [public(item) for item in value]
    return value


def hardware_status():
    try:
        command = ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]
        rows = subprocess.check_output(command, timeout=3, text=True, stderr=subprocess.DEVNULL,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return [{"name": name, "memory_mib": int(memory.strip())}
                for name, memory in (line.rsplit(",", 1) for line in rows.splitlines())]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


class StudioHost:
    def __init__(self, root, config, demo_root, demo_review, *, startup_preload=True):
        started = perf_counter()
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()
        self.library_lock = RLock()
        self.prompt_slot = Lock()
        self.prompt_receipts = {}
        configured_audit = os.getenv("HAPTICGPT_STUDIO_AUDIT_LIBRARY")
        self.audit_root = Path(configured_audit).resolve() if configured_audit else None
        self.settings_path = self.root / "settings.json"
        settings = read(self.settings_path, {})
        if isinstance(settings, dict) and "model_profile" not in settings and settings.get("model") not in ("", None, "gpt-5.1"):
            settings["model_profile"] = "custom"
        self.settings = Settings.model_validate(settings)
        self.openai_config = self.provider_configuration(self.settings)
        if "provider" not in settings and self.openai_config.key and find_spec("openai"):
            self.settings = self.settings.model_copy(update={"provider": "openai"})
        self.provider_test = None
        self.provider_testing = False
        self.device = DeviceAdapter()
        self.device.audit_folder = self.root / "device_logs"
        self.gpus = hardware_status()
        self.demos = SavedDemos(demo_root, demo_review)
        self.jobs_path = self.root / "jobs.json"
        self.favorites_path = self.root / "favorites.json"
        self.audio_demo = self.root / "studio-demo-audio.wav"
        self.warmup_state = None
        self.startup_warmup_sent = False
        self.closing = False
        self.shutdown_device_stop = None
        self.run_id = uuid4().hex
        self.resources = ExitStack()
        try:
            # The Agent lease is acquired before opening any shared Studio stores.
            self.agent = self.resources.enter_context(DesignAgent(self.root / "sessions"))
            self.jobs = read(self.jobs_path, {})
            self.runtime = GenerationRuntime(config, self.root / "generation" / self.run_id, self.root / "cache.sqlite")
            self.configure_runtime()
            self.agent.runtime = self.runtime
            self.resources.callback(self.close_runtime)
            self.resources.callback(self.agent.close)
            self.pool = self.resources.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="studio-warmup"))
            self.configure_agent()
            with self.library() as library:
                v3_result(library.initialize())
            if not self.demos.catalog:
                offline = self.root / "saved-dsp"
                build_offline_demos(offline, REPO / "configs/agent/phase9b-cases.json")
                self.demos = SavedDemos(offline, demo_review)
            if not self.audio_demo.is_file():
                self._create_audio_demo()
            self.startup_s = perf_counter() - started
            if startup_preload and self.settings.performance_mode == "economy" and self.settings.preload != "off":
                self.warmup(self.settings.preload, self.settings.backend)
        except BaseException:
            self.resources.close()
            raise

    def close(self):
        self.closing = True
        try:
            self.device.close()
        finally:
            self.resources.close()

    def close_runtime(self):
        processes = self.worker_processes()
        descendants = self.worker_tree(processes)
        self.runtime.close()
        # A Windows venv launcher can exit slightly before its Python helpers.
        _, remaining = psutil.wait_procs(list(descendants.values()), timeout=2)
        terminated = []
        for process in remaining:
            try:
                process.terminate()
                terminated.append(process.pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        _, remaining = psutil.wait_procs(remaining, timeout=2)
        publish(self.root / "last-shutdown.json", {"run_id": self.run_id,
                "device_stop": self.shutdown_device_stop,
                "workers": [{"pid": process.pid, "exit_code": process.poll()} for process in processes],
                "terminated_worker_helpers": terminated,
                "remaining_worker_descendants": [process.pid for process in remaining],
                "all_workers_exited": not remaining and all(process.poll() is not None for process in processes)})

    def worker_processes(self):
        with self.runtime.lock:
            workers = list(self.runtime.models.values()) + [self.runtime.reward_worker]
            return [worker.process for worker in workers if worker.process is not None]

    @staticmethod
    def worker_tree(workers):
        processes = {}
        for worker in workers:
            try:
                root = psutil.Process(worker.pid)
                processes[root.pid] = root
                processes.update({child.pid: child for child in root.children(recursive=True)})
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return processes

    def process_resources(self):
        host = psutil.Process().memory_info().rss
        workers = {}
        for pid, process in self.worker_tree(self.worker_processes()).items():
            try:
                workers[str(pid)] = process.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return {"host_rss_bytes": host, "worker_rss_bytes": workers, "tree_rss_bytes": host + sum(workers.values())}

    def library(self, *, audit=False):
        if audit:
            if self.audit_root is None or not (self.audit_root / "library.sqlite3").is_file():
                raise FileNotFoundError("HapticCap Local library is not configured")
            return UnderstandingService(self.audit_root, audit=True)
        return UnderstandingService(self.root / "library")

    def _create_audio_demo(self):
        # Original, deterministic synthetic bass transients for the audio input demo.
        n = np.arange(12000) / 8000
        samples = np.zeros_like(n)
        for offset, level in [(0.05, .75), (.49, .46), (.92, .68)]:
            t = np.maximum(0, n-offset)
            samples += level * np.exp(-19*t) * np.sin(2*np.pi*(56*t+.5*(1-np.exp(-21*t))))
        from hapticgpt.signals import Waveform
        write_float_wav(self.audio_demo, Waveform.from_samples(samples))

    def backend(self, requested):
        return ("cuda" if self.gpus else "cpu") if requested == "auto" else requested

    def provider_status(self):
        config = self.openai_config
        sdk = find_spec("openai") is not None
        available = bool(config.key and sdk and config.model)
        tested = self.provider_test
        mode = {"rule": "Offline Rule Planner", "fixture": "Offline Fixture"}.get(self.settings.provider)
        if mode is None:
            mode = ("Connection verified" if tested and tested["status"] == "completed" else
                    "Connection error" if tested and tested["status"] != "unavailable" else
                    "API configured" if available else "API unavailable")
        return {"mode": mode, "key_configured": bool(config.key), "sdk_installed": sdk, "model": config.model,
                "endpoint": config.endpoint, "api": config.api, "reasoning_effort": config.effort,
                "profiles": {name: {"model": model, "effort": effort} for name, (model, effort) in PROFILES.items()},
                "configured": available, "connection_test": tested}

    @staticmethod
    def provider_configuration(settings):
        if settings.model_profile == "custom" and not settings.model:
            raise ValueError("Enter a model ID for the custom profile.")
        return provider_config(model=settings.model, profile=settings.model_profile, effort=settings.reasoning_effort)

    def configure_agent(self):
        self.agent.provider = make_provider(self.settings.provider, config=self.openai_config)
        self.agent.planner_fallback = self.settings.planner_fallback
        self.agent.generation.update(backend=self.backend(self.settings.backend), fallback=self.settings.fallback,
                                     regenerate=not self.settings.cache)

    def configure_runtime(self):
        s = self.settings
        self.runtime.set_policy(mode=s.performance_mode, idle_seconds=s.model_idle_seconds,
                                keep_cuda=s.keep_cuda, keep_audio=s.keep_audio, keep_reward=s.keep_reward)

    def update_language(self, language):
        with self.lock:
            settings = self.settings.model_copy(update={"language": language})
            publish(self.settings_path, settings.model_dump())
            self.settings = settings
        return {"language": language}

    def update_settings(self, settings):
        with self.lock, self.agent.lock:
            if self.agent.active or self.provider_testing:
                raise RuntimeError("Wait for the active Agent turn or connection test before changing settings.")
            config = self.provider_configuration(settings)
            make_provider(settings.provider, config=config)
            publish(self.settings_path, settings.model_dump())
            self.settings = settings
            self.openai_config = config
            self.provider_test = None
            self.configure_agent()
            self.configure_runtime()
        return self.settings.model_dump()

    def test_provider(self):
        with self.lock:
            if self.provider_testing:
                raise RuntimeError("A provider test is already in progress.")
            config = self.openai_config
            if not config.model or not config.key or not find_spec("openai"):
                self.provider_test = {"status": "unavailable", "requests": 0,
                                      "detail": "Configure a model, the SDK and OPENAI_API_KEY in the project .env."}
                return self.provider_test
            self.provider_testing = True
        try:
            provider = make_provider("openai", config=config)
            receipt = profile_probe(provider) if config.api == "responses" else run_probe(provider)
            with self.lock:
                self.provider_test = receipt
                publish(self.root / "provider-probe.json", receipt)
            return receipt
        finally:
            with self.lock:
                self.provider_testing = False

    def models(self):
        workers = self.runtime.get_worker_status()
        for name in ("text_cuda_fp16", "text_cpu_fp32", "audio_cpu_fp32", "reward"):
            workers.setdefault(name, {"state": "not_loaded", "starts": 0, "ready": None})
        return {"workers": workers,
                "warmup": self.warmup_state, "gpus": self.gpus, "cpu_threads": os.cpu_count()}

    def runtime_status(self):
        return public({**self.models(), "policy": self.runtime.policy, "last_eviction": self.runtime.last_eviction,
                       "latest": self.runtime.recent_job, "active": self.runtime.active_status(),
                       "gpu_memory": gpu_memory(), "cpu": cpu_name(),
                       "resources": {**self.process_resources(), **memory()}, "cache": self.runtime.cache.inventory()})

    def startup_warmup(self):
        with self.lock:
            if self.startup_warmup_sent:
                return {"status": "already_checked"}
            self.startup_warmup_sent = True
            s = self.settings
            if s.performance_mode == "economy":
                return {"status": "off"}
            reward = s.performance_mode == "performance" and s.preload_reward
            if s.preload == "off":
                return self.warmup("reward", "cpu") if reward else {"status": "off"}
            return self.warmup(s.preload, s.backend, with_reward=reward)

    def warmup(self, task, backend, *, with_reward=False):
        with self.lock:
            backend = self.backend(backend) if task == "text" else "cpu"
            if self.warmup_state and self.warmup_state["status"] in {"queued", "loading"}:
                if (self.warmup_state["task"], self.warmup_state["backend"]) == (task, backend):
                    return self.warmup_state.copy()
                raise RuntimeError("a warmup is already in progress")
            record = {"status": "queued", "task": task, "backend": backend}
            self.warmup_state = record
            self.pool.submit(self._preload, record, with_reward)
            return record.copy()

    def _preload(self, record, with_reward):
        started = perf_counter()
        try:
            receipt = self.runtime.preload(record["task"], backend=record["backend"],
                                           on_start=lambda: record.update(status="loading"))
            if with_reward and not self.closing:
                record["reward_receipt"] = self.runtime.preload("reward")
            record.update(status="ready", receipt=receipt, elapsed_s=perf_counter() - started)
        except (RuntimeError, ValueError, OSError, TimeoutError) as error:
            record.update(status="error", detail=str(error), elapsed_s=perf_counter() - started)

    def sessions(self, archived=False):
        with self.agent.lock:
            rows = []
            for path in self.agent.store.root.glob("*/session.json"):
                if path.parent.name.startswith("."):
                    continue
                try:
                    state = self.agent.store.get(path.parent.name)
                except ValueError:
                    if not archived:
                        rows.append({"session_id":path.parent.name,"name":"Unavailable project","updated":0,
                                     "versions":0,"unavailable":True})
                    continue
                except FileNotFoundError:
                    continue
                if bool(state.get("archived")) != archived:
                    continue
                rows.append({"session_id": state["session_id"], "name": state.get("name", "Untitled design"),
                             "updated": path.stat().st_mtime, "versions": len(state["versions"])})
        return sorted(rows, key=lambda row: -row["updated"])

    def create_session(self, name):
        with self.agent.lock:
            if sum(1 for _ in self.agent.store.root.glob("*/session.json")) >= 200:
                raise RuntimeError("workspace is limited to 200 sessions")
            return self.rename(self.agent.create_session(), name)

    def archive(self, session, archived):
        with self.agent.lock, self.lock:
            state = self.agent._writable(session)
            if archived and any(self.runtime.get_job_status(row["job_id"])["status"] not in TERMINAL
                                for row in self.jobs.values() if row["run"] == self.run_id and row["session"] == session):
                raise RuntimeError("Stop the project's generation task before moving it to Trash")
            state["archived"] = archived
            self.agent.store.save(state)
            return {"session_id": session, "archived": archived}

    def duplicate(self, session, name):
        with self.agent.lock:
            state = self.agent._writable(session)
            store = self.agent.store
            if sum(1 for path in store.root.glob("*/session.json") if not path.parent.name.startswith(".")) >= 200:
                raise RuntimeError("workspace is limited to 200 sessions")
            target = uuid4().hex
            with TemporaryDirectory(dir=store.root, prefix=".project-copy-") as staging, self.agent._studio(session) as studio:
                stage = Path(staging)
                (stage/"signals").mkdir()
                (stage/"audio").mkdir()
                for token, row in state["signals"].items():
                    signal = studio.resolve(store.resolve(state, token, studio))
                    dest = stage/"signals"/(signal.wave.canonical_sha256+".wav")
                    if not dest.is_file():
                        write_float_wav(dest, signal.wave)
                    row.update(reference=None, provenance=signal.provenance, duration_s=signal.wave.n_samples/8000)
                for attachment, row in state["attachments"].items():
                    if row["kind"] == "audio":
                        copyfile(self.audio(session, attachment), stage/"audio"/(attachment+".wav"))
                for turn in state["turns"]:
                    turn.update(session_id=target, request_id=None)
                state.update(session_id=target, name=name, archived=False, copied_from=session)
                publish(stage/"session.json", state)
                stage.rename(store.directory(target))
            return {"session_id":target,"name":name}

    def rename(self, session, name):
        with self.agent.lock:
            state = self.agent._writable(session)
            state["name"] = name
            self.agent.store.save(state)
            return {"session_id": session, "name": name}

    def session(self, session):
        state = self.agent.get_session(session)
        with self.lock:
            index = [row for row in self.jobs.values() if row["session"] == session]
            active = next((row for row in reversed(index) if row["run"] == self.run_id and
                           self.runtime.get_job_status(row["job_id"])["status"] not in TERMINAL), None)
        # Turn details are fetched individually; preserve chronological IDs and version lineage.
        fields = ("turn_id", "user_message", "status", "selected_signal", "elapsed_s", "design_status",
                  "provider_identity", "attachment_id", "version_id")
        return public({**state, "turns": [{key: turn[key] for key in fields if key in turn} for turn in state["turns"]],
                       "signals": {key: {"canonical_sha256": value["canonical_sha256"], "source": value["source"],
                                         "duration_s": value.get("duration_s")}
                                   for key, value in state["signals"].items()}, "jobs": index, "active_job": active})

    def signal(self, session, token):
        with self.agent.lock:
            state = self.agent.store.get(session)
            with self.agent._studio(session) as studio:
                return studio.resolve(self.agent.store.resolve(state, token, studio))

    def commit(self, session, signal, source, *, properties=None, reward=None, recipe=None, inherit=True, selection=None):
        with self.agent.lock:
            state = self.agent._writable(session)
            existing = self.agent.store.current(state)
            if (existing and existing["canonical_sha256"] == signal.wave.canonical_sha256 and recipe is None and
                    existing.get("selection") == selection):
                return existing
            token = self.agent.store.store_wave(state, signal, source)
            row = {"signal_id": token, "source": source, "canonical_sha256": signal.wave.canonical_sha256,
                   "constraints": UNKNOWN, "reward": reward, "semantic_score": None, "soft_checks": [],
                   "properties": properties or previews.analysis(signal.wave), "recipe": recipe}
            if selection:
                row.update(selection=selection, candidate_id=selection.get("candidate_id"))
            saved = self.agent.store.append_version(state, row, (existing or {}).get("intent") if inherit else None, None)
            self.agent.store.save(state)
            return saved

    def handoff(self, session, signal, reference, *, select):
        with self.agent.lock:
            state = self.agent._writable(session)
            wave = Signal(signal.id, signal.wave, {**signal.provenance, "studio_source_ref": reference,
                          "studio_source_sha256": signal.wave.canonical_sha256})
            if select:
                return self.commit(session, wave, "Studio handoff", inherit=False)
            token = self.agent.store.store_wave(state, wave, "Studio handoff")
            self.agent.store.save(state)
            return {"signal_id": token, "canonical_sha256": wave.wave.canonical_sha256,
                    "properties": previews.analysis(wave.wave)}

    def edit(self, session, edit):
        bounded_json(edit.model_dump())
        with self.agent.lock:
            state = self.agent._writable(session)
            base = self.agent.store.current(state)
            expected = base["signal_id"] if base else None
            if edit.base != expected or ("base_version" in edit.model_fields_set and
                                         edit.base_version != (base or {}).get("version_id")):
                raise RuntimeError("current version changed. Reload the editor and try again.")
            aliases = {}
            steps = []
            for index, step in enumerate(edit.steps):
                references = []
                for handle in step.inputs:
                    if handle.startswith("step-") and any(row["id"] == handle for row in steps):
                        references.append(handle)
                    else:
                        token = identifier(handle)
                        name = "input-" + token
                        if name not in aliases:
                            aliases[name] = self.signal(session, token)
                        references.append(name)
                steps.append({"id": f"step-{index}", "type": step.type, "inputs": references,
                              "parameters": step.parameters})
            recipe = {"version": VERSION, "inputs": {name: signal.wave.canonical_sha256 for name, signal in aliases.items()},
                      "steps": steps}
            executed = execute_recipe(recipe, aliases)
            if edit.preview:
                return {"properties": previews.analysis(executed.signal.wave),
                        "waveform": previews.waveform(executed.signal.wave, 0, None, 512), "recipe": recipe,
                        "canonical_sha256": executed.signal.wave.canonical_sha256}
            return self.commit(session, executed.signal, "Edited / Composed", recipe=recipe)

    def audio(self, session, attachment):
        with self.agent.lock:
            record = self.agent.store.get(session)["attachments"][identifier(attachment)]
            if record["kind"] != "audio":
                raise ValueError("this attachment is a haptic waveform")
            path = self.agent.store.directory(session) / "audio" / (attachment + ".wav")
            if file_sha(path) != record["sha256"]:
                raise ValueError("audio attachment identity differs")
            return path

    def attach_audio(self, session, path):
        raw = decode(path)
        if not (8000 <= raw.sample_rate_hz <= 192000 and raw.channels in {1, 2}
                and .04 <= raw.n_frames / raw.sample_rate_hz <= 30
                and max(abs(x) for x in raw.samples) <= 1):
            raise ValueError("audio must be 0.04–30 seconds, mono or stereo, 8–192 kHz and in full-scale range")
        with self.agent.lock:
            state = self.agent.store.get(session)
            if len(state["attachments"]) >= 40:
                raise RuntimeError("session attachment limit reached")
            token = self.agent.register_audio(session, path)
        return {"attachment": token, "preview": previews.audio_preview(raw)}

    def check_prompt_credentials(self, *values):
        key = self.openai_config.key
        if key and any(value and key in value for value in values):
            raise PromptError("prompt_invalid_input")

    def prepare_prompt(self, session, text):
        self.agent.get_session(session)
        with self.lock:
            self.check_prompt_credentials(text)
            provider = self.agent.provider
        if not self.prompt_slot.acquire(blocking=False):
            raise PromptError("prompt_busy")
        try:
            receipt = adapt(text, provider, timeout=35)
            preparation_id = uuid4().hex
            with self.lock:
                if len(self.prompt_receipts) >= 128:
                    self.prompt_receipts.pop(next(iter(self.prompt_receipts)))
                self.prompt_receipts[preparation_id] = (session, receipt)
            return {"preparation_id": preparation_id, **receipt}
        finally:
            self.prompt_slot.release()

    def prompt_provenance(self, session, request):
        original = request.original_prompt or request.text
        self.check_prompt_credentials(original, request.text)
        if not printable(request.text):
            raise PromptError("prompt_invalid_model")
        if request.reuse_job:
            prior = self.jobs.get(request.reuse_job)
            if not prior or prior["session"] != session or prior["task"] != "text":
                raise KeyError("unknown text generation in this session")
            if prior["request"]["text"] != request.text:
                raise PromptError("prompt_stale")
            return prior.get("prompt_provenance")
        if request.preparation_id:
            owner, receipt = self.prompt_receipts.get(request.preparation_id, (None, None))
            if owner != session or receipt["original_prompt"] != original:
                raise PromptError("prompt_stale")
            return {**receipt, "model_prompt": request.text, "prepared_prompt": receipt["model_prompt"],
                    "edited": request.text != receipt["model_prompt"]}
        return {"original_prompt": original, "model_prompt": request.text, "converted": False,
                "edited": original != request.text, "provider": "direct" if original == request.text else "manual",
                "model": None, "adapter_version": PROMPT_VERSION, "conversion_elapsed_s": 0, "provider_calls": 0}

    def start_job(self, session, request):
        from .schemas import TextRequest

        with self.lock:
            self.agent.get_session(session)
            if len(self.jobs) >= 1000:
                raise RuntimeError("workspace already contains 1,000 generation requests")
            settings = self.settings
            text = isinstance(request, TextRequest)
            mode = request.mode
            target = request.target or settings.count
            start_seed = request.seed
            if request.action == "variants":
                chosen = randbelow(2**32-16)
                while start_seed is not None and abs(chosen-start_seed) < 16:
                    chosen = randbelow(2**32-16)
                start_seed = chosen
            common = {"mode": mode, "target": target,
                      "regenerate": request.action != "generate" or not settings.cache}
            if text:
                provenance = self.prompt_provenance(session, request)
                attempts = min(16, max(target + 2, 6 if mode == "standard" else 3))
                seeds = [11, 47, 23, 59, 71, 97, 101][:attempts] if start_seed is None else [
                    (start_seed + i) % 2**32 for i in range(attempts)]
                job = self.runtime.submit_text(request.text, duration_s=request.duration or settings.duration,
                                               seeds=seeds, backend=self.backend(request.backend or settings.backend),
                                               fallback=settings.fallback, **common)
            else:
                generators = request.generators or GENERATORS
                attempts = max(1, (target + len(generators) - 1) // len(generators))
                if len(generators) > 1:
                    attempts = min(16 // len(generators), attempts + 1)
                begin = 11 if start_seed is None else start_seed
                seeds = [(begin + i) % 2**32 for i in range(attempts)]
                job = self.runtime.submit_audio(self.audio(session, request.attachment), seeds=seeds,
                                                generators=generators, **common)
            self.jobs[job] = {"session": session, "job_id": job, "run": self.run_id,
                              "task": "text" if text else "audio",
                              "request": request.model_dump(exclude={"preparation_id", "reuse_job", "original_prompt"}),
                              "seed_sequence": seeds}
            if text and provenance is not None:
                self.jobs[job]["prompt_provenance"] = provenance
            publish(self.jobs_path, self.jobs)
            return self.job(session, job)

    def _job(self, session, job):
        record = self.jobs[identifier(job)]
        if record["session"] != session:
            raise KeyError("unknown job in this session")
        root = self.root / "generation" / identifier(record["run"]) / job
        row = (self.runtime.get_job_status(job) if record["run"] == self.run_id else read(root / "job.json"))
        if row is None:
            row = {"job_id": job, "task": record["task"], "status": "interrupted", "candidates": [],
                   "failure": {"stage": "recovery", "reason": "host exited before publishing the job"}}
        return record, root, row

    def job(self, session, job):
        record, _, row = self._job(session, job)
        ranking = {r["candidate_id"]: {**r, "task": row["task"]}
                   for r in row.get("preference", {}).get("ranking", [])}
        analysis = {r["canonical_sha256"]: r["physical_properties"] for r in row.get("analyses", [])}
        valid = [{**item, "key": str(item["ordinal"]), "source": "Cached Result"
                  if item["generation_source"] == "cached" else "Live Generation",
                  "reward": ranking.get(item["candidate_id"]), "constraints": UNKNOWN,
                  "properties": analysis.get(item["canonical_sha256"], {})}
                 for item in row["candidates"] if item["status"] == "valid" and not item["duplicate_of"]]
        return public({**row, "request": record["request"], "valid_candidates": valid,
                       "seed_sequence": record.get("seed_sequence"),
                       "prompt_provenance": record.get("prompt_provenance"),
                       "target_met": row["candidate_count"] >= row["target_candidates"] if "target_candidates" in row else False,
                       "can_cancel": record["run"] == self.run_id and row.get("can_cancel", False),
                       "failed_attempts": sum(r["status"] == "failed" for r in row["candidates"]) + len(row.get("fallbacks", []))})

    def cancel_job(self, session, job):
        record, _, _ = self._job(session, job)
        if record["run"] == self.run_id:
            self.runtime.cancel_job(job)
        return self.job(session, job)

    def candidate(self, session, job, ordinal):
        _, root, row = self._job(session, job)
        item = next((item for item in row["candidates"] if item["ordinal"] == ordinal and item["status"] == "valid"), None)
        if item is None:
            raise KeyError("unknown valid candidate")
        path = self.recorded_path(item["canonical_path"], root)
        if file_sha(path) != item["canonical_wav_sha256"]:
            raise ValueError("candidate WAV identity differs")
        loaded = Signal.from_wav(item["candidate_id"], path, item)
        if loaded.wave.canonical_sha256 != item["canonical_sha256"]:
            raise ValueError("candidate canonical identity differs")
        return Signal(loaded.id, loaded.wave, item)

    @staticmethod
    def recorded_path(value, root):
        path = Path(value).resolve(strict=True)
        if not path.is_relative_to(Path(root).resolve()):
            raise ValueError("recorded resource is outside the trusted workspace")
        return path

    def export(self, signal):
        with NamedTemporaryFile(dir=self.root, suffix=".wav", delete=False) as handle:
            path = Path(handle.name)
        try:
            write_float_wav(path, signal.wave)
            return path.read_bytes()
        finally:
            path.unlink(missing_ok=True)

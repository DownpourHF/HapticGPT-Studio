"""Private file/pipe protocol for a single model process. Compatible with Python 3.9."""
import json
import os
import platform
import sys
import traceback
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter, time
from unittest.mock import patch


def publish(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def load_text(root, spec):
    from hapticgpt.hapticgen_adapter import load_lock
    from hapticgpt.hapticgen_worker import memory_bytes, process
    from .hapticgen import StudioHapticGen

    os.environ["HF_HOME"] = str(root / "hf-cache")
    os.environ.pop("TRANSFORMERS_CACHE", None)
    if spec["backend"] == "cuda":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    lock = load_lock(Path(spec["lock_path"]))
    adapter = StudioHapticGen(spec, lock)

    def perform(command, progress):
        directory = Path(command["directory"])
        request = {"id": command["request_id"], "text": command["text"],
                   "duration_s": command["duration_s"], "seeds": [command["seed"]]}
        adapter.progress = progress
        try:
            result = process(directory, {"index": 0, "request": request, "sampling": command["sampling"]},
                             adapter, lock)
        finally:
            adapter.progress = None
        item = result["candidates"][0]
        item["timings"].update(adapter.inference_timings)
        if item["status"] == "valid":
            item.update(raw_path=str(directory / item["raw"]), canonical_path=str(directory / item["canonical"]),
                        weight_sha256=lock["weights"]["state_dict.bin"], source_revision=lock["source_revision"])
        else:
            for path in (directory / "request-000").glob("*.wav"):
                # Preserve raw outputs actually exported before a validation failure.
                if path.name.endswith("-raw.wav"):
                    item["failed_raw_path"] = str(path)
        return {"candidate": item, "resource_usage": {**memory_bytes(), **adapter.resources()}}

    identity = {"timings": adapter.timings, "model_format": adapter.model_format,
                "environment": adapter.environment, "memory_bytes_after_load": {**memory_bytes(), **adapter.resources()},
                "lock": lock, "backend": adapter.backend, "precision": adapter.precision}
    return perform, identity


def load_audio(root, spec):
    from hapticgpt.sound2hap_adapters import load_adapters, np, source_lock, torch, torchaudio
    from hapticgpt.sound2hap_worker import generate_request, memory_bytes

    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
    torch.set_num_threads(spec["threads"])
    torch.use_deterministic_algorithms(True)
    lock, lock_sha = source_lock()
    adapters, times = load_adapters(spec["generators"], {**spec, "hub": str(root / "hub")}, lock)

    def perform(command, progress):
        directory = Path(command["directory"]) / "audio"
        context = {}
        timings = {}
        name = command["generator_id"]
        adapter = adapters[name]

        def timed(method, label):
            def measure(*args, **kwargs):
                start = perf_counter()
                try:
                    return method(*args, **kwargs)
                finally:
                    timings[label] = timings.get(label, 0) + perf_counter() - start
            return measure

        try:
            with ExitStack() as stack:
                if name.startswith("s2h_model"):
                    for obj, attr, label in (
                        (torchaudio.functional, "resample", "input_resample_s"),
                        (torchaudio.transforms.Resample, "forward", "output_resample_s"),
                        (adapter.model, "generate_vibration", "model_inference_s"),
                        (adapter.model, "postprocess_vibration", "postprocessing_including_resample_s"),
                    ):
                        stack.enter_context(patch.object(obj, attr, timed(getattr(obj, attr), label)))
                request = generate_request(Path(command["input_path"]), directory, 0, {name: adapter},
                                           [command["seed"]], context)
            progress("validating")
            item = json.loads((directory / "candidates.jsonl").read_text(encoding="utf-8").splitlines()[0])
            item.update(status="valid", raw_path=str(directory / item["raw_relative_wav_path"]),
                        canonical_path=str(directory / item["relative_wav_path"]), input_decode_s=request["input_s"])
            item["timing_s"].update(timings)
            if item["generator_metadata"].get("frames_outside_pcm16_range", 0):
                item.update(status="failed", stage="validate_raw", error="upstream PCM16 quantization would saturate",
                            failed_raw_path=item.pop("raw_path"))
                Path(item.pop("canonical_path")).unlink()
        except (ValueError, RuntimeError, OSError) as exc:
            traceback.print_exc()
            allowed = {key: value for key, value in context.items() if key != "resource"}
            item = {**allowed, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        return {"candidate": item, "resource_usage": memory_bytes()}

    return perform, {"timings": times, "environment": {"torch": torch.__version__, "torchaudio": torchaudio.__version__,
                     "numpy": np.__version__, "python": platform.python_version()}, "source_lock_sha256": lock_sha,
                     "models": {name: {"revision": model.revision, "weight_sha256": model.weight_sha256,
                                       "profile": model.profile} for name, model in adapters.items()},
                     "memory_bytes_after_load": memory_bytes()}


def load_reward(root, spec):
    from .scoring import RewardWorker

    scorer = RewardWorker(spec, root)
    return scorer.score, scorer.identity


def main(root):
    entered = time()
    try:
        spec = json.loads((root / "settings.json").read_bytes())
        loader = {"text": load_text, "audio": load_audio, "reward": load_reward}[spec["kind"]]
        perform, details = loader(root, spec)
        publish(root / "ready.json", {"status": "ready", "pid": os.getpid(), "model_loads": 1,
                "worker_startup_s": entered - spec["launch_time"], "preload_s": time() - entered, **details})
    except Exception as exc:
        traceback.print_exc()
        publish(root / "startup-error.json", {"stage": "load", "error": f"{type(exc).__name__}: {exc}"})
        return 1
    for line in sys.stdin:
        command = json.loads(line)
        if command["action"] == "shutdown":
            break
        endpoint = root / command["token"]
        start = perf_counter()
        try:
            result = perform(command, lambda stage: publish(endpoint.with_suffix(".stage"), {"stage": stage}))
            publish(endpoint.with_suffix(".json"), {"status": "ok", **result, "worker_request_s": perf_counter() - start})
        except Exception as exc:
            traceback.print_exc()
            publish(endpoint.with_suffix(".json"), {"status": "failed", "stage": "worker_request",
                    "error": f"{type(exc).__name__}: {exc}", "worker_request_s": perf_counter() - start})
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))

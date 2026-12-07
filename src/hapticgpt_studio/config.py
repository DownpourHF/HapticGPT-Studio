"""Configuration for the independently versioned Studio processes."""
import json
from pathlib import Path

from hapticgpt.audio_generation import GENERATORS
from hapticgpt.text_cli import sampling_config

from .cache import file_sha, identity
from .transport import WorkerSpec

VERSION = "phase9a-runtime-v1"
ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(Path(path).read_bytes())


def settings(path, cache_path):
    path = Path(path).resolve()
    data = read(path)
    if data["runtime_version"] != VERSION:
        raise ValueError("unsupported Studio runtime version")
    base = path.parent
    cpu_path, audio_path = [(base / data[name]).resolve() for name in ("text_cpu", "audio_cpu")]
    cpu, audio = read(cpu_path), read(audio_path)
    definitions = {}
    for key, raw, parent, fields in (
        ("text_cpu", cpu, cpu_path.parent, ("upstream", "weights", "t5")),
        ("audio_cpu", audio, audio_path.parent, ("upstream", "weights", "encodec")),
        ("text_cuda", data.get("text_cuda"), base, ("upstream", "weights", "t5")),
    ):
        if raw is None:
            continue
        kind, backend = key.split("_")
        paths = {name: str((parent / raw[name]).resolve()) for name in fields}
        if kind == "text":
            lock = (parent / raw.get("lock", "hapticgen-lock.json")).resolve()
            paths["lock_path"] = str(lock)
        else:
            lock = ROOT / "src/hapticgpt/sound2hap-lock.json"
            paths["generators"] = list(GENERATORS)
        worker_python = (parent / raw["worker_python"]).resolve()
        packages = worker_python.parent.parent / "Lib/site-packages"
        code_names = ["hapticgpt/signals.py", "hapticgpt_studio/worker.py"]
        code_names += (["hapticgpt/hapticgen_worker.py", "hapticgpt/hapticgen_adapter.py",
                        "hapticgpt_studio/hapticgen.py"] if kind == "text" else
                       ["hapticgpt/sound2hap_worker.py", "hapticgpt/sound2hap_adapters.py"])
        signature = {"lock_sha256": file_sha(lock), "locks": read(lock), "threads": raw["threads"],
                     "implementation_sha256": {name: file_sha(ROOT / "src" / name) for name in code_names},
                     "python_executable_sha256": file_sha(worker_python) if worker_python.exists() else None,
                     "worker_packages": sorted(x.name for x in packages.glob("*.dist-info"))}
        definitions[key] = (WorkerSpec(worker_python, dict(**paths, kind=kind, backend=backend,
                           threads=raw["threads"])), signature)

    text_manifest = read(base / data["text_reward"])["primary_model"]
    audio_freeze = read(base / data["audio_reward"])
    audio_manifest = audio_freeze["models"][audio_freeze["primary_model"]]
    for manifest in (text_manifest, audio_manifest):
        for member in manifest["members"]:
            member["path"] = str((ROOT / member["path"]).resolve())
    reward = WorkerSpec((base / data["reward_python"]).resolve(), {
        "kind": "reward", "threads": 2, "text_manifest": text_manifest, "audio_manifest": audio_manifest,
        "cache_path": str(cache_path), "cache_bytes": data["cache_bytes"]})
    reward_signature = {name: file_sha(ROOT / "src" / name) for name in (
        "hapticgpt_studio/scoring.py", "hapticgpt/audio_reward/inference.py", "hapticgpt/audio_reward/features.py",
        "hapticgpt/text_reward/inference.py", "hapticgpt/text_reward/data.py")}
    reward_signature["weights"] = {
        kind: [member["sha256"] for member in manifest["members"]]
        for kind, manifest in (("text", text_manifest), ("audio", audio_manifest))}
    return data, definitions, sampling_config(cpu["sampling"]), reward, identity(reward_signature)

"""Launch one isolated CPU worker for a batch of unrated audio candidates."""

import json
import os
import subprocess
import time
from pathlib import Path

from .pipeline import StageError, _source_commit, _write_json

GENERATORS = ("s2h_model1", "s2h_model2", "s2h_envelope_200hz")


def generate_audio_batch(
    inputs: list[Path], seeds: list[int], generators: list[str], config_path: Path, output: Path,
) -> None:
    stage = "configure"
    try:
        start = time.perf_counter()
        if not 1 <= len(seeds) <= 16 or len(seeds) != len(set(seeds)) or any(
            not 0 <= seed < 2**32 for seed in seeds
        ):
            raise ValueError("provide 1–16 distinct seeds in [0, 4294967295]")
        if not generators or len(set(generators)) != len(generators) or any(
            name not in GENERATORS for name in generators
        ):
            raise ValueError(f"select distinct generators from {', '.join(GENERATORS)}")
        raw_config = config_path.read_bytes()
        settings = json.loads(raw_config)
        if not isinstance(settings, dict):
            raise ValueError("worker configuration must be a JSON object")
        roots = ("worker_python", "upstream", "encodec", "weights")
        settings_paths = {
            key: str((config_path.parent / settings[key]).resolve()) for key in roots
        }
        threads = settings.get("threads", 4)
        timeout = settings.get("timeout_seconds", 1800)
        if type(threads) is not int or not 1 <= threads <= 32:
            raise ValueError("threads must be an integer in [1, 32]")
        if type(timeout) is not int or timeout < 1:
            raise ValueError("timeout_seconds must be a positive integer")
        executable = Path(settings_paths.pop("worker_python"))
        if not executable.is_file():
            raise ValueError(f"worker interpreter does not exist: {executable}")
        split_lock = settings.get("split_lock")
        split = None
        if split_lock is not None:
            reference = (config_path.parent / split_lock).resolve()
            split = json.loads(reference.read_bytes())
            split = {key: split[key] for key in ("split_id", "split_sha256")}
        source_root = Path(__file__).resolve().parents[2]
        git_commit = _source_commit()
        git_dirty = None
        if git_commit:
            state = subprocess.run(
                ["git", "-C", str(source_root), "status", "--porcelain"],
                capture_output=True, check=True, timeout=5,
            )
            git_dirty = bool(state.stdout)

        stage = "worker"
        output = output.resolve()
        output.mkdir(parents=True, exist_ok=False)
        (output / "config.json").write_bytes(raw_config)
        _write_json(output / "worker-request.json", {
            **settings_paths, "threads": threads, "generators": generators, "seeds": seeds,
            "inputs": [str(path.resolve()) for path in inputs], "git_commit": git_commit,
            "git_dirty": git_dirty, "split_reference": split,
        })
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        env["PYTHONUTF8"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
        env.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
        log_path = output / "worker.log"
        with log_path.open("wb") as stream:
            result = subprocess.run(
                [str(executable), "-u", "-m", "hapticgpt.sound2hap_worker", str(output)],
                env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout, check=False,
            )
        if result.returncode:
            detail = (output / "failure.json").read_text(encoding="utf-8").strip() if (
                output / "failure.json"
            ).exists() else "worker exited without a structured result"
            raise ValueError(f"exit {result.returncode}: {detail}; see {log_path}")
        summary = json.loads((output / "worker-result.json").read_text(encoding="utf-8"))
        if summary["status"] != "complete" or len(summary["requests"]) != len(inputs):
            raise ValueError(f"incomplete worker result; see {log_path}")
        _write_json(output / ".run.json.tmp", {
            **summary, "wall_time_s": time.perf_counter() - start,
        })
        (output / ".run.json.tmp").replace(output / "run.json")
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as error:
        raise StageError(f"{stage} [config={config_path}, output={output}]: {error}") from error

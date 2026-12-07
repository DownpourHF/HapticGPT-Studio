"""Phase 5 CLI for frozen HapticGen, Text Replay, and development baselines."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from .contracts import Request
from .pipeline import StageError, _source_commit, _write_json


def text_request(text, duration, seeds, signature):
    if (type(text) is not str or len(text) > 512 or not text.isascii()
            or any(not 32 <= ord(char) <= 126 for char in text)
            or not any("a" <= char.lower() <= "z" for char in text)):
        raise ValueError("use 1–512 printable ASCII characters, including an English letter")
    if type(duration) not in (float, int) or not 1 <= duration <= 5:
        raise ValueError("duration must be in [1, 5] seconds")
    if len(set(seeds)) != len(seeds) or any(type(seed) is not int for seed in seeds):
        raise ValueError("seeds must be distinct integers")
    identity = hashlib.sha256(json.dumps([text, float(duration), signature], sort_keys=True).encode()).hexdigest()
    request = Request(f"text-hapticgen/{identity}", "text", tuple(seeds), duration, text=text)
    return {"id": request.request_id, "text": request.text, "duration_s": request.duration_s, "seeds": seeds}


def sampling_config(sampling):
    if set(sampling) != {"use_sampling", "top_k", "top_p", "temperature", "cfg_coef", "two_step_cfg", "extend_stride"}:
        raise ValueError("provide all seven supported sampling parameters")
    for key in ("use_sampling", "two_step_cfg"):
        if type(sampling[key]) is not bool:
            raise ValueError(f"{key} must be Boolean")
    if type(sampling["top_k"]) is not int or not 0 <= sampling["top_k"] <= 250:
        raise ValueError("top_k must be an integer in [0, 250]")
    for key, lo, hi in (("top_p", 0, 1), ("temperature", 0.01, 4), ("cfg_coef", 0, 10), ("extend_stride", 0.1, 2)):
        if type(sampling[key]) not in (float, int) or not math.isfinite(sampling[key]) or not lo <= sampling[key] <= hi:
            raise ValueError(f"{key} must be in [{lo}, {hi}]")
    return sampling


def generate(specs, config, lock_path, output, *, target_unique=None):
    start = time.perf_counter()
    raw_config = config.read_bytes()
    settings = json.loads(raw_config)
    sampling = sampling_config(settings["sampling"])
    paths = {key: (config.parent / settings[key]).resolve() for key in ("worker_python", "upstream", "weights", "t5")}
    threads, timeout = settings["threads"], settings["timeout_seconds"]
    if type(threads) is not int or not 1 <= threads <= 32 or type(timeout) is not int or timeout < 1:
        raise ValueError("threads must be an integer in [1, 32] and timeout a positive integer")
    lock_path = lock_path.resolve()
    lock = json.loads(lock_path.read_bytes())
    signature = {key: lock[key] for key in ("source_revision", "weight_revision", "t5_revision")}
    signature["sampling"] = sampling
    signature["threads"] = threads
    if not isinstance(specs, list) or not 1 <= len(specs) <= 64:
        raise ValueError("batch must contain 1–64 requests")
    requests = [text_request(row["text"], row.get("duration_s", 2), row["seeds"], signature) for row in specs]
    if target_unique is not None:
        if type(target_unique) is not int or not 1 <= target_unique <= min(len(row["seeds"]) for row in requests):
            raise ValueError("unique target must be within the finite seed budget")
        for request in requests:
            request["target_unique"] = target_unique
    executable = paths.pop("worker_python")
    if not executable.is_file():
        raise ValueError(f"missing Worker interpreter: {executable}")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_bytes(raw_config)
    (output / "resource-lock.json").write_bytes(lock_path.read_bytes())
    lock_path = output / "resource-lock.json"
    job = {key: str(path) for key, path in paths.items()}
    job.update(lock_path=str(lock_path), requests=requests, threads=threads, sampling=sampling)
    source = Path(__file__).resolve().parents[2]
    commit = _source_commit()
    git_status = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True) if commit else None
    env = dict(os.environ, PYTHONPATH=str(source / "src"), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    log = output / "worker.log"
    job["launch_time"] = time.time()
    _write_json(output / "worker-request.json", job)
    try:
        with log.open("wb") as stream:
            result = subprocess.run([str(executable), "-u", "-m", "hapticgpt.hapticgen_worker", str(output)],
                                    env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as error:
        _write_json(output / "failure.json", {"stage": "worker_subprocess", "error": str(error)})
        raise StageError(f"worker_subprocess [{output}]: {error}; see {log}") from error
    worker_result = output / "worker-result.json"
    if worker_result.is_file():
        summary = json.loads(worker_result.read_bytes())
        if len(summary["requests"]) != len(requests) or (result.returncode == 0) != (summary["status"] == "complete"):
            raise StageError(f"incomplete or inconsistent worker result [{output}]; see {log}")
        _write_json(output / ".run.tmp", {**summary, "git_commit": commit, "git_status_porcelain": git_status,
                                         "config_sha256": hashlib.sha256(raw_config).hexdigest(),
                                         "resource_lock_sha256": hashlib.sha256(lock_path.read_bytes()).hexdigest(),
                                         "end_to_end_s": time.perf_counter() - start})
        (output / ".run.tmp").replace(output / "run.json")
    if result.returncode:
        failure = output / "failure.json"
        if not failure.exists() and not worker_result.exists():
            _write_json(failure, {"stage": "worker_subprocess", "error": f"exit {result.returncode} without worker result"})
        detail = failure.read_text(encoding="utf-8").strip() if failure.exists() else "one or more candidate failures"
        raise StageError(f"worker exit {result.returncode} [{output}]: {detail}; see {log}")
    if not worker_result.exists():
        raise StageError(f"worker returned no result [{output}]; see {log}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m hapticgpt.text_cli")
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="generate unrated candidates with offline HapticGen")
    source = gen.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", action="append")
    source.add_argument("--batch", type=Path)
    gen.add_argument("--seed", action="append", type=int)
    gen.add_argument("--duration-s", type=float)
    gen.add_argument("--config", type=Path, required=True)
    gen.add_argument("--lock", type=Path)
    replay = sub.add_parser("replay", help="export a frozen development prompt without reading labels")
    replay.add_argument("--split", choices=("train", "validation"), required=True)
    replay.add_argument("--request-id", required=True)
    baseline = sub.add_parser("baseline", help="fit on text train and evaluate text validation")
    baseline.add_argument("--config", type=Path, required=True)
    for command in (replay, baseline):
        command.add_argument("--frozen", type=Path, required=True)
        command.add_argument("--raw-root", type=Path, required=True)
        command.add_argument("--split-lock", type=Path, required=True)
    for command in (gen, replay, baseline):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            if args.batch and (args.seed is not None or args.duration_s is not None):
                parser.error("--batch supplies its own seeds and durations")
            specs = json.loads(args.batch.read_bytes()) if args.batch else [
                {"text": prompt, "duration_s": 2 if args.duration_s is None else args.duration_s,
                 "seeds": args.seed or [11, 23, 47]} for prompt in args.text
            ]
            generate(specs, args.config, args.lock or args.config.with_name("hapticgen-lock.json"), args.output)
        elif args.command == "replay":
            from .text_replay import export_replay

            export_replay(args)
        else:
            from .text_baselines import run

            run(args)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        print(f"{args.command} [output={args.output}]: {error}", file=sys.stderr)
        return 1
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())

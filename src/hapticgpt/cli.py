import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from .audio_generation import GENERATORS, generate_audio_batch
from .contracts import Request
from .generators import MockGenerator
from .pipeline import StageError, generate_run
from .reward import MockEvaluator
from .signals import decode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hapticgpt")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="generate synthetic or unrated audio candidates")
    inputs = generate.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--audio", type=Path, action="append", help="WAV input; repeat for a real batch")
    inputs.add_argument("--text")
    generate.add_argument("--backend", choices=("mock", "sound2hap"), required=True)
    generate.add_argument("--config", type=Path, help="Sound2Hap worker configuration")
    generate.add_argument("--generator", action="append", choices=GENERATORS, help="repeat to select adapters")
    generate.add_argument("--seed", action="append", type=int, help="repeat for seed regression; Sound2Hap defaults to 11")
    generate.add_argument("--duration-s", type=float, help="text duration in seconds (default: 2)")
    generate.add_argument("--top-k", type=int, help="Phase 0 mock selection size (default: 1)")
    generate.add_argument("--output", type=Path, required=True, help="new run directory")
    audit = commands.add_parser("audit-data", help="import and audit fixed public data")
    audit.add_argument("--config", type=Path, required=True)
    audit.add_argument("--raw-root", type=Path, required=True)
    freeze = commands.add_parser("make-splits", help="freeze audited groups and split manifests")
    freeze.add_argument("--audit", type=Path, required=True)
    freeze.add_argument("--review", type=Path)
    pairs = commands.add_parser("make-pairs", help="derive same-condition pairs after split freeze")
    pairs.add_argument("--max-pairs", type=int, default=32)
    replay = commands.add_parser("replay", help="export the four frozen Sound2Hap candidates")
    replay.add_argument("--raw-root", type=Path, required=True)
    replay.add_argument("--request-id", required=True)
    for command in (pairs, replay):
        command.add_argument("--frozen", type=Path, required=True)
        command.add_argument("--split", choices=("train", "validation") if command is pairs
                             else ("train", "validation", "test"), required=True)
    for command in (audit, freeze, pairs, replay):
        command.add_argument("--output", type=Path, required=True, help="new output directory")
    train = commands.add_parser("train-reward", help="train and validate on Phase 3 authorized Replay partitions")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--frozen", type=Path, required=True)
    train.add_argument("--lock", type=Path, required=True)
    train.add_argument("--raw-root", type=Path, required=True)
    train.add_argument("--cache", type=Path)
    plan = train.add_mutually_exclusive_group(required=True)
    plan.add_argument("--suite")
    plan.add_argument("--experiment")
    train.add_argument("--seed", action="append", type=int)
    score = commands.add_parser("score-audio", help="exploratory scoring of unlabeled waveform candidates")
    score.add_argument("--audio", type=Path, required=True)
    score.add_argument("--candidate", type=Path, action="append", required=True)
    score.add_argument("--checkpoint", type=Path, action="append", required=True)
    score.add_argument("--checkpoint-sha256", action="append", required=True)
    generate_v1 = commands.add_parser("generate-v1", help="generate, score, rank and export real audio candidates")
    generate_v1.add_argument("--audio", type=Path, required=True)
    generate_v1.add_argument("--config", type=Path, required=True, help="isolated CPU generator configuration")
    generate_v1.add_argument("--seed", type=int, action="append", help="defaults to one run per generator")
    predict = commands.add_parser("predict-audio", help="produce frozen Replay predictions without reading labels")
    predict.add_argument("--raw-root", type=Path, required=True)
    predict.add_argument("--cache", type=Path)
    evaluate = commands.add_parser("evaluate-audio", help="evaluate fixed predictions with separately authorized labels")
    evaluate.add_argument("--predictions", type=Path, required=True)
    evaluate.add_argument("--predictions-sha256", required=True)
    evaluate.add_argument("--approval", type=Path, help="Phase 4B approval binding the test predictions and freeze")
    for command in (predict, evaluate):
        command.add_argument("--frozen", type=Path, required=True)
        command.add_argument("--split", choices=("validation", "test"), required=True)
    for command in (generate_v1, predict, evaluate):
        command.add_argument("--freeze", type=Path, required=True)
    for command in (generate_v1, predict):
        command.add_argument("--checkpoint-root", type=Path, required=True)
    for command in (train, score, generate_v1, predict):
        command.add_argument("--device", choices=("cpu", "cuda"), required=True)
    for command in (train, score, generate_v1, predict, evaluate):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command in ("train-reward", "score-audio", "generate-v1", "predict-audio", "evaluate-audio"):
        return _run_reward(args)
    if args.command != "generate":
        return _run_phase1(args)

    if args.backend == "sound2hap":
        if not args.audio or not args.config or args.duration_s is not None or args.top_k is not None:
            parser.error("sound2hap requires --audio and --config; duration comes from WAV and no ranking is performed")
        try:
            generate_audio_batch(args.audio, args.seed or [11], args.generator or list(GENERATORS), args.config, args.output)
        except StageError as error:
            print(error, file=sys.stderr)
            return 1
        print(args.output / "run.json")
        return 0
    if args.seed is None:
        parser.error("mock requires --seed")
    if args.config is not None or args.generator is not None or args.audio and len(args.audio) != 1:
        parser.error("mock supports one input and does not use a worker configuration or adapter list")
    args.audio = args.audio[0] if args.audio else None
    if args.top_k is None:
        args.top_k = 1

    resource = str(args.audio) if args.audio is not None else "--text"
    try:
        if args.audio is not None and args.duration_s is not None:
            raise ValueError("--duration-s applies to text only; audio uses its actual frame count")
        audio = decode(args.audio) if args.audio is not None else None
        task = "audio" if audio is not None else "text"
        duration = audio.n_frames / audio.sample_rate_hz if audio else args.duration_s
        if duration is None:
            duration = 2.0
        condition = audio.raw_sha256 if audio else args.text
        identity = json.dumps([task, condition, duration, args.seed], ensure_ascii=True)
        request_id = f"{task}-{hashlib.sha256(identity.encode('ascii')).hexdigest()[:16]}"
        request = Request(request_id, task, tuple(args.seed), duration, audio=audio, text=args.text)
        if not 1 <= args.top_k <= request.candidate_count:
            raise ValueError("--top-k must be between 1 and the number of seeds")
    except (OSError, ValueError) as error:
        print(f"input [{resource}; seeds={args.seed}; duration_s={args.duration_s}]: {error}", file=sys.stderr)
        return 2

    try:
        generate_run(request, MockGenerator(), MockEvaluator(), args.output, args.top_k)
    except StageError as error:
        print(f"{error} (backend={args.backend}, seeds={args.seed}, duration_s={duration})", file=sys.stderr)
        return 1
    print(args.output / "run.json")
    return 0


def _run_phase1(args: argparse.Namespace) -> int:
    from .datasets import audit_data
    from .replay import make_pairs, replay
    from .splits import freeze_splits

    try:
        match args.command:
            case "audit-data":
                audit_data(args.config, args.raw_root, args.output)
            case "make-splits":
                freeze_splits(args.audit, args.output, args.review)
            case "make-pairs":
                make_pairs(args.frozen, args.split, args.output, args.max_pairs)
            case "replay":
                replay(args.frozen, args.raw_root, args.split, args.request_id, args.output)
    except (ImportError, KeyError, OSError, ValueError) as error:
        params = ", ".join(f"{key}={value}" for key, value in vars(args).items() if key != "command")
        print(f"{args.command} [{params}]: {error}", file=sys.stderr)
        return 1
    print(args.output)
    return 0


def _run_reward(args: argparse.Namespace) -> int:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        match args.command:
            case "train-reward":
                from .audio_reward.train import run
            case "score-audio":
                from .audio_reward.inference import run
            case "generate-v1":
                from .audio_reward.generation import run
            case "predict-audio":
                from .audio_reward.evaluation import predict as run
            case "evaluate-audio":
                from .audio_reward.evaluation import evaluate_frozen as run
        run(args)
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        params = ", ".join(f"{key}={value}" for key, value in vars(args).items() if key != "command")
        print(f"{args.command} [{params}]: {error}", file=sys.stderr)
        return 1
    print(args.output)
    return 0

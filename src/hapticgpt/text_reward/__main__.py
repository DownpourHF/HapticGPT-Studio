"""Phase 6 CLI. Formal test access has no entry point in this release."""
import argparse
import os
from pathlib import Path
import sys


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    train = subs.add_parser("train")
    for name, default in (("config", "configs/reward/phase6.json"), ("frozen", "data/splits/phase1"),
                          ("split-lock", "configs/data/phase1-lock.json"), ("raw-root", "data/raw"),
                          ("cache", "cache/phase6"), ("audio-freeze", "configs/evaluation/audio-v1-frozen.json")):
        train.add_argument(f"--{name}", type=Path, default=Path(default))
    train.add_argument("--experiment", action="append")
    train.add_argument("--seed", type=int, action="append", choices=(11, 23, 47))
    train.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    train.add_argument("--output", type=Path, required=True)
    diagnostic = subs.add_parser("diagnose")
    diagnostic.add_argument("--run", type=Path, required=True)
    diagnostic.add_argument("--baseline", type=Path, default=Path("runs/phase5-baseline-final"))
    diagnostic.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    diagnostic.add_argument("--output", type=Path, required=True)
    for name in ("generate", "score"):
        command = subs.add_parser(name)
        command.add_argument("--model", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        if name == "generate":
            command.add_argument("--text", required=True)
            command.add_argument("--duration", type=float, default=2)
            command.add_argument("--config", type=Path, default=Path("configs/models/hapticgen-cpu.json"))
            command.add_argument("--lock", type=Path, default=Path("configs/models/hapticgen-lock.json"))
        else:
            command.add_argument("--generation", type=Path, required=True)
    smoke = subs.add_parser("smoke")
    smoke.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    smoke.add_argument("--output", type=Path, required=True)
    prediction = subs.add_parser("predict-validation")
    prediction.add_argument("--freeze", type=Path, required=True)
    prediction.add_argument("--output", type=Path, required=True)
    evaluation = subs.add_parser("evaluate-validation")
    evaluation.add_argument("--freeze", type=Path, required=True)
    evaluation.add_argument("--prediction", type=Path, required=True)
    evaluation.add_argument("--sha256", required=True)
    evaluation.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "train":
            from .train import suite
            suite(args)
        elif args.command == "smoke":
            from .smoke import run
            run(args.device, args.output)
        elif args.command == "diagnose":
            from .diagnostics import run
            run(args)
        elif args.command == "evaluate-validation":
            from .formal import validate_prediction
            validate_prediction(args)
        elif args.command == "predict-validation":
            from .formal import prepare_prediction
            prepare_prediction(args)
        else:
            from .inference import run
            return run(args)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Phase 6 {args.command}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

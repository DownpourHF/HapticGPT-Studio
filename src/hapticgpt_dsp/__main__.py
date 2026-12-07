"""Execute a JSON recipe from a trusted local shell."""
import argparse
import json
from pathlib import Path

from . import Signal, execute_recipe, load_recipe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("recipe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--input", action="append", default=[], metavar="NAME=WAV")
    args = parser.parse_args()
    try:
        paths = dict(item.split("=", 1) for item in args.input)
        inputs = {id: Signal.from_wav(id, Path(path)) for id, path in paths.items()}
        result = execute_recipe(load_recipe(args.recipe), inputs)
        print(json.dumps({"status": "ok", "id": result.signal.id,
                          "wav_sha256": result.export(args.output), "history": result.history}))
        return 0
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(json.dumps({"status": "failed", "error": {"code": type(error).__name__, "detail": str(error)}}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Prepare the GPU-only source copy after verifying the frozen CPU tree."""
import argparse
from hashlib import sha256
import json
import shutil
import subprocess
from pathlib import Path

from hapticgpt.hapticgen_adapter import sha_file


ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "patches/hapticgen-phase9a-native-attention.patch"
CHANGED = "audiocraft/modules/transformer.py"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    args = parser.parse_args()
    lock = json.loads((ROOT / "configs/models/hapticgen-lock.json").read_bytes())
    for name, expected in lock["upstream"].items():
        if sha_file(args.source / name) != expected:
            raise ValueError(f"frozen source mismatch: {name}")
    shutil.copytree(args.source, args.output, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    target = args.output.resolve().relative_to(ROOT)
    patch_data = PATCH.read_bytes().replace(b"\r\n", b"\n")
    subprocess.run(["git", "apply", "--ignore-space-change", "--whitespace=nowarn", f"--directory={target.as_posix()}",
                    "-"], cwd=ROOT, input=patch_data, check=True)
    for name, expected in lock["upstream"].items():
        actual = sha_file(args.output / name)
        if name != CHANGED and actual != expected:
            raise ValueError(f"unexpected source change: {name}")
    patched = sha_file(args.output / CHANGED)
    if patched == lock["upstream"][CHANGED]:
        raise ValueError("the GPU compatibility patch made no change")
    lock["upstream"][CHANGED] = patched
    lock["phase9a_patch_sha256"] = sha256(patch_data).hexdigest()
    with args.lock.open("x", encoding="utf-8") as stream:
        json.dump(lock, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()

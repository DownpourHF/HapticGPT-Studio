"""Resume the two large pinned downloads with individually validated HTTP ranges."""
import argparse
import hashlib
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SOURCES = {
    "hapticgen": (
        "HapticGen/HapticGen-Weights/resolve/2a01d19f038c02da8cb6c69fb92d304d2ef35668/state_dict.bin",
        "hapticgen/state_dict.bin", 3678456714, "1a596ec4a8e4717ef75aa96ebc5c2bd4a1b1dc7963387d6a521d1f47105cfa24",
    ),
    "t5": (
        "google-t5/t5-large/resolve/150ebc2c4b72291e770f58e6057481c8d2ed331a/model.safetensors",
        "t5-large/model.safetensors", 2950736730, "bb566a699a6939ffa2ac2fa7eb26fd02b13d4d14956186d7af1e46ce19c67d32",
    ),
}


def download(model, jobs):
    link, file, size, expected = SOURCES[model]
    target = Path("weights") / file
    if target.exists():
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch: {target}")
        return
    parts = target.parent / "ranges"
    parts.mkdir(parents=True, exist_ok=True)
    chunk_size = 32 * 1024 * 1024
    starts = range(0, size, chunk_size)

    def get(start):
        end = min(start + chunk_size, size) - 1
        part = parts / f"{start:012d}.part"
        headers = part.with_suffix(".headers")
        if not (part.exists() and part.stat().st_size == end - start + 1 and headers.exists()
                and f"content-range: bytes {start}-{end}/{size}" in headers.read_text().lower()):
            subprocess.run(["curl.exe", "-fsSL", "--retry", "3", "--retry-all-errors", "--max-time", "150",
                            "--range", f"{start}-{end}", "-D", str(headers), "-o", str(part),
                            f"https://huggingface.co/{link}?download=true&phase1_range={start}"], check=True)
            ranges = re.findall(r"^content-range: (.+)$", headers.read_text(), re.IGNORECASE | re.MULTILINE)
            if ranges[-1:] != [f"bytes {start}-{end}/{size}"] or part.stat().st_size != end - start + 1:
                raise ValueError(f"unexpected HTTP range at {model}/{start}: {ranges}")
        return part

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for index, _ in enumerate(pool.map(get, starts), 1):
            if index % 10 == 0:
                print(f"{model} {index}/{len(starts)} verified ranges", flush=True)
    assembled = target.with_suffix(target.suffix + ".assembled.part")
    with assembled.open("wb") as stream:
        for start in starts:
            with (parts / f"{start:012d}.part").open("rb") as part:
                shutil.copyfileobj(part, stream)
    with assembled.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {assembled}")
    assembled.replace(target)
    print(f"{target} {expected}", flush=True)
    for start in starts:
        (parts / f"{start:012d}.part").unlink()
        (parts / f"{start:012d}.headers").unlink()
    parts.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=SOURCES)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    download(args.model, args.jobs)

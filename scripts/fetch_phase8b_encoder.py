"""Fetch only the two Phase 8B locked MiniLM files and verify before publishing."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from hapticgpt_v3.embeddings import MODEL_FILES, MODEL_REPOSITORY, MODEL_REVISION
from hapticgpt_v3.library import digest_file


def fetch(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    for remote, (size, sha256) in MODEL_FILES.items():
        name = Path(remote).name
        final = root / name
        if final.exists():
            if final.stat().st_size != size or digest_file(final) != sha256:
                raise ValueError(f"existing encoder file fails lock: {name}")
            continue
        url = f"https://huggingface.co/{MODEL_REPOSITORY}/resolve/{MODEL_REVISION}/{remote}?download=true"
        with TemporaryDirectory(prefix=".download-", dir=root) as temporary:
            staged = Path(temporary) / name
            with urlopen(url, timeout=90) as source, staged.open("xb") as destination:
                remaining = size
                while chunk := source.read(min(1024 * 1024, remaining + 1)):
                    remaining -= len(chunk)
                    if remaining < 0:
                        raise ValueError(f"download exceeds locked size: {name}")
                    destination.write(chunk)
            if remaining or digest_file(staged) != sha256:
                raise ValueError(f"download fails locked identity: {name}")
            if os.name == "nt":
                staged.rename(final)
            else:
                final.hardlink_to(staged)
        print(f"Verified {name}: {size} bytes, {sha256}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    fetch(parser.parse_args().output)

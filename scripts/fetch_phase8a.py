"""Fetch only the pinned inputs for the Phase 8A course-local smoke."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen


REVISION = "d5e2bf428649d9783c78246bd2707e5134715841"
REPO = "https://huggingface.co/datasets/GuiminHu/HapticCap"
PREFIX_BYTES = 192 * 1024 * 1024
PROBE_IDS = (198, 201, 202, 203, 205, 209, 210, 211, 212)


def fetch(url: str, output: Path, limit: int, *, prefix: bool = False) -> int:
    headers = {"Range": f"bytes=0-{limit - 1}"} if prefix else {}
    temp = output.with_suffix(output.suffix + ".part")
    with urlopen(Request(url, headers=headers), timeout=30) as stream:
        if prefix and (stream.status != 206 or not stream.headers.get("Content-Range", "").startswith(f"bytes 0-{limit - 1}/")):
            raise ValueError("server did not return the requested bounded Pickle prefix")
        total = 0
        with temp.open("wb") as target:
            while chunk := stream.read(1024 * 1024):
                total += len(chunk)
                if total > limit:
                    raise ValueError(f"download exceeded byte cap for {output.name}")
                target.write(chunk)
        if prefix and total != limit:
            raise ValueError(f"truncated byte range for {output.name}")
    temp.replace(output)
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    for directory in ("waves", "mapping-probe"):
        (root / directory).mkdir()
    metadata = root / "hf.json"
    fetch(f"https://huggingface.co/api/datasets/GuiminHu/HapticCap/revision/{REVISION}?blobs=true",
          metadata, 2_000_000)
    catalog = {entry["rfilename"]: entry for entry in json.loads(metadata.read_bytes())["siblings"]}
    base = f"{REPO}/resolve/{REVISION}"
    for name in ("signal_map_5.1.json", "group_user_5.1.json"):
        fetch(f"{base}/json/{name}", root / f"hf_{name}", catalog[f"json/{name}"]["size"])

    def fetch_wave(signal: int) -> int:
        name = f"F{signal}_loop.wav"
        directory = "waves" if signal <= 40 else "mapping-probe"
        remote = f"haptic_signals/{name}"
        return fetch(f"{base}/{remote}", root / directory / name, catalog[remote]["size"])

    with ThreadPoolExecutor(max_workers=6) as pool:
        waves_bytes = sum(pool.map(fetch_wave, (*range(1, 41), *PROBE_IDS)))
    fetch(f"{base}/filter_raw_train_5_1.pkl?download=true", root / "train-pair-prefix-local.bin",
          PREFIX_BYTES, prefix=True)
    print(json.dumps({"revision": REVISION, "wav_bytes": waves_bytes, "prefix_bytes": PREFIX_BYTES}))


if __name__ == "__main__":
    main()

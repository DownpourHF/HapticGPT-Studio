"""Acquire the configured public data revisions after download approval."""
import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from zipfile import ZipFile


def fetch(url, path, identify):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and identify(path):
        return
    if path.exists():
        raise ValueError(f"existing data fails identity check: {path}")
    part = path.with_suffix(path.suffix + ".part")
    subprocess.run(
        ["curl.exe", "-fsSL", "--retry", "3", "--retry-all-errors",
         "--connect-timeout", "20", "--max-time", "1200", "-o", str(part), url],
        check=True,
    )
    if not identify(part):
        raise ValueError(f"upstream identity mismatch: {path}")
    part.replace(path)


def content_id(path, git_blob=False):
    payload = path.read_bytes()
    if git_blob:
        return hashlib.sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest()
    return hashlib.sha256(payload).hexdigest()


def pages(url):
    for _ in range(100):
        response = subprocess.check_output(["curl.exe", "-fsSL", "--retry", "3", "-i", url])
        header, _, body = response.rpartition(b"\r\n\r\n")
        yield from json.loads(body)
        for line in header.decode("latin1").splitlines():
            if line.lower().startswith("link:") and 'rel="next"' in line:
                url = line.split("<", 1)[1].split(">", 1)[0]
                break
        else:
            return
    raise ValueError("Hugging Face inventory exceeded 100 pages")


def sound_data(source, root, jobs):
    repo, rev = source["repository"], source["revision"]
    base = f"https://huggingface.co/datasets/{repo}"
    files = sorted(
        (entry for directory in ("", "audio1000", "vibration4000")
         for entry in pages(f"https://huggingface.co/api/datasets/{repo}/tree/{rev}/{directory}?limit=1000")
         if entry["type"] == "file"), key=lambda entry: entry["path"],
    )
    if len({entry["path"] for entry in files}) != 5005:
        raise ValueError(f"expected 5005 unique upstream files, saw {len(files)}")

    def get(entry):
        name = entry["path"]
        lfs = entry.get("lfs")
        expected = lfs["oid"] if lfs else entry["oid"]
        fetch(f"{base}/resolve/{rev}/{quote(name)}", root / name,
              lambda path: content_id(path, git_blob=not lfs) == expected)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for index, _ in enumerate(pool.map(get, files), 1):
            if index % 250 == 0:
                print(f"Sound2Hap verified {index}/{len(files)}", flush=True)


def text_data(source, root):
    repo, rev = source["repository"], source["revision"]
    raw = subprocess.check_output([
        "curl.exe", "-fsSL", "--retry", "3",
        f"https://api.github.com/repos/{repo}/git/trees/{rev}?recursive=1",
    ])
    tree = json.loads(raw)
    if tree.get("truncated"):
        raise ValueError("GitHub inventory is truncated")
    entries = {entry["path"]: entry["sha"] for entry in tree["tree"] if entry["type"] == "blob"}
    archive = root.parent / f"hapticgen-{rev}.zip"

    def complete(path):
        with ZipFile(path) as bundle:
            return all(f"{root.name}/{name}" in bundle.NameToInfo for name in entries)

    fetch(f"https://codeload.github.com/{repo}/zip/{rev}", archive, complete)
    with ZipFile(archive) as bundle:
        for name, expected in sorted(entries.items()):
            path = root / name
            if path.exists() and content_id(path, git_blob=True) == expected:
                continue
            if path.exists():
                raise ValueError(f"existing data fails identity check: {path}")
            payload = bundle.read(f"{root.name}/{name}")
            actual = hashlib.sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest()
            if actual != expected:
                raise ValueError(f"GitHub archive content does not match the pinned tree: {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as output:
                output.write(payload)
    with archive.open("rb") as source_file:
        print(f"HapticGen ZIP SHA-256 {hashlib.file_digest(source_file, 'sha256').hexdigest()}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/data/phase1.json"))
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--dataset", choices=("sound2hap", "esc50", "hapticgen"), required=True)
    parser.add_argument("--jobs", type=int, default=16)
    args = parser.parse_args()
    source = json.loads(args.config.read_text(encoding="utf-8-sig"))[args.dataset]
    root = args.root / source["directory"]
    if args.dataset == "sound2hap":
        sound_data(source, root, args.jobs)
    elif args.dataset == "hapticgen":
        text_data(source, root)
    else:
        repo, rev = source["repository"], source["revision"]
        fetch(f"https://raw.githubusercontent.com/{repo}/{rev}/meta/esc50.csv",
              root / "meta/esc50.csv", lambda path: content_id(path) == source["metadata_sha256"])


if __name__ == "__main__":
    main()

"""Report release audit findings by location. Never print matched values."""

import argparse
from collections import Counter
from hashlib import file_digest
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    "credential pattern": re.compile(
        rb"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----|"
        rb"\b(?:sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{24,}|gh[pousr]_[A-Za-z0-9]{30,}|"
        rb"github_pat_[A-Za-z0-9_]{25,}|AKIA[A-Z0-9]{16}|hf_[a-zA-Z0-9]{25,}|"
        rb"xox[baprs]-[A-Za-z0-9-]{16,}|AIza[A-Za-z0-9_-]{35})\b|"
        rb"https?://[^\s/@:]+:[^\s/@]+@", re.I),
    "credential assignment (triage)": re.compile(
        rb"(?im)^[ \t]*[\"']?(?:[^\s\"':=]*(?:api[_-]?key|token|password|client[_-]?secret))"
        rb"[\"']?[ \t]*[:=][ \t]*[\"']?([a-z0-9+/_=-]{16,})[\"']?[ \t]*(?:[,#].*)?$"),
    "machine path (triage)": re.compile(
        rb"(?i)(?<![a-z0-9_:])(?:[a-z]:[/\\]+[a-z0-9_ .-]+[/\\]+[a-z0-9_.-]+"
        rb"|/(?:Users|home|mnt/[a-z])/[a-z0-9_.-]+/)"),
    "personal identifier (triage)": re.compile(rb"(?i)(?<![a-z0-9_.-])(?:[a-z0-9_.+-]+@[a-z0-9.-]+\.[a-z]{2,}|225\d{6})(?![a-z0-9_.-])"),
}
PRIVATE = re.compile(r"(?i)(?:^|/)(?:\.env(?:\.(?!example$)[^/]+)?|\.venv[^/]*|node_modules|"
                     r"third_party|credentials\.json|secrets\.json|review)(?:/|$)|"
                     r"\.(?:pem|key|pfx|p12|pt|pth|th|bin|ckpt|safetensors|onnx|npz|wav|mp[34]|flac|zip)$")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def local_secret_fingerprints():
    values = set()
    for source in ROOT.glob(".env*"):
        if not source.is_file() or source.name == ".env.example":
            continue
        for key, sep, value in (line.partition(b"=") for line in source.read_bytes().splitlines()):
            secret = value.strip().strip(b"\"'")
            if sep and re.search(rb"KEY|TOKEN|PASSWORD|SECRET", key, re.I) and len(secret) >= 12:
                values.add(secret)
    return values


def findings(name, data, private_values, *, audit_script=False):
    if PRIVATE.search(name):
        yield "excluded file class", 0
    if len(data) >= 1024 * 1024:
        yield "blob >= 1 MiB", 0
    if any(secret in data for secret in private_values):
        yield "matches a local credential", 0
    if b"\x00" in data or audit_script:
        return
    for kind, pattern in PATTERNS.items():
        for line_no in sorted({data.count(b"\n", 0, match.start()) + 1 for match in pattern.finditer(data)}):
            yield kind, line_no


def files():
    for raw in git("ls-files", "-z", "--cached", "--others", "--exclude-standard").split(b"\x00"):
        if raw:
            name = raw.decode("utf-8")
            file = ROOT / name
            if file.is_file():
                yield name, file.read_bytes(), "worktree"


def history():
    objects = git("rev-list", "--all", "--objects")
    with subprocess.Popen(["git", "cat-file", "--batch"], cwd=ROOT, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as process:
        for row in objects.splitlines():
            oid, _, raw_path = row.partition(b" ")
            process.stdin.write(oid + b"\n")
            process.stdin.flush()
            _, kind, size = process.stdout.readline().split()
            data = process.stdout.read(int(size))
            process.stdout.read(1)
            if kind in {b"blob", b"commit", b"tag"}:
                name = raw_path.decode("utf-8", errors="replace") or kind.decode()
                yield name, data, oid.decode()[:12]
        process.stdin.close()
        if process.wait():
            raise RuntimeError("git cat-file failed")


def archive(path):
    with ZipFile(path) as package:
        if package.testzip():
            raise ValueError("ZIP CRC check failed")
        for entry in package.infolist():
            yield entry.filename, package.read(entry), "ZIP"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--history", action="store_true")
    source.add_argument("--worktree", action="store_true")
    source.add_argument("--zip", type=Path)
    args = parser.parse_args()
    private_values = local_secret_fingerprints()
    totals = Counter()
    count = 0
    largest = 0
    stream = history() if args.history else files() if args.worktree else archive(args.zip)
    for name, data, identity in stream:
        count += 1
        largest = max(largest, len(data))
        for kind, line in findings(name, data, private_values, audit_script=name == "scripts/audit_team_preview.py"):
            totals[kind] += 1
            print(f"{kind}\t{identity}\t{name}\t{line}")
    print(f"Scanned {count} entries. Largest {largest} bytes. Finding counts {dict(totals)}.")
    if args.zip:
        with args.zip.open("rb") as stream:
            print(f"ZIP SHA-256 {file_digest(stream, 'sha256').hexdigest()}")
    return int(bool(totals["matches a local credential"] or totals["credential pattern"]))


if __name__ == "__main__":
    raise SystemExit(main())

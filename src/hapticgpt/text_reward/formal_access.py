"""Per-process fail-closed Python file-open policy for formal text Replay."""

from collections import Counter
from pathlib import Path
import os
import sys
import sysconfig


class FileAudit:
    def __init__(self, output):
        self.root = Path.cwd().resolve()
        self.output = output
        self.reads = {}
        self.writes = set()
        self.events = Counter()
        self.active = False
        self.runtime_code = tuple(Path(sysconfig.get_path(name)).resolve() for name in ("stdlib", "platlib"))

    def allow(self, paths, role):
        for path in paths:
            path = Path(path)
            resolved = path.resolve()
            if resolved != path.absolute():
                raise ValueError(f"redirected {role} resource: {path}")
            if resolved.stat().st_nlink != 1:
                raise ValueError(f"hard-linked {role} resource: {path}")
            self.reads[resolved] = role

    def allow_outputs(self, names):
        self.writes.update(self.output / name for name in names)

    def display(self, path):
        if path.is_relative_to(self.root):
            return path.relative_to(self.root).as_posix()
        return "<outside-workspace>/" + path.name

    def hook(self, event, args):
        if not self.active or event != "open":
            return
        resource, _, flags = args
        if isinstance(resource, int):
            self.events["denied", "file_descriptor", str(resource)] += 1
            raise PermissionError("formal file access does not accept a preopened descriptor")
        path = Path(os.fsdecode(resource)).resolve()
        writing = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        role = ("output" if path in self.writes else None) if writing else self.reads.get(path)
        if (role is None and not writing and path.suffix in {".py", ".pyc", ".pyd"}
                and any(path.is_relative_to(root) for root in self.runtime_code)):
            role = "runtime_python_code"
        name = self.display(path)
        if role is None:
            self.events["denied", "write" if writing else "read", name] += 1
            raise PermissionError(f"formal file access denied: {name}")
        self.events["write" if writing else "read", role, name] += 1

    def __enter__(self):
        sys.addaudithook(self.hook)
        self.active = True
        return self

    def __exit__(self, *_):
        self.active = False

    def report(self):
        return [{"operation": operation, "role": role, "path": path, "open_attempts": count}
                for (operation, role, path), count in sorted(self.events.items())]


def trusted_file(path, expected, digest):
    observed = digest(path)
    if observed != expected:
        raise ValueError(f"frozen SHA-256 mismatch: {path} (observed {observed})")
    return observed


def evaluation_authorized(receipt, split_id, freeze_sha, prediction_sha):
    if receipt != {
        "operation": "official_text_label_evaluation",
        "partition": "test",
        "split_id": split_id,
        "freeze_sha256": freeze_sha,
        "predictions_sha256": prediction_sha,
        "approved_by": "project_owner",
    }:
        raise ValueError("Phase 7B owner authorization does not bind split, freeze and prediction SHA-256")

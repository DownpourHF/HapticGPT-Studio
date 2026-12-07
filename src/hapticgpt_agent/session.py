"""Private per-session storage with atomic turn publication and a single host lease."""
import json
from pathlib import Path
import re
import sqlite3
from uuid import uuid4

from hapticgpt.signals import write_float_wav
from hapticgpt_dsp import Signal
from hapticgpt_studio.worker import publish

VERSION = "phase9b-session-v1"


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{32}", value):
        raise ValueError("invalid session, turn or attachment ID")
    return value


class Sessions:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.lease = sqlite3.connect(self.root / "host-lock.sqlite", timeout=.1, check_same_thread=False)
        try:
            self.lease.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            self.lease.close()
            raise RuntimeError("another Agent host holds this workspace") from exc
        for path in self.root.glob("*/session.json"):
            if path.parent.name.startswith("."):
                continue
            try:
                state = self.get(path.parent.name)
            except (OSError, ValueError):
                continue
            if state.get("pending"):
                row = state.pop("pending")
                row.update(status="interrupted", error={"stage": "recovery", "detail": "agent host exited before completion"})
                state["turns"].append(row)
                self.save(state)

    def close(self):
        self.lease.close()

    def directory(self, session_id):
        return self.root / identifier(session_id)

    def new(self):
        state = {"schema": VERSION, "session_id": uuid4().hex, "turns": [], "versions": [], "lineage": [],
                 "cursor": -1, "signals": {}, "attachments": {}}
        self.directory(state["session_id"]).mkdir()
        self.save(state)
        return state

    def get(self, session_id):
        path = self.directory(session_id) / "session.json"
        try:
            state = json.loads(path.read_bytes())
        except (ValueError, UnicodeError) as exc:
            raise ValueError("Project file is unreadable. Restore its session.json from a backed-up copy.") from exc
        if not isinstance(state, dict) or state.get("schema") != VERSION or any(
                field not in state for field in ("session_id","versions","turns","signals","attachments","lineage","cursor")):
            raise ValueError("Project schema is unavailable. Restore a compatible copy of session.json.")
        return state

    def save(self, state):
        publish(self.directory(state["session_id"]) / "session.json", state)

    def store_wave(self, state, signal, source, *, reference=None):
        root = self.directory(state["session_id"])
        token = uuid4().hex
        digest = signal.wave.canonical_sha256
        if reference is None or reference.startswith("input/"):
            (root / "signals").mkdir(exist_ok=True)
            path = root / "signals" / (digest + ".wav")
            if not path.exists():
                write_float_wav(path, signal.wave)
            reference = None
        state["signals"][token] = {"canonical_sha256": digest, "source": source, "reference": reference,
                                   "duration_s": signal.wave.n_samples/8000,
                                   "input_id": signal.id, "provenance": signal.provenance if reference is None else None}
        return token

    def resolve(self, state, token, studio):
        record = state["signals"][identifier(token)]
        digest = record["canonical_sha256"]
        reference = record["reference"]
        if reference is None:
            path = self.directory(state["session_id"]) / "signals" / (digest + ".wav")
            restored = Signal.from_wav(record["input_id"], path)
            signal = Signal(restored.id, restored.wave, record["provenance"])
            reference = studio.register_wave(signal)
        else:
            signal = studio.resolve(reference)
        if signal.wave.canonical_sha256 != digest:
            raise ValueError("stored session signal identity differs")
        return reference

    @staticmethod
    def current(state, offset=0):
        cursor = state["cursor"] + offset
        if not 0 <= cursor < len(state["lineage"]):
            return None
        id = state["lineage"][cursor]
        return next(v for v in state["versions"] if v["version_id"] == id)

    @staticmethod
    def append_version(state, candidate, intent, turn_id):
        version = {**candidate, "intent": intent, "turn_id": turn_id, "version_id": uuid4().hex}
        state["versions"].append(version)
        state["lineage"] = state["lineage"][:state["cursor"] + 1] + [version["version_id"]]
        state["cursor"] += 1
        return version

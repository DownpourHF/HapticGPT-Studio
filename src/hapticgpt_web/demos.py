"""Read the original Phase 9B session records without running or changing them."""

import json
import re
from pathlib import Path
from time import perf_counter, sleep

from hapticgpt_agent import DesignAgent
from hapticgpt_agent.session import identifier
from hapticgpt_dsp import Signal, generate
from hapticgpt_studio.worker import publish

TITLES = {"A": "Dragon Landing", "B": "Racing Engine", "C": "AI Generation and Correction",
          "D": "Audio-to-Haptic", "E": "Haptic Understanding", "F": "Energy Charge"}


class SavedDemos:
    def __init__(self, local: Path, review: Path):
        self.catalog = {}
        fallback = review / "sanitized/runs/phase9b-demo-release"
        root = local if (local / "summary.json").is_file() else fallback
        if (root / "summary.json").is_file():
            cases = json.loads((root / "summary.json").read_bytes())["cases"]
            for key in TITLES.keys() & cases.keys():
                row = cases[key]
                self.catalog[key] = (row, root / "agent" / identifier(row["session_id"]),
                                     review / "runs/phase9b-demo-release/agent" / row["session_id"])

    def list(self):
        return [{"id": key, "name": title, "source": "Saved Demo", "available": key in self.catalog}
                for key, title in TITLES.items()]

    def _open(self, key):
        row, root, fallback = self.catalog[key]
        return row, root, fallback, json.loads((root / "session.json").read_bytes())

    def _file(self, root, fallback, record):
        reference = record.get("reference")
        digest = record["canonical_sha256"]
        if not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError("invalid demo signal identity")
        if reference is None:
            relative = Path("signals") / (digest + ".wav")
        elif re.fullmatch(r"dsp/[a-f0-9]{64}", reference):
            relative = Path("studio") / reference / "wave.wav"
        else:
            raise ValueError("unsupported demo signal reference")
        return next((base / relative for base in (root, fallback) if (base / relative).is_file()), None)

    def session(self, key):
        row, root, fallback, state = self._open(key)
        turns = {turn["turn_id"]: turn for turn in state["turns"]}
        turn = turns[row["turn_id"]]
        active = next((v["signal_id"] for v in state["versions"]
                       if state["cursor"] >= 0 and v["version_id"] == state["lineage"][state["cursor"]]), None)
        available = [token for token, record in state["signals"].items() if self._file(root, fallback, record)]
        return {**state, "name": TITLES[key], "source": "Saved Demo", "featured_turn": row["turn_id"],
                "active_signal": active or turn.get("selected_signal") or turn.get("attachment_id"),
                "available_signals": available, "demo_id": key}

    def signal(self, key, token):
        _, root, fallback, state = self._open(key)
        record = state["signals"][identifier(token)]
        path = self._file(root, fallback, record)
        if path is None:
            raise FileNotFoundError("Saved Demo waveform is available only in the original local run")
        provenance = record.get("provenance")
        manifest = path.with_name("manifest.json")
        if provenance is None and manifest.is_file():
            provenance = json.loads(manifest.read_bytes()).get("provenance")
        restored = Signal.from_wav(record["input_id"], path, provenance)
        if restored.wave.canonical_sha256 != record["canonical_sha256"]:
            raise ValueError("Saved Demo canonical SHA-256 differs")
        return Signal(restored.id, restored.wave, provenance or restored.provenance)


def build_offline_demos(root, cases_path):
    """Render the project-owned demonstration subset using the original design inputs."""
    root.mkdir(exist_ok=True, parents=True)
    if (root / "summary.json").is_file():
        return
    inputs = json.loads(cases_path.read_bytes())
    groups = (("A", "A-export"), ("B", "B-gain", "B-duration", "B-frequency", "B-undo"), ("E",), ("F",))
    cases = {}
    with DesignAgent(root / "agent") as agent:
        for group in groups:
            sid = agent.create_session()
            attachment = None
            if group == ("E",):
                source = Signal("phase9b-new-procedural-input", generate("sweep", 1.3, .37, 82, 130,
                                envelope=[[0,.25],[1,1]]), {"origin": "phase9b-new-procedural-input"})
                attachment = agent.register_waveform(sid, source)
            for key in group:
                token = agent.submit_message(sid, inputs[key]["message"], attachment_id=attachment)
                end = perf_counter() + 30
                while True:
                    row = agent.get_agent_result(sid, token)
                    if row["status"] in {"completed", "partial"} and not row.get("error"):
                        break
                    if row["status"] in {"failed", "cancelled", "interrupted"} or perf_counter() >= end:
                        raise RuntimeError(f"offline demo {key} did not complete: {row.get('error') or row['status']}")
                    sleep(.04)
                cases[key] = {"session_id": sid, "turn_id": token}
    publish(root / "summary.json", {"cases": cases, "source": "Phase 10A offline DSP replay"})

"""Frozen uservoted development Replay and independent vote association."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from .datasets import normalize_prompt, read_rows, relative_file, sha_file, write_json, write_rows
from .signals import decode, to_canonical, write_float_wav
from .splits import verify_split

DEVELOPMENT = ("train", "validation")
MANIFESTS = ("conditions.jsonl", "candidates.jsonl")
GATES = ("split_id", "split_sha256", "split_report_sha256")


def development_split(split):
    if split not in DEVELOPMENT:
        raise ValueError(f"text Replay is restricted to train/validation: {split!r}")


def verify_development(frozen, split, lock_path, *, labels=False):
    development_split(split)
    filenames = ("labels.jsonl",) if labels else MANIFESTS
    for name in filenames:
        path = frozen / split / name
        if path.resolve() != frozen.resolve() / split / name:
            raise ValueError(f"redirected development manifest: {path}")
    report = verify_split(frozen, split, filenames)
    identity = {key: report[key] for key in GATES[:2]}
    identity[GATES[2]] = sha_file(frozen / "split_report.json")
    lock = json.loads(lock_path.read_bytes())
    if any(lock[key] != identity[key] for key in GATES):
        raise ValueError(f"development split differs from Phase 1 lock: {split}")
    return identity, report


def load_replay(frozen, split, lock_path):
    """Read identity, conditions and candidates. No label or raw annotation file access."""
    identity, report = verify_development(frozen, split, lock_path)
    conditions = {row["request_id"]: row for row in read_rows(frozen / split / "conditions.jsonl")
                  if row["task"] == "text" and row["subset"] == "uservoted"}
    pools = {request: [] for request in conditions}
    for row in read_rows(frozen / split / "candidates.jsonl"):
        if row["task"] != "text" or row["subset"] != "uservoted":
            continue
        pools[row["request_id"]].append(row)
    declared_groups = {row["group_id"] for row in read_rows(frozen / "splits.jsonl")
                       if row["task"] == "text" and row["split"] == split}
    if {row["group_id"] for row in conditions.values()} != declared_groups:
        raise ValueError(f"text group registry mismatch: {split}")
    snapshot = report["identity"]["config"]["hapticgen"]
    for request, rows in pools.items():
        rows.sort(key=lambda row: row["ordinal"])
        condition = conditions[request]
        original = condition["text"]
        expected_id = "text/uservoted/" + hashlib.sha256(original.encode()).hexdigest()
        if request != expected_id or normalize_prompt(original) != condition["normalized_prompt"]:
            raise ValueError(f"original prompt identity mismatch: {request}")
        if (not rows or len({row["ordinal"] for row in rows}) != len(rows)
                or any(row["candidate_id"] != f"{request}/{row['ordinal']}"
                       or row["group_id"] != condition["group_id"]
                       or row["source_revision"] != snapshot["revision"] for row in rows)):
            raise ValueError(f"invalid candidate membership or ordinal: {request}")
    return identity, snapshot, conditions, pools


def load_votes(frozen, split, lock_path, pools):
    """Load labels by development candidate ID, independently of Replay and features."""
    verify_development(frozen, split, lock_path, labels=True)
    expected = {row["candidate_id"]: row["annotation_relpath"] for rows in pools.values() for row in rows}
    labels = {}
    for row in read_rows(frozen / split / "labels.jsonl"):
        if row["label_type"] != "text_vote":
            continue
        candidate = row["candidate_id"]
        if candidate not in expected or candidate in labels or row["source"] != expected[candidate]:
            raise ValueError(f"unexpected text label identity: {candidate}")
        if type(row["value"]) is not int or row["value"] not in (-1, 1) or "raw_values" in row:
            raise ValueError(f"raw vote provenance requires separate adjudication: {candidate}")
        labels[candidate] = row["value"]
    if labels.keys() != expected.keys():
        raise ValueError(f"missing frozen text labels: {expected.keys() - labels.keys()}")
    return labels


def read_resource(root, snapshot, relative, suffix):
    path = PurePosixPath(relative_file(relative, suffix))
    components = (snapshot["directory"], "uservoted")
    if len(path.parts) != 3 or path.parts[:2] != components or path.suffix.lower() != suffix:
        raise ValueError(f"invalid frozen uservoted resource: {relative}")
    expected = root.resolve().joinpath(*path.parts)
    if expected.resolve() != expected:
        raise ValueError(f"redirected frozen uservoted resource: {relative}")
    return expected


def validate_wave(root, snapshot, row):
    path = read_resource(root, snapshot, row["relative_wav_path"], ".wav")
    raw = decode(path)
    wave, profile = to_canonical(raw)
    if (raw.raw_sha256 != row["raw_sha256"] or wave.canonical_sha256 != row["canonical_sha256"]
            or (raw.sample_rate_hz, raw.channels, raw.n_frames, raw.encoding) != (
                row["original_sr_hz"], row["original_channels"], row["original_n_frames"], row["original_encoding"])
            or wave.n_samples != row["n_samples"] or profile != row["processing_profile"]
            or not any(wave.samples)):
        raise ValueError(f"frozen waveform identity, format or content mismatch: {path}")
    return wave


def validate_annotation(root, snapshot, condition, candidate, vote):
    path = read_resource(root, snapshot, candidate["annotation_relpath"], ".json")
    row = json.loads(path.read_text(encoding="utf-8-sig"))
    wave_name = PurePosixPath(candidate["relative_wav_path"]).name
    if (row["user_prompt"] != condition["text"] or row.get("prompt_variant") != candidate.get("prompt_variant")
            or (row.get("model") or None) != candidate["generator_id"] or row["filename"] != wave_name
            or type(row["vote"]) is not int or row["vote"] != vote):
        raise ValueError(f"frozen vote or annotation mismatch: {path}")


def collapse(rows):
    by_wave = defaultdict(list)
    for row in sorted(rows, key=lambda row: row["ordinal"]):
        by_wave[row["canonical_sha256"]].append(row)
    result = []
    for copies in by_wave.values():
        models = {row["generator_id"] for row in copies}
        result.append({**copies[0], "generator_id": next(iter(models)) if len(models) == 1 else None,
                       "source_candidate_ids": [row["candidate_id"] for row in copies],
                       "source_generator_ids": sorted(models, key=lambda value: value or "")})
    return result


def adjudicate(candidates, votes):
    result = {}
    for row in candidates:
        original = [votes[candidate] for candidate in row["source_candidate_ids"]]
        counts = Counter(original)
        if set(counts) - {-1, 1} or not original:
            raise ValueError(f"invalid source votes: {row['candidate_id']}")
        result[row["candidate_id"]] = {"label": (int(original[0] == 1) if len(counts) == 1 else None),
                                        "positive_votes": counts[1], "negative_votes": counts[-1]}
    return result


def pairs(pool, labels, *, same_generator=False):
    positive = [c for c in pool if labels[c["candidate_id"]]["label"] == 1]
    negative = [c for c in pool if labels[c["candidate_id"]]["label"] == 0]
    return [(pos["candidate_id"], neg["candidate_id"]) for pos in positive for neg in negative
            if not same_generator or (pos["generator_id"] and pos["generator_id"] == neg["generator_id"])]


def verify_disjoint(train, validation):
    def identities(replay):
        _, _, conditions, pools = replay
        result = defaultdict(set)
        for condition in conditions.values():
            result["group"].add(condition["group_id"])
            result["original_or_variant"].add(condition["normalized_prompt"])
        for rows in pools.values():
            for row in rows:
                for key in ("raw_sha256", "canonical_sha256", "verified_session"):
                    if row.get(key):
                        result[key].add(row[key])
                if row.get("prompt_variant"):
                    result["original_or_variant"].add(normalize_prompt(row["prompt_variant"]))
        return result

    left, right = identities(train), identities(validation)
    overlap = {kind: sorted(left[kind] & right[kind]) for kind in sorted(left.keys() | right.keys())}
    if any(overlap.values()):
        raise ValueError(f"train/validation content or group leakage: {overlap}")
    return {kind: {"train": len(left[kind]), "validation": len(right[kind]), "overlap": 0} for kind in overlap}


def export_replay(args):
    identity, snapshot, conditions, pools = load_replay(args.frozen, args.split, args.split_lock)
    rows = pools[args.request_id]
    candidates = collapse(rows)
    args.output.mkdir(parents=True, exist_ok=False)
    for row in rows:
        wave = validate_wave(args.raw_root, snapshot, row)
        name = f"candidate-{row['ordinal']:03}.wav"
        write_float_wav(args.output / name, wave)
        row["exported_canonical_wav"] = name
    write_rows(args.output / "raw-candidates.jsonl", rows)
    write_rows(args.output / "evaluation-candidates.jsonl", candidates)
    write_json(args.output / "run.json", {**identity, "split": args.split, "labels_loaded": False,
               "condition": conditions[args.request_id], "original_candidates": len(rows),
               "unique_candidates": len(candidates)})

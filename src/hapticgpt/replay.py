"""Replay frozen candidates and build training pairs after verifying a split."""

import itertools
import platform
from collections import Counter, defaultdict

from .datasets import ALGORITHMS, read_rows, relative_file, sha_file, write_json, write_rows
from .pipeline import _source_commit
from .signals import CANONICAL_RATE, decode, to_canonical, write_float_wav
from .splits import verify_split


def replay(frozen, raw_root, split, request_id, output):
    report = verify_split(frozen, split, ("conditions.jsonl", "candidates.jsonl"))
    directory = frozen / split
    conditions = [row for row in read_rows(directory / "conditions.jsonl") if row["task"] == "audio"]
    condition = next((row for row in conditions if row["request_id"] == request_id), None)
    if condition is None:
        raise ValueError(f"audio request {request_id!r} is absent from {split}")
    audio_path = raw_root / relative_file(condition["audio_relpath"], ".wav")
    audio = decode(audio_path)
    if audio.raw_sha256 != condition["audio_sha256"]:
        raise ValueError(f"raw SHA-256 mismatch: {audio_path}")
    rows = sorted((row for row in read_rows(directory / "candidates.jsonl")
                   if row["request_id"] == request_id), key=lambda row: row["ordinal"])
    if [row["generator_id"] for row in rows] != list(ALGORITHMS) or [row["ordinal"] for row in rows] != list(range(4)):
        raise ValueError(f"expected all four ordered published candidates: {request_id}")
    canonical = []
    for row in rows:
        path = raw_root / relative_file(row["relative_wav_path"], ".wav")
        raw = decode(path)
        wave, profile = to_canonical(raw)
        if (raw.raw_sha256 != row["raw_sha256"] or wave.canonical_sha256 != row["canonical_sha256"]
                or profile != row["processing_profile"] or wave.n_samples != row["n_samples"]):
            raise ValueError(f"frozen candidate SHA-256 or processing metadata mismatch: {path}")
        if not any(wave.samples):
            raise ValueError(f"silent candidate {path}")
        canonical.append(wave)
    output.mkdir(parents=True, exist_ok=False)
    (output / "wav").mkdir()
    seen = set()
    for row, wave in zip(rows, canonical):
        relative = f"wav/{row['ordinal']:02d}-{row['generator_id']}.wav"
        checksum = write_float_wav(output / relative, wave)
        check = decode(output / relative)
        if (check.sample_rate_hz != CANONICAL_RATE or check.channels != 1
                or check.samples != wave.samples or check.raw_sha256 != checksum):
            raise ValueError(f"WAV readback mismatch: {relative}")
        row["raw_source_relpath"] = row["relative_wav_path"]
        row["relative_wav_path"] = relative
        row["export_wav_sha256"] = checksum
        row["duplicate_signal"] = wave.canonical_sha256 in seen
        seen.add(wave.canonical_sha256)
        row.pop("wave_similarity_signature", None)
    write_rows(output / "conditions.jsonl", [condition])
    write_rows(output / "candidates.jsonl", rows)
    write_json(output / "run.json", {
        "phase": 1, "schema_version": 1, "mode": "published_candidate_replay", "status": "complete",
        "split_id": report["split_id"], "split_sha256": report["split_sha256"], "split": split,
        "request_id": request_id, "candidate_count": len(rows), "duplicate_count": len(rows) - len(seen),
        "git_commit": _source_commit(), "python": platform.python_version(),
    })


def make_pairs(frozen, split, output, max_pairs=32):
    if split not in ("train", "validation"):
        raise ValueError("only train and validation labels are authorized for Phase 1 pair derivation")
    if max_pairs < 1:
        raise ValueError("--max-pairs must be positive")
    report = verify_split(frozen, split, ("candidates.jsonl", "labels.jsonl"))
    directory = frozen / split
    rows = read_rows(directory / "candidates.jsonl")
    labels = {row["candidate_id"]: row["value"] for row in read_rows(directory / "labels.jsonl")}
    pools = defaultdict(list)
    for row in rows:
        pools[row["request_id"]].append(row)
    derived, coverage = [], Counter()
    for request, pool in pools.items():
        task = pool[0]["task"]
        coverage[f"{task}_conditions"] += 1
        pairs = []
        for left, right in itertools.combinations(pool, 2):
            a, b = left["candidate_id"], right["candidate_id"]
            x, y = labels[a], labels[b]
            if x is None or y is None or x == y or left["canonical_sha256"] == right["canonical_sha256"]:
                continue
            difference = abs(x - y)
            if task == "audio" and difference < 5:
                continue
            preferred, other = (a, b) if x > y else (b, a)
            pairs.append({"preferred_candidate_id": preferred, "other_candidate_id": other, "label_gap": difference})
        if pairs:
            coverage[f"{task}_paired_conditions"] += 1
        # Evenly sample the immutable enumeration when a condition exceeds the cap.
        chosen = [pairs[i * len(pairs) // max_pairs] for i in range(max_pairs)] if len(pairs) > max_pairs else pairs
        derived.extend(dict(pair, request_id=request, task=task, group_id=pool[0]["group_id"]) for pair in chosen)
        coverage[f"{task}_pairs"] += len(chosen)
    output.mkdir(parents=True, exist_ok=False)
    write_rows(output / "pairs.jsonl", derived)
    write_json(output / "pairs_report.json", {
        "split_id": report["split_id"], "split_sha256": report["split_sha256"], "split": split,
        "audio_min_gap": 5, "max_pairs_per_condition": max_pairs, "coverage": dict(coverage),
        "pairs_sha256": sha_file(output / "pairs.jsonl"),
    })

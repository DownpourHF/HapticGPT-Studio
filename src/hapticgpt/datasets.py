"""Import fixed public formats and record data coverage before assigning splits."""

import csv
import hashlib
import json
import math
import re
import struct
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from .signals import CANONICAL_RATE, decode, to_canonical

ALGORITHMS = ("freqshift", "hapticgen", "percept", "pitchmatch")
DATASETS = ("sound2hap", "esc50", "hapticgen")


class CorruptWaveError(ValueError):
    pass


def _decode_wave(path):
    try:
        return decode(path)
    except ValueError as error:
        raise CorruptWaveError(str(error)) from error


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                       separators=(",", ":")) + "\n").encode("utf-8")


def write_json(path, value):
    path.write_bytes(json_bytes(value))


def write_rows(path, rows):
    with path.open("wb") as file:
        for row in rows:
            file.write(json_bytes(row))


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def sha_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def relative_file(path, suffix):
    candidate = PurePosixPath(path)
    if (not path or not candidate.parts or candidate.is_absolute() or ".." in candidate.parts
            or ":" in path or "\\" in path or candidate.suffix.lower() != suffix):
        raise ValueError(f"invalid relative {suffix} path: {path!r}")
    return candidate.as_posix()


def normalize_prompt(value):
    normalized = " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    while normalized and unicodedata.category(normalized[0]).startswith(("P", "Z")):
        normalized = normalized[1:]
    while normalized and unicodedata.category(normalized[-1]).startswith(("P", "Z")):
        normalized = normalized[:-1]
    return normalized


def _csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def _xlsx(path):
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = workbook.active.values
        header = next(rows)
        return [dict(zip(header, row)) for row in rows if any(value is not None for value in row)]
    finally:
        workbook.close()


def _index(rows, field, key, issues, source):
    unique = defaultdict(list)
    for index, row in enumerate(rows, 2):
        try:
            unique[key(row[field])].append(row)
        except (KeyError, TypeError, ValueError) as error:
            issues.append({"reason": "invalid_key", "path": source, "row": index, "detail": str(error)})
    for value, entries in unique.items():
        if len(entries) > 1:
            issues.append({"reason": "duplicate_table_key", "path": source, "key": value, "count": len(entries)})
    return {value: entries[0] for value, entries in unique.items() if len(entries) == 1}


def _audio_key(name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("empty audio ID")
    return PurePosixPath(name).stem


def _candidate(root, relative, request_id, task, source, ordinal, generator):
    raw = _decode_wave(root / relative)
    waveform, processing = to_canonical(raw)
    if not any(waveform.samples):
        raise ValueError("silent candidate")
    # Sample 256 evenly spaced 16-frame windows for near-duplicate triage.
    # Full-resolution hashes remain authoritative for exact matches.
    signature = [
        round(32768 * math.fsum(waveform.samples[start:start + 16]) / min(16, waveform.n_samples))
        for start in (index * max(0, waveform.n_samples - 16) // 255 for index in range(256))
    ]
    return {
        "schema_version": 1, "candidate_id": f"{request_id}/{ordinal}", "request_id": request_id,
        "task": task, "source_revision": source, "origin": "published_rated",
        "generator_id": generator, "generator_revision": None, "weight_sha256": None,
        "seed": None, "ordinal": ordinal, "relative_wav_path": relative, "raw_sha256": raw.raw_sha256,
        "canonical_sha256": waveform.canonical_sha256, "original_sr_hz": raw.sample_rate_hz,
        "original_channels": raw.channels, "original_n_frames": raw.n_frames, "original_encoding": raw.encoding,
        "sample_rate_hz": CANONICAL_RATE, "n_samples": waveform.n_samples,
        "raw_peak": max(map(abs, raw.samples)), "canonical_peak": max(map(abs, waveform.samples)),
        "processing_profile": processing,
        "wave_similarity_signature": signature,
    }


def _rating(value):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 100:
        raise ValueError(f"invalid 0–100 rating {value!r}")
    return value


def _failure(issues, dataset, path, error):
    if isinstance(error, FileNotFoundError):
        reason = "missing_file"
    elif isinstance(error, CorruptWaveError):
        reason = "corrupt_waveform"
    elif isinstance(error, KeyError):
        reason = "unmatched_reference"
    elif isinstance(error, json.JSONDecodeError):
        reason = "invalid_annotation"
    else:
        reason = "invalid_sample"
    issues.append({"dataset": dataset, "path": path, "reason": reason, "detail": str(error)})


def import_audio(root, source, esc_source, issues):
    base = source["directory"]
    final = "Final_ratings_1000_clips.xlsx"
    initial = "Initial_ratings_1000_clips.xlsx"
    esc_path = root / esc_source["directory"] / "meta/esc50.csv"
    tables = {}
    for label, file in (("metadata", root / base / "metadata.csv"), ("esc50", esc_path)):
        config = source if label == "metadata" else esc_source
        expected = config.get("metadata_sha256")
        if expected is not None and sha_file(file) != expected:
            raise ValueError(f"metadata SHA-256 mismatch: {file}")
        tables[label] = _csv(file)
    metadata = _index(tables["metadata"], "file_name", _audio_key, issues, "metadata.csv")
    esc = _index(tables["esc50"], "filename", _audio_key, issues, "esc50.csv")
    ratings = _index(_xlsx(root / base / final), "audio", _audio_key, issues, final)
    original = _index(_xlsx(root / base / initial), "AudioID", _audio_key, issues, initial)
    referenced = set()
    for entry in tables["metadata"]:
        for field in ("file_name", *ALGORITHMS):
            try:
                referenced.add(f"{base}/{relative_file(entry[field], '.wav')}")
            except (KeyError, TypeError, ValueError) as error:
                _failure(issues, "sound2hap", "metadata.csv", error)
    conditions, candidates, labels = [], [], []
    for name in sorted(metadata.keys() | ratings.keys() | original.keys()):
        wav = f"{base}/audio1000/{name}.wav"
        referenced.add(wav)
        try:
            entry = metadata[name]
            reference = esc[name]
            if (relative_file(entry["file_name"], ".wav") != f"audio1000/{name}.wav"
                    or reference["filename"] != name + ".wav"
                    or int(reference["fold"]) not in range(1, 6) or not reference["src_file"]
                    or int(reference["target"]) not in range(50) or not reference["category"]):
                raise ValueError("invalid ESC-50 fold, src_file, target or category")
            scores = ratings[name], original[name]
            raw = _decode_wave(root / wav)
            pcm = struct.pack(f"<IIQ{len(raw.samples)}f", raw.sample_rate_hz, raw.channels,
                              raw.n_frames, *(value or 0.0 for value in raw.samples))
            condition = {
                "request_id": f"audio/{name}", "task": "audio", "dataset_id": "sound2hap",
                "audio_relpath": wav, "audio_sha256": raw.raw_sha256, "audio_pcm_sha256": hashlib.sha256(pcm).hexdigest(),
                "audio_sample_rate_hz": raw.sample_rate_hz, "audio_channels": raw.channels,
                "audio_n_frames": raw.n_frames, "audio_encoding": raw.encoding,
                "fold": int(reference["fold"]), "src_file": reference["src_file"],
                "target": int(reference["target"]), "category": reference["category"],
            }
        except (KeyError, OSError, TypeError, ValueError) as error:
            _failure(issues, "sound2hap", wav, error)
            continue
        pool, pool_labels = [], []
        for ordinal, algorithm in enumerate(ALGORITHMS):
            relative = f"{name}/{algorithm}"
            try:
                path = relative_file(entry[algorithm], ".wav")
                if not path.startswith("vibration4000/"):
                    raise ValueError(f"unexpected candidate directory: {path}")
                relative = f"{base}/{path}"
                referenced.add(relative)
                candidate = _candidate(root, relative, condition["request_id"], "audio",
                                       source["revision"], ordinal, algorithm)
                duration_error = abs(candidate["original_n_frames"] / candidate["original_sr_hz"]
                                     - raw.n_frames / raw.sample_rate_hz)
                if duration_error > 1 / candidate["original_sr_hz"] + 1e-12:
                    raise ValueError(f"candidate duration differs from source by {duration_error:.9f} s")
                value = _rating(scores[0][f"rating_{algorithm}"])
                originals = [_rating(scores[1][f"rating_{algorithm}{i}"]) for i in (1, 2)]
                if value != sum(originals) / 2:
                    raise ValueError("Final rating disagrees with the mean of the two Initial ratings")
                pool.append(candidate)
                pool_labels.append({"candidate_id": candidate["candidate_id"], "label_type": "audio_match_0_100",
                                    "value": value, "source": final, "rater_count": 2, "raw_values": originals})
            except (KeyError, OSError, TypeError, ValueError) as error:
                _failure(issues, "sound2hap", relative, error)
        if len(pool) != len(ALGORITHMS):
            issues.append({"dataset": "sound2hap", "path": wav, "reason": "excluded_incomplete_pool",
                           "valid_candidates": len(pool)})
            continue
        conditions.append(condition)
        candidates.extend(pool)
        labels.extend(pool_labels)
    _orphans(root, base, referenced, issues, "sound2hap")
    return conditions, candidates, labels, {
        "rows": {"metadata": len(tables["metadata"]), "esc50": len(tables["esc50"]),
                 "final_unique": len(ratings), "initial_unique": len(original)},
        "conditions": len(conditions), "candidates": len(candidates),
        "folds": dict(Counter(row["fold"] for row in conditions)),
        "src_files": len({row["src_file"] for row in conditions}),
        "label_range": [min(row["value"] for row in labels), max(row["value"] for row in labels)] if labels else [],
    }


def _orphans(root, base, referenced, issues, dataset):
    for wav in sorted((root / base).rglob("*.wav")):
        relative = wav.relative_to(root).as_posix()
        if relative not in referenced:
            issues.append({"dataset": dataset, "path": relative, "reason": "orphan_wav"})


def import_text(root, source, issues):
    conditions, candidates, labels, statistics = {}, [], [], {}
    for subset in ("uservoted", "expertvoted"):
        base = f"{source['directory']}/{subset}"
        if not (root / base).is_dir():
            raise FileNotFoundError(root / base)
        referenced = set()
        votes = Counter()
        files = sorted((root / base).rglob("*.json"))
        next_ordinal = Counter()
        for file in files:
            relative_json = file.relative_to(root).as_posix()
            try:
                row = json.loads(file.read_text(encoding="utf-8-sig"))
                filename = relative_file(row["filename"], ".wav")
                if file.name not in (PurePosixPath(filename).stem + ".json",
                                      PurePosixPath(filename).stem + ".am1.json"):
                    raise ValueError(f"JSON stem does not match the declared filename {filename!r}")
                relative = file.with_name(filename).relative_to(root).as_posix()
                referenced.add(relative)
                text = row["user_prompt"]
                if not isinstance(text, str) or not normalize_prompt(text):
                    raise ValueError("blank or invalid user_prompt")
                variant, generator, vote = row.get("prompt_variant"), row["model"], row["vote"]
                if ((variant is not None and not isinstance(variant, str))
                        or not isinstance(generator, str) or type(vote) is not int or vote not in (-1, 1)):
                    raise ValueError("invalid model, prompt_variant or vote")
                request_id = f"text/{subset}/" + hashlib.sha256(text.encode("utf-8")).hexdigest()
                candidate = _candidate(root, relative, request_id, "text", source["revision"],
                                       next_ordinal[request_id], generator or None)
                suffix = r"_(model[A-B])_(\d+)" if subset == "uservoted" else r"_(\d+)"
                match = re.fullmatch(r"(.+)_([A-Z0-9]{4,9})" + suffix, PurePosixPath(filename).stem)
                candidate.update(subset=subset, prompt_variant=variant, annotation_relpath=relative_json,
                                 filename_batch_fields=list(match.groups()) if match else None)
                conditions[request_id] = {"request_id": request_id, "task": "text", "dataset_id": "hapticgen",
                                          "subset": subset, "text": text, "normalized_prompt": normalize_prompt(text)}
                next_ordinal[request_id] += 1
                candidates.append(candidate)
                labels.append({"candidate_id": candidate["candidate_id"], "label_type": "text_vote",
                               "value": vote, "source": relative_json})
                votes[(generator, vote)] += 1
            except (KeyError, OSError, TypeError, ValueError) as error:
                _failure(issues, subset, relative_json, error)
        _orphans(root, base, referenced, issues, subset)
        statistics[subset] = {"json_files": len(files), "usable_records_before_deduplication": sum(votes.values()),
                              "original_prompts": sum(row["subset"] == subset for row in conditions.values()),
                              "labels": [{"model": model, "vote": vote, "count": n}
                                         for (model, vote), n in sorted(votes.items())]}
    batches = defaultdict(list)
    token_prefixes = defaultdict(set)
    for row in candidates:
        fields = row.pop("filename_batch_fields")
        if fields:
            prefix, token, *slot = fields
            key = row["subset"], token
            token_prefixes[key].add(prefix)
            batches[key].append((tuple(slot), row))
    for (subset, token), batch in sorted(batches.items()):
        requests = {row["request_id"] for _, row in batch}
        slots = {slot for slot, _ in batch}
        if len(token_prefixes[subset, token]) != 1 or len(slots) != len(batch) or len(requests) != 1:
            issues.append({"dataset": subset, "reason": "ambiguous_filename_batch",
                           "token": token, "candidate_ids": [row["candidate_id"] for _, row in batch]})
            continue
        for _, row in batch:
            row["verified_session"] = f"{subset}/{token}"
    for subset, stats in statistics.items():
        subset_rows = [row for row in candidates if row["subset"] == subset]
        batch_sizes = Counter(row.get("verified_session") for row in subset_rows)
        stats["unverified_session_rows"] = batch_sizes.pop(None, 0)
        stats["verified_filename_batches"] = len(batch_sizes)
        stats["filename_batch_size_histogram"] = dict(Counter(batch_sizes.values()))
    return list(conditions.values()), candidates, labels, statistics


def audit_data(config_path, root, output):
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    inventory = []
    for dataset in DATASETS:
        source = config[dataset]
        base = root / source["directory"]
        if not base.is_dir():
            raise FileNotFoundError(base)
        for file in sorted(base.rglob("*")):
            if file.is_file() and ".cache" not in file.relative_to(base).parts and not file.name.endswith(".part"):
                inventory.append({"dataset": dataset, "path": file.relative_to(root).as_posix(),
                                  "sha256": sha_file(file), "bytes": file.stat().st_size})
    issues = []
    ac, av, al, audio_stats = import_audio(root, config["sound2hap"], config["esc50"], issues)
    tc, tv, tl, text_stats = import_text(root, config["hapticgen"], issues)
    for key in ("raw_sha256", "canonical_sha256"):
        groups = defaultdict(list)
        for row in av + tv:
            groups[(row["task"], key, row[key])].append(row["candidate_id"])
        for (task, kind, fingerprint), ids in sorted(groups.items()):
            if len(ids) > 1:
                issues.append({"dataset": task, "reason": "duplicate_candidate_content", "kind": kind,
                               "sha256": fingerprint, "candidate_ids": ids})
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("inventory", inventory), ("conditions", ac + tc), ("candidates", av + tv),
                       ("labels", al + tl), ("issues", issues)):
        write_rows(output / f"{name}.jsonl", rows)
    hashes = {path.name: sha_file(path) for path in sorted(output.glob("*.jsonl"))}
    write_json(output / "audit_report.json", {
        "schema_version": 1, "config": config, "files": hashes, "inventory_sha256": hashes["inventory.jsonl"],
        "inventory_files": len(inventory), "inventory_bytes": sum(row["bytes"] for row in inventory),
        "audio": audio_stats, "text": text_stats, "issues": dict(Counter(row["reason"] for row in issues)),
    })

"""Phase 3 replay reader. Only the train and validation partitions are addressable."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
import json

import numpy as np

from ..datasets import ALGORITHMS, read_rows, relative_file, sha_file
from ..splits import verify_split
from .features import match_features, wav_features


@dataclass(frozen=True)
class Replay:
    conditions: list[dict]
    pools: list[list[dict]]
    ratings: np.ndarray
    initial: np.ndarray
    features: dict[str, np.ndarray]


def pair_preferences(ratings, hashes, gap):
    pairs = list(combinations(range(ratings.shape[1]), 2))
    left, right = np.asarray(pairs).T
    difference = ratings[:, left] - ratings[:, right]
    return np.where((np.abs(difference) >= gap) & (hashes[:, left] != hashes[:, right]),
                    np.sign(difference), 0).astype(np.float32)


def load_replay(frozen, raw, lock_path, split, feature_config, cache):
    if split not in ("train", "validation"):
        raise ValueError(f"Phase 3 cannot read {split!r} partition labels")
    lock = json.loads(lock_path.read_bytes())
    names = ("conditions.jsonl", "candidates.jsonl", "labels.jsonl")
    report = verify_split(frozen, split, names)
    if (report["split_id"] != lock["split_id"] or report["split_sha256"] != lock["split_sha256"]
            or sha_file(frozen / "split_report.json") != lock["split_report_sha256"]):
        raise ValueError("split diverges from the supplied frozen lock")
    directory = frozen / split
    conditions = [row for row in read_rows(directory / names[0]) if row["task"] == "audio"]
    samples = [row for row in read_rows(directory / names[1]) if row["task"] == "audio"]
    label_rows = [row for row in read_rows(directory / names[2]) if row["label_type"] == "audio_match_0_100"]
    labels = {row["candidate_id"]: row for row in label_rows}
    if (not conditions or len({row["request_id"] for row in conditions}) != len(conditions)
            or len(labels) != len(label_rows) or set(labels) != {row["candidate_id"] for row in samples}
            or len(samples) != len(labels)):
        raise ValueError(f"invalid condition/candidate/label join in {split}")

    by_request = defaultdict(list)
    for sample in samples:
        by_request[sample["request_id"]].append(sample)
    if set(by_request) != {row["request_id"] for row in conditions}:
        raise ValueError(f"orphaned or missing candidate pools in {split}")

    pools, ratings, initial = [], [], []
    arrays = defaultdict(list)
    for condition in conditions:
        request = condition["request_id"]
        pool = sorted(by_request[request], key=lambda row: row["ordinal"])
        if ([row["ordinal"] for row in pool] != list(range(4))
                or [row["generator_id"] for row in pool] != list(ALGORITHMS)
                or any(row["group_id"] != condition["group_id"] or row["origin"] != "published_rated"
                       for row in pool)):
            raise ValueError(f"invalid four-candidate pool: {request}")
        audio = wav_features(raw / relative_file(condition["audio_relpath"], ".wav"), "audio",
                             feature_config, cache, raw_hash=condition["audio_sha256"])
        haptics = [wav_features(raw / relative_file(row["relative_wav_path"], ".wav"), "haptic",
                                feature_config, cache, raw_hash=row["raw_sha256"],
                                canonical_hash=row["canonical_sha256"]) for row in pool]
        arrays["audio_spectrum"].append(audio.spectrum)
        arrays["haptic_spectrum"].append([h.spectrum for h in haptics])
        arrays["audio_stats"].append(audio.stats)
        arrays["haptic_stats"].append([h.stats for h in haptics])
        arrays["match"].append([match_features(audio, h, feature_config["silence_rms"]) for h in haptics])
        ratings.append([labels[row["candidate_id"]]["value"] for row in pool])
        initial.append([labels[row["candidate_id"]]["raw_values"] for row in pool])
        pools.append(pool)
    ratings, initial = np.asarray(ratings, dtype=float), np.asarray(initial, dtype=float)
    if (initial.shape != (*ratings.shape, 2) or not np.isfinite(initial).all()
            or not np.all((initial >= 0) & (initial <= 100))
            or not np.array_equal(initial.mean(axis=-1), ratings)):
        raise ValueError(f"invalid initial/final labels in {split}")
    return Replay(conditions, pools, ratings, initial,
                  {key: np.asarray(value, dtype=np.float32) for key, value in arrays.items()}), report

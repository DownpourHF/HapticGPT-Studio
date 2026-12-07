"""Freeze leakage-aware splits from an audited snapshot before deriving pairs."""

import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict

from .datasets import json_bytes, normalize_prompt, read_rows, sha_file, write_json, write_rows

POLICY = "phase1-v1"
SEED = 42
SPLITS = ("train", "validation", "test")
AUX = "expert_auxiliary"


class Groups:
    def __init__(self, ids):
        self.parents = {item: item for item in ids}

    def root(self, item):
        while self.parents[item] != item:
            self.parents[item] = self.parents[self.parents[item]]
            item = self.parents[item]
        return item

    def connect(self, left, right):
        a, b = sorted((self.root(left), self.root(right)))
        self.parents[b] = a


def _linked(groups, keyed_rows):
    seen = {}
    for identity, request in keyed_rows:
        if identity:
            groups.connect(request, seen.setdefault(identity, request))


def _keys(conditions, candidates):
    for row in conditions:
        request = row["request_id"]
        if row["task"] == "audio":
            yield ("src_file", row["src_file"]), request
            yield ("audio_raw", row["audio_sha256"]), request
            yield ("audio_pcm", row["audio_pcm_sha256"]), request
        else:
            yield ("prompt", row["normalized_prompt"]), request
    for row in candidates:
        yield ("candidate_raw", row["raw_sha256"]), row["request_id"]
        yield ("candidate_pcm", row["canonical_sha256"]), row["request_id"]
        variant = normalize_prompt(row["prompt_variant"]) if row.get("prompt_variant") else ""
        if variant:
            yield ("prompt", variant), row["request_id"]
        if row.get("verified_session"):
            yield ("session", row["verified_session"]), row["request_id"]


def _prompt_screen(conditions, candidates):
    originals = {row["request_id"]: row["normalized_prompt"] for row in conditions}
    by_prompt = defaultdict(set)
    for request, prompt in originals.items():
        by_prompt[prompt].add(request)
    for row in candidates:
        variant = row.get("prompt_variant")
        if variant and (normalized := normalize_prompt(variant)):
            by_prompt[normalized].add(row["request_id"])
    grams = {}
    for text in sorted(by_prompt):
        if len(text) >= 8:
            grams[text] = {text[i:i + 3] for i in range(len(text) - 2)}
    for left, right in itertools.combinations(grams, 2):
        if not (by_prompt[left] - by_prompt[right] or by_prompt[right] - by_prompt[left]):
            continue
        # Dice similarity and length bound are applied before candidate review.
        a, b = grams[left], grams[right]
        denominator = len(a) + len(b)
        if 2 * min(len(a), len(b)) * 100 < 90 * denominator:
            continue
        overlap = len(a & b)
        if 200 * overlap >= 90 * denominator:
            yield {"kind": "prompt", "left": left, "right": right,
                   "score": round(2 * overlap / denominator, 6),
                   "left_requests": sorted(by_prompt[left]), "right_requests": sorted(by_prompt[right])}


def _wave_screen(candidates):
    import numpy as np

    by_duration = defaultdict(list)
    for row in candidates:
        by_duration[row["task"], row["n_samples"]].append(row)
    for rows in by_duration.values():
        matrix = np.asarray([row["wave_similarity_signature"] for row in rows], dtype=np.float64)
        norms = np.linalg.norm(matrix, axis=1)
        matrix /= np.where(norms > 0, norms, 1)[:, None]
        for start in range(0, len(rows), 128):
            scores = matrix[start:start + 128] @ matrix.T
            for i, j in zip(*np.nonzero(scores >= 0.9995)):
                left, right = rows[start + i], rows[j]
                if (start + i >= j or left["request_id"] == right["request_id"]
                        or left["canonical_sha256"] == right["canonical_sha256"]):
                    continue
                yield {"kind": "waveform", "left": left["candidate_id"], "right": right["candidate_id"],
                       "score": min(1.0, round(float(scores[i, j]), 6)),
                       "left_requests": [left["request_id"]], "right_requests": [right["request_id"]]}


def _split_statistics(conditions, candidates, labels):
    counts = Counter(row["task"] for row in conditions)
    text = Counter((row["generator_id"] or "", labels[row["candidate_id"]]["value"])
                   for row in candidates if row["task"] == "text")
    audio = [labels[row["candidate_id"]]["value"] for row in candidates if row["task"] == "audio"]
    return {
        "conditions_by_task": dict(counts), "groups": len({row["group_id"] for row in conditions}),
        "audio_folds": dict(Counter(row["fold"] for row in conditions if row["task"] == "audio")),
        "audio_categories": dict(Counter(row["category"] for row in conditions if row["task"] == "audio")),
        "audio_candidates": len(audio), "audio_label_mean": math.fsum(audio) / len(audio) if audio else None,
        "audio_label_bins": dict(Counter(min(int(value) // 10, 9) for value in audio)),
        "text_candidates": sum(text.values()),
        "audio_source_groups": len({row["group_id"] for row in conditions if row["task"] == "audio"}),
        "text_groups": len({row["group_id"] for row in conditions if row["task"] == "text"}),
        "text_model_votes": [{"model": model, "vote": vote, "count": count}
                             for (model, vote), count in sorted(text.items(), key=lambda item: str(item[0]))],
    }


def _text_assignment(groups, candidates, labels):
    totals = [0, 0, 0]
    sizes = {}
    for group, requests in groups.items():
        count = sum(len(candidates[request]) for request in requests)
        votes = Counter(labels[row["candidate_id"]]["value"] for request in requests for row in candidates[request])
        sizes[group] = (count, votes[1], votes[-1])
        totals = [total + count for total, count in zip(totals, sizes[group])]
    if len(groups) < 3 or any(total < 1 for total in totals):
        raise ValueError("text split requires at least three independent groups and both classes")
    quotas = (0.70, 0.15, 0.15)
    counts = [[0, 0, 0] for _ in SPLITS]
    assignments = {}
    order = sorted(groups, key=lambda group: (-sizes[group][0],
                   hashlib.sha256(f"{SEED}/{group}".encode()).hexdigest()))
    for index, group in enumerate(order):
        empty = [i for i, current in enumerate(counts) if current[0] == 0]
        possible = empty if len(empty) == len(order) - index else range(len(SPLITS))
        size = sizes[group]
        # Minimize the change in squared deviations from row and ±1 targets.
        def cost(split_index):
            return sum(
                ((counts[split_index][j] + size[j] - quotas[split_index] * total) ** 2
                 - (counts[split_index][j] - quotas[split_index] * total) ** 2) / total**2
                for j, total in enumerate(totals)
            )
        chosen = min(possible, key=cost)
        counts[chosen] = [a + b for a, b in zip(counts[chosen], size)]
        assignments[group] = SPLITS[chosen]
    return assignments


def _audio_assignment(conditions, candidates, issues, near_links):
    kept = {}
    occupied = {}
    for row in sorted(conditions, key=lambda item: (-item["fold"], item["request_id"])):
        request = row["request_id"]
        fold = row["fold"]
        split = "train" if fold <= 3 else "validation" if fold == 4 else "test"
        keys = [key for key, _ in _keys([row], candidates[request])] + near_links[request]
        # Source identity must respect official folds even within the training partition.
        conflicts = sorted({occupied[key][1] for key in keys if key in occupied and occupied[key][0] != fold})
        if conflicts:
            issues.append({"reason": "cross_fold_audio_exclusion", "request_id": request,
                           "fold": fold, "conflicts_with": conflicts})
            continue
        kept[request] = split, "audio/" + row["src_file"]
        for key in keys:
            occupied.setdefault(key, (fold, request))
    return kept


def _text_candidates(rows, labels, issues):
    by_hash = defaultdict(list)
    for row in rows:
        by_hash[row["canonical_sha256"]].append(row)
    deduped = []
    for copies in by_hash.values():
        keeper = min(copies, key=lambda row: row["ordinal"])
        deduped.append(keeper)
        if len(copies) == 1:
            continue
        ids = [row["candidate_id"] for row in copies]
        counts = Counter(labels[item]["value"] for item in ids)
        original = labels[keeper["candidate_id"]]
        original.update(value=1 if counts[1] > counts[-1] else -1 if counts[-1] > counts[1] else None,
                        vote_counts=dict(counts), rater_count=None, raw_values=[labels[item]["value"] for item in ids])
        issues.append({"reason": "folded_duplicate_text_candidate", "kept": ids[0], "candidate_ids": ids,
                       "uncertain": original["value"] is None})
    return sorted(deduped, key=lambda row: row["ordinal"])


def _load_review(path):
    if path is None:
        return {"session_groups": [], "decisions": []}
    return json.loads(path.read_text(encoding="utf-8-sig"))


def review_key(kind, left, right):
    return hashlib.sha256(json_bytes([kind, *sorted((left, right))])).hexdigest()


def freeze_splits(audit, output, review=None):
    report = json.loads((audit / "audit_report.json").read_bytes())
    for name, digest in report["files"].items():
        if sha_file(audit / name) != digest:
            raise ValueError(f"audit manifest SHA-256 mismatch: {name}")
    conditions = read_rows(audit / "conditions.jsonl")
    candidates = read_rows(audit / "candidates.jsonl")
    labels = {row["candidate_id"]: row for row in read_rows(audit / "labels.jsonl")}
    pools = defaultdict(list)
    for row in candidates:
        pools[row["request_id"]].append(row)
    audio = [row for row in conditions if row["task"] == "audio"]
    text = [row for row in conditions if row["task"] == "text"]
    user = {row["request_id"] for row in text if row["subset"] == "uservoted"}
    text_samples = [row for row in candidates if row["task"] == "text"]
    text_map = {row["request_id"]: row for row in text}
    groups = Groups(text_map)
    _linked(groups, _keys(text, text_samples))
    rules = _load_review(review)
    for session in rules["session_groups"]:
        requests = session["requests"]
        if not session["evidence"] or len(requests) < 2:
            raise ValueError("verified sessions require evidence and at least two requests")
        for request in requests[1:]:
            groups.connect(requests[0], request)
        for request in requests:
            text_map[request]["verified_session"] = session["session_id"]
    issues = []
    near = list(_prompt_screen(text, text_samples)) + list(_wave_screen(candidates))
    decisions = {item["key"]: item for item in rules["decisions"]}
    handled = set()
    audio_near_links = defaultdict(list)
    for entry in near:
        left, right = entry["left_requests"], entry["right_requests"]
        key = review_key(entry["kind"], entry["left"], entry["right"])
        handled.add(key)
        rule = decisions.get(key)
        if rules.get("require_all_decisions") and rule is None:
            raise ValueError(f"unreviewed {entry['kind']} near-duplicate edge: {key}")
        if rule is not None and (rule["action"] not in ("distinct", "merge") or not rule["evidence"]):
            raise ValueError("near-duplicate decisions require merge/distinct evidence")
        action = rule["action"] if rule else "merge"
        entry["review_key"] = key
        entry["evidence"] = rule["evidence"] if rule else "conservative fixed screen"
        if entry["kind"] == "waveform" and left[0].startswith("audio/"):
            entry["decision"] = action
            if action == "merge":
                for request in left + right:
                    audio_near_links[request].append(("near_waveform", key))
            continue
        roots = {groups.root(request) for request in left + right}
        if action == "merge":
            for request in left + right:
                groups.connect(left[0], request)
        entry["decision"] = "already_grouped" if len(roots) == 1 else action
    if set(decisions) - handled:
        raise ValueError("review file includes edges absent from the audited snapshot")
    audio_assign = _audio_assignment(audio, pools, issues, audio_near_links)
    grouped = defaultdict(list)
    user_groups = defaultdict(list)
    for row in text:
        request = row["request_id"]
        group = groups.root(request)
        grouped[group].append(request)
        if request in user:
            user_groups[group].append(request)
        pools[request] = _text_candidates(pools[request], labels, issues)
    text_assign = _text_assignment(user_groups, pools, labels)
    expected = {**audio_assign}
    for group, requests in grouped.items():
        split = text_assign.get(group, AUX)
        group_id = "text/" + hashlib.sha256(json_bytes(sorted(requests))).hexdigest()
        for request in requests:
            if request in user:
                expected[request] = (split, group_id)
            elif split in ("validation", "test"):
                issues.append({"reason": "expert_overlaps_uservoted_holdout", "request_id": request,
                               "group_id": group_id, "overlap_split": split})
            else:
                expected[request] = (AUX, group_id)
    by_split = {}
    key_splits = {}
    for split in (*SPLITS, AUX):
        rows = [row for row in conditions if expected.get(row["request_id"], (None,))[0] == split]
        for row in rows:
            row["group_id"] = expected[row["request_id"]][1]
        samples = [row for condition in rows for row in pools[condition["request_id"]]]
        for row in samples:
            row["group_id"] = expected[row["request_id"]][1]
        if split in SPLITS and {row["task"] for row in rows} != {"audio", "text"}:
            raise ValueError(f"both tasks require non-empty {split} splits")
        if split in SPLITS:
            keys = list(_keys(rows, samples))
            keys.extend((("group_id", row["group_id"]), row["request_id"]) for row in rows)
            keys.extend((key, row["request_id"]) for row in rows for key in audio_near_links[row["request_id"]])
            for key, request in keys:
                previous = key_splits.setdefault(key, split)
                if previous != split:
                    raise ValueError(f"split leakage: {request}, {key[0]}, {previous}/{split}")
        by_split[split] = (rows, samples)
    output.mkdir(parents=True, exist_ok=False)
    group_rows = {(group_id, split, row["task"]) for row in conditions
                  if (assignment := expected.get(row["request_id"])) for split, group_id in [assignment]}
    cfg = report["config"]
    write_rows(output / "splits.jsonl", [
        {"group_id": group, "split": split, "task": task, "policy_version": POLICY,
         "dataset_revision": cfg["sound2hap" if task == "audio" else "hapticgen"]["revision"]}
        for group, split, task in sorted(group_rows)
    ])
    write_rows(output / "split_issues.jsonl", issues)
    write_rows(output / "near_duplicate_review.jsonl", near)
    stats = {}
    for split, (rows, samples) in by_split.items():
        directory = output / split
        directory.mkdir()
        write_rows(directory / "conditions.jsonl", rows)
        write_rows(directory / "candidates.jsonl", samples)
        write_rows(directory / "labels.jsonl", [labels[row["candidate_id"]] for row in samples])
        stats[split] = _split_statistics(rows, samples, labels)
    files = {path.relative_to(output).as_posix(): sha_file(path) for path in sorted(output.rglob("*.jsonl"))}
    identity = {
        "policy_version": POLICY, "seed": SEED, "audit_files": report["files"],
        "config": cfg, "review_sha256": hashlib.sha256(json_bytes(rules)).hexdigest(), "files": files,
    }
    split_id = "phase1-" + hashlib.sha256(json_bytes(identity)).hexdigest()
    write_json(output / "split_report.json", {
        "split_id": split_id, "split_sha256": files["splits.jsonl"], "identity": identity, "counts": stats,
        "text_connected_group_histogram": dict(Counter(len(items) for items in grouped.values())),
        "text_user_group_histogram": dict(Counter(len(items) for items in user_groups.values())),
        "text_session_evidence": rules.get("session_evidence"),
        "issues": dict(Counter(row["reason"] for row in issues)),
        "near_duplicate_screen": dict(Counter(f"{row['kind']}/{row['decision']}" for row in near)),
    })


def verify_split(frozen, split, names):
    report = json.loads((frozen / "split_report.json").read_bytes())
    identity = report["identity"]
    calculated = "phase1-" + hashlib.sha256(json_bytes(identity)).hexdigest()
    if report["split_id"] != calculated or report["split_sha256"] != identity["files"]["splits.jsonl"]:
        raise ValueError("invalid split report fingerprint")
    if sha_file(frozen / "splits.jsonl") != report["split_sha256"]:
        raise ValueError("splits.jsonl SHA-256 mismatch")
    for name in names:
        relative = f"{split}/{name}"
        if sha_file(frozen / relative) != identity["files"][relative]:
            raise ValueError(f"frozen manifest SHA-256 mismatch: {relative}")
    return report

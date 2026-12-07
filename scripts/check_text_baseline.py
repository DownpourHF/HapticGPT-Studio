"""Independently recompute published Phase 5 metrics from development exports."""

import argparse
import json
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path

import numpy as np


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def check(value, expected, context):
    if isinstance(expected, (float, int)) and isinstance(value, (float, int)):
        matches = isclose(value, expected, abs_tol=1e-12)
    else:
        matches = value == expected
    if not matches:
        raise ValueError(f"{context}: calculated {value!r} differs from reported {expected!r}")


def classification(scored):
    bins = defaultdict(lambda: [0, 0])
    for score, label in scored:
        bins[score][label] += 1
    positives = sum(label for _, label in scored)
    negatives = len(scored) - positives
    wins = seen_negative = seen_positive = count = precision_sum = 0
    for value in sorted(bins):
        neg, pos = bins[value]
        wins += pos * (seen_negative + neg / 2)
        seen_negative += neg
    for value in sorted(bins, reverse=True):
        neg, pos = bins[value]
        seen_positive += pos
        count += neg + pos
        precision_sum += pos * seen_positive / count
    return {"auroc": wins / (positives * negatives), "auprc": precision_sum / positives,
            "brier": sum((score - label) ** 2 for score, label in scored) / len(scored)}


def verify(directory):
    validation = directory / "validation"
    methods = json.loads((validation / "summary.json").read_bytes())
    intervals = json.loads((validation / "bootstrap.json").read_bytes())
    original = read_rows(validation / "source-votes.jsonl")
    votes = {row["candidate_id"]: row for row in original}
    candidates = read_rows(validation / "evaluation-labels.jsonl")
    predictions = read_rows(validation / "predictions.jsonl")
    prompt_outputs = read_rows(validation / "prompt-results.jsonl")
    prompts = {row["request_id"]: row for row in read_rows(validation / "conditions.jsonl")}
    check(len(votes), len(original), "original identities")
    scores = {(row["method"], row["candidate_id"]): row for row in predictions}
    check(len(scores), len(predictions), "prediction identities")
    selections = {(row["method"], row["request_id"]): row for row in prompt_outputs}
    check(len(selections), len(methods) * len(prompts), "prompt outputs")
    by_prompt = defaultdict(list)
    used = set()
    for row in candidates:
        source = [votes[key] for key in row["source_candidate_ids"]]
        for vote in source:
            check(vote["canonical_sha256"], row["canonical_sha256"], "folded canonical identity")
            check(vote["request_id"], row["request_id"], "folded prompt identity")
            if vote["candidate_id"] in used:
                raise ValueError("duplicate vote assignment")
            used.add(vote["candidate_id"])
        counts = [sum(vote["original_vote"] == sign for vote in source) for sign in (-1, 1)]
        check(row["positive_votes"], counts[1], "positive votes")
        check(row["negative_votes"], counts[0], "negative votes")
        check(row["label"], None if all(counts) else int(counts[1] > 0), "label")
        check(row["group_id"], prompts[row["request_id"]]["group_id"], "frozen group")
        by_prompt[row["request_id"]].append(row)
    check(used, set(votes), "raw vote coverage")

    expected_score_keys = {(method, row["candidate_id"]) for method in set(methods) - {"uniform_random", "human_oracle"}
                           for row in candidates}
    check(set(scores), expected_score_keys, "prediction coverage")
    choices = {}
    for method, table in methods.items():
        have_scores = method not in ("uniform_random", "human_oracle")
        top, mixed, positive, scored, total_pairs, same_pairs = [], [], [], [], [], []
        expected_choices = {}
        for request, rows in by_prompt.items():
            pos = [row for row in rows if row["label"] == 1]
            neg = [row for row in rows if row["label"] == 0]
            eligible = pos + neg
            if have_scores:
                values = {}
                for row in eligible:
                    prediction = scores[method, row["candidate_id"]]
                    for field in ("request_id", "group_id", "ordinal", "generator_id"):
                        check(prediction[field], row[field], f"{method} prediction {field}")
                    values[row["candidate_id"]] = prediction["probability"]
                    scored.append((prediction["probability"], row["label"]))
                sort = sorted(eligible, key=lambda row: (-values[row["candidate_id"]], row["ordinal"]))
                which = sort[0] if sort else None
                expected = which["label"] if which else None
            elif method == "human_oracle":
                which = min(pos, key=lambda row: row["ordinal"]) if pos else None
                expected = int(bool(pos)) if eligible else None
            else:
                which = None
                expected = len(pos) / len(eligible) if eligible else None
            actual = selections[method, request]
            check(actual["top1"], expected, f"{method} {request} top1")
            check(actual["selected_candidate_id"], which["candidate_id"] if which else None, "selection identity")
            if expected is not None:
                top.append(expected)
                expected_choices[request] = expected
                if pos:
                    positive.append(expected)
                if pos and neg:
                    mixed.append(expected)
            current, same = [], []
            for pos_row, neg_row in product(pos, neg):
                if have_scores:
                    diff = values[pos_row["candidate_id"]] - values[neg_row["candidate_id"]]
                    outcome = (1 + (diff > 0) - (diff < 0)) / 2
                else:
                    outcome = 1 if method == "human_oracle" else 0.5
                current.append(outcome)
                if pos_row["generator_id"] and pos_row["generator_id"] == neg_row["generator_id"]:
                    same.append(outcome)
            total_pairs.extend(current)
            same_pairs.extend(same)
            check(actual["pair_correct"], sum(current), "pair wins")
            check(actual["pair_count"], len(current), "pair count")
            check(actual["same_generator_pair_correct"], sum(same), "same-generator pair wins")
            check(actual["same_generator_pair_count"], len(same), "same-generator pair count")
        computed = {"top1": sum(top) / len(top), "mixed_top1": sum(mixed) / len(mixed),
                    "positive_pool_top1": sum(positive) / len(positive), "valid_prompts": len(top),
                    "pair_accuracy": sum(total_pairs) / len(total_pairs), "pair_count": len(total_pairs),
                    "same_generator_pair_accuracy": sum(same_pairs) / len(same_pairs),
                    "same_generator_pair_count": len(same_pairs)}
        if have_scores:
            computed.update(classification(scored))
            computed["positive_prevalence"] = sum(label for _, label in scored) / len(scored)
        for key, value in computed.items():
            check(value, table[key], f"{method} {key}")
        choices[method] = expected_choices

    groups = defaultdict(list)
    for request in choices["uniform_random"]:
        groups[prompts[request]["group_id"]].append(request)
    ordered = [groups[key] for key in sorted(groups)]
    rng = np.random.default_rng(2026)
    draws = [[request for i in take for request in ordered[i]]
             for take in rng.integers(len(ordered), size=(2000, len(ordered)))]
    for method, values in choices.items():
        for name, reference in (("top1", dict.fromkeys(values, 0)), ("vs_uniform", choices["uniform_random"])):
            estimates = [sum(values[key] - reference[key] for key in draw) / len(draw) for draw in draws]
            expected = intervals[method][name]
            for a, b in zip(np.percentile(estimates, [2.5, 97.5]), expected["ci95"], strict=True):
                check(float(a), b, f"{method} {name} bootstrap")
            check(expected["valid_draws"], len(draws), "group bootstrap draws")
    return {"status": "verified", "methods": len(methods), "validation_candidates": len(candidates),
            "candidate_predictions": len(scores), "prompt_selections": len(selections),
            "original_votes": len(votes), "bootstrap_draws_per_comparison": len(draws), "groups": len(ordered)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(verify(args.baseline), file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()

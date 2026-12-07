"""Prompt-weighted selection, classification, within-prompt ranking and group inference."""

from collections import Counter

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .text_replay import pairs


def mean(values):
    return float(np.mean(values)) if len(values) else None


def evaluate(conditions, pools, labels, scores, policy):
    expected = {c["candidate_id"] for pool in pools.values() for c in pool}
    if set(labels) != expected:
        raise ValueError("evaluation label coverage differs from candidates")
    if policy == "rank":
        if scores is None or set(scores) != expected:
            raise ValueError("prediction coverage differs from candidates")
        if not all(np.isfinite(score) and 0 <= score <= 1 for score in scores.values()):
            raise ValueError("predictions must be finite probabilities")
    elif policy not in ("oracle", "uniform"):
        raise ValueError(f"unknown policy: {policy}")

    prompt_rows = []
    actual, predictions = [], []
    for request, pool in pools.items():
        valid = [row for row in pool if labels[row["candidate_id"]]["label"] is not None]
        ids = [row["candidate_id"] for row in valid]
        y = [labels[candidate]["label"] for candidate in ids]
        positives = sum(y)
        if any(value not in (0, 1) for value in y):
            raise ValueError("expected binary labels or uncertainty")
        ranks = None
        if policy == "rank":
            ranks = sorted(valid, key=lambda row: (-scores[row["candidate_id"]], row["ordinal"]))
            predictions.extend(scores[candidate] for candidate in ids)
        actual.extend(y)
        selected = ranks[0]["candidate_id"] if ranks else None
        if policy == "oracle" and positives:
            selected = min((row for row in valid if labels[row["candidate_id"]]["label"] == 1),
                           key=lambda row: row["ordinal"])["candidate_id"]
        top = (None if not ids else positives / len(ids) if policy == "uniform"
               else int(positives > 0) if policy == "oracle" else labels[selected]["label"])
        ranking = {}
        for name, within in (("pair", False), ("same_generator_pair", True)):
            compared = pairs(pool, labels, same_generator=within)
            if policy == "rank":
                wins = sum(1 if scores[pos] > scores[neg] else 0.5 if scores[pos] == scores[neg] else 0
                           for pos, neg in compared)
            else:
                wins = len(compared) * (1 if policy == "oracle" else 0.5)
            ranking.update({f"{name}_correct": wins, f"{name}_count": len(compared)})
        prompt_rows.append({"request_id": request, "group_id": conditions[request]["group_id"],
                            "candidates": len(pool), "known": len(ids), "positive": positives,
                            "pool_type": "uncertain_only" if not ids else "all_negative" if not positives
                            else "all_positive" if positives == len(ids) else "mixed",
                            "selected_candidate_id": selected, "top1": top,
                            "ranking_order": [row["candidate_id"] for row in ranks] if ranks is not None else None,
                            **ranking})
    valid_rows = [row for row in prompt_rows if row["known"]]
    result = {"top1": mean([row["top1"] for row in valid_rows]),
              "mixed_top1": mean([row["top1"] for row in valid_rows if row["pool_type"] == "mixed"]),
              "positive_pool_top1": mean([row["top1"] for row in valid_rows if row["positive"]]),
              "oracle_top1": mean([int(row["positive"] > 0) for row in valid_rows]),
              "positive_prevalence": mean(actual), "prompts": len(prompt_rows), "valid_prompts": len(valid_rows),
              "groups": len({row["group_id"] for row in valid_rows}),
              "candidates": len(expected), "valid_candidates": len(actual),
              "prompt_pool_types": dict(Counter(row["pool_type"] for row in prompt_rows)),
              "auroc": None, "auprc": None, "brier": None}
    if predictions:
        result["brier"] = float(brier_score_loss(actual, predictions))
        if len(set(actual)) == 2:
            result.update(auroc=float(roc_auc_score(actual, predictions)),
                          auprc=float(average_precision_score(actual, predictions)))
    for name in ("pair", "same_generator_pair"):
        count = sum(row[f"{name}_count"] for row in valid_rows)
        has_pair = [row for row in valid_rows if row[f"{name}_count"]]
        result.update({
            f"{name}_count": count, f"{name}_prompt_count": len(has_pair),
            f"{name}_accuracy": sum(row[f"{name}_correct"] for row in has_pair) / count if count else None,
            f"{name}_prompt_macro": mean([row[f"{name}_correct"] / row[f"{name}_count"] for row in has_pair]),
        })
    return result, prompt_rows


def group_bootstrap(prompt_rows, compare_rows=None, *, draws=2000, seed=2026):
    groups = {}
    if compare_rows is not None:
        comparison = {row["request_id"]: row for row in compare_rows}
        if (len(comparison) != len(prompt_rows)
                or set(comparison) != {row["request_id"] for row in prompt_rows}):
            raise ValueError("bootstrap comparison prompt coverage mismatch")
    for row in prompt_rows:
        group = row["group_id"]
        value = row["top1"]
        if compare_rows is not None:
            other = comparison[row["request_id"]]
            if other["group_id"] != group or (value is None) != (other["top1"] is None):
                raise ValueError("bootstrap comparison group or label coverage mismatch")
            if value is not None:
                value -= other["top1"]
        if value is not None:
            total, count = groups.get(group, (0.0, 0))
            groups[group] = total + value, count + 1
    if not groups:
        return {"estimate": None, "ci95": None, "valid_draws": 0, "groups": 0, "draws": draws, "seed": seed}
    totals, counts = np.asarray([groups[key] for key in sorted(groups)]).T
    sampled = np.random.default_rng(seed).integers(len(totals), size=(draws, len(totals)))
    distribution = totals[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    return {"estimate": float(totals.sum() / counts.sum()),
            "ci95": np.quantile(distribution, [0.025, 0.975]).tolist(), "valid_draws": draws,
            "groups": len(groups), "draws": draws, "seed": seed}

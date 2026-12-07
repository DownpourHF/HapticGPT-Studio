"""Validation metrics, human agreement and paired source-group inference."""

from itertools import combinations

import numpy as np
from scipy.stats import rankdata

from .data import pair_preferences


def spearman(left, right):
    a, b = rankdata(left) - (len(left) + 1) / 2, rankdata(right) - (len(right) + 1) / 2
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a @ b) / denom) if denom > 0 else None


def evaluate(ratings, scores, hashes, gaps, *, choice=None, calibrated=False, policy="rank"):
    if (ratings.ndim != 2 or ratings.shape != hashes.shape or not ratings.size
            or not np.isfinite(ratings).all()):
        raise ValueError("invalid rating or hash arrays")
    if scores is not None and (scores.shape != ratings.shape or not np.isfinite(scores).all()):
        raise ValueError("invalid score array")
    if policy == "oracle":
        choice = ratings.argmax(axis=1)
    elif policy == "random":
        if scores is not None or choice is not None:
            raise ValueError("expected uniform random policy without scores or selections")
    elif choice is None:
        if scores is None:
            raise ValueError("ranking requires scores")
        choice = scores.argmax(axis=1)  # Pools are sorted by frozen ordinal.
    maximum = ratings.max(axis=1)
    if choice is None:
        selected = ratings.mean(axis=1)
        top = (ratings == maximum[:, None]).mean(axis=1)
    else:
        selected = ratings[np.arange(len(ratings)), choice]
        top = selected == maximum
    detail = {"selected_rating": selected, "regret": maximum - selected, "top1": top}
    result = {key: float(values.mean()) for key, values in detail.items()}
    result.update(requests=len(ratings), candidates=ratings.size, mae=None, rmse=None,
                  spearman_global=None, spearman_request_macro=None, spearman_defined_requests=0)
    if scores is not None:
        error = scores - ratings
        if calibrated:
            result.update(mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.mean(error**2))))
        result["spearman_global"] = spearman(ratings.ravel(), scores.ravel())
        within = [value for a, b in zip(ratings, scores) if (value := spearman(a, b)) is not None]
        result["spearman_request_macro"] = float(np.mean(within)) if within else None
        result["spearman_defined_requests"] = len(within)
    left, right = np.asarray(list(combinations(range(ratings.shape[1]), 2))).T
    comparison = np.sign(scores[:, left] - scores[:, right]) if scores is not None else None
    result["pairwise"] = {}
    for gap in gaps:
        preferences = pair_preferences(ratings, hashes, gap)
        valid = preferences != 0
        count = valid.sum(axis=1)
        covered = count > 0
        accuracy = None
        if covered.any():
            if policy in ("random", "oracle"):
                accuracy = 0.5 if policy == "random" else 1.0
            elif comparison is not None:
                hits = ((comparison == preferences) + 0.5 * (comparison == 0)) * valid
                accuracy = float(np.mean(hits.sum(axis=1)[covered] / count[covered]))
        result["pairwise"][str(gap)] = {"accuracy": accuracy, "pairs": int(count.sum()),
                                        "possible_pairs": int(valid.size), "requests": int(covered.sum())}
    detail["choice"] = choice
    return result, detail


def paired_bootstrap(delta, sources, draws, seed):
    sources = np.asarray(sources)
    delta = np.asarray(delta)
    if delta.ndim != 1 or sources.shape != delta.shape or not delta.size or not np.isfinite(delta).all() or draws < 1:
        raise ValueError("invalid paired bootstrap inputs")
    groups, indices = np.unique(sources, return_inverse=True)
    sums = np.bincount(indices, weights=delta)
    counts = np.bincount(indices)
    rng = np.random.default_rng(seed)
    chosen = rng.integers(len(groups), size=(draws, len(groups)))
    estimates = sums[chosen].sum(axis=1) / counts[chosen].sum(axis=1)
    return {"difference": float(np.mean(delta)), "ci95": np.quantile(estimates, [0.025, 0.975]).tolist(),
            "draws": draws, "groups": len(groups), "seed": seed}


def rater_agreement(initial, hashes, gap):
    a, b = initial[:, :, 0], initial[:, :, 1]
    x, y = pair_preferences(a, hashes, gap), pair_preferences(b, hashes, gap)
    eligible = (x != 0) & (y != 0)
    count = eligible.sum(axis=1)
    covered = count > 0
    top_a = a == a.max(axis=1, keepdims=True)
    top_b = b == b.max(axis=1, keepdims=True)
    return {"initial_mae": float(np.abs(a - b).mean()),
            "initial_rmse": float(np.sqrt(np.mean((a - b)**2))),
            "signed_initial_a_minus_b": float(np.mean(a - b)),
            "initial_spearman_pooled": spearman(a.ravel(), b.ravel()),
            "top1_set_intersection_rate": float((top_a & top_b).any(axis=1).mean()),
            "pair_gap_each_rater": gap, "both_eligible_pairs": int(eligible.sum()),
            "both_eligible_requests": int(covered.sum()), "requests": len(a),
            "pair_agreement_request_macro": float(np.mean(((x == y) & eligible).sum(axis=1)[covered]
                                                          / count[covered])) if covered.any() else None}

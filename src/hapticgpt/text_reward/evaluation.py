"""Reuse the Phase 5 evaluation contract for probabilities and ordering scores."""
import numpy as np
from scipy.stats import rankdata

from ..text_metrics import evaluate as phase5_evaluate, group_bootstrap


def evaluate(data, scores, kind):
    if kind == "ordering":
        if not scores or not all(np.isfinite(value) for value in scores.values()):
            raise ValueError("ordering scores must be finite and complete")
        # A monotonically ranked copy preserves every ordering, tie, AUROC and AUPRC.
        scores = dict(zip(scores, rankdata(list(scores.values())) / len(scores), strict=True))
    metrics, rows = phase5_evaluate(data.conditions, data.pools, data.labels, scores,
                                    {"probability": "rank", "ordering": "rank",
                                     "uniform": "uniform", "oracle": "oracle"}[kind])
    if kind == "ordering":
        metrics["brier"] = None
    return metrics, rows


def text_key(metric):
    return tuple(-metric[name] if metric[name] is not None else float("inf")
                 for name in ("top1", "auprc", "pair_accuracy"))


def paired_text(rows, control, statistics):
    return group_bootstrap(rows, control, **statistics)

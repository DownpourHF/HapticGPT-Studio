"""Train-only statistical baselines plus evaluator-only random and oracle."""

import numpy as np


def ridge(train, val, labels, alpha):
    mean = train.mean(axis=0, dtype=np.float64)
    std = train.std(axis=0, dtype=np.float64)
    std[std < 1e-8] = 1
    z = (train - mean) / std
    intercept = labels.mean()
    weight = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (labels - intercept))
    return np.clip(((val - mean) / std) @ weight + intercept, 0, 100), {
        "mean": mean.tolist(), "scale": std.tolist(), "weight": weight.tolist(), "intercept": float(intercept),
        "alpha": alpha,
    }


def baselines(train, val, alpha):
    means = train.ratings.mean(axis=0)
    shape = val.ratings.shape
    fixed = int(means.argmax())
    yield "random", None, {"policy": "random"}, {}
    yield "global_mean", np.full(shape, train.ratings.mean()), {"calibrated": True}, {
        "mean": float(train.ratings.mean())}
    yield "generator_mean", np.broadcast_to(means, shape), {"calibrated": True}, {
        row["generator_id"]: float(means[i]) for i, row in enumerate(train.pools[0])}
    yield "best_fixed", None, {"choice": np.full(shape[0], fixed)}, {
        "generator_id": train.pools[0][fixed]["generator_id"], "train_mean": float(means[fixed])}
    yield "envelope", val.features["match"][..., :2].mean(axis=-1), {}, {}
    a, b = train.features, val.features
    audio = [np.repeat(part["audio_stats"][:, None], shape[1], axis=1) for part in (a, b)]
    for name, columns in (("context_ridge", ([audio[0]], [audio[1]])),
                          ("haptic_ridge", ([a["haptic_stats"]], [b["haptic_stats"]])),
                          ("audio_haptic_ridge", ([audio[0], a["haptic_stats"], a["match"]],
                                                 [audio[1], b["haptic_stats"], b["match"]]))):
        blocks = [np.concatenate(side, axis=-1) for side in columns]
        x, y = (block.reshape(-1, block.shape[-1]) for block in blocks)
        predicted, fit = ridge(x, y, train.ratings.ravel(), alpha)
        yield name, predicted.reshape(shape), {"calibrated": True}, fit
    yield "oracle", None, {"policy": "oracle"}, {}

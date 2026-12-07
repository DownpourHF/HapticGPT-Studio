"""Small trajectory encoders, training-only input scaling and audio reward objectives."""

from itertools import combinations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .features import AMPLITUDE_COLUMNS


def model_inputs(features, spec):
    keys = []
    for mode in ("audio", "haptic"):
        if spec[mode]:
            keys.extend((f"{mode}_spectrum", f"{mode}_stats"))
    if spec["match"]:
        keys.append("match")
    selected = {key: features[key] for key in keys}
    if not spec.get("explicit_amplitude", True):
        for key in ("audio_stats", "haptic_stats"):
            if key in selected:
                selected[key] = np.delete(selected[key], AMPLITUDE_COLUMNS, axis=-1)
        if "match" in selected:
            selected["match"] = selected["match"][..., :-1]
    return selected


def fit_scaler(features):
    scaler = {}
    for key, block in features.items():
        axes = (0, block.ndim - 1) if key == "audio_spectrum" else (
            (0, 1, block.ndim - 1) if key == "haptic_spectrum" else tuple(range(block.ndim - 1)))
        mean = block.mean(axis=axes, dtype=np.float64)
        scale = block.std(axis=axes, dtype=np.float64)
        scale[scale < 1e-7] = 1
        scaler[key] = {"mean": mean.tolist(), "scale": scale.tolist()}
    return scaler


def tensor_inputs(features, scaler, device):
    result = {}
    for key, block in features.items():
        params = scaler[key]
        mean, scale = (np.asarray(params[field], dtype=np.float32) for field in ("mean", "scale"))
        if key.endswith("_spectrum"):
            mean, scale = mean[:, None], scale[:, None]
        normalized = np.clip((block - mean) / scale, -8, 8)
        if not np.isfinite(normalized).all():
            raise ValueError(f"non-finite standardized values in {key}")
        result[key] = torch.as_tensor(normalized, device=device)
    return result


class TemporalEncoder(nn.Module):
    def __init__(self, channels, stats):
        super().__init__()
        self.convs = nn.Sequential(nn.Conv1d(channels, 16, 5, stride=2, padding=2), nn.GELU(),
                                   nn.Conv1d(16, 24, 5, stride=2, padding=2), nn.GELU())
        self.project = nn.Sequential(nn.Linear(96 + stats, 32), nn.LayerNorm(32), nn.GELU())

    def forward(self, spectrum, stats):
        hidden = self.convs(spectrum)
        length = hidden.shape[-1]
        # Equivalent to adaptive average pooling, using deterministic CUDA gradients.
        pooled = torch.stack([hidden[..., i * length // 4 : ((i + 1) * length + 3) // 4].mean(dim=-1)
                              for i in range(4)], dim=-1)
        return self.project(torch.cat((pooled.flatten(1), stats), dim=-1))


class HapticEncoder(TemporalEncoder):
    """Waveform-derived representation independent of the request modality."""


class AudioReward(nn.Module):
    def __init__(self, shapes, spec):
        super().__init__()
        self.audio = TemporalEncoder(shapes["audio_spectrum"][-2], shapes["audio_stats"][-1]) if spec["audio"] else None
        self.haptic = HapticEncoder(shapes["haptic_spectrum"][-2], shapes["haptic_stats"][-1]) if spec["haptic"] else None
        dim = 32 * (spec["audio"] + spec["haptic"] + (spec["audio"] and spec["haptic"]))
        dim += shapes["match"][-1] if spec["match"] else 0
        self.head = nn.Sequential(nn.Linear(dim, 32), nn.GELU(), nn.Dropout(0.15), nn.Linear(32, 1))

    def forward(self, arrays, count):
        if self.audio is not None:
            audio = self.audio(arrays["audio_spectrum"], arrays["audio_stats"])
            if self.haptic is None:  # Identical prediction for all candidates.
                return self.head(audio).expand(-1, count)
            audio = audio[:, None, :].expand(-1, count, -1)
        spectrum, stats = arrays["haptic_spectrum"], arrays["haptic_stats"]
        haptic = self.haptic(spectrum.flatten(0, 1), stats.flatten(0, 1)).reshape(len(spectrum), count, -1)
        options = [audio, haptic, audio * haptic] if self.audio is not None else [haptic]
        if "match" in arrays:
            options.append(arrays["match"])
        return self.head(torch.cat(options, dim=-1)).squeeze(-1)


def objective(logits, labels, preferences, spec, delta):
    reg = F.huber_loss(logits.sigmoid(), labels / 100, delta=delta, reduction="none").mean(dim=1).mean()
    left, right = zip(*combinations(range(logits.shape[1]), 2))
    mask = preferences != 0
    counts = mask.sum(dim=1)
    pair_loss = F.softplus(-preferences * (logits[:, left] - logits[:, right])) * mask
    rank = (pair_loss.sum(dim=1) / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)
    loss = {"regression": reg, "ranking": rank, "joint": reg + spec.get("lambda", 0) * rank}[spec["loss"]]
    return loss, reg, rank


def prediction_scores(model, arrays, count, spec):
    model.eval()
    with torch.inference_mode():
        logit = model(arrays, count)
        score = logit if spec["loss"] == "ranking" else logit.sigmoid() * 100
    return score.cpu().numpy()

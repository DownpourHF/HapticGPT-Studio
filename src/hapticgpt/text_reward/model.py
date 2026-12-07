"""Phase 6 text reward and shared task model."""
import torch
from torch import nn
from torch.nn import functional as F

from ..audio_reward.model import AudioReward, HapticEncoder


class TextReward(nn.Module):
    def __init__(self, width, stats, spec, haptic=None):
        super().__init__()
        self.text = (nn.Sequential(nn.Linear(width, 32), nn.LayerNorm(32), nn.GELU(),
                                   nn.Dropout(0.15)) if spec.get("text") else None)
        self.haptic = (haptic if haptic is not None else HapticEncoder(33, stats)) if spec["haptic"] else None
        inputs = 96 if self.text is not None and self.haptic is not None else 32
        self.head = nn.Sequential(nn.Linear(inputs, 32), nn.GELU(), nn.Dropout(0.15), nn.Linear(32, 1))

    def forward(self, x, count):
        text = self.text(x["text"]) if self.text is not None else None
        if self.haptic is None:
            return self.head(text).expand(-1, count)
        wave = self.haptic(x["haptic_spectrum"].flatten(0, 1),
                           x["haptic_stats"].flatten(0, 1)).reshape(-1, count, 32)
        if text is None:
            return self.head(wave).squeeze(-1)
        condition = text[:, None].expand_as(wave)
        return self.head(torch.cat((condition, wave, condition * wave), dim=-1)).squeeze(-1)


class Reward(nn.Module):
    def __init__(self, spec, text_shapes, audio_shapes):
        super().__init__()
        self.audio = (AudioReward(audio_shapes, {"audio": True, "haptic": True, "match": False})
                      if spec.get("audio") else None)
        self.text = (TextReward(*text_shapes, spec, self.audio.haptic if spec.get("shared") else None)
                     if "loss" in spec else None)
        if spec.get("transfer") == "frozen":
            self.text.haptic.requires_grad_(False)


def objective(logits, labels, pair_indices, spec):
    known = labels >= 0
    count = known.sum(1)
    point = F.binary_cross_entropy_with_logits(logits, labels.clamp_min(0), reduction="none")
    point = ((point * known).sum(1) / count.clamp_min(1)).sum() / (count > 0).sum().clamp_min(1)
    positive, negative = pair_indices.unbind(-1)
    legal = positive >= 0
    count = legal.sum(1)
    differences = logits.gather(1, positive.clamp_min(0)) - logits.gather(1, negative.clamp_min(0))
    rank = ((F.softplus(-differences) * legal).sum(1) / count.clamp_min(1)).sum()
    rank = rank / (count > 0).sum().clamp_min(1)
    return {"bce": point, "joint": point + spec.get("lambda", 0) * rank, "rank": rank}[spec["loss"]], point, rank

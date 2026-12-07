"""Checkpoint-verified inference for unlabeled audio and haptic WAVs."""

from dataclasses import dataclass
from pathlib import Path
import pickle
from time import perf_counter

import numpy as np
import torch

from ..datasets import write_json
from ..signals import CANONICAL_RATE, decode, to_canonical
from .features import CACHE_VERSION, PREPROCESS, describe, match_features, wav_features
from .model import model_inputs, prediction_scores, tensor_inputs
from .train import load_checkpoint


@dataclass(frozen=True)
class Member:
    path: Path
    sha256: str
    seed: int | None = None


def assemble_features(audio, haptics, config):
    return {
        "audio_spectrum": audio.spectrum[None], "audio_stats": audio.stats[None],
        "haptic_spectrum": np.asarray([[item.spectrum for item in haptics]]),
        "haptic_stats": np.asarray([[item.stats for item in haptics]]),
        "match": np.asarray([[match_features(audio, item, config["silence_rms"]) for item in haptics]]),
    }


class RewardScorer:
    def __init__(self, members: list[Member], device: str, *, frozen=None):
        if len(members) not in (1, 3):
            raise ValueError("provide one or three reward checkpoint/SHA-256 pairs")
        if len({member.sha256.lower() for member in members}) != len(members):
            raise ValueError("reward checkpoint SHA-256 values must be distinct")
        self.loaded, self.members = [], []
        self.device = device
        identity = None
        for member in members:
            try:
                model, saved = load_checkpoint(member.path, member.sha256, device)
                current = {key: saved[key] for key in
                           ("model_version", "feature_cache_version", "feature_config", "spec", "shapes")}
                seed = saved["seed"]
                if member.seed is not None and member.seed != seed:
                    raise ValueError(f"expected seed {member.seed}, loaded seed {seed}")
                if identity is not None and current != identity:
                    raise ValueError("incompatible ensemble architecture, model specification or feature configuration")
                if frozen is not None and current != frozen:
                    raise ValueError("checkpoint metadata differs from the evaluation freeze")
            except (OSError, ValueError, RuntimeError, KeyError, EOFError, TypeError, pickle.UnpicklingError) as error:
                raise ValueError(f"reward checkpoint load [{member.path}]: {error}") from error
            identity = current
            self.loaded.append((model, saved["scaler"]))
            self.members.append({"checkpoint": member.path.name, "sha256": member.sha256.lower(),
                                 "seed": seed, "epoch": saved["epoch"]})
        if len({member["seed"] for member in self.members}) != len(members):
            raise ValueError("ensemble members must have distinct training seeds")
        self.identity = identity
        self.config = identity["feature_config"]
        self.spec = identity["spec"]
        self.calibrated = self.spec["loss"] != "ranking"

    @property
    def score_kind(self):
        return "estimated_match_0_100" if self.calibrated else "unbounded_logit"

    def predict(self, features):
        inputs = model_inputs(features, self.spec)
        count = features["haptic_stats"].shape[1]
        outputs = np.asarray([
            prediction_scores(model, tensor_inputs(inputs, scaler, self.device), count, self.spec)
            for model, scaler in self.loaded
        ])
        if not np.isfinite(outputs).all():
            raise RuntimeError("reward member produced non-finite scores")
        return np.mean(outputs, axis=0), outputs

    def score_wavs(self, audio_path, candidate_paths):
        started = perf_counter()
        audio = wav_features(audio_path, "audio", self.config)
        rows, haptics, seen = [], [], {}
        for ordinal, path in enumerate(candidate_paths):
            wave, _ = to_canonical(decode(path))
            digest = wave.canonical_sha256
            duplicate = seen.get(digest)
            if duplicate is None:
                seen[digest] = ordinal
                haptics.append(describe(wave.samples, CANONICAL_RATE, "haptic", self.config))
            rows.append({"ordinal": ordinal, "canonical_sha256": digest, "origin": "generated_unrated",
                         "duplicate_of_ordinal": duplicate, "score": None, "member_predictions": None,
                         "rank": None, "selected": False})
        if not haptics:
            raise ValueError("provide at least one candidate WAV")
        features = assemble_features(audio, haptics, self.config)
        extracted = perf_counter()
        scores, outputs = self.predict(features)
        scored = perf_counter()
        ordinals = list(seen.values())
        for rank, index in enumerate(np.argsort(-scores[0], kind="stable"), 1):
            rows[ordinals[index]].update(score=float(scores[0, index]), rank=rank, selected=rank == 1,
                                         member_predictions=outputs[:, 0, index].tolist())
        result = {"members": self.members, "model_identity": self.identity, "preprocess": PREPROCESS,
                  "feature_cache_version": CACHE_VERSION, "score_kind": self.score_kind,
                  "aggregation": "arithmetic_mean", "tie_break": "ascending_ordinal",
                  "candidate_count": len(rows), "unique_candidates": len(haptics), "predictions": rows,
                  "timing_s": {"feature_extraction": extracted - started, "scoring": scored - extracted,
                               "ranking": perf_counter() - scored}}
        if len(self.members) == 1:
            result["checkpoint_sha256"] = self.members[0]["sha256"]
        return result


def score_wavs(audio_path: Path, candidate_paths: list[Path], checkpoint: Path, expected_sha: str, device: str):
    return RewardScorer([Member(checkpoint, expected_sha)], device).score_wavs(audio_path, candidate_paths)


def run(args):
    torch.set_num_threads(4)
    if len(args.checkpoint) != len(args.checkpoint_sha256):
        raise ValueError("supply one SHA-256 per checkpoint in the same order")
    members = [Member(path, digest) for path, digest in zip(args.checkpoint, args.checkpoint_sha256)]
    result = RewardScorer(members, args.device).score_wavs(args.audio, args.candidate)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "predictions.json", result)

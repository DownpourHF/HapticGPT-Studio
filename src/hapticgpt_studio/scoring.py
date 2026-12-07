"""Frozen V1/V2 model inference with an independent, content-keyed feature cache."""
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import torch

from hapticgpt.audio_reward.features import CACHE_VERSION, SignalFeatures, wav_features
from hapticgpt.audio_reward.inference import Member, RewardScorer, assemble_features
from hapticgpt.audio_reward.model import tensor_inputs
from hapticgpt.signals import decode, to_canonical
from hapticgpt.text_reward.data import encode, signal_features
from hapticgpt.text_reward.inference import open_models
from hapticgpt.sound2hap_worker import memory_bytes

from .cache import Cache, file_sha, identity


class RewardWorker:
    def __init__(self, spec, root):
        start = perf_counter()
        torch.set_num_threads(spec["threads"])
        self.cache = Cache(spec["cache_path"], spec["cache_bytes"])
        self.text, text_manifest = open_models(spec["text_manifest"], "cpu")
        self.audio = RewardScorer([Member(Path(x["path"]), x["sha256"], x["seed"])
                                   for x in spec["audio_manifest"]["members"]], "cpu",
                                  frozen=spec["audio_manifest"]["identity"])
        self.identity = {"text_models": [x["sha256"] for x in text_manifest["members"]],
                         "audio_models": self.audio.members, "load_s": perf_counter() - start,
                         "memory_bytes_after_load": memory_bytes(), "torch": torch.__version__}

    def _features(self, key, build):
        item, status = self.cache.get("features", key)
        if item is not None:
            with np.load(BytesIO(item[1]), allow_pickle=False) as arrays:
                return [arrays[name] for name in sorted(arrays.files)], status
        values = list(build())
        stream = BytesIO()
        np.savez_compressed(stream, *values)
        self.cache.put("features", key, {"version": "reward-features-v1"}, stream.getvalue())
        return values, status

    def score(self, command, progress):
        start = perf_counter()
        files = [Path(name) for name in command["paths"]]
        expected = command["wave_hashes"]
        waves = [to_canonical(decode(path))[0] for path in files]
        if expected != [wave.canonical_sha256 for wave in waves]:
            raise ValueError("reward input identity mismatch")
        if command["task"] == "text":
            saved = self.text[0][1]
            profile = saved["spec"].get("profile", "original")
            config = saved["features"]
            features, hit = self.collect(expected, "text-haptic", config, profile,
                                         lambda i: signal_features(waves[i], config, profile))
            spectrum, stats = zip(*features)
            batch = {"haptic_spectrum": np.asarray(spectrum)[None], "haptic_stats": np.asarray(stats)[None]}
            x = tensor_inputs(batch, saved["text_scaler"], "cpu")
            x["text"] = torch.as_tensor(encode([command["text"]], saved["tfidf_options"], saved["tfidf"]))
            extracted = perf_counter()
            with torch.inference_mode():
                outputs = np.asarray([model.text(x, len(waves))[0].sigmoid().cpu().numpy()
                                      for model, _ in self.text], dtype=np.float64)
            kind = "text_preference_probability"
            members = self.identity["text_models"]
        else:
            config = self.audio.config
            fields = tuple(SignalFeatures.__dataclass_fields__)
            audio = Path(command["input_path"])
            if file_sha(audio) != command["input_sha256"]:
                raise ValueError("audio reward input identity mismatch")

            def describe_path(path, mode):
                feature = wav_features(path, mode, config)
                return [getattr(feature, field) for field in fields]

            signal_rows, hit = self.collect(expected, "audio-reward-haptic", config, None,
                                            lambda i: describe_path(files[i], "haptic"))
            condition, audio_hits = self.collect([command["input_sha256"]], "audio-reward-context", config, None,
                                                 lambda _: describe_path(audio, "audio"))
            hit.extend(audio_hits)
            x = assemble_features(SignalFeatures(*condition[0]), [SignalFeatures(*x) for x in signal_rows], config)
            extracted = perf_counter()
            _, scores = self.audio.predict(x)
            outputs = scores[:, 0, :]
            kind = self.audio.score_kind
            members = self.identity["audio_models"]
        if not np.isfinite(outputs).all():
            raise ValueError("reward produced a non-finite score")
        return {"predictions": {"kind": kind, "means": outputs.mean(axis=0).tolist(),
                                "member_predictions": outputs.tolist(), "members": members,
                                "human_perception_verified": False}, "feature_cache": hit,
                "feature_s": extracted - start, "scoring_s": perf_counter() - extracted,
                "memory_bytes": memory_bytes()}

    def collect(self, hashes, kind, config, profile, build):
        pairs = []
        for index, digest in enumerate(hashes):
            key = identity([kind, digest, config, profile, CACHE_VERSION,
                            file_sha(Path(signal_features.__code__.co_filename)) if profile else None,
                            np.__version__, scipy.__version__])
            pairs.append(self._features(key, lambda: build(index)))
        return tuple(map(list, zip(*pairs)))

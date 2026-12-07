"""Offline AudioGen adapter. This module runs in the isolated Python 3.9 worker."""

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

GENERATOR_ID = "hapticgen_text_audiogen"


def sha_file(path):
    hashed = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hashed.update(chunk)
    return hashed.hexdigest()


class HapticGenAdapter:
    def __init__(self, settings, lock):
        self.timings = {}
        self.stage = "verify_resources"
        start = perf_counter()
        for resource in ("upstream", "weights", "t5"):
            directory = Path(settings[resource])
            for relative, expected in lock[resource].items():
                path = directory / relative
                if sha_file(path) != expected:
                    raise ValueError(f"SHA-256 mismatch: {path}")
            if resource in ("weights", "t5"):
                extras = sorted(path.name for path in directory.iterdir() if path.name not in lock[resource])
                if extras:
                    raise ValueError(f"unverified {resource} resources in {directory}: {extras}")
        upstream = Path(settings["upstream"])
        existing = {
            path.relative_to(upstream).as_posix()
            for path in (upstream / "audiocraft").rglob("*")
            if path.suffix in (".py", ".pyd", ".so")
        }
        if existing != {path for path in lock["upstream"] if path.startswith("audiocraft/")}:
            raise ValueError(f"upstream Python source inventory differs: {upstream}")
        self.timings["verify_resources_s"] = perf_counter() - start
        self.stage = "initialize_dependencies"
        start = perf_counter()
        os.environ.update(HAPTICGPT_T5_LARGE=settings["t5"], HF_HUB_OFFLINE="1",
                          TRANSFORMERS_OFFLINE="1", TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
        os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
        sys.path.insert(0, settings["upstream"])
        import torch
        import soundfile
        from audiocraft.models import AudioGen
        from audiocraft.modules import transformer
        from transformers import T5EncoderModel, T5Tokenizer

        torch.set_num_threads(settings["threads"])
        torch.use_deterministic_algorithms(True)
        self.torch = torch
        self.soundfile = soundfile
        self.environment = {"python": platform.python_version(), **{
            name: importlib.metadata.version(name) for name in
            ("torch", "torchaudio", "xformers", "numpy", "scipy", "soundfile", "transformers", "sentencepiece")
        }}
        self.timings["initialize_dependencies_s"] = perf_counter() - start
        self.stage = "load_checkpoints"
        start = perf_counter()

        def timed(loader, name):
            def load(*args, **kwargs):
                then = perf_counter()
                result = loader(*args, **kwargs)
                self.timings[name] = self.timings.get(name, 0) + perf_counter() - then
                return result
            return load

        with patch.object(T5EncoderModel, "from_pretrained", timed(T5EncoderModel.from_pretrained, "t5_encoder_s")), patch.object(
            T5Tokenizer, "from_pretrained", timed(T5Tokenizer.from_pretrained, "t5_tokenizer_s")
        ):
            self.model = AudioGen.get_pretrained(settings["weights"], device="cpu")
        self.timings["load_model_including_t5_s"] = perf_counter() - start
        self.timings["load_model_excluding_t5_s"] = (
            self.timings["load_model_including_t5_s"]
            - self.timings["t5_encoder_s"] - self.timings["t5_tokenizer_s"]
        )
        self.model_format = {"sample_rate_hz": int(self.model.sample_rate), "channels": int(self.model.audio_channels),
                             "token_frame_rate_hz": float(self.model.frame_rate),
                             "max_context_s": float(self.model.max_duration),
                             "attention_backend": transformer._efficient_attention_backend,
                             "lm_attention_modes": sorted({
                                 str(module.memory_efficient) for module in self.model.lm.modules()
                                 if isinstance(module, transformer.StreamingMultiheadAttention)
                             })}

    def generate(self, prompt, seed, duration, sampling):
        if duration > self.model.max_duration:
            raise ValueError(f"duration {duration} exceeds verified single-window context {self.model.max_duration}")
        self.model.set_generation_params(duration=duration, **sampling)
        self.torch.manual_seed(seed)
        with self.torch.inference_mode():
            return self.model.generate([prompt])


def load_lock(path):
    return json.loads(path.read_bytes())

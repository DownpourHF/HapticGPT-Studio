"""HapticGen device selection and stage timings for Studio workers."""
from contextlib import ExitStack
from importlib.metadata import version
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
from unittest.mock import patch

from hapticgpt.hapticgen_adapter import HapticGenAdapter, sha_file


class StudioHapticGen(HapticGenAdapter):
    def __init__(self, settings, lock):
        self.backend = settings["backend"]
        self.precision = settings["precision"]
        self.progress = None
        if self.backend == "cpu":
            super().__init__(settings, lock)
        else:
            self._initialize_cuda(settings, lock)

    def _initialize_cuda(self, settings, lock):
        # The Phase 7B text freeze fingerprints the entire CPU adapter source.
        # Keep the new CUDA resource and compatibility contract here.
        start = perf_counter()
        for resource in ("upstream", "weights", "t5"):
            directory = Path(settings[resource])
            expected = lock[resource]
            for name, digest in expected.items():
                if sha_file(directory / name) != digest:
                    raise ValueError(f"{resource} SHA-256 mismatch: {name}")
            if resource != "upstream" and set(expected) != {file.name for file in directory.iterdir()}:
                raise ValueError(f"{resource} directory differs from the verified inventory")
        upstream = Path(settings["upstream"])
        observed = {path.relative_to(upstream).as_posix()
                    for path in (upstream / "audiocraft").rglob("*") if path.suffix in (".py", ".pyd", ".so")}
        if observed != {path for path in lock["upstream"] if path.startswith("audiocraft/")}:
            raise ValueError("unverified AudioCraft source inventory")
        self.timings = {"verify_resources_s": perf_counter() - start}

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
        self.torch, self.soundfile = torch, soundfile
        self.environment = {"python": platform.python_version(), **{
            name: version(name) for name in
            ("torch", "torchaudio", "numpy", "scipy", "soundfile", "transformers", "sentencepiece")
        }}
        self.timings["initialize_dependencies_s"] = perf_counter() - start

        def timed_loader(loader, key):
            def load(*args, **kwargs):
                then = perf_counter()
                value = loader(*args, **kwargs)
                self.timings[key] = self.timings.get(key, 0) + perf_counter() - then
                return value
            return load

        start = perf_counter()
        with patch.object(T5EncoderModel, "from_pretrained", timed_loader(T5EncoderModel.from_pretrained, "t5_encoder_s")), patch.object(
            T5Tokenizer, "from_pretrained", timed_loader(T5Tokenizer.from_pretrained, "t5_tokenizer_s")
        ):
            self.model = self._load_cuda_model(AudioGen, settings["weights"])
        self.timings["load_model_including_t5_s"] = perf_counter() - start
        self.timings["load_model_excluding_t5_s"] = (
            self.timings["load_model_including_t5_s"] - self.timings["t5_encoder_s"] - self.timings["t5_tokenizer_s"])
        self.model_format = {"sample_rate_hz": int(self.model.sample_rate), "channels": int(self.model.audio_channels),
                             "token_frame_rate_hz": float(self.model.frame_rate),
                             "max_context_s": float(self.model.max_duration),
                             "attention_backend": transformer._efficient_attention_backend,
                             "lm_attention_modes": sorted({
                                 str(module.memory_efficient) for module in self.model.lm.modules()
                                 if isinstance(module, transformer.StreamingMultiheadAttention)
                             })}

    def _load_cuda_model(self, cls, weights):
        from audiocraft.models import loaders
        from audiocraft.modules import transformer
        from audiocraft.modules.conditioners import T5Conditioner
        from audiocraft.utils.autocast import TorchAutocast

        torch = self.torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()
        start_free, total = torch.cuda.mem_get_info()
        if start_free < 9 * 1024**3:
            raise RuntimeError(f"CUDA startup requires 9 GiB free; available {start_free} bytes")
        transformer.set_efficient_attention_backend("torch")
        precision = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}[self.precision]
        dtype = getattr(torch, precision)
        original = loaders.builders.get_lm_model

        def build_lm(config):
            config.dtype = precision
            # Keep the frozen T5 weights and text encoding on CPU. The frozen
            # conditioner projection and the autoregressive model use CUDA.
            config.device = "cpu"
            model = original(config)
            model = model.to(device="cuda", dtype=dtype)
            return model

        # The builder initializes tensors on CPU and copies them once. T5 is
        # deliberately unregistered by the original frozen conditioner.
        with patch.object(loaders.builders, "get_lm_model", build_lm):
            model = cls.get_pretrained(weights, device="cuda")

        def place_projection(conditioner):
            if not isinstance(conditioner, T5Conditioner) or conditioner.finetune:
                raise ValueError("the mixed-device worker requires a frozen T5 conditioner")

            def encode_on_cpu(inputs):
                embedding = conditioner.t5(**inputs).last_hidden_state
                projection = conditioner.output_proj
                mask = inputs["attention_mask"].to(projection.weight.device)
                embedding = projection(embedding.to(projection.weight)) * mask.unsqueeze(-1)
                return embedding, mask

            conditioner.forward = encode_on_cpu

        for conditioner in model.lm.condition_provider.conditioners.values():
            place_projection(conditioner)
        model.lm.cfg.device = "cuda"
        model.autocast = TorchAutocast(enabled=dtype != torch.float32, device_type="cuda", dtype=dtype)
        self.environment.update(cuda_runtime=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                                architecture=list(torch.cuda.get_device_capability()),
                                gpu_total_bytes=total, gpu_free_before_load_bytes=start_free,
                                text_encoder_device="cpu", codec_device="cuda")
        return model

    def resources(self):
        if self.backend == "cpu":
            return {}
        allocated = self.torch.cuda.max_memory_allocated()
        reserved = self.torch.cuda.max_memory_reserved()
        free, total = self.torch.cuda.mem_get_info()
        return {"gpu_peak_allocated_bytes": allocated, "gpu_peak_reserved_bytes": reserved,
                "gpu_free_after_request_bytes": free, "gpu_total_bytes": total}

    def generate(self, prompt, seed, duration, sampling):
        self.inference_timings = {}

        def timed(method, key):
            def call(*args, **kwargs):
                then = perf_counter()
                result = method(*args, **kwargs)
                if self.backend == "cuda":
                    self.torch.cuda.synchronize()
                self.inference_timings[key] = self.inference_timings.get(key, 0) + perf_counter() - then
                return result
            return call

        provider = self.model.lm.condition_provider
        with ExitStack() as stack:
            for obj, attr, key in (
                (provider, "tokenize", "text_tokenize_s"),
                (provider, "forward", "text_encode_s"),
                (self.model, "_generate_tokens", "tokens_and_decode_including_text_s"),
                (self.model.compression_model, "decode", "codec_decode_s"),
            ):
                stack.enter_context(patch.object(obj, attr, timed(getattr(obj, attr), key)))
            output = super().generate(prompt, seed, duration, sampling)
        if self.progress is not None:
            self.progress("validating")
        return output

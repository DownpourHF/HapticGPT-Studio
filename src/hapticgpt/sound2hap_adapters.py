"""Adapters for the pinned Sound2Hap modules, imported only in their worker."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from time import perf_counter
from typing import Protocol

import numpy as np
import soundfile as sf
import torch
import torchaudio

from .datasets import sha_file
from .signals import CANONICAL_RATE, Waveform, write_float_wav


class AudioGeneratorAdapter(Protocol):
    revision: str
    weight_sha256: str | None
    metadata: dict
    profile: dict

    def generate(self, mono: torch.Tensor, input_rate: int, destination: Path) -> tuple[dict, float]:
        """Write native output and return generator metadata and compute seconds."""
        ...


def verify_files(root: Path, files: dict[str, str]) -> None:
    for relative, expected in files.items():
        path = root / relative
        actual = (
            hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            if path.suffix == ".py" else sha_file(path)
        )
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot import pinned module {path}")
    module = importlib.util.module_from_spec(spec)
    search_path = sys.path[:]
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = search_path
    return module


class Sound2HapModel:
    def __init__(self, number: int, upstream: Path, weights: Path, lock: dict):
        source = f"Sound2Hap_Models/inference_model{number}.py"
        weight = f"best_model{number}.pth"
        verify_files(upstream, {source: lock["sound2hap_files"][source]})
        verify_files(weights, {weight: lock["weights"][weight]})
        self.weight_sha256 = lock["weights"][weight]
        self.revision = lock["sound2hap_revision"]
        module = load_module(f"sound2hap_model{number}", upstream / source)
        checkpoint = weights / weight
        legacy = torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint)
        safe = {
            "numpy.core.multiarray.scalar": (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
            "numpy.dtype": np.dtype,
        }
        if (number == 1 and legacy) or not set(legacy) <= safe.keys():
            raise ValueError(f"unexpected checkpoint globals in {checkpoint}: {legacy}")
        allowed = [safe[name] for name in legacy]
        if number == 2:
            allowed.append(np.dtypes.Float64DType)
        with torch.serialization.safe_globals(allowed):
            self.model = module.AudioToVibrationInference(str(checkpoint), device="cpu")
        self.metadata = {
            "checkpoint_load": "strict_weights_only", "legacy_globals": sorted(legacy),
            "encodec_revision": lock["encodec_revision"], "encodec_weight_sha256": lock["weights"][CODEC],
        }
        self.profile = {
            "id": "s2h_upstream_model_v1", "channel_mix": "mean", "model_input_rate_hz": 24000,
            "input_resampling": "torchaudio_sinc_hann", "input_normalization": "peak",
            "postprocess": ["highpass_10hz", "highpass_20hz_q_0.707", "lowpass_400hz_q_0.707",
                            "tanh", "torchaudio_resample_8000hz", "upstream_peak_normalize"],
            "raw_format": "pcm_f32le",
        }

    def generate(self, mono: torch.Tensor, input_rate: int, destination: Path) -> tuple[dict, float]:
        start = perf_counter()
        with torch.inference_mode():
            signal = torchaudio.functional.resample(mono, input_rate, 24000) if input_rate != 24000 else mono
            peak = signal.abs().max()
            if not torch.isfinite(peak) or peak <= 0:
                raise ValueError("model input has no finite nonzero signal after resampling")
            latent_output = self.model.generate_vibration((signal / peak).unsqueeze(0))
            vibration = self.model.postprocess_vibration(latent_output, CANONICAL_RATE)
        if vibration.ndim != 2 or vibration.shape[0] != 1:
            raise ValueError(f"expected a mono model output, got {vibration.shape}")
        compute_s = perf_counter() - start
        write_float_wav(destination, Waveform.from_samples(vibration[0].tolist()))
        return {"decoder_rate_hz": 24000, "decoder_frames": latent_output.shape[-1]}, compute_s


class Sound2HapEnvelope:
    weight_sha256 = None
    metadata: dict = {}

    def __init__(self, upstream: Path, lock: dict):
        algorithms = "Signal_Processing_Algorithms"
        source = f"{algorithms}/HapticGen.py"
        normalize = f"{algorithms}/utils/normalization.py"
        verify_files(upstream, {name: lock["sound2hap_files"][name] for name in (source, normalize)})
        sys.path.insert(0, str(upstream / algorithms))
        self.module = load_module("sound2hap_audio_envelope", upstream / source)
        self.revision = lock["sound2hap_revision"]
        self.profile = {
            "id": "s2h_upstream_envelope_v1", "channel_mix": "mean", "input_resampling": "none",
            "input_normalization": "peak", "rms_window_s": 0.01,
            "base_frequency_hz": 200, "frequency_offset": "(instantaneous_amplitude - 0.3) * 100 Hz",
            "raw_format": "pcm_s16le", "raw_quantization": "upstream_libsndfile_pcm16_saturation",
        }

    def generate(self, mono: torch.Tensor, input_rate: int, destination: Path) -> tuple[dict, float]:
        start = perf_counter()
        normalized = self.module.normalize_audio(
            mono, normalize=True, strategy="peak", peak_clip_headroom_db=0, peak_normalize_db_clamp=0,
        )
        vibration = self.module.amp_env_on_wav_norm(normalized.numpy(), input_rate, CANONICAL_RATE)
        if not np.isfinite(vibration).all():
            raise ValueError("nonfinite envelope output")
        compute_s = perf_counter() - start
        sf.write(destination, vibration, CANONICAL_RATE, subtype="PCM_16")
        return {
            "peak_before_pcm16": float(np.max(np.abs(vibration))),
            "frames_outside_pcm16_range": int(np.count_nonzero(
                (vibration < -1) | (vibration > 32767 / 32768)
            )),
        }, compute_s


CODEC = "encodec_24khz-d7cc33bc.th"


def load_adapters(names: list[str], settings: dict, lock: dict):
    """Prepare fixed offline resources and keep each selected adapter loaded."""
    from shutil import copyfile
    upstream = Path(settings["upstream"])
    weights = Path(settings["weights"])
    timings = {}
    if any(name.startswith("s2h_model") for name in names):
        start = perf_counter()
        encodec = Path(settings["encodec"])
        verify_files(encodec, lock["encodec_files"])
        verify_files(weights, {CODEC: lock["weights"][CODEC]})
        sys.path.insert(0, str(encodec))
        # Bind verified EnCodec before the upstream model inserts its author's path.
        from encodec import model as encodec_model

        if Path(encodec_model.__file__).resolve() != (encodec / "encodec/model.py").resolve():
            raise ValueError(f"unexpected EnCodec import location: {encodec_model.__file__}")
        hub = Path(settings["hub"])
        cache = hub / "checkpoints"
        cache.mkdir(parents=True)
        copyfile(weights / CODEC, cache / CODEC)
        verify_files(cache, {CODEC: lock["weights"][CODEC]})
        torch.hub.set_dir(str(hub))
        timings["verify_and_stage_encodec"] = perf_counter() - start

    adapters: dict[str, AudioGeneratorAdapter] = {}
    for name in names:
        start = perf_counter()
        print(f"load {name}", flush=True)
        if name == "s2h_envelope_200hz":
            adapters[name] = Sound2HapEnvelope(upstream, lock)
        else:
            adapters[name] = Sound2HapModel(int(name[-1]), upstream, weights, lock)
        timings[name] = perf_counter() - start
    return adapters, timings


def source_lock() -> tuple[dict, str]:
    path = Path(__file__).with_name("sound2hap-lock.json")
    return json.loads(path.read_bytes()), sha_file(path)

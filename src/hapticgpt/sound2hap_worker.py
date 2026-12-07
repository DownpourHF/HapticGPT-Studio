"""Sound2Hap batch worker. Its output contains only engineering measurements."""

import ctypes
import hashlib
import json
import math
import platform
import sys
import tempfile
import traceback
from pathlib import Path
from time import perf_counter

from .pipeline import _write_json, _write_jsonl
from .signals import CANONICAL_RATE, Waveform, decode, to_canonical, write_float_wav


def memory_bytes() -> dict:
    if sys.platform == "win32":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        process_handle = ctypes.windll.kernel32.GetCurrentProcess
        process_handle.restype = wintypes.HANDLE
        query = ctypes.windll.psapi.GetProcessMemoryInfo
        query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if not query(process_handle(), ctypes.byref(counters), counters.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return {"rss": counters.WorkingSetSize, "peak_rss": counters.PeakWorkingSetSize}

    import resource

    scale = 1 if sys.platform == "darwin" else 1024
    return {"peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale}


def signal_statistics(wave: Waveform) -> dict:
    import numpy as np

    samples = np.asarray(wave.samples)
    window = np.hanning(samples.size)
    power = np.abs(np.fft.rfft((samples - samples.mean()) * window)) ** 2
    frequencies = np.fft.rfftfreq(samples.size, 1 / CANONICAL_RATE)
    power[0] = 0
    total = power.sum()
    bands = ((0, 20), (20, 100), (100, 200), (200, 400), (400, 4001))
    return {
        "peak": float(np.max(np.abs(samples))), "rms": float(np.sqrt(np.mean(samples**2))),
        "mean": float(samples.mean()), "nonzero_frames": int(np.count_nonzero(samples)),
        "dominant_hz": float(frequencies[power.argmax()]) if total else None,
        "spectrum": "demeaned_full_wave_hann_rfft",
        "spectral_power_fraction": {
            f"{low}–{high if high != 4001 else 4000}": (
                float(power[(frequencies >= low) & (frequencies < high)].sum() / total)
                if total else None
            ) for low, high in bands
        },
    }


def prepare_input(path: Path, requires_model: bool):
    import torch

    audio = decode(path)
    rate = audio.sample_rate_hz
    if not 8000 <= rate <= 192000 or audio.channels not in (1, 2):
        raise ValueError("supported input is 8–192 kHz mono/stereo WAV")
    duration = audio.n_frames / rate
    if not 0.04 <= duration <= 30:
        raise ValueError("supported audio duration is 0.04–30 seconds")
    divisor = math.gcd(rate, 24000)
    if requires_model and (rate // divisor) * (24000 // divisor) > 1_000_000:
        raise ValueError(f"{rate} Hz requires a sinc resampling kernel above the worker limit")
    if any(abs(value) > 1 for value in audio.samples):
        raise ValueError("input exceeds full scale")
    mono = torch.tensor(audio.samples, dtype=torch.float32).reshape(-1, audio.channels).mean(1).unsqueeze(0)
    if not mono.any():
        raise ValueError("silent audio after mono mix")
    return audio, mono


def generate_request(path: Path, directory: Path, index: int, adapters: dict, seeds: list[int], context: dict):
    import torch

    context.update(stage="input", resource=str(path))
    print(f"request {index}: {path}", flush=True)
    start = perf_counter()
    audio, mono = prepare_input(path, any(name.startswith("s2h_model") for name in adapters))
    input_s = perf_counter() - start
    target_frames = audio.n_frames * CANONICAL_RATE // audio.sample_rate_hz
    request_id = f"audio-{audio.raw_sha256[:16]}"
    directory.mkdir()
    (directory / "raw").mkdir()
    (directory / "wav").mkdir()
    candidates = []
    seen = {}
    for name, adapter in adapters.items():
        for seed in seeds:
            ordinal = len(candidates)
            candidate_id = f"{request_id}:{name}:{ordinal}:{seed}"
            context.update(stage="generate", generator=name, seed=seed, ordinal=ordinal)
            torch.manual_seed(seed)
            stem = f"candidate-{ordinal:03d}"
            raw_path = directory / "raw" / f"{stem}.wav"
            t0 = perf_counter()
            details, compute_s = adapter.generate(mono, audio.sample_rate_hz, raw_path)
            generated = perf_counter()
            context["stage"] = "validate_export"
            raw = decode(raw_path)
            if raw.channels != 1 or raw.sample_rate_hz != CANONICAL_RATE:
                raise ValueError(f"unexpected Raw Waveform shape in {raw_path}")
            excess = raw.n_frames - target_frames
            model = name.startswith("s2h_model")
            if not (0 <= excess <= 108 if model else -1 <= excess <= 1):
                raise ValueError(f"{raw.n_frames} raw frames for target {target_frames}")
            canonical, profile = to_canonical(raw)
            if excess:
                samples = canonical.samples[:target_frames] if excess > 0 else (*canonical.samples, 0.0)
                canonical = Waveform.from_samples(samples)
            if not any(canonical.samples):
                raise ValueError("silent candidate")
            wave_path = directory / "wav" / f"{stem}.wav"
            canonical_file_sha = write_float_wav(wave_path, canonical)
            check = decode(wave_path)
            if (check.channels != 1 or check.sample_rate_hz != CANONICAL_RATE
                    or check.samples != canonical.samples or check.raw_sha256 != canonical_file_sha):
                raise ValueError(f"canonical WAV readback failed: {wave_path}")
            validated = perf_counter()
            canonical_sha = canonical.canonical_sha256
            duplicate_of = seen.setdefault(canonical_sha, candidate_id)
            candidates.append({
                "schema_version": 1, "candidate_id": candidate_id, "request_id": request_id,
                "task": "audio", "origin": "generated_unrated", "generator_id": name,
                "generator_revision": adapter.revision, "source_revision": adapter.revision,
                "weight_sha256": adapter.weight_sha256, "seed": seed, "ordinal": ordinal,
                "input_sha256": audio.raw_sha256, "input_sample_rate_hz": audio.sample_rate_hz,
                "raw_relative_wav_path": f"raw/{stem}.wav", "raw_sha256": raw.raw_sha256,
                "original_sr_hz": raw.sample_rate_hz, "original_channels": raw.channels,
                "original_encoding": raw.encoding, "original_n_frames": raw.n_frames,
                "relative_wav_path": f"wav/{stem}.wav", "canonical_sha256": canonical_sha,
                "canonical_wav_sha256": canonical_file_sha, "sample_rate_hz": CANONICAL_RATE,
                "n_samples": canonical.n_samples, "duration_s": canonical.n_samples / CANONICAL_RATE,
                "processing_profile": {
                    "generator": adapter.profile, "canonical": profile,
                    "right_trim_frames": max(0, excess), "right_zero_pad_frames": max(0, -excess),
                },
                "generator_metadata": {**adapter.metadata, **details},
                "duplicate_of": None if duplicate_of == candidate_id else duplicate_of,
                "signal": signal_statistics(canonical),
                "timing_s": {"generator_compute": compute_s, "raw_write_and_bookkeeping": generated - t0 - compute_s,
                             "canonical_validation_export": validated - generated},
            })
            print(f"complete {name} seed={seed} frames={canonical.n_samples} "
                  f"generator_compute_s={compute_s:.6f}", flush=True)
    _write_jsonl(directory / "conditions.jsonl", [{
        "request_id": request_id, "task": "audio", "file_name": path.name,
        "audio_sha256": audio.raw_sha256, "audio_sample_rate_hz": audio.sample_rate_hz,
        "audio_channels": audio.channels, "audio_encoding": audio.encoding, "audio_n_frames": audio.n_frames,
        "duration_s": audio.n_frames / audio.sample_rate_hz,
    }])
    _write_jsonl(directory / "candidates.jsonl", candidates)
    context.clear()
    return {
        "request_id": request_id, "relative_directory": directory.name, "input_sha256": audio.raw_sha256,
        "candidate_count": len(candidates), "input_s": input_s, "request_wall_s": perf_counter() - start,
        "memory_bytes_after_request": memory_bytes(),
    }


def main(output: Path) -> int:
    start = perf_counter()
    context = {"stage": "startup"}
    completed = []
    try:
        settings = json.loads((output / "worker-request.json").read_bytes())
        from .sound2hap_adapters import load_adapters, np, source_lock, torch, torchaudio

        torch.set_num_threads(settings["threads"])
        torch.use_deterministic_algorithms(True)
        lock, lock_sha = source_lock()
        startup_s = perf_counter() - start
        context["stage"] = "load"
        with tempfile.TemporaryDirectory(prefix="hub-", dir=output) as hub:
            adapters, load_s = load_adapters(settings["generators"], {**settings, "hub": hub}, lock)
            loaded_memory = memory_bytes()
            for index, path in enumerate(settings["inputs"]):
                row = generate_request(
                    Path(path), output / f"request-{index:03d}", index, adapters, settings["seeds"], context,
                )
                completed.append(row)
        _write_json(output / "worker-result.json", {
            "schema_version": 1, "phase": 2, "mode": "generation", "origin": "generated_unrated",
            "status": "complete", "device": "cpu", "git_commit": settings["git_commit"],
            "git_dirty": settings["git_dirty"], "split_reference": settings["split_reference"],
            "generator_lock_sha256": lock_sha,
            "config_sha256": hashlib.sha256((output / "config.json").read_bytes()).hexdigest(),
            "threads": settings["threads"], "seeds": settings["seeds"], "generators": settings["generators"],
            "environment": {"os": platform.platform(), "python": platform.python_version(),
                            "torch": torch.__version__, "torchaudio": torchaudio.__version__,
                            "numpy": np.__version__},
            "worker_startup_s": startup_s, "adapter_load_s": load_s,
            "memory_bytes_after_load": loaded_memory, "memory_bytes_final": memory_bytes(),
            "requests": completed,
        })
    except Exception as error:
        traceback.print_exc()
        _write_json(output / "failure.json", {
            **context, "status": "partial" if completed else "failed",
            "error": str(error), "completed_requests": completed,
        })
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))

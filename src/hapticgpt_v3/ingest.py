"""V3 WAV ingest with an explicit, measurable resampling headroom policy."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from hapticgpt.signals import CANONICAL_RATE, DecodedWave, Waveform, decode


class ResamplingOvershoot(ValueError):
    """A valid, in-range input exceeded full scale during resampling."""


def _convert(raw: DecodedWave) -> tuple[np.ndarray, dict]:
    samples = raw.samples
    if raw.channels > 1:
        samples = tuple(math.fsum(samples[i:i + raw.channels]) / raw.channels
                        for i in range(0, len(samples), raw.channels))
    resampling = None
    if raw.sample_rate_hz != CANONICAL_RATE:
        divisor = math.gcd(raw.sample_rate_hz, CANONICAL_RATE)
        up, down = CANONICAL_RATE // divisor, raw.sample_rate_hz // divisor
        samples = resample_poly(samples, up, down, window=("kaiser", 5.0), padtype="constant")
        resampling = {"method": "scipy.signal.resample_poly", "up": up, "down": down,
                      "window": ["kaiser", 5.0], "padtype": "constant"}
    output = np.asarray(samples)
    if not output.size or not np.isfinite(output).all():
        raise ValueError("canonical conversion produced empty or non-finite output")
    return output, {
        "id": "raw_to_canonical_v1", "channel_mix": "mean" if raw.channels > 1 else "identity",
        "resampling": resampling, "clip": "reject_out_of_range", "normalization": "none",
    }


def inspect_wave(path: Path, *, strict: bool = False, bounded: bool = True) -> tuple[Waveform, dict]:
    raw = decode(path)
    if bounded and (not 1000 <= raw.sample_rate_hz <= 384000 or raw.n_frames > 120 * raw.sample_rate_hz):
        raise ValueError("V3 WAV input must be 1–384 kHz and at most 120 seconds")
    original_peak = max(abs(sample) for sample in raw.samples)
    if original_peak > 1:
        raise ValueError("raw samples exceed full scale; clipping and normalization are disabled")
    output, profile = _convert(raw)
    pre_gain_peak = float(np.max(np.abs(output)))
    gain = 1.0
    if pre_gain_peak > 1:
        if strict or profile["resampling"] is None:
            raise ResamplingOvershoot(f"resampled relative peak {pre_gain_peak:.8g} exceeds full scale")
        gain = 0.5
        output, profile = _convert(replace(raw, samples=tuple(sample * gain for sample in raw.samples)))
        profile = {**profile, "id": "phase8a_resample_fixed_headroom", "pre_resample_gain": gain,
                   "reason": "standard canonical conversion rejected resampled amplitude"}
    wave = Waveform.from_samples(output)
    return wave, {
        "raw_sha256": raw.raw_sha256, "canonical_sha256": wave.canonical_sha256,
        "original_rate_hz": raw.sample_rate_hz, "original_channels": raw.channels,
        "original_frames": raw.n_frames, "original_encoding": raw.encoding,
        "original_peak_relative": original_peak,
        "original_rms_relative": math.sqrt(math.fsum(x * x for x in raw.samples) / len(raw.samples)),
        "pre_gain_resampled_peak_relative": pre_gain_peak, "pre_resample_gain": gain,
        "amplitude_unit": "relative_full_scale", "processing_profile": profile,
    }

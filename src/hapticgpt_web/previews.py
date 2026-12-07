"""Peak-preserving views of validated signals, with a bounded canonical cache."""

from functools import lru_cache
from math import ceil

import numpy as np
from scipy.signal import stft

from hapticgpt.signals import CANONICAL_RATE
from hapticgpt_v3.analysis import analyze, spectrum_preview, waveform_preview


@lru_cache(maxsize=64)
def analysis(wave):
    return analyze(wave)


@lru_cache(maxsize=64)
def spectrum(wave):
    return spectrum_preview(wave, 512)


def waveform(wave, start: float, end: float | None, bins: int):
    if start == 0 and end is None:
        return waveform_preview(wave, bins)
    from hapticgpt.signals import Waveform

    first = round(start * CANONICAL_RATE)
    last = wave.n_samples if end is None else min(wave.n_samples, round(end * CANONICAL_RATE))
    if not 0 <= first < last:
        raise ValueError("preview range must overlap the signal")
    out = waveform_preview(Waveform(wave.samples[first:last]), bins)
    for key in ("time_s", "end_s"):
        out[key] = [t + first / CANONICAL_RATE for t in out[key]]
    return out


@lru_cache(maxsize=16)
def spectrogram(wave):
    size = min(wave.n_samples, 256)
    hz, times, values = stft(np.asarray(wave.samples), fs=CANONICAL_RATE, nperseg=size,
                            noverlap=size // 2, boundary=None, padded=False)
    step = max(1, ceil(len(times) / 144))
    db = 20 * np.log10(np.maximum(1e-4, np.abs(values[hz <= 1000, ::step])))
    return {"hz": hz[hz <= 1000].tolist(), "time_s": times[::step].tolist(),
            "dbfs": np.clip(db.T, -80, 0).round(1).tolist()}


def audio_preview(raw, bins=640):
    samples = np.asarray(raw.samples).reshape(-1, raw.channels)
    count = min(bins, len(samples))
    starts = np.arange(count) * len(samples) // count
    return {"sample_rate_hz": raw.sample_rate_hz, "channels": raw.channels,
            "duration_s": raw.n_frames / raw.sample_rate_hz,
            "time_s": (starts / raw.sample_rate_hz).tolist(),
            "end_s": (np.r_[starts[1:], len(samples)] / raw.sample_rate_hz).tolist(),
            "min": np.minimum.reduceat(samples.min(axis=1), starts).tolist(),
            "max": np.maximum.reduceat(samples.max(axis=1), starts).tolist()}

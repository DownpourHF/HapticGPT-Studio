"""Amplitude-preserving signal features shared by training and WAV inference."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
import json
import math

import numpy as np
import scipy
from scipy.signal import resample_poly

from ..signals import CANONICAL_RATE, decode, to_canonical


PREPROCESS = "raw_to_canonical_v1+mono_audio_polyphase_v1"
CACHE_VERSION = sha256(Path(__file__).read_text(encoding="utf-8").encode()).hexdigest()
EPS = 1e-10
STATS = ("rms", "peak", "crest", "dynamic_db", "dominant_hz", "centroid_hz",
         "band0_power", "band1_power", "band2_power", "band3_power",
         "band0_ratio", "band1_ratio", "band2_ratio", "band3_ratio",
         "silence", "delta_rms", "onset_rate", "rhythm")
MATCH = ("envelope_r", "onset_cosine", "delta_r", "rhythm_similarity", "silence_agreement")
AMPLITUDE_COLUMNS = (0, 1, 2, 3, 6, 7, 8, 9, 14, 15)


@dataclass(frozen=True)
class SignalFeatures:
    stats: np.ndarray
    spectrum: np.ndarray
    envelope: np.ndarray
    onset: np.ndarray


def cosine(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(np.dot(a, b) / denom, -1, 1)) if denom > EPS else 0.0


def correlation(a, b):
    return cosine(a - a.mean(), b - b.mean())


def rhythm(envelope):
    return max((max(0.0, correlation(envelope[:-lag], envelope[lag:]))
                for lag in range(5, min(51, len(envelope) // 2))), default=0.0)


@lru_cache(maxsize=16)
def mel_filters(rate, fft, bands):
    hz = np.fft.rfftfreq(fft, 1 / rate)
    edges = 700 * np.expm1(np.linspace(0, np.log1p(rate / 1400), bands + 2))
    low, center, high = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    return np.maximum(0, np.minimum((hz - low) / (center - low), (high - hz) / (high - center)))


def describe(samples, rate, mode, config):
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("expected nonempty, finite mono waveform")
    width = round(rate * config["frame_ms"] / 1000)
    frames = np.pad(x, (0, (-len(x)) % width)).reshape(-1, width)
    envelope = np.sqrt(np.mean(frames**2, axis=-1))
    delta = np.diff(envelope, prepend=envelope[0])
    onset = np.maximum(delta, 0)
    fft = 1 << (width - 1).bit_length()
    power = (np.abs(np.fft.rfft(frames * np.hanning(width), n=fft)) / width)**2
    freq = np.fft.rfftfreq(fft, 1 / rate)
    mean_power = power.mean(axis=0)
    mean_power[0] = 0
    total = mean_power.sum()
    boundaries = (0, 250, 1000, 4000, rate / 2) if mode == "audio" else (0, 80, 200, 400, rate / 2)
    band = np.array([mean_power[(freq > lo) & (freq <= hi)].sum()
                     for lo, hi in zip(boundaries, boundaries[1:])])
    rms, peak = np.sqrt(np.mean(x**2)), np.max(np.abs(x))
    p10, p90 = np.quantile(envelope, [0.1, 0.9])
    stats = np.array([rms, peak, peak / max(rms, EPS), 20 * np.log10(max(p90, EPS) / max(p10, EPS)),
                      freq[mean_power.argmax()] if total > EPS else 0, (mean_power @ freq) / max(total, EPS),
                      *band, *(band / max(total, EPS)), np.mean(envelope < config["silence_rms"]),
                      np.sqrt(np.mean(delta**2)), np.count_nonzero(onset > 0.25 * max(rms, EPS)) * rate / len(x),
                      rhythm(envelope)], dtype=np.float32)
    spec = power @ mel_filters(rate, fft, config["mel_bands"]).T if mode == "audio" else power[:, freq <= 1000]
    spec = np.log1p(spec * 1e5)
    grid = np.linspace(0, len(spec) - 1, config["sequence_frames"])
    spectrum = np.stack([np.interp(grid, np.arange(len(spec)), row) for row in spec.T]).astype(np.float32)
    return SignalFeatures(stats, spectrum, envelope.astype(np.float32), onset.astype(np.float32))


def match_features(audio, haptic, silence_rms):
    n = min(len(audio.envelope), len(haptic.envelope))
    a, h = audio.envelope[:n], haptic.envelope[:n]
    ao, ho = audio.onset[:n], haptic.onset[:n]
    return np.array([correlation(a, h), cosine(ao, ho),
                     correlation(np.diff(a, prepend=a[0]), np.diff(h, prepend=h[0])),
                     1 - abs(audio.stats[-1] - haptic.stats[-1]),
                     np.mean((a < silence_rms) == (h < silence_rms))], dtype=np.float32)


def wav_features(path, mode, config, cache=None, *, raw_hash=None, canonical_hash=None):
    raw = decode(path)
    if raw_hash is not None and raw.raw_sha256 != raw_hash:
        raise ValueError(f"raw hash mismatch: {path}")
    if mode == "haptic":
        canonical, _ = to_canonical(raw)
        if canonical_hash is not None and canonical.canonical_sha256 != canonical_hash:
            raise ValueError(f"canonical hash mismatch: {path}")
    else:
        canonical = None
    record = {"raw_sha256": raw.raw_sha256, "canonical_sha256": canonical.canonical_sha256 if canonical else None,
              "mode": mode, "features": config, "code_sha256": CACHE_VERSION,
              "preprocess": PREPROCESS, "numpy": np.__version__, "scipy": scipy.__version__}
    key = json.dumps(record, sort_keys=True)
    target = cache / (sha256(key.encode()).hexdigest() + ".npz") if cache is not None else None
    fields = tuple(SignalFeatures.__dataclass_fields__)
    if target is not None and target.is_file():
        with np.load(target, allow_pickle=False) as existing:
            if existing["metadata"].item() != key or any(not np.isfinite(existing[k]).all() for k in fields):
                raise ValueError(f"invalid feature cache: {target}")
            return SignalFeatures(*(existing[k] for k in fields))
    if canonical is not None:
        samples, rate = canonical.samples, CANONICAL_RATE
    else:
        rate = config["audio_hz"]
        samples = np.asarray(raw.samples).reshape(-1, raw.channels).mean(axis=1)
        if rate != raw.sample_rate_hz:
            divisor = math.gcd(rate, raw.sample_rate_hz)
            samples = resample_poly(samples, rate // divisor, raw.sample_rate_hz // divisor)
    result = describe(samples, rate, mode, config)
    if target is not None:
        cache.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache, suffix=".npz", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            np.savez_compressed(temporary, metadata=key, **{k: getattr(result, k) for k in fields})
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return result

"""Device rendering derived from immutable canonical signals."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from math import isfinite
import struct
import wave
from uuid import uuid4

import numpy as np
import scipy
from scipy.signal import resample_poly

RATE = 48000
CANONICAL_RATE = 8000
MAX_SECONDS = 10
MAX_GAIN = .5
HEADROOM = .95
PROFILE = "dualsense-usb-pcm-v1"
MODES = ("both", "left", "right", "left-to-right", "right-to-left", "alternating", "custom", "independent")
FORMATS = {"int16": "<i2", "float32": "<f4"}


def bounded(value, low, high, name):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be finite and in [{low}, {high}]")
    return value


@dataclass(frozen=True)
class Recipe:
    mode: str = "both"
    master_gain: float = .2
    left_gain: float = 1
    right_gain: float = 1
    pan: float = 0
    transition_s: float = 3
    interval_s: float = .3
    left_start_s: float = 0
    right_start_s: float = 0
    pan_curve: tuple[tuple[float, float], ...] = ()
    remove_dc: bool = False
    sample_format: str = "int16"

    def __post_init__(self):
        if self.mode not in MODES or self.sample_format not in FORMATS:
            raise ValueError("Unknown spatial mode or sample format")
        for name, low, high in (("master_gain", 0, MAX_GAIN), ("left_gain", 0, 1), ("right_gain", 0, 1),
                                ("pan", -1, 1), ("transition_s", .01, 10), ("interval_s", .05, 5),
                                ("left_start_s", 0, 9.99), ("right_start_s", 0, 9.99)):
            bounded(getattr(self, name), low, high, name)
        if self.mode == "custom":
            if not 2 <= len(self.pan_curve) <= 32:
                raise ValueError("A custom curve requires 2–32 points")
            times = [bounded(t, 0, 1, "curve time") for t, _ in self.pan_curve]
            for _, position in self.pan_curve:
                bounded(position, -1, 1, "curve pan")
            if times[0] != 0 or times[-1] != 1 or any(a >= b for a, b in zip(times, times[1:])):
                raise ValueError("Curve times must increase from 0 to 1")
        elif self.pan_curve:
            raise ValueError("Pan curve applies only in custom mode")
        if self.mode != "independent" and (self.left_start_s or self.right_start_s):
            raise ValueError("Track offsets apply only in independent mode")


@dataclass(frozen=True)
class Render:
    data: np.ndarray
    record: dict

    def preview(self, bins=100):
        tracks = self.data[:, 2:].astype(np.float64)
        if self.data.dtype.kind == "i":
            tracks /= 32767
        rows = [np.sqrt(np.mean(block ** 2, axis=0)).tolist()
                for block in np.array_split(tracks, min(len(tracks), bins))]
        return {"rms": rows, "duration_s": self.record["output_duration"]}

    def wav(self, channel=None):
        encoded = self.data
        if encoded.dtype.kind != "i":
            encoded = np.rint(encoded * 32767).astype("<i2")
        if channel is not None:
            if channel not in ("left", "right"):
                raise ValueError("Unknown WAV channel")
            stream = BytesIO()
            with wave.open(stream, "wb") as handle:
                handle.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                handle.writeframes(encoded[:, 2 if channel == "left" else 3].tobytes())
            return stream.getvalue()
        # WAVE_FORMAT_EXTENSIBLE, FL/FR/BL/BR, PCM subformat GUID.
        fmt = struct.pack("<HHIIHHHHI", 0xfffe, 4, RATE, RATE * 8, 8, 16, 22, 16, 0x33)
        fmt += bytes.fromhex("0100000000001000800000aa00389b71")
        pcm = encoded.tobytes()
        chunks = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(pcm)) + pcm
        return b"RIFF" + struct.pack("<I", len(chunks)) + chunks


def summary(samples, rate):
    """Window-averaged power spectrum, 10 Hz bins grouped into fixed bands."""
    from scipy.signal import welch
    x = np.asarray(samples, dtype=np.float64)
    size = rate // 10
    f, power = welch(x, rate, nperseg=min(size, len(x)), nfft=size, detrend=False)
    edges = [0, 50, 100, 150, 200, 250, 300, 400, 800, rate/2+1]
    return dict(peak=float(np.abs(x).max()), rms=float(np.sqrt(np.mean(x*x))),
                band_edges_hz=edges, band_power=np.histogram(f, edges, weights=10*power)[0].tolist())


def _resample(source, remove_dc):
    samples = np.asarray(source.wave.samples, dtype=np.float64)
    if samples.ndim != 1 or not 0 < len(samples) <= CANONICAL_RATE * MAX_SECONDS:
        raise ValueError("Expected a nonempty 8 kHz canonical signal of at most 10 seconds")
    if not np.isfinite(samples).all() or np.max(np.abs(samples)) > 1:
        raise ValueError("Canonical samples must be finite and within [-1, 1]")
    if remove_dc:
        samples -= np.mean(samples)
    return resample_poly(samples, 6, 1, window=("kaiser", 5.0), padtype="constant")


def render(source, recipe=Recipe(), right_source=None, *, playback_id=None):
    a = _resample(source, recipe.remove_dc)
    b = None
    if recipe.mode == "independent":
        if right_source is None:
            raise ValueError("Independent mode requires a right signal")
        b = _resample(right_source, recipe.remove_dc)
    elif right_source is not None:
        raise ValueError("A right signal requires independent mode")
    left_start = round(recipe.left_start_s * RATE)
    right_start = round(recipe.right_start_s * RATE)
    count = max(len(a) + left_start, (len(b) if b is not None else 0) + right_start)
    if count > RATE * MAX_SECONDS:
        raise ValueError("Tracks including offsets exceed the 10-second limit")
    data = np.zeros((count, 4), dtype=np.float64)
    if b is not None:
        data[left_start:left_start + len(a), 2] = a
        data[right_start:right_start + len(b), 3] = b
    else:
        t = np.arange(count) / RATE
        mode = recipe.mode
        if mode == "alternating":
            pan = np.where((np.floor(t / recipe.interval_s).astype(int) % 2) == 0, -1, 1)
        elif mode in ("left-to-right", "right-to-left"):
            pan = 2 * np.minimum(t / recipe.transition_s, 1) - 1
            if mode == "right-to-left":
                pan = -pan
        elif mode == "custom":
            times, pans = zip(*recipe.pan_curve)
            pan = np.interp(np.linspace(0, 1, count), times, pans)
        else:
            pan = {"left": -1, "right": 1, "both": recipe.pan}[mode]
        # Linear balance. Centre preserves the amplitude sent to both tracks.
        data[:, 2] = a * (1 - np.maximum(pan, 0))
        data[:, 3] = a * (1 + np.minimum(pan, 0))
    data[:, 2:] *= [recipe.left_gain * recipe.master_gain, recipe.right_gain * recipe.master_gain]
    requested_peak = float(np.max(np.abs(data)))
    safety_scale = min(1., HEADROOM / requested_peak) if requested_peak else 1.
    data *= safety_scale
    encoded = (np.rint(data * 32767) if recipe.sample_format == "int16" else data).astype(FORMATS[recipe.sample_format])
    encoded.setflags(write=False)
    measured = encoded[:, 2:].astype(np.float64)
    if recipe.sample_format == "int16":
        measured /= 32767
    digest = sha256(encoded.tobytes()).hexdigest()
    return Render(encoded, {
        "playback_id": playback_id or uuid4().hex, "source_signal_id": source.id,
        "source_canonical_sha256": source.wave.canonical_sha256, "source_sample_rate": CANONICAL_RATE,
        "source_frame_count": source.wave.n_samples,
        "right_source": None if right_source is None else {"signal_id": right_source.id,
            "canonical_sha256": right_source.wave.canonical_sha256, "frame_count": right_source.wave.n_samples},
        "profile_variant": "dc-v1" if recipe.remove_dc else "direct-v1",
        "input_summary": [summary(s.wave.samples, CANONICAL_RATE) for s in (source,right_source) if s is not None],
        "output_summary": [summary(x, RATE) for x in measured.T],
        "device_profile_version": PROFILE, "target_sample_rate": RATE, "target_channel_count": 4,
        "target_sample_format": recipe.sample_format, "channel_mapping": ["silence", "silence", "left", "right"],
        "left_gain": recipe.left_gain, "right_gain": recipe.right_gain, "master_gain": recipe.master_gain,
        "filter_parameters": {"dc_removal": recipe.remove_dc, "bandpass": None},
        "resampling_method": {"name": "scipy.signal.resample_poly", "scipy": scipy.__version__, "up": 6,
                              "down": 1, "window": ["kaiser", 5], "padtype": "constant"},
        "spatial": {"law": "linear-balance", "mode": recipe.mode, "pan": recipe.pan, "transition_s": recipe.transition_s,
                    "interval_s": recipe.interval_s, "pan_curve": recipe.pan_curve,
                    "left_start_s": recipe.left_start_s, "right_start_s": recipe.right_start_s},
        "output_frame_count": count, "output_duration": count / RATE, "output_peak": float(np.max(np.abs(measured))),
        "output_rms": float(np.sqrt(np.mean(measured ** 2))),
        "channel_peak": np.max(np.abs(measured), axis=0).tolist(), "channel_rms": np.sqrt(np.mean(measured ** 2, axis=0)).tolist(),
        "buffer_bytes": encoded.nbytes, "device_buffer_sha256": digest, "clipping_count": 0,
        "requested_peak": requested_peak, "headroom_scale": safety_scale, "headroom_limit": HEADROOM,
        "warnings": ["Reduced gain to maintain digital headroom"] if safety_scale < 1 else [],
    })

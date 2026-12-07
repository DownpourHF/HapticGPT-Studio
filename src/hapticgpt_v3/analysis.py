"""Extended analysis and plot-ready representations for canonical vibration."""

from dataclasses import asdict
from typing import Protocol

import numpy as np
from scipy.signal import correlate, find_peaks

from hapticgpt.signals import CANONICAL_RATE, Waveform

from .understanding import BANDS_HZ, analyze_haptic

FEATURE_VERSION = "phase8b-signal-v1"


def waveform_preview(wave: Waveform, limit: int = 256) -> dict:
    if not 1 <= limit <= 4096:
        raise ValueError("preview limit must be in [1, 4096]")
    samples = np.asarray(wave.samples)
    starts = np.arange(min(limit, samples.size)) * samples.size // min(limit, samples.size)
    ends = np.r_[starts[1:], samples.size]
    return {"sample_rate_hz": CANONICAL_RATE, "amplitude_unit": "relative_full_scale",
            "sample_count": samples.size, "time_s": (starts / CANONICAL_RATE).tolist(),
            "end_s": (ends / CANONICAL_RATE).tolist(), "min": np.minimum.reduceat(samples, starts).tolist(),
            "max": np.maximum.reduceat(samples, starts).tolist()}


def spectrum_preview(wave: Waveform, limit: int = 256) -> dict:
    if not 2 <= limit <= 4096:
        raise ValueError("spectrum limit must be in [2, 4096]")
    samples = np.asarray(wave.samples)
    power = abs(np.fft.rfft((samples - samples.mean()) * np.hanning(samples.size))) ** 2
    power[0] = 0
    fft_hz = CANONICAL_RATE / samples.size
    starts = np.arange(min(limit, power.size)) * power.size // min(limit, power.size)
    ends = np.r_[starts[1:], power.size]
    values = np.add.reduceat(power, starts)
    if power.sum():
        values /= power.sum()
    return {"frequency_hz": (starts * fft_hz).tolist(),
            "upper_frequency_hz": np.minimum(ends * fft_hz, CANONICAL_RATE / 2).tolist(),
            "power_fraction": values.tolist(), "fft_bin_spacing_hz": fft_hz}


def _events(envelope: np.ndarray, step: float, duration: float) -> list[dict]:
    # Thresholding and an intervening quiet gap separate bursts. This deliberately
    # treats shallow continuous modulation differently from isolated onsets.
    active = envelope >= 0.16 * envelope.max()
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    groups = []
    for start, end in edges.reshape(-1, 2):
        if groups and (start - groups[-1][1]) * step <= 0.040001:
            groups[-1][1] = end
        else:
            groups.append([start, end])
    return [
        {"start_s": start * step, "end_s": min(end * step, duration),
         "peak_s": min((start + int(np.argmax(envelope[start:end])) + 0.5) * step, duration),
         "peak_rms_relative": float(envelope[start:end].max())}
        for start, end in groups
        if min(end * step, duration) - start * step <= 0.24
        and envelope[start:end].max() >= 0.30 * envelope.max()
    ]


def _rhythm(envelope: np.ndarray, events: list[dict], step: float) -> dict:
    intervals = np.diff([event["start_s"] for event in events])
    centered = envelope - envelope.mean()
    curve = correlate(centered, centered, mode="full", method="fft")[envelope.size - 1:]
    period = None
    strength = None
    if curve[0] > 0:
        normalized = curve / curve[0]
        peaks = find_peaks(normalized, height=0.30, prominence=0.12)[0]
        eligible = [i for i in peaks if 0.12 <= i * step <= 2.0 and i <= envelope.size // 3]
        if eligible:
            best = max(eligible, key=lambda i: normalized[i])
            period, strength = best * step, float(normalized[best])
    mean_interval = float(intervals.mean()) if intervals.size else None
    return {"inter_onset_intervals_s": intervals.tolist(), "mean_interval_s": mean_interval,
            "interval_cv": float(intervals.std() / mean_interval) if intervals.size >= 2 else None,
            "period_s": period, "autocorrelation": strength}


def _trend(baseline, events) -> str:
    if len(events) < 3:
        return baseline.envelope_trend
    levels = np.array([event["peak_rms_relative"] for event in events])
    delta = levels[-1] - levels[0]
    if abs(delta) >= .25 * levels.max():
        direction = np.sign(delta)
        if np.all(direction * np.diff(levels) >= -.08 * levels.max()):
            return "increasing" if delta > 0 else "decreasing"
    return "steady"


def analyze(wave: Waveform) -> dict:
    baseline = analyze_haptic(wave)
    envelope = np.asarray(baseline.envelope_rms)
    status = "ok" if baseline.peak_relative >= 1e-6 and baseline.dominant_hz is not None else "no_signal"
    step = 0.02
    events = _events(envelope, step, baseline.duration_s) if status == "ok" else []
    phases = []
    samples = np.asarray(wave.samples)
    boundaries = np.linspace(0, samples.size, min(samples.size, 4) + 1, dtype=int)
    for start, end in zip(boundaries, boundaries[1:]):
        phase = samples[start:end]
        spectrum = abs(np.fft.rfft((phase - phase.mean()) * np.hanning(phase.size)))
        hz = float(spectrum.argmax() * CANONICAL_RATE / phase.size) if spectrum[1:].any() else None
        phases.append({"start_s": int(start) / CANONICAL_RATE, "end_s": int(end) / CANONICAL_RATE,
                       "rms_relative": float(np.sqrt(np.mean(phase ** 2))), "dominant_hz": hz})
    return {**asdict(baseline), "version": FEATURE_VERSION, "status": status,
            "amplitude_unit": "relative_full_scale", "band_edges_hz": BANDS_HZ, "envelope_step_s": step,
            "envelope_trend": _trend(baseline, events) if status == "ok" else "steady",
            "events": events, "rhythm": _rhythm(envelope, events, step), "phases": phases}


class Describer(Protocol):
    def describe(self, measured: dict, waveform: Waveform | None = None) -> dict: ...


class MeasurementDescriber:
    version = "measurement_templates_en_zh_v1"

    def describe(self, measured: dict, waveform: Waveform | None = None) -> dict:
        duration = measured["duration_s"]
        hz = measured["dominant_hz"]
        if measured["status"] != "ok":
            return {"en": f"No effective vibration detected in {duration:.2f} seconds.",
                    "zh": f"在 {duration:.2f} 秒内未检测到有效振动。"}
        en = [f"Vibration lasting {duration:.2f} seconds with a dominant component at {hz:.1f} Hz."]
        zh = [f"振动时长 {duration:.2f} 秒，主频 {hz:.1f} Hz。"]
        if hz < 80:
            en.append("Low-frequency vibration.")
            zh.append("以低频振动为主。")
        count = len(measured["events"])
        if count:
            en.append(f"Detected {count} isolated short envelope {'burst' if count == 1 else 'bursts'}.")
            zh.append(f"检测到 {count} 个独立短时包络事件。")
        if not count and measured["quiet_fraction"] < 0.15:
            en.append("Mostly continuous vibration.")
            zh.append("振动大部分时间持续。")
        period = measured["rhythm"]["period_s"]
        if period is not None:
            en.append(f"Envelope repetition around every {period:.2f} seconds.")
            zh.append(f"包络约每 {period:.2f} 秒重复。")
        trend = measured["envelope_trend"]
        if trend != "steady":
            en.append(f"Amplitude envelope {trend} from start to end.")
            zh.append("从起始到末段，包络幅度整体增强。" if trend == "increasing"
                      else "从起始到末段，包络幅度整体减弱。")
        phases = [phase["dominant_hz"] for phase in measured["phases"]]
        if all(value is not None for value in phases):
            if phases[-1] >= 1.4 * phases[0] and all(b > a for a, b in zip(phases, phases[1:])):
                en.append("Dominant frequency rises across the signal.")
                zh.append("主频随时间升高。")
            if phases[0] >= 1.4 * phases[-1] and all(b < a for a, b in zip(phases, phases[1:])):
                en.append("Dominant frequency falls across the signal.")
                zh.append("主频随时间降低。")
        return {"en": " ".join(en), "zh": "".join(zh)}

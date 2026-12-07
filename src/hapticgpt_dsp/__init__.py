"""Bounded deterministic edits of canonical 8 kHz vibration signals."""
import json
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from inspect import signature
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

from hapticgpt.signals import CANONICAL_RATE as RATE, Waveform, write_float_wav
from hapticgpt_v3.ingest import inspect_wave
from hapticgpt_v3.standard import STANDARD_RECIPES, recipe as standard_recipe, render

VERSION = "phase9a-dsp-v1"
MAX_FRAMES = RATE * 10
MAX_NODES = 32
STANDARD = {row["asset_id"]: row["parameters"] for row in STANDARD_RECIPES}


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def number(value, lower, upper):
    if type(value) not in (int, float) or not lower <= value <= upper:
        raise ValueError(f"value must be in [{lower}, {upper}]")
    return value


def integer(value, lower, upper):
    if type(value) is not int:
        raise ValueError("expected an integer")
    return number(value, lower, upper)


def frames(seconds, *, zero=False):
    return round(RATE * number(seconds, 0 if zero else 1 / RATE, 10))


def length(count):
    return integer(count, 1, MAX_FRAMES)


def waveform(values):
    length(len(values))
    return Waveform.from_samples(values)


def carrier(frequency_hz):
    return number(frequency_hz, 1, RATE / 2 - 1)


def generate(kind, seconds, amplitude=0.5, frequency_hz=100, end_hz=None,
             rhythm_hz=4, envelope=None, seed=0, modulation_depth=0.6):
    """Render primitives with the V3 oscillator, band-limited noise and pulse envelopes."""
    number(seconds, .1, 10)
    amplitude = number(amplitude, 0, 1)
    frequency_hz = carrier(frequency_hz)
    end_hz = frequency_hz if end_hz is None else carrier(end_hz)
    integer(seed, 0, 2**32 - 1)
    rhythm_hz = number(rhythm_hz, .1, 20)
    depth = number(modulation_depth, 0, 1)
    if kind not in {"sine", "pulse", "burst", "rumble", "sweep", "am", "noise", "impact"}:
        raise ValueError("unknown DSP primitive")
    pulses = ()
    if kind in {"pulse", "impact"}:
        pulses = ((0, seconds if kind == "pulse" else min(.12, seconds), 1),)
    if kind == "burst":
        pulses = tuple((index / rhythm_hz, min(.5 / rhythm_hz, seconds - index / rhythm_hz), 1)
                       for index in range(int(np.ceil(seconds * rhythm_hz))))
    params = standard_recipe("", "", "", "", "", seconds, frequency_hz,
                             end_hz=end_hz if kind == "sweep" else None, level=(.5, .5),
                             pulses=pulses, noise={"rumble": .2, "noise": 1}.get(kind, 0),
                             modulation=(rhythm_hz, depth) if kind in {"rumble", "am"} else None,
                             seed=seed)["parameters"]
    if kind == "rumble":
        params["noise_band_hz"] = [15, 120]
    samples = np.asarray(render(params).samples) * (amplitude * 2)
    return waveform(apply_envelope(samples, envelope) if envelope is not None else samples)


def apply_envelope(samples, points):
    if not isinstance(points, list) or not 2 <= len(points) <= 64:
        raise ValueError("envelope requires 2–64 [fraction, gain] points")
    times, gains = zip(*points)
    times = [number(time, 0, 1) for time in times]
    gains = [number(gain, 0, 8) for gain in gains]
    if times[0] != 0 or times[-1] != 1 or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("envelope fractions must increase strictly from 0 to 1")
    return samples * np.interp(np.linspace(0, 1, len(samples)), times, gains)


def repeat(samples, count, gap_s=0):
    count = integer(count, 1, 64)
    gap = frames(gap_s, zero=True)
    total = length(len(samples) * count + gap * (count - 1))
    output = np.zeros(total)
    for index in range(count):
        start = index * (len(samples) + gap)
        output[start:start + len(samples)] = samples
    return output


def loop(samples, seconds):
    target = frames(seconds)
    count = (target + len(samples) - 1) // len(samples)
    integer(count, 1, 64)
    return np.resize(samples, target)


def adjust_duration(samples, seconds):
    target = frames(seconds)
    if target <= len(samples):
        return samples[:target]
    return np.pad(samples, (0, target - len(samples)))


def crop(samples, start_s, end_s):
    start, end = frames(start_s, zero=True), frames(end_s)
    if not start < end <= len(samples):
        raise ValueError("crop must be nonempty and within the waveform")
    return samples[start:end]


def fade(samples, seconds, rising):
    count = frames(seconds)
    if not 2 <= count <= len(samples):
        raise ValueError("fade must span 2 frames to the signal length")
    output = samples.copy()
    ramp = np.linspace(0, 1, count)
    if rising:
        output[:count] *= ramp
    else:
        output[-count:] *= ramp[::-1]
    return output


def delay(samples, seconds):
    offset = frames(seconds, zero=True)
    length(offset + len(samples))
    return np.pad(samples, (offset, 0))


def concatenate(inputs):
    length(sum(map(len, inputs)))
    return np.concatenate(inputs)


def crossfade(left, right, seconds):
    overlap = frames(seconds)
    if not 2 <= overlap <= min(len(left), len(right)):
        raise ValueError("crossfade must span 2 frames to the shorter signal length")
    ramp = np.linspace(0, 1, overlap)
    return concatenate([left[:-overlap], left[-overlap:] * (1 - ramp) + right[:overlap] * ramp, right[overlap:]])


def mix(inputs, offsets_s=None, gains=None, headroom=0.95):
    if offsets_s is None:
        offsets_s = [0] * len(inputs)
    if gains is None:
        gains = [1 / len(inputs)] * len(inputs)
    if len(offsets_s) != len(inputs) or len(gains) != len(inputs):
        raise ValueError("provide one offset and gain per input")
    offsets = [frames(offset, zero=True) for offset in offsets_s]
    gains = [number(gain, -8, 8) for gain in gains]
    output = np.zeros(length(max(offset + len(x) for offset, x in zip(offsets, inputs))))
    for offset, gain, samples in zip(offsets, gains, inputs):
        output[offset:offset + len(samples)] += gain * samples
    if np.max(np.abs(output)) > number(headroom, .01, 1):
        raise ValueError("mix exceeds requested headroom; lower the track gains")
    return output


def filter_wave(samples, mode, cutoff_hz, order=4):
    if mode == "bandpass":
        low, high = map(carrier, cutoff_hz)
        if low >= high:
            raise ValueError("bandpass lower cutoff must be below upper cutoff")
        cutoff = [low, high]
    elif mode in {"lowpass", "highpass"}:
        cutoff = carrier(cutoff_hz)
    else:
        raise ValueError("use lowpass, highpass or bandpass")
    sos = butter(integer(order, 1, 8), cutoff, btype=mode, fs=RATE, output="sos")
    return sosfilt(sos, samples)


def playback_rate(samples, rate):
    ratio = Fraction(1 / number(rate, .5, 2)).limit_denominator(128)
    length((len(samples) * ratio.numerator + ratio.denominator - 1) // ratio.denominator)
    return resample_poly(samples, ratio.numerator, ratio.denominator)


def adjust_frequency(asset_id, frequency_hz=None, end_hz=None, seconds=None, level=None):
    """Re-render a named V3 recipe with editable carrier and duration."""
    original = STANDARD[asset_id]
    params = dict(original)
    if seconds is not None:
        number(seconds, .1, 10)
        scale = seconds / original["seconds"]
        params["pulses_start_width_gain"] = [
            [offset * scale, width * scale, gain] for offset, width, gain in original["pulses_start_width_gain"]]
        params["seconds"] = seconds
    start, end = params["frequency_hz"]
    params["frequency_hz"] = [start if frequency_hz is None else carrier(frequency_hz),
                              end if end_hz is None else carrier(end_hz)]
    if level is not None:
        first, last = level
        params["level"] = [number(first, 0, 1), number(last, 0, 1)]
    return render(params)


def single(function):
    def operation(inputs, **kwargs):
        (samples,) = inputs
        return function(samples, **kwargs)
    return operation


def source(function):
    def operation(inputs, **kwargs):
        if inputs:
            raise ValueError("source operations take no signal inputs")
        result = function(**kwargs)
        return result.samples if isinstance(result, Waveform) else result
    return operation


def blend(inputs, seconds):
    left, right = inputs
    return crossfade(left, right, seconds)


OPERATIONS = {
    "generate_dsp": source(generate), "silence": source(lambda seconds: np.zeros(frames(seconds))),
    "adjust_frequency": source(adjust_frequency),
    "gain": single(lambda x, gain: x * number(gain, -8, 8)),
    "envelope": single(lambda x, points: apply_envelope(x, points)),
    "crescendo": single(lambda x, start_gain=0, end_gain=1: apply_envelope(x, [[0, start_gain], [1, end_gain]])
                        if start_gain <= end_gain else _invalid_trend()),
    "decrescendo": single(lambda x, start_gain=1, end_gain=0: apply_envelope(x, [[0, start_gain], [1, end_gain]])
                          if start_gain >= end_gain else _invalid_trend()),
    "fade_in": single(lambda x, seconds: fade(x, seconds, True)),
    "fade_out": single(lambda x, seconds: fade(x, seconds, False)),
    "crop": single(crop), "trim": single(crop), "delay": single(delay),
    "repeat": single(repeat), "loop": single(loop), "adjust_duration": single(adjust_duration),
    "concatenate": concatenate, "crossfade": blend, "mix": mix, "overlay": mix, "timeline": mix,
    "filter": single(filter_wave), "playback_rate": single(playback_rate),
}

SOURCE_PARAMETERS = {"generate_dsp": generate, "adjust_frequency": adjust_frequency}
OPERATION_DEFAULTS = {"repeat": {"gap_s": 0}, "filter": {"order": 4},
                      "crescendo": {"start_gain": 0, "end_gain": 1},
                      "decrescendo": {"start_gain": 1, "end_gain": 0}}


def _invalid_trend():
    raise ValueError("envelope gain order does not match the requested trend")


@dataclass(frozen=True)
class Signal:
    id: str
    wave: Waveform
    provenance: dict

    @classmethod
    def from_wav(cls, id, path: Path, provenance=None):
        wave, identity = inspect_wave(path, strict=True)
        return cls(id, wave, {**(provenance or {}), **identity})


@dataclass(frozen=True)
class Result:
    final: str
    versions: dict[str, Signal]
    history: list[dict]

    @property
    def signal(self):
        return self.versions[self.final]

    def export(self, path: Path):
        with path.open("xb"):
            # Delegate WAV serialization to the canonical writer. Exclusive creation
            # reserves the destination before any PCM is written.
            pass
        try:
            return write_float_wav(path, self.signal.wave)
        except Exception:
            path.unlink(missing_ok=True)
            raise

    def compare(self, before):
        initial, final = self.versions[before], self.signal
        return {"before": measure(initial.wave), "after": measure(final.wave),
                "before_id": initial.id, "after_id": final.id}


def measure(wave):
    samples = np.asarray(wave.samples)
    return {"canonical_sha256": wave.canonical_sha256, "frames": wave.n_samples,
            "peak": float(np.max(np.abs(samples))), "rms": float(np.sqrt(np.mean(samples**2)))}


def execute_recipe(spec, inputs=None):
    if spec["version"] != VERSION:
        raise ValueError("unsupported DSP version")
    steps = spec["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_NODES:
        raise ValueError("expected 1–32 operations")
    versions = dict(inputs or {})
    if len(versions) > 16:
        raise ValueError("at most 16 external inputs")
    identities = {key: value.wave.canonical_sha256 for key, value in versions.items()}
    if spec.get("inputs", {}) != identities:
        raise ValueError("recipe input identities differ")
    for value in versions.values():
        length(value.wave.n_samples)
    history = []
    for order, step in enumerate(steps):
        start = perf_counter()
        name, kind = step["id"], step["type"]
        keys, params = step.get("inputs", []), step.get("parameters", {})
        if not isinstance(name, str) or not 1 <= len(name) <= 128 or name in versions:
            raise ValueError("invalid or duplicate output version name")
        if not isinstance(keys, list) or len(keys) > 16 or not isinstance(params, dict):
            raise ValueError("invalid operation inputs or parameters")
        if kind in {"mix", "overlay", "timeline", "concatenate"} and not keys:
            raise ValueError("composition requires an input")
        try:
            sources = [versions[key] for key in keys]
            params = {**OPERATION_DEFAULTS.get(kind, {}), **params}
            if kind in SOURCE_PARAMETERS:
                arguments = signature(SOURCE_PARAMETERS[kind]).bind(**params)
                arguments.apply_defaults()
                params = dict(arguments.arguments)
            if kind in {"mix", "overlay", "timeline"}:
                params = {"offsets_s": [0] * len(sources), "gains": [1 / len(sources)] * len(sources),
                          "headroom": .95, **params}
            output = waveform(OPERATIONS[kind]([np.asarray(item.wave.samples) for item in sources], **params))
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"DSP operation {order} ({name}, {kind}): {error}") from error
        source_ids = [{"id": item.id, "canonical_sha256": item.wave.canonical_sha256} for item in sources]
        if kind == "adjust_frequency":
            reference = params["asset_id"]
            source_ids.append({"id": reference, "canonical_sha256": render(STANDARD[reference]).canonical_sha256})
        source_type = "edited_unrated" if source_ids else "dsp_generated_unrated"
        seed = STANDARD[params["asset_id"]]["seed"] if kind == "adjust_frequency" else params.get("seed")
        identity = {"version": VERSION, "type": kind, "inputs": source_ids, "parameters": params,
                    "seed": seed, "order": order,
                    "source": source_type, **measure(output)}
        row = {**identity, "operation_id": digest(identity), "warnings": ["all_silence"] if not identity["peak"] else [],
               "processing_s": perf_counter() - start}
        history.append(row)
        ordered = {entry["operation_id"]: entry for item in sources
                   for entry in item.provenance.get("processing_history", []) if "operation_id" in entry}
        ordered[row["operation_id"]] = row
        roots = {digest(root): root for item in sources
                 for root in item.provenance.get("root_provenance", [item.provenance])}
        if len(ordered) > 256 or len(roots) > 64:
            raise ValueError("linked history exceeds 256 operations or 64 original sources")
        versions[name] = Signal(f"dsp/{row['operation_id']}", output, {
            "origin": source_type, "human_perception_verified": False, "canonical_sha256": identity["canonical_sha256"],
            "processing_history": list(ordered.values()), "source_references": source_ids,
            "root_provenance": list(roots.values()),
        })
    return Result(steps[-1]["id"], versions, history)


def save_recipe(path: Path, spec):
    with path.open("x", encoding="utf-8") as file:
        json.dump(spec, file, ensure_ascii=False, indent=2, allow_nan=False)


def load_recipe(path: Path):
    if path.stat().st_size > 256_000:
        raise ValueError("recipe file exceeds 256 KB")
    return json.loads(path.read_bytes())

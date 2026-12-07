"""Project-owned demo signals rendered using the Studio DSP primitives."""
from functools import lru_cache

import numpy as np

from hapticgpt_dsp import Signal, generate, mix, waveform


# name, procedure, positional parameters, named parameters
PRESETS = {
    "engine-start": ("Engine Start", "sweep", (2.6, .52, 40, 126), {"envelope": [[0, .15], [.13, 1], [.48, .6], [1, .27]]}),
    "engine-idle": ("Idle", "rumble", (3, .34, 58), {"rhythm_hz": 7}),
    "engine-accel": ("Acceleration", "sweep", (3, .55, 55, 224), {"envelope": [[0, .23], [.85, 1], [1, .65]]}),
    "engine-high": ("High RPM", "rumble", (3, .55, 220), {"rhythm_hz": 11}),
    "engine-decel": ("Deceleration", "sweep", (3, .5, 190, 44), {"envelope": [[0, .85], [.6, .5], [1, .08]]}),
    "engine-shift": ("Gear shift", "shift", (3.2, .48, 52), {}),
    "light-impact": ("Light Impact", "impact", (1.5, .27, 146), {}),
    "heavy-impact": ("Heavy Impact", "impact", (1.5, .70, 92), {}),
    "double-impact": ("Double Impact", "pair", (1.5, .60, 100), {}),
    "soft-decay-impact": ("Soft decay", "decay", (1.5, .58, 122), {}),
    "dragon": ("Dragon Landing · Impact + Rumble", "dragon", (2.9, .72, 72), {}),
    "charge": ("Energy Charge", "charge", (3.1, .59, 64), {}),
    "charge-strong": ("Higher Intensity", "charge", (3.1, .84, 64), {}),
    "charge-long": ("Extended Charge", "charge", (4.2, .59, 64), {}),
    "spatial": ("Spatial Carrier", "sine", (3, .49, 112), {"envelope": [[0, .25], [.12, 1], [.88, 1], [1, .25]]}),
    "steady": ("Fixed Intensity", "sine", (3.1, .38, 112), {}),
    "heartbeat": ("Heartbeat", "heartbeat", (3.8, .57, 76), {}),
}


def compose(sources, offsets):
    return waveform(mix([np.asarray(item.samples) for item in sources], offsets))


@lru_cache(maxsize=len(PRESETS))
def preset(key):
    title, kind, args, options = PRESETS[key]
    duration, amplitude, hz = args[:3]
    if kind == "shift":
        sweep = generate("sweep", duration, amplitude, hz, 205,
                         envelope=[[0,.28],[.42,1],[.47,.22],[.54,.6],[1,.88]])
        wave = compose([sweep, generate("impact", .14, .60, 148)], [0, 1.45])
    elif kind == "decay":
        wave = compose([generate("impact", duration, amplitude, hz),
                        generate("rumble",1,.24,46,envelope=[[0,.8],[1,.03]])], [0,.085])
    elif kind == "pair":
        sources = [generate("impact", duration, amplitude, hz), generate("impact", .18, amplitude, hz)]
        wave = compose(sources, [0, .39])
    elif kind == "dragon":
        sources = [generate("impact", duration, amplitude, hz), generate("rumble", 2.5, .37, 52,
                   envelope=[[0, 1], [.48, .62], [1, 0]])]
        wave = compose(sources, [0, .14])
    elif kind == "charge":
        sources = [generate("sweep", duration, amplitude * .7, hz, 235, envelope=[[0, .10], [.78, 1], [1, 0]]),
                   generate("impact", .17, amplitude, 124)]
        wave = compose(sources, [0, duration - .23])
    elif kind == "heartbeat":
        beat = generate("pulse", .13, amplitude, hz)
        echo = generate("pulse", .1, amplitude * .57, hz + 14)
        wave = compose([generate("sine", duration, 0, hz)] + [beat, echo] * 3, [0, .28, .48, 1.43, 1.64, 2.58, 2.79])
    else:
        wave = generate(kind, *args, **options)
    return Signal("experience-" + key, wave, {"origin": "DSP Generated", "title": title,
                  "recipe": {"profile": "experience-v1", "preset": key, "operation": kind,
                             "parameters": args, "options": options}})

"""Versioned deterministic DSP recipes for the distributable Standard Library."""

import numpy as np
from scipy.signal import butter, sosfilt

from hapticgpt.signals import CANONICAL_RATE, Waveform

RECIPE_VERSION = "phase8b-standard-dsp-v1"
LICENSE = "CC0-1.0"
AUTHOR = "HapticGPT AIR5212 project"


def recipe(asset_id, name, category, description, tags, seconds, hz, *, end_hz=None,
           level=(0.65, 0.65), pulses=(), shape=None, noise=0.0, modulation=None, seed=0):
    return {
        "asset_id": asset_id, "name": name, "category": category, "description": description,
        "tags": tags.split("|"), "parameters": {
            "seconds": seconds, "frequency_hz": [hz, end_hz if end_hz is not None else hz],
            "level": list(level), "pulses_start_width_gain": [list(pulse) for pulse in pulses],
            "shape": shape, "noise_mix": noise, "modulation_hz_depth": modulation,
            "seed": seed, "edge_fade_s": 0.008, "noise_band_hz": [45, 460],
        },
    }


STANDARD_RECIPES = (
    recipe("short-sharp-impact", "Short sharp impact", "impact", "A single crisp, short impact with a fast decay.", "short|sharp|impact|single onset", .16, 168, pulses=((.012,.095,1),)),
    recipe("heavy-rumble-impact", "Heavy impact with rumble", "impact", "A strong initial hit followed by an extended low-frequency decaying rumble.", "heavy impact|followed by|rumble|decay", 1.55, 43, shape="decay", pulses=((.006,.110,1),)),
    recipe("double-collision", "Double collision", "impact", "Two sharp impacts separated by a quiet gap, the second softer.", "double|sharp|collision|impact", .62, 122, pulses=((.02,.085,1),(.28,.12,.65))),
    recipe("metallic-tick", "Metallic tick", "impact", "A very short high-frequency tick with slight grain.", "high frequency|tick|crisp|short", .12, 365, noise=.12, seed=11, pulses=((.015,.055,1),)),
    recipe("heartbeat-double-pulse", "Heartbeat-like double pulse", "pulse", "Repeating heartbeat-like pairs, each with a stronger first thump and a softer second thump.", "heartbeat|double pulse|paired rhythm|thump", 2.80, 53, pulses=((.06,.115,1),(.245,.09,.65),(.86,.115,1),(1.045,.09,.65),(1.66,.115,1),(1.845,.09,.65),(2.46,.115,1),(2.645,.09,.65))),
    recipe("single-soft-pulse", "Single soft pulse", "pulse", "A single soft rounded low pulse with silence before and after.", "soft|single|pulse|rounded", .75, 38, pulses=((.12,.29,.66),)),
    recipe("three-separated-taps", "Three separated taps", "pulse", "Three evenly spaced short taps separated by quiet gaps.", "three taps|regular|pulse|rhythm", 1.10, 104, pulses=((.06,.105,1),(.40,.105,1),(.74,.105,1))),
    recipe("flutter-pulse", "Flutter pulse cluster", "pulse", "A tight flutter of four progressively softer pulses.", "flutter|cluster|four|pulse", .67, 148, pulses=((.02,.045,1),(.125,.045,.83),(.23,.045,.65),(.335,.045,.46))),
    recipe("steady-motor", "Steady motor", "motor", "A continuous steady motor-like vibration with gentle modulation.", "motor|steady|continuous|hum", 3.4, 92, modulation=(13,.13)),
    recipe("engine-startup", "Engine startup", "motor", "Two ignition stutters lead into a sustained motor vibration.", "engine startup|ignition|stutter|idle", 2.25, 52, end_hz=75, shape="ignition", pulses=((.08,.115,1),(.30,.135,.82))),
    recipe("racing-engine-acceleration", "Racing engine acceleration", "motor", "A race car motor revs gradually upward, sweeping from low to higher frequency with increasing intensity.", "racing engine|race car|acceleration|revving|rising frequency|motor", 3.2, 48, end_hz=205, level=(.24,.64), modulation=(16,.19)),
    recipe("motor-deceleration", "Motor deceleration", "motor", "A motor slows down, falling in frequency and intensity.", "motor|deceleration|falling frequency|decreasing intensity", 3.1, 188, end_hz=42, level=(.63,.16), modulation=(12,.12)),
    recipe("long-low-rumble", "Long low rumble", "rumble", "A sustained low-frequency rumble with slow undulations.", "rumble|low frequency|continuous|long", 6.4, 27, noise=.17, modulation=(.8,.28), seed=29),
    recipe("rumble-decay", "Rumble decay", "rumble", "A low rumble gradually fades away after a strong beginning.", "rumble|decay|fade out|low frequency", 2.69, 32, shape="decay", noise=.22, seed=10),
    recipe("surging-rumble", "Surging rumble", "rumble", "A gravelly low rumble with regular slow surges.", "rumble|surge|cyclic|gravel", 4.4, 35, modulation=(1.5,.60), noise=.24, seed=84),
    recipe("even-metronome", "Even metronome rhythm", "rhythm", "Six evenly spaced pulses form a steady metronome rhythm.", "regular rhythm|metronome|even|six pulses", 2.7, 87, pulses=tuple((.10+.42*i,.115,.85) for i in range(6))),
    recipe("accelerating-taps", "Accelerating taps", "rhythm", "Five short taps get closer together as the rhythm accelerates.", "rhythm|accelerating taps|shorter intervals|tap", 1.9, 117, pulses=tuple((s,.098,.87) for s in (.05,.65,1.08,1.39,1.61))),
    recipe("syncopated-rhythm", "Syncopated rhythm", "rhythm", "Strong and soft taps form an uneven syncopated rhythm.", "rhythm|uneven|syncopated|accent", 2.65, 141, pulses=((.08,.09,1),(.38,.075,.65),(.88,.09,.9),(1.62,.12,1),(1.81,.07,.63),(2.29,.11,.85))),
    recipe("alternating-accent", "Alternating accents", "rhythm", "A regular rhythm alternates strong and soft pulses.", "rhythm|alternating|accent|regular", 3.65, 69, pulses=tuple((.12+.49*i,.145,1 if i%2==0 else .52) for i in range(7))),
    recipe("short-warning", "Short warning notification", "notification", "A short sharp warning alert formed by two fast high-frequency bursts.", "short warning|notification|alert|two bursts", .42, 275, pulses=((.025,.085,1),(.175,.105,.88))),
    recipe("gentle-notification", "Gentle notification", "notification", "A single gentle rising prompt buzz.", "soft|gentle|notification|single|buzz", .37, 115, end_hz=170, pulses=((.02,.31,.62),)),
    recipe("triple-warning", "Triple warning", "notification", "Three repeated sharp warning buzzes with distinct gaps.", "warning|alert|three|notification", .92, 308, pulses=((.04,.115,1),(.31,.115,1),(.58,.115,1))),
    recipe("long-alarm", "Long oscillating alarm", "notification", "A sustained warning buzz oscillates in intensity.", "alarm|warning|continuous|modulation", 2.8, 245, modulation=(5,.54)),
    recipe("rising-intensity", "Gradually increasing intensity", "energy", "A steady-frequency vibration with an amplitude that gradually increases.", "increasing intensity|amplitude grows|crescendo|steady frequency", 2.65, 94, level=(.055,.70)),
    recipe("falling-intensity", "Gradually decreasing intensity", "energy", "A steady-frequency vibration with an amplitude that gradually decreases.", "decreasing intensity|amplitude falls|fade out|steady frequency", 2.41, 94, level=(.73,.055)),
    recipe("build-and-release", "Build and release", "energy", "A continuous vibration swells, reaches a broad peak, and falls away.", "build|release|swell|fade|energy", 3.55, 71, shape="arch", modulation=(7,.21)),
    recipe("sudden-energy-drop", "Sudden energy drop", "energy", "A strong steady vibration drops suddenly to a quiet tail.", "energy|sudden drop|quiet tail", 1.62, 136, shape="drop"),
    recipe("rough-texture", "Rough texture-like vibration", "texture", "A continuous irregular grainy buzz intended as a rough texture.", "rough texture|gritty|grainy|irregular|buzz", 1.95, 117, noise=.70, seed=135, modulation=(18,.26)),
    recipe("coarse-grain", "Coarse grain bursts", "texture", "Low, grainy vibration in three broad texture bursts.", "coarse|texture|gravel|grain", 1.5, 61, noise=.68, seed=224, pulses=((.03,.32,1),(.52,.28,.8),(1.02,.37,1))),
    recipe("smooth-fine-texture", "Smooth fine texture", "texture", "A higher, smooth sustained vibration with a subtle fine grain.", "smooth|fine|texture|continuous", 2.79, 198, noise=.24, seed=45, modulation=(22,.10)),
    recipe("sci-fi-charge", "Sci-fi energy charging", "sci-fi", "A sci-fi charge effect rises in pitch and intensity with throbbing modulation.", "sci-fi|energy charging|power up|rising frequency", 2.8, 62, end_hz=365, level=(.065,.73), modulation=(8,.38)),
    recipe("laser-pulse", "Laser-like pulse", "sci-fi", "A brief laser-like pulse sweeps downward rapidly.", "laser|sci-fi|short|falling frequency", .28, 420, end_hz=72, pulses=((.012,.205,1),)),
    recipe("energy-wave", "Science-fiction energy wave", "sci-fi", "An upward sweep swells then fades with fast modulation.", "sci-fi|energy wave|swell|rising frequency", 1.47, 81, end_hz=257, shape="arch", modulation=(25,.33)),
    recipe("beat-interference", "Slow beating vibration", "custom", "A sustained tone with slow beats from two close carrier frequencies.", "beating|dual frequency|periodic|continuous", 5.8, 72, shape="beat"),
    recipe("two-frequency-phases", "Two-frequency phases", "custom", "A continuous vibration moves from a low to a higher frequency stage.", "two phases|frequency step|continuous", 2.15, 51, end_hz=192, shape="step"),
    recipe("alternating-band-bursts", "Alternating band bursts", "custom", "Four separated bursts alternate a low and high carrier frequency.", "alternating frequency|four bursts|low high", 2.45, 48, end_hz=232, shape="alternate", pulses=((.08,.18,1),(.64,.18,.88),(1.2,.18,1),(1.76,.18,.88))),
    recipe("rain-on-a-window","Rain on a window","nature","Five irregular light water-drop pulses.", "rain|water|雨滴|自然", 2.3, 174,
           pulses=((.08,.10,.38),(.42,.08,.62),(.81,.09,.45),(1.48,.12,.73),(1.93,.14,.53))),
    recipe("ratchet-engagement","Ratchet engagement","mechanical","Three short ratchet clicks increase in intensity.", "ratchet|mechanical|棘轮|机械", 1.4, 210,
           pulses=((.12,.09,.42),(.49,.10,.63),(.91,.115,.89))),
    recipe("spatial-carrier-guide","Spatial carrier guide","spatial","Mono carrier for explicit left-right rendering in Experience Lab.", "spatial|pan|空间|左右", 3.2, 106,
           level=(.37,.49), modulation=(2,.24)),
)


def render(parameters: dict) -> Waveform:
    rate = CANONICAL_RATE
    seconds = parameters["seconds"]
    t = np.arange(round(seconds * rate)) / rate
    fraction = t / seconds
    start, end = parameters["frequency_hz"]
    shape = parameters["shape"]
    hz = np.linspace(start, end, t.size)
    if shape == "step":
        hz = np.where(fraction < .5, start, end)
    if shape == "alternate":
        hz = np.where((np.floor((t + .12) / .56) % 2) == 0, start, end)
    carrier = np.sin(2 * np.pi * np.cumsum(hz) / rate)
    if shape == "beat":
        carrier = (carrier + np.sin(2 * np.pi * (start + 1.7) * t)) / 2
    if parameters["noise_mix"]:
        low, high = parameters["noise_band_hz"]
        noise = sosfilt(butter(3, [low, high], btype="bandpass", fs=rate, output="sos"),
                        np.random.default_rng(parameters["seed"]).standard_normal(t.size))
        mix = parameters["noise_mix"]
        carrier = (1 - mix) * carrier + mix * np.tanh(5 * noise)
    envelope = np.ones(t.size)
    pulses = parameters["pulses_start_width_gain"]
    if pulses:
        envelope.fill(0)
        for onset, width, gain in pulses:
            position = (t - onset) / width
            active = (position >= 0) & (position < 1)
            envelope[active] += gain * np.sin(np.pi * position[active]) ** 2
    if shape == "decay":
        envelope += np.exp(-4.5 * fraction) * .61 if pulses else 0
        if not pulses:
            envelope *= np.exp(-4.5 * fraction)
        envelope = np.minimum(envelope, 1)
    if shape == "ignition":
        envelope += .68 * np.clip((t - .55) / .22, 0, 1)
    if shape == "arch":
        envelope *= np.sin(np.pi * fraction) ** 1.3
    if shape == "drop":
        envelope *= 1 - .85 * np.clip((t - .75) / .035, 0, 1)
    if parameters["modulation_hz_depth"]:
        hz_modulation, depth = parameters["modulation_hz_depth"]
        envelope *= 1 - depth / 2 + depth / 2 * np.cos(2 * np.pi * hz_modulation * t)
    fade = parameters["edge_fade_s"]
    edge = np.clip(np.minimum(t, t[-1] - t) / fade, 0, 1)
    output = carrier * envelope * np.linspace(*parameters["level"], t.size) * np.sin(np.pi * edge / 2) ** 2
    if not .1 <= seconds <= 10 or abs(output).max() < .01 or abs(output).max() >= .99:
        raise ValueError("invalid standard DSP duration or amplitude")
    return Waveform.from_samples(output)

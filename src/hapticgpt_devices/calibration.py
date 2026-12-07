"""Owner-triggered, bounded project DSP probes."""
from hapticgpt_dsp import Signal, generate
from .render import Recipe

SHAPES = {
    "tone": [[0,0],[.08,1],[.85,1],[1,0]],
    "single": [[0,0],[.03,1],[.16,0],[1,0]],
    "double": [[0,0],[.03,1],[.16,0],[.45,0],[.48,1],[.61,0],[1,0]],
    "rise": [[0,0],[.93,1],[1,0]],
    "fall": [[0,0],[.07,1],[1,0]],
}

def probe(pattern, hz, seconds, gain, side, dtype):
    if not (50 <= hz <= 400 and .5 <= seconds <= 4 and 0 < gain <= .2):
        raise ValueError("Calibration requires 50–400 Hz, 0.5–4 seconds and gain ≤ 0.20")
    def signal(kind, frequency):
        sweep = kind == "sweep"
        wave = generate("sweep" if sweep else "sine", seconds, .3, frequency,
                        end_hz=400 if sweep else None, envelope=SHAPES["tone" if sweep else kind])
        return Signal(f"probe-{kind}-{frequency}-{seconds}", wave, {"origin":"project DSP"})
    right = None
    if pattern in ("split", "mixed"):
        side = "independent"
        left = signal("tone", 100)
        right = signal("tone" if pattern=="split" else "double", 200)
    elif pattern in SHAPES or pattern=="sweep":
        left = signal(pattern, 50 if pattern=="sweep" else hz)
    else:
        raise ValueError("Unknown calibration pattern")
    return dict(signal=left, right=right, recipe=Recipe(mode=side, transition_s=min(3,seconds*.85), master_gain=gain, sample_format=dtype))

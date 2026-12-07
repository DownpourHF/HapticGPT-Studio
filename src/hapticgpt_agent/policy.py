"""Validate untrusted plans before permitting any Studio side effects."""
from dataclasses import asdict
import re

from hapticgpt_dsp import number, integer
from hapticgpt_studio.tools import SCHEMAS, contract, validate

from .schemas import bounded_json, check_step_id, step

GENERATION = {"generate_text", "generate_audio"}
DSP = {"generate_dsp", "adjust_frequency", "apply_gain", "apply_envelope", "crop", "repeat",
       "concatenate", "mix", "filter", "adjust_duration", "execute_recipe"}
READ = {"search_library", "analyze_haptic", "describe_haptic", "retrieve_similar"}
ROUTE = {
    "create": DSP | READ | GENERATION,
    "edit": DSP | READ,
    "retrieve": {"search_library"},
    "analyze": READ - {"search_library"},
    "compare": READ - {"search_library"},
    "save": {"save_asset"},
    "export": {"export_asset"},
    "undo": set(),
    "redo": set(),
}
RECIPE = {
    "generate_dsp": ("generate_dsp", 0),
    "adjust_frequency": ("adjust_frequency", 0),
    "gain": ("apply_gain", 1),
    "envelope": ("apply_envelope", 1),
    "crop": ("crop", 1),
    "repeat": ("repeat", 1),
    "concatenate": ("concatenate", -1),
    "mix": ("mix", -1),
    "filter": ("filter", 1),
    "adjust_duration": ("adjust_duration", 1),
    "fade_out": (None, 1),
    "fade_in": (None, 1),
}


def spec(name):
    original = SCHEMAS[name]
    if name in GENERATION:
        fields = {"mode", "text", "duration_s", "audio"}
        return contract({k: v for k, v in original["properties"].items() if k in fields}, original["required"])
    if name == "execute_recipe":
        return contract({"inputs": {"type": "object"}, "operations": {"type": "array", "maxItems": 16}},
                        ["inputs", "operations"])
    return original


def catalog(operation, strategy, output_cap=10):
    names = ROUTE[operation] - (GENERATION if strategy != "ai-first" else set())
    def documented(name):
        schema = spec(name)
        ranges = numeric_ranges(name, output_cap)
        return {**schema, "properties": {
            key: ({**value, "minimum": ranges[key][0], "maximum": ranges[key][1]} if key in ranges else value)
            for key, value in schema["properties"].items()}}

    data = {name: documented(name) for name in sorted(names)}
    if "execute_recipe" in names:
        data["execute_recipe"] = {**data["execute_recipe"], "operations": {
            kind: {"tool_shape": tool, "input_count": arity,
                   "parameter_bounds": {key: limits for key, limits in numeric_ranges(tool, output_cap).items()
                                        if key in spec(tool)["properties"]} if tool else {"seconds": (1/8000, output_cap)}}
            for kind, (tool, arity) in RECIPE.items()}}
    return data


def _numeric(p):
    for value in p:
        if value is None:
            continue
        if type(value) not in (float, int):
            raise ValueError("invalid numeric array")


def numeric_ranges(name, output_cap):
    return {"seconds": (.1 if name in {"generate_dsp", "adjust_frequency"} else 1/8000, output_cap),
              "duration_s": (1, min(5, output_cap)), "amplitude": (0, 1),
              "frequency_hz": (1, 3999), "end_hz": (1, 3999), "rhythm_hz": (.1, 20),
              "modulation_depth": (0, 1), "headroom": (.01, 1), "gain": (-8, 8),
              "start_s": (0, output_cap), "end_s": (1/8000, output_cap), "gap_s": (0, output_cap)}


def parameters(name, p, output_cap):
    if type(p) is not dict:
        raise ValueError("tool parameters must be a JSON object")
    validate(p, spec(name))
    for field, (lo, hi) in numeric_ranges(name, output_cap).items():
        if field in p:
            try:
                number(p[field], lo, hi)
            except ValueError as error:
                raise ValueError(f"{name}.{field}: {error}") from None
    for field, (lo, hi) in {"seed": (0, 2**32-1), "count": (1, 64), "top_k": (1, 16), "order": (1, 8)}.items():
        if field in p:
            integer(p[field], lo, hi)
    for field in ("points", "envelope"):
        if field in p:
            points = p[field]
            if not 2 <= len(points) <= 32 or any(type(point) is not list or len(point) != 2 for point in points):
                raise ValueError("envelope requires 2–32 [fraction, gain] pairs")
            fractions = [number(point[0], 0, 1) for point in points]
            for point in points:
                number(point[1], 0, 8)
            if fractions[0] != 0 or fractions[-1] != 1 or any(a >= b for a, b in zip(fractions, fractions[1:])):
                raise ValueError("envelope fractions must increase from 0 to 1")
    for field, limit, lo, hi in (("gains", 16, -8, 8), ("offsets_s", 16, 0, output_cap),
                                 ("level", 2, 0, 1), ("cutoff_hz", 2, 1, 3999)):
        if field in p:
            data = p[field] if isinstance(p[field], list) else [p[field]]
            _numeric(data)
            if not 1 <= len(data) <= limit:
                raise ValueError(f"invalid {field} length")
            for value in data:
                number(value, lo, hi)
            if field == "level" and len(data) != 2:
                raise ValueError("level requires two values")
    if name == "filter":
        cutoff = p["cutoff_hz"]
        if p["mode"] == "bandpass":
            if type(cutoff) is not list or len(cutoff) != 2 or cutoff[0] >= cutoff[1]:
                raise ValueError("bandpass requires two ascending cutoffs")
        elif type(cutoff) is list:
            raise ValueError("lowpass and highpass require one numeric cutoff")
    if name == "crop" and p["start_s"] >= p["end_s"]:
        raise ValueError("crop end must follow start")
    if name == "generate_text" and not (p["text"].isascii() and p["text"].isprintable()):
        raise ValueError("HapticGen needs printable ASCII English text")
    if name == "adjust_frequency":
        from hapticgpt_dsp import STANDARD
        if p["asset_id"] not in STANDARD:
            raise ValueError("frequency rerender needs a public standard recipe ID")


def _recipe(p, cap, ref):
    if len(p["inputs"]) > 16 or not 1 <= len(p["operations"]) <= 16:
        raise ValueError("recipe requires 1–16 operations and at most 16 bindings")
    known = set(p["inputs"])
    for name, reference in p["inputs"].items():
        check_step_id(name)
        ref(reference)
    for node in p["operations"]:
        if type(node) is not dict or set(node) != {"id", "type", "inputs", "parameters"}:
            raise ValueError("invalid nested recipe node")
        name, kind, inputs, params = (node[k] for k in ("id", "type", "inputs", "parameters"))
        check_step_id(name)
        if name in known or type(kind) is not str or kind not in RECIPE or type(inputs) is not list:
            raise ValueError("unknown recipe operation or duplicate node")
        if any(type(i) is not str or i not in known for i in inputs):
            raise ValueError("invalid recipe input reference")
        tool, arity = RECIPE[kind]
        if (arity >= 0 and len(inputs) != arity) or (arity == -1 and not 1 <= len(inputs) <= 16):
            raise ValueError("invalid recipe input count")
        if type(params) is not dict or {"signals", "signal"} & params.keys():
            raise ValueError("invalid recipe parameter object")
        if tool:
            shape = {"signals": inputs} if arity == -1 else {"signal": inputs[0]} if arity == 1 else {}
            parameters(tool, {**params, **shape}, cap)
        else:
            if set(params) != {"seconds"}:
                raise ValueError("fade expects seconds")
            number(params["seconds"], 1/8000, cap)
        known.add(name)


def validate_plan(steps, intent, budget, *, has_audio=False, current=False, previous=False, repair=False):
    if not isinstance(steps, list) or len(steps) > min(16, budget.tool_calls):
        raise ValueError("plan exceeds tool budget or is not a list")
    bounded_json([asdict(entry) for entry in steps], limit=65_536)
    known = {}
    gains = []
    for entry in steps:
        check_step_id(entry.step_id)
        allow = DSP if repair else ROUTE[intent.operation]
        if entry.step_id in known or type(entry.tool) is not str or entry.tool not in allow:
            raise ValueError("unapproved tool or duplicate plan step")
        if type(entry.purpose) is not str or not 1 <= len(entry.purpose) <= 512:
            raise ValueError("provide a bounded design purpose")
        p, name = entry.parameters, entry.tool
        bounded_json(p)
        if entry != step(entry.step_id, name, entry.purpose, **p):
            raise ValueError("plan reference metadata differs from parameters")
        if name in GENERATION:
            if intent.strategy != "ai-first" or (name == "generate_audio") != has_audio:
                raise ValueError("generation is unavailable for this modality or design strategy")
        parameters(name, p, budget.max_output_seconds)

        def ref(value):
            if value == "$current" and current or value == "$previous" and previous:
                return
            match = re.fullmatch(r"\$([a-z][a-z0-9_-]{0,30})\.(asset|signal)", value) if type(value) is str else None
            if not match:
                raise ValueError("unregistered or nonlocal signal reference")
            kind = known.get(match[1])
            if not (match[2] == "asset" and kind == "search_library" or match[2] == "signal" and kind in DSP | GENERATION):
                raise ValueError("forward, nonexistent or incompatible program reference")

        if "signal" in p:
            ref(p["signal"])
        if "signals" in p:
            if not 1 <= len(p["signals"]) <= 16:
                raise ValueError("invalid signal list")
            for value in p["signals"]:
                ref(value)
        if "audio" in p and p["audio"] != "$audio":
            raise ValueError("audio must use a registered attachment")
        if name == "execute_recipe":
            _recipe(p, budget.max_output_seconds, ref)
            gains.extend(node["parameters"]["gain"] for node in p["operations"] if node["type"]=="gain")
        if name == "apply_gain":
            gains.append(p["gain"])
        known[entry.step_id] = name
    if intent.change=="fractional_window" and not repair:
        target = intent.phases[0]["gain"]
        if len(gains)!=1 or abs(gains[0]-target)>.025:
            raise ValueError("The attenuation needs one linear gain multiplier matching the window's requested fraction")

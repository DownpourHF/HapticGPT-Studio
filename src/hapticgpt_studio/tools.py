"""Allowlisted, JSON-callable Studio tools. External WAVs are registered by trusted hosts."""
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter
from uuid import uuid4

from hapticgpt.signals import MAX_WAV_BYTES
from hapticgpt.text_cli import text_request
from hapticgpt_dsp import (MAX_FRAMES, VERSION, Signal, execute_recipe,
                           measure, number, save_recipe)
from hapticgpt_v3.service import UnderstandingService

from .cache import file_sha
from .worker import publish

TOOL_VERSION = "phase9a-tools-v1"

STRING = {"type": "string", "minLength": 1, "maxLength": 512}
NUMBER = {"type": "number"}
BOOLEAN = {"type": "boolean"}
INTEGER = {"type": "integer"}
OBJECT = {"type": "object"}
LIST = {"type": "array", "maxItems": 32}
WAVE = STRING
OPTIONS = {"mode": {"enum": ["fast", "standard"]}, "target": INTEGER, "max_attempts": INTEGER,
           "backend": {"enum": ["cpu", "cuda"]}, "precision": {"enum": ["fp32", "fp16", "bf16"]},
           "fallback": BOOLEAN, "regenerate": BOOLEAN, "score": BOOLEAN, "timeout_s": NUMBER}
PRIMITIVE = {"kind": {"enum": ["sine", "pulse", "burst", "rumble", "sweep", "am", "noise", "impact"]},
             "seconds": NUMBER, "amplitude": NUMBER, "frequency_hz": NUMBER, "end_hz": NUMBER,
             "rhythm_hz": NUMBER, "envelope": LIST, "seed": INTEGER, "modulation_depth": NUMBER}


def contract(properties, required=()):
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


SCHEMAS = {
    "generate_text": contract({"text": STRING, "duration_s": NUMBER, "seeds": LIST, "sampling": OBJECT, **OPTIONS}, ["text"]),
    "generate_audio": contract({"audio": STRING, "seeds": LIST, "generators": LIST, **OPTIONS}, ["audio"]),
    "get_job_status": contract({"job_id": STRING}, ["job_id"]),
    "get_job_result": contract({"job_id": STRING}, ["job_id"]),
    "cancel_job": contract({"job_id": STRING}, ["job_id"]),
    "submit_job": contract({"task": {"enum": ["text", "audio"]}, "parameters": OBJECT}, ["task", "parameters"]),
    "job_signal": contract({"job_id": STRING, "ordinal": INTEGER}, ["job_id", "ordinal"]),
    "execute_recipe": contract({"recipe": OBJECT, "inputs": OBJECT}, ["recipe"]),
    "generate_dsp": contract(PRIMITIVE, ["kind", "seconds"]),
    "search_library": contract({"query": STRING, "top_k": INTEGER}, ["query"]),
    "retrieve_similar": contract({"signal": WAVE, "top_k": INTEGER}, ["signal"]),
    "analyze_haptic": contract({"signal": WAVE}, ["signal"]),
    "describe_haptic": contract({"signal": WAVE}, ["signal"]),
    "evaluate_semantic": contract({"text": STRING, "signal": WAVE}, ["text", "signal"]),
    "evaluate_preference": contract({"signal": WAVE, "text": STRING, "audio": STRING, "timeout_s": NUMBER}, ["signal"]),
    "check_constraints": contract({"signal": WAVE, "constraints": LIST}, ["signal", "constraints"]),
    "save_asset": contract({"signal": WAVE, "name": STRING}, ["signal", "name"]),
    "export_asset": contract({"signal": WAVE}, ["signal"]),
}

DSP_TOOLS = {
    "apply_gain": ("gain", {"gain": NUMBER}, ["gain"], False),
    "apply_envelope": ("envelope", {"points": LIST}, ["points"], False),
    "crop": ("crop", {"start_s": NUMBER, "end_s": NUMBER}, ["start_s", "end_s"], False),
    "repeat": ("repeat", {"count": INTEGER, "gap_s": NUMBER}, ["count"], False),
    "concatenate": ("concatenate", {}, [], True),
    "mix": ("mix", {"offsets_s": LIST, "gains": LIST, "headroom": NUMBER}, [], True),
    "filter": ("filter", {"mode": {"enum": ["lowpass", "highpass", "bandpass"]},
                          "cutoff_hz": {"type": ["array", "number"]}, "order": INTEGER}, ["mode", "cutoff_hz"], False),
    "adjust_duration": ("adjust_duration", {"seconds": NUMBER}, ["seconds"], False),
}
for name, (_, properties, required, multi) in DSP_TOOLS.items():
    field = "signals" if multi else "signal"
    SCHEMAS[name] = contract({**properties, field: LIST if multi else WAVE}, [*required, field])
SCHEMAS["adjust_frequency"] = contract({"asset_id": STRING, "frequency_hz": NUMBER, "end_hz": NUMBER,
                                        "seconds": NUMBER, "level": LIST}, ["asset_id"])


def validate(parameters, schema):
    unknown = set(parameters) - schema["properties"].keys()
    missing = set(schema["required"]) - parameters.keys()
    if unknown or missing:
        raise ValueError(f"unknown arguments {sorted(unknown)}; missing {sorted(missing)}")
    types = {"number": (int, float), "integer": (int,), "string": (str,),
             "boolean": (bool,), "array": (list,), "object": (dict,)}
    for key, value in parameters.items():
        spec = schema["properties"][key]
        allowed = spec.get("type")
        if isinstance(allowed, str):
            allowed = [allowed]
        if allowed and not any(type(value) in types[entry] for entry in allowed):
            raise ValueError(f"invalid type for {key}")
        if "enum" in spec and value not in spec["enum"]:
            raise ValueError(f"unsupported value for {key}")
        if type(value) is str and not spec.get("minLength", 0) <= len(value) <= spec.get("maxLength", 512):
            raise ValueError(f"invalid length for {key}")
        if type(value) is list and len(value) > spec.get("maxItems", 32):
            raise ValueError(f"too many elements in {key}")


def check_constraints(wave, measured, rules):
    if not isinstance(rules, list) or not 1 <= len(rules) <= 16:
        raise ValueError("provide 1–16 constraints")
    checks = []
    for rule in rules:
        kind, severity = rule["kind"], rule.get("severity", "hard")
        if severity not in {"hard", "soft"}:
            raise ValueError("constraint severity must be hard or soft")
        value = None
        verdict = "unknown"
        if kind in {"duration_s", "peak", "rms", "dominant_hz", "events"}:
            label = {"duration_s": "duration_s", "peak": "peak_relative", "rms":"rms_relative",
                     "dominant_hz": "dominant_hz"}.get(kind)
            value = measured[label] if label else len(measured["events"])
            lo = number(rule.get("min", 0), 0, 4000)
            hi = number(rule.get("max", 4000), lo, 4000)
            if value is not None:
                verdict = "pass" if lo <= value <= hi else "fail"
        elif kind == "pulse_interval_s":
            lo = number(rule["min"], 0, 10)
            hi = number(rule["max"], lo, 10)
            peaks = [item["peak_s"] for item in measured["events"]]
            if len(peaks)>1:
                value = [second-first for first,second in zip(peaks,peaks[1:])]
                verdict = "pass" if all(lo <= interval <= hi for interval in value) else "fail"
        elif kind == "window_peak":
            a = round(number(rule["start_s"],0,10)*8000)
            b = round(number(rule["end_s"],0,10)*8000)
            lo = number(rule["min"],0,1)
            hi = number(rule["max"],lo,1)
            if a < b <= wave.n_samples:
                value = max((abs(sample) for sample in wave.samples[a:b]), default=0)
                verdict = "pass" if lo <= value <= hi else "fail"
        elif kind == "trend":
            requested = rule["value"]
            if requested not in {"increasing", "decreasing", "steady"}:
                raise ValueError("invalid envelope trend")
            if measured["status"] == "ok":
                value = measured["envelope_trend"]
                verdict = "pass" if value == requested else "fail"
        elif kind == "perceptual":
            value = None
        else:
            raise ValueError(f"unknown constraint {kind}")
        checks.append({"kind": kind, "severity": severity, "status": verdict, "measured": value,
                       "requirement": rule})
    hard = [item["status"] for item in checks if item["severity"] == "hard"]
    return {"canonical_sha256": wave.canonical_sha256, "checks": checks,
            "hard_constraints": "fail" if "fail" in hard else "unknown" if "unknown" in hard else "pass",
            "analysis_version": measured["version"], "human_perception_verified": False}


class StudioTools:
    def __init__(self, library_root, workspace, runtime=None, *, text_encoder=None):
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.service = UnderstandingService(Path(library_root), text_encoder=text_encoder)
        self.runtime = runtime
        self.registered = {}
        self.audio = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.service.close()

    def register_audio(self, path: Path):
        """Trusted host registration. JSON callers use the returned opaque handle."""
        path = Path(path).resolve(strict=True)
        if path.suffix.casefold() != ".wav" or not path.is_file() or path.stat().st_size > MAX_WAV_BYTES:
            raise ValueError("expected a bounded WAV")
        handle = "audio/" + uuid4().hex
        self.audio[handle] = path
        return handle

    def register_wave(self, signal: Signal):
        if signal.wave.n_samples > MAX_FRAMES:
            raise ValueError("DSP input is longer than ten seconds")
        handle = "input/" + uuid4().hex
        self.registered[handle] = signal
        return handle

    def resolve(self, reference):
        if reference in self.registered:
            return self.registered[reference]
        if re.fullmatch(r"dsp/[a-f0-9]{64}", reference):
            root = self.workspace / reference
            meta = json.loads((root / "manifest.json").read_bytes())
            signal = Signal.from_wav(reference, root / "wave.wav", meta["provenance"])
            if signal.wave.canonical_sha256 != meta["canonical_sha256"]:
                raise ValueError("stored DSP output hash differs")
            return signal
        asset = self.service.store.get_asset(reference)
        return Signal(reference, self.service.store.read_wave(reference), asset["provenance"])

    def _dsp(self, recipe, references):
        from hapticgpt_dsp import digest

        inputs = {key: self.resolve(handle) for key, handle in references.items()}
        result = execute_recipe(recipe, inputs)
        persisted = []
        for step in recipe["steps"]:
            signal = result.versions[step["id"]]
            root = self.workspace / signal.id
            root.mkdir(parents=True, exist_ok=True)
            if not (root / "manifest.json").exists():
                write = root / "wave.wav"
                if not write.exists():
                    from hapticgpt.signals import write_float_wav

                    write_float_wav(write, signal.wave)
                publish(root / "manifest.json", {"provenance": signal.provenance, **measure(signal.wave),
                                                 "canonical_wav_sha256": file_sha(write)})
            persisted.append(signal.id)
        recipes = self.workspace / "recipes"
        recipes.mkdir(exist_ok=True)
        recipe_id = digest(recipe)
        recipe_path = recipes / f"{recipe_id}.json"
        if not recipe_path.exists():
            save_recipe(recipe_path, recipe)
        return {"signal": result.signal.id, "versions": persisted, "recipe_id": recipe_id,
                "history": result.history, **measure(result.signal.wave)}

    def _single_edit(self, kind, references, parameters):
        inputs = {f"input-{i}": value for i, value in enumerate(references)}
        spec = {"version": VERSION, "inputs": {name: self.resolve(value).wave.canonical_sha256
                                               for name, value in inputs.items()},
                "steps": [{"id": "result", "type": kind, "inputs": list(inputs), "parameters": parameters}]}
        return self._dsp(spec, inputs)

    def call(self, name, parameters):
        started = perf_counter()
        response = {"tool": name, "version": TOOL_VERSION, "request_id": uuid4().hex,
                    "human_perception_verified": False}
        try:
            if not isinstance(parameters, dict) or len(json.dumps(parameters, allow_nan=False)) > 262_144:
                raise ValueError("tool parameters must fit a 256 KiB JSON object")
            validate(parameters, SCHEMAS[name])
            result = self._dispatch(name, dict(parameters))
            if isinstance(result, dict) and "error" in result:
                response.update(status=result["status"], error=result["error"], result=result)
            else:
                response.update(status="ok", result=result)
        except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
            response.update(status="failed", error={"code": type(exc).__name__, "detail": str(exc),
                                                   "stage": getattr(exc, "stage", name)})
        response["elapsed_s"] = perf_counter() - started
        return response

    def _dispatch(self, name, p):
        if name == "execute_recipe":
            return self._dsp(p["recipe"], p.get("inputs", {}))
        if name in {"generate_dsp", "adjust_frequency"}:
            return self._single_edit(name, [], p)
        if name in DSP_TOOLS:
            kind, _, _, multi = DSP_TOOLS[name]
            refs = p.pop("signals") if multi else [p.pop("signal")]
            if not 1 <= len(refs) <= 16:
                raise ValueError("provide 1–16 waveforms")
            return self._single_edit(kind, refs, p)
        if name == "search_library":
            return self.service.search_library(**p)
        if name in {"generate_text", "generate_audio", "submit_job", "get_job_status", "get_job_result",
                    "cancel_job", "job_signal"}:
            return self._job_tool(name, p)
        reference = p.pop("signal")
        signal = self.resolve(reference)
        wave = signal.wave
        if wave.n_samples > MAX_FRAMES:
            raise ValueError("Studio signal exceeds the ten-second tool limit")
        if name == "evaluate_preference":
            return self._reward(signal, p)
        if name == "save_asset":
            if reference.startswith("dsp/"):
                return self.service.save_dsp(wave, asset_id="edit-" + reference.split("/")[1][:24],
                                             name=p["name"], provenance=signal.provenance)
            candidate = signal.provenance
            if (candidate.get("origin") == "generated_unrated" and
                    {"raw_path", "canonical_path", "candidate_id"} <= candidate.keys()):
                return self.service.save_candidate(Path(candidate["raw_path"]), Path(candidate["canonical_path"]),
                                                   candidate, name=p["name"])
            raise ValueError("save_asset expects a Studio DSP output or an identified job candidate")
        if name == "export_asset":
            from hapticgpt.signals import write_float_wav

            target = self.workspace / "exports"
            target.mkdir(exist_ok=True)
            artifact_id = uuid4().hex
            path = target / (artifact_id + ".wav")
            return {"artifact_id": artifact_id, "wav_sha256": write_float_wav(path, wave),
                    "canonical_sha256": wave.canonical_sha256, "provenance": signal.provenance}
        if name == "check_constraints":
            return check_constraints(wave, self.service.analyze_haptic(wave)["result"], p["constraints"])
        if name == "analyze_haptic":
            analyzed = self.service.analyze_haptic(wave)
            return {**analyzed, "input_provenance": signal.provenance,
                    "waveform_preview": self.service.get_waveform_preview(wave)["result"],
                    "spectrum_preview": self.service.get_spectrum_preview(wave)["result"]}
        if name == "describe_haptic":
            return self.service.describe_haptic(wave)
        if name == "retrieve_similar":
            return self.service.retrieve_haptic(wave, **p)
        return self.service.semantic_similarity(p["text"], wave)

    def _job_tool(self, name, p):
        if self.runtime is None:
            raise ValueError("tool requires a generation runtime")
        if name == "submit_job":
            tool = "generate_" + p["task"]
            validate(p["parameters"], SCHEMAS[tool])
            return self._job_tool(tool, dict(p["parameters"]))
        if name == "generate_text":
            return {"job_id": self.runtime.submit_text(**p)}
        if name == "generate_audio":
            return {"job_id": self.runtime.submit_audio(self.audio[p.pop("audio")], **p)}
        if name == "cancel_job":
            return self.runtime.cancel_job(p["job_id"])
        row = self.runtime.get_job_status(p["job_id"])
        if name == "job_signal":
            candidate = next((item for item in row["candidates"]
                              if item["ordinal"] == p["ordinal"] and item["status"] == "valid"), None)
            if candidate is None:
                raise ValueError("ordinal has no valid exported candidate")
            signal = Signal.from_wav(candidate["id"], Path(candidate["canonical_path"]), candidate)
            if signal.wave.canonical_sha256 != candidate["canonical_sha256"]:
                raise ValueError("job signal identity differs")
            return {"signal": self.register_wave(signal), "canonical_sha256": signal.wave.canonical_sha256}
        return row

    def _reward(self, signal, condition):
        if self.runtime is None:
            raise ValueError("tool requires a generation runtime")
        timeout = condition.pop("timeout_s", None)
        deadline = None if timeout is None else perf_counter() + number(timeout, .1, 60)
        if set(condition) == {"text"}:
            text_request(condition["text"], 1, [0], {})
            task = "text"
            input_hash = sha256(condition["text"].encode()).hexdigest()
        elif set(condition) == {"audio"}:
            task = "audio"
            path = self.audio[condition["audio"]]
            input_hash = file_sha(path)
            condition = {"input_path": str(path)}
        else:
            raise ValueError("provide exactly one text or registered audio condition")
        from hapticgpt.signals import write_float_wav

        staging = self.workspace / "reward-inputs"
        staging.mkdir(exist_ok=True)
        digest = signal.wave.canonical_sha256
        path = staging / f"{digest}.wav"
        wav_sha = write_float_wav(path, signal.wave) if not path.exists() else file_sha(path)
        row = {"canonical_path": str(path), "canonical_sha256": digest, "canonical_wav_sha256": wav_sha,
               "candidate_id": signal.id}
        if deadline is None:
            return self.runtime.evaluate_preference(task, condition, [row], input_hash)
        return self.runtime.evaluate_preference(task, condition, [row], input_hash, deadline=deadline)

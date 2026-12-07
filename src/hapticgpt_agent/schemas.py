"""JSON contracts for design intent, executable plans, and task limits."""
from dataclasses import dataclass, field
import json
import math
import re


def bounded_json(data, *, limit=32_768):
    def walk(value, depth):
        if depth > 10:
            raise ValueError("JSON nesting exceeds ten levels")
        if isinstance(value, dict):
            if len(value) > 64 or any(type(k) is not str or len(k) > 128 for k in value):
                raise ValueError("invalid JSON object keys")
            for child in value.values():
                walk(child, depth + 1)
        elif isinstance(value, list):
            if len(value) > 64:
                raise ValueError("JSON list exceeds 64 entries")
            for child in value:
                walk(child, depth + 1)
        elif type(value) is float and not math.isfinite(value):
            raise ValueError("non-finite parameter")
        elif type(value) is int and abs(value) > 2**53:
            raise ValueError("integer exceeds interoperable range")
        elif type(value) is str and len(value) > limit:
            raise ValueError("JSON string exceeds request limit")
        elif type(value) not in (str, int, float, bool, type(None)):
            raise ValueError("expected JSON values")
    walk(data, 0)
    if len(json.dumps(data, ensure_ascii=False, allow_nan=False).encode()) > limit:
        raise ValueError("JSON byte budget exceeded")


@dataclass(frozen=True)
class Budget:
    corrections: int = 2
    llm_calls: int = 4
    tool_calls: int = 24
    ai_attempts: int = 5
    seconds: float = 120
    max_output_seconds: float = 10

    def __post_init__(self):
        for value, cap in ((self.corrections, 2), (self.llm_calls, 4), (self.tool_calls, 24), (self.ai_attempts, 5)):
            if type(value) is not int or not 0 <= value <= cap:
                raise ValueError(f"integer budget must be between 0 and {cap}")
        for value, lower, upper in ((self.seconds, .1, 600), (self.max_output_seconds, .1, 10)):
            if type(value) not in (int, float) or not lower <= value <= upper:
                raise ValueError(f"time budget must be between {lower} and {upper}")


@dataclass
class DesignIntent:
    user_message: str
    operation: str
    target_effect: str
    scene: str | None = None
    modality: str = "text"
    current_signal: str | None = None
    duration_s: float | None = None
    intensity: str | None = None
    frequency_hz: float | None = None
    events: int | None = None
    rhythm_hz: float | None = None
    phases: list = field(default_factory=list)
    envelope: str | None = None
    exclusions: list = field(default_factory=list)
    hard_constraints: list = field(default_factory=list)
    soft_goals: list = field(default_factory=list)
    strategy: str = "dsp-first"
    generation_prompt_en: str | None = None
    missing: list = field(default_factory=list)
    defaults: dict = field(default_factory=dict)
    change: str | None = None
    budget: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Step:
    step_id: str
    tool: str
    parameters: dict
    input_references: list
    expected_output: str
    dependencies: list
    purpose: str
    requires_ai_generation: bool


def references(value):
    if isinstance(value, str) and value.startswith("$"):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from references(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from references(item)


def step(step_id, tool, purpose, **params):
    refs = sorted(set(references(params)))
    deps = sorted({ref[1:].split(".")[0] for ref in refs if ref[1:] not in {"current", "previous", "audio"}})
    gen = tool in {"generate_text", "generate_audio"}
    output = "generation_job" if gen else "library_matches" if tool == "search_library" else "tool_result"
    return Step(step_id, tool, params, refs, output, deps, purpose, gen)


def check_step_id(value):
    if type(value) is not str or not re.fullmatch(r"[a-z][a-z0-9_-]{0,30}", value):
        raise ValueError("invalid plan step identifier")

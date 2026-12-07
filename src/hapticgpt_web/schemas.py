"""Inputs accepted by the loopback Studio host."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Short = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
Prompt = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]
Seed = Annotated[int, Field(ge=0, le=2**32 - 1)]
Backend = Literal["auto", "cpu", "cuda"]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


Language = Literal["en", "zh", "bilingual"]


class LanguagePreference(Input):
    language: Language


class Settings(Input):
    provider: Literal["rule", "fixture", "openai"] = "rule"
    model: Annotated[str, StringConstraints(strip_whitespace=True, max_length=128)] = ""
    model_profile: Literal["fast", "balanced", "advanced", "deep", "custom"] = "balanced"
    reasoning_effort: Literal["none", "low", "medium", "high"] = "none"
    planner_fallback: bool = False
    backend: Backend = "auto"
    fallback: bool = True
    cache: bool = True
    count: int = Field(default=1, ge=1, le=5)
    duration: float = Field(default=2, ge=1, le=5)
    preload: Literal["off", "text", "audio"] = "off"
    performance_mode: Literal["economy", "balanced", "performance"] = "economy"
    model_idle_seconds: int | None = Field(default=None, ge=1, le=3600)
    keep_cuda: bool = True
    keep_audio: bool = True
    keep_reward: bool = True
    preload_reward: bool = False
    language: Language = "en"
    feedback_language: Literal["follow", "en", "zh", "bilingual"] = "follow"
    theme: Literal["graphite", "deep"] = "graphite"


class Title(Input):
    name: Short


class Message(Input):
    message: Prompt
    attachment: str | None = None
    review_plan: bool = False
    request_id: str | None = Field(default=None, pattern="^[a-f0-9]{32}$")


class Generation(Input):
    mode: Literal["fast", "standard"] = "fast"
    target: int | None = Field(default=None, ge=1, le=5)
    seed: Seed | None = None
    action: Literal["generate", "again", "variants"] = "generate"


class PreparePrompt(Input):
    text: Prompt


class TextRequest(Generation):
    text: Prompt
    original_prompt: Prompt | None = None
    preparation_id: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")] | None = None
    reuse_job: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")] | None = None
    duration: float | None = Field(default=None, ge=1, le=5)
    backend: Backend | None = None


class AudioRequest(Generation):
    attachment: str
    generators: list[Literal["s2h_model1", "s2h_model2", "s2h_envelope_200hz"]] | None = Field(
        default=None, min_length=1, max_length=3
    )


class AssetEdit(Input):
    name: Short | None = None
    description: str | None = Field(default=None, max_length=512)
    category: Short | None = None
    tags: list[Short] | None = Field(default=None, max_length=16)


class EditStep(Input):
    type: Literal["gain", "fade_in", "fade_out", "crop", "adjust_duration", "repeat", "loop",
                  "filter", "envelope", "adjust_frequency", "concatenate", "timeline", "silence"]
    inputs: list[str] = Field(default_factory=list, max_length=16)
    parameters: dict = Field(default_factory=dict)


class Edit(Input):
    base: str | None = None
    base_version: str | None = None
    steps: list[EditStep] = Field(min_length=1, max_length=16)
    preview: bool = False


class ProjectArchive(Input):
    archived: bool


class Warmup(Input):
    task: Literal["audio", "text", "reward"]
    backend: Backend = "auto"


class Play(Input):
    session: str
    signal: str
    gain: float = Field(default=.2, ge=0, le=1)

class SignalHandle(Input):
    ref: Annotated[str, StringConstraints(min_length=1, max_length=240)]
    canonical_sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")] | None = None


class SignalHandoff(SignalHandle):
    select: bool = True


class DeviceRecipe(Input):
    mode: Literal["both", "left", "right", "left-to-right", "right-to-left", "alternating", "custom", "independent"] = "both"
    master_gain: float = Field(default=.2, ge=0, le=.5)
    left_gain: float = Field(default=.2, ge=0, le=1)
    right_gain: float = Field(default=.2, ge=0, le=1)
    pan: float = Field(default=0, ge=-1, le=1)
    transition_s: float = Field(default=3, ge=.01, le=10)
    interval_s: float = Field(default=.3, ge=.05, le=5)
    left_start_s: float = Field(default=0, ge=0, le=9.99)
    right_start_s: float = Field(default=0, ge=0, le=9.99)
    pan_curve: tuple[tuple[float, float], ...] = Field(default=(), max_length=32)
    remove_dc: bool = False
    sample_format: Literal["int16", "float32"] = "int16"


class DeviceRender(Input):
    source: SignalHandle
    right: SignalHandle | None = None
    recipe: DeviceRecipe = Field(default_factory=DeviceRecipe)


class DevicePlay(DeviceRender):
    second: SignalHandle | None = None
    gap: float = Field(default=.35, ge=0, le=3)
    loops: int = Field(default=1, ge=1, le=3, strict=True)


class DeviceConnect(Input):
    device_id: Short
    exclusive: bool = False
    sample_format: Literal["int16", "float32"] = "int16"


class DeviceGain(Input):
    gain: float = Field(ge=0, le=.5)


class DeviceSimulation(Input):
    event: Literal["disconnect", "failure", "timeout"]

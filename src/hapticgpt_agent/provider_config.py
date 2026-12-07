"""Project-local provider configuration, without mutating the process environment."""

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

DEFAULT_ENDPOINT = "https://api.openai.com/v1"
PROJECT_ENV = Path(__file__).resolve().parents[2] / ".env"
ENDPOINT_NAMES = ("HAPTICGPT_OPENAI_ENDPOINT", "OPENAI_BASE_URL")
MODEL_NAMES = ("HAPTICGPT_OPENAI_MODEL", "OPENAI_MODEL")
API_NAMES = ("HAPTICGPT_OPENAI_API",)
EFFORT_NAMES = ("HAPTICGPT_OPENAI_REASONING_EFFORT", "OPENAI_REASONING_EFFORT")
PROFILES = {
    "fast": ("gpt-6.2-sol", "low"),
    "balanced": ("gpt-6.2-sol", "medium"),
    "advanced": ("gpt-6.2-astra", "medium"),
    "deep": ("gpt-6.2-astra", "high"),
}
DEFAULT_PROFILE = "balanced"
EFFORTS = {"none", "low", "medium", "high"}


def validate_endpoint(endpoint):
    try:
        url = urlsplit(endpoint)
        port = url.port
    except ValueError:
        raise ValueError("Use an HTTPS API base URL without credentials.") from None
    if (url.scheme != "https" or not url.hostname or url.username is not None
            or url.password is not None or url.query or url.fragment or port == 0
            or any(ch.isspace() or ord(ch) < 32 for ch in endpoint)
            or "\\" in endpoint or url.path.rstrip("/").endswith(("/responses", "/chat/completions", "/models"))):
        raise ValueError("Use an HTTPS API base URL without credentials or an operation suffix.")
    return endpoint.rstrip("/")


def first(values, names):
    return next((value.strip() for name in names if (value := values.get(name)) and value.strip()), None)


@dataclass(frozen=True)
class ProviderConfig:
    model: str
    endpoint: str
    api: str
    key: str = field(repr=False)
    effort: str | None = None
    profile: str | None = None


def provider_config(*, model=None, endpoint=None, api=None, effort=None, profile=None,
                    env_file=PROJECT_ENV, environ=None):
    env = os.environ if environ is None else environ
    project = {}
    if env_file.is_file():
        try:
            from dotenv import dotenv_values
        except ImportError:
            raise RuntimeError("Install the agent-openai dependencies to read the project .env.") from None
        project = dotenv_values(env_file, encoding="utf-8-sig", interpolate=False)
    project_endpoint = first(project, ENDPOINT_NAMES)
    process_endpoint = first(env, ENDPOINT_NAMES) or DEFAULT_ENDPOINT
    base = validate_endpoint(endpoint or project_endpoint or process_endpoint)
    if "OPENAI_API_KEY" in project and base == validate_endpoint(project_endpoint or process_endpoint):
        key = (project["OPENAI_API_KEY"] or "").strip()
    elif base == process_endpoint.rstrip("/") and "OPENAI_API_KEY" not in project:
        key = env.get("OPENAI_API_KEY", "").strip()
    else:
        key = ""
    if profile and profile != "custom":
        if profile not in PROFILES:
            raise ValueError("Unknown OpenAI model profile.")
        chosen, reasoning = PROFILES[profile]
    else:
        configured_model = first(project, MODEL_NAMES) or first(env, MODEL_NAMES)
        chosen = model or configured_model
        reasoning = effort
        if reasoning is None and (model is None or model == configured_model):
            reasoning = first(project, EFFORT_NAMES) or first(env, EFFORT_NAMES)
        if not chosen:
            chosen, default_effort = PROFILES[DEFAULT_PROFILE]
            reasoning = reasoning or default_effort
        elif reasoning is None and chosen in {pair[0] for pair in PROFILES.values()}:
            reasoning = "medium"
    protocol = api or first(project, API_NAMES) or first(env, API_NAMES) or "responses"
    if protocol not in {"responses", "chat_completions"}:
        raise ValueError("Use responses or chat_completions for the OpenAI API mode.")
    if chosen and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./:-]{0,127}", chosen):
        raise ValueError("Invalid OpenAI model identifier.")
    if reasoning is not None and reasoning not in EFFORTS:
        raise ValueError("Choose the server default, low, medium or high reasoning effort.")
    if key and (key in base or key in chosen):
        raise ValueError("Keep the API key in its dedicated setting.")
    if key and any(not 33 <= ord(char) <= 126 for char in key):
        raise ValueError("Invalid character in the OpenAI API key.")
    return ProviderConfig(chosen, base, protocol, key, None if reasoning == "none" else reasoning, profile)

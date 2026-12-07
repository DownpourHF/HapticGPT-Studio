"""Typed inputs and outputs shared by the generation pipeline."""

import math
from dataclasses import dataclass
from typing import Literal, Protocol

from .signals import DecodedWave, Waveform

Task = Literal["audio", "text"]


@dataclass(frozen=True)
class Request:
    request_id: str
    task: Task
    seeds: tuple[int, ...]
    duration_s: float
    audio: DecodedWave | None = None
    text: str | None = None

    def __post_init__(self) -> None:
        if self.task == "audio":
            valid = self.audio is not None and self.text is None
        else:
            valid = self.task == "text" and self.audio is None and bool(
                self.text and self.text.strip()
            )
        if not valid or not self.request_id.strip():
            raise ValueError("request requires an ID and exactly one audio or nonblank text input")
        if not math.isfinite(self.duration_s) or not 0 < self.duration_s <= 30:
            raise ValueError("duration must be finite and between 0 (exclusive) and 30 seconds")
        if not 1 <= len(self.seeds) <= 16 or any(not 0 <= seed < 2**32 for seed in self.seeds):
            raise ValueError("provide 1–16 seeds in [0, 4294967295]")

    @property
    def candidate_count(self) -> int:
        return len(self.seeds)


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    seed: int
    ordinal: int
    waveform: Waveform


@dataclass(frozen=True)
class ScoredCandidate:
    candidate: Candidate
    score: float


class Generator(Protocol):
    name: str
    revision: str

    def generate(self, request: Request) -> tuple[Candidate, ...]: ...


class Evaluator(Protocol):
    name: str
    revision: str
    score_type: str

    def score(self, request: Request, candidates: tuple[Candidate, ...]) -> tuple[ScoredCandidate, ...]: ...

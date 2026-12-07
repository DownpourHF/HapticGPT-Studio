import math

from .contracts import ScoredCandidate


def rank(scored: tuple[ScoredCandidate, ...]) -> tuple[ScoredCandidate, ...]:
    if not scored or any(not math.isfinite(entry.score) for entry in scored):
        raise ValueError("ranking requires a nonempty set of finite scores")
    return tuple(sorted(scored, key=lambda entry: (-entry.score, entry.candidate.ordinal)))

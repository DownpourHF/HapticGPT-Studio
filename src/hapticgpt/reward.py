import math

from .contracts import Candidate, Request, ScoredCandidate


class MockEvaluator:
    name = "mock_evaluator"
    revision = "1"
    score_type = "mock_rms"

    def score(self, request: Request, candidates: tuple[Candidate, ...]) -> tuple[ScoredCandidate, ...]:
        return tuple(
            ScoredCandidate(
                candidate,
                math.sqrt(
                    math.fsum(x * x for x in candidate.waveform.samples)
                    / candidate.waveform.n_samples
                ),
            )
            for candidate in candidates
        )

import math
import random

from .contracts import Candidate, Request
from .signals import CANONICAL_RATE, Waveform


class MockGenerator:
    name = "mock_generator"
    revision = "1"

    def generate(self, request: Request) -> tuple[Candidate, ...]:
        frames = round(request.duration_s * CANONICAL_RATE)
        if frames < 2:
            raise ValueError("duration must produce at least two vibration frames")
        candidates = []
        for ordinal, seed in enumerate(request.seeds):
            rng = random.Random(seed)
            frequency = rng.uniform(80, 240)
            amplitude = rng.uniform(0.2, 0.8)
            waveform = Waveform.from_samples(
                amplitude * math.sin(math.tau * frequency * frame / CANONICAL_RATE)
                for frame in range(frames)
            )
            candidates.append(
                Candidate(f"{request.request_id}:{ordinal}:{seed}", seed, ordinal, waveform)
            )
        return tuple(candidates)

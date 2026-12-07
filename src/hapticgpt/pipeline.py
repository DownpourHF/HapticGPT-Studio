"""Run one request and write its audit trail and vibration files."""

import json
import platform
import subprocess
import time
from pathlib import Path

from .contracts import Evaluator, Generator, Request
from .ranking import rank
from .signals import CANONICAL_RATE, decode, write_float_wav


class StageError(ValueError):
    pass


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _source_commit() -> str | None:
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=False, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def generate_run(
    request: Request, generator: Generator, evaluator: Evaluator, output: Path, top_k: int,
) -> None:
    start = time.perf_counter()
    stage = "generate"
    try:
        candidates = generator.generate(request)
        if tuple((item.ordinal, item.seed) for item in candidates) != tuple(enumerate(request.seeds)):
            raise ValueError("generator output must retain every seed in ordinal order")
        if len({item.candidate_id for item in candidates}) != len(candidates):
            raise ValueError("generator returned duplicate candidate IDs")
        seen = set()
        for item in candidates:
            fingerprint = item.waveform.canonical_sha256
            if not any(item.waveform.samples):
                raise ValueError(f"silent candidate {item.candidate_id}")
            if fingerprint in seen:
                raise ValueError(f"duplicate waveform for {item.candidate_id}")
            seen.add(fingerprint)
        generated = time.perf_counter()

        stage = "score"
        scored = evaluator.score(request, candidates)
        if tuple(entry.candidate for entry in scored) != candidates:
            raise ValueError("evaluator must return a score for every candidate in input order")

        stage = "rank"
        if not 1 <= top_k <= len(candidates):
            raise ValueError("top-k must be between 1 and the candidate count")
        ranked = rank(scored)
        predictions = [
            {
                "candidate_id": entry.candidate.candidate_id, "task": request.task,
                "score_type": evaluator.score_type, "score": entry.score, "rank": index,
                "reward_checkpoint_sha256": None, "status": "ok",
            }
            for index, entry in enumerate(ranked, start=1)
        ]
        selected = [row["candidate_id"] for row in predictions[:top_k]]
        ranked_at = time.perf_counter()

        stage = "export"
        output.mkdir(parents=True, exist_ok=False)
        (output / "wav").mkdir()
        rows = []
        for item in candidates:
            relative = f"wav/candidate-{item.ordinal:03d}.wav"
            wave = item.waveform
            raw_hash = write_float_wav(output / relative, wave)
            check = decode(output / relative)
            if (
                check.sample_rate_hz != CANONICAL_RATE or check.channels != 1
                or check.samples != wave.samples or check.raw_sha256 != raw_hash
            ):
                raise ValueError(f"WAV readback mismatch for {relative}")
            rows.append({
                "schema_version": 1, "candidate_id": item.candidate_id,
                "request_id": request.request_id, "task": request.task,
                "source_revision": generator.revision, "origin": "generated_unrated",
                "generator_id": generator.name, "generator_revision": generator.revision,
                "weight_sha256": None, "seed": item.seed, "ordinal": item.ordinal,
                "relative_wav_path": relative, "raw_sha256": raw_hash,
                "canonical_sha256": wave.canonical_sha256, "original_sr_hz": CANONICAL_RATE,
                "original_channels": 1, "sample_rate_hz": CANONICAL_RATE,
                "n_samples": wave.n_samples, "processing_profile": "mock_sine_v1",
            })
        condition = {"request_id": request.request_id, "task": request.task}
        if request.audio is not None:
            condition.update(
                audio_sha256=request.audio.raw_sha256, audio_sample_rate_hz=request.audio.sample_rate_hz,
                audio_channels=request.audio.channels, audio_n_frames=request.audio.n_frames,
            )
        else:
            condition["text"] = request.text
        _write_jsonl(output / "conditions.jsonl", [condition])
        _write_jsonl(output / "candidates.jsonl", rows)
        _write_jsonl(output / "predictions.jsonl", predictions)
        _write_json(output / "selection.json", {
            "schema_version": 1, "selected_candidate_ids": selected,
            "predictions": "predictions.jsonl", "invalid_count": 0, "duplicate_count": 0,
        })
        exported = time.perf_counter()
        _write_json(output / ".run.json.tmp", {
            "schema_version": 1, "phase": 0, "mode": "mock", "status": "complete",
            "request_id": request.request_id, "task": request.task, "seeds": request.seeds,
            "candidate_count": request.candidate_count, "top_k": top_k,
            "duration_s": request.duration_s, "device": "cpu", "python": platform.python_version(),
            "generator": generator.name, "generator_revision": generator.revision,
            "evaluator": evaluator.name, "evaluator_revision": evaluator.revision,
            "git_commit": _source_commit(), "split_id": None, "split_sha256": None,
            "timing_s": {
                "generate_validate": generated - start, "score_rank": ranked_at - generated,
                "export_readback": exported - ranked_at,
            },
        })
        (output / ".run.json.tmp").replace(output / "run.json")
    except (OSError, ValueError) as error:
        raise StageError(f"{stage} [{request.request_id}, {output}]: {error}") from error

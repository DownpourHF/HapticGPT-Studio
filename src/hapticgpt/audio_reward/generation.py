"""Run the isolated audio generator, then score and export its best unique WAV."""

import json
from shutil import copyfile
from time import perf_counter

import torch

from ..audio_generation import GENERATORS, generate_audio_batch
from ..datasets import read_rows, sha_file, write_json
from ..pipeline import StageError
from .evaluation import load_freeze, load_scorer


def run(args):
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    worker = args.output / "generation"
    report = {"status": "started", "origin": "generated_unrated", "timing_s": {},
              "input": args.audio.name, "reward_device": args.device}
    stage = "generate"
    try:
        generate_audio_batch([args.audio], args.seed or [11], list(GENERATORS), args.config, worker)
        generated = perf_counter()
        report["timing_s"]["generation_wall"] = generated - started
        worker_report = json.loads((worker / "run.json").read_bytes())
        report.update(input_sha256=worker_report["requests"][0]["input_sha256"], generation="generation/run.json")
        stage = "score"
        torch.set_num_threads(4)
        config = load_freeze(args.freeze)
        report["freeze_sha256"] = sha_file(args.freeze)
        choice = config["primary_model"]
        report["reward_method"] = choice
        scorer = load_scorer(config, choice, args.checkpoint_root, args.device)
        loaded = perf_counter()
        report["timing_s"]["reward_loading_and_checks"] = loaded - generated
        directory = worker / worker_report["requests"][0]["relative_directory"]
        candidates = list(read_rows(directory / "candidates.jsonl"))
        result = scorer.score_wavs(args.audio, [directory / row["relative_wav_path"] for row in candidates])
        report["timing_s"].update(result["timing_s"])
        for index, (candidate, scores) in enumerate(zip(candidates, result["predictions"], strict=True)):
            if scores["canonical_sha256"] != candidate["canonical_sha256"] or scores["ordinal"] != candidate["ordinal"]:
                raise ValueError(f"worker/scorer waveform or ordinal mismatch at candidate {index}")
            scores.update(candidate_id=candidate["candidate_id"], generator_id=candidate["generator_id"],
                          generator_revision=candidate["generator_revision"], weight_sha256=candidate["weight_sha256"],
                          seed=candidate["seed"], raw_sha256=candidate["raw_sha256"])
        write_json(args.output / "predictions.json", result)
        stage = "export"
        export_started = perf_counter()
        best = next(row for row in result["predictions"] if row["selected"])
        source = directory / candidates[best["ordinal"]]["relative_wav_path"]
        temporary = args.output / ".best.wav.tmp"
        copyfile(source, temporary)
        digest = sha_file(temporary)
        if digest != candidates[best["ordinal"]]["canonical_wav_sha256"]:
            raise ValueError("best WAV export checksum mismatch")
        temporary.replace(args.output / "best.wav")
        write_json(args.output / "selection.json", dict(best, path="best.wav", wav_sha256=digest))
        report.update(status="complete", predictions="predictions.json", selection="selection.json")
        report["timing_s"]["export"] = perf_counter() - export_started
    except (StageError, ImportError, OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        report.update(status="failed", failure_stage=stage, error=str(error))
        raise StageError(f"{stage} [{args.audio}; output={args.output}]: {error}") from error
    finally:
        report["timing_s"]["end_to_end"] = perf_counter() - started
        write_json(args.output / "run.json", report)

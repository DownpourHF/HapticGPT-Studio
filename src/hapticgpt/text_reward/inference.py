"""Verified single or ensemble text scoring, generation, and best WAV export."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import psutil
import torch

from ..audio_reward.model import tensor_inputs
from ..datasets import json_bytes, sha_file, write_json
from ..pipeline import StageError
from ..signals import decode, to_canonical, write_float_wav
from ..text_cli import generate
from .data import encode, signal_features
from .train import load_checkpoint


def read(path):
    return json.loads(path.read_bytes())


def open_models(path, device):
    manifest = read(path) if isinstance(path, Path) else path
    specs = manifest["members"]
    if not specs or len({item["seed"] for item in specs}) != len(specs):
        raise ValueError("model manifest must contain unique checkpoint seeds")
    models = [load_checkpoint(Path(item["path"]), item["sha256"], device) for item in specs]
    actual = [saved for _, saved in models]
    if [item["seed"] for item in specs] != [item["seed"] for item in actual]:
        raise ValueError("manifest checkpoint seed differs")
    for item, saved in zip(specs, actual, strict=True):
        for field, key in (("tfidf_sha256", "tfidf"), ("scaler_sha256", "text_scaler")):
            if item[field] != sha256(json_bytes(saved[key])).hexdigest():
                raise ValueError(f"manifest {key} fingerprint differs")
    if not all(model.text is not None for model, _ in models):
        raise ValueError("checkpoint lacks a text reward head")
    for key in ("spec", "text_shapes", "features", "tfidf_options", "tfidf", "text_scaler"):
        if any(saved[key] != actual[0][key] for saved in actual[1:]):
            raise ValueError(f"ensemble checkpoint identity differs for {key}")
    return models, manifest


def score_waveforms(text, waves, models, device):
    saved = models[0][1]
    spec = saved["spec"]
    features = [signal_features(wave, saved["features"], spec.get("profile", "original")) for wave in waves]
    spectrum, stats = zip(*features)
    x = tensor_inputs({"haptic_spectrum": np.asarray(spectrum, dtype=np.float32)[None],
                       "haptic_stats": np.asarray(stats, dtype=np.float32)[None]}, saved["text_scaler"], device)
    x["text"] = torch.as_tensor(encode([text], saved["tfidf_options"], saved["tfidf"]), device=device)
    scores = []
    with torch.inference_mode():
        for model, _ in models:
            logits = model.text(x, len(waves))[0]
            output = logits if spec["loss"] == "rank" else logits.sigmoid()
            if not torch.isfinite(output).all():
                raise ValueError("reward scores contain a non-finite value")
            scores.append(output.cpu().numpy().astype(np.float64))
    return np.asarray(scores), "ordering" if spec["loss"] == "rank" else "probability"


def score_generation(source, output, models, manifest, device):
    generation = read(source / "run.json")
    if not generation["requests"]:
        raise ValueError("generation record has no requests")
    results = []
    for request in generation["requests"]:
        started = perf_counter()
        considered = set()
        chosen, waves = [], []
        entry = {"id": request["id"], "text": request["text"], "origin": "generated_unrated",
                 "attempts": len(request["candidates"]), "unique_target": request.get("target_unique", 1),
                 "failed_generation": sum(row["status"] != "valid" for row in request["candidates"])}
        results.append(entry)
        try:
            for candidate in request["candidates"]:
                if candidate["status"] != "valid":
                    continue
                target = source / candidate["canonical"]
                if not target.resolve().is_relative_to(source.resolve()):
                    raise ValueError("generated canonical path escaped its run directory")
                raw = decode(target)
                wave, _ = to_canonical(raw)
                if (raw.raw_sha256 != candidate["canonical_wav_sha256"]
                        or wave.canonical_sha256 != candidate["canonical_sha256"]):
                    raise ValueError(f"generated waveform fingerprint mismatch: {candidate['id']}")
                if wave.canonical_sha256 in considered:
                    continue
                considered.add(wave.canonical_sha256)
                waves.append(wave)
                chosen.append(candidate)
            entry["unique_candidates"] = len(waves)
            entry["duplicate_candidates"] = entry["attempts"] - entry["failed_generation"] - len(waves)
            if not waves:
                entry["status"] = "no_valid_candidate"
                continue
            matrix, kind = score_waveforms(request["text"], waves, models, device)
            mean = matrix.mean(axis=0)
            order = sorted(range(len(mean)), key=lambda i: (-mean[i], chosen[i]["ordinal"]))
            winner = order[0]
            export = output / f"request-{request['index']:03}-best.wav"
            wav_hash = write_float_wav(export, waves[winner])
            reread = decode(export)
            if reread.raw_sha256 != wav_hash or reread.samples != waves[winner].samples:
                raise ValueError("best waveform readback mismatch")
            entry.update(status="complete" if len(waves) >= entry["unique_target"] else "partial",
                         score_type=kind, export=export.name, export_sha256=wav_hash,
                         ranking=[{**chosen[i], "score": float(mean[i]), "rank": rank,
                                   "member_scores": [{"seed": row["seed"], "score": float(score)}
                                                     for row, score in zip(manifest["members"], matrix[:, i], strict=True)]}
                                  for rank, i in enumerate(order, 1)])
        except (OSError, ValueError, RuntimeError) as error:
            entry.update(status="scoring_failed", error=str(error))
        finally:
            entry["scoring_seconds"] = perf_counter() - started
    return results


def run(args):
    start = perf_counter()
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    stage = "model_load"
    try:
        models, manifest = open_models(args.model, args.device)
        model_load = perf_counter() - start
        stage = "generate"
        error = None
        if args.command == "generate":
            generation = args.output / "generation"
            policy = manifest["generation"]
            try:
                generate([{"text": args.text, "duration_s": args.duration, "seeds": policy["seeds"]}],
                         args.config, args.lock, generation, target_unique=policy["target"])
            except StageError as failure:
                if not (generation / "run.json").is_file():
                    raise
                error = str(failure)
        else:
            generation = args.generation
        stage = "scoring"
        entries = score_generation(generation, args.output, models, manifest, args.device)
        complete = all(row["status"] == "complete" for row in entries)
        write_json(args.output / "run.json", {"status": "complete" if complete else "partial",
                "generation": generation.as_posix(), "generation_sha256": sha_file(generation / "run.json"),
                "generation_worker_warning": error, "model_manifest_sha256": sha_file(args.model),
                "model": manifest, "origin": "generated_unrated", "device": args.device,
                "requests": entries, "model_load_seconds": model_load, "wall_seconds": perf_counter() - start,
                "rss_bytes": psutil.Process().memory_info().rss})
        return 0 if complete else 1
    except (OSError, ValueError, RuntimeError, StageError) as error:
        write_json(args.output / "failure.json", {"stage": stage, "error": str(error)})
        print(f"{stage}: {error}", file=sys.stderr)
        return 1

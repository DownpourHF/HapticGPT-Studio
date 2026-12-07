"""Config-driven Audio Reward Model training and validation evidence."""

import csv
from dataclasses import dataclass
from importlib import metadata
import json
import os
import platform
import statistics
import subprocess
import sys
from time import perf_counter

import numpy as np
import psutil

from ..datasets import sha_file, write_json
from .baselines import baselines
from .data import load_replay, pair_preferences
from .features import CACHE_VERSION, PREPROCESS
from .metrics import evaluate, paired_bootstrap, rater_agreement


MODEL_VERSION = "audio-reward-v1"


def hashes(replay):
    return np.array([[row["canonical_sha256"] for row in pool] for pool in replay.pools])


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@dataclass(frozen=True)
class Validation:
    replay: object
    wave_hashes: np.ndarray
    settings: dict
    fixed: np.ndarray

    def measure(self, scores, **options):
        return evaluate(self.replay.ratings, scores, self.wave_hashes, self.settings["pair_gaps"], **options)

    def publish(self, directory, scores, result, details):
        records, selections = [], []
        for i, (condition, pool) in enumerate(zip(self.replay.conditions, self.replay.pools)):
            key = {"request_id": condition["request_id"], "src_file": condition["src_file"],
                   "category": condition["category"]}
            choice = None if details["choice"] is None else int(details["choice"][i])
            order = (np.argsort(-scores[i], kind="stable") if scores is not None else
                     np.argsort(-self.replay.ratings[i], kind="stable")
                     if directory.name == "oracle" else None)
            ranks = {int(candidate): position + 1 for position, candidate in enumerate(order)} if order is not None else {}
            for j, row in enumerate(pool):
                records.append(dict(key, candidate_id=row["candidate_id"], ordinal=row["ordinal"],
                                    generator_id=row["generator_id"], canonical_sha256=row["canonical_sha256"],
                                    prediction=None if scores is None else float(scores[i, j]),
                                    human_rating=float(self.replay.ratings[i, j]),
                                    initial_a=float(self.replay.initial[i, j, 0]),
                                    initial_b=float(self.replay.initial[i, j, 1]),
                                    rank=ranks.get(j), selected=None if choice is None else j == choice,
                                    selection_probability=(0.25 if choice is None else float(j == choice))))
            selections.append(dict(key, selected_candidate_id=None if choice is None else pool[choice]["candidate_id"],
                                   selected_human_rating=float(details["selected_rating"][i]),
                                   regret=float(details["regret"][i]), top1=float(details["top1"][i])))
        result["regret_minus_best_fixed"] = paired_bootstrap(
            details["regret"] - self.fixed, [row["src_file"] for row in self.replay.conditions],
            self.settings["bootstrap_draws"], self.settings["bootstrap_seed"])
        write_csv(directory / "predictions.csv", records)
        write_csv(directory / "selections.csv", selections)
        write_json(directory / "metrics.json", result)


def fingerprint():
    def git(*args):
        return subprocess.check_output(["git", *args], encoding="utf-8").strip()

    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain"))}


def environment(device):
    import torch

    driver = None
    if device == "cuda":
        try:
            driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                             text=True).strip().splitlines()
        except (OSError, subprocess.CalledProcessError):
            pass
    return {"device": device, "driver": driver, "platform": platform.platform(),
            "python": platform.python_version(), "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if device == "cuda" else None,
            "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
            "compute_capability": torch.cuda.get_device_capability() if device == "cuda" else None,
            "packages": {name: metadata.version(name) for name in ("numpy", "scipy", "psutil")}}


def train_model(train, validation, spec, config, directory, seed, device):
    import torch

    from .model import AudioReward, fit_scaler, model_inputs, objective, prediction_scores, tensor_inputs

    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    x = model_inputs(train.features, spec)
    params = fit_scaler(x)
    x = tensor_inputs(x, params, device)
    v = tensor_inputs(model_inputs(validation.replay.features, spec), params, device)
    labels = torch.as_tensor(train.ratings, dtype=torch.float32, device=device)
    preferences = torch.as_tensor(pair_preferences(train.ratings, hashes(train), config["pair_gap"]), device=device)
    val_labels = torch.as_tensor(validation.replay.ratings, dtype=torch.float32, device=device)
    val_preferences = torch.as_tensor(pair_preferences(validation.replay.ratings, validation.wave_hashes,
                                                       config["pair_gap"]), device=device)
    shapes = {key: list(value.shape[1:]) for key, value in x.items()}
    model = AudioReward(shapes, spec).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    checkpoint = directory / "best.pt"
    process = psutil.Process()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    best_key, best_epoch, best_scores = None, 0, None
    calibrated = spec["loss"] != "ranking"
    trace = directory / "epochs.jsonl"
    for epoch in range(1, config["epochs"] + 1):
        epoch_start = perf_counter()
        model.train()
        losses = []
        for batch in torch.randperm(len(labels), generator=shuffle).split(config["batch_requests"]):
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model({key: value[batch] for key, value in x.items()}, labels.shape[1])
            loss, reg, rank = objective(logits, labels[batch], preferences[batch], spec, config["huber_delta"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append((torch.stack((loss, reg, rank)).detach().cpu().numpy(), len(batch),
                           int((preferences[batch] != 0).any(dim=1).sum())))
        scores = prediction_scores(model, v, labels.shape[1], spec)
        with torch.inference_mode():
            val_losses = objective(model(v, labels.shape[1]), val_labels, val_preferences,
                                   spec, config["huber_delta"])
        result, _ = validation.measure(scores, calibrated=calibrated)
        key = (result["regret"], result["mae"] if calibrated else float("inf"))
        best = best_key is None or key < best_key
        if best:
            best_key, best_epoch, best_scores = key, epoch, scores
            torch.save({"model_version": MODEL_VERSION, "spec": spec, "feature_config": config["features"],
                        "feature_cache_version": CACHE_VERSION, "shapes": shapes, "scaler": params,
                        "weights": model.state_dict(), "epoch": epoch, "seed": seed}, checkpoint)
        averages = [float(np.average([row[0][i] for row in losses],
                                     weights=[row[2 if i == 2 else 1] for row in losses])) for i in range(3)]
        record = {"epoch": epoch, "train_objective": averages[0], "train_huber": averages[1],
                  "train_pairwise_logistic": averages[2], "validation": result,
                  "validation_objective": float(val_losses[0]), "validation_huber": float(val_losses[1]),
                  "validation_pairwise_logistic": float(val_losses[2]),
                  "best": best, "lr": optimizer.param_groups[0]["lr"], "seconds": perf_counter() - epoch_start,
                  "rss_bytes": process.memory_info().rss,
                  "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
                  "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved() if device == "cuda" else None}
        with trace.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        print(f"{directory.name} epoch={epoch} loss={averages[0]:.5f} val_regret={result['regret']:.4f}"
              f" val_mae={result['mae']} best={best}", flush=True)
        if epoch >= config["min_epochs"] and epoch - best_epoch >= config["patience"]:
            break
    checksum = sha_file(checkpoint)
    restored, _ = load_checkpoint(checkpoint, checksum, device)
    restored_scores = prediction_scores(restored, v, labels.shape[1], spec)
    if not np.array_equal(best_scores, restored_scores):
        raise RuntimeError(f"checkpoint reload changed scores: {checkpoint}")
    count = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    write_json(directory / "model.json", {"architecture": str(model), "inputs_per_request": shapes,
               "output_shape": ["requests", 4], "parameters": count, "trainable_parameters": trainable,
               "seed": seed, "best_epoch": best_epoch, "epochs_run": epoch, "checkpoint": checkpoint.name,
               "checkpoint_sha256": checksum, "reload_exact": True, "elapsed_seconds": perf_counter() - start,
               "scaler": params, "spec": spec, "model_version": MODEL_VERSION, "device": device,
               "predictions": "predictions.csv", "training_log": "epochs.jsonl"})
    return restored_scores, calibrated, count


def load_checkpoint(path, expected_sha256, device):
    import torch

    from .model import AudioReward

    if sha_file(path) != expected_sha256.lower():
        raise ValueError(f"reward checkpoint SHA-256 mismatch: {path}")
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved["model_version"] != MODEL_VERSION or saved["feature_cache_version"] != CACHE_VERSION:
        raise ValueError("reward checkpoint model or feature code version mismatch")
    model = AudioReward(saved["shapes"], saved["spec"]).to(device)
    model.load_state_dict(saved["weights"], strict=True)
    return model.eval(), saved


def run(args):
    import torch

    started = perf_counter()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable, rerun with explicit --device cpu for CPU fallback")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    settings = dict(config["training"], features=config["features"])
    experiments = config["experiments"]
    plan = config["suites"][args.suite] if args.suite else {
        args.experiment: [] if experiments[args.experiment].get("kind") == "baselines"
        else args.seed or settings["seeds"]}
    if (args.seed and (args.suite or args.experiment == "baselines")
            or any(not name.replace("_", "").isalnum() for name in plan)
            or any(seed not in settings["seeds"] for seeds in plan.values() for seed in seeds)
            or any(len(seeds) != len(set(seeds)) for seeds in plan.values())):
        raise ValueError("use distinct configured seeds with --experiment")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_bytes(config_bytes)
    run_info = {"run_id": output.name, **fingerprint(), "environment": environment(args.device),
                "config_sha256": sha_file(args.config), "cache_version": CACHE_VERSION, "preprocess": PREPROCESS,
                "model_version": MODEL_VERSION, "plan": plan, "command": [os.path.basename(sys.executable), "-m",
                "hapticgpt", *sys.argv[1:]], "status": "started"}
    write_json(output / "run.json", run_info)
    train, report = load_replay(args.frozen, args.raw_root, args.lock, "train", config["features"], args.cache)
    val, _ = load_replay(args.frozen, args.raw_root, args.lock, "validation", config["features"], args.cache)
    train_src, val_src = ({row["src_file"] for row in data.conditions} for data in (train, val))
    train_hashes, val_hashes = hashes(train), hashes(val)
    train_audio, val_audio = ({row["audio_pcm_sha256"] for row in data.conditions} for data in (train, val))
    if train_src & val_src or train_audio & val_audio or set(train_hashes.ravel()) & set(val_hashes.ravel()):
        raise ValueError("train/validation source or waveform leakage")
    pair_counts = {key: int(np.count_nonzero(pair_preferences(data.ratings, data_hashes, settings["pair_gap"])))
                   for key, data, data_hashes in (("train", train, train_hashes), ("validation", val, val_hashes))}
    run_info.update(split_id=report["split_id"], split_sha256=report["split_sha256"],
                    split_report_sha256=sha_file(args.frozen / "split_report.json"),
                    data_snapshot=report["identity"]["config"],
                    files_sha256={key: value for key, value in report["identity"]["files"].items()
                                  if key.startswith(("train/", "validation/"))},
                    data_counts={"train": list(train.ratings.shape), "validation": list(val.ratings.shape)},
                    pair_counts=pair_counts, source_groups={"train": len(train_src), "validation": len(val_src)},
                    cross_split_intersections=0, partitions_read=["train", "validation"])
    write_json(output / "run.json", run_info)
    fixed = val.ratings.max(axis=1) - val.ratings[:, train.ratings.mean(axis=0).argmax()]
    validation = Validation(val, val_hashes, config["statistics"], fixed)
    write_json(output / "initial_agreement.json", {
        key: rater_agreement(data.initial, data_hashes, settings["pair_gap"]) for key, data, data_hashes in
        (("train", train, train_hashes), ("validation", val, val_hashes))})
    summary = {}

    def publish(name, scores, **options):
        result, details = validation.measure(scores, **options)
        validation.publish(output / name, scores, result, details)
        summary[name] = result
        return result, details

    if "baselines" in plan:
        baseline_fit = {}
        for name, scores, options, fit in baselines(train, val, config["ridge_alpha"]):
            (output / name).mkdir()
            publish(name, scores, **options)
            baseline_fit[name] = fit
        write_json(output / "baseline_fit.json", baseline_fit)

    ensembles = []
    for name, seeds in plan.items():
        if not seeds:
            continue
        all_scores, all_results = [], []
        for seed in seeds:
            run_name = f"{name}-{seed}"
            directory = output / run_name
            directory.mkdir()
            scores, calibrated, count = train_model(train, validation, experiments[name], settings, directory,
                                                    seed, args.device)
            result, _ = publish(run_name, scores, calibrated=calibrated)
            all_scores.append(scores)
            all_results.append(result)
        if len(seeds) > 1:
            ensemble = f"{name}-ensemble"
            directory = output / ensemble
            directory.mkdir()
            result, _ = publish(ensemble, np.mean(all_scores, axis=0), calibrated=calibrated)
            dispersion = {}
            for metric in ("regret", "selected_rating", "top1", "mae", "rmse", "spearman_global"):
                values = [row[metric] for row in all_results if row[metric] is not None]
                if values:
                    dispersion[metric] = {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values),
                                          "per_seed": dict(zip(seeds, values))}
            write_json(directory / "seeds.json", {"seeds": seeds, "statistics": dispersion,
                                                   "members": [f"{name}-{seed}" for seed in seeds]})
            if set(seeds) == set(settings["seeds"]):
                ensembles.append((result["regret"], result["mae"] if calibrated else float("inf"), count, ensemble))

    if ensembles:
        run_info["selected_validation_ensemble"] = min(ensembles)[-1]
    write_json(output / "summary.json", summary)
    run_info.update(status="complete", elapsed_seconds=perf_counter() - started)
    write_json(output / "run.json", run_info)

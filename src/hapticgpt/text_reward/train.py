"""Train and compare all Phase 6 development runs with one entry point."""
from hashlib import sha256
from itertools import zip_longest
import importlib.metadata
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter

import numpy as np
import psutil
import torch
from torch.nn import functional as F

from ..audio_reward.data import load_replay as load_audio
from ..audio_reward.features import CACHE_VERSION
from ..audio_reward.metrics import evaluate as evaluate_audio
from ..audio_reward.model import fit_scaler, tensor_inputs
from ..audio_reward.train import environment, fingerprint, hashes, load_checkpoint as load_audio_checkpoint
from ..datasets import sha_file, write_json, write_rows
from ..text_replay import DEVELOPMENT, load_replay, verify_disjoint
from .data import VERSION as DATA_VERSION, encode, fit_text, pack, score_map, text_data, text_diagnostics
from .evaluation import evaluate, text_key
from .model import Reward, objective

MODEL_VERSION = sha_file(Path(__file__).with_name("model.py"))
PROTOCOL = Path("TEXT_REWARD_EXPERIMENTS.md")


def code_identity():
    return {"model": MODEL_VERSION, "data": DATA_VERSION, "wave": CACHE_VERSION}


def settings(device):
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def load_checkpoint(path, digest, device):
    if sha_file(path) != digest:
        raise ValueError(f"Phase 6 checkpoint SHA-256 mismatch: {path}")
    saved = torch.load(path, weights_only=True, map_location=device)
    if saved["code"] != code_identity() or saved["version"] != "text-reward-v2":
        raise ValueError(f"Phase 6 checkpoint ABI mismatch: {path}")
    model = Reward(saved["spec"], saved["text_shapes"], saved["audio_shapes"]).to(device)
    model.load_state_dict(saved["weights"], strict=True)
    return model.eval(), saved


def prepare_text(train, val, config, cache, device):
    text_fit = fit_text(train, config["tfidf"])
    options = config["training"]
    train_x, y, pairs = pack(train, options["pair_limit"], options["pair_seed"])
    val_x, val_y, val_pairs = pack(val)
    # Padding is excluded by concatenating only true candidate slots.
    packed = {name: np.concatenate([value[i, :len(pool)] for i, pool in enumerate(train.pools.values())])
              for name, value in train_x.items()}
    scaler = fit_scaler({"haptic_spectrum": packed["haptic_spectrum"][:, None],
                         "haptic_stats": packed["haptic_stats"]})
    train_x = tensor_inputs(train_x, scaler, device)
    val_x = tensor_inputs(val_x, scaler, device)
    diagnostics = {}
    for name, data, inputs in (("train", train, train_x), ("validation", val, val_x)):
        prompts = [row["text"] for row in data.conditions.values()]
        values = encode(prompts, config["tfidf"], text_fit, cache)
        inputs["text"] = torch.as_tensor(values, device=device)
        diagnostics[name] = text_diagnostics(data, text_fit, config["tfidf"], values)
    tensors = [(x, torch.as_tensor(a, device=device), torch.as_tensor(b, device=device))
               for x, a, b in ((train_x, y, pairs), (val_x, val_y, val_pairs))]
    return tensors, scaler, text_fit, diagnostics


def prepare_audio(train, val, device):
    source = [{key: value for key, value in data.features.items() if key != "match"} for data in (train, val)]
    scaler = fit_scaler(source[0])
    tensors = [(tensor_inputs(block, scaler, device), torch.as_tensor(data.ratings, device=device,
                dtype=torch.float32), None) for block, data in zip(source, (train, val), strict=True)]
    return tensors, scaler


def predict(model, tensor, task, spec):
    with torch.inference_mode():
        logits = getattr(model, task)(tensor[0], tensor[1].shape[1])
        scores = logits if spec.get("loss") == "rank" and task == "text" else logits.sigmoid()
        return scores.cpu().numpy() * (100 if task == "audio" else 1)


def measure(task, data, scores, spec):
    if task == "text":
        return evaluate(data, score_map(data, scores), "ordering" if spec["loss"] == "rank" else "probability")
    return evaluate_audio(data.ratings, scores, hashes(data), [0, 5, 10], calibrated=True)


def validation_key(metrics):
    if "audio" not in metrics:
        return text_key(metrics["text"])
    audio = metrics["audio"]
    if "text" not in metrics:
        return audio["regret"], audio["mae"]
    text = metrics["text"]
    return (0.5 * (audio["regret"] / 100 + 1 - text["top1"]), *text_key(text)[1:], audio["mae"])


def train_member(name, spec, seed, sets, validated, artifacts, config, directory, device, transfer):
    torch.manual_seed(seed)
    random = {task: torch.Generator().manual_seed(seed) for task in sets}
    training = config["training"]
    text_shapes = ([sets["text"][0][0]["text"].shape[-1], sets["text"][0][0]["haptic_stats"].shape[-1]]
                   if "text" in sets else None)
    audio_shapes = ({key: list(value.shape[1:]) for key, value in sets["audio"][0][0].items()}
                    if "audio" in sets else None)
    model = Reward(spec, text_shapes, audio_shapes).to(device)
    if transfer:
        source, saved = load_audio_checkpoint(Path(transfer["path"]), transfer["sha256"], device)
        if saved["seed"] != seed or saved["feature_config"] != config["features"]:
            raise ValueError("audio transfer source seed or features differ")
        model.text.haptic.load_state_dict(source.haptic.state_dict(), strict=True)
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=training["lr"], weight_decay=training["weight_decay"])
    shared = list(model.audio.haptic.parameters()) if spec.get("shared") else []
    if shared and (model.audio.haptic is not model.text.haptic
                   or any(sum(other is p for other in params) != 1 for p in shared)):
        raise RuntimeError("shared model does not use one optimizer copy")
    path = directory / "best.pt"
    directory.mkdir(parents=True)
    initial = {key: {name: 0 for name in ("steps", "requests", "candidates")} for key in sets}
    best_key, trace, best_scores, best_exposure = None, [], None, None
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for epoch in range(1, training["epochs"] + 1):
        epoch_start = perf_counter()
        model.train()
        tasks = list(sets)
        orders = [torch.randperm(len(sets[task][0][1]), generator=random[task]).split(training[f"{task}_batch"])
                  for task in tasks]
        step_stats = {task: [] for task in tasks}
        for batches in zip_longest(*orders):
            for task, batch in zip(tasks, batches, strict=True):
                if batch is None:
                    continue
                x, target, pairs = sets[task][0]
                batch = batch.to(device)
                y = target[batch]
                optimizer.zero_grad(set_to_none=True)
                logits = getattr(model, task)({key: value[batch] for key, value in x.items()}, y.shape[1])
                if task == "audio":
                    raw = F.huber_loss(logits.sigmoid(), y / 100, delta=training["huber_delta"],
                                       reduction="none").mean(dim=1).mean()
                    point, rank = raw.detach(), raw.detach() * 0
                else:
                    raw, point, rank = objective(logits, y, pairs[batch], spec)
                weight = training[f"{task}_weight"]
                (raw * weight).backward()
                if shared:
                    gradient = torch.stack([param.grad.norm() for param in shared]).norm()
                    if not torch.isfinite(gradient) or gradient <= 0:
                        raise RuntimeError(f"shared encoder received invalid {task} gradient")
                else:
                    gradient = raw.detach() * 0
                norm = torch.nn.utils.clip_grad_norm_(params, 5.0, error_if_nonfinite=True)
                optimizer.step()
                counts = initial[task]
                counts["steps"] += 1
                counts["requests"] += len(batch)
                counts["candidates"] += int((y >= 0).sum())
                step_stats[task].append([float(value.detach()) for value in (raw, point, rank, norm, gradient)])
        model.eval()
        predictions = {task: predict(model, sets[task][1], task, spec) for task in tasks}
        metrics = {task: measure(task, validated[task], scores, spec)[0] for task, scores in predictions.items()}
        key = validation_key(metrics)
        best = best_key is None or key < best_key
        if best:
            best_key, best_epoch, best_scores = key, epoch, predictions
            best_exposure = {task: counts.copy() for task, counts in initial.items()}
            torch.save({"version": config["version"], "code": code_identity(), "spec": spec, "seed": seed,
                        "epoch": epoch, "weights": model.state_dict(), "audio_shapes": audio_shapes,
                        "text_shapes": text_shapes, "features": config["features"],
                        "tfidf_options": config["tfidf"], **artifacts}, path)
        entry = {"epoch": epoch, "seconds": perf_counter() - epoch_start, "validation": metrics, "best": best,
                 "training_step_means": {task: dict(zip(("loss", "point", "rank", "optimizer_gradient",
                    "weighted_shared_gradient"), np.mean(values, axis=0).tolist(), strict=True))
                    for task, values in step_stats.items()}}
        if "text" in tasks:
            with torch.inference_mode():
                x, y, pairs = sets["text"][1]
                entry["validation_text_objective"] = [float(value) for value in
                    objective(model.text(x, y.shape[1]), y, pairs, spec)]
        trace.append(entry)
        if epoch >= training["min_epochs"] and epoch - best_epoch >= training["patience"]:
            break
    digest = sha_file(path)
    restored, _ = load_checkpoint(path, digest, device)
    for task in sets:
        if not np.array_equal(best_scores[task], predict(restored, sets[task][1], task, spec)):
            raise RuntimeError(f"checkpoint reload changed predictions: {directory}")
    metadata = {"experiment": name, "seed": seed, "checkpoint_sha256": digest, "epoch": best_epoch,
                "epochs_run": epoch, "spec": spec, "text_shapes": text_shapes, "audio_shapes": audio_shapes,
                "parameters": sum(p.numel() for p in model.parameters()), "trainable": sum(p.numel() for p in params),
                "architecture": str(model), "training_exposure": initial, "best_exposure": best_exposure,
                "seconds": perf_counter() - start, "rss_bytes": psutil.Process().memory_info().rss,
                "cuda_peak_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
                "transfer_source": transfer, "reload_exact": True}
    write_rows(directory / "epochs.jsonl", trace)
    write_json(directory / "model.json", metadata)
    print(f"{name} seed={seed} best_epoch={best_epoch} elapsed={metadata['seconds']:.2f}s", flush=True)
    return best_scores, metadata


def publish(directory, task, data, scores, spec):
    directory.mkdir(parents=True, exist_ok=True)
    result, rows = measure(task, data, scores, spec)
    if task == "text":
        values = score_map(data, scores)
        records = [{**{field: row[field] for field in ("candidate_id", "request_id", "group_id", "ordinal",
                    "canonical_sha256", "generator_id")}, **data.labels[row["candidate_id"]],
                    "score": values[row["candidate_id"]], "score_type": "ordering" if spec["loss"] == "rank"
                    else "probability"} for pool in data.pools.values() for row in pool]
    else:
        detail = rows
        rows = [{"request_id": row["request_id"], "group_id": row["src_file"],
                 "regret": float(detail["regret"][i]), "selected_rating": float(detail["selected_rating"][i]),
                 "selected_candidate_id": data.pools[i][detail["choice"][i]]["candidate_id"]}
                for i, row in enumerate(data.conditions)]
        records = [{"request_id": row["request_id"], "group_id": data.conditions[i]["src_file"],
                    "candidate_id": row["candidate_id"], "ordinal": row["ordinal"],
                    "canonical_sha256": row["canonical_sha256"], "generator_id": row["generator_id"],
                    "score": float(scores[i, j]), "label": float(data.ratings[i, j])}
                   for i, pool in enumerate(data.pools) for j, row in enumerate(pool)]
    write_rows(directory / f"{task}-predictions.jsonl", records)
    write_rows(directory / f"{task}-prompts.jsonl", rows)
    write_json(directory / f"{task}-metrics.json", result)
    return result


def suite(args):
    config = json.loads(args.config.read_bytes())
    settings(args.device)
    args.output.mkdir(parents=True)
    (args.output / "config.json").write_bytes(args.config.read_bytes())
    plan = config["experiments"] if not args.experiment else {key: config["experiments"][key] for key in args.experiment}
    access = set()
    frozen = args.frozen.resolve()

    def audit(event, values):
        if event != "open" or not isinstance(values[0], (str, bytes)):
            return
        path = str(values[0]).replace(chr(92), "/").lower()
        if "/test/" in f"/{path}/" and ("labels.jsonl" in path or "phase1" in path):
            raise PermissionError("Phase 6 cannot open the test partition")
        marker = "/splits/phase1/"
        if marker in path:
            access.add(path.split(marker, 1)[1])

    sys.addaudithook(audit)
    replay = {split: load_replay(args.frozen, split, args.split_lock) for split in DEVELOPMENT}
    isolation = verify_disjoint(*replay.values())
    protocol_hash = sha256(PROTOCOL.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    log = {**fingerprint(), "environment": environment(args.device), **replay["train"][0],
           "scikit-learn": importlib.metadata.version("scikit-learn"), "protocol_sha256_lf": protocol_hash,
           "code": code_identity(), "plan": plan, "text_isolation": isolation, "text_dataset": replay["train"][1],
           "partitions": DEVELOPMENT, "status": "started"}
    write_json(args.output / "run.json", log)
    profiles = sorted({spec.get("profile", "original") for spec in plan.values() if "loss" in spec})
    texts = {split: text_data(args, replay[split], split, config["features"], profiles)
             for split in DEVELOPMENT} if profiles else {}
    audio_required = any(spec.get("audio") for spec in plan.values())
    prepared = {}
    if audio_required:
        audio = [load_audio(args.frozen, args.raw_root, args.split_lock, split, config["features"],
                            args.cache / "audio")[0] for split in DEVELOPMENT]
        a, b = audio
        for key in ("src_file", "audio_pcm_sha256"):
            if {row[key] for row in a.conditions} & {row[key] for row in b.conditions}:
                raise ValueError(f"audio {key} leakage")
        if set(hashes(a).ravel()) & set(hashes(b).ravel()):
            raise ValueError("audio candidate leakage")
        tensors, scaler = prepare_audio(a, b, args.device)
        prepared["audio"] = (tensors, scaler, b)
    if profiles:
        for profile in profiles:
            a, b = (texts[split][profile] for split in DEVELOPMENT)
            x, scaler, fit, overview = prepare_text(a, b, config, args.cache / "tfidf", args.device)
            prepared[profile] = (x, scaler, fit, overview, b)
    transfer = {m["seed"]: m for m in json.loads(args.audio_freeze.read_bytes())["models"]["dual-ensemble"]["members"]}
    seeds = args.seed or config["training"]["seeds"]
    summary = {}
    for name, spec in plan.items():
        sets, verified, artifacts = {}, {}, {}
        if spec.get("audio"):
            sets["audio"], artifacts["audio_scaler"], verified["audio"] = prepared["audio"]
        if "loss" in spec:
            sets["text"], artifacts["text_scaler"], artifacts["tfidf"], overview, verified["text"] = prepared[spec.get("profile", "original")]
            (args.output / name).mkdir()
            write_json(args.output / name / "text-inputs.json", overview)
        scores, members = {task: [] for task in sets}, []
        for seed in seeds:
            target = args.output / name / str(seed)
            values, metadata = train_member(name, spec, seed, sets, verified, artifacts, config, target, args.device,
                                            transfer[seed] if spec.get("transfer") else None)
            for task, value in values.items():
                scores[task].append(value)
                metadata[f"{task}_metrics"] = publish(target, task, verified[task], value, spec)
            members.append(metadata)
        target = args.output / name / "ensemble"
        result = {"members": members, "ensemble": {}, "dispersion": {}}
        for task, values in scores.items():
            result["ensemble"][task] = publish(target, task, verified[task], np.mean(values, axis=0), spec)
            names = ("top1", "auroc", "auprc", "brier", "pair_accuracy") if task == "text" else ("regret", "mae")
            result["dispersion"][task] = {}
            for metric in names:
                values_by_seed = [item[f"{task}_metrics"][metric] for item in members]
                if None not in values_by_seed:
                    result["dispersion"][task][metric] = {"mean": statistics.mean(values_by_seed),
                        "sd": statistics.stdev(values_by_seed) if len(values_by_seed) > 1 else None}
        write_json(target / "ensemble.json", result)
        summary[name] = result
        write_json(args.output / "summary.json", summary)
    selected = [name for name in config["main_candidates"] if name in summary]
    if selected and set(seeds) == set(config["training"]["seeds"]):
        log["selected_from_executed"] = min(selected, key=lambda name: (
            *text_key(summary[name]["ensemble"]["text"]), summary[name]["members"][0]["parameters"], name))
    log.update(status="complete", accessed_split_files=sorted(access))
    write_json(args.output / "run.json", log)

"""Frozen Replay prediction and separately authorized, label-side evaluation."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..datasets import ALGORITHMS, read_rows, relative_file, sha_file, write_json, write_rows
from ..splits import verify_split
from .features import CACHE_VERSION, PREPROCESS, wav_features
from .inference import Member, RewardScorer, assemble_features
from .metrics import evaluate, paired_bootstrap
from .train import environment, fingerprint


ROOT = Path(__file__).resolve().parents[3]
BASELINES = ("random", "global_mean", "generator_mean", "best_fixed", "envelope",
             "context_ridge", "haptic_ridge", "audio_haptic_ridge", "oracle")
POLICY = {"pair_gaps": [0, 5, 10], "primary_pair_gap": 5, "bootstrap_draws": 2000,
          "bootstrap_seed": 2026, "bootstrap_group": "src_file", "confidence": "percentile_95",
          "tie_break": "ascending_frozen_ordinal", "pairwise_score_tie_credit": 0.5,
          "coverage": "common_complete_four_candidate_requests", "primary_control": "best_fixed"}
FORMAL_COUNTS = {"requests": 198, "candidates": 792}


def read_json(path):
    return json.loads(path.read_bytes())


def load_freeze(path):
    config = read_json(path)
    if (config["schema_version"] != 1 or config["policy"] != POLICY
            or config["preprocess"] != PREPROCESS or config["feature_cache_version"] != CACHE_VERSION
            or config["test_coverage"] != FORMAL_COUNTS
            or set(config["baseline_fit"]) != set(BASELINES)
            or config["baseline_fit"]["best_fixed"]["generator_id"] != "pitchmatch"
            or config["primary_model"] not in config["models"] or config["seeds"] != [11, 23, 47]):
        raise ValueError(f"unsupported frozen evaluation policy or configuration: {path}")
    if not config["code_files_sha256"]:
        raise ValueError("frozen evaluation requires versioned source fingerprints")
    for relative, digest in config["code_files_sha256"].items():
        content = (ROOT / relative_file(relative, ".py")).read_bytes().replace(b"\r\n", b"\n")
        if sha256(content).hexdigest() != digest:
            raise ValueError(f"frozen evaluation source differs: {relative}")
    return config


def load_scorer(config, name, checkpoint_root, device):
    model = config["models"][name]
    aggregation = "mean_logits" if model["identity"]["spec"]["loss"] == "ranking" else "mean_predicted_scores"
    if model["aggregation"] != aggregation:
        raise ValueError(f"{name}: aggregation differs from the checkpoint score type")
    if [member["seed"] for member in model["members"]] != config["seeds"]:
        raise ValueError(f"{name}: expected all frozen training seeds in order")
    members = [Member(checkpoint_root / relative_file(member["path"], ".pt"), member["sha256"], member["seed"])
               for member in model["members"]]
    return RewardScorer(members, device, frozen=model["identity"])


def load_pools(frozen, split, config):
    directory = frozen / split
    report = verify_split(frozen, split, ("conditions.jsonl", "candidates.jsonl"))
    lock = config["split"]
    if (any(report[key] != lock[key] for key in ("split_id", "split_sha256"))
            or sha_file(frozen / "split_report.json") != lock["split_report_sha256"]
            or report["identity"]["config"] != config["data_snapshot"]):
        raise ValueError(f"{split} differs from the frozen evaluation snapshot")
    conditions = [row for row in read_rows(directory / "conditions.jsonl") if row["task"] == "audio"]
    candidates = [row for row in read_rows(directory / "candidates.jsonl") if row["task"] == "audio"]
    expected = FORMAL_COUNTS if split == "test" else config["validation_coverage"]
    if {"requests": len(conditions), "candidates": len(candidates)} != expected:
        raise ValueError(f"{split} coverage differs from frozen expectation {expected}")
    by_request = defaultdict(list)
    for row in candidates:
        by_request[row["request_id"]].append(row)
    request_ids = {row["request_id"] for row in conditions}
    if (not conditions or len(request_ids) != len(conditions) or set(by_request) != request_ids
            or len({row["candidate_id"] for row in candidates}) != len(candidates)):
        raise ValueError(f"{split} has a duplicate, missing or orphaned request/candidate")
    pools = []
    for condition in conditions:
        request = condition["request_id"]
        rows = sorted(by_request[request], key=lambda row: row["ordinal"])
        if ([row["ordinal"] for row in rows] != list(range(4))
                or [row["generator_id"] for row in rows] != list(ALGORITHMS)
                or any(row["origin"] != "published_rated" or row["group_id"] != condition["group_id"]
                       for row in rows)):
            raise ValueError(f"invalid frozen four-candidate pool: {request}")
        pools.append(rows)
    return conditions, pools


def pool_identity(condition, pool):
    keys = ("candidate_id", "ordinal", "generator_id", "canonical_sha256")
    return {"request_id": condition["request_id"], "src_file": condition["src_file"],
            "category": condition["category"], "candidates": [{key: row[key] for key in keys} for row in pool]}


def ridge_score(values, fit):
    return np.clip(((values - fit["mean"]) / fit["scale"]) @ fit["weight"] + fit["intercept"], 0, 100)


def baseline_predictions(fit, features=None):
    output = {"global_mean": [fit["global_mean"]["mean"]] * 4,
              "generator_mean": [fit["generator_mean"][name] for name in ALGORITHMS]}
    if features is not None:
        a = np.repeat(features["audio_stats"], 4, axis=0)
        h, match = (features[key][0] for key in ("haptic_stats", "match"))
        output.update(envelope=match[:, :2].mean(axis=-1).tolist(),
                      context_ridge=ridge_score(a, fit["context_ridge"]).tolist(),
                      haptic_ridge=ridge_score(h, fit["haptic_ridge"]).tolist(),
                      audio_haptic_ridge=ridge_score(np.concatenate((a, h, match), axis=-1),
                                                    fit["audio_haptic_ridge"]).tolist())
    return output


def request_features(raw, condition, pool, config, cache):
    audio = wav_features(raw / relative_file(condition["audio_relpath"], ".wav"), "audio", config, cache,
                         raw_hash=condition["audio_sha256"])
    haptics = [wav_features(raw / relative_file(row["relative_wav_path"], ".wav"), "haptic", config, cache,
                            raw_hash=row["raw_sha256"], canonical_hash=row["canonical_sha256"]) for row in pool]
    return assemble_features(audio, haptics, config)


def predict(args):
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    info = {"stage": "prediction", "status": "started", "partition": args.split,
            "prediction_reads_labels": False}
    try:
        torch.set_num_threads(4)
        config = load_freeze(args.freeze)
        info.update(freeze_sha256=sha_file(args.freeze), split=config["split"],
                    environment=environment(args.device), **fingerprint())
        conditions, pools = load_pools(args.frozen, args.split, config)
        scorers = {name: load_scorer(config, name, args.checkpoint_root, args.device) for name in config["models"]}
        feature_config = config["feature_config"]
        if any(scorer.config != feature_config for scorer in scorers.values()):
            raise ValueError("checkpoint features differ from the frozen shared feature configuration")
        info["members"] = {name: scorer.members for name, scorer in scorers.items()}
        records = []
        for condition, pool in zip(conditions, pools, strict=True):
            identity = pool_identity(condition, pool)
            scores, errors, members = baseline_predictions(config["baseline_fit"]), {}, {}
            try:
                features = request_features(args.raw_root, condition, pool, feature_config, args.cache)
            except (OSError, ValueError) as error:
                errors = dict.fromkeys((*scorers, "envelope", "context_ridge", "haptic_ridge", "audio_haptic_ridge"),
                                       f"feature extraction: {error}")
            else:
                scores.update(baseline_predictions(config["baseline_fit"], features))
                for name, scorer in scorers.items():
                    try:
                        mean, values = scorer.predict(features)
                        scores[name], members[name] = mean[0].tolist(), values[:, 0].tolist()
                    except (ValueError, RuntimeError) as error:
                        errors[name] = f"reward prediction: {error}"
            records.append(dict(identity, scores=scores, member_predictions=members, failures=errors,
                                freeze_sha256=info["freeze_sha256"], split=args.split))
        output = args.output / "predictions.jsonl"
        write_rows(output, records)
        info.update(coverage=coverage(records, config), predictions_sha256=sha_file(output), status="complete")
        if info["coverage"]["common_requests"] != len(records):
            info["status"] = "partial"
            raise ValueError("incomplete prediction coverage; see the preserved predictions and run report")
    except (OSError, ValueError, TypeError, RuntimeError, KeyError) as error:
        if info["status"] != "partial":
            info["status"] = "failed"
        info["error"] = str(error)
        raise
    finally:
        info["elapsed_seconds"] = perf_counter() - started
        write_json(args.output / "run.json", info)


def coverage(records, config):
    score_methods = set(config["models"]) | (set(BASELINES) - {"random", "best_fixed", "oracle"})
    for row in records:
        if (set(row["scores"]) & set(row["failures"])
                or set(row["scores"]) | set(row["failures"]) != score_methods
                or any(np.shape(values) != (4,) or not np.isfinite(values).all() for values in row["scores"].values())):
            raise ValueError(f"invalid scored/failed method coverage for {row['request_id']}")
        neural_scores = set(config["models"]) & set(row["scores"])
        if set(row["member_predictions"]) != neural_scores:
            raise ValueError(f"missing ensemble members for {row['request_id']}")
        for name, values in row["member_predictions"].items():
            members = np.asarray(values, dtype=np.float32)
            if (members.shape != (3, 4) or not np.isfinite(members).all()
                    or not np.array_equal(members.mean(axis=0), row["scores"][name])):
                raise ValueError(f"ensemble mean differs from member predictions for {row['request_id']}: {name}")
    failures = {method: sum(method in row["failures"] for row in records) for method in sorted(score_methods)}
    total = len(records)
    common = sum(not row["failures"] for row in records)
    return {"expected_requests": total, "expected_candidates": 4 * total, "common_requests": common,
            "common_candidates": 4 * common, "common_fraction": common / total,
            "by_method": {name: {"failed_requests": failures.get(name, 0),
                                 "scored_requests": total - failures.get(name, 0),
                                 "scored_candidates": 4 * (total - failures.get(name, 0))}
                          for name in sorted(set(config["models"]) | set(BASELINES))}}


def evaluate_frozen(args):
    config = load_freeze(args.freeze)
    payload = args.predictions.read_bytes()
    digest = sha256(payload).hexdigest()
    freeze_digest = sha_file(args.freeze)
    if digest != args.predictions_sha256.lower():
        raise ValueError("prediction SHA-256 mismatch")
    if args.split == "test":
        approval = {"approval": "phase4b-formal-evaluation", "split_id": config["split"]["split_id"],
                    "freeze_sha256": freeze_digest, "predictions_sha256": digest}
        if args.approval is None or read_json(args.approval) != approval:
            raise ValueError("formal test label access requires a Phase 4B approval matching the frozen inputs")
    elif args.approval is not None:
        raise ValueError("approval applies only to formal test evaluation")
    conditions, pools = load_pools(args.frozen, args.split, config)
    records = [json.loads(line) for line in payload.splitlines() if line.strip()]
    identities = [pool_identity(condition, pool) for condition, pool in zip(conditions, pools, strict=True)]
    if len(records) != len(identities) or any(
        row.get("freeze_sha256") != freeze_digest or row.get("split") != args.split
        or any(row.get(key) != value for key, value in identity.items())
        for row, identity in zip(records, identities, strict=True)
    ):
        raise ValueError("prediction candidate/request identities differ from the frozen manifests")
    result_coverage = coverage(records, config)
    used = [row for row in records if not row["failures"]]
    if not used:
        raise ValueError("no common full requests available for evaluation")
    args.output.mkdir(parents=True, exist_ok=False)

    # This is the sole label access in either formal entry point.
    verify_split(args.frozen, args.split, ("labels.jsonl",))
    label_rows = [row for row in read_rows(args.frozen / args.split / "labels.jsonl")
                  if row["label_type"] == "audio_match_0_100"]
    ratings_by_id = {row["candidate_id"]: float(row["value"]) for row in label_rows}
    if (len(ratings_by_id) != len(label_rows)
            or set(ratings_by_id) != {row["candidate_id"] for pool in pools for row in pool}
            or not all(0 <= value <= 100 for value in ratings_by_id.values())):
        raise ValueError("label coverage, identity, or rating range differs from frozen candidate set")
    pool_rows = [row["candidates"] for row in used]
    ratings = np.array([[ratings_by_id[row["candidate_id"]] for row in pool] for pool in pool_rows])
    hashes = np.array([[row["canonical_sha256"] for row in pool] for pool in pool_rows])
    fixed_ordinal = ALGORITHMS.index(config["baseline_fit"]["best_fixed"]["generator_id"])
    groups = [row["src_file"] for row in used]
    fixed_regret = ratings.max(axis=1) - ratings[:, fixed_ordinal]
    metrics, candidates, selections = {}, [], []
    for name in (*BASELINES, *config["models"]):
        scores = np.asarray([row["scores"][name] for row in used]) if name in used[0]["scores"] else None
        calibrated = name in ("global_mean", "generator_mean", "context_ridge", "haptic_ridge", "audio_haptic_ridge")
        if name in config["models"]:
            calibrated = config["models"][name]["identity"]["spec"]["loss"] != "ranking"
        options = {"policy": name} if name in ("random", "oracle") else {}
        if name == "best_fixed":
            options["choice"] = np.full(len(used), fixed_ordinal)
        result, details = evaluate(ratings, scores, hashes, POLICY["pair_gaps"], calibrated=calibrated, **options)
        result["regret_minus_best_fixed"] = paired_bootstrap(
            details["regret"] - fixed_regret, groups, POLICY["bootstrap_draws"], POLICY["bootstrap_seed"])
        metrics[name] = result
        for i, record in enumerate(used):
            index = None if details["choice"] is None else int(details["choice"][i])
            key = {"method": name, "request_id": record["request_id"], "src_file": record["src_file"],
                   "category": record["category"]}
            selections.append(dict(key, selected_candidate_id=None if index is None else pool_rows[i][index]["candidate_id"],
                                   **{metric: float(details[metric][i]) for metric in ("selected_rating", "regret", "top1")}))
            ranks = {}
            if scores is not None or name == "oracle":
                rank_values = ratings[i] if name == "oracle" else scores[i]
                ranks = {ordinal: rank for rank, ordinal in enumerate(np.argsort(-rank_values, kind="stable"), 1)}
            for j, row in enumerate(pool_rows[i]):
                candidates.append(dict(key, **row, human_rating=ratings[i, j], rank=ranks.get(j),
                                       prediction=None if scores is None else float(scores[i, j]),
                                       selection_probability=0.25 if index is None else float(j == index)))
    lo, hi = metrics[config["primary_model"]]["regret_minus_best_fixed"]["ci95"]
    conclusion = "supports_improvement" if hi < 0 else "supports_higher_regret" if lo > 0 else "insufficient_evidence"
    write_json(args.output / "metrics.json", {"split": args.split, "freeze_sha256": freeze_digest,
               "predictions_sha256": digest, "coverage": result_coverage, "primary_comparison": conclusion,
               "primary_model": config["primary_model"], "results": metrics})
    write_rows(args.output / "per_candidate.jsonl", candidates)
    write_rows(args.output / "per_request.jsonl", selections)

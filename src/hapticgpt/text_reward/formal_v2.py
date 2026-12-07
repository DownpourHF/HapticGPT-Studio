"""Phase 7 formal text prediction and separately authorized label evaluation."""

import argparse
from hashlib import sha256
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.special import expit
import torch
import torch.utils.serialization  # Load the pinned weights-only runtime before starting the file audit.

from ..audio_reward.features import STATS
from ..audio_reward.model import tensor_inputs
from ..datasets import json_bytes, normalize_prompt, read_rows, sha_file, write_json, write_rows
from ..splits import verify_split
from ..text_replay import adjudicate, collapse, read_resource, validate_wave
from .data import TextData, encode, score_map, signal_features, vectorizer
from .evaluation import evaluate, paired_text
from .formal_access import FileAudit, evaluation_authorized, trusted_file
from .inference import open_models
from .train import code_identity, predict, settings


FROZEN = Path("data/splits/phase1")
RAW = Path("data/raw")
LOCK = Path("configs/data/phase1-lock.json")
RESOURCES = (LOCK.as_posix(), "configs/reward/phase6.json", "runs/phase6-matrix/config.json",
             "configs/reward/phase5-text.json", "runs/phase5-baseline-final/training-fit.json",
             "TEXT_REWARD_EXPERIMENTS.md", "TEXT_EXPERIMENTS.md", "TEXT_FORMAL_EXPERIMENTS.md",
             "envs/reward-phase6-windows-cu130.txt")
DRAFT = Path("configs/evaluation/text-v2-frozen.json")
DRAFT_SHA = "afeac3dce2582907c8a06920720bd774f353cfdd9c915bb175aed2a8c13b97ec"
FREEZE = Path("configs/evaluation/text-v2-formal.json")
NEURAL = ("dual_bce", "haptic_only", "text_only", "dual_joint03", "dual_joint10",
          "dual_rank", "no_amplitude", "shared")
BASELINE = ("global_positive_prior", "generator_positive_prior", "haptic_only_logistic",
            "text_only_logistic", "text_haptic_logistic")
POLICIES = {"uniform_random": "uniform", "human_oracle": "oracle"}
SECONDARY = (("dual_bce", "haptic_only"), ("dual_bce", "text_only"), ("dual_joint03", "dual_bce"),
             ("dual_joint10", "dual_bce"), ("dual_rank", "dual_bce"),
             ("no_amplitude", "dual_joint03"), ("shared", "dual_bce"))
CONCLUSIONS = {"lower_gt_zero": "supports_improvement", "upper_lt_zero": "supports_lower_top1",
               "otherwise": "insufficient_evidence"}
IDENTITY = ("request_id", "group_id", "candidate_id", "ordinal", "canonical_sha256")
MANIFESTS = ("conditions.jsonl", "candidates.jsonl")
PREDICTION_OUTPUTS = ("predictions.jsonl", "candidate-map.jsonl", "coverage.json", "receipt.json", "preflight.json")
EVALUATION_OUTPUTS = ("metrics.json", "prompts.jsonl", "adjudication.jsonl")


def read(path):
    return json.loads(path.read_bytes())


def lf_digest(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def method_types(draft):
    return {**{name: draft["secondary_models"][name]["score_type"] for name in NEURAL},
            **dict.fromkeys(BASELINE, "probability"), **POLICIES}


def load_freeze(args, audit):
    audit.allow((FREEZE, DRAFT), "freeze")
    digest = trusted_file(FREEZE, args.freeze_sha256, sha_file)
    freeze = read(FREEZE)
    trusted_file(DRAFT, DRAFT_SHA, sha_file)
    draft = read(DRAFT)
    if (freeze["status"] != "formal_prediction_authorized_separate_label_authorization_required"
            or freeze["draft"] != {"path": DRAFT.as_posix(), "sha256": DRAFT_SHA,
                                   "commit": "4990c2f3f93783c5e7da146b5ab2c9020a6a0e8a"}
            or freeze["registered_methods"] != method_types(draft)
            or freeze["primary_comparison"] != ["dual_bce", "haptic_only_logistic"]
            or freeze["secondary_comparisons"] != [list(pair) for pair in SECONDARY]
            or freeze["conclusions"] != CONCLUSIONS
            or draft["primary_model"] != draft["secondary_models"]["dual_bce"]
            or draft["primary_control"]["method"] != "haptic_only_logistic"):
        raise ValueError("Phase 7A registry or reviewed draft linkage differs")
    sources = freeze["source_sha256_lf"]
    actual = {p.as_posix() for p in Path("src/hapticgpt").rglob("*.py")}
    if set(sources) != actual:
        raise ValueError("repository Python source inventory differs from the formal freeze")
    audit.allow(sources, "source_identity")
    for path, sha in sources.items():
        trusted_file(Path(path), sha, lf_digest)
    if set(freeze["resource_sha256"]) != set(RESOURCES):
        raise ValueError("formal resource allowlist differs")
    audit.allow(RESOURCES, "frozen_resource")
    for path, sha in freeze["resource_sha256"].items():
        trusted_file(Path(path), sha, sha_file)
    fit = draft["primary_control"]
    if (freeze["resource_sha256"][fit["fit"]] != fit["sha256"]
            or freeze["resource_sha256"]["runs/phase6-matrix/config.json"] != draft["training_config_sha256"]
            or freeze["resource_sha256"]["configs/reward/phase6.json"] != draft["training_config_sha256"]
            or freeze["resource_sha256"]["TEXT_REWARD_EXPERIMENTS.md"] != draft["protocol_sha256_lf"]
            or draft["code"] != code_identity()):
        raise ValueError("reviewed model, configuration, baseline or protocol identity differs")
    return freeze, draft, digest


def replay(partition, draft, audit):
    audit.allow((FROZEN / "splits.jsonl", FROZEN / "split_report.json",
                 *(FROZEN / partition / name for name in MANIFESTS)), "split_identity")
    report = verify_split(FROZEN, partition, MANIFESTS)
    identity = {key: report[key] for key in ("split_id", "split_sha256")}
    identity["split_report_sha256"] = sha_file(FROZEN / "split_report.json")
    lock = read(LOCK)
    if (identity != draft["split"] or any(lock[key] != value for key, value in identity.items())
            or report["identity"]["config"]["hapticgen"] != draft["dataset"]):
        raise ValueError("frozen split, Phase 1 lock or dataset revision differs")

    conditions, raw = {}, {}
    for row in read_rows(FROZEN / partition / MANIFESTS[0]):
        if (row["task"], row.get("subset")) != ("text", "uservoted"):
            continue
        key = row["request_id"]
        if (key in conditions or key != "text/uservoted/" + sha256(row["text"].encode()).hexdigest()
                or normalize_prompt(row["text"]) != row["normalized_prompt"]):
            raise ValueError(f"duplicate or invalid original prompt: {key}")
        conditions[key] = row
        raw[key] = []
    groups = [row["group_id"] for row in read_rows(FROZEN / "splits.jsonl")
              if (row["task"], row["split"]) == ("text", partition)]
    if len(groups) != len(set(groups)) or set(groups) != {row["group_id"] for row in conditions.values()}:
        raise ValueError("frozen text connected component registry differs")
    seen = set()
    for row in read_rows(FROZEN / partition / MANIFESTS[1]):
        if (row["task"], row.get("subset")) != ("text", "uservoted"):
            continue
        key, cid = row["request_id"], row["candidate_id"]
        if (key not in raw or cid in seen or type(row["ordinal"]) is not int or row["ordinal"] < 0
                or cid != f"{key}/{row['ordinal']}" or row["group_id"] != conditions[key]["group_id"]
                or row["source_revision"] != draft["dataset"]["revision"]):
            raise ValueError(f"duplicate or invalid candidate membership: {cid}")
        seen.add(cid)
        raw[key].append(row)
    counts = {"prompts": len(conditions), "groups": len(groups), "raw_candidates": len(seen)}
    expected = draft["test_expected_unverified"] if partition == "test" else {
        "prompts": 49, "groups": 49, "raw_candidates": 481}
    if counts != expected or not all(raw.values()):
        raise ValueError(f"frozen {partition} coverage {counts} differs from {expected}")
    for pool in raw.values():
        pool.sort(key=lambda row: row["ordinal"])
    pools = {key: collapse(pool) for key, pool in raw.items()}
    return report, identity, conditions, raw, pools, counts


def candidate_mapping(raw, pools):
    return [{**{field: row[field] for field in IDENTITY}, "raw_sha256": row["raw_sha256"],
             "prediction_candidate_id": representative["candidate_id"]}
            for key, pool in pools.items() for representative in pool for row in raw[key]
            if row["candidate_id"] in representative["source_candidate_ids"]]


def features(draft, audit, raw, pools):
    originals = [row for pool in raw.values() for row in pool]
    audit.allow((read_resource(RAW, draft["dataset"], row["relative_wav_path"], ".wav")
                 for row in originals), "registered_wav")
    representatives = {row["candidate_id"] for pool in pools.values() for row in pool}
    blocks = {"original": {}, "no_amplitude": {}}
    for row in originals:
        cid = row["candidate_id"]
        wave = validate_wave(RAW, draft["dataset"], row)
        if cid in representatives:
            for profile, target in blocks.items():
                block = signal_features(wave, draft["feature_config"], profile)
                if not all(np.isfinite(values).all() for values in block):
                    raise ValueError(f"invalid frozen features for {cid}, {profile}")
                target[cid] = block
    return blocks


def model_scores(draft, audit, conditions, pools, blocks, device):
    training = read(Path("runs/phase6-matrix/config.json"))
    members = [entry for name in NEURAL for entry in draft["secondary_models"][name]["members"]]
    audit.allow((entry["path"] for entry in members), "checkpoint")
    rows = [row for pool in pools.values() for row in pool]
    width = max(map(len, pools.values()))
    outputs = {}
    for name in NEURAL:
        models, manifest = open_models(draft["secondary_models"][name], device)
        seeds = [item["seed"] for item in manifest["members"]]
        saved = models[0][1]
        spec = saved["spec"]
        kind = manifest["score_type"]
        aggregation = "arithmetic_mean_member_logits" if kind == "ordering" else "arithmetic_mean_member_sigmoid"
        if (seeds != [11, 23, 47] or seeds != draft["seeds"] or manifest["name"] != name
                or (spec["loss"] == "rank") != (kind == "ordering") or manifest["aggregation"] != aggregation
                or spec != training["experiments"][name] or saved["features"] != draft["feature_config"]
                or saved["tfidf_options"] != draft["tfidf_options"]
                or any(member["epoch"] != state["epoch"]
                       for member, (_, state) in zip(manifest["members"], models, strict=True))):
            raise ValueError(f"frozen checkpoint metadata differs: {name}")
        values = blocks[spec.get("profile", "original")]
        example = values[rows[0]["candidate_id"]]
        inputs = {key: np.zeros((len(pools), width, *datum.shape), dtype=np.float32)
                  for key, datum in zip(("haptic_spectrum", "haptic_stats"), example, strict=True)}
        for i, pool in enumerate(pools.values()):
            for j, row in enumerate(pool):
                inputs["haptic_spectrum"][i, j], inputs["haptic_stats"][i, j] = values[row["candidate_id"]]
        inputs = tensor_inputs(inputs, saved["text_scaler"], device)
        inputs["text"] = torch.as_tensor(encode([row["text"] for row in conditions.values()],
                                               saved["tfidf_options"], saved["tfidf"]), device=device)
        # Match the accepted Validation computation, including its float32 ensemble arithmetic.
        data = TextData(conditions, pools, {}, {})
        tensor = inputs, np.empty((len(pools), width), dtype=np.float32)
        predictions = np.stack([predict(model, tensor, "text", spec) for model, _ in models])
        values = score_map(data, predictions.mean(axis=0))
        scores_by_seed = [score_map(data, scores) for scores in predictions]
        outputs[name] = {cid: (score, [{"seed": seed, "score": scores[cid]}
                                       for seed, scores in zip(seeds, scores_by_seed, strict=True)])
                         for cid, score in values.items()}
    return outputs


def baseline_scores(draft, conditions, pools, blocks):
    fit = read(Path(draft["primary_control"]["fit"]))
    config = read(Path("configs/reward/phase5-text.json"))
    rows = [row for pool in pools.values() for row in pool]
    if fit["haptic_columns"] != list(STATS) or config["features"] != draft["feature_config"]:
        raise ValueError("frozen baseline haptic feature identity differs")
    xh = (np.array([blocks[row["candidate_id"]][1] for row in rows]) -
          np.asarray(fit["haptic_mean"])) / np.asarray(fit["haptic_scale"])
    xt = vectorizer(config["tfidf"], fit).transform([conditions[row["request_id"]]["text"] for row in rows])
    prior = fit["global_training_prior"]
    scores = {"global_positive_prior": [prior] * len(rows),
              "generator_positive_prior": [fit["generator_training_prior"].get(row["generator_id"], prior)
                                           for row in rows]}
    for name, x in zip(BASELINE[2:], (xh, xt, sparse.hstack([xt, xh], format="csr")), strict=True):
        params = fit["models"][name]
        scores[name] = expit(x @ np.asarray(params["coef"]) + params["intercept"])
    return {name: {row["candidate_id"]: (float(value), None)
                   for row, value in zip(rows, scores[name], strict=True)} for name in BASELINE}


def predictions_for(pools, outputs, registry):
    rows = []
    for pool in pools.values():
        for method in (*NEURAL, *BASELINE):
            ordered = sorted(pool, key=lambda row: (-outputs[method][row["candidate_id"]][0], row["ordinal"]))
            for rank, row in enumerate(ordered, 1):
                score, members = outputs[method][row["candidate_id"]]
                rows.append({**{key: row[key] for key in IDENTITY}, "method": method,
                             "score_type": registry[method], "score": score, "member_scores": members, "rank": rank})
    return rows


def verify_predictions(rows, pools, registry):
    numeric = {method: kind for method, kind in registry.items() if method not in POLICIES}
    candidates = {row["candidate_id"]: row for pool in pools.values() for row in pool}
    by_method = {name: {} for name in numeric}
    for row in rows:
        method, cid = row["method"], row["candidate_id"]
        if (set(row) != {*IDENTITY, "method", "score_type", "score", "member_scores", "rank"}
                or method not in numeric or cid not in candidates or cid in by_method[method]
                or any(row[key] != candidates[cid][key] for key in IDENTITY)
                or row["score_type"] != numeric[method] or type(row["rank"]) is not int):
            raise ValueError(f"unexpected, duplicated or mislabeled prediction: {method}/{cid}")
        members, score = row["member_scores"], row["score"]
        values = [score]
        if method in NEURAL:
            if (not isinstance(members, list) or len(members) != 3
                    or any(set(entry) != {"seed", "score"} for entry in members)
                    or [entry["seed"] for entry in members] != [11, 23, 47]):
                raise ValueError(f"invalid neural members: {method}/{cid}")
            values.extend(entry["score"] for entry in members)
        elif members is not None:
            raise ValueError(f"baseline contains neural member scores: {method}/{cid}")
        if any(type(value) not in (int, float) or not math.isfinite(value)
               or (numeric[method] == "probability" and not 0 <= value <= 1) for value in values):
            raise ValueError(f"invalid frozen score value: {method}/{cid}")
        if members and score != float(np.asarray(values[1:], dtype=np.float32).mean()):
            raise ValueError(f"invalid three-member arithmetic mean: {method}/{cid}")
        by_method[method][cid] = row
    for method, predictions in by_method.items():
        if predictions.keys() != candidates.keys():
            raise ValueError(f"{method} has incomplete unique-candidate coverage")
        for pool in pools.values():
            ordered = sorted((predictions[row["candidate_id"]] for row in pool),
                             key=lambda row: (-row["score"], row["ordinal"]))
            if [row["rank"] for row in ordered] != list(range(1, len(ordered) + 1)):
                raise ValueError(f"{method} ranking differs from frozen ordinal tie-break")
    return {method: {cid: row["score"] for cid, row in values.items()} for method, values in by_method.items()}


def publish_predictions(args, audit, freeze, draft, digest, snapshot):
    report, identity, conditions, raw, pools, counts = snapshot
    blocks = features(draft, audit, raw, pools)
    outputs = model_scores(draft, audit, conditions, pools, blocks, args.device)
    outputs.update(baseline_scores(draft, conditions, pools, blocks["original"]))
    registry = freeze["registered_methods"]
    rows = predictions_for(pools, outputs, registry)
    scored = verify_predictions(rows, pools, registry)
    mapping = candidate_mapping(raw, pools)
    if len({item["candidate_id"] for item in mapping}) != len(mapping) or len(mapping) != counts["raw_candidates"]:
        raise ValueError("candidate fold mapping lacks one-to-one source coverage")
    unique = sum(map(len, pools.values()))
    write_rows(args.output / "predictions.jsonl", rows)
    write_rows(args.output / "candidate-map.jsonl", mapping)
    audit.allow((args.output / file for file in ("predictions.jsonl", "candidate-map.jsonl")), "output_digest")
    receipt = {**identity, "partition": args.partition, "freeze_sha256": digest, "labels_opened": False,
               "predictions_sha256": sha_file(args.output / "predictions.jsonl"),
               "candidate_map_sha256": sha_file(args.output / "candidate-map.jsonl")}
    write_json(args.output / "coverage.json", {**counts, "unique_candidates": unique, "verified_wav_rows": len(mapping),
               "folded_rows": len(mapping) - unique, "methods": {name: len(scores) for name, scores in scored.items()},
               "numeric_prediction_rows": len(rows), "neural_member_scores": unique * len(NEURAL) * 3,
               "finite_scores": True, "complete_mapping": True, "aggregate_and_ranks_verified": True})
    write_json(args.output / "preflight.json", {"status": "verified", "freeze_sha256": digest, **identity,
               "manifest_sha256": {name: report["identity"]["files"][f"{args.partition}/{name}"] for name in MANIFESTS},
               "dataset": draft["dataset"], "resource_sha256": freeze["resource_sha256"],
               "source_sha256_lf": freeze["source_sha256_lf"], "checkpoint_metadata_validated": draft["secondary_models"]})
    write_json(args.output / "receipt.json", receipt)
    return receipt


def conclusion(stats):
    interval = stats["ci95"]
    if interval is not None:
        if interval[0] > 0:
            return CONCLUSIONS["lower_gt_zero"]
        if interval[1] < 0:
            return CONCLUSIONS["upper_lt_zero"]
    return CONCLUSIONS["otherwise"]


def read_votes(raw, report, partition, audit):
    path = FROZEN / partition / "labels.jsonl"
    audit.allow((path,), "authorized_vote_manifest")
    trusted_file(path, report["identity"]["files"][f"{partition}/labels.jsonl"], sha_file)
    expected = {row["candidate_id"]: row["annotation_relpath"] for pool in raw.values() for row in pool}
    votes = {}
    for row in read_rows(path):
        if row["label_type"] != "text_vote":
            continue
        cid = row["candidate_id"]
        if (cid not in expected or cid in votes or row["source"] != expected[cid]
                or type(row["value"]) is not int or row["value"] not in (-1, 1) or "raw_values" in row):
            raise ValueError(f"invalid vote identity or provenance: {cid}")
        votes[cid] = row["value"]
    if votes.keys() != expected.keys():
        raise ValueError("frozen vote coverage differs from the original text candidate set")
    return votes


def evaluation_results(args, audit, freeze, draft, digest, snapshot):
    report, identity, conditions, raw, pools, _ = snapshot
    prediction = args.prediction
    files = (prediction, prediction.parent / "candidate-map.jsonl", prediction.parent / "receipt.json",
             prediction.parent / "run.json")
    if prediction.name != "predictions.jsonl":
        raise ValueError("evaluation requires the fixed predictions.jsonl and adjacent receipt and map")
    audit.allow(files, "fixed_predictions")
    trusted_file(prediction, args.predictions_sha256, sha_file)
    receipt = read(files[2])
    prediction_run = read(files[3])
    if (prediction_run.get("status"), prediction_run.get("operation")) != ("complete", "predict") or any(
            prediction_run.get(key) != value for key, value in receipt.items()):
        raise ValueError("prediction run did not complete with this receipt")
    if any(receipt.get(key) != value for key, value in {**identity, "partition": args.partition,
            "freeze_sha256": digest, "predictions_sha256": args.predictions_sha256, "labels_opened": False}.items()):
        raise ValueError("prediction receipt does not bind this partition, split, freeze and prediction")
    trusted_file(files[1], receipt["candidate_map_sha256"], sha_file)
    if read_rows(files[1]) != candidate_mapping(raw, pools):
        raise ValueError("candidate collapse map differs from the frozen source")
    registry = freeze["registered_methods"]
    scores = verify_predictions(read_rows(prediction), pools, registry)
    if args.partition == "test":
        if args.approval is None:
            raise ValueError("Phase 7B owner authorization is required to evaluate official labels")
        audit.allow((args.approval,), "owner_authorization")
        evaluation_authorized(read(args.approval), identity["split_id"], digest, args.predictions_sha256)
    votes = read_votes(raw, report, args.partition, audit)
    labels = adjudicate([row for pool in pools.values() for row in pool], votes)
    data = TextData(conditions, pools, labels, {})
    metrics, selections = {}, {}
    for method, kind in registry.items():
        metrics[method], selections[method] = evaluate(data, scores.get(method), kind)
    statistics = {key: draft["group_bootstrap"][key] for key in ("draws", "seed")}
    primary = paired_text(*(selections[name] for name in freeze["primary_comparison"]), statistics)
    secondary = [{"left": left, "right": right, **paired_text(selections[left], selections[right], statistics)}
                 for left, right in freeze["secondary_comparisons"]]
    write_json(args.output / "metrics.json", {"partition": args.partition, "freeze_sha256": digest,
               "predictions_sha256": args.predictions_sha256, "methods": metrics,
               "primary": {**primary, "conclusion": conclusion(primary)}, "secondary": secondary,
               "secondary_interpretation": "exploratory_unadjusted_intervals"})
    write_rows(args.output / "prompts.jsonl", [{"method": method, **row}
                                               for method, rows in selections.items() for row in rows])
    if args.partition == "validation":
        write_rows(args.output / "adjudication.jsonl", [{"candidate_id": key, **value} for key, value in labels.items()])
    return {**identity, "freeze_sha256": digest, "predictions_sha256": args.predictions_sha256,
            "labels_opened": True}


def git(*args):
    return subprocess.check_output(["git", *args], text=True, encoding="utf-8").strip()


def sha_arg(value):
    if len(value) != 64 or any(char not in "0123456789abcdefABCDEF" for char in value):
        raise argparse.ArgumentTypeError("expected SHA-256 in hexadecimal")
    return value.lower()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("predict", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--partition", required=True, choices=("validation", "test"))
        command.add_argument("--output", required=True, type=Path)
        command.add_argument("--freeze-sha256", required=True, type=sha_arg)
        if name == "predict":
            command.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        else:
            command.add_argument("--prediction", required=True, type=Path)
            command.add_argument("--predictions-sha256", required=True, type=sha_arg)
            command.add_argument("--approval", type=Path)
    args = parser.parse_args(argv)
    workspace = Path.cwd().resolve()
    output = args.output.resolve()
    if output.parent != workspace / "runs" or output != args.output.absolute():
        parser.error("--output must identify a fresh direct child of runs/")
    if args.command == "evaluate":
        if (args.prediction.parent.resolve().parent != workspace / "runs"
                or args.prediction.resolve() != args.prediction.absolute()):
            parser.error("--prediction must identify an unredirected formal run under runs/")
        if args.approval is not None:
            approval_root = workspace / "runs" / "owner-authorizations"
            if (args.partition != "test" or args.approval.resolve().parent != approval_root
                    or args.approval.absolute() != args.approval.resolve()
                    or args.approval.suffix != ".json"):
                parser.error("--approval must be an unredirected owner authorization JSON in runs/owner-authorizations/")
    args.output = output
    output.mkdir()
    audit = FileAudit(output)
    audit.allow_outputs(PREDICTION_OUTPUTS if args.command == "predict" else EVALUATION_OUTPUTS)
    started = perf_counter()
    stage = "environment"
    try:
        metadata = {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn", "torch")}
        metadata["python"] = platform.python_version()
        metadata["platform"] = platform.system()
        device = getattr(args, "device", "cpu")
        settings(device)
        if device == "cuda":
            metadata.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), cudnn=torch.backends.cudnn.version())
        commit, worktree = git("rev-parse", "HEAD"), git("status", "--porcelain")
        with audit:
            stage = "freeze_preflight"
            freeze, draft, digest = load_freeze(args, audit)
            stage = "split_identity"
            snapshot = replay(args.partition, draft, audit)
            stage = "unlabeled_inference" if args.command == "predict" else "authorized_evaluation"
            execute = publish_predictions if args.command == "predict" else evaluation_results
            result = execute(args, audit, freeze, draft, digest, snapshot)
            if any(row["operation"] == "denied" for row in audit.report()):
                raise PermissionError("a library suppressed a denied file operation")
        write_json(output / "run.json", {**result, "status": "complete", "operation": args.command,
                   "partition": args.partition, "environment": metadata, "device": device,
                   "git_commit": commit, "git_status_porcelain": worktree,
                   "wall_seconds": perf_counter() - started})
        return 0
    except Exception as error:
        write_json(output / "failure.json", {"stage": stage, "partition": args.partition,
                   "error_type": type(error).__name__, "error": str(error).replace(str(workspace), "<repo>")})
        print(f"{stage}: {error}", file=sys.stderr)
        return 1
    finally:
        write_json(output / "file-access-audit.json", {"scope": "Python open events during freeze and Replay",
                   "entries": audit.report()})


if __name__ == "__main__":
    raise SystemExit(main())

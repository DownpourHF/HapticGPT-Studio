"""Freeze preparation and a hash-bound rehearsal using only development Validation."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from ..audio_reward.features import CACHE_VERSION
from ..datasets import json_bytes, read_rows, sha_file, write_json, write_rows
from ..text_replay import collapse, adjudicate, load_replay, load_votes, validate_wave
from .data import signal_features
from .evaluation import evaluate, paired_text
from .train import code_identity

FROZEN = Path("data/splits/phase1")
LOCK = Path("configs/data/phase1-lock.json")
RAW = Path("data/raw")


def read(path):
    return json.loads(path.read_bytes())


def freeze_id(value):
    return sha256(json_bytes(value)).hexdigest()


def write_freeze(output, run, baseline, summary, selected, control, config):
    from .train import load_checkpoint

    def manifest(name, seeds):
        entries = []
        for row in summary[name]["members"]:
            if row["seed"] not in seeds:
                continue
            path = run / name / str(row["seed"]) / "best.pt"
            _, saved = load_checkpoint(path, row["checkpoint_sha256"], "cpu")
            entries.append({"seed": row["seed"], "epoch": row["epoch"], "path": path.as_posix(),
                            "sha256": row["checkpoint_sha256"], "tfidf_sha256": freeze_id(saved["tfidf"]),
                            "scaler_sha256": freeze_id(saved["text_scaler"])})
        return {"name": name, "members": entries, "generation": config["generation"],
                "score_type": "ordering" if config["experiments"][name]["loss"] == "rank" else "probability",
                "aggregation": "arithmetic_mean_member_logits" if config["experiments"][name]["loss"] == "rank"
                else "arithmetic_mean_member_sigmoid"}
    model = manifest(selected, config["training"]["seeds"])
    write_json(output / "deployment.json", model)
    write_json(output / "deployment-single.json", manifest(selected, [config["training"]["seeds"][0]]))
    write_json(output / "deployment-shared.json", manifest("shared", config["training"]["seeds"]))
    comparison = {name: manifest(name, config["training"]["seeds"])
                  for name in ("haptic_only", "text_only", "dual_bce", "dual_joint03", "dual_joint10",
                               "dual_rank", "no_amplitude", "shared")}
    fit = baseline / "training-fit.json"
    reference = read(run / "run.json")
    draft = {"schema_version": 1, "status": "draft_no_formal_access",
             "authorization": ["label_free_prediction", "independent_label_evaluation_bound_to_prediction_sha256"],
             "split": {key: reference[key] for key in ("split_id", "split_sha256", "split_report_sha256")},
             "dataset": reference["text_dataset"], "feature_config": config["features"],
             "tfidf_options": config["tfidf"], "code": code_identity(), "code_wave_sha256": CACHE_VERSION,
             "protocol_sha256_lf": reference["protocol_sha256_lf"], "training_config_sha256": sha_file(run / "config.json"),
             "seeds": config["training"]["seeds"], "primary_model": model, "secondary_models": comparison,
             "primary_control": {"method": control, "fit": fit.as_posix(), "sha256": sha_file(fit)},
             "metric": "prompt_macro_top1", "auxiliary": ["auroc", "auprc", "brier_if_probability", "all_pair",
               "prompt_macro_pair", "same_generator_pair", "mixed_top1", "positive_pool_top1", "oracle", "coverage"],
             "group_bootstrap": {**config["statistics"], "group": "frozen_text_connected_component", "ci": "percentile_95"},
             "tie_break": "ascending_frozen_ordinal", "pair_tie_credit": 0.5,
             "uncertain": "excluded_from_hard_evaluation_after_waveform_collapse",
             "coverage": "require_complete_candidate_identity_and_scores_no_silent_drop",
             "missing": "fail_on_incomplete_pool_or_invalid_waveform", "test_expected_unverified":
                {"prompts": 49, "groups": 49, "raw_candidates": 488}}
    write_json(output / "text-v2-frozen.json", draft)


def prepare_prediction(args):
    from .inference import open_models, score_waveforms

    def reject_label_access(event, values):
        if event != "open" or not isinstance(values[0], str):
            return
        path = Path(values[0])
        if path.name == "labels.jsonl" or (path.suffix == ".json" and "uservoted" in path.parts):
            raise PermissionError("unlabeled prediction cannot open label or raw annotation files")

    sys.addaudithook(reject_label_access)
    draft = read(args.freeze)
    if draft["status"] != "draft_no_formal_access":
        raise ValueError("only the Validation rehearsal is available")
    identity, dataset, conditions, source = load_replay(FROZEN, "validation", LOCK)
    if identity != draft["split"] or dataset != draft["dataset"] or draft["code"] != code_identity():
        raise ValueError("freeze split, dataset or code mismatch")
    models, _ = open_models(draft["primary_model"], "cpu")
    control = draft["primary_control"]
    fit_path = Path(control["fit"])
    if sha_file(fit_path) != control["sha256"]:
        raise ValueError("traditional baseline fit fingerprint differs")
    fit = read(fit_path)
    params = fit["models"][control["method"]]
    if control["method"] != "haptic_only_logistic":
        raise ValueError("rehearsal requires the selected haptic-only Logistic fit")
    rows = []
    for request, raw in source.items():
        pool = collapse(raw)
        waves = [validate_wave(RAW, dataset, row) for row in pool]
        matrix, kind = score_waveforms(conditions[request]["text"], waves, models, "cpu")
        prediction = matrix.mean(axis=0)
        block = [signal_features(wave, draft["feature_config"], "original")[1] for wave in waves]
        baseline_score = expit(((np.asarray(block) - fit["haptic_mean"]) / fit["haptic_scale"])
                               @ params["coef"] + params["intercept"])
        rows.extend({"request_id": request, "group_id": row["group_id"], "candidate_id": row["candidate_id"],
                     "ordinal": row["ordinal"], "canonical_sha256": row["canonical_sha256"],
                     "score": float(prediction[i]), "control_score": float(baseline_score[i]), "score_type": kind}
                    for i, row in enumerate(pool))
    args.output.mkdir(parents=True)
    predictions = args.output / "predictions.jsonl"
    write_rows(predictions, rows)
    write_json(args.output / "receipt.json", {"partition": "validation", "labels_opened": False,
        "freeze_sha256": sha_file(args.freeze), "prediction_sha256": sha_file(predictions), "candidates": len(rows)})


def validate_prediction(args):
    draft = read(args.freeze)
    if sha_file(args.prediction) != args.sha256.lower():
        raise ValueError("Validation prediction SHA-256 mismatch")
    receipt = read(args.prediction.parent / "receipt.json")
    if (receipt["partition"] != "validation" or receipt["labels_opened"] is not False
            or receipt["freeze_sha256"] != sha_file(args.freeze)
            or receipt["prediction_sha256"] != args.sha256.lower()):
        raise ValueError("Validation receipt does not bind freeze and predictions")
    identity, dataset, conditions, source = load_replay(FROZEN, "validation", LOCK)
    if identity != draft["split"] or dataset != draft["dataset"] or draft["status"] != "draft_no_formal_access":
        raise ValueError("freeze does not match the Validation rehearsal")
    pools = {request: collapse(pool) for request, pool in source.items()}
    fields = ("request_id", "group_id", "candidate_id", "ordinal", "canonical_sha256")
    expected = [tuple(row[key] for key in fields) for pool in pools.values() for row in pool]
    rows = read_rows(args.prediction)
    if any(set(row) != {*fields, "score", "control_score", "score_type"} for row in rows):
        raise ValueError("rehearsal predictions contain unexpected fields")
    if expected != [tuple(row[k] for k in fields) for row in rows]:
        raise ValueError("rehearsal predictions diverge from frozen Validation candidates")
    kind = draft["primary_model"]["score_type"]
    if any(row["score_type"] != kind for row in rows):
        raise ValueError("frozen score type mismatch")
    votes = load_votes(FROZEN, "validation", LOCK, source)
    labels = adjudicate([row for pool in pools.values() for row in pool], votes)
    from .data import TextData
    data = TextData(conditions, pools, labels, {})
    args.output.mkdir(parents=True)
    results, choices = {}, {}
    for name, policy, score in (("primary", kind, "score"), ("control", "probability", "control_score"),
                                ("oracle", "oracle", None), ("uniform", "uniform", None)):
        results[name], choices[name] = evaluate(data, {r["candidate_id"]: r[score] for r in rows} if score else None,
                                                 policy)
    stats = {key: draft["group_bootstrap"][key] for key in ("draws", "seed")}
    write_json(args.output / "metrics.json", {"partition": "validation", "prediction_sha256": args.sha256,
               "methods": results, "primary_minus_control": paired_text(choices["primary"], choices["control"], stats)})
    write_rows(args.output / "prompts.jsonl", [{"method": key, **row} for key, items in choices.items() for row in items])
    write_rows(args.output / "labels.jsonl", [{"candidate_id": key, **value} for key, value in labels.items()])

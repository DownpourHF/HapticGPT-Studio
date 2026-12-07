"""Phase 6 paired analyses, text shuffling and generator holdout."""
from argparse import Namespace
from itertools import combinations
from pathlib import Path
import json

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from ..audio_reward.metrics import paired_bootstrap
from ..audio_reward.model import tensor_inputs
from ..datasets import read_rows, sha_file, write_json, write_rows
from ..text_replay import DEVELOPMENT, load_replay, verify_disjoint
from .data import encode, pack, score_map, text_data
from .evaluation import evaluate, paired_text, text_key
from .train import load_checkpoint, predict, prepare_text, publish, settings, train_member


def read(path):
    return json.loads(path.read_bytes())


def load_models(run, name, summary, device):
    return [load_checkpoint(run / name / str(row["seed"]) / "best.pt", row["checkpoint_sha256"], device)
            for row in summary[name]["members"]]


def score_models(data, models, device, condition_order=None):
    raw, labels, _ = pack(data)
    prompts = [row["text"] for row in data.conditions.values()]
    if condition_order is not None:
        prompts = [prompts[i] for i in condition_order]
    scores = []
    for model, saved in models:
        waves = tensor_inputs(raw, saved["text_scaler"], device)
        waves["text"] = torch.as_tensor(encode(prompts, saved["tfidf_options"], saved["tfidf"]), device=device)
        scores.append(predict(model, (waves, labels, None), "text", saved["spec"]))
    return np.mean(scores, axis=0)


def shuffles(groups, count, seed):
    if len(groups) < 2 or max(groups.count(group) for group in set(groups)) > len(groups) // 2:
        raise ValueError("group-deranged shuffle has no feasible matching")
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    result = []
    for _ in range(100000):
        order = tuple(rng.permutation(len(groups)).tolist())
        if order not in result and not np.any(groups[list(order)] == groups):
            result.append(order)
            if len(result) == count:
                return result
    raise ValueError("could not draw required distinct group-deranged shuffles")


def prompt_pair_delta(rows, control, stats):
    others = {row["request_id"]: row for row in control}
    differences, groups = [], []
    for row in rows:
        if row["pair_count"]:
            other = others[row["request_id"]]
            differences.append((row["pair_correct"] - other["pair_correct"]) / row["pair_count"])
            groups.append(row["group_id"])
    return paired_bootstrap(differences, groups, stats["draws"], stats["seed"])


def shuffle(output, data, selected, haptic, statistics, device):
    output.mkdir()
    requests = list(data.conditions)
    groups = [row["group_id"] for row in data.conditions.values()]
    actual = score_models(data, selected, device)
    negative = score_models(data, haptic, device)
    kind = "ordering" if selected[0][1]["spec"]["loss"] == "rank" else "probability"
    actual_metrics, actual_rows = evaluate(data, score_map(data, actual), kind)
    negative_metrics, _ = evaluate(data, score_map(data, negative), "probability")
    mapping, candidates, results, choices, average = [], [], [], [], []
    for draw, order in enumerate(shuffles(groups, 10, statistics["seed"])):
        score = score_models(data, selected, device, order)
        control = score_models(data, haptic, device, order)
        if not np.array_equal(control, negative):
            raise ValueError("haptic-only scores changed under text shuffle")
        score_dict = score_map(data, score)
        metrics, rows = evaluate(data, score_dict, kind)
        average.append(rows)
        selected_changed = []
        rank_changes = []
        prediction_changes = []
        for i, (request, pool) in enumerate(data.pools.items()):
            replacement = requests[order[i]]
            mapping.append({"draw": draw, "request_id": request, "replacement_id": replacement,
                            "group_id": groups[i], "replacement_group_id": groups[order[i]],
                            "text": data.conditions[request]["text"], "replacement": data.conditions[replacement]["text"]})
            selected_changed.append(rows[i]["selected_candidate_id"] != actual_rows[i]["selected_candidate_id"])
            rank_changes.extend(np.sign(score[i, a] - score[i, b]) != np.sign(actual[i, a] - actual[i, b])
                                for a, b in combinations(range(len(pool)), 2))
            prediction_changes.extend(np.abs(score[i, :len(pool)] - actual[i, :len(pool)]))
            candidates.extend({"draw": draw, "request_id": request, "candidate_id": row["candidate_id"],
                               "group_id": groups[i], "ordinal": row["ordinal"], "score": score_dict[row["candidate_id"]],
                               "original_score": float(actual[i, j]), "negative_control_score": float(control[i, j]),
                               "label": data.labels[row["candidate_id"]]["label"]} for j, row in enumerate(pool))
        choices.extend({"draw": draw, **row} for row in rows)
        results.append({"draw": draw, "metrics": metrics, "selection_change_rate": float(np.mean(selected_changed)),
                        "relative_rank_change_rate": float(np.mean(rank_changes)),
                        "mean_absolute_score_change": float(np.mean(prediction_changes)),
                        "top1_delta": paired_text(rows, actual_rows, statistics),
                        "prompt_pair_macro_delta": prompt_pair_delta(rows, actual_rows, statistics)})
    averaged = [{**row, "top1": float(np.mean([draw[i]["top1"] for draw in average])),
                 "pair_correct": float(np.mean([draw[i]["pair_correct"] for draw in average]))}
                for i, row in enumerate(actual_rows)]
    write_rows(output / "mapping.jsonl", mapping)
    write_rows(output / "predictions.jsonl", candidates)
    write_rows(output / "choices.jsonl", choices)
    write_json(output / "metrics.json", {"unshuffled": actual_metrics, "haptic_only": negative_metrics,
               "haptic_only_exact_invariance": True, "shuffled": results,
               "mean_top1_delta": paired_text(averaged, actual_rows, statistics),
               "mean_prompt_pair_macro_delta": prompt_pair_delta(averaged, actual_rows, statistics),
               "mean_relative_rank_change_rate": float(np.mean([row["relative_rank_change_rate"] for row in results])),
               "mean_selection_change_rate": float(np.mean([row["selection_change_rate"] for row in results])),
               "mean_absolute_score_change": float(np.mean([row["mean_absolute_score_change"] for row in results]))})


def weighted_classification(labels, left, right, groups, stats):
    labels, left, right = map(np.asarray, (labels, left, right))
    unique, indices = np.unique(groups, return_inverse=True)
    draws = np.random.default_rng(stats["seed"]).integers(len(unique), size=(stats["draws"], len(unique)))
    metrics = {"auroc": roc_auc_score, "auprc": average_precision_score}
    estimates = {name: [] for name in metrics}
    for draw in draws:
        weights = np.bincount(draw, minlength=len(unique))[indices]
        if len(np.unique(labels[weights > 0])) == 2:
            for name, fn in metrics.items():
                estimates[name].append(fn(labels, left, sample_weight=weights) - fn(labels, right, sample_weight=weights))
    return {name: {"difference": float(fn(labels, left) - fn(labels, right)),
                   "ci95": np.quantile(estimates[name], [0.025, 0.975]).tolist(),
                   "valid_draws": len(estimates[name])} for name, fn in metrics.items()}


def comparisons(output, run, selected, baseline, stats):
    def load(name, task, kind):
        return read_rows(run / name / "ensemble" / f"{task}-{kind}.jsonl")
    text_ref = load("dual_bce", "text", "prompts")
    text_shared = load("shared", "text", "prompts")
    audio_ref = load("audio_independent", "audio", "prompts")
    audio_shared = load("shared", "audio", "prompts")
    shared_scores = load("shared", "audio", "predictions")
    audio_scores = load("audio_independent", "audio", "predictions")
    if [row["candidate_id"] for row in shared_scores] != [row["candidate_id"] for row in audio_scores]:
        raise ValueError("audio paired comparison identity mismatch")
    audio_result = {}
    for metric, rows in (
        ("regret", [(a["regret"] - b["regret"], a["group_id"]) for a, b in zip(audio_shared, audio_ref, strict=True)]),
        ("mae", [(abs(a["score"] - a["label"]) - abs(b["score"] - b["label"]), a["group_id"])
                 for a, b in zip(shared_scores, audio_scores, strict=True)]),
    ):
        delta, groups = zip(*rows)
        audio_result[metric] = paired_bootstrap(delta, groups, stats["draws"], stats["seed"])
    by_request = {}
    for a, b in zip(shared_scores, audio_scores, strict=True):
        by_request.setdefault(a["request_id"], []).append((a, b))
    delta, groups = [], []
    for rows in by_request.values():
        scores = []
        for a, b in combinations(rows, 2):
            label = a[0]["label"] - b[0]["label"]
            if abs(label) >= 5 and a[0]["canonical_sha256"] != b[0]["canonical_sha256"]:
                sign = np.sign(label)
                wins = [0.5 if a[i]["score"] == b[i]["score"] else
                        float(np.sign(a[i]["score"] - b[i]["score"]) == sign) for i in range(2)]
                scores.append(wins[0] - wins[1])
        if scores:
            delta.append(float(np.mean(scores)))
            groups.append(rows[0][0]["group_id"])
    audio_result["pair_macro_at_5"] = paired_bootstrap(delta, groups, stats["draws"], stats["seed"])
    left = load("shared", "text", "predictions")
    right = {row["candidate_id"]: row for row in load("dual_bce", "text", "predictions")}
    known = [row for row in left if row["label"] is not None]
    text_result = {"top1": paired_text(text_shared, text_ref, stats),
                   "pair_macro": prompt_pair_delta(text_shared, text_ref, stats),
                   **weighted_classification([r["label"] for r in known], [r["score"] for r in known],
                     [right[r["candidate_id"]]["score"] for r in known], [r["group_id"] for r in known], stats)}
    named = {"shared": text_result["top1"]}
    for a, b in (("transfer_frozen", "dual_bce"), ("transfer_finetune", "dual_bce"),
                 ("dual_joint03", "dual_bce"), ("dual_joint10", "dual_bce"),
                 ("dual_rank", "dual_bce"), ("dual_bce", "haptic_only"),
                 ("no_amplitude", "dual_joint03"), ("rms", "dual_joint03"), ("duration", "dual_bce")):
        named[f"{a}_minus_{b}"] = paired_text(load(a, "text", "prompts"), load(b, "text", "prompts"), stats)
    baseline_metrics = read(baseline / "validation" / "summary.json")
    control = min((name for name in baseline_metrics if name != "human_oracle"),
                  key=lambda name: (*text_key(baseline_metrics[name]), name))
    rows = [row for row in read_rows(baseline / "validation" / "prompt-results.jsonl") if row["method"] == control]
    named["selected_minus_control"] = paired_text(load(selected, "text", "prompts"), rows, stats)
    write_json(output / "paired.json", {"text": text_result, "audio": audio_result, "top1_comparisons": named,
                                        "traditional_control": control, "traditional_metrics": baseline_metrics})
    return control, baseline_metrics


def run(args):
    settings(args.device)
    args.output.mkdir(parents=True)
    config = read(args.run / "config.json")
    summary = read(args.run / "summary.json")
    selected = read(args.run / "run.json")["selected_from_executed"]
    if set(config["experiments"]) != set(summary):
        raise ValueError("diagnostics require the complete preregistered matrix")
    params = Namespace(frozen=Path("data/splits/phase1"), raw_root=Path("data/raw"),
                       split_lock=Path("configs/data/phase1-lock.json"), cache=Path("cache/phase6"))
    replays = {split: load_replay(params.frozen, split, params.split_lock) for split in DEVELOPMENT}
    verify_disjoint(*replays.values())
    data = [text_data(params, replays[split], split, config["features"], ["original"])["original"]
            for split in DEVELOPMENT]
    shuffle(args.output / "shuffle", data[1], load_models(args.run, selected, summary, args.device),
            load_models(args.run, "haptic_only", summary, args.device), config["statistics"], args.device)
    control, _ = comparisons(args.output, args.run, selected, args.baseline, config["statistics"])
    generators = sorted({row["generator_id"] for pool in data[0].pools.values() for row in pool})
    spec = config["experiments"][selected]
    results = {}
    for index, seen in enumerate(generators):
        unseen = next(generator for generator in generators if generator != seen)
        a, b = [split.filter_generator(seen) for split in data]
        tensors, scaler, fit, diagnostics = prepare_text(a, b, config, params.cache / "tfidf", args.device)
        artifacts = {"text_scaler": scaler, "tfidf": fit}
        target = args.output / "holdout" / str(index)
        _, member = train_member(f"seen-{seen}", spec, 11, {"text": tensors}, {"text": b}, artifacts,
                                config, target, args.device, None)
        model = load_checkpoint(target / "best.pt", member["checkpoint_sha256"], args.device)
        write_json(target / "text-inputs.json", diagnostics)
        results[seen] = {"withheld_generator": unseen, "train_prompts": len(a.pools),
                         "train_candidates": len(a.labels), "seen_validation_prompts": len(b.pools),
                         "seen_validation_candidates": len(b.labels)}
        for name, val in (("seen", b), ("unseen", data[1].filter_generator(unseen)), ("full", data[1])):
            results[seen][name] = publish(target / name, "text", val,
                                          score_models(val, [model], args.device), spec)
    write_json(args.output / "holdout.json", results)
    from .formal import write_freeze
    write_freeze(args.output, args.run, args.baseline, summary, selected, control, config)

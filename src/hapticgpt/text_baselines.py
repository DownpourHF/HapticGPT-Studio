"""Run fixed Phase 5 text baselines on frozen uservoted development data."""

import importlib.metadata
import json
import platform
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .audio_reward.features import CACHE_VERSION, PREPROCESS, STATS, describe
from .datasets import sha_file, write_json, write_rows
from .pipeline import _source_commit
from .signals import CANONICAL_RATE
from .text_metrics import evaluate, group_bootstrap
from .text_replay import (
    DEVELOPMENT, adjudicate, collapse, load_replay, load_votes, pairs,
    validate_annotation, validate_wave, verify_disjoint,
)

EXPECTED = {"train": (226, 204, 2260), "validation": (49, 49, 481)}


def prepare(split, replay, args, features, pair_limit):
    identity, snapshot, conditions, raw_pools = replay
    votes = load_votes(args.frozen, split, args.split_lock, raw_pools)
    pools = {request: collapse(rows) for request, rows in raw_pools.items()}
    ordered = [row for pool in pools.values() for row in pool]
    labels = adjudicate(ordered, votes)
    annotation_rows, annotations, feature_rows, wave_features, pair_rows = [], [], {}, {}, []
    durations, formats, pool_sizes, generator_votes, batch_sizes = (Counter() for _ in range(5))
    batch_owners = {}
    for request, rows in raw_pools.items():
        condition = conditions[request]
        for row in rows:
            wave = validate_wave(args.raw_root, snapshot, row)
            candidate = row["candidate_id"]
            vote = votes[candidate]
            validate_annotation(args.raw_root, snapshot, condition, row, vote)
            batch = row.get("verified_session")
            if batch:
                owner = batch_owners.setdefault(batch, request)
                if owner != request:
                    raise ValueError(f"verified batch matches multiple original prompts: {batch}")
                batch_sizes[batch] += 1
            generator_votes[(row["generator_id"] or "<missing>", vote)] += 1
            durations[str(wave.n_samples / CANONICAL_RATE)] += 1
            formats[f"{row['original_sr_hz']}/{row['original_channels']}/{row['original_encoding']}"] += 1
            if row["canonical_sha256"] not in wave_features:
                wave_features[row["canonical_sha256"]] = describe(wave.samples, CANONICAL_RATE, "haptic", features).stats
            annotations.append({key: row.get(key) for key in (
                "candidate_id", "request_id", "group_id", "ordinal", "annotation_relpath", "relative_wav_path",
                "prompt_variant", "verified_session", "generator_id", "canonical_sha256", "raw_sha256", "n_samples"
            )} | {"original_vote": vote})
        pool = pools[request]
        pool_sizes[len(rows)] += 1
        for row in pool:
            candidate = row["candidate_id"]
            feature_rows[candidate] = wave_features[row["canonical_sha256"]]
            annotation_rows.append({key: row.get(key) for key in (
                "candidate_id", "request_id", "group_id", "ordinal", "generator_id", "canonical_sha256",
                "source_candidate_ids", "source_generator_ids", "verified_session"
            )} | labels[candidate])
        comparisons = pairs(pool, labels)
        limited = comparisons
        if split == "train" and len(comparisons) > pair_limit:
            indexes = np.linspace(0, len(comparisons) - 1, pair_limit, dtype=int)
            limited = [comparisons[index] for index in indexes]
        same_generator = set(pairs(pool, labels, same_generator=True))
        pair_rows.extend({"request_id": request, "group_id": condition["group_id"], "positive": pos, "negative": neg,
                          "same_generator": (pos, neg) in same_generator}
                         for pos, neg in limited)

    observed = len(conditions), len({row["group_id"] for row in conditions.values()}), len(votes)
    if observed != EXPECTED[split]:
        raise ValueError(f"{split} frozen membership {observed} != {EXPECTED[split]}")
    metrics, per_prompt = evaluate(conditions, pools, labels, None, "uniform")
    metrics.update(original_candidates=len(votes), original_positive=sum(vote == 1 for vote in votes.values()),
                   original_negative=sum(vote == -1 for vote in votes.values()),
                   unique_canonical_across_prompts=len(wave_features), collapsed_duplicate_rows=len(votes) - len(ordered),
                   duplicate_canonical_pools=sum(len(pools[key]) != len(rows) for key, rows in raw_pools.items()),
                   uncertain_candidates=sum(row["label"] is None for row in annotation_rows),
                   verified_batches=len(batch_sizes), batch_size_histogram=dict(Counter(batch_sizes.values())),
                   unverified_batch_rows=len(annotations) - sum(batch_sizes.values()),
                   raw_pool_size_histogram=dict(pool_sizes),
                   evaluation_pool_size_histogram=dict(Counter(map(len, pools.values()))),
                   selected_pair_count=len(pair_rows), raw_duration_s_histogram=dict(durations),
                   raw_wave_format_histogram=dict(formats),
                   original_generator_votes=[{"generator": model, "vote": vote, "count": n}
                                             for (model, vote), n in sorted(generator_votes.items())])
    path = args.output / split
    path.mkdir()
    write_rows(path / "conditions.jsonl", conditions.values())
    write_rows(path / "source-votes.jsonl", annotations)
    write_rows(path / "evaluation-labels.jsonl", annotation_rows)
    write_rows(path / "pairs.jsonl", pair_rows)
    write_rows(path / "pool-audit.jsonl", per_prompt)
    write_json(path / "audit.json", metrics)
    return conditions, pools, labels, ordered, feature_rows


def predict(train, validation, config):
    tc, _, tl, tr, tf = train
    vc, vr, vf = validation
    valid = [row for row in tr if tl[row["candidate_id"]]["label"] is not None]
    y = [tl[row["candidate_id"]]["label"] for row in valid]
    global_prior = float(np.mean(y))
    model_counts = Counter(row["generator_id"] for row in valid if row["generator_id"])
    model_pos = Counter(row["generator_id"] for row, label in zip(valid, y) if label and row["generator_id"])
    priors = {name: model_pos[name] / n for name, n in model_counts.items()}
    scores = {
        "global_positive_prior": np.full(len(vr), global_prior),
        "generator_positive_prior": [priors.get(row["generator_id"], global_prior) for row in vr],
    }
    scaler = StandardScaler()
    train_haptic = scaler.fit_transform([tf[row["candidate_id"]] for row in valid])
    val_haptic = scaler.transform([vf[row["candidate_id"]] for row in vr])
    text_options = {**config["tfidf"], "ngram_range": tuple(config["tfidf"]["ngram_range"])}
    vectorizer = TfidfVectorizer(**text_options)
    vectorizer.fit([row["text"] for row in tc.values()])
    train_text = vectorizer.transform([tc[row["request_id"]]["text"] for row in valid])
    val_text = vectorizer.transform([vc[row["request_id"]]["text"] for row in vr])
    representations = {
        "haptic_only_logistic": (train_haptic, val_haptic),
        "text_only_logistic": (train_text, val_text),
        "text_haptic_logistic": (sparse.hstack([train_text, train_haptic], format="csr"),
                                sparse.hstack([val_text, val_haptic], format="csr")),
    }
    fit = {"global_training_prior": global_prior, "generator_training_prior": priors,
           "generator_training_labeled_counts": dict(model_counts), "training_labeled": len(valid),
           "training_unique_prompts_for_idf": len(tc), "vocabulary": vectorizer.get_feature_names_out().tolist(),
           "idf": vectorizer.idf_.tolist(), "haptic_columns": STATS, "haptic_mean": scaler.mean_.tolist(),
           "haptic_scale": scaler.scale_.tolist(), "models": {}}
    for name, (x, v) in representations.items():
        model = LogisticRegression(**config["logistic"]).fit(x, y)
        if int(model.n_iter_[0]) >= config["logistic"]["max_iter"]:
            raise ValueError(f"{name} reached the fixed iteration limit")
        scores[name] = model.predict_proba(v)[:, 1]
        fit["models"][name] = {"iterations": int(model.n_iter_[0]), "coef": model.coef_[0].tolist(),
                               "intercept": float(model.intercept_[0])}
    return {method: {row["candidate_id"]: float(score) for row, score in zip(vr, values, strict=True)}
            for method, values in scores.items()}, fit


def run(args):
    config = json.loads(args.config.read_bytes())
    replay = {split: load_replay(args.frozen, split, args.split_lock) for split in DEVELOPMENT}
    isolation = verify_disjoint(replay["train"], replay["validation"])
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_bytes(args.config.read_bytes())
    prepared = {split: prepare(split, replay[split], args, config["features"], config["pair_limit_train"])
                for split in DEVELOPMENT}
    conditions, pools, labels, ordered, features = prepared["validation"]
    predictions, fit = predict(prepared["train"], (conditions, ordered, features), config)
    write_json(args.output / "training-fit.json", fit)
    write_rows(args.output / "validation" / "predictions.jsonl", [
        {"candidate_id": row["candidate_id"], "request_id": row["request_id"], "group_id": row["group_id"],
         "ordinal": row["ordinal"], "generator_id": row["generator_id"], "method": method,
         "probability": scores[row["candidate_id"]]}
        for method, scores in predictions.items() for row in ordered
    ])
    policies = {"uniform_random": "uniform", **dict.fromkeys(predictions, "rank"), "human_oracle": "oracle"}
    results, per_prompt = {}, {}
    for method, policy in policies.items():
        results[method], per_prompt[method] = evaluate(conditions, pools, labels, predictions.get(method), policy)
    write_rows(args.output / "validation" / "prompt-results.jsonl", [
        {"method": method, **row} for method, rows in per_prompt.items() for row in rows
    ])
    write_json(args.output / "validation" / "summary.json", results)
    statistics = config["statistics"]
    write_json(args.output / "validation" / "bootstrap.json", {
        method: {"top1": group_bootstrap(rows, **statistics),
                 "vs_uniform": group_bootstrap(rows, per_prompt["uniform_random"], **statistics)}
        for method, rows in per_prompt.items()
    })
    root = Path(__file__).resolve().parents[2]
    commit = _source_commit()
    git_status = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True) if commit else None
    write_json(args.output / "run.json", {**replay["train"][0], "dataset": replay["train"][1],
               "status": "complete", "git_commit": commit, "git_status_porcelain": git_status,
               "config_sha256": sha_file(args.config), "config": config,
               "isolation": isolation, "read_partitions": DEVELOPMENT,
               "fit_partition": "train", "evaluated_partition": "validation",
               "feature_cache_version": CACHE_VERSION, "feature_preprocessing": PREPROCESS,
               "feature_columns": STATS, "persistent_feature_cache": False,
               "environment": {"python": platform.python_version(), **{
                   name: importlib.metadata.version(name) for name in
                   ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl")
               }}})

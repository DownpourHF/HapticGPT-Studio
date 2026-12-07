"""Frozen text development reader and deterministic waveform/text inputs."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ..audio_reward.features import AMPLITUDE_COLUMNS, CACHE_VERSION, describe
from ..datasets import sha_file, write_json
from ..signals import CANONICAL_RATE
from ..text_replay import adjudicate, collapse, load_votes, pairs, validate_annotation, validate_wave


VERSION = sha_file(Path(__file__))


@dataclass
class TextData:
    conditions: dict
    pools: dict
    labels: dict
    blocks: dict

    def filter_generator(self, generator):
        pools = {request: [row for row in pool if row["generator_id"] == generator]
                 for request, pool in self.pools.items()}
        pools = {request: rows for request, rows in pools.items() if rows}
        ids = {row["candidate_id"] for rows in pools.values() for row in rows}
        return TextData({key: self.conditions[key] for key in pools}, pools,
                        {key: self.labels[key] for key in ids}, {key: self.blocks[key] for key in ids})


def signal_features(wave, settings, profile):
    samples = np.asarray(wave.samples)
    if profile == "rms":
        samples = samples * (0.1 / np.sqrt(np.mean(samples ** 2, dtype=np.float64)))
    result = describe(samples, CANONICAL_RATE, "haptic", settings)
    stats = result.stats
    if profile == "no_amplitude":
        stats = np.delete(stats, AMPLITUDE_COLUMNS)
    if profile == "duration":
        active = np.flatnonzero(result.envelope >= settings["silence_rms"])
        onset = np.flatnonzero(result.onset > max(result.onset) / 2)
        frame_s = settings["frame_ms"] / 1000
        stats = np.r_[stats, np.float32(len(samples) / CANONICAL_RATE),
                      np.float32((active[-1] - active[0] + 1) * frame_s if active.size else 0),
                      np.float32(np.median(np.diff(onset)) * frame_s if onset.size > 1 else 0)]
    return result.spectrum, stats


def text_data(args, replay, split, settings, profiles):
    _, snapshot, conditions, raw = replay
    votes = load_votes(args.frozen, split, args.split_lock, raw)
    pools = {key: collapse(pool) for key, pool in raw.items()}
    labels = adjudicate([row for pool in pools.values() for row in pool], votes)
    result = {profile: {} for profile in profiles}
    for request, pool in raw.items():
        for row in pool:
            candidate = row["candidate_id"]
            validate_annotation(args.raw_root, snapshot, conditions[request], row, votes[candidate])
            wave = validate_wave(args.raw_root, snapshot, row)
            if candidate not in labels:
                continue
            for profile in profiles:
                key = json.dumps([VERSION, CACHE_VERSION, np.__version__, settings, profile,
                                  request, row["canonical_sha256"]], sort_keys=True)
                path = args.cache / "text" / (sha256(key.encode()).hexdigest() + ".npz")
                if path.is_file():
                    with np.load(path, allow_pickle=False) as cached:
                        if cached["key"].item() != key:
                            raise ValueError(f"wave feature cache identity mismatch: {path}")
                        block = cached["spectrum"], cached["stats"]
                else:
                    block = signal_features(wave, settings, profile)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    # A single data loader writes this cache. Publish only complete records.
                    temporary = path.with_suffix(".tmp.npz")
                    np.savez_compressed(temporary, key=key, spectrum=block[0], stats=block[1])
                    temporary.replace(path)
                if any(not np.isfinite(values).all() for values in block):
                    raise ValueError(f"invalid cached feature: {candidate}")
                result[profile][candidate] = block
    return {profile: TextData(conditions, pools, labels, blocks) for profile, blocks in result.items()}


def vectorizer(options, fit=None):
    options = {**options, "ngram_range": tuple(options["ngram_range"])}
    if fit is None:
        return TfidfVectorizer(**options)
    encoder = TfidfVectorizer(**options, vocabulary={key: i for i, key in enumerate(fit["vocabulary"])})
    encoder.idf_ = np.asarray(fit["idf"])
    return encoder


def encode(prompts, options, fit, cache=None):
    encoder = vectorizer(options, fit)
    identity = json.dumps([VERSION, options, fit, prompts], sort_keys=True)
    path = cache / (sha256(identity.encode()).hexdigest() + ".npz") if cache else None
    if path is not None and path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if saved["identity"].item() != identity or not np.isfinite(saved["values"]).all():
                raise ValueError(f"invalid text feature cache: {path}")
            return saved["values"]
    values = encoder.transform(prompts).toarray().astype(np.float32)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, identity=identity, values=values)
        temporary.replace(path)
    return values


def fit_text(data, options):
    prompts = [row["text"] for row in data.conditions.values()]
    encoder = vectorizer(options).fit(prompts)
    return {"vocabulary": encoder.get_feature_names_out().tolist(), "idf": encoder.idf_.tolist()}


def text_diagnostics(data, fit, options, values):
    prompts = [row["text"] for row in data.conditions.values()]
    encoder = vectorizer(options, fit)
    tokens = [term for prompt in prompts for term in encoder.build_analyzer()(prompt)]
    known = set(fit["vocabulary"])
    return {"vocabulary_size": len(known), "ngram_occurrences": len(tokens),
            "oov_occurrences": sum(token not in known for token in tokens),
            "zero_vectors": int(np.count_nonzero(~values.any(axis=1))),
            "prompt_chars": [len(prompt) for prompt in prompts],
            "prompt_words": [len(prompt.split()) for prompt in prompts]}


def pack(data, pair_limit=None, pair_seed=2026):
    requests = list(data.pools)
    width = max(map(len, data.pools.values()))
    shape = (len(requests), width)
    first = next(iter(data.blocks.values()))
    x = {key: np.zeros((*shape, *value.shape), dtype=np.float32)
         for key, value in zip(("haptic_spectrum", "haptic_stats"), first)}
    labels = np.full(shape, -1, dtype=np.float32)
    selected_pairs = []
    rng = np.random.default_rng(pair_seed)
    for i, pool in enumerate(data.pools.values()):
        index = {row["candidate_id"]: j for j, row in enumerate(pool)}
        for cid, j in index.items():
            label = data.labels[cid]["label"]
            if label is not None:
                labels[i, j] = label
            x["haptic_spectrum"][i, j], x["haptic_stats"][i, j] = data.blocks[cid]
        options = pairs(pool, data.labels)
        if pair_limit is not None and len(options) > pair_limit:
            options = [options[k] for k in sorted(rng.choice(len(options), pair_limit, replace=False))]
        selected_pairs.append([(index[pos], index[neg]) for pos, neg in options])
    indices = np.full((len(requests), max(1, max(map(len, selected_pairs))), 2), -1, dtype=np.int64)
    for i, matches in enumerate(selected_pairs):
        if matches:
            indices[i, :len(matches)] = matches
    return x, labels, indices


def score_map(data, scores):
    return {row["candidate_id"]: float(scores[i, j])
            for i, pool in enumerate(data.pools.values()) for j, row in enumerate(pool)}

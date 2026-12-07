"""Versioned text retrieval and measurable, configurable waveform similarity."""

import math
import re
from dataclasses import dataclass, field, fields
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from hapticgpt.signals import Waveform

from .embeddings import TextEncoder
from .understanding import SignalProperties, _signal_vector

TEXT_VERSION = "phase13b-text-ranking-v2"
PHYSICAL_VERSION = "phase8b-physical-v1"
MODES = ("overall", "rhythm", "frequency", "envelope", "phase8a")
METHODS = ("tfidf", "lexical", "embedding", "hybrid")

# A finite domain vocabulary aids offline EN/ZH queries and provides auditable
# corroboration of neural search. Phrases are matched longest-first.
CONCEPTS = {
    "impact": ("impact", "collision", "strike", "smack", "hit", "撞击", "碰撞", "冲击", "重击"),
    "sharp": ("sharp", "crisp", "snappy", "尖锐", "短促"),
    "short": ("short", "brief", "quick", "短促", "短暂", "短"),
    "heavy": ("heavy", "strong", "powerful", "重击", "强烈"),
    "rumble": ("rumble", "rumbling", "low rumbling", "轰鸣", "低频震动", "低频振动"),
    "heartbeat": ("heartbeat", "heart beat", "cardiac", "lub dub", "心跳", "心搏"),
    "pair": ("double", "paired", "pair", "two", "双重", "双", "两下", "两次"),
    "pulse": ("pulse", "pulses", "burst", "bursts", "thump", "tap", "taps", "脉冲", "敲击"),
    "steady": ("steady", "continuous", "constant", "sustained", "持续", "稳定"),
    "motor": ("motor", "engine", "motor-like", "发动车", "发动机", "引擎", "马达", "电机"),
    "start": ("startup", "start up", "starting", "ignition", "启动", "点火"),
    "race": ("racing", "race car", "racecar", "sports car", "赛车"),
    "accelerate": ("acceleration", "accelerating", "revs", "revving", "speeds up", "加速", "转速上升"),
    "decelerate": ("deceleration", "slows down", "减速"),
    "increasing": ("increasing intensity", "amplitude grows", "grows stronger", "crescendo", "gets stronger",
                   "builds in intensity", "amplitude envelope increasing", "渐强", "逐渐增强", "强度增加"),
    "decreasing": ("decreasing intensity", "amplitude falls", "fade out", "fades away", "gets weaker",
                   "amplitude envelope decreasing", "渐弱", "逐渐减弱", "强度降低", "衰减"),
    "warning": ("warning", "alert", "alarm", "报警", "警告", "警报"),
    "notification": ("notification", "notice", "prompt buzz", "提示", "通知"),
    "rough": ("rough", "roughness", "gritty", "grainy", "coarse", "粗糙", "颗粒", "砂砾"),
    "texture": ("texture", "textured", "材质", "纹理", "质感"),
    "charge": ("charging", "charge", "power up", "蓄力", "充能", "充电"),
    "scifi": ("sci-fi", "science fiction", "futuristic", "科幻"),
    "laser": ("laser", "激光"),
    "rhythm": ("rhythm", "rhythmic", "repetition", "repeated", "节奏", "周期", "重复"),
    "irregular": ("irregular", "uneven", "syncopated", "不规则", "不均匀", "切分"),
    "regular": ("regular", "evenly spaced", "metronome", "等间隔", "规律", "节拍器"),
    "lowfreq": ("low frequency", "low-frequency", "低频"),
    "highfreq": ("high frequency", "high-frequency", "高频"),
    "risingfreq": ("rising frequency", "frequency rises", "rises in pitch", "sweeping upward",
                   "频率上升", "主频随时间升高"),
    "fallingfreq": ("falling frequency", "frequency falls", "falls in pitch", "频率下降", "主频随时间降低"),
    "soft": ("soft", "gentle", "柔和", "轻柔"),
    "nature": ("nature", "rain", "water", "自然", "雨滴", "水滴"),
    "mechanical": ("industrial", "mechanical", "ratchet", "机械", "工业", "棘轮"),
    "spatial": ("spatial", "stereo", "pan", "空间", "左右", "声像"),
}
_ALIAS_TO_CONCEPT = {alias: concept for concept, aliases in CONCEPTS.items() for alias in aliases}
_ALIAS_PATTERNS = {
    alias: re.compile(rf"(?<![a-z]){re.escape(alias)}(?![a-z])")
    for alias in _ALIAS_TO_CONCEPT if alias.isascii()
}
_ZH = sorted((alias for alias in _ALIAS_TO_CONCEPT if not alias.isascii()), key=len, reverse=True)


def concepts(text: str) -> set[str]:
    value = text.casefold()
    output = {_ALIAS_TO_CONCEPT[alias] for alias, pattern in _ALIAS_PATTERNS.items() if pattern.search(value)}
    for alias in _ZH:
        if alias in value:
            output.add(_ALIAS_TO_CONCEPT[alias])
            value = value.replace(alias, " ")
    return output


def _cjk_parts(run):
    return [run[i:i+2] for i in range(max(1,len(run)-1))]


def _text_tokens(text):
    return re.sub(r"[\u3400-\u9fff]+", lambda part: " " + " ".join(_cjk_parts(part[0])) + " ", text.casefold())


def _terms(text: str) -> set[str]:
    generic = {"vibration", "vibrations", "haptic", "signal", "like"}
    english = set(re.findall(r"\b[a-z][a-z0-9-]*\b", text.casefold())) - ENGLISH_STOP_WORDS - generic
    chinese = {part for run in re.findall(r"[\u3400-\u9fff]+", text) for part in _cjk_parts(run)}
    return english | chinese


def _concept_score(left: set[str], right: set[str]) -> float:
    return len(left & right) / len(left) if left else 0.0


def _asset_text(asset: dict) -> tuple[str, list[str]]:
    authored = " ".join([asset["name"], asset["category"], asset["description"], " ".join(asset["tags"])]).strip()
    primary = authored if asset["description"] or asset["tags"] else (
        f"{authored} {asset['measured_description']['en']}")
    captions = sorted({entry["text"].strip() for entry in asset["descriptions"]
                       if entry["source"] == "human_caption" and entry["text"].strip()})
    return primary, captions


@dataclass(frozen=True)
class SearchPolicy:
    lexical_floor: float = .13
    lexical_warning: float = .27
    embedding_floor: float = .38
    embedding_unanchored_floor: float = .53
    hybrid_floor: float = .25
    hybrid_weights: tuple[float, float, float] = (.40, .40, .20)
    feature_weights: dict[str, float] = field(default_factory=lambda: {
        "duration": .16, "rhythm": .27, "frequency": .36, "envelope": .21,
    })

    def __post_init__(self):
        thresholds = (self.lexical_floor, self.lexical_warning, self.embedding_floor,
                      self.embedding_unanchored_floor, self.hybrid_floor)
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in thresholds):
            raise ValueError("search thresholds must be finite and in [0, 1]")
        if set(self.feature_weights) != {"duration", "rhythm", "frequency", "envelope"}:
            raise ValueError("physical weights require duration, rhythm, frequency and envelope")
        if len(self.hybrid_weights) != 3:
            raise ValueError("hybrid weights require lexical, embedding and concepts")
        for weights in (self.feature_weights.values(), self.hybrid_weights):
            if any(not math.isfinite(value) or value < 0 for value in weights) or not math.isclose(sum(weights), 1):
                raise ValueError("ranking weights must be finite, nonnegative and sum to one")


class TextIndex:
    def __init__(self, assets: list[dict], encoder: TextEncoder | None, policy: SearchPolicy):
        self.policy, self.encoder = policy, encoder
        self.entries = [_asset_text(asset) for asset in assets]
        self.concept_sets = [concepts(doc) for doc, _ in self.entries]
        self.primary_terms = [_terms(doc) for doc, _ in self.entries]
        self.caption_groups = []
        docs = []
        for primary, captions in self.entries:
            start = len(docs)
            docs.extend([primary, *captions])
            self.caption_groups.append((start, len(docs)))
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True,
                                          preprocessor=_text_tokens)
        self.lexical = None
        if docs and any(self.vectorizer.build_analyzer()(doc) for doc in docs):
            self.lexical = self.vectorizer.fit_transform(docs)
        self.embeddings = encoder.encode(docs) if docs and encoder else None
        if self.embeddings is not None and (self.embeddings.ndim != 2 or self.embeddings.shape[0] != len(docs)
                                            or not np.isfinite(self.embeddings).all()):
            raise ValueError("text encoder returned invalid document vectors")

    @property
    def cache_bytes(self) -> dict:
        matrix = self.lexical
        return {"tfidf_bytes": matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes if matrix is not None else 0,
                "embedding_bytes": self.embeddings.nbytes if self.embeddings is not None else 0}

    @staticmethod
    def _aggregate(values: np.ndarray, start: int, end: int) -> float:
        # Equal weighting within unique captions and a fixed caption-source weight.
        return float(.75 * values[start] + .25 * values[start + 1:end].mean()) if end > start + 1 else float(values[start])

    def score(self, text: str, method: str) -> list[tuple[float, dict, bool]]:
        if method not in METHODS:
            raise ValueError(f"unknown text search method: {method}")
        if method in {"embedding", "hybrid"} and self.encoder is None:
            raise ValueError("embedding/hybrid search requires an explicitly configured text encoder")
        policy = self.policy
        count = self.caption_groups[-1][1] if self.caption_groups else 0
        query_concepts = concepts(text)
        query_terms = _terms(text)
        lexical = np.zeros(count)
        if self.lexical is not None:
            lexical = (self.lexical @ self.vectorizer.transform([text]).T).toarray()[:, 0]
        embedding = np.zeros(count)
        if self.embeddings is not None and method in {"embedding", "hybrid"}:
            query_vectors = self.encoder.encode([text])
            if query_vectors.shape != (1, self.embeddings.shape[1]) or not np.isfinite(query_vectors).all():
                raise ValueError("text encoder returned an invalid query vector")
            embedding = self.embeddings @ query_vectors[0]
        scores = []
        for (start, end), known_concepts, primary_terms in zip(self.caption_groups, self.concept_sets, self.primary_terms):
            lex = self._aggregate(lexical, start, end)
            emb = self._aggregate(embedding, start, end)
            concept = _concept_score(query_concepts, known_concepts)
            anchored = lex >= policy.lexical_floor or concept > 0
            supported = (len(query_terms) <= 2 or len(query_terms & primary_terms) >= 2
                         or len(query_concepts & known_concepts) >= 2)
            strong = lex >= policy.lexical_warning or concept >= .65
            score = lex
            passed = lex >= policy.lexical_floor
            if method == "lexical":
                score = .72 * lex + .28 * concept
                passed = score >= policy.lexical_floor and anchored and (supported or end > start + 1)
            if method == "embedding":
                score = emb
                passed = emb >= (policy.embedding_floor if anchored else policy.embedding_unanchored_floor)
            if method == "hybrid":
                a, b, c = policy.hybrid_weights
                score = a * lex + b * max(emb, 0) + c * concept
                passed = score >= policy.hybrid_floor and (
                    anchored and (supported or emb >= policy.embedding_floor)
                    or emb >= policy.embedding_unanchored_floor)
            scores.append((float(score), {"word_tfidf_cosine": lex, "concept_coverage": concept,
                                         "text_embedding_cosine": emb if method in {"embedding", "hybrid"} else None,
                                         "context_supported": supported, "accepted": bool(passed)}, not strong and emb < .58))
        return scores


class HapticEncoder(Protocol):
    version: str
    requires_waveform: bool

    def encode(self, measured: dict, waveform: Waveform | None = None) -> dict[str, np.ndarray]: ...


class PhysicalEncoder:
    version = PHYSICAL_VERSION
    requires_waveform = False

    def encode(self, measured: dict, waveform: Waveform | None = None) -> dict[str, np.ndarray]:
        duration = measured["duration_s"]
        period = measured["rhythm"]["period_s"]
        frequency = measured["dominant_hz"] or 0
        centroid = measured["centroid_hz"] or 0
        phases = measured["phases"]
        trajectory = math.log1p(phases[-1]["dominant_hz"] or 0) - math.log1p(phases[0]["dominant_hz"] or 0)
        envelope = np.array(measured["envelope_rms"])
        envelope = np.interp(np.linspace(0, len(envelope) - 1, 16), np.arange(len(envelope)), envelope)
        envelope /= max(float(envelope.max()), 1e-9)
        return {
            "duration": np.asarray([min(math.log1p(duration) / math.log1p(12), 1)]),
            "rhythm": np.asarray([
                measured["quiet_fraction"], min(len(measured["events"]) / max(duration, .25) / 8, 1),
                min(period / 2, 1) if period is not None else 0,
                measured["rhythm"]["autocorrelation"] or 0,
                min(measured["rhythm"]["interval_cv"] or 0, 1),
                min(math.log1p(measured["envelope_peaks"]) / math.log1p(50), 1),
            ]),
            "frequency": np.asarray([
                math.log1p(frequency) / math.log1p(4000), math.log1p(centroid) / math.log1p(4000),
                trajectory / math.log1p(4000), *np.sqrt(np.maximum(measured["band_energy_fraction"], 0)),
            ]),
            "envelope": np.r_[envelope, {"decreasing": 0, "steady": .5, "increasing": 1}[measured["envelope_trend"]]],
        }


def legacy_vector(measured: dict) -> np.ndarray:
    return _signal_vector(SignalProperties(**{item.name: measured[item.name] for item in fields(SignalProperties)}))


def physical_score(query: dict, target: dict, mode: str, weights: dict) -> tuple[float, dict]:
    if mode not in MODES[:-1]:
        raise ValueError(f"unknown physical similarity mode: {mode}")
    distances = {key: float(np.linalg.norm(query[key] - target[key]) / np.sqrt(query[key].size))
                 for key in weights}
    distance = distances[mode] if mode != "overall" else sum(weights[key] * value for key, value in distances.items())
    return 1 / (1 + distance), distances

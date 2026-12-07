"""Stable V3 Python service shared by the JSON CLI and future Agent/UI."""

import math
import re
import sqlite3
from functools import wraps
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np

from hapticgpt.signals import Waveform

from .analysis import Describer, MeasurementDescriber, analyze, spectrum_preview, waveform_preview
from .embeddings import TextEncoder
from .ingest import ResamplingOvershoot, inspect_wave
from .library import SOURCES, LibraryStore
from .retrieval import (METHODS, MODES, TEXT_VERSION, HapticEncoder, PhysicalEncoder,
                        SearchPolicy, TextIndex, concepts, legacy_vector, physical_score)

WaveInput = Path | Waveform | str
_NUMERIC = re.compile(
    r"(?P<bound>under|below|less than|over|above|more than|at least|at most|至少|至多|小于|大于)?\s*"
    r"(?P<value>\d{1,6}(?:\.\d{1,6})?)\s*"
    r"(?P<unit>milliseconds?|ms\b|毫秒|seconds?|sec\b|s\b|秒|hz\b|赫兹)", re.IGNORECASE,
)


def endpoint(method):
    """Translate operation results and expected errors to a stable JSON envelope."""
    @wraps(method)
    def call(self, *args, request_id=None, **kwargs):
        started = perf_counter()
        envelope = {"schema_version": 1, "status": "ok", "request_id": request_id or uuid4().hex,
                    "actual_method": method.__name__, "result": None, "asset_ids": [], "scores": [],
                    "score_type": None, "measured_properties": None, "provenance": {}, "warnings": []}
        try:
            envelope.update(method(self, *args, **kwargs))
        except (OSError, KeyError, TypeError, ValueError, sqlite3.Error) as error:
            status = "invalid_input"
            if isinstance(error, ResamplingOvershoot):
                status = "resampling_overshoot"
            elif isinstance(error, (KeyError, FileNotFoundError)):
                status = "not_found"
            elif isinstance(error, PermissionError):
                status = "protected"
            elif isinstance(error, FileExistsError):
                status = "conflict"
            elif isinstance(error, (OSError, sqlite3.Error)):
                status = "io_error"
            envelope.update(status=status, error={"type": type(error).__name__, "detail": str(error)})
        envelope["elapsed_ms"] = (perf_counter() - started) * 1000
        return envelope
    return call


def _eligible(asset: dict, source: str | None, category: str | None, min_s: float | None, max_s: float | None) -> bool:
    duration = asset["duration_s"]
    return ((source is None or source == asset["source"])
            and (category is None or category == asset["category"])
            and (min_s is None or duration >= min_s) and (max_s is None or duration <= max_s))


def _validate_filters(source, category, min_s, max_s, top_k=1):
    if source is not None and source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}")
    if category is not None and (not isinstance(category, str) or not category.strip()):
        raise ValueError("category filter must be nonempty text")
    if any(value is not None and (not math.isfinite(value) or value < 0) for value in (min_s, max_s)):
        raise ValueError("duration bounds must be finite and nonnegative")
    if min_s is not None and max_s is not None and min_s > max_s:
        raise ValueError("minimum duration exceeds maximum")
    if type(top_k) is not int or not 1 <= top_k <= 100:
        raise ValueError("top_k must be an integer in [1, 100]")


def _validate_query(query: str):
    if not isinstance(query, str) or not query.strip() or len(query) > 1000:
        raise ValueError("query must contain 1–1,000 characters")


def _hit(asset: dict) -> dict:
    return {key: asset[key] for key in ("asset_id", "name", "description", "category", "tags", "source",
                                        "license", "duration_s", "canonical_sha256", "measured_description")}


def _operation(asset, created, method):
    warnings = ["fixed 0.5 headroom applied before resampling"] if asset["pre_resample_gain"] != 1 else []
    return {"status": "ok" if created else "duplicate", "actual_method": method, "result": asset,
            "asset_ids": [asset["asset_id"]], "provenance": asset["provenance"], "warnings": warnings,
            "measured_properties": asset["signal_analysis"]}


_EVENT_COUNT = re.compile(r"\b(one|two|three|four|five|six|seven|eight|\d{1,2})\s+(?:short\s+)?"
                          r"(?:pulses?|taps?|bursts?)\b", re.IGNORECASE)
_COUNTS = {word: count for count, word in enumerate(
    ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight"))}


def _numeric_matches(text: str, measured: dict) -> list[dict]:
    output = []
    for match in _NUMERIC.finditer(text):
        bound = (match["bound"] or "").strip().casefold()
        unit = match["unit"].casefold()
        frequency = unit in {"hz", "赫兹"}
        target = float(match["value"]) / (1000 if unit.startswith("millisecond") or unit in {"ms", "毫秒"} else 1)
        attribute = "dominant_hz" if frequency else "duration_s"
        observed = measured[attribute]
        tolerance = max(.05 * target, 2.0 if frequency else .03)
        if bound in {"under", "below", "less than", "at most", "小于", "至多"}:
            score = float(observed <= target)
        elif bound:
            score = float(observed >= target)
        else:
            score = max(0.0, 1 - abs(observed - target) / (2 * tolerance))
        output.append({"property": attribute, "target": target, "measured": observed, "bound": bound or "approx",
                       "tolerance": tolerance if not bound else None, "score": score})
    event_count = _EVENT_COUNT.search(text)
    if event_count:
        value = event_count[1].casefold()
        target = int(value) if value.isdecimal() else _COUNTS[value]
        observed = len(measured["events"])
        output.append({"property": "isolated_envelope_event_count", "target": target,
                       "measured": observed, "bound": "exact", "tolerance": 0,
                       "score": float(target == observed)})
    return output


class UnderstandingService:
    def __init__(self, root: Path, *, text_encoder: TextEncoder | None = None, haptic_encoder: HapticEncoder | None = None,
                 describer: Describer | None = None, policy: SearchPolicy | None = None, audit: bool = False):
        self.store = LibraryStore(Path(root), audit=audit)
        self.text_encoder = text_encoder
        self.haptic_encoder = haptic_encoder or PhysicalEncoder()
        self.describer = describer or MeasurementDescriber()
        self.policy = policy or SearchPolicy()
        self._index_version = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.store.close()

    def _index(self):
        version = self.store.version
        if self._index_version == version:
            return
        assets = self.store.list_assets()
        text = TextIndex(assets, self.text_encoder, self.policy)
        physical = []
        for asset in assets:
            wave = self.store.read_wave(asset["asset_id"]) if self.haptic_encoder.requires_waveform else None
            physical.append(self.haptic_encoder.encode(asset["signal_analysis"], wave))
        legacy = [legacy_vector(asset["signal_analysis"]) for asset in assets]
        self._assets, self._text, self._physical, self._legacy = assets, text, physical, legacy
        self._index_version = version

    def _wave(self, value: WaveInput, strict: bool = False) -> tuple[Waveform, dict, str | None]:
        if isinstance(value, Waveform):
            return value, {"canonical_sha256": value.canonical_sha256}, None
        if isinstance(value, str):
            wave = self.store.read_wave(value)
            return wave, {"canonical_sha256": wave.canonical_sha256, "query_asset_id": value}, value
        if not isinstance(value, Path):
            raise TypeError("wave input must be a Waveform, pathlib.Path, or asset ID string")
        wave, identity = inspect_wave(value, strict=strict)
        return wave, identity, None

    @endpoint
    def initialize(self, *, standard: bool = True):
        entries = self.store.seed_standard() if standard else []
        return {"actual_method": "sqlite_wav_library_v1", "result": {
            "scope": self.store.scope, "standard_asset_count": len(entries),
            "created_count": sum(created for _, created in entries), "asset_count": len(self.store.list_assets())},
            "asset_ids": [asset["asset_id"] for asset, _ in entries]}

    @endpoint
    def import_asset(self, path: Path, **metadata):
        return _operation(*self.store.import_asset(path, **metadata), "v3_wav_ingest_v1")

    @endpoint
    def import_directory(self, path: Path, *, strict: bool = False):
        path = Path(path)
        if not path.is_dir():
            raise FileNotFoundError("import directory not found")
        entries = [self.import_asset(item, strict=strict) for item in sorted(path.iterdir())
                   if item.suffix.casefold() == ".wav"]
        failed = sum(item["status"] not in {"ok", "duplicate"} for item in entries)
        status = "partial" if failed else "ok" if entries else "no_match"
        return {"status": status, "result": entries, "asset_ids": [key for item in entries for key in item["asset_ids"]]}

    @endpoint
    def import_hapticcap_audit(self, manifest: Path):
        import json

        manifest = Path(manifest)
        if self.store.scope != "audit":
            raise PermissionError("HapticCap audit assets require an independent audit library")
        spec = json.loads(manifest.read_bytes())
        entries, failures = [], []
        for item in spec["assets"]:
            try:
                asset, created = self.store.import_audit_item(item, manifest.parent)
                entries.append({"asset_id": asset["asset_id"], "created": created})
            except (KeyError, OSError, ValueError) as error:
                failures.append({"asset_id": item.get("asset_id"), "error": str(error)})
        return {"status": "partial" if failures else "ok", "result": {"entries": entries, "failures": failures},
                "asset_ids": [entry["asset_id"] for entry in entries]}

    @endpoint
    def save_candidate(self, raw: Path, canonical: Path, candidate: dict, **metadata):
        return _operation(*self.store.save_candidate(raw, canonical, candidate, **metadata), "verified_generator_candidate_v1")

    @endpoint
    def save_dsp(self, wave: Waveform, **metadata):
        return _operation(*self.store.save_dsp(wave, **metadata), "studio_dsp_edit_v1")

    @endpoint
    def get_asset(self, asset_id: str):
        asset = self.store.get_asset(asset_id)
        return {"result": asset, "asset_ids": [asset_id], "provenance": asset["provenance"],
                "measured_properties": asset["signal_analysis"]}

    @endpoint
    def list_assets(self, *, source=None, category=None, min_s=None, max_s=None):
        _validate_filters(source, category, min_s, max_s)
        assets = [_hit(asset) for asset in self.store.list_assets() if _eligible(asset, source, category, min_s, max_s)]
        return {"status": "ok" if assets else "no_match", "result": assets,
                "asset_ids": [asset["asset_id"] for asset in assets]}

    @endpoint
    def update_asset(self, asset_id: str, **changes):
        asset = self.store.update_asset(asset_id, **changes)
        return {"result": asset, "asset_ids": [asset_id], "provenance": asset["provenance"]}

    @endpoint
    def delete_user_asset(self, asset_id: str):
        deleted = self.store.delete_user_asset(asset_id)
        return {"asset_ids": [asset_id], "warnings": deleted.pop("warnings"), "result": deleted}

    @endpoint
    def rebuild_index(self, *, verify_files: bool = True):
        self._index_version = None
        self._index()
        from .library import digest_file

        errors = []
        references = set()
        for asset in self._assets:
            for kind in ("raw", "canonical"):
                try:
                    path = self.store.asset_path(asset, kind)
                    references.add(path.parent)
                    key = "raw_sha256" if kind == "raw" else "canonical_wav_sha256"
                    if verify_files and digest_file(path) != asset[key]:
                        raise ValueError("stored WAV checksum mismatch")
                except (OSError, ValueError) as error:
                    errors.append({"asset_id": asset["asset_id"], "kind": kind, "error": str(error)})
        unreferenced = sorted(path.name for path in self.store.waves.iterdir() if path not in references)
        physical_bytes = sum(vector.nbytes for asset in self._physical for vector in asset.values())
        physical_bytes += sum(vector.nbytes for vector in self._legacy)
        return {"actual_method": "rebuild_from_sqlite_features_v1", "status": "partial" if errors else "ok",
                "warnings": ["unreferenced WAV entries detected"] if unreferenced else [],
                "result": {"count": len(self._assets), **self._text.cache_bytes, "physical_bytes": physical_bytes,
                           "verification_errors": errors, "unreferenced_wave_entries": unreferenced}}

    @endpoint
    def search_library(self, query: str, top_k: int = 5, *, method: str | None = None, source=None,
                       category=None, min_s=None, max_s=None):
        _validate_query(query)
        _validate_filters(source, category, min_s, max_s, top_k)
        method = method if method is not None else "hybrid" if self.text_encoder is not None else "lexical"
        if method not in METHODS:
            raise ValueError(f"unknown text search method: {method}")
        self._index()
        hits = []
        for asset, (score, components, weak) in zip(self._assets, self._text.score(query, method)):
            if components["accepted"] and _eligible(asset, source, category, min_s, max_s):
                hits.append({**_hit(asset), "score": score, "components": components, "low_relevance": weak})
        hits = sorted(hits, key=lambda item: -item["score"])[:top_k]
        return {"status": "ok" if hits else "no_match", "actual_method": f"{TEXT_VERSION}/{method}",
                "score_type": {"lexical": "lexical_concept_fusion", "tfidf": "word_tfidf_cosine",
                               "hybrid": "text_only_hybrid_relevance", "embedding": "text_embedding_cosine"}[method],
                "result": hits, "asset_ids": [item["asset_id"] for item in hits],
                "scores": [item["score"] for item in hits],
                "warnings": ["one or more hits have weak textual evidence"] if any(hit["low_relevance"] for hit in hits) else [],
                "provenance": {"query": query, "encoder": getattr(self.text_encoder, "version", None)
                               if method in {"embedding", "hybrid"} else None}}

    def _neighbors(self, measured, wave, asset_id, top_k, mode, exclude_identical, source, category, min_s, max_s):
        self._index()
        digest = wave.canonical_sha256
        query = legacy_vector(measured) if mode == "phase8a" else self.haptic_encoder.encode(measured, wave)
        hits = []
        for asset, legacy, vector in zip(self._assets, self._legacy, self._physical):
            if asset["asset_id"] == asset_id or (exclude_identical and asset["canonical_sha256"] == digest):
                continue
            if not _eligible(asset, source, category, min_s, max_s):
                continue
            if mode == "phase8a":
                distance = float(np.linalg.norm(query - legacy))
                score, parts = 1 / (1 + distance), {"legacy_l2": distance}
            else:
                score, parts = physical_score(query, vector, mode, self.policy.feature_weights)
            hits.append({**_hit(asset), "score": score, "component_distances": parts})
        return sorted(hits, key=lambda item: -item["score"])[:top_k]

    def _retrieve(self, waveform, top_k, mode, exclude_identical, source, category, min_s, max_s, with_text):
        _validate_filters(source, category, min_s, max_s, top_k)
        if mode not in MODES:
            raise ValueError(f"unknown physical similarity mode: {mode}")
        wave, identity, asset_id = self._wave(waveform)
        measured = analyze(wave)
        hits = self._neighbors(measured, wave, asset_id, top_k, mode, exclude_identical,
                               source, category, min_s, max_s) if measured["status"] == "ok" else []
        if with_text:
            for hit in hits:
                asset = self.store.get_asset(hit["asset_id"])
                hit["retrieved_descriptions"] = [
                    {"source": "retrieved_description", "original_source": entry["source"],
                     "text": entry["text"], "language": entry.get("language"), "evidence_asset_id": asset["asset_id"]}
                    for entry in asset["descriptions"]]
        version = "phase8a_legacy_11d" if mode == "phase8a" else self.haptic_encoder.version
        return {"status": measured["status"] if measured["status"] != "ok" else "ok" if hits else "no_match",
                "actual_method": f"{version}/{mode}", "score_type": "physical_feature_similarity",
                "result": hits, "measured_properties": measured, "provenance": identity,
                "asset_ids": [item["asset_id"] for item in hits], "scores": [item["score"] for item in hits]}

    @endpoint
    def retrieve_haptic(self, waveform: WaveInput, top_k=5, *, mode="overall", exclude_identical=True,
                        source=None, category=None, min_s=None, max_s=None):
        return self._retrieve(waveform, top_k, mode, exclude_identical, source, category, min_s, max_s, False)

    @endpoint
    def retrieve_text(self, waveform: WaveInput, top_k=5, *, mode="overall", exclude_identical=True,
                      source=None, category=None, min_s=None, max_s=None):
        return self._retrieve(waveform, top_k, mode, exclude_identical, source, category, min_s, max_s, True)

    @endpoint
    def analyze_haptic(self, waveform: WaveInput, *, strict=False):
        wave, identity, asset_id = self._wave(waveform, strict)
        measured = analyze(wave)
        return {"status": measured["status"], "actual_method": measured["version"], "provenance": identity,
                "asset_ids": [asset_id] if asset_id else [], "result": measured, "measured_properties": measured}

    @endpoint
    def describe_haptic(self, waveform: WaveInput, *, top_k=3):
        wave, identity, asset_id = self._wave(waveform)
        measured = analyze(wave)
        _validate_filters(None, None, None, None, top_k)
        hits = self._neighbors(measured, wave, asset_id, top_k, "overall", True,
                               None, None, None, None) if measured["status"] == "ok" else []
        warnings = ["digital full-scale units; device output requires calibration"]
        if hits:
            warnings.append("scene associations are inferred from physically similar designs")
        result = {"measured_properties": measured,
                  "sensory_description": {"source": "measured_description", **self.describer.describe(measured, wave)},
                  "possible_associations": [{"source": "inferred_description", "association": hit["name"],
                                             "evidence_asset_id": hit["asset_id"]}
                                            for hit in hits if hit["source"] == "built-in" and hit["score"] >= .85],
                  "retrieved_evidence": [{**hit, "description_source": "retrieved_description"} for hit in hits],
                  "warnings": warnings}
        return {"status": measured["status"], "actual_method": self.describer.version, "result": result,
                "score_type": "physical_feature_similarity" if hits else None, "warnings": warnings,
                "measured_properties": measured, "provenance": identity,
                "asset_ids": [hit["asset_id"] for hit in hits], "scores": [hit["score"] for hit in hits]}

    @endpoint
    def semantic_similarity(self, text: str, waveform: WaveInput):
        _validate_query(text)
        wave, identity, asset_id = self._wave(waveform)
        measured = analyze(wave)
        sensory = self.describer.describe(measured, wave)
        query_concepts = concepts(text)
        actual = concepts(sensory["en"])
        if measured["envelope_trend"] != "steady":
            actual.add(measured["envelope_trend"])
        if len(measured["events"]) == 2:
            actual.add("pair")
        if measured["rhythm"]["period_s"] is not None:
            actual |= {"rhythm", "regular"}
        recognized = query_concepts & {"pulse", "steady", "short", "pair", "rhythm", "regular",
                                       "lowfreq", "highfreq", "risingfreq", "fallingfreq",
                                       "increasing", "decreasing"}
        if measured["status"] == "ok":
            if measured["dominant_hz"] >= 320:
                actual.add("highfreq")
            if measured["duration_s"] <= .5:
                actual.add("short")
        numeric = _numeric_matches(text, measured) if measured["status"] == "ok" else []
        score_type = "waveform_grounded_matching_heuristic"
        score = None
        components = {"measured_concept_coverage": None, "text_embedding_cosine": None,
                      "numeric_attribute_match": None}
        evidence = {"sensory_description": sensory, "requested_measurable_concepts": sorted(recognized),
                    "matched_measurable_concepts": sorted(recognized & actual), "numeric_checks": numeric}
        warnings = ["heuristic score with uncalibrated text evidence and no human preference measurements"]
        weighted = []
        if recognized:
            components["measured_concept_coverage"] = len(recognized & actual) / len(recognized)
            weighted.append((.50, components["measured_concept_coverage"]))
        if numeric:
            components["numeric_attribute_match"] = sum(item["score"] for item in numeric) / len(numeric)
            weighted.append((.40, components["numeric_attribute_match"]))
        if measured["status"] == "ok" and weighted:
            if self.text_encoder is not None and recognized:
                vectors = self.text_encoder.encode([text, sensory["en"]])
                if vectors.ndim != 2 or vectors.shape[0] != 2 or not np.isfinite(vectors).all():
                    raise ValueError("text encoder returned invalid semantic score vectors")
                cosine = float(np.clip(vectors[0] @ vectors[1], -1, 1))
                components["text_embedding_cosine"] = cosine
                weighted.append((.10, max(0.0, cosine)))
            score = sum(weight * value for weight, value in weighted) / sum(weight for weight, _ in weighted)
        if score is None:
            warnings.append("no independently measurable query evidence")
        elif query_concepts - recognized:
            warnings.append("scene and material concepts are outside the measured score")
        method = "measured_concept_numeric_template_v1"
        if components["text_embedding_cosine"] is not None:
            method += f"+{self.text_encoder.version}"
        return {"status": measured["status"] if measured["status"] != "ok" else
                "ok" if score is not None else "insufficient_evidence",
                "actual_method": method, "score_type": score_type, "provenance": identity,
                "measured_properties": measured, "warnings": warnings, "asset_ids": [asset_id] if asset_id else [],
                "scores": [score] if score is not None else [],
                "result": {"score": score, "score_type": score_type, "actual_method": method,
                           "component_scores": components, "evidence": evidence, "warnings": warnings}}

    @endpoint
    def get_waveform_preview(self, waveform: WaveInput, *, limit=256):
        wave, identity, asset_id = self._wave(waveform)
        return {"result": waveform_preview(wave, limit), "provenance": identity, "asset_ids": [asset_id] if asset_id else []}

    @endpoint
    def get_spectrum_preview(self, waveform: WaveInput, *, limit=256):
        wave, identity, asset_id = self._wave(waveform)
        return {"result": spectrum_preview(wave, limit), "provenance": identity, "asset_ids": [asset_id] if asset_id else []}

    @endpoint
    def export_asset(self, asset_id: str, destination: Path, *, kind="canonical"):
        return {"result": self.store.export(asset_id, destination, kind), "asset_ids": [asset_id]}

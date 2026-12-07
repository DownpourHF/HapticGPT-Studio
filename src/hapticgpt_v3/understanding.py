"""Phase 8A CPU reference for signal analysis and a local haptic library."""

from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import find_peaks
from sklearn.feature_extraction.text import TfidfVectorizer

from hapticgpt.signals import CANONICAL_RATE, Waveform

from .ingest import inspect_wave as _inspect_wave

BANDS_HZ = (0, 40, 80, 160, 320, 640, 4000)


@dataclass(frozen=True)
class SignalProperties:
    duration_s: float
    peak_relative: float
    rms_relative: float
    crest_factor: float | None
    dominant_hz: float | None
    centroid_hz: float | None
    band_energy_fraction: tuple[float, ...]
    envelope_rms: tuple[float, ...]
    quiet_fraction: float
    envelope_peaks: int
    envelope_trend: str


def analyze_haptic(wave: Waveform) -> SignalProperties:
    samples = np.asarray(wave.samples)
    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples**2)))
    frame = CANONICAL_RATE // 50
    envelope = np.asarray([
        np.sqrt(np.mean(samples[start:start + frame] ** 2))
        for start in range(0, samples.size, frame)
    ])
    envelope_max = float(envelope.max())
    quiet_fraction = float(np.mean(envelope <= 0.1 * envelope_max))
    peak_count = int(find_peaks(envelope, prominence=0.25 * envelope_max, distance=5)[0].size) if envelope_max else 0
    edge = max(1, envelope.size // 4)
    change = float(envelope[-edge:].mean() - envelope[:edge].mean())
    trend = "steady"
    if envelope.size >= 4 and envelope_max and abs(change) > 0.2 * envelope_max:
        trend = "increasing" if change > 0 else "decreasing"

    centered = samples - samples.mean()
    power = np.abs(np.fft.rfft(centered * np.hanning(samples.size))) ** 2
    power[0] = 0
    frequencies = np.fft.rfftfreq(samples.size, 1 / CANONICAL_RATE)
    total_energy = float(power.sum())
    fractions = tuple(float(value) for value in np.histogram(frequencies, bins=BANDS_HZ, weights=power)[0])
    return SignalProperties(
        samples.size / CANONICAL_RATE, peak, rms, peak / rms if rms else None,
        float(frequencies[power.argmax()]) if total_energy else None,
        float(np.dot(frequencies, power) / total_energy) if total_energy else None,
        tuple(fraction / total_energy for fraction in fractions) if total_energy else fractions,
        tuple(float(value) for value in envelope), quiet_fraction, peak_count, trend,
    )


def describe_haptic(properties: SignalProperties) -> str:
    """Summarize measurements using templates, with no inferred human feelings."""
    if properties.peak_relative == 0:
        return f"Silent signal, {properties.duration_s:.2f} seconds."
    text = [f"Vibration lasting {properties.duration_s:.2f} seconds."]
    if properties.dominant_hz is not None:
        frequency = properties.dominant_hz
        register = "Low-frequency" if frequency < 80 else "Mid-frequency" if frequency < 320 else "High-frequency"
        text.append(f"{register} dominant component at {frequency:.1f} Hz.")
    if properties.envelope_peaks:
        text.append(f"{properties.envelope_peaks} prominent pulses in the amplitude envelope.")
    if properties.quiet_fraction < 0.15:
        text.append("Mostly continuous vibration.")
    if properties.envelope_trend != "steady":
        text.append(f"Amplitude envelope {properties.envelope_trend} from start to end.")
    return " ".join(text)


def _signal_vector(properties: SignalProperties) -> np.ndarray:
    # Fixed scales. Peak and RMS stay in measured results, outside similarity,
    # because recordings may use different gain or physical units.
    return np.asarray([
        np.log1p(properties.duration_s), properties.quiet_fraction,
        np.log1p(properties.envelope_peaks),
        np.log1p(properties.dominant_hz or 0) / np.log1p(4000),
        np.log1p(properties.centroid_hz or 0) / np.log1p(4000),
        *np.sqrt(np.maximum(properties.band_energy_fraction, 0)),
    ])


def inspect_wave(path: Path) -> tuple[Waveform, dict]:
    wave, identity = _inspect_wave(path, bounded=False)
    legacy_extra = {"original_rms_relative", "pre_gain_resampled_peak_relative", "pre_resample_gain"}
    return wave, {key: value for key, value in identity.items() if key not in legacy_extra}


def import_asset(spec: dict, manifest_dir: Path) -> dict:
    started = perf_counter()
    wave, identity = inspect_wave(manifest_dir / spec["wav_path"])
    if spec.get("expected_raw_sha256", identity["raw_sha256"]) != identity["raw_sha256"]:
        raise ValueError(f"raw waveform hash mismatch for {spec['asset_id']}")
    properties = analyze_haptic(wave)
    return {
        **spec, **identity, "measured_properties": asdict(properties),
        "measured_description": describe_haptic(properties),
        "feature_elapsed_ms": (perf_counter() - started) * 1000,
    }


class Library:
    def __init__(self, assets: list[dict]):
        self.assets = sorted(assets, key=lambda item: item["asset_id"])
        self._by_id = {asset["asset_id"]: asset for asset in self.assets}
        if not assets or len(self._by_id) != len(assets):
            raise ValueError("library requires nonempty assets with unique IDs")
        self._text = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self._documents = self._text.fit_transform([
            " ".join([asset["measured_description"], *[entry["text"] for entry in asset.get("captions", [])]])
            for asset in self.assets
        ])
        self._vectors = np.stack([
            _signal_vector(SignalProperties(**asset["measured_properties"])) for asset in self.assets
        ])

    def get_asset(self, asset_id: str) -> dict:
        return self._by_id[asset_id]

    def _rank(self, values: np.ndarray, top_k: int, filter_source: str | None, exclude_hash: str | None) -> list[dict]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        hits = []
        seen_hashes = {exclude_hash}
        for position in np.argsort(-values, kind="stable"):
            asset = self.assets[position]
            digest = asset["canonical_sha256"]
            if values[position] <= 0 or digest in seen_hashes or (filter_source and asset["source"] != filter_source):
                continue
            hits.append({
                "asset_id": asset["asset_id"], "score": float(values[position]),
                "measured_description": asset["measured_description"],
                "captions": asset.get("captions", []), "source": asset["source"],
            })
            seen_hashes.add(digest)
            if len(hits) == top_k:
                break
        return hits

    def search_library(self, query: str, top_k: int, *, filter_source: str | None = None) -> dict:
        if not query.strip():
            raise ValueError("text query must not be empty")
        started = perf_counter()
        encoded = self._text.transform([query])
        encode_ms = (perf_counter() - started) * 1000
        scores = (self._documents @ encoded.T).toarray()[:, 0]
        hits = self._rank(scores, top_k, filter_source, None)
        return {
            "status": "ok" if hits else "no_match", "query": query,
            "score_type": "word_tfidf_cosine", "text_encoding_ms": encode_ms,
            "elapsed_ms": (perf_counter() - started) * 1000, "hits": hits,
        }

    def retrieve_text(self, wave: Waveform, top_k: int) -> dict:
        started = perf_counter()
        properties = analyze_haptic(wave)
        distances = np.linalg.norm(self._vectors - _signal_vector(properties), axis=1)
        hits = self._rank(1 / (1 + distances), top_k, None, wave.canonical_sha256)
        return {
            "status": "ok" if hits else "no_match", "canonical_sha256": wave.canonical_sha256,
            "score_type": "physical_feature_similarity", "query_description": describe_haptic(properties),
            "measured_properties": asdict(properties), "hits": hits,
            "elapsed_ms": (perf_counter() - started) * 1000,
        }

"""Generate and validate raw/canonical signals in a single offline CPU worker."""

import json
import os
import re
import sys
import traceback
from pathlib import Path
from time import perf_counter, time

from .hapticgen_adapter import GENERATOR_ID, HapticGenAdapter, load_lock
from .signals import CANONICAL_RATE, decode, to_canonical, write_float_wav


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def memory_bytes():
    if sys.platform != "win32":
        import resource

        scale = 1 if sys.platform == "darwin" else 1024
        return {"peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale}
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in
            ("peak", "current", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "commit", "peak_commit")
        ]

    counters = Counters()
    counters.size = ctypes.sizeof(counters)
    handle = ctypes.windll.kernel32.GetCurrentProcess
    handle.restype = wintypes.HANDLE
    query = ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    if not query(handle(), ctypes.byref(counters), counters.size):
        raise OSError("GetProcessMemoryInfo failed")
    return {"rss": counters.current, "peak_rss": counters.peak}


def validate_tensor(signal, adapter, duration):
    import numpy as np

    rate = adapter.model_format["sample_rate_hz"]
    channels = adapter.model_format["channels"]
    token_rate = adapter.model_format["token_frame_rate_hz"]
    expected_frames = round(int(duration * token_rate) * rate / token_rate)
    if tuple(signal.shape) != (1, channels, expected_frames):
        raise ValueError(f"unexpected tensor shape {tuple(signal.shape)}; expected (1, {channels}, {expected_frames})")
    samples = signal[0].detach().cpu().float().numpy().T
    if not np.isfinite(samples).all():
        raise ValueError("invalid output: non-finite tensor")
    peak = float(np.abs(samples).max())
    if not 0 < peak <= 1:
        raise ValueError(f"invalid output: {'full-scale overflow' if peak > 1 else 'all-silence'}; raw peak={peak}")
    return samples


def statistics(wave):
    import numpy as np

    samples = np.asarray(wave.samples)
    centered = (samples - samples.mean()) * np.hanning(samples.size)
    power = np.abs(np.fft.rfft(centered)) ** 2
    freq = np.fft.rfftfreq(samples.size, 1 / CANONICAL_RATE)
    power[0] = 0
    return {"peak": float(np.max(np.abs(samples))), "rms": float(np.sqrt(np.mean(samples ** 2))),
            "sample_silence_fraction": float(np.mean(np.abs(samples) < 1e-4)), "silence_threshold": 1e-4,
            "dominant_hz": float(freq[power.argmax()]) if power.sum() else None,
            "frequency_power_fraction": {
                f"{lo}-{hi}": float(power[(freq >= lo) & (freq < hi)].sum() / power.sum()) if power.sum() else None
                for lo, hi in ((0, 20), (20, 100), (100, 200), (200, 400), (400, 4001))
            }}


def process(directory, spec, adapter, lock):
    request = spec["request"]
    target = directory / f"request-{spec['index']:03}"
    target.mkdir()
    records = []
    hashes = {}
    start = perf_counter()
    for ordinal, seed in enumerate(request["seeds"]):
        candidate = {"id": f"{request['id']}/{seed}", "ordinal": ordinal, "seed": seed,
                     "generator_id": GENERATOR_ID, "generator_revision": lock["weight_revision"],
                     "origin": "generated_unrated"}
        stage = "generate"
        timings = {}
        try:
            then = perf_counter()
            signal = adapter.generate(request["text"], seed, request["duration_s"], spec["sampling"])
            timings["generation_s"] = perf_counter() - then
            stage = "validate_tensor"
            then = perf_counter()
            samples = validate_tensor(signal, adapter, request["duration_s"])
            timings["validate_tensor_s"] = perf_counter() - then
            stage = "export_raw"
            raw_path = target / f"{ordinal:02}-raw.wav"
            canonical_path = target / f"{ordinal:02}-canonical.wav"
            then = perf_counter()
            adapter.soundfile.write(raw_path, samples, adapter.model_format["sample_rate_hz"], subtype="FLOAT")
            # libsndfile adds a PEAK chunk with a wall-clock timestamp. Preserve it in Raw.
            timings["export_raw_s"] = perf_counter() - then
            stage = "canonicalize"
            then = perf_counter()
            raw = decode(raw_path)
            import numpy as np

            if (raw.sample_rate_hz != adapter.model_format["sample_rate_hz"]
                    or raw.channels != adapter.model_format["channels"]
                    or not np.array_equal(np.asarray(raw.samples, dtype=np.float32), samples.ravel())):
                raise ValueError("raw WAV readback differs from model output")
            wave, profile = to_canonical(raw)
            stats = statistics(wave)
            if not stats["peak"]:
                raise ValueError("canonical waveform is silent")
            digest = wave.canonical_sha256
            timings["canonicalize_validate_s"] = perf_counter() - then
            stage = "export_canonical"
            then = perf_counter()
            canonical_wav_hash = write_float_wav(canonical_path, wave)
            reread = decode(canonical_path)
            if (reread.raw_sha256 != canonical_wav_hash or reread.sample_rate_hz != CANONICAL_RATE
                    or reread.channels != 1 or reread.samples != wave.samples):
                raise ValueError("canonical WAV readback differs")
            timings["export_canonical_readback_s"] = perf_counter() - then
            candidate.update(status="valid", raw=raw_path.relative_to(directory).as_posix(),
                             canonical=canonical_path.relative_to(directory).as_posix(),
                             raw_sha256=raw.raw_sha256, canonical_sha256=digest, canonical_wav_sha256=canonical_wav_hash,
                             raw_rate_hz=raw.sample_rate_hz, raw_channels=raw.channels, raw_frames=raw.n_frames,
                             raw_duration_s=raw.n_frames / raw.sample_rate_hz,
                             canonical_rate_hz=CANONICAL_RATE, canonical_channels=1, canonical_frames=wave.n_samples,
                             actual_duration_s=wave.n_samples / CANONICAL_RATE, statistics=stats,
                             processing=profile, duplicate_of=hashes.get(digest))
            hashes.setdefault(digest, candidate["id"])
        except Exception as error:
            traceback.print_exc()
            candidate.update(status="failed", stage=stage, error=f"{type(error).__name__}: {error}")
        candidate["timings"] = timings
        records.append(candidate)
        write_json(target / "candidates.json", records)
        if len(hashes) == request.get("target_unique"):
            break
    return {**request, "index": spec["index"], "candidates": records,
            "unique_candidate_ids": list(hashes.values()), "wall_time_s": perf_counter() - start}


def main(directory):
    entered = time()
    start = perf_counter()
    adapter = HapticGenAdapter.__new__(HapticGenAdapter)
    try:
        job = json.loads((directory / "worker-request.json").read_bytes())
        os.environ["HF_HOME"] = str(directory / "hf-cache")
        os.environ.pop("TRANSFORMERS_CACHE", None)
        lock = load_lock(Path(job["lock_path"]))
        adapter.__init__(job, lock)
        write_json(directory / "worker-loaded.json", {"timings": adapter.timings,
                   "model_format": adapter.model_format, "environment": adapter.environment,
                   "worker_startup_s": entered - job["launch_time"], "memory_bytes": memory_bytes()})
        adapter.stage = "generate_batch"
        requests = [process(directory, {"index": i, "request": request, "sampling": job["sampling"]}, adapter, lock)
                    for i, request in enumerate(job["requests"])]
        adapter.stage = "collect_evidence"
        failed = sum(c["status"] == "failed" for request in requests for c in request["candidates"])
        shortfall = sum(len(request["unique_candidate_ids"]) < request.get("target_unique", 0)
                        for request in requests)
        total = sum(len(request["candidates"]) for request in requests)
        unique = sum(len(request["unique_candidate_ids"]) for request in requests)
        write_json(directory / "worker-result.json", {
            "status": "partial" if failed or shortfall else "complete", "failed_candidates": failed,
            "requests_below_unique_target": shortfall,
            "attempted_candidates": total, "valid_candidates": total - failed, "unique_candidates": unique,
            "success_rate": (total - failed) / total, "unique_per_valid": unique / (total - failed) if total > failed else None,
            "model_loads": 1, "generator_id": GENERATOR_ID,
            "timings": {**adapter.timings, "worker_startup_s": entered - job["launch_time"],
                        "worker_wall_s": perf_counter() - start},
            "memory_bytes": memory_bytes(),
            "environment": adapter.environment, "model_format": adapter.model_format,
            "processing": {"input": "original prompt via local T5", "output": "direct codec-decoded tensor",
                           "postprocessing": "no online amplitude filter, gain, clipping or ranking"},
            "sampling": job["sampling"], "resources": lock, "requests": requests,
        })
        return 1 if failed or shortfall else 0
    except Exception as error:
        traceback.print_exc()
        message = re.sub(r"\s+", " ", str(error))
        write_json(directory / "failure.json", {"stage": getattr(adapter, "stage", "read_request"),
                                                  "error": f"{type(error).__name__}: {message}"})
        return 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))

"""Standalone Phase 8A entry point for real and fixture waveform manifests."""

import argparse
import hashlib
import json
import platform
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import sklearn

from .understanding import Library, import_asset, inspect_wave


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(manifest: Path, output: Path) -> int:
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    spec_bytes = manifest.read_bytes()
    spec = json.loads(spec_bytes)
    assets, failures = [], []
    for item in spec["assets"]:
        try:
            assets.append(import_asset(item, manifest.parent))
        except (OSError, ValueError) as error:
            failures.append({"stage": "import", "asset_id": item["asset_id"], "error": str(error)})
    write_json(output / "failures.json", failures)
    if not assets:
        raise ValueError("no readable assets; see failures.json")

    start_index = perf_counter()
    library = Library(assets)
    index_ms = (perf_counter() - start_index) * 1000
    queries = [library.search_library(query, spec["top_k"]) for query in spec["queries"]]
    wave_queries = []
    for item in spec.get("wave_queries", []):
        try:
            wave, identity = inspect_wave(manifest.parent / item["wav_path"])
            wave_queries.append({"query_id": item["query_id"], **identity, **library.retrieve_text(wave, spec["top_k"])})
        except (OSError, ValueError) as error:
            failures.append({"stage": "wave_query", "query_id": item["query_id"], "error": str(error)})

    write_json(output / "failures.json", failures)
    write_json(output / "assets.json", assets)
    write_json(output / "retrieval.json", {"text_queries": queries, "wave_queries": wave_queries})
    write_json(output / "run.json", {
        "status": "partial" if failures else "ok", "manifest_sha256": hashlib.sha256(spec_bytes).hexdigest(),
        "python": platform.python_version(), "platform": platform.platform(),
        "device": "CPU", "external_model_weights_bytes": 0,
        "libraries": {"numpy": np.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
        "asset_count": len(assets), "source_counts": dict(Counter(asset["source"] for asset in assets)),
        "unique_raw_hashes": len({asset["raw_sha256"] for asset in assets}),
        "unique_canonical_hashes": len({asset["canonical_sha256"] for asset in assets}),
        "index_build_ms": index_ms, "text_query_count": len(queries), "wave_query_count": len(wave_queries),
        "failure_count": len(failures), "feature_cache_bytes": (output / "assets.json").stat().st_size,
        "elapsed_ms": (perf_counter() - started) * 1000,
    })
    return 2 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        return run(args.manifest, args.output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"understanding phase8a [{args.manifest}]: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

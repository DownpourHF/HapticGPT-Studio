"""Local JSON command line for the V3 Understanding Service."""

import argparse
import json
from pathlib import Path
import sqlite3
import sys

from .embeddings import MiniLMEncoder
from .retrieval import METHODS, MODES, SearchPolicy
from .service import UnderstandingService


def _filters(parser):
    parser.add_argument("--source")
    parser.add_argument("--category")
    parser.add_argument("--min-s", type=float)
    parser.add_argument("--max-s", type=float)


def _filter_values(args):
    return {key: getattr(args, key) for key in ("source", "category", "min_s", "max_s")}


def _wave_options(parser):
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--asset-id")
    group.add_argument("--wav", type=Path)


def _metadata(parser, *, category=None):
    parser.add_argument("--name")
    parser.add_argument("--description")
    parser.add_argument("--category", default=category)
    parser.add_argument("--tag", dest="tags", action="append")


def _metadata_values(args):
    return {key: getattr(args, key) for key in ("name", "description", "category", "tags")
            if getattr(args, key, None) is not None}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, help="verified local MiniLM files; omitting uses lexical-concept search")
    parser.add_argument("--policy", type=Path, help="optional SearchPolicy JSON file")
    parser.add_argument("--request-id")
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init")
    init.add_argument("--empty", action="store_true")
    init.add_argument("--audit", action="store_true", help="create a separate local audit root")
    put = commands.add_parser("import")
    put.add_argument("path", type=Path)
    put.add_argument("--asset-id")
    put.add_argument("--strict", action="store_true")
    put.add_argument("--author")
    put.add_argument("--license")
    _metadata(put)
    batch = commands.add_parser("import-dir")
    batch.add_argument("path", type=Path)
    batch.add_argument("--strict", action="store_true")
    audit = commands.add_parser("import-hapticcap-audit")
    audit.add_argument("manifest", type=Path)
    save = commands.add_parser("save-candidate")
    save.add_argument("--raw", type=Path, required=True)
    save.add_argument("--canonical", type=Path, required=True)
    save.add_argument("--record", type=Path, required=True, help="JSON candidate object with file and signal digests")
    save.add_argument("--name", required=True)
    save.add_argument("--asset-id")
    save.add_argument("--category", default="custom")
    save.add_argument("--tag", dest="tags", action="append", default=[])
    for name in ("get", "update", "delete", "export"):
        command = commands.add_parser(name)
        command.add_argument("asset_id")
        if name == "update":
            _metadata(command)
            command.add_argument("--clear-tags", action="store_true")
        if name == "export":
            command.add_argument("destination", type=Path)
            command.add_argument("--kind", choices=("raw", "canonical"), default="canonical")
    listing = commands.add_parser("list")
    _filters(listing)
    search = commands.add_parser("search")
    search.add_argument("query")
    search.add_argument("--method", choices=METHODS)
    search.add_argument("--top-k", type=int, default=5)
    _filters(search)
    for name in ("retrieve-haptic", "retrieve-text", "analyze", "describe", "semantic", "waveform", "spectrum"):
        command = commands.add_parser(name)
        _wave_options(command)
        if name.startswith("retrieve"):
            _filters(command)
            command.add_argument("--mode", choices=MODES, default="overall")
            command.add_argument("--include-identical", action="store_true")
        if name.startswith("retrieve") or name == "describe":
            command.add_argument("--top-k", type=int, default=3 if name == "describe" else 5)
        if name == "analyze":
            command.add_argument("--strict", action="store_true")
        if name == "semantic":
            command.add_argument("query")
        if name in {"waveform", "spectrum"}:
            command.add_argument("--limit", type=int, default=256)
    rebuild = commands.add_parser("rebuild-index")
    rebuild.add_argument("--skip-file-verification", action="store_true")
    return parser


def dispatch(service, a):
    request = {"request_id": a.request_id}
    match a.command:
        case "init":
            return service.initialize(standard=not (a.empty or a.audit), **request)
        case "import":
            extra = {key: getattr(a, key) for key in ("author", "license") if getattr(a, key) is not None}
            return service.import_asset(a.path, asset_id=a.asset_id, strict=a.strict, **_metadata_values(a), **extra, **request)
        case "import-dir":
            return service.import_directory(a.path, strict=a.strict, **request)
        case "import-hapticcap-audit":
            return service.import_hapticcap_audit(a.manifest, **request)
        case "save-candidate":
            return service.save_candidate(a.raw, a.canonical, json.loads(a.record.read_bytes()), name=a.name,
                                          asset_id=a.asset_id, category=a.category, tags=a.tags, **request)
        case "get":
            return service.get_asset(a.asset_id, **request)
        case "list":
            return service.list_assets(**_filter_values(a), **request)
        case "update":
            changes = _metadata_values(a)
            if a.clear_tags:
                changes["tags"] = []
            return service.update_asset(a.asset_id, **changes, **request)
        case "delete":
            return service.delete_user_asset(a.asset_id, **request)
        case "search":
            return service.search_library(a.query, a.top_k, method=a.method, **_filter_values(a), **request)
        case "retrieve-haptic" | "retrieve-text":
            retriever = service.retrieve_text if a.command == "retrieve-text" else service.retrieve_haptic
            return retriever(a.wav or a.asset_id, a.top_k, mode=a.mode, exclude_identical=not a.include_identical,
                             **_filter_values(a), **request)
        case "analyze":
            return service.analyze_haptic(a.wav or a.asset_id, strict=a.strict, **request)
        case "describe":
            return service.describe_haptic(a.wav or a.asset_id, top_k=a.top_k, **request)
        case "semantic":
            return service.semantic_similarity(a.query, a.wav or a.asset_id, **request)
        case "waveform" | "spectrum":
            preview = service.get_waveform_preview if a.command == "waveform" else service.get_spectrum_preview
            return preview(a.wav or a.asset_id, limit=a.limit, **request)
        case "export":
            return service.export_asset(a.asset_id, a.destination, kind=a.kind, **request)
        case "rebuild-index":
            return service.rebuild_index(verify_files=not a.skip_file_verification, **request)
    raise ValueError(f"invalid command {a.command}")


def main(argv=None):
    from time import perf_counter
    from uuid import uuid4

    args = build_parser().parse_args(argv)
    started = perf_counter()
    try:
        encoder = MiniLMEncoder(args.model_dir) if args.model_dir else None
        policy = SearchPolicy(**json.loads(args.policy.read_bytes())) if args.policy else None
        with UnderstandingService(args.library, text_encoder=encoder, policy=policy,
                                  audit=getattr(args, "audit", False) or args.command == "import-hapticcap-audit") as service:
            result = dispatch(service, args)
    except (OSError, TypeError, ValueError, ImportError, sqlite3.Error) as error:
        result = {"schema_version": 1, "status": "startup_error", "request_id": args.request_id or uuid4().hex, "result": None,
                  "actual_method": args.command, "asset_ids": [], "scores": [], "score_type": None,
                  "measured_properties": None, "provenance": {}, "warnings": [],
                  "error": {"type": type(error).__name__, "detail": str(error)},
                  "elapsed_ms": (perf_counter() - started) * 1000}
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0 if result["status"] in {"ok", "duplicate", "no_match", "no_signal", "insufficient_evidence"} else 2


if __name__ == "__main__":
    raise SystemExit(main())

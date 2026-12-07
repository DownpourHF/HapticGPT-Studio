"""Export only authorized Phase 7B text ballots and their frozen identities."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from hapticgpt.datasets import read_rows, sha_file, write_json, write_rows
from hapticgpt.text_replay import adjudicate
from hapticgpt.text_reward.formal_access import FileAudit, evaluation_authorized, trusted_file
from hapticgpt.text_reward.formal_v2 import DRAFT, FREEZE, FROZEN, IDENTITY, git, load_freeze, read, read_votes, replay
from preflight_phase7b import APPROVAL, FREEZE_SHA, MAP_SHA, PHASE7A, PREDICTION, PREDICTIONS_SHA, SPLIT, fixed_predictions


EVALUATION = Path("runs/phase7b-test-evaluation")
EVALUATION_HASHES = {
    "metrics.json": "0e2587c852797e1e0bc3402a65c176356567573a7a810a1c1fdbac6b899e4de4",
    "prompts.jsonl": "21a4ce9e7112ffacf79a979725b9712f976676e752cbfc84a36367246c120705",
    "run.json": "3cf00353f6791de0248f00d9aaecba59dffa2a5c477f230e4b5e02b7ddae07fe",
    "file-access-audit.json": "0563d57e3510fd70a5b3ef07b287462f4ec948d80079f213c3fa027618600462",
}
LABEL_MANIFEST = FROZEN / "test/labels.jsonl"
EXPORTS = ("text-votes.jsonl", "adjudication.jsonl", "per-candidate.jsonl")


def check_evaluation(freeze, identity, audit):
    files = [EVALUATION / file for file in EVALUATION_HASHES]
    audit.allow(files, "completed_formal_evaluation")
    for path in files:
        trusted_file(path, EVALUATION_HASHES[path.name], sha_file)
    run = read(EVALUATION / "run.json")
    expected = {**identity, "operation": "evaluate", "status": "complete", "partition": "test", "labels_opened": True,
                "freeze_sha256": FREEZE_SHA, "predictions_sha256": PREDICTIONS_SHA,
                "git_commit": PHASE7A, "git_status_porcelain": ""}
    if any(run.get(key) != value for key, value in expected.items()):
        raise ValueError("The fixed formal test run is not complete with this identity")
    metrics = read(EVALUATION / "metrics.json")
    if (metrics["partition"], metrics["freeze_sha256"], metrics["predictions_sha256"], set(metrics["methods"])) != (
            "test", FREEZE_SHA, PREDICTIONS_SHA, set(freeze["registered_methods"])):
        raise ValueError("The formal metrics do not bind the exact prediction and registry")
    events = read(EVALUATION / "file-access-audit.json")["entries"]
    expected_reads = [{"path": LABEL_MANIFEST.as_posix(), "role": "authorized_vote_manifest", "open_attempts": 2,
                       "operation": "read"}]
    if ([row for row in events if row["role"] == "authorized_vote_manifest"] != expected_reads
            or any(row["operation"] == "denied" or row["path"].startswith("data/raw/") for row in events)):
        raise ValueError("Unexpected access in the completed formal evaluation audit")


def build_records(raw, pools, predictions, votes):
    representatives = [row for pool in pools.values() for row in pool]
    labels = adjudicate(representatives, votes)
    originals = {row["candidate_id"]: row for pool in raw.values() for row in pool}
    score_fields = ("score_type", "score", "rank", "member_scores")
    by_candidate = {row["candidate_id"]: {} for row in representatives}
    for row in predictions:
        by_candidate[row["candidate_id"]][row["method"]] = {key: row[key] for key in score_fields}
    ballot_rows, decisions, details = [], [], []
    for row in representatives:
        cid = row["candidate_id"]
        decision = labels[cid]
        source_ids = row["source_candidate_ids"]
        decisions.append({"candidate_id": cid, "source_candidate_ids": source_ids, **decision,
                          "rule": {None: "mixed_source_signs", 0: "unanimous_negative", 1: "unanimous_positive"}[decision["label"]]})
        details.append({**{key: row[key] for key in IDENTITY}, "generator_id": row["generator_id"],
                        "source_generator_ids": row["source_generator_ids"], "label": decision["label"],
                        "methods": by_candidate[cid]})
        for source_id in source_ids:
            original = originals[source_id]
            ballot_rows.append({"candidate_id": source_id, "request_id": original["request_id"],
                                "group_id": original["group_id"], "vote": votes[source_id],
                                "source": original["annotation_relpath"], "prediction_candidate_id": cid})
    if len(ballot_rows) != len(votes) or {row["candidate_id"] for row in ballot_rows} != votes.keys():
        raise ValueError("Audit export does not cover every original vote exactly once")
    return ballot_rows, decisions, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != Path.cwd().resolve() / "runs" or output != args.output.absolute():
        parser.error("--output must be a fresh direct child of runs/")
    code = git("rev-parse", "HEAD")
    worktree = git("status", "--porcelain")
    output.mkdir()
    audit = FileAudit(output)
    audit.allow_outputs(EXPORTS)
    stage = "bound_inputs"
    try:
        with audit:
            freeze, draft, _ = load_freeze(SimpleNamespace(freeze_sha256=FREEZE_SHA), audit)
            snapshot = replay("test", draft, audit)
            report, identity, _, raw, pools, counts = snapshot
            predictions = fixed_predictions(freeze, snapshot, audit)
            audit.allow((APPROVAL,), "owner_authorization")
            approval = read(APPROVAL)
            evaluation_authorized(approval, SPLIT, FREEZE_SHA, PREDICTIONS_SHA)
            check_evaluation(freeze, identity, audit)
            inputs = (FREEZE, DRAFT, APPROVAL, *(PREDICTION / file for file in
                      ("predictions.jsonl", "candidate-map.jsonl", "receipt.json", "run.json")),
                      FROZEN / "split_report.json", FROZEN / "splits.jsonl", FROZEN / "test/conditions.jsonl",
                      FROZEN / "test/candidates.jsonl", *(EVALUATION / file for file in EVALUATION_HASHES))
            fingerprints = {path.as_posix(): sha_file(path) for path in inputs}
            stage = "authorized_text_votes"
            votes = read_votes(raw, report, "test", audit)
            fingerprints[LABEL_MANIFEST.as_posix()] = report["identity"]["files"]["test/labels.jsonl"]
            records = build_records(raw, pools, predictions, votes)
            stage = "write_text_review"
            for name, rows in zip(EXPORTS, records, strict=True):
                write_rows(output / name, rows)
            if any(row["operation"] == "denied" for row in audit.report()):
                raise PermissionError("Audit detected a denied file operation")
        write_json(output / "receipt.json", {
            "status": "complete", "scope": "Phase 7B official text votes for independent review only",
            "authorization_source": "2026-12-02 separate Phase 7B instruction sent by the project owner",
            "authorization": approval, "inputs_sha256": fingerprints,
            "outputs_sha256": {name: sha_file(output / name) for name in EXPORTS},
            "candidate_map_sha256": MAP_SHA, "script_sha256": sha_file(Path(__file__)), "git_commit": code,
            "git_status_porcelain": worktree, "exported_at_utc": datetime.now(timezone.utc).isoformat(),
            "coverage": {**counts, "unique_candidates": len(records[2]), "original_votes": len(records[0]),
                         "vote_signs": Counter(str(value) for value in votes.values()),
                         "adjudicated": Counter(str(row["label"]) for row in records[1])},
        })
    except Exception as error:
        write_json(output / "failure.json", {"stage": stage, "error": str(error).replace(str(Path.cwd()), "<repo>")})
        raise
    finally:
        write_json(output / "file-access-audit.json", {"scope": "Python open events during authorized text review export",
                   "entries": audit.report(), "label_gate": "bound inputs and completed evaluation checked before vote access"})


if __name__ == "__main__":
    main()

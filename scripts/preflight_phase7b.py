"""Check the owner-bound Phase 7B identities before opening test votes."""

import argparse
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

from hapticgpt.datasets import read_rows, sha_file, write_json
from hapticgpt.text_reward.formal_access import FileAudit
from hapticgpt.text_reward.formal_v2 import (
    DRAFT, FREEZE, MANIFESTS, NEURAL, candidate_mapping, load_freeze, open_models, read, replay,
    verify_predictions,
)
from verify_phase7a import git, preservation, require, verify_prediction_audit


SPLIT = "phase1-b4b58c038c5debb9bc447f818420ff9e0aff1435ca373ccee42684f056e6635b"
FREEZE_SHA = "1b08913879688830168870a69c706d5a930ee20376f7c1f70392acfea6dd8101"
PREDICTIONS_SHA = "4314753e4ebc001e3da75b996f0a86f3b6f6e433fac1ed9fc6b02be9996f3a98"
MAP_SHA = "bdde36233d8ac4a1af6a813de52afd455306cfa353d1588d90d52d1371150e24"
PHASE7A = "9be048a8233e03e7e095a1d9a0d695383f4c710e"
PREDICTION = Path("runs/phase7a-test-prediction")
APPROVAL = Path("runs/owner-authorizations/phase7b-text-evaluation.json")
PREDICTION_FILES = ("predictions.jsonl", "candidate-map.jsonl", "receipt.json", "run.json",
                    "coverage.json", "preflight.json", "file-access-audit.json")


def approval_fields():
    return {"operation": "official_text_label_evaluation", "partition": "test", "approved_by": "project_owner",
            "split_id": SPLIT, "freeze_sha256": FREEZE_SHA, "predictions_sha256": PREDICTIONS_SHA}


def fixed_predictions(freeze, snapshot, audit):
    _, identity, _, raw, pools, counts = snapshot
    files = [PREDICTION / name for name in PREDICTION_FILES]
    audit.allow(files, "fixed_predictions")
    predictions, mapping, receipt, run = files[:4]
    require(identity["split_id"] == SPLIT and counts == {"prompts": 49, "groups": 49, "raw_candidates": 488},
            "owner-bound test coverage")
    expected = {**identity, "partition": "test", "freeze_sha256": FREEZE_SHA, "predictions_sha256": PREDICTIONS_SHA,
                "candidate_map_sha256": MAP_SHA, "labels_opened": False}
    require(read(receipt) == expected, "exact Phase 7A receipt")
    record = read(run)
    require(all(record[key] == value for key, value in expected.items()) and record["status"] == "complete"
            and record["operation"] == "predict" and not record["git_status_porcelain"]
            and record["git_commit"] == "98deff4213617a17eae6add57d3023a04f21a12e", "Phase 7A run identity")
    require(sha_file(predictions) == PREDICTIONS_SHA and sha_file(mapping) == MAP_SHA, "fixed prediction and map hashes")
    require(read_rows(mapping) == candidate_mapping(raw, pools), "original candidate mapping")
    rows = read_rows(predictions)
    scores = verify_predictions(rows, pools, freeze["registered_methods"])
    require(len(scores) == 13 and all(len(one) == 488 for one in scores.values()) and len(rows) == 6344
            and sum(len(row["member_scores"] or []) for row in rows) == 11712, "prediction and member coverage")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    require(git("rev-parse", "v0.9.0-phase7a^{commit}").decode().strip() == PHASE7A, "Phase 7A tag")
    head = git("rev-parse", "HEAD").decode().strip()
    status = git("status", "--porcelain").decode().strip()
    preserved = preservation()
    require(preserved == read(Path("runs/phase7a-checks/final-verification.json"))["preservation"],
            "independent Phase 7A V1 and Phase 6 preservation record")
    archive = Path("review/HapticGPT_Phase_7A_Review.zip")
    with ZipFile(archive) as bundle:
        originals = {p.as_posix(): sha256(bundle.read(p.as_posix())).hexdigest()
                     for p in [FREEZE, DRAFT, *(PREDICTION / name for name in PREDICTION_FILES)]}
    for path, identity in originals.items():
        require(sha_file(Path(path)) == identity, f"unchanged from Phase 7A review: {path}")
    audit = FileAudit(args.output.parent.resolve())
    with audit:
        freeze, draft, _ = load_freeze(SimpleNamespace(freeze_sha256=FREEZE_SHA), audit)
        snapshot = replay("test", draft, audit)
        validation = replay("validation", draft, audit)
        fixed_predictions(freeze, snapshot, audit)
        prediction_audit = verify_prediction_audit(PREDICTION)
        report = snapshot[0]
        expected_preflight = {"status": "verified", "freeze_sha256": FREEZE_SHA, **snapshot[1],
            "manifest_sha256": {name: report["identity"]["files"][f"test/{name}"] for name in MANIFESTS},
            "dataset": draft["dataset"], "resource_sha256": freeze["resource_sha256"],
            "source_sha256_lf": freeze["source_sha256_lf"], "checkpoint_metadata_validated": draft["secondary_models"]}
        require(read(PREDICTION / "preflight.json") == expected_preflight, "original Phase 7A preflight record")
        training = read(Path("runs/phase6-matrix/config.json"))
        checkpoint_metadata = {}
        for name in NEURAL:
            manifest = draft["secondary_models"][name]
            audit.allow([entry["path"] for entry in manifest["members"]], "checkpoint")
            models, _ = open_models(manifest, "cpu")
            for (_, state), member in zip(models, manifest["members"], strict=True):
                require(state["spec"] == training["experiments"][name] and state["features"] == draft["feature_config"]
                        and state["tfidf_options"] == draft["tfidf_options"] and state["epoch"] == member["epoch"],
                        f"frozen model and feature metadata: {member['path']}")
                checkpoint_metadata[member["path"]] = member
    left, right = ([row for pool in data[3].values() for row in pool] for data in (validation, snapshot))
    overlap = {field: len({row[field] for row in left} & {row[field] for row in right}) for field in
               ("candidate_id", "request_id", "group_id", "raw_sha256", "canonical_sha256")}
    require(not any(overlap.values()) and len(checkpoint_metadata) == 24, "isolation or formal checkpoint inventory")
    access = audit.report()
    require(not any(row["operation"] == "denied" or Path(row["path"]).name == "labels.jsonl" for row in access),
            "preflight must be label-free")
    write_json(args.output, {"status": "passed", "phase7a_commit": PHASE7A, "git_commit": head, "git_status": status,
               "preservation": preserved, "original_review_member_sha256": originals, "owner_bound_identity": approval_fields(),
               "source_sha256_lf": freeze["source_sha256_lf"], "resource_sha256": freeze["resource_sha256"],
               "formal_checkpoint_metadata": checkpoint_metadata, "prediction_audit": prediction_audit,
               "validation_test_overlap": overlap, "primary": freeze["primary_comparison"],
               "secondary": freeze["secondary_comparisons"], "bootstrap": draft["group_bootstrap"],
               "conclusions": freeze["conclusions"], "preflight_file_access": access})


if __name__ == "__main__":
    main()

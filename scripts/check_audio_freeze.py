"""Verify the Phase 4A formal freeze without accessing the Test partition."""

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess

import numpy as np
import torch

from hapticgpt.audio_reward import evaluation
from hapticgpt.datasets import ALGORITHMS, relative_file, sha_file, write_json
from hapticgpt.splits import verify_split

from audio_diagnostics import ROOT, load_json


FREEZE_SHA = "3e754e7255b2ad574e591b7b25f3fbd28f6533a4124dda9448c913b4b49c397c"
DEVELOPMENT_MANIFESTS = ("conditions.jsonl", "candidates.jsonl", "labels.jsonl")


def require(condition, resource):
    if not condition:
        raise ValueError(f"formal freeze mismatch: {resource}")


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def git_blob(commit, path):
    return git("show", f"{commit}:{path}")


def lf_sha(content):
    return sha256(content.replace(b"\r\n", b"\n")).hexdigest()


def check(config, directory, lock):
    torch.set_num_threads(4)
    freeze_path = ROOT / config["freeze"]
    require(sha_file(freeze_path) == FREEZE_SHA, freeze_path)
    frozen = evaluation.load_freeze(freeze_path)
    original = git("rev-parse", f"{config['frozen_git_ref']}^{{commit}}").decode().strip()
    require(sha256(git_blob(original, config["freeze"])).hexdigest() == FREEZE_SHA, "original Git freeze")
    execution_commit = frozen["code_git_commit"]
    sources = frozen["code_files_sha256"]
    tree = git("ls-tree", "-r", "--name-only", execution_commit, "--", "src/hapticgpt").decode().splitlines()
    require(set(sources) == {path for path in tree if path.endswith(".py")}, "source inventory")
    for path, digest in sources.items():
        require(lf_sha(git_blob(execution_commit, path)) == digest, f"execution commit {path}")
    protocol = frozen["protocol"]
    digest = lf_sha(git_blob(original, protocol["path"]))
    require(digest == protocol["sha256_lf"], f"protocol at {original}")
    protocol_status = dict(protocol, git_commit=original,
                           working_tree_matches=lf_sha((ROOT / protocol["path"]).read_bytes()) == digest)
    training = ROOT / config["training_config"]
    training_hash = frozen["training_config_sha256"]
    require(sha_file(training) == training_hash, training)
    require(sha256(git_blob(original, config["training_config"])).hexdigest() == training_hash,
            f"training config at {original}")
    training_config = load_json(training)
    require(training_config["features"] == frozen["feature_config"]
            and training_config["training"]["seeds"] == frozen["seeds"]
            and all(frozen["policy"][key] == value for key, value in training_config["statistics"].items()),
            "feature, seed and metric settings")
    validation = ROOT / config["validation_reference"]
    require(sha_file(validation / "summary.json") == frozen["validation_summary_sha256"], "validation summary")
    reference = load_json(validation / "summary.json")
    require(frozen["primary_model"] == "dual-ensemble"
            and set(frozen["models"]) == {f"{name}-ensemble" for name, spec in training_config["experiments"].items()
                                         if spec.get("kind") != "baselines"}
            and frozen["primary_model"] in reference and "best_fixed" in reference, "validation model registry")
    reports = {split: verify_split(directory, split, DEVELOPMENT_MANIFESTS) for split in ("train", "validation")}
    split = dict(split_id=reports["train"]["split_id"], split_sha256=reports["train"]["split_sha256"],
                 split_report_sha256=sha_file(directory / "split_report.json"))
    require(split == frozen["split"] == {key: lock[key] for key in split}
            and reports["train"] == reports["validation"]
            and reports["train"]["identity"]["config"] == frozen["data_snapshot"], "split or data identity")
    baseline_path = ROOT / config["baseline_reference"]
    fits = load_json(baseline_path)
    require(fits == frozen["baseline_fit"], "baseline fit differs from archived fitted values")
    require(set(fits["generator_mean"]) == set(ALGORITHMS)
            and fits["best_fixed"]["generator_id"] == max(fits["generator_mean"], key=fits["generator_mean"].get)
            and fits["best_fixed"]["train_mean"] == fits["generator_mean"]["pitchmatch"], "fixed baselines")
    for name, width in (("context_ridge", 18), ("haptic_ridge", 18), ("audio_haptic_ridge", 41)):
        fit = fits[name]
        require(fit["alpha"] == training_config["ridge_alpha"]
                and np.isfinite([fit["intercept"], fit["alpha"]]).all()
                and all(len(fit[key]) == width and np.isfinite(fit[key]).all() for key in ("mean", "scale", "weight"))
                and all(value > 0 for value in fit["scale"]), name)
    checkpoints = []
    for name, record in frozen["models"].items():
        identity = record["identity"]
        require(identity["spec"] == training_config["experiments"][name.removesuffix("-ensemble")]
                and identity["feature_config"] == training_config["features"], f"{name} training identity")
        scorer = evaluation.load_scorer(frozen, name, ROOT, "cpu")
        for expected, actual, (model, scaler) in zip(record["members"], scorer.members, scorer.loaded):
            require(actual["epoch"] == expected["epoch"]
                    and sum(param.numel() for param in model.parameters()) == expected["parameters"],
                    f"{name} member seed {expected['seed']} parameters/epoch")
            require(set(scaler) == set(identity["shapes"]), f"{name} scaler keys")
            for key, shape in identity["shapes"].items():
                width = shape[-2] if key.endswith("_spectrum") else shape[-1]
                require(all(len(scaler[key][field]) == width and np.isfinite(scaler[key][field]).all()
                            for field in ("mean", "scale")) and all(value > 0 for value in scaler[key]["scale"]),
                        f"{name} scaler {key}")
            relative_file(expected["path"], ".pt")
            checkpoints.append({"model": name, **expected})
    require(len(checkpoints) == len({row["path"] for row in checkpoints}) == 24
            and len({row["sha256"] for row in checkpoints}) == 24, "24 unique checkpoints")
    return {"status": "passed", "freeze_sha256": FREEZE_SHA, "code_git_commit": execution_commit,
            "source_files_sha256": sources, "protocol": protocol_status, "training_config_sha256": training_hash,
            "validation_summary_sha256": frozen["validation_summary_sha256"], "split": split,
            "development_manifest_sha256": {f"{part}/{name}": reports[part]["identity"]["files"][f"{part}/{name}"]
                                           for part in reports for name in DEVELOPMENT_MANIFESTS},
            "checkpoint_count": len(checkpoints), "checkpoints": checkpoints,
            "baseline_names": sorted(fits), "baseline_reference_sha256": sha_file(baseline_path),
            "primary_model": frozen["primary_model"], "primary_control": frozen["policy"]["primary_control"],
            "formal_partition_files_opened": [], "formal_predictions_created": False, "approval_created": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/reward/phase4a-extra.json")
    parser.add_argument("--frozen", type=Path, default=ROOT / "data/splits/phase1")
    parser.add_argument("--lock", type=Path, default=ROOT / "configs/data/phase1-lock.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = check(load_json(args.config), args.frozen, load_json(args.lock))
    write_json(args.output, result)
    print(f"Verified {len(result['source_files_sha256'])} sources, {result['checkpoint_count']} checkpoints, "
          f"{len(result['baseline_names'])} baselines and the frozen protocol/split.")


if __name__ == "__main__":
    main()

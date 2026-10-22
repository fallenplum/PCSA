"""Freeze source-label access, then prepare fit/selection labels exactly once."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import reference_transfer_common as c


def label_read_manifest(manifest, binding):
    provenance = c.read(c.qualified.upstream_paths()["point_provenance"])
    entries = provenance["entries"]
    if provenance.get("status") != "PASS" or len({e["battery_id"] for e in entries}) != len(entries):
        raise RuntimeError("SOURCE_PROVENANCE_DUPLICATE_OR_NOT_PASS")
    index = {entry["battery_id"]: entry for entry in entries}
    selected = {}
    for fold in manifest["folds"]:
        for role, original in (("fit", "train"), ("selection", "val")):
            original_role = manifest["source_roles"][fold["task"]][original]
            for uid in fold["roles"][role]:
                if uid not in original_role["ids"] or uid not in index:
                    raise RuntimeError("LABEL_ID_NOT_IN_EXACT_ORIGINAL_SOURCE_ROLE")
                if [r for r in index[uid]["source_target_roles"] if r.get("task") == fold["task"]] != [{"task": fold["task"], "role": original}]:
                    raise RuntimeError("REGISTERED_SOURCE_TARGET_ROLE_CONFLICT")
                cell = manifest["source_cells"][uid]
                expected = cell["traces"]["target"]
                if uid not in selected:
                    path = c.qualified.resolve_trace(index[uid], "target")
                    if path.relative_to(c.qualified.SOURCE_ROOT).as_posix() != expected["path"] or c.sha(path) != expected["sha256"]:
                        raise RuntimeError("SOURCE_TARGET_TRACE_NOT_QUALIFIED_OR_CHANGED")
                    selected[uid] = {"battery_id": uid, "domain": cell["domain"],
                                     "target_path": expected["path"], "target_sha256": expected["sha256"], "roles": []}
                record = {"task": fold["task"], "original_role": original}
                if record not in selected[uid]["roles"]:
                    selected[uid]["roles"].append(record)
    return {"source_root_alias": "HCLD_C_V1", "input_qualification_sha256": binding,
            "source_cells": selected, "folds": manifest["folds"],
            "source_provenance_sha256": c.sha(c.qualified.upstream_paths()["point_provenance"]),
            "allowed_target_arrays": ["target", "mask"], "held_label_products": 0}


def check_acceptance():
    path = c.REPORT / "ENGINEERING_ACCEPTANCE.json"
    data = c.read(path)
    expected = {name: c.sha(source) for name, source in c.source_paths().items()}
    if data.get("status") != "PASS" or data.get("optimizer_updates") != 0 or data.get("source_sha256") != expected:
        raise RuntimeError("ACCEPTED_REFERENCE_TRANSFER_IMPLEMENTATION_CHANGED")


def plan():
    if c.LOCK.exists() or (c.PRIVATE / "SOURCE_LABEL_READ_MANIFEST.json").exists() or (c.PRIVATE / "PREPARATION_CLAIM.json").exists():
        raise RuntimeError("EXISTING_TRANSFER_PLAN_DO_NOT_OVERWRITE")
    check_acceptance()
    manifest, _, binding = c.verified_inputs(check_artifacts=True)
    labels = label_read_manifest(manifest, binding)
    initialization = {group: {str(seed): c.initial_identity(group, seed) for seed in c.SEEDS} for group in c.GROUPS}
    for seed in c.SEEDS:
        equal = [initialization[group][str(seed)] for group in ("H", "HM", "HMR")]
        if equal[1:] != equal[:-1] or len({initialization[group][str(seed)]["head_sha256"] for group in c.GROUPS}) != 1:
            raise RuntimeError("MATCHED_INITIALIZATION_OR_COMMON_HEAD_DISAGREES")
    c.jwrite(c.PRIVATE / "SOURCE_LABEL_READ_MANIFEST.json", labels)
    units = c.units(manifest["folds"])
    if len(units) != 288 or sum(unit["kind"] == "MLP" for unit in units) != 256:
        raise RuntimeError("EXACT_288_EXECUTION_UNITS_REQUIRED")
    lock = {"status": "FROZEN_REFERENCE_TRANSFER_SOURCE_DOMAIN_HELD", "date": "2026-10-23",
            "contract": c.CONTRACT, "units": units, "groups": list(c.GROUPS), "seeds": list(c.SEEDS),
            "environment": c.runtime_environment(),
            "ridge_alphas": list(c.RIDGE_ALPHAS), "execution_units": 288, "formal_model_fits": 416,
            "neural_fits": 256, "ridge_fits": 160,
            "code_sha256": {name: c.sha(path) for name, path in c.source_paths().items()},
            "review_sha256": {name: c.sha(path) for name, path in c.review_paths().items()},
            "acceptance_sha256": c.sha(c.REPORT / "ENGINEERING_ACCEPTANCE.json"),
            "input_qualification_sha256": binding,
            "private_label_read_manifest_sha256": c.sha(c.PRIVATE / "SOURCE_LABEL_READ_MANIFEST.json"),
            "source_target_trace_files": len(labels["source_cells"]), "initialization": initialization,
            "query_positions": c.old.query_positions().tolist(), "query_indices": c.old.query_indices().tolist(),
            "source_only": True, "historical_development_exposure_retained": True,
            "input_scaler_refits": 0, "plan_future_target_arrays_decoded": 0,
            "data_ready_requires_publication": True, "debug_optimizer_updates": 0,
            "synthetic_optimizer_updates": 0, "inner_outer_evaluations_allowed": 0}
    c.jwrite(c.LOCK, lock)
    return lock


def load_original_label(cell, counts):
    uid = cell["battery_id"]
    expected = (c.qualified.SOURCE_ROOT / "private_cells" / hashlib.sha256(uid.encode()).hexdigest() / "source_target.npz").resolve()
    path = (c.qualified.SOURCE_ROOT / cell["target_path"]).resolve()
    if (path != expected or not path.is_relative_to(c.qualified.SOURCE_ROOT.resolve()) or
            c.sha(path) != cell["target_sha256"]):
        raise RuntimeError("SOURCE_TARGET_PATH_OR_HASH_CHANGED")
    counts["source_target_file_open_attempts"] += 1
    with np.load(path, allow_pickle=False) as pack:
        values = {}
        for key in ("target", "mask"):
            values[key] = pack[key].copy()
            counts[f"{key}_arrays_decoded"] += 1
    if (values["target"].shape != (5000,) or values["target"].dtype != np.float32 or
            values["mask"].shape != (5000,) or values["mask"].dtype != np.bool_ or
            not np.isfinite(values["target"][values["mask"]]).all()):
        raise RuntimeError("SOURCE_TARGET_OR_MASK_SCHEMA_CHANGED")
    return values


def prepare(expected_lock_sha):
    if c.sha(c.LOCK) != expected_lock_sha:
        raise RuntimeError("EXPECTED_EXECUTION_LOCK_CHANGED")
    lock, lock_sha = c.verify_lock(require_data=False)
    if c.read(c.PRIVATE / "EXECUTION_LOCK_PUBLICATION.json").get("sha256") != lock_sha:
        raise RuntimeError("EXECUTION_LOCK_NOT_PUBLISHED")
    check_acceptance()
    labels = c.read(c.PRIVATE / "SOURCE_LABEL_READ_MANIFEST.json")
    manifest, _, binding = c.verified_inputs(check_artifacts=True)
    if label_read_manifest(manifest, binding) != labels:
        raise RuntimeError("SOURCE_TARGET_ROLES_OR_CONTENT_CHANGED_AFTER_PLAN")
    c.PRIVATE.mkdir(parents=True, exist_ok=True)
    with (c.PRIVATE / "PREPARATION_CLAIM.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump({"lock_sha256": lock_sha, "attempt": 1, "automatic_retries": 0}, stream)
        stream.write("\n")
    counts = {"source_target_file_open_attempts": 0, "source_target_files_completed": 0,
              "target_arrays_decoded": 0, "mask_arrays_decoded": 0, "label_products_written": 0,
              "held_label_products_written": 0, "model_fits": 0, "model_forwards": 0,
              "optimizer_updates": 0, "input_scaler_refits": 0, "RAW_arrays_decoded": 0,
              "inner_outer_array_reads": 0}
    stage = "LOAD_EXACT_REGISTERED_SOURCE_TARGETS"
    def progress(status, **position):
        c.jwrite(c.PRIVATE / "PREPARATION_LEDGER.json", {"status": status, "stage": stage,
                "lock_sha256": lock_sha, "consumption": counts, **position})
    try:
        progress("RUNNING")
        source = {}
        for uid, cell in labels["source_cells"].items():
            source[uid] = load_original_label(cell, counts)
            counts["source_target_files_completed"] += 1
            progress("RUNNING", last_source_uid=uid)
        stage = "SAVE_FIT_SELECTION_LABELS_ONLY"
        artifacts, public_folds = {}, {}
        for fold in labels["folds"]:
            directory = c.PRIVATE / "labels" / fold["fold_id"]
            if directory.exists():
                raise RuntimeError("DO_NOT_OVERWRITE_PARTIAL_LABEL_PRODUCTS")
            per_role = {}
            for role in ("fit", "selection"):
                ids = fold["roles"][role]
                domains = [labels["source_cells"][uid]["domain"] for uid in ids]
                if any(domain == fold["held_domain"] for domain in domains):
                    raise RuntimeError("HELD_DOMAIN_IN_TRAINING_LABEL_PRODUCT")
                c.old.save_npz(directory / f"{role}_labels.npz",
                    target=np.stack([source[uid]["target"] for uid in ids]),
                    mask=np.stack([source[uid]["mask"] for uid in ids]),
                    ids=np.asarray(ids, dtype=str), domains=np.asarray(domains, dtype=str))
                counts["label_products_written"] += 1
                per_role[role] = {"sha256": c.sha(directory / f"{role}_labels.npz"), "count": len(ids)}
                progress("RUNNING", last_fold=fold["fold_id"], last_role=role)
            artifacts[fold["fold_id"]] = {**per_role, "roles": {role: fold["roles"][role] for role in ("fit", "selection")}}
            public_folds[fold["fold_id"]] = per_role
        c.jwrite(c.PRIVATE / "LABEL_ARTIFACT_MANIFEST.json", {"lock_sha256": lock_sha, "folds": artifacts, "consumption": counts})
        ready = {"status": "READY_REFERENCE_TRANSFER_SOURCE_LABELS", "lock_sha256": lock_sha,
                 "private_label_manifest_sha256": lock["private_label_read_manifest_sha256"],
                 "private_artifact_manifest_sha256": c.sha(c.PRIVATE / "LABEL_ARTIFACT_MANIFEST.json"),
                 "input_qualification_sha256": binding, "folds": public_folds,
                 "consumption": counts, "input_statistics_refitted": False,
                 "source_target_whitelist": ["target", "mask"],
                 "labels_are_prepared_source_supervision_not_deployment_inputs": True,
                 "same_source_UID_can_have_different_legal_roles_across_folds": True,
                 "training_API_forbids_held_label_products": True,
                 "old_C_RAW_STOP_unchanged": True, "historical_development_exposure_retained": True}
        c.jwrite(c.PUBLIC / "DATA_READY.json", ready)
        c.jwrite(c.PRIVATE / "PREPARATION_DONE.json", {"lock_sha256": lock_sha,
                "data_ready_sha256": c.sha(c.PUBLIC / "DATA_READY.json"), "consumption": counts})
        progress("COMPLETE")
        return ready
    except BaseException as error:
        progress("FAILED")
        c.jwrite(c.PRIVATE / "PREPARATION_FAILURE.json", {"stage": stage, "error_class": type(error).__name__,
                "error": str(error), "consumption": counts})
        c.jwrite(c.PUBLIC / "PREPARATION_FAILURE.json", {"status": "STOP_LABEL_PREPARATION", "stage": stage,
                "error_class": type(error).__name__, "lock_sha256": lock_sha,
                "private_failure_sha256": c.sha(c.PRIVATE / "PREPARATION_FAILURE.json"), "consumption": counts})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "prepare"))
    parser.add_argument("--expected-lock-sha")
    args = parser.parse_args()
    if args.command == "prepare" and not args.expected_lock_sha:
        parser.error("prepare requires --expected-lock-sha")
    result = plan() if args.command == "plan" else prepare(args.expected_lock_sha)
    print(json.dumps({"status": result["status"], "new_model_fits": 0, "optimizer_updates": 0}))

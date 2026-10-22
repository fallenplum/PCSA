"""Derive the four preregistered C-native information groups; source only."""
from __future__ import annotations

import gc
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import c_raw_information_common as common
from c_raw_information_features import extract_features


def load_role(parent, task, role):
    if task not in common.TASKS or role not in ("train", "val"):
        raise RuntimeError("ONLY_REGISTERED_SOURCE_TRAIN_VAL")
    entry = common.old.task_entry(parent, task)
    path = common.old.source_path(common.old.DEFAULT_DATA_ROOT, task, role, entry)
    if common.sha(path) != entry[role]["sha256"]:
        raise RuntimeError("ORIGINAL_C_SOURCE_FILE_CHANGED")
    with np.load(path, allow_pickle=False) as archive:
        values = {key: archive[key].copy() for key in common.old.ALLOWED_ARRAYS}
        raw, point, coverage, observed = (archive[key] for key in ("RAW", "point_valid", "coverage", "observed"))
    common.old.validate_source(values, entry[role]["count"])
    if (observed.dtype != np.bool_ or observed.shape != raw.shape or
            not np.array_equal(observed, np.broadcast_to(point[:, :, :, None, :], raw.shape))):
        raise RuntimeError("C_OBSERVED_POINT_SUPPORT_DISAGREES")
    grouped = extract_features(raw, point, coverage, values["S"])
    if any(not np.array_equal(grouped[group], grouped["HMRD"][:, :common.DIMENSIONS[group]]) for group in common.GROUPS):
        raise RuntimeError("INFORMATION_GROUP_PREFIX_NOT_IDENTICAL")
    return values, grouped["HMRD"]


def main():
    torch.set_num_threads(1)
    if common.LOCK.exists():
        raise RuntimeError("DO_NOT_OVERWRITE_INFORMATION_LOCK")
    acceptance_path = common.REPORT / "ENGINEERING_ACCEPTANCE.json"
    acceptance = common.read(acceptance_path)
    if acceptance.get("status") != "PASS" or acceptance.get("optimizer_updates") != 0:
        raise RuntimeError("COMPLETE_SYNTHETIC_ACCEPTANCE_REQUIRED")
    for name, digest in acceptance["source_sha256"].items():
        if common.sha(common.ROOT / name) != digest:
            raise RuntimeError("ACCEPTED_INFORMATION_CODE_CHANGED")
    parent, parent_sha = common.old.verify_lock()
    bindings = common.upstream_bindings()
    for name, expected in parent["source_contract_binding_sha256"].items():
        if common.sha(bindings[name]) != expected:
            raise RuntimeError("ORIGINAL_PREFIX_PROVENANCE_BINDING_CHANGED")
    original_manifest = common.ROOT / parent["source_input_manifest"]["path"]
    if common.sha(original_manifest) != parent["source_input_manifest"]["sha256"]:
        raise RuntimeError("ORIGINAL_C_SOURCE_MANIFEST_CHANGED")
    ridge_path = common.old.PUBLIC / "RIDGE_SELECTION.json"
    ridge = common.read(ridge_path)
    if ridge["lock_sha256"] != parent_sha or set(ridge["selected"]) != set(common.TASKS):
        raise RuntimeError("ORIGINAL_STRONG_H_RIDGE_IDENTITY_CHANGED")
    ridge_receipts = {}
    for task, selected in ridge["selected"].items():
        path = common.old.PUBLIC / selected["unit_id"] / "source_receipt.json"
        receipt = common.read(path)
        if (receipt["status"] != "COMPLETE" or receipt["lock_sha256"] != parent_sha or
                receipt["task"] != task or receipt["source_validation"] != selected["source_validation"]):
            raise RuntimeError("REUSED_STRONG_H_SELECTION_RECEIPT_CHANGED")
        ridge_receipts[task] = {"unit_id": selected["unit_id"], "alpha": selected["alpha"],
                                "receipt_sha256": common.sha(path),
                                "source_validation": selected["source_validation"]}
    for task in parent["tasks"]:
        for role in ("train", "val"):
            path = common.old.DEFAULT_DATA_ROOT / task[role]["path"]
            if common.sha(path) != task[role]["sha256"]:
                raise RuntimeError("C_SOURCE_CHANGED_BEFORE_FEATURES")
        if common.sha(common.old.DEFAULT_DATA_ROOT / task["scaler"]["path"]) != task["scaler"]["sha256"]:
            raise RuntimeError("ORIGINAL_C_SCALER_CHANGED")
    input_manifest, initialization = [], {}
    for task in common.TASKS:
        destination = common.PRIVATE / "data" / task
        if destination.exists():
            raise RuntimeError("DO_NOT_OVERWRITE_PARTIAL_DERIVED_INFORMATION")
        train, train_features = load_role(parent, task, "train")
        val, val_features = load_role(parent, task, "val")
        if set(train["ids"].tolist()) & set(val["ids"].tolist()):
            raise RuntimeError("SOURCE_ROLES_OVERLAP")
        scaler = common.derived_scaler(train_features)
        columns = {group: np.flatnonzero(scaler["keep"][:common.DIMENSIONS[group]]).tolist()
                   for group in common.GROUPS}
        transformed = {"train": common.apply_scaler(train_features, scaler),
                       "val": common.apply_scaler(val_features, scaler)}
        for values, features in ((train, train_features), (val, val_features)):
            if not np.array_equal(values["S"], features[:, :100]):
                raise RuntimeError("CAPACITY_HISTORY_CHANGED_BY_RAW_EXTRACTION")
        destination.mkdir(parents=True)
        identity = {"task": task, "roles": {}, "group_columns": columns,
                    "original_source": common.old.task_entry(parent, task)}
        for role, values in (("train", train), ("val", val)):
            common.old.save_npz(destination / f"{role}.npz", **values, features=transformed[role])
            identity["roles"][role] = {"count": len(values["S"]),
                                       "sha256": common.sha(destination / f"{role}.npz")}
        common.old.save_npz(destination / "derived_scaler.npz", **scaler)
        original_scaler_path = common.old.DEFAULT_DATA_ROOT / identity["original_source"]["scaler"]["path"]
        (destination / "original_C_scaler.json").write_bytes(original_scaler_path.read_bytes())
        identity["derived_scaler_sha256"] = common.sha(destination / "derived_scaler.npz")
        identity["original_C_scaler_sha256"] = common.sha(destination / "original_C_scaler.json")
        input_manifest.append(identity)
        initialization[task] = {group: {str(seed): common.initial_identity(len(columns[group]), seed)
                                        for seed in common.SEEDS} for group in common.GROUPS}
        for seed in common.SEEDS:
            identities = [initialization[task][group][str(seed)] for group in common.GROUPS]
            if len({item["head_sha256"] for item in identities}) != 1:
                raise RuntimeError("COMMON_PREDICTION_HEAD_INITIALIZATION_DIFFERS")
            if any(abs(item["parameters"] - 93344) / 93344 > .005 for item in identities):
                raise RuntimeError("ACTIVE_COMPUTATION_PARAMETER_BUDGET_OUTSIDE_TOLERANCE")
        print(json.dumps({"prepared_source_task": task,
                          "input_dimensions": {group: len(columns[group]) for group in common.GROUPS},
                          "inner_arrays": 0, "outer_arrays": 0}), flush=True)
        del train, val, train_features, val_features, transformed
        gc.collect()
    own = ["c_raw_information_common.py", "c_raw_information_features.py",
           "prepare_c_raw_information.py", "run_c_raw_information.py", "finalize_c_raw_information.py"]
    paths = [f"scripts/autonomous_research_20261020/{name}" for name in own]
    paths += ["src/models/c_raw_information_baselines/model.py", "src/models/c_raw_information_baselines/__init__.py",
              "tests/test_c_raw_information_models.py", "tests/test_c_raw_information_features.py",
              "tests/test_c_raw_information_runner.py", "tests/test_c_raw_information_common.py",
              "tests/test_c_raw_information_finalize.py", "scripts/finalize_autonomous_capacity_baselines.py"]
    lock = {"status": "FROZEN_SOURCE_C_RAW_INFORMATION", "scope": "PROVIDED_C_PREFIX_SOURCE_ONLY",
            "date": "2026-10-23", "contract": common.CONTRACT, "groups": list(common.GROUPS),
            "tasks": list(common.TASKS), "seeds": list(common.SEEDS), "units": common.units(),
            "formal_fits": 32, "debug_optimizer_updates": 0, "synthetic_optimizer_updates": 0,
            "input_manifest": input_manifest, "initialization": initialization,
            "parent_lock_sha256": parent_sha, "upstream_binding_sha256": parent["source_contract_binding_sha256"],
            "original_source_manifest_sha256": common.sha(original_manifest),
            "original_ridge_selection_sha256": common.sha(ridge_path), "reused_ridge": ridge_receipts,
            "code_sha256": {name: common.sha(common.ROOT / name) for name in paths},
            "protocol_sha256": common.sha(common.REPORT / "PROTOCOL.md"),
            "acceptance_sha256": common.sha(acceptance_path),
            "query_positions": common.old.query_positions().tolist(),
            "query_indices": common.old.query_indices().tolist(),
            "inner_evaluations_allowed": 0, "outer_evaluations_allowed": 0,
            "gate": {"relative_mae_gain_vs_H_and_HMR": .03, "minimum_favorable_tasks": 3,
                     "max_relative_task_near_tau_deterioration": .05,
                     "minimum_seed_mean_battery_improvement_fraction": .55,
                     "both_seed_overall_direction_positive": True, "beats_original_H_Ridge": True},
            "environment": {"torch": torch.__version__, "numpy": np.__version__, "python": sys.version.split()[0]}}
    common.jwrite(common.LOCK, lock)
    common.jwrite(common.PUBLIC / "RUN_STATUS.json", {"status": "READY", "completed": 0,
                  "failed": 0, "not_started": 32, "optimizer_updates": 0,
                  "inner_evaluations": 0, "outer_evaluations": 0})
    common.verify_lock()
    print(json.dumps({"frozen": True, "formal_fits": 32, "optimizer_updates": 0,
                      "inner_arrays": 0, "outer_arrays": 0}), flush=True)


if __name__ == "__main__":
    main()

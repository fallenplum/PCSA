"""Zero-fit supervision/selection impact and authenticated artifact reuse ledger.

This module never imports torch, decodes a checkpoint, ranks predictions, fits a
Ridge, or changes the legacy data product.  New masks are written only below the
new private audit root.  The retained processed target values are immutable.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import numpy as np

from . import common as c
from .contracts import verify_effective_contract

INPUT_KEYS = ("RAW", "S", "physical", "soh_mask", "point_mask", "anchor", "soh_real")
IDENTITY_KEYS = ("ids", "domains", "query_cycles", "query_indices")
TARGET_KEYS = ("target_encoded", "target_mask", "provenance")
WINDOWS = {"full": (100, 5000), "near": (100, 200), "mid": (200, 500), "far": (500, 5000)}
REUSE = "REUSE_TRAINING_AND_SELECTION"
REFIT = "REFIT_REQUIRED_TRAINING_TARGET_CHANGED"
RESELECT = "RESELECT_OR_REFIT_REQUIRED_VALIDATION_CHANGED"
SENSITIVITY = "REUSE_FOR_FROZEN_SENSITIVITY_ONLY"


def _path(root, relative):
    root = Path(root).resolve()
    value = Path(relative)
    c.require(not value.is_absolute() and ":" not in str(relative) and ".." not in value.parts,
              "AUDIT_RELATIVE_ARTIFACT_REQUIRED")
    result = (root / value).resolve()
    c.require(result.is_relative_to(root), "AUDIT_PATH_ESCAPES_DECLARED_ROOT")
    return result


def _authenticated(root, item):
    path = _path(root, item["path"])
    c.require(path.is_file() and c.sha(path) == item["sha256"], "AUDIT_ARTIFACT_HASH_CHANGED")
    return path


def _identity(pack):
    return {key: np.asarray(pack[key]) for key in ("ids", "domains")}


def _support_hash(pack, mask, *, query):
    indices = c.query_indices() if query else np.arange(5000)
    selected = np.asarray(mask, dtype=bool)[:, indices]
    values = np.asarray(pack["target_encoded"])[:, indices]
    return c.array_sha({**_identity(pack), "canonical_cycles": indices + 1,
                        "target_mask": selected,
                        "effective_target_encoded": np.where(selected, values, np.float32(0))})


def _mask_hash(pack, mask, *, query):
    indices = c.query_indices() if query else np.arange(5000)
    return c.array_sha({**_identity(pack), "canonical_cycles": indices + 1,
                        "target_mask": np.asarray(mask, dtype=bool)[:, indices]})


def _domain_query_support(pack, mask):
    support = np.asarray(mask)[:, c.query_indices()]
    result = []
    for at, cycle in enumerate(c.query_cycles()):
        by_domain = {str(domain): int(support[np.asarray(pack["domains"]) == domain, at].sum())
                     for domain in sorted(set(pack["domains"]))}
        result.append({"query_cycle": int(cycle), "battery_count": int(support[:, at].sum()),
                       "domain_count": sum(value > 0 for value in by_domain.values()),
                       "by_domain": by_domain})
    return result


def compare_role_support(pack, capacity_state):
    """Compare target support only; consume no model predictions or errors."""
    target, old = np.asarray(pack["target_encoded"]), np.asarray(pack["target_mask"])
    state = np.asarray(capacity_state)
    c.require(target.shape == old.shape == state.shape and target.ndim == 2 and target.shape[1] == 5000,
              "IMPACT_DENSE_TARGET_STATE_SHAPE")
    c.require(old.dtype == np.bool_ and not old[:, :100].any(), "IMPACT_FUTURE_BOOLEAN_MASK_REQUIRED")
    c.require(np.isin(state, (0, 1, 2, 3)).all(), "IMPACT_UNKNOWN_CAPACITY_STATE")
    c.require(not np.any(old & (state == 0)), "LEGACY_TARGET_HAS_NO_CLASSIFICATION")
    c.require(np.isfinite(target[old]).all(), "IMPACT_NONFINITE_LEGACY_TARGET")
    c.require(len(pack["ids"]) == len(pack["domains"]) == len(old), "IMPACT_COHORT_LENGTH")
    revised, uncertain = old & (state == 1), old & (state == 3)
    removed = old & ~revised
    query = c.query_indices()
    values_hash = c.array_sha({**_identity(pack), "target_encoded": target})
    query_values_hash = c.array_sha({**_identity(pack), "query_cycles": c.query_cycles(),
                                    "target_encoded": target[:, query]})
    windows = {}
    for name, (left, right) in WINDOWS.items():
        m = old[:, left:right]
        s = state[:, left:right]
        windows[name] = {"old_points": int(m.sum()), "old_batteries": int(m.any(axis=1).sum()),
                         "supported_points": int((m & (s == 1)).sum()),
                         "invalid_points": int((m & (s == 2)).sum()),
                         "uncertain_points": int((m & (s == 3)).sum()),
                         "removed_points": int((m & (s != 1)).sum()),
                         "removed_batteries": int((m & (s != 1)).any(axis=1).sum())}
    by_domain = {}
    for domain in sorted(set(pack["domains"])):
        rows = np.asarray(pack["domains"]) == domain
        m, s = old[rows], state[rows]
        by_domain[str(domain)] = {"old_points": int(m.sum()),
                                 "supported_points": int((m & (s == 1)).sum()),
                                 "invalid_points": int((m & (s == 2)).sum()),
                                 "uncertain_points": int((m & (s == 3)).sum()),
                                 "removed_query_points": int((m[:, query] & (s[:, query] != 1)).sum()),
                                 "old_batteries": int(m.any(axis=1).sum()),
                                 "supported_batteries": int((m & (s == 1)).any(axis=1).sum())}
    return {
        "cohort_sha256": c.array_sha(_identity(pack)), "batteries": len(old),
        "target_values_old_sha256": values_hash, "target_values_new_sha256": values_hash,
        "target_value_changes": 0,
        "query_target_values_old_sha256": query_values_hash,
        "query_target_values_new_sha256": query_values_hash,
        "dense_mask_old_sha256": _mask_hash(pack, old, query=False),
        "dense_mask_new_sha256": _mask_hash(pack, revised, query=False),
        "dense_effective_supervision_old_sha256": _support_hash(pack, old, query=False),
        "dense_effective_supervision_new_sha256": _support_hash(pack, revised, query=False),
        "query_mask_old_sha256": _mask_hash(pack, old, query=True),
        "query_mask_new_sha256": _mask_hash(pack, revised, query=True),
        "query_effective_supervision_old_sha256": _support_hash(pack, old, query=True),
        "query_effective_supervision_new_sha256": _support_hash(pack, revised, query=True),
        "query_removed_points": int(removed[:, query].sum()),
        "query_invalid_points": int((old[:, query] & (state[:, query] == 2)).sum()),
        "query_uncertain_points": int(uncertain[:, query].sum()),
        "dense_removed_points": int(removed.sum()),
        "windows": windows, "by_domain": by_domain,
        "source_query_support_old": _domain_query_support(pack, old),
        "source_query_support_new": _domain_query_support(pack, revised),
    }


def unit_disposition(context, kind="NEURAL"):
    """Selection identity is a dependency, never inferred from a better score."""
    train, validation = context["train"], context["val"]
    train_changed = (train["query_effective_supervision_old_sha256"] !=
                     train["query_effective_supervision_new_sha256"])
    validation_changed = (validation["dense_effective_supervision_old_sha256"] !=
                          validation["dense_effective_supervision_new_sha256"])
    primary = REFIT if train_changed else RESELECT if validation_changed else REUSE
    return {"primary_disposition": primary,
            "permitted_current_use": REUSE if primary == REUSE else SENSITIVITY,
            "training_query_changed": train_changed, "source_validation_changed": validation_changed,
            "all_epoch_zero_fit_reselection_available": False if kind == "NEURAL" else None,
            "all_alpha_zero_fit_reselection_available_if_train_unchanged": kind == "RIDGE" and not train_changed,
            "reselection_performed": False, "refit_performed": False}


def _verify_files(directory, hashes):
    for name, digest in hashes.items():
        path = _path(directory, name)
        c.require(path.is_file() and c.sha(path) == digest, "LEGACY_REUSE_ARTIFACT_BYTES_CHANGED:" + name)


def artifact_inventory():
    """Authenticate old bytes, including opaque weights, without decoding them."""
    root = c.OLD_PRIVATE
    lock_path = c.OLD_ROOT / "report/causal_delta_bridge_20261028/EXECUTION_LOCK.json"
    lock_sha, lock = c.sha(lock_path), c.read(lock_path)
    public = c.OLD_ROOT / "results/causal_delta_bridge_20261028"
    c.require(lock["P0_data_manifest_sha256"] == c.sha(root / "P0_DATA_MANIFEST.json") and
              lock["P0_summary_sha256"] == c.sha(public / "P0_DATA_SUMMARY.json"),
              "OLD_LOCK_P0_DATA_IDENTITY_CHANGED")
    barrier = c.read(public / "P1B_SOURCE_COMPLETE.json")
    c.require(barrier["status"] == "ALL_REGISTERED_SOURCE_SELECTIONS_COMPLETE" and
              barrier["expected_units"] == 36 and barrier["lock_sha256"] == lock_sha,
              "OLD_FULL_SOURCE_BARRIER_IDENTITY")
    registered = {f"{task}__{arm}__seed{seed}" for task in c.TASKS for arm in c.ARMS for seed in c.SEEDS}
    c.require(len(barrier["units"]) == 36 and {u["unit_id"] for u in barrier["units"]} == registered,
              "OLD_FULL_SOURCE_MATRIX_CHANGED")
    first_path = public / "P1A_SOURCE_COMPLETE.json"
    first = c.read(first_path)
    expected_first = {f"{task}__{arm}__seed{seed}" for task in c.TASKS for arm in c.ARMS for seed in (42, 3407)}
    c.require(first["status"] == "ALL_REGISTERED_SOURCE_SELECTIONS_COMPLETE" and first["expected_units"] == 24 and
              first["lock_sha256"] == lock_sha and len(first["units"]) == 24 and
              {u["unit_id"] for u in first["units"]} == expected_first, "OLD_FIRST_SOURCE_MATRIX_CHANGED")
    complete_map = {u["unit_id"]: u for u in barrier["units"]}
    c.require(all(u == complete_map[u["unit_id"]] for u in first["units"]), "OLD_FIRST24_SOURCE_SELECTIONS_CHANGED")
    barrier_hashes = {False: c.sha(first_path), True: c.sha(public / "P1B_SOURCE_COMPLETE.json")}
    result = []
    for unit in barrier["units"]:
        uid = unit["unit_id"]
        selected = _authenticated(root, {"path": unit["selected_path"], "sha256": unit["selected_sha256"]})
        source_path = _authenticated(root, {"path": unit["receipt_path"], "sha256": unit["receipt_sha256"]})
        external_path = _authenticated(root, {"path": unit["external_receipt_path"], "sha256": unit["external_receipt_sha256"]})
        source, external = c.read(source_path), c.read(external_path)
        c.require(source["status"] == "COMPLETE" and source["unit_id"] == uid and
                  source["task"] == unit["task"] and source["arm"] == unit["arm"] and source["seed"] == unit["seed"] and
                  source["lock_sha256"] == lock_sha and source["selected_checkpoint_sha256"] == unit["selected_sha256"] and
                  external["unit_id"] == uid and type(external["actual_process_returncode"]) is int and
                  external["actual_process_returncode"] == 0 and external["receipt_sha256"] == unit["receipt_sha256"],
                  "OLD_SOURCE_RECEIPT_IDENTITY_CHANGED")
        _verify_files(source_path.parent, source["private_artifact_sha256"])
        inner_path = root / "inner" / uid / "receipt.json"
        inner = c.read(inner_path)
        c.require(inner["status"] == "COMPLETE" and inner["unit_id"] == uid and
                  inner["task"] == unit["task"] and inner["arm"] == unit["arm"] and inner["seed"] == unit["seed"] and
                  inner["lock_sha256"] == lock_sha and inner["source_receipt_sha256"] == unit["receipt_sha256"] and
                  inner["source_external_receipt_sha256"] == unit["external_receipt_sha256"] and
                  inner["source_barrier_sha256"] == barrier_hashes[unit["seed"] == 2024] and
                  inner["selected_checkpoint_sha256"] == source["selected_checkpoint_sha256"],
                  "OLD_INNER_RECEIPT_IDENTITY_CHANGED")
        _verify_files(inner_path.parent, inner["private_artifact_sha256"])
        history = c.read(source_path.parent / "history.json")
        c.require(len(history) == source["completed_epochs"], "OLD_HISTORY_EPOCH_COUNT_CHANGED")
        result.append({"unit_id": uid, "kind": "NEURAL", "task": unit["task"], "arm": unit["arm"],
                       "seed": unit["seed"], "source_receipt_sha256": c.sha(source_path),
                       "inner_receipt_sha256": c.sha(inner_path), "external_receipt_sha256": c.sha(external_path),
                       "selected_checkpoint_sha256": c.sha(selected),
                       "resume_checkpoint_sha256": source["private_artifact_sha256"]["resume.pt"],
                       "best_epoch": source["best_epoch"],
                       "completed_epochs": source["completed_epochs"], "saved_weight_states": ["selected", "resume"],
                       "all_epoch_predictions_saved": False, "all_epoch_weights_saved": False,
                       "prediction_sha256": {"train": source["private_artifact_sha256"]["source_train.npz"],
                                             "val": source["private_artifact_sha256"]["source_val.npz"],
                                             "inner": inner["private_artifact_sha256"]["predictions.npz"]}})
    for task in c.TASKS:
        for variant in c.RIDGES:
            directory = root / "ridges" / task / variant
            source_path, inner_path = directory / "receipt.json", directory / "inner_receipt.json"
            source, inner = c.read(source_path), c.read(inner_path)
            selection = c.read(directory / "alpha_selection.json")
            manifest = c.task_manifest(task)
            c.require(source["status"] == inner["status"] == "COMPLETE" and source["task"] == inner["task"] == task and
                      source["variant"] == inner["variant"] == variant and source["lock_sha256"] == inner["lock_sha256"] == lock_sha and
                      inner["source_receipt_sha256"] == c.sha(source_path) and
                      inner["source_fit_sha256"] == source["private_artifact_sha256"]["fit.pkl"] and
                      inner["source_barrier_sha256"] == barrier_hashes[False] and
                      inner["shared_scaler_sha256"] == source["shared_scaler_sha256"] and
                      inner["selected_alpha"] == source["selected_alpha"] == selection["selected_alpha"] and source["alpha_candidates"] == 9 and
                      source["data_manifest_sha256"] == c.canonical_sha(manifest) and
                      source["shared_scaler_file_sha256"] == c.sha(directory.parent / "scaler.json"),
                      "OLD_RIDGE_SOURCE_INNER_IDENTITY_CHANGED")
            _verify_files(directory, source["private_artifact_sha256"])
            _verify_files(directory, inner["private_artifact_sha256"])
            result.append({"unit_id": f"{task}__RIDGE_{variant}", "kind": "RIDGE", "task": task, "variant": variant,
                           "source_receipt_sha256": c.sha(source_path), "inner_receipt_sha256": c.sha(inner_path),
                           "selected_alpha": source["selected_alpha"], "all_nine_alpha_coefficients_saved": True,
                           "fit_sha256": source["private_artifact_sha256"]["fit.pkl"],
                           "prediction_sha256": {"train": source["private_artifact_sha256"]["source_train.npz"],
                                                 "val": source["private_artifact_sha256"]["source_val.npz"],
                                                 "inner": inner["predictions_sha256"]}})
    return {"old_lock_sha256": lock_sha, "units": result, "neural_units": 36, "ridge_units": 12,
            "weight_or_fit_deserializations": 0, "model_forwards": 0, "new_fits": 0}


def _load_census(index):
    old = c.read(c.OLD_PRIVATE / "P0_DATA_MANIFEST.json")
    c.require(set(index["cells"]) == set(old["cells"]), "CENSUS_COHORT_DIFFERS_FROM_LEGACY")
    states, summaries = {}, {}
    for bid, cell in index["cells"].items():
        c.require(cell["key"] == old["cells"][bid]["key"], "CENSUS_CELL_IDENTITY_CHANGED")
        arrays = c.load_npz(_authenticated(c.PRIVATE, cell["capacity_npz"]), ("capacity_state",))
        state = arrays["capacity_state"]
        c.require(state.shape == (5000,) and np.isin(state, (0, 1, 2, 3)).all(), "CENSUS_STATE_SCHEMA_CHANGED")
        states[bid] = state
        summaries[bid] = c.read(_authenticated(c.PRIVATE, cell["summary"]))
    return old, states, summaries


def _inner_target(pack, index):
    rows = []
    for bid in pack["ids"].astype(str):
        rows.append(c.load_npz(_authenticated(c.OLD_PRIVATE, index["cells"][bid]["target"]), TARGET_KEYS))
    return {**pack, **{key: np.stack([r[key] for r in rows]) for key in TARGET_KEYS}}


def _known_coordinate_check(index):
    path = c.OLD_PRIVATE / "ZERO_TERMINAL_LABEL_PROVENANCE.json"
    if not path.is_file():
        return {"status": "EXISTING_PROVENANCE_NOT_AVAILABLE"}
    evidence = c.read(path)
    cases, private_cases = [], []
    for case in evidence["cases"]:
        before = case["local_three_records"][-2]
        cycle = int(before["cycle"])
        memberships = []
        for task in c.TASKS:
            manifest = c.task_manifest(task)
            for role, ids in manifest["eligible_ids"].items():
                if case["battery_id"] in ids:
                    memberships.append({"task": task, "role": role})
        matches = np.flatnonzero(c.query_cycles() == cycle)
        public_case = {"case": case["case"], "preceding_provided_cycle": cycle,
                       "preceding_record_index": before["record_index"],
                       "query_membership": bool(len(matches)),
                       "query_grid_index_zero_based": int(matches[0]) if len(matches) else None,
                       "processed_positive": bool(case["processed_three_values"][-2] > 0),
                       "no_discharge": before["signals"]["discharge_samples_below_minus_001C"] == 0,
                       "copy_equal_preceding": case["processed_three_values"][-2] == case["processed_three_values"][-3],
                       "memberships": memberships}
        cases.append(public_case)
        private_cases.append({**public_case, "battery_id": case["battery_id"],
                              "record_local_capacity_ratio": before["record_local_maxQd_SOH"],
                              "processed_value": case["processed_three_values"][-2],
                              "discharge_phase_samples": before["signals"]["discharge_samples_below_minus_001C"]})
    c.write(c.PRIVATE / "KNOWN_TERMINAL_COORDINATE_EVIDENCE.json", {
        "source_sha256": c.sha(path), "cases": private_cases})
    return {"status": "EXISTING_SOURCE_EVIDENCE_COORDINATE_CHECK_ONLY",
            "source_sha256": c.sha(path), "rule_uses_case_ids": False, "cases": cases}


def endpoint_support_counts(state, legacy_last_cycle):
    """Count post-stop support candidates, without constructing new labels."""
    state = np.asarray(state)
    c.require(state.shape == (5000,) and np.isin(state, (0, 1, 2, 3)).all(), "ENDPOINT_STATE_SCHEMA")
    if legacy_last_cycle is None:
        return {"legacy_endpoint_coordinate_known": False, "within_range_records": None,
                "supported": None, "invalid": None, "uncertain": None,
                "recoverable_dense_candidate_count": None, "recoverable_query_candidate_count": None}
    c.require(not isinstance(legacy_last_cycle, bool) and int(legacy_last_cycle) == legacy_last_cycle and
              legacy_last_cycle > 0, "ENDPOINT_POSITIVE_INTEGER_COORDINATE_REQUIRED")
    cycles = np.arange(1, 5001)
    after = cycles > int(legacy_last_cycle)
    result = {"legacy_endpoint_coordinate_known": True,
              "within_range_records": int((after & (state != 0)).sum()),
              **{name: int((after & (state == code)).sum())
                 for name, code in (("supported", 1), ("invalid", 2), ("uncertain", 3))}}
    result["recoverable_dense_candidate_count"] = int((after & (cycles >= 101) & (state == 1)).sum())
    result["recoverable_query_candidate_count"] = int((after[c.query_indices()] &
                                                        (state[c.query_indices()] == 1)).sum())
    return result


def endpoint_census(old, states, summaries):
    """Only supplied-coordinate candidates are counted; crossing facts are copied."""
    rows = {}
    for bid, cell in old["cells"].items():
        receipt = c.read(_authenticated(c.OLD_PRIVATE, cell["receipt"]))
        target = receipt["target"]
        endpoint = summaries[bid].get("endpoint", {})
        status = endpoint.get("status", summaries[bid].get("endpoint_status", "endpoint_definition_unknown"))
        post_terminal = endpoint_support_counts(states[bid], target.get("legacy_last_supplied_cycle"))
        scanner_post = summaries[bid].get("post_terminal", {})
        if "within_fixed_query_range" in scanner_post:
            scanned = scanner_post["within_fixed_query_range"]
            c.require(scanned["records"] == post_terminal["within_range_records"] and
                      all(scanned[key] == post_terminal[key] for key in ("supported", "invalid", "uncertain")),
                      "SCANNER_ENDPOINT_DENSE_SUPPORT_DISAGREES")
            c.require(scanner_post["recoverable_dense_candidate_count"] == post_terminal["recoverable_dense_candidate_count"] and
                      scanner_post["recoverable_query_candidate_count"] == post_terminal["recoverable_query_candidate_count"],
                      "SCANNER_ENDPOINT_QUERY_CANDIDATES_DISAGREE")
        rows[bid] = {"domain": cell["domain"], "endpoint_status": status,
                     "scanner_endpoint_evidence": endpoint,
                     "scanner_post_terminal_evidence": scanner_post,
                     "legacy_last_supplied_cycle": target.get("legacy_last_supplied_cycle"),
                     "post_terminal": post_terminal}

    def aggregate(ids):
        subset = [rows[str(bid)] for bid in ids]
        sums = {key: sum(row["post_terminal"][key] or 0 for row in subset)
                for key in ("within_range_records", "supported", "invalid", "uncertain",
                            "recoverable_dense_candidate_count", "recoverable_query_candidate_count")}
        beyond = {key: sum(row["scanner_post_terminal_evidence"].get("beyond_fixed_query_range", {}).get(key, 0)
                           for row in subset) for key in ("records", "supported", "invalid", "uncertain")}
        return {"batteries": len(subset), "endpoint_status_counts": dict(Counter(row["endpoint_status"] for row in subset)),
                "observed_crossing_status_counts": dict(Counter(
                    row["scanner_endpoint_evidence"].get("observed_crossing_status", "unknown") for row in subset)),
                "unknown_endpoint_coordinates": sum(not row["post_terminal"]["legacy_endpoint_coordinate_known"] for row in subset),
                "batteries_with_post_stop_supported_candidates": sum(
                    bool(row["post_terminal"]["recoverable_dense_candidate_count"]) for row in subset),
                "post_terminal_within_fixed_cycle_range": sums,
                "post_terminal_beyond_fixed_cycle_range": beyond,
                "beyond_range_summary_unknown_batteries": sum(
                    "beyond_fixed_query_range" not in row["scanner_post_terminal_evidence"] for row in subset)}

    contexts = {}
    for task in c.TASKS:
        manifest = c.task_manifest(task)
        contexts[task] = {role: aggregate(ids) for role, ids in manifest["eligible_ids"].items()}
    public = {"scope": "one_record_support_census_per_registered_battery_reused_by_context",
              "unique_batteries": aggregate(rows),
              "by_domain": {domain: aggregate([bid for bid, row in rows.items() if row["domain"] == domain])
                            for domain in sorted({row["domain"] for row in rows.values()})},
              "contexts": contexts, "candidate_labels_created": 0,
              "post_terminal_supported_is_recovery_candidate_not_restored_SOH": True,
              "crossing_facts_not_inferred_from_processed_array_length": True}
    c.write(c.PRIVATE / "ENDPOINT_SUPPORT_INDEX.json", {"cells": rows})
    return public


def run_impact(census_index_path=None):
    """Run only after the independently frozen capacity-support rules exist."""
    rules = c.verify_rule_lock()
    census_path = Path(census_index_path or c.PRIVATE / "CENSUS_INDEX.json")
    census = c.read(census_path)
    c.require(census.get("status") == "COMPLETE", "COMPLETE_CENSUS_UNDER_FROZEN_RULES_REQUIRED")
    effective = verify_effective_contract(census)
    old_public = c.read(c.OLD_ROOT / "results/causal_delta_bridge_20261028/P0_DATA_SUMMARY.json")
    c.require(c.sha(c.OLD_PRIVATE / "P0_DATA_MANIFEST.json") == old_public["private_data_manifest_sha256"],
              "LEGACY_P0_INDEX_IDENTITY_CHANGED")
    old, states, summaries = _load_census(census)
    inventory = artifact_inventory()
    endpoints = endpoint_census(old, states, summaries)
    contexts, private_contexts = {}, {}
    for task in c.TASKS:
        manifest = c.task_manifest(task)
        _authenticated(c.OLD_PRIVATE, manifest["scaler"])
        item, private_item = {}, {}
        for role, file_role in (("train", "train"), ("val", "val"), ("inner", "inner_prefix")):
            record = manifest["files"][file_role]
            pack = c.load_npz(_authenticated(c.OLD_PRIVATE, record), (*INPUT_KEYS, *IDENTITY_KEYS,
                             *(TARGET_KEYS if role != "inner" else ())))
            c.require(list(pack["ids"].astype(str)) == manifest["eligible_ids"][role], "LEGACY_ROLE_COHORT_ORDER_CHANGED")
            c.require(np.array_equal(pack["query_cycles"], c.query_cycles()) and
                      np.array_equal(pack["query_indices"], c.query_indices()), "LEGACY_QUERY_GRID_CHANGED")
            input_hash = c.array_sha({k: pack[k] for k in (*INPUT_KEYS, *IDENTITY_KEYS)})
            if role == "inner": pack = _inner_target(pack, old)
            state = np.stack([states[str(bid)] for bid in pack["ids"]])
            item[role] = compare_role_support(pack, state)
            item[role]["input_old_sha256"] = input_hash
            item[role]["input_new_sha256"] = input_hash
            item[role]["legacy_role_pack_sha256"] = record["sha256"]
            item[role]["anchor_old_sha256"] = item[role]["anchor_new_sha256"] = c.array_sha({
                **_identity(pack), "anchor": pack["anchor"]})
            item[role]["input_identity_note"] = "same_authenticated_legacy_input_arrays_no_new_input_product"
            mask_path = c.PRIVATE / "masks" / task / f"{role}.npz"
            c.save_npz(mask_path, ids=pack["ids"], domains=pack["domains"], capacity_state=state,
                       mask_L=pack["target_mask"], mask_V=pack["target_mask"] & (state == 1),
                       mask_U=pack["target_mask"] & (state == 3))
            private_item[role] = {"path": mask_path.relative_to(c.PRIVATE).as_posix(), "sha256": c.sha(mask_path)}
        item["scaler_old_sha256"] = item["scaler_new_sha256"] = manifest["scaler"]["sha256"]
        item["query_grid_old_sha256"] = item["query_grid_new_sha256"] = c.array_sha(c.query_cycles())
        item["source_query_domain_count_changed_nodes"] = sum(
            a["domain_count"] != b["domain_count"] for a, b in zip(item["train"]["source_query_support_old"],
                                                                  item["train"]["source_query_support_new"]))
        contexts[task], private_contexts[task] = item, private_item
    units = []
    for unit in inventory["units"]:
        record = {**unit, **unit_disposition(contexts[unit["task"]], unit["kind"])}
        record["old_selected_predictions_reusable_for_frozen_sensitivity"] = True
        record["selected_identity_matches_new_train_and_selection_support"] = record["primary_disposition"] == REUSE
        unknown = any(contexts[unit["task"]][role]["windows"]["full"]["uncertain_points"]
                      for role in ("train", "val", "inner"))
        record["additional_dispositions"] = ["UNRESOLVED_MEASUREMENT_SEMANTICS"] if unknown else []
        candidate_count = sum(endpoints["contexts"][unit["task"]][role]
                              ["post_terminal_within_fixed_cycle_range"]["recoverable_dense_candidate_count"]
                              for role in ("train", "val", "inner"))
        if candidate_count:
            record["additional_dispositions"].append("NEW_TARGET_CONTRACT_REQUIRED")
        record["post_terminal_candidate_labels_added_to_current_protocol"] = False
        units.append(record)
    report = {"status": "COMPLETE_ZERO_FIT_SUPPORT_IMPACT", "baseline_commit": c.BASE,
              "old_P1_decision_unchanged": "P1B_DELTA_NO_GO_STOP", "census_index_sha256": c.sha(census_path),
              "rules_sha256": effective["rules_sha256"],
              "implementation_correction_sha256": effective["implementation_correction_sha256"],
              "old_data_manifest_sha256": old_public["private_data_manifest_sha256"],
              "contexts": contexts, "endpoint_support_census": endpoints,
              "known_terminal_coordinate_check": _known_coordinate_check(old),
              "target_values_modified": 0, "optimizer_updates": 0, "new_fits": 0,
              "checkpoint_deserializations": 0, "model_forwards": 0, "prediction_rankings_computed": 0,
              "outer_scoring": 0}
    reuse = {"status": "COMPLETE_REUSE_CLASSIFICATION_NO_REFITTING", "baseline_commit": c.BASE,
             "census_index_sha256": c.sha(census_path),
             "implementation_correction_sha256": effective["implementation_correction_sha256"],
             "old_lock_sha256": inventory["old_lock_sha256"], "units": units,
             "primary_disposition_counts": dict(Counter(row["primary_disposition"] for row in units)),
             "neural_units": 36, "ridge_units": 12, "new_fits": 0, "reselection_performed": False,
             "checkpoint_or_fit_deserializations": 0,
             "neural_reselection_limit": "only_selected_and_final_resume; no_all_epoch_prediction_or_weight_archive",
             "ridge_reselection_limit": "nine_alpha_coefficients_retained; only_unchanged_training_queries_allow_zero_refit_reselection; not_performed"}
    c.write(c.PRIVATE / "IMPACT_MASK_INDEX.json", {"tasks": private_contexts})
    c.write(c.PUBLIC / "TRAIN_SELECTION_SCORE_IMPACT.json", report)
    c.write(c.PUBLIC / "UNIT_REUSE_AND_REFIT.json", reuse)
    _write_report(report, reuse)
    return {"impact": report, "reuse": reuse}


def _write_report(report, reuse):
    lines = ["# 训练、选模与评分支持影响", "", "本表只比较目标支持，不计算预测排名。原 P1B NO-GO 保留，新增训练、重选、模型前向均为 0。", "",
             "输入、anchor、scaler、固定 query 与各角色电池顺序保持原认证工件；保留点的 processed 标签值不变。有效监督哈希同时包含身份、坐标、mask 和被 mask 选中的标签，因此能识别仅移除监督点的变化。", "",
             "|Context|训练 query 移除|source-val 点移除|inner 点移除|训练 query 支持域数变化节点|", "|---|---:|---:|---:|---:|"]
    for task, item in report["contexts"].items():
        lines.append(f"|{task}|{item['train']['query_removed_points']}|{item['val']['dense_removed_points']}|{item['inner']['dense_removed_points']}|{item['source_query_domain_count_changed_nodes']}|")
    lines += ["", "## 复用边界", "", "|分类|单元数|", "|---|---:|"]
    for name, count in reuse["primary_disposition_counts"].items(): lines.append(f"|{name}|{count}|")
    endpoint = report["endpoint_support_census"]["unique_batteries"]
    lines += ["", "## 终点后支持候选", "",
              f"在固定 cycle101–5000 内，原终点后的容量观测支持候选共 {endpoint['post_terminal_within_fixed_cycle_range']['supported']} 点，涉及 {endpoint['batteries_with_post_stop_supported_candidates']} 块电池；其中固定 query 候选 {endpoint['post_terminal_within_fixed_cycle_range']['recoverable_query_candidate_count']} 点。这些不是已恢复 SOH 标签，也未进入当前 V mask。", "",
              "终点状态直接沿用冻结 record-local 审计的证据；不根据 processed 长度推断真实 EOL，不把未知终止原因解释为无信息右删失。", "",
              "神经模型每单元只保留 selected 与最终 resume 两个状态及 selected 的 train/val/inner 预测；history 是聚合指标，不能据此重建全 epoch 的新支持排名。", "",
              "Ridge 的认证 fit 工件保留九个 alpha 的全部系数。仅在训练 query 完全不变时，具备零重新拟合而重算九候选的能力；本任务未执行 alpha 重选。若训练 query 改变，N/A/D 和三组 Ridge 均需相同 context 的新合同重建。", "",
              "优势：精确区分评分、选模与训练依赖，避免把全部工件作废。风险：原权重接受过旧支持监督；冻结权重敏感性结果不能替代已受影响合同的公平重训。未知容量语义保留为附加状态，不抵消已确认的监督变化。", ""]
    c.REPORT.mkdir(parents=True, exist_ok=True)
    (c.REPORT / "TRAIN_SELECTION_SCORE_IMPACT.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")

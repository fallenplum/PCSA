"""Strict signal-only inputs, original-record labels, and frozen support projection.

The old corpus defines labels and record coordinates, not encoder features.
Only the authenticated C cache's RAW/point_valid members are decoded as inputs.
Physical identities, scalers and numerical arrays stay under the private root.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path

import numpy as np

from . import common as c


TASK_ID = "K100_PROVIDED_RECORDS_VIQ_ONLY"
CORPUS_SHA = "431eedc5b6a93f1d43a3fe7671a2873a3469faa12cfcefa5cd34d282939c997d"
BRIDGE_MANIFEST_SHA = "f15e1f9916e8c16b9e0f63557e67937621264ee21228012d49e462f306217b4e"
SUPPORT_CENSUS_SHA = "ff509b2c43678b9afd96a706928fc6c09634448df427256e231a595bf2d472ad"
SUPPORT_RULES_SHA = "6cd30ebbda51a1ce5bfd55da1f7c0fe4215b8b98c8e897fd06fcdcf69538bb85"
SCALER_ARITHMETIC = "STABLE_WITHIN_CELL_M2_PARALLEL_COMBINE_V1"
SPLIT_SHAS = {
    "HUST": "34a21b759c927f786484b3fb96aeda7d987759e2402657b8601832e56ab838c6",
    "RWTH": "ab0a2aae6ff4d05b27f81587fa80d913714d5d9838e3932849b40be679b9731e",
    "ISU_ILCC": "6f4493ab125507730101ccd23d70c28e3ab97f93a05446106441af1b47e59640",
    "MATR": "603a654838cf6bd1f071e9853a9c7187b2a7913bcb69c34520d15574e82b8089"}
ORIGINAL_C_ROOT = c.ROOT.parent / "_hcld_observation_dynamics_worktree"
OLD_DATA_ROOT = c.ROOT.parent / "battery-tsfm-bdtf-paper/data/paper_canonical_data_v1"
BRIDGE_PRIVATE = c.ROOT.parent / "_causal_delta_bridge_20261028_worktree/.cache/causal_delta_bridge_20261028"
SUPPORT_ROOT = c.ROOT.parent / "_target_validity_worktree"
SUPPORT_PRIVATE = SUPPORT_ROOT / ".cache/target_observation_validity_20261028"
PUBLIC = c.PUBLIC
REPORT = c.REPORT


def _authenticated(base, record):
    base = Path(base).resolve()
    path = (base / record["path"]).resolve()
    c.require(path.is_relative_to(base) and c.sha(path) == record["sha256"], "AUTHENTICATED_DATA_ARTIFACT_CHANGED")
    return path


def _array_sha(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + str(tuple(a.shape)).encode() + a.tobytes()).hexdigest()


def signal_inputs(cached):
    """No other member, including SOH, capacity denominator or future, is used."""
    values = np.asarray(cached["RAW"])
    mask = np.asarray(cached["point_valid"])
    c.require(values.shape == (100, 2, 3, 150) and values.dtype == np.float32,
              "C_RAW_SHAPE_OR_DTYPE_CHANGED")
    c.require(mask.shape == (100, 2, 150) and mask.dtype == np.bool_, "EXPLICIT_C_POINT_MASK_REQUIRED")
    value = np.transpose(values, (0, 1, 3, 2))
    c.require(np.isfinite(value[mask]).all(), "NONFINITE_OBSERVED_SIGNAL")
    return np.where(mask[..., None], value, np.float32(0)).astype(np.float32), mask.copy()


def signal_statistics(raw, mask):
    """Three channel totals pooled across records, phases and supported points."""
    a, m = np.asarray(raw), np.asarray(mask)
    c.require(a.shape[-1] == 3 and a.shape[:-1] == m.shape and m.dtype == np.bool_, "SIGNAL_STATS_GEOMETRY")
    c.require(np.isfinite(a[m]).all(), "NONFINITE_OBSERVED_SIGNAL")
    safe = np.where(m[..., None], a, 0.).astype(np.float64)
    axes = tuple(range(safe.ndim - 1))
    observed = a[m].astype(np.float64)
    c.require(len(observed) > 0, "NO_OBSERVED_PREFIX_SIGNAL")
    mean = observed.mean(0)
    return {"count": [len(observed)] * 3, "sum": safe.sum(axes).tolist(),
            "square": np.square(safe).sum(axes).tolist(), "mean": mean.tolist(),
            "M2": np.square(observed - mean).sum(0).tolist(),
            "minimum": observed.min(0).tolist(), "maximum": observed.max(0).tolist()}


def scaler_from_statistics(statistics):
    c.require(bool(statistics), "SOURCE_TRAIN_SCALER_REQUIRES_ROWS")
    count = np.sum([r["count"] for r in statistics], axis=0, dtype=np.int64)
    c.require(count.shape == (3,) and bool((count > 0).all()), "NO_TRAIN_SUPPORT_FOR_CHANNEL")
    pooled_n = np.zeros(3, np.float64)
    mean, M2 = np.zeros(3, np.float64), np.zeros(3, np.float64)
    for row in statistics:
        n = np.asarray(row["count"], np.float64)
        shift = np.asarray(row["mean"], np.float64) - mean
        joined = pooled_n + n
        M2 += np.asarray(row["M2"], np.float64) + shift * shift * pooled_n * n / joined
        mean += shift * n / joined
        pooled_n = joined
    variance = np.maximum(M2 / pooled_n, 0.)
    minimum = np.min([r["minimum"] for r in statistics], axis=0)
    maximum = np.max([r["maximum"] for r in statistics], axis=0)
    zero = minimum == maximum
    scale = np.sqrt(variance)
    scale[zero] = 1.
    c.require(np.isfinite(mean).all() and np.isfinite(scale).all() and (scale > 0).all(), "NONFINITE_TRAIN_SCALER")
    return {"schema": "CHANNEL_POOLED_SOURCE_TRAIN_AFFINE_V1", "fit_role": "source_train_only",
            "fit_axes": ["battery", "provided_record", "phase", "storage_point"],
            "count": count.tolist(), "mean": mean.tolist(), "scale": scale.tolist(),
            "zero_variance_channels": np.flatnonzero(zero).tolist(), "zero_variance_scale": 1.,
            "point_index_specific": False, "nominal_capacity_normalization": False,
            "arithmetic": SCALER_ARITHMETIC}


def standardize(raw, mask, scaler):
    c.require(scaler["schema"] == "CHANNEL_POOLED_SOURCE_TRAIN_AFFINE_V1" and
              scaler["fit_role"] == "source_train_only", "SOURCE_TRAIN_ONLY_SCALER_REQUIRED")
    a, m = np.asarray(raw), np.asarray(mask)
    c.require(a.shape[-1] == 3 and a.shape[:-1] == m.shape and m.dtype == np.bool_, "SIGNAL_SCALER_GEOMETRY")
    c.require(np.isfinite(a[m]).all(), "NONFINITE_OBSERVED_SIGNAL")
    mean, scale = np.asarray(scaler["mean"], np.float64), np.asarray(scaler["scale"], np.float64)
    c.require(mean.shape == scale.shape == (3,) and np.isfinite(mean).all() and
              np.isfinite(scale).all() and (scale > 0).all(), "INVALID_TRAIN_SCALER")
    safe = np.where(m[..., None], a, 0.)
    return np.where(m[..., None], (safe - mean) / scale, 0.).astype(np.float32)


def project_capacity_support(processed_ordinal_index, capacity_state):
    """Project the frozen canonical observation audit onto old label row indices.

    This changes no value, coordinate, cohort or endpoint. Unsupported derived
    labels never become observations simply because the old mask was contiguous.
    """
    index, state = np.asarray(processed_ordinal_index), np.asarray(capacity_state)
    c.require(index.shape == state.shape == (5000,) and index.dtype.kind in "iu" and
              state.dtype.kind in "iu", "EXACT_SUPPORT_MAPPING_REQUIRED")
    c.require(np.isin(state, (0, 1, 2, 3)).all(), "UNKNOWN_FROZEN_CAPACITY_STATE")
    valid = index >= 0
    c.require((index[valid] < 5000).all() and len(np.unique(index[valid])) == int(valid.sum()),
              "PROCESSED_ORDINAL_MAPPING_NOT_UNIQUE")
    result = np.zeros(5000, np.uint8)
    result[index[valid]] = state[valid]
    return result


def target_masks(encoded, old_mask, projected_state):
    """Training is old support intersect confirmed capacity; scoring adds >.01."""
    y, old, state = np.asarray(encoded), np.asarray(old_mask), np.asarray(projected_state)
    c.require(y.shape == old.shape == state.shape == (5000,) and old.dtype == np.bool_, "TARGET_GEOMETRY")
    c.require(not old[:100].any() and np.isfinite(y[old]).all(), "ORIGINAL_K100_TARGET_CONTRACT")
    valid = np.flatnonzero(old)
    c.require(len(valid) > 0 and np.array_equal(valid, np.arange(100, valid[-1] + 1)), "OLD_CONTIGUOUS_MASK_CHANGED")
    loss = old & (state == 1)
    native = np.float32(.8) + np.float32(.2) * y
    score = loss & np.isfinite(native) & (native > np.float32(.01))
    legacy = old & (native > np.float32(.01))
    c.require(score.any(), "FROZEN_CELL_HAS_NO_LEGAL_FUTURE_SCORE")
    return loss, score, legacy


def _roots(output_root=None):
    return Path(output_root) if output_root is not None else c.PRIVATE


def prepare(output_root=None):
    """Authenticate existing caches and masks, fit four source-train scalers.

    No raw products are deserialized, no whole-data cleaning is repeated, and
    no model forward/fit or target performance calculation occurs here.
    """
    out = _roots(output_root)
    manifest_path = out / "DATA_MANIFEST.json"
    if manifest_path.exists():
        m = c.read(manifest_path)
        c.require(m.get("status") == "COMPLETE" and m.get("task_id") == TASK_ID, "UNKNOWN_EXISTING_DATA_MANIFEST")
        c.require(m.get("scaler_arithmetic") == SCALER_ARITHMETIC, "PRELOCK_SCALER_REVISION_MISMATCH")
        for record in m["frozen_inputs"].values():
            c.require(c.sha(Path(record["absolute_path"])) == record["sha256"], "FROZEN_DATA_IDENTITY_CHANGED")
        for fold in c.FOLDS:
            for key in ("scaler", "roles", "capacity_states"):
                _authenticated(out, m["folds"][fold][key])
        return m
    corpus = OLD_DATA_ROOT / "corpus.npz"
    c.require(c.sha(corpus) == CORPUS_SHA, "ORIGINAL_SIX_BASELINE_CORPUS_CHANGED")
    cp_path = ORIGINAL_C_ROOT / "dataset/hcld_causal_v1/PROVENANCE_MANIFEST.json"
    cp = c.read(cp_path)
    c.require(cp["status"] == "PASS" and cp["private_battery_count"] == 576, "C_PREFIX_PROVENANCE_CHANGED")
    bp_path = BRIDGE_PRIVATE / "P0_DATA_MANIFEST.json"
    c.require(c.sha(bp_path) == BRIDGE_MANIFEST_SHA, "AUTHENTICATED_BRIDGE_MANIFEST_CHANGED")
    bridge = c.read(bp_path)
    audit_path = SUPPORT_PRIVATE / "priority_v1_1/CENSUS_INDEX.json"
    c.require(c.sha(audit_path) == SUPPORT_CENSUS_SHA, "FROZEN_CAPACITY_CENSUS_CHANGED")
    audit = c.read(audit_path)
    rule_path = SUPPORT_ROOT / "report/target_observation_validity_20261028/OBSERVATION_RULES_V1_1.json"
    c.require(c.sha(rule_path) == SUPPORT_RULES_SHA, "FROZEN_CAPACITY_RULES_CHANGED")
    with np.load(corpus, allow_pickle=False) as archive:
        names = archive["battery_id"].astype(str)
        domains = archive["canonical_dataset_id"].astype(str)
        chemistry = archive["chemistry"].astype(str)
        old_y = archive["soh_trajectory"]
        old_m = archive["trajectory_mask"]
    li = np.flatnonzero(chemistry == "Li-ion")
    pos = {str(names[i]): int(i) for i in li}
    domain = {str(names[i]): str(domains[i]) for i in li}
    entries = {r["battery_id"]: r for r in cp["entries"]}
    c.require(len(pos) == 576 and set(pos) == set(entries) == set(bridge["cells"]) == set(audit["cells"]),
              "EXACT_576_ORIGINAL_IDENTITIES_REQUIRED")
    raw_groups = defaultdict(list)
    for name, entry in entries.items():
        raw_groups[entry["raw_sha256"]].append(name)
    stats, cells, states = {}, {}, {}
    support_rows, prefix_counts = [], Counter()
    for name in sorted(pos):
        e, b = entries[name], bridge["cells"][name]
        prefix_path, receipt_path = ORIGINAL_C_ROOT / e["prefix_trace_path"], ORIGINAL_C_ROOT / e["receipt_path"]
        c.require(c.sha(prefix_path) == e["prefix_trace_sha256"] and c.sha(receipt_path) == e["receipt_sha256"],
                  "C_FIRST100_PREFIX_OR_RECEIPT_CHANGED")
        receipt = c.read(receipt_path)
        coords = receipt["supplied_record_coordinates"]
        c.require(receipt["downstream_prefix_only"] is True and receipt["nominal_override_applied"] is False and
                  receipt["checks"]["full_vs_deleted_suffix_exact"] is True and
                  coords["record_index_zero_based"] == list(range(100)) and
                  len(coords["supplied_cycle_number"]) == 100 and
                  receipt["units"] == {"V": "V", "I": "A", "Q": "Ah", "time": "s"},
                  "STRICT_RECORD_LOCAL_C_PREFIX_PROVENANCE_REQUIRED")
        with np.load(prefix_path, allow_pickle=False) as z:
            # Deliberately do not decode C SOH/coverage/physical/denominators.
            raw, mask = signal_inputs({"RAW": z["RAW"], "point_valid": z["point_valid"]})
        stats[name] = signal_statistics(raw, mask)
        support_path = _authenticated(SUPPORT_PRIVATE, audit["cells"][name]["capacity_npz"])
        mapping_path = _authenticated(BRIDGE_PRIVATE, b["target"])
        with np.load(support_path, allow_pickle=False) as z:
            capacity_state = z["capacity_state"]
        with np.load(mapping_path, allow_pickle=False) as z:
            ordinal = z["processed_ordinal_index"]
            canonical_y = z["target_encoded"]
        state = project_capacity_support(ordinal, capacity_state)
        mapped = ordinal >= 0
        row = pos[name]
        c.require(np.array_equal(old_y[row, ordinal[mapped]], canonical_y[mapped]), "OLD_SIX_BASELINE_LABEL_VALUES_NOT_MATCHED")
        loss, score, legacy = target_masks(old_y[row], old_m[row], state)
        states[name] = state
        cells[name] = {"row": row, "domain": domain[name], "prefix_absolute_path": str(prefix_path),
                       "prefix_sha256": e["prefix_trace_sha256"], "receipt_absolute_path": str(receipt_path),
                       "receipt_sha256": e["receipt_sha256"], "raw_file_declared_sha256": e["raw_sha256"],
                       "capacity_support_absolute_path": str(support_path), "capacity_support_sha256": c.sha(support_path),
                       "support_mapping_absolute_path": str(mapping_path), "support_mapping_sha256": c.sha(mapping_path),
                       "input_array_sha256": _array_sha(raw), "mask_array_sha256": _array_sha(mask),
                       "capacity_state_sha256": _array_sha(state),
                       "anchor_capacity_observation_state": int(state[99])}
        prefix_counts["first100_records_with_supplied_number_gt100"] += int(np.sum(np.asarray(coords["supplied_cycle_number"], float) > 100))
        prefix_counts["cells_with_supplied_number_gt100"] += int(np.any(np.asarray(coords["supplied_cycle_number"], float) > 100))
        old_end, new_end = int(np.flatnonzero(legacy)[-1]), int(np.flatnonzero(score)[-1])
        support_rows.append({"domain": domain[name], "old_loss_points": int(old_m[row].sum()),
                             "legal_loss_points": int(loss.sum()), "old_score_points": int(legacy.sum()),
                             "legal_score_points": int(score.sum()),
                             "removed_invalid_points": int((old_m[row] & (state == 2)).sum()),
                             "removed_uncertain_points": int((old_m[row] & (state == 3)).sum()),
                             "removed_missing_points": int((old_m[row] & (state == 0)).sum()),
                             "anchor_supported": int(state[99] == 1), "anchor_state": int(state[99]),
                             "effective_score_endpoint_changed": int(old_end != new_end),
                             "effective_score_endpoint_reduction_records": old_end - new_end})
    frozen_inputs = {
        "six_baseline_corpus": {"absolute_path": str(corpus), "sha256": CORPUS_SHA},
        "C_prefix_provenance": {"absolute_path": str(cp_path), "sha256": c.sha(cp_path)},
        "bridge_mapping_manifest": {"absolute_path": str(bp_path), "sha256": BRIDGE_MANIFEST_SHA},
        "capacity_census": {"absolute_path": str(audit_path), "sha256": SUPPORT_CENSUS_SHA},
        "capacity_rules": {"absolute_path": str(rule_path), "sha256": SUPPORT_RULES_SHA}}
    manifests, public_folds = {}, []
    for fold in c.FOLDS:
        split_path = c.ROOT / "data/paper_canonical_data_v1/splits/li_lodo" / (fold + ".json")
        c.require(c.sha(split_path) == SPLIT_SHAS[fold], "BASE_COMMIT_LODO_MANIFEST_CHANGED")
        split = c.read(split_path)
        c.require(split["outer_test_dataset"] == fold and split["hash_seed"] == 20260908, "ORIGINAL_LODO_IDENTITY_CHANGED")
        roles = {role: list(split[role]) for role in ("train", "val", "test")}
        sets = [set(roles[r]) for r in roles]
        c.require(set.union(*sets) == set(pos) and all(not (a & b) for i, a in enumerate(sets) for b in sets[i + 1:]),
                  "LODO_COHORT_ROLE_OVERLAP")
        c.require(all(domain[x] == fold for x in roles["test"]) and
                  all(domain[x] != fold for x in roles["train"] + roles["val"]) and
                  len({domain[x] for x in roles["train"]}) == 9, "TRUE_NINE_SOURCE_LODO_REQUIRED")
        for duplicates in raw_groups.values():
            occupied = {role for role in roles if set(duplicates) & set(roles[role])}
            c.require(len(occupied) <= 1, "EXACT_RAW_PRODUCT_DUPLICATE_ACROSS_ROLES")
        scaler = scaler_from_statistics([stats[x] for x in roles["train"]])
        role_path, scaler_path, state_path = (out / "folds" / fold / x for x in ("roles.json", "scaler.json", "capacity_states.npz"))
        c.write(role_path, roles)
        c.write(scaler_path, scaler)
        role_names = roles["train"] + roles["val"] + roles["test"]
        c.save_npz(state_path, names=np.asarray(role_names), capacity_state=np.stack([states[n] for n in role_names]))
        rec = lambda p: {"path": p.relative_to(out).as_posix(), "sha256": c.sha(p)}
        manifests[fold] = {"roles": rec(role_path), "scaler": rec(scaler_path), "capacity_states": rec(state_path),
                           "original_split_sha256": c.sha(split_path)}
        frozen_inputs[fold + "_split"] = {"absolute_path": str(split_path), "sha256": c.sha(split_path)}
        counts = {r: len(roles[r]) for r in roles}
        public_folds.append({"target_domain": fold, "source_domain_count": 9, **counts,
                             "split_sha256": c.sha(split_path), "scaler_sha256": c.sha(scaler_path),
                             "source_train_zero_variance_channels": scaler["zero_variance_channels"],
                             "roles_sha256": c.sha(role_path)})
    manifest = {"status": "COMPLETE", "task_id": TASK_ID, "label_name": "six_baseline_original_processed_SOH",
                "label_values_changed": False, "cohort_changed": False, "stored_label_endpoints_changed": False,
                "effective_score_endpoints_can_change": True, "scaler_arithmetic": SCALER_ARITHMETIC,
                "support_rule": "original_ordinal_mask_intersect_frozen_V1_1_capacity_state1_projected_to_ordinal",
                "native_conversion": "float32(0.8)+float32(0.2)*encoded",
                "frozen_inputs": frozen_inputs, "cells": cells, "folds": manifests,
                "label_byte_access": "NPZ target member may materialize all rows; only identity/support compared at preparation; no predictions or target performance",
                "raw_file_hashes_recomputed": False, "raw_products_deserialized": 0,
                "exact_raw_sha_duplicate_groups": sum(len(v) > 1 for v in raw_groups.values()),
                "undisclosed_duplicate_physical_cell_aliases_certified_absent": False}
    c.write(out / "CELL_SIGNAL_STATISTICS.json", stats)
    c.write(out / "SUPPORT_AUDIT_PRIVATE.json", support_rows)
    c.write(manifest_path, manifest)
    if output_root is None:
        _write_public(manifest, public_folds, support_rows, dict(prefix_counts))
    return manifest


def _write_public(manifest, public_folds, support_rows, prefix_counts):
    counts = []
    for domain in sorted({r["domain"] for r in support_rows}):
        rr = [r for r in support_rows if r["domain"] == domain]
        keys = [k for k in rr[0] if k not in ("domain", "anchor_state", "effective_score_endpoint_reduction_records")]
        counts.append({"domain": domain, "cells": len(rr), **{k: sum(r[k] for r in rr) for k in keys},
                       "anchor_capacity_states": {str(k): v for k, v in sorted(Counter(r["anchor_state"] for r in rr).items())},
                       "maximum_score_endpoint_reduction_records": max(r["effective_score_endpoint_reduction_records"] for r in rr)})
    public_contract = {"status": "READY", "task_id": TASK_ID, "information_budget": "VIQ_and_inherited_observation_support_only",
                       "input_shape": [100, 2, 150, 3], "input_units": ["V", "A", "Ah"],
                       "input_members_decoded": ["C_prefix_RAW", "C_prefix_point_valid"],
                       "forbidden_encoder_fields": ["SOH", "cycle_features", "nominal_capacity", "temperature", "chemistry", "dataset_id", "future_length", "EOL"],
                       "history_coordinate": "first100_provided_ordinal_records_not_certified_physical_cycles",
                       "different_from_bridge_canonical_le100": True, "prefix_record_counts": prefix_counts,
                       "upstream_point_support_dependency": "existing_C_phase_rule_abs(I)>0.01*static_nominal_Ah; nominal not supplied to network",
                       "raw_values_normalized_by_nominal_or_full_life_DoD": False,
                       "source_scaler": "3_channels_pooled_only_source_train_all_records_phases_points; zero_std_scale1",
                       "label_values_changed": False, "stored_label_endpoint_changed": False,
                       "effective_score_endpoint_may_be_earlier": True,
                       "target_support_repair": "frozen_V1_1_capacity_observation_states_projected_to_original_ordinal_coordinates",
                       "source_anchor_auxiliary": "old_processed_label_at_ordinal_record100_only_where_projected_capacity_state1; no battery deleted; not read by encoder",
                       "source_anchor_loss": "sum(anchor_squared_error*capacity_state1)/max(1,count_capacity_state1)_within_effective_batch",
                       "legacy_baseline_formula": "last_original_mask_index_then_position>=100_and_native_target>.01",
                       "strict_score_mask": "old_mask_and_projected_capacity_state1_and_record>100_and_native_target>.01",
                       "target_byte_access_during_preparation": manifest["label_byte_access"],
                       "source_target_physical_identity_check": "ID_disjoint_and_declared_exact_raw_SHA_disjoint; hidden_aliases_not_certified",
                       "raw_products_read_or_downloaded": 0, "data_manifest_sha256": c.sha(c.PRIVATE / "DATA_MANIFEST.json")}
    c.write(REPORT / "SIGNAL_INPUT_CONTRACT.json", public_contract)
    c.write(REPORT / "FOUR_LODO_MANIFEST.json", {"status": "FROZEN_ORIGINAL_SPLITS", "task_id": TASK_ID,
            "historical_target_domains_already_exposed": True, "folds": public_folds,
            "identity_lists_private": True, "target_scoring_gate": "ALL_SOURCE_SELECTIONS_SEALED"})
    c.write(PUBLIC / "DATA_SUPPORT.json", {"status": "COMPLETE", "domains": counts,
            "no_new_label_values_or_stored_endpoints": True, "effective_score_endpoints_may_be_earlier": True,
            "no_new_data_audit_or_cleaning": True,
            "support_only_projected_from_existing_frozen_capacity_audit": True})
    rows = []
    for model in ("BatteryMFormer", "CPTransformer", "iTransformer", "CPMLP", "DLinear", "PatchTST"):
        for fold in c.FOLDS:
            rows.append({"model": model, "target_domain": fold, "status": "HISTORICAL_REFERENCE_ONLY_NOT_FAIR_MAIN_TABLE",
                         "reuse_frozen_weights_for_new_score": False,
                         "reason": "input_protocol_changed_to_native_record_local_VIQ_and_capacity_support_repaired",
                         "minimum_new_seed42_units": 1, "baseline_training_launched": False,
                         "extra_fields_in_original": "SOH" if model == "DLinear" else "SOH_and_cycle_features" if model == "BatteryMFormer" else "none_but_old_curve_preprocessing_differs"})
    path = REPORT / "BASELINE_REUSE_STATUS.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def _verify_target_seal(path):
    c.require(path is not None and Path(path).is_file(), "TARGET_LABELS_REQUIRE_SOURCE_SELECTION_SEAL")
    seal = c.read(path)
    c.require(seal.get("status") == "ALL_SOURCE_SELECTIONS_SEALED" and seal.get("phase1_complete") is True and
              seal.get("ridge_selections_complete") is True and seal.get("confirmation_decision") in ("RUN", "SKIP"),
              "INVALID_SOURCE_SELECTION_SEAL")
    expected, receipts = seal.get("expected_units"), seal.get("unit_receipts")
    neural = {r["name"] for r in c.units(False)}
    if seal["confirmation_decision"] == "RUN":
        neural.update(r["name"] for r in c.units(True))
    ridge = {fold + "_" + family for fold in c.FOLDS for family in ("RAW_SUMMARY", "PATH_SUMMARY")}
    required = neural | ridge
    c.require(isinstance(expected, list) and len(expected) == len(set(expected)) and isinstance(receipts, dict) and
              set(expected) == set(receipts) == required and
              all(isinstance(v, str) and len(v) == 64 for v in receipts.values()), "INCOMPLETE_SOURCE_SELECTION_SEAL")
    c.require(c.LOCK.is_file(), "SOURCE_SELECTION_REQUIRES_EXPERIMENT_LOCK")
    lock_sha = c.sha(c.LOCK)
    c.require(seal.get("experiment_lock_sha256") == lock_sha, "SOURCE_SELECTION_SEAL_LOCK_CHANGED")
    for name in sorted(required):
        path = c.PUBLIC / ("ridge" if name in ridge else "fits") / (name + ".json")
        c.require(path.is_file() and c.sha(path) == receipts[name], "SEALED_UNIT_RECEIPT_CHANGED")
        receipt = c.read(path)
        c.require(receipt.get("status") == "COMPLETE" and receipt.get("lock_sha256") == lock_sha,
                  "SEALED_UNIT_NOT_COMPLETE_OR_LOCK_MISMATCH")
        if name in neural:
            c.require(receipt.get("unit", {}).get("name") == name, "SEALED_NEURAL_UNIT_NAME_MISMATCH")
        else:
            c.require(receipt.get("fold", "") + "_" + receipt.get("family", "") == name,
                      "SEALED_RIDGE_UNIT_NAME_MISMATCH")
    return seal


def load_role(fold, role, output_root=None, *, with_labels=None, source_selection_seal=None):
    """Return one role, keeping source selection and target performance separate."""
    c.require(fold in c.FOLDS and role in ("train", "val", "test"), "UNKNOWN_4LODO_ROLE")
    if with_labels is None:
        with_labels = role != "test"
    if role == "test" and with_labels:
        _verify_target_seal(source_selection_seal)
    out = _roots(output_root)
    manifest = c.read(out / "DATA_MANIFEST.json")
    c.require(manifest["task_id"] == TASK_ID and manifest["status"] == "COMPLETE", "DATA_NOT_PREPARED")
    records = manifest["folds"][fold]
    roles = c.read(_authenticated(out, records["roles"]))
    scaler = c.read(_authenticated(out, records["scaler"]))
    names = roles[role]
    raw = np.empty((len(names), 100, 2, 150, 3), np.float32)
    masks = np.empty((len(names), 100, 2, 150), bool)
    for i, name in enumerate(names):
        entry = manifest["cells"][name]
        path = Path(entry["prefix_absolute_path"])
        c.require(c.sha(path) == entry["prefix_sha256"], "C_PREFIX_CHANGED_AFTER_LOCK")
        with np.load(path, allow_pickle=False) as z:
            value, mask = signal_inputs({"RAW": z["RAW"], "point_valid": z["point_valid"]})
        raw[i] = standardize(value, mask, scaler)
        masks[i] = mask
    pack = {"raw": raw, "point_mask": masks, "ids": np.asarray(names),
            "domains": np.asarray([manifest["cells"][n]["domain"] for n in names]),
            "query_records": c.queries(), "scaler_sha256": records["scaler"]["sha256"]}
    if with_labels:
        source = manifest["frozen_inputs"]["six_baseline_corpus"]
        c.require(c.sha(Path(source["absolute_path"])) == source["sha256"], "SIX_BASELINE_LABEL_CORPUS_CHANGED")
        rows = np.asarray([manifest["cells"][n]["row"] for n in names], np.int64)
        with np.load(source["absolute_path"], allow_pickle=False) as z:
            # Member decompression can materialize unreturned target rows. Only
            # the authenticated requested role is retained or enters arithmetic.
            target = z["soh_trajectory"][rows].copy()
            old_mask = z["trajectory_mask"][rows].astype(bool, copy=True)
        with np.load(_authenticated(out, records["capacity_states"]), allow_pickle=False) as z:
            table = {str(n): j for j, n in enumerate(z["names"])}
            states = z["capacity_state"][[table[n] for n in names]].copy()
        triples = [target_masks(y, old, state) for y, old, state in zip(target, old_mask, states)]
        pack.update(target_encoded=target, loss_mask=np.stack([r[0] for r in triples]),
                    score_mask=np.stack([r[1] for r in triples]), legacy_score_mask=np.stack([r[2] for r in triples]),
                    anchor_label_encoded=target[:, 99].copy(), anchor_capacity_state=states[:, 99].copy(),
                    original_target_mask=old_mask)
    return pack

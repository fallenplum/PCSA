"""Independent saved-prediction metric/selection replay; no fitting or inference.

This module deliberately does not call metrics.score/dense_from_queries. It
reconstructs native units and cell/domain/point summaries from private arrays.
Only aggregate counts, hashes and numerical tolerances leave the private cache.
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from . import common as c

WINDOWS = {"full": (101, 5000), "near": (101, 200), "mid": (201, 500),
           "far800": (501, 800), "far1000": (501, 1000), "tail": (1001, 5000)}
METRICS = ("MAPE", "MAE", "RMSE", "signed_bias", "level_MSE", "centered_MSE")


def interpolate(queries):
    value = np.asarray(queries, dtype=np.float64)
    c.require(value.ndim == 2 and value.shape[1] == 128 and np.isfinite(value).all(), "REPLAY_FINITE_128_QUERIES")
    coordinates = np.rint(np.linspace(101., 5000., 128))
    positions = np.arange(1., 5001.)
    # Explicit left/right constants reproduce the documented np.interp rule.
    return np.array([np.interp(positions, coordinates, row, left=row[0], right=row[-1]) for row in value])


def independent_score(dense, encoded, support, domains, identities):
    """Return aggregate and private cell rows, using the evaluator FP32 map."""
    dense, encoded, support = np.asarray(dense), np.asarray(encoded), np.asarray(support)
    domains, identities = np.asarray(domains).astype(str), np.asarray(identities).astype(str)
    c.require(dense.shape == encoded.shape == support.shape and dense.ndim == 2
              and dense.shape[1] == 5000 and support.dtype == np.bool_
              and domains.shape == identities.shape == (len(dense),), "REPLAY_ARRAY_GEOMETRY")
    c.require(len(set(identities)) == len(identities), "REPLAY_DUPLICATE_CELL_IDENTITY")
    c.require(np.isfinite(dense).all() and np.isfinite(encoded[support]).all(), "REPLAY_NONFINITE_VALUES")
    p = np.add(np.float32(.8), np.multiply(np.float32(.2), dense.astype(np.float32))).astype(np.float64)
    y = np.add(np.float32(.8), np.multiply(np.float32(.2), encoded.astype(np.float32))).astype(np.float64)
    legal = support & (y > .01)
    legal[:, :100] = False
    c.require(np.isfinite(p).all() and np.isfinite(y[legal]).all(), "REPLAY_NONFINITE_NATIVE")
    aggregates, all_rows = {}, []
    for window, (left, right) in WINDOWS.items():
        cells = []
        for index, identity in enumerate(identities):
            positions = np.flatnonzero(legal[index, left - 1:right]) + left - 1
            if not len(positions):
                continue
            error = p[index, positions] - y[index, positions]
            mean = float(np.sum(error, dtype=np.float64) / len(error))
            absolute = np.abs(error)
            cells.append({"battery_id": str(identity), "domain": str(domains[index]), "window": window,
                "points": int(len(positions)), "MAPE": float(100*np.sum(absolute/y[index, positions])/len(positions)),
                "MAE": float(np.sum(absolute)/len(positions)),
                "RMSE": float(math.sqrt(float(np.sum(error*error)/len(positions)))),
                "signed_bias": mean, "level_MSE": mean*mean,
                "centered_MSE": float(np.sum((error-mean)**2)/len(positions))})
        grouped = {}
        for domain in sorted(set(row["domain"] for row in cells)):
            selected = [row for row in cells if row["domain"] == domain]
            grouped[domain] = {"cells": len(selected), "points": sum(row["points"] for row in selected),
                **{key: float(sum(row[key] for row in selected)/len(selected)) for key in METRICS}}
        points = sum(row["points"] for row in cells)
        aggregates[window] = {"cells": len(cells), "points": points, "sources": grouped,
            "source_count": len(grouped),
            "point_MAPE": float(sum(row["MAPE"]*row["points"] for row in cells)/points) if points else None,
            **{key: float(sum(row[key] for row in grouped.values())/len(grouped)) if grouped else None
               for key in METRICS}}
        all_rows.extend(cells)
    return aggregates, all_rows


class Checks:
    def __init__(self):
        self.count = 0
        self.max_numeric_difference = 0.

    def compare(self, actual, expected, context="metric"):
        self.count += 1
        if isinstance(expected, dict):
            c.require(isinstance(actual, dict) and set(actual) == set(expected), "REPLAY_KEYS_MISMATCH_" + context)
            for key in expected:
                self.compare(actual[key], expected[key], context + "/" + str(key))
        elif isinstance(expected, (list, tuple)):
            c.require(type(actual) is type(expected), "REPLAY_SEQUENCE_TYPE_MISMATCH_" + context)
            c.require(len(actual) == len(expected), "REPLAY_SEQUENCE_LENGTH_MISMATCH_" + context)
            for index, (left, right) in enumerate(zip(actual, expected)):
                self.compare(left, right, context + "/" + str(index))
        elif isinstance(expected, (float, int)) and not isinstance(expected, bool):
            c.require(isinstance(actual, (float, int, np.number)), "REPLAY_NUMERIC_TYPE_" + context)
            difference = abs(float(actual)-float(expected))
            self.max_numeric_difference = max(self.max_numeric_difference, difference)
            c.require(difference <= 1e-11 * max(1., abs(float(expected))), "REPLAY_NUMERIC_MISMATCH_" + context)
        else:
            c.require(actual == expected, "REPLAY_VALUE_MISMATCH_" + context)


def expected_names(gate):
    neural = c.units(False) + (c.units(True) if gate["status"] == "RUN" else [])
    ridge = [{"name": fold + "_" + family, "fold": fold, "arm": family, "seed": None}
             for fold in c.FOLDS for family in ("RAW_SUMMARY", "PATH_SUMMARY")]
    return neural, ridge


def source_receipt(unit):
    ridge = unit["arm"] in ("RAW_SUMMARY", "PATH_SUMMARY")
    path = c.PUBLIC / ("ridge" if ridge else "fits") / (unit["name"] + ".json")
    return path, c.read(path)


def _same_role(reference, value, checks):
    order = np.argsort(np.asarray(value["ids"]).astype(str), kind="stable")
    normalized = {key: np.asarray(value[key])[order] for key in ("ids", "domains", "target_encoded", "score_mask")}
    if "legacy_score_mask" in value:
        normalized["legacy_score_mask"] = np.asarray(value["legacy_score_mask"])[order]
    if reference is not None:
        c.require(set(reference) == set(normalized), "REPLAY_ROLE_FIELD_SUPPORT_CHANGED")
        for key in reference:
            left, right = reference[key], normalized[key]
            checks.count += 1
            same = np.array_equal(left, right, equal_nan=True) if left.dtype.kind in "fc" else np.array_equal(left, right)
            c.require(same, "REPLAY_ROLE_LABEL_MASK_OR_IDENTITY_CHANGED")
    return normalized


def run():
    """Authenticate the exact sealed cohort, replay all grids and saved scores."""
    target_path = c.PUBLIC / "TARGET_RESULTS.json"
    seal_path = c.PUBLIC / "SOURCE_SELECTION_SEAL.json"
    gate_path = c.PUBLIC / "SOURCE_RESOURCE_GATE.json"
    records, seal, gate = c.read(target_path), c.read(seal_path), c.read(gate_path)
    c.require(isinstance(records, list), "REPLAY_EXPECTED_TARGET_RECORD_LIST")
    c.require(gate["status"] in ("RUN", "SKIP"), "REPLAY_UNKNOWN_RESOURCE_GATE")
    c.require(seal["status"] == "ALL_SOURCE_SELECTIONS_SEALED" and seal["phase1_complete"]
              and seal["ridge_selections_complete"] and seal["confirmation_decision"] == gate["status"], "REPLAY_SOURCE_SEAL_REQUIRED")
    neural, ridge = expected_names(gate)
    units = neural + ridge
    names = {unit["name"] for unit in units}
    c.require(set(seal["expected_units"]) == names and len(seal["expected_units"]) == len(names)
              and set(seal["unit_receipts"]) == names, "REPLAY_EXACT_SEALED_UNIT_SET")
    c.require({row["unit"]["name"] for row in records} == names and len(records) == len(names), "REPLAY_EXACT_EVALUATION_UNIT_SET")
    c.require(c.sha(c.LOCK) == seal["experiment_lock_sha256"], "REPLAY_LOCK_IDENTITY_CHANGED")
    by_name = {row["unit"]["name"]: row for row in records}
    checks, role_refs, details, per_cell = Checks(), {}, [], {"source_validation": {}, "target_test": {}, "legacy_test": {}}
    source_results = {}
    for unit in units:
        name = unit["name"]
        receipt_path, receipt = source_receipt(unit)
        is_ridge = unit["arm"] in ("RAW_SUMMARY", "PATH_SUMMARY")
        c.require(receipt["status"] == "COMPLETE" and receipt["lock_sha256"] == seal["experiment_lock_sha256"]
                  and c.sha(receipt_path) == seal["unit_receipts"][name], "REPLAY_SOURCE_RECEIPT_CHANGED")
        if is_ridge:
            c.require(receipt["fold"] == unit["fold"] and receipt["family"] == unit["arm"], "REPLAY_RIDGE_IDENTITY")
            c.require(c.sha(c.PRIVATE / "ridge" / name / "coefficients.npz") == receipt["coefficient_sha256"], "REPLAY_COEFFICIENT_ARCHIVE_CHANGED")
        else:
            c.require(receipt["unit"] == unit, "REPLAY_NEURAL_IDENTITY")
        source_path = c.PRIVATE / ("ridge" if is_ridge else "fits") / name / "source_validation.npz"
        c.require(c.sha(source_path) == receipt["validation_archive_sha256"], "REPLAY_SOURCE_ARCHIVE_CHANGED")
        source = c.load_npz(source_path)
        source_q = source["selected_queries"] if is_ridge else source["queries"]
        source_dense = interpolate(source_q)
        if not is_ridge:
            c.require(np.allclose(source_dense, source["prediction"], rtol=0., atol=1e-10), "REPLAY_SOURCE_QUERY_INTERPOLATION")
            checks.count += 1
            c.require(c.sha(c.PRIVATE / "fits" / name / "selected.pt") == receipt["selected_checkpoint_sha256"], "REPLAY_SELECTED_CHECKPOINT_CHANGED")
        calculated, cell_rows = independent_score(source_dense, source["target_encoded"], source["score_mask"], source["domains"], source["ids"])
        checks.compare(calculated, receipt["source_validation"], name+"/SOURCE_VAL")
        source_results[name] = calculated
        source_cell_count = calculated["full"]["cells"]
        per_cell["source_validation"][name] = cell_rows
        role_key = unit["fold"]+"/SOURCE_VAL"
        role_refs[role_key] = _same_role(role_refs.get(role_key), source, checks)
        if is_ridge:
            values = []
            c.require(len(source["all_alpha_queries"]) == len(c.ALPHAS) == len(receipt["grid"]), "REPLAY_NINE_ALPHA_GRID")
            for index, alpha in enumerate(c.ALPHAS):
                grid_score, _ = independent_score(interpolate(source["all_alpha_queries"][index]),
                    source["target_encoded"], source["score_mask"], source["domains"], source["ids"])
                checks.compare(grid_score, receipt["grid"][index]["source_validation"], name+"/alpha"+str(index))
                checks.compare(receipt["grid"][index]["alpha"], alpha)
                values.append(grid_score["full"]["point_MAPE"])
            best = min(values)
            chosen = max(i for i, value in enumerate(values) if value <= best + 1e-12)
            c.require(chosen == receipt["selected_index"] and c.ALPHAS[chosen] == receipt["selected_alpha"]
                      and np.array_equal(source["selected_queries"], source["all_alpha_queries"][chosen]), "REPLAY_RIDGE_RESELECTION_MISMATCH")
            checks.count += 3
        record = by_name[name]
        c.require(record["unit"] == unit and record["family"] == ("RIDGE" if is_ridge else "NEURAL"), "REPLAY_EVALUATION_UNIT_IDENTITY")
        archive_path = c.PRIVATE / "target" / (name+".npz")
        bound_sha = record.get("archive_sha256", record.get("target_archive_sha256"))
        c.require(isinstance(bound_sha, str) and c.sha(archive_path) == bound_sha, "REPLAY_EVALUATION_ARCHIVE_CHANGED")
        target = c.load_npz(archive_path)
        dense = interpolate(target["queries"])
        c.require(np.allclose(dense, target["prediction"], rtol=0., atol=1e-10), "REPLAY_TEST_QUERY_INTERPOLATION")
        checks.count += 1
        c.require(set(np.asarray(target["domains"]).astype(str)) == {unit["fold"]}, "REPLAY_HELD_OUT_SOURCE_IDENTITY")
        calculated, cell_rows = independent_score(dense, target["target_encoded"], target["score_mask"], target["domains"], target["ids"])
        legacy, legacy_rows = independent_score(dense, target["target_encoded"], target["legacy_score_mask"], target["domains"], target["ids"])
        checks.compare(calculated, record["scores"], name+"/TARGET_TEST")
        checks.compare(legacy, record["legacy_scores"], name+"/LEGACY_SUPPORT")
        per_cell["target_test"][name], per_cell["legacy_test"][name] = cell_rows, legacy_rows
        role_key = unit["fold"]+"/TARGET_TEST"
        role_refs[role_key] = _same_role(role_refs.get(role_key), target, checks)
        details.append({"unit": name, "family": record["family"], "source_cells": source_cell_count,
                        "held_out_cells": calculated["full"]["cells"], "source_archive_sha256": c.sha(source_path),
                        "evaluation_archive_sha256": c.sha(archive_path), "selected_model_sha256":
                        receipt["coefficient_sha256"] if is_ridge else receipt["selected_checkpoint_sha256"]})
    # Independently replay the source-only resource decision, without consulting
    # the target scores. The selection metric differs from the gate macro.
    gate_comparisons = {}
    for control in ("B1", "B4"):
        details_gate = []
        for fold in c.FOLDS:
            candidate = source_results[f"{fold}_B3_seed42"]["full"]
            baseline = source_results[f"{fold}_{control}_seed42"]["full"]
            details_gate.append({"fold": fold,
                "relative_MAPE_improvement": (baseline["MAPE"]-candidate["MAPE"])/baseline["MAPE"],
                "native_MAE_improvement": baseline["MAE"]-candidate["MAE"],
                "control_MAPE": baseline["MAPE"], "candidate_MAPE": candidate["MAPE"]})
        relative = float(sum(v["relative_MAPE_improvement"] for v in details_gate)/4)
        absolute = float(sum(v["native_MAE_improvement"] for v in details_gate)/4)
        positive = sum(v["relative_MAPE_improvement"] > 0 for v in details_gate)
        worst = min(v["relative_MAPE_improvement"] for v in details_gate)
        passed = relative >= .02 and absolute >= .0005 and positive >= 3 and worst >= -.05
        gate_comparisons[control] = {"contexts": details_gate, "mean_relative_MAPE_improvement": relative,
            "mean_native_MAE_improvement": absolute, "positive_contexts": positive,
            "worst_relative_MAPE_improvement": worst, "PASS": passed}
    checks.compare(gate["comparisons"], gate_comparisons, "SOURCE_RESOURCE_GATE")
    run_confirmation = all(item["PASS"] for item in gate_comparisons.values())
    checks.compare(gate["status"], "RUN" if run_confirmation else "SKIP")
    checks.compare(gate["additional_fits"], 24 if run_confirmation else 0)
    private_rows = c.PRIVATE / "replay" / "PER_CELL_METRICS.json"
    c.write(private_rows, per_cell)
    result = {"status": "PASS", "checks": checks.count,
        "maximum_numeric_difference": checks.max_numeric_difference,
        "numeric_tolerance": "1e-11_times_max_1_reference_magnitude",
        "neural_units": len(neural), "ridge_units": len(ridge), "new_training": 0,
        "refit_or_reselection_performed": False, "ridge_grid_selection_replayed": True,
        "cohort_role_groups_checked": len(role_refs),
        "metric_definition": "FP32_native_0.8_plus_0.2_encoded; cell_then_equal_source_macro; point_MAPE_separate",
        "source_gate_recomputed_without_test_scores": True,
        "source_selection_seal_sha256": c.sha(seal_path), "target_results_sha256": c.sha(target_path),
        "source_gate_sha256": c.sha(gate_path), "experiment_lock_sha256": c.sha(c.LOCK),
        "private_cell_metric_archive_sha256": c.sha(private_rows), "units": details,
        "limits": "Saved outputs and selections replayed; no independent re-training, no physical-causal or blind-domain proof."}
    c.write(c.PUBLIC / "INDEPENDENT_REPLAY.json", result)
    return result

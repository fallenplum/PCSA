"""Independent arithmetic over saved arrays, after all registered evaluations.

No scoring or aggregation function is imported from the experiment evaluator.
"""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.sr111_physical_view_v1 import common as c


WINDOWS = dict(full=(101, 5000), near=(101, 200), mid=(201, 500),
               far800=(501, 800), far1000=(501, 1000), tail=(1001, 5000))
METRICS = ("MAPE", "MAE", "RMSE")
COMPARISONS = (("R", "O"), ("R", "F"), ("O_D", "O"), ("F_D", "F"),
               ("R_D", "R"), ("R_D", "O_D"), ("R_D", "F_D"), ("R_D", "O"))


def native(values):
    return (np.float32(.8) + np.float32(.2) * np.asarray(values, dtype=np.float32)).astype(np.float64)


def average(values):
    return float(np.mean(values)) if values else None


def assert_close(actual, expected, label, deviations, atol=1e-12, rtol=1e-10):
    if actual is None or expected is None:
        if actual is not None or expected is not None:
            raise RuntimeError("MISSING_SUPPORT_MISMATCH_" + label)
        return
    difference = abs(float(actual) - float(expected))
    deviations[label] = max(deviations.get(label, 0.), difference)
    if not np.isclose(actual, expected, atol=atol, rtol=rtol):
        raise RuntimeError("INDEPENDENT_ARRAY_VALUE_MISMATCH_" + label)


def hierarchical_absolute(error, mask):
    """Explicit nested means over valid bins/phases/lags/anchors/batteries."""
    cells = []
    for cell in range(len(error)):
        anchors = []
        for anchor in range(71):
            lags = []
            for lag in range(2):
                phases = []
                for phase in range(2):
                    valid = mask[cell, anchor, lag, phase]
                    if valid.any():
                        phases.append(float(np.abs(error[cell, anchor, lag, phase, valid]).mean()))
                if phases:
                    lags.append(float(np.mean(phases)))
            if lags:
                anchors.append(float(np.mean(lags)))
        if anchors:
            cells.append(float(np.mean(anchors)))
    return average(cells), len(cells), int(mask.sum())


def independent_ols(names):
    outputs, supports = [], []
    revision = c.sha(c.ROOT / "scripts/sr111_physical_view_v1/views.py")[:16]
    for name in names:
        key = hashlib.sha256(str(name).encode()).hexdigest()
        path = c.PRIVATE / "observable_views" / revision / (key + ".npz")
        with np.load(path, allow_pickle=False) as archive:
            values = archive["bin_features"][..., 0]
            valid = archive["bin_valid"]
        prediction = np.zeros((71, 2, 2, 50), dtype=np.float64)
        supported = np.zeros(prediction.shape, dtype=bool)
        for index, anchor in enumerate(range(19, 90)):
            observed = valid[anchor - 9:anchor + 1]
            y = values[anchor - 9:anchor + 1]
            # One-based actual supplied-record indices, with an intercept.
            x = np.arange(anchor - 8, anchor + 2, dtype=np.float64)[:, None, None]
            count = observed.sum(0)
            mean_x = np.where(observed, x, 0.).sum(0) / np.maximum(count, 1)
            mean_y = np.where(observed, y, 0.).sum(0) / np.maximum(count, 1)
            centered_x = x - mean_x
            variance = np.where(observed, centered_x ** 2, 0.).sum(0)
            covariance = np.where(observed, centered_x * (y - mean_y), 0.).sum(0)
            available = (count >= 3) & (variance > 0)
            slope = covariance / np.where(available, variance, 1.)
            for lag_index, lag in enumerate((5, 10)):
                prediction[index, lag_index] = np.where(available, lag * slope, 0.)
                supported[index, lag_index] = available
        outputs.append(prediction)
        supports.append(supported)
    return np.stack(outputs), np.stack(supports)


def source_diagnostic_gate(receipts, deviations):
    values = defaultdict(list)
    for receipt in receipts:
        unit = receipt["unit"]
        if unit["arm"] != "R_D":
            continue
        folder = c.PRIVATE / "evaluations" / unit["name"]
        with np.load(folder / "source.npz", allow_pickle=False) as archive:
            prediction = archive["diagnostic"].copy()
            sigma = archive["diagnostic_sigma"].copy()
            names = archive["ids"].astype(str)
        # Saved raw FP64 labels preserve the unrounded measurement target.
        with np.load(folder / "source_probe_current.npz", allow_pickle=False) as archive:
            target = archive["target"].copy()
            mask = archive["mask"].copy()
        ols, ols_mask = independent_ols(names)
        common = mask & ols_mask
        truth = target / sigma[None, None]
        for method, estimate in (("learned", prediction), ("zero", np.zeros_like(prediction)),
                                  ("local_OLS", ols / sigma[None, None])):
            error, cells, pairs = hierarchical_absolute(estimate - truth, common)
            expected = receipt["roles"]["source"]["diagnostic"]["comparisons"]["OLS_common"][method]["standardized"]
            assert_close(error, expected["MAE"], "SOURCE_DIAGNOSTIC_" + method, deviations, atol=1e-9)
            if (cells, pairs) != (expected["cells"], expected["pairs"]):
                raise RuntimeError("SOURCE_DIAGNOSTIC_COMMON_SUPPORT_MISMATCH")
            values[(unit["fold"], method)].append(error)
    complete = all(len(values[(fold, method)]) == 3 and all(value is not None for value in values[(fold, method)])
                   for fold in c.FOLDS for method in ("learned", "zero", "local_OLS"))
    mean = {method: average([average(values[(fold, method)]) for fold in c.FOLDS]) if complete else None
            for method in ("learned", "zero", "local_OLS")}
    gains = {method: ((mean[method] - mean["learned"]) / mean[method]
                      if complete and mean[method] > 0 else None) for method in ("zero", "local_OLS")}
    return mean, gains


def write_private_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    began = time.perf_counter()
    c.verify_source_seal()
    audit = c.read(c.REPORT / "SOURCE_EXECUTION_AUDIT.json")
    if audit["status"] != "PASS" or audit["audited_complete_units"] != 72:
        raise RuntimeError("SOURCE_EXECUTION_AUDIT_PASS_REQUIRED")
    # Check every public receipt before opening even the first target array.
    receipts = []
    for unit in c.units():
        path = c.PUBLIC / "evaluation_receipts" / (unit["name"] + ".json")
        if not path.is_file():
            raise RuntimeError("ALL_72_EVALUATIONS_REQUIRED_BEFORE_ARRAY_RECALCULATION")
        receipt = c.read(path)
        if receipt["status"] != "COMPLETE" or receipt["unit"] != unit:
            raise RuntimeError("COMPLETE_REGISTERED_EVALUATION_RECEIPTS_REQUIRED")
        receipts.append(receipt)
    summary = c.read(c.REPORT / "UNIFIED_RESEARCH_RESULTS.json")
    if summary["registered_main_units"] != 72:
        raise RuntimeError("FINAL_72_UNIT_MAIN_TABLE_REQUIRED")
    cells, risks, deviations, hashes, cohorts = [], {}, {}, {}, {}
    registered = c.bindings()
    positions = np.arange(1, 5001)
    for receipt in receipts:
        unit = receipt["unit"]
        path = c.PRIVATE / "evaluations" / unit["name"] / "target.npz"
        if c.sha(path) != receipt["roles"]["target"]["archive_sha256"]:
            raise RuntimeError("TARGET_ARRAY_IDENTITY_MISMATCH")
        hashes[unit["name"]] = c.sha(path)
        with np.load(path, allow_pickle=False) as archive:
            prediction = native(archive["prediction"])
            truth = native(archive["target_encoded"])
            mask = archive["score_mask"].copy()
            names, domains = archive["ids"].astype(str), archive["domains"].astype(str)
            queries = archive["queries"].astype(np.float64)
            grid = archive["query_records"]
            if not np.array_equal(grid, c.QUERY):
                raise RuntimeError("FIXED_QUERY_GRID_CHANGED")
            interpolated = np.stack([np.interp(positions, grid, row) for row in queries])
            if not np.array_equal(archive["prediction"], interpolated):
                raise RuntimeError("INDEPENDENT_128_NODE_INTERPOLATION_MISMATCH")
        if not np.array_equal(names, registered["folds"][unit["fold"]]["target_ids"]):
            raise RuntimeError("FIXED_TARGET_ID_ORDER_MISMATCH")
        if len(names) != c.DOMAIN_COUNTS[unit["fold"]] or set(domains) != {unit["fold"]}:
            raise RuntimeError("FIXED_TARGET_COHORT_SIZE_OR_DOMAIN_MISMATCH")
        if unit["fold"] not in cohorts:
            cohorts[unit["fold"]] = dict(names=names, mask=mask, truth=truth)
        previous = cohorts[unit["fold"]]
        if (not np.array_equal(names, previous["names"]) or not np.array_equal(mask, previous["mask"])
                or not np.array_equal(truth[mask], previous["truth"][mask])):
            raise RuntimeError("SAME_TARGET_SUPPORT_AND_LABELS_REQUIRED_ACROSS_ALL_ARMS_AND_SEEDS")
        legal = mask & (truth > .01) & (positions[None] >= 101)
        for window, (first, last) in WINDOWS.items():
            selected = legal & (positions[None] >= first) & (positions[None] <= last)
            part = []
            for index, name in enumerate(names):
                valid = selected[index]
                row = dict(arm=unit["arm"], seed=unit["seed"], domain=unit["fold"],
                           battery_id=name, window=window, points=int(valid.sum()),
                           MAPE=None, MAE=None, RMSE=None)
                if valid.any():
                    error = prediction[index, valid] - truth[index, valid]
                    row.update(MAE=float(np.mean(np.abs(error))),
                        RMSE=float(np.sqrt(np.mean(error ** 2))),
                        MAPE=float(100 * np.mean(np.abs(error) / truth[index, valid])))
                cells.append(row)
                if valid.any():
                    part.append(row)
            risk = {metric: average([row[metric] for row in part]) for metric in METRICS}
            risks[(unit["arm"], unit["seed"], unit["fold"], window)] = risk
            expected = receipt["roles"]["target"]["metrics"][window]
            if expected["cells"] != len(part) or expected["points"] != int(selected.sum()):
                raise RuntimeError("TARGET_WINDOW_SCORING_SUPPORT_MISMATCH")
            for metric in METRICS:
                assert_close(risk[metric], expected["domain_equal"][metric], "UNIT_" + metric, deviations)

    original_cells = {}
    with (c.PRIVATE / "ALL_TARGET_CELL_METRICS.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            original_cells[(row["arm"], int(row["seed"]), row["domain"], row["battery_id"], row["window"])] = row
    if len(original_cells) != len(cells):
        raise RuntimeError("COMPLETE_TARGET_CELL_WINDOW_ROW_COUNT_MISMATCH")
    for row in cells:
        expected = original_cells[(row["arm"], row["seed"], row["domain"], row["battery_id"], row["window"])]
        if row["points"] != int(expected["points"]):
            raise RuntimeError("PER_CELL_WINDOW_SUPPORT_MISMATCH")
        for metric in METRICS:
            value = float(expected[metric]) if expected[metric] else None
            assert_close(row[metric], value, "CELL_" + metric, deviations)
    macros, seeded = {}, {}
    for arm in c.ARMS:
        for window in WINDOWS:
            for metric in METRICS:
                values = []
                cell_equal_values = []
                for seed in c.SEEDS:
                    domain_values = [risks[(arm, seed, domain, window)][metric] for domain in c.FOLDS]
                    value = average(domain_values) if all(value is not None for value in domain_values) else None
                    seeded[(arm, seed, window, metric)] = value
                    values.append(value)
                    expected = summary["arms"][arm][window]["seeds"][str(seed)]["domain_equal"][metric]
                    assert_close(value, expected, "SEED_MACRO_" + metric, deviations)
                    cell_equal = average([row[metric] for row in cells if row["arm"] == arm
                        and row["seed"] == seed and row["window"] == window and row["points"] > 0])
                    cell_equal_values.append(cell_equal)
                    assert_close(cell_equal, summary["arms"][arm][window]["seeds"][str(seed)]["cell_equal"][metric],
                                 "SEED_CELL_EQUAL_" + metric, deviations)
                value = average(values) if all(value is not None for value in values) else None
                spread = float(np.std(values, ddof=1)) if all(value is not None for value in values) else None
                macros[(arm, window, metric)] = value
                expected = summary["arms"][arm][window]["domain_equal_metrics"][metric]
                assert_close(value, expected["mean"], "FOUR_DOMAIN_" + metric, deviations)
                assert_close(spread, expected["seed_std"], "SEED_STD_" + metric, deviations)
                cell_equal = average([value for value in cell_equal_values if value is not None])
                assert_close(cell_equal, summary["arms"][arm][window]["cell_equal_metrics"][metric],
                             "GLOBAL_CELL_EQUAL_" + metric, deviations)

    gains = {}
    for candidate, control in COMPARISONS:
        for window in WINDOWS:
            baseline, candidate_risk = macros[(control, window, "MAPE")], macros[(candidate, window, "MAPE")]
            difference = baseline - candidate_risk if baseline is not None and candidate_risk is not None else None
            gain = difference / baseline if difference is not None and baseline > 0 else None
            expected = next(row for row in summary["comparisons"] if row["candidate"] == candidate
                            and row["control"] == control and row["window"] == window)
            assert_close(difference, expected["MAPE_improvement_percentage_points"], "PREDEFINED_PAIRED_DIFFERENCE", deviations)
            assert_close(gain, expected["relative_MAPE_improvement"], "PREDEFINED_RELATIVE_GAIN", deviations)
            if candidate == "R_D" and window == "full":
                gains[control] = gain
    checks = {}
    for control, threshold in (("O", .02), ("O_D", .01), ("F_D", .01), ("R", .01)):
        gain = gains[control]
        checks["relative_improvement_vs_" + control] = gain is not None and gain >= threshold
    domain_rows = []
    for domain in c.FOLDS:
        baseline = average([risks[("O", seed, domain, "full")]["MAPE"] for seed in c.SEEDS])
        candidate = average([risks[("R_D", seed, domain, "full")]["MAPE"] for seed in c.SEEDS])
        limit = max(.25, baseline * .05)
        domain_rows.append(dict(domain=domain, O_MAPE=baseline, R_D_MAPE=candidate,
                                improved=candidate < baseline, regression_within_bound=candidate - baseline <= limit))
    checks["domain_and_seed_consistency"] = (sum(row["improved"] for row in domain_rows) >= 3
        and all(seeded[("R_D", seed, "full", "MAPE")] < seeded[("O", seed, "full", "MAPE")] for seed in c.SEEDS))
    checks["domain_regression_bound"] = all(row["regression_within_bound"] for row in domain_rows)
    diagnostic, diagnostic_gains = source_diagnostic_gate(receipts, deviations)
    checks["source_common_diagnostic_gain"] = all(value is not None and value >= .05 for value in diagnostic_gains.values())
    original_gate = summary["research_decision"]
    if set(checks) != set(original_gate["checks"]):
        raise RuntimeError("REGISTERED_RESEARCH_CONDITION_SET_MISMATCH")
    for name, passed in checks.items():
        if passed != original_gate["checks"][name]["passed"]:
            raise RuntimeError("INDEPENDENT_RESEARCH_CONDITION_BOOLEAN_MISMATCH_" + name)
    for method, value in diagnostic.items():
        assert_close(value, original_gate["checks"]["source_common_diagnostic_gain"]["fold_equal_standardized_MAE"][method],
                     "SOURCE_GATE_" + method, deviations, atol=1e-9)
    directory = c.PRIVATE / "independent_array_recalculation"
    write_private_csv(directory / "TARGET_CELL_WINDOW_METRICS.csv", cells)
    result = dict(
        status="PASS", units=72, target_cell_window_rows=len(cells), target_domains=list(c.FOLDS),
        native_metrics=list(METRICS), six_windows=WINDOWS,
        per_cell_then_domain_then_seed_aggregation_verified=True,
        same_cohort_and_scoring_support_across_arms_and_seeds=True,
        maximum_absolute_differences=deviations, independent_research_checks=checks,
        independent_research_gate_passed=all(checks.values()),
        independent_source_common_standardized_MAE=diagnostic,
        independent_source_common_relative_gains=diagnostic_gains,
        target_archive_sha256=hashes, code_sha256=c.sha(Path(__file__)),
        source_seal_sha256=c.sha(c.REPORT / "SOURCE_SELECTIONS_SEALED.json"),
        original_scoring_or_aggregation_functions_called=False,
        additional_model_forwards=0, additional_training_updates=0, additional_probe_fits=0,
        private_labels_masks_predictions_remain_private=True,
        confidence_intervals_computed=False, wall_seconds=time.perf_counter() - began)
    c.write(c.REPORT / "INDEPENDENT_ARRAY_RECALCULATION.json", result)
    print("INDEPENDENT_ARRAY_RECALCULATION_PASS", len(cells), flush=True)


if __name__ == "__main__":
    main()

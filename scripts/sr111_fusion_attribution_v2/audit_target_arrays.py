"""Recalculate all matched target tables from saved arrays without model imports."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import median, stdev

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TAG = "sr111_fusion_attribution_v2"
OLD_TAG = "sr111_physical_view_v1"
FOLDS = {"MATR": 103, "HUST": 44, "MICH": 30, "ISU_ILCC": 142}
SEEDS = (11, 22, 33)
ARMS = ("O", "F0", "F")
WINDOWS = {"full": (101, 5000), "near": (101, 200), "mid": (201, 500),
           "far800": (501, 800), "far1000": (501, 1000), "tail": (1001, 5000)}
METRICS = ("MAPE", "MAE", "RMSE")
ANCHOR_METRICS = ("anchor_error", "anchor_MAE", "anchor_MSE", "change_MAE", "change_RMSE",
                  "change_signed_bias", "change_MSE", "MSE_cross_term", "trajectory_MSE")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def average(values):
    return sum(values) / len(values) if values else None


def native(array):
    return (.8 + .2 * array.astype(np.float32)).astype(np.float64)


def audit(root, old):
    public = root / "results" / TAG
    receipt_path = public / "FUSION_ANALYSIS_RECEIPT.json"
    receipt = read_json(receipt_path)
    assert receipt["status"] == "COMPLETE" and receipt["stage"] == "final"
    assert len(receipt["old_target_evaluations_reused"]) == 24
    assert len(receipt["f0_target_evaluations"]) == 12
    tables = {name: rows(public / name) for name in receipt["tables"]}
    for name, metadata in receipt["tables"].items():
        assert len(tables[name]) == metadata["rows"] and sha(public / name) == metadata["sha256"]
    cells, anchors, cohort, strata, domain = {}, {}, {}, {}, {}
    maximum = defaultdict(float)

    def check(expected, serialized, group):
        if expected is None:
            assert not serialized, (group, serialized)
        else:
            actual = float(serialized)
            maximum[group] = max(maximum[group], abs(expected - actual))
            assert math.isclose(expected, actual, rel_tol=1e-11, abs_tol=1e-13), (group, expected, actual)

    old_seal_path = old / "research" / OLD_TAG / "report" / "SOURCE_SELECTIONS_SEALED.json"
    new_seal_path = root / "research" / TAG / "SOURCE_SELECTIONS_SEALED.json"
    old_seal, new_seal = read_json(old_seal_path), read_json(new_seal_path)
    assert old_seal["status"] == "ALL_72_SOURCE_SELECTIONS_SEALED"
    assert new_seal["status"] == "ALL_12_F0_SOURCE_SELECTIONS_SEALED"
    units = {}
    for arm, fold, seed in product(ARMS, FOLDS, SEEDS):
        home, tag, seal, receipt_group = ((root, TAG, new_seal, "f0_target_evaluations") if arm == "F0"
                                           else (old, OLD_TAG, old_seal, "old_target_evaluations_reused"))
        unit = f"{fold}_{arm}_seed{seed}"
        fit_path = home / "results" / tag / "fits" / (unit + ".json")
        eval_path = home / "results" / tag / "evaluation_receipts" / (unit + ".json")
        fit, evaluation = read_json(fit_path), read_json(eval_path)
        assert fit["status"] == evaluation["status"] == "COMPLETE"
        assert sha(fit_path) == seal["fit_receipt_sha256"][unit]
        assert fit["selected_checkpoint_sha256"] == evaluation["selected_checkpoint_sha256"]
        assert sha(eval_path) == receipt[receipt_group][unit]["receipt_sha256"]
        folder = home / ".cache" / tag / "evaluations" / unit
        path = folder / "target.npz"
        target_receipt = evaluation["roles"]["target"]
        archive_sha = sha(path)
        assert archive_sha == target_receipt["archive_sha256"] == receipt[receipt_group][unit]["archive_sha256"]
        units[unit] = {"selected_checkpoint_sha256": fit["selected_checkpoint_sha256"],
                       "evaluation_receipt_sha256": sha(eval_path), "target_archive_sha256": archive_sha}
        if arm == "O" and seed == SEEDS[0]:
            cell_csv = folder / "target_cells.csv"
            assert sha(cell_csv) == target_receipt["cell_metrics_sha256"]
            strata[fold] = {row["battery_id"]: row["physical_support_any"] == "True"
                            for row in rows(cell_csv) if row["window"] == "full"}
        with np.load(path, allow_pickle=False) as archive:
            fields = ("ids", "domains", "target_encoded", "score_mask", "anchor_capacity_state",
                      "anchor_label_encoded", "query_records")
            observed = {key: archive[key] for key in fields}
            if fold not in cohort:
                cohort[fold] = observed
            else:
                for key, value in observed.items():
                    assert np.array_equal(value, cohort[fold][key], equal_nan=value.dtype.kind in "fc"), key
            ids = observed["ids"].astype(str)
            assert len(set(ids)) == len(ids) == FOLDS[fold]
            assert set(observed["domains"].astype(str)) == {fold}
            target = native(observed["target_encoded"])
            error = native(archive["prediction"]) - target
            anchor_error = (native(archive["anchor"]).reshape(-1)
                            - native(observed["anchor_label_encoded"]).reshape(-1))
            for window, (first, last) in WINDOWS.items():
                span = slice(first - 1, last)
                mask = observed["score_mask"][:, span] & (target[:, span] > .01)
                cell_rows, anchor_rows = {}, {}
                for idx, name in enumerate(ids):
                    support = mask[idx]
                    n = int(support.sum())
                    risk = None
                    if n:
                        residual = error[idx, span][support]
                        truth = target[idx, span][support]
                        absolute = np.abs(residual)
                        risk = (100 * np.mean(absolute / truth), np.mean(absolute), np.sqrt(np.mean(residual ** 2)))
                        if observed["anchor_capacity_state"][idx] == 1:
                            ae = anchor_error[idx]
                            change = residual - ae
                            change_mse = np.mean(change ** 2)
                            change_bias = np.mean(change)
                            anchor_rows[name] = (n, (ae, abs(ae), ae ** 2, np.mean(abs(change)),
                                                      np.sqrt(change_mse), change_bias, change_mse,
                                                      2 * ae * change_bias, np.mean(residual ** 2)))
                    cell_rows[name] = (n, risk)
                key = (arm, fold, seed, window)
                cells[key], anchors[key] = cell_rows, anchor_rows
                valid = [(points, risk) for points, risk in cell_rows.values() if points]
                domain[key] = (len(valid), sum(points for points, _ in valid),
                               [average([risk[i] for _, risk in valid]) for i in range(3)])

    assert len(cells) == 216
    assert all(len(values) == FOLDS[fold] for (_, fold, _, _), values in cells.items())
    for row in tables["FUSION_DOMAIN_SEED_WINDOW.csv"]:
        key = row["arm"], row["domain"], int(row["seed"]), row["window"]
        n, points, values = domain[key]
        assert (n, points) == (int(row["cells"]), int(row["points"]))
        for metric, value in zip(METRICS, values):
            check(value, row[metric], "domain_seed_window")
    for row in tables["FUSION_ANCHOR_CHANGE.csv"]:
        key = row["arm"], row["domain"], int(row["seed"]), row["window"]
        values = list(anchors[key].values())
        assert (len(values), sum(points for points, _ in values)) == (int(row["cells"]), int(row["points"]))
        for idx, metric in enumerate(ANCHOR_METRICS):
            check(average([risk[idx] for _, risk in values]), row[metric], "anchor_components")

    def aggregate(arm, seed, window, method):
        blocks = [domain[arm, fold, seed, window] for fold in FOLDS]
        count = sum(block[0] for block in blocks)
        points = sum(block[1] for block in blocks)
        supported = sum(block[0] > 0 for block in blocks)
        if method == "four_domain_equal":
            values = ([average([block[2][i] for block in blocks]) for i in range(3)]
                      if supported == len(FOLDS) else [None] * 3)
        else:
            assert method == "all_cell_equal"
            values = [sum(block[0] * block[2][i] for block in blocks if block[0]) / count for i in range(3)]
        return count, points, values, supported

    for row in tables["FUSION_AGGREGATE_WINDOW.csv"]:
        arm, seed, window, method = (row[key] for key in ("arm", "seed", "window", "aggregation"))
        seeds = SEEDS if seed == "mean" else (int(seed),)
        values = [aggregate(arm, s, window, method) for s in seeds]
        assert all((n, p, k) == (int(row["cells"]), int(row["points"]), int(row["supported_domains"]))
                   for n, p, _, k in values)
        for idx, metric in enumerate(METRICS):
            risks = [value[2][idx] for value in values]
            present = None not in risks
            check(average(risks) if present else None, row[metric], "pooled_aggregate")
            check(stdev(risks) if present and len(risks) == 3 else None, row[metric + "_seed_SD"], "seed_SD")

    for row in tables["FUSION_COMPONENT_DIFFERENCES.csv"]:
        fold, window, seed, method = (row[key] for key in ("domain", "window", "seed", "aggregation"))
        idx = METRICS.index(row["metric"])
        seeds = SEEDS if seed == "mean" else (int(seed),)
        risks = []
        for arm in ARMS:
            blocks = [(domain[arm, fold, s, window] if method == "within_domain_cell_equal"
                       else aggregate(arm, s, window, method)) for s in seeds]
            assert all((block[0], block[1]) == (int(row["cells"]), int(row["points"])) for block in blocks)
            values = [block[2][idx] for block in blocks]
            risk = average(values) if None not in values else None
            check(risk, row[arm], "component_risks")
            risks.append(risk)
        original, control, physics = risks
        structure, package, total = ((original - control, control - physics, original - physics)
                                     if None not in risks else (None, None, None))
        differences = ("delta_structure", "delta_physical_package", "delta_total", "additive_absolute_residual")
        for key, value in zip(differences, (structure, package, total,
                                           abs(total - structure - package) if total is not None else None)):
            check(value, row[key], "component_differences")

    def pairs(candidate, control, fold, window, metric):
        idx = METRICS.index(metric)
        results = {}
        for name in cohort[fold]["ids"].astype(str):
            treatment = [cells[candidate, fold, s, window][name] for s in SEEDS]
            baseline = [cells[control, fold, s, window][name] for s in SEEDS]
            assert len({item[0] for item in treatment + baseline}) == 1
            n = treatment[0][0]
            delta = average([b[1][idx] - t[1][idx] for t, b in zip(treatment, baseline)]) if n else None
            results[name] = (n, delta)
        return results

    for row in tables["FUSION_CELL_IMPROVEMENT.csv"]:
        keys = ("candidate", "control", "domain", "window", "metric", "physical_support")
        candidate, control, fold, window, metric, stratum = (row[k] for k in keys)
        values = [value for name, value in pairs(candidate, control, fold, window, metric).items()
                  if stratum == "all" or strata[fold][name] == (stratum == "physical_supported")]
        all_values = [value for n, value in values if n]
        improved = [value for value in all_values if value > 0]
        worsened = [value for value in all_values if value < 0]
        counts = (len(values), len(all_values), sum(points for points, _ in values), len(improved), len(worsened),
                  len(all_values) - len(improved) - len(worsened))
        count_fields = ("registered_cells", "cells", "points", "improved", "worsened", "tied")
        assert counts == tuple(int(row[key]) for key in count_fields)
        for key, value in (("improved_fraction", len(improved) / len(all_values) if all_values else None),
                           ("mean_improvement", average(all_values)),
                           ("median_improvement", median(all_values) if all_values else None),
                           ("mean_among_improved", average(improved)), ("mean_among_worsened", average(worsened))):
            check(value, row[key], "cell_improvement_and_strata")

    for row in tables["FUSION_SAME_CELL_HORIZONS.csv"]:
        keys = ("candidate", "control", "domain", "horizon", "metric")
        candidate, control, fold, horizon, metric = (row[k] for k in keys)
        near = {name: value for name, value in pairs(candidate, control, fold, "near", metric).items() if value[0]}
        far = {name: value for name, value in pairs(candidate, control, fold, horizon, metric).items() if value[0]}
        mutual = sorted(set(near) & set(far))
        counts = (len(near), len(far), len(mutual), sum(near[name][0] for name in mutual),
                  sum(far[name][0] for name in mutual))
        assert counts == tuple(int(row[k]) for k in ("near_supported_cells", "horizon_supported_cells", "cells",
                                                      "near_points", "horizon_points"))
        left, right = [near[name][1] for name in mutual], [far[name][1] for name in mutual]
        for key, value in (("near_improvement", average(left)), ("horizon_improvement", average(right)),
                           ("both_improved_fraction", average([a > 0 and b > 0 for a, b in zip(left, right)])),
                           ("conflicting_directions_fraction", average([a * b < 0 for a, b in zip(left, right)]))):
            check(value, row[key], "same_cell_horizons")

    for name in ("FUSION_DOMAIN_SEED_WINDOW.csv", "FUSION_AGGREGATE_WINDOW.csv", "FUSION_ANCHOR_CHANGE.csv"):
        assert [row for row in tables[name] if row["arm"] in ("O", "F")] == rows(public / "s0_1" / name)
    accounting = [n for part in cells.values() for n, _ in part.values()]
    return dict(status="PASS", implementation_sha256=sha(Path(__file__)),
                input_analysis_receipt_sha256=sha(receipt_path), previous_source_seal_sha256=sha(old_seal_path),
                F0_source_seal_sha256=sha(new_seal_path), units=units, units_count=len(units),
                previous_O_F_units_reused=24, F0_units=12, registered_batteries=sum(FOLDS.values()),
                accounting_rows=len(accounting), nonempty_scoring_rows=sum(n > 0 for n in accounting),
                missing_window_support_rows=sum(n == 0 for n in accounting),
                identical_cohort_labels_masks_anchors_queries=True, prior_O_F_rows_identical_to_S0_1=True,
                verified_tables=receipt["tables"], maximum_absolute_difference=dict(maximum),
                registered_absolute_tolerance=1e-13, registered_relative_tolerance=1e-11,
                original_and_new_scoring_functions_imported=False, additional_model_forwards=0,
                additional_optimizer_updates=0, confidence_intervals_computed=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--write-receipt", action="store_true")
    options = parser.parse_args()
    result = audit(options.root.resolve(), options.old_root.resolve())
    if options.write_receipt:
        destination = options.root / "research" / TAG / "TARGET_ARRAY_RECALCULATION.json"
        temporary = destination.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(destination)
    print(result["status"], result["units_count"], result["maximum_absolute_difference"], flush=True)

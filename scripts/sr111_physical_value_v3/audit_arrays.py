"""Independently replay five-model risk tables with NumPy and no model/scorer import."""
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
TAG = "sr111_physical_value_v3"
V1_TAG = "sr111_physical_view_v1"
V2_TAG = "sr111_fusion_attribution_v2"
FOLDS = {"MATR": 103, "HUST": 44, "MICH": 30, "ISU_ILCC": 142}
SEEDS = (11, 22, 33)
ARMS = ("O", "F0", "F", "F_MASK", "F_VIQ")
COMPARISONS = (("F", "F_MASK"), ("F", "F_VIQ"), ("F_MASK", "F0"),
               ("F_VIQ", "F0"), ("F", "F0"), ("F", "O"))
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
    return (np.float32(.8) + np.float32(.2) * array.astype(np.float32)).astype(np.float64)


def audit(root, v1_root, v2_root, *, stage="final"):
    public = root / "results" / TAG
    if stage == "prior":
        public /= "prior_reference"
    receipt_path = public / "VALUE_ANALYSIS_RECEIPT.json"
    receipt = read_json(receipt_path)
    assert receipt["status"] == "COMPLETE" and receipt["stage"] == stage
    assert sha(root / "configs" / TAG / "UNITS.json") == receipt["frozen_registration_sha256"]
    arms = ARMS if stage == "final" else ARMS[:3]
    comparisons = tuple(pair for pair in COMPARISONS if set(pair) <= set(arms))
    assert receipt["comparisons"] == [dict(candidate=a, control=b) for a, b in comparisons]
    assert receipt["seeded_units"] == len(arms) * len(FOLDS) * len(SEEDS)
    assert len(receipt["old_target_evaluations_reused"]) == 36
    assert len(receipt["new_target_evaluations"]) == (24 if stage == "final" else 0)
    tables = {name: rows(public / name) for name in receipt["tables"]}
    expected_table_rows = {
        "VALUE_DOMAIN_SEED_WINDOW.csv": len(arms) * 4 * 3 * 6,
        "VALUE_AGGREGATE_WINDOW.csv": len(arms) * 4 * 6 * 2,
        "VALUE_COMPARISONS.csv": len(comparisons) * 6 * 4 * 6 * 3,
        "VALUE_CELL_IMPROVEMENT.csv": len(comparisons) * 4 * 6 * 3 * 3,
        "VALUE_SAME_CELL_HORIZONS.csv": len(comparisons) * 4 * 3 * 2,
        "VALUE_ANCHOR_CHANGE.csv": len(arms) * 4 * 3 * 6,
    }
    assert set(tables) == set(expected_table_rows)
    for name, metadata in receipt["tables"].items():
        assert len(tables[name]) == metadata["rows"] == expected_table_rows[name]
        assert sha(public / name) == metadata["sha256"]
    cells, anchors, cohort, strata, domain = {}, {}, {}, {}, {}
    maximum = defaultdict(float)

    def check(expected, serialized, group):
        if expected is None:
            assert serialized == "", (group, serialized)
        else:
            actual = float(serialized)
            maximum[group] = max(maximum[group], abs(expected - actual))
            assert math.isclose(expected, actual, rel_tol=1e-11, abs_tol=1e-13), (group, expected, actual)

    seal_paths = {
        V1_TAG: v1_root / "research" / V1_TAG / "report" / "SOURCE_SELECTIONS_SEALED.json",
        V2_TAG: v2_root / "research" / V2_TAG / "SOURCE_SELECTIONS_SEALED.json",
    }
    expected_statuses = {V1_TAG: "ALL_72_SOURCE_SELECTIONS_SEALED",
                         V2_TAG: "ALL_12_F0_SOURCE_SELECTIONS_SEALED"}
    if stage == "final":
        seal_paths[TAG] = root / "research" / TAG / "SOURCE_SELECTIONS_SEALED.json"
        expected_statuses[TAG] = "ALL_24_SOURCE_SELECTIONS_SEALED"
    seals = {tag: read_json(path) for tag, path in seal_paths.items()}
    assert all(seals[tag]["status"] == expected_statuses[tag] for tag in seals)
    for tag in (V1_TAG, V2_TAG):
        assert sha(seal_paths[tag]) == receipt["prior_source_seal_sha256"][tag]
    if stage == "final":
        assert sha(seal_paths[TAG]) == receipt["new_source_seal_sha256"]
        assert len(seals[TAG]["fit_receipt_sha256"]) == 24
    units = {}
    for arm, fold, seed in product(arms, FOLDS, SEEDS):
        if arm == "F0":
            home, tag, provenance_group = v2_root, V2_TAG, "old_target_evaluations_reused"
        elif arm in ("O", "F"):
            home, tag, provenance_group = v1_root, V1_TAG, "old_target_evaluations_reused"
        else:
            home, tag, provenance_group = root, TAG, "new_target_evaluations"
        name = f"{fold}_{arm}_seed{seed}"
        fit_path = home / "results" / tag / "fits" / (name + ".json")
        eval_path = home / "results" / tag / "evaluation_receipts" / (name + ".json")
        fit, evaluation = read_json(fit_path), read_json(eval_path)
        assert fit["status"] == evaluation["status"] == "COMPLETE"
        assert fit["unit"]["name"] == evaluation["unit"]["name"] == name
        assert sha(fit_path) == seals[tag]["fit_receipt_sha256"][name]
        assert fit["selected_checkpoint_sha256"] == evaluation["selected_checkpoint_sha256"]
        assert sha(eval_path) == receipt[provenance_group][name]["receipt_sha256"]
        folder = home / ".cache" / tag / "evaluations" / name
        path = folder / "target.npz"
        target_receipt = evaluation["roles"]["target"]
        archive_sha = sha(path)
        assert archive_sha == target_receipt["archive_sha256"] == receipt[provenance_group][name]["archive_sha256"]
        units[name] = {"selected_checkpoint_sha256": fit["selected_checkpoint_sha256"],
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
                    assert value.dtype == cohort[fold][key].dtype, key
                    assert np.array_equal(value, cohort[fold][key], equal_nan=value.dtype.kind in "fc"), key
            ids = observed["ids"].astype(str)
            assert len(set(ids)) == len(ids) == FOLDS[fold]
            assert set(observed["domains"].astype(str)) == {fold}
            assert archive["prediction"].shape == observed["target_encoded"].shape == observed["score_mask"].shape
            assert archive["prediction"].shape[1] == 5000 and observed["score_mask"].dtype == np.bool_
            assert np.isfinite(archive["prediction"]).all()
            target = native(observed["target_encoded"])
            error = native(archive["prediction"]) - target
            anchor_error = native(archive["anchor"]).reshape(-1) - native(observed["anchor_label_encoded"]).reshape(-1)
            for window, (first, last) in WINDOWS.items():
                span = slice(first - 1, last)
                mask = observed["score_mask"][:, span] & (target[:, span] > .01)
                cell_rows, anchor_rows = {}, {}
                for idx, battery_id in enumerate(ids):
                    support = mask[idx]
                    n = int(support.sum())
                    risk = None
                    if n:
                        residual = error[idx, span][support]
                        truth = target[idx, span][support]
                        assert np.isfinite(residual).all() and np.isfinite(truth).all()
                        absolute = np.abs(residual)
                        risk = (100 * np.mean(absolute / truth), np.mean(absolute), np.sqrt(np.mean(residual ** 2)))
                        if observed["anchor_capacity_state"][idx] == 1 and np.isfinite(anchor_error[idx]):
                            ae = anchor_error[idx]
                            change = residual - ae
                            change_mse, change_bias = np.mean(change ** 2), np.mean(change)
                            values = (ae, abs(ae), ae ** 2, np.mean(abs(change)), np.sqrt(change_mse),
                                      change_bias, change_mse, 2 * ae * change_bias, np.mean(residual ** 2))
                            assert math.isclose(values[8], values[2] + values[6] + values[7],
                                                rel_tol=1e-10, abs_tol=1e-12)
                            anchor_rows[battery_id] = (n, values)
                    elif window == "full":
                        raise AssertionError("All registered cells need full-trajectory support")
                    cell_rows[battery_id] = (n, risk)
                key = arm, fold, seed, window
                cells[key], anchors[key] = cell_rows, anchor_rows
                valid = [(points, risk) for points, risk in cell_rows.values() if points]
                domain[key] = (len(valid), sum(points for points, _ in valid),
                               [average([risk[i] for _, risk in valid]) for i in range(3)])

    assert len(cells) == len(arms) * 4 * 3 * 6
    for row in tables["VALUE_DOMAIN_SEED_WINDOW.csv"]:
        key = row["arm"], row["domain"], int(row["seed"]), row["window"]
        n, points, values = domain[key]
        assert (FOLDS[key[1]], n, points) == tuple(int(row[k]) for k in ("registered_cells", "cells", "points"))
        for metric, value in zip(METRICS, values):
            check(value, row[metric], "domain_seed_window")
    for row in tables["VALUE_ANCHOR_CHANGE.csv"]:
        key = row["arm"], row["domain"], int(row["seed"]), row["window"]
        values = list(anchors[key].values())
        assert (len(values), sum(points for points, _ in values)) == (int(row["cells"]), int(row["points"]))
        for idx, metric in enumerate(ANCHOR_METRICS):
            check(average([risk[idx] for _, risk in values]), row[metric], "anchor_components")

    def aggregate(arm, seed, window, method):
        blocks = [domain[arm, fold, seed, window] for fold in FOLDS]
        count, points = sum(block[0] for block in blocks), sum(block[1] for block in blocks)
        supported = sum(block[0] > 0 for block in blocks)
        if method == "four_domain_equal":
            values = ([average([block[2][i] for block in blocks]) for i in range(3)]
                      if supported == len(FOLDS) else [None] * 3)
        else:
            assert method == "all_cell_equal"
            values = [sum(block[0] * block[2][i] for block in blocks if block[0]) / count for i in range(3)]
        return count, points, values, supported

    for row in tables["VALUE_AGGREGATE_WINDOW.csv"]:
        arm, seed, window, method = (row[k] for k in ("arm", "seed", "window", "aggregation"))
        seeds = SEEDS if seed == "mean" else (int(seed),)
        values = [aggregate(arm, s, window, method) for s in seeds]
        assert all((n, p, k) == tuple(int(row[key]) for key in ("cells", "points", "supported_domains"))
                   for n, p, _, k in values)
        for idx, metric in enumerate(METRICS):
            risks = [value[2][idx] for value in values]
            present = None not in risks
            check(average(risks) if present else None, row[metric], "pooled_aggregate")
            check(stdev(risks) if present and len(risks) == 3 else None, row[metric + "_seed_SD"], "seed_SD")

    for row in tables["VALUE_COMPARISONS.csv"]:
        candidate, control = row["candidate"], row["control"]
        assert (candidate, control) in comparisons
        seed, window, method, fold = (row[k] for k in ("seed", "window", "aggregation", "domain"))
        seeds = SEEDS if seed == "mean" else (int(seed),)
        idx = METRICS.index(row["metric"])
        risks = []
        for arm, field in ((candidate, "candidate_risk"), (control, "control_risk")):
            blocks = [(domain[arm, fold, s, window] if method == "within_domain_cell_equal"
                       else aggregate(arm, s, window, method)) for s in seeds]
            assert all((block[0], block[1]) == (int(row["cells"]), int(row["points"])) for block in blocks)
            values = [block[2][idx] for block in blocks]
            risk = average(values) if None not in values else None
            risks.append(risk)
            check(risk, row[field], "comparison_risks")
        difference = risks[1] - risks[0] if None not in risks else None
        relative = 100 * difference / risks[1] if difference is not None and risks[1] != 0 else None
        check(difference, row["improvement"], "comparison_improvement")
        check(relative, row["relative_improvement_percent"], "comparison_relative_improvement")

    def pairs(candidate, control, fold, window, metric):
        idx = METRICS.index(metric)
        result = {}
        for name in cohort[fold]["ids"].astype(str):
            treatment = [cells[candidate, fold, s, window][name] for s in SEEDS]
            baseline = [cells[control, fold, s, window][name] for s in SEEDS]
            assert len({item[0] for item in treatment + baseline}) == 1
            n = treatment[0][0]
            change = average([b[1][idx] - t[1][idx] for t, b in zip(treatment, baseline)]) if n else None
            result[name] = n, change
        return result

    for row in tables["VALUE_CELL_IMPROVEMENT.csv"]:
        candidate, control, fold, window, metric, stratum = (
            row[k] for k in ("candidate", "control", "domain", "window", "metric", "physical_support"))
        values = [value for name, value in pairs(candidate, control, fold, window, metric).items()
                  if stratum == "all" or strata[fold][name] == (stratum == "physical_supported")]
        valid = [value for n, value in values if n]
        improved, worsened = [v for v in valid if v > 0], [v for v in valid if v < 0]
        counts = (len(values), len(valid), sum(n for n, _ in values), len(improved), len(worsened),
                  len(valid) - len(improved) - len(worsened))
        assert counts == tuple(int(row[k]) for k in ("registered_cells", "cells", "points", "improved", "worsened", "tied"))
        for key, value in (("improved_fraction", len(improved) / len(valid) if valid else None),
                           ("mean_improvement", average(valid)), ("median_improvement", median(valid) if valid else None),
                           ("mean_among_improved", average(improved)), ("mean_among_worsened", average(worsened))):
            check(value, row[key], "cell_improvement_and_strata")

    for row in tables["VALUE_SAME_CELL_HORIZONS.csv"]:
        candidate, control, fold, horizon, metric = (
            row[k] for k in ("candidate", "control", "domain", "horizon", "metric"))
        near = {n: v for n, v in pairs(candidate, control, fold, "near", metric).items() if v[0]}
        far = {n: v for n, v in pairs(candidate, control, fold, horizon, metric).items() if v[0]}
        common = sorted(set(near) & set(far))
        counts = len(near), len(far), len(common), sum(near[n][0] for n in common), sum(far[n][0] for n in common)
        assert counts == tuple(int(row[k]) for k in ("near_supported_cells", "horizon_supported_cells", "cells",
                                                      "near_points", "horizon_points"))
        left, right = [near[n][1] for n in common], [far[n][1] for n in common]
        for key, value in (("near_improvement", average(left)), ("horizon_improvement", average(right)),
                           ("both_improved_fraction", average([a > 0 and b > 0 for a, b in zip(left, right)])),
                           ("conflicting_directions_fraction", average([a * b < 0 for a, b in zip(left, right)]))):
            check(value, row[key], "same_cell_horizons")

    for stem, keys in (("DOMAIN_SEED_WINDOW", ("arm", "domain", "seed", "window")),
                       ("AGGREGATE_WINDOW", ("arm", "seed", "window", "aggregation")),
                       ("ANCHOR_CHANGE", ("arm", "domain", "seed", "window"))):
        original_path = v2_root / "results" / V2_TAG / ("FUSION_" + stem + ".csv")
        original_rows = rows(original_path)
        current = {tuple(row[k] for k in keys): row for row in tables["VALUE_" + stem + ".csv"]
                   if row["arm"] in ARMS[:3]}
        assert len(current) == len(original_rows)
        for original in original_rows:
            observed = current[tuple(original[k] for k in keys)]
            for field, value in original.items():
                if field in keys or field in ("registered_cells", "cells", "points", "supported_domains"):
                    assert observed[field] == value
                else:
                    check(float(value) if value else None, observed[field], "prior_public_table_replay")
    accounting = [n for part in cells.values() for n, _ in part.values()]
    return dict(status="PASS", stage=stage, implementation_sha256=sha(Path(__file__)),
                input_analysis_receipt_sha256=sha(receipt_path),
                source_seal_sha256={tag: sha(path) for tag, path in seal_paths.items()},
                units=units, units_count=len(units), previous_O_F_F0_units_reused=36,
                new_units=24 if stage == "final" else 0, registered_batteries=sum(FOLDS.values()),
                accounting_rows=len(accounting), nonempty_scoring_rows=sum(n > 0 for n in accounting),
                missing_window_support_rows=sum(n == 0 for n in accounting),
                identical_cohort_labels_masks_anchors_queries=True,
                prior_O_F_F0_public_rows_reproduced=True, verified_tables=receipt["tables"],
                maximum_absolute_difference=dict(maximum), registered_absolute_tolerance=1e-13,
                registered_relative_tolerance=1e-11, original_and_new_scoring_functions_imported=False,
                additional_model_forwards=0, additional_optimizer_updates=0, confidence_intervals_computed=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--v1-root", type=Path, default=ROOT.parent / "_sr111_physical_observable_record100_v1")
    parser.add_argument("--v2-root", type=Path, default=ROOT.parent / "_sr111_fusion_attribution_record100_v2")
    parser.add_argument("--stage", choices=("prior", "final"), default="final")
    parser.add_argument("--write-receipt", action="store_true")
    options = parser.parse_args()
    result = audit(options.root.resolve(), options.v1_root.resolve(), options.v2_root.resolve(), stage=options.stage)
    if options.write_receipt:
        folder = options.root / "research" / TAG
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / ("PRIOR_ARRAY_RECALCULATION.json" if options.stage == "prior" else "TARGET_ARRAY_RECALCULATION.json")
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    print(result["status"], result["stage"], result["units_count"], result["maximum_absolute_difference"], flush=True)

"""Verify per-cell/per-seed full risks from disjoint window risk CSV rows."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path


PARTS = ("near", "mid", "far1000", "tail")
METRICS = ("MAPE", "MAE", "mse", "RMSE")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check(metrics_path, output):
    before = sha(metrics_path)
    grouped = defaultdict(dict)
    rows_read = 0
    with Path(metrics_path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            rows_read += 1
            if row["window"] not in PARTS + ("full",):
                continue
            key = (row["model"], row["domain"], int(row["seed"]), row["id"])
            if row["window"] in grouped[key]:
                raise ValueError("DUPLICATE_CELL_SEED_WINDOW")
            grouped[key][row["window"]] = row
    assert len(grouped) == 13 * 3 * 576
    maximum = {metric: 0.0 for metric in METRICS}
    per_model = defaultdict(lambda: dict(full_cell_seed_units=0, full_legal_points=0,
                                        maximum_absolute_difference={metric: 0.0 for metric in METRICS}))
    point_mismatches, risk_mismatches = 0, 0
    for (model, _, _, _), windows in grouped.items():
        full = windows["full"]
        count = int(full["points"])
        pieces = [windows[window] for window in PARTS if window in windows]
        reconstructed_points = sum(int(row["points"]) for row in pieces)
        point_mismatches += reconstructed_points != count
        assert count > 0
        reconstructed = {metric: sum(int(row["points"]) * float(row[metric]) for row in pieces) / count
                         for metric in ("MAPE", "MAE", "mse")}
        reconstructed["RMSE"] = math.sqrt(reconstructed["mse"])
        entry = per_model[model]
        entry["full_cell_seed_units"] += 1
        entry["full_legal_points"] += count
        for metric in METRICS:
            actual = float(full[metric])
            difference = abs(reconstructed[metric] - actual)
            assert math.isfinite(difference)
            maximum[metric] = max(maximum[metric], difference)
            entry["maximum_absolute_difference"][metric] = max(entry["maximum_absolute_difference"][metric], difference)
            risk_mismatches += not math.isclose(actual, reconstructed[metric], rel_tol=1e-12, abs_tol=1e-12)
    assert sha(metrics_path) == before, "RISK_CSV_CHANGED_DURING_RECONSTRUCTION"
    assert point_mismatches == risk_mismatches == 0
    assert len(per_model) == 13
    assert all(row["full_cell_seed_units"] == 1728 for row in per_model.values())
    result = dict(status="PASS_CELL_SEED_DISJOINT_WINDOW_RECONSTRUCTION",
        input_csv_sha256=before, implementation_sha256=sha(__file__), CSV_rows_read=rows_read,
        models=13, seeds=3, domains=10, cells=576, full_cell_seed_units=len(grouped),
        partition_windows=dict(near=[101,200], mid=[201,500], far1000=[501,1000], tail=[1001,5000]),
        points_mismatches=point_mismatches, metric_comparison_mismatches=risk_mismatches,
        maximum_absolute_difference=maximum, per_model=dict(per_model),
        metric_rule="MAPE/MAE/mse weighted by per-cell per-seed window legal points; RMSE is sqrt reconstructed mse",
        missing_window_rule="zero points and zero numerator only when that cell/seed/window has no scored row",
        aggregation_boundary="Window macro means have different supported cohorts and weights; they are not fixed-weight parts of the full macro mean.",
        weighted_RMSE_or_seed_mean_RMSE_used=False, individual_identifiers_published=False,
        prediction_or_label_arrays_opened=0, optimizer_updates=0, model_forward_calls=0)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("status", "full_cell_seed_units", "points_mismatches",
                                                 "metric_comparison_mismatches", "maximum_absolute_difference")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check(args.metrics, args.output)

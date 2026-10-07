"""Audit observable-history associations in the locked H0 selected predictions.

This is a diagnostic only.  It does not fit a forecasting model and never
indexes the outer test split.  The selected H0 predictions are recovered by
``recover_f0_selected_predictions.py`` under exact selected-epoch/hash gates.
The audit asks whether a small, observable history statistic is associated
with horizon-specific residual risk after centering within source dataset.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401
from n5r_pipeline import load_fold

FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
SEEDS = (42, 2024, 3407)
CONTEXT = 100
RECOVERY_ROOT = ROOT / "results" / "f0_strong_baseline_failure" / "recovery" / "A1_true_anchor"
OUT = ROOT / "results" / "h0_residual_regime_audit"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        rows = [{"status": "EMPTY"}]
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def slope(values: np.ndarray, start: int, stop: int) -> float:
    y = np.asarray(values[start:stop], dtype=float)
    x = np.arange(len(y), dtype=float)
    finite = np.isfinite(y)
    if int(finite.sum()) < 3:
        return float("nan")
    return float(np.polyfit(x[finite], y[finite], 1)[0])


def corr(x: list[float], y: list[float]) -> float:
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    finite = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[finite], ya[finite]
    if len(xa) < 4 or np.std(xa) < 1e-12 or np.std(ya) < 1e-12:
        return float("nan")
    return float(np.corrcoef(xa, ya)[0, 1])


def rank(values: list[float]) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    order = np.argsort(x, kind="mergesort")
    out = np.empty(len(x), dtype=float)
    out[order] = np.arange(len(x), dtype=float)
    return out


def spearman(x: list[float], y: list[float]) -> float:
    return corr(rank(x).tolist(), rank(y).tolist())


def metric_bucket(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, lo: int, hi: int) -> tuple[float, float, int]:
    horizon = np.arange(target.shape[0], dtype=int) - CONTEXT
    real_target = target * 0.2 + 0.8
    real_pred = pred * 0.2 + 0.8
    valid = mask.astype(bool) & (real_target > 0.01) & (horizon >= lo) & (horizon < hi)
    if not np.any(valid):
        return float("nan"), float("nan"), 0
    error = real_pred[valid] - real_target[valid]
    return (
        float(np.mean(np.abs(error) / np.clip(real_target[valid], 0.01, None)) * 100.0),
        float(np.mean(error) * 100.0),
        int(valid.sum()),
    )


def audit_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fold in FOLDS:
        data, _train, val_idx, _split_path = load_fold(fold)
        id_to_index = {str(data["file_name"][index]): int(index) for index in val_idx}
        for seed in SEEDS:
            prediction_path = RECOVERY_ROOT / fold / f"seed{seed}" / "selected_predictions.npz"
            if not prediction_path.is_file():
                raise FileNotFoundError(f"missing recovered prediction: {prediction_path}")
            packed = np.load(prediction_path, allow_pickle=True)
            predictions = packed["prediction_encoded"]
            battery_ids = [str(value) for value in packed["battery_id"]]
            if len(battery_ids) != len(set(battery_ids)):
                raise RuntimeError(f"duplicate battery ids in {prediction_path}")
            for position, battery_id in enumerate(battery_ids):
                if battery_id not in id_to_index:
                    raise RuntimeError(f"prediction battery is not source validation: {fold}/{seed}/{battery_id}")
                index = id_to_index[battery_id]
                target = data["soh_trajectory"][index].astype(np.float64)
                target_mask = data["trajectory_mask"][index].astype(bool)
                prediction = predictions[position].astype(np.float64)
                soh_prefix = data["soh_input"][index].astype(np.float64) * 0.2 + 0.8
                cycle_features = data["cycle_features"][index].astype(np.float64)
                slope20 = slope(soh_prefix, 80, 100)
                slope50 = slope(soh_prefix, 50, 100)
                previous20 = slope(soh_prefix, 60, 80)
                q_delta = float(np.nanmean(cycle_features[90:100, 0]) - np.nanmean(cycle_features[:10, 0]))
                chi_delta = float(np.nanmean(cycle_features[90:100, 1]) - np.nanmean(cycle_features[:10, 1]))
                row: dict[str, Any] = {
                    "fold": fold,
                    "seed": seed,
                    "battery_id": battery_id,
                    "dataset": str(data["canonical_dataset_id"][index]),
                    "soh100": float(soh_prefix[99]),
                    "slope20_soh_per_cycle": slope20,
                    "slope50_soh_per_cycle": slope50,
                    "slope_change20_soh_per_cycle": slope20 - previous20,
                    "q_delta": q_delta,
                    "chi_delta": chi_delta,
                }
                for lo, hi in ((0, 50), (50, 100), (100, 200), (200, 500), (500, 1000), (1000, 5000)):
                    mape, bias, count = metric_bucket(prediction, target, target_mask, lo, hi)
                    row[f"mape_h{lo}_{hi}"] = mape
                    row[f"bias_soh_pp_h{lo}_{hi}"] = bias
                    row[f"valid_points_h{lo}_{hi}"] = count
                rows.append(row)
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    features = ("soh100", "slope20_soh_per_cycle", "slope50_soh_per_cycle", "slope_change20_soh_per_cycle", "q_delta", "chi_delta")
    outcomes = ("mape_h0_50", "mape_h50_100", "mape_h100_200", "mape_h200_500", "mape_h500_1000", "mape_h1000_5000", "bias_soh_pp_h500_1000")
    pooled: list[dict[str, Any]] = []
    for feature in features:
        for outcome in outcomes:
            pooled.append({
                "scope": "all_fold_seed_rows",
                "feature": feature,
                "outcome": outcome,
                "n": int(sum(np.isfinite(float(row[feature])) and np.isfinite(float(row[outcome])) for row in rows)),
                "pearson": corr([float(row[feature]) for row in rows], [float(row[outcome]) for row in rows]),
                "spearman": spearman([float(row[feature]) for row in rows], [float(row[outcome]) for row in rows]),
            })
    # Center within each source dataset inside each fold/seed.  This is the
    # primary check against the dataset-identity explanation.
    within: list[dict[str, Any]] = []
    for feature in features:
        for outcome in outcomes:
            x_centered: list[float] = []
            y_centered: list[float] = []
            group_count = 0
            for fold in FOLDS:
                for seed in SEEDS:
                    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
                    for row in rows:
                        if row["fold"] == fold and int(row["seed"]) == seed:
                            groups[str(row["dataset"])].append(row)
                    for group in groups.values():
                        if len(group) < 3:
                            continue
                        fx = np.asarray([float(row[feature]) for row in group], dtype=float)
                        fy = np.asarray([float(row[outcome]) for row in group], dtype=float)
                        finite = np.isfinite(fx) & np.isfinite(fy)
                        if int(finite.sum()) < 3:
                            continue
                        group_count += 1
                        x_centered.extend((fx[finite] - np.mean(fx[finite])).tolist())
                        y_centered.extend((fy[finite] - np.mean(fy[finite])).tolist())
            within.append({
                "scope": "within_dataset_centered",
                "feature": feature,
                "outcome": outcome,
                "n": len(x_centered),
                "group_count": group_count,
                "pearson": corr(x_centered, y_centered),
            })
    group_rows: list[dict[str, Any]] = []
    for feature in ("slope50_soh_per_cycle", "slope_change20_soh_per_cycle"):
        for outcome in ("mape_h50_100", "mape_h100_200", "mape_h500_1000"):
            for fold in FOLDS:
                for seed in SEEDS:
                    group = [row for row in rows if row["fold"] == fold and int(row["seed"]) == seed]
                    value = corr([float(row[feature]) for row in group], [float(row[outcome]) for row in group])
                    group_rows.append({"feature": feature, "outcome": outcome, "fold": fold, "seed": seed, "pearson": value, "n": len(group)})
    return {"pooled": pooled, "within_dataset_centered": within, "group_correlations": group_rows}


def main() -> int:
    rows = audit_rows()
    summary = summarize(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "battery_rows.csv", rows)
    write_csv(OUT / "correlations.csv", summary["pooled"] + summary["within_dataset_centered"])
    write_csv(OUT / "group_correlations.csv", summary["group_correlations"])
    completion = {
        "status": "COMPLETE",
        "protocol": "H0_SELECTED_PREDICTION_RESIDUAL_REGIME_AUDIT",
        "folds": list(FOLDS),
        "seeds": list(SEEDS),
        "row_count": len(rows),
        "outer_test_accessed": False,
        "model_training_performed": False,
        "prediction_source": "F0 recovery selected_predictions.npz; exact selected epoch/hash gates recorded beside each file",
        "future_outcomes_are_diagnostic_only": True,
    }
    write_json(OUT / "completion.json", completion)
    write_json(OUT / "summary.json", summary)
    # A short human-readable interpretation is deliberately generated from
    # predeclared statistics, without selecting a new threshold post hoc.
    within_slope = [r for r in summary["within_dataset_centered"] if r["feature"] == "slope50_soh_per_cycle"]
    line = [
        "# H0 residual regime audit",
        "",
        f"Rows: {len(rows)} fold-seed battery appearances; no model was trained and no outer-test row was indexed.",
        "",
        "The audit tests whether observable prefix slope/curvature and cycle-feature drift are associated with horizon-specific H0 residual risk after centering within dataset.",
        "",
        "## Within-dataset slope correlations",
        "",
        "| Outcome | Pearson (dataset-centered) | n | groups |",
        "|---|---:|---:|---:|",
    ]
    for outcome in ("mape_h50_100", "mape_h100_200", "mape_h500_1000"):
        value = next(row for row in within_slope if row["outcome"] == outcome)
        line.append(f"| {outcome} | {value['pearson']:.4f} | {value['n']} | {value['group_count']} |")
    line += [
        "",
        "## Interpretation boundary",
        "",
        "These are source-validation residual associations, not causal evidence and not an outer-test result. A stable association can justify a matched zero-start trend-conditioned correction screen; it cannot by itself establish a physical knee mechanism.",
        "",
    ]
    (OUT / "H0_RESIDUAL_REGIME_AUDIT.md").write_text("\n".join(line), encoding="utf-8")
    print(json.dumps(completion, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

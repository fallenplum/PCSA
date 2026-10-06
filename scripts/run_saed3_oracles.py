"""Oracle audits for the SAED3 follow-up.

The audit uses only development source-validation labels and never trains a
model. It asks how well a trajectory can be reconstructed if its only
structural restriction is an observed cycle-100 anchor followed by a
non-increasing trajectory. The exact MAPE projection is formulated as a
sparse linear program (absolute-error objective); a unit-weight L2 PAVA result
is included as a secondary diagnostic.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_saed0 as saed0

FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
CONTEXT = 100
HORIZON = 5000
OUT = ROOT / "results/saed3_oracles_v2"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def isotonic_increasing(values: np.ndarray) -> np.ndarray:
    """Unit-weight PAVA for a non-decreasing sequence."""
    values = np.asarray(values, dtype=np.float64)
    starts: list[int] = []
    ends: list[int] = []
    means: list[float] = []
    weights: list[float] = []
    for index, value in enumerate(values):
        starts.append(index)
        ends.append(index)
        means.append(float(value))
        weights.append(1.0)
        while len(means) >= 2 and means[-2] > means[-1]:
            total = weights[-2] + weights[-1]
            means[-2] = (weights[-2] * means[-2] + weights[-1] * means[-1]) / total
            weights[-2] = total
            ends[-2] = ends[-1]
            starts.pop(); ends.pop(); means.pop(); weights.pop()
    fitted = np.empty_like(values, dtype=np.float64)
    for start, end, mean in zip(starts, ends, means):
        fitted[start:end + 1] = mean
    return fitted


def l2_projection(values: np.ndarray, anchor: float) -> np.ndarray:
    """Best unit-weight L2 non-increasing fit with every value <= anchor."""
    fitted = -isotonic_increasing(-np.asarray(values, dtype=np.float64))
    return np.minimum(fitted, float(anchor))


def mape_lp_projection(values: np.ndarray, target: np.ndarray, anchor: float) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact weighted-MAPE projection under y[0] <= anchor, y[t+1] <= y[t].

    The LP variables are y (fitted trajectory) and e (absolute residuals).
    Denominator weights are the real SOH target, matching the canonical MAPE
    metric. The sparse HiGHS solver is used through scipy.optimize.linprog.
    """
    values = np.asarray(values, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    n = int(target.size)
    if n == 0:
        return values.copy(), {"status": "EMPTY", "success": True}
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    rhs: list[float] = []
    for j in range(n):
        rows.extend([2 * j, 2 * j, 2 * j + 1, 2 * j + 1])
        cols.extend([j, n + j, j, n + j])
        data.extend([1.0, -1.0, -1.0, -1.0])
        rhs.extend([float(target[j]), float(-target[j])])
    offset = 2 * n
    for j in range(n - 1):
        rows.extend([offset + j, offset + j])
        cols.extend([j + 1, j])
        data.extend([1.0, -1.0])
        rhs.append(0.0)
    matrix = sparse.coo_matrix((data, (rows, cols)), shape=(3 * n - 1, 2 * n)).tocsr()
    bounds = [(None, float(anchor))] * n + [(0.0, None)] * n
    weights = 1.0 / np.clip(target, 0.01, None)
    result = linprog(
        np.concatenate([np.zeros(n, dtype=np.float64), weights]),
        A_ub=matrix,
        b_ub=np.asarray(rhs, dtype=np.float64),
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"MAPE isotonic LP failed: {result.message}")
    fitted = np.asarray(result.x[:n], dtype=np.float64)
    return fitted, {"status": int(result.status), "success": bool(result.success), "message": str(result.message), "objective": float(result.fun), "iterations": int(getattr(result, "nit", -1))}


def run_fold(fold: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    corpus, data, split_path, _train_idx, val_idx, _stats, _global = saed0.fold_setup(fold)
    rows: list[dict[str, Any]] = []
    targets = data["soh_trajectory"].astype(np.float64)
    masks = data["trajectory_mask"].astype(bool)
    anchors = data["soh_input"][:, CONTEXT - 1].astype(np.float64)
    for source_index in val_idx:
        target_real = targets[source_index] * 0.2 + 0.8
        anchor_real = float(anchors[source_index] * 0.2 + 0.8)
        valid_positions = np.flatnonzero(masks[source_index] & (np.arange(HORIZON) >= CONTEXT))
        if valid_positions.size == 0:
            continue
        target = target_real[valid_positions]
        l2_fit = l2_projection(target, anchor_real)
        mape_fit, lp = mape_lp_projection(l2_fit, target, anchor_real)
        l2_rel = np.abs(l2_fit - target) / np.clip(target, 0.01, None)
        mape_rel = np.abs(mape_fit - target) / np.clip(target, 0.01, None)
        rows.append({
            "fold": fold,
            "source_index": int(source_index),
            "dataset": str(data["canonical_dataset_id"][source_index]),
            "battery_id": str(data["file_name"][source_index]),
            "valid_future_points": int(valid_positions.size),
            "anchor_real_cycle100": anchor_real,
            "target_real_first_future": float(target[0]),
            "first_future_minus_anchor_real": float(target[0] - anchor_real),
            "l2_monotone_mape_percent": float(l2_rel.mean() * 100.0),
            "exact_mape_monotone_mape_percent": float(mape_rel.mean() * 100.0),
            "lp_iterations": int(lp["iterations"]),
            "lp_objective": float(lp["objective"]),
            "l2_min_prediction": float(l2_fit.min()),
            "l2_max_prediction": float(l2_fit.max()),
            "exact_mape_min_prediction": float(mape_fit.min()),
            "exact_mape_max_prediction": float(mape_fit.max()),
        })
    by_domain: dict[str, list[float]] = {}
    by_domain_l2: dict[str, list[float]] = {}
    for row in rows:
        by_domain.setdefault(row["dataset"], []).append(float(row["exact_mape_monotone_mape_percent"]))
        by_domain_l2.setdefault(row["dataset"], []).append(float(row["l2_monotone_mape_percent"]))
    domain_rows = [{
        "domain": domain,
        "battery_count": len(values),
        "exact_mape_risk_percent": float(np.mean(values)),
        "l2_risk_percent": float(np.mean(by_domain_l2[domain])),
    } for domain, values in sorted(by_domain.items())]
    summary = {
        "fold": fold,
        "battery_count": len(rows),
        "dataset_count": len(domain_rows),
        "dataset_macro_exact_mape_percent": float(np.mean([r["exact_mape_risk_percent"] for r in domain_rows])),
        "battery_macro_exact_mape_percent": float(np.mean([r["exact_mape_monotone_mape_percent"] for r in rows])),
        "dataset_macro_l2_mape_percent": float(np.mean([r["l2_risk_percent"] for r in domain_rows])),
        "battery_macro_l2_mape_percent": float(np.mean([r["l2_monotone_mape_percent"] for r in rows])),
        "first_future_anchor_gap_abs_mean_real": float(np.mean(np.abs([r["first_future_minus_anchor_real"] for r in rows]))),
        "first_future_anchor_gap_positive_fraction": float(np.mean([r["first_future_minus_anchor_real"] > 0 for r in rows])),
        "corpus_sha256": file_sha256(corpus),
        "split_sha256": file_sha256(split_path),
        "target_use_boundary": "development source-validation labels only; no model selection or training",
    }
    write_csv(OUT / "folds" / fold / "per_battery.csv", rows)
    write_csv(OUT / "folds" / fold / "per_domain.csv", domain_rows)
    write_json(OUT / "folds" / fold / "summary.json", summary)
    return rows, summary


def main() -> int:
    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for fold in FOLDS:
        print(json.dumps({"stage": "oracle", "fold": fold}, ensure_ascii=False), flush=True)
        rows, summary = run_fold(fold)
        all_rows.extend(rows); summaries.append(summary)
    write_csv(OUT / "monotone_oracle_per_battery.csv", all_rows)
    write_csv(OUT / "monotone_oracle_per_fold.csv", summaries)
    exact_mean = float(np.mean([r["dataset_macro_exact_mape_percent"] for r in summaries]))
    l2_mean = float(np.mean([r["dataset_macro_l2_mape_percent"] for r in summaries]))
    payload = {
        "status": "COMPLETE",
        "protocol": "SAED3_ORACLE_MONOTONE_FEASIBILITY_V2",
        "folds": list(FOLDS),
        "context_cycles": CONTEXT,
        "outer_test_accessed": False,
        "target_domain_labels_used": False,
        "target_labels_used": True,
        "target_use_boundary": "development source-validation labels only; no model selection or training",
        "mean_dataset_macro_exact_mape_percent": exact_mean,
        "mean_dataset_macro_l2_mape_percent": l2_mean,
        "interpretation": "The exact MAPE value is the best achievable risk inside the anchored non-increasing trajectory class; it is a feasibility bound, not a trainable result.",
        "strict_monotone_bottleneck_supported": bool(exact_mean > 1.5),
        "solver": "scipy.optimize.linprog(method='highs') sparse absolute-error LP",
        "fold_summaries": summaries,
    }
    write_json(OUT / "ORACLE_MONOTONE_FEASIBILITY_V2.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

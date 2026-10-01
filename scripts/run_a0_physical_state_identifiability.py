"""Run the preregistered A0 physical-state identifiability audit.

The script is deliberately a diagnostic audit.  It reads only the materialized
K=100 Li-ion corpus and the source-train/source-validation split labels.  It
does not build a forecasting network, use the held-out split, or use future raw
curves.  All feature normalization is fitted on source-train batteries only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import warnings
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")

SEED = 20261001
K = 100
FOLDS = ["HUST", "ISU_ILCC", "RWTH", "MATR"]
ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
FEATURE_STATS = ["last", "mean_last10", "slope_last20", "slope_full", "std_last20", "last_minus_first_valid"]
CHI_NAMES = ["X1_voltage_L1", "X2_voltage_gradient", "X3_capacity_L1", "X4_charge_discharge_hysteresis"]
VAR_NAMES = ["voltage", "current", "capacity", "normalized_coordinate", "q", "eta_C", "eta_E", "nominal_capacity"]
# Full future-label grid.  The rank-8 basis is recovered from the small
# battery-by-battery Gram matrix, so no full 5000-column SVD is allocated.
BASIS_GRID = np.arange(0, 5000, dtype=int)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    def _json_clean(value: Any) -> Any:
        """Convert numpy scalars and non-finite floats to strict-JSON values."""
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, np.ndarray):
            return [_json_clean(item) for item in value.tolist()]
        if isinstance(value, dict):
            return {str(key): _json_clean(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [_json_clean(item) for item in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    def _json_default(value: Any) -> Any:
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        return str(value)
    cleaned = _json_clean(obj)
    path.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2, sort_keys=True, default=_json_default, allow_nan=False), encoding="utf-8")


def finite_mask(x: np.ndarray) -> np.ndarray:
    return np.isfinite(np.asarray(x, dtype=float))


def rankdata(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    out = np.empty(len(x), dtype=float)
    sx = x[order]
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and sx[j] == sx[i]:
            j += 1
        out[i:j] = (i + 1 + j) / 2.0
        i = j
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = out
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float("nan")
    rx, ry = rankdata(x[m]), rankdata(y[m])
    if np.std(rx) <= 1e-12 or np.std(ry) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def slope(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) <= 1e-12:
        return float("nan")
    return float(np.polyfit(x, y, 1)[0])


def summary(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(values)
    pos = np.flatnonzero(valid)
    if len(pos) == 0:
        return np.full(6, np.nan, dtype=float)
    y = values[pos]
    last = float(y[-1])
    tail = y[-10:]
    tail20 = y[-20:]
    return np.asarray(
        [
            last,
            float(np.mean(tail)),
            slope(pos[-20:].astype(float), tail20),
            slope(pos.astype(float), y),
            float(np.std(tail20)),
            float(last - y[0]),
        ],
        dtype=float,
    )


def max_positive_run(delta: np.ndarray, valid: np.ndarray) -> int:
    d = np.asarray(delta, dtype=float)
    v = np.asarray(valid, dtype=bool) & np.isfinite(d)
    best = cur = 0
    for x, ok in zip(d, v):
        if ok and x > 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return int(best)


def robust_scale_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=float)
    med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    filled = np.where(np.isfinite(X), X, med)
    mean = np.mean(filled, axis=0)
    std = np.std(filled, axis=0)
    std[~np.isfinite(std) | (std < 1e-8)] = 1.0
    return med, mean, std


def robust_scale_apply(X: np.ndarray, params: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    med, mean, std = params
    X = np.asarray(X, dtype=float)
    return np.clip((np.where(np.isfinite(X), X, med) - mean) / std, -8.0, 8.0)


def split_battery_folds(n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    k = KFold(n_splits=3, shuffle=True, random_state=SEED)
    return [(a, b) for a, b in k.split(np.arange(n))]


def choose_alpha(X: np.ndarray, Y: np.ndarray, groups: np.ndarray | None = None) -> float:
    """Battery-level CV. X/Y are already filtered to complete targets."""
    if len(X) < 6:
        return 1.0
    groups = np.arange(len(X)) if groups is None else np.asarray(groups)
    # Prefix transition probes can contain tens of thousands of rows.  Alpha
    # selection remains battery-level, but uses a deterministic capped sample
    # per battery to keep the six-alpha inner CV auditable and tractable.
    if len(X) > 12000:
        rng = np.random.default_rng(SEED)
        keep = []
        for g in np.unique(groups):
            idx = np.flatnonzero(groups == g)
            take = min(len(idx), max(1, int(round(12000 * len(idx) / len(X)))))
            keep.extend(rng.choice(idx, size=take, replace=False).tolist())
        keep = np.asarray(sorted(set(keep)), dtype=int)
        X, Y, groups = X[keep], Y[keep], groups[keep]
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        return 1.0
    folds = KFold(n_splits=3, shuffle=True, random_state=SEED)
    scores = {a: [] for a in ALPHAS}
    for tr_g, te_g in folds.split(unique_groups):
        train_g, test_g = set(unique_groups[tr_g]), set(unique_groups[te_g])
        tr = np.asarray([g in train_g for g in groups])
        te = np.asarray([g in test_g for g in groups])
        if tr.sum() < 2 or te.sum() == 0:
            continue
        scale = robust_scale_fit(X[tr])
        xtr, xte = robust_scale_apply(X[tr], scale), robust_scale_apply(X[te], scale)
        model_y = Y[tr]
        for a in ALPHAS:
            model = Ridge(alpha=a, solver="lsqr").fit(xtr, model_y)
            pred = model.predict(xte)
            scores[a].append(float(np.mean((pred - Y[te]) ** 2)))
    means = {a: (float(np.mean(v)) if v else float("inf")) for a, v in scores.items()}
    return float(min(means, key=means.get))


def ridge_fit_predict(Xtr: np.ndarray, Ytr: np.ndarray, Xte: np.ndarray, alpha: float) -> np.ndarray:
    scale = robust_scale_fit(Xtr)
    model = Ridge(alpha=alpha, solver="lsqr").fit(robust_scale_apply(Xtr, scale), Ytr)
    return model.predict(robust_scale_apply(Xte, scale))


def metric_rows(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    m = np.isfinite(y) & np.isfinite(p)
    if not m.any():
        return float("nan"), float("nan")
    e = p[m] - y[m]
    return float(np.mean(np.abs(e))), float(np.sqrt(np.mean(e**2)))


def cycle_summary(values: np.ndarray, valid: np.ndarray, variable: str) -> dict[str, Any]:
    x = np.asarray(values, dtype=float).ravel()
    v = np.asarray(valid, dtype=bool).ravel()
    total = len(x)
    finite = np.isfinite(x)
    usable = v & finite
    y = x[usable]
    zero = finite & (x == 0)
    constant = float(np.std(y) <= 1e-8) if len(y) else float("nan")
    return {
        "variable": variable,
        "shape": str(list(np.asarray(values).shape)),
        "n_total": int(total),
        "n_valid": int(usable.sum()),
        "valid_inference_time_availability": float(usable.mean()) if total else float("nan"),
        "nan_rate": float(np.isnan(x).mean()) if total else float("nan"),
        "inf_rate": float(np.isinf(x).mean()) if total else float("nan"),
        "zero_rate": float(zero.mean()) if total else float("nan"),
        "constant_rate": constant,
        "p01": float(np.percentile(y, 1)) if len(y) else float("nan"),
        "p50": float(np.percentile(y, 50)) if len(y) else float("nan"),
        "p99": float(np.percentile(y, 99)) if len(y) else float("nan"),
        "source": "paper_canonical_data_v1 / cache/fold_corpora",
        "preprocessing": "K=100 canonical prefix; cycle_attn_mask; CE/EE zero sentinels excluded",
        "normalization": "as materialized by canonical builder and historical loader",
        "unit": {"voltage": "V", "current": "nominal-capacity-normalized current", "capacity": "loader capacity curve units", "normalized_coordinate": "dimensionless xi", "q": "EOL-normalized SOH coordinate", "eta_C": "dimensionless CE", "eta_E": "dimensionless EE", "nominal_capacity": "Ah"}.get(variable, "unknown"),
    }


def curve_semantics(z: np.lib.npyio.NpzFile, keep: np.ndarray) -> dict[str, Any]:
    curves = z["cycle_curve_data"][keep].astype(np.float32)
    mask = z["cycle_attn_mask"][keep].astype(bool)
    n, l, c, m = curves.shape
    coord = curves[..., 3, :]
    current = curves[..., 1, :]
    rows = []
    for i in range(n):
        for t in np.flatnonzero(mask[i]):
            x = coord[i, t]
            cur = current[i, t]
            mid = m // 2
            rows.append(
                {
                    "coord_increasing": bool(np.all(np.diff(x) >= -2e-3)),
                    "coord_first_half_increasing": bool(np.all(np.diff(x[:mid]) >= -2e-3)),
                    "coord_second_half_increasing": bool(np.all(np.diff(x[mid:]) >= -2e-3)),
                    "first_half_charge_sign": float(np.mean(cur[:mid] > 0)),
                    "second_half_discharge_sign": float(np.mean(cur[mid:] < 0)),
                    "first_half_span": float(x[mid - 1] - x[0]),
                    "second_half_span": float(x[-1] - x[mid]),
                }
            )
    df = pd.DataFrame(rows)
    return {
        "n_cycles_checked": int(len(df)),
        "coord_increasing_fraction": float(df["coord_increasing"].mean()),
        "coord_half_increasing_fraction": float((df["coord_first_half_increasing"] & df["coord_second_half_increasing"]).mean()),
        "charge_discharge_sign_fraction": float(((df["first_half_charge_sign"] >= 0.95) & (df["second_half_discharge_sign"] >= 0.95)).mean()),
        "median_first_half_span": float(df["first_half_span"].median()),
        "median_second_half_span": float(df["second_half_span"].median()),
        # The canonical manifest proves a normalized coordinate and channel
        # order, but it does not preserve an explicit charge/discharge point
        # correspondence contract.  Current-sign sanity checks alone cannot
        # establish pointwise hysteresis correspondence, so X4 is disabled.
        "x4_formally_verified": False,
        "x4_disable_reason": "No explicit pointwise charge/discharge coordinate correspondence is retained in the canonical manifest; sign and monotonicity sanity checks are insufficient.",
    }


def deformation(curves: np.ndarray, coord: np.ndarray, valid: np.ndarray, x4_enabled: bool) -> dict[str, np.ndarray]:
    """Compute all pre-registered chi trajectories from prefix curves only."""
    curves = curves.astype(np.float32)
    valid = np.asarray(valid, dtype=bool)
    pos = np.flatnonzero(valid & np.all(np.isfinite(curves), axis=(1, 2)))
    out = {name: np.full(len(curves), np.nan, dtype=float) for name in CHI_NAMES}
    if len(pos) == 0:
        return out
    refs = curves[pos[:5]]
    vref = np.median(refs[:, 0, :], axis=0)
    qref = np.median(refs[:, 2, :], axis=0)
    xref = np.median(refs[:, 3, :], axis=0)
    dx = np.maximum(np.diff(xref.astype(float)), 1e-6)
    gref = np.diff(vref.astype(float)) / dx
    for t in pos:
        v = curves[t, 0].astype(float)
        q = curves[t, 2].astype(float)
        out["X1_voltage_L1"][t] = float(np.mean(np.abs(v - vref)))
        out["X2_voltage_gradient"][t] = float(np.mean(np.abs(np.diff(v) / dx - gref)))
        out["X3_capacity_L1"][t] = float(np.mean(np.abs(q - qref)))
        if x4_enabled:
            mid = len(v) // 2
            tt = np.linspace(0.0, 1.0, mid)
            a = xref[:mid].astype(float)
            b = xref[mid:].astype(float)
            a = (a - a[0]) / max(a[-1] - a[0], 1e-6)
            b = (b - b[0]) / max(b[-1] - b[0], 1e-6)
            vc = np.interp(tt, a, v[:mid])
            vd = np.interp(tt, b, v[mid:])
            out["X4_charge_discharge_hysteresis"][t] = float(np.mean(np.abs(vc - vd)))
    return out


def reference_policy_audit(curves: np.ndarray, cycle_mask: np.ndarray, q: np.ndarray, qv: np.ndarray) -> list[dict[str, Any]]:
    """Audit first-valid/first3/first5/first10 references without using future data."""
    rows = []
    valid_cycles = np.flatnonzero(cycle_mask & np.all(np.isfinite(curves), axis=(1, 2)))
    if not len(valid_cycles):
        return rows
    for policy, count in [("first_valid", 1), ("median_first3", 3), ("median_first5", 5), ("median_first10", 10)]:
        ref_idx = valid_cycles[: min(count, len(valid_cycles))]
        ref = np.median(curves[ref_idx, 0, :].astype(float), axis=0)
        chi = np.full(len(curves), np.nan, dtype=float)
        for t in valid_cycles:
            chi[t] = np.mean(np.abs(curves[t, 0].astype(float) - ref))
        usable = np.isfinite(chi) & qv
        # The reference policy is only observable once its chosen prefix is
        # available; mask the first reference cycles in this audit as well.
        usable[valid_cycles[: min(count, len(valid_cycles))]] = False
        d = np.diff(chi)
        dm = np.isfinite(d)
        rows.append({
            "policy": policy,
            "valid_fraction": float(np.mean(usable)),
            "first_difference_mad": float(np.median(np.abs(d[dm] - np.median(d[dm])))) if dm.any() else float("nan"),
            "within_battery_spearman_chi_1_minus_q": spearman(chi[usable], (1.0 - q)[usable]) if usable.any() else float("nan"),
        })
    return rows


def load_records(fold: str, path: Path) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    z = np.load(path, allow_pickle=False)
    split = z["split"].astype(str)
    keep = np.isin(split, ["train", "val"])
    if not np.all(z["chemistry"][keep].astype(str) == "Li-ion"):
        raise RuntimeError(f"{fold}: non-Li-ion row in primary corpus")
    semantics = curve_semantics(z, keep)
    records: list[dict[str, Any]] = []
    quality_rows: list[dict[str, Any]] = []
    curves = z["cycle_curve_data"].astype(np.float32)
    cycle_mask = z["cycle_attn_mask"].astype(bool)
    q_all, feat_all = z["soh_input"].astype(float), z["cycle_features"].astype(float)
    for i in np.flatnonzero(keep):
        q = q_all[i]
        ce, ee = feat_all[i, :, 0], feat_all[i, :, 1]
        qv = cycle_mask[i] & np.isfinite(q)
        cev = cycle_mask[i] & np.isfinite(ce) & (ce != 0)
        eev = cycle_mask[i] & np.isfinite(ee) & (ee != 0)
        # Zero in CE/EE is a loader sentinel, never a valid efficiency.
        chiv = cycle_mask[i] & np.all(np.isfinite(curves[i]), axis=(1, 2))
        chis = deformation(curves[i], curves[i, :, 3, 0], chiv, semantics["x4_formally_verified"])
        # The locked median-first5 reference becomes available at cycle 5;
        # earlier chi values are masked so chi_t remains a prefix observable.
        chiv[:5] = False
        for name in CHI_NAMES:
            chis[name][:5] = np.nan
        rec = {
            "fold": fold,
            "split": str(split[i]),
            "dataset": str(z["canonical_dataset_id"][i]),
            "battery_id": str(z["battery_id"][i]),
            "source_prefix": str(z["source_prefix"][i]),
            "q": q.copy(),
            "qv": qv,
            "eta_C": ce.copy(),
            "eta_Cv": cev,
            "eta_E": ee.copy(),
            "eta_Ev": eev,
            "chi": chis,
            "chiv": chiv,
            "cycle_mask": cycle_mask[i].copy(),
            "trajectory": z["soh_trajectory"][i].astype(float).copy(),
            "trajectory_mask": z["trajectory_mask"][i].astype(bool).copy(),
            "nominal_capacity": float(z["nominal_capacity"][i]),
            "eol_index": float(z["eol_index"][i]),
            "reference_audit": reference_policy_audit(curves[i], cycle_mask[i], q, qv),
        }
        rec["summary"] = {
            "q": summary(q, qv),
            "eta_C": summary(ce, cev),
            "eta_E": summary(ee, eev),
            **{name: summary(vals, chiv) for name, vals in chis.items()},
        }
        # Keep only compact prefix arrays in each battery record.  The raw
        # 100x4x300 curves are used for chi construction and then released;
        # retaining all copies would unnecessarily consume >1 GB across folds.
        records.append(rec)
        for var, vals, vm in [
            ("voltage", curves[i, :, 0, :], np.broadcast_to(cycle_mask[i, :, None], (K, 300))),
            ("current", curves[i, :, 1, :], np.broadcast_to(cycle_mask[i, :, None], (K, 300))),
            ("capacity", curves[i, :, 2, :], np.broadcast_to(cycle_mask[i, :, None], (K, 300))),
            ("normalized_coordinate", curves[i, :, 3, :], np.broadcast_to(cycle_mask[i, :, None], (K, 300))),
            ("q", q, qv),
            ("eta_C", ce, cev),
            ("eta_E", ee, eev),
            ("nominal_capacity", np.asarray([rec["nominal_capacity"]]), np.asarray([True])),
        ]:
            row = cycle_summary(vals, vm, var)
            row.update({"fold": fold, "split": str(split[i]), "dataset": str(z["canonical_dataset_id"][i]), "battery_id": str(z["battery_id"][i])})
            quality_rows.append(row)
    return records, semantics, quality_rows


def summarize_quality(quality_rows: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_bat = pd.DataFrame(quality_rows)
    group_cols = ["fold", "split", "dataset", "variable"]
    agg_rows = []
    for keys, g in per_bat.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys))
        row.update(
            {
                "battery_count": int(g["battery_id"].nunique()),
                "shape": ";".join(sorted(g["shape"].astype(str).unique())),
                "n_total": int(g["n_total"].sum()),
                "n_valid": int(g["n_valid"].sum()),
                "valid_inference_time_availability": float(g["n_valid"].sum() / max(g["n_total"].sum(), 1)),
                "nan_rate": float(np.average(g["nan_rate"], weights=g["n_total"])),
                "inf_rate": float(np.average(g["inf_rate"], weights=g["n_total"])),
                "zero_rate": float(np.average(g["zero_rate"], weights=g["n_total"])),
                "constant_battery_fraction": float(np.mean(g["constant_rate"].fillna(0) >= 1.0)),
                "p01": float(g["p01"].min()),
                "p50": float(g["p50"].median()),
                "p99": float(g["p99"].max()),
            }
        )
        agg_rows.append(row)
    return per_bat, pd.DataFrame(agg_rows)


def all_summary_matrix(records: list[dict[str, Any]], variable_names: list[str]) -> np.ndarray:
    rows = []
    for r in records:
        row = []
        for v in variable_names:
            row.extend(r["summary"][v])
        rows.append(row)
    return np.asarray(rows, dtype=float)


def feature_matrix(records: list[dict[str, Any]], variables: list[str]) -> np.ndarray:
    return all_summary_matrix(records, variables)


def valid_target_records(records: list[dict[str, Any]], h: int) -> tuple[np.ndarray, np.ndarray]:
    idx = K + h - 1
    vals, good = [], []
    for r in records:
        ok = idx < len(r["trajectory"]) and bool(r["trajectory_mask"][idx]) and np.isfinite(r["trajectory"][idx])
        vals.append(float(r["trajectory"][idx]) if ok else np.nan)
        good.append(ok)
    return np.asarray(vals), np.asarray(good, dtype=bool)


def fit_future_basis(train_records: list[dict[str, Any]], rank: int = 8) -> dict[str, Any]:
    T = len(BASIS_GRID)
    residuals, masks = [], []
    for r in train_records:
        qk = r["q"][np.flatnonzero(r["qv"])[-1]]
        y = r["trajectory"][BASIS_GRID]
        m = r["trajectory_mask"][BASIS_GRID] & np.isfinite(y) & (BASIS_GRID >= K)
        res = np.where(m, y - qk, 0.0)
        residuals.append(res)
        masks.append(m)
    X = np.asarray(residuals, dtype=float)
    M = np.asarray(masks, dtype=bool)
    count = np.maximum(M.sum(axis=0), 1)
    mean = np.sum(X, axis=0) / count
    centered = np.where(M, X - mean[None, :], 0.0)
    # Recover the right singular vectors from the small battery Gram matrix.
    # This is mathematically equivalent to the source-train SVD and keeps the
    # full 5000-point future geometry without a large LAPACK work array.
    gram = centered @ centered.T
    eigvals, eigvecs = np.linalg.eigh(gram)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]
    take = min(rank, int(np.sum(eigvals > 1e-12)), centered.shape[0])
    if take <= 0:
        basis = np.zeros((0, T), dtype=float)
        singular = np.zeros(0, dtype=float)
    else:
        singular = np.sqrt(eigvals[:take])
        basis = (eigvecs[:, :take].T @ centered) / singular[:, None]
    return {"mean": mean, "basis": basis, "singular_values": singular}


def oracle_coeff(r: dict[str, Any], basis_info: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, float]:
    qk = r["q"][np.flatnonzero(r["qv"])[-1]]
    y = r["trajectory"][BASIS_GRID]
    m = r["trajectory_mask"][BASIS_GRID] & np.isfinite(y)
    mf = np.flatnonzero(m & (BASIS_GRID >= K))
    if len(mf) < 12:
        return np.full(len(basis_info["basis"]), np.nan), m, qk
    B = basis_info["basis"][:, mf].T
    target = y[mf] - qk - basis_info["mean"][mf]
    coef = np.linalg.lstsq(B, target, rcond=None)[0]
    return coef, m, qk


def future_probe_for_set(train: list[dict[str, Any]], val: list[dict[str, Any]], variables: list[str], feature_label: str, basis_info: dict[str, Any]) -> list[dict[str, Any]]:
    Xtr, Xv = feature_matrix(train, variables), feature_matrix(val, variables)
    rows: list[dict[str, Any]] = []
    for h in [50, 100, 200]:
        yt, mt = valid_target_records(train, h)
        yv, mv = valid_target_records(val, h)
        if mt.sum() < 6 or mv.sum() == 0:
            continue
        alpha = choose_alpha(Xtr[mt], yt[mt, None], np.flatnonzero(mt))
        pred = ridge_fit_predict(Xtr[mt], yt[mt, None], Xv[mv], alpha).ravel()
        mae, rmse = metric_rows(yv[mv], pred)
        denom = float(np.std(yt[mt])) if np.std(yt[mt]) > 1e-8 else 1.0
        rows.append({"feature_set": feature_label, "target_type": "fixed_horizon_soh", "horizon_after_K": h, "alpha": alpha, "n_train": int(mt.sum()), "n_val": int(mv.sum()), "mae": mae, "rmse": rmse, "normalized_rmse": rmse / denom})
    if "train_coefs" not in basis_info:
        basis_info["train_coefs"] = [oracle_coeff(r, basis_info)[0] for r in train]
        basis_info["val_coefs"] = [oracle_coeff(r, basis_info)[0] for r in val]
    train_coefs = basis_info["train_coefs"]; val_coefs = basis_info["val_coefs"]
    train_ok = [np.all(np.isfinite(c)) for c in train_coefs]
    val_ok = [np.all(np.isfinite(c)) for c in val_coefs]
    mt, mv = np.asarray(train_ok), np.asarray(val_ok)
    if mt.sum() >= 6 and mv.sum() > 0:
        Ctr, Cv = np.asarray(train_coefs)[mt], np.asarray(val_coefs)[mv]
        alpha = choose_alpha(Xtr[mt], Ctr, np.flatnonzero(mt))
        predc = ridge_fit_predict(Xtr[mt], Ctr, Xv[mv], alpha)
        coef_rmse = float(np.sqrt(np.mean((predc - Cv) ** 2)))
        mape_values = []
        val_valid_records = [r for r, ok in zip(val, mv) if ok]
        for r, cp in zip(val_valid_records, predc):
            qk = r["q"][np.flatnonzero(r["qv"])[-1]]
            recon = qk + basis_info["mean"] + cp @ basis_info["basis"]
            yy = r["trajectory"][BASIS_GRID]
            mm = r["trajectory_mask"][BASIS_GRID] & np.isfinite(yy) & (BASIS_GRID >= K)
            if mm.any():
                # Report MAPE in physical SOH units after the proved Li-ion
                # mapping q_physical=0.8+0.2*q_model.
                actual_physical = 0.8 + 0.2 * yy[mm]
                pred_physical = 0.8 + 0.2 * recon[mm]
                mape_values.append(float(np.mean(np.abs((pred_physical - actual_physical) / np.maximum(np.abs(actual_physical), 0.01))) * 100.0))
        rows.append({"feature_set": feature_label, "target_type": "rank8_future_residual_basis", "horizon_after_K": "all_available_future", "alpha": alpha, "n_train": int(mt.sum()), "n_val": int(mv.sum()), "mae": float("nan"), "rmse": coef_rmse, "normalized_rmse": float("nan"), "rank8_coefficient_rmse": coef_rmse, "rank8_reconstructed_future_mape_percent": float(np.mean(mape_values)) if mape_values else float("nan"), "future_target_role": "ANALYSIS_LABEL_ONLY_NOT_MODEL_INPUT"})
    return rows


def transition_samples(records: list[dict[str, Any]], variables: list[str], horizon: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Xs, ys, groups = [], [], []
    for gi, r in enumerate(records):
        q, qv = r["q"], r["qv"]
        for t in range(0, K - horizon):
            if not (qv[t] and qv[t + horizon]):
                continue
            dq = q[t] - q[t - 1] if t > 0 and qv[t - 1] else 0.0
            row = [q[t], dq]
            for v in variables:
                if v in CHI_NAMES:
                    arr, vm = r["chi"][v], r["chiv"]
                else:
                    arr, vm = r[v], r[v + "v"]
                if not (vm[t] and np.isfinite(arr[t])):
                    row = []
                    break
                prev = arr[t] - arr[t - 1] if t > 0 and vm[t - 1] and np.isfinite(arr[t - 1]) else 0.0
                row.extend([arr[t], prev])
            if not row:
                continue
            row.append(float(t / max(K - 1, 1)))
            Xs.append(row); ys.append(float(q[t + horizon] - q[t])); groups.append(gi)
    return np.asarray(Xs, dtype=float), np.asarray(ys, dtype=float)[:, None], np.asarray(groups, dtype=int)


def dynamics_probe(train: list[dict[str, Any]], val: list[dict[str, Any]], candidate: str | None) -> list[dict[str, Any]]:
    configs = [("D0", []), ("D1_eta_C", ["eta_C"]), ("D1_eta_E", ["eta_E"])]
    if candidate:
        configs.append((f"D1_chi_{candidate}", [candidate]))
    rows = []
    for label, vars_ in configs:
        Xt, yt, gt = transition_samples(train, vars_)
        Xv, yv, gv = transition_samples(val, vars_)
        if len(Xt) < 10 or len(Xv) == 0:
            continue
        alpha = choose_alpha(Xt, yt, gt)
        pred = ridge_fit_predict(Xt, yt, Xv, alpha).ravel()
        mae, rmse = metric_rows(yv.ravel(), pred)
        rows.append({"feature_set": label, "alpha": alpha, "n_train_transitions": int(len(Xt)), "n_val_transitions": int(len(Xv)), "mae": mae, "rmse": rmse})
    return rows


def markov_probe(train: list[dict[str, Any]], val: list[dict[str, Any]], candidate: str | None) -> list[dict[str, Any]]:
    sets = [("M0_q", []), ("M1_q_CE_EE", ["eta_C", "eta_E"])]
    if candidate:
        sets.extend([(f"M2_q_chi_{candidate}", [candidate]), (f"M3_q_CE_EE_chi_{candidate}", ["eta_C", "eta_E", candidate])])
    rows = []
    for label, vars_ in sets:
        for h in [1, 5, 10]:
            Xt, yt, gt = transition_samples(train, vars_, h)
            Xv, yv, gv = transition_samples(val, vars_, h)
            if len(Xt) < 10 or len(Xv) == 0:
                continue
            alpha = choose_alpha(Xt, yt, gt)
            pred = ridge_fit_predict(Xt, yt, Xv, alpha).ravel()
            mae, rmse = metric_rows(yv.ravel(), pred)
            rows.append({"feature_set": label, "target_horizon": h, "alpha": alpha, "n_train_transitions": int(len(Xt)), "n_val_transitions": int(len(Xv)), "mae": mae, "rmse": rmse})
    return rows


def identity_probe(train: list[dict[str, Any]], val: list[dict[str, Any]], candidate: str | None) -> list[dict[str, Any]]:
    sets = [("q_only", ["q"]), ("q_CE_EE", ["q", "eta_C", "eta_E"])]
    if candidate:
        sets.extend([(f"q_chi_{candidate}", ["q", candidate]), (f"full_observed_state_{candidate}", ["q", "eta_C", "eta_E", candidate])])
    rows = []
    for label, vars_ in sets:
        Xtr, Xv = feature_matrix(train, vars_), feature_matrix(val, vars_)
        ytr, yv = np.asarray([r["dataset"] for r in train]), np.asarray([r["dataset"] for r in val])
        if len(np.unique(ytr)) < 2 or len(np.unique(yv)) < 1:
            continue
        params = robust_scale_fit(Xtr)
        model = LogisticRegression(max_iter=2000, multi_class="multinomial", random_state=SEED).fit(robust_scale_apply(Xtr, params), ytr)
        pred = model.predict(robust_scale_apply(Xv, params))
        rows.append({"feature_set": label, "n_train_batteries": int(len(train)), "n_val_batteries": int(len(val)), "dataset_classes_train": int(len(np.unique(ytr))), "balanced_accuracy": float(balanced_accuracy_score(yv, pred))})
    return rows


def recovery_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for r in records:
        for scope, arr, mask, start in [("prefix", r["q"], r["qv"], 0), ("future_labels", r["trajectory"], r["trajectory_mask"], K)]:
            arr = np.asarray(arr, dtype=float)
            valid = np.asarray(mask, dtype=bool) & np.isfinite(arr)
            if start > 0:
                valid[:start] = False
            idx = np.flatnonzero(valid)
            delta = np.full(len(arr), np.nan)
            if len(idx) > 1:
                for j in idx[1:]:
                    prev = idx[idx < j]
                    if len(prev):
                        delta[j] = arr[j] - arr[prev[-1]]
            pos = delta[np.isfinite(delta) & (delta > 0)]
            rows.append({"fold": r["fold"], "split": r["split"], "dataset": r["dataset"], "battery_id": r["battery_id"], "scope": scope, "n_valid": int(np.isfinite(delta).sum()), "positive_delta_count": int(len(pos)), "positive_delta_frequency": float(len(pos) / max(np.isfinite(delta).sum(), 1)), "median_positive_amplitude": float(np.median(pos)) if len(pos) else 0.0, "p95_positive_amplitude": float(np.percentile(pos, 95)) if len(pos) else 0.0, "max_positive_run_length": max_positive_run(delta, np.isfinite(delta))})
    return rows


def make_figures(records_by_fold: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]], future_df: pd.DataFrame, dynamics_df: pd.DataFrame, identity_df: pd.DataFrame, recovery_df: pd.DataFrame, out: Path, assoc_df: pd.DataFrame, chosen_chi: str | None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight", "font.size": 9})
    all_records = [r for tr, va in records_by_fold.values() for r in tr + va]
    rep = all_records[0]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(rep["q"], label="q")
    ax.plot(rep["eta_C"], label="CE")
    ax.plot(rep["eta_E"], label="EE")
    ax.set(xlabel="prefix cycle", ylabel="value", title="Representative q / CE / EE prefix trajectories"); ax.legend(ncol=3); fig.savefig(out / "01_q_ce_ee_trajectories.png"); plt.close(fig)
    qdf = pd.DataFrame([x for x in ([])])
    ce = []
    for r in all_records:
        ce.append({"dataset": r["dataset"], "CE_valid": np.mean(r["eta_Cv"]), "EE_valid": np.mean(r["eta_Ev"]), "CE_sentinel": np.mean(r["cycle_mask"] & (r["eta_C"] == 0)), "EE_sentinel": np.mean(r["cycle_mask"] & (r["eta_E"] == 0))})
    cdf = pd.DataFrame(ce).groupby("dataset").mean(numeric_only=True)
    fig, ax = plt.subplots(figsize=(7, 3.5)); cdf[["CE_valid", "EE_valid", "CE_sentinel", "EE_sentinel"]].plot.bar(ax=ax); ax.set_ylim(0, 1.05); ax.set_title("CE/EE valid and sentinel-zero fractions by dataset"); ax.set_ylabel("fraction"); fig.savefig(out / "02_ce_ee_valid_sentinel_fraction.png"); plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.5), sharex=True)
    for ax, name in zip(axes.ravel(), CHI_NAMES):
        ax.plot(rep["chi"][name], label=name); ax.set_title(name); ax.set_xlabel("prefix cycle"); ax.set_ylabel("chi")
    fig.suptitle("Pre-registered chi candidate trajectories"); fig.savefig(out / "03_x1_x4_chi_trajectories.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4));
    for r in all_records[:: max(1, len(all_records) // 100)]:
        name = chosen_chi or "X1_voltage_L1"; x = r["chi"][name]; y = 1.0 - r["q"]; m = np.isfinite(x) & r["qv"]; ax.scatter(x[m], y[m], s=5, alpha=.25)
    ax.set(xlabel=f"{chosen_chi or 'X1_voltage_L1'}", ylabel="1-q", title="chi versus capacity loss"); fig.savefig(out / "04_chi_vs_capacity_loss.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.5));
    if len(assoc_df): assoc_df.boxplot(column="rho_chi_1_minus_q", by="candidate", ax=ax); ax.set_title("Within-battery Spearman distributions"); fig.suptitle(""); ax.set_ylabel("Spearman rho")
    fig.savefig(out / "05_within_battery_spearman_distributions.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4));
    if len(future_df):
        p = future_df[future_df["target_type"] == "fixed_horizon_soh"].copy(); p.groupby("feature_set")["normalized_rmse"].mean().sort_values().plot.bar(ax=ax); ax.set_ylabel("macro normalized RMSE"); ax.set_title("Future probe: q-only versus candidate feature sets")
    fig.savefig(out / "06_future_probe_improvement.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4));
    if len(dynamics_df): dynamics_df.groupby("feature_set")["rmse"].mean().sort_values().plot.bar(ax=ax); ax.set_ylabel("RMSE"); ax.set_title("One-step dynamics probe")
    fig.savefig(out / "07_one_step_dynamics_rmse.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4));
    if len(identity_df): identity_df.groupby("feature_set")["balanced_accuracy"].mean().plot.bar(ax=ax); ax.set_ylim(0, 1.05); ax.set_ylabel("balanced accuracy"); ax.set_title("Dataset identity separability")
    fig.savefig(out / "08_dataset_separability.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4));
    if len(recovery_df): recovery_df[recovery_df["scope"] == "future_labels"]["p95_positive_amplitude"].plot.hist(ax=ax, bins=20); ax.set_xlabel("positive delta q amplitude"); ax.set_title("Positive SOH recovery amplitudes")
    fig.savefig(out / "09_recovery_amplitudes.png"); plt.close(fig)
    retained = ["q", "eta_C", "eta_E"] + ([chosen_chi] if chosen_chi else [])
    vals = [[r["summary"][v][0] for v in retained] for r in all_records]
    arr = np.asarray(vals, dtype=float)
    valid_rows = np.isfinite(arr).all(axis=1)
    corr = np.corrcoef(arr[valid_rows].T) if valid_rows.sum() >= 2 else np.eye(len(retained))
    fig, ax = plt.subplots(figsize=(5, 4)); im=ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm"); ax.set_xticks(range(len(retained)), ["q", "CE", "EE"] + (["chi"] if chosen_chi else [])); ax.set_yticks(range(len(retained)), ["q", "CE", "EE"] + (["chi"] if chosen_chi else [])); fig.colorbar(im, ax=ax); ax.set_title("Final retained observed-state correlation matrix"); fig.savefig(out / "10_final_state_correlation.png"); plt.close(fig)


def lineage_audit(repo_root: Path, source_root: Path, fold_paths: dict[str, Path], semantics_by_fold: dict[str, Any]) -> dict[str, Any]:
    files = [
        repo_root / "scripts/build_paper_canonical_corpus.py",
        repo_root / "research/DATA_PROVENANCE.md",
        repo_root / "audit/BASELINE_DATA_DEPENDENCY_AUDIT.json",
        repo_root / "baselines/BatteryMFormer/data_provider/data_loader_soh_optimized.py",
        repo_root / "baselines/BatteryMFormer/models/BatteryMFormer.py",
    ]
    manifest_path = source_root / "data/paper_canonical_data_v1/MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    return {
        "protocol": "A0_PHYSICAL_STATE_IDENTIFIABILITY_AUDIT",
        "seed": SEED,
        "source_root": str(source_root),
        "canonical_manifest": manifest,
        "audited_repo_files": {str(p.relative_to(repo_root)): {"exists": p.exists(), "sha256": sha256(p) if p.exists() else None} for p in files},
        "fold_corpora": {k: {"path": str(v), "sha256": sha256(v)} for k, v in fold_paths.items()},
        "allowed_configurations": FOLDS,
        "allowed_splits": ["train", "val"],
        "excluded_split": "test_not_materialized_into_outputs",
        "channel_order": ["voltage", "current", "capacity", "normalized_coordinate"],
        "normalized_coordinate_semantics": "dimensionless normalized within-cycle coordinate xi; SOC name rejected unless independently proved",
        "future_raw_curves_after_K": False,
        "future_soh_role": "label_only",
        "soh_lineage": {
            "historical_loader_formula": "tmp_soh_trajectory=(soh_trajectory-eol_threshold)/(1-eol_threshold)",
            "canonical_fields": ["soh_input", "soh_trajectory"],
            "selected_li_datasets": ["CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR"],
            "eol_threshold_rule_for_selected_li": "0.8 because the loader special-cases only CALB at 0.9 and CALB is absent from the selected Li-ion configurations",
            "q_model": "(raw SOH - 0.8) / 0.2, materialized in soh_input and soh_trajectory",
            "q_physical": "0.8 + 0.2*q_model, deterministically recoverable for the selected Li-ion datasets from the loader rule",
            "a1_supervision_recommendation": "q_model; q_physical may be derived for interpretation but is not a separate observed input",
        },
        "ce_ee_lineage": {
            "ce": "charge/discharge capacity ratio from historical loader; zero denotes invalid/bad cycle sentinel",
            "ee": "discharge/charge energy ratio from historical loader; zero denotes invalid/bad cycle sentinel",
            "valid_masks": "finite and nonzero, intersected with cycle_attn_mask",
        },
        "curve_semantics_by_fold": semantics_by_fold,
        "capacity_lineage": "capacity channel is preserved by the historical loader and is comparable within repeated cycles; cross-battery physical-unit comparability is not assumed for state semantics",
        "hysteresis_lineage": "X4 is disabled because the canonical manifest does not retain an explicit pointwise charge/discharge correspondence contract; current-sign and monotonicity checks alone are insufficient",
    }


def write_lineage_md(path: Path, data: dict[str, Any]) -> None:
    path.write_text("""# A0 data lineage audit\n\n""" + "\n".join([
        f"- protocol: `{data['protocol']}`; seed: `{data['seed']}`",
        f"- canonical corpus: `{data['canonical_manifest'].get('corpus', 'unknown')}`; shape: `{data['canonical_manifest'].get('integrity', {}).get('curve_shape')}`",
        "- channel order: `voltage, current, capacity, normalized_coordinate`; the fourth channel is called normalized within-cycle coordinate ξ.",
        "- only source-train/source-validation rows from the four development configurations were analyzed; held-out test rows were excluded from all outputs.",
        "- future raw curves after K=100 are absent; future SOH is label-only for diagnostics.",
        "- `q_model` is the loader's EOL-threshold-normalized SOH coordinate. All selected Li-ion dataset IDs use the loader's 0.8 threshold rule, so `q_physical = 0.8 + 0.2*q_model` is a deterministic interpretation mapping.",
        "- CE/EE zeros are invalid-cycle sentinels and are excluded through `ce_valid_mask`/`ee_valid_mask`.",
        "- X3 is treated as a within-battery capacity-profile deformation diagnostic; cross-battery physical-unit comparability is not claimed.",
        "- X4 is disabled because the canonical manifest lacks an explicit pointwise charge/discharge correspondence contract; sign and monotonicity checks alone do not prove it.",
        "",
        "## Audited files and hashes",
        *[f"- `{k}`: `{v.get('sha256')}`" for k, v in data["audited_repo_files"].items()],
        "",
        "## SOH mapping",
        "The historical loader explicitly applies `(SOH - eol_threshold) / (1 - eol_threshold)` before writing `soh_input` and `soh_trajectory`. A0 therefore uses q as the materialized normalized capacity-health coordinate and does not relabel it as raw physical SOH.",
        "",
        "## Leakage boundary",
        "All normalization, reference curves, target geometry and Ridge selection are fit from source-train batteries. Validation labels are used only once for diagnostics; no test split is read into an A0 output.",
    ]) + "\n", encoding="utf-8")


def write_quality_md(path: Path, quality_json: dict[str, Any]) -> None:
    lines = ["# A0 observable quality audit", "", f"- protocol: `{quality_json['protocol']}`", f"- CE/EE zero sentinels excluded: `{quality_json['ce_ee_zero_sentinel_policy']}`", "", "## Variable rules", "", "| variable | valid definition | unit/semantic |", "|---|---|---|", "| voltage | finite curve points under cycle mask | V |", "| current | finite curve points under cycle mask | nominal-capacity-normalized current |", "| capacity | finite curve points under cycle mask | loader capacity curve units |", "| normalized coordinate | finite curve points under cycle mask | dimensionless ξ |", "| q | finite SOH prefix under cycle mask | EOL-normalized SOH coordinate |", "| eta_C | finite and nonzero CE under cycle mask | coulombic efficiency |", "| eta_E | finite and nonzero EE under cycle mask | energy efficiency |", "| nominal capacity | finite battery scalar | Ah |", "", "## Gate summaries", ""]
    for k, v in quality_json.get("gates", {}).items(): lines.append(f"- **{k}**: `{v}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[2] / "battery-tsfm-bdtf-paper")
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    np.random.seed(SEED)
    repo_root = args.repo_root.resolve(); source_root = args.source_root.resolve(); out_root = args.output_root.resolve()
    result_dir = out_root / "results/a0_state_identifiability"; result_dir.mkdir(parents=True, exist_ok=True)
    report_dir = out_root / "report"; report_dir.mkdir(parents=True, exist_ok=True)
    audit_dir = out_root / "audit"; audit_dir.mkdir(parents=True, exist_ok=True)
    config_path = out_root / "configs/A0_PHYSICAL_STATE_CANDIDATES.json"
    if not config_path.exists(): raise FileNotFoundError(config_path)
    config_sha = sha256(config_path)
    (out_root / "configs/A0_PHYSICAL_STATE_CANDIDATES.sha256").write_text(config_sha + "  A0_PHYSICAL_STATE_CANDIDATES.json\n", encoding="utf-8")
    fold_paths = {fold: source_root / "cache/fold_corpora" / f"{fold}.npz" for fold in FOLDS}
    if any(not p.exists() for p in fold_paths.values()): raise FileNotFoundError([str(p) for p in fold_paths.values() if not p.exists()])
    records_by_fold: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]] ] = {}
    semantics_by_fold, quality_rows = {}, []
    all_assoc = []
    for fold, path in fold_paths.items():
        records, semantics, qrows = load_records(fold, path)
        semantics_by_fold[fold] = semantics; quality_rows.extend(qrows)
        tr = [r for r in records if r["split"] == "train"]; va = [r for r in records if r["split"] == "val"]
        records_by_fold[fold] = (tr, va)
        for r in records:
            for name in CHI_NAMES:
                rho = spearman(r["chi"][name], 1.0 - r["q"])
                all_assoc.append({"fold": fold, "split": r["split"], "dataset": r["dataset"], "battery_id": r["battery_id"], "candidate": name, "rho_chi_1_minus_q": rho})
        print(f"loaded {fold}: train={len(tr)} val={len(va)} x4={semantics['x4_formally_verified']}", flush=True)
    per_bat, per_dataset = summarize_quality(quality_rows)
    per_bat.to_csv(result_dir / "per_battery_observable_stats.csv", index=False)
    per_dataset.to_csv(result_dir / "per_dataset_observable_stats.csv", index=False)
    assoc_df = pd.DataFrame(all_assoc); assoc_df.to_csv(result_dir / "within_battery_spearman.csv", index=False)
    reference_rows = []
    for fold, (tr, va) in records_by_fold.items():
        for r in tr + va:
            for row in r["reference_audit"]:
                reference_rows.append({"fold": fold, "split": r["split"], "dataset": r["dataset"], "battery_id": r["battery_id"], **row})
    reference_df = pd.DataFrame(reference_rows)
    reference_df.to_csv(result_dir / "chi_reference_robustness.csv", index=False)
    lineage = lineage_audit(repo_root, source_root, fold_paths, semantics_by_fold)
    write_json(audit_dir / "A0_DATA_LINEAGE.json", lineage); write_lineage_md(audit_dir / "A0_DATA_LINEAGE.md", lineage)
    # Quality gates and source-train scaling diagnostics for chi candidates.
    chi_quality = {}
    for name in CHI_NAMES:
        fold_stats = []
        for fold, (tr, va) in records_by_fold.items():
            recs = tr + va
            coverage = float(np.mean([np.mean(np.isfinite(r["chi"][name])) >= 0.95 for r in recs])) if recs else 0.0
            tr_summary = np.asarray([r["summary"][name] for r in tr], dtype=float)
            all_summary = np.asarray([r["summary"][name] for r in recs], dtype=float)
            if np.isfinite(tr_summary).any():
                scale = robust_scale_fit(tr_summary)
                scaled_std = robust_scale_apply(all_summary, scale)[:, 4]
                near_const = float(np.mean(np.isfinite(scaled_std) & (np.abs(scaled_std) < 1e-6)))
            else:
                near_const = 1.0
            rr = assoc_df[(assoc_df.fold == fold) & (assoc_df.candidate == name)]["rho_chi_1_minus_q"].dropna()
            med_abs = float(np.median(np.abs(rr))) if len(rr) else float("nan")
            pos_consistency = float(max(np.mean(rr >= 0), np.mean(rr <= 0))) if len(rr) else float("nan")
            fold_stats.append({"fold": fold, "coverage_battery_fraction": coverage, "near_constant_fraction": near_const, "median_abs_rho": med_abs, "direction_consistency": pos_consistency})
        chi_quality[name] = {"per_fold": fold_stats, "coverage_gate": sum(x["coverage_battery_fraction"] >= 0.90 for x in fold_stats) >= 3, "nondegenerate_gate": sum(x["near_constant_fraction"] <= 0.25 for x in fold_stats) >= 3, "association_gate": sum(x["median_abs_rho"] >= 0.20 and x["direction_consistency"] >= 0.60 for x in fold_stats) >= 3}
    quality_json = {"protocol": "A0_PHYSICAL_STATE_IDENTIFIABILITY_AUDIT", "seed": SEED, "ce_ee_zero_sentinel_policy": "zero is invalid and excluded from CE/EE valid masks", "excluded_test_rows": True, "development_configurations": FOLDS, "q_model_mapping": "(raw SOH-0.8)/0.2; q_physical=0.8+0.2*q_model for selected Li-ion dataset IDs", "reference_robustness_policy": "median_first5 is fixed by the locked protocol; first_valid/median_first3/median_first10 are diagnostics only and are not selected by future performance", "reference_robustness_summary": reference_df.groupby("policy")["within_battery_spearman_chi_1_minus_q"].agg(["count", "median", "mean"]).to_dict() if len(reference_df) else {}, "gates": {"chi_quality": chi_quality}}
    write_json(audit_dir / "A0_OBSERVABLE_QUALITY.json", quality_json); write_quality_md(audit_dir / "A0_OBSERVABLE_QUALITY.md", quality_json)
    # Fixed candidate formulas are evaluated; only the pre-registered candidates are eligible for selection.
    future_rows, dynamics_rows, markov_rows, identity_rows, recovery = [], [], [], [], []
    candidate_future = {name: [] for name in CHI_NAMES}; candidate_dyn = {name: [] for name in CHI_NAMES}
    for fold, (tr, va) in records_by_fold.items():
        basis = fit_future_basis(tr, rank=8)
        sets = [("P0", ["q"]), ("P1", ["q", "eta_C"]), ("P2", ["q", "eta_E"]), ("P3", ["q", "eta_C", "eta_E"])]
        for label, vars_ in sets:
            for row in future_probe_for_set(tr, va, vars_, label, basis): row.update({"fold": fold}); future_rows.append(row)
        for name in CHI_NAMES:
            if not chi_quality[name]["coverage_gate"]:
                continue
            for row in future_probe_for_set(tr, va, ["q", name], f"P4_{name}", basis): row.update({"fold": fold}); future_rows.append(row); candidate_future[name].append(row)
            for row in future_probe_for_set(tr, va, ["q", "eta_C", "eta_E", name], f"P5_{name}", basis): row.update({"fold": fold}); future_rows.append(row)
        # Run the one-step probe for every pre-registered chi formula. Selection
        # below is based on the locked formula set, never on candidate addition.
        for chi_name in CHI_NAMES:
            dynamics_rows.extend([{**row, "fold": fold} for row in dynamics_probe(tr, va, chi_name)])
        for chi_name in CHI_NAMES:
            markov_rows.extend([{**row, "fold": fold} for row in markov_probe(tr, va, chi_name)])
            identity_rows.extend([{**row, "fold": fold} for row in identity_probe(tr, va, chi_name)])
        recovery.extend(recovery_rows(tr + va))
    future_df = pd.DataFrame(future_rows); future_df.to_csv(result_dir / "future_information_probe.csv", index=False)
    dynamics_df = pd.DataFrame(dynamics_rows); dynamics_df.to_csv(result_dir / "prefix_dynamics_probe.csv", index=False)
    markov_df = pd.DataFrame(markov_rows); markov_df.to_csv(result_dir / "markov_diagnostic.csv", index=False)
    identity_df = pd.DataFrame(identity_rows); identity_df.to_csv(result_dir / "domain_identity_probe.csv", index=False)
    recovery_df = pd.DataFrame(recovery); recovery_df.to_csv(result_dir / "recovery_events.csv", index=False)
    # Determine S-C/S-D from locked candidate results. Selection uses only preregistered formulas.
    base = future_df[(future_df.feature_set == "P0") & (future_df.target_type == "fixed_horizon_soh")]
    base_rank = future_df[(future_df.feature_set == "P0") & (future_df.target_type == "rank8_future_residual_basis")]

    def future_gate(feature_label: str) -> dict[str, Any]:
        fixed = future_df[(future_df.feature_set == feature_label) & (future_df.target_type == "fixed_horizon_soh")]
        rank = future_df[(future_df.feature_set == feature_label) & (future_df.target_type == "rank8_future_residual_basis")]
        result = {
            "rank8_mape_macro_improvement_pp": float("nan"),
            "rank8_configs_nonnegative": 0,
            "c1_rank8_pass": False,
            "horizon_macro_relative_reduction_percent": {},
            "horizons_ge_3pct": 0,
            "fixed_configs_nonnegative": 0,
            "c2_fixed_horizon_pass": False,
            "future_gate": False,
        }
        if len(rank) and len(base_rank):
            m = rank.merge(base_rank[["fold", "rank8_reconstructed_future_mape_percent"]], on="fold", suffixes=("_cand", "_base"))
            if len(m):
                gains = m["rank8_reconstructed_future_mape_percent_base"] - m["rank8_reconstructed_future_mape_percent_cand"]
                result["rank8_mape_macro_improvement_pp"] = float(gains.mean())
                result["rank8_configs_nonnegative"] = int((gains >= 0).sum())
                result["c1_rank8_pass"] = bool(result["rank8_mape_macro_improvement_pp"] >= 0.03 and result["rank8_configs_nonnegative"] >= 3)
        if len(fixed) and len(base):
            m = fixed.merge(base[["fold", "horizon_after_K", "normalized_rmse"]], on=["fold", "horizon_after_K"], suffixes=("_cand", "_base"))
            if len(m):
                m["relative_reduction"] = (m["normalized_rmse_base"] - m["normalized_rmse_cand"]) / m["normalized_rmse_base"].replace(0, np.nan)
                horizon_macro = m.groupby("horizon_after_K")["relative_reduction"].mean()
                result["horizon_macro_relative_reduction_percent"] = {str(int(k)): float(v * 100.0) for k, v in horizon_macro.items()}
                result["horizons_ge_3pct"] = int((horizon_macro >= 0.03).sum())
                config_rel = m.groupby("fold")["relative_reduction"].mean()
                result["fixed_configs_nonnegative"] = int((config_rel >= 0).sum())
                result["c2_fixed_horizon_pass"] = bool(result["horizons_ge_3pct"] >= 2 and result["fixed_configs_nonnegative"] >= 3)
        result["future_gate"] = bool(result["c1_rank8_pass"] or result["c2_fixed_horizon_pass"])
        return result

    chi_scores = {}
    for name in CHI_NAMES:
        chi_scores[name] = future_gate(f"P4_{name}")
    # Dynamics diagnostic gate is assessed against D0; X1 is the fixed audit representative.
    dyn_gate = {}
    for label in ["D1_eta_C", "D1_eta_E"] + [f"D1_chi_{name}" for name in CHI_NAMES]:
        rels = []
        for fold in FOLDS:
            d = dynamics_df[dynamics_df.fold == fold]
            b = d[d.feature_set == "D0"]["rmse"].mean(); c = d[d.feature_set == label]["rmse"].mean()
            if np.isfinite(b) and b != 0 and np.isfinite(c): rels.append((b - c) / b)
        dyn_gate[label] = {"macro_relative_rmse_gain_percent": float(np.mean(rels) * 100) if rels else float("nan"), "configs_nonnegative": int(sum(x >= 0 for x in rels)), "dynamics_gate": bool(rels and np.mean(rels) >= 0.02 and sum(x >= 0 for x in rels) >= 3)}
    for name in CHI_NAMES: chi_quality[name]["future_gate"] = chi_scores[name]["future_gate"]; chi_quality[name]["future_score"] = chi_scores[name]
    for name in CHI_NAMES:
        chi_quality[name]["dynamics_gate"] = dyn_gate.get(f"D1_chi_{name}", {}).get("dynamics_gate", False)
    quality_eligible = [name for name in CHI_NAMES if chi_quality[name]["coverage_gate"] and chi_quality[name]["nondegenerate_gate"] and chi_quality[name]["association_gate"]]
    future_eligible = [name for name in quality_eligible if chi_quality[name]["future_gate"]]
    eligible = future_eligible if future_eligible else [name for name in quality_eligible if chi_quality[name]["dynamics_gate"]]
    def chi_selection_key(name: str) -> tuple[float, float, int]:
        rank_gain = chi_scores[name].get("rank8_mape_macro_improvement_pp", float("nan"))
        horizon_values = list(chi_scores[name].get("horizon_macro_relative_reduction_percent", {}).values())
        # Compare candidates on the gate that they actually pass: rank-8 MAPE
        # gain for C1, otherwise macro fixed-horizon relative reduction for C2.
        primary = float(rank_gain) if chi_scores[name].get("c1_rank8_pass", False) and np.isfinite(rank_gain) else (float(np.mean(horizon_values)) if horizon_values else -1e9)
        secondary = float(rank_gain) if np.isfinite(rank_gain) else -1e9
        return (-primary, -secondary, CHI_NAMES.index(name))
    chosen_chi = sorted(eligible, key=chi_selection_key)[0] if eligible else None
    # CE/EE state gates.
    roles = {"q": "MANDATORY_STATE"}
    variable_gates = {}
    for var, pset, dset in [("eta_C", "P1", "D1_eta_C"), ("eta_E", "P2", "D1_eta_E")]:
        vals = [r[var + "v"].mean() for f in FOLDS for r in records_by_fold[f][0] + records_by_fold[f][1]]
        avail = float(np.mean(np.asarray(vals) >= 0.90))
        gate = future_gate(pset)
        d = dynamics_df[dynamics_df.feature_set == dset]; d0 = dynamics_df[dynamics_df.feature_set == "D0"]; rels = []
        for f in FOLDS:
            a, c = d0[d0.fold == f].rmse.mean(), d[d.fold == f].rmse.mean()
            if np.isfinite(a) and a != 0 and np.isfinite(c): rels.append((a - c) / a)
        stability = avail >= 0.90 and np.isfinite(np.mean(vals))
        sc = bool(gate["future_gate"])
        sd = bool(rels and np.mean(rels) >= 0.02 and sum(x >= 0 for x in rels) >= 3)
        variable_gates[var] = {"availability_fraction_ge90": avail, "stability": stability, "future_gate": sc, "future_score": gate, "dynamics_gate": sd, "mandatory_gate": bool(avail >= 0.90 and stability and sc and sd), "auxiliary_gate": bool(avail >= 0.90 and stability and (sc or sd))}
        roles[var] = "MANDATORY_STATE" if variable_gates[var]["mandatory_gate"] else ("AUXILIARY_CONTEXT" if variable_gates[var]["auxiliary_gate"] else "REJECT")
    variable_gates["chi"] = {"chosen_candidate": chosen_chi, "candidate_gates": chi_quality}
    if chosen_chi and chi_quality[chosen_chi]["future_gate"] and chi_quality[chosen_chi]["dynamics_gate"]: roles["chi"] = "MANDATORY_STATE"
    elif chosen_chi and (chi_quality[chosen_chi]["future_gate"] or chi_quality[chosen_chi]["dynamics_gate"]): roles["chi"] = "AUXILIARY_CONTEXT"
    else: roles["chi"] = "REJECT"
    non_soh_mand = [v for v in ["eta_C", "eta_E", "chi"] if roles[v] == "MANDATORY_STATE"]
    aux = [v for v in ["eta_C", "eta_E", "chi"] if roles[v] == "AUXILIARY_CONTEXT"]
    status = "STATE_SCHEMA_READY" if non_soh_mand else ("STATE_SCHEMA_PARTIAL" if aux else "STATE_SCHEMA_NOT_SUPPORTED")
    rec_pref = recovery_df[recovery_df.scope == "prefix"]; rec_fut = recovery_df[recovery_df.scope == "future_labels"]
    macro_pref = float(rec_pref.groupby("fold").positive_delta_frequency.mean().mean()) if len(rec_pref) else 0.0
    macro_fut = float(rec_fut.groupby("fold").positive_delta_frequency.mean().mean()) if len(rec_fut) else 0.0
    recovery_yes = bool(macro_pref >= 0.02 and macro_fut >= 0.02 and sum(rec_pref.groupby("fold").positive_delta_frequency.mean() >= 0.02) >= 3)
    recovery_recommendation = "YES" if recovery_yes else "NO"
    rejected = [v for v in ["eta_C", "eta_E"] if roles[v] == "REJECT"]
    rejected.extend([name for name in CHI_NAMES if name != chosen_chi])
    rejected.extend(["normalized_coordinate", "nominal_capacity"])
    observed_inputs = ["q"] + ([chosen_chi] if chosen_chi and roles["chi"] == "MANDATORY_STATE" else [])
    context_inputs = [v for v in ["eta_C", "eta_E"] if roles[v] == "AUXILIARY_CONTEXT"]
    schema = {"protocol": "A0_PHYSICAL_STATE_IDENTIFIABILITY_AUDIT", "seed": SEED, "status": status, "A1_STATE_VECTOR": ["q"] + [v for v in ["eta_C", "eta_E", "chi"] if roles[v] == "MANDATORY_STATE"], "A1_OBSERVATION_INPUTS": observed_inputs, "A1_CONTEXT_INPUTS": context_inputs, "A1_REJECTED_OBSERVABLES": rejected, "roles": roles, "chosen_chi": chosen_chi, "chi_semantic": "electrochemical curve-deformation coordinate", "chi_reference_policy": "median_first5", "z_t": {"semantic": "unresolved degradation state", "direct_supervision": False, "dimension": "NOT_DECIDED_IN_A0"}, "recovery_branch_recommended": recovery_recommendation, "recovery_evidence": {"prefix_macro_positive_delta_frequency": macro_pref, "future_label_macro_positive_delta_frequency": macro_fut, "rule": "YES if both macro frequencies >=2% and >=3/4 folds have prefix frequency >=2%; future labels remain diagnostic-only"}, "gates": variable_gates, "candidate_config_sha256": config_sha}
    write_json(out_root / "configs/A0_STATE_SCHEMA_LOCK.json", schema)
    schema_md = ["# A0 physical state schema", "", f"**Final status: `{status}`**", "", "## Allowed A1 conclusions", "", f"- `A1_STATE_VECTOR = {schema['A1_STATE_VECTOR']}`", f"- `A1_OBSERVATION_INPUTS = {schema['A1_OBSERVATION_INPUTS']}`", f"- `A1_CONTEXT_INPUTS = {schema['A1_CONTEXT_INPUTS']}`", f"- `A1_REJECTED_OBSERVABLES = {schema['A1_REJECTED_OBSERVABLES']}`", f"- `RECOVERY_BRANCH_RECOMMENDED = {recovery_recommendation}`", "", "## Observable semantics", "", "| observable | semantic / source | role | evidence |", "|---|---|---|---|", f"| q_t | `q_model=(SOH-0.8)/0.2` from `soh_input`; `q_physical=0.8+0.2*q_model` for selected Li-ion datasets | MANDATORY_STATE | q is finite and present in the K=100 prefix |", f"| eta_C_t | coulombic efficiency; zero sentinel excluded by `ce_valid_mask` | {roles['eta_C']} | availability, future probe and dynamics probe recorded in CSV |", f"| eta_E_t | energy efficiency; zero sentinel excluded by `ee_valid_mask` | {roles['eta_E']} | availability, future probe and dynamics probe recorded in CSV |", f"| chi_t | electrochemical curve-deformation coordinate; formula `{chosen_chi or 'none retained'}`; reference `median_first5`; X4 disabled | {roles['chi']} | pre-registered X1-X4 quality and incremental gates |", "| z_t | unresolved degradation state; no direct supervision; dimension not decided in A0 | NEXT_STAGE_LATENT | A0 does not assign physical semantics or dimension |", "", "## Leakage and scope", "", "- Only K=100 prefix observables enter features.", "- Test rows, future raw curves, future EOL normalization and future statistics as features are excluded.", "- Future labels are used only for diagnostic probes and recovery audit.", "- Ridge alpha is selected by source-train battery-level 3-fold CV; source-validation is evaluated once.", "- No A1/A2 network, ODE solver, Moirai/LoRA or battery adapter is implemented in A0.", ""]
    (report_dir / "A0_PHYSICAL_STATE_SCHEMA.md").write_text("\n".join(schema_md), encoding="utf-8")
    write_json(report_dir / "A0_PHYSICAL_STATE_SCHEMA.json", schema)
    make_figures(records_by_fold, future_df, dynamics_df, identity_df, recovery_df, out_root / "report/figures/a0_state_identifiability", assoc_df, chosen_chi)
    # The report is intentionally generated after every probe and figure has been written.
    report = ["# A0 Physical State Identifiability Audit", "", f"- final status: **{status}**", f"- seed: `{SEED}`; K: `{K}`", f"- configurations: `{', '.join(FOLDS)}`; only source-train/source-validation used", f"- held-out split: excluded from all analysis outputs", "", "## First-principles conclusion", "", "The audit asks which prefix observables have direct lineage, stable measurement behavior and incremental diagnostic evidence for future degradation dynamics. q is retained because it is the materialized capacity-health coordinate. CE, EE and the pre-registered curve-deformation candidates are accepted only through the explicit availability, stability, future-information and dynamics gates recorded in the machine-readable lock.", "", "## State decision", "", f"- `A1_STATE_VECTOR = {schema['A1_STATE_VECTOR']}`", f"- `A1_OBSERVATION_INPUTS = {schema['A1_OBSERVATION_INPUTS']}`", f"- `A1_CONTEXT_INPUTS = {schema['A1_CONTEXT_INPUTS']}`", f"- `A1_REJECTED_OBSERVABLES = {schema['A1_REJECTED_OBSERVABLES']}`", f"- `RECOVERY_BRANCH_RECOMMENDED = {recovery_recommendation}`", "", "## Risks and limitations", "", "- q_model is the loader coordinate `(SOH-0.8)/0.2`; the selected Li-ion dataset IDs follow the loader's 0.8 threshold rule, so q_physical is interpreted as `0.8+0.2*q_model`.", "- CE/EE availability depends on loader sentinel handling and may differ by dataset.", "- chi is a data-derived deformation coordinate. It is not called polarization, internal resistance or kinetic loss.", "- Future probes are diagnostic-only. Rank-8 coefficients for validation are oracle analysis labels and never model inputs.", "- Dataset identity separability is a risk diagnostic, not an automatic failure gate.", "", "## Required artifacts", "", "- lineage and quality audits: `audit/A0_DATA_LINEAGE.*`, `audit/A0_OBSERVABLE_QUALITY.*`", "- machine-readable probes: `results/a0_state_identifiability/*.csv`", "- final schema: `report/A0_PHYSICAL_STATE_SCHEMA.md`, `configs/A0_STATE_SCHEMA_LOCK.json`", "- figures: `report/figures/a0_state_identifiability/`", ""]
    (report_dir / "A0_PHYSICAL_STATE_IDENTIFIABILITY_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"status": status, "chosen_chi": chosen_chi, "roles": roles, "recovery_branch_recommended": recovery_recommendation, "config_sha256": config_sha}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""S3-P0: CPU FP64 bounded nonlinear least-squares oracle for the 5-param analytic curve.

Fits per-battery fixed S=100 true future SOH curves using:
    v(t) = r0 + re * exp(-lam * t) + rk * sigmoid((t - kappa) / w),  w = 100.0
    D(t) = \\int_0^t v(\\tau) d\\tau  (D(0) = 0)
    y_hat(c) = y_anchor - D(c - anchor_cn),  for valid real labels c > 100, c <= eol_cn.
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.optimize import least_squares

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN, PREFIX_LEN, slice_causal_prefix_batch
from scripts.birole_pr_mamba_phase1.metrics import Phase1MetricAccumulator
from scripts.birole_pr_mamba_phase1.models import build_phase1_arm
from scripts.phaseband_mamba_phase2a.analytic import (
    ANALYTIC_W,
    PARAM_BOUNDS,
    PARAM_LOWER,
    PARAM_NAMES,
    PARAM_UPPER,
    np_degradation_integral,
)

# Exact same 4 deterministic initial guesses tried for every battery curve
ORACLE_INIT_POINTS: Tuple[Tuple[float, float, float, float, float], ...] = (
    (0.00030,  0.00050, 0.00100, 0.050,  400.0),
    (0.00010,  0.00200, 0.00200, 0.150,  200.0),
    (0.00020, -0.00050, 0.00300, 0.080,  900.0),
    (0.00005,  0.00000, 0.00050, 0.020, 2000.0),
)


def _life_bucket(eol_cn: int) -> str:
    if eol_cn < 300:
        return "life_<300"
    if eol_cn <= 1000:
        return "life_300_1000"
    return "life_>1000"


def _fit_single_cell_oracle(
    t: np.ndarray,
    y_future: np.ndarray,
    y_anchor: float,
) -> Dict[str, Any]:
    """Deterministic multi-start bounded FP64 least squares fit."""
    target_drop = y_anchor - y_future  # True cumulative degradation from anchor_cn

    def resid(theta: np.ndarray) -> np.ndarray:
        return np_degradation_integral(t, float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3]), float(theta[4]), w=ANALYTIC_W) - target_drop

    best_res = None
    best_cost = float("inf")
    n_finite_runs = 0
    for x0 in ORACLE_INIT_POINTS:
        x0_c = np.clip(np.asarray(x0, dtype=np.float64), PARAM_LOWER + 1e-12, PARAM_UPPER - 1e-12)
        res = least_squares(
            resid,
            x0_c,
            bounds=(PARAM_LOWER, PARAM_UPPER),
            method="trf",
            ftol=1e-8,
            xtol=1e-8,
            gtol=1e-8,
            max_nfev=2000,
        )
        if np.all(np.isfinite(res.x)) and np.all(np.isfinite(res.fun)):
            n_finite_runs += 1
            if res.cost < best_cost:
                best_cost = float(res.cost)
                best_res = res

    if best_res is None:
        return {"fit_failed": True, "finite": False}

    theta = best_res.x.astype(np.float64)
    d_hat = np_degradation_integral(t, float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3]), float(theta[4]), w=ANALYTIC_W)
    y_hat = y_anchor - d_hat
    err = y_hat - y_future
    mse = float(np.mean(err ** 2))
    rmse = float(math.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    ape_m = y_future > 0.01
    mape = float(np.mean(np.abs(err[ape_m]) / y_future[ape_m]) * 100.0) if np.any(ape_m) else float("nan")

    bound_tol = 1e-7
    bounds_hit = {}
    for i, pname in enumerate(PARAM_NAMES):
        lo, hi = PARAM_BOUNDS[pname]
        hit_lo = abs(theta[i] - lo) <= bound_tol * max(1.0, abs(hi - lo))
        hit_hi = abs(theta[i] - hi) <= bound_tol * max(1.0, abs(hi - lo))
        bounds_hit[f"{pname}_hit_lo"] = bool(hit_lo)
        bounds_hit[f"{pname}_hit_hi"] = bool(hit_hi)

    return {
        "fit_failed": bool(best_res.status <= 0 or not np.all(np.isfinite(err))),
        "finite": bool(np.all(np.isfinite(y_hat)) and np.isfinite(mse) and np.isfinite(mape)),
        "opt_status": int(best_res.status),
        "nfev": int(best_res.nfev),
        "theta": theta,
        "bounds_hit": bounds_hit,
        "err": err,
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "mape_pct": mape,
    }


def _eval_frozen_s1_fuse_fixed100(cache: Dict[str, Any], repo_root: Path) -> Dict[str, Any]:
    """Evaluate frozen Phase 1 S1-FUSE checkpoints (if present) on exact S=100 val m_dec."""
    ckpt_dir = repo_root / ".cache" / "phase1_ckpts"
    ckpts = [(seed, ckpt_dir / f"S1-FUSE_seed{seed}.pt") for seed in (42, 2024)]
    available = [(s, p) for s, p in ckpts if p.is_file()]
    if not available:
        return {"available": False, "per_seed": {}, "mean_change_mse_mdec": None, "mean_macro_mape_pct": None}

    val_data = cache["val"]
    scalers = cache["scalers"]
    n_val = len(val_data["file_name"])
    idx = torch.arange(n_val, dtype=torch.long)
    s_100 = torch.full((n_val,), PREFIX_LEN, dtype=torch.long)
    batch = slice_causal_prefix_batch(val_data, idx, s_100, scalers, include_b0=False)

    per_seed = {}
    for seed, cpath in available:
        model = build_phase1_arm("S1-FUSE", seed=seed)
        state = torch.load(cpath, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval()
        with torch.inference_mode():
            pred = model(batch)
        acc = Phase1MetricAccumulator()
        acc.update(
            pred,
            batch["soh_target"],
            batch["pred_mask"],
            (batch["anchor_cn"] - 1).clamp_min(0),
            batch["true_anchor_y"],
            batch["true_anchor_valid"],
            batch["dataset"],
        )
        summ = acc.summarize()
        per_seed[seed] = {
            "change_mse_mdec": float(summ["change_mse"]),
            "macro_mape_pct": float(summ["macro_mape_percent"]),
            "point_mape_pct": float(summ["official_mape_percent"]),
        }

    mean_chg = float(np.mean([v["change_mse_mdec"] for v in per_seed.values()]))
    mean_macro = float(np.mean([v["macro_mape_pct"] for v in per_seed.values()]))
    return {
        "available": True,
        "per_seed": per_seed,
        "mean_change_mse_mdec": mean_chg,
        "mean_macro_mape_pct": mean_macro,
    }


def _aggregate_group(rows: List[Dict[str, Any]], errs_list: List[np.ndarray]) -> Dict[str, Any]:
    n = len(rows)
    all_err = np.concatenate(errs_list) if errs_list else np.array([], dtype=np.float64)
    abs_err = np.abs(all_err)
    sq_sum = float(np.sum(all_err ** 2))
    n_pts = int(len(all_err))

    bh = {}
    for pname in PARAM_NAMES:
        bh[f"{pname}_bound_hit_pct"] = round(100.0 * np.mean([r[f"{pname}_hit_lo"] or r[f"{pname}_hit_hi"] for r in rows]), 2)

    rec: Dict[str, Any] = {
        "n_cells": n,
        "n_future_pts": n_pts,
        "macro_mape_pct": round(float(np.mean([r["mape_pct"] for r in rows])), 5),
        "macro_rmse": round(float(np.mean([r["rmse"] for r in rows])), 6),
        "point_change_mse": round(sq_sum / max(n_pts, 1), 8),
        "point_rmse": round(float(math.sqrt(sq_sum / max(n_pts, 1))), 6),
        "frac_rmse_le_001_pct": round(float(100.0 * np.mean([r["rmse"] <= 0.01 for r in rows])), 2),
        "fit_fail_pct": round(float(100.0 * np.mean([r["fit_failed"] for r in rows])), 2),
        "resid_p50": round(float(np.median(abs_err)), 6) if n_pts else 0.0,
        "resid_p95": round(float(np.quantile(abs_err, 0.95)), 6) if n_pts else 0.0,
        "resid_p99": round(float(np.quantile(abs_err, 0.99)), 6) if n_pts else 0.0,
    }
    rec.update(bh)
    return rec


def run_s3p0_oracle(cache: Dict[str, Any], repo_root: Path) -> Dict[str, Any]:
    """Run S3-P0 per-battery bounded FP64 oracle across all 578 train + 183 val cells."""
    cell_rows: List[Dict[str, Any]] = []
    group_rows: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    group_errs: Dict[Tuple[str, str, str], List[np.ndarray]] = defaultdict(list)
    val_all_errs: List[np.ndarray] = []
    val_rows_only: List[Dict[str, Any]] = []

    for split_name in ("train", "val"):
        sp = cache[split_name]
        n = len(sp["file_name"])
        idx = torch.arange(n, dtype=torch.long)
        s_100 = torch.full((n,), PREFIX_LEN, dtype=torch.long)
        b = slice_causal_prefix_batch(sp, idx, s_100, cache["scalers"], include_b0=False)

        for i in range(n):
            assert bool(b["true_anchor_valid"][i].item()), f"Expected valid oracle S=100 anchor on {split_name} idx={i}"
            anc_cn = int(b["anchor_cn"][i].item())
            y_anc = float(b["true_anchor_y"][i].item())
            eol_cn = int(b["eol_cycle_number"][i].item())
            right_censored = bool(b["right_censored"][i].item())
            pm = b["pred_mask"][i].numpy()
            valid_c = np.nonzero(pm)[0] + 1
            assert len(valid_c) > 0, f"No future valid cycles for {b['file_name'][i]}"
            t = (valid_c - anc_cn).astype(np.float64)
            y_fut = sp["soh_target"][i].numpy()[pm].astype(np.float64)

            res = _fit_single_cell_oracle(t, y_fut, y_anc)
            assert res["finite"], f"Non-finite oracle fit on {sp['file_name'][i]}"
            th = res["theta"]
            row = {
                "split": split_name,
                "dataset": sp["dataset"][i],
                "file_name": sp["file_name"][i],
                "eol_cycle_number": eol_cn,
                "life_bucket": _life_bucket(eol_cn),
                "right_censored": right_censored,
                "anchor_cn": anc_cn,
                "true_anchor_y": round(y_anc, 6),
                "n_future_pts": int(len(valid_c)),
                "r0": round(float(th[0]), 8),
                "re": round(float(th[1]), 8),
                "rk": round(float(th[2]), 8),
                "lam": round(float(th[3]), 6),
                "kappa": round(float(th[4]), 3),
                "fit_failed": res["fit_failed"],
                "opt_status": res["opt_status"],
                "nfev": res["nfev"],
                "mape_pct": round(res["mape_pct"], 5),
                "rmse": round(res["rmse"], 6),
                "mae": round(res["mae"], 6),
                "change_mse": round(res["mse"], 8),
                **res["bounds_hit"],
            }
            cell_rows.append(row)
            group_rows[(split_name, "overall", "ALL")].append(row)
            group_errs[(split_name, "overall", "ALL")].append(res["err"])
            group_rows[(split_name, "dataset", sp["dataset"][i])].append(row)
            group_errs[(split_name, "dataset", sp["dataset"][i])].append(res["err"])
            group_rows[(split_name, "life_bucket", _life_bucket(eol_cn))].append(row)
            group_errs[(split_name, "life_bucket", _life_bucket(eol_cn))].append(res["err"])

            if split_name == "val":
                val_rows_only.append(row)
                val_all_errs.append(res["err"])

    summary_rows: List[Dict[str, Any]] = []
    for (sp_name, grp_type, grp_name), rows in sorted(group_rows.items(), key=lambda kv: (0 if kv[0][0] == "val" else 1, kv[0][1], kv[0][2])):
        agg = _aggregate_group(rows, group_errs[(sp_name, grp_type, grp_name)])
        summary_rows.append({
            "split": sp_name,
            "group_type": grp_type,
            "group_name": grp_name,
            **agg,
        })

    # Frozen S1-FUSE comparison & S3-P0 gate check
    fuse_ref = _eval_frozen_s1_fuse_fixed100(cache, repo_root)
    val_overall = _aggregate_group(val_rows_only, val_all_errs)
    val_chg_mse = val_overall["point_change_mse"]
    val_rmse_ok_pct = val_overall["frac_rmse_le_001_pct"]
    val_fail_pct = val_overall["fit_fail_pct"]

    if fuse_ref["available"] and fuse_ref["mean_change_mse_mdec"] is not None:
        ratio_vs_fuse = float(val_chg_mse / fuse_ref["mean_change_mse_mdec"])
        gate_mse_vs_fuse = ratio_vs_fuse <= 0.50
    else:
        ratio_vs_fuse = None
        gate_mse_vs_fuse = None

    gate_rmse_90 = val_rmse_ok_pct >= 90.0
    gate_no_sys_fail = (val_fail_pct <= 2.0) and all(np.isfinite(r["change_mse"]) for r in cell_rows)
    s3p0_pass = bool(gate_rmse_90 and gate_no_sys_fail and (gate_mse_vs_fuse is True))

    return {
        "cell_rows": cell_rows,
        "summary_rows": summary_rows,
        "fuse_ref": fuse_ref,
        "val_overall": val_overall,
        "ratio_vs_fuse": ratio_vs_fuse,
        "gate_mse_vs_fuse": gate_mse_vs_fuse,
        "gate_rmse_90": gate_rmse_90,
        "gate_no_sys_fail": gate_no_sys_fail,
        "s3p0_pass": s3p0_pass,
    }

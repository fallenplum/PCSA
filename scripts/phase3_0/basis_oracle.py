"""Phase 3-0 CPU Fixed K=4 Monotone Basis NNLS Oracle & Stratified Conditioning Audit.

Patch 2 (Strictly locked pre-hoc without touching validation data):
    h_tilde = h / H_ref,  H_ref = 1000.0 (chosen from train horizon quantiles; no val tuning)
    1. Smooth sqrt:  sqrt(h_tilde + 1e-3) - sqrt(1e-3)
    2. Linear:       h_tilde
    3. Mid convex:   softplus((h_tilde - 0.3) / 0.15) - softplus(-0.3 / 0.15)
    4. Far convex:   softplus((h_tilde - 1.0) / 0.30) - softplus(-1.0 / 0.30)
All four satisfy phi_j(0) == 0 and phi_j'(h) > 0 for all h >= 0.

Patch 3: Reports global + stratified conditioning (<=300, 301-1000, >1000 cycles by observed
future length H_obs and by total EOL), plus direct comparison against Phase 2B A3's 64-knot
(~78.125 cycle spacing) residual grid inside [1, 100], [1, 300], [1, 500], [1, 1000], [1, 5000].
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import nnls

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN, PREFIX_LEN
from scripts.phaseband_mamba_phase2a.analytic import (
    ANALYTIC_W,
    _np_softplus_diff,
    np_degradation_integral,
)
from scripts.phaseband_mamba_phase2b.data_fast import slice_phase2b_prefix_batch
from scripts.phaseband_mamba_phase2b.models import Phase2BAnalyticResidualHead

BASIS_H_REF: float = 1000.0
BASIS_EPS: float = 1e-3
BASIS_NAMES: Tuple[str, ...] = ("sqrt", "linear", "convex_mid", "convex_far")
HORIZON_BUCKETS: Tuple[Tuple[str, int, int], ...] = (
    ("H1_short_[1,100]", 1, 100),
    ("H2_medium_[101,500]", 101, 500),
    ("H3_long_[501,1000]", 501, 1000),
    ("H4_ultralong_[1001,5000]", 1001, 5000),
    ("H34_long_all_[501,5000]", 501, 5000),
    ("ALL_[1,5000]", 1, 5000),
)
A3_RES_HORIZONS: Tuple[int, ...] = (100, 300, 500, 1000, 5000)


def eval_fixed_basis(
    h: np.ndarray,
    h_ref: float = BASIS_H_REF,
    eps: float = BASIS_EPS,
) -> np.ndarray:
    """Evaluate locked K=4 monotone basis matrix [N, 4] at elapsed cycles h >= 0."""
    h64 = np.asarray(h, dtype=np.float64)
    u = h64 / float(h_ref)
    b1 = np.sqrt(np.maximum(u + float(eps), 0.0)) - math.sqrt(float(eps))
    b2 = u
    b3 = _np_softplus_diff((u - 0.3) / 0.15, -0.3 / 0.15)
    b4 = _np_softplus_diff((u - 1.0) / 0.30, -1.0 / 0.30)
    Phi = np.stack([b1, b2, b3, b4], axis=-1)
    return np.where(h64[..., None] == 0.0, 0.0, Phi)


def analyze_design_matrix(Phi: np.ndarray) -> Dict[str, Any]:
    """Compute normalized/raw condition number, Shannon/PR effective rank, and correlations."""
    X = np.asarray(Phi, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1:
        raise ValueError(f"Expected 2D design matrix with >=2 rows, got shape {X.shape}")
    k = X.shape[1]

    norms = np.linalg.norm(X, axis=0)
    X_n = X / np.maximum(norms, 1e-15)[None, :]

    s_raw = np.linalg.svd(X, compute_uv=False)
    s_norm = np.linalg.svd(X_n, compute_uv=False)

    cond_raw = float(s_raw[0] / max(s_raw[-1], 1e-15)) if k >= 2 else 1.0
    cond_norm = float(s_norm[0] / max(s_norm[-1], 1e-15)) if k >= 2 else 1.0

    pos = s_norm > 1e-15
    if np.any(pos):
        p = s_norm[pos] / np.sum(s_norm[pos])
        eff_shannon = float(math.exp(-float(np.sum(p * np.log(np.maximum(p, 1e-30))))))
        eff_pr = float((np.sum(s_norm[pos]) ** 2) / np.sum(s_norm[pos] ** 2))
    else:
        eff_shannon = 0.0
        eff_pr = 0.0

    # Pairwise Pearson correlation and cosine similarity (handles constant/short edge gracefully)
    centered = X - X.mean(axis=0, keepdims=True)
    c_norms = np.linalg.norm(centered, axis=0)
    corr_mat = np.eye(k, dtype=np.float64)
    cos_mat = X_n.T @ X_n
    for i in range(k):
        for j in range(i + 1, k):
            denom = c_norms[i] * c_norms[j]
            val = float(np.dot(centered[:, i], centered[:, j]) / denom) if denom > 1e-15 else 0.0
            corr_mat[i, j] = corr_mat[j, i] = val

    off_idx = np.triu_indices(k, k=1)
    max_abs_corr = float(np.max(np.abs(corr_mat[off_idx]))) if len(off_idx[0]) > 0 else 0.0
    max_cos = float(np.max(np.abs(cos_mat[off_idx]))) if len(off_idx[0]) > 0 else 0.0

    out: Dict[str, Any] = {
        "n_rows": int(X.shape[0]),
        "n_cols": int(k),
        "matrix_rank": int(np.linalg.matrix_rank(X)),
        "cond_norm": cond_norm,
        "cond_raw": cond_raw,
        "sigma_max_norm": float(s_norm[0]),
        "sigma_min_norm": float(s_norm[-1]),
        "eff_rank_shannon": eff_shannon,
        "eff_rank_pr": eff_pr,
        "max_abs_corr": max_abs_corr,
        "max_cosine": max_cos,
    }
    if k == 4:
        out.update({
            "corr_12": float(corr_mat[0, 1]),
            "corr_13": float(corr_mat[0, 2]),
            "corr_14": float(corr_mat[0, 3]),
            "corr_23": float(corr_mat[1, 2]),
            "corr_24": float(corr_mat[1, 3]),
            "corr_34": float(corr_mat[2, 3]),
        })
    return out


def _length_stratum(val: int, prefix: str) -> str:
    if val <= 300:
        return f"{prefix}_<=300"
    if val <= 1000:
        return f"{prefix}_301_1000"
    return f"{prefix}_>1000"


def _empty_fit_acc() -> Dict[str, Any]:
    return {"n_m": 0, "sq": 0.0, "abs": 0.0, "ape": 0.0, "ape_pts": 0, "cell_mapes": [], "cell_mses": []}


def _summarize_fit_acc(st: Dict[str, Any]) -> Dict[str, float]:
    nm = max(st["n_m"], 1)
    return {
        "n_pts": int(st["n_m"]),
        "point_mape_pct": float(100.0 * st["ape"] / max(st["ape_pts"], 1)),
        "macro_mape_pct": float(np.mean(st["cell_mapes"])) if st["cell_mapes"] else float("nan"),
        "rmse": float(math.sqrt(st["sq"] / nm)),
        "mae": float(st["abs"] / nm),
        "change_mse": float(st["sq"] / nm),
        "cell_change_mse": float(np.mean(st["cell_mses"])) if st["cell_mses"] else float("nan"),
    }


def _read_s3p0_oracle_csv(path: Path) -> Dict[Tuple[str, str], Dict[str, str]]:
    import csv
    with path.open("r", newline="", encoding="utf-8") as f:
        return {(r["split"], r["file_name"]): r for r in csv.DictReader(f)}


def run_basis_feasibility_and_conditioning(
    p2b_cpu: Dict[str, Any],
    oracle_csv_path: Path,
) -> Dict[str, Any]:
    """Run NNLS K=4 basis oracle & stratified conditioning audit on V10 train (578) + val (183)."""
    s3p0_by_sf = _read_s3p0_oracle_csv(oracle_csv_path)
    k4_oracle_rows: List[Dict[str, Any]] = []
    cond_rows: List[Dict[str, Any]] = []

    # 1. Canonical fixed-grid conditioning for K=4 locked basis
    for H in (100, 300, 500, 1000, 2000, 5000):
        Phi_g = eval_fixed_basis(np.arange(1, H + 1, dtype=np.float64))
        dm = analyze_design_matrix(Phi_g)
        cond_rows.append({
            "section": "canonical_grid_k4",
            "split": "canonical",
            "group": f"grid_1..{H}",
            "n_cells": 1,
            "n_rows_or_pts": dm["n_rows"],
            "n_cols_or_active_bases": dm["n_cols"],
            "knots_in_range": "",
            "matrix_rank": dm["matrix_rank"],
            "cond_norm_p50": round(dm["cond_norm"], 3),
            "cond_norm_p90": round(dm["cond_norm"], 3),
            "cond_norm_max": round(dm["cond_norm"], 3),
            "pooled_cond_norm": round(dm["cond_norm"], 3),
            "pooled_cond_raw": round(dm["cond_raw"], 3),
            "eff_rank_shannon_p10": round(dm["eff_rank_shannon"], 4),
            "eff_rank_shannon_p50": round(dm["eff_rank_shannon"], 4),
            "pooled_eff_rank_shannon": round(dm["eff_rank_shannon"], 4),
            "pooled_eff_rank_pr": round(dm["eff_rank_pr"], 4),
            "max_abs_corr_mean": round(dm["max_abs_corr"], 5),
            "pooled_max_abs_corr": round(dm["max_abs_corr"], 5),
            "pooled_max_cosine": round(dm["max_cosine"], 5),
            "corr_12": round(dm["corr_12"], 4),
            "corr_13": round(dm["corr_13"], 4),
            "corr_14": round(dm["corr_14"], 4),
            "corr_23": round(dm["corr_23"], 4),
            "corr_24": round(dm["corr_24"], 4),
            "corr_34": round(dm["corr_34"], 4),
            "note": f"H_ref={BASIS_H_REF}, eps={BASIS_EPS}",
        })

    # 2. A3 64-knot linear interpolation residual grid density audit (Patch 3)
    a3_head = Phase2BAnalyticResidualHead()
    M_a3 = a3_head.interp_mat.detach().cpu().numpy().astype(np.float64)  # [64, 5000]
    step = float(MAX_TARGET_LEN) / float(a3_head.NUM_KNOTS)  # 78.125 cycles
    knot_locs = [(j + 1) * step for j in range(a3_head.NUM_KNOTS)]
    for H in A3_RES_HORIZONS:
        sub_T = M_a3[:, :H].T  # [H, 64]
        active_cols = np.sum(np.abs(sub_T), axis=0) > 1e-12
        sub_active = sub_T[:, active_cols]
        dm_a3 = analyze_design_matrix(sub_active)
        n_inside = int(sum(1 for x in knot_locs if x <= float(H)))
        cond_rows.append({
            "section": "a3_64knot_comparison",
            "split": "canonical",
            "group": f"a3_knots_1..{H}",
            "n_cells": 1,
            "n_rows_or_pts": H,
            "n_cols_or_active_bases": int(np.sum(active_cols)),
            "knots_in_range": n_inside,
            "matrix_rank": dm_a3["matrix_rank"],
            "cond_norm_p50": round(dm_a3["cond_norm"], 3),
            "cond_norm_p90": round(dm_a3["cond_norm"], 3),
            "cond_norm_max": round(dm_a3["cond_norm"], 3),
            "pooled_cond_norm": round(dm_a3["cond_norm"], 3),
            "pooled_cond_raw": round(dm_a3["cond_raw"], 3),
            "eff_rank_shannon_p10": round(dm_a3["eff_rank_shannon"], 4),
            "eff_rank_shannon_p50": round(dm_a3["eff_rank_shannon"], 4),
            "pooled_eff_rank_shannon": round(dm_a3["eff_rank_shannon"], 4),
            "pooled_eff_rank_pr": round(dm_a3["eff_rank_pr"], 4),
            "max_abs_corr_mean": round(dm_a3["max_abs_corr"], 5),
            "pooled_max_abs_corr": round(dm_a3["max_abs_corr"], 5),
            "pooled_max_cosine": round(dm_a3["max_cosine"], 5),
            "corr_12": "", "corr_13": "", "corr_14": "", "corr_23": "", "corr_24": "", "corr_34": "",
            "note": f"step={step:.3f} cycles; first_knot={knot_locs[0]:.3f}; only {n_inside} knot(s) inside [1,{H}] -> {int(np.sum(active_cols))} active cols",
        })

    # 3. Fit K=4 NNLS & reconstruct S3-P0 5-param Oracle on exact S=100 train (578) + val (183)
    fit_acc: Dict[Tuple[str, str, str, str], Dict[str, Any]] = defaultdict(_empty_fit_acc)
    cell_coeffs: Dict[Tuple[str, str], List[np.ndarray]] = defaultdict(list)
    cell_rebounds: Dict[Tuple[str, str], List[bool]] = defaultdict(list)
    cell_cond_records: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    pooled_phis: Dict[Tuple[str, str], List[np.ndarray]] = defaultdict(list)

    for split_name in ("train", "val"):
        sp = p2b_cpu[split_name]
        n = len(sp["file_name"])
        idx = torch.arange(n, dtype=torch.long)
        s_100 = torch.full((n,), PREFIX_LEN, dtype=torch.long)
        batch = slice_phase2b_prefix_batch(sp, idx, s_100, p2b_cpu["scalers"], include_b0=False)

        for i in range(n):
            fname = sp["file_name"][i]
            ds = sp["dataset"][i]
            assert bool(sp["soh_label_valid"][i, PREFIX_LEN - 1].item()), f"Missing true y(100) on {split_name} {fname}"
            y_anc = float(sp["soh_target"][i, PREFIX_LEN - 1].item())
            eol_cn = int(sp["eol_cycle_number"][i].item())
            pm = batch["pred_mask"][i].numpy()
            valid_c = np.nonzero(pm)[0] + 1
            h = (valid_c - PREFIX_LEN).astype(np.float64)
            h_obs_len = int(eol_cn - PREFIX_LEN)
            obs_stratum = _length_stratum(h_obs_len, "obs")
            eol_stratum = _length_stratum(eol_cn, "eol")

            y_fut = sp["soh_target"][i].numpy()[pm].astype(np.float64)
            target_drop = y_anc - y_fut

            # Design matrix & NNLS
            Phi = eval_fixed_basis(h)
            dm_cell = analyze_design_matrix(Phi)
            w_hat, _ = nnls(Phi, target_drop)
            y_hat_k4 = y_anc - (Phi @ w_hat)
            err_k4 = y_hat_k4 - y_fut

            # Reconstruct exact S3-P0 5-param Oracle
            or_row = s3p0_by_sf[(split_name, fname)]
            assert int(or_row["anchor_cn"]) == PREFIX_LEN and abs(float(or_row["true_anchor_y"]) - y_anc) < 1e-4
            t_s3 = (valid_c - int(or_row["anchor_cn"])).astype(np.float64)
            y_hat_s3 = float(or_row["true_anchor_y"]) - np_degradation_integral(
                t_s3,
                float(or_row["r0"]),
                float(or_row["re"]),
                float(or_row["rk"]),
                float(or_row["lam"]),
                float(or_row["kappa"]),
                w=ANALYTIC_W,
            )
            err_s3 = y_hat_s3 - y_fut

            # Collect conditioning per stratum + overall
            for st_key in (obs_stratum, "obs_ALL", eol_stratum):
                cell_cond_records[(split_name, st_key)].append(dm_cell)
                pooled_phis[(split_name, st_key)].append(Phi)

            # Collect NNLS coeff stats
            has_rebound = bool(np.min(target_drop) < -1e-6)
            for st_key in ("ALL", obs_stratum):
                cell_coeffs[(split_name, st_key)].append(w_hat)
                cell_rebounds[(split_name, st_key)].append(has_rebound)

            # Accumulate fit stats across horizon buckets, strata, and datasets
            for oracle_name, err in (("K4_NNLS_Oracle", err_k4), ("S3P0_5Param_Oracle", err_s3)):
                ape_all = y_fut > 0.01
                cell_mape = float(100.0 * np.mean(np.abs(err[ape_all]) / y_fut[ape_all])) if np.any(ape_all) else float("nan")
                cell_mse = float(np.mean(err ** 2))

                for gtype, gname in (("obs_stratum", obs_stratum), ("eol_stratum", eol_stratum), ("dataset", ds)):
                    st = fit_acc[(split_name, oracle_name, gtype, gname)]
                    st["n_m"] += int(len(err))
                    st["sq"] += float(np.sum(err ** 2))
                    st["abs"] += float(np.sum(np.abs(err)))
                    if np.any(ape_all):
                        st["ape"] += float(np.sum(np.abs(err[ape_all]) / y_fut[ape_all]))
                        st["ape_pts"] += int(np.sum(ape_all))
                    st["cell_mapes"].append(cell_mape)
                    st["cell_mses"].append(cell_mse)

                for hname, lo_h, hi_h in HORIZON_BUCKETS:
                    hsel = (h >= lo_h) & (h <= hi_h)
                    if not np.any(hsel):
                        continue
                    eh = err[hsel]
                    yh = y_fut[hsel]
                    apeh = yh > 0.01
                    st = fit_acc[(split_name, oracle_name, "horizon", hname)]
                    st["n_m"] += int(len(eh))
                    st["sq"] += float(np.sum(eh ** 2))
                    st["abs"] += float(np.sum(np.abs(eh)))
                    if np.any(apeh):
                        st["ape"] += float(np.sum(np.abs(eh[apeh]) / yh[apeh]))
                        st["ape_pts"] += int(np.sum(apeh))
                        st["cell_mapes"].append(float(100.0 * np.mean(np.abs(eh[apeh]) / yh[apeh])))
                    st["cell_mses"].append(float(np.mean(eh ** 2)))

    # Assemble stratified conditioning rows
    for split_name in ("train", "val"):
        for st_key in ("obs_<=300", "obs_301_1000", "obs_>1000", "obs_ALL", "eol_<=300", "eol_301_1000", "eol_>1000"):
            recs = cell_cond_records[(split_name, st_key)]
            if not recs:
                continue
            Phi_pool = np.concatenate(pooled_phis[(split_name, st_key)], axis=0)
            dm_pool = analyze_design_matrix(Phi_pool)
            c_norms = np.array([r["cond_norm"] for r in recs], dtype=np.float64)
            er_s = np.array([r["eff_rank_shannon"] for r in recs], dtype=np.float64)
            er_p = np.array([r["eff_rank_pr"] for r in recs], dtype=np.float64)
            macs = np.array([r["max_abs_corr"] for r in recs], dtype=np.float64)
            cond_rows.append({
                "section": "real_traj_stratum",
                "split": split_name,
                "group": st_key,
                "n_cells": len(recs),
                "n_rows_or_pts": dm_pool["n_rows"],
                "n_cols_or_active_bases": 4,
                "knots_in_range": "",
                "matrix_rank": dm_pool["matrix_rank"],
                "cond_norm_p50": round(float(np.median(c_norms)), 3),
                "cond_norm_p90": round(float(np.quantile(c_norms, 0.90)), 3),
                "cond_norm_max": round(float(np.max(c_norms)), 3),
                "pooled_cond_norm": round(dm_pool["cond_norm"], 3),
                "pooled_cond_raw": round(dm_pool["cond_raw"], 3),
                "eff_rank_shannon_p10": round(float(np.quantile(er_s, 0.10)), 4),
                "eff_rank_shannon_p50": round(float(np.median(er_s)), 4),
                "pooled_eff_rank_shannon": round(dm_pool["eff_rank_shannon"], 4),
                "pooled_eff_rank_pr": round(dm_pool["eff_rank_pr"], 4),
                "max_abs_corr_mean": round(float(np.mean(macs)), 5),
                "pooled_max_abs_corr": round(dm_pool["max_abs_corr"], 5),
                "pooled_max_cosine": round(dm_pool["max_cosine"], 5),
                "corr_12": round(dm_pool["corr_12"], 4),
                "corr_13": round(dm_pool["corr_13"], 4),
                "corr_14": round(dm_pool["corr_14"], 4),
                "corr_23": round(dm_pool["corr_23"], 4),
                "corr_24": round(dm_pool["corr_24"], 4),
                "corr_34": round(dm_pool["corr_34"], 4),
                "note": f"per-cell eff_rank_pr_p50={float(np.median(er_p)):.4f}",
            })

    # Assemble basis_oracle_summary.csv (both fit comparison & coeff stats in one clean table)
    order_groups = (
        [("horizon", hn) for hn, _, _ in HORIZON_BUCKETS]
        + [("obs_stratum", s) for s in ("obs_<=300", "obs_301_1000", "obs_>1000")]
        + [("eol_stratum", s) for s in ("eol_<=300", "eol_301_1000", "eol_>1000")]
        + [("dataset", ds) for ds in sorted(set(p2b_cpu["val"]["dataset"]))]
    )
    for split_name in ("train", "val"):
        for gtype, gname in order_groups:
            if (split_name, "K4_NNLS_Oracle", gtype, gname) not in fit_acc:
                continue
            k4_s = _summarize_fit_acc(fit_acc[(split_name, "K4_NNLS_Oracle", gtype, gname)])
            s3_s = _summarize_fit_acc(fit_acc[(split_name, "S3P0_5Param_Oracle", gtype, gname)])
            n_cells_grp = len(fit_acc[(split_name, "K4_NNLS_Oracle", gtype, gname)]["cell_mses"])
            k4_oracle_rows.append({
                "section": "oracle_fit",
                "split": split_name,
                "group_type": gtype,
                "group": gname,
                "n_cells": n_cells_grp,
                "n_pts": k4_s["n_pts"],
                "k4_point_mape_pct": round(k4_s["point_mape_pct"], 5),
                "k4_macro_mape_pct": round(k4_s["macro_mape_pct"], 5),
                "k4_change_mse": round(k4_s["change_mse"], 8),
                "k4_cell_change_mse": round(k4_s["cell_change_mse"], 8),
                "k4_rmse": round(k4_s["rmse"], 6),
                "s3p0_point_mape_pct": round(s3_s["point_mape_pct"], 5),
                "s3p0_macro_mape_pct": round(s3_s["macro_mape_pct"], 5),
                "s3p0_change_mse": round(s3_s["change_mse"], 8),
                "s3p0_cell_change_mse": round(s3_s["cell_change_mse"], 8),
                "s3p0_rmse": round(s3_s["rmse"], 6),
                "k4_over_s3p0_cmse_ratio": round(k4_s["change_mse"] / max(s3_s["change_mse"], 1e-12), 3),
                "k4_minus_s3p0_mape_pp": round(k4_s["point_mape_pct"] - s3_s["point_mape_pct"], 5),
                "basis_name": "",
                "coeff_mean": "", "coeff_std": "", "coeff_p10": "", "coeff_p50": "",
                "coeff_p90": "", "coeff_max": "", "zero_hit_pct": "",
                "mean_active_bases": "", "early_rebound_pct": "",
            })

    # NNLS coefficient stats & boundary zero-hit rates
    for split_name in ("train", "val"):
        for st_key in ("ALL", "obs_<=300", "obs_301_1000", "obs_>1000"):
            ws = np.stack(cell_coeffs[(split_name, st_key)], axis=0)  # [N, 4]
            rebs = np.asarray(cell_rebounds[(split_name, st_key)], dtype=np.float64)
            mean_act = float(np.mean(np.sum(ws > 1e-12, axis=1)))
            reb_pct = float(100.0 * np.mean(rebs))
            for j, bname in enumerate(BASIS_NAMES):
                wj = ws[:, j]
                q10, q50, q90 = np.quantile(wj, [0.10, 0.50, 0.90]).tolist()
                k4_oracle_rows.append({
                    "section": "nnls_coeff",
                    "split": split_name,
                    "group_type": "coeff_stat",
                    "group": st_key,
                    "n_cells": int(len(wj)),
                    "n_pts": "",
                    "k4_point_mape_pct": "", "k4_macro_mape_pct": "", "k4_change_mse": "",
                    "k4_cell_change_mse": "", "k4_rmse": "",
                    "s3p0_point_mape_pct": "", "s3p0_macro_mape_pct": "", "s3p0_change_mse": "",
                    "s3p0_cell_change_mse": "", "s3p0_rmse": "",
                    "k4_over_s3p0_cmse_ratio": "", "k4_minus_s3p0_mape_pp": "",
                    "basis_name": bname,
                    "coeff_mean": round(float(np.mean(wj)), 6),
                    "coeff_std": round(float(np.std(wj)), 6),
                    "coeff_p10": round(float(q10), 6),
                    "coeff_p50": round(float(q50), 6),
                    "coeff_p90": round(float(q90), 6),
                    "coeff_max": round(float(np.max(wj)), 6),
                    "zero_hit_pct": round(float(100.0 * np.mean(wj <= 1e-12)), 2),
                    "mean_active_bases": round(mean_act, 3),
                    "early_rebound_pct": round(reb_pct, 2),
                })

    return {"oracle_rows": k4_oracle_rows, "cond_rows": cond_rows}

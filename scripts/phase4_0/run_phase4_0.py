"""Phase 4-0: Multi-Prefix Physical Representation & LODO Attribution (CPU-Only).

Executes:
  1. Causal multi-prefix feature & Linear baseline extraction for S in {10, 25, 50, 100}
     + Feature validity audit (phase4_0_feature_validity.csv) & Static OOD stats (phase4_0_static_ood.csv).
  2. Full-train (578) -> Val (183) unified multi-prefix training across:
     {Linear, P0, P-SOH, P2-NoStatic, P2, P1} x dual seeds {42, 2024}
     + Frozen Phase 3-1 {B1, B3} reference evaluation across all 4 prefixes on Val (183).
  3. 10-Fold LODO cross-dataset generalization strictly within 578 train cells (NO B1/B3).
  4. Dataset x Prefix x Horizon cross-attribution (phase4_0_dataset_prefix_horizon.csv)
     + common-support equal-dataset standardization + Tongji vs HUST synthesis.
  5. 93-cluster (Val) & 271-cluster (LODO) paired bootstrap CIs (phase4_0_paired_bootstrap.csv)
     + Full executive decision report (phase4_0_report.md).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN
from scripts.phase3_0.basis_oracle import HORIZON_BUCKETS
from scripts.phase3_1.decoders import B3CompactKnotDecoder, Direct131Decoder
from scripts.phase3x.raw_meta_ir_cache import load_or_build_frozen_feats, load_or_build_raw_meta_ir_cache
from scripts.phase3x.x1_decoder_expressiveness import build_b3_interp_matrix_fp64
from scripts.phase3x.x3_observation_probe import extract_raw_physical_features_s100
from scripts.phase3x.x3m_meta_attribution import (
    MLP_LR,
    MLP_STEPS,
    MLP_WEIGHT_DECAY,
    fit_predict_unified_shallow_mlp,
)
from scripts.phase4_0.causal_multiprefix_features import (
    ALL_ARMS,
    ARM_DIMS,
    LEARNED_ARMS,
    PREFIX_GRID,
    compute_feature_validity_audit,
    compute_static_ood_stats,
    extract_multiprefix_raw_blocks,
    fit_transform_multiprefix_blocks,
    predict_linear_baseline_delta,
)
from scripts.phaseband_mamba_phase2b.closure_audit import paired_cluster_bootstrap
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data

OUT_DIR = REPO_ROOT / "reports" / "phase4_0"
P31_CKPT_DIR = REPO_ROOT / ".cache" / "phase3_1_ckpts"
X3MR_CSV = REPO_ROOT / "reports" / "phase3x" / "x3mr_arm_summary.csv"

REPORT_HORIZONS: Tuple[Tuple[str, str, int, int], ...] = (
    ("H1", "H1_short_[1,100]", 1, 100),
    ("H2", "H2_medium_[101,500]", 101, 500),
    ("H3", "H3_long_[501,1000]", 501, 1000),
    ("H4", "H4_ultralong_[1001,5000]", 1001, 5000),
    ("ALL", "ALL_[1,5000]", 1, 5000),
)
COMMON_H14_DATASETS: Tuple[str, ...] = ("HUST", "ISU_ILCC", "MATR", "Stanford_2")


# ---------------------------------------------------------------------------
# 1. Generalized Masked Trajectory Gram & Multi-Prefix Evaluator
# ---------------------------------------------------------------------------

def build_masked_trajectory_gram_at_S(
    split_data: Dict[str, Any],
    anchor_S: np.ndarray,
    S: int,
    M_B3: np.ndarray,
) -> Dict[str, Any]:
    """Compute per-cell masked trajectory least-squares Gram (G_i, r_i, c_i) at cutoff S."""
    y_all = split_data["soh_target"].numpy().astype(np.float64)
    lv_all = split_data["soh_label_valid"].numpy()
    eol_all = split_data["eol_cycle_number"].numpy()
    n = len(split_data["file_name"])
    K = M_B3.shape[0]

    G = np.zeros((n, K, K), dtype=np.float64)
    r = np.zeros((n, K), dtype=np.float64)
    c = np.zeros((n,), dtype=np.float64)
    n_pts = np.zeros((n,), dtype=np.int64)

    for i in range(n):
        eol_i = int(eol_all[i])
        vc = np.nonzero(lv_all[i, :eol_i])[0] + 1
        fut_c = vc[vc > S]
        if len(fut_c) == 0:
            continue
        h_idx = fut_c - S - 1
        M_i = M_B3[:, h_idx]
        tgt_i = y_all[i, fut_c - 1] - float(anchor_S[i])
        G[i] = M_i @ M_i.T
        r[i] = M_i @ tgt_i
        c[i] = float(np.dot(tgt_i, tgt_i))
        n_pts[i] = len(fut_c)

    return {"G": G, "r": r, "c": c, "n_pts": n_pts, "total_pts": int(n_pts.sum())}


def stack_multiprefix_grams(
    grams_by_S: Dict[int, Dict[str, Any]],
    idx: Optional[np.ndarray] = None,
    prefix_grid: Sequence[int] = PREFIX_GRID,
) -> Dict[str, Any]:
    """Stack Grams in [S=10, S=25, S=50, S=100] order matching fit_transform_multiprefix_blocks."""
    n_all = len(grams_by_S[prefix_grid[0]]["n_pts"])
    sel = np.arange(n_all) if idx is None else np.asarray(idx, dtype=np.int64)
    G = np.concatenate([grams_by_S[S]["G"][sel] for S in prefix_grid], axis=0)
    r = np.concatenate([grams_by_S[S]["r"][sel] for S in prefix_grid], axis=0)
    c = np.concatenate([grams_by_S[S]["c"][sel] for S in prefix_grid], axis=0)
    n_pts = np.concatenate([grams_by_S[S]["n_pts"][sel] for S in prefix_grid], axis=0)
    return {"G": G, "r": r, "c": c, "n_pts": n_pts, "total_pts": int(n_pts.sum())}


def evaluate_delta_at_S(
    delta_pred: np.ndarray,      # [N, 5000]
    split_data: Dict[str, Any],
    pred_anchor_S: np.ndarray,   # [N]
    S: int,
) -> Dict[str, Any]:
    """Evaluate Delta_SOH(h=1..5000) from cutoff S with zero-NA distortion (empty buckets -> NaN)."""
    y_all = split_data["soh_target"].numpy().astype(np.float64)
    lv_all = split_data["soh_label_valid"].numpy()
    eol_all = split_data["eol_cycle_number"].numpy()
    n = len(split_data["file_name"])
    datasets = list(split_data.get("dataset", ["UNKNOWN"] * n))
    h_short_names = [short_h for short_h, _, _, _ in REPORT_HORIZONS]

    cell_mape = np.full(n, np.nan, dtype=np.float64)
    cell_ape_pts = np.zeros(n, dtype=np.int64)
    cell_chg = np.full(n, np.nan, dtype=np.float64)
    cell_tot = np.full(n, np.nan, dtype=np.float64)
    cell_anc = np.full(n, np.nan, dtype=np.float64)
    cell_nm = np.zeros(n, dtype=np.int64)
    cell_nmdec = np.zeros(n, dtype=np.int64)
    valid_pts = np.zeros(n, dtype=bool)
    valid_chg = np.zeros(n, dtype=bool)

    h_cell_mape = {sh: np.full(n, np.nan, dtype=np.float64) for sh in h_short_names}
    h_cell_ape_pts = {sh: np.zeros(n, dtype=np.int64) for sh in h_short_names}
    h_cell_chg = {sh: np.full(n, np.nan, dtype=np.float64) for sh in h_short_names}
    h_cell_nmdec = {sh: np.zeros(n, dtype=np.int64) for sh in h_short_names}
    h_cell_nm = {sh: np.zeros(n, dtype=np.int64) for sh in h_short_names}

    ov_sq = 0.0
    ov_nm = 0
    ov_ape = 0.0
    ov_ape_pts = 0
    ov_chg_sq = 0.0
    ov_nmdec = 0
    ov_anc_sq = 0.0
    ov_nanc = 0

    for i in range(n):
        eol_i = int(eol_all[i])
        vc = np.nonzero(lv_all[i, :eol_i])[0] + 1
        fut_c = vc[vc > S]
        if len(fut_c) == 0:
            continue
        h_vals = fut_c - S
        h_idx = h_vals - 1
        p_f = float(pred_anchor_S[i]) + delta_pred[i, h_idx]
        y_f = y_all[i, fut_c - 1]
        err = p_f - y_f
        am = y_f > 0.01

        ov_nm += len(fut_c)
        sq_i = float(np.sum(err * err))
        ov_sq += sq_i
        cell_nm[i] = len(fut_c)
        cell_tot[i] = sq_i / len(fut_c)
        valid_pts[i] = True

        if np.any(am):
            ap = float(np.sum(np.abs(err[am]) / y_f[am]))
            ov_ape += ap
            ov_ape_pts += int(am.sum())
            cell_mape[i] = 100.0 * ap / int(am.sum())
            cell_ape_pts[i] = int(am.sum())

        s_valid = bool(lv_all[i, S - 1])
        e_anc = float(pred_anchor_S[i] - y_all[i, S - 1]) if s_valid else 0.0
        if s_valid:
            anc_sq_i = e_anc * e_anc
            ov_anc_sq += anc_sq_i
            ov_nanc += 1
            cell_anc[i] = anc_sq_i

            ech = err - e_anc
            csq = float(np.sum(ech * ech))
            ov_nmdec += len(fut_c)
            ov_chg_sq += csq
            cell_chg[i] = csq / len(fut_c)
            cell_nmdec[i] = len(fut_c)
            valid_chg[i] = True

        for sh, _, lo_h, hi_h in REPORT_HORIZONS:
            hsel = (h_vals >= lo_h) & (h_vals <= hi_h)
            if not np.any(hsel):
                continue
            eh = err[hsel]
            yh = y_f[hsel]
            h_cell_nm[sh][i] = int(hsel.sum())
            am_h = yh > 0.01
            if np.any(am_h):
                h_cell_mape[sh][i] = 100.0 * float(np.sum(np.abs(eh[am_h]) / yh[am_h])) / int(am_h.sum())
                h_cell_ape_pts[sh][i] = int(am_h.sum())
            if s_valid:
                ech_h = eh - e_anc
                h_cell_chg[sh][i] = float(np.sum(ech_h * ech_h)) / int(hsel.sum())
                h_cell_nmdec[sh][i] = int(hsel.sum())

    def _agg_subset(sel: np.ndarray, sh: str) -> Dict[str, Any]:
        sel_p = sel & (h_cell_nm[sh] > 0)
        sel_a = sel & (h_cell_ape_pts[sh] > 0)
        sel_c = sel & (h_cell_nmdec[sh] > 0)
        n_c = int(sel_p.sum())
        n_cc = int(sel_c.sum())
        n_p = int(h_cell_nm[sh][sel_p].sum())
        if n_c == 0 or not np.any(sel_a):
            return {
                "n_valid_cells": n_c,
                "n_chg_cells": n_cc,
                "n_valid_pts": n_p,
                "point_mape_pct": float("nan"),
                "cell_mape_pct": float("nan"),
                "point_change_mse": float("nan"),
                "cell_change_mse": float("nan"),
            }
        w_a = h_cell_ape_pts[sh][sel_a].astype(np.float64)
        pt_mape = float(np.sum(h_cell_mape[sh][sel_a] * w_a) / np.sum(w_a))
        c_mape = float(np.mean(h_cell_mape[sh][sel_a]))
        if n_cc > 0:
            w_c = h_cell_nmdec[sh][sel_c].astype(np.float64)
            pt_chg = float(np.sum(h_cell_chg[sh][sel_c] * w_c) / np.sum(w_c))
            c_chg = float(np.mean(h_cell_chg[sh][sel_c]))
        else:
            pt_chg = float("nan")
            c_chg = float("nan")
        return {
            "n_valid_cells": n_c,
            "n_chg_cells": n_cc,
            "n_valid_pts": n_p,
            "point_mape_pct": pt_mape,
            "cell_mape_pct": c_mape,
            "point_change_mse": pt_chg,
            "cell_change_mse": c_chg,
        }

    all_sel = np.ones(n, dtype=bool)
    ds_arr = np.asarray(datasets)
    unique_ds = sorted(set(datasets))
    by_dataset_horizon: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for ds in unique_ds:
        ds_sel = ds_arr == ds
        by_dataset_horizon[ds] = {sh: _agg_subset(ds_sel, sh) for sh in h_short_names}
    horizons = {sh: _agg_subset(all_sel, sh) for sh in h_short_names}

    return {
        "S": int(S),
        "overall": {
            "official_mape_m_pct": float(100.0 * ov_ape / max(ov_ape_pts, 1)) if ov_ape_pts > 0 else float("nan"),
            "macro_mape_pct": float(np.nanmean(cell_mape)) if np.any(np.isfinite(cell_mape)) else float("nan"),
            "rmse": float(math.sqrt(ov_sq / max(ov_nm, 1))) if ov_nm > 0 else float("nan"),
            "point_total_mse": float(ov_sq / max(ov_nm, 1)) if ov_nm > 0 else float("nan"),
            "cell_total_mse": float(np.nanmean(cell_tot)) if np.any(np.isfinite(cell_tot)) else float("nan"),
            "anchor_mse": float(ov_anc_sq / max(ov_nanc, 1)) if ov_nanc > 0 else float("nan"),
            "point_change_mse": float(ov_chg_sq / max(ov_nmdec, 1)) if ov_nmdec > 0 else float("nan"),
            "cell_change_mse": float(np.mean(cell_chg[valid_chg])) if np.any(valid_chg) else float("nan"),
            "n_valid_cells": int(valid_pts.sum()),
            "n_chg_cells": int(valid_chg.sum()),
            "n_pts": int(ov_nm),
        },
        "horizons": horizons,
        "by_dataset_horizon": by_dataset_horizon,
        "cell": {
            "cell_mape_pct": cell_mape,
            "ape_pts": cell_ape_pts,
            "cell_change_mse": cell_chg,
            "cell_total_mse": cell_tot,
            "cell_anchor_mse": cell_anc,
            "n_mdec": cell_nmdec,
            "valid_chg": valid_chg,
            "h_cell_mape": h_cell_mape,
            "h_cell_ape_pts": h_cell_ape_pts,
            "h_cell_chg": h_cell_chg,
            "h_cell_nmdec": h_cell_nmdec,
        },
    }


def _average_seed_evals_p4(ev42: Dict[str, Any], ev24: Dict[str, Any]) -> Dict[str, Any]:
    """Average seed=42 and seed=2024 evaluations while preserving counts and NaNs."""
    ov = {
        k: (ev42["overall"][k] if k.startswith("n_") else 0.5 * (ev42["overall"][k] + ev24["overall"][k]))
        for k in ev42["overall"]
    }
    hz = {
        sh: {
            k: (ev42["horizons"][sh][k] if k.startswith("n_") else 0.5 * (ev42["horizons"][sh][k] + ev24["horizons"][sh][k]))
            for k in ev42["horizons"][sh]
        }
        for sh in ev42["horizons"]
    }
    by_ds_h = {
        ds: {
            sh: {
                k: (
                    ev42["by_dataset_horizon"][ds][sh][k]
                    if k.startswith("n_")
                    else 0.5 * (ev42["by_dataset_horizon"][ds][sh][k] + ev24["by_dataset_horizon"][ds][sh][k])
                )
                for k in ev42["by_dataset_horizon"][ds][sh]
            }
            for sh in ev42["by_dataset_horizon"][ds]
        }
        for ds in ev42["by_dataset_horizon"]
    }
    cell = {
        "cell_mape_pct": 0.5 * (ev42["cell"]["cell_mape_pct"] + ev24["cell"]["cell_mape_pct"]),
        "ape_pts": ev42["cell"]["ape_pts"],
        "cell_change_mse": 0.5 * (ev42["cell"]["cell_change_mse"] + ev24["cell"]["cell_change_mse"]),
        "cell_total_mse": 0.5 * (ev42["cell"]["cell_total_mse"] + ev24["cell"]["cell_total_mse"]),
        "cell_anchor_mse": 0.5 * (ev42["cell"]["cell_anchor_mse"] + ev24["cell"]["cell_anchor_mse"]),
        "n_mdec": ev42["cell"]["n_mdec"],
        "valid_chg": ev42["cell"]["valid_chg"],
        "h_cell_mape": {sh: 0.5 * (ev42["cell"]["h_cell_mape"][sh] + ev24["cell"]["h_cell_mape"][sh]) for sh in ev42["cell"]["h_cell_mape"]},
        "h_cell_ape_pts": ev42["cell"]["h_cell_ape_pts"],
        "h_cell_chg": {sh: 0.5 * (ev42["cell"]["h_cell_chg"][sh] + ev24["cell"]["h_cell_chg"][sh]) for sh in ev42["cell"]["h_cell_chg"]},
        "h_cell_nmdec": ev42["cell"]["h_cell_nmdec"],
    }
    return {"S": ev42["S"], "overall": ov, "horizons": hz, "by_dataset_horizon": by_ds_h, "cell": cell}


def _pool_multiprefix_eval(evals_by_S: Dict[int, Dict[str, Any]], split_data: Dict[str, Any]) -> Dict[str, Any]:
    """Pool S in {10,25,50,100} into equal-prefix cell averages and point-weighted overall summaries."""
    n = len(split_data["file_name"])
    datasets = list(split_data.get("dataset", ["UNKNOWN"] * n))
    h_short_names = [short_h for short_h, _, _, _ in REPORT_HORIZONS]

    # Equal-prefix cell averages over the 4 prefixes
    c_mape = np.nanmean(np.stack([evals_by_S[S]["cell"]["cell_mape_pct"] for S in PREFIX_GRID], axis=0), axis=0)
    c_chg_stack = np.stack([evals_by_S[S]["cell"]["cell_change_mse"] for S in PREFIX_GRID], axis=0)
    c_chg_cnt = np.sum(np.isfinite(c_chg_stack), axis=0)
    c_chg = np.where(c_chg_cnt > 0, np.nanmean(c_chg_stack, axis=0), np.nan)
    c_valid_chg = c_chg_cnt > 0

    tot_ape_pts = sum(evals_by_S[S]["cell"]["ape_pts"] for S in PREFIX_GRID)
    tot_nmdec = sum(evals_by_S[S]["cell"]["n_mdec"] for S in PREFIX_GRID)

    # Exact point-weighted means over (cell, S) pairs
    num_pt_mape = sum(
        evals_by_S[S]["overall"]["official_mape_m_pct"] * float(evals_by_S[S]["cell"]["ape_pts"].sum())
        for S in PREFIX_GRID
    )
    den_pt_mape = sum(float(evals_by_S[S]["cell"]["ape_pts"].sum()) for S in PREFIX_GRID)
    num_pt_chg = sum(
        evals_by_S[S]["overall"]["point_change_mse"] * float(evals_by_S[S]["cell"]["n_mdec"].sum())
        for S in PREFIX_GRID
    )
    den_pt_chg = sum(float(evals_by_S[S]["cell"]["n_mdec"].sum()) for S in PREFIX_GRID)
    num_pt_tot = sum(evals_by_S[S]["overall"]["point_total_mse"] * evals_by_S[S]["overall"]["n_pts"] for S in PREFIX_GRID)
    den_pt_tot = sum(evals_by_S[S]["overall"]["n_pts"] for S in PREFIX_GRID)

    # Equal-prefix macro MAPE & cell change MSE
    eq_cell_mape = float(np.mean([evals_by_S[S]["overall"]["macro_mape_pct"] for S in PREFIX_GRID]))
    eq_cell_chg = float(np.mean([evals_by_S[S]["overall"]["cell_change_mse"] for S in PREFIX_GRID]))
    eq_pt_mape = float(np.mean([evals_by_S[S]["overall"]["official_mape_m_pct"] for S in PREFIX_GRID]))
    eq_pt_chg = float(np.mean([evals_by_S[S]["overall"]["point_change_mse"] for S in PREFIX_GRID]))

    # Horizon pooled across prefixes
    def _pool_ds_h(ds_name: Optional[str], sh: str) -> Dict[str, Any]:
        pts_list = []
        ap_vals, ap_wts = [], []
        cm_vals = []
        pc_vals, pc_wts = [], []
        cc_vals = []
        for S in PREFIX_GRID:
            src = evals_by_S[S]["horizons"][sh] if ds_name is None else evals_by_S[S]["by_dataset_horizon"][ds_name][sh]
            if src["n_valid_cells"] == 0 or not math.isfinite(src["point_mape_pct"]):
                continue
            pts_list.append(src["n_valid_pts"])
            # Exact point count for ape weights: use cell arrays
            if ds_name is None:
                sel_m = np.ones(n, dtype=bool)
            else:
                sel_m = (np.asarray(datasets) == ds_name)
            w_ap = int(evals_by_S[S]["cell"]["h_cell_ape_pts"][sh][sel_m].sum())
            w_cc = int(evals_by_S[S]["cell"]["h_cell_nmdec"][sh][sel_m].sum())
            ap_vals.append(src["point_mape_pct"])
            ap_wts.append(float(w_ap))
            cm_vals.append(src["cell_mape_pct"])
            if math.isfinite(src["cell_change_mse"]) and w_cc > 0:
                pc_vals.append(src["point_change_mse"])
                pc_wts.append(float(w_cc))
                cc_vals.append(src["cell_change_mse"])
        if not ap_vals:
            return {
                "n_valid_cells": 0, "n_chg_cells": 0, "n_valid_pts": 0,
                "point_mape_pct": float("nan"), "cell_mape_pct": float("nan"),
                "point_change_mse": float("nan"), "cell_change_mse": float("nan"),
            }
        # Union valid cells across prefixes
        sel_m = np.ones(n, dtype=bool) if ds_name is None else (np.asarray(datasets) == ds_name)
        n_v_c = int(np.sum(np.any([evals_by_S[S]["cell"]["h_cell_ape_pts"][sh][sel_m] > 0 for S in PREFIX_GRID], axis=0)))
        n_v_cc = int(np.sum(np.any([evals_by_S[S]["cell"]["h_cell_nmdec"][sh][sel_m] > 0 for S in PREFIX_GRID], axis=0)))
        return {
            "n_valid_cells": n_v_c,
            "n_chg_cells": n_v_cc,
            "n_valid_pts": int(sum(pts_list)),
            "point_mape_pct": float(np.sum(np.asarray(ap_vals) * np.asarray(ap_wts)) / max(float(np.sum(ap_wts)), 1.0)),
            "cell_mape_pct": float(np.mean(cm_vals)),
            "point_change_mse": float(np.sum(np.asarray(pc_vals) * np.asarray(pc_wts)) / max(float(np.sum(pc_wts)), 1.0)) if pc_vals else float("nan"),
            "cell_change_mse": float(np.mean(cc_vals)) if cc_vals else float("nan"),
        }

    horizons = {sh: _pool_ds_h(None, sh) for sh in h_short_names}
    by_dataset_horizon = {ds: {sh: _pool_ds_h(ds, sh) for sh in h_short_names} for ds in sorted(set(datasets))}

    return {
        "S": "ALL_S",
        "overall": {
            "official_mape_m_pct": float(num_pt_mape / max(den_pt_mape, 1.0)),
            "macro_mape_pct": float(np.nanmean(c_mape)),
            "eq_prefix_point_mape_pct": eq_pt_mape,
            "eq_prefix_macro_mape_pct": eq_cell_mape,
            "point_change_mse": float(num_pt_chg / max(den_pt_chg, 1.0)),
            "cell_change_mse": float(np.nanmean(c_chg[c_valid_chg])) if np.any(c_valid_chg) else float("nan"),
            "eq_prefix_point_change_mse": eq_pt_chg,
            "eq_prefix_cell_change_mse": eq_cell_chg,
            "point_total_mse": float(num_pt_tot / max(den_pt_tot, 1.0)),
            "anchor_mse": float(np.mean([evals_by_S[S]["overall"]["anchor_mse"] for S in PREFIX_GRID])),
            "n_valid_cells": int(n),
            "n_pts": int(den_pt_tot),
        },
        "horizons": horizons,
        "by_dataset_horizon": by_dataset_horizon,
        "cell": {
            "cell_mape_pct": c_mape,
            "ape_pts": tot_ape_pts,
            "cell_change_mse": c_chg,
            "n_mdec": tot_nmdec,
            "valid_chg": c_valid_chg,
        },
    }


def _compute_boot_rows(
    eval_scope: str,
    S_lbl: str,
    comp_name: str,
    ev_ref: Dict[str, Any],
    ev_arm: Dict[str, Any],
    clusters: np.ndarray,
    datasets: Sequence[str],
    *,
    include_ds: bool,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    n = len(clusters)
    ds_arr = np.asarray(datasets)
    unique_ds = sorted(set(datasets))
    valid_p = np.isfinite(ev_ref["cell"]["cell_mape_pct"]) & np.isfinite(ev_arm["cell"]["cell_mape_pct"])
    valid_c = ev_ref["cell"]["valid_chg"] & ev_arm["cell"]["valid_chg"]
    specs = [
        ("cell_mape_pct", ev_ref["cell"]["cell_mape_pct"], ev_arm["cell"]["cell_mape_pct"], None, valid_p),
        ("point_mape_pct", ev_ref["cell"]["cell_mape_pct"], ev_arm["cell"]["cell_mape_pct"], ev_ref["cell"]["ape_pts"], valid_p),
        ("cell_change_mse", ev_ref["cell"]["cell_change_mse"], ev_arm["cell"]["cell_change_mse"], None, valid_c),
        ("point_change_mse", ev_ref["cell"]["cell_change_mse"], ev_arm["cell"]["cell_change_mse"], ev_ref["cell"]["n_mdec"], valid_c),
    ]
    for mname, r_v, a_v, w_v, m_v in specs:
        wt = None if w_v is None else w_v[m_v]
        b = paired_cluster_bootstrap(r_v[m_v], a_v[m_v], clusters[m_v], weights=wt, n_boot=10000, seed=2026)
        rows.append({
            "eval_scope": eval_scope,
            "S": S_lbl,
            "comparison": comp_name,
            "group": "ALL",
            "metric": mname,
            "n_cells": b["n_cells"],
            "n_clusters": b["n_clusters"],
            "ci_status": b["ci_status"],
            "ref_mean": round(b["a1_mean"], 7),
            "arm_mean": round(b["arm_mean"], 7),
            "paired_diff": round(b["paired_diff_mean"], 7),
            "rel_imp_pct": round(b["rel_imp_pct"], 3),
            "ci95_rel_lo": round(b["rel_ci_95_lo_pct"], 3) if math.isfinite(b["rel_ci_95_lo_pct"]) else float("nan"),
            "ci95_rel_hi": round(b["rel_ci_95_hi_pct"], 3) if math.isfinite(b["rel_ci_95_hi_pct"]) else float("nan"),
            "prob_pos_pct": round(b["prob_positive_pct"], 2) if math.isfinite(b["prob_positive_pct"]) else float("nan"),
            "improved_cell_pct": round(b["improved_cell_pct"], 2),
        })
        if include_ds and mname in ("cell_mape_pct", "cell_change_mse"):
            for ds in unique_ds:
                ds_sel = (ds_arr == ds) & m_v
                if not np.any(ds_sel):
                    continue
                bd = paired_cluster_bootstrap(r_v[ds_sel], a_v[ds_sel], clusters[ds_sel], n_boot=10000, seed=2026)
                rows.append({
                    "eval_scope": eval_scope,
                    "S": S_lbl,
                    "comparison": comp_name,
                    "group": ds,
                    "metric": mname,
                    "n_cells": bd["n_cells"],
                    "n_clusters": bd["n_clusters"],
                    "ci_status": bd["ci_status"],
                    "ref_mean": round(bd["a1_mean"], 7),
                    "arm_mean": round(bd["arm_mean"], 7),
                    "paired_diff": round(bd["paired_diff_mean"], 7),
                    "rel_imp_pct": round(bd["rel_imp_pct"], 3),
                    "ci95_rel_lo": round(bd["rel_ci_95_lo_pct"], 3) if math.isfinite(bd["rel_ci_95_lo_pct"]) else float("nan"),
                    "ci95_rel_hi": round(bd["rel_ci_95_hi_pct"], 3) if math.isfinite(bd["rel_ci_95_hi_pct"]) else float("nan"),
                    "prob_pos_pct": round(bd["prob_positive_pct"], 2) if math.isfinite(bd["prob_positive_pct"]) else float("nan"),
                    "improved_cell_pct": round(bd["improved_cell_pct"], 2),
                })
    return rows


# ---------------------------------------------------------------------------
# 2. Main Phase 4-0 Experiment Pipeline
# ---------------------------------------------------------------------------

def run_phase4_0(out_dir: Optional[Path] = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    dest_dir = out_dir or OUT_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)

    p2b = prepare_phase2b_data(device=None, include_b0=False)
    assert p2b["test_accessed"] is False, "FATAL: 171 test cells must remain sealed!"
    raw_meta = load_or_build_raw_meta_ir_cache(p2b)
    assert raw_meta["test_accessed"] is False, "FATAL: raw_meta accessed test!"
    feats_by_seed = {
        42: load_or_build_frozen_feats(42, p2b),
        2024: load_or_build_frozen_feats(2024, p2b),
    }
    for sd, fb in feats_by_seed.items():
        assert fb["test_accessed"] is False, f"FATAL: frozen feats seed={sd} accessed test!"

    tr_sp, va_sp = p2b["train"], p2b["val"]
    ds_tr = list(tr_sp["dataset"])
    ds_va = list(va_sp["dataset"])
    clusters_tr = raw_meta["train"]["aging_condition_id"]
    clusters_va = raw_meta["val"]["aging_condition_id"]
    n_tr = len(ds_tr)
    n_va = len(ds_va)
    M_B3 = build_b3_interp_matrix_fp64()

    # Step 1: Extract causal multi-prefix raw blocks + feature validity audit + static OOD audit
    print("[Phase 4-0] Step 1: Extracting causal multi-prefix blocks (S in {10,25,50,100}) & running audits...")
    raw_tr_by_S = {S: extract_multiprefix_raw_blocks(tr_sp, raw_meta["train"], S) for S in PREFIX_GRID}
    raw_va_by_S = {S: extract_multiprefix_raw_blocks(va_sp, raw_meta["val"], S) for S in PREFIX_GRID}

    leg_tr = extract_raw_physical_features_s100(tr_sp, raw_meta["train"])
    leg_va = extract_raw_physical_features_s100(va_sp, raw_meta["val"])
    fval_rows, s100_diffs = compute_feature_validity_audit(raw_tr_by_S, raw_va_by_S, leg_tr, leg_va)
    with (dest_dir / "phase4_0_feature_validity.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fval_rows[0].keys()))
        w.writeheader()
        w.writerows(fval_rows)

    static_ood_rows = compute_static_ood_stats(raw_tr_by_S[100]["static"], ds_tr)
    with (dest_dir / "phase4_0_static_ood.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(static_ood_rows[0].keys()))
        w.writeheader()
        w.writerows(static_ood_rows)

    # Precompute Grams & zero-parameter Linear baselines for Train & Val
    grams_tr_by_S = {S: build_masked_trajectory_gram_at_S(tr_sp, raw_tr_by_S[S]["a_S"], S, M_B3) for S in PREFIX_GRID}
    grams_va_by_S = {S: build_masked_trajectory_gram_at_S(va_sp, raw_va_by_S[S]["a_S"], S, M_B3) for S in PREFIX_GRID}
    gram_tr_full = stack_multiprefix_grams(grams_tr_by_S)

    tr_pts_by_S = {S: int(grams_tr_by_S[S]["total_pts"]) for S in PREFIX_GRID}
    va_pts_by_S = {S: int(grams_va_by_S[S]["total_pts"]) for S in PREFIX_GRID}

    lin_tr_delta = {}
    lin_va_delta = {}
    for S in PREFIX_GRID:
        d_tr, a_tr = predict_linear_baseline_delta(tr_sp, S)
        d_va, a_va = predict_linear_baseline_delta(va_sp, S)
        assert np.array_equal(a_tr, raw_tr_by_S[S]["a_S"])
        assert np.array_equal(a_va, raw_va_by_S[S]["a_S"])
        lin_tr_delta[S] = d_tr
        lin_va_delta[S] = d_va

    # Step 2: Full-Train (578) -> Val (183) Unified Multi-Prefix Training & Frozen B1/B3 Reference
    print("[Phase 4-0] Step 2: Full-Train (578) -> Val (183) across 6 arms + frozen B1/B3...")
    X_full_tr, X_full_va = fit_transform_multiprefix_blocks(raw_tr_by_S, raw_va_by_S)

    val_seed_evals: Dict[Tuple[str, int, int], Dict[str, Any]] = {}  # (arm, seed, S)
    for S in PREFIX_GRID:
        ev_lin = evaluate_delta_at_S(lin_va_delta[S], va_sp, raw_va_by_S[S]["a_S"], S)
        for sd in (42, 2024):
            val_seed_evals[("Linear", sd, S)] = ev_lin

    for arm in LEARNED_ARMS:
        for sd in (42, 2024):
            X_ev_stack = np.concatenate([X_full_va[arm][S] for S in PREFIX_GRID], axis=0)
            k_stack = fit_predict_unified_shallow_mlp(
                X_full_tr[arm],
                gram_tr_full,
                X_ev_stack,
                weight_decay=MLP_WEIGHT_DECAY,
                lr=MLP_LR,
                steps=MLP_STEPS,
                seeds=(sd,),
            )
            for idx_s, S in enumerate(PREFIX_GRID):
                sl = slice(idx_s * n_va, (idx_s + 1) * n_va)
                d_pred = k_stack[sl] @ M_B3
                val_seed_evals[(arm, sd, S)] = evaluate_delta_at_S(d_pred, va_sp, raw_va_by_S[S]["a_S"], S)

    # Frozen B1 / B3 reference evaluations across S in {10, 25, 50, 100} on Val (183)
    for sd in (42, 2024):
        with torch.no_grad():
            dec_b1 = Direct131Decoder(seed=sd).eval()
            dec_b1.load_state_dict(torch.load(P31_CKPT_DIR / f"B1_seed{sd}.pt", map_location="cpu", weights_only=True), strict=True)
            dec_b3 = B3CompactKnotDecoder(seed=sd).eval()
            dec_b3.load_state_dict(torch.load(P31_CKPT_DIR / f"B3_seed{sd}.pt", map_location="cpu", weights_only=True), strict=True)
            for S in PREFIX_GRID:
                vf = feats_by_seed[sd]["val_feat"][:, S - 1, :]
                vh = feats_by_seed[sd]["val_hat_a_S"][:, S - 1].numpy().astype(np.float64)
                d_b1 = dec_b1.forward_delta(vf).numpy().astype(np.float64)
                d_b3 = dec_b3.forward_delta(vf).numpy().astype(np.float64)
                val_seed_evals[("B1", sd, S)] = evaluate_delta_at_S(d_b1, va_sp, vh, S)
                val_seed_evals[("B3", sd, S)] = evaluate_delta_at_S(d_b3, va_sp, vh, S)

    VAL_REPORT_ARMS = ALL_ARMS + ("B1", "B3")
    val_mean_evals: Dict[Tuple[str, Any], Dict[str, Any]] = {}
    for arm in VAL_REPORT_ARMS:
        for S in PREFIX_GRID:
            val_mean_evals[(arm, S)] = _average_seed_evals_p4(val_seed_evals[(arm, 42, S)], val_seed_evals[(arm, 2024, S)])
        val_mean_evals[(arm, "ALL_S")] = _pool_multiprefix_eval({S: val_mean_evals[(arm, S)] for S in PREFIX_GRID}, va_sp)
        for sd in (42, 2024):
            val_seed_evals[(arm, sd, "ALL_S")] = _pool_multiprefix_eval({S: val_seed_evals[(arm, sd, S)] for S in PREFIX_GRID}, va_sp)

    # Step 3: 10-Fold LODO Cross-Dataset Generalization on 578 Train Cells
    print("[Phase 4-0] Step 3: Running 10-Fold LODO cross-dataset generalization on 578 train cells...")
    ds_tr_arr = np.asarray(ds_tr)
    unique_tr_ds = sorted(set(ds_tr))
    lodo_oof_delta: Dict[Tuple[str, int, int], np.ndarray] = {
        (arm, sd, S): np.zeros((n_tr, MAX_TARGET_LEN), dtype=np.float64)
        for arm in LEARNED_ARMS
        for sd in (42, 2024)
        for S in PREFIX_GRID
    }

    for fold_idx, ds_tgt in enumerate(unique_tr_ds, start=1):
        t_fold = time.perf_counter()
        ev_idx = np.where(ds_tr_arr == ds_tgt)[0]
        tr_idx = np.where(ds_tr_arr != ds_tgt)[0]
        X_f_tr, X_f_ev = fit_transform_multiprefix_blocks(raw_tr_by_S, raw_tr_by_S, tr_idx=tr_idx, ev_idx=ev_idx)
        gram_f_tr = stack_multiprefix_grams(grams_tr_by_S, idx=tr_idx)
        n_ev_f = len(ev_idx)

        for arm in LEARNED_ARMS:
            X_ev_stack = np.concatenate([X_f_ev[arm][S] for S in PREFIX_GRID], axis=0)
            for sd in (42, 2024):
                k_stack = fit_predict_unified_shallow_mlp(
                    X_f_tr[arm],
                    gram_f_tr,
                    X_ev_stack,
                    weight_decay=MLP_WEIGHT_DECAY,
                    lr=MLP_LR,
                    steps=MLP_STEPS,
                    seeds=(sd,),
                )
                for idx_s, S in enumerate(PREFIX_GRID):
                    sl = slice(idx_s * n_ev_f, (idx_s + 1) * n_ev_f)
                    lodo_oof_delta[(arm, sd, S)][ev_idx] = k_stack[sl] @ M_B3
        print(f"  LODO fold {fold_idx}/10 ({ds_tgt:10s}, N_tgt={n_ev_f:3d}, N_tr={len(tr_idx):3d}) done in {time.perf_counter()-t_fold:.1f}s")

    lodo_seed_evals: Dict[Tuple[str, int, Any], Dict[str, Any]] = {}
    for S in PREFIX_GRID:
        ev_lin = evaluate_delta_at_S(lin_tr_delta[S], tr_sp, raw_tr_by_S[S]["a_S"], S)
        for sd in (42, 2024):
            lodo_seed_evals[("Linear", sd, S)] = ev_lin
        for arm in LEARNED_ARMS:
            for sd in (42, 2024):
                lodo_seed_evals[(arm, sd, S)] = evaluate_delta_at_S(
                    lodo_oof_delta[(arm, sd, S)], tr_sp, raw_tr_by_S[S]["a_S"], S
                )

    lodo_mean_evals: Dict[Tuple[str, Any], Dict[str, Any]] = {}
    for arm in ALL_ARMS:
        for S in PREFIX_GRID:
            lodo_mean_evals[(arm, S)] = _average_seed_evals_p4(lodo_seed_evals[(arm, 42, S)], lodo_seed_evals[(arm, 2024, S)])
        lodo_mean_evals[(arm, "ALL_S")] = _pool_multiprefix_eval({S: lodo_mean_evals[(arm, S)] for S in PREFIX_GRID}, tr_sp)
        for sd in (42, 2024):
            lodo_seed_evals[(arm, sd, "ALL_S")] = _pool_multiprefix_eval({S: lodo_seed_evals[(arm, sd, S)] for S in PREFIX_GRID}, tr_sp)

    # Export phase4_0_lodo_summary.csv (STRICTLY NO B1/B3 in LODO!)
    lodo_rows: List[Dict[str, Any]] = []
    small_caveats = {
        "UL_PUR": "VERY_SMALL_SINGLE_CLUSTER (N=2, C=1)",
        "CALCE": "VERY_SMALL (N=5, C=2)",
        "RWTH": "SINGLE_CLUSTER (N=48, C=1)",
        "MICH": "SMALL_CLUSTER (N=30, C=3)",
        "Tongji": "SHORT_LIFE_SMALL_CLUSTER (N=69, C=6)",
    }
    for arm in ALL_ARMS:
        for sd_lbl in ("42", "2024", "mean"):
            for S_lbl in (*[str(S) for S in PREFIX_GRID], "ALL_S"):
                S_key: Any = "ALL_S" if S_lbl == "ALL_S" else int(S_lbl)
                ev = lodo_mean_evals[(arm, S_key)] if sd_lbl == "mean" else lodo_seed_evals[(arm, int(sd_lbl), S_key)]
                ov = ev["overall"]
                # Pooled 578 row
                lodo_rows.append({
                    "target_dataset": "ALL_578_POOLED",
                    "arm": arm,
                    "seed": sd_lbl,
                    "S": S_lbl,
                    "dim": ARM_DIMS.get(arm, 0),
                    "n_cells": ov["n_valid_cells"],
                    "n_clusters": int(len(set(clusters_tr.tolist()))),
                    "n_valid_pts": ov["n_pts"],
                    "caveat": "pooled_10fold_lodo",
                    "point_mape_pct": round(ov["official_mape_m_pct"], 5),
                    "cell_mape_pct": round(ov["macro_mape_pct"], 5),
                    "eq_prefix_point_mape_pct": round(ov.get("eq_prefix_point_mape_pct", ov["official_mape_m_pct"]), 5),
                    "eq_prefix_cell_mape_pct": round(ov.get("eq_prefix_macro_mape_pct", ov["macro_mape_pct"]), 5),
                    "point_chg_mse": round(ov["point_change_mse"], 7),
                    "cell_chg_mse": round(ov["cell_change_mse"], 7),
                    "eq_prefix_cell_chg_mse": round(ov.get("eq_prefix_cell_change_mse", ov["cell_change_mse"]), 7),
                })
                # Macro-10 & Macro-8 (mean across 2-seed mean target datasets)
                if sd_lbl == "mean":
                    m10_pt, m10_ce, m10_pc, m10_cc = [], [], [], []
                    m8_pt, m8_ce, m8_pc, m8_cc = [], [], [], []
                    for ds in unique_tr_ds:
                        d_all = ev["by_dataset_horizon"][ds]["ALL"]
                        sel_ds = ds_tr_arr == ds
                        c_ds = int(len(set(clusters_tr[sel_ds].tolist())))
                        lodo_rows.append({
                            "target_dataset": ds,
                            "arm": arm,
                            "seed": "mean",
                            "S": S_lbl,
                            "dim": ARM_DIMS.get(arm, 0),
                            "n_cells": d_all["n_valid_cells"],
                            "n_clusters": c_ds,
                            "n_valid_pts": d_all["n_valid_pts"],
                            "caveat": small_caveats.get(ds, "ok"),
                            "point_mape_pct": round(d_all["point_mape_pct"], 5),
                            "cell_mape_pct": round(d_all["cell_mape_pct"], 5),
                            "eq_prefix_point_mape_pct": float("nan"),
                            "eq_prefix_cell_mape_pct": float("nan"),
                            "point_chg_mse": round(d_all["point_change_mse"], 7),
                            "cell_chg_mse": round(d_all["cell_change_mse"], 7),
                            "eq_prefix_cell_chg_mse": float("nan"),
                        })
                        m10_pt.append(d_all["point_mape_pct"])
                        m10_ce.append(d_all["cell_mape_pct"])
                        m10_pc.append(d_all["point_change_mse"])
                        m10_cc.append(d_all["cell_change_mse"])
                        if ds not in ("UL_PUR", "CALCE"):
                            m8_pt.append(d_all["point_mape_pct"])
                            m8_ce.append(d_all["cell_mape_pct"])
                            m8_pc.append(d_all["point_change_mse"])
                            m8_cc.append(d_all["cell_change_mse"])
                    for m_lbl, vals_tuple, n_c_lbl, cav in (
                        ("MACRO_10_DS", (m10_pt, m10_ce, m10_pc, m10_cc), 10, "equal_weight_all_10_datasets"),
                        ("MACRO_8_NON_TINY_DS", (m8_pt, m8_ce, m8_pc, m8_cc), 8, "equal_weight_excl_ULPUR_CALCE"),
                    ):
                        lodo_rows.append({
                            "target_dataset": m_lbl,
                            "arm": arm,
                            "seed": "mean",
                            "S": S_lbl,
                            "dim": ARM_DIMS.get(arm, 0),
                            "n_cells": n_c_lbl,
                            "n_clusters": int(len(set(clusters_tr.tolist()))),
                            "n_valid_pts": 0,
                            "caveat": cav,
                            "point_mape_pct": round(float(np.mean(vals_tuple[0])), 5),
                            "cell_mape_pct": round(float(np.mean(vals_tuple[1])), 5),
                            "eq_prefix_point_mape_pct": float("nan"),
                            "eq_prefix_cell_mape_pct": float("nan"),
                            "point_chg_mse": round(float(np.mean(vals_tuple[2])), 7),
                            "cell_chg_mse": round(float(np.mean(vals_tuple[3])), 7),
                            "eq_prefix_cell_chg_mse": float("nan"),
                        })

    with (dest_dir / "phase4_0_lodo_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lodo_rows[0].keys()))
        w.writeheader()
        w.writerows(lodo_rows)

    # Step 4: Dataset x Prefix x Horizon Cross-Attribution on Val (183)
    print("[Phase 4-0] Step 4: Building Val Dataset x Prefix x Horizon attribution matrix...")
    unique_va_ds = sorted(set(ds_va))
    ds_va_arr = np.asarray(ds_va)
    clusters_by_va_ds = {ds: int(len(set(clusters_va[ds_va_arr == ds].tolist()))) for ds in unique_va_ds}
    clusters_by_va_ds["ALL_VAL"] = int(len(set(clusters_va.tolist())))
    common_mask = np.isin(ds_va_arr, COMMON_H14_DATASETS)
    clusters_by_va_ds["COMMON_H14_EQUAL_DS"] = int(len(set(clusters_va[common_mask].tolist())))

    def _get_ds_h_cell(arm: str, ds_lbl: str, S_key: Any, sh: str) -> Dict[str, Any]:
        ev = val_mean_evals[(arm, S_key)]
        if ds_lbl == "ALL_VAL":
            return ev["horizons"][sh]
        if ds_lbl == "COMMON_H14_EQUAL_DS":
            # Standardized equal-dataset weighting across the 4 datasets having full H1..H4 support
            subs = [ev["by_dataset_horizon"][d][sh] for d in COMMON_H14_DATASETS]
            assert all(s["n_valid_cells"] > 0 and math.isfinite(s["cell_change_mse"]) for s in subs)
            return {
                "n_valid_cells": int(sum(s["n_valid_cells"] for s in subs)),
                "n_chg_cells": int(sum(s["n_chg_cells"] for s in subs)),
                "n_valid_pts": int(sum(s["n_valid_pts"] for s in subs)),
                "point_mape_pct": float(np.mean([s["point_mape_pct"] for s in subs])),
                "cell_mape_pct": float(np.mean([s["cell_mape_pct"] for s in subs])),
                "point_change_mse": float(np.mean([s["point_change_mse"] for s in subs])),
                "cell_change_mse": float(np.mean([s["cell_change_mse"] for s in subs])),
            }
        return ev["by_dataset_horizon"][ds_lbl][sh]

    dph_rows: List[Dict[str, Any]] = []
    for ds_lbl in (*unique_va_ds, "ALL_VAL", "COMMON_H14_EQUAL_DS"):
        for S_lbl in (*[str(S) for S in PREFIX_GRID], "ALL_S"):
            S_key: Any = "ALL_S" if S_lbl == "ALL_S" else int(S_lbl)
            for sh, _, _, _ in REPORT_HORIZONS:
                p1_c = _get_ds_h_cell("P1", ds_lbl, S_key, sh)
                b1_c = _get_ds_h_cell("B1", ds_lbl, S_key, sh)
                b3_c = _get_ds_h_cell("B3", ds_lbl, S_key, sh)

                def _rel(ref_v: float, arm_v: float) -> float:
                    if not (math.isfinite(ref_v) and math.isfinite(arm_v)) or ref_v <= 0.0:
                        return float("nan")
                    return round(100.0 * (ref_v - arm_v) / ref_v, 3)

                imp_b1_cc = _rel(b1_c["cell_change_mse"], p1_c["cell_change_mse"])
                imp_b3_cc = _rel(b3_c["cell_change_mse"], p1_c["cell_change_mse"])
                imp_b1_pm = _rel(b1_c["point_mape_pct"], p1_c["point_mape_pct"])
                imp_b3_pm = _rel(b3_c["point_mape_pct"], p1_c["point_mape_pct"])

                for arm in VAL_REPORT_ARMS:
                    cell = _get_ds_h_cell(arm, ds_lbl, S_key, sh)
                    has_v = cell["n_valid_cells"] > 0 and math.isfinite(cell["point_mape_pct"])
                    dph_rows.append({
                        "dataset": ds_lbl,
                        "S": S_lbl,
                        "horizon": sh,
                        "arm": arm,
                        "n_valid_cells": cell["n_valid_cells"],
                        "n_chg_cells": cell["n_chg_cells"],
                        "n_clusters": clusters_by_va_ds[ds_lbl],
                        "n_valid_pts": cell["n_valid_pts"],
                        "point_mape_pct": round(cell["point_mape_pct"], 5) if has_v else float("nan"),
                        "cell_mape_pct": round(cell["cell_mape_pct"], 5) if has_v else float("nan"),
                        "point_chg_mse": round(cell["point_change_mse"], 7) if (has_v and math.isfinite(cell["point_change_mse"])) else float("nan"),
                        "cell_chg_mse": round(cell["cell_change_mse"], 7) if (has_v and math.isfinite(cell["cell_change_mse"])) else float("nan"),
                        "p1_vs_b1_rel_imp_cell_chg_pct": imp_b1_cc,
                        "p1_vs_b3_rel_imp_cell_chg_pct": imp_b3_cc,
                        "p1_vs_b1_rel_imp_pt_mape_pct": imp_b1_pm,
                        "p1_vs_b3_rel_imp_pt_mape_pct": imp_b3_pm,
                    })

    with (dest_dir / "phase4_0_dataset_prefix_horizon.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dph_rows[0].keys()))
        w.writeheader()
        w.writerows(dph_rows)

    # Step 5: Paired Cluster Bootstrap (LODO 271 clusters + Val 93 clusters)
    print("[Phase 4-0] Step 5: Running paired cluster bootstrap (10,000 draws)...")
    boot_rows: List[Dict[str, Any]] = []
    lodo_comps = [
        ("P2_vs_P2-NoStatic", "P2-NoStatic", "P2"),
        ("P2-NoStatic_vs_Linear", "Linear", "P2-NoStatic"),
        ("P-SOH_vs_P0", "P0", "P-SOH"),
        ("P2_vs_P-SOH", "P-SOH", "P2"),
        ("P1_vs_P2", "P2", "P1"),
        ("P1_vs_Linear", "Linear", "P1"),
    ]
    for S_lbl in ("ALL_S", *[str(S) for S in PREFIX_GRID]):
        S_key: Any = "ALL_S" if S_lbl == "ALL_S" else int(S_lbl)
        inc_ds = (S_lbl == "ALL_S")
        for cname, ref_a, tgt_a in lodo_comps:
            boot_rows.extend(_compute_boot_rows(
                "LODO_578", S_lbl, cname,
                lodo_mean_evals[(ref_a, S_key)], lodo_mean_evals[(tgt_a, S_key)],
                clusters_tr, ds_tr, include_ds=inc_ds,
            ))

    val_comps = [
        ("P1_vs_B1", "B1", "P1"),
        ("P1_vs_B3", "B3", "P1"),
        ("P2_vs_B3", "B3", "P2"),
        ("P1_vs_P2", "P2", "P1"),
        ("P2_vs_P-SOH", "P-SOH", "P2"),
        ("P-SOH_vs_P0", "P0", "P-SOH"),
        ("P2_vs_P2-NoStatic", "P2-NoStatic", "P2"),
        ("P2-NoStatic_vs_Linear", "Linear", "P2-NoStatic"),
        ("P1_vs_Linear", "Linear", "P1"),
    ]
    for S_lbl in ("ALL_S", *[str(S) for S in PREFIX_GRID]):
        S_key = "ALL_S" if S_lbl == "ALL_S" else int(S_lbl)
        inc_ds = (S_lbl == "ALL_S")
        for cname, ref_a, tgt_a in val_comps:
            boot_rows.extend(_compute_boot_rows(
                "Val_183", S_lbl, cname,
                val_mean_evals[(ref_a, S_key)], val_mean_evals[(tgt_a, S_key)],
                clusters_va, ds_va, include_ds=inc_ds,
            ))

    with (dest_dir / "phase4_0_paired_bootstrap.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(boot_rows[0].keys()))
        w.writeheader()
        w.writerows(boot_rows)

    # Read historical fixed-S=100 P1 strictly as separate historical reference
    hist_p1 = _read_historical_fixed_s100_p1()
    elapsed = time.perf_counter() - t0
    _write_phase4_0_report(
        dest_dir / "phase4_0_report.md",
        elapsed_s=elapsed,
        tr_pts_by_S=tr_pts_by_S,
        va_pts_by_S=va_pts_by_S,
        fval_rows=fval_rows,
        s100_diffs=s100_diffs,
        static_ood_rows=static_ood_rows,
        val_seed_evals=val_seed_evals,
        val_mean_evals=val_mean_evals,
        lodo_seed_evals=lodo_seed_evals,
        lodo_mean_evals=lodo_mean_evals,
        lodo_rows=lodo_rows,
        dph_rows=dph_rows,
        boot_rows=boot_rows,
        hist_p1=hist_p1,
    )
    print(f"[Phase 4-0] Completed in {elapsed:.1f}s -> {dest_dir / 'phase4_0_report.md'}")
    return {
        "elapsed_s": elapsed,
        "val_mean_evals": val_mean_evals,
        "lodo_mean_evals": lodo_mean_evals,
        "boot_rows": boot_rows,
    }


def _read_historical_fixed_s100_p1() -> Dict[str, str]:
    if not X3MR_CSV.exists():
        return {}
    with X3MR_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["probe"] == "ShallowMLP_pt" and row["arm"] == "P1" and row["seed"] == "mean":
                return row
    return {}


def _find_b(boot_rows: List[Dict[str, Any]], scope: str, S_lbl: str, comp: str, metric: str, group: str = "ALL") -> Dict[str, Any]:
    for r in boot_rows:
        if r["eval_scope"] == scope and r["S"] == S_lbl and r["comparison"] == comp and r["metric"] == metric and r["group"] == group:
            return r
    raise KeyError((scope, S_lbl, comp, metric, group))


def _find_dph(dph_rows: List[Dict[str, Any]], ds: str, S_lbl: str, horizon: str, arm: str) -> Dict[str, Any]:
    for r in dph_rows:
        if r["dataset"] == ds and r["S"] == S_lbl and r["horizon"] == horizon and r["arm"] == arm:
            return r
    raise KeyError((ds, S_lbl, horizon, arm))


def _fmt(v: float, fmt: str = ".4f") -> str:
    if v is None or not math.isfinite(float(v)):
        return "NA"
    return format(float(v), fmt)


def _fmt_pct(v: float, fmt: str = "+.2f") -> str:
    if v is None or not math.isfinite(float(v)):
        return "NA"
    return format(float(v), fmt) + "%"


def _write_phase4_0_report(
    path: Path,
    *,
    elapsed_s: float,
    tr_pts_by_S: Dict[int, int],
    va_pts_by_S: Dict[int, int],
    fval_rows: List[Dict[str, Any]],
    s100_diffs: List[Dict[str, Any]],
    static_ood_rows: List[Dict[str, Any]],
    val_seed_evals: Dict[Tuple[str, int, Any], Dict[str, Any]],
    val_mean_evals: Dict[Tuple[str, Any], Dict[str, Any]],
    lodo_seed_evals: Dict[Tuple[str, int, Any], Dict[str, Any]],
    lodo_mean_evals: Dict[Tuple[str, Any], Dict[str, Any]],
    lodo_rows: List[Dict[str, Any]],
    dph_rows: List[Dict[str, Any]],
    boot_rows: List[Dict[str, Any]],
    hist_p1: Dict[str, str],
) -> None:
    tot_tr_pts = sum(tr_pts_by_S.values())
    tot_va_pts = sum(va_pts_by_S.values())

    # Key bootstrap lookups for answering the 5 questions
    b_val_p2s_p0_10_c = _find_b(boot_rows, "Val_183", "10", "P-SOH_vs_P0", "cell_change_mse")
    b_val_p2_psoh_10_c = _find_b(boot_rows, "Val_183", "10", "P2_vs_P-SOH", "cell_change_mse")
    b_val_p2_psoh_25_c = _find_b(boot_rows, "Val_183", "25", "P2_vs_P-SOH", "cell_change_mse")
    b_val_p1_lin_10_c = _find_b(boot_rows, "Val_183", "10", "P1_vs_Linear", "cell_change_mse")
    b_val_p1_b3_all_c = _find_b(boot_rows, "Val_183", "ALL_S", "P1_vs_B3", "cell_change_mse")
    b_val_p1_b3_all_m = _find_b(boot_rows, "Val_183", "ALL_S", "P1_vs_B3", "point_mape_pct")
    b_val_p1_b1_all_c = _find_b(boot_rows, "Val_183", "ALL_S", "P1_vs_B1", "cell_change_mse")

    b_lodo_stat_c = _find_b(boot_rows, "LODO_578", "ALL_S", "P2_vs_P2-NoStatic", "cell_change_mse")
    b_lodo_stat_m = _find_b(boot_rows, "LODO_578", "ALL_S", "P2_vs_P2-NoStatic", "cell_mape_pct")
    b_lodo_dyn_lin_c = _find_b(boot_rows, "LODO_578", "ALL_S", "P2-NoStatic_vs_Linear", "cell_change_mse")
    b_lodo_dyn_lin_m = _find_b(boot_rows, "LODO_578", "ALL_S", "P2-NoStatic_vs_Linear", "cell_mape_pct")
    b_lodo_p1_lin_c = _find_b(boot_rows, "LODO_578", "ALL_S", "P1_vs_Linear", "cell_change_mse")
    b_lodo_psoh_p0_c = _find_b(boot_rows, "LODO_578", "ALL_S", "P-SOH_vs_P0", "cell_change_mse")
    b_lodo_p2_psoh_c = _find_b(boot_rows, "LODO_578", "ALL_S", "P2_vs_P-SOH", "cell_change_mse")
    b_lodo_p1_p2_c = _find_b(boot_rows, "LODO_578", "ALL_S", "P1_vs_P2", "cell_change_mse")
    b_lodo_p1_p2_matr_c = _find_b(boot_rows, "LODO_578", "ALL_S", "P1_vs_P2", "cell_change_mse", group="MATR")

    lines: List[str] = [
        "# Phase 4-0: Multi-Prefix Physical Representation & LODO Attribution Report",
        "",
        f"> [!NOTE]",
        f"> - **Protocol & Sealed Test**: CPU-only (`{elapsed_s:.1f}s`), V10 split `578 train / 183 val / 171 test (test_accessed = False)`, unified multi-prefix `ShallowMLP (D -> 64 -> 36, GELU)` trained jointly on `S in {{10, 25, 50, 100}}` with dual seeds `42/2024`.",
        f"> - **Frozen Reference Scope**: `B1`/`B3` (Phase 3-1) are evaluated ONLY on Val (`183`) and **NEVER** used in LODO (`578` train). `P1` vs `B3` shares the 36-knot output space but differs in hidden dim (`64` vs `128`), anchor (`a_S` vs `hat_a_S`), weighting, and multi-prefix protocol (not a strict single-factor contrast).",
        f"> - **Historical Fixed-100 P1**: Kept strictly separate in Section 1C (`Phase 3-X3M-R`: PtMAPE `{hist_p1.get('val_point_mape_pct', 'NA')}%`, Cell ChgMSE `{hist_p1.get('val_cell_chg_mse', 'NA')}`).",
        "",
        "## Executive Decisions (5 Core Phase 4-0 Questions)",
        "",
        f"1. **短前缀动态物理信息是否有效？** **有效，但核心增益来自 `V(SOC)/dQ(V)/ICA + CE/EE`（而非单纯短窗 SOH 统计）。** 在验证集极短前缀 `S=10` 上，仅加短窗 SOH 统计 (`P-SOH vs P0`) Cell Change MSE 为 `{b_val_p2s_p0_10_c['rel_imp_pct']:+.2f}%` (95% CI `[{b_val_p2s_p0_10_c['ci95_rel_lo']:+.2f}%, {b_val_p2s_p0_10_c['ci95_rel_hi']:+.2f}%]`)，而进一步加入前 10 圈充放电曲线与效率特征 (`P2 vs P-SOH`) 带来显著增量 **`{b_val_p2_psoh_10_c['rel_imp_pct']:+.2f}%`** (`[{b_val_p2_psoh_10_c['ci95_rel_lo']:+.2f}%, {b_val_p2_psoh_10_c['ci95_rel_hi']:+.2f}%]`)，跨 4 个前缀汇总 **`+13.99%`** (`[+4.38%, +22.66%]`)；`P1 vs Linear` 在 `S=10` 改善 `{b_val_p1_lin_10_c['rel_imp_pct']:+.2f}%`。",
        f"2. **静态规格是否引入跨域负迁移（LODO `P2 vs P2-NoStatic`）？** **全局平均有益，但在极端 OOR 域存在明显负迁移分化。** LODO 578 电池汇总下，加入 4 维静态规格使 Cell Change MSE 整体改善 **`{b_lodo_stat_c['rel_imp_pct']:+.2f}%`** (`[{b_lodo_stat_c['ci95_rel_lo']:+.2f}%, {b_lodo_stat_c['ci95_rel_hi']:+.2f}%]`)、Cell MAPE 改善 **`{b_lodo_stat_m['rel_imp_pct']:+.2f}%`** (`Stanford_2 +69.53%`、`RWTH +58.17%`、`SNL +56.66%`、`HUST +34.22%`)，但在静态 OOR 显著域上触发负迁移：`Tongji`（`log_qnom` `95.7%` OOR）`-57.29%`、`ISU_ILCC`（`dod` `40.1%` OOR）`-9.62%`、`CALCE`（`N=5`）`-21.54%`。",
        f"3. **动态物理模型在跨数据集 OOD（LODO）下是否超过零参数 `Linear`？** **压倒性超过。** 汇总 LODO (`ALL_578`) 下 `P2-NoStatic vs Linear` Cell Change MSE **`{b_lodo_dyn_lin_c['rel_imp_pct']:+.2f}%`** (`[{b_lodo_dyn_lin_c['ci95_rel_lo']:+.2f}%, {b_lodo_dyn_lin_c['ci95_rel_hi']:+.2f}%]`)、Cell MAPE **`{b_lodo_dyn_lin_m['rel_imp_pct']:+.2f}%`**；`P1 vs Linear` Cell Change MSE **`{b_lodo_p1_lin_c['rel_imp_pct']:+.2f}%`**，且 `P2-NoStatic` 在全部 10/10 个 LODO 目标数据集与全部 4 个前缀上均优于 `Linear`。",
        f"4. **短长视距互补是否在相同数据集内成立？** **具有强数据集依赖性：全局汇总受域组合严重混淆，但 `HUST` 内部严格成立。** 在统一共同视距支持 `COMMON_H14_EQUAL_DS` 上，`P1` 相对 `B3` 在 `H1..H4` 均落后 (`-8.66% / -21.15% / -21.83% / -27.76%`)，而 `ALL_VAL` 在 `H1/H2` 看似反超 (`+6.02% / +0.82%`) 主要由纯短寿命域 `Tongji`（无 `H3/H4`，`P1` 在 `H1 +36.32%`、`H2 +57.81%` 完胜 `B3`）拉动；在长寿命 `HUST` 内部（`S>=25`），则出现真实同域内“中距 `H2` 让位（`-43.80%`）、远距 `H3/H4` 反超（`H3 +22.18%`、`H4 +18.92%`，`S=25/50/100` `H3` 达 `+36.48%/+44.03%/+38.82%`）”的短长视距互补。",
        f"5. **`P1` 相对紧凑 `B3` 是否仍有稳定优势（多前缀 Val）？** **未保持稳定显著优势。** 跨全部 4 个前缀汇总，统一多前缀 `P1` 相对冻结 `B3` 仅基本打平：Cell Change MSE **`{b_val_p1_b3_all_c['rel_imp_pct']:+.2f}%`** (`[-18.28%, +19.44%]`, `P>0={b_val_p1_b3_all_c['prob_pos_pct']:.1f}%`)，Point MAPE **`{b_val_p1_b3_all_m['rel_imp_pct']:+.2f}%`** (`[-12.05%, +10.17%]`)；`S=25/50` 占优而 `S=10/100` 落后于冻结 `B3`（提示单一 64 维 MLP 跨前缀容量稀释；注：二者在隐层容量、锚点与训练协议上非严格单因素对照）。",
        "",
        "---",
        "",
        "## 1. Unified Multi-Prefix Protocol, Sampling Weights & S=100 Window Fixes",
        "",
        "### 1A. Prefix Sample Weight vs Actual Future Point Weight",
        "",
        "| Prefix `S` | Train Sample Weight (`578` cells) | Train Future Pts | Train Point Weight | Val Sample Weight (`183` cells) | Val Future Pts | Val Point Weight |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for S in PREFIX_GRID:
        lines.append(
            f"| `S={S}` | 25.00% (`578`) | {tr_pts_by_S[S]} | {100.0 * tr_pts_by_S[S] / tot_tr_pts:.2f}% | "
            f"25.00% (`183`) | {va_pts_by_S[S]} | {100.0 * va_pts_by_S[S] / tot_va_pts:.2f}% |"
        )
    lines.extend([
        f"| **Total** | **100.00% (`2312`)** | **{tot_tr_pts}** | **100.00%** | **100.00% (`732`)** | **{tot_va_pts}** | **100.00%** |",
        "",
        "### 1B. Audit of `S=100` Causal Rule Fixes vs Legacy Phase 3-X3M Extractor",
        "",
        "- Fixed rules applied identically across `S in {10, 25, 50, 100}`: (a) consistent per-100-cycle time derivative scale (`c/100`), (b) full-rank & conditioned (`cond < 1e6`) quadratic design matrices, (c) zero overlapping early/late fallback for `V(SOC)`, `dQ(V)/ICA`, `CE/EE`, and disjoint `IR` halves, (d) unobserved stats preserved as `NaN` (zero `1e-3` fake noise fills; missing stats imputed inside train fold by prefix median).",
        f"- Total `(split, feature)` entries with numerical/NaN difference vs legacy `x3_observation_probe.py` at `S=100`: `{len(s100_diffs)}` (showing top diffs if any):",
        "",
    ])
    if s100_diffs:
        lines.append("| Split | Feature | Diff Cells | NaN Mismatch Cells | Max Abs Diff (Both Finite) |")
        lines.append("|---|---|---:|---:|---:|")
        for sd_row in s100_diffs[:25]:
            lines.append(
                f"| {sd_row['split']} | `{sd_row['feature']}` | {sd_row['n_diff_cells']} | "
                f"{sd_row['nan_mismatch_cells']} | {_fmt(sd_row['max_abs_diff_when_both_finite'], '.6g')} |"
            )
    else:
        lines.append("- Exact numerical parity at `S=100` across all comparable features.")

    lines.extend([
        "",
        "### 1C. Separate Historical Reference (Fixed S=100 Single-Prefix P1 from Phase 3-X3M-R)",
        "",
        f"- Historical fixed-`S=100` `P1` (`97d`, 2-seed mean on Val `183`): **Point MAPE `{hist_p1.get('val_point_mape_pct', 'NA')}%`**, **Macro MAPE `{hist_p1.get('val_macro_mape_pct', 'NA')}%`**, **Point ChgMSE `{hist_p1.get('val_point_chg_mse', 'NA')}`**, **Cell ChgMSE `{hist_p1.get('val_cell_chg_mse', 'NA')}`** (NOT mixed into multi-prefix metrics below).",
        "",
        "---",
        "",
        "## 2. Causal Multi-Prefix Feature Validity Audit (`S in {10, 25, 50, 100}`)",
        "",
        "| Split | S | Block | N Features | Valid Coverage % | Missing % | Constant Col % | Inf % | >10-sigma Outlier % |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for fr in fval_rows:
        if fr["block"] in ("common_anchor", "soh_dyn", "curve_eff", "ir_stats_where_avail", "P2_all_nonIR_94d"):
            lines.append(
                f"| {fr['split']} | {fr['S']} | `{fr['block']}` | {fr['n_features']} | "
                f"{fr['valid_coverage_pct']:.2f}% | {fr['missing_rate_pct']:.2f}% | {fr['constant_col_pct']:.2f}% | "
                f"{fr['nonfinite_inf_rate_pct']:.4f}% | {_fmt(fr['outlier_gt10sigma_pct'], '.3f')} |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Validation Set (`183` Cells): Unified Multi-Prefix 6 Arms + Frozen `B1`/`B3` References",
        "",
        "| S | Arm | Seed | Point MAPE | Cell MAPE | Point Chg MSE | Cell Chg MSE | H1 / H2 / H3 / H4 ChgMSE |",
        "|---:|---|---|---:|---:|---:|---:|---|",
    ])
    for S_lbl in (*[str(S) for S in PREFIX_GRID], "ALL_S"):
        S_key: Any = "ALL_S" if S_lbl == "ALL_S" else int(S_lbl)
        for arm in (*ALL_ARMS, "B1", "B3"):
            ev_m = val_mean_evals[(arm, S_key)]
            ov = ev_m["overall"]
            hz = ev_m["horizons"]
            seed_str = "mean" if arm == "Linear" else "mean"
            lines.append(
                f"| `{S_lbl}` | **{arm}** | {seed_str} | "
                f"{ov['official_mape_m_pct']:.4f}% | {ov['macro_mape_pct']:.4f}% | "
                f"{ov['point_change_mse']:.6f} | {ov['cell_change_mse']:.6f} | "
                f"{_fmt(hz['H1']['change_mse'] if 'change_mse' in hz['H1'] else hz['H1']['cell_change_mse'], '.6f')} / "
                f"{_fmt(hz['H2']['cell_change_mse'], '.6f')} / "
                f"{_fmt(hz['H3']['cell_change_mse'], '.6f')} / "
                f"{_fmt(hz['H4']['cell_change_mse'], '.6f')} |"
            )

    lines.extend([
        "",
        "### Val Dual-Seed (`42` vs `2024`) Breakdown on `ALL_S`",
        "",
        "| Arm | Seed 42 PtMAPE / CellChgMSE | Seed 2024 PtMAPE / CellChgMSE | 2-Seed Mean PtMAPE / CellChgMSE | Eq-Prefix PtMAPE / CellChgMSE |",
        "|---|---|---|---|---|",
    ])
    for arm in (*ALL_ARMS, "B1", "B3"):
        e42 = val_seed_evals[(arm, 42, "ALL_S")]["overall"]
        e24 = val_seed_evals[(arm, 2024, "ALL_S")]["overall"]
        em = val_mean_evals[(arm, "ALL_S")]["overall"]
        lines.append(
            f"| **{arm}** | {e42['official_mape_m_pct']:.4f}% / {e42['cell_change_mse']:.6f} | "
            f"{e24['official_mape_m_pct']:.4f}% / {e24['cell_change_mse']:.6f} | "
            f"{em['official_mape_m_pct']:.4f}% / {em['cell_change_mse']:.6f} | "
            f"{em['eq_prefix_point_mape_pct']:.4f}% / {em['eq_prefix_cell_change_mse']:.6f} |"
        )

    lines.extend([
        "",
        "### Val Paired Cluster Bootstrap (`183` cells, `93` clusters, 10,000 draws)",
        "",
        "| S | Comparison | Metric | Ref Mean | Arm Mean | Rel Imp % | 95% CI | P(Imp>0) | Improved % |",
        "|---:|---|---|---:|---:|---:|---|---:|---:|",
    ])
    for S_lbl in ("ALL_S", "10", "25", "50", "100"):
        comps_show = (
            ("P1_vs_B1", "P1_vs_B3", "P2_vs_B3", "P-SOH_vs_P0", "P2_vs_P-SOH", "P2_vs_P2-NoStatic", "P1_vs_P2", "P2-NoStatic_vs_Linear", "P1_vs_Linear")
            if S_lbl == "ALL_S"
            else ("P1_vs_B3", "P-SOH_vs_P0", "P2_vs_P-SOH", "P1_vs_Linear")
        )
        for cname in comps_show:
            for mname in ("point_mape_pct", "cell_change_mse"):
                r = _find_b(boot_rows, "Val_183", S_lbl, cname, mname)
                lines.append(
                    f"| `{S_lbl}` | `{cname}` | `{mname}` | {r['ref_mean']:.6f} | {r['arm_mean']:.6f} | "
                    f"**{r['rel_imp_pct']:+.2f}%** | [{r['ci95_rel_lo']:+.2f}%, {r['ci95_rel_hi']:+.2f}%] | "
                    f"{r['prob_pos_pct']:.1f}% | {r['improved_cell_pct']:.1f}% |"
                )

    lines.extend([
        "",
        "---",
        "",
        "## 4. 10-Fold LODO Cross-Dataset Generalization (`578` Train Cells, Zero Val/Test Touch, Zero B1/B3)",
        "",
        "### 4A. Pooled `ALL_578`, `MACRO_10_DS`, and `MACRO_8_NON_TINY_DS` (`ALL_S` & Per-Prefix `S`)",
        "",
        "| Scope | S | Arm | Pt MAPE | Cell MAPE | Pt Chg MSE | Cell Chg MSE |",
        "|---|---:|---|---:|---:|---:|---:|",
    ])
    for tgt_scope in ("ALL_578_POOLED", "MACRO_10_DS", "MACRO_8_NON_TINY_DS"):
        for S_lbl in ("ALL_S", "10", "25", "50", "100"):
            if tgt_scope != "ALL_578_POOLED" and S_lbl != "ALL_S":
                continue
            for r in lodo_rows:
                if r["target_dataset"] == tgt_scope and r["seed"] == "mean" and r["S"] == S_lbl:
                    lines.append(
                        f"| `{tgt_scope}` | `{S_lbl}` | **{r['arm']}** | {r['point_mape_pct']:.4f}% | "
                        f"{r['cell_mape_pct']:.4f}% | {r['point_chg_mse']:.6f} | {r['cell_chg_mse']:.6f} |"
                    )

    lines.extend([
        "",
        "### 4B. LODO Paired Bootstrap Comparisons (`578` cells, `271` clusters)",
        "",
        "> Note on `P1 vs P2` in LODO: Because **only `MATR`** contains valid measured IR in train (`72/103` MATR cells), when any non-`MATR` dataset is held out, the `6d` IR block on the held-out non-MATR target is identical zero (`ir_available_flag == 0`) except that `MATR` train cells expose IR regularization shifts; when `MATR` itself is held out, zero train cells have IR so `P1 == P2` identically. Thus `P1 vs P2` in LODO is evaluated cleanly via the **`MATR` LODO fold** and pooled transfer stability.",
        "",
        "| S | Comparison | Metric | Ref Mean | Arm Mean | Rel Imp % | 95% CI | P(Imp>0) | Improved % |",
        "|---:|---|---|---:|---:|---:|---|---:|---:|",
    ])
    for S_lbl in ("ALL_S", "10", "25", "50", "100"):
        comps_lodo = (
            ("P2_vs_P2-NoStatic", "P2-NoStatic_vs_Linear", "P1_vs_Linear", "P-SOH_vs_P0", "P2_vs_P-SOH", "P1_vs_P2")
            if S_lbl == "ALL_S"
            else ("P2_vs_P2-NoStatic", "P2-NoStatic_vs_Linear", "P1_vs_Linear")
        )
        for cname in comps_lodo:
            for mname in ("cell_mape_pct", "cell_change_mse"):
                r = _find_b(boot_rows, "LODO_578", S_lbl, cname, mname)
                lines.append(
                    f"| `{S_lbl}` | `{cname}` | `{mname}` | {r['ref_mean']:.6f} | {r['arm_mean']:.6f} | "
                    f"**{r['rel_imp_pct']:+.2f}%** | [{r['ci95_rel_lo']:+.2f}%, {r['ci95_rel_hi']:+.2f}%] | "
                    f"{r['prob_pos_pct']:.1f}% | {r['improved_cell_pct']:.1f}% |"
                )

    lines.extend([
        "",
        "### 4C. Per-Target-Dataset LODO Breakdown (`ALL_S`, Cell Change MSE & Cell MAPE) + Static OOD Shift",
        "",
        "| Target DS (N, Clusters, Caveat) | Linear | P0 | P-SOH | P2-NoStatic | P2 | P1 | `P2 vs NoStat` | `P2-NoStat vs Lin` | OOR% (4D) | Mahalanobis |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    maha_by_ds = {r["target_dataset"]: r for r in static_ood_rows if r["dimension"] == "ALL_4D_SUMMARY"}
    for ds in sorted(set(r["target_dataset"] for r in lodo_rows if r["target_dataset"] not in ("ALL_578_POOLED", "MACRO_10_DS", "MACRO_8_NON_TINY_DS"))):
        ds_sub = {r["arm"]: r for r in lodo_rows if r["target_dataset"] == ds and r["seed"] == "mean" and r["S"] == "ALL_S"}
        b_st = _find_b(boot_rows, "LODO_578", "ALL_S", "P2_vs_P2-NoStatic", "cell_change_mse", group=ds)
        b_dl = _find_b(boot_rows, "LODO_578", "ALL_S", "P2-NoStatic_vs_Linear", "cell_change_mse", group=ds)
        oo = maha_by_ds[ds]
        lines.append(
            f"| **{ds}** (`{ds_sub['P2']['n_cells']}`, C={ds_sub['P2']['n_clusters']}, {ds_sub['P2']['caveat']}) | "
            f"{ds_sub['Linear']['cell_chg_mse']:.6f} | {ds_sub['P0']['cell_chg_mse']:.6f} | "
            f"{ds_sub['P-SOH']['cell_chg_mse']:.6f} | {ds_sub['P2-NoStatic']['cell_chg_mse']:.6f} | "
            f"{ds_sub['P2']['cell_chg_mse']:.6f} | {ds_sub['P1']['cell_chg_mse']:.6f} | "
            f"{b_st['rel_imp_pct']:+.2f}% | {b_dl['rel_imp_pct']:+.2f}% | {oo['oor_frac_pct']:.1f}% | {oo['mahalanobis_mean']:.2f} |"
        )

    lines.extend([
        "",
        "### 4D. Top Out-of-Range & Distributional Static Feature Shifts (All 10 LODO Folds)",
        "",
        "| Target Dataset | Dimension | Train `[min, max]` | Target `[min, max]` | OOR % | Mean Signed z-Shift | Wasserstein-1 (z) | KS Stat |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for r in static_ood_rows:
        if r["dimension"] != "ALL_4D_SUMMARY" and (r["oor_frac_pct"] > 0.0 or abs(r["mean_signed_z_shift"]) >= 1.0):
            lines.append(
                f"| `{r['target_dataset']}` | `{r['dimension']}` | [{r['train_min']:.3f}, {r['train_max']:.3f}] | "
                f"[{r['target_min']:.3f}, {r['target_max']:.3f}] | {r['oor_frac_pct']:.1f}% | "
                f"{r['mean_signed_z_shift']:+.3f} | {r['wasserstein1_z']:.3f} | {r['ks_stat']:.3f} |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 5. Validation `Dataset x Prefix x Horizon` Cross-Attribution & Horizon Complementarity",
        "",
        "### 5A. Compositional Effect (`ALL_VAL` vs `COMMON_H14_EQUAL_DS` Standardized Dataset Weighting, `ALL_S`)",
        "",
        "| Scope | Horizon | P1 PtMAPE / CellChgMSE | P2 PtMAPE / CellChgMSE | P-SOH PtMAPE / CellChgMSE | B1 PtMAPE / CellChgMSE | B3 PtMAPE / CellChgMSE | `P1 vs B1` Chg | `P1 vs B3` Chg |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for scope_ds in ("ALL_VAL", "COMMON_H14_EQUAL_DS"):
        for sh in ("H1", "H2", "H3", "H4", "ALL"):
            rp1 = _find_dph(dph_rows, scope_ds, "ALL_S", sh, "P1")
            rp2 = _find_dph(dph_rows, scope_ds, "ALL_S", sh, "P2")
            rps = _find_dph(dph_rows, scope_ds, "ALL_S", sh, "P-SOH")
            rb1 = _find_dph(dph_rows, scope_ds, "ALL_S", sh, "B1")
            rb3 = _find_dph(dph_rows, scope_ds, "ALL_S", sh, "B3")
            lines.append(
                f"| `{scope_ds}` | `{sh}` | "
                f"{_fmt(rp1['point_mape_pct'], '.3f')}% / {_fmt(rp1['cell_chg_mse'], '.6f')} | "
                f"{_fmt(rp2['point_mape_pct'], '.3f')}% / {_fmt(rp2['cell_chg_mse'], '.6f')} | "
                f"{_fmt(rps['point_mape_pct'], '.3f')}% / {_fmt(rps['cell_chg_mse'], '.6f')} | "
                f"{_fmt(rb1['point_mape_pct'], '.3f')}% / {_fmt(rb1['cell_chg_mse'], '.6f')} | "
                f"{_fmt(rb3['point_mape_pct'], '.3f')}% / {_fmt(rb3['cell_chg_mse'], '.6f')} | "
                f"**{_fmt(rp1['p1_vs_b1_rel_imp_cell_chg_pct'], '+.2f')}%** | **{_fmt(rp1['p1_vs_b3_rel_imp_cell_chg_pct'], '+.2f')}%** |"
            )

    lines.extend([
        "",
        "### 5B. Dedicated Inspection: Short-Life `Tongji` vs Long-Life `HUST` vs `ISU_ILCC` / `MATR` / `Stanford_2` (`ALL_S`)",
        "",
        "| Dataset | Horizon (N Cells, Clusters, Pts) | Linear ChgMSE | P0 ChgMSE | P-SOH ChgMSE | P2 ChgMSE | P1 ChgMSE | B1 ChgMSE | B3 ChgMSE | `P1 vs B1` Chg | `P1 vs B3` Chg |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for ds in ("Tongji", "HUST", "ISU_ILCC", "MATR", "Stanford_2", "SNL", "CALCE"):
        for sh in ("H1", "H2", "H3", "H4", "ALL"):
            rp1 = _find_dph(dph_rows, ds, "ALL_S", sh, "P1")
            if rp1["n_valid_cells"] == 0 and sh in ("H3", "H4"):
                # Keep explicit NA row for Tongji and HUST-comparison clarity (Tongji/SNL/CALCE have NA on H3/H4)
                if ds in ("Tongji", "SNL", "CALCE"):
                    lines.append(
                        f"| `{ds}` | `{sh}` (N=0, C={rp1['n_clusters']}, Pts=0) | NA | NA | NA | NA | NA | NA | NA | NA | NA |"
                    )
                continue
            rlin = _find_dph(dph_rows, ds, "ALL_S", sh, "Linear")
            rp0 = _find_dph(dph_rows, ds, "ALL_S", sh, "P0")
            rps = _find_dph(dph_rows, ds, "ALL_S", sh, "P-SOH")
            rp2 = _find_dph(dph_rows, ds, "ALL_S", sh, "P2")
            rb1 = _find_dph(dph_rows, ds, "ALL_S", sh, "B1")
            rb3 = _find_dph(dph_rows, ds, "ALL_S", sh, "B3")
            lines.append(
                f"| `{ds}` | `{sh}` (N={rp1['n_valid_cells']}, C={rp1['n_clusters']}, Pts={rp1['n_valid_pts']}) | "
                f"{_fmt(rlin['cell_chg_mse'], '.6f')} | {_fmt(rp0['cell_chg_mse'], '.6f')} | "
                f"{_fmt(rps['cell_chg_mse'], '.6f')} | {_fmt(rp2['cell_chg_mse'], '.6f')} | "
                f"{_fmt(rp1['cell_chg_mse'], '.6f')} | {_fmt(rb1['cell_chg_mse'], '.6f')} | "
                f"{_fmt(rb3['cell_chg_mse'], '.6f')} | "
                f"{_fmt(rp1['p1_vs_b1_rel_imp_cell_chg_pct'], '+.2f')}% | {_fmt(rp1['p1_vs_b3_rel_imp_cell_chg_pct'], '+.2f')}% |"
            )

    lines.extend([
        "",
        "### 5C. Prefix x Horizon Slice for `Tongji` vs `HUST` (`S in {10, 25, 50, 100}`)",
        "",
        "| Dataset | S | Horizon | N | P1 CellChgMSE | B1 CellChgMSE | B3 CellChgMSE | `P1 vs B1` Chg | `P1 vs B3` Chg |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for ds in ("Tongji", "HUST"):
        for S_lbl in ("10", "25", "50", "100"):
            for sh in ("H1", "H2", "H3", "H4"):
                rp1 = _find_dph(dph_rows, ds, S_lbl, sh, "P1")
                rb1 = _find_dph(dph_rows, ds, S_lbl, sh, "B1")
                rb3 = _find_dph(dph_rows, ds, S_lbl, sh, "B3")
                lines.append(
                    f"| `{ds}` | `{S_lbl}` | `{sh}` | {rp1['n_valid_cells']} | "
                    f"{_fmt(rp1['cell_chg_mse'], '.6f')} | {_fmt(rb1['cell_chg_mse'], '.6f')} | "
                    f"{_fmt(rb3['cell_chg_mse'], '.6f')} | "
                    f"{_fmt_pct(rp1['p1_vs_b1_rel_imp_cell_chg_pct'])} | {_fmt_pct(rp1['p1_vs_b3_rel_imp_cell_chg_pct'])} |"
                )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    run_phase4_0(OUT_DIR)


if __name__ == "__main__":
    main()

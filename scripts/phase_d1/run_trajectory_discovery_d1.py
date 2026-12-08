#!/usr/bin/env python3
"""Phase D1: Exploratory Data Analysis of Certified V10 Battery Degradation Curves.

Strict constraints:
  - Pure CPU descriptive exploration (zero model training or architectural assumptions).
  - Strictly read train (578) and val (183) ONLY; sealed test (171) is NEVER accessed.
  - Pattern discovery, morphology stats, variance collapse, and figures use train (578) ONLY;
    val (183) is recorded separately in cell_trajectory_inventory.csv only.
  - Zero fabricated observations, zero future extrapolation, zero forced monotonic smoothing.
  - True-EOL normalized coordinates (c / EOL) are offline descriptive analysis ONLY.
  - Output compact CSVs + 20 Small Multiples atlas pages + 10 summary figures (no 578 loose PNGs, no JSONs).
"""

from __future__ import annotations

import concurrent.futures
import csv
import math
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.phase6.vrcss_preflight import (  # noqa: E402
    LOCAL_V10_ROOT,
    MANIFEST_PATH,
    compute_denominator,
    load_train_val_whitelist,
)

BUNDLE_PATH = Path(
    r"C:\Users\23301\.gemini\antigravity\brain\5ac796eb-9329-4f8a-a53d-dbb15b079752\scratch\phase6_bundle_notest.pt"
)
META_PATH = REPO_ROOT / ".cache" / "phase3x_raw_meta_ir.pt"
RAW_CAP_CACHE_PATH = BUNDLE_PATH.parent / "d1_raw_cap_notest.npz"

OUT_DIR = REPO_ROOT / "reports" / "trajectory_discovery_d1"
FIG_DIR = OUT_DIR / "figures"

MAX_CYCLES = 5000
DATASET_ORDER = [
    "CALCE",
    "HUST",
    "ISU_ILCC",
    "MATR",
    "MICH",
    "RWTH",
    "SNL",
    "Stanford_2",
    "Tongji",
    "UL_PUR",
]
DATASET_COLORS = {
    "CALCE": "#1f77b4",
    "HUST": "#ff7f0e",
    "ISU_ILCC": "#2ca02c",
    "MATR": "#d62728",
    "MICH": "#9467bd",
    "RWTH": "#8c564b",
    "SNL": "#e377c2",
    "Stanford_2": "#17becf",
    "Tongji": "#bcbd22",
    "UL_PUR": "#393b79",
}
CHEM_ORDER = ["LFP", "NMC", "NCA", "LCO"]
CHEM_COLORS = {
    "LFP": "#2ca02c",
    "NMC": "#1f77b4",
    "NCA": "#d62728",
    "LCO": "#9467bd",
}

HORIZON_MILESTONES = [
    1, 3, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100,
    150, 200, 250, 300, 400, 500, 600, 750, 1000,
    1250, 1500, 2000, 2500, 3000, 4000, 5000,
]

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.titlesize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 160,
    }
)


def map_chemistry_family(cathode: str) -> str:
    c = str(cathode).upper()
    if "LFP" in c:
        return "LFP"
    if "NCA" in c:
        return "NCA"
    if "LCO" in c:
        return "LCO"
    if "NMC" in c or "NCM" in c:
        return "NMC"
    return str(cathode)


def _extract_raw_cap_worker(task: Tuple[str, str, str]) -> Tuple[str, str, float, np.ndarray, np.ndarray]:
    """Extract raw max(discharge_capacity_in_Ah) per cycle strictly from train/val whitelist."""
    sp, fn, pkl_path = task
    assert sp in ("train", "val"), f"Refusing forbidden split {sp} for {fn}"
    with open(pkl_path, "rb") as f:
        bdata = pickle.load(f)
    _, _, _, _, _, q_label = compute_denominator(fn, bdata)
    raw_q = np.full((MAX_CYCLES,), np.nan, dtype=np.float32)
    seen = np.zeros((MAX_CYCLES,), dtype=bool)
    ordered = sorted(bdata["cycle_data"], key=lambda c: int(c.get("cycle_number", 0) or 0))
    for cyc in ordered:
        cn = int(cyc.get("cycle_number", 0) or 0)
        if not (1 <= cn <= MAX_CYCLES):
            continue
        slot = cn - 1
        if seen[slot]:
            continue
        seen[slot] = True
        qd = np.asarray(cyc.get("discharge_capacity_in_Ah", []), dtype=np.float64)
        fin = qd[np.isfinite(qd) & (qd >= 0.0)]
        if fin.size > 0:
            raw_q[slot] = np.float32(np.max(fin))
    return sp, fn, float(q_label), raw_q, seen


def load_or_extract_raw_capacities(
    train_files: List[str],
    val_files: List[str],
    max_workers: int = 6,
) -> Dict[str, Dict[str, Any]]:
    """Load cached train/val raw discharge capacities or extract cleanly via whitelist."""
    if RAW_CAP_CACHE_PATH.is_file():
        npz = np.load(RAW_CAP_CACHE_PATH, allow_pickle=False)
        if (
            bool(npz["test_accessed"][0]) is False
            and list(npz["train_files"].astype(str)) == train_files
            and list(npz["val_files"].astype(str)) == val_files
        ):
            print(f"[RAW] Loaded verified scratch cache: {RAW_CAP_CACHE_PATH}")
            return {
                "train": {
                    "q_label_ah": npz["train_q_label"].astype(np.float64),
                    "raw_q_ah": npz["train_raw_q"].astype(np.float32),
                    "raw_obs_present": npz["train_obs"].astype(bool),
                },
                "val": {
                    "q_label_ah": npz["val_q_label"].astype(np.float64),
                    "raw_q_ah": npz["val_raw_q"].astype(np.float32),
                    "raw_obs_present": npz["val_obs"].astype(bool),
                },
            }

    wl = load_train_val_whitelist(MANIFEST_PATH, LOCAL_V10_ROOT)
    assert len(wl) == 761, f"Expected 761 train+val whitelisted cells, got {len(wl)}"
    assert set(k[0] for k in wl.keys()) == {"train", "val"}, "Unexpected split in whitelist!"

    tasks: List[Tuple[str, str, str]] = []
    for sp, flist in (("train", train_files), ("val", val_files)):
        for fn in flist:
            assert (sp, fn) in wl, f"Missing ({sp}, {fn}) in whitelist"
            tasks.append((sp, fn, wl[(sp, fn)]["pkl_path"]))

    print(f"[RAW] Extracting raw discharge capacities from {len(tasks)} whitelisted pkls (workers={max_workers})...")
    results: Dict[Tuple[str, str], Tuple[float, np.ndarray, np.ndarray]] = {}
    if max_workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as ex:
            for sp, fn, q_label, raw_q, seen in ex.map(_extract_raw_cap_worker, tasks, chunksize=8):
                results[(sp, fn)] = (q_label, raw_q, seen)
    else:
        for t in tasks:
            sp, fn, q_label, raw_q, seen = _extract_raw_cap_worker(t)
            results[(sp, fn)] = (q_label, raw_q, seen)

    out: Dict[str, Dict[str, Any]] = {}
    for sp, flist in (("train", train_files), ("val", val_files)):
        n = len(flist)
        q_labels = np.zeros((n,), dtype=np.float64)
        raw_qs = np.full((n, MAX_CYCLES), np.nan, dtype=np.float32)
        obs = np.zeros((n, MAX_CYCLES), dtype=bool)
        for idx, fn in enumerate(flist):
            ql, rq, sn = results[(sp, fn)]
            q_labels[idx] = ql
            raw_qs[idx] = rq
            obs[idx] = sn
        out[sp] = {"q_label_ah": q_labels, "raw_q_ah": raw_qs, "raw_obs_present": obs}

    np.savez_compressed(
        RAW_CAP_CACHE_PATH,
        test_accessed=np.array([False]),
        train_files=np.array(train_files),
        val_files=np.array(val_files),
        train_q_label=out["train"]["q_label_ah"],
        train_raw_q=out["train"]["raw_q_ah"],
        train_obs=out["train"]["raw_obs_present"],
        val_q_label=out["val"]["q_label_ah"],
        val_raw_q=out["val"]["raw_q_ah"],
        val_obs=out["val"]["raw_obs_present"],
    )
    print(f"[RAW] Saved verified scratch raw capacity cache: {RAW_CAP_CACHE_PATH}")
    return out


def compute_cell_morphology(
    soh_row: np.ndarray,
    val_row: np.ndarray,
    raw_q_row: np.ndarray,
    q_label: float,
) -> Dict[str, Any]:
    """Compute purely descriptive trajectory metrics strictly over observed valid cycles."""
    idx = np.where(val_row)[0]
    if idx.size == 0:
        return {k: np.nan for k in [
            "n_valid_soh_cycles", "first_valid_cycle", "last_valid_cycle", "obs_span_cycles",
            "valid_coverage_ratio", "soh_init", "soh_c10", "soh_c25", "soh_c50", "soh_c100",
            "soh_c500", "soh_c1000", "soh_end", "raw_q_init_ah", "raw_q_c100_ah", "raw_q_end_ah",
            "raw_vs_v10_soh_mae", "raw_vs_v10_soh_max_abs_diff", "total_drop_soh",
            "mean_drop_per_100c", "concavity_mid", "knee_cycle_est", "knee_frac_span",
            "knee_chord_dist", "n_recovery_gt_0p005", "n_recovery_gt_0p01",
            "max_single_step_recovery", "frac_positive_steps",
        ]}

    cyc = idx + 1
    y = soh_row[idx].astype(np.float64)
    first_c, last_c = int(cyc[0]), int(cyc[-1])
    span = int(last_c - first_c + 1)

    def val_at(c_num: int) -> float:
        sl = c_num - 1
        return float(soh_row[sl]) if (0 <= sl < MAX_CYCLES and val_row[sl]) else float("nan")

    def raw_at(c_num: int) -> float:
        sl = c_num - 1
        return float(raw_q_row[sl]) if (0 <= sl < MAX_CYCLES and np.isfinite(raw_q_row[sl])) else float("nan")

    # Raw normalized vs V10 SOH comparison over cycles where both are valid
    raw_norm = raw_q_row / max(q_label, 1e-12)
    both_ok = val_row & np.isfinite(raw_norm)
    if np.any(both_ok):
        diffs = np.abs(raw_norm[both_ok] - soh_row[both_ok])
        raw_mae = float(np.mean(diffs))
        raw_maxd = float(np.max(diffs))
    else:
        raw_mae, raw_maxd = float("nan"), float("nan")

    soh_init = float(y[0])
    soh_end = float(y[-1])
    total_drop = float(soh_init - soh_end)
    mean_drop_100 = float(total_drop / max(last_c - first_c, 1) * 100.0) if last_c > first_c else float("nan")

    # Descriptive concavity & geometric chord knee strictly inside [first_c, last_c]
    if idx.size >= 10 and (last_c - first_c) >= 10 and abs(total_drop) > 1e-4:
        u_obs = (cyc - first_c) / float(last_c - first_c)
        y_u05 = float(np.interp(0.05, u_obs, y))
        y_u50 = float(np.interp(0.50, u_obs, y))
        y_u10 = float(np.interp(1.00, u_obs, y))
        concavity_mid = float(y_u50 - 0.5 * (y_u05 + y_u10))

        # Normalized 2D curve distance to chord from (0, 0) to (1, -1) in drop-fraction space
        x_n = u_obs
        y_n = (y - soh_init) / max(abs(total_drop), 1e-6)
        # Signed distance above chord (positive = stays higher early then accelerates late)
        # Chord line: y_chord(x) = -x (if soh_end < soh_init) else +x
        slope_sign = -1.0 if soh_end <= soh_init else 1.0
        dist_perp = (y_n - slope_sign * x_n) / math.sqrt(2.0)
        # Focus interior 5%..95% to avoid boundary noise
        interior = (x_n >= 0.05) & (x_n <= 0.95)
        if np.any(interior):
            sub_idx = np.where(interior)[0]
            k_pos = sub_idx[int(np.argmax(np.abs(dist_perp[sub_idx])))]
            knee_cycle = int(cyc[k_pos])
            knee_frac = float(x_n[k_pos])
            knee_dist = float(dist_perp[k_pos])
        else:
            knee_cycle, knee_frac, knee_dist = np.nan, np.nan, np.nan
    else:
        concavity_mid, knee_cycle, knee_frac, knee_dist = np.nan, np.nan, np.nan, np.nan

    # Non-monotonicity / local capacity recovery on consecutive valid V10 SOH values
    if y.size >= 2:
        dy = np.diff(y)
        n_rec_05 = int(np.sum(dy > 0.005))
        n_rec_10 = int(np.sum(dy > 0.010))
        max_rec = float(np.max(dy))
        frac_pos = float(np.mean(dy > 0.0))
    else:
        n_rec_05, n_rec_10, max_rec, frac_pos = 0, 0, 0.0, 0.0

    raw_valid_idx = np.where(np.isfinite(raw_q_row))[0]
    raw_q_init = float(raw_q_row[raw_valid_idx[0]]) if raw_valid_idx.size > 0 else float("nan")
    raw_q_end = float(raw_q_row[raw_valid_idx[-1]]) if raw_valid_idx.size > 0 else float("nan")

    return {
        "n_valid_soh_cycles": int(idx.size),
        "first_valid_cycle": first_c,
        "last_valid_cycle": last_c,
        "obs_span_cycles": span,
        "valid_coverage_ratio": float(idx.size / span),
        "soh_init": soh_init,
        "soh_c10": val_at(10),
        "soh_c25": val_at(25),
        "soh_c50": val_at(50),
        "soh_c100": val_at(100),
        "soh_c500": val_at(500),
        "soh_c1000": val_at(1000),
        "soh_end": soh_end,
        "raw_q_init_ah": raw_q_init,
        "raw_q_c100_ah": raw_at(100),
        "raw_q_end_ah": raw_q_end,
        "raw_vs_v10_soh_mae": raw_mae,
        "raw_vs_v10_soh_max_abs_diff": raw_maxd,
        "total_drop_soh": total_drop,
        "mean_drop_per_100c": mean_drop_100,
        "concavity_mid": concavity_mid,
        "knee_cycle_est": knee_cycle,
        "knee_frac_span": knee_frac,
        "knee_chord_dist": knee_dist,
        "n_recovery_gt_0p005": n_rec_05,
        "n_recovery_gt_0p01": n_rec_10,
        "max_single_step_recovery": max_rec,
        "frac_positive_steps": frac_pos,
    }


def compute_variance_collapse_for_indices(
    indices: np.ndarray,
    soh_all: np.ndarray,
    val_all: np.ndarray,
    eol_all: np.ndarray,
    rc_all: np.ndarray,
) -> Dict[str, Any]:
    """Compute real-cycle vs true-EOL-normalized cross-cell variance collapse rate.

    Strictly uses non-right-censored (true-EOL) cells with >= 2 valid observations.
    Interpolates each cell ONLY within its observed [first_valid, last_valid] span (zero extrapolation).
    """
    true_idx = np.array([i for i in indices if not bool(rc_all[i])], dtype=np.int64)
    n_true = int(true_idx.size)
    if n_true < 5:
        return {
            "n_true_eol_for_var": n_true,
            "var_raw_active50": np.nan,
            "var_raw_obs_weighted": np.nan,
            "var_eol_norm_u05_100": np.nan,
            "collapse_pct_raw_active50": np.nan,
            "collapse_pct_raw_weighted": np.nan,
            "var_aligned_active50": np.nan,
            "var_aligned_obs_weighted": np.nan,
            "var_aligned_eol_norm": np.nan,
            "collapse_pct_aligned_active50": np.nan,
            "collapse_pct_aligned_weighted": np.nan,
            "u_grid": np.linspace(0.05, 1.00, 96),
            "c_grid": np.array([], dtype=np.int32),
            "mat_c_raw": None,
            "mat_u_raw": None,
            "mat_c_aligned": None,
            "mat_u_aligned": None,
            "var_note": f"skipped: n_true_eol={n_true} < 5 (heavy right-censoring)" if n_true < 5 else "ok",
        }

    max_eol = int(np.max(eol_all[true_idx]))
    c_grid = np.arange(1, min(max_eol, MAX_CYCLES) + 1, dtype=np.int32)
    u_grid = np.linspace(0.05, 1.00, 96, dtype=np.float64)

    mat_c = np.full((n_true, c_grid.size), np.nan, dtype=np.float64)
    mat_u = np.full((n_true, u_grid.size), np.nan, dtype=np.float64)
    soh_inits = np.full((n_true,), np.nan, dtype=np.float64)

    for k, ci in enumerate(true_idx):
        obs_slots = np.where(val_all[ci])[0]
        if obs_slots.size < 2:
            continue
        cyc = (obs_slots + 1).astype(np.float64)
        y = soh_all[ci, obs_slots].astype(np.float64)
        soh_inits[k] = y[0]
        eol_c = float(eol_all[ci])

        # Real cycle interpolation strictly within [cyc[0], cyc[-1]]
        in_c = (c_grid >= cyc[0]) & (c_grid <= cyc[-1])
        mat_c[k, in_c] = np.interp(c_grid[in_c], cyc, y)

        # True-EOL normalized interpolation u = cyc / eol_c strictly within [u_obs[0], u_obs[-1]]
        u_obs = cyc / max(eol_c, 1.0)
        in_u = (u_grid >= u_obs[0]) & (u_grid <= u_obs[-1])
        mat_u[k, in_u] = np.interp(u_grid[in_u], u_obs, y)

    mat_c_aln = mat_c - soh_inits[:, None]
    mat_u_aln = mat_u - soh_inits[:, None]

    def _summarize_pair(mc: np.ndarray, mu: np.ndarray) -> Tuple[float, float, float, float, float]:
        cnt_c = np.sum(np.isfinite(mc), axis=0)
        # Skip first 9 cycles (c < 10) where initial heterogeneity has zero degradation span; keep c >= 10
        eligible = (c_grid >= 10) & (cnt_c >= 5)
        if not np.any(eligible):
            eligible = cnt_c >= 5
        var_c = np.full((c_grid.size,), np.nan, dtype=np.float64)
        for j in np.where(eligible)[0]:
            vals = mc[:, j]
            var_c[j] = float(np.var(vals[np.isfinite(vals)], ddof=1))

        active50 = eligible & (cnt_c >= max(5, int(math.ceil(0.5 * n_true))))
        v_active50 = float(np.nanmean(var_c[active50])) if np.any(active50) else float("nan")
        if np.any(eligible):
            w = cnt_c[eligible].astype(np.float64)
            v_weighted = float(np.sum(var_c[eligible] * w) / np.sum(w))
        else:
            v_weighted = float("nan")

        cnt_u = np.sum(np.isfinite(mu), axis=0)
        el_u = cnt_u >= max(5, int(math.ceil(0.5 * n_true)))
        var_u = np.full((u_grid.size,), np.nan, dtype=np.float64)
        for j in np.where(el_u)[0]:
            vals = mu[:, j]
            var_u[j] = float(np.var(vals[np.isfinite(vals)], ddof=1))
        v_eol = float(np.nanmean(var_u[el_u])) if np.any(el_u) else float("nan")

        col_a50 = (1.0 - v_eol / v_active50) * 100.0 if (np.isfinite(v_eol) and np.isfinite(v_active50) and v_active50 > 1e-12) else np.nan
        col_w = (1.0 - v_eol / v_weighted) * 100.0 if (np.isfinite(v_eol) and np.isfinite(v_weighted) and v_weighted > 1e-12) else np.nan
        return v_active50, v_weighted, v_eol, col_a50, col_w

    va50, vw, veol, ca50, cw = _summarize_pair(mat_c, mat_u)
    aa50, aw, aeol, cal_a50, cal_w = _summarize_pair(mat_c_aln, mat_u_aln)

    return {
        "n_true_eol_for_var": n_true,
        "var_raw_active50": va50,
        "var_raw_obs_weighted": vw,
        "var_eol_norm_u05_100": veol,
        "collapse_pct_raw_active50": ca50,
        "collapse_pct_raw_weighted": cw,
        "var_aligned_active50": aa50,
        "var_aligned_obs_weighted": aw,
        "var_aligned_eol_norm": aeol,
        "collapse_pct_aligned_active50": cal_a50,
        "collapse_pct_aligned_weighted": cal_w,
        "u_grid": u_grid,
        "c_grid": c_grid,
        "mat_c_raw": mat_c,
        "mat_u_raw": mat_u,
        "mat_c_aligned": mat_c_aln,
        "mat_u_aligned": mat_u_aln,
        "var_note": "ok",
    }


def build_group_shape_row(
    group_type: str,
    group_name: str,
    inv_train: pd.DataFrame,
    indices: np.ndarray,
    soh_all: np.ndarray,
    val_all: np.ndarray,
    eol_all: np.ndarray,
    rc_all: np.ndarray,
) -> Dict[str, Any]:
    sub = inv_train.iloc[indices]
    vc = compute_variance_collapse_for_indices(indices, soh_all, val_all, eol_all, rc_all)
    true_sub = sub[~sub["right_censored"]]
    return {
        "group_type": group_type,
        "group_name": group_name,
        "n_cells": int(len(sub)),
        "n_true_eol": int((~sub["right_censored"]).sum()),
        "n_right_censored": int(sub["right_censored"].sum()),
        "eol_median": float(sub["eol_cycle_number"].median()),
        "eol_iqr": float(sub["eol_cycle_number"].quantile(0.75) - sub["eol_cycle_number"].quantile(0.25)),
        "true_eol_median": float(true_sub["eol_cycle_number"].median()) if len(true_sub) > 0 else np.nan,
        "obs_len_median": float(sub["n_valid_soh_cycles"].median()),
        "total_drop_median": float(sub["total_drop_soh"].median()),
        "concavity_mid_median": float(sub["concavity_mid"].median()),
        "concavity_mid_iqr": float(sub["concavity_mid"].quantile(0.75) - sub["concavity_mid"].quantile(0.25)),
        "knee_frac_median": float(sub["knee_frac_span"].median()),
        "pct_cells_recovery_gt_0p005": float((sub["n_recovery_gt_0p005"] > 0).mean() * 100.0),
        "max_recovery_p90": float(sub["max_single_step_recovery"].quantile(0.90)),
        "n_true_eol_for_var": vc["n_true_eol_for_var"],
        "var_raw_active50": vc["var_raw_active50"],
        "var_raw_obs_weighted": vc["var_raw_obs_weighted"],
        "var_eol_norm_u05_100": vc["var_eol_norm_u05_100"],
        "collapse_pct_raw_active50": vc["collapse_pct_raw_active50"],
        "collapse_pct_raw_weighted": vc["collapse_pct_raw_weighted"],
        "var_aligned_active50": vc["var_aligned_active50"],
        "var_aligned_obs_weighted": vc["var_aligned_obs_weighted"],
        "var_aligned_eol_norm": vc["var_aligned_eol_norm"],
        "collapse_pct_aligned_active50": vc["collapse_pct_aligned_active50"],
        "collapse_pct_aligned_weighted": vc["collapse_pct_aligned_weighted"],
        "var_note": vc["var_note"],
    }


def compute_horizon_support(
    inv_train: pd.DataFrame,
    soh_tr: np.ndarray,
    val_tr: np.ndarray,
    rc_tr: np.ndarray,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    scopes = [("ALL_TRAIN", np.arange(len(inv_train)))]
    for ds in DATASET_ORDER:
        idx = np.where(inv_train["dataset"].to_numpy() == ds)[0]
        scopes.append((ds, idx))

    for scope_name, idx in scopes:
        n_tot = int(len(idx))
        for cyc in HORIZON_MILESTONES:
            sl = cyc - 1
            m = val_tr[idx, sl]
            n_val = int(m.sum())
            n_true_val = int((m & (~rc_tr[idx])).sum())
            n_rc_val = int((m & rc_tr[idx]).sum())
            if n_val > 0:
                vals = soh_tr[idx[m], sl].astype(np.float64)
                p10, p25, p50, p75, p90 = np.percentile(vals, [10, 25, 50, 75, 90])
                mean_v = float(np.mean(vals))
                std_v = float(np.std(vals, ddof=1)) if n_val >= 2 else 0.0
                iqr_v = float(p75 - p25)
            else:
                p10 = p25 = p50 = p75 = p90 = iqr_v = mean_v = std_v = np.nan
            rows.append(
                {
                    "scope": scope_name,
                    "cycle": int(cyc),
                    "n_valid": n_val,
                    "n_true_eol_valid": n_true_val,
                    "n_censored_valid": n_rc_val,
                    "pct_of_scope": float(n_val / max(n_tot, 1) * 100.0),
                    "soh_p10": float(p10),
                    "soh_p25": float(p25),
                    "soh_median": float(p50),
                    "soh_p75": float(p75),
                    "soh_p90": float(p90),
                    "soh_iqr": float(iqr_v),
                    "soh_mean": float(mean_v),
                    "soh_std": float(std_v),
                }
            )
    return pd.DataFrame(rows)


def generate_small_multiples_atlas(
    inv_train: pd.DataFrame,
    soh_tr: np.ndarray,
    val_tr: np.ndarray,
    raw_q_tr: np.ndarray,
) -> pd.DataFrame:
    """Plot ALL 578 train cells in 20 dataset-faceted 6x6 Small Multiples grid pages."""
    atlas_rows: List[Dict[str, Any]] = []
    page_counter = 0
    total_plotted = 0
    rows_per_page, cols_per_page = 6, 6
    per_page = rows_per_page * cols_per_page

    for ds in DATASET_ORDER:
        sub_idx = np.where(inv_train["dataset"].to_numpy() == ds)[0]
        # Sort within dataset by EOL ascending for clean visual progression
        sub_idx = sub_idx[np.argsort(inv_train.iloc[sub_idx]["eol_cycle_number"].to_numpy())]
        n_ds = len(sub_idx)
        n_pages = int(math.ceil(n_ds / per_page))

        for p_i in range(n_pages):
            page_counter += 1
            chunk = sub_idx[p_i * per_page : (p_i + 1) * per_page]
            fig_name = f"atlas_{page_counter:02d}_{ds}_p{p_i + 1}.png"
            fig, axes = plt.subplots(rows_per_page, cols_per_page, figsize=(15.5, 12.0), sharey=True)
            axes_flat = axes.ravel()

            for slot_idx in range(per_page):
                ax = axes_flat[slot_idx]
                if slot_idx >= len(chunk):
                    ax.axis("off")
                    continue

                ci = int(chunk[slot_idx])
                row = inv_train.iloc[ci]
                obs = np.where(val_tr[ci])[0]
                cyc = obs + 1
                y_soh = soh_tr[ci, obs]

                # Raw capacity / q_label overlay (unfiltered non-negative finite raw observations)
                raw_norm = raw_q_tr[ci] / max(float(row["q_label_ah"]), 1e-12)
                raw_ok = np.where(np.isfinite(raw_norm) & (raw_norm > 0.30) & (raw_norm < 1.35))[0]
                if raw_ok.size > 0:
                    ax.plot(raw_ok + 1, raw_norm[raw_ok], color="#b0b0b0", lw=0.7, alpha=0.65, label="Raw Q/Q_lbl")

                is_rc = bool(row["right_censored"])
                color = "#d95f02" if is_rc else "#1f77b4"
                ls = "--" if is_rc else "-"
                ax.plot(cyc, y_soh, color=color, ls=ls, lw=1.25)
                ax.axhline(0.80, color="#666666", ls=":", lw=0.7, alpha=0.8)

                ax.set_ylim(0.62, 1.13)
                x_hi = max(int(row["last_valid_cycle"]) * 1.05, 50)
                ax.set_xlim(0, x_hi)

                short_fn = str(row["file_name"]).replace(".pkl", "")
                if len(short_fn) > 23:
                    short_fn = short_fn[:10] + ".." + short_fn[-11:]
                tag = "RC" if is_rc else "EOL"
                ax.set_title(
                    f"{short_fn}\n{tag}={int(row['eol_cycle_number'])} | c={int(row['aging_condition_id'])}",
                    fontsize=6.8,
                    pad=2.0,
                )
                ax.tick_params(labelsize=6.5)
                ax.grid(alpha=0.2, lw=0.4)

                atlas_rows.append(
                    {
                        "atlas_file": fig_name,
                        "page_num": page_counter,
                        "grid_row": slot_idx // cols_per_page + 1,
                        "grid_col": slot_idx % cols_per_page + 1,
                        "train_cell_idx": ci,
                        "file_name": str(row["file_name"]),
                        "dataset": ds,
                        "aging_condition_id": int(row["aging_condition_id"]),
                        "eol_cycle_number": int(row["eol_cycle_number"]),
                        "right_censored": is_rc,
                    }
                )
                total_plotted += 1

            fig.suptitle(
                f"Train Trajectory Atlas [{page_counter:02d}] — {ds} (Page {p_i + 1}/{n_pages}, {len(chunk)}/{n_ds} cells)\n"
                "Solid blue = True EOL (V10 SOH) | Dashed orange = Right-Censored (V10 SOH) | Gray = Raw Q_dis/Q_label | Dotted = 0.80",
                fontsize=10.5,
                y=0.992,
            )
            fig.text(0.5, 0.008, "Cycle number (c)", ha="center", fontsize=9.5)
            fig.text(0.008, 0.5, "SOH (Q / Q_label)", va="center", rotation="vertical", fontsize=9.5)
            fig.tight_layout(rect=[0.018, 0.02, 0.995, 0.955])
            fig.savefig(FIG_DIR / fig_name, dpi=145)
            plt.close(fig)

    assert total_plotted == len(inv_train), f"Atlas must cover all {len(inv_train)} train cells, got {total_plotted}"
    print(f"[ATLAS] Saved {page_counter} Small Multiples PNGs covering {total_plotted}/{len(inv_train)} train cells.")
    return pd.DataFrame(atlas_rows)


def plot_macro_figures(
    inv_train: pd.DataFrame,
    horizon_df: pd.DataFrame,
    soh_tr: np.ndarray,
    val_tr: np.ndarray,
    rc_tr: np.ndarray,
) -> None:
    # Fig 01: All 578 train curves overview
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.5), sharey=True)
    for ds in DATASET_ORDER:
        sub_idx = np.where(inv_train["dataset"].to_numpy() == ds)[0]
        c = DATASET_COLORS[ds]
        for k_pos, ci in enumerate(sub_idx):
            obs = np.where(val_tr[ci])[0]
            ax1.plot(obs + 1, soh_tr[ci, obs], color=c, lw=0.65, alpha=0.45, label=f"{ds} (n={len(sub_idx)})" if k_pos == 0 else None)
    ax1.axhline(0.80, color="k", ls=":", lw=1.0)
    ax1.set_xlim(0, 3200)
    ax1.set_ylim(0.62, 1.12)
    ax1.set_xlabel("Real cycle number (c)")
    ax1.set_ylabel("V10 SOH (Q / Q_label)")
    ax1.set_title("(a) All 578 Train Cells Colored by Dataset (truncated at c=3200 for readability)")
    ax1.legend(loc="upper right", ncol=2, frameon=True, fontsize=7.5)
    ax1.grid(alpha=0.25)

    for is_rc, col, lbl, lw in [
        (False, "#1f77b4", f"True EOL (n={int((~rc_tr).sum())})", 0.65),
        (True, "#d95f02", f"Right-Censored (n={int(rc_tr.sum())})", 0.85),
    ]:
        sub_idx = np.where(rc_tr == is_rc)[0]
        for k_pos, ci in enumerate(sub_idx):
            obs = np.where(val_tr[ci])[0]
            ax2.plot(obs + 1, soh_tr[ci, obs], color=col, lw=lw, alpha=0.42 if not is_rc else 0.55, label=lbl if k_pos == 0 else None)
    ax2.axhline(0.80, color="k", ls=":", lw=1.0)
    ax2.set_xlim(0, 5000)
    ax2.set_xlabel("Real cycle number (c, full 1..5000)")
    ax2.set_title("(b) True EOL vs Right-Censored Train Trajectories")
    ax2.legend(loc="upper right", frameon=True)
    ax2.grid(alpha=0.25)
    fig.suptitle("Phase D1 Macro Overview: Certified V10 Train Trajectories (n=578)", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig01_all_train_overview.png")
    plt.close(fig)

    # Fig 02: 10-dataset 2x5 facet grid with median & IQR
    fig, axes = plt.subplots(2, 5, figsize=(16.0, 7.2), sharey=True)
    for ax, ds in zip(axes.ravel(), DATASET_ORDER):
        sub_idx = np.where(inv_train["dataset"].to_numpy() == ds)[0]
        n_te = int((~rc_tr[sub_idx]).sum())
        n_rc = int(rc_tr[sub_idx].sum())
        max_c = int(inv_train.iloc[sub_idx]["last_valid_cycle"].max())
        for ci in sub_idx:
            obs = np.where(val_tr[ci])[0]
            col = "#d95f02" if rc_tr[ci] else DATASET_COLORS[ds]
            ls = "--" if rc_tr[ci] else "-"
            ax.plot(obs + 1, soh_tr[ci, obs], color=col, ls=ls, lw=0.75, alpha=0.38)
        # Overlay dataset median + p25-75 where >= 3 cells valid
        c_eval = np.arange(1, min(max_c, MAX_CYCLES) + 1)
        sub_mat = soh_tr[sub_idx, : c_eval.size].copy()
        sub_mat[~val_tr[sub_idx, : c_eval.size]] = np.nan
        cnt = np.sum(np.isfinite(sub_mat), axis=0)
        ok = cnt >= min(3, len(sub_idx))
        if np.any(ok):
            p25 = np.nanpercentile(sub_mat[:, ok], 25, axis=0)
            p50 = np.nanpercentile(sub_mat[:, ok], 50, axis=0)
            p75 = np.nanpercentile(sub_mat[:, ok], 75, axis=0)
            ax.fill_between(c_eval[ok], p25, p75, color="black", alpha=0.14)
            ax.plot(c_eval[ok], p50, color="black", lw=1.6, label="Median")
        ax.axhline(0.80, color="gray", ls=":", lw=0.8)
        ax.set_ylim(0.62, 1.13)
        ax.set_xlim(0, max(max_c * 1.03, 50))
        ax.set_title(f"{ds} (n={len(sub_idx)}: EOL={n_te}, RC={n_rc})", fontsize=9)
        ax.grid(alpha=0.22)
    fig.suptitle("Degradation Trajectory Families Across All 10 Datasets (Train n=578; Solid=True EOL, Dashed=Right-Censored, Black=Median & IQR)", y=0.98)
    fig.text(0.5, 0.01, "Real cycle number (c)", ha="center")
    fig.text(0.01, 0.5, "V10 SOH (Q / Q_label)", va="center", rotation="vertical")
    fig.tight_layout(rect=[0.02, 0.025, 0.995, 0.94])
    fig.savefig(FIG_DIR / "fig02_by_dataset_10panel.png")
    plt.close(fig)

    # Fig 03: Chemistry families + representative multi-cell aging conditions
    fig, axes = plt.subplots(2, 4, figsize=(16.0, 7.2), sharey=True)
    for ax, ch in zip(axes[0], CHEM_ORDER):
        sub_idx = np.where(inv_train["chemistry_family"].to_numpy() == ch)[0]
        for ci in sub_idx:
            obs = np.where(val_tr[ci])[0]
            col = "#d95f02" if rc_tr[ci] else CHEM_COLORS[ch]
            ax.plot(obs + 1, soh_tr[ci, obs], color=col, lw=0.7, alpha=0.38 if len(sub_idx) > 10 else 0.75)
        ax.axhline(0.80, color="k", ls=":", lw=0.8)
        ax.set_xlim(0, min(3500, int(inv_train.iloc[sub_idx]["last_valid_cycle"].max()) + 50))
        ax.set_ylim(0.62, 1.13)
        ax.set_title(f"Chemistry: {ch} (n={len(sub_idx)}, EOL={int((~rc_tr[sub_idx]).sum())})")
        ax.grid(alpha=0.22)

    cond_panels = [
        ("RWTH c=124 (n=48, 100% True EOL)", (inv_train["dataset"] == "RWTH") & (inv_train["aging_condition_id"] == 124), False),
        ("Tongji c=129 (n=26, NCA/NCM 45C)", (inv_train["dataset"] == "Tongji") & (inv_train["aging_condition_id"] == 129), False),
        ("Tongji c=132 (n=24, NCA/NCM 25C)", (inv_train["dataset"] == "Tongji") & (inv_train["aging_condition_id"] == 132), False),
        ("MICH c=120/121/122 (n=30, 3 conditions)", inv_train["dataset"] == "MICH", True),
    ]
    mich_cols = {120: "#1f77b4", 121: "#2ca02c", 122: "#d62728"}
    for ax, (title, mask_s, split_by_cond) in zip(axes[1], cond_panels):
        sub_idx = np.where(mask_s.to_numpy())[0]
        seen_c = set()
        for ci in sub_idx:
            obs = np.where(val_tr[ci])[0]
            cid = int(inv_train.iloc[ci]["aging_condition_id"])
            col = mich_cols.get(cid, "#1f77b4") if split_by_cond else "#1f77b4"
            lbl = f"c={cid}" if (split_by_cond and cid not in seen_c) else None
            seen_c.add(cid)
            ax.plot(obs + 1, soh_tr[ci, obs], color=col, lw=0.85, alpha=0.55, label=lbl)
        if split_by_cond:
            ax.legend(loc="lower left", fontsize=7.5, frameon=True)
        ax.axhline(0.80, color="k", ls=":", lw=0.8)
        ax.set_xlim(0, int(inv_train.iloc[sub_idx]["last_valid_cycle"].max()) + 30)
        ax.set_ylim(0.62, 1.13)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Real cycle (c)")
        ax.grid(alpha=0.22)

    fig.suptitle("Trajectory Families by Chemistry Family (Top) and Fixed Aging-Condition Groups (Bottom)", y=0.98)
    fig.text(0.01, 0.5, "V10 SOH (Q / Q_label)", va="center", rotation="vertical")
    fig.tight_layout(rect=[0.02, 0.015, 0.995, 0.94])
    fig.savefig(FIG_DIR / "fig03_by_chemistry_and_condition.png")
    plt.close(fig)

    # Fig 04: EOL & Observed Length Distributions
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14.0, 9.0))
    eol_te = inv_train.loc[~inv_train["right_censored"], "eol_cycle_number"].to_numpy()
    eol_rc = inv_train.loc[inv_train["right_censored"], "eol_cycle_number"].to_numpy()
    bins = np.linspace(0, 3200, 33)
    ax1.hist([np.clip(eol_te, 0, 3200), np.clip(eol_rc, 0, 3200)], bins=bins, stacked=True,
             color=["#1f77b4", "#d95f02"], label=[f"True EOL (n={len(eol_te)})", f"Right-Censored (n={len(eol_rc)})"], alpha=0.85)
    ax1.set_title("(a) EOL / Censoring Cycle Distribution (clipped at 3200+ for display)")
    ax1.set_xlabel("EOL or Last Observed Cycle")
    ax1.set_ylabel("Cell count")
    ax1.legend()
    ax1.grid(alpha=0.25)

    obs_te = inv_train.loc[~inv_train["right_censored"], "n_valid_soh_cycles"].to_numpy()
    obs_rc = inv_train.loc[inv_train["right_censored"], "n_valid_soh_cycles"].to_numpy()
    ax2.hist([np.clip(obs_te, 0, 3200), np.clip(obs_rc, 0, 3200)], bins=bins, stacked=True,
             color=["#2ca02c", "#ff7f0e"], label=["True EOL valid cycles", "Right-Censored valid cycles"], alpha=0.85)
    ax2.set_title("(b) Actual Observed Valid Cycle Count Distribution")
    ax2.set_xlabel("Number of valid SOH cycles")
    ax2.set_ylabel("Cell count")
    ax2.legend()
    ax2.grid(alpha=0.25)

    y_pos = np.arange(len(DATASET_ORDER))
    for i, ds in enumerate(DATASET_ORDER):
        sub = inv_train[inv_train["dataset"] == ds]
        te_v = sub.loc[~sub["right_censored"], "eol_cycle_number"].to_numpy()
        rc_v = sub.loc[sub["right_censored"], "eol_cycle_number"].to_numpy()
        rng = np.random.default_rng(100 + i)
        if te_v.size > 0:
            ax3.scatter(te_v, i + rng.uniform(-0.18, 0.18, size=te_v.size), s=12, color="#1f77b4", alpha=0.65,
                        label="True EOL" if i == 0 else None)
        if rc_v.size > 0:
            ax3.scatter(rc_v, i + rng.uniform(-0.18, 0.18, size=rc_v.size), s=14, marker="^", color="#d95f02", alpha=0.75,
                        label="Right-Censored" if i == 1 else None)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(DATASET_ORDER)
    ax3.set_xscale("log")
    ax3.set_xlabel("EOL or Censoring Cycle (log scale)")
    ax3.set_title("(c) Per-Dataset EOL vs Right-Censoring Span")
    ax3.legend(loc="lower right")
    ax3.grid(alpha=0.25, which="both")

    rc_pct = [inv_train.loc[inv_train["dataset"] == ds, "right_censored"].mean() * 100.0 for ds in DATASET_ORDER]
    med_obs = [inv_train.loc[inv_train["dataset"] == ds, "n_valid_soh_cycles"].median() for ds in DATASET_ORDER]
    ax4_top = ax4.twiny()
    ax4.barh(y_pos - 0.16, med_obs, height=0.35, color="#2ca02c", alpha=0.8, label="Median valid cycles (bottom)")
    ax4_top.plot(rc_pct, y_pos + 0.14, "o-", color="#d95f02", lw=1.6, label="Right-censored % (top)")
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(DATASET_ORDER)
    ax4_top.set_xlim(-5, 108)
    ax4.set_xlabel("Median Valid Cycle Count")
    ax4_top.set_xlabel("Right-Censored Rate (%)", color="#d95f02")
    ax4.set_title("(d) Observed Cycle Length vs Right-Censoring Rate", pad=12)
    ax4.legend(loc="lower right", fontsize=7.5)
    ax4_top.legend(loc="center right", fontsize=7.5)
    ax4.grid(alpha=0.25)
    fig.suptitle("EOL, Observed Length, and Right-Censoring Structure Across Train Dataset (n=578)", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig04_eol_and_obs_length_dist.png")
    plt.close(fig)

    # Fig 05: Horizon Support & Quantile Bands
    all_h = horizon_df[horizon_df["scope"] == "ALL_TRAIN"]
    # Dense cycle support from raw arrays up to 2500
    cs = np.arange(1, 2501)
    mat = soh_tr[:, :2500].copy()
    mat[~val_tr[:, :2500]] = np.nan
    n_tot_c = np.sum(np.isfinite(mat), axis=0)
    n_te_c = np.sum(np.isfinite(mat[~rc_tr]), axis=0)
    n_rc_c = np.sum(np.isfinite(mat[rc_tr]), axis=0)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 8.0), sharex=True)
    ax1.fill_between(cs, 0, n_tot_c, color="#1f77b4", alpha=0.18)
    ax1.plot(cs, n_tot_c, color="#1f77b4", lw=1.8, label="Total valid train cells")
    ax1.plot(cs, n_te_c, color="#2ca02c", lw=1.5, ls="-", label="True-EOL cells still valid")
    ax1.plot(cs, n_rc_c, color="#d95f02", lw=1.5, ls="--", label="Right-censored cells still valid")
    for h_mark in [100, 500, 1000, 1500, 2000]:
        nv = int(n_tot_c[h_mark - 1])
        nte = int(n_te_c[h_mark - 1])
        ax1.axvline(h_mark, color="gray", ls=":", lw=0.9)
        y_txt = nv - 85 if nv > 500 else min(nv + 35, 540)
        ax1.annotate(f"c={h_mark}\nn={nv} (EOL:{nte})", xy=(h_mark, nv), xytext=(h_mark + 25, y_txt),
                     fontsize=7.5, arrowprops=dict(arrowstyle="->", lw=0.6, color="gray"))
    ax1.set_ylabel("Valid Train Cell Count")
    ax1.set_title("(a) Cycle-by-Cycle Sample Support & Censoring Composition (Train n=578)")
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.25)

    p10 = np.nanpercentile(mat, 10, axis=0)
    p25 = np.nanpercentile(mat, 25, axis=0)
    p50 = np.nanpercentile(mat, 50, axis=0)
    p75 = np.nanpercentile(mat, 75, axis=0)
    p90 = np.nanpercentile(mat, 90, axis=0)
    ax2.fill_between(cs, p10, p90, color="#1f77b4", alpha=0.15, label="p10 - p90")
    ax2.fill_between(cs, p25, p75, color="#1f77b4", alpha=0.32, label="IQR (p25 - p75)")
    ax2.plot(cs, p50, color="#0d3b66", lw=2.0, label="Median SOH")
    low_sup = np.where(n_tot_c < 50)[0]
    if low_sup.size > 0:
        ax2.axvspan(cs[low_sup[0]], 2500, color="#d95f02", alpha=0.08, label="Low support / survivor bias zone (n < 50)")
    ax2.axhline(0.80, color="k", ls=":", lw=0.9)
    ax2.set_xlim(1, 2500)
    ax2.set_ylim(0.75, 1.07)
    ax2.set_xlabel("Real cycle number (c)")
    ax2.set_ylabel("V10 SOH (Q / Q_label)")
    ax2.set_title("(b) Global SOH Quantile Bands vs Cycle (note survival/censoring inflection beyond c~700 where short-lived true-EOL cells drop out)")
    ax2.legend(loc="lower left")
    ax2.grid(alpha=0.25)
    fig.suptitle("Horizon Sample Support and Survival Quantile Structure (Train n=578)", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig05_horizon_support_and_quantiles.png")
    plt.close(fig)


def plot_morphology_and_collapse(
    inv_train: pd.DataFrame,
    shape_df: pd.DataFrame,
    soh_tr: np.ndarray,
    val_tr: np.ndarray,
    eol_tr: np.ndarray,
    rc_tr: np.ndarray,
) -> None:
    # Fig 06: Raw Cycle vs True-EOL Normalized & Initial-Aligned (True-EOL cells n=477 ONLY)
    all_idx = np.arange(len(inv_train))
    vc_global = compute_variance_collapse_for_indices(all_idx, soh_tr, val_tr, eol_tr, rc_tr)
    true_idx = np.where(~rc_tr)[0]

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14.5, 9.5))
    c_grid = vc_global["c_grid"]
    u_grid = vc_global["u_grid"]
    mc = vc_global["mat_c_raw"]
    mu = vc_global["mat_u_raw"]
    mca = vc_global["mat_c_aligned"]
    mua = vc_global["mat_u_aligned"]

    # Subsample display cap at c=1800 for panel a/c clarity
    c_cap = min(1800, c_grid.size)
    for k, ci in enumerate(true_idx):
        col = DATASET_COLORS[str(inv_train.iloc[ci]["dataset"])]
        ax1.plot(c_grid[:c_cap], mc[k, :c_cap], color=col, lw=0.45, alpha=0.28)
        ax2.plot(u_grid, mu[k], color=col, lw=0.45, alpha=0.28)
        ax3.plot(c_grid[:c_cap], mca[k, :c_cap], color=col, lw=0.45, alpha=0.28)
        ax4.plot(u_grid, mua[k], color=col, lw=0.45, alpha=0.28)

    # Overlay global mean curves where >= 20 cells active
    for ax, xg, mmat in [
        (ax1, c_grid[:c_cap], mc[:, :c_cap]),
        (ax2, u_grid, mu),
        (ax3, c_grid[:c_cap], mca[:, :c_cap]),
        (ax4, u_grid, mua),
    ]:
        ok = np.sum(np.isfinite(mmat), axis=0) >= 20
        ax.plot(xg[ok], np.nanmean(mmat[:, ok], axis=0), color="black", lw=2.0, label="Mean curve")
        ax.grid(alpha=0.22)

    ax1.set_title(
        f"(a) Real Cycle SOH(c) [n={len(true_idx)} True-EOL]\n"
        f"Var_active50={vc_global['var_raw_active50']:.5f}, Var_weighted={vc_global['var_raw_obs_weighted']:.5f}"
    )
    ax1.set_ylabel("V10 SOH")
    ax1.set_ylim(0.72, 1.12)
    ax2.set_title(
        f"(b) True-EOL Normalized SOH(c / EOL)\n"
        f"Var_eol={vc_global['var_eol_norm_u05_100']:.5f} | Collapse={vc_global['collapse_pct_raw_active50']:.1f}% (a50) / {vc_global['collapse_pct_raw_weighted']:.1f}% (w)"
    )
    ax2.set_ylim(0.72, 1.12)

    ax3.set_title(
        f"(c) Initial-Aligned Real Cycle: SOH(c) - SOH_init\n"
        f"Var_active50={vc_global['var_aligned_active50']:.5f}, Var_weighted={vc_global['var_aligned_obs_weighted']:.5f}"
    )
    ax3.set_xlabel("Real cycle number (c)")
    ax3.set_ylabel("Delta SOH from cycle 1")
    ax3.set_ylim(-0.30, 0.06)

    ax4.set_title(
        f"(d) Initial-Aligned EOL-Normalized: SOH(c/EOL) - SOH_init\n"
        f"Var_eol={vc_global['var_aligned_eol_norm']:.5f} | Collapse={vc_global['collapse_pct_aligned_active50']:.1f}% (a50) / {vc_global['collapse_pct_aligned_weighted']:.1f}% (w)"
    )
    ax4.set_xlabel("Normalized lifetime fraction u = c / EOL (OFFLINE DESCRIPTIVE ONLY)")
    ax4.set_ylim(-0.30, 0.06)

    fig.suptitle(
        "Time-Speed Scaling vs Shape Bifurcation (True-EOL Train Cells Only, n=477; EOL Normalization Strictly Offline Descriptive)",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(FIG_DIR / "fig06_raw_vs_eol_normalized_aligned.png")
    plt.close(fig)

    # Fig 07: Within-Condition Demeaned Individual Deviations y_i(c) - group_mean(c)
    cond_rows = shape_df[(shape_df["group_type"] == "condition") & (shape_df["n_true_eol_for_var"] >= 5)].copy()
    cond_rows = cond_rows.sort_values(["n_true_eol", "n_cells"], ascending=False).head(8)

    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.6), sharey=True)
    for ax, (_, crow) in zip(axes.ravel(), cond_rows.iterrows()):
        gname = str(crow["group_name"])
        ds_str, cid_str = gname.split("__c")
        cid = int(cid_str)
        sub_idx = np.where(
            (inv_train["dataset"].to_numpy() == ds_str)
            & (inv_train["aging_condition_id"].to_numpy() == cid)
            & (~rc_tr)
        )[0]
        vc_g = compute_variance_collapse_for_indices(sub_idx, soh_tr, val_tr, eol_tr, rc_tr)
        cg = vc_g["c_grid"]
        mc_g = vc_g["mat_c_raw"]
        cnt = np.sum(np.isfinite(mc_g), axis=0)
        ok = cnt >= max(3, int(math.ceil(0.5 * len(sub_idx))))
        mean_c = np.nanmean(mc_g[:, ok], axis=0)
        dev = mc_g[:, ok] - mean_c[None, :]

        # Color by EOL rank (short=crimson, long=navy)
        eols_sub = eol_tr[sub_idx]
        norm_e = (eols_sub - eols_sub.min()) / max(eols_sub.max() - eols_sub.min(), 1)
        cmap = matplotlib.colormaps["coolwarm_r"]
        for k in range(len(sub_idx)):
            ax.plot(cg[ok], dev[k], color=cmap(float(norm_e[k])), lw=0.9, alpha=0.72)
        ax.axhline(0.0, color="black", ls="--", lw=1.0)
        ax.set_ylim(-0.14, 0.14)
        ax.set_title(
            f"{ds_str} cond={cid} (n_EOL={len(sub_idx)})\n"
            f"EOL=[{int(eols_sub.min())}..{int(eols_sub.max())}] | Collapse={crow['collapse_pct_aligned_active50']:.1f}%",
            fontsize=8.5,
        )
        ax.grid(alpha=0.22)

    fig.suptitle(
        "Within-Condition Demeaned Individual Deviations y_i(c) - group_mean(c) (True-EOL cells, >=50% active horizon)\n"
        "Color encodes lifetime within same condition: Red = shorter EOL, Blue = longer EOL; Collapse % = initial-aligned EOL variance reduction",
        y=0.985,
        fontsize=10.5,
    )
    fig.text(0.5, 0.01, "Real cycle number (c)", ha="center")
    fig.text(0.01, 0.5, "Individual deviation y_i(c) - group_mean(c)", va="center", rotation="vertical")
    fig.tight_layout(rect=[0.02, 0.025, 0.995, 0.93])
    fig.savefig(FIG_DIR / "fig07_within_condition_demeaned_deviations.png")
    plt.close(fig)


def plot_early_zoom_and_representatives(
    inv_train: pd.DataFrame,
    b_train: Dict[str, Any],
    soh_tr: np.ndarray,
    val_tr: np.ndarray,
    eol_tr: np.ndarray,
    rc_tr: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Fig 08: Early zoom S = 10, 25, 50, 100
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.5), sharey=True)
    for ax, s_lim in zip(axes.ravel(), [10, 25, 50, 100]):
        cs = np.arange(1, s_lim + 1)
        for ci in range(len(inv_train)):
            m = val_tr[ci, :s_lim]
            if np.any(m):
                ds = str(inv_train.iloc[ci]["dataset"])
                ax.plot(cs[m], soh_tr[ci, :s_lim][m], color=DATASET_COLORS[ds], lw=0.45, alpha=0.22)
        for ds in DATASET_ORDER:
            sub_idx = np.where(inv_train["dataset"].to_numpy() == ds)[0]
            sub_m = soh_tr[sub_idx, :s_lim].copy()
            sub_m[~val_tr[sub_idx, :s_lim]] = np.nan
            ok = np.sum(np.isfinite(sub_m), axis=0) >= min(2, len(sub_idx))
            if np.any(ok):
                ax.plot(cs[ok], np.nanmedian(sub_m[:, ok], axis=0), color=DATASET_COLORS[ds], lw=1.8, label=ds if s_lim == 100 else None)
        ax.set_xlim(1, s_lim)
        ax.set_ylim(0.84, 1.10)
        ax.set_title(f"Early Prefix Zoom: Cycles 1..{s_lim} (bold = dataset median)")
        ax.set_xlabel("Cycle number (c)")
        ax.grid(alpha=0.25)
    axes[1, 1].legend(loc="lower left", ncol=2, fontsize=7.5, frameon=True)
    fig.text(0.01, 0.5, "V10 SOH (Q / Q_label)", va="center", rotation="vertical")
    fig.suptitle("Early-Prefix Trajectory Dispersion at S = 10, 25, 50, 100 (Train n=578)", y=0.98)
    fig.tight_layout(rect=[0.02, 0.01, 0.995, 0.94])
    fig.savefig(FIG_DIR / "fig08_early_zoom_S10_25_50_100.png")
    plt.close(fig)

    R_all = b_train["R"].numpy()          # (578, 100, 2, 2, 101)
    Rm_all = b_train["R_mask"].numpy()    # (578, 100, 2, 101)
    Vseq_all = b_train["V_seq_v3_100"].numpy()      # (578, 98, 24), slots 0..97 -> cycles 3..100
    Vval_all = b_train["V_valid_v3_100"].numpy()    # (578, 98)
    qp_all = b_train["q_prefix"].numpy()            # (578, 100, 8)
    qpv_all = b_train["q_prefix_valid"].numpy()     # (578, 100)
    cyc_m_all = b_train["cycle_valid_mask"].numpy() # (578, 100)
    cond_all = b_train["aging_condition_id"].numpy()
    soc_grid = np.linspace(0.0, 1.0, 101)

    def nearest_valid(mask_vec: np.ndarray, lo: int, hi: int, target: int) -> Optional[int]:
        cands = [c for c in range(lo, hi + 1) if mask_vec[c]]
        return min(cands, key=lambda c: abs(c - target)) if cands else None

    rep_records: List[Dict[str, Any]] = []

    # Fig 09: Representative Short / Mid / Long life cells within MATR, Stanford_2, ISU_ILCC
    rep_datasets = ["MATR", "Stanford_2", "ISU_ILCC"]
    fig9, axes9 = plt.subplots(3, 4, figsize=(16.5, 10.5))
    tier_colors = {"Short (p10)": "#d62728", "Mid (p50)": "#2ca02c", "Long (p90)": "#1f77b4"}

    for r_i, ds in enumerate(rep_datasets):
        cands = []
        for ci in np.where((inv_train["dataset"].to_numpy() == ds) & (~rc_tr))[0]:
            if val_tr[ci, :100].sum() < 80:
                continue
            vm = cyc_m_all[ci] & (Rm_all[ci, :, 1].sum(axis=1) >= 50) & qpv_all[ci]
            c_e = nearest_valid(vm, 0, 4, 2)
            c_l = nearest_valid(vm, 89, 99, 99)
            if c_e is not None and c_l is not None:
                cands.append((int(eol_tr[ci]), int(ci), c_e, c_l))
        cands.sort()
        n_c = len(cands)
        picks = [
            ("Short (p10)", cands[max(0, int(round(0.10 * (n_c - 1))))]),
            ("Mid (p50)", cands[int(round(0.50 * (n_c - 1)))]),
            ("Long (p90)", cands[min(n_c - 1, int(round(0.90 * (n_c - 1))))]),
        ]

        ax_soh, ax_vsoc, ax_ica, ax_vrcss = axes9[r_i]
        x_bins = np.arange(1, 9)
        width = 0.25

        for b_idx, (tier_lbl, (eol_v, ci, c_e, c_l)) in enumerate(picks):
            col = tier_colors[tier_lbl]
            fn = str(inv_train.iloc[ci]["file_name"]).replace(".pkl", "")
            # Col 1: Full SOH
            obs = np.where(val_tr[ci])[0]
            ax_soh.plot(obs + 1, soh_tr[ci, obs], color=col, lw=1.4, label=f"{tier_lbl}: EOL={eol_v} ({fn[-10:]})")

            # Col 2: Discharge V(SOC) at early (dashed) & c~100 (solid) masked by R_mask
            v_e = np.where(Rm_all[ci, c_e, 1], R_all[ci, c_e, 1, 0], np.nan)
            v_l = np.where(Rm_all[ci, c_l, 1], R_all[ci, c_l, 1, 0], np.nan)
            ax_vsoc.plot(soc_grid, v_e, color=col, ls="--", lw=1.0, alpha=0.75)
            ax_vsoc.plot(soc_grid, v_l, color=col, ls="-", lw=1.4, label=f"{tier_lbl.split()[0]} c{c_e+1}/c{c_l+1}")

            # Col 3: Discharge ICA proxy peak height (col 21) over t=3..100
            vm_seq = Vval_all[ci] & np.isfinite(Vseq_all[ci, :, 21])
            t_cyc = np.arange(3, 101)
            if np.any(vm_seq):
                ax_ica.plot(t_cyc[vm_seq], Vseq_all[ci, vm_seq, 21], color=col, lw=1.25, label=f"{tier_lbl.split()[0]} ICA_h")

            # Col 4: VRCSS 8-bin profile at c~100
            qb_l = qp_all[ci, c_l]
            ax_vrcss.bar(x_bins + (b_idx - 1) * width, qb_l, width=width, color=col, alpha=0.82, label=f"{tier_lbl.split()[0]} (c{c_l+1})")

            rep_records.append(
                {
                    "selection_group": "short_mid_long_life",
                    "rule_description": f"Within {ds} true-EOL cells with >=80 valid cycles in 1..100 and valid R/VRCSS near c=3 & c=100, select p10/p50/p90 by EOL",
                    "slot_label": f"{ds}_{tier_lbl}",
                    "pair_id": "",
                    "dataset": ds,
                    "aging_condition_id": int(cond_all[ci]),
                    "train_cell_idx": ci,
                    "file_name": str(inv_train.iloc[ci]["file_name"]),
                    "eol_cycle_number": eol_v,
                    "c_early_used": c_e + 1,
                    "c_late_used": c_l + 1,
                    "soh_c_early": float(soh_tr[ci, c_e]),
                    "soh_c_late": float(soh_tr[ci, c_l]),
                    "early_mae_1_100": np.nan,
                    "eol_ratio": np.nan,
                }
            )

        ax_soh.axhline(0.80, color="k", ls=":", lw=0.8)
        ax_soh.set_title(f"{ds}: Full SOH Curves")
        ax_soh.set_ylabel("V10 SOH")
        ax_soh.legend(loc="lower left", fontsize=6.8)
        ax_soh.grid(alpha=0.22)

        ax_vsoc.set_title(f"{ds}: Discharge V(SOC) (dash=c~3, solid=c~100)")
        ax_vsoc.set_ylabel("Voltage (V)")
        ax_vsoc.legend(loc="lower left", fontsize=6.8)
        ax_vsoc.grid(alpha=0.22)

        ax_ica.set_title(f"{ds}: Discharge ICA Peak Height Proxy (c=3..100)")
        ax_ica.set_ylabel("ICA peak height (proxy)")
        ax_ica.legend(loc="best", fontsize=6.8)
        ax_ica.grid(alpha=0.22)

        ax_vrcss.set_title(f"{ds}: VRCSS 8-Bin Capacity at c~100")
        ax_vrcss.set_ylabel("q_bin / Q_label")
        ax_vrcss.set_xticks(x_bins)
        ax_vrcss.legend(loc="upper right", fontsize=6.8)
        ax_vrcss.grid(alpha=0.22)

        if r_i == 2:
            ax_soh.set_xlabel("Real cycle (c)")
            ax_vsoc.set_xlabel("Relative discharge SOC index (0=high V -> 1=low V)")
            ax_ica.set_xlabel("Prefix cycle (t)")
            ax_vrcss.set_xlabel("VRCSS voltage bin (1=low V .. 8=high V)")

    fig9.suptitle("Representative Short / Mid / Long-Life Cells (Deterministic p10/p50/p90 Rule on True-EOL Train Cells)", y=0.985)
    fig9.tight_layout(rect=[0, 0, 1, 0.955])
    fig9.savefig(FIG_DIR / "fig09_rep_short_mid_long_life.png")
    plt.close(fig9)

    # Fig 10: Early-Similar / Late-Divergent Same-Condition Pairs Overlaid on Same Axes
    qual = []
    for ci in range(len(inv_train)):
        if rc_tr[ci] or val_tr[ci, :100].sum() < 80:
            continue
        vm = cyc_m_all[ci] & (Rm_all[ci, :, 1].sum(axis=1) >= 50) & qpv_all[ci]
        c_e = nearest_valid(vm, 0, 4, 2)
        c_l = nearest_valid(vm, 89, 99, 99)
        if c_e is not None and c_l is not None:
            qual.append((ci, c_e, c_l))

    pair_cands = []
    for a in range(len(qual)):
        i, cei, cli = qual[a]
        for b in range(a + 1, len(qual)):
            j, cej, clj = qual[b]
            if inv_train.iloc[i]["dataset"] != inv_train.iloc[j]["dataset"] or cond_all[i] != cond_all[j]:
                continue
            common = val_tr[i, :100] & val_tr[j, :100]
            if common.sum() < 70:
                continue
            mae = float(np.mean(np.abs(soh_tr[i, :100][common] - soh_tr[j, :100][common])))
            d_end = float(abs(soh_tr[i, cli] - soh_tr[j, clj]))
            if mae < 0.005 and d_end < 0.006:
                ratio = float(max(eol_tr[i], eol_tr[j]) / min(eol_tr[i], eol_tr[j]))
                # Ensure Cell A is longer-lived, Cell B is shorter-lived
                if eol_tr[i] >= eol_tr[j]:
                    pair_cands.append((ratio, str(inv_train.iloc[i]["dataset"]), int(cond_all[i]), mae, d_end, i, cei, cli, j, cej, clj))
                else:
                    pair_cands.append((ratio, str(inv_train.iloc[i]["dataset"]), int(cond_all[i]), mae, d_end, j, cej, clj, i, cei, cli))

    pair_cands.sort(reverse=True)
    selected_pairs = []
    seen_ds = set()
    for pc in pair_cands:
        if pc[1] not in seen_ds:
            seen_ds.add(pc[1])
            selected_pairs.append(pc)
            if len(selected_pairs) == 4:
                break
    assert len(selected_pairs) == 4, f"Expected 4 distinct-dataset same-condition pairs, got {len(selected_pairs)}"

    fig10, axes10 = plt.subplots(4, 4, figsize=(16.5, 13.5))
    overlay_csv_rows: List[Dict[str, Any]] = []
    x_bins = np.arange(1, 9)

    for p_idx, (ratio, ds, cid, mae, d_end, iA, ceA, clA, iB, ceB, clB) in enumerate(selected_pairs):
        ax_full, ax_100, ax_dv, ax_vrc = axes10[p_idx]
        fnA = str(inv_train.iloc[iA]["file_name"]).replace(".pkl", "")
        fnB = str(inv_train.iloc[iB]["file_name"]).replace(".pkl", "")
        eolA, eolB = int(eol_tr[iA]), int(eol_tr[iB])

        # Col 1: Full SOH overlaid
        obsA, obsB = np.where(val_tr[iA])[0], np.where(val_tr[iB])[0]
        ax_full.axvspan(1, 100, color="#eeeeee", alpha=0.8)
        ax_full.plot(obsA + 1, soh_tr[iA, obsA], color="#1f77b4", lw=1.6, label=f"Long EOL={eolA} ({fnA[-10:]})")
        ax_full.plot(obsB + 1, soh_tr[iB, obsB], color="#d62728", lw=1.6, ls="--", label=f"Short EOL={eolB} ({fnB[-10:]})")
        ax_full.axhline(0.80, color="k", ls=":", lw=0.8)
        ax_full.set_title(f"Pair {p_idx+1}: {ds} c={cid} (Ratio={ratio:.2f}x)", fontsize=9)
        ax_full.set_ylabel("V10 SOH")
        ax_full.legend(loc="lower left", fontsize=6.8)
        ax_full.grid(alpha=0.22)

        # Col 2: First 100 cycles SOH overlaid
        mA100, mB100 = val_tr[iA, :100], val_tr[iB, :100]
        c100 = np.arange(1, 101)
        ax_100.plot(c100[mA100], soh_tr[iA, :100][mA100], color="#1f77b4", lw=1.6, label=f"Long (c{clA+1}={soh_tr[iA, clA]:.3f})")
        ax_100.plot(c100[mB100], soh_tr[iB, :100][mB100], color="#d62728", lw=1.6, ls="--", label=f"Short (c{clB+1}={soh_tr[iB, clB]:.3f})")
        ax_100.set_title(f"Early SOH(1..100): MAE={mae:.4f}", fontsize=9)
        ax_100.set_ylim(min(np.min(soh_tr[iA, :100][mA100]), np.min(soh_tr[iB, :100][mB100])) - 0.015,
                        max(np.max(soh_tr[iA, :100][mA100]), np.max(soh_tr[iB, :100][mB100])) + 0.015)
        ax_100.legend(loc="best", fontsize=6.8)
        ax_100.grid(alpha=0.22)

        # Col 3: Overlaid discharge dV(SOC) = V(c~100) - V(c~3), masked strictly by R_mask
        vA_e = np.where(Rm_all[iA, ceA, 1], R_all[iA, ceA, 1, 0], np.nan)
        vA_l = np.where(Rm_all[iA, clA, 1], R_all[iA, clA, 1, 0], np.nan)
        vB_e = np.where(Rm_all[iB, ceB, 1], R_all[iB, ceB, 1, 0], np.nan)
        vB_l = np.where(Rm_all[iB, clB, 1], R_all[iB, clB, 1, 0], np.nan)
        dvA = vA_l - vA_e
        dvB = vB_l - vB_e
        dvAB_100 = vA_l - vB_l

        ax_dv.plot(soc_grid, dvA * 1000.0, color="#1f77b4", lw=1.6, label=f"Long dV(c{clA+1}-c{ceA+1})")
        ax_dv.plot(soc_grid, dvB * 1000.0, color="#d62728", lw=1.6, ls="--", label=f"Short dV(c{clB+1}-c{ceB+1})")
        ax_dv.plot(soc_grid, dvAB_100 * 1000.0, color="#2ca02c", lw=1.1, ls=":", label="V_long(c~100) - V_short(c~100)")
        ax_dv.axhline(0.0, color="gray", lw=0.7)
        ax_dv.set_title("Overlaid Discharge dV(SOC) Shift (mV)", fontsize=9)
        ax_dv.set_ylabel("Delta Voltage (mV)")
        ax_dv.legend(loc="best", fontsize=6.5)
        ax_dv.grid(alpha=0.22)

        # Col 4: Overlaid VRCSS 8-bin capacity at c~100 (bars) + delta q_100 - q_3 (twin axis markers)
        qA_e, qA_l = qp_all[iA, ceA], qp_all[iA, clA]
        qB_e, qB_l = qp_all[iB, ceB], qp_all[iB, clB]
        ax_vrc.bar(x_bins - 0.18, qA_l, width=0.35, color="#1f77b4", alpha=0.80, label="Long q(c~100)")
        ax_vrc.bar(x_bins + 0.18, qB_l, width=0.35, color="#d62728", alpha=0.80, label="Short q(c~100)")
        ax_vrc_t = ax_vrc.twinx()
        ax_vrc_t.plot(x_bins, (qA_l - qA_e) * 1000.0, "o-", color="#0d3b66", ms=3.5, lw=1.1, label="Long dq*1e3")
        ax_vrc_t.plot(x_bins, (qB_l - qB_e) * 1000.0, "s--", color="#7f0000", ms=3.5, lw=1.1, label="Short dq*1e3")
        ax_vrc_t.axhline(0.0, color="gray", lw=0.6, ls=":")
        ax_vrc.set_xticks(x_bins)
        ax_vrc.set_title("Overlaid VRCSS 8-Bin & Early Evolution dq", fontsize=9)
        ax_vrc.set_ylabel("q_bin(c~100) / Q_label")
        ax_vrc_t.set_ylabel("dq (c~100 - c~3) x 1e-3", fontsize=7.5)
        ax_vrc.legend(loc="upper left", fontsize=6.5)
        ax_vrc_t.legend(loc="upper right", fontsize=6.2)
        ax_vrc.grid(alpha=0.22)

        if p_idx == 3:
            ax_full.set_xlabel("Real cycle (c)")
            ax_100.set_xlabel("Early prefix cycle (c)")
            ax_dv.set_xlabel("Relative discharge SOC index (0=top V -> 1=bottom V)")
            ax_vrc.set_xlabel("VRCSS voltage bin (1=low V .. 8=high V)")

        pid = f"pair_{p_idx + 1}_{ds}_c{cid}"
        rule_txt = "Same (dataset, aging_condition_id), true-EOL, >=80 valid cycles in 1..100, MAE(1..100)<0.005 & |dSOH(100)|<0.006, max EOL_ratio per distinct dataset"
        for role, ci, ce, cl, soh_e, soh_l in [
            ("Long", iA, ceA, clA, float(soh_tr[iA, ceA]), float(soh_tr[iA, clA])),
            ("Short", iB, ceB, clB, float(soh_tr[iB, ceB]), float(soh_tr[iB, clB])),
        ]:
            rep_records.append(
                {
                    "selection_group": "early_similar_late_divergent",
                    "rule_description": rule_txt,
                    "slot_label": f"{pid}_{role}",
                    "pair_id": pid,
                    "dataset": ds,
                    "aging_condition_id": cid,
                    "train_cell_idx": int(ci),
                    "file_name": str(inv_train.iloc[ci]["file_name"]),
                    "eol_cycle_number": int(eol_tr[ci]),
                    "c_early_used": ce + 1,
                    "c_late_used": cl + 1,
                    "soh_c_early": soh_e,
                    "soh_c_late": soh_l,
                    "early_mae_1_100": mae,
                    "eol_ratio": ratio,
                }
            )
        # Export compact overlay metrics (summary of dV(SOC) on 11-pt stride + all 8 VRCSS bins + SOH milestones)
        for k_bin in range(8):
            overlay_csv_rows.append(
                {
                    "pair_id": pid,
                    "quantity_type": "vrcss_bin",
                    "coord": k_bin + 1,
                    "long_file": str(inv_train.iloc[iA]["file_name"]),
                    "short_file": str(inv_train.iloc[iB]["file_name"]),
                    "long_early_val": float(qA_e[k_bin]),
                    "long_late_val": float(qA_l[k_bin]),
                    "long_delta": float(qA_l[k_bin] - qA_e[k_bin]),
                    "short_early_val": float(qB_e[k_bin]),
                    "short_late_val": float(qB_l[k_bin]),
                    "short_delta": float(qB_l[k_bin] - qB_e[k_bin]),
                }
            )
        for s_idx in range(0, 101, 5):
            overlay_csv_rows.append(
                {
                    "pair_id": pid,
                    "quantity_type": "dv_soc_V",
                    "coord": float(soc_grid[s_idx]),
                    "long_file": str(inv_train.iloc[iA]["file_name"]),
                    "short_file": str(inv_train.iloc[iB]["file_name"]),
                    "long_early_val": float(vA_e[s_idx]),
                    "long_late_val": float(vA_l[s_idx]),
                    "long_delta": float(dvA[s_idx]),
                    "short_early_val": float(vB_e[s_idx]),
                    "short_late_val": float(vB_l[s_idx]),
                    "short_delta": float(dvB[s_idx]),
                }
            )

    fig10.suptitle(
        "Same-Condition Early-Similar / Late-Divergent Cell Pairs Overlaid on Shared Axes\n"
        "(Testing whether early discharge dV(SOC) and VRCSS 8-bin profiles diverge before SOH(1..100) separates)",
        y=0.988,
        fontsize=11,
    )
    fig10.tight_layout(rect=[0, 0, 1, 0.96])
    fig10.savefig(FIG_DIR / "fig10_early_similar_late_divergent_overlay.png")
    plt.close(fig10)

    return pd.DataFrame(rep_records), pd.DataFrame(overlay_csv_rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    assert BUNDLE_PATH.is_file(), f"Missing bundle: {BUNDLE_PATH}"
    assert META_PATH.is_file(), f"Missing metadata: {META_PATH}"

    bundle = torch.load(BUNDLE_PATH, map_location="cpu", weights_only=False)
    meta = torch.load(META_PATH, map_location="cpu", weights_only=False)

    assert bundle.get("test_accessed") is False, "Bundle test_accessed must be False!"
    assert "test" not in bundle, "Forbidden test key in bundle!"
    assert meta.get("test_accessed") is False, "Metadata test_accessed must be False!"
    assert "test" not in meta, "Forbidden test key in metadata!"

    for sp in ("train", "val"):
        assert list(bundle[sp]["file_name"]) == list(meta[sp]["file_name"]), f"file_name mismatch in {sp}"

    raw_caps = load_or_extract_raw_capacities(
        list(bundle["train"]["file_name"]),
        list(bundle["val"]["file_name"]),
        max_workers=6,
    )

    # 1. Build cell_trajectory_inventory.csv across train (578) + val (183), strictly tagged by split
    inv_rows: List[Dict[str, Any]] = []
    for sp in ("train", "val"):
        bd = bundle[sp]
        md = meta[sp]
        rc_d = raw_caps[sp]
        soh_arr = bd["soh_target"].numpy()
        val_arr = bd["soh_label_valid"].numpy()
        eol_arr = bd["eol_cycle_number"].numpy()
        rc_arr = bd["right_censored"].numpy().astype(bool)
        qpv_arr = bd["q_prefix_valid"].numpy()
        raw_q_arr = rc_d["raw_q_ah"]
        q_lbl_arr = rc_d["q_label_ah"]

        n = len(bd["file_name"])
        for i in range(n):
            morph = compute_cell_morphology(soh_arr[i], val_arr[i], raw_q_arr[i], float(q_lbl_arr[i]))
            cath = str(md["cathode_canon"][i])
            inv_rows.append(
                {
                    "split": sp,
                    "cell_idx": i,
                    "file_name": str(bd["file_name"][i]),
                    "dataset": str(bd["dataset"][i]),
                    "subdataset": str(md["subdataset"][i]),
                    "chemistry_family": map_chemistry_family(cath),
                    "cathode_canon": cath,
                    "anode_canon": str(md["anode_canon"][i]),
                    "form_factor": str(md["form_factor"][i]),
                    "aging_condition_id": int(bd["aging_condition_id"][i]),
                    "temp_med_c_le100": float(md["temp_med_c_le100"][i]),
                    "nom_q_ah": float(md["nom_q_ah"][i]),
                    "dod": float(md["dod"][i]),
                    "q_label_ah": float(q_lbl_arr[i]),
                    "vmin_v": float(md["vmin_v"][i]),
                    "vmax_v": float(md["vmax_v"][i]),
                    "eol_cycle_number": int(eol_arr[i]),
                    "right_censored": bool(rc_arr[i]),
                    "n_valid_prefix_100": int(qpv_arr[i].sum()),
                    **morph,
                }
            )

    inv_df = pd.DataFrame(inv_rows)
    inv_df.to_csv(OUT_DIR / "cell_trajectory_inventory.csv", index=False)
    print(f"[CSV] Saved cell_trajectory_inventory.csv ({len(inv_df)} rows: train={(inv_df['split']=='train').sum()}, val={(inv_df['split']=='val').sum()})")

    # Strictly freeze pattern discovery & plots to TRAIN (578) only!
    inv_train = inv_df[inv_df["split"] == "train"].reset_index(drop=True)
    assert len(inv_train) == 578, f"Expected 578 train cells, got {len(inv_train)}"

    b_tr = bundle["train"]
    soh_tr = b_tr["soh_target"].numpy()
    val_tr = b_tr["soh_label_valid"].numpy()
    eol_tr = b_tr["eol_cycle_number"].numpy()
    rc_tr = b_tr["right_censored"].numpy().astype(bool)
    raw_q_tr = raw_caps["train"]["raw_q_ah"]

    # 2. Compute trajectory_shape_statistics.csv (incl. Amendment #3 Variance Collapse Rate)
    shape_rows: List[Dict[str, Any]] = []
    shape_rows.append(
        build_group_shape_row("global", "ALL_TRAIN", inv_train, np.arange(len(inv_train)), soh_tr, val_tr, eol_tr, rc_tr)
    )
    for ds in DATASET_ORDER:
        idx = np.where(inv_train["dataset"].to_numpy() == ds)[0]
        shape_rows.append(build_group_shape_row("dataset", ds, inv_train, idx, soh_tr, val_tr, eol_tr, rc_tr))
    for ch in CHEM_ORDER:
        idx = np.where(inv_train["chemistry_family"].to_numpy() == ch)[0]
        shape_rows.append(build_group_shape_row("chemistry", ch, inv_train, idx, soh_tr, val_tr, eol_tr, rc_tr))

    # Multi-cell condition groups with n >= 5
    cond_groups = (
        inv_train.groupby(["dataset", "aging_condition_id"]).size().reset_index(name="n")
        .sort_values("n", ascending=False)
    )
    for _, cr in cond_groups[cond_groups["n"] >= 5].iterrows():
        ds = str(cr["dataset"])
        cid = int(cr["aging_condition_id"])
        idx = np.where((inv_train["dataset"].to_numpy() == ds) & (inv_train["aging_condition_id"].to_numpy() == cid))[0]
        shape_rows.append(
            build_group_shape_row("condition", f"{ds}__c{cid}", inv_train, idx, soh_tr, val_tr, eol_tr, rc_tr)
        )

    shape_df = pd.DataFrame(shape_rows)
    shape_df.to_csv(OUT_DIR / "trajectory_shape_statistics.csv", index=False)
    print(f"[CSV] Saved trajectory_shape_statistics.csv ({len(shape_df)} groups)")

    # 3. Compute horizon_support.csv
    horizon_df = compute_horizon_support(inv_train, soh_tr, val_tr, rc_tr)
    horizon_df.to_csv(OUT_DIR / "horizon_support.csv", index=False)
    print(f"[CSV] Saved horizon_support.csv ({len(horizon_df)} rows)")

    # 4. Generate 20 Small Multiples Atlas pages + atlas_index.csv
    atlas_df = generate_small_multiples_atlas(inv_train, soh_tr, val_tr, raw_q_tr)
    atlas_df.to_csv(OUT_DIR / "atlas_index.csv", index=False)

    # 5. Generate Macro, Morphology, Demeaned Deviations, Early Zoom & Representative/Pair Overlay Figures
    plot_macro_figures(inv_train, horizon_df, soh_tr, val_tr, rc_tr)
    plot_morphology_and_collapse(inv_train, shape_df, soh_tr, val_tr, eol_tr, rc_tr)
    rep_df, overlay_df = plot_early_zoom_and_representatives(inv_train, b_tr, soh_tr, val_tr, eol_tr, rc_tr)
    rep_df.to_csv(OUT_DIR / "representative_cells_selection.csv", index=False)
    overlay_df.to_csv(OUT_DIR / "early_divergent_pairs_overlay.csv", index=False)

    # Print key summary to stdout for exact verification
    all_row = shape_df[shape_df["group_name"] == "ALL_TRAIN"].iloc[0]
    print("\n=== Phase D1 Key Variance Collapse Summary (Train True-EOL n=477) ===")
    print(
        f"Global Raw SOH: Var_active50={all_row['var_raw_active50']:.6f}, Var_weighted={all_row['var_raw_obs_weighted']:.6f}, "
        f"Var_EOL_norm={all_row['var_eol_norm_u05_100']:.6f} -> Collapse={all_row['collapse_pct_raw_active50']:.2f}% (a50) / {all_row['collapse_pct_raw_weighted']:.2f}% (w)"
    )
    print(
        f"Global Initial-Aligned: Var_active50={all_row['var_aligned_active50']:.6f}, Var_weighted={all_row['var_aligned_obs_weighted']:.6f}, "
        f"Var_EOL_norm={all_row['var_aligned_eol_norm']:.6f} -> Collapse={all_row['collapse_pct_aligned_active50']:.2f}% (a50) / {all_row['collapse_pct_aligned_weighted']:.2f}% (w)"
    )
    pngs = sorted(FIG_DIR.glob("*.png"))
    total_mb = sum(p.stat().st_size for p in pngs) / (1024 * 1024)
    print(f"\n[DONE] Generated {len(pngs)} PNG figures ({total_mb:.2f} MB total) in {FIG_DIR}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Phase PHY-Mamba Stage 1: Exact Pointwise Physical Alignment & Analytical R_eff Preflight.

Strict Redlines:
  - Whitelisted Train_578 + VAL_183 ONLY (load_train_val_whitelist); test_accessed = False.
  - Read ONLY cycles 1 <= cycle_number <= 100.
  - Builds U_init(z) strictly from cycles 1..3 via Phy0 rate-weighted cancellation (no OCV claim, no fabrication).
  - Resamples unstandardized real V_obs (V), i_c = I/Q_nom (C), and U_init(z_pts) (V) at the EXACT 16 grid points
    used by Q2 hybrid waveform cache, asserting < 1e-4 agreement with q2_hybrid_notest.npz wave[:,:,:,:,0:2].
  - Pointwise physical mask: wave_mask & u_init_valid & fin & (|i_c| >= 0.05) & (|i_c| <= 20.0).
  - Computes R_min, R_max, empirical OLS release check (ALL < 32.32 mV, MATR < 135.85 mV, 14-cond Spearman <= -0.30),
    and 4-channel robust standardizer stats STRICTLY from Train_578 ONLY.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import concurrent.futures
import copy
import csv
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import LOCAL_V10_ROOT, MANIFEST_PATH, PREFIX_LEN
from scripts.phase6.common import (
    DEFAULT_BUNDLE_PATH,
    PREFIX_GRID,
    compute_ordered_id_sha256,
    write_strict_json,
)
from scripts.phase6.vrcss_preflight import K_BINS, load_train_val_whitelist
from scripts.phase_q1.extract_qemamba_waveforms import ALPHA_UNIFORM, L_RESAMPLE, N_BRANCHES, _compute_branch_edges_1to3
from scripts.phase_q2.extract_q2_waveforms import DEFAULT_META_PATH, DEFAULT_Q2_HYBRID_NPZ, _parse_cycle_branch_q2

N_REGIONS = N_BRANCHES * K_BINS


def _fit_robust_stats_masked(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    d = arr.shape[1]
    if arr.shape[0] == 0:
        return np.zeros(d, dtype=np.float64), np.ones(d, dtype=np.float64)
    med = np.nanmedian(arr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    imp = np.where(np.isfinite(arr), arr, med[None, :])
    iqr_scale = (np.percentile(imp, 75, axis=0) - np.percentile(imp, 25, axis=0)) / 1.349
    std_scale = np.std(imp, axis=0)
    scale = np.maximum(np.maximum(iqr_scale, std_scale), 1e-4)
    return med, scale

Z_GRID = np.linspace(0.0, 1.0, 50, dtype=np.float64)
OUT_DIR = REPO_ROOT / "reports" / "phase_phy_mamba"
DEFAULT_PHYS_NPZ = DEFAULT_BUNDLE_PATH.parent / "phy_mamba_phys_notest.npz"
I_MIN_PHYS = 0.05
I_MAX_PHYS = 20.0
R_MIN_BOUND = 0.002
MILESTONES = (3, 25, 50, 75, 100)


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _interp_branch_to_zgrid(parsed: Dict[str, Any], br: int, nom_q: float) -> Tuple[np.ndarray, np.ndarray]:
    q_cum = parsed["q_cum"]
    q_span = max(float(q_cum[-1] - q_cum[0]), 1e-12)
    z_raw = (q_cum - q_cum[0]) / q_span
    if br == 1:
        z_raw = 1.0 - z_raw
        order = np.argsort(z_raw, kind="mergesort")
        z_s = z_raw[order]
        v_s = parsed["v_b"][order]
        i_abs_s = np.abs(parsed["i_b"][order]) / nom_q
    else:
        z_s = z_raw
        v_s = parsed["v_b"]
        i_abs_s = np.abs(parsed["i_b"]) / nom_q

    keep = np.concatenate([[True], np.diff(z_s) > 1e-12])
    z_u, v_u, i_u = z_s[keep], v_s[keep], i_abs_s[keep]
    if z_u.size < 2:
        return np.full_like(Z_GRID, float(np.median(v_s))), np.full_like(Z_GRID, float(np.median(i_abs_s)))
    return np.interp(Z_GRID, z_u, v_u), np.interp(Z_GRID, z_u, i_u)


def _build_u_init_1to3_strict(
    parsed_1to3_chg: List[Optional[Dict[str, Any]]],
    parsed_1to3_dis: List[Optional[Dict[str, Any]]],
    nom_q: float,
) -> Tuple[Optional[np.ndarray], bool]:
    """Strictly causal U_init(z) from cycles 1..3 ONLY; valid iff BOTH branches exist in 1..3."""
    vc_list, ic_list, vd_list, id_list = [], [], [], []
    for pc in parsed_1to3_chg:
        if pc is not None:
            vg, ig = _interp_branch_to_zgrid(pc, br=0, nom_q=nom_q)
            vc_list.append(vg)
            ic_list.append(ig)
    for pd in parsed_1to3_dis:
        if pd is not None:
            vg, ig = _interp_branch_to_zgrid(pd, br=1, nom_q=nom_q)
            vd_list.append(vg)
            id_list.append(ig)

    if not vc_list or not vd_list:
        return None, False

    v_chg = np.median(np.stack(vc_list, axis=0), axis=0)
    i_chg = np.median(np.stack(ic_list, axis=0), axis=0)
    v_dis = np.median(np.stack(vd_list, axis=0), axis=0)
    i_dis = np.median(np.stack(id_list, axis=0), axis=0)
    denom = i_chg + i_dis
    u_init = np.where(
        denom > 1e-4,
        (i_dis * v_chg + i_chg * v_dis) / np.maximum(denom, 1e-12),
        0.5 * (v_chg + v_dis),
    )
    return u_init, True


def _extract_bin_physical_points(
    parsed: Dict[str, Any],
    br: int,
    b7: np.ndarray,
    u_init: Optional[np.ndarray],
    bin_k: int,
    nom_q: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Extract (v_obs[16], i_c[16], u_init_pts[16], wave_ok) matching Q2's EXACT dominant segment & coord_u."""
    zeros16 = np.zeros(L_RESAMPLE, dtype=np.float32)
    v_b = parsed["v_b"]
    q_cum = parsed["q_cum"]
    i_b = parsed["i_b"]
    orig_idx = parsed["orig_idx"]
    t_rel = parsed["t_rel"]

    bins_pts = np.searchsorted(b7, v_b, side="left")
    pos = np.flatnonzero(bins_pts == bin_k)
    if pos.size < 2:
        return zeros16, zeros16, zeros16, False

    gap_thresh_s = max(600.0, 20.0 * float(parsed["med_dt"]))
    splits: List[int] = [0]
    for j in range(1, pos.size):
        p_prev, p_curr = int(pos[j - 1]), int(pos[j])
        discontinuous = (
            (p_curr - p_prev > 1)
            or (int(orig_idx[p_curr]) - int(orig_idx[p_prev]) > 1)
            or ((t_rel[p_curr] - t_rel[p_prev]) > gap_thresh_s)
        )
        if discontinuous:
            splits.append(j)
    splits.append(int(pos.size))

    best_seg = None
    best_key = (-1.0, -1)
    for s_i in range(len(splits) - 1):
        seg = pos[splits[s_i] : splits[s_i + 1]]
        dq_seg = float(q_cum[seg[-1]] - q_cum[seg[0]]) if seg.size >= 2 else 0.0
        key = (dq_seg, int(seg.size))
        if key > best_key:
            best_key = key
            best_seg = seg

    if best_seg is None or best_seg.size < 2:
        return zeros16, zeros16, zeros16, False

    seg = best_seg
    q_s = q_cum[seg]
    dq_span = float(q_s[-1] - q_s[0])
    min_span = max(1e-6 * nom_q, 1e-8)
    if dq_span <= min_span:
        return zeros16, zeros16, zeros16, False

    coord = (q_s - q_s[0]) / dq_span
    keep = np.concatenate([[True], np.diff(coord) > 1e-12])
    coord_u = coord[keep]
    if coord_u.size < 2:
        return zeros16, zeros16, zeros16, False

    v_s = v_b[seg][keep]
    c_rate_s = i_b[seg][keep] / nom_q

    q_branch_span = max(float(q_cum[-1] - q_cum[0]), 1e-12)
    z_branch = (q_cum - q_cum[0]) / q_branch_span
    if br == 1:
        z_branch = 1.0 - z_branch
    z_s = z_branch[seg][keep]

    u_grid = np.linspace(0.0, 1.0, L_RESAMPLE, dtype=np.float64)
    v_obs_16 = np.interp(u_grid, coord_u, v_s).astype(np.float32)
    i_c_16 = np.interp(u_grid, coord_u, c_rate_s).astype(np.float32)
    if u_init is not None:
        z_16 = np.interp(u_grid, coord_u, z_s)
        u_init_16 = np.interp(z_16, Z_GRID, u_init).astype(np.float32)
    else:
        u_init_16 = zeros16

    return v_obs_16, i_c_16, u_init_16, True


def extract_cell_phy_tensors(
    cycles: List[Dict[str, Any]],
    nom_q: float,
    vmin: float,
    vmax: float,
    max_cycle: int = PREFIX_LEN,
) -> Dict[str, Any]:
    """Strictly causal (<= max_cycle) pointwise physical tensor extraction for one cell."""
    cyc_map: Dict[int, Dict[str, Any]] = {}
    for cyc in cycles:
        cn_raw = cyc.get("cycle_number")
        if cn_raw is None:
            continue
        cn = int(cn_raw)
        if 1 <= cn <= max_cycle and cn not in cyc_map:
            cyc_map[cn] = cyc

    parsed_by_br: List[List[Optional[Dict[str, Any]]]] = [[None] * max_cycle, [None] * max_cycle]
    for cn in range(1, max_cycle + 1):
        c_obj = cyc_map.get(cn)
        if c_obj is None:
            continue
        for br in (0, 1):
            parsed_by_br[br][cn - 1] = _parse_cycle_branch_q2(c_obj, br=br, nom_q=nom_q)

    u_init, u_init_valid = _build_u_init_1to3_strict(
        parsed_by_br[0][:3], parsed_by_br[1][:3], nom_q=nom_q
    )

    v_obs = np.zeros((max_cycle, N_BRANCHES, K_BINS, L_RESAMPLE), dtype=np.float32)
    i_c = np.zeros((max_cycle, N_BRANCHES, K_BINS, L_RESAMPLE), dtype=np.float32)
    u_pts = np.zeros((max_cycle, N_BRANCHES, K_BINS, L_RESAMPLE), dtype=np.float32)
    phys_pt_mask = np.zeros((max_cycle, N_BRANCHES, K_BINS, L_RESAMPLE), dtype=bool)
    phys_reg_mask = np.zeros((max_cycle, N_BRANCHES, K_BINS), dtype=bool)
    q2_wave_ok = np.zeros((max_cycle, N_BRANCHES, K_BINS), dtype=bool)

    for br in (0, 1):
        ed = _compute_branch_edges_1to3(
            parsed_by_br[br][:3],
            br=br,
            fallback_vmin=vmin,
            fallback_vmax=vmax,
            alpha_uniform=ALPHA_UNIFORM,
        )
        b7 = ed["b7"]
        for c_idx in range(max_cycle):
            p = parsed_by_br[br][c_idx]
            if p is None:
                continue
            bins_pts = np.searchsorted(b7, p["v_b"], side="left")
            for k in range(K_BINS):
                if not np.any(bins_pts == k):
                    continue
                vo16, ic16, ui16, w_ok = _extract_bin_physical_points(
                    p, br=br, b7=b7, u_init=u_init, bin_k=k, nom_q=nom_q
                )
                q2_wave_ok[c_idx, br, k] = w_ok
                if w_ok:
                    v_obs[c_idx, br, k] = vo16
                    i_c[c_idx, br, k] = ic16
                    u_pts[c_idx, br, k] = ui16
                    if u_init_valid:
                        m16 = (
                            np.isfinite(vo16)
                            & np.isfinite(ic16)
                            & np.isfinite(ui16)
                            & (np.abs(ic16) >= I_MIN_PHYS)
                            & (np.abs(ic16) <= I_MAX_PHYS)
                        )
                        phys_pt_mask[c_idx, br, k] = m16
                        phys_reg_mask[c_idx, br, k] = int(np.sum(m16)) >= 2

    return {
        "v_obs": v_obs.reshape(max_cycle, N_REGIONS, L_RESAMPLE),
        "i_c": i_c.reshape(max_cycle, N_REGIONS, L_RESAMPLE),
        "u_init": u_pts.reshape(max_cycle, N_REGIONS, L_RESAMPLE),
        "phys_pt_mask": phys_pt_mask.reshape(max_cycle, N_REGIONS, L_RESAMPLE),
        "phys_reg_mask": phys_reg_mask.reshape(max_cycle, N_REGIONS),
        "q2_wave_ok": q2_wave_ok.reshape(max_cycle, N_REGIONS),
        "u_init_valid": bool(u_init_valid),
    }


def _worker(task: Tuple[Any, ...]) -> Dict[str, Any]:
    sp, idx, fn, ds, pkl_path, nq, vm, vx = task
    with open(pkl_path, "rb") as f:
        obj = pickle.load(f)
    res = extract_cell_phy_tensors(obj.get("cycle_data", []), nom_q=nq, vmin=vm, vmax=vx, max_cycle=PREFIX_LEN)
    res["sp"] = sp
    res["idx"] = idx
    res["fn"] = fn
    res["ds"] = ds
    return res


def run_causal_perturbation_check(
    wl: Dict[Tuple[str, str], Dict[str, Any]],
    meta_map: Dict[str, Tuple[float, float, float]],
) -> float:
    """Perturb raw V/I/Q/t for all cycles > S across 8 diverse Train cells & verify <=S diff <= 1e-6."""
    by_ds: Dict[str, str] = {}
    for (sp, fn), item in sorted(wl.items()):
        if sp == "train" and item["dataset"] not in by_ds:
            by_ds[item["dataset"]] = fn
            if len(by_ds) >= 8:
                break

    max_diff = 0.0
    for fn in by_ds.values():
        nq, vm, vx = meta_map[fn]
        with open(wl[("train", fn)]["pkl_path"], "rb") as f:
            raw_obj = pickle.load(f)
        cycles = raw_obj.get("cycle_data", [])
        base = extract_cell_phy_tensors(cycles, nom_q=nq, vmin=vm, vmax=vx, max_cycle=PREFIX_LEN)
        for S in PREFIX_GRID:
            pert = copy.deepcopy(cycles)
            for cyc in pert:
                cn = cyc.get("cycle_number")
                if cn is not None and int(cn) > S:
                    for key in (
                        "voltage_in_V",
                        "current_in_A",
                        "charge_capacity_in_Ah",
                        "discharge_capacity_in_Ah",
                        "time_in_s",
                    ):
                        if key in cyc and cyc[key] is not None:
                            arr = np.asarray(cyc[key], dtype=np.float64)
                            cyc[key] = arr * 1.43 - 0.37
            out_p = extract_cell_phy_tensors(pert, nom_q=nq, vmin=vm, vmax=vx, max_cycle=S)
            for key in ("v_obs", "i_c", "u_init", "phys_pt_mask", "phys_reg_mask"):
                a = base[key][:S].astype(np.float64)
                b = out_p[key][:S].astype(np.float64)
                d = float(np.max(np.abs(a - b)))
                if d > max_diff:
                    max_diff = d
            assert base["u_init_valid"] == out_p["u_init_valid"]
    assert max_diff <= 1e-6, f"Causal future perturbation failed: {max_diff}"
    return max_diff


def run_train578_analytical_preflight(
    tr_v: np.ndarray,         # [578, 100, 16, 16]
    tr_i: np.ndarray,
    tr_u: np.ndarray,
    tr_pm: np.ndarray,        # [578, 100, 16, 16] bool
    tr_rm: np.ndarray,        # [578, 100, 16] bool
    tr_ds: List[str],
    tr_conds: np.ndarray,     # [578]
    tr_eols: np.ndarray,      # [578]
    tr_rc: np.ndarray,        # [578] bool
) -> Dict[str, Any]:
    """Closed-form piece-wise OLS audit & Train_578-only bounds/standardizers."""
    num = np.sum((tr_v - tr_u) * tr_i * tr_pm, axis=-1, dtype=np.float64)
    den = np.sum((tr_i ** 2) * tr_pm, axis=-1, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_raw = np.where(tr_rm & (den > 1e-8), num / np.maximum(den, 1e-12), np.nan)

    r_fin = r_raw[tr_rm & np.isfinite(r_raw)]
    p01, p05, p50, p95, p99, p995 = [float(np.percentile(r_fin, q)) for q in (1, 5, 50, 95, 99, 99.5)]
    frac_neg = float(np.mean(r_fin <= 0.0))
    r_max = float(min(max(math.ceil(p995 * 20.0) / 20.0, 0.60), 1.00))
    r_clip = np.where(tr_rm & np.isfinite(r_raw), np.clip(r_raw, R_MIN_BOUND, r_max), np.nan)

    # Pointwise predicted terminal voltage V*_hat = U_init + R* * i_c
    v_hat = tr_u.astype(np.float64) + np.where(np.isfinite(r_clip), r_clip, 0.0)[..., None] * tr_i.astype(np.float64)
    sq_err = ((v_hat - tr_v.astype(np.float64)) ** 2) * tr_pm
    pt_cnt = np.sum(tr_pm, axis=-1)

    # Cycle-level RMSE (mV) over milestones and all c=1..100, plus R_agg(c)
    cyc_rmse_mv = np.full((578, 100), np.nan, dtype=np.float64)
    r_agg = np.full((578, 100), np.nan, dtype=np.float64)
    for n_i in range(578):
        for c_i in range(100):
            m_c = tr_rm[n_i, c_i]
            tot_pts = int(np.sum(pt_cnt[n_i, c_i, m_c])) if np.any(m_c) else 0
            if tot_pts >= 4:
                cyc_rmse_mv[n_i, c_i] = 1000.0 * math.sqrt(float(np.sum(sq_err[n_i, c_i])) / tot_pts)
                vals_c = r_clip[n_i, c_i, m_c]
                vals_c = vals_c[np.isfinite(vals_c)]
                if vals_c.size > 0:
                    r_agg[n_i, c_i] = float(np.median(vals_c))

    # Nearest milestone RMSE & R_agg(3) -> R_agg(100)
    def _pick_milestone_val(arr2d: np.ndarray, cell_i: int, m_target: int) -> float:
        if math.isfinite(arr2d[cell_i, m_target - 1]):
            return float(arr2d[cell_i, m_target - 1])
        for d in (1, 2):
            for c_cand in (m_target - d, m_target + d):
                if 1 <= c_cand <= 100 and math.isfinite(arr2d[cell_i, c_cand - 1]):
                    return float(arr2d[cell_i, c_cand - 1])
        return float("nan")

    r_m3 = np.array([_pick_milestone_val(r_agg, i, 3) for i in range(578)], dtype=np.float64)
    r_m100 = np.array([_pick_milestone_val(r_agg, i, 100) for i in range(578)], dtype=np.float64)
    dr_agg = r_m100 - r_m3

    # By-dataset summary CSV rows (RMSE over c in milestones and all 1..100, coverage, boundary hits, EOL Spearman)
    m_idx = np.array([m - 1 for m in MILESTONES], dtype=np.int64)
    true_eol = ~tr_rc
    assert int(np.sum(true_eol)) == 477

    preflight_rows: List[Dict[str, Any]] = []
    ds_names = sorted(set(tr_ds)) + ["ALL"]
    for ds in ds_names:
        cell_mask = np.ones(578, dtype=bool) if ds == "ALL" else np.array([d == ds for d in tr_ds], dtype=bool)
        rm_sub = tr_rm[cell_mask]
        rc_sub = r_clip[cell_mask][rm_sub]
        rmse_all_c = cyc_rmse_mv[cell_mask]
        rmse_all_fin = rmse_all_c[np.isfinite(rmse_all_c)]
        rmse_m_c = cyc_rmse_mv[cell_mask][:, m_idx]
        rmse_m_fin = rmse_m_c[np.isfinite(rmse_m_c)]

        dr_t = dr_agg[cell_mask & true_eol]
        eol_t = tr_eols[cell_mask & true_eol].astype(np.float64)
        rt100_t = r_m100[cell_mask & true_eol]
        v_dr = np.isfinite(dr_t)
        v_rt = np.isfinite(rt100_t)
        rho_dr = float(spearmanr(dr_t[v_dr], eol_t[v_dr]).statistic) if int(np.sum(v_dr)) >= 5 else float("nan")
        rho_rt = float(spearmanr(rt100_t[v_rt], eol_t[v_rt]).statistic) if int(np.sum(v_rt)) >= 5 else float("nan")

        dr_all_ds = dr_agg[cell_mask]
        dr_fin = dr_all_ds[np.isfinite(dr_all_ds)]

        preflight_rows.append({
            "dataset": ds,
            "n_cells": int(np.sum(cell_mask)),
            "n_true_eol": int(np.sum(cell_mask & true_eol)),
            "reg_valid_pct": round(float(np.mean(rm_sub) * 100.0), 2),
            "pt_valid_pct": round(float(np.mean(tr_pm[cell_mask]) * 100.0), 2),
            "rmse_milestones_p50_mv": round(float(np.percentile(rmse_m_fin, 50)), 2) if rmse_m_fin.size > 0 else "",
            "rmse_milestones_p90_mv": round(float(np.percentile(rmse_m_fin, 90)), 2) if rmse_m_fin.size > 0 else "",
            "rmse_c1_100_p50_mv": round(float(np.percentile(rmse_all_fin, 50)), 2) if rmse_all_fin.size > 0 else "",
            "rmse_c1_100_p90_mv": round(float(np.percentile(rmse_all_fin, 90)), 2) if rmse_all_fin.size > 0 else "",
            "r_ols_p50_vc": round(float(np.median(rc_sub)), 5) if rc_sub.size > 0 else "",
            "hit_r_min_pct": round(float(np.mean(rc_sub <= R_MIN_BOUND + 1e-4) * 100.0), 2) if rc_sub.size > 0 else "",
            "hit_r_max_pct": round(float(np.mean(rc_sub >= r_max - 1e-4) * 100.0), 2) if rc_sub.size > 0 else "",
            "pct_dR_gt_0": round(float(np.mean(dr_fin > 0.0) * 100.0), 2) if dr_fin.size > 0 else "",
            "spearman_dR_eol": round(rho_dr, 4) if math.isfinite(rho_dr) else "",
            "spearman_R100_eol": round(rho_rt, 4) if math.isfinite(rho_rt) else "",
        })

    # 14 within-condition groups (n >= 5 True-EOL cells)
    cond_rhos: List[float] = []
    cond_weights: List[int] = []
    for cid in sorted(set(int(x) for x in tr_conds[true_eol])):
        mc = true_eol & (tr_conds == cid) & np.isfinite(dr_agg)
        if int(np.sum(mc)) < 5:
            continue
        sp_r = float(spearmanr(dr_agg[mc], tr_eols[mc].astype(np.float64)).statistic)
        if math.isfinite(sp_r):
            cond_rhos.append(sp_r)
            cond_weights.append(int(np.sum(mc)))
    macro_cond_rho = float(np.mean(cond_rhos))
    weighted_cond_rho = float(np.average(cond_rhos, weights=cond_weights))

    row_all = [r for r in preflight_rows if r["dataset"] == "ALL"][0]
    row_matr = [r for r in preflight_rows if r["dataset"] == "MATR"][0]
    all_rmse_p50 = float(row_all["rmse_milestones_p50_mv"])
    matr_rmse_p50 = float(row_matr["rmse_milestones_p50_mv"])

    print(
        f"[PHY-Mamba Stage 1] OLS Preflight: ALL RMSE p50={all_rmse_p50:.2f} mV (Phy0 32.32), "
        f"MATR RMSE p50={matr_rmse_p50:.2f} mV (Phy0 135.85), "
        f"14-cond macro Spearman={macro_cond_rho:.4f} (threshold <= -0.30)"
    )
    if not (all_rmse_p50 < 32.32 and matr_rmse_p50 < 135.85 and macro_cond_rho <= -0.30):
        raise RuntimeError(
            f"STAGE1_BLOCKED — STOP: Analytical piece-wise preflight failed release criteria: "
            f"ALL={all_rmse_p50}, MATR={matr_rmse_p50}, cond_rho={macro_cond_rho}"
        )

    # Fit Train_578-only 4-channel physical standardizer per branch (br=0 chg, br=1 dis)
    # Channels: [R, dR = R - R_ref(1..3), R * mean_i, mean(V_obs - V_hat)]
    r_ols_zero = np.where(np.isfinite(r_clip), r_clip, 0.0)
    ref_m = tr_rm[:, :3, :]
    ref_cnt = np.sum(ref_m, axis=1)
    r_ref_valid = ref_cnt > 0
    r_ref = np.where(r_ref_valid, np.sum(r_ols_zero[:, :3, :] * ref_m, axis=1) / np.maximum(ref_cnt, 1), 0.0)
    dr_full = np.where(tr_rm & r_ref_valid[:, None, :], r_ols_zero - r_ref[:, None, :], 0.0)

    mean_i = np.sum(tr_i * tr_pm, axis=-1, dtype=np.float64) / np.maximum(pt_cnt, 1)
    v_res_mean = np.sum((tr_v - v_hat) * tr_pm, axis=-1, dtype=np.float64) / np.maximum(pt_cnt, 1)
    pol_v = r_ols_zero * mean_i

    phys4 = np.stack([r_ols_zero, dr_full, pol_v, v_res_mean], axis=-1)  # [578, 100, 16, 4]
    med_br = np.zeros((2, 4), dtype=np.float32)
    scale_br = np.ones((2, 4), dtype=np.float32)
    for br in (0, 1):
        sl = slice(0, 8) if br == 0 else slice(8, 16)
        m_br = tr_rm[:, :, sl]
        vals = phys4[:, :, sl, :][m_br].reshape(-1, 4)
        m_v, s_v = _fit_robust_stats_masked(vals)
        med_br[br] = m_v.astype(np.float32)
        scale_br[br] = s_v.astype(np.float32)

    return {
        "rows": preflight_rows,
        "r_min": R_MIN_BOUND,
        "r_max": r_max,
        "r_med_train": round(p50, 6),
        "r_raw_quantiles": {"p01": p01, "p05": p05, "p50": p50, "p95": p95, "p99": p99, "p995": p995, "frac_neg": frac_neg},
        "r_ols_train": np.where(np.isfinite(r_clip), r_clip, 0.0).astype(np.float32),
        "cond_n_groups": len(cond_rhos),
        "cond_macro_spearman": round(macro_cond_rho, 4),
        "cond_weighted_spearman": round(weighted_cond_rho, 4),
        "phys_med_br": med_br,
        "phys_scale_br": scale_br,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase PHY-Mamba Stage 1 Extraction & Analytical Preflight")
    parser.add_argument("--bundle", type=str, default=str(DEFAULT_BUNDLE_PATH))
    parser.add_argument("--meta", type=str, default=str(DEFAULT_META_PATH))
    parser.add_argument("--q2-hybrid", type=str, default=str(DEFAULT_Q2_HYBRID_NPZ))
    parser.add_argument("--out-npz", type=str, default=str(DEFAULT_PHYS_NPZ))
    parser.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    parser.add_argument("--workers", type=int, default=min(12, max(1, (os.cpu_count() or 4) - 2)))
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.out_npz).parent.mkdir(parents=True, exist_ok=True)

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    meta = torch.load(args.meta, map_location="cpu", weights_only=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    assert meta.get("test_accessed") is False and "test" not in meta
    assert list(bundle["train"]["file_name"]) == list(meta["train"]["file_name"])
    assert list(bundle["val"]["file_name"]) == list(meta["val"]["file_name"])

    wl = load_train_val_whitelist(MANIFEST_PATH, LOCAL_V10_ROOT)
    assert len(wl) == 761 and set(k[0] for k in wl.keys()) == {"train", "val"}

    meta_map: Dict[str, Tuple[float, float, float]] = {}
    tasks: List[Tuple[Any, ...]] = []
    for sp in ("train", "val"):
        fnames = list(bundle[sp]["file_name"])
        dss = list(bundle[sp]["dataset"])
        nom_qs = np.asarray(meta[sp]["nom_q_ah"], dtype=np.float64)
        vmins = np.asarray(meta[sp]["vmin_v"], dtype=np.float64)
        vmaxs = np.asarray(meta[sp]["vmax_v"], dtype=np.float64)
        for i, fn in enumerate(fnames):
            item = wl[(sp, fn)]
            assert item["dataset"] == dss[i]
            nq, vm, vx = float(nom_qs[i]), float(vmins[i]), float(vmaxs[i])
            assert math.isfinite(nq) and nq > 1e-4
            meta_map[fn] = (nq, vm, vx)
            tasks.append((sp, i, fn, dss[i], item["pkl_path"], nq, vm, vx))

    print("[PHY-Mamba Stage 1] Running causal future perturbation check on 8 diverse Train cells...")
    causal_max_diff = run_causal_perturbation_check(wl, meta_map)
    print(f"[PHY-Mamba Stage 1] Causal future perturbation PASS: max_diff={causal_max_diff:.3e} <= 1e-6")

    print(f"[PHY-Mamba Stage 1] Extracting pointwise physical tensors for {len(tasks)} cells with {args.workers} CPU workers...")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(_worker, tasks, chunksize=8))

    tr_res = sorted([r for r in results if r["sp"] == "train"], key=lambda r: r["idx"])
    va_res = sorted([r for r in results if r["sp"] == "val"], key=lambda r: r["idx"])
    assert len(tr_res) == 578 and len(va_res) == 183

    tr_id_sha = compute_ordered_id_sha256(bundle["train"]["file_name"])
    va_id_sha = compute_ordered_id_sha256(bundle["val"]["file_name"])

    # Stack splits
    tr_v = np.stack([r["v_obs"] for r in tr_res], axis=0)
    tr_i = np.stack([r["i_c"] for r in tr_res], axis=0)
    tr_u = np.stack([r["u_init"] for r in tr_res], axis=0)
    tr_pm = np.stack([r["phys_pt_mask"] for r in tr_res], axis=0)
    tr_rm = np.stack([r["phys_reg_mask"] for r in tr_res], axis=0)
    tr_uv = np.array([r["u_init_valid"] for r in tr_res], dtype=bool)
    tr_wo = np.stack([r["q2_wave_ok"] for r in tr_res], axis=0)

    va_v = np.stack([r["v_obs"] for r in va_res], axis=0)
    va_i = np.stack([r["i_c"] for r in va_res], axis=0)
    va_u = np.stack([r["u_init"] for r in va_res], axis=0)
    va_pm = np.stack([r["phys_pt_mask"] for r in va_res], axis=0)
    va_rm = np.stack([r["phys_reg_mask"] for r in va_res], axis=0)
    va_uv = np.array([r["u_init_valid"] for r in va_res], dtype=bool)
    va_wo = np.stack([r["q2_wave_ok"] for r in va_res], axis=0)

    # Exact alignment verification vs Phase Q2 hybrid NPZ
    zq2 = np.load(args.q2_hybrid, allow_pickle=False)
    assert str(np.asarray(zq2["train_ordered_id_sha256"]).reshape(-1)[0]) == tr_id_sha
    assert str(np.asarray(zq2["val_ordered_id_sha256"]).reshape(-1)[0]) == va_id_sha
    q2_tr_wm = zq2["train_wave_mask"].reshape(578, 100, N_REGIONS)
    q2_va_wm = zq2["val_wave_mask"].reshape(183, 100, N_REGIONS)
    assert np.array_equal(tr_wo, q2_tr_wm), "Train wave_mask mismatch vs Q2!"
    assert np.array_equal(va_wo, q2_va_wm), "Val wave_mask mismatch vs Q2!"
    q2_tr_w = zq2["train_wave"].reshape(578, 100, N_REGIONS, L_RESAMPLE, 6)
    q2_va_w = zq2["val_wave"].reshape(183, 100, N_REGIONS, L_RESAMPLE, 6)
    diff_v = max(
        float(np.max(np.abs(tr_v[q2_tr_wm] - q2_tr_w[..., 0][q2_tr_wm]))),
        float(np.max(np.abs(va_v[q2_va_wm] - q2_va_w[..., 0][q2_va_wm]))),
    )
    diff_i = max(
        float(np.max(np.abs(tr_i[q2_tr_wm] - q2_tr_w[..., 1][q2_tr_wm]))),
        float(np.max(np.abs(va_i[q2_va_wm] - q2_va_w[..., 1][q2_va_wm]))),
    )
    assert diff_v < 1e-4 and diff_i < 1e-4, f"Pointwise misalignment vs Q2: diff_v={diff_v}, diff_i={diff_i}"
    print(f"[PHY-Mamba Stage 1] Exact Q2 grid alignment PASS: max|dV|={diff_v:.3e}, max|dI|={diff_i:.3e}")

    # Analytical OLS preflight strictly on Train_578
    tr_dss = list(bundle["train"]["dataset"])
    tr_conds = np.asarray(bundle["train"]["aging_condition_id"], dtype=np.int64)
    tr_eols = np.asarray(bundle["train"]["eol_cycle_number"], dtype=np.int64)
    tr_rc = np.asarray(bundle["train"]["right_censored"], dtype=bool)
    pf = run_train578_analytical_preflight(tr_v, tr_i, tr_u, tr_pm, tr_rm, tr_dss, tr_conds, tr_eols, tr_rc)

    # Save compressed cache
    np.savez_compressed(
        args.out_npz,
        train_v_obs=tr_v,
        train_i_c=tr_i,
        train_u_init=tr_u,
        train_phys_pt_mask=tr_pm,
        train_phys_reg_mask=tr_rm,
        train_u_init_valid=tr_uv,
        train_r_ols=pf["r_ols_train"],
        val_v_obs=va_v,
        val_i_c=va_i,
        val_u_init=va_u,
        val_phys_pt_mask=va_pm,
        val_phys_reg_mask=va_rm,
        val_u_init_valid=va_uv,
        r_min=np.float32(pf["r_min"]),
        r_max=np.float32(pf["r_max"]),
        r_med_train=np.float32(pf["r_med_train"]),
        phys_med_br=pf["phys_med_br"],
        phys_scale_br=pf["phys_scale_br"],
        train_ordered_id_sha256=np.array([tr_id_sha]),
        val_ordered_id_sha256=np.array([va_id_sha]),
        test_accessed=np.array([False]),
    )

    _write_csv(out_dir / "stage1_preflight.csv", pf["rows"])
    runtime_s = round(time.perf_counter() - t0, 2)
    write_strict_json(
        out_dir / "stage1_preflight.json",
        {
            "phase": "Phase PHY-Mamba Stage 1",
            "status": "STAGE1_CPU_PASS",
            "test_accessed": False,
            "val_used_for_bounds_or_stats": False,
            "causal_future_pert_max_diff": causal_max_diff,
            "q2_grid_align_max_dv": diff_v,
            "q2_grid_align_max_di": diff_i,
            "r_min": pf["r_min"],
            "r_max": pf["r_max"],
            "r_med_train": pf["r_med_train"],
            "r_raw_quantiles_train": pf["r_raw_quantiles"],
            "cond_n_groups": pf["cond_n_groups"],
            "cond_macro_spearman": pf["cond_macro_spearman"],
            "cond_weighted_spearman": pf["cond_weighted_spearman"],
            "phys_med_br": pf["phys_med_br"].tolist(),
            "phys_scale_br": pf["phys_scale_br"].tolist(),
            "train_ordered_id_sha256": tr_id_sha,
            "val_ordered_id_sha256": va_id_sha,
            "runtime_seconds": runtime_s,
        },
    )
    print(f"[PHY-Mamba Stage 1] Complete in {runtime_s:.1f}s -> {args.out_npz}")


if __name__ == "__main__":
    main()

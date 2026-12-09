#!/usr/bin/env python3
"""Phase Q2 Stage 1: Physically Scale-Consistent Dual-Branch Extraction & CPU Preflight.

Strict Fixes over Phase Q1:
  1. Physical scale consistency across 6 waveform channels:
       ch 0: V (V)
       ch 1: I / Q_nom (C-rate, 1/h)
       ch 2: Q_cum / Q_nom (dimensionless cumulative capacity)
       ch 3: log1p(max(T_rel, 0.0) / 60.0) (fixed-scale log-time)
       ch 4: v_center (V)
       ch 5: v_width (V)
     while Q_nom remains preserved in macro features (log(Q_nom)).
  2. Strict no-fabrication waveform mask (wave_mask):
       Requires q_bin_k > 1e-8, dominant contiguous segment length >= 2,
       dq_span > max(1e-6 * Q_nom, 1e-8), and >= 2 distinct capacity-progress coordinates.
       NEVER uses time fallback or single-point broadcast; true zero-capacity bins retain
       cap_mask=True, p=0.0, wave_mask=False.
  3. Contiguous segment capacity coverage seg_cap_cov in [0, 1] and strict causal p_ref_valid:
       Missing reference cycles 1..3 set p_ref=0, dp=0, G=0, p_ref_valid=False
       (NEVER fabricates uniform 1/8 as a real observation).
  4. Verifies: (a) internal conservation, (b) independent raw capacity consistency,
     (c) valid coverage & rejected pseudo-waveform rate, (d) prefix causality <= 1e-6.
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
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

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
from scripts.phase_q1.extract_qemamba_waveforms import (
    ALPHA_UNIFORM,
    C_WAVE,
    L_RESAMPLE,
    N_BRANCHES,
    _compute_branch_edges_1to3,
    _write_csv,
)

T0_SEC = 60.0
DEFAULT_META_PATH = REPO_ROOT / ".cache" / "phase3x_raw_meta_ir.pt"
DEFAULT_Q2_HYBRID_NPZ = DEFAULT_BUNDLE_PATH.parent / "q2_hybrid_notest.npz"
DEFAULT_Q2_UNIFORM_NPZ = DEFAULT_BUNDLE_PATH.parent / "q2_uniform_notest.npz"
DEFAULT_Q2_DIAG_JSON = DEFAULT_BUNDLE_PATH.parent / "q2_stage1_diag.json"
DEFAULT_Q2_REPORT_DIR = REPO_ROOT / "reports" / "phase_q2"


def _parse_cycle_branch_q2(
    cyc: Dict[str, Any],
    br: int,
    nom_q: float,
) -> Optional[Dict[str, Any]]:
    """Extract clean active samples, reset-aware monotone Q_cum, dQ, and raw max capacity for raw consistency audit."""
    v = np.asarray(cyc.get("voltage_in_V", []), dtype=np.float64)
    cur = np.asarray(cyc.get("current_in_A", []), dtype=np.float64)
    q_key = "charge_capacity_in_Ah" if br == 0 else "discharge_capacity_in_Ah"
    q_arr = np.asarray(cyc.get(q_key, []), dtype=np.float64)
    t_arr = np.asarray(cyc.get("time_in_s", []), dtype=np.float64)

    n_pts = int(v.size)
    if n_pts < 2 or q_arr.size != n_pts:
        return None

    fin_vq = np.isfinite(v) & np.isfinite(q_arr) & (v >= 0.5) & (v <= 6.0)
    if not np.any(fin_vq):
        return None
    q_raw_cyc_max = float(np.max(np.clip(q_arr[fin_vq], 0.0, None)))

    has_cur = cur.size == n_pts and np.any(np.isfinite(cur))
    if has_cur:
        cur_ok = np.isfinite(cur) & (np.abs(cur) <= 500.0)
        active_mask = fin_vq & cur_ok & ((cur > 1e-4) if br == 0 else (cur < -1e-4))
        if not np.any(active_mask):
            active_mask = fin_vq & (q_arr > 0.0) & cur_ok
    else:
        active_mask = fin_vq & (q_arr > 0.0)

    idx = np.flatnonzero(active_mask)
    if idx.size < 2:
        return None

    v_b = v[idx]
    q_b = np.clip(q_arr[idx], 0.0, None)
    i_b = cur[idx] if (has_cur and cur.size == n_pts) else np.zeros(idx.size, dtype=np.float64)
    i_b = np.where(np.isfinite(i_b), i_b, 0.0)

    q_raw_max = float(np.max(q_b)) if q_b.size > 0 else 0.0
    if q_raw_max <= 1e-6:
        return None

    t_fallback = False
    if t_arr.size == n_pts and np.sum(np.isfinite(t_arr[idx])) >= 2:
        t_sel = t_arr[idx]
        t_fin = np.isfinite(t_sel)
        if not np.all(t_fin):
            pos_grid = np.arange(idx.size, dtype=np.float64)
            t_sel = np.interp(pos_grid, pos_grid[t_fin], t_sel[t_fin])
        t_rel = t_sel - float(t_sel[0])
    else:
        t_rel = np.arange(idx.size, dtype=np.float64)
        t_fallback = True

    dt_pos = np.diff(t_rel)
    dt_pos_valid = dt_pos[np.isfinite(dt_pos) & (dt_pos > 0.0)]
    med_dt = float(np.median(dt_pos_valid)) if dt_pos_valid.size > 0 else 1.0

    q_ref_scale = max(nom_q if math.isfinite(nom_q) and nom_q > 1e-4 else 1.0, q_raw_max)
    reset_thresh = max(1e-4, 1e-3 * q_ref_scale)
    has_active_reset = bool(np.any(np.diff(q_b) < -reset_thresh))

    q_hwm = float(q_b[0])
    dq = np.zeros(idx.size - 1, dtype=np.float64)
    for m in range(1, idx.size):
        val = float(q_b[m])
        if val > q_hwm:
            dq[m - 1] = val - q_hwm
            q_hwm = val
    q_init = float(q_b[0]) if float(q_b[0]) > 0.0 else 0.0

    if has_active_reset and (float(np.sum(dq)) + q_init) < 0.90 * q_raw_max:
        seg_dq = np.zeros(idx.size - 1, dtype=np.float64)
        cur_max = float(q_b[0])
        for m in range(1, idx.size):
            val = float(q_b[m])
            if val < float(q_b[m - 1]) - reset_thresh:
                cur_max = val
            elif val > cur_max:
                seg_dq[m - 1] = val - cur_max
                cur_max = val
        dq = seg_dq

    v_mid = 0.5 * (v_b[:-1] + v_b[1:])
    if q_init > 0.0:
        v_pts = np.concatenate([[v_b[0]], v_mid])
        dq_pts = np.concatenate([[q_init], dq])
    else:
        v_pts = v_mid
        dq_pts = dq

    q_cum = np.empty(idx.size, dtype=np.float64)
    q_cum[0] = q_init
    q_cum[1:] = q_init + np.cumsum(dq)
    q_tot = float(q_cum[-1])
    if q_tot <= 1e-6:
        return None

    pos_inc = np.isfinite(v_pts) & np.isfinite(dq_pts) & (dq_pts > 0.0)
    if not np.any(pos_inc):
        return None

    return {
        "orig_idx": idx,
        "v_b": v_b,
        "i_b": i_b,
        "q_cum": q_cum,
        "t_rel": t_rel,
        "med_dt": med_dt,
        "t_fallback": t_fallback,
        "v_pts": v_pts[pos_inc],
        "dq_pts": dq_pts[pos_inc],
        "q_tot": q_tot,
        "q_raw_cyc_max": q_raw_cyc_max,
        "q_raw_active_max": q_raw_max,
        "has_active_reset": has_active_reset,
    }


def _resample_bin_waveform_q2(
    parsed: Dict[str, Any],
    b7: np.ndarray,
    v_center: np.ndarray,
    v_width: np.ndarray,
    bin_k: int,
    q_bin_k: float,
    nom_q: float,
) -> Tuple[np.ndarray, bool, float, bool]:
    """Scale-consistent, strictly non-fabricated resampling within dominant contiguous run.

    Returns (wave [16, 6], wave_mask_k, seg_cap_cov_k, rejected_insufficient_span).
    """
    out = np.zeros((L_RESAMPLE, C_WAVE), dtype=np.float32)
    if q_bin_k <= 1e-8:
        return out, False, 0.0, False

    v_b = parsed["v_b"]
    bins_pts = np.searchsorted(b7, v_b, side="left")
    pos = np.flatnonzero(bins_pts == bin_k)
    if pos.size < 2:
        return out, False, 0.0, True

    orig_idx = parsed["orig_idx"]
    t_rel = parsed["t_rel"]
    q_cum = parsed["q_cum"]
    i_b = parsed["i_b"]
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
        return out, False, 0.0, True

    seg = best_seg
    q_s = q_cum[seg]
    dq_span = float(q_s[-1] - q_s[0])
    min_span = max(1e-6 * nom_q, 1e-8)
    if dq_span <= min_span:
        return out, False, 0.0, True

    coord = (q_s - q_s[0]) / dq_span
    keep = np.concatenate([[True], np.diff(coord) > 1e-12])
    coord_u = coord[keep]
    if coord_u.size < 2:
        return out, False, 0.0, True

    v_s = v_b[seg][keep]
    c_rate_s = i_b[seg][keep] / nom_q
    q_norm_s = q_s[keep] / nom_q
    t_log_s = np.log1p(np.maximum(t_rel[seg][keep], 0.0) / T0_SEC)

    u_grid = np.linspace(0.0, 1.0, L_RESAMPLE, dtype=np.float64)
    out[:, 0] = np.interp(u_grid, coord_u, v_s).astype(np.float32)
    out[:, 1] = np.interp(u_grid, coord_u, c_rate_s).astype(np.float32)
    out[:, 2] = np.interp(u_grid, coord_u, q_norm_s).astype(np.float32)
    out[:, 3] = np.interp(u_grid, coord_u, t_log_s).astype(np.float32)
    out[:, 4] = float(v_center[bin_k])
    out[:, 5] = float(v_width[bin_k])

    seg_cov = float(min(max(dq_span / max(q_bin_k, 1e-12), 0.0), 1.0))
    return out, True, seg_cov, False


def extract_cell_q2(
    cycles: List[Dict[str, Any]],
    nom_q: float,
    vmin: float,
    vmax: float,
    alpha_uniform: float,
    max_cycle: int = PREFIX_LEN,
) -> Dict[str, Any]:
    """Strictly causal (<= max_cycle) scale-consistent extraction with missing-ref isolation."""
    assert math.isfinite(nom_q) and nom_q > 1e-4, f"Invalid nom_q={nom_q}"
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

    wave = np.zeros((max_cycle, N_BRANCHES, K_BINS, L_RESAMPLE, C_WAVE), dtype=np.float32)
    wave_mask = np.zeros((max_cycle, N_BRANCHES, K_BINS), dtype=bool)
    cap_mask = np.zeros((max_cycle, N_BRANCHES, K_BINS), dtype=bool)
    seg_cap_cov = np.zeros((max_cycle, N_BRANCHES, K_BINS), dtype=np.float32)
    branch_valid = np.zeros((max_cycle, N_BRANCHES), dtype=bool)

    q_cyc = np.zeros((max_cycle, N_BRANCHES, K_BINS), dtype=np.float32)
    p_cyc = np.zeros((max_cycle, N_BRANCHES, K_BINS), dtype=np.float32)
    dp_cyc = np.zeros((max_cycle, N_BRANCHES, K_BINS), dtype=np.float32)
    G_cyc = np.zeros((max_cycle, N_BRANCHES, K_BINS), dtype=np.float32)
    G_abs_cyc = np.zeros((max_cycle, N_BRANCHES, K_BINS), dtype=np.float32)
    # CRITICAL Q2 Fix #3: Missing reference stays 0.0 (NEVER fake 1/8 uniform!)
    p_ref = np.zeros((N_BRANCHES, K_BINS), dtype=np.float32)
    p_ref_valid = np.zeros(N_BRANCHES, dtype=bool)

    cons_err = np.full((max_cycle, N_BRANCHES), np.nan, dtype=np.float64)
    raw_cap_rel_err = np.full((max_cycle, N_BRANCHES), np.nan, dtype=np.float64)
    has_reset_mat = np.zeros((max_cycle, N_BRANCHES), dtype=bool)
    rej_fake_cnt = np.zeros(N_BRANCHES, dtype=np.int64)
    nonzero_cap_cnt = np.zeros(N_BRANCHES, dtype=np.int64)
    t_fallback_cnt = 0

    for br in (0, 1):
        ed = _compute_branch_edges_1to3(
            parsed_by_br[br][:3], br=br, fallback_vmin=vmin, fallback_vmax=vmax, alpha_uniform=alpha_uniform
        )
        b7 = ed["b7"]
        vc = ed["v_center"]
        vw = ed["v_width"]

        for c_idx in range(max_cycle):
            p = parsed_by_br[br][c_idx]
            if p is None:
                continue
            if p["t_fallback"]:
                t_fallback_cnt += 1
            bins_inc = np.searchsorted(b7, p["v_pts"], side="left")
            qb = np.bincount(bins_inc, weights=p["dq_pts"], minlength=K_BINS).astype(np.float64)
            q_sum = float(np.sum(qb))
            cons_err[c_idx, br] = abs(q_sum - float(p["q_tot"]))
            raw_den = max(float(p["q_raw_cyc_max"]), 1e-12)
            raw_cap_rel_err[c_idx, br] = abs(q_sum - float(p["q_raw_cyc_max"])) / raw_den
            has_reset_mat[c_idx, br] = bool(p["has_active_reset"])

            if q_sum <= 1e-6:
                continue

            branch_valid[c_idx, br] = True
            cap_mask[c_idx, br, :] = True
            q_cyc[c_idx, br, :] = qb.astype(np.float32)
            p_vec = qb / q_sum
            p_cyc[c_idx, br, :] = p_vec.astype(np.float32)
            G_abs_cyc[c_idx, br, :] = np.cumsum(p_vec).astype(np.float32)

            for k in range(K_BINS):
                if float(qb[k]) > 1e-8:
                    nonzero_cap_cnt[br] += 1
                w_arr, w_ok, s_cov, rej = _resample_bin_waveform_q2(
                    p, b7=b7, v_center=vc, v_width=vw, bin_k=k, q_bin_k=float(qb[k]), nom_q=nom_q
                )
                wave[c_idx, br, k] = w_arr
                wave_mask[c_idx, br, k] = w_ok
                seg_cap_cov[c_idx, br, k] = s_cov
                if rej:
                    rej_fake_cnt[br] += 1

        # Strictly causal p_ref from cycles 1..3 ONLY (remain 0.0 + False when missing)
        ref_m = branch_valid[:3, br]
        if np.any(ref_m):
            q_ref = np.mean(q_cyc[:3, br][ref_m].astype(np.float64), axis=0)
            rs = float(np.sum(q_ref))
            if rs > 1e-6:
                p_ref[br] = (q_ref / rs).astype(np.float32)
                p_ref_valid[br] = True

        # Delta_p = p - p_ref and G = cumsum(Delta_p) ONLY when BOTH branch_valid AND p_ref_valid
        if p_ref_valid[br]:
            for c_idx in range(max_cycle):
                if branch_valid[c_idx, br]:
                    dp_v = p_cyc[c_idx, br].astype(np.float64) - p_ref[br].astype(np.float64)
                    dp_cyc[c_idx, br] = dp_v.astype(np.float32)
                    G_cyc[c_idx, br] = np.cumsum(dp_v).astype(np.float32)

    return {
        "wave": wave,
        "wave_mask": wave_mask,
        "cap_mask": cap_mask,
        "seg_cap_cov": seg_cap_cov,
        "branch_valid": branch_valid,
        "p_cyc": p_cyc,
        "dp_cyc": dp_cyc,
        "G_cyc": G_cyc,
        "G_abs_cyc": G_abs_cyc,
        "p_ref": p_ref,
        "p_ref_valid": p_ref_valid,
        "cons_err": cons_err,
        "raw_cap_rel_err": raw_cap_rel_err,
        "has_reset_mat": has_reset_mat,
        "rej_fake_cnt": rej_fake_cnt,
        "nonzero_cap_cnt": nonzero_cap_cnt,
        "t_fallback_cnt": t_fallback_cnt,
    }


def _worker(task: Tuple[Any, ...]) -> Dict[str, Any]:
    sp, idx, fn, ds, pkl_path, nom_q, vmin, vmax = task
    with open(pkl_path, "rb") as f:
        bd = pickle.load(f)
    cycs_le100 = [c for c in bd["cycle_data"] if c.get("cycle_number") is not None and 1 <= int(c["cycle_number"]) <= PREFIX_LEN]
    hyb = extract_cell_q2(cycs_le100, nom_q=nom_q, vmin=vmin, vmax=vmax, alpha_uniform=ALPHA_UNIFORM, max_cycle=PREFIX_LEN)
    uni = extract_cell_q2(cycs_le100, nom_q=nom_q, vmin=vmin, vmax=vmax, alpha_uniform=1.0, max_cycle=PREFIX_LEN)
    return {"sp": sp, "idx": idx, "fn": fn, "ds": ds, "hyb": hyb, "uni": uni}


def run_causal_perturbation_check(wl: Dict[Tuple[str, str], Dict[str, Any]], meta_map: Dict[str, Tuple[float, float, float]]) -> float:
    """Corrupt future cycles (> S) + SOH + EOL on 8 diverse cells x 4 prefixes S={10,25,50,100} and assert diff <= 1e-6."""
    pick_targets = ["CALCE", "HUST", "ISU_ILCC", "MATR", "RWTH", "SNL", "Stanford_2", "Tongji"]
    picked: List[Tuple[str, str, Dict[str, Any]]] = []
    for ds_want in pick_targets:
        for (sp, fn), item in wl.items():
            if sp == "train" and item["dataset"] == ds_want:
                picked.append((sp, fn, item))
                break
    assert len(picked) == 8

    rng = np.random.default_rng(2026)
    max_diff = 0.0
    for _, fn, item in picked:
        with open(item["pkl_path"], "rb") as f:
            bd = pickle.load(f)
        nom_q, vmin, vmax = meta_map[fn]
        clean = extract_cell_q2(bd["cycle_data"], nom_q=nom_q, vmin=vmin, vmax=vmax, alpha_uniform=ALPHA_UNIFORM)
        for S in PREFIX_GRID:
            bd_p = copy.deepcopy(bd)
            bd_p["eol_cycle_number"] = 17
            for cyc in bd_p["cycle_data"]:
                cn = int(cyc.get("cycle_number", 0) or 0)
                if cn > S:
                    for key in ("voltage_in_V", "current_in_A", "charge_capacity_in_Ah", "discharge_capacity_in_Ah", "time_in_s"):
                        if key in cyc and cyc[key] is not None:
                            arr = np.asarray(cyc[key], dtype=np.float64)
                            cyc[key] = arr + rng.normal(0.0, 2.0, size=arr.shape)
            pert = extract_cell_q2(bd_p["cycle_data"], nom_q=nom_q, vmin=vmin, vmax=vmax, alpha_uniform=ALPHA_UNIFORM, max_cycle=S)
            for k in ("wave", "seg_cap_cov", "p_cyc", "dp_cyc", "G_cyc", "G_abs_cyc"):
                d = float(np.max(np.abs(clean[k][:S] - pert[k][:S])))
                max_diff = max(max_diff, d)
            for k in ("wave_mask", "cap_mask", "branch_valid", "p_ref_valid"):
                assert np.array_equal(clean[k][:S] if clean[k].ndim >= 2 else clean[k], pert[k][:S] if pert[k].ndim >= 2 else pert[k])
    assert max_diff <= 1e-6, f"Q2 Causal future perturbation FAILED: max_diff={max_diff}"
    return max_diff


def _pack_split_npz(res_list: List[Dict[str, Any]], variant: str) -> Dict[str, np.ndarray]:
    res_sorted = sorted(res_list, key=lambda r: int(r["idx"]))
    wave = np.stack([r[variant]["wave"] for r in res_sorted], axis=0).astype(np.float32)
    wave_mask = np.stack([r[variant]["wave_mask"] for r in res_sorted], axis=0).astype(bool)
    cap_mask = np.stack([r[variant]["cap_mask"] for r in res_sorted], axis=0).astype(bool)
    seg_cap_cov = np.stack([r[variant]["seg_cap_cov"] for r in res_sorted], axis=0).astype(np.float32)
    branch_valid = np.stack([r[variant]["branch_valid"] for r in res_sorted], axis=0).astype(bool)
    p_cyc = np.stack([r[variant]["p_cyc"] for r in res_sorted], axis=0).astype(np.float32)
    dp_cyc = np.stack([r[variant]["dp_cyc"] for r in res_sorted], axis=0).astype(np.float32)
    G_cyc = np.stack([r[variant]["G_cyc"] for r in res_sorted], axis=0).astype(np.float32)
    G_abs_cyc = np.stack([r[variant]["G_abs_cyc"] for r in res_sorted], axis=0).astype(np.float32)
    p_ref = np.stack([r[variant]["p_ref"] for r in res_sorted], axis=0).astype(np.float32)
    p_ref_valid = np.stack([r[variant]["p_ref_valid"] for r in res_sorted], axis=0).astype(bool)

    assert np.all(np.isfinite(wave)) and np.all(np.isfinite(seg_cap_cov))
    assert np.all(np.isfinite(p_cyc)) and np.all(np.isfinite(dp_cyc)) and np.all(np.isfinite(G_cyc))
    assert float(np.min(p_cyc)) >= -1e-7
    assert float(np.min(seg_cap_cov)) >= 0.0 and float(np.max(seg_cap_cov)) <= 1.0 + 1e-6

    for br in (0, 1):
        m = branch_valid[:, :, br]
        if np.any(m):
            p_sum_err = float(np.max(np.abs(np.sum(p_cyc[:, :, br][m], axis=-1) - 1.0)))
            assert p_sum_err <= 1e-5, f"Internal p conservation failed: {p_sum_err}"
            m_ref = m & p_ref_valid[:, None, br]
            if np.any(m_ref):
                dp_sum_err = float(np.max(np.abs(np.sum(dp_cyc[:, :, br][m_ref], axis=-1))))
                assert dp_sum_err <= 1e-5, f"Delta p zero-sum failed: {dp_sum_err}"
        # Zero-fabrication guarantee on missing references
        no_ref = ~p_ref_valid[:, br]
        if np.any(no_ref):
            assert float(np.max(np.abs(p_ref[no_ref, br]))) == 0.0
            assert float(np.max(np.abs(dp_cyc[no_ref, :, br]))) == 0.0
            assert float(np.max(np.abs(G_cyc[no_ref, :, br]))) == 0.0
        # Zero-fabrication guarantee on ~wave_mask
        assert np.all(cap_mask[:, :, br][wave_mask[:, :, br]])
        assert float(np.max(np.abs(wave[:, :, br][~wave_mask[:, :, br]]))) == 0.0
        assert float(np.max(np.abs(seg_cap_cov[:, :, br][~wave_mask[:, :, br]]))) == 0.0

    return {
        "wave": wave,
        "wave_mask": wave_mask,
        "cap_mask": cap_mask,
        "seg_cap_cov": seg_cap_cov,
        "branch_valid": branch_valid,
        "p_cyc": p_cyc,
        "dp_cyc": dp_cyc,
        "G_cyc": G_cyc,
        "G_abs_cyc": G_abs_cyc,
        "p_ref": p_ref,
        "p_ref_valid": p_ref_valid,
    }


def _summarize_preflight(tr_res: List[Dict[str, Any]], va_res: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for sp_lbl, rlist in (("train", tr_res), ("val", va_res)):
        ds_names = sorted(set(r["ds"] for r in rlist)) + ["ALL"]
        for ds in ds_names:
            sub = rlist if ds == "ALL" else [r for r in rlist if r["ds"] == ds]
            n = len(sub)
            for br_idx, br_name in ((0, "charge"), (1, "discharge")):
                bv = np.stack([r["hyb"]["branch_valid"][:, br_idx] for r in sub], axis=0)
                cm = np.stack([r["hyb"]["cap_mask"][:, br_idx] for r in sub], axis=0)
                wm_h = np.stack([r["hyb"]["wave_mask"][:, br_idx] for r in sub], axis=0)
                wm_u = np.stack([r["uni"]["wave_mask"][:, br_idx] for r in sub], axis=0)
                sc_h = np.stack([r["hyb"]["seg_cap_cov"][:, br_idx] for r in sub], axis=0)
                pc_h = np.stack([r["hyb"]["p_cyc"][:, br_idx] for r in sub], axis=0)
                pref_v = np.array([r["hyb"]["p_ref_valid"][br_idx] for r in sub], dtype=bool)
                cerr = np.stack([r["hyb"]["cons_err"][:, br_idx] for r in sub], axis=0)
                rerr = np.stack([r["hyb"]["raw_cap_rel_err"][:, br_idx] for r in sub], axis=0)
                rset = np.stack([r["hyb"]["has_reset_mat"][:, br_idx] for r in sub], axis=0)

                rej_h = sum(int(r["hyb"]["rej_fake_cnt"][br_idx]) for r in sub)
                nz_h = sum(int(r["hyb"]["nonzero_cap_cnt"][br_idx]) for r in sub)

                rerr_fin = rerr[np.isfinite(rerr)]
                rerr_noreset = rerr[np.isfinite(rerr) & (~rset)]
                cerr_fin = cerr[np.isfinite(cerr)]

                rows.append({
                    "split": sp_lbl,
                    "dataset": ds,
                    "branch": br_name,
                    "n_cells": n,
                    "cell_any_cov_pct": round(float(np.mean(np.any(bv, axis=1)) * 100.0), 2),
                    "cyc_cov_le100_pct": round(float(np.mean(bv) * 100.0), 2),
                    "p_ref_valid_pct": round(float(np.mean(pref_v) * 100.0), 2),
                    "wave_cov_on_cap_hyb_pct": round(float(np.mean(wm_h[cm]) * 100.0), 2) if np.any(cm) else "",
                    "wave_cov_on_cap_uni_pct": round(float(np.mean(wm_u[cm]) * 100.0), 2) if np.any(cm) else "",
                    "fake_wave_rejected_pct": round(100.0 * rej_h / max(nz_h, 1), 3),
                    "zero_cap_bin_hyb_pct": round(float(np.mean(pc_h[bv] <= 1e-8) * 100.0), 2) if np.any(bv) else "",
                    "seg_cap_cov_mean": round(float(np.mean(sc_h[wm_h])), 4) if np.any(wm_h) else "",
                    "cons_err_max": round(float(np.max(cerr_fin)), 8) if cerr_fin.size > 0 else "",
                    "raw_cap_rel_err_p50_pct": round(float(np.percentile(rerr_fin, 50) * 100.0), 4) if rerr_fin.size > 0 else "",
                    "raw_cap_rel_err_p95_pct": round(float(np.percentile(rerr_fin, 95) * 100.0), 4) if rerr_fin.size > 0 else "",
                    "raw_cap_rel_err_noreset_p95_pct": round(float(np.percentile(rerr_noreset, 95) * 100.0), 4) if rerr_noreset.size > 0 else "",
                })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase Q2 Stage 1 Scale-Consistent Waveform Extraction")
    parser.add_argument("--bundle", type=str, default=str(DEFAULT_BUNDLE_PATH))
    parser.add_argument("--meta", type=str, default=str(DEFAULT_META_PATH))
    parser.add_argument("--out-hybrid", type=str, default=str(DEFAULT_Q2_HYBRID_NPZ))
    parser.add_argument("--out-uniform", type=str, default=str(DEFAULT_Q2_UNIFORM_NPZ))
    parser.add_argument("--diag-json", type=str, default=str(DEFAULT_Q2_DIAG_JSON))
    parser.add_argument("--report-dir", type=str, default=str(DEFAULT_Q2_REPORT_DIR))
    parser.add_argument("--workers", type=int, default=min(12, max(1, (os.cpu_count() or 4) - 2)))
    args = parser.parse_args()

    t0 = time.perf_counter()
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    Path(args.out_hybrid).parent.mkdir(parents=True, exist_ok=True)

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
            assert math.isfinite(nq) and nq > 1e-4, f"Missing/invalid nom_q for {fn}: {nq}"
            meta_map[fn] = (nq, vm, vx)
            tasks.append((sp, i, fn, dss[i], item["pkl_path"], nq, vm, vx))

    print("[Q2 Stage 1] Running causal future perturbation check on 8 diverse cells...")
    causal_max_diff = run_causal_perturbation_check(wl, meta_map)
    print(f"[Q2 Stage 1] Causal future perturbation PASS: max_diff={causal_max_diff:.3e} <= 1e-6")

    print(f"[Q2 Stage 1] Extracting {len(tasks)} cells (<=100 cycles) with {args.workers} workers...")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(_worker, tasks, chunksize=8))

    tr_res = [r for r in results if r["sp"] == "train"]
    va_res = [r for r in results if r["sp"] == "val"]
    assert len(tr_res) == 578 and len(va_res) == 183

    tr_id_sha = compute_ordered_id_sha256(bundle["train"]["file_name"])
    va_id_sha = compute_ordered_id_sha256(bundle["val"]["file_name"])

    for variant, out_path in (("hyb", Path(args.out_hybrid)), ("uni", Path(args.out_uniform))):
        tr_d = _pack_split_npz(tr_res, variant)
        va_d = _pack_split_npz(va_res, variant)
        payload: Dict[str, Any] = {
            "test_accessed": np.asarray([False]),
            "variant": np.asarray([variant]),
            "alpha_uniform": np.asarray([ALPHA_UNIFORM if variant == "hyb" else 1.0], dtype=np.float32),
            "train_ordered_id_sha256": np.asarray([tr_id_sha]),
            "val_ordered_id_sha256": np.asarray([va_id_sha]),
            "causal_max_diff": np.asarray([causal_max_diff], dtype=np.float64),
        }
        for k, v in tr_d.items():
            payload[f"train_{k}"] = v
        for k, v in va_d.items():
            payload[f"val_{k}"] = v
        np.savez_compressed(out_path, **payload)
        print(f"  saved {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")

    preflight_rows = _summarize_preflight(tr_res, va_res)
    _write_csv(report_dir / "stage1_preflight.csv", preflight_rows)
    all_rows = [r for r in preflight_rows if r["dataset"] == "ALL"]
    elapsed = time.perf_counter() - t0
    write_strict_json(Path(args.diag_json), {
        "test_accessed": False,
        "causal_max_diff": causal_max_diff,
        "elapsed_sec": round(elapsed, 2),
        "all_rows": all_rows,
    })
    print(f"[Q2 Stage 1 DONE] {elapsed:.1f}s -> reports/phase_q2/stage1_preflight.csv")
    for r in all_rows:
        print(" ", r)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Phase Q1 Stage 1: Raw Charge/Discharge Dual-Branch Waveform Extraction & Causal Preflight.

Strict Redlines:
  - Whitelisted train (578) + val (183) ONLY via load_train_val_whitelist; ZERO access to sealed test (171).
  - Read ONLY cycles 1 <= cycle_number <= 100.
  - Separate Charge (br=0) & Discharge (br=1) branch parsing:
      * K=8 regions, L=16 capacity-progress resampling within dominant contiguous run (NO cross-gap interp).
      * Hybrid boundaries from cycles 1..3 ONLY: b_k = 0.9*Quantile(k/8) + 0.1*UniformEdge(k/8) (open outer bins).
      * Uniform comparison boundaries (for Arm Q0): b_k = UniformEdge(k/8).
      * NEVER perturb duplicate boundaries; record low-resolution / empty bins.
      * Separate cap_mask[c, br, k] (true zero-capacity bins remain cap_mask=True) vs wave_mask[c, br, k].
      * Compute p, Delta_p = p - p_ref, G = cumsum(Delta_p), G_abs = cumsum(p).
  - Hard assertions:
      * Future perturbation invariance <= 1e-6 across 8 diverse cells x 4 prefixes S={10,25,50,100}.
      * Probability & zero-sum conservation <= 1e-5, zero NaN/Inf on valid masks.
  - Outputs:
      * scratch/qemamba_hybrid_notest.npz & scratch/qemamba_uniform_notest.npz
      * reports/phase_q1/stage1_preflight.csv & reports/phase_q1/stage1_audit.md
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

L_RESAMPLE = 16
N_BRANCHES = 2
C_WAVE = 6
ALPHA_UNIFORM = 0.1
QUANTILE_PROBS = np.array([k / float(K_BINS) for k in range(1, K_BINS)], dtype=np.float64)

DEFAULT_META_PATH = REPO_ROOT / ".cache" / "phase3x_raw_meta_ir.pt"
DEFAULT_HYBRID_NPZ = DEFAULT_BUNDLE_PATH.parent / "qemamba_hybrid_notest.npz"
DEFAULT_UNIFORM_NPZ = DEFAULT_BUNDLE_PATH.parent / "qemamba_uniform_notest.npz"
DEFAULT_DIAG_JSON = DEFAULT_BUNDLE_PATH.parent / "qemamba_stage1_diag.json"
DEFAULT_REPORT_DIR = REPO_ROOT / "reports" / "phase_q1"


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _norm_entropy(p: np.ndarray) -> float:
    pf = np.asarray(p, dtype=np.float64)
    s = float(np.sum(pf))
    if s <= 1e-12:
        return float("nan")
    pn = np.clip(pf / s, 1e-15, None)
    return float(-np.sum(pn * np.log(pn)) / math.log(float(K_BINS)))


def _parse_cycle_branch(
    cyc: Dict[str, Any],
    br: int,
    nom_q: float,
) -> Optional[Dict[str, Any]]:
    """Extract clean active samples, reset-aware monotone Q_cum, dQ, and CV fraction for branch br (0=chg, 1=dis)."""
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

    has_cur = cur.size == n_pts and np.any(np.isfinite(cur))
    if has_cur:
        cur_ok = np.isfinite(cur) & (np.abs(cur) <= 500.0)
        if br == 0:
            active_mask = fin_vq & cur_ok & (cur > 1e-4)
        else:
            active_mask = fin_vq & cur_ok & (cur < -1e-4)
        if not np.any(active_mask):
            active_mask = fin_vq & (q_arr > 0.0) & cur_ok
    else:
        cur_ok = np.ones(n_pts, dtype=bool)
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

    # Reset-aware cumulative positive capacity (matching CSGEL & VRCSS logic)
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

    # Build monotone cumulative capacity trace aligned with sample indices 0..idx.size-1
    q_cum = np.empty(idx.size, dtype=np.float64)
    q_cum[0] = q_init
    q_cum[1:] = q_init + np.cumsum(dq)
    q_tot = float(q_cum[-1])
    if q_tot <= 1e-6:
        return None

    pos_inc = np.isfinite(v_pts) & np.isfinite(dq_pts) & (dq_pts > 0.0)
    if not np.any(pos_inc):
        return None

    # CV capacity fraction telemetry (charge branch only)
    cv_frac = 0.0
    if br == 0 and has_cur and np.any(i_b > 1e-4):
        v_max_c = float(np.max(v_b))
        cc_cand = i_b[(v_b < v_max_c - 0.05) & (i_b > 1e-4)]
        i_cc_med = float(np.median(cc_cand)) if cc_cand.size >= 3 else float(np.percentile(i_b[i_b > 1e-4], 75))
        cv_pts_mask = (v_b >= v_max_c - 0.015) & (i_b < 0.8 * i_cc_med) & (i_b > 1e-4)
        cv_step_mask = cv_pts_mask[1:]
        cv_q = float(np.sum(dq[cv_step_mask]))
        if q_init > 0.0 and cv_pts_mask[0]:
            cv_q += q_init
        cv_frac = cv_q / q_tot

    return {
        "orig_idx": idx,
        "v_b": v_b,
        "i_b": i_b,
        "q_cum": q_cum,
        "t_rel": t_rel,
        "med_dt": med_dt,
        "t_fallback": t_fallback,
        "dq_steps": dq,
        "q_init": q_init,
        "v_pts": v_pts[pos_inc],
        "dq_pts": dq_pts[pos_inc],
        "q_tot": q_tot,
        "cv_frac": cv_frac,
    }


def _compute_branch_edges_1to3(
    parsed_1to3: List[Optional[Dict[str, Any]]],
    br: int,
    fallback_vmin: float,
    fallback_vmax: float,
    alpha_uniform: float,
) -> Dict[str, Any]:
    """Compute frozen 7 interior edges from cycles 1..3 ONLY (open outer bins, NEVER perturb ties)."""
    vs_list: List[np.ndarray] = []
    ws_list: List[np.ndarray] = []
    for p in parsed_1to3:
        if p is not None:
            vs_list.append(p["v_pts"])
            ws_list.append(p["dq_pts"])

    if not vs_list:
        v_lo = float(fallback_vmin) if math.isfinite(fallback_vmin) else 2.5
        v_hi = float(fallback_vmax) if math.isfinite(fallback_vmax) and fallback_vmax > v_lo + 0.1 else v_lo + 1.5
        b7 = np.linspace(v_lo, v_hi, K_BINS + 1, dtype=np.float64)[1:-1]
        e9 = np.concatenate([[v_lo], b7, [v_hi]])
        return {
            "b7": b7,
            "v_lo": v_lo,
            "v_hi": v_hi,
            "v_center": (0.5 * (e9[:-1] + e9[1:])).astype(np.float32),
            "v_width": np.maximum(e9[1:] - e9[:-1], 0.0).astype(np.float32),
            "eff_rank": 1,
            "has_dup": False,
            "low_res_bins": np.zeros(K_BINS, dtype=bool),
            "edges_ok": False,
        }

    v_cat = np.concatenate(vs_list)
    w_cat = np.concatenate(ws_list)
    tot_w = float(np.sum(w_cat))
    v_lo = float(np.min(v_cat))
    v_hi = float(np.max(v_cat))
    if v_hi <= v_lo + 1e-6 or tot_w <= 1e-12:
        v_hi = max(v_hi, v_lo + 0.5)
        b7 = np.linspace(v_lo, v_hi, K_BINS + 1, dtype=np.float64)[1:-1]
        e9 = np.concatenate([[v_lo], b7, [v_hi]])
        return {
            "b7": b7,
            "v_lo": v_lo,
            "v_hi": v_hi,
            "v_center": (0.5 * (e9[:-1] + e9[1:])).astype(np.float32),
            "v_width": np.maximum(e9[1:] - e9[:-1], 0.0).astype(np.float32),
            "eff_rank": 1,
            "has_dup": True,
            "low_res_bins": np.ones(K_BINS, dtype=bool),
            "edges_ok": False,
        }

    order = np.argsort(v_cat, kind="mergesort")
    v_s = v_cat[order]
    w_s = w_cat[order]
    cum_w = np.cumsum(w_s) / tot_w

    idx = np.clip(np.searchsorted(cum_w, QUANTILE_PROBS, side="left"), 0, v_s.size - 1)
    q_edges = v_s[idx].astype(np.float64)
    u_edges = np.linspace(v_lo, v_hi, K_BINS + 1, dtype=np.float64)[1:-1]

    b7 = (1.0 - alpha_uniform) * q_edges + alpha_uniform * u_edges
    # Record low-resolution regions on pure quantiles AND final blended edges
    has_dup_q = bool(np.any(np.diff(q_edges) <= 1e-6))
    eff_rank_q = 1 + int(np.unique(np.round(q_edges, 6)).size)

    e_lo = np.concatenate([[min(v_lo, float(b7[0]))], b7])
    e_hi = np.concatenate([b7, [max(v_hi, float(b7[-1]))]])
    v_center = (0.5 * (e_lo + e_hi)).astype(np.float32)
    v_width = np.maximum(e_hi - e_lo, 0.0).astype(np.float32)
    low_res_bins = (e_hi - e_lo) <= 1e-5
    if alpha_uniform == 0.0:
        # Pure quantile low res flags exact ties
        pass
    # Also flag pure-quantile ties on interior boundaries
    q_e9 = np.concatenate([[v_lo], q_edges, [v_hi]])
    q_low_res = (q_e9[1:] - q_e9[:-1]) <= 1e-5

    return {
        "b7": b7,
        "v_lo": v_lo,
        "v_hi": v_hi,
        "v_center": v_center,
        "v_width": v_width,
        "eff_rank_q": eff_rank_q,
        "eff_rank_b": 1 + int(np.unique(np.round(b7, 6)).size),
        "has_dup_q": has_dup_q,
        "low_res_bins": low_res_bins | q_low_res,
        "edges_ok": True,
    }


def _resample_bin_waveform(
    parsed: Dict[str, Any],
    b7: np.ndarray,
    v_center: np.ndarray,
    v_width: np.ndarray,
    bin_k: int,
    q_bin_k: float,
) -> Tuple[np.ndarray, bool]:
    """Resample dominant contiguous run inside bin_k onto L=16 local capacity-progress grid (NO cross-gap interp)."""
    out = np.zeros((L_RESAMPLE, C_WAVE), dtype=np.float32)
    if q_bin_k <= 1e-8:
        return out, False

    v_b = parsed["v_b"]
    bins_pts = np.searchsorted(b7, v_b, side="left")
    pos = np.flatnonzero(bins_pts == bin_k)
    if pos.size == 0:
        return out, False

    orig_idx = parsed["orig_idx"]
    t_rel = parsed["t_rel"]
    q_cum = parsed["q_cum"]
    i_b = parsed["i_b"]
    gap_thresh_s = max(600.0, 20.0 * float(parsed["med_dt"]))

    # Split pos into contiguous runs (consecutive original array indices AND consecutive active positions AND no large time jump)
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

    # Pick dominant contiguous run by max accumulated capacity gain (tie-break: max length)
    best_seg = None
    best_key = (-1.0, -1)
    for s_i in range(len(splits) - 1):
        seg = pos[splits[s_i] : splits[s_i + 1]]
        dq_seg = float(q_cum[seg[-1]] - q_cum[seg[0]]) if seg.size >= 2 else 0.0
        key = (dq_seg, int(seg.size))
        if key > best_key:
            best_key = key
            best_seg = seg

    assert best_seg is not None and best_seg.size >= 1
    seg = best_seg
    v_s = v_b[seg]
    i_s = i_b[seg]
    q_s = q_cum[seg]
    t_s = t_rel[seg]
    u_grid = np.linspace(0.0, 1.0, L_RESAMPLE, dtype=np.float64)

    dq_span = float(q_s[-1] - q_s[0]) if seg.size >= 2 else 0.0
    dt_span = float(t_s[-1] - t_s[0]) if seg.size >= 2 else 0.0

    if seg.size >= 2 and dq_span > 1e-8:
        coord = (q_s - q_s[0]) / dq_span
        keep = np.concatenate([[True], np.diff(coord) > 1e-12])
        coord_u = coord[keep]
        if coord_u.size >= 2:
            out[:, 0] = np.interp(u_grid, coord_u, v_s[keep]).astype(np.float32)
            out[:, 1] = np.interp(u_grid, coord_u, i_s[keep]).astype(np.float32)
            out[:, 2] = np.interp(u_grid, coord_u, q_s[keep]).astype(np.float32)
            out[:, 3] = np.interp(u_grid, coord_u, t_s[keep]).astype(np.float32)
        else:
            out[:, 0] = float(v_s[0])
            out[:, 1] = float(i_s[0])
            out[:, 2] = float(q_s[0])
            out[:, 3] = float(t_s[0])
    elif seg.size >= 2 and dt_span > 1e-8:
        coord = (t_s - t_s[0]) / dt_span
        keep = np.concatenate([[True], np.diff(coord) > 1e-12])
        coord_u = coord[keep]
        if coord_u.size >= 2:
            out[:, 0] = np.interp(u_grid, coord_u, v_s[keep]).astype(np.float32)
            out[:, 1] = np.interp(u_grid, coord_u, i_s[keep]).astype(np.float32)
            out[:, 2] = np.interp(u_grid, coord_u, q_s[keep]).astype(np.float32)
            out[:, 3] = np.interp(u_grid, coord_u, t_s[keep]).astype(np.float32)
        else:
            out[:, 0] = float(v_s[0])
            out[:, 1] = float(i_s[0])
            out[:, 2] = float(q_s[0])
            out[:, 3] = float(t_s[0])
    else:
        out[:, 0] = float(v_s[0])
        out[:, 1] = float(i_s[0])
        out[:, 2] = float(q_s[0])
        out[:, 3] = float(t_s[0])

    out[:, 4] = float(v_center[bin_k])
    out[:, 5] = float(v_width[bin_k])
    return out, True


def extract_cell_dual_branch(
    cycles: List[Dict[str, Any]],
    nom_q: float,
    vmin: float,
    vmax: float,
    alpha_uniform: float,
    max_cycle: int = PREFIX_LEN,
) -> Dict[str, Any]:
    """Strictly causal (<= max_cycle) dual-branch waveform + capacity extraction for one cell."""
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
            parsed_by_br[br][cn - 1] = _parse_cycle_branch(c_obj, br=br, nom_q=nom_q)

    wave = np.zeros((max_cycle, N_BRANCHES, K_BINS, L_RESAMPLE, C_WAVE), dtype=np.float32)
    wave_mask = np.zeros((max_cycle, N_BRANCHES, K_BINS), dtype=bool)
    cap_mask = np.zeros((max_cycle, N_BRANCHES, K_BINS), dtype=bool)
    branch_valid = np.zeros((max_cycle, N_BRANCHES), dtype=bool)

    q_cyc = np.zeros((max_cycle, N_BRANCHES, K_BINS), dtype=np.float32)
    p_cyc = np.zeros((max_cycle, N_BRANCHES, K_BINS), dtype=np.float32)
    dp_cyc = np.zeros((max_cycle, N_BRANCHES, K_BINS), dtype=np.float32)
    G_cyc = np.zeros((max_cycle, N_BRANCHES, K_BINS), dtype=np.float32)
    G_abs_cyc = np.zeros((max_cycle, N_BRANCHES, K_BINS), dtype=np.float32)
    p_ref = np.full((N_BRANCHES, K_BINS), 1.0 / K_BINS, dtype=np.float32)
    p_ref_valid = np.zeros(N_BRANCHES, dtype=bool)

    cons_err = np.full((max_cycle, N_BRANCHES), np.nan, dtype=np.float64)
    cv_frac = np.full(max_cycle, np.nan, dtype=np.float64)
    t_fallback_cnt = 0
    low_res_rate = np.zeros(N_BRANCHES, dtype=np.float64)
    edges_ok = np.zeros(N_BRANCHES, dtype=bool)
    eff_rank_q = np.zeros(N_BRANCHES, dtype=np.int32)

    for br in (0, 1):
        ed = _compute_branch_edges_1to3(parsed_by_br[br][:3], br=br, fallback_vmin=vmin, fallback_vmax=vmax, alpha_uniform=alpha_uniform)
        b7 = ed["b7"]
        vc = ed["v_center"]
        vw = ed["v_width"]
        edges_ok[br] = bool(ed["edges_ok"])
        eff_rank_q[br] = int(ed["eff_rank_q"]) if "eff_rank_q" in ed else int(ed["eff_rank"])
        low_res_rate[br] = float(np.mean(ed["low_res_bins"]))

        for c_idx in range(max_cycle):
            p = parsed_by_br[br][c_idx]
            if p is None:
                continue
            if p["t_fallback"]:
                t_fallback_cnt += 1
            if br == 0:
                cv_frac[c_idx] = float(p["cv_frac"])
            bins_inc = np.searchsorted(b7, p["v_pts"], side="left")
            qb = np.bincount(bins_inc, weights=p["dq_pts"], minlength=K_BINS).astype(np.float64)
            q_sum = float(np.sum(qb))
            cons_err[c_idx, br] = abs(q_sum - float(p["q_tot"]))
            if q_sum <= 1e-6:
                continue

            branch_valid[c_idx, br] = True
            cap_mask[c_idx, br, :] = True
            q_cyc[c_idx, br, :] = qb.astype(np.float32)
            p_vec = qb / q_sum
            p_cyc[c_idx, br, :] = p_vec.astype(np.float32)
            G_abs_cyc[c_idx, br, :] = np.cumsum(p_vec).astype(np.float32)

            for k in range(K_BINS):
                w_arr, w_ok = _resample_bin_waveform(p, b7=b7, v_center=vc, v_width=vw, bin_k=k, q_bin_k=float(qb[k]))
                wave[c_idx, br, k] = w_arr
                wave_mask[c_idx, br, k] = w_ok

        # Causal reference p_ref from cycles 1..3 ONLY
        ref_m = branch_valid[:3, br]
        if np.any(ref_m):
            q_ref = np.mean(q_cyc[:3, br][ref_m].astype(np.float64), axis=0)
            rs = float(np.sum(q_ref))
            if rs > 1e-6:
                p_ref_vec = q_ref / rs
                p_ref[br] = p_ref_vec.astype(np.float32)
                p_ref_valid[br] = True

        # Delta_p = p - p_ref and G = cumsum(Delta_p) on valid cycles
        for c_idx in range(max_cycle):
            if branch_valid[c_idx, br]:
                dp_v = p_cyc[c_idx, br].astype(np.float64) - p_ref[br].astype(np.float64)
                dp_cyc[c_idx, br] = dp_v.astype(np.float32)
                G_cyc[c_idx, br] = np.cumsum(dp_v).astype(np.float32)

    return {
        "wave": wave,
        "wave_mask": wave_mask,
        "cap_mask": cap_mask,
        "branch_valid": branch_valid,
        "p_cyc": p_cyc,
        "dp_cyc": dp_cyc,
        "G_cyc": G_cyc,
        "G_abs_cyc": G_abs_cyc,
        "p_ref": p_ref,
        "p_ref_valid": p_ref_valid,
        "cons_err": cons_err,
        "cv_frac": cv_frac,
        "t_fallback_cnt": t_fallback_cnt,
        "low_res_rate": low_res_rate,
        "edges_ok": edges_ok,
        "eff_rank_q": eff_rank_q,
    }


def _worker(task: Tuple[Any, ...]) -> Dict[str, Any]:
    sp, idx, fn, ds, pkl_path, nom_q, vmin, vmax = task
    with open(pkl_path, "rb") as f:
        bd = pickle.load(f)
    # Truncate strictly to cycle_number <= 100
    cycs_le100 = [c for c in bd["cycle_data"] if c.get("cycle_number") is not None and 1 <= int(c["cycle_number"]) <= PREFIX_LEN]
    hyb = extract_cell_dual_branch(cycs_le100, nom_q=nom_q, vmin=vmin, vmax=vmax, alpha_uniform=ALPHA_UNIFORM, max_cycle=PREFIX_LEN)
    uni = extract_cell_dual_branch(cycs_le100, nom_q=nom_q, vmin=vmin, vmax=vmax, alpha_uniform=1.0, max_cycle=PREFIX_LEN)
    return {"sp": sp, "idx": idx, "fn": fn, "ds": ds, "hyb": hyb, "uni": uni}


def run_causal_perturbation_check(wl: Dict[Tuple[str, str], Dict[str, Any]], meta_map: Dict[str, Tuple[float, float, float]]) -> float:
    """Corrupt future cycles (> S) V/I/Qc/Qd/T + SOH + EOL on 8 diverse cells x 4 prefixes and assert diff <= 1e-6."""
    pick_targets = ["CALCE", "HUST", "ISU_ILCC", "MATR", "RWTH", "SNL", "Stanford_2", "Tongji"]
    picked: List[Tuple[str, str, Dict[str, Any]]] = []
    for ds_want in pick_targets:
        for (sp, fn), item in wl.items():
            if sp == "train" and item["dataset"] == ds_want:
                picked.append((sp, fn, item))
                break
    assert len(picked) == 8, f"Expected 8 diverse cells, got {len(picked)}"

    rng = np.random.default_rng(2026)
    max_diff = 0.0
    for sp, fn, item in picked:
        with open(item["pkl_path"], "rb") as f:
            bd = pickle.load(f)
        nom_q, vmin, vmax = meta_map[fn]
        clean = extract_cell_dual_branch(bd["cycle_data"], nom_q=nom_q, vmin=vmin, vmax=vmax, alpha_uniform=ALPHA_UNIFORM)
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
            pert = extract_cell_dual_branch(bd_p["cycle_data"], nom_q=nom_q, vmin=vmin, vmax=vmax, alpha_uniform=ALPHA_UNIFORM, max_cycle=S)
            for k in ("wave", "p_cyc", "dp_cyc", "G_cyc", "G_abs_cyc"):
                d = float(np.max(np.abs(clean[k][:S] - pert[k][:S])))
                max_diff = max(max_diff, d)
            for k in ("wave_mask", "cap_mask", "branch_valid"):
                assert np.array_equal(clean[k][:S], pert[k][:S]), f"Mask mismatch under future perturbation {fn} S={S} {k}"
    assert max_diff <= 1e-6, f"Causal future perturbation FAILED: max_diff={max_diff}"
    return max_diff


def _pack_split_npz(res_list: List[Dict[str, Any]], variant: str) -> Dict[str, np.ndarray]:
    res_sorted = sorted(res_list, key=lambda r: int(r["idx"]))
    n = len(res_sorted)
    wave = np.stack([r[variant]["wave"] for r in res_sorted], axis=0).astype(np.float32)
    wave_mask = np.stack([r[variant]["wave_mask"] for r in res_sorted], axis=0).astype(bool)
    cap_mask = np.stack([r[variant]["cap_mask"] for r in res_sorted], axis=0).astype(bool)
    branch_valid = np.stack([r[variant]["branch_valid"] for r in res_sorted], axis=0).astype(bool)
    p_cyc = np.stack([r[variant]["p_cyc"] for r in res_sorted], axis=0).astype(np.float32)
    dp_cyc = np.stack([r[variant]["dp_cyc"] for r in res_sorted], axis=0).astype(np.float32)
    G_cyc = np.stack([r[variant]["G_cyc"] for r in res_sorted], axis=0).astype(np.float32)
    G_abs_cyc = np.stack([r[variant]["G_abs_cyc"] for r in res_sorted], axis=0).astype(np.float32)
    p_ref = np.stack([r[variant]["p_ref"] for r in res_sorted], axis=0).astype(np.float32)
    p_ref_valid = np.stack([r[variant]["p_ref_valid"] for r in res_sorted], axis=0).astype(bool)

    # Hard NaN/Inf & conservation checks
    assert np.all(np.isfinite(wave)), "Non-finite wave entries found!"
    assert np.all(np.isfinite(p_cyc)) and np.all(np.isfinite(dp_cyc)) and np.all(np.isfinite(G_cyc)), "Non-finite p/dp/G found!"
    assert float(np.min(p_cyc)) >= -1e-7, f"Negative bin probability found: {np.min(p_cyc)}"
    for br in (0, 1):
        m = branch_valid[:, :, br]
        if np.any(m):
            p_sum_err = float(np.max(np.abs(np.sum(p_cyc[:, :, br][m], axis=-1) - 1.0)))
            dp_sum_err = float(np.max(np.abs(np.sum(dp_cyc[:, :, br][m], axis=-1))))
            assert p_sum_err <= 1e-5, f"p conservation error > 1e-5: {p_sum_err}"
            assert dp_sum_err <= 1e-5, f"Delta p zero-sum error > 1e-5: {dp_sum_err}"
            # wave_mask can only be True when cap_mask is True
            assert np.all(cap_mask[:, :, br][wave_mask[:, :, br]]), "wave_mask=True where cap_mask=False!"
            # If wave_mask is False, wave must be all 0.0
            assert float(np.max(np.abs(wave[:, :, br][~wave_mask[:, :, br]]))) == 0.0

    return {
        "wave": wave,
        "wave_mask": wave_mask,
        "cap_mask": cap_mask,
        "branch_valid": branch_valid,
        "p_cyc": p_cyc,
        "dp_cyc": dp_cyc,
        "G_cyc": G_cyc,
        "G_abs_cyc": G_abs_cyc,
        "p_ref": p_ref,
        "p_ref_valid": p_ref_valid,
    }


def _summarize_preflight(
    tr_res: List[Dict[str, Any]],
    va_res: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for sp_lbl, rlist in (("train", tr_res), ("val", va_res)):
        ds_names = sorted(set(r["ds"] for r in rlist)) + ["ALL"]
        for ds in ds_names:
            sub = rlist if ds == "ALL" else [r for r in rlist if r["ds"] == ds]
            n = len(sub)
            for br_idx, br_name in ((0, "charge"), (1, "discharge")):
                bv = np.stack([r["hyb"]["branch_valid"][:, br_idx] for r in sub], axis=0)  # [n, 100]
                cm = np.stack([r["hyb"]["cap_mask"][:, br_idx] for r in sub], axis=0)      # [n, 100, 8]
                wm = np.stack([r["hyb"]["wave_mask"][:, br_idx] for r in sub], axis=0)     # [n, 100, 8]
                pc_h = np.stack([r["hyb"]["p_cyc"][:, br_idx] for r in sub], axis=0)
                pc_u = np.stack([r["uni"]["p_cyc"][:, br_idx] for r in sub], axis=0)
                cerr = np.stack([r["hyb"]["cons_err"][:, br_idx] for r in sub], axis=0)

                cell_cov_100 = float(np.mean(np.any(bv, axis=1)) * 100.0)
                cyc_cov_100 = float(np.mean(bv) * 100.0)
                cyc_cov_10 = float(np.mean(bv[:, :10]) * 100.0)
                # Empty zero-cap bin rate among valid cycle-branch observations
                empty_bin_hyb = float(np.mean(pc_h[bv] <= 1e-8) * 100.0) if np.any(bv) else float("nan")
                empty_bin_uni = float(np.mean(pc_u[bv] <= 1e-8) * 100.0) if np.any(bv) else float("nan")
                wave_cov_on_valid = float(np.mean(wm[cm]) * 100.0) if np.any(cm) else float("nan")
                low_res_pct = float(np.mean([r["hyb"]["low_res_rate"][br_idx] for r in sub]) * 100.0)
                eff_rank_mean = float(np.mean([r["hyb"]["eff_rank_q"][br_idx] for r in sub]))

                ent_h = [_norm_entropy(pc_h[i, c]) for i, c in zip(*np.where(bv))]
                ent_u = [_norm_entropy(pc_u[i, c]) for i, c in zip(*np.where(np.stack([r["uni"]["branch_valid"][:, br_idx] for r in sub], axis=0)))]
                cerr_fin = cerr[np.isfinite(cerr)]
                cv_str = ""
                if br_idx == 0:
                    cv_all = np.concatenate([r["hyb"]["cv_frac"] for r in sub])
                    cv_fin = cv_all[np.isfinite(cv_all)]
                    cv_str = round(float(np.mean(cv_fin)) * 100.0, 2) if cv_fin.size > 0 else float("nan")

                rows.append({
                    "split": sp_lbl,
                    "dataset": ds,
                    "branch": br_name,
                    "n_cells": n,
                    "cell_any_cov_pct": round(cell_cov_100, 2),
                    "cyc_cov_le100_pct": round(cyc_cov_100, 2),
                    "cyc_cov_le10_pct": round(cyc_cov_10, 2),
                    "wave_cov_on_cap_pct": round(wave_cov_on_valid, 2) if math.isfinite(wave_cov_on_valid) else "",
                    "empty_bin_hyb_pct": round(empty_bin_hyb, 2) if math.isfinite(empty_bin_hyb) else "",
                    "empty_bin_uni_pct": round(empty_bin_uni, 2) if math.isfinite(empty_bin_uni) else "",
                    "low_res_bin_pct": round(low_res_pct, 2),
                    "eff_rank_q_mean": round(eff_rank_mean, 3),
                    "norm_entropy_uni": round(float(np.nanmean(ent_u)), 4) if ent_u else "",
                    "norm_entropy_hyb": round(float(np.nanmean(ent_h)), 4) if ent_h else "",
                    "cons_err_max": round(float(np.max(cerr_fin)), 8) if cerr_fin.size > 0 else "",
                    "cv_cap_frac_pct": cv_str,
                })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase Q1 Stage 1 Dual-Branch Waveform Extraction")
    parser.add_argument("--bundle", type=str, default=str(DEFAULT_BUNDLE_PATH))
    parser.add_argument("--meta", type=str, default=str(DEFAULT_META_PATH))
    parser.add_argument("--out-hybrid", type=str, default=str(DEFAULT_HYBRID_NPZ))
    parser.add_argument("--out-uniform", type=str, default=str(DEFAULT_UNIFORM_NPZ))
    parser.add_argument("--diag-json", type=str, default=str(DEFAULT_DIAG_JSON))
    parser.add_argument("--report-dir", type=str, default=str(DEFAULT_REPORT_DIR))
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
            meta_map[fn] = (nq, vm, vx)
            tasks.append((sp, i, fn, dss[i], item["pkl_path"], nq, vm, vx))

    print(f"[Stage 1] Running causal future perturbation check on 8 diverse cells...")
    causal_max_diff = run_causal_perturbation_check(wl, meta_map)
    print(f"[Stage 1] Causal future perturbation PASS: max_diff={causal_max_diff:.3e} <= 1e-6")

    print(f"[Stage 1] Extracting {len(tasks)} train+val cells (<=100 cycles) with {args.workers} workers...")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(_worker, tasks, chunksize=8))

    tr_res = [r for r in results if r["sp"] == "train"]
    va_res = [r for r in results if r["sp"] == "val"]
    assert len(tr_res) == 578 and len(va_res) == 183

    tr_id_sha = compute_ordered_id_sha256(bundle["train"]["file_name"])
    va_id_sha = compute_ordered_id_sha256(bundle["val"]["file_name"])
    assert tr_id_sha == bundle["train_ordered_id_sha256"]
    assert va_id_sha == bundle["val_ordered_id_sha256"]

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
    t_fb_tot = sum(r["hyb"]["t_fallback_cnt"] for r in results)
    elapsed = time.perf_counter() - t0

    md_lines = [
        "# Phase Q1 Stage 1: 原始双模态波形提取与因果预检报告",
        "",
        f"- **数据范围**: `Train = 578`, `Val = 183`（严格通过白名单读取原始 `.pkl` 前 `<=100` 圈；`test_accessed = False`，零访问封存 `171` 颗 test）",
        f"- **分桶配置**: `K = 8`, `L = 16`, 混合分位 `b_k = 0.9*Quantile(k/8) + 0.1*UniformEdge(k/8)`（`Q0` 对比纯等宽分桶），仅由 cycles `1..3` 构造且零人工扰动重复边界，开放首尾桶",
        f"- **时间轴缺失兜底次数**: `{t_fb_tot}` 圈-分支",
        f"- **因果扰动硬门禁（8 颗跨化学体系电芯 × 4 前缀）**: `max|diff| = {causal_max_diff:.3e} <= 1e-6` (**PASS**)",
        f"- **提取耗时**: `{elapsed:.1f} s`",
        "",
        "## 全局统计摘要（Train 578 / Val 183）",
        "",
        "| Split | Branch | 电芯覆盖 (%) | 循环覆盖<=100 (%) | 有效容量上波形覆盖 (%) | 空桶率 Hyb/Uni (%) | 归一化熵 Uni -> Hyb | CV 容量占比 (%) | 最大守恒误差 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_rows:
        md_lines.append(
            f"| {r['split']} | {r['branch']} | {r['cell_any_cov_pct']} | {r['cyc_cov_le100_pct']} | "
            f"{r['wave_cov_on_cap_pct']} | {r['empty_bin_hyb_pct']} / {r['empty_bin_uni_pct']} | "
            f"{r['norm_entropy_uni']} -> {r['norm_entropy_hyb']} | {r['cv_cap_frac_pct'] if r['cv_cap_frac_pct'] != '' else '—'} | {r['cons_err_max']} |"
        )
    md_lines.extend([
        "",
        "分数据集完整覆盖率、低分辨率率及 CV 统计见 [stage1_preflight.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/phase_q1/stage1_preflight.csv)。",
    ])
    (report_dir / "stage1_audit.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    write_strict_json(Path(args.diag_json), {
        "test_accessed": False,
        "causal_max_diff": causal_max_diff,
        "elapsed_sec": round(elapsed, 2),
        "t_fallback_cnt": int(t_fb_tot),
        "all_rows": all_rows,
    })
    print(f"[Stage 1 DONE] {elapsed:.1f}s -> reports/phase_q1/stage1_preflight.csv & stage1_audit.md")


if __name__ == "__main__":
    main()

"""A3: Fixed-coordinate self-referenced differential field extractor & Q(V) inversion stability analyzer."""
from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

GRID_N = 64
REF_START = 5    # 0-based index 5 -> record 6
REF_END = 15     # exclusive -> records 6..15
QSTAR_END = 20   # 0-based 0..19 -> records 1..20
OBS_START = 20   # 0-based 20..99 -> records 21..100
OBS_END = 100
CV_TOL_V = 0.005
FOLDBACK_TOL_V = 0.005
HOLE_INDEX_GAP = 3
HOLE_Q_GAP = 0.08
PERTURB_1MV = 0.001
PERTURB_2MV = 0.002
KAPPA_DV2_MAX_DQ = 0.02   # kappa_QV * 0.002 <= 0.02 (i.e. kappa_QV <= 10.0)


def clean_cycle_trace(
    v: np.ndarray,
    cur: np.ndarray,
    q: np.ndarray,
    mask: np.ndarray,
) -> Optional[Dict[str, Any]]:
    """Extract clean valid trace with hole-gap flags and tail capacity-reset truncation.

    Never applies per-cycle stretching/normalization or global voltage sorting.
    """
    idx = np.flatnonzero(mask & np.isfinite(v) & np.isfinite(cur) & np.isfinite(q))
    if len(idx) < 10:
        return None

    v_s = v[idx].astype(np.float64)
    i_s = cur[idx].astype(np.float64)
    q_s = q[idx].astype(np.float64)

    q_span_raw = max(float(np.max(q_s) - np.min(q_s)), 1e-6)
    reset_tol = max(1e-4, 0.01 * q_span_raw)
    dq = np.diff(q_s)
    reset_locs = np.flatnonzero(dq < -reset_tol)
    had_reset = len(reset_locs) > 0
    if had_reset:
        # Keep the longest contiguous non-reset segment (usually prefix 0..reset_locs[0])
        cuts = [-1] + reset_locs.tolist() + [len(q_s) - 1]
        best_a, best_b = 0, len(q_s)
        best_len = -1
        for a_i in range(len(cuts) - 1):
            lo = cuts[a_i] + 1
            hi = cuts[a_i + 1] + 1
            if hi - lo > best_len:
                best_len = hi - lo
                best_a, best_b = lo, hi
        if best_b - best_a < 10:
            return None
        idx = idx[best_a:best_b]
        v_s = v_s[best_a:best_b]
        i_s = i_s[best_a:best_b]
        q_s = q_s[best_a:best_b]

    # Small numerical monotonicity clean on Q after reset isolation
    q_s = np.maximum.accumulate(q_s)
    idx_gaps = np.diff(idx) > HOLE_INDEX_GAP
    had_hole = bool(np.any(idx_gaps))

    return {
        "idx": idx,
        "v": v_s,
        "i": i_s,
        "q": q_s,
        "idx_gaps": idx_gaps,
        "had_reset": bool(had_reset),
        "had_hole": had_hole,
        "q_end": float(q_s[-1]),
    }


def compute_cell_q_star(traces_early: Dict[Tuple[int, int], Optional[Dict[str, Any]]]) -> float:
    """Self-referenced baseline capacity Q* from records 1..20 only (zero target leakage)."""
    dis_ends = [
        tr["q_end"]
        for (k, ph), tr in traces_early.items()
        if 0 <= k < QSTAR_END and ph == 1 and tr is not None and tr["q_end"] > 1e-5
    ]
    if len(dis_ends) >= 3:
        return float(max(np.median(dis_ends), 1e-6))
    chg_ends = [
        tr["q_end"]
        for (k, ph), tr in traces_early.items()
        if 0 <= k < QSTAR_END and ph == 0 and tr is not None and tr["q_end"] > 1e-5
    ]
    all_ends = dis_ends + chg_ends
    if len(all_ends) >= 1:
        return float(max(np.median(all_ends), 1e-6))
    return 1.0


def eval_vq_on_grid(
    tr: Optional[Dict[str, Any]],
    q_star: float,
    q_grid: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate V(q) at fixed physical normalized capacity coordinates q_grid = Q / Q*.

    Grid points outside [q_min, q_max] or inside missing-data holes are masked (NaN, False).
    """
    n_g = len(q_grid)
    vals = np.full(n_g, np.nan, dtype=np.float64)
    mask = np.zeros(n_g, dtype=bool)
    if tr is None or q_star <= 0.0:
        return vals, mask

    q_norm = tr["q"] / q_star
    v = tr["v"]
    # Collapse exact duplicate q_norm steps by keeping strictly increasing q points
    keep = np.concatenate(([True], np.diff(q_norm) > 1e-8))
    if np.sum(keep) < 5:
        return vals, mask

    # Propagate gap flag to kept intervals cleanly
    # Interval j between kept[j] and kept[j+1] is a hole if original idx gap OR normalized q gap > HOLE_Q_GAP
    kept_idx = np.flatnonzero(keep)
    q_k = q_norm[kept_idx]
    v_k = v[kept_idx]
    raw_idx_k = tr["idx"][kept_idx]
    interval_hole = (np.diff(raw_idx_k) > HOLE_INDEX_GAP) | (np.diff(q_k) > HOLE_Q_GAP)

    in_range = (q_grid >= q_k[0] - 1e-9) & (q_grid <= q_k[-1] + 1e-9)
    if not np.any(in_range):
        return vals, mask

    # Vectorized segment lookup
    pos = np.searchsorted(q_k, q_grid, side="right") - 1
    pos_clip = np.clip(pos, 0, len(q_k) - 2)
    valid = in_range.copy()
    # Grid point hits an exact knot cleanly if |q_grid - q_k[pos_clip]| < 1e-10
    at_left = np.abs(q_grid - q_k[pos_clip]) <= 1e-9
    at_right = np.abs(q_grid - q_k[np.minimum(pos_clip + 1, len(q_k) - 1)]) <= 1e-9
    is_hole_seg = interval_hole[pos_clip] & (~at_left) & (~at_right)
    valid &= (~is_hole_seg)

    if np.any(valid):
        vals[valid] = np.interp(q_grid[valid], q_k, v_k)
        mask[valid] = True
    return vals, mask


def _analyze_monotonic_voltage_branches(
    v: np.ndarray,
    q_norm: np.ndarray,
    raw_idx: np.ndarray,
    phase: int,
) -> Dict[str, Any]:
    """Detect CV hold, voltage foldback (multi-stage reversals), and extract strictly monotone clean segment WITHOUT global sorting."""
    n = len(v)
    tail_k = max(3, min(5, n // 10))
    v_tail = float(np.median(v[-tail_k:]))
    is_cv = np.abs(v - v_tail) <= CV_TOL_V

    # Voltage reversal / foldback detection in chronological acquisition order (ph=0 rises, ph=1 falls)
    if phase == 0:
        run_ext = np.maximum.accumulate(v)
        is_foldback = v < (run_ext - FOLDBACK_TOL_V)
        # Largest early strictly advancing prefix before major reversal, or advancing envelope points
        rev_pts = np.flatnonzero(np.diff(v) < -FOLDBACK_TOL_V)
    else:
        run_ext = np.minimum.accumulate(v)
        is_foldback = v > (run_ext + FOLDBACK_TOL_V)
        rev_pts = np.flatnonzero(np.diff(v) > FOLDBACK_TOL_V)

    has_foldback = len(rev_pts) > 0 or bool(np.any(is_foldback))

    # Build chronological strictly-monotone non-retracing points:
    # For QV_basic: take longest contiguous non-hole, strictly directional voltage run (before/between major reversals) OR envelope.
    # Crucially NEVER globally sort! Find maximal contiguous run where sign(dV) matches expected phase (allowing tiny <1mV sensor jitter).
    if phase == 0:
        bad_step = (np.diff(v) < -FOLDBACK_TOL_V) | (np.diff(raw_idx) > HOLE_INDEX_GAP)
    else:
        bad_step = (np.diff(v) > FOLDBACK_TOL_V) | (np.diff(raw_idx) > HOLE_INDEX_GAP)

    # Split into monotonic segments between bad steps; pick longest span in V (not in CV tail for filtered)
    splits = [-1] + np.flatnonzero(bad_step).tolist() + [n - 1]
    best_basic = (0, 0)
    best_vspan_basic = -1.0
    best_filt = (0, 0)
    best_vspan_filt = -1.0

    for s_i in range(len(splits) - 1):
        a = splits[s_i] + 1
        b = splits[s_i + 1] + 1
        if b - a < 5:
            continue
        vspan = float(abs(v[b - 1] - v[a]))
        if vspan > best_vspan_basic:
            best_vspan_basic = vspan
            best_basic = (a, b)
        # For filtered: exclude CV hold tail and any point after foldback onset
        valid_sub = (~is_cv[a:b]) & (~is_foldback[a:b])
        if np.sum(valid_sub) >= 5:
            sub_idx = np.flatnonzero(valid_sub)
            vspan_f = float(np.max(v[a:b][sub_idx]) - np.min(v[a:b][sub_idx]))
            if vspan_f > best_vspan_filt:
                best_vspan_filt = vspan_f
                best_filt = (a + int(sub_idx[0]), a + int(sub_idx[-1]) + 1)

    return {
        "cv_frac": float(np.mean(is_cv)),
        "foldback_frac": float(np.mean(is_foldback)),
        "has_foldback": bool(has_foldback),
        "is_cv": is_cv,
        "is_foldback": is_foldback,
        "seg_basic": best_basic,
        "seg_filt": best_filt,
    }


def _interp_segment_qv(
    v_seg: np.ndarray,
    q_seg: np.ndarray,
    idx_seg: np.ndarray,
    phase: int,
    v_eval: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate strictly monotonic chronological voltage segment onto v_eval without crossing holes."""
    out = np.full(len(v_eval), np.nan, dtype=np.float64)
    mask = np.zeros(len(v_eval), dtype=bool)
    if len(v_seg) < 5:
        return out, mask

    # Reorder chronologically only if phase==1 (v decreases chronologically -> ascending for np.interp), preserving strictly monotonic sequence
    if phase == 1:
        v_ord = v_seg[::-1]
        q_ord = q_seg[::-1]
        idx_ord = idx_seg[::-1]
    else:
        v_ord = v_seg
        q_ord = q_seg
        idx_ord = idx_seg

    # Filter out small plateau duplicates (require dV >= 1e-5 so interpolation is single-valued and well-conditioned)
    keep = np.ones(len(v_ord), dtype=bool)
    last_v = v_ord[0]
    for j in range(1, len(v_ord)):
        if v_ord[j] - last_v >= 1e-4:
            last_v = v_ord[j]
        else:
            keep[j] = False
    if np.sum(keep) < 5:
        return out, mask

    vk = v_ord[keep]
    qk = q_ord[keep]
    ik = idx_ord[keep]
    interval_hole = (np.abs(np.diff(ik)) > HOLE_INDEX_GAP) | (np.diff(qk) > HOLE_Q_GAP)

    in_rng = (v_eval >= vk[0] - 1e-9) & (v_eval <= vk[-1] + 1e-9)
    if not np.any(in_rng):
        return out, mask

    pos = np.clip(np.searchsorted(vk, v_eval, side="right") - 1, 0, len(vk) - 2)
    at_l = np.abs(v_eval - vk[pos]) <= 1e-9
    at_r = np.abs(v_eval - vk[np.minimum(pos + 1, len(vk) - 1)]) <= 1e-9
    ok = in_rng & (~(interval_hole[pos] & (~at_l) & (~at_r)))
    if np.any(ok):
        out[ok] = np.interp(v_eval[ok], vk, qk)
        mask[ok] = True
    return out, mask


def eval_qv_with_stability(
    tr: Optional[Dict[str, Any]],
    q_star: float,
    phase: int,
    v_grid: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate QV_basic, QV_filtered, local kappa_QV=|dq/dV|, and ±1mV/±2mV perturbations."""
    n_g = len(v_grid)
    nan_arr = np.full(n_g, np.nan, dtype=np.float64)
    false_arr = np.zeros(n_g, dtype=bool)
    empty = {
        "q_basic": nan_arr.copy(), "m_basic": false_arr.copy(),
        "q_filt": nan_arr.copy(), "m_filt": false_arr.copy(),
        "kappa": nan_arr.copy(), "err_1mv": nan_arr.copy(), "err_2mv": nan_arr.copy(),
        "cv_frac": np.nan, "foldback_frac": np.nan, "high_sens_frac": np.nan,
        "has_foldback": False,
    }
    if tr is None or q_star <= 0.0:
        return empty

    q_norm = tr["q"] / q_star
    v = tr["v"]
    info = _analyze_monotonic_voltage_branches(v, q_norm, tr["idx"], phase)

    # 1. QV_basic
    ab, bb = info["seg_basic"]
    q_basic, m_basic = _interp_segment_qv(v[ab:bb], q_norm[ab:bb], tr["idx"][ab:bb], phase, v_grid)

    # Evaluate smoothed sensitivity & ±1mV, ±2mV perturbations on QV_basic
    q_p1, m_p1 = _interp_segment_qv(v[ab:bb], q_norm[ab:bb], tr["idx"][ab:bb], phase, v_grid + PERTURB_1MV)
    q_m1, m_m1 = _interp_segment_qv(v[ab:bb], q_norm[ab:bb], tr["idx"][ab:bb], phase, v_grid - PERTURB_1MV)
    q_p2, m_p2 = _interp_segment_qv(v[ab:bb], q_norm[ab:bb], tr["idx"][ab:bb], phase, v_grid + PERTURB_2MV)
    q_m2, m_m2 = _interp_segment_qv(v[ab:bb], q_norm[ab:bb], tr["idx"][ab:bb], phase, v_grid - PERTURB_2MV)

    # Central smoothed kappa = |dq/dV| from ±2 mV (or ±1 mV fallback)
    kappa = np.full(n_g, np.nan, dtype=np.float64)
    k2_ok = m_p2 & m_m2 & m_basic
    kappa[k2_ok] = np.abs(q_p2[k2_ok] - q_m2[k2_ok]) / (2.0 * PERTURB_2MV)
    k1_ok = (~k2_ok) & m_p1 & m_m1 & m_basic
    kappa[k1_ok] = np.abs(q_p1[k1_ok] - q_m1[k1_ok]) / (2.0 * PERTURB_1MV)

    err_1mv = np.full(n_g, np.nan, dtype=np.float64)
    e1_ok = m_basic & m_p1 & m_m1
    err_1mv[e1_ok] = 0.5 * (np.abs(q_p1[e1_ok] - q_basic[e1_ok]) + np.abs(q_basic[e1_ok] - q_m1[e1_ok]))

    err_2mv = np.full(n_g, np.nan, dtype=np.float64)
    e2_ok = m_basic & m_p2 & m_m2
    err_2mv[e2_ok] = 0.5 * (np.abs(q_p2[e2_ok] - q_basic[e2_ok]) + np.abs(q_basic[e2_ok] - q_m2[e2_ok]))

    # 2. QV_filtered: use non-CV, non-foldback monotonic segment + filter high kappa_QV / perturbation error
    af, bf = info["seg_filt"]
    q_filt, m_filt = _interp_segment_qv(v[af:bf], q_norm[af:bf], tr["idx"][af:bf], phase, v_grid)
    # Also compute kappa on filtered segment directly
    qf_p2, mf_p2 = _interp_segment_qv(v[af:bf], q_norm[af:bf], tr["idx"][af:bf], phase, v_grid + PERTURB_2MV)
    qf_m2, mf_m2 = _interp_segment_qv(v[af:bf], q_norm[af:bf], tr["idx"][af:bf], phase, v_grid - PERTURB_2MV)
    kap_f = np.full(n_g, np.nan, dtype=np.float64)
    kf_ok = m_filt & mf_p2 & mf_m2
    kap_f[kf_ok] = np.abs(qf_p2[kf_ok] - qf_m2[kf_ok]) / (2.0 * PERTURB_2MV)
    err2_f = np.full(n_g, np.nan, dtype=np.float64)
    err2_f[kf_ok] = 0.5 * (np.abs(qf_p2[kf_ok] - q_filt[kf_ok]) + np.abs(q_filt[kf_ok] - qf_m2[kf_ok]))

    # Filter out unstable grid points: kappa * 0.002 > 0.02 or err2_f > 0.02, or severe foldback contamination (>15% points in foldback -> reject multi-stage Q(V))
    bad_sens = (np.isfinite(kap_f) & (kap_f * PERTURB_2MV > KAPPA_DV2_MAX_DQ)) | (
        np.isfinite(err2_f) & (err2_f > KAPPA_DV2_MAX_DQ)
    )
    if info["foldback_frac"] > 0.15:
        m_filt[:] = False
        q_filt[:] = np.nan
    else:
        m_filt &= (~bad_sens)
        q_filt[~m_filt] = np.nan

    high_sens_frac = float(np.mean((kappa[m_basic] * PERTURB_2MV) > KAPPA_DV2_MAX_DQ)) if np.any(m_basic & np.isfinite(kappa)) else np.nan
    return {
        "q_basic": q_basic,
        "m_basic": m_basic,
        "q_filt": q_filt,
        "m_filt": m_filt,
        "kappa": kappa,
        "err_1mv": err_1mv,
        "err_2mv": err_2mv,
        "cv_frac": info["cv_frac"],
        "foldback_frac": info["foldback_frac"],
        "high_sens_frac": high_sens_frac,
        "has_foldback": info["has_foldback"],
    }


def extract_cell_fields(
    phys_cell: np.ndarray,
    pm_cell: np.ndarray,
    *,
    grid_n: int = GRID_N,
) -> Dict[str, Any]:
    """Compute self-referenced fixed-grid D_V[80, 64] & D_Q[80, 64] for one battery across chg/dis.

    Args:
        phys_cell: (100, 2, L, 3) [V, I, Q]
        pm_cell:   (100, 2, L) bool mask
    """
    traces: Dict[Tuple[int, int], Optional[Dict[str, Any]]] = {}
    for k in range(OBS_END):
        for ph in (0, 1):
            if np.sum(pm_cell[k, ph]) >= 10:
                traces[(k, ph)] = clean_cycle_trace(
                    phys_cell[k, ph, :, 0],
                    phys_cell[k, ph, :, 1],
                    phys_cell[k, ph, :, 2],
                    pm_cell[k, ph],
                )
            else:
                traces[(k, ph)] = None

    q_star = compute_cell_q_star(traces)

    T = OBS_END - OBS_START  # 80 records (cycles 21..100)
    dv_field = np.full((2, T, grid_n), np.nan, dtype=np.float32)
    dv_mask = np.zeros((2, T, grid_n), dtype=bool)
    dq_basic_field = np.full((2, T, grid_n), np.nan, dtype=np.float32)
    dq_basic_mask = np.zeros((2, T, grid_n), dtype=bool)
    dq_filt_field = np.full((2, T, grid_n), np.nan, dtype=np.float32)
    dq_filt_mask = np.zeros((2, T, grid_n), dtype=bool)

    stats: Dict[str, List[float]] = {
        "cv_frac_0": [], "cv_frac_1": [],
        "fold_frac_0": [], "fold_frac_1": [],
        "hs_frac_0": [], "hs_frac_1": [],
        "err1mv_0": [], "err1mv_1": [],
        "err2mv_0": [], "err2mv_1": [],
        "kappa_0": [], "kappa_1": [],
        "v_cov_basic_0": [], "v_cov_basic_1": [],
        "v_cov_filt_0": [], "v_cov_filt_1": [],
        "dv_cov_0": [], "dv_cov_1": [],
    }
    reset_count = sum(1 for (k, ph), tr in traces.items() if tr is not None and tr["had_reset"])
    hole_count = sum(1 for (k, ph), tr in traces.items() if tr is not None and tr["had_hole"])

    for ph in (0, 1):
        ref_trs = [traces[(k, ph)] for k in range(REF_START, REF_END) if traces[(k, ph)] is not None]
        if len(ref_trs) < 2:
            continue

        # 1. Fixed q_grid for V(q)
        q_mins = [float(tr["q"][0] / q_star) for tr in ref_trs]
        q_maxs = [float(tr["q"][-1] / q_star) for tr in ref_trs]
        q_lo = float(np.clip(np.median(q_mins), 0.0, 1.0))
        q_hi = float(np.clip(np.median(q_maxs), 0.05, 1.25))
        if q_hi - q_lo >= 0.05:
            q_grid = np.linspace(q_lo, q_hi, grid_n)
            v_refs = []
            m_refs = []
            for tr in ref_trs:
                vq_k, mk_k = eval_vq_on_grid(tr, q_star, q_grid)
                v_refs.append(vq_k)
                m_refs.append(mk_k)
            v_stack = np.stack(v_refs, axis=0)
            m_stack = np.stack(m_refs, axis=0)
            min_cnt = max(2, len(ref_trs) // 2)
            cnt_v = np.sum(m_stack, axis=0)
            v_ref_curve = np.full(grid_n, np.nan, dtype=np.float64)
            ok_vref = cnt_v >= min_cnt
            if np.any(ok_vref):
                v_ref_curve[ok_vref] = np.nanmedian(v_stack[:, ok_vref], axis=0)
                for idx_t, k in enumerate(range(OBS_START, OBS_END)):
                    vq_k, mk_k = eval_vq_on_grid(traces[(k, ph)], q_star, q_grid)
                    mk = mk_k & ok_vref
                    if np.any(mk):
                        dv_field[ph, idx_t, mk] = (vq_k[mk] - v_ref_curve[mk]).astype(np.float32)
                        dv_mask[ph, idx_t, mk] = True
                    stats[f"dv_cov_{ph}"].append(float(np.mean(mk)))

        # 2. Fixed V_grid for Q(V)
        # Span monotonic reference segments (first check basic, and track filtered)
        v_lo_list, v_hi_list = [], []
        for tr in ref_trs:
            qn = tr["q"] / q_star
            info = _analyze_monotonic_voltage_branches(tr["v"], qn, tr["idx"], ph)
            ab, bb = info["seg_basic"]
            if bb - ab >= 5:
                v_seg = tr["v"][ab:bb]
                v_lo_list.append(float(np.min(v_seg)))
                v_hi_list.append(float(np.max(v_seg)))
        if len(v_lo_list) >= 2:
            v_lo = float(np.median(v_lo_list))
            v_hi = float(np.median(v_hi_list))
            if v_hi - v_lo >= 0.05:
                v_grid = np.linspace(v_lo, v_hi, grid_n)
                qb_refs, qf_refs = [], []
                mb_refs, mf_refs = [], []
                for tr in ref_trs:
                    res = eval_qv_with_stability(tr, q_star, ph, v_grid)
                    qb_refs.append(res["q_basic"]); mb_refs.append(res["m_basic"])
                    qf_refs.append(res["q_filt"]); mf_refs.append(res["m_filt"])
                min_cnt = max(2, len(ref_trs) // 2)
                mb_arr = np.stack(mb_refs, axis=0)
                mf_arr = np.stack(mf_refs, axis=0)
                ok_qb_ref = np.sum(mb_arr, axis=0) >= min_cnt
                ok_qf_ref = np.sum(mf_arr, axis=0) >= min_cnt
                qb_ref_curve = np.full(grid_n, np.nan, dtype=np.float64)
                qf_ref_curve = np.full(grid_n, np.nan, dtype=np.float64)
                if np.any(ok_qb_ref):
                    qb_ref_curve[ok_qb_ref] = np.nanmedian(np.stack(qb_refs, axis=0)[:, ok_qb_ref], axis=0)
                if np.any(ok_qf_ref):
                    qf_ref_curve[ok_qf_ref] = np.nanmedian(np.stack(qf_refs, axis=0)[:, ok_qf_ref], axis=0)

                for idx_t, k in enumerate(range(OBS_START, OBS_END)):
                    res = eval_qv_with_stability(traces[(k, ph)], q_star, ph, v_grid)
                    if np.isfinite(res["cv_frac"]):
                        stats[f"cv_frac_{ph}"].append(res["cv_frac"])
                        stats[f"fold_frac_{ph}"].append(res["foldback_frac"])
                    if np.isfinite(res["high_sens_frac"]):
                        stats[f"hs_frac_{ph}"].append(res["high_sens_frac"])
                    if np.any(res["m_basic"]):
                        if np.any(np.isfinite(res["err_1mv"])):
                            stats[f"err1mv_{ph}"].extend(res["err_1mv"][np.isfinite(res["err_1mv"])].tolist())
                        if np.any(np.isfinite(res["err_2mv"])):
                            stats[f"err2mv_{ph}"].extend(res["err_2mv"][np.isfinite(res["err_2mv"])].tolist())
                        if np.any(np.isfinite(res["kappa"])):
                            stats[f"kappa_{ph}"].extend(res["kappa"][np.isfinite(res["kappa"])].tolist())

                    mk_b = res["m_basic"] & ok_qb_ref
                    if np.any(mk_b):
                        dq_basic_field[ph, idx_t, mk_b] = (res["q_basic"][mk_b] - qb_ref_curve[mk_b]).astype(np.float32)
                        dq_basic_mask[ph, idx_t, mk_b] = True
                    stats[f"v_cov_basic_{ph}"].append(float(np.mean(mk_b)))

                    mk_f = res["m_filt"] & ok_qf_ref
                    if np.any(mk_f):
                        dq_filt_field[ph, idx_t, mk_f] = (res["q_filt"][mk_f] - qf_ref_curve[mk_f]).astype(np.float32)
                        dq_filt_mask[ph, idx_t, mk_f] = True
                    stats[f"v_cov_filt_{ph}"].append(float(np.mean(mk_f)))

    return {
        "q_star": float(q_star),
        "dv": dv_field,
        "dv_mask": dv_mask,
        "dq_basic": dq_basic_field,
        "dq_basic_mask": dq_basic_mask,
        "dq_filt": dq_filt_field,
        "dq_filt_mask": dq_filt_mask,
        "reset_count": int(reset_count),
        "hole_count": int(hole_count),
        "stats": stats,
    }


def extract_domain_fields(pack: Any) -> Dict[str, Any]:
    """Extract fixed-coordinate differential fields for all cells in a domain npz pack."""
    phys = pack["physical"]
    pm = pack["point_mask"]
    n_cells = phys.shape[0]
    dv = np.full((n_cells, 2, OBS_END - OBS_START, GRID_N), np.nan, dtype=np.float32)
    dv_mask = np.zeros_like(dv, dtype=bool)
    dq_basic = np.full_like(dv, np.nan)
    dq_basic_mask = np.zeros_like(dv_mask)
    dq_filt = np.full_like(dv, np.nan)
    dq_filt_mask = np.zeros_like(dv_mask)
    q_stars = np.zeros(n_cells, dtype=np.float32)

    agg_stats: Dict[str, List[float]] = {}
    tot_reset, tot_hole = 0, 0
    for i in range(n_cells):
        res = extract_cell_fields(phys[i], pm[i])
        q_stars[i] = res["q_star"]
        dv[i] = res["dv"]; dv_mask[i] = res["dv_mask"]
        dq_basic[i] = res["dq_basic"]; dq_basic_mask[i] = res["dq_basic_mask"]
        dq_filt[i] = res["dq_filt"]; dq_filt_mask[i] = res["dq_filt_mask"]
        tot_reset += res["reset_count"]
        tot_hole += res["hole_count"]
        for k, vals in res["stats"].items():
            agg_stats.setdefault(k, []).extend(vals)

    return {
        "q_star": q_stars,
        "dv": dv,
        "dv_mask": dv_mask,
        "dq_basic": dq_basic,
        "dq_basic_mask": dq_basic_mask,
        "dq_filt": dq_filt,
        "dq_filt_mask": dq_filt_mask,
        "reset_count": tot_reset,
        "hole_count": tot_hole,
        "stats": agg_stats,
    }


def summarize_domain_field_qa(domain: str, fields: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Summarize QV_INVERSION_STABILITY and DIFFERENTIAL_FIELD_COVERAGE rows for one domain."""
    st = fields["stats"]
    n_cells = len(fields["q_star"])
    qv_rows = []
    cov_rows = []

    def _safe_stat(arr: List[float], fn, default=np.nan) -> float:
        a = np.asarray(arr, dtype=np.float64)
        a = a[np.isfinite(a)]
        return float(fn(a)) if len(a) > 0 else float(default)

    for ph, ph_name in ((0, "charge"), (1, "discharge")):
        e1 = st.get(f"err1mv_{ph}", [])
        e2 = st.get(f"err2mv_{ph}", [])
        kap = st.get(f"kappa_{ph}", [])
        qv_rows.append({
            "domain": domain,
            "phase": ph_name,
            "n_cells": n_cells,
            "cov_basic_mean": _safe_stat(st.get(f"v_cov_basic_{ph}", []), np.mean, 0.0),
            "cov_filtered_mean": _safe_stat(st.get(f"v_cov_filt_{ph}", []), np.mean, 0.0),
            "cv_mask_frac_mean": _safe_stat(st.get(f"cv_frac_{ph}", []), np.mean, 0.0),
            "foldback_frac_mean": _safe_stat(st.get(f"fold_frac_{ph}", []), np.mean, 0.0),
            "high_sens_frac_mean": _safe_stat(st.get(f"hs_frac_{ph}", []), np.mean, 0.0),
            "kappa_median": _safe_stat(kap, np.median),
            "kappa_p95": _safe_stat(kap, lambda x: np.percentile(x, 95)),
            "perturb_1mv_mae": _safe_stat(e1, np.mean),
            "perturb_1mv_p95": _safe_stat(e1, lambda x: np.percentile(x, 95)),
            "perturb_2mv_mae": _safe_stat(e2, np.mean),
            "perturb_2mv_p95": _safe_stat(e2, lambda x: np.percentile(x, 95)),
        })
        cov_rows.append({
            "domain": domain,
            "phase": ph_name,
            "n_cells": n_cells,
            "reset_edges_detected": fields["reset_count"] if ph == 0 else 0,
            "hole_cycles_detected": fields["hole_count"] if ph == 0 else 0,
            "dv_grid_valid_ratio": float(np.mean(fields["dv_mask"][:, ph])),
            "dq_basic_grid_valid_ratio": float(np.mean(fields["dq_basic_mask"][:, ph])),
            "dq_filtered_grid_valid_ratio": float(np.mean(fields["dq_filt_mask"][:, ph])),
            "dv_any_cell_cycle_valid_ratio": float(np.mean(np.any(fields["dv_mask"][:, ph], axis=-1))),
            "dq_basic_any_cell_cycle_valid_ratio": float(np.mean(np.any(fields["dq_basic_mask"][:, ph], axis=-1))),
            "dq_filtered_any_cell_cycle_valid_ratio": float(np.mean(np.any(fields["dq_filt_mask"][:, ph], axis=-1))),
            "dv_abs_median": _safe_stat(np.abs(fields["dv"][:, ph][fields["dv_mask"][:, ph]]).tolist(), np.median),
            "dq_filt_abs_median": _safe_stat(np.abs(fields["dq_filt"][:, ph][fields["dq_filt_mask"][:, ph]]).tolist(), np.median),
        })
    return qv_rows, cov_rows


def run_a3_synthetic_tests() -> Dict[str, Any]:
    """Deterministic unit QA suite for A3 coordinate construction and anomaly guards."""
    L = 150
    phys = np.zeros((100, 2, L, 3), dtype=np.float32)
    pm = np.ones((100, 2, L), dtype=bool)
    q_lin = np.linspace(0.0, 1.0, L)
    v_chg = np.linspace(3.0, 4.1, L)
    v_dis = np.linspace(4.1, 3.0, L)
    for k in range(100):
        phys[k, 0, :, 0] = v_chg
        phys[k, 0, :, 1] = 1.0
        phys[k, 0, :, 2] = q_lin
        phys[k, 1, :, 0] = v_dis
        phys[k, 1, :, 1] = -1.0
        phys[k, 1, :, 2] = q_lin

    # 1. Identical curves -> zero diff fields
    res_id = extract_cell_fields(phys, pm)
    assert np.nanmax(np.abs(res_id["dv"][res_id["dv_mask"]])) < 1e-6
    assert np.nanmax(np.abs(res_id["dq_filt"][res_id["dq_filt_mask"]])) < 1e-6

    # 2. Known voltage offset (-0.05 V in cycles 21..100 discharge) -> D_V == -0.05
    p2 = phys.copy()
    p2[20:, 1, :, 0] -= 0.05
    res_off = extract_cell_fields(p2, pm)
    dv_dis = res_off["dv"][1][res_off["dv_mask"][1]]
    assert np.max(np.abs(dv_dis - (-0.05))) < 1e-4, f"Expected -0.05, got {np.mean(dv_dis)}"

    # 3. Mid-cycle missing-data hole -> grid points inside hole MUST be masked False (no bridging across hole)
    p3 = phys.copy()
    m3 = pm.copy()
    m3[25, 0, 50:100] = False  # gap over q in [0.33, 0.67]
    res_hole = extract_cell_fields(p3, m3)
    hole_cov = float(np.mean(res_hole["dv_mask"][0, 5]))  # record 25 -> idx 5
    assert 0.50 < hole_cov < 0.80, f"Hole should mask interior grid points, got cov={hole_cov}"

    # 4. Multi-stage current switch & voltage foldback -> Q(V) filtered masks foldback without crashing, V(q) remains valid
    p4 = phys.copy()
    p4[25, 0, 80:115, 0] -= 0.25  # big step-down voltage reversal
    p4[25, 0, 80:115, 1] = 0.3
    res_fb = extract_cell_fields(p4, pm)
    assert np.mean(res_fb["dv_mask"][0, 5]) > 0.90, "V(q) must stay intact under voltage foldback"
    assert np.mean(res_fb["dq_filt_mask"][0, 5]) < 0.70, "QV_filtered must suppress foldback points"

    # 5. Capacity tail reset dq < 0 -> truncated cleanly, Q_star unaffected
    p5 = phys.copy()
    p5[10, 0, 140:, 2] = 0.0
    p5[25, 0, 140:, 2] = 0.0
    res_rst = extract_cell_fields(p5, pm)
    assert abs(res_rst["q_star"] - 1.0) < 1e-4
    assert res_rst["reset_count"] >= 2

    return {
        "identical_max_dv": float(np.nanmax(np.abs(res_id["dv"][res_id["dv_mask"]]))),
        "offset_mean_dv": float(np.mean(dv_dis)),
        "hole_cov": hole_cov,
        "foldback_dv_cov": float(np.mean(res_fb["dv_mask"][0, 5])),
        "foldback_dq_filt_cov": float(np.mean(res_fb["dq_filt_mask"][0, 5])),
        "reset_q_star": float(res_rst["q_star"]),
    }


def _agg_grid_stats(vals_1d: np.ndarray, masks_1d: np.ndarray) -> List[float]:
    """Summarize a (T, G) field across records without losing scale."""
    valid = masks_1d & np.isfinite(vals_1d)
    if np.sum(valid) < 5:
        return [np.nan] * 7
    v = vals_1d[valid].astype(np.float64)
    # Also compute early (0..19) and late (60..79) means plus slope across cycle axis
    early = vals_1d[:20][valid[:20]]
    late = vals_1d[60:][valid[60:]]
    e_mean = float(np.mean(early)) if len(early) >= 3 else np.nan
    l_mean = float(np.mean(late)) if len(late) >= 3 else np.nan
    delta_el = (l_mean - e_mean) if (np.isfinite(e_mean) and np.isfinite(l_mean)) else np.nan
    return [
        float(np.mean(v)),
        float(np.std(v)),
        float(np.percentile(v, 10)),
        float(np.percentile(v, 90)),
        float(np.max(np.abs(v))),
        e_mean,
        delta_el if np.isfinite(delta_el) else np.nan,
    ]


def build_static_and_dynamic_representations(
    fields: Dict[str, Any],
    *,
    use_filtered_qv: bool = True,
    abs_only: bool = False,
) -> Dict[str, np.ndarray]:
    """Build strictly matched Static_FixedGrid, Dynamic_Ordered, Dynamic_Unordered representations.

    Args:
        fields: dict from extract_domain_fields
        use_filtered_qv: whether to use dq_filt (True) or dq_basic (False)
        abs_only: for A5 strict signed-vs-abs control, applies |D| before SAME feature & pooling ops
    """
    dv = fields["dv"].copy()
    dv_m = fields["dv_mask"].copy()
    dq = fields["dq_filt" if use_filtered_qv else "dq_basic"].copy()
    dq_m = fields["dq_filt_mask" if use_filtered_qv else "dq_basic_mask"].copy()

    if abs_only:
        dv = np.abs(dv)
        dq = np.abs(dq)

    N, _, T, G = dv.shape  # N, 2, 80, 64

    # 1. Static_FixedGrid: global quantile/band/window summaries collapsed across records -> NO temporal ordering!
    # For each of 4 channels (dv_chg, dv_dis, dq_chg, dq_dis):
    # - 7 global stats across all (T, G)
    # - 4 coarse-band stats (mean across 4 quartiles of grid G: 16 pts each) -> 4*4 = 16
    # Total per channel = 11 -> 44 cols + 2 coverage/Q_star summaries = 45 cols (or 44 for pure field)
    static_rows = []
    # Also Dynamic_Unordered: cycle-wise 8 summary statistics (mean, std, p10, p90, p50, q1, q3, max_abs) pooled WITHOUT cycle order -> (N, T, C_dyn) then temporal permutation-invariant pooling OR ordered dynamics!
    # Wait: for tabular probes (Fixed_LGBM/Ridge), how do Dynamic_Ordered vs Dynamic_Unordered differ cleanly?
    # - Dynamic_Ordered preserves record trajectory k=21..100: per-cycle trajectory features on [dv_c, dv_d, dq_c, dq_d]
    #   + multi-window trajectory deltas, lag-1 transitions d(D)/dk, curvature/acceleration d2(D)/dk2, AR1 autocorrelation, monotonic trend!
    # - Dynamic_Unordered applies EXACT per-cycle spatial stats across k=21..100 (same 4*4 = 16 cycle stats!) EXCEPT ONLY order-invariant statistics across cycles k (mean, std, quantiles p10, p25, p50, p75, p90, min, max, iqr), discarding ALL cycle-index & transition information!
    # WAIT: What happens when we build BOTH:
    #   a) Exact-column-matched order-invariant vs order-aware trajectory encodings (per-window mean/std vs lagged diff / AR / trend across k)
    #   b) Dynamic_Ordered_Permuted: literally takes the EXACT (N, T, F_cycle) sequence, randomly permutes the time axis k in [0..T-1] for each cell independently (using fixed RNG seed), and recomputes the EXACT same Dynamic_Ordered temporal extractor!!
    # LOOK HOW CLEAN THAT IS:
    #   - If Dynamic_Ordered beats Dynamic_Ordered_Permuted cleanly on the SAME algorithm & SAME column count (exact permutation test!), then cycle ordering ITSELF carries genuine causal dynamical value!
    #   - If Dynamic_Ordered == Dynamic_Ordered_Permuted, then ordered cycle dynamics has ZERO marginal value beyond unordered per-cycle distribution!

    # Compute clean per-cycle slice features: shape (N, T=80, C_cyc=16)
    # 4 field maps (dv_chg, dv_dis, dq_chg, dq_dis) x 4 spatial features per cycle (mean, std, q25, q75) = 16 channels
    cyc_seq = np.full((N, T, 16), np.nan, dtype=np.float32)
    static_fixed = np.full((N, 44), np.nan, dtype=np.float32)

    maps = (
        (dv[:, 0], dv_m[:, 0]),
        (dv[:, 1], dv_m[:, 1]),
        (dq[:, 0], dq_m[:, 0]),
        (dq[:, 1], dq_m[:, 1]),
    )
    for m_idx, (arr, msk) in enumerate(maps):
        # arr: (N, T, G)
        arr_n = np.where(msk, arr, np.nan)
        cyc_seq[:, :, m_idx * 4 + 0] = np.nanmean(arr_n, axis=2)
        cyc_seq[:, :, m_idx * 4 + 1] = np.nanstd(arr_n, axis=2)
        # band low (0:32) and band high (32:64)
        cyc_seq[:, :, m_idx * 4 + 2] = np.nanmean(arr_n[:, :, :32], axis=2)
        cyc_seq[:, :, m_idx * 4 + 3] = np.nanmean(arr_n[:, :, 32:], axis=2)

        for i in range(N):
            st7 = _agg_grid_stats(arr_n[i], msk[i])
            b4 = [
                float(np.nanmean(arr_n[i, :, b * 16:(b + 1) * 16]))
                if np.sum(msk[i, :, b * 16:(b + 1) * 16]) >= 3
                else np.nan
                for b in range(4)
            ]
            static_fixed[i, m_idx * 11:(m_idx + 1) * 11] = np.array(st7 + b4, dtype=np.float32)

    return {
        "static_fixed": static_fixed,   # (N, 44)
        "cyc_seq": cyc_seq,             # (N, 80, 16)
    }


def extract_unordered_from_seq(cyc_seq: np.ndarray) -> np.ndarray:
    """Order-invariant pooling across cycle axis T=80: purely distribution stats (mean, std, p10, p25, p50, p75, p90) -> 16*7=112 cols."""
    N, T, C = cyc_seq.shape
    out = np.full((N, C * 7), np.nan, dtype=np.float32)
    for c in range(C):
        s = cyc_seq[:, :, c]
        out[:, c * 7 + 0] = np.nanmean(s, axis=1)
        out[:, c * 7 + 1] = np.nanstd(s, axis=1)
        out[:, c * 7 + 2] = np.nanpercentile(s, 10, axis=1)
        out[:, c * 7 + 3] = np.nanpercentile(s, 25, axis=1)
        out[:, c * 7 + 4] = np.nanpercentile(s, 50, axis=1)
        out[:, c * 7 + 5] = np.nanpercentile(s, 75, axis=1)
        out[:, c * 7 + 6] = np.nanpercentile(s, 90, axis=1)
    return out


def extract_ordered_from_seq(cyc_seq: np.ndarray, *, permute_seed: Optional[int] = None) -> np.ndarray:
    """Cycle-ordered dynamical representation from (N, T=80, C=16).

    If permute_seed is provided, randomly permutes T=80 cycles per cell BEFORE computing the exact
    same ordered statistics (slope, late-early diff, lag-1 diff mean/std, second-diff curvature,
    AR(1) corr, late20-mid20 acceleration) to test genuine cycle-ordering information!
    Output shape: (N, C * 7 = 112 cols), matching Dynamic_Unordered column count strictly!
    """
    N, T, C = cyc_seq.shape
    seq = cyc_seq
    if permute_seed is not None:
        rng = np.random.default_rng(permute_seed)
        seq = cyc_seq.copy()
        for i in range(N):
            perm = rng.permutation(T)
            seq[i] = seq[i, perm, :]

    t_axis = np.arange(T, dtype=np.float64) / 100.0  # per 100 cycles
    out = np.full((N, C * 7), np.nan, dtype=np.float32)

    for i in range(N):
        for c in range(C):
            y = seq[i, :, c].astype(np.float64)
            m = np.isfinite(y)
            if np.sum(m) < 8:
                continue
            yv = y[m]
            tv = t_axis[m]
            # 1. Global level (median)
            med = float(np.median(yv))
            # 2. OLS linear drift rate (per 100 cycles)
            tc = tv - np.mean(tv)
            yc = yv - np.mean(yv)
            denom = float(np.dot(tc, tc))
            slope = float(np.dot(tc, yc) / denom) if denom > 1e-12 else 0.0
            # 3. Late-minus-early contrast: [60:80] - [0:20]
            e_m = y[:20][m[:20]]
            mid_m = y[30:50][m[30:50]]
            l_m = y[60:][m[60:]]
            le_diff = float(np.mean(l_m) - np.mean(e_m)) if (len(e_m) >= 3 and len(l_m) >= 3) else np.nan
            # 4. Acceleration: (late - mid) - (mid - early)
            accel = float((np.mean(l_m) - np.mean(mid_m)) - (np.mean(mid_m) - np.mean(e_m))) if (len(e_m) >= 3 and len(mid_m) >= 3 and len(l_m) >= 3) else np.nan
            # 5. Lag-1 trajectory increment mean & std
            dy = np.diff(y)
            dy_ok = dy[np.isfinite(dy)]
            dy_mean = float(np.mean(dy_ok)) if len(dy_ok) >= 4 else np.nan
            dy_std = float(np.std(dy_ok)) if len(dy_ok) >= 4 else np.nan
            # 6. Lag-1 autocorrelation along ordered sequence
            pair_ok = np.isfinite(y[:-1]) & np.isfinite(y[1:])
            if np.sum(pair_ok) >= 8:
                a0, a1 = y[:-1][pair_ok], y[1:][pair_ok]
                if np.std(a0) > 1e-10 and np.std(a1) > 1e-10:
                    ar1 = float(np.corrcoef(a0, a1)[0, 1])
                else:
                    ar1 = 0.0
            else:
                ar1 = np.nan

            out[i, c * 7:(c + 1) * 7] = np.array(
                [med, slope, le_diff, accel, dy_mean, dy_std, ar1],
                dtype=np.float32,
            )
    return out

"""Parameter-independent VIQ geometry, static multi-curve reference cache, and source calibration."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import torch

from scripts.voltage_state_mamba.voltage import held_voltage_blocks
from .median_ops import supported_median_curve_axis

CACHE_SCHEMA_VERSION = "eo_ddssm_v1_r1_static_cache_v1"

RECORDS = 100
PHASES = 2
POINTS = 150
REFERENCE_RECORDS = 20
MAX_REF_CURVES = 5
MIN_REF_CURVES = 3
REF_KNOTS = 64
CALIB_KNOTS = 16
MIN_REF_VISIBLE_POINTS = 16
MIN_REF_UNIQUE_Q = 4
CURRENT_EPS_H_INV = 1e-4
VALID_CUTOFFS = (40, 60, 80, 100)
VALID_VIEWS = ("clean", "masked")


def _validate_viq_inputs(physical_viq: np.ndarray, point_mask: np.ndarray, cutoff: int) -> Tuple[np.ndarray, np.ndarray]:
    if cutoff not in VALID_CUTOFFS:
        raise ValueError(f"cutoff must be one of {VALID_CUTOFFS}, got {cutoff}")
    x = np.asarray(physical_viq, dtype=np.float32)
    m = np.asarray(point_mask, dtype=bool)
    if x.ndim != 5 or x.shape[1:] != (RECORDS, PHASES, POINTS, 3):
        raise ValueError(f"physical_viq must have shape [B,100,2,150,3], got {x.shape}")
    if m.shape != x.shape[:-1]:
        raise ValueError(f"point_mask shape {m.shape} does not match physical_viq {x.shape[:-1]}")
    return x, m


def compute_qref_first20(
    physical_viq: np.ndarray,
    point_mask: np.ndarray,
    *,
    fallback_qref: float | None = None,
    cutoff: int = 100,
) -> Dict[str, np.ndarray]:
    """Compute per-battery fixed Qref from first 20 valid discharge spans.

    Spans are computed in physical Ah on phase 1 (discharge) using only
    records ``0..min(20, cutoff)-1`` where ``point_mask`` and I/Q are finite,
    with positive span and at least 2 distinct Q values. No absolute span
    threshold is applied so Qref remains scale-covariant under uniform I/Q
    rescaling.
    """
    x, m = _validate_viq_inputs(physical_viq, point_mask, cutoff)
    batch = x.shape[0]
    raw_mask = m.copy()
    raw_mask[:, cutoff:] = False
    iq_valid = raw_mask & np.isfinite(x[..., 1]) & np.isfinite(x[..., 2])

    qref = np.zeros((batch,), dtype=np.float32)
    qref_fallback = np.zeros((batch,), dtype=bool)
    valid_rec_count = np.zeros((batch,), dtype=np.int64)
    ref_limit = min(REFERENCE_RECORDS, cutoff)

    for b in range(batch):
        spans = []
        for k in range(ref_limit):
            mk = iq_valid[b, k, 1]
            if int(mk.sum()) < 2:
                continue
            qv = x[b, k, 1, mk, 2].astype(np.float64)
            span = float(qv.max() - qv.min())
            if np.isfinite(span) and span > 0.0 and np.unique(qv).size >= 2:
                spans.append(span)
        valid_rec_count[b] = len(spans)
        if spans:
            qref[b] = np.float32(np.median(np.asarray(spans, dtype=np.float64)))
            qref_fallback[b] = False
        else:
            qref_fallback[b] = True
            if fallback_qref is not None:
                fb = float(fallback_qref)
                if not (np.isfinite(fb) and fb > 0.0):
                    raise ValueError(f"fallback_qref must be finite and positive, got {fallback_qref}")
                qref[b] = np.float32(fb)

    return {
        "Qref": qref,
        "Qref_fallback": qref_fallback,
        "Qref_valid_record_count": valid_rec_count,
    }


def fit_source_train_qref_fallback(physical_viq: np.ndarray, point_mask: np.ndarray) -> float:
    """Compute fold source-train fallback Qref as the median of valid cell Qrefs."""
    pass1 = compute_qref_first20(physical_viq, point_mask, fallback_qref=None, cutoff=100)
    valid = pass1["Qref"][~pass1["Qref_fallback"]].astype(np.float64)
    if valid.size == 0 or not np.isfinite(valid).all():
        raise RuntimeError("BLOCKED: no valid source-train Qref available for fallback")
    fb = float(np.median(valid))
    if not (np.isfinite(fb) and fb > 0.0):
        raise RuntimeError(f"BLOCKED: invalid source-train Qref fallback {fb}")
    return fb


def build_geometry(
    physical_viq: np.ndarray,
    point_mask: np.ndarray,
    qref: np.ndarray,
    *,
    cutoff: int = 100,
    block_mode: str = "full",
    held_voltage_mask: np.ndarray | None = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """Build parameter-independent physical geometry and visible-voltage masks.

    All invalid entries (masked, post-cutoff, or nonfinite) are cleaned before
    any arithmetic. I/Q geometry is strictly independent of voltage masking.
    """
    x, m = _validate_viq_inputs(physical_viq, point_mask, cutoff)
    batch = x.shape[0]
    qref_arr = np.asarray(qref, dtype=np.float64)
    if qref_arr.shape != (batch,) or not np.isfinite(qref_arr).all() or (qref_arr <= 0.0).any():
        raise ValueError("qref must be finite positive [B]")

    raw_mask = m.copy()
    raw_mask[:, cutoff:] = False
    finite_iq = np.isfinite(x[..., 1]) & np.isfinite(x[..., 2])
    iq_valid = raw_mask & finite_iq

    # Clean invalid I/Q before arithmetic; never allow NaN * 0.
    i_phys = np.where(iq_valid, x[..., 1], 0.0).astype(np.float64)
    q_phys = np.where(iq_valid, x[..., 2], 0.0).astype(np.float64)

    if held_voltage_mask is None:
        held_v_mask = held_voltage_blocks(torch.from_numpy(iq_valid), mode=block_mode).numpy()
    else:
        hv = np.asarray(held_voltage_mask, dtype=bool)
        if hv.shape != iq_valid.shape:
            raise ValueError(f"held_voltage_mask shape {hv.shape} != {iq_valid.shape}")
        held_v_mask = hv & iq_valid

    finite_v = np.isfinite(x[..., 0])
    orig_v_valid = iq_valid & finite_v
    visible_v_mask = orig_v_valid & (~held_v_mask)
    v_visible = np.where(visible_v_mask, x[..., 0], 0.0).astype(np.float32)
    v_target = np.where(orig_v_valid, x[..., 0], 0.0).astype(np.float32)

    has_any = iq_valid.any(axis=-1)
    first_idx = np.argmax(iq_valid, axis=-1)
    q_first = np.take_along_axis(q_phys, first_idx[..., None], axis=-1).squeeze(-1)
    q_first = np.where(has_any, q_first, 0.0)

    qref_b = qref_arr[:, None, None, None]
    q64 = np.where(iq_valid, (q_phys - q_first[..., None]) / qref_b, 0.0)
    u64 = np.where(iq_valid, i_phys / qref_b, 0.0)

    # Legal time-integration edges: strictly adjacent valid points, same nonzero
    # current direction, strictly increasing q, |u_bar| >= 1e-4 h^-1, finite dt.
    adj_valid = iq_valid[..., 1:] & iq_valid[..., :-1]
    u_curr = u64[..., 1:]
    u_prev = u64[..., :-1]
    same_dir = ((u_curr > 0.0) & (u_prev > 0.0)) | ((u_curr < 0.0) & (u_prev < 0.0))
    dq_raw = q64[..., 1:] - q64[..., :-1]
    u_bar_raw = 0.5 * (u_curr + u_prev)
    abs_ubar = np.abs(u_bar_raw)
    edge_cand = adj_valid & same_dir & (dq_raw > 0.0) & (abs_ubar >= CURRENT_EPS_H_INV)

    dt_raw = np.zeros_like(dq_raw)
    np.divide(dq_raw, abs_ubar, out=dt_raw, where=edge_cand)
    edge_sub = edge_cand & np.isfinite(dt_raw) & (dt_raw > 0.0)

    edge_valid = np.zeros_like(iq_valid, dtype=bool)
    edge_valid[..., 1:] = edge_sub
    dq_full = np.zeros_like(q64)
    u_bar_full = np.zeros_like(q64)
    dt_full = np.zeros_like(q64)
    dq_full[..., 1:] = np.where(edge_sub, dq_raw, 0.0)
    u_bar_full[..., 1:] = np.where(edge_sub, u_bar_raw, 0.0)
    dt_full[..., 1:] = np.where(edge_sub, dt_raw, 0.0)
    segment_start = iq_valid & (~edge_valid)

    q32 = q64.astype(np.float32)
    u32 = u64.astype(np.float32)
    w32 = u32.copy()

    # Record-local relative spans S_chg / S_dis and integrated charge.
    q_hi = np.where(iq_valid, q64, -np.inf).max(axis=-1)
    q_lo = np.where(iq_valid, q64, np.inf).min(axis=-1)
    span64 = q_hi - q_lo
    span_valid = (iq_valid.sum(axis=-1) >= 2) & np.isfinite(span64) & (span64 > 0.0)
    span32 = np.where(span_valid, span64, 0.0).astype(np.float32)
    integrated_dq = dq_full.sum(axis=-1).astype(np.float32)
    integrated_dq_valid = edge_valid.any(axis=-1)

    # Diagnostic counts for edge anomalies.
    stats = {
        "iq_valid_points": int(iq_valid.sum()),
        "orig_v_valid_points": int(orig_v_valid.sum()),
        "visible_v_points": int(visible_v_mask.sum()),
        "held_v_points": int(held_v_mask.sum()),
        "legal_edges": int(edge_valid.sum()),
        "isolated_valid_points": int((iq_valid & (~edge_valid) & (~np.concatenate((edge_valid[..., 1:], np.zeros_like(edge_valid[..., :1])), axis=-1))).sum()),
        "dq_eq_zero_adj_edges": int((adj_valid & (dq_raw == 0.0)).sum()),
        "dq_lt_zero_reset_adj_edges": int((adj_valid & (dq_raw < 0.0)).sum()),
        "sign_flip_adj_edges": int((adj_valid & (~same_dir)).sum()),
        "low_current_adj_edges": int((adj_valid & same_dir & (dq_raw > 0.0) & (abs_ubar < CURRENT_EPS_H_INV)).sum()),
        "hole_broken_positions": int((iq_valid[..., 1:] & (~iq_valid[..., :-1])).sum()),
    }

    geom = {
        "q": q32,
        "u": u32,
        "w": w32,
        "u_bar": u_bar_full.astype(np.float32),
        "dq": dq_full.astype(np.float32),
        "dt_h": dt_full.astype(np.float32),
        "edge_valid": edge_valid,
        "segment_start": segment_start,
        "point_mask": raw_mask,
        "iq_valid": iq_valid,
        "orig_v_valid": orig_v_valid,
        "held_v_mask": held_v_mask,
        "visible_v_mask": visible_v_mask,
        "V_visible": v_visible,
        "V_target": v_target,
        "Qref": qref_arr.astype(np.float32),
        "S_chg": span32[:, :, 0],
        "S_dis": span32[:, :, 1],
        "S_chg_valid": span_valid[:, :, 0],
        "S_dis_valid": span_valid[:, :, 1],
        "integrated_dq": integrated_dq,
        "integrated_dq_valid": integrated_dq_valid,
    }
    return geom, stats


def _extract_visible_segments(q_1d: np.ndarray, u_1d: np.ndarray, vis_1d: np.ndarray) -> list[tuple[int, int]]:
    """Return maximal contiguous visible segments (start, end) without resets/holes/sign flips."""
    segments: list[tuple[int, int]] = []
    start: int | None = None
    for j in range(POINTS):
        if not vis_1d[j]:
            if start is not None:
                segments.append((start, j - 1))
                start = None
            continue
        if start is None:
            start = j
            continue
        same_dir = (u_1d[j] > 0.0 and u_1d[j - 1] > 0.0) or (u_1d[j] < 0.0 and u_1d[j - 1] < 0.0)
        non_decreasing = q_1d[j] >= q_1d[j - 1]
        if same_dir and non_decreasing:
            continue
        segments.append((start, j - 1))
        start = j
    if start is not None:
        segments.append((start, POINTS - 1))
    return segments


def _interpolate_curve_on_grid(
    grid: np.ndarray,
    q_1d: np.ndarray,
    v_1d: np.ndarray,
    u_1d: np.ndarray,
    segments: list[tuple[int, int]],
    diag: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Segment-aware linear interpolation of one reference curve onto ``grid``.

    Deterministic rules:
    - Overlapping segments covering ``q_g`` choose the earliest segment (smallest start index).
    - Exact hits (including repeated ``q``) choose the earliest matching index ``j0`` with ``(j0, j0)`` and weight ``(1.0, 0.0)``.
    - Adjacent knots are interval-supported only when both hit the *same* continuous segment.
    """
    knots = grid.shape[0]
    interp_idx = np.zeros((knots, 2), dtype=np.int64)
    interp_weight = np.zeros((knots, 2), dtype=np.float32)
    curve_v = np.zeros((knots,), dtype=np.float32)
    curve_u = np.zeros((knots,), dtype=np.float32)
    curve_mask = np.zeros((knots,), dtype=bool)
    seg_ids = np.full((knots,), -1, dtype=np.int64)

    for g in range(knots):
        q_g = float(grid[g])
        covering = [m_idx for m_idx, (s0, s1) in enumerate(segments) if float(q_1d[s0]) <= q_g <= float(q_1d[s1])]
        if not covering:
            continue
        if len(covering) > 1:
            diag["multi_segment_overlap_hits"] += 1
        m_star = covering[0]
        s0, s1 = segments[m_star]
        seg_q = q_1d[s0 : s1 + 1]
        exact_offsets = np.flatnonzero(seg_q == np.float32(q_g))
        if exact_offsets.size > 0:
            if exact_offsets.size > 1:
                diag["repeated_q_tie_hits"] += 1
            diag["exact_hit_knots"] += 1
            j0 = s0 + int(exact_offsets[0])
            interp_idx[g, 0] = j0
            interp_idx[g, 1] = j0
            interp_weight[g, 0] = np.float32(1.0)
            interp_weight[g, 1] = np.float32(0.0)
            curve_v[g] = v_1d[j0]
            curve_u[g] = u_1d[j0]
            curve_mask[g] = True
            seg_ids[g] = m_star
            continue

        # Strictly inside segment [seg_q[0], seg_q[-1]] since exact_offsets was empty.
        p_r = int(np.searchsorted(seg_q.astype(np.float64), q_g, side="right"))
        p_r = max(1, min(p_r, seg_q.size - 1))
        p_l = p_r - 1
        j_l = s0 + p_l
        j_r = s0 + p_r
        ql = float(q_1d[j_l])
        qr = float(q_1d[j_r])
        denom = qr - ql
        if denom <= 0.0:
            # Guard against extreme float32 tie after searchsorted
            interp_idx[g, 0] = j_l
            interp_idx[g, 1] = j_l
            interp_weight[g, 0] = np.float32(1.0)
            interp_weight[g, 1] = np.float32(0.0)
            curve_v[g] = v_1d[j_l]
            curve_u[g] = u_1d[j_l]
            curve_mask[g] = True
            seg_ids[g] = m_star
            continue
        wr = np.float32(np.clip((q_g - ql) / denom, 0.0, 1.0))
        wl = np.float32(1.0) - wr
        interp_idx[g, 0] = j_l
        interp_idx[g, 1] = j_r
        interp_weight[g, 0] = wl
        interp_weight[g, 1] = wr
        curve_v[g] = np.float32(float(wl) * float(v_1d[j_l]) + float(wr) * float(v_1d[j_r]))
        curve_u[g] = np.float32(float(wl) * float(u_1d[j_l]) + float(wr) * float(u_1d[j_r]))
        curve_mask[g] = True
        seg_ids[g] = m_star

    interval_mask = (
        curve_mask[:-1]
        & curve_mask[1:]
        & (seg_ids[:-1] >= 0)
        & (seg_ids[:-1] == seg_ids[1:])
    )
    return interp_idx, interp_weight, curve_v, curve_u, curve_mask, interval_mask, seg_ids


def _lookup_points_on_grid(
    q_phase: np.ndarray,
    iq_valid_phase: np.ndarray,
    grid: np.ndarray,
    common_mask: np.ndarray,
    common_interval_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lookup all ``[100, 150]`` points of one phase on the 64-knot common grid."""
    idx = np.zeros((RECORDS, POINTS, 2), dtype=np.int64)
    weight = np.zeros((RECORDS, POINTS, 2), dtype=np.float32)
    mask = np.zeros((RECORDS, POINTS), dtype=bool)
    knots = grid.shape[0]
    g_lo = float(grid[0])
    g_hi = float(grid[-1])
    if not (np.isfinite(g_lo) and np.isfinite(g_hi) and g_hi > g_lo):
        return idx, weight, mask

    grid64 = grid.astype(np.float64)
    valid_rec, valid_pt = np.nonzero(iq_valid_phase)
    if valid_rec.size == 0:
        return idx, weight, mask

    q_vals = q_phase[valid_rec, valid_pt]
    in_range = (q_vals >= grid[0]) & (q_vals <= grid[-1])
    if not in_range.any():
        return idx, weight, mask

    vr = valid_rec[in_range]
    vp = valid_pt[in_range]
    qv = q_vals[in_range]
    qv64 = qv.astype(np.float64)

    pos = np.searchsorted(grid64, qv64, side="right") - 1
    pos = np.clip(pos, 0, knots - 2)

    # Exact hit check against pos or pos + 1 (handles right endpoint grid[-1] too).
    hit_left = qv == grid[pos]
    hit_right = qv == grid[pos + 1]
    exact = hit_left | hit_right
    if exact.any():
        k_exact = np.where(hit_left[exact], pos[exact], pos[exact] + 1)
        ok_exact = common_mask[k_exact]
        if ok_exact.any():
            re = vr[exact][ok_exact]
            pe = vp[exact][ok_exact]
            ke = k_exact[ok_exact]
            idx[re, pe, 0] = ke
            idx[re, pe, 1] = ke
            weight[re, pe, 0] = np.float32(1.0)
            weight[re, pe, 1] = np.float32(0.0)
            mask[re, pe] = True

    strict = ~exact
    if strict.any():
        ps = pos[strict]
        ok_int = common_interval_mask[ps]
        if ok_int.any():
            rs = vr[strict][ok_int]
            pts = vp[strict][ok_int]
            ks = ps[ok_int]
            q_s = qv64[strict][ok_int]
            ql = grid64[ks]
            qr = grid64[ks + 1]
            wr = np.clip((q_s - ql) / (qr - ql), 0.0, 1.0).astype(np.float32)
            wl = np.float32(1.0) - wr
            idx[rs, pts, 0] = ks
            idx[rs, pts, 1] = ks + 1
            weight[rs, pts, 0] = wl
            weight[rs, pts, 1] = wr
            mask[rs, pts] = True

    return idx, weight, mask


def build_static_reference(
    geom: Dict[str, np.ndarray],
    *,
    view_mode: str = "clean",
    cutoff: int = 100,
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """Construct R1 -> R2 static multi-curve reference cache on geometry dict."""
    if view_mode not in VALID_VIEWS:
        raise ValueError(f"view_mode must be one of {VALID_VIEWS}, got {view_mode}")
    if cutoff not in VALID_CUTOFFS:
        raise ValueError(f"cutoff must be one of {VALID_CUTOFFS}, got {cutoff}")

    q = geom["q"]
    u = geom["u"]
    iq_valid = geom["iq_valid"]
    orig_v_valid = geom["orig_v_valid"]
    held_v_mask = geom["held_v_mask"]
    visible_v_mask = geom["visible_v_mask"]
    v_visible = geom["V_visible"]
    batch = q.shape[0]
    ref_limit = min(REFERENCE_RECORDS, cutoff)

    ref_record_idx = np.zeros((batch, PHASES, MAX_REF_CURVES), dtype=np.int64)
    ref_record_valid = np.zeros((batch, PHASES, MAX_REF_CURVES), dtype=bool)
    ref_grid_q = np.zeros((batch, PHASES, REF_KNOTS), dtype=np.float32)
    ref_interp_idx = np.zeros((batch, PHASES, MAX_REF_CURVES, REF_KNOTS, 2), dtype=np.int64)
    ref_interp_weight = np.zeros((batch, PHASES, MAX_REF_CURVES, REF_KNOTS, 2), dtype=np.float32)
    ref_curve_V = np.zeros((batch, PHASES, MAX_REF_CURVES, REF_KNOTS), dtype=np.float32)
    ref_curve_u = np.zeros((batch, PHASES, MAX_REF_CURVES, REF_KNOTS), dtype=np.float32)
    ref_curve_mask = np.zeros((batch, PHASES, MAX_REF_CURVES, REF_KNOTS), dtype=bool)
    ref_curve_interval_mask = np.zeros((batch, PHASES, MAX_REF_CURVES, REF_KNOTS - 1), dtype=bool)

    calib_grid_q = np.zeros((batch, PHASES, CALIB_KNOTS), dtype=np.float32)
    calib_curve_V = np.zeros((batch, PHASES, MAX_REF_CURVES, CALIB_KNOTS), dtype=np.float32)
    calib_curve_u = np.zeros((batch, PHASES, MAX_REF_CURVES, CALIB_KNOTS), dtype=np.float32)
    calib_curve_mask = np.zeros((batch, PHASES, MAX_REF_CURVES, CALIB_KNOTS), dtype=bool)

    lookup_idx = np.zeros((batch, RECORDS, PHASES, POINTS, 2), dtype=np.int64)
    lookup_weight = np.zeros((batch, RECORDS, PHASES, POINTS, 2), dtype=np.float32)
    lookup_mask = np.zeros((batch, RECORDS, PHASES, POINTS), dtype=bool)

    diag = {
        "phases_with_lt3_candidates": 0,
        "phases_with_3_or_4_candidates": 0,
        "phases_with_5_candidates": 0,
        "phases_with_empty_common_range": 0,
        "phases_with_zero_common_knots": 0,
        "multi_segment_overlap_hits": 0,
        "repeated_q_tie_hits": 0,
        "exact_hit_knots": 0,
        "cross_segment_interval_breaks": 0,
    }

    for b in range(batch):
        for s in range(PHASES):
            candidates: list[int] = []
            for k in range(ref_limit):
                vis = visible_v_mask[b, k, s]
                if int(vis.sum()) < MIN_REF_VISIBLE_POINTS:
                    continue
                q_vis = q[b, k, s, vis]
                if np.unique(q_vis).size < MIN_REF_UNIQUE_Q:
                    continue
                if float(q_vis.max()) - float(q_vis.min()) <= 0.0:
                    continue
                candidates.append(k)
                if len(candidates) == MAX_REF_CURVES:
                    break

            n_cand = len(candidates)
            if n_cand < MIN_REF_CURVES:
                diag["phases_with_lt3_candidates"] += 1
                continue
            if n_cand < MAX_REF_CURVES:
                diag["phases_with_3_or_4_candidates"] += 1
            else:
                diag["phases_with_5_candidates"] += 1

            for a, rec_k in enumerate(candidates):
                ref_record_idx[b, s, a] = rec_k
                ref_record_valid[b, s, a] = True

            curve_segments: list[list[tuple[int, int]]] = []
            q_mins: list[float] = []
            q_maxs: list[float] = []
            for rec_k in candidates:
                segs = _extract_visible_segments(q[b, rec_k, s], u[b, rec_k, s], visible_v_mask[b, rec_k, s])
                curve_segments.append(segs)
                if segs:
                    q_mins.append(min(float(q[b, rec_k, s, s0]) for s0, _ in segs))
                    q_maxs.append(max(float(q[b, rec_k, s, s1]) for _, s1 in segs))

            if len(q_mins) < MIN_REF_CURVES:
                diag["phases_with_empty_common_range"] += 1
                continue

            grid_lo = float(np.sort(np.asarray(q_mins, dtype=np.float64))[MIN_REF_CURVES - 1])
            grid_hi = float(np.sort(np.asarray(q_maxs, dtype=np.float64))[-MIN_REF_CURVES])
            if not (np.isfinite(grid_lo) and np.isfinite(grid_hi) and grid_hi > grid_lo):
                diag["phases_with_empty_common_range"] += 1
                continue

            grid64 = np.linspace(grid_lo, grid_hi, REF_KNOTS, dtype=np.float64).astype(np.float32)
            grid64[0] = np.float32(grid_lo)
            grid64[-1] = np.float32(grid_hi)
            grid16 = np.linspace(grid_lo, grid_hi, CALIB_KNOTS, dtype=np.float64).astype(np.float32)
            grid16[0] = np.float32(grid_lo)
            grid16[-1] = np.float32(grid_hi)

            if float(grid64[-1]) <= float(grid64[0]):
                diag["phases_with_empty_common_range"] += 1
                continue

            ref_grid_q[b, s] = grid64
            calib_grid_q[b, s] = grid16

            for a, rec_k in enumerate(candidates):
                segs = curve_segments[a]
                i_idx, i_w, cv, cu, cm, cim, seg_ids = _interpolate_curve_on_grid(
                    grid64, q[b, rec_k, s], v_visible[b, rec_k, s], u[b, rec_k, s], segs, diag
                )
                ref_interp_idx[b, s, a] = i_idx
                ref_interp_weight[b, s, a] = i_w
                ref_curve_V[b, s, a] = cv
                ref_curve_u[b, s, a] = cu
                ref_curve_mask[b, s, a] = cm
                ref_curve_interval_mask[b, s, a] = cim
                cross_seg = cm[:-1] & cm[1:] & (seg_ids[:-1] != seg_ids[1:])
                diag["cross_segment_interval_breaks"] += int(cross_seg.sum())

                _, _, c16_v, c16_u, c16_m, _, _ = _interpolate_curve_on_grid(
                    grid16, q[b, rec_k, s], v_visible[b, rec_k, s], u[b, rec_k, s], segs, diag
                )
                calib_curve_V[b, s, a] = c16_v
                calib_curve_u[b, s, a] = c16_u
                calib_curve_mask[b, s, a] = c16_m

    ref_support_count = ref_curve_mask.sum(axis=2, dtype=np.int64)
    ref_common_mask = ref_support_count >= MIN_REF_CURVES
    ref_common_interval_mask = ref_curve_interval_mask.sum(axis=2, dtype=np.int64) >= MIN_REF_CURVES
    ref_available = ref_common_mask.any(axis=-1)

    with torch.no_grad():
        v_ref_t, sup_v = supported_median_curve_axis(
            torch.from_numpy(ref_curve_V), torch.from_numpy(ref_curve_mask)
        )
        u_ref_t, sup_u = supported_median_curve_axis(
            torch.from_numpy(ref_curve_u), torch.from_numpy(ref_curve_mask)
        )
        calib_v_t, sup_cv = supported_median_curve_axis(
            torch.from_numpy(calib_curve_V), torch.from_numpy(calib_curve_mask)
        )
        calib_u_t, sup_cu = supported_median_curve_axis(
            torch.from_numpy(calib_curve_u), torch.from_numpy(calib_curve_mask)
        )

    if not torch.equal(sup_v, torch.from_numpy(ref_common_mask)) or not torch.equal(sup_u, torch.from_numpy(ref_common_mask)):
        raise RuntimeError("supported_median support mismatch on 64-knot grid")
    if not torch.equal(sup_cv, sup_cu):
        raise RuntimeError("supported_median support mismatch on 16-knot calibration grid")

    V_ref_raw = v_ref_t.numpy().astype(np.float32)
    u_ref_raw = u_ref_t.numpy().astype(np.float32)
    calib_V = calib_v_t.numpy().astype(np.float32)
    calib_u = calib_u_t.numpy().astype(np.float32)
    calib_mask = sup_cv.numpy()

    for b in range(batch):
        for s in range(PHASES):
            if not ref_available[b, s]:
                if ref_record_valid[b, s].any():
                    diag["phases_with_zero_common_knots"] += 1
                ref_grid_q[b, s] = 0.0
                calib_grid_q[b, s] = 0.0
                ref_interp_idx[b, s] = 0
                ref_interp_weight[b, s] = 0.0
                ref_curve_V[b, s] = 0.0
                ref_curve_u[b, s] = 0.0
                ref_curve_mask[b, s] = False
                ref_curve_interval_mask[b, s] = False
                ref_common_interval_mask[b, s] = False
                calib_V[b, s] = 0.0
                calib_u[b, s] = 0.0
                calib_mask[b, s] = False
                continue
            li, lw, lm = _lookup_points_on_grid(
                q[b, :, s, :],
                iq_valid[b, :, s, :],
                ref_grid_q[b, s],
                ref_common_mask[b, s],
                ref_common_interval_mask[b, s],
            )
            lookup_idx[b, :, s, :, :] = li
            lookup_weight[b, :, s, :, :] = lw
            lookup_mask[b, :, s, :] = lm

    feedback_mask = lookup_mask & visible_v_mask
    if view_mode == "masked":
        voltage_loss_mask = orig_v_valid & held_v_mask & lookup_mask
    else:
        voltage_loss_mask = np.zeros_like(orig_v_valid, dtype=bool)

    static_ref = {
        "ref_record_idx": ref_record_idx,
        "ref_record_valid": ref_record_valid,
        "ref_grid_q": ref_grid_q,
        "ref_interp_idx": ref_interp_idx,
        "ref_interp_weight": ref_interp_weight,
        "ref_curve_V": ref_curve_V,
        "ref_curve_u": ref_curve_u,
        "ref_curve_mask": ref_curve_mask,
        "ref_curve_interval_mask": ref_curve_interval_mask,
        "ref_support_count": ref_support_count,
        "ref_common_mask": ref_common_mask,
        "ref_common_interval_mask": ref_common_interval_mask,
        "V_ref_raw": V_ref_raw,
        "u_ref_raw": u_ref_raw,
        "calib_grid_q": calib_grid_q,
        "calib_V": calib_V,
        "calib_u": calib_u,
        "calib_mask": calib_mask,
        "ref_available": ref_available,
        "lookup_idx": lookup_idx,
        "lookup_weight": lookup_weight,
        "lookup_mask": lookup_mask,
        "feedback_mask": feedback_mask,
        "voltage_loss_mask": voltage_loss_mask,
    }
    return static_ref, diag


def build_static_cache_batch(
    physical_viq: np.ndarray,
    point_mask: np.ndarray,
    qref: np.ndarray,
    qref_fallback: np.ndarray,
    *,
    role: str = "train",
    view_mode: str = "clean",
    cutoff: int = 100,
    held_voltage_mask: np.ndarray | None = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """Build combined geometry + static reference dictionary for one batch."""
    if view_mode == "clean":
        block_mode = "full"
    elif view_mode == "masked":
        block_mode = "train_blocks" if role == "train" else "evaluation_blocks"
    else:
        raise ValueError(f"invalid view_mode {view_mode}")

    geom, g_diag = build_geometry(
        physical_viq,
        point_mask,
        qref,
        cutoff=cutoff,
        block_mode=block_mode,
        held_voltage_mask=held_voltage_mask,
    )
    static_ref, r_diag = build_static_reference(geom, view_mode=view_mode, cutoff=cutoff)
    out = dict(static_ref)
    out.update(geom)
    out["Qref_fallback"] = np.asarray(qref_fallback, dtype=bool)
    merged_diag = dict(g_diag)
    merged_diag.update(r_diag)
    return out, merged_diag


def calibrate_source_train(train_clean_cache: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Compute frozen fold source-train calibration bounds and 16-knot V stats."""
    dt_h = train_clean_cache["dt_h"]
    edge_valid = train_clean_cache["edge_valid"]
    u = train_clean_cache["u"]
    iq_valid = train_clean_cache["iq_valid"]
    v_ref_raw = train_clean_cache["V_ref_raw"]
    ref_common_mask = train_clean_cache["ref_common_mask"]
    calib_v = train_clean_cache["calib_V"]
    calib_mask = train_clean_cache["calib_mask"]

    pos_dt = dt_h[edge_valid].astype(np.float64)
    if pos_dt.size == 0 or not np.isfinite(pos_dt).all():
        raise RuntimeError("BLOCKED: no positive dt_h samples in source-train clean cache")

    seg_durations: list[float] = []
    batch, records, phases, points = edge_valid.shape
    for b in range(batch):
        for k in range(records):
            for s in range(phases):
                ev = edge_valid[b, k, s]
                if not ev.any():
                    continue
                acc = 0.0
                in_run = False
                for j in range(points):
                    if ev[j]:
                        acc += float(dt_h[b, k, s, j])
                        in_run = True
                    elif in_run:
                        seg_durations.append(acc)
                        acc = 0.0
                        in_run = False
                if in_run:
                    seg_durations.append(acc)
    if not seg_durations:
        raise RuntimeError("BLOCKED: no legal continuous segment durations in source-train clean cache")
    seg_dur_arr = np.asarray(seg_durations, dtype=np.float64)

    tau_min = float(max(float(np.quantile(pos_dt, 0.10, method="linear")), 1e-5))
    tau_max = float(max(10.0 * tau_min, float(np.quantile(seg_dur_arr, 0.90, method="linear"))))

    phases_cal: Dict[str, Any] = {}
    calib_v_mean: list[float] = []
    calib_v_std: list[float] = []

    for s in range(PHASES):
        spans: list[float] = []
        for b in range(batch):
            cm = ref_common_mask[b, s]
            if int(cm.sum()) < 2:
                continue
            vals = v_ref_raw[b, s, cm].astype(np.float64)
            p95 = float(np.quantile(vals, 0.95, method="linear"))
            p05 = float(np.quantile(vals, 0.05, method="linear"))
            spans.append(p95 - p05)
        if not spans:
            raise RuntimeError(f"BLOCKED: no supported V_ref_raw spans for phase {s} in source-train clean cache")
        s_v = float(max(float(np.median(np.asarray(spans, dtype=np.float64))), 0.02))

        u_vals = np.abs(u[:, :, s, :][iq_valid[:, :, s, :]]).astype(np.float64)
        if u_vals.size == 0 or not np.isfinite(u_vals).all():
            raise RuntimeError(f"BLOCKED: no valid |u| samples for phase {s} in source-train clean cache")
        u90 = float(max(float(np.quantile(u_vals, 0.90, method="linear")), 0.1))

        r_max = float(s_v / u90)
        g_max = float(s_v / (u90 / 1.0))
        eps_v2 = float((0.05 * s_v) ** 2)

        cv = calib_v[:, s, :][calib_mask[:, s, :]].astype(np.float64)
        if cv.size == 0 or not np.isfinite(cv).all():
            raise RuntimeError(f"BLOCKED: no supported calib_V values for phase {s} in source-train clean cache")
        mean_v = float(np.mean(cv))
        std_raw = float(np.std(cv, ddof=0))
        std_v = float(max(std_raw, 1e-6))
        calib_v_mean.append(mean_v)
        calib_v_std.append(std_v)

        phases_cal[f"phase{s}"] = {
            "phase_name": "charge" if s == 0 else "discharge",
            "v_ref_raw_span_cells": len(spans),
            "sV_V": s_v,
            "u_valid_samples": int(u_vals.size),
            "u90_h_inv": u90,
            "R_max_Vh": r_max,
            "G_max_V": g_max,
            "eps_V2": eps_v2,
            "calib_V_samples": int(cv.size),
            "calib_V_mean_V": mean_v,
            "calib_V_std_raw_V": std_raw,
            "calib_V_std_V": std_v,
        }

    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "quantile_method": "linear",
        "source_role": "train_clean_only",
        "positive_dt_h_samples": int(pos_dt.size),
        "segment_duration_h_samples": int(seg_dur_arr.size),
        "tau_min_h": tau_min,
        "tau_max_h": tau_max,
        "calib_V_mean": calib_v_mean,
        "calib_V_std": calib_v_std,
        "phases": phases_cal,
    }


def apply_calib_v_norm(cache: Dict[str, np.ndarray], calibration: Dict[str, Any]) -> np.ndarray:
    """Standardize 16-knot ``calib_V`` using frozen fold source-train statistics."""
    mean = np.asarray(calibration["calib_V_mean"], dtype=np.float64)[None, :, None]
    std = np.asarray(calibration["calib_V_std"], dtype=np.float64)[None, :, None]
    calib_v = cache["calib_V"].astype(np.float64)
    calib_mask = cache["calib_mask"]
    norm = np.where(calib_mask, (calib_v - mean) / std, 0.0).astype(np.float32)
    cache["calib_V_norm"] = norm
    return norm

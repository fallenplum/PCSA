"""Self-referenced directional physical observations and balanced stress clock (Sections 3 & 4)."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

EARLY_REF_RECORDS = 20
VDRIFT_GRID_POINTS = 32
VDRIFT_MIN_MATCH_POINTS = 8
VDRIFT_MIN_EARLY_CURVES = 3
VDRIFT_REL_CURRENT_TOL_MULT = 0.25
MODULATION_WEIGHT = 0.5
CLOCK_CLIP_MAX = 3.0


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Compute exact weighted median in FP64."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if v.size == 0 or w.size != v.size:
        raise ValueError("weighted_median requires non-empty matched arrays")
    w_sum = float(np.sum(w))
    if not (np.isfinite(w_sum) and w_sum > 0.0):
        raise ValueError("weighted_median requires positive finite weight sum")
    order = np.argsort(v, kind="mergesort")
    v_s = v[order]
    w_s = w[order]
    cdf = np.cumsum(w_s) / w_sum
    idx = int(np.searchsorted(cdf, 0.5, side="left"))
    return float(v_s[min(idx, len(v_s) - 1)])


def extract_stage1_directional(
    physical: np.ndarray,
    point_mask: np.ndarray,
    *,
    cutoff: int = 100,
) -> Dict[str, np.ndarray]:
    """Identify reliable directions, single-cell Q_ref, ell_bal, and relative current load r.

    Strictly isolates k < cutoff (both physical values and mask beyond cutoff are cleared
    before any calculation) and cleans invalid entries before arithmetic so 0*NaN never occurs.
    """
    phys = np.asarray(physical)
    pm_in = np.asarray(point_mask, dtype=bool)
    if phys.ndim != 5 or phys.shape[1:] != (100, 2, 150, 3) or pm_in.shape != phys.shape[:-1]:
        raise ValueError(f"Expected physical [N,100,2,150,3] and mask [N,100,2,150], got {phys.shape} / {pm_in.shape}")
    if not (1 <= int(cutoff) <= 100):
        raise ValueError(f"cutoff must be in 1..100, got {cutoff}")

    n_cells = phys.shape[0]
    pm = pm_in.copy()
    pm[:, cutoff:] = False

    I_raw = phys[..., 1].astype(np.float64)
    Q_raw = phys[..., 2].astype(np.float64)
    iq_v = pm & np.isfinite(I_raw) & np.isfinite(Q_raw)

    # Safe masked cleanup before arithmetic (zero out everything outside iq_v)
    I = np.where(iq_v, I_raw, 0.0)
    Q = np.where(iq_v, Q_raw, 0.0)
    m_rec = iq_v.any(axis=(-1, -2))  # [N, 100]

    # Adjacent continuous directional pairs vp: [N, 100, 2, 149]
    adj = iq_v[..., :-1] & iq_v[..., 1:]
    I0, I1 = I[..., :-1], I[..., 1:]
    Q0, Q1 = Q[..., :-1], Q[..., 1:]
    dq = Q1 - Q0
    non_reset = dq >= 0.0

    same_act = np.zeros_like(adj)
    same_act[:, :, 0, :] = (I0[:, :, 0, :] > 0.0) & (I1[:, :, 0, :] > 0.0)
    same_act[:, :, 1, :] = (I0[:, :, 1, :] < 0.0) & (I1[:, :, 1, :] < 0.0)
    same_rest = (I0 == 0.0) & (I1 == 0.0) & (dq == 0.0)
    vp = adj & non_reset & (same_act | same_rest)

    # Directional reliability metrics (independent of Q_ref)
    n_pts = iq_v.sum(axis=-1)
    n_pairs = vp.sum(axis=-1)
    abs_dq = np.where(vp, np.abs(dq), 0.0)
    ell_raw = abs_dq.sum(axis=-1)
    q_hi = np.where(iq_v, Q, -np.inf).max(axis=-1)
    q_lo = np.where(iq_v, Q, np.inf).min(axis=-1)
    tot_span = np.where(n_pts > 0, q_hi - q_lo, 0.0)
    has_reset = (adj & (~non_reset)).any(axis=-1)

    cont_ok = (
        (n_pairs >= 4)
        & (n_pairs >= 0.5 * np.maximum(n_pts - 1, 1))
        & (has_reset | (tot_span <= 0.0) | (ell_raw >= 0.5 * tot_span))
    )

    # Single-cell reference capacity Q_ref using ONLY first min(20, cutoff) records
    # When no capacity reset is present in a reliable direction, use ell_raw[k,b] (sum of
    # contiguous non-reset segments of that direction) so mid-phase holes do not artificially
    # split Q_ref below directional throughput; when a reset IS present, take max contiguous branch.
    ref_limit = min(EARLY_REF_RECORDS, int(cutoff))
    q_ref = np.zeros((n_cells,), dtype=np.float64)
    qref_valid = np.zeros((n_cells,), dtype=bool)
    qref_early_count = np.zeros((n_cells,), dtype=np.int64)

    for i in range(n_cells):
        s_list = []
        for k in range(ref_limit):
            s_k = 0.0
            for b in (0, 1):
                if not cont_ok[i, k, b]:
                    continue
                if not has_reset[i, k, b]:
                    sp = float(ell_raw[i, k, b])
                    if np.isfinite(sp) and sp > s_k:
                        s_k = sp
                else:
                    vpb = vp[i, k, b]
                    padded = np.concatenate(([False], vpb, [False]))
                    diff = np.diff(padded.astype(np.int8))
                    starts = np.flatnonzero(diff == 1)
                    ends = np.flatnonzero(diff == -1)
                    for a, e in zip(starts, ends):
                        if (e - a) >= 4:
                            sp = float(Q[i, k, b, e] - Q[i, k, b, a])
                            if np.isfinite(sp) and sp > s_k:
                                s_k = sp
            if s_k > 0.0:
                s_list.append(s_k)
        qref_early_count[i] = len(s_list)
        if s_list:
            q_ref[i] = float(np.median(np.asarray(s_list, dtype=np.float64)))
            qref_valid[i] = True

    m_dir = qref_valid[:, None, None] & cont_ok
    qr_safe = np.where(qref_valid, q_ref, 1.0)[:, None, None]
    ell = np.where(m_dir, ell_raw / qr_safe, 0.0)

    n_dir = m_dir.sum(axis=-1)  # [N, 100] in {0, 1, 2}
    ell_bal = np.where(n_dir > 0, (m_dir * ell).sum(axis=-1) / np.maximum(n_dir, 1), 0.0)

    # Directional current load r[k, b] in h^-1
    i_bar = 0.5 * (np.abs(I0) + np.abs(I1))
    num_r = np.where(vp, i_bar * np.abs(dq), 0.0).sum(axis=-1)
    den_r = np.where(ell_raw > 0.0, ell_raw, 1.0)
    r_raw = num_r / (qr_safe * den_r)
    m_I = m_dir & (ell_raw > 0.0) & np.isfinite(r_raw) & (r_raw > 0.0)
    r_val = np.where(m_I, r_raw, 0.0)

    return {
        "iq_valid": iq_v,
        "vp": vp,
        "m_rec": m_rec,
        "Q_ref": q_ref,
        "qref_valid": qref_valid,
        "qref_early_count": qref_early_count,
        "m_dir": m_dir,
        "n_dir": n_dir,
        "ell": ell,
        "ell_bal": ell_bal,
        "r": r_val,
        "m_I": m_I,
        "has_reset": has_reset,
    }


def compute_vdrift(
    physical: np.ndarray,
    point_mask: np.ndarray,
    stage1: Dict[str, np.ndarray],
    s_r: float,
    *,
    cutoff: int = 100,
) -> Dict[str, np.ndarray]:
    """Compute self-referenced voltage drift d[k,b] and validity m_V[k,b] (Section 3.5)."""
    phys = np.asarray(physical)
    pm_in = np.asarray(point_mask, dtype=bool)
    n_cells = phys.shape[0]
    pm = pm_in.copy()
    pm[:, cutoff:] = False

    V_raw = phys[..., 0].astype(np.float64)
    I_raw = phys[..., 1].astype(np.float64)
    Q_raw = phys[..., 2].astype(np.float64)
    vv = stage1["iq_valid"] & np.isfinite(V_raw)
    V = np.where(vv, V_raw, 0.0)
    I = np.where(vv, I_raw, 0.0)
    Q = np.where(vv, Q_raw, 0.0)

    vp_v = stage1["vp"] & vv[..., :-1] & vv[..., 1:]
    has_reset = (vv[..., :-1] & vv[..., 1:] & (Q[..., 1:] < Q[..., :-1])).any(axis=-1)

    q_ref = stage1["Q_ref"]
    qref_valid = stage1["qref_valid"]
    m_dir = stage1["m_dir"]

    d_val = np.zeros((n_cells, 100, 2), dtype=np.float64)
    m_V = np.zeros((n_cells, 100, 2), dtype=bool)
    ref_avail = np.zeros((n_cells, 2), dtype=bool)
    matched_pts_count = np.zeros((n_cells, 100, 2), dtype=np.int64)

    ref_limit = min(EARLY_REF_RECORDS, int(cutoff))
    current_tol = VDRIFT_REL_CURRENT_TOL_MULT * float(s_r)

    for i in range(n_cells):
        if not qref_valid[i]:
            continue
        qr = float(q_ref[i])
        for b in (0, 1):
            curves = [None] * 100
            for k in range(int(cutoff)):
                if not m_dir[i, k, b] or int(vp_v[i, k, b].sum()) < 7:
                    continue
                padded = np.concatenate(([False], vp_v[i, k, b], [False]))
                diff = np.diff(padded.astype(np.int8))
                starts = np.flatnonzero(diff == 1)
                ends = np.flatnonzero(diff == -1)
                if len(starts) == 0:
                    continue
                if has_reset[i, k, b]:
                    # Reset present: do not assume common local origin across branches; use primary branch only
                    spans = Q[i, k, b, ends] - Q[i, k, b, starts]
                    best = int(np.argmax(spans))
                    starts, ends = starts[best : best + 1], ends[best : best + 1]
                q0 = float(Q[i, k, b, starts[0]])
                segs = []
                for a, e in zip(starts, ends):
                    qs = (Q[i, k, b, a : e + 1] - q0) / qr
                    if qs[-1] > qs[0]:
                        segs.append(
                            (
                                qs,
                                V[i, k, b, a : e + 1],
                                np.abs(I[i, k, b, a : e + 1]) / qr,
                            )
                        )
                if segs:
                    curves[k] = segs

            early = [curves[k] for k in range(ref_limit) if curves[k] is not None]
            if len(early) < VDRIFT_MIN_EARLY_CURVES:
                continue
            q_lo = float(np.sort([c[0][0][0] for c in early])[VDRIFT_MIN_EARLY_CURVES - 1])
            q_hi = float(np.sort([c[-1][0][-1] for c in early])[-VDRIFT_MIN_EARLY_CURVES])
            if not (np.isfinite(q_lo) and np.isfinite(q_hi) and q_hi > q_lo):
                continue

            grid = np.linspace(q_lo, q_hi, VDRIFT_GRID_POINTS, dtype=np.float64)
            ev_v = np.full((len(early), VDRIFT_GRID_POINTS), np.nan, dtype=np.float64)
            ev_r = np.full((len(early), VDRIFT_GRID_POINTS), np.nan, dtype=np.float64)
            for idx_e, segs in enumerate(early):
                for qs, vs, rs in segs:
                    mg = (grid >= qs[0]) & (grid <= qs[-1])
                    if mg.any():
                        ev_v[idx_e, mg] = np.interp(grid[mg], qs, vs)
                        ev_r[idx_e, mg] = np.interp(grid[mg], qs, rs)

            ref_ok = np.isfinite(ev_v).sum(axis=0) >= VDRIFT_MIN_EARLY_CURVES
            if int(ref_ok.sum()) < VDRIFT_MIN_MATCH_POINTS:
                continue
            ref_avail[i, b] = True
            u_ref = np.zeros((VDRIFT_GRID_POINTS,), dtype=np.float64)
            r_ref = np.zeros((VDRIFT_GRID_POINTS,), dtype=np.float64)
            u_ref[ref_ok] = np.nanmedian(ev_v[:, ref_ok], axis=0)
            r_ref[ref_ok] = np.nanmedian(ev_r[:, ref_ok], axis=0)

            for k in range(int(cutoff)):
                segs = curves[k]
                if segs is None:
                    continue
                vo = np.full((VDRIFT_GRID_POINTS,), np.nan, dtype=np.float64)
                ro = np.full((VDRIFT_GRID_POINTS,), np.nan, dtype=np.float64)
                for qs, vs, rs in segs:
                    mg = (grid >= qs[0]) & (grid <= qs[-1])
                    if mg.any():
                        vo[mg] = np.interp(grid[mg], qs, vs)
                        ro[mg] = np.interp(grid[mg], qs, rs)
                ok = ref_ok & np.isfinite(vo) & np.isfinite(ro)
                ok = ok & (np.abs(np.where(ok, ro - r_ref, 0.0)) <= current_tol)
                cnt_k = int(ok.sum())
                matched_pts_count[i, k, b] = cnt_k
                if cnt_k >= VDRIFT_MIN_MATCH_POINTS:
                    d_val[i, k, b] = float(np.median(np.abs(vo[ok] - u_ref[ok])))
                    m_V[i, k, b] = True

    return {
        "d": d_val,
        "m_V": m_V,
        "ref_avail": ref_avail,
        "matched_pts_count": matched_pts_count,
    }


def _record_balanced_weights(valid_mask: np.ndarray) -> np.ndarray:
    """Assign weight 1/n_valid_dir_in_record to each valid directional observation [N, 100, 2]."""
    n_dir = valid_mask.sum(axis=-1, keepdims=True)
    return np.where(valid_mask, 1.0 / np.maximum(n_dir, 1), 0.0)


def _cell_balanced_weights(valid_mask: np.ndarray) -> np.ndarray:
    """Assign equal weight per contributing battery cell (1 / cell_valid_weight_sum)."""
    rec_w = _record_balanced_weights(valid_mask)
    cell_sum = rec_w.sum(axis=(1, 2), keepdims=True)
    return np.where(valid_mask, rec_w / np.maximum(cell_sum, 1e-12), 0.0)


def calibrate_source_scales(train_physical: np.ndarray, train_mask: np.ndarray) -> Dict[str, Any]:
    """Fit source-train-only s_r, s_d, and s_p using locked record-balanced calibration."""
    s1 = extract_stage1_directional(train_physical, train_mask, cutoff=100)
    r_pos = s1["m_I"] & (s1["r"] > 0.0) & np.isfinite(s1["r"])
    if not r_pos.any():
        raise RuntimeError("No positive valid relative current observations in source_train")

    w_r_rec = _record_balanced_weights(r_pos)
    w_r_cell = _cell_balanced_weights(r_pos)
    s_r_rec = weighted_median(s1["r"][r_pos], w_r_rec[r_pos])
    s_r_unw = float(np.median(s1["r"][r_pos]))
    s_r_cell = weighted_median(s1["r"][r_pos], w_r_cell[r_pos])
    s_r = max(s_r_rec, 1e-6)

    vd = compute_vdrift(train_physical, train_mask, s1, s_r, cutoff=100)
    d_pos = vd["m_V"] & (vd["d"] > 0.0) & np.isfinite(vd["d"])
    if not d_pos.any():
        raise RuntimeError("No positive valid voltage drift observations in source_train")

    w_d_rec = _record_balanced_weights(d_pos)
    w_d_cell = _cell_balanced_weights(d_pos)
    s_d_rec = weighted_median(vd["d"][d_pos], w_d_rec[d_pos])
    s_d_unw = float(np.median(vd["d"][d_pos]))
    s_d_cell = weighted_median(vd["d"][d_pos], w_d_cell[d_pos])
    s_d = max(s_d_rec, 1e-3)

    # Bounded modulations phi(u) = u/(1+u) with neutral median fallback 0.5
    u_r = np.where(s1["m_I"], s1["r"] / s_r, 0.0)
    R_raw = u_r / (1.0 + u_r)
    R_tilde = np.where(s1["m_I"], R_raw, 0.5)

    u_d = np.where(vd["m_V"], vd["d"] / s_d, 0.0)
    D_raw = u_d / (1.0 + u_d)
    D_tilde = np.where(vd["m_V"], D_raw, 0.5)

    p_b = s1["ell"] * (1.0 + MODULATION_WEIGHT * R_tilde + MODULATION_WEIGHT * D_tilde)
    n_dir = s1["n_dir"]
    p_rec = np.where(n_dir > 0, (s1["m_dir"] * p_b).sum(axis=-1) / np.maximum(n_dir, 1), 0.0)
    p_pos = (n_dir > 0) & (p_rec > 0.0) & np.isfinite(p_rec)
    if not p_pos.any():
        raise RuntimeError("No positive valid balanced stress proxy p in source_train")
    s_p = float(np.median(p_rec[p_pos]))
    if not (np.isfinite(s_p) and s_p > 0.0):
        raise RuntimeError(f"Invalid source_train s_p={s_p}")

    return {
        "schema": "psc_mamba2_v4_source_train_clock_scales_v1",
        "calibration_policy": "record_balanced_directional_median",
        "s_r": float(s_r),
        "s_d": float(s_d),
        "s_p": float(s_p),
        "diagnostics": {
            "s_r_record_balanced": float(s_r_rec),
            "s_r_unweighted_directional": float(s_r_unw),
            "s_r_cell_balanced": float(s_r_cell),
            "s_r_floor_applied": bool(s_r_rec < 1e-6),
            "s_d_record_balanced": float(s_d_rec),
            "s_d_unweighted_directional": float(s_d_unw),
            "s_d_cell_balanced": float(s_d_cell),
            "s_d_floor_applied": bool(s_d_rec < 1e-3),
            "r_pos_count": int(r_pos.sum()),
            "d_pos_count": int(d_pos.sum()),
            "p_pos_records": int(p_pos.sum()),
            "qref_valid_rate": float(s1["qref_valid"].mean()),
        },
    }


def compute_observations_and_clock(
    physical: np.ndarray,
    point_mask: np.ndarray,
    scales: Dict[str, Any],
    *,
    cutoff: int = 100,
) -> Dict[str, np.ndarray]:
    """Build self-referenced physical observations A_k [N,100,16] and stress clock Delta_k [N,100]."""
    s_r = float(scales["s_r"])
    s_d = float(scales["s_d"])
    s_p = float(scales["s_p"])
    if not (s_r > 0.0 and s_d > 0.0 and s_p > 0.0):
        raise ValueError("Invalid calibration scales")

    s1 = extract_stage1_directional(physical, point_mask, cutoff=cutoff)
    vd = compute_vdrift(physical, point_mask, s1, s_r, cutoff=cutoff)

    u_r = np.where(s1["m_I"], s1["r"] / s_r, 0.0)
    R_raw = u_r / (1.0 + u_r)
    R_tilde = np.where(s1["m_I"], R_raw, 0.5)

    u_d = np.where(vd["m_V"], vd["d"] / s_d, 0.0)
    D_raw = u_d / (1.0 + u_d)
    D_tilde = np.where(vd["m_V"], D_raw, 0.5)

    m_dir = s1["m_dir"]
    n_dir = s1["n_dir"]
    m_rec = s1["m_rec"]
    ell = s1["ell"]
    ell_bal = s1["ell_bal"]

    p_b = ell * (1.0 + MODULATION_WEIGHT * R_tilde + MODULATION_WEIGHT * D_tilde)
    p_rec = np.where(n_dir > 0, (m_dir * p_b).sum(axis=-1) / np.maximum(n_dir, 1), 0.0)
    Delta = np.where(
        ~m_rec,
        0.0,
        np.where(n_dir > 0, np.minimum(CLOCK_CLIP_MAX, p_rec / s_p), 1.0),
    )
    fallback_flag = m_rec & (n_dir == 0)
    m_bal = n_dir > 0

    # Zero strictly outside m_rec and beyond cutoff
    active = m_rec.copy()
    active[:, cutoff:] = False
    Delta = np.where(active, Delta, 0.0)
    tau = np.cumsum(Delta, axis=1)

    qref_valid_2d = np.broadcast_to(s1["qref_valid"][:, None], m_rec.shape)
    A = np.stack(
        [
            np.where(m_dir[..., 0], np.clip(ell[..., 0], 0.0, 5.0), 0.0),
            np.where(m_dir[..., 1], np.clip(ell[..., 1], 0.0, 5.0), 0.0),
            np.where(m_bal, np.clip(ell_bal, 0.0, 5.0), 0.0),
            R_tilde[..., 0],
            R_tilde[..., 1],
            D_tilde[..., 0],
            D_tilde[..., 1],
            m_rec.astype(np.float64),
            m_dir[..., 0].astype(np.float64),
            m_dir[..., 1].astype(np.float64),
            s1["m_I"][..., 0].astype(np.float64),
            s1["m_I"][..., 1].astype(np.float64),
            vd["m_V"][..., 0].astype(np.float64),
            vd["m_V"][..., 1].astype(np.float64),
            qref_valid_2d.astype(np.float64),
            fallback_flag.astype(np.float64),
        ],
        axis=-1,
    )
    A = np.where(active[..., None], A, 0.0).astype(np.float32)

    return {
        "A_k": A,
        "Delta": Delta.astype(np.float32),
        "Delta_fp64": Delta,
        "tau": tau.astype(np.float32),
        "Q_ref": s1["Q_ref"].astype(np.float32),
        "qref_valid": s1["qref_valid"],
        "ell": ell.astype(np.float32),
        "ell_bal": ell_bal.astype(np.float32),
        "m_rec": m_rec,
        "m_dir": m_dir,
        "n_dir": n_dir,
        "m_bal": m_bal,
        "r": s1["r"].astype(np.float32),
        "m_I": s1["m_I"],
        "d": vd["d"].astype(np.float32),
        "m_V": vd["m_V"],
        "R_tilde": R_tilde.astype(np.float32),
        "D_tilde": D_tilde.astype(np.float32),
        "p_b": p_b.astype(np.float32),
        "p_rec": p_rec.astype(np.float32),
        "fallback_flag": fallback_flag,
        "has_reset": s1["has_reset"],
    }

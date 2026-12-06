"""E2 Physical observation feature extraction (F0, F1-F6) with zero leakage & no nominal capacity."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from scripts.psc_mamba2_v4.observations import extract_stage1_directional
from scripts.degradation_information_audit import common as dc

N_GRID = 64
MIN_MATCH_PTS = 8
MIN_OVERLAP_FRAC = 0.50
MATCH_SR_MULT = 0.25
EPS_Q = 1e-10
EPS_V = 1e-8


@dataclass(frozen=True)
class FeatureMeta:
    name: str
    family: str       # F0..F6
    direction: str    # chg, dis, both
    pair: str         # all, 10v100, win, 10_50_100
    matching: str     # none, unmatched, matched
    stat_kind: str    # general, signed, abs_only, local, quality
    unit_kind: str    # quality, abs_viq, rel_cap, abs_qdiff, rel_qdiff, vdiff, protocol
    description: str


def _safe_stat(arr: np.ndarray, fn: Any, default: float = np.nan) -> float:
    a = arr[np.isfinite(arr)]
    if len(a) == 0:
        return default
    return float(fn(a))


def _summary_basic(vals: np.ndarray) -> Tuple[float, float, float, float, float, float, float]:
    a = vals[np.isfinite(vals)]
    if len(a) == 0:
        return (np.nan,) * 7
    return (
        float(np.mean(a)),
        float(np.std(a, ddof=0)),
        float(np.min(a)),
        float(np.max(a)),
        float(np.percentile(a, 10)),
        float(np.percentile(a, 50)),
        float(np.percentile(a, 90)),
    )


def _extract_reliable_segments(
    phys_row: np.ndarray,   # [150, 3] (V, I, Q)
    pm_row: np.ndarray,     # [150] bool
    phase: int,             # 0=chg, 1=dis
    q_ref: float,
) -> Optional[Dict[str, Any]]:
    """Build hole-aware, reset-aware continuous segments for one record and phase."""
    v_raw = phys_row[:, 0].astype(np.float64)
    i_raw = phys_row[:, 1].astype(np.float64)
    q_raw = phys_row[:, 2].astype(np.float64)
    valid = pm_row & np.isfinite(v_raw) & np.isfinite(i_raw) & np.isfinite(q_raw)
    if int(valid.sum()) < 8 or not (np.isfinite(q_ref) and q_ref > 0.0):
        return None

    adj = valid[:-1] & valid[1:]
    dq = q_raw[1:] - q_raw[:-1]
    non_reset = dq >= 0.0
    if phase == 0:
        same_act = (i_raw[:-1] > 0.0) & (i_raw[1:] > 0.0)
    else:
        same_act = (i_raw[:-1] < 0.0) & (i_raw[1:] < 0.0)
    same_rest = (i_raw[:-1] == 0.0) & (i_raw[1:] == 0.0) & (dq == 0.0)
    vp = adj & non_reset & (same_act | same_rest)
    has_reset = bool((adj & (~non_reset)).any())

    padded = np.concatenate(([False], vp, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    # Keep segments with at least 4 points (3 pairs)
    segs_idx = [(int(a), int(e)) for a, e in zip(starts, ends) if (e - a) >= 3]
    if not segs_idx:
        return None

    if has_reset:
        # Reset breaks local origin consistency; keep primary longest continuous branch only
        spans = [float(q_raw[e] - q_raw[a]) for a, e in segs_idx]
        best = int(np.argmax(spans))
        segs_idx = [segs_idx[best]]

    q0 = float(q_raw[segs_idx[0][0]])
    q_segs = []
    for a, e in segs_idx:
        Q_loc = q_raw[a : e + 1] - q0
        q_norm = Q_loc / q_ref
        V_seg = v_raw[a : e + 1]
        r_seg = np.abs(i_raw[a : e + 1]) / q_ref
        if Q_loc[-1] > Q_loc[0]:
            q_segs.append((Q_loc, q_norm, V_seg, r_seg))
    if not q_segs:
        return None

    # Check single-valued Q(V) reliability WITHOUT global sorting
    # Trim trailing CV hold only on last segment if end points sit at cutoff voltage
    v_all = np.concatenate([s[2] for s in q_segs])
    q_all = np.concatenate([s[0] for s in q_segs])
    v_tail = v_all[-1]
    qv_segs: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    qv_reliable = False

    # Inspect merged ordered sequence (preserving segment gaps cleanly for monotonicity check)
    non_cv_global = np.flatnonzero(np.abs(v_all - v_tail) > 0.005)
    if len(non_cv_global) >= 8:
        # Trim each segment past last non-CV voltage if needed
        v_cutoff_end = int(non_cv_global[-1]) + 1
        # Check monotonicity on v_all[:v_cutoff_end] (ignoring exact segment boundaries)
        v_sub = v_all[:v_cutoff_end]
        q_sub = q_all[:v_cutoff_end]
        vspan = float(v_sub.max() - v_sub.min())
        dv = np.diff(v_sub)
        back = float(np.sum(np.maximum(-dv if phase == 0 else dv, 0.0))) / max(vspan, 1e-6)
        net = float((v_sub[-1] - v_sub[0]) if phase == 0 else (v_sub[0] - v_sub[-1]))
        qtot = max(float(q_sub[-1] - q_sub[0]), 1e-6)
        dq_sub = np.maximum(np.diff(q_sub), 0.0)
        flat_in = float(np.sum(dq_sub[np.abs(dv) < 0.001])) / qtot
        if (back <= 0.15) and (net >= 0.08) and (vspan >= 0.10) and (flat_in <= 0.65):
            # Build strictly monotonic sub-segments within each contiguous piece (only clamping tiny jitter <= 2mV)
            rem = v_cutoff_end
            for Q_loc, q_norm, V_seg, r_seg in q_segs:
                if rem <= 0:
                    break
                take = min(len(V_seg), rem)
                rem -= take
                if take < 4:
                    continue
                Vs = V_seg[:take]
                Qs = Q_loc[:take]
                qs = q_norm[:take]
                rs = r_seg[:take]
                if phase == 0:
                    V_env = np.maximum.accumulate(Vs)
                    v_arr, q_arr, qn_arr, r_arr = V_env, Qs, qs, rs
                else:
                    V_env = np.minimum.accumulate(Vs)
                    v_arr, q_arr, qn_arr, r_arr = V_env[::-1], Qs[::-1], qs[::-1], rs[::-1]
                # Deduplicate identical V_env knots to keep interpolation well-conditioned
                uniq_v, uniq_idx = np.unique(v_arr, return_index=True)
                if len(uniq_v) >= 4 and (uniq_v[-1] - uniq_v[0]) > 0.02:
                    qv_segs.append((uniq_v, q_arr[uniq_idx], qn_arr[uniq_idx], r_arr[uniq_idx]))
            if qv_segs:
                qv_reliable = True

    return {
        "n_branches": len(q_segs),
        "has_reset": has_reset,
        "q_segs": q_segs,       # list of (Q_loc, q_norm, V, r) in increasing Q order
        "q_lo": float(q_segs[0][1][0]),
        "q_hi": float(q_segs[-1][1][-1]),
        "qv_reliable": qv_reliable,
        "qv_segs": qv_segs,     # list of (V_asc, Q_loc, q_norm, r) in ascending V order
        "v_lo": float(min(s[0][0] for s in qv_segs)) if qv_reliable else np.nan,
        "v_hi": float(max(s[0][-1] for s in qv_segs)) if qv_reliable else np.nan,
    }


def _eval_q_segs_on_grid(segs: Sequence[Tuple[np.ndarray, ...]], grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate (V, r) on q_norm grid strictly inside valid contiguous segments."""
    v_out = np.full_like(grid, np.nan, dtype=np.float64)
    r_out = np.full_like(grid, np.nan, dtype=np.float64)
    for _, qs, Vs, rs in segs:
        m = (grid >= qs[0]) & (grid <= qs[-1])
        if m.any():
            v_out[m] = np.interp(grid[m], qs, Vs)
            r_out[m] = np.interp(grid[m], qs, rs)
    return v_out, r_out


def _eval_qv_segs_on_grid(qv_segs: Sequence[Tuple[np.ndarray, ...]], grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate (Q_loc, q_norm, r) on V grid strictly inside valid contiguous segments."""
    Q_out = np.full_like(grid, np.nan, dtype=np.float64)
    q_out = np.full_like(grid, np.nan, dtype=np.float64)
    r_out = np.full_like(grid, np.nan, dtype=np.float64)
    for Vs, Qs, qs, rs in qv_segs:
        m = (grid >= Vs[0]) & (grid <= Vs[-1])
        if m.any():
            Q_out[m] = np.interp(grid[m], Vs, Qs)
            q_out[m] = np.interp(grid[m], Vs, qs)
            r_out[m] = np.interp(grid[m], Vs, rs)
    return Q_out, q_out, r_out


def _compute_diff_stats(
    d_vals: Optional[np.ndarray],   # [N_GRID] with NaNs where invalid
    u_coord: np.ndarray,            # [N_GRID] in [0, 1]
    common_win_ratio: float,
    match_valid: bool,
    eps: float,
) -> Dict[str, float]:
    """Extract all fixed-dim distribution, sign, local, and quality statistics (Table Sec 4.5)."""
    stat_keys = [
        "mean", "median", "var", "logvar", "std", "mad",
        "min", "max", "p10", "p25", "p75", "p90", "iqr", "p90_p10", "iqr_rate_08",
        "skew", "kurt", "pos_ratio", "neg_ratio", "ols_slope",
        "max_abs", "mean_abs", "rms",
        "abs_mean", "abs_median", "abs_std", "abs_var", "abs_logvar", "abs_p90", "abs_max",
        "low_mean", "low_abs_mean", "low_cov",
        "mid_mean", "mid_abs_mean", "mid_cov",
        "high_mean", "high_abs_mean", "high_cov",
        "local_slope_change", "int_low", "int_mid", "int_high",
        "peak_abs", "peak_u",
        "valid_pt_ratio", "common_win_ratio", "match_valid",
    ]
    out = {k: np.nan for k in stat_keys}
    out["match_valid"] = 1.0 if match_valid else 0.0
    out["common_win_ratio"] = float(common_win_ratio) if np.isfinite(common_win_ratio) else 0.0
    out["valid_pt_ratio"] = 0.0

    if d_vals is None or not match_valid:
        return out

    m = np.isfinite(d_vals)
    cnt = int(m.sum())
    out["valid_pt_ratio"] = float(cnt / N_GRID)
    if cnt < MIN_MATCH_PTS:
        out["match_valid"] = 0.0
        return out

    y = d_vals[m]
    u = u_coord[m]
    abs_y = np.abs(y)

    med = float(np.median(y))
    var = float(np.var(y, ddof=0))
    std = float(np.sqrt(var))
    p10, p25, p75, p90 = [float(np.percentile(y, q)) for q in (10, 25, 75, 90)]

    out["mean"] = float(np.mean(y))
    out["median"] = med
    out["var"] = var
    out["logvar"] = float(math.log(max(var, eps)))
    out["std"] = std
    out["mad"] = float(np.median(np.abs(y - med)))
    out["min"] = float(np.min(y))
    out["max"] = float(np.max(y))
    out["p10"] = p10
    out["p25"] = p25
    out["p75"] = p75
    out["p90"] = p90
    out["iqr"] = p75 - p25
    out["p90_p10"] = p90 - p10
    out["iqr_rate_08"] = (p90 - p10) / 0.8
    out["skew"] = float(stats.skew(y, bias=True)) if std > 1e-12 else 0.0
    out["kurt"] = float(stats.kurtosis(y, bias=True)) if std > 1e-12 else 0.0
    out["pos_ratio"] = float(np.mean(y > 0.0))
    out["neg_ratio"] = float(np.mean(y < 0.0))

    uc = u - np.mean(u)
    den = float(np.sum(uc * uc))
    out["ols_slope"] = float(np.sum(uc * (y - out["mean"])) / den) if den > 1e-12 else 0.0

    # Magnitude / abs-only block
    abs_med = float(np.median(abs_y))
    abs_var = float(np.var(abs_y, ddof=0))
    out["max_abs"] = float(np.max(abs_y))
    out["mean_abs"] = float(np.mean(abs_y))
    out["rms"] = float(np.sqrt(np.mean(y * y)))
    out["abs_mean"] = out["mean_abs"]
    out["abs_median"] = abs_med
    out["abs_std"] = float(np.sqrt(abs_var))
    out["abs_var"] = abs_var
    out["abs_logvar"] = float(math.log(max(abs_var, eps)))
    out["abs_p90"] = float(np.percentile(abs_y, 90))
    out["abs_max"] = out["max_abs"]

    # Local relative bands [0, 1/3), [1/3, 2/3), [2/3, 1]
    bands = [
        ("low", (u_coord >= 0.0) & (u_coord < 1.0 / 3.0)),
        ("mid", (u_coord >= 1.0 / 3.0) & (u_coord < 2.0 / 3.0)),
        ("high", (u_coord >= 2.0 / 3.0) & (u_coord <= 1.0 + 1e-9)),
    ]
    for bname, bmask in bands:
        bm = bmask & m
        n_band_grid = max(int(bmask.sum()), 1)
        out[f"{bname}_cov"] = float(int(bm.sum()) / n_band_grid)
        if int(bm.sum()) >= 2:
            vb = d_vals[bm]
            out[f"{bname}_mean"] = float(np.mean(vb))
            out[f"{bname}_abs_mean"] = float(np.mean(np.abs(vb)))
            out[f"int_{bname}"] = float(np.mean(vb) / 3.0)
        else:
            out[f"{bname}_mean"] = np.nan
            out[f"{bname}_abs_mean"] = np.nan
            out[f"int_{bname}"] = np.nan

    # Half-window local slope change
    m_lo = m & (u_coord < 0.5)
    m_hi = m & (u_coord >= 0.5)
    if int(m_lo.sum()) >= 3 and int(m_hi.sum()) >= 3:
        ul, yl = u_coord[m_lo], d_vals[m_lo]
        uh, yh = u_coord[m_hi], d_vals[m_hi]
        dl = float(np.sum((ul - ul.mean()) ** 2))
        dh = float(np.sum((uh - uh.mean()) ** 2))
        if dl > 1e-12 and dh > 1e-12:
            sl = float(np.sum((ul - ul.mean()) * (yl - yl.mean())) / dl)
            sh = float(np.sum((uh - uh.mean()) * (yh - yh.mean())) / dh)
            out["local_slope_change"] = sh - sl

    pk_ix = int(np.argmax(abs_y))
    out["peak_abs"] = float(abs_y[pk_ix])
    out["peak_u"] = float(u[pk_ix])
    return out


def _compare_curve_pair(
    early_segs_list: List[Optional[Dict[str, Any]]],
    late_segs_list: List[Optional[Dict[str, Any]]],
    tol_r: float,
) -> Dict[str, Dict[str, float]]:
    """Compare single-record pair [seg_e] vs [seg_l] OR window lists of segments."""
    e_valid = [s for s in early_segs_list if s is not None]
    l_valid = [s for s in late_segs_list if s is not None]
    u_grid = np.linspace(0.0, 1.0, N_GRID, dtype=np.float64)

    results: Dict[str, Dict[str, float]] = {}

    # 1) DeltaV(q) in q_norm space
    if len(e_valid) == 0 or len(l_valid) == 0:
        for match_tag in ("unmatched", "matched"):
            results[f"dVq__{match_tag}"] = _compute_diff_stats(None, u_grid, 0.0, False, EPS_V)
    else:
        q_lo_e = float(np.median([s["q_lo"] for s in e_valid]))
        q_hi_e = float(np.median([s["q_hi"] for s in e_valid]))
        q_lo_l = float(np.median([s["q_lo"] for s in l_valid]))
        q_hi_l = float(np.median([s["q_hi"] for s in l_valid]))
        q_low = max(q_lo_e, q_lo_l)
        q_high = min(q_hi_e, q_hi_l)
        min_span = min(q_hi_e - q_lo_e, q_hi_l - q_lo_l)
        ov_len = max(0.0, q_high - q_low)
        ov_ratio = float(ov_len / min_span) if min_span > 1e-9 else 0.0

        if ov_len > 1e-6 and ov_ratio >= MIN_OVERLAP_FRAC:
            grid_q = np.linspace(q_low, q_high, N_GRID, dtype=np.float64)
            ve_mat = np.full((len(e_valid), N_GRID), np.nan)
            re_mat = np.full((len(e_valid), N_GRID), np.nan)
            for idx, s in enumerate(e_valid):
                ve_mat[idx], re_mat[idx] = _eval_q_segs_on_grid(s["q_segs"], grid_q)
            vl_mat = np.full((len(l_valid), N_GRID), np.nan)
            rl_mat = np.full((len(l_valid), N_GRID), np.nan)
            for idx, s in enumerate(l_valid):
                vl_mat[idx], rl_mat[idx] = _eval_q_segs_on_grid(s["q_segs"], grid_q)

            min_cnt = 1 if (len(early_segs_list) == 1) else max(1, min(3, len(e_valid)))
            e_ok = np.isfinite(ve_mat).sum(0) >= min_cnt
            l_ok = np.isfinite(vl_mat).sum(0) >= (1 if len(late_segs_list) == 1 else max(1, min(3, len(l_valid))))
            both_ok = e_ok & l_ok
            dv = np.full(N_GRID, np.nan)
            if both_ok.any():
                ve_med = np.nanmedian(ve_mat[:, both_ok], axis=0)
                vl_med = np.nanmedian(vl_mat[:, both_ok], axis=0)
                re_med = np.nanmedian(re_mat[:, both_ok], axis=0)
                rl_med = np.nanmedian(rl_mat[:, both_ok], axis=0)
                dv[both_ok] = vl_med - ve_med
                results["dVq__unmatched"] = _compute_diff_stats(
                    dv, u_grid, ov_ratio, int(both_ok.sum()) >= MIN_MATCH_PTS, EPS_V
                )
                r_match = np.abs(rl_med - re_med) <= tol_r
                dv_m = np.full(N_GRID, np.nan)
                dv_m_ok = np.flatnonzero(both_ok)[r_match]
                dv_m[dv_m_ok] = dv[dv_m_ok]
                results["dVq__matched"] = _compute_diff_stats(
                    dv_m, u_grid, ov_ratio, len(dv_m_ok) >= MIN_MATCH_PTS, EPS_V
                )
            else:
                for match_tag in ("unmatched", "matched"):
                    results[f"dVq__{match_tag}"] = _compute_diff_stats(None, u_grid, ov_ratio, False, EPS_V)
        else:
            for match_tag in ("unmatched", "matched"):
                results[f"dVq__{match_tag}"] = _compute_diff_stats(None, u_grid, ov_ratio, False, EPS_V)

    # 2) DeltaQ(V) [Ah] and Deltaq(V) [dimless]
    eqv = [s for s in e_valid if s["qv_reliable"]]
    lqv = [s for s in l_valid if s["qv_reliable"]]
    if len(eqv) == 0 or len(lqv) == 0:
        for diff_tag in ("dQV", "dqV"):
            for match_tag in ("unmatched", "matched"):
                results[f"{diff_tag}__{match_tag}"] = _compute_diff_stats(None, u_grid, 0.0, False, EPS_Q)
    else:
        v_lo_e = float(np.median([s["v_lo"] for s in eqv]))
        v_hi_e = float(np.median([s["v_hi"] for s in eqv]))
        v_lo_l = float(np.median([s["v_lo"] for s in lqv]))
        v_hi_l = float(np.median([s["v_hi"] for s in lqv]))
        v_low = max(v_lo_e, v_lo_l)
        v_high = min(v_hi_e, v_hi_l)
        min_vspan = min(v_hi_e - v_lo_e, v_hi_l - v_lo_l)
        vov = max(0.0, v_high - v_low)
        vov_ratio = float(vov / min_vspan) if min_vspan > 1e-9 else 0.0

        if vov > 0.05 and vov_ratio >= MIN_OVERLAP_FRAC:
            grid_v = np.linspace(v_low, v_high, N_GRID, dtype=np.float64)
            Qe_m = np.full((len(eqv), N_GRID), np.nan)
            qe_m = np.full((len(eqv), N_GRID), np.nan)
            re_m = np.full((len(eqv), N_GRID), np.nan)
            for idx, s in enumerate(eqv):
                Qe_m[idx], qe_m[idx], re_m[idx] = _eval_qv_segs_on_grid(s["qv_segs"], grid_v)
            Ql_m = np.full((len(lqv), N_GRID), np.nan)
            ql_m = np.full((len(lqv), N_GRID), np.nan)
            rl_m = np.full((len(lqv), N_GRID), np.nan)
            for idx, s in enumerate(lqv):
                Ql_m[idx], ql_m[idx], rl_m[idx] = _eval_qv_segs_on_grid(s["qv_segs"], grid_v)

            min_c_e = 1 if len(early_segs_list) == 1 else max(1, min(3, len(eqv)))
            min_c_l = 1 if len(late_segs_list) == 1 else max(1, min(3, len(lqv)))
            both_ok = (np.isfinite(Qe_m).sum(0) >= min_c_e) & (np.isfinite(Ql_m).sum(0) >= min_c_l)
            if both_ok.any():
                dQ = np.full(N_GRID, np.nan)
                dq_n = np.full(N_GRID, np.nan)
                dQ[both_ok] = np.nanmedian(Ql_m[:, both_ok], axis=0) - np.nanmedian(Qe_m[:, both_ok], axis=0)
                dq_n[both_ok] = np.nanmedian(ql_m[:, both_ok], axis=0) - np.nanmedian(qe_m[:, both_ok], axis=0)
                re_med = np.nanmedian(re_m[:, both_ok], axis=0)
                rl_med = np.nanmedian(rl_m[:, both_ok], axis=0)
                r_match = np.abs(rl_med - re_med) <= tol_r
                idx_m = np.flatnonzero(both_ok)[r_match]

                for diff_tag, arr in (("dQV", dQ), ("dqV", dq_n)):
                    results[f"{diff_tag}__unmatched"] = _compute_diff_stats(
                        arr, u_grid, vov_ratio, int(both_ok.sum()) >= MIN_MATCH_PTS, EPS_Q
                    )
                    arr_m = np.full(N_GRID, np.nan)
                    arr_m[idx_m] = arr[idx_m]
                    results[f"{diff_tag}__matched"] = _compute_diff_stats(
                        arr_m, u_grid, vov_ratio, len(idx_m) >= MIN_MATCH_PTS, EPS_Q
                    )
            else:
                for diff_tag in ("dQV", "dqV"):
                    for match_tag in ("unmatched", "matched"):
                        results[f"{diff_tag}__{match_tag}"] = _compute_diff_stats(None, u_grid, vov_ratio, False, EPS_Q)
        else:
            for diff_tag in ("dQV", "dqV"):
                for match_tag in ("unmatched", "matched"):
                    results[f"{diff_tag}__{match_tag}"] = _compute_diff_stats(None, u_grid, vov_ratio, False, EPS_Q)

    return results


def _count_cc_plateaus(i_vec: np.ndarray, q_vec: np.ndarray, q_ref: float) -> Tuple[float, int, float, float, float]:
    """Identify stable-current plateaus within one valid directional record."""
    if len(i_vec) < 6 or not (np.isfinite(q_ref) and q_ref > 0.0):
        return 0.0, 0, 0.0, 0.0, 0.0
    ai = np.abs(i_vec)
    med_i = max(float(np.median(ai)), 1e-6)
    tol = max(0.05 * med_i, 0.02)
    di = np.abs(np.diff(ai))
    stable = di <= tol
    stab_frac = float(np.mean(stable))

    padded = np.concatenate(([False], stable, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    spans = []
    for a, e in zip(starts, ends):
        if (e - a) >= 3:
            sp = max(0.0, float(q_vec[e] - q_vec[a]) / q_ref)
            if sp > 0.01:
                spans.append(sp)
    spans.sort(reverse=True)
    n_plat = len(spans)
    top3 = (spans + [0.0, 0.0, 0.0])[:3]
    return stab_frac, n_plat, top3[0], top3[1], top3[2]


def extract_e2_features(
    physical: np.ndarray,
    point_mask: np.ndarray,
    s_r: float,
) -> Tuple[pd.DataFrame, List[FeatureMeta]]:
    """Extract full F0 + F1-F6 feature matrix for all cells in `physical` [N, 100, 2, 150, 3]."""
    phys = np.asarray(physical, dtype=np.float64)
    pm = np.asarray(point_mask, dtype=bool)
    n = phys.shape[0]
    s1 = extract_stage1_directional(phys, pm, cutoff=100)
    tol_r = MATCH_SR_MULT * float(s_r)

    q_ref = np.where(s1["qref_valid"], s1["Q_ref"], np.nan)
    iq_v = s1["iq_valid"]
    ell_abs = np.where(s1["vp"], np.abs(np.where(iq_v[..., 1:], phys[..., 1:, 2], 0.0) - np.where(iq_v[..., :-1], phys[..., :-1, 2], 0.0)), 0.0).sum(-1)
    q_rel_rec = np.where(s1["m_dir"] & np.isfinite(q_ref)[:, None, None], ell_abs / np.where(np.isfinite(q_ref)[:, None, None], q_ref[:, None, None], 1.0), np.nan)

    rows: List[Dict[str, float]] = []
    registry: Dict[str, FeatureMeta] = {}

    def _reg(name: str, family: str, direction: str, pair: str, matching: str, stat_kind: str, unit_kind: str, desc: str) -> None:
        if name not in registry:
            registry[name] = FeatureMeta(name, family, direction, pair, matching, stat_kind, unit_kind, desc)

    # Pre-register curve-diff stat schema roles
    signed_stats = {"mean", "median", "var", "logvar", "std", "mad", "min", "max", "p10", "p25", "p75", "p90", "iqr", "p90_p10", "iqr_rate_08", "skew", "kurt", "pos_ratio", "neg_ratio", "ols_slope"}
    abs_only_stats = {"max_abs", "mean_abs", "rms", "abs_mean", "abs_median", "abs_std", "abs_var", "abs_logvar", "abs_p90", "abs_max"}
    local_stats = {"low_mean", "low_abs_mean", "low_cov", "mid_mean", "mid_abs_mean", "mid_cov", "high_mean", "high_abs_mean", "high_cov", "local_slope_change", "int_low", "int_mid", "int_high", "peak_abs", "peak_u"}
    qual_stats = {"valid_pt_ratio", "common_win_ratio", "match_valid"}

    for i in range(n):
        row: Dict[str, float] = {}
        qr_i = float(q_ref[i])
        pm_i = pm[i]
        ph_i = phys[i]

        # Build segments at rec 10 (9), rec 50 (49), rec 100 (99), early win 6..15 (5..14), late win 91..100 (90..99)
        segs_by_phase: Dict[int, Dict[int, Optional[Dict[str, Any]]]] = {0: {}, 1: {}}
        key_recs = sorted(set(list(range(5, 15)) + [9, 49] + list(range(90, 100)) + [99]))
        for b in (0, 1):
            for k in key_recs:
                segs_by_phase[b][k] = _extract_reliable_segments(ph_i[k, b], pm_i[k, b], b, qr_i)

        # ---- F0: Quality & format controls ----
        chg_rec_cov = float(pm_i[:, 0, :].any(-1).mean())
        dis_rec_cov = float(pm_i[:, 1, :].any(-1).mean())
        dual_rec_cov = float((pm_i[:, 0, :].any(-1) & pm_i[:, 1, :].any(-1)).mean())
        f0_vals = {
            "f0_chg_rec_cov": chg_rec_cov,
            "f0_dis_rec_cov": dis_rec_cov,
            "f0_dual_rec_cov": dual_rec_cov,
            "f0_chg_point_cov": float(pm_i[:, 0, :].mean()),
            "f0_dis_point_cov": float(pm_i[:, 1, :].mean()),
            "f0_missing_rec_cov": float((~(pm_i[:, 0, :].any(-1) | pm_i[:, 1, :].any(-1))).mean()),
            "f0_qref_valid": 1.0 if np.isfinite(qr_i) else 0.0,
            "f0_qref_early_cnt": float(s1["qref_early_count"][i]),
            "f0_chg_has_reset_frac": float(s1["has_reset"][i, :, 0].mean()),
            "f0_dis_has_reset_frac": float(s1["has_reset"][i, :, 1].mean()),
        }
        for b, pn in ((0, "chg"), (1, "dis")):
            nb = [segs_by_phase[b][k]["n_branches"] for k in key_recs if segs_by_phase[b][k] is not None]
            f0_vals[f"f0_{pn}_n_branches_med"] = float(np.median(nb)) if nb else 0.0
        for nm, val in f0_vals.items():
            row[nm] = val
            _reg(nm, "F0", "both", "all", "none", "quality", "quality", f"Observation quality metric {nm}")

        # ---- F1: Absolute VIQ ----
        for b, pn in ((0, "chg"), (1, "dis")):
            m_b = pm_i[:, b, :] & np.isfinite(ph_i[:, b, :, 0]) & np.isfinite(ph_i[:, b, :, 1]) & np.isfinite(ph_i[:, b, :, 2])
            V_all = ph_i[:, b, :, 0][m_b]
            I_all = ph_i[:, b, :, 1][m_b]
            V_stats = _summary_basic(V_all)
            I_stats = _summary_basic(I_all)
            stat_names = ("mean", "std", "min", "max", "p10", "p50", "p90")
            for sn, sv, si in zip(stat_names, V_stats, I_stats):
                row[f"f1_{pn}_V_{sn}"] = sv
                _reg(f"f1_{pn}_V_{sn}", "F1", pn, "all", "none", "general", "abs_viq", f"{pn} voltage {sn}")
                row[f"f1_{pn}_I_{sn}"] = si
                _reg(f"f1_{pn}_I_{sn}", "F1", pn, "all", "none", "general", "abs_viq", f"{pn} current {sn}")

            v_rec_span = np.array([float(ph_i[k, b, m_b[k], 0].max() - ph_i[k, b, m_b[k], 0].min()) if m_b[k].any() else np.nan for k in range(100)])
            q_rec_span = np.where(s1["m_dir"][i, :, b], ell_abs[i, :, b], np.nan)
            row[f"f1_{pn}_V_span_mean"] = _safe_stat(v_rec_span, np.mean)
            row[f"f1_{pn}_Q_span_mean"] = _safe_stat(q_rec_span, np.mean)
            row[f"f1_{pn}_Q_span_std"] = _safe_stat(q_rec_span, np.std)
            row[f"f1_{pn}_Q_span_min"] = _safe_stat(q_rec_span, np.min)
            row[f"f1_{pn}_Q_span_max"] = _safe_stat(q_rec_span, np.max)
            row[f"f1_{pn}_Q_span_r10"] = float(q_rec_span[9])
            row[f"f1_{pn}_Q_span_r50"] = float(q_rec_span[49])
            row[f"f1_{pn}_Q_span_r100"] = float(q_rec_span[99])
            row[f"f1_{pn}_Q_span_early"] = _safe_stat(q_rec_span[5:15], np.mean)
            row[f"f1_{pn}_Q_span_late"] = _safe_stat(q_rec_span[90:100], np.mean)
            row[f"f1_{pn}_Q_span_diff_10_100"] = float(q_rec_span[99] - q_rec_span[9]) if (np.isfinite(q_rec_span[99]) and np.isfinite(q_rec_span[9])) else np.nan
            for nm in (f"f1_{pn}_V_span_mean", f"f1_{pn}_Q_span_mean", f"f1_{pn}_Q_span_std", f"f1_{pn}_Q_span_min", f"f1_{pn}_Q_span_max",
                       f"f1_{pn}_Q_span_r10", f"f1_{pn}_Q_span_r50", f"f1_{pn}_Q_span_r100", f"f1_{pn}_Q_span_early", f"f1_{pn}_Q_span_late", f"f1_{pn}_Q_span_diff_10_100"):
                _reg(nm, "F1", pn, "all", "none", "general", "abs_viq", nm)

            # dQ-weighted mean current (signed & abs) + path lengths
            r_iw = []
            lv, li, lq = [], [], []
            for k in range(100):
                if m_b[k].sum() >= 2:
                    ed = m_b[k, :-1] & m_b[k, 1:]
                    if ed.any():
                        vp_k = s1["vp"][i, k, b]
                        dqk = np.abs(ph_i[k, b, 1:, 2] - ph_i[k, b, :-1, 2])
                        ik = 0.5 * (ph_i[k, b, 1:, 1] + ph_i[k, b, :-1, 1])
                        denom = float(np.sum(dqk[vp_k])) if vp_k.any() else 0.0
                        if denom > 1e-6:
                            r_iw.append(float(np.sum(ik[vp_k] * dqk[vp_k]) / denom))
                        lv.append(float(np.sum(np.abs(ph_i[k, b, 1:, 0] - ph_i[k, b, :-1, 0])[ed])))
                        li.append(float(np.sum(np.abs(ph_i[k, b, 1:, 1] - ph_i[k, b, :-1, 1])[ed])))
                        lq.append(float(np.sum(dqk[ed])))
            row[f"f1_{pn}_I_dqw_mean"] = _safe_stat(np.array(r_iw), np.mean)
            row[f"f1_{pn}_I_dqw_std"] = _safe_stat(np.array(r_iw), np.std)
            row[f"f1_{pn}_path_V_mean"] = _safe_stat(np.array(lv), np.mean)
            row[f"f1_{pn}_path_I_mean"] = _safe_stat(np.array(li), np.mean)
            row[f"f1_{pn}_path_Q_mean"] = _safe_stat(np.array(lq), np.mean)
            row[f"f1_{pn}_V_r10"] = float(ph_i[9, b, m_b[9], 0].mean()) if m_b[9].any() else np.nan
            row[f"f1_{pn}_V_r50"] = float(ph_i[49, b, m_b[49], 0].mean()) if m_b[49].any() else np.nan
            row[f"f1_{pn}_V_r100"] = float(ph_i[99, b, m_b[99], 0].mean()) if m_b[99].any() else np.nan
            for nm in (f"f1_{pn}_I_dqw_mean", f"f1_{pn}_I_dqw_std", f"f1_{pn}_path_V_mean", f"f1_{pn}_path_I_mean", f"f1_{pn}_path_Q_mean",
                       f"f1_{pn}_V_r10", f"f1_{pn}_V_r50", f"f1_{pn}_V_r100"):
                _reg(nm, "F1", pn, "all", "none", "general", "abs_viq", nm)

        row["f1_log_Q_ref"] = float(math.log(max(qr_i, 1e-6))) if np.isfinite(qr_i) else np.nan
        _reg("f1_log_Q_ref", "F1", "both", "all", "none", "general", "abs_viq", "log(Q_ref / 1Ah)")

        # ---- F2: Relative capacity & macro capacity changes ----
        for b, pn in ((0, "chg"), (1, "dis")):
            qk = q_rel_rec[i, :, b]
            vm = np.isfinite(qk)
            kv = np.flatnonzero(vm).astype(np.float64) + 1.0
            qv = qk[vm]
            row[f"f2_{pn}_q_early_mean"] = _safe_stat(qk[5:15], np.mean)
            row[f"f2_{pn}_q_late_mean"] = _safe_stat(qk[90:100], np.mean)
            row[f"f2_{pn}_q_10"] = float(qk[9])
            row[f"f2_{pn}_q_50"] = float(qk[49])
            row[f"f2_{pn}_q_100"] = float(qk[99])
            row[f"f2_{pn}_dq_10_100"] = float(qk[99] - qk[9]) if (np.isfinite(qk[99]) and np.isfinite(qk[9])) else np.nan
            row[f"f2_{pn}_dq_10_50"] = float(qk[49] - qk[9]) if (np.isfinite(qk[49]) and np.isfinite(qk[9])) else np.nan
            row[f"f2_{pn}_dq_50_100"] = float(qk[99] - qk[49]) if (np.isfinite(qk[99]) and np.isfinite(qk[49])) else np.nan
            row[f"f2_{pn}_dq_win"] = float(row[f"f2_{pn}_q_late_mean"] - row[f"f2_{pn}_q_early_mean"]) if (np.isfinite(row[f"f2_{pn}_q_late_mean"]) and np.isfinite(row[f"f2_{pn}_q_early_mean"])) else np.nan
            row[f"f2_{pn}_q_slope_100"] = dc.ols_slope_per_100(kv, qv) if len(kv) >= 8 else np.nan
            if len(qv) >= 3:
                d1 = np.diff(qv)
                d2 = np.diff(d1)
                row[f"f2_{pn}_dq_step_std"] = float(np.std(d1, ddof=0))
                row[f"f2_{pn}_dq_2nd_mean"] = float(np.mean(d2))
                row[f"f2_{pn}_dq_2nd_std"] = float(np.std(d2, ddof=0))
                run_min = np.minimum.accumulate(qv)
                run_max = np.maximum.accumulate(qv)
                row[f"f2_{pn}_max_recovery"] = float(np.max(qv - run_min))
                row[f"f2_{pn}_max_drop"] = float(np.max(run_max - qv))
            else:
                for snm in ("dq_step_std", "dq_2nd_mean", "dq_2nd_std", "max_recovery", "max_drop"):
                    row[f"f2_{pn}_{snm}"] = np.nan
            row[f"f2_{pn}_rate_contrast"] = (
                float(row[f"f2_{pn}_dq_50_100"] - row[f"f2_{pn}_dq_10_50"])
                if (np.isfinite(row[f"f2_{pn}_dq_50_100"]) and np.isfinite(row[f"f2_{pn}_dq_10_50"])) else np.nan
            )
            for snm in ("q_early_mean", "q_late_mean", "q_10", "q_50", "q_100", "dq_10_100", "dq_10_50", "dq_50_100",
                        "dq_win", "q_slope_100", "dq_step_std", "dq_2nd_mean", "dq_2nd_std", "max_recovery", "max_drop"):
                _reg(f"f2_{pn}_{snm}", "F2", pn, "all", "none", "general", "rel_cap", snm)
            _reg(f"f2_{pn}_rate_contrast", "F5", pn, "10_50_100", "none", "local", "rel_cap", "mid-to-late vs early-to-mid q change contrast")

        # ---- F3, F4, F5: Signed curve differencing ----
        for b, pn in ((0, "chg"), (1, "dis")):
            pairs = [
                ("10v100", [segs_by_phase[b][9]], [segs_by_phase[b][99]]),
                ("win", [segs_by_phase[b][k] for k in range(5, 15)], [segs_by_phase[b][k] for k in range(90, 100)]),
            ]
            for pair_tag, e_list, l_list in pairs:
                cmp_res = _compare_curve_pair(e_list, l_list, tol_r)
                for key, stats_dict in cmp_res.items():
                    diff_tag, match_tag = key.split("__")
                    # unit_kind: dQV -> abs_qdiff (F3), dqV -> rel_qdiff (F3), dVq -> vdiff (F4)
                    uk = {"dQV": "abs_qdiff", "dqV": "rel_qdiff", "dVq": "vdiff"}[diff_tag]
                    base_fam = "F4" if diff_tag == "dVq" else "F3"
                    for sk, val in stats_dict.items():
                        if sk in local_stats:
                            fam = "F5"
                            skind = "local"
                        elif sk in qual_stats:
                            fam = "F0"
                            skind = "quality"
                        elif sk in abs_only_stats:
                            fam = base_fam
                            skind = "abs_only"
                        elif sk in signed_stats:
                            fam = base_fam
                            skind = "signed"
                        else:
                            fam = base_fam
                            skind = "general"
                        col = f"{fam.lower()}_{pn}_{pair_tag}_{diff_tag}_{match_tag}_{sk}"
                        row[col] = val
                        _reg(col, fam, pn, pair_tag, match_tag, skind, uk, f"{diff_tag} {pn} {pair_tag} {match_tag} {sk}")

        # ---- F6: Operating protocol ----
        for b, pn in ((0, "chg"), (1, "dis")):
            mI = s1["m_I"][i, :, b]
            rk = np.where(mI, s1["r"][i, :, b], np.nan)
            r_valid = rk[np.isfinite(rk)]
            r_mean, r_std, r_min, r_max, r_p10, r_p50, r_p90 = _summary_basic(r_valid)
            row[f"f6_{pn}_r_mean"] = r_mean
            row[f"f6_{pn}_r_std"] = r_std
            row[f"f6_{pn}_r_p10"] = r_p10
            row[f"f6_{pn}_r_p50"] = r_p50
            row[f"f6_{pn}_r_p90"] = r_p90
            row[f"f6_{pn}_r_iqr"] = float(np.percentile(r_valid, 75) - np.percentile(r_valid, 25)) if len(r_valid) else np.nan
            row[f"f6_{pn}_r_diff_10_100"] = float(abs(rk[99] - rk[9])) if (np.isfinite(rk[99]) and np.isfinite(rk[9])) else np.nan

            cvs, stabs, nps, p1s, p2s, p3s = [], [], [], [], [], []
            for k in range(100):
                if s1["m_dir"][i, k, b]:
                    pts = pm_i[k, b] & np.isfinite(ph_i[k, b, :, 1]) & np.isfinite(ph_i[k, b, :, 2])
                    if int(pts.sum()) >= 6:
                        iv = ph_i[k, b, pts, 1]
                        qv_k = ph_i[k, b, pts, 2]
                        ai = np.abs(iv)
                        cvs.append(float(np.std(ai) / max(float(np.mean(ai)), 1e-6)))
                        sf, np_k, sp1, sp2, sp3 = _count_cc_plateaus(iv, qv_k, qr_i)
                        stabs.append(sf); nps.append(np_k); p1s.append(sp1); p2s.append(sp2); p3s.append(sp3)
            row[f"f6_{pn}_within_I_cv_med"] = _safe_stat(np.array(cvs), np.median)
            row[f"f6_{pn}_within_I_cv_std"] = _safe_stat(np.array(cvs), np.std)
            row[f"f6_{pn}_stable_I_frac"] = _safe_stat(np.array(stabs), np.median)
            row[f"f6_{pn}_n_plateaus_med"] = _safe_stat(np.array(nps), np.median)
            row[f"f6_{pn}_plat1_qspan"] = _safe_stat(np.array(p1s), np.median)
            row[f"f6_{pn}_plat2_qspan"] = _safe_stat(np.array(p2s), np.median)
            row[f"f6_{pn}_plat3_qspan"] = _safe_stat(np.array(p3s), np.median)
            for snm in ("r_mean", "r_std", "r_p10", "r_p50", "r_p90", "r_iqr", "r_diff_10_100",
                        "within_I_cv_med", "within_I_cv_std", "stable_I_frac", "n_plateaus_med",
                        "plat1_qspan", "plat2_qspan", "plat3_qspan"):
                _reg(f"f6_{pn}_{snm}", "F6", pn, "all", "none", "general", "protocol", f"{pn} protocol {snm}")

        row["f6_both_r_chg_minus_dis"] = (
            float(row["f6_chg_r_mean"] - row["f6_dis_r_mean"])
            if (np.isfinite(row["f6_chg_r_mean"]) and np.isfinite(row["f6_dis_r_mean"])) else np.nan
        )
        _reg("f6_both_r_chg_minus_dis", "F6", "both", "all", "none", "general", "protocol", "Charge vs discharge relative current difference")
        rows.append(row)

    df = pd.DataFrame(rows)
    metas = [registry[c] for c in df.columns]
    return df, metas

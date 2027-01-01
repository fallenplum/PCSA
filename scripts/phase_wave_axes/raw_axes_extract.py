"""Blind, strictly causal FP64 extractor for W7 (C39_clean, C54) and W8 (VZ/QV/U/E/M & B).

Zero access to future SOH labels, EOL, VAL_183, or Test_171.
For every prefix S in (10, 25, 50, 100), only cycle_number <= S is passed into the extractor.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import math
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts.phase_response_audit.raw_cache import load_cell_cycles
from scripts.phase_wave_axes.io_guard import (
    assert_train578_path_allowed,
    atomic_write_npz,
    load_assignment_verified,
    sha256_file,
    write_csv_lf,
    write_json_lf,
)
from scripts.phase_wave_increment.local_raw_features import (
    _causal_spike_hold,
    extract_early_soh_and_c,
    map_chemistry_family,
)


def _safe_lin_slope_r2_rms(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    """Pure-NumPy linear slope/R2/RMS helper (inlined to avoid transitive model imports)."""
    if len(x) < 3 or float(np.std(x)) < 1e-12:
        return float("nan"), float("nan"), float("nan")
    xm = x - np.mean(x)
    ym = y - np.mean(y)
    denom = float(np.dot(xm, xm))
    if denom <= 1e-12:
        return float("nan"), float("nan"), float("nan")
    slope = float(np.dot(xm, ym) / denom)
    intercept = float(np.mean(y) - slope * np.mean(x))
    res = y - (slope * x + intercept)
    ss_res = float(np.dot(res, res))
    ss_tot = float(np.dot(ym, ym))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    rms = float(math.sqrt(ss_res / len(y)))
    return slope, r2, rms


def _safe_quad_terms_fullrank(c_sub: np.ndarray, y_sub: np.ndarray, S: int) -> Tuple[float, float]:
    """Pure-NumPy full-rank quadratic terms scaled per 100 cycles (inlined from phase4_0)."""
    if len(c_sub) < 5 or float(np.std(c_sub)) < 1e-12:
        return float("nan"), float("nan")
    z = (c_sub - float(S)) / float(S)
    X_z = np.stack([np.ones_like(z), z, z * z], axis=1)
    if np.linalg.matrix_rank(X_z) < 3 or float(np.linalg.cond(X_z)) >= 1e6:
        return float("nan"), float("nan")
    beta, _, _, _ = np.linalg.lstsq(X_z, y_sub, rcond=None)
    scale_100 = 100.0 / float(S)
    return float(beta[1] * scale_100), float(beta[2] * (scale_100 * scale_100))

PREFIXES: Tuple[int, ...] = (10, 25, 50, 100)
N_GRID = 16
MIN_V_SPAN = 0.20
MIN_SPAN_FRAC = 0.60
MIN_DIS_PTS = 20
MIN_DIS_DUR_S = 60.0
MIN_DIS_VDROP_V = 0.20
NEAR_CC_MIN_FRAC = 0.95
MAX_REBOUND_V = 0.030
MAX_PAVA_RMS_V = 0.010
MIN_DISTINCT_V = 16
MAX_PLATEAU_REL = 0.10
MAX_INV_DV_V = 0.10
V_MATCH_TOL = 0.050
TEMP_MATCH_TOL = 3.0
MISSING_TEMP_COST = 1.0
MIN_MATCH_PAIRS = 2
MAX_PAIRS_STORED = 10

C39_BINARY_COLS: Tuple[int, ...] = (0, 1, 2, 3, 4, 12, 16)
BD_DIM = 7
# Per window (early, late): 8 metrics x (median, missing_flag) = 16 -> 32 + 5 matching scalars = 37
BQUAL_METRICS: Tuple[str, ...] = (
    "dur", "med_crate", "med_temp", "n_pts", "v_start", "v_end", "pava_rms", "max_plat_rel",
)
BQUAL_DIM = 2 * len(BQUAL_METRICS) * 2 + 5  # 37
# Binary cols inside B_qual: missing flags (8*2=16) + passed_matching (last col 36)
BQUAL_BINARY_COLS: Tuple[int, ...] = tuple(
    [1 + 2 * j for j in range(len(BQUAL_METRICS))]
    + [2 * len(BQUAL_METRICS) + 1 + 2 * j for j in range(len(BQUAL_METRICS))]
    + [BQUAL_DIM - 1]
)


def _vec_f64(a: Any) -> np.ndarray:
    arr = np.asarray(a, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2 or not np.isfinite(arr).all():
        raise ValueError("expected finite 1D vector of length >= 2")
    return arr


@dataclass(frozen=True)
class DischargeSeg:
    q: np.ndarray  # Ah relative to certified discharge start, strictly increasing from 0
    v: np.ndarray  # V, non-increasing PAVA projection, positive span

    @property
    def D(self) -> float:
        return float(self.q[-1])


def make_segment(q: np.ndarray, v: np.ndarray) -> DischargeSeg:
    q_a, v_a = _vec_f64(q).copy(), _vec_f64(v).copy()
    if q_a.size != v_a.size or q_a[0] != 0.0 or np.any(np.diff(q_a) <= 0.0):
        raise ValueError("q must strictly increase from zero")
    if np.any(np.diff(v_a) > 0.0) or v_a[0] <= v_a[-1]:
        raise ValueError("v must be non-increasing with positive span")
    return DischargeSeg(q=q_a, v=v_a)


def pava_nonincreasing(v: np.ndarray) -> np.ndarray:
    """Exact O(N) unweighted Pool Adjacent Violators Algorithm for non-increasing fit in FP64."""
    y = np.asarray(v, dtype=np.float64)
    if y.ndim != 1 or y.size == 0 or not np.isfinite(y).all():
        raise ValueError("pava expects finite 1D array")
    sums: List[float] = []
    counts: List[int] = []
    for val in y.tolist():
        sums.append(val)
        counts.append(1)
        while len(sums) >= 2:
            if (sums[-2] / counts[-2]) < (sums[-1] / counts[-1]):
                sums[-2] += sums[-1]
                counts[-2] += counts[-1]
                sums.pop()
                counts.pop()
            else:
                break
    out = np.empty_like(y)
    pos = 0
    for s, cnt in zip(sums, counts):
        out[pos : pos + cnt] = s / float(cnt)
        pos += cnt
    return out


def inverse_support(seg: DischargeSeg) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Invert monotone non-increasing V(Q) using Q plateau midpoint and expose plateau widths."""
    v, i, n = np.unique(seg.v[::-1], return_index=True, return_counts=True)
    q_rev = seg.q[::-1]
    q_mid = (q_rev[i] + q_rev[i + n - 1]) * 0.5
    widths = q_rev[i] - q_rev[i + n - 1]
    return v, q_mid, widths


def interp_strict(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    x_a, xp_a, fp_a = _vec_f64(x), _vec_f64(xp), _vec_f64(fp)
    if xp_a.size != fp_a.size or np.any(np.diff(xp_a) <= 0.0):
        raise ValueError("xp must strictly increase")
    if float(x_a.min()) < float(xp_a[0]) or float(x_a.max()) > float(xp_a[-1]):
        raise ValueError("extrapolation forbidden")
    return np.interp(x_a, xp_a, fp_a)


def common_grid(
    segments: Sequence[DischargeSeg],
    n: int = N_GRID,
    min_v: float = MIN_V_SPAN,
    min_fraction: float = MIN_SPAN_FRAC,
) -> np.ndarray:
    if len(segments) < 2 or n < 2:
        raise ValueError("too few segments or grid points")
    lo = max(float(s.v[-1]) for s in segments)
    hi = min(float(s.v[0]) for s in segments)
    max_span = max(float(s.v[0] - s.v[-1]) for s in segments)
    if hi - lo + 1e-12 < max(min_v, min_fraction * max_span):
        raise ValueError("insufficient common support")
    return np.linspace(hi, lo, n)


def pair_features(early: DischargeSeg, late: DischargeSeg, grid: np.ndarray, nominal: float) -> Dict[str, Any]:
    """Signed (late - early) features on identical prequalified segments and common V grid."""
    v = _vec_f64(grid)
    if np.any(np.diff(v) >= 0.0) or not (math.isfinite(nominal) and nominal > 0.0):
        raise ValueError("bad V grid or nominal capacity")
    z = np.linspace(0.0, 1.0, v.size)

    def _read(seg: DischargeSeg) -> Tuple[np.ndarray, np.ndarray]:
        xp, fp, _ = inverse_support(seg)
        return interp_strict(v, xp, fp), interp_strict(z, seg.q / seg.D, seg.v)

    qe, ve = _read(early)
    ql, vl = _read(late)
    ue, ul = qe / early.D, ql / late.D
    dq = ql - qe
    du = ul - ue
    size_ah = 0.5 * (ue + ul) * (late.D - early.D)
    shape_ah = 0.5 * (late.D + early.D) * du
    id_err = float(np.max(np.abs((size_ah + shape_ah) - dq)))
    if id_err > 1e-12 * max(1.0, nominal) + 1e-11 * float(np.max(np.abs(dq)) if dq.size else 0.0):
        raise AssertionError(f"Decomposition identity error too large: {id_err}")
    return {
        "dv": vl - ve,
        "dq_norm": dq / nominal,
        "du": du,
        "u_early": ue,
        "u_late": ul,
        "u_pool": 0.5 * (ue + ul),
        "size_ah": size_ah,
        "shape_ah": shape_ah,
        "dq_ah": dq,
        "identity_max_abs_err_ah": id_err,
    }


def sign_swap_mean(
    diffs: np.ndarray,
    seed: int,
    cell_index: int,
    pairs: Sequence[Tuple[int, int]] | np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Independent +-1 sign flip per matched disjoint ordered cycle pair."""
    x = np.asarray(diffs, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or not np.isfinite(x).all():
        raise ValueError("need at least two finite pair vectors")
    p_arr = np.asarray(pairs)
    if (
        p_arr.shape != (len(x), 2)
        or p_arr.dtype.kind not in "iu"
        or len(np.unique(p_arr)) != 2 * len(x)
        or (p_arr < 1).any()
        or (p_arr[:, 0] >= p_arr[:, 1]).any()
    ):
        raise ValueError("need disjoint ordered cycle pairs")
    signs = np.empty(len(x), dtype=np.float64)
    for k, (r, c) in enumerate(p_arr.tolist()):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(cell_index), int(r), int(c)]))
        signs[k] = float(rng.choice([-1.0, 1.0]))
    return np.mean(x * signs[:, None], axis=0), signs


def _c_tol(crate: float) -> float:
    return max(0.05, 0.05 * abs(float(crate)))


def extract_qualified_discharge_segment(
    cycle_dict: Mapping[str, np.ndarray],
    q_nom_raw: float,
    q_nom_used: float,
    dod: float,
    vmin: float,
    vmax: float,
) -> Dict[str, Any]:
    """Extract and audit at most one complete near-CC discharge segment from one raw cycle."""
    t = np.asarray(cycle_dict.get("time_in_s", []), dtype=np.float64)
    I = np.asarray(cycle_dict.get("current_in_A", []), dtype=np.float64)
    V = np.asarray(cycle_dict.get("voltage_in_V", []), dtype=np.float64)
    qd = np.asarray(cycle_dict.get("discharge_capacity_in_Ah", []), dtype=np.float64)
    temp = np.asarray(cycle_dict.get("temperature_in_C", []), dtype=np.float64)
    n = int(t.size)
    has_qd = bool(qd.size == n and np.any(np.isfinite(qd)))
    has_temp = bool(temp.size == n and np.any(np.isfinite(temp)))
    if not (math.isfinite(q_nom_raw) and q_nom_raw > 0.0 and n == int(I.size) == int(V.size) and n >= 2):
        return {"primary_ok": False, "sens_ok": False, "reason": "bad_raw_shape", "n_dup_ts": 0, "max_dup_v_span": 0.0}

    i_c = I / q_nom_raw
    fin = np.isfinite(t) & np.isfinite(I) & np.isfinite(V)
    # Fixed convention: discharge is negative (-I/Q_nom >= 0.05)
    state = np.full(n, -9, dtype=np.int8)
    state[fin & (i_c >= 0.05)] = 1
    state[fin & (i_c <= -0.05)] = -1
    state[fin & (np.abs(i_c) < 0.05)] = 0

    # First pass: contiguous discharge runs splitting on non-discharge, dt < 0, or dt==0 C-rate jump
    raw_runs: List[Tuple[int, int]] = []
    cur_s: Optional[int] = None
    for k in range(n):
        if state[k] == -1:
            if cur_s is None:
                cur_s = k
            else:
                dt_k = float(t[k] - t[k - 1])
                if dt_k < 0.0:
                    raw_runs.append((cur_s, k))
                    cur_s = k
                elif dt_k == 0.0:
                    ia_p, ia_c = abs(float(i_c[k - 1])), abs(float(i_c[k]))
                    if abs(ia_c - ia_p) > _c_tol(max(ia_p, ia_c)):
                        raw_runs.append((cur_s, k))
                        cur_s = k
        else:
            if cur_s is not None:
                raw_runs.append((cur_s, k))
                cur_s = None
    if cur_s is not None:
        raw_runs.append((cur_s, n))

    if not raw_runs:
        return {"primary_ok": False, "sens_ok": False, "reason": "no_discharge", "n_dup_ts": 0, "max_dup_v_span": 0.0}

    # Estimate global positive dt cadence across cycle for boundary gap checks (filter <= 3600s)
    cyc_dt = np.diff(t)
    cyc_fin_dt = fin[1:] & fin[:-1] & (cyc_dt > 0.0) & (cyc_dt <= 3600.0)
    cyc_pos_dt = cyc_dt[cyc_fin_dt]
    cyc_med_pos_dt = float(np.median(cyc_pos_dt)) if cyc_pos_dt.size > 0 else float("nan")
    cyc_gap_thresh = max(30.0, 5.0 * cyc_med_pos_dt) if math.isfinite(cyc_med_pos_dt) else 30.0

    # Dedup consecutive dt==0 within each raw discharge run keeping LAST sample; then split on gaps & C-rate step jumps
    episodes: List[Dict[str, Any]] = []
    tot_dup_ts = 0
    max_dup_v_span = 0.0
    had_internal_split = False

    for rs, re_excl in raw_runs:
        # Dedup consecutive identical timestamps keeping LAST sample
        keep_idx: List[int] = []
        grp_vs: List[float] = []
        for k in range(rs, re_excl):
            if keep_idx and float(t[k]) == float(t[keep_idx[-1]]):
                grp_vs.append(float(V[k]))
                keep_idx[-1] = k
                tot_dup_ts += 1
            else:
                if len(grp_vs) >= 2:
                    max_dup_v_span = max(max_dup_v_span, max(grp_vs) - min(grp_vs))
                keep_idx.append(k)
                grp_vs = [float(V[k])]
        if len(grp_vs) >= 2:
            max_dup_v_span = max(max_dup_v_span, max(grp_vs) - min(grp_vs))

        idx_arr = np.asarray(keep_idx, dtype=np.int64)
        if idx_arr.size < 2:
            episodes.append({"idx": idx_arr, "raw_s": rs, "raw_e": re_excl - 1, "D": 0.0, "dur": 0.0, "gap_thresh": cyc_gap_thresh, "split_before": False, "split_after": False})
            continue
        ts = t[idx_arr]
        dts = np.diff(ts)
        pos_dts = dts[(dts > 0.0) & (dts <= 3600.0)]
        med_dt = float(np.median(pos_dts)) if pos_dts.size > 0 else cyc_med_pos_dt
        gap_thr = max(30.0, 5.0 * med_dt) if math.isfinite(med_dt) else 30.0
        gap_cuts = set((np.flatnonzero(dts > gap_thr) + 1).tolist())

        # Sustained C-rate jump detection (3 pts before and 3 pts after)
        abs_ic = np.abs(i_c[idx_arr])
        jump_cuts = set()
        if idx_arr.size >= 6:
            for b in range(3, idx_arr.size - 2):
                ib = float(np.median(abs_ic[b - 3 : b]))
                ia = float(np.median(abs_ic[b : b + 3]))
                tol_b = _c_tol(max(ib, ia))
                if abs(ia - ib) > tol_b and abs(float(abs_ic[b]) - float(abs_ic[b - 1])) > 0.5 * tol_b:
                    jump_cuts.add(b)

        cuts = sorted({0, int(idx_arr.size)} | gap_cuts | jump_cuts)
        if len(cuts) > 2:
            had_internal_split = True
        for ci_part in range(len(cuts) - 1):
            a_p, b_p = cuts[ci_part], cuts[ci_part + 1]
            sub_idx = idx_arr[a_p:b_p]
            if sub_idx.size >= 2:
                ts_p = t[sub_idx]
                dt_p = np.diff(ts_p)
                abs_I_p = np.abs(I[sub_idx])
                q_p = np.zeros(sub_idx.size, dtype=np.float64)
                q_p[1:] = np.cumsum(abs_I_p[1:] * dt_p / 3600.0)
                D_p = float(q_p[-1])
                dur_p = float(ts_p[-1] - ts_p[0])
            else:
                q_p = np.zeros(sub_idx.size, dtype=np.float64)
                D_p = 0.0
                dur_p = 0.0
            episodes.append({
                "idx": sub_idx,
                "raw_s": (rs if a_p == 0 else int(sub_idx[0])),
                "raw_e": ((re_excl - 1) if b_p == idx_arr.size else int(sub_idx[-1])),
                "D": D_p,
                "dur": dur_p,
                "gap_thresh": gap_thr,
                "split_before": (a_p > 0),
                "split_after": (b_p < idx_arr.size),
                "cut_reason_before": ("gap" if a_p in gap_cuts else ("crate_jump" if a_p in jump_cuts else "")),
                "cut_reason_after": ("gap" if b_p in gap_cuts else ("crate_jump" if b_p in jump_cuts else "")),
            })

    subst = [ep for ep in episodes if (ep["D"] >= 0.01 * q_nom_raw or ep["dur"] >= 10.0)]
    if len(subst) == 0:
        return {"primary_ok": False, "sens_ok": False, "reason": "no_substantive_discharge", "n_dup_ts": tot_dup_ts, "max_dup_v_span": max_dup_v_span}
    if len(subst) > 1:
        reasons = [ep.get("cut_reason_after") or ep.get("cut_reason_before") for ep in subst]
        if any(r == "gap" for r in reasons):
            rsn = "split_by_gap"
        elif any(r == "crate_jump" for r in reasons):
            rsn = "split_by_crate_jump"
        else:
            rsn = "multi_discharge_episode"
        return {"primary_ok": False, "sens_ok": False, "reason": rsn, "n_dup_ts": tot_dup_ts, "max_dup_v_span": max_dup_v_span}

    ep = subst[0]
    if ep["split_before"] or ep["split_after"]:
        rsn = f"fragment_{ep['cut_reason_before'] or ep['cut_reason_after']}"
        return {"primary_ok": False, "sens_ok": False, "reason": rsn, "n_dup_ts": tot_dup_ts, "max_dup_v_span": max_dup_v_span}

    sub = ep["idx"]
    if sub.size < MIN_DIS_PTS:
        return {"primary_ok": False, "sens_ok": False, "reason": "too_few_pts", "n_dup_ts": tot_dup_ts, "max_dup_v_span": max_dup_v_span}

    ts = t[sub]
    Is = I[sub]
    Vs = V[sub]
    dt_s = np.diff(ts)
    if np.any(dt_s <= 0.0):
        return {"primary_ok": False, "sens_ok": False, "reason": "nonpositive_dt_after_dedup", "n_dup_ts": tot_dup_ts, "max_dup_v_span": max_dup_v_span}

    abs_I = np.abs(Is)
    q = np.zeros(sub.size, dtype=np.float64)
    q[1:] = np.cumsum(abs_I[1:] * dt_s / 3600.0)
    D = float(q[-1])
    q_trap = float(np.sum(0.5 * (abs_I[1:] + abs_I[:-1]) * dt_s / 3600.0))
    trap_rel_diff = abs(q_trap - D) / max(D, 1e-12)
    dur = float(ts[-1] - ts[0])
    if dur < MIN_DIS_DUR_S or D <= 0.0:
        return {"primary_ok": False, "sens_ok": False, "reason": "duration_lt_60s", "n_dup_ts": tot_dup_ts, "max_dup_v_span": max_dup_v_span}

    # Start / end completeness confirmation
    raw_s, raw_e = ep["raw_s"], ep["raw_e"]
    gap_thr = ep["gap_thresh"]
    q_label = q_nom_used * dod if (math.isfinite(q_nom_used) and math.isfinite(dod) and dod > 0.0) else float("nan")
    if raw_s > 0:
        prev_st = int(state[raw_s - 1])
        dt_prev = float(t[raw_s] - t[raw_s - 1])
        start_ok = prev_st in (0, 1) and dt_prev >= 0.0 and dt_prev <= gap_thr
    else:
        qd0 = float(qd[raw_s]) if has_qd else float("nan")
        start_ok = math.isfinite(qd0) and qd0 <= max(0.03 * q_nom_used, 0.05 * D)
    if not start_ok:
        return {"primary_ok": False, "sens_ok": False, "reason": "unconfirmed_start", "n_dup_ts": tot_dup_ts, "max_dup_v_span": max_dup_v_span}

    if raw_e < n - 1:
        next_st = int(state[raw_e + 1])
        dt_next = float(t[raw_e + 1] - t[raw_e])
        v_hit_cutoff = math.isfinite(vmin) and float(Vs[-1]) <= vmin + 0.10
        # Allow a longer rest-step logging cadence (e.g. 60s/120s) when discharge already hit vmin cutoff.
        end_ok = next_st in (0, 1) and dt_next >= 0.0 and (dt_next <= gap_thr or v_hit_cutoff)
    else:
        v_hit = math.isfinite(vmin) and float(Vs[-1]) <= vmin + 0.10
        d_hit = math.isfinite(q_label) and q_label > 0.0 and D >= 0.50 * q_label
        end_ok = bool(v_hit or d_hit)
    if not end_ok:
        return {"primary_ok": False, "sens_ok": False, "reason": "unconfirmed_end", "n_dup_ts": tot_dup_ts, "max_dup_v_span": max_dup_v_span}

    # Device discharge capacity cross-check (NEVER treat missing channel as zero)
    cap_status = "missing"
    dev_cap_rel_err = float("nan")
    if has_qd:
        qd_s = qd[sub]
        qd_fin = np.isfinite(qd_s)
        if qd_fin.sum() >= 2:
            if np.any(qd_fin[1:] & qd_fin[:-1]):
                diffs_qd = qd_s[1:][qd_fin[1:] & qd_fin[:-1]] - qd_s[:-1][qd_fin[1:] & qd_fin[:-1]]
                if diffs_qd.size > 0 and float(np.min(diffs_qd)) < -max(0.005 * q_nom_used, 0.01 * D):
                    return {"primary_ok": False, "sens_ok": False, "reason": "capacity_reset", "n_dup_ts": tot_dup_ts, "max_dup_v_span": max_dup_v_span}
            if bool(qd_fin[0] and qd_fin[-1]):
                qd_delta = float(qd_s[-1] - qd_s[0])
                abs_err = abs(qd_delta - D)
                dev_cap_rel_err = abs_err / max(D, 1e-12)
                if abs_err > max(0.02 * q_nom_used, 0.05 * D):
                    return {"primary_ok": False, "sens_ok": False, "reason": "capacity_mismatch", "n_dup_ts": tot_dup_ts, "max_dup_v_span": max_dup_v_span}
                cap_status = "verified_ok"
            else:
                cap_status = "endpoints_missing"

    # Near-CC stability & voltage drop
    v_drop = float(Vs[0] - Vs[-1])
    if v_drop < MIN_DIS_VDROP_V:
        return {"primary_ok": False, "sens_ok": False, "reason": "vdrop_lt_200mv", "n_dup_ts": tot_dup_ts, "max_dup_v_span": max_dup_v_span}

    ic_s = np.abs(Is) / q_nom_raw
    med_crate = float(np.median(ic_s))
    frac_cc = float(np.mean(np.abs(ic_s - med_crate) <= _c_tol(med_crate)))
    if frac_cc < NEAR_CC_MIN_FRAC:
        return {"primary_ok": False, "sens_ok": False, "reason": "not_near_cc", "n_dup_ts": tot_dup_ts, "max_dup_v_span": max_dup_v_span}

    # PAVA non-increasing projection of V along Q (NEVER sort V)
    run_min = np.minimum.accumulate(Vs)
    max_rebound = float(np.max(Vs - run_min))
    if max_rebound > MAX_REBOUND_V:
        return {"primary_ok": False, "sens_ok": False, "reason": "rebound_gt_30mv", "n_dup_ts": tot_dup_ts, "max_dup_v_span": max_dup_v_span}

    v_pava = pava_nonincreasing(Vs)
    pava_rms = float(np.sqrt(np.mean((v_pava - Vs) ** 2)))
    if pava_rms > MAX_PAVA_RMS_V:
        return {"primary_ok": False, "sens_ok": False, "reason": "pava_rms_gt_10mv", "n_dup_ts": tot_dup_ts, "max_dup_v_span": max_dup_v_span}

    n_distinct_v = int(np.unique(v_pava).size)
    if n_distinct_v < MIN_DISTINCT_V:
        return {"primary_ok": False, "sens_ok": False, "reason": "distinct_v_lt_16", "n_dup_ts": tot_dup_ts, "max_dup_v_span": max_dup_v_span}

    seg = make_segment(q, v_pava)
    xp, _, plat_widths = inverse_support(seg)
    max_plat_rel = float(np.max(plat_widths) / D)
    max_inv_dv = float(np.max(np.diff(xp))) if xp.size >= 2 else float("inf")
    sens_flag = bool(max_plat_rel > MAX_PLATEAU_REL or max_inv_dv > MAX_INV_DV_V)

    med_temp = float("nan")
    if has_temp:
        ts_temp = temp[sub]
        tf = ts_temp[np.isfinite(ts_temp)]
        if tf.size > 0:
            med_temp = float(np.median(tf))

    return {
        "primary_ok": not sens_flag,
        "sens_ok": True,
        "sens_plateau_or_spacing": sens_flag,
        "reason": "sens_plateau_or_spacing" if sens_flag else "ok",
        "seg": seg,
        "D": D,
        "D_over_qnom": D / q_nom_used,
        "dur": dur,
        "med_crate": med_crate,
        "med_temp": med_temp,
        "n_pts": int(sub.size),
        "v_start": float(seg.v[0]),
        "v_end": float(seg.v[-1]),
        "pava_rms": pava_rms,
        "max_rebound": max_rebound,
        "max_plat_rel": max_plat_rel,
        "max_inv_dv": max_inv_dv,
        "trap_rel_diff": trap_rel_diff,
        "cap_status": cap_status,
        "dev_cap_rel_err": dev_cap_rel_err,
        "n_dup_ts": tot_dup_ts,
        "max_dup_v_span": max_dup_v_span,
        "had_internal_split": had_internal_split,
        "frac_cc": frac_cc,
    }


def _window_scalars(segs: Sequence[Mapping[str, Any]], w_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return (D_stats[3], qual_stats[16]) for one window."""
    if not segs:
        d_out = np.array([np.nan, np.nan, 0.0], dtype=np.float64)
        q_out = np.zeros(len(BQUAL_METRICS) * 2, dtype=np.float64)
        for j in range(len(BQUAL_METRICS)):
            q_out[2 * j] = np.nan
            q_out[2 * j + 1] = 1.0  # missing flag
        return d_out, q_out
    ds = np.array([float(s["D_over_qnom"]) for s in segs], dtype=np.float64)
    d_out = np.array([float(np.mean(ds)), float(np.std(ds, ddof=0)), float(len(segs)) / float(w_len)], dtype=np.float64)
    q_out = np.zeros(len(BQUAL_METRICS) * 2, dtype=np.float64)
    for j, key in enumerate(BQUAL_METRICS):
        vals = np.array([float(s[key]) for s in segs], dtype=np.float64)
        fin = vals[np.isfinite(vals)]
        if fin.size > 0:
            q_out[2 * j] = float(np.median(fin))
            q_out[2 * j + 1] = 0.0
        else:
            q_out[2 * j] = np.nan
            q_out[2 * j + 1] = 1.0
    return d_out, q_out


def match_early_late_pairs(
    early_items: Sequence[Tuple[int, Mapping[str, Any]]],
    late_items: Sequence[Tuple[int, Mapping[str, Any]]],
    w_len: int,
    q_nom_used: float,
) -> Dict[str, Any]:
    """Max-cardinality min-cost bipartite matching + common 16-pt V grid + paired 16d blocks."""
    early_segs = [x[1] for x in early_items]
    late_segs = [x[1] for x in late_items]
    de, qe = _window_scalars(early_segs, w_len)
    dl, ql = _window_scalars(late_segs, w_len)
    d_diff = (dl[0] - de[0]) if (math.isfinite(de[0]) and math.isfinite(dl[0])) else np.nan
    b_d = np.concatenate([de, dl, np.array([d_diff], dtype=np.float64)])

    out: Dict[str, Any] = {
        "b_d": b_d,
        "b_qual": np.concatenate([qe, ql, np.array([0.0, np.nan, np.nan, np.nan, 0.0], dtype=np.float64)]),
        "matched": False,
        "n_pairs": 0,
        "pairs": np.zeros((0, 2), dtype=np.int32),
        "v_hi": np.nan,
        "v_lo": np.nan,
        "common_span_frac": np.nan,
        "temp_all_finite": False,
        "reason": "insufficient_window_segs",
        "VZ": np.full(N_GRID, np.nan, dtype=np.float64),
        "QV": np.full(N_GRID, np.nan, dtype=np.float64),
        "U": np.full(N_GRID, np.nan, dtype=np.float64),
        "E": np.full(N_GRID, np.nan, dtype=np.float64),
        "M": np.full(N_GRID, np.nan, dtype=np.float64),
        "pair_U": np.zeros((0, N_GRID), dtype=np.float64),
        "max_id_err_ah": 0.0,
    }
    ne, nl = len(early_items), len(late_items)
    if ne < MIN_MATCH_PAIRS or nl < MIN_MATCH_PAIRS:
        return out

    # Build augmented matrix [ne, nl + ne] so unmatched slots have cost 0, valid edges have (-BIG + cost),
    # and forbidden edges have (+BIG) -> guarantees max cardinality first, min cost second!
    BIG = 1e6
    cost_mat = np.full((ne, nl + ne), BIG, dtype=np.float64)
    for i in range(ne):
        cost_mat[i, nl + i] = 0.0  # dummy unmatched option
    valid_edge = np.zeros((ne, nl), dtype=bool)
    temp_ok_edge = np.zeros((ne, nl), dtype=bool)

    for i, (cr, sr) in enumerate(early_items):
        for j, (cc, sc) in enumerate(late_items):
            avg_c = 0.5 * (float(sr["med_crate"]) + float(sc["med_crate"]))
            tol_c = _c_tol(avg_c)
            dc = abs(float(sr["med_crate"]) - float(sc["med_crate"]))
            dvs = abs(float(sr["v_start"]) - float(sc["v_start"]))
            dve = abs(float(sr["v_end"]) - float(sc["v_end"]))
            if dc > tol_c or dvs > V_MATCH_TOL or dve > V_MATCH_TOL:
                continue
            tr, tc = float(sr["med_temp"]), float(sc["med_temp"])
            if math.isfinite(tr) and math.isfinite(tc):
                dtp = abs(tr - tc)
                if dtp > TEMP_MATCH_TOL:
                    continue
                t_cost = dtp / TEMP_MATCH_TOL
                t_fin = True
            else:
                t_cost = MISSING_TEMP_COST
                t_fin = False
            norm_cost = dc / tol_c + dvs / V_MATCH_TOL + dve / V_MATCH_TOL + t_cost
            tie_break = 1e-9 * (int(cr) * 10000 + int(cc))
            cost_mat[i, j] = -BIG + norm_cost + tie_break
            valid_edge[i, j] = True
            temp_ok_edge[i, j] = t_fin

    r_ind, c_ind = linear_sum_assignment(cost_mat)
    chosen: List[Tuple[int, int, int, int]] = []
    for i, j in zip(r_ind.tolist(), c_ind.tolist()):
        if j < nl and valid_edge[i, j]:
            chosen.append((int(early_items[i][0]), int(late_items[j][0]), i, j))
    chosen.sort(key=lambda x: (x[0], x[1]))

    out["n_pairs"] = len(chosen)
    if len(chosen) < MIN_MATCH_PAIRS:
        out["reason"] = "fewer_than_2_matched_pairs"
        out["b_qual"][-5] = float(len(chosen))
        return out

    # Common voltage grid across ALL selected cycles of this (cell, S)
    sel_segs = []
    for _, _, i, j in chosen:
        sel_segs.append(early_items[i][1]["seg"])
        sel_segs.append(late_items[j][1]["seg"])
    max_single_span = max(float(s.v[0] - s.v[-1]) for s in sel_segs)
    try:
        grid = common_grid(sel_segs, n=N_GRID, min_v=MIN_V_SPAN, min_fraction=MIN_SPAN_FRAC)
    except ValueError:
        out["reason"] = "insufficient_common_v_grid"
        out["b_qual"][-5] = float(len(chosen))
        return out

    v_hi, v_lo = float(grid[0]), float(grid[-1])
    span_frac = (v_hi - v_lo) / max(max_single_span, 1e-12)
    dv_l, dq_l, du_l, ue_l, mp_l = [], [], [], [], []
    max_id_err = 0.0
    all_temp_fin = True
    pairs_cn = []
    for cr, cc, i, j in chosen:
        pf = pair_features(early_items[i][1]["seg"], late_items[j][1]["seg"], grid, q_nom_used)
        dv_l.append(pf["dv"])
        dq_l.append(pf["dq_norm"])
        du_l.append(pf["du"])
        ue_l.append(pf["u_early"])
        mp_l.append(pf["u_pool"])
        max_id_err = max(max_id_err, float(pf["identity_max_abs_err_ah"]))
        all_temp_fin = all_temp_fin and bool(temp_ok_edge[i, j])
        pairs_cn.append((cr, cc))

    out["matched"] = True
    out["reason"] = "matched"
    out["pairs"] = np.asarray(pairs_cn, dtype=np.int32)
    out["v_hi"] = v_hi
    out["v_lo"] = v_lo
    out["common_span_frac"] = span_frac
    out["temp_all_finite"] = all_temp_fin
    out["b_qual"][-5:] = np.array([float(len(chosen)), v_hi, v_lo, span_frac, 1.0], dtype=np.float64)
    out["VZ"] = np.mean(np.stack(dv_l, axis=0), axis=0)
    out["QV"] = np.mean(np.stack(dq_l, axis=0), axis=0)
    out["U"] = np.mean(np.stack(du_l, axis=0), axis=0)
    out["E"] = np.mean(np.stack(ue_l, axis=0), axis=0)
    out["M"] = np.mean(np.stack(mp_l, axis=0), axis=0)
    out["pair_U"] = np.stack(du_l, axis=0)
    out["max_id_err_ah"] = max_id_err
    return out


def extract_c39_clean_for_prefix(
    meta: Mapping[str, Any],
    cycles_le_s: Mapping[int, Mapping[str, np.ndarray]],
    S: int,
) -> np.ndarray:
    """Strictly causal 39d base [Z_S(13), common_anchor(4), soh_dyn(22)] using ONLY cycle_number <= S."""
    if any(int(c) > S for c in cycles_le_s.keys()):
        raise ValueError(f"Non-causal cycle > {S} passed into extract_c39_clean_for_prefix")
    domain = str(meta["domain"])
    q_nom_raw = float(meta["nominal_capacity_in_Ah"])
    q_nom_used = 1.85 if domain == "RWTH" else q_nom_raw
    soc_iv = meta.get("SOC_interval") or [0.0, 1.0]
    dod = float(soc_iv[1]) - float(soc_iv[0])
    q_label = q_nom_used * dod
    vmin = float(meta.get("min_voltage_limit_in_V") if meta.get("min_voltage_limit_in_V") is not None else 2.5)
    vmax = float(meta.get("max_voltage_limit_in_V") if meta.get("max_voltage_limit_in_V") is not None else 4.2)
    cath = map_chemistry_family(str(meta.get("cathode_material") or ""))
    anode = str(meta.get("anode_material") or "").lower()
    is_si = 1.0 if "si" in anode else 0.0

    qd_slot = np.full(S, np.nan, dtype=np.float64)
    chg_i_vals: List[np.ndarray] = []
    dis_i_vals: List[np.ndarray] = []
    temp_cyc_meds: List[float] = []
    cr_max = min(S, 10)

    for c in range(1, S + 1):
        cd = cycles_le_s.get(c)
        if cd is None:
            continue
        qd = np.asarray(cd.get("discharge_capacity_in_Ah", []), dtype=np.float64)
        if qd.size > 0:
            fin = qd[np.isfinite(qd) & (qd >= 0.0)]
            if fin.size > 0:
                qmax = float(fin.max())
                if qmax > 0.0 and math.isfinite(qmax):
                    qd_slot[c - 1] = qmax / q_label
        i_a = np.asarray(cd.get("current_in_A", []), dtype=np.float64)
        if c <= cr_max and i_a.size > 0:
            i_c = i_a / q_nom_raw
            cm = np.isfinite(i_c) & (i_c >= 0.02)
            dm = np.isfinite(i_c) & (i_c <= -0.02)
            if cm.any():
                chg_i_vals.append(np.abs(i_c[cm]))
            if dm.any():
                dis_i_vals.append(np.abs(i_c[dm]))
        tp = np.asarray(cd.get("temperature_in_C", []), dtype=np.float64)
        if tp.size > 0:
            tf = tp[np.isfinite(tp)]
            if tf.size > 0:
                temp_cyc_meds.append(float(np.median(tf)))

    chg_cr = math.log1p(float(np.median(np.concatenate(chg_i_vals)))) if chg_i_vals else float("nan")
    dis_cr = math.log1p(float(np.median(np.concatenate(dis_i_vals)))) if dis_i_vals else float("nan")
    temp_med = float(np.median(temp_cyc_meds)) if temp_cyc_meds else float("nan")
    temp_fin = 1.0 if math.isfinite(temp_med) else 0.0

    z13 = np.array([
        1.0 if cath == "LFP" else 0.0,
        1.0 if cath == "NMC" else 0.0,
        1.0 if cath == "NCA" else 0.0,
        1.0 if cath == "LCO" else 0.0,
        is_si,
        math.log(max(q_nom_used, 1e-4)),
        dod,
        vmin,
        vmax,
        chg_cr,
        dis_cr,
        temp_med,
        temp_fin,
    ], dtype=np.float64)

    # 4d common_anchor + 22d soh_dyn (exact causal_multiprefix_features.py formulas)
    soh_dyn = np.full(22, np.nan, dtype=np.float64)
    v_slots = np.flatnonzero(np.isfinite(qd_slot) & (qd_slot > 0.0))
    if v_slots.size > 0:
        fixed_list = _causal_spike_hold(qd_slot[v_slots].tolist(), max_drop=0.03)
        soh_c = np.asarray(fixed_list, dtype=np.float64)
        c_c = (v_slots + 1).astype(np.float64)
        a_S = float(soh_c[-1])
        anc_age = float(S - int(c_c[-1])) / 100.0
        anc_val = 1.0 if int(c_c[-1]) == S else 0.0

        early_k = max(2, min(5, int(round(0.20 * S))))
        half_cut = S // 2
        w25 = max(3, int(math.ceil(0.25 * S)))
        w20_soh = max(3, int(math.ceil(0.20 * S)))

        init_m = float(np.median(soh_c[: min(early_k, len(soh_c))]))
        d_soh = float(a_S - init_m)
        s_min, s_max = float(np.min(soh_c)), float(np.max(soh_c))
        s_std = float(np.std(soh_c)) if len(soh_c) >= 2 else float("nan")
        u_c = c_c / 100.0
        sl_all, r2_all, rms_all = _safe_lin_slope_r2_rms(u_c, soh_c)
        m_first = c_c <= float(half_cut)
        m_second = c_c > float(half_cut)
        m_tail25 = c_c > float(S - w25)
        m_tail20 = c_c > float(S - w20_soh)
        sl_first, _, _ = _safe_lin_slope_r2_rms(u_c[m_first], soh_c[m_first])
        sl_second, _, _ = _safe_lin_slope_r2_rms(u_c[m_second], soh_c[m_second])
        sl_t25, _, _ = _safe_lin_slope_r2_rms(u_c[m_tail25], soh_c[m_tail25])
        sl_t20, _, _ = _safe_lin_slope_r2_rms(u_c[m_tail20], soh_c[m_tail20])
        acc_half = (sl_second - sl_first) if (math.isfinite(sl_second) and math.isfinite(sl_first)) else float("nan")
        acc_t25 = (sl_t25 - sl_first) if (math.isfinite(sl_t25) and math.isfinite(sl_first)) else float("nan")
        qa1_all, qa2_all = _safe_quad_terms_fullrank(c_c, soh_c, S)
        qa1_sec, qa2_sec = _safe_quad_terms_fullrank(c_c[m_second], soh_c[m_second], S)
        if len(soh_c) >= 2:
            d1 = np.diff(soh_c) / np.maximum(np.diff(c_c), 1.0)
            mad_step = float(np.median(np.abs(d1 - np.median(d1))))
            max_drop = float(np.max(-d1))
        else:
            mad_step, max_drop = float("nan"), float("nan")
        if len(soh_c) >= 4:
            d2 = soh_c[2:] - 2.0 * soh_c[1:-1] + soh_c[:-2]
            sigma_n = float(np.median(np.abs(d2)) / (0.67448975 * math.sqrt(6.0)))
            sigma_n = min(max(sigma_n, 1e-6), 0.05)
        else:
            sigma_n = float("nan")
        soh_dyn[:] = [
            float(len(v_slots) / float(S)), init_m, d_soh,
            s_min, s_max, s_std,
            sl_all, r2_all, rms_all,
            sl_first, sl_second, sl_t25, sl_t20,
            acc_half, acc_t25,
            qa1_all, qa2_all, qa1_sec, qa2_sec,
            mad_step, max_drop, sigma_n,
        ]
    else:
        a_S = 1.0
        anc_age = float(S) / 100.0
        anc_val = 0.0
        soh_dyn[0] = 0.0

    anc4 = np.array([float(S) / 100.0, a_S, anc_age, anc_val], dtype=np.float64)
    return np.concatenate([z13, anc4, soh_dyn], axis=0)


def extract_c39_fallback_t_for_prefix(
    meta: Mapping[str, Any],
    cycles_le_s: Mapping[int, Mapping[str, np.ndarray]],
    S: int,
) -> np.ndarray:
    """Fallback 13+4+20 = 37d T base (10-bin np.array_split SOH means and valid rates)."""
    c39 = extract_c39_clean_for_prefix(meta, cycles_le_s, S)
    domain = str(meta["domain"])
    q_nom_raw = float(meta["nominal_capacity_in_Ah"])
    q_nom_used = 1.85 if domain == "RWTH" else q_nom_raw
    soc_iv = meta.get("SOC_interval") or [0.0, 1.0]
    q_label = q_nom_used * (float(soc_iv[1]) - float(soc_iv[0]))
    qd_slot = np.full(S, np.nan, dtype=np.float64)
    for c in range(1, S + 1):
        cd = cycles_le_s.get(c)
        if cd is None:
            continue
        qd = np.asarray(cd.get("discharge_capacity_in_Ah", []), dtype=np.float64)
        if qd.size > 0:
            fin = qd[np.isfinite(qd) & (qd >= 0.0)]
            if fin.size > 0 and float(fin.max()) > 0.0:
                qd_slot[c - 1] = float(fin.max()) / q_label
    v_slots = np.flatnonzero(np.isfinite(qd_slot) & (qd_slot > 0.0))
    soh_full = np.full(S, np.nan, dtype=np.float64)
    if v_slots.size > 0:
        soh_full[v_slots] = np.asarray(_causal_spike_hold(qd_slot[v_slots].tolist(), max_drop=0.03), dtype=np.float64)
    bins = np.array_split(np.arange(S), 10)
    means = np.full(10, np.nan, dtype=np.float64)
    rates = np.zeros(10, dtype=np.float64)
    for bi, idxs in enumerate(bins):
        vals = soh_full[idxs]
        ok = np.isfinite(vals)
        rates[bi] = float(ok.mean()) if idxs.size > 0 else 0.0
        if ok.any():
            means[bi] = float(np.mean(vals[ok]))
    return np.concatenate([c39[:17], means, rates], axis=0)


def extract_one_cell_blind(args: Tuple[str, int, str]) -> Dict[str, Any]:
    """Process one Train_578 cell blindly (zero labels) strictly prefix-by-prefix."""
    cache_root_s, idx, exp_domain = args
    cache_root = assert_train578_path_allowed(cache_root_s)
    meta, all_cycles = load_cell_cycles(cache_root, idx)
    if str(meta["domain"]) != exp_domain or int(meta["index"]) != idx:
        raise ValueError(f"Metadata mismatch at cell {idx}: {meta['domain']} != {exp_domain}")

    q_nom_raw = float(meta["nominal_capacity_in_Ah"])
    q_nom_used = 1.85 if exp_domain == "RWTH" else q_nom_raw
    soc_iv = meta.get("SOC_interval") or [0.0, 1.0]
    dod = float(soc_iv[1]) - float(soc_iv[0])
    vmin = float(meta.get("min_voltage_limit_in_V") if meta.get("min_voltage_limit_in_V") is not None else float("nan"))
    vmax = float(meta.get("max_voltage_limit_in_V") if meta.get("max_voltage_limit_in_V") is not None else float("nan"))

    c39_arr = np.zeros((4, 39), dtype=np.float64)
    c37fb_arr = np.zeros((4, 37), dtype=np.float64)
    bd_arr = np.zeros((4, BD_DIM), dtype=np.float64)
    bqual_arr = np.zeros((4, BQUAL_DIM), dtype=np.float64)
    vz_arr = np.full((4, N_GRID), np.nan, dtype=np.float64)
    qv_arr = np.full((4, N_GRID), np.nan, dtype=np.float64)
    u_arr = np.full((4, N_GRID), np.nan, dtype=np.float64)
    e_arr = np.full((4, N_GRID), np.nan, dtype=np.float64)
    m_arr = np.full((4, N_GRID), np.nan, dtype=np.float64)
    matched_arr = np.zeros(4, dtype=bool)
    temp_ok_arr = np.zeros(4, dtype=bool)
    npairs_arr = np.zeros(4, dtype=np.int32)
    pairs_arr = np.zeros((4, MAX_PAIRS_STORED, 2), dtype=np.int32)
    pair_u_arr = np.zeros((4, MAX_PAIRS_STORED, N_GRID), dtype=np.float64)
    vhi_arr = np.full(4, np.nan, dtype=np.float64)
    vlo_arr = np.full(4, np.nan, dtype=np.float64)
    span_frac_arr = np.full(4, np.nan, dtype=np.float64)
    sens_matched_arr = np.zeros(4, dtype=bool)
    sens_u_arr = np.full((4, N_GRID), np.nan, dtype=np.float64)
    sens_m_arr = np.full((4, N_GRID), np.nan, dtype=np.float64)
    sens_bd_arr = np.zeros((4, BD_DIM), dtype=np.float64)
    sens_bqual_arr = np.zeros((4, BQUAL_DIM), dtype=np.float64)

    # Audit strictly inside each prefix window (no cycle > S passed!)
    cov_per_s: List[Dict[str, Any]] = []
    c54_vec = None
    for si, S in enumerate(PREFIXES):
        cyc_s = {int(c): cd for c, cd in all_cycles.items() if 1 <= int(c) <= S}
        c39_arr[si] = extract_c39_clean_for_prefix(meta, cyc_s, S)
        c37fb_arr[si] = extract_c39_fallback_t_for_prefix(meta, cyc_s, S)
        if S == 50:
            r54 = extract_early_soh_and_c(meta, cyc_s, max_s=50)
            c54_vec = np.concatenate([r54["c0"], r54["anchor4"], r54["soh_hist"]], axis=0)

        w_len = min(10, max(3, S // 5))
        early_cns = list(range(1, w_len + 1))
        late_cns = list(range(S - w_len + 1, S + 1))
        prim_e: List[Tuple[int, Dict[str, Any]]] = []
        prim_l: List[Tuple[int, Dict[str, Any]]] = []
        sens_e: List[Tuple[int, Dict[str, Any]]] = []
        sens_l: List[Tuple[int, Dict[str, Any]]] = []
        rej_counts: Counter[str] = Counter()
        trap_diffs: List[float] = []
        dev_errs: List[float] = []
        cap_statuses: Counter[str] = Counter()
        dup_ts_sum = 0
        max_dup_v = 0.0
        n_raw_w = 0
        n_prim_w = 0
        n_sens_w = 0

        for grp_name, cns in (("early", early_cns), ("late", late_cns)):
            for cn in cns:
                cd = cyc_s.get(cn)
                if cd is None:
                    rej_counts["missing_cycle"] += 1
                    continue
                n_raw_w += 1
                res = extract_qualified_discharge_segment(cd, q_nom_raw, q_nom_used, dod, vmin, vmax)
                dup_ts_sum += int(res.get("n_dup_ts", 0))
                max_dup_v = max(max_dup_v, float(res.get("max_dup_v_span", 0.0)))
                if res.get("sens_ok"):
                    n_sens_w += 1
                    if grp_name == "early":
                        sens_e.append((cn, res))
                    else:
                        sens_l.append((cn, res))
                if res.get("primary_ok"):
                    n_prim_w += 1
                    trap_diffs.append(float(res["trap_rel_diff"]))
                    cap_statuses[str(res["cap_status"])] += 1
                    if math.isfinite(float(res["dev_cap_rel_err"])):
                        dev_errs.append(float(res["dev_cap_rel_err"]))
                    if grp_name == "early":
                        prim_e.append((cn, res))
                    else:
                        prim_l.append((cn, res))
                else:
                    rej_counts[str(res.get("reason", "unknown"))] += 1

        mp = match_early_late_pairs(prim_e, prim_l, w_len, q_nom_used)
        ms = match_early_late_pairs(sens_e, sens_l, w_len, q_nom_used)
        bd_arr[si] = mp["b_d"]
        bqual_arr[si] = mp["b_qual"]
        matched_arr[si] = bool(mp["matched"])
        temp_ok_arr[si] = bool(mp["temp_all_finite"])
        npairs_arr[si] = int(mp["n_pairs"])
        if mp["matched"]:
            np_c = int(mp["pairs"].shape[0])
            assert np_c <= MAX_PAIRS_STORED
            pairs_arr[si, :np_c] = mp["pairs"]
            pair_u_arr[si, :np_c] = mp["pair_U"]
            vz_arr[si] = mp["VZ"]
            qv_arr[si] = mp["QV"]
            u_arr[si] = mp["U"]
            e_arr[si] = mp["E"]
            m_arr[si] = mp["M"]
            vhi_arr[si] = mp["v_hi"]
            vlo_arr[si] = mp["v_lo"]
            span_frac_arr[si] = mp["common_span_frac"]

        sens_bd_arr[si] = ms["b_d"]
        sens_bqual_arr[si] = ms["b_qual"]
        sens_matched_arr[si] = bool(ms["matched"])
        if ms["matched"]:
            sens_u_arr[si] = ms["U"]
            sens_m_arr[si] = ms["M"]

        cov_per_s.append({
            "S": S,
            "domain": exp_domain,
            "n_raw_window_cycles": n_raw_w,
            "n_prim_segs": n_prim_w,
            "n_sens_segs": n_sens_w,
            "matched_prim": int(mp["matched"]),
            "matched_sens": int(ms["matched"]),
            "match_reason": str(mp["reason"]),
            "n_pairs": int(mp["n_pairs"]),
            "temp_all_finite": int(mp["temp_all_finite"]),
            "dup_ts_sum": dup_ts_sum,
            "max_dup_v_span": max_dup_v,
            "max_trap_rel_diff": max(trap_diffs) if trap_diffs else float("nan"),
            "max_dev_cap_rel_err": max(dev_errs) if dev_errs else float("nan"),
            "max_id_err_ah": float(mp["max_id_err_ah"]),
            "rej_counts": dict(rej_counts),
            "cap_statuses": dict(cap_statuses),
        })

    assert c54_vec is not None and c54_vec.shape == (54,)
    return {
        "index": idx,
        "domain": exp_domain,
        "c39": c39_arr,
        "c37fb": c37fb_arr,
        "c54": c54_vec,
        "b_d": bd_arr,
        "b_qual": bqual_arr,
        "VZ": vz_arr,
        "QV": qv_arr,
        "U": u_arr,
        "E": e_arr,
        "M": m_arr,
        "matched": matched_arr,
        "temp_all_finite": temp_ok_arr,
        "n_pairs": npairs_arr,
        "pairs": pairs_arr,
        "pair_U": pair_u_arr,
        "v_hi": vhi_arr,
        "v_lo": vlo_arr,
        "span_frac": span_frac_arr,
        "sens_matched": sens_matched_arr,
        "sens_U": sens_u_arr,
        "sens_M": sens_m_arr,
        "sens_b_d": sens_bd_arr,
        "sens_b_qual": sens_bqual_arr,
        "cov_per_s": cov_per_s,
    }


def extract_all_train578_blind(
    cache_root_raw: Path,
    assignment_csv: Path,
    out_cache_dir: Path,
    *,
    max_workers: int = 8,
) -> Dict[str, Any]:
    """Run blind parallel extraction over Train_578 (zero future labels accessed)."""
    t0 = time.time()
    cache_root_raw = assert_train578_path_allowed(cache_root_raw)
    rows = load_assignment_verified(assignment_csv)
    out_cache_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(str(cache_root_raw), int(r["index"]), str(r["domain"])) for r in rows]

    results: List[Optional[Dict[str, Any]]] = [None] * 578
    with ProcessPoolExecutor(max_workers=max(1, max_workers)) as ex:
        futs = [ex.submit(extract_one_cell_blind, tk) for tk in tasks]
        for done, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            results[int(r["index"])] = r
            if done % 100 == 0 or done == 578:
                print(f"[EXTRACT] {done}/578 elapsed={time.time()-t0:.1f}s", flush=True)

    N = 578
    c39 = np.stack([results[i]["c39"] for i in range(N)], axis=0)
    c37fb = np.stack([results[i]["c37fb"] for i in range(N)], axis=0)
    c54 = np.stack([results[i]["c54"] for i in range(N)], axis=0)
    b_d = np.stack([results[i]["b_d"] for i in range(N)], axis=0)
    b_qual = np.stack([results[i]["b_qual"] for i in range(N)], axis=0)
    VZ = np.stack([results[i]["VZ"] for i in range(N)], axis=0)
    QV = np.stack([results[i]["QV"] for i in range(N)], axis=0)
    U = np.stack([results[i]["U"] for i in range(N)], axis=0)
    E = np.stack([results[i]["E"] for i in range(N)], axis=0)
    M = np.stack([results[i]["M"] for i in range(N)], axis=0)
    matched = np.stack([results[i]["matched"] for i in range(N)], axis=0)
    temp_ok = np.stack([results[i]["temp_all_finite"] for i in range(N)], axis=0)
    n_pairs = np.stack([results[i]["n_pairs"] for i in range(N)], axis=0)
    pairs = np.stack([results[i]["pairs"] for i in range(N)], axis=0)
    pair_U = np.stack([results[i]["pair_U"] for i in range(N)], axis=0)
    v_hi = np.stack([results[i]["v_hi"] for i in range(N)], axis=0)
    v_lo = np.stack([results[i]["v_lo"] for i in range(N)], axis=0)
    span_frac = np.stack([results[i]["span_frac"] for i in range(N)], axis=0)
    sens_matched = np.stack([results[i]["sens_matched"] for i in range(N)], axis=0)
    sens_U = np.stack([results[i]["sens_U"] for i in range(N)], axis=0)
    sens_M = np.stack([results[i]["sens_M"] for i in range(N)], axis=0)
    sens_b_d = np.stack([results[i]["sens_b_d"] for i in range(N)], axis=0)
    sens_b_qual = np.stack([results[i]["sens_b_qual"] for i in range(N)], axis=0)

    bundle_p = out_cache_dir / "w8_axes_blind_bundle.npz"
    atomic_write_npz(
        bundle_p,
        prefixes=np.asarray(PREFIXES, dtype=np.int32),
        c39=c39,
        c37fb=c37fb,
        c54=c54,
        b_d=b_d,
        b_qual=b_qual,
        VZ=VZ,
        QV=QV,
        U=U,
        E=E,
        M=M,
        matched=matched,
        temp_all_finite=temp_ok,
        n_pairs=n_pairs,
        pairs=pairs,
        pair_U=pair_U,
        v_hi=v_hi,
        v_lo=v_lo,
        span_frac=span_frac,
        sens_matched=sens_matched,
        sens_U=sens_U,
        sens_M=sens_M,
        sens_b_d=sens_b_d,
        sens_b_qual=sens_b_qual,
        labels_accessed=np.asarray([False], dtype=bool),
        val_accessed=np.asarray([False], dtype=bool),
        test_accessed=np.asarray([False], dtype=bool),
    )

    # Aggregate blind coverage by domain x S
    cov_rows: List[Dict[str, Any]] = []
    agg: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for i in range(N):
        r = results[i]
        for cs in r["cov_per_s"]:
            key = (cs["domain"], int(cs["S"]))
            a = agg.setdefault(key, {
                "cells": 0, "n_raw_w": 0, "n_prim_s": 0, "n_sens_s": 0,
                "m_prim": 0, "m_sens": 0, "temp_fin": 0, "pairs_sum": 0,
                "dup_ts": 0, "max_dup_v": 0.0, "max_trap": 0.0, "max_dev": 0.0, "max_id_err": 0.0,
                "rej": Counter(), "m_rej": Counter(), "cap": Counter(),
            })
            a["cells"] += 1
            a["n_raw_w"] += cs["n_raw_window_cycles"]
            a["n_prim_s"] += cs["n_prim_segs"]
            a["n_sens_s"] += cs["n_sens_segs"]
            a["m_prim"] += cs["matched_prim"]
            a["m_sens"] += cs["matched_sens"]
            a["temp_fin"] += cs["temp_all_finite"] * cs["matched_prim"]
            a["pairs_sum"] += cs["n_pairs"] * cs["matched_prim"]
            a["dup_ts"] += cs["dup_ts_sum"]
            a["max_dup_v"] = max(a["max_dup_v"], cs["max_dup_v_span"])
            if math.isfinite(cs["max_trap_rel_diff"]):
                a["max_trap"] = max(a["max_trap"], cs["max_trap_rel_diff"])
            if math.isfinite(cs["max_dev_cap_rel_err"]):
                a["max_dev"] = max(a["max_dev"], cs["max_dev_cap_rel_err"])
            a["max_id_err"] = max(a["max_id_err"], cs["max_id_err_ah"])
            a["rej"].update(cs["rej_counts"])
            if not cs["matched_prim"]:
                a["m_rej"][cs["match_reason"]] += 1
            a["cap"].update(cs["cap_statuses"])

    all_rej_keys = sorted({k for a in agg.values() for k in a["rej"]})
    for (dom, S) in sorted(agg.keys(), key=lambda x: (x[1], x[0])):
        a = agg[(dom, S)]
        row: Dict[str, Any] = {
            "S": S,
            "domain": dom,
            "cells": a["cells"],
            "raw_window_cycles": a["n_raw_w"],
            "prim_segs": a["n_prim_s"],
            "sens_segs": a["n_sens_s"],
            "matched_cells_prim": a["m_prim"],
            "matched_pct_prim": round(100.0 * a["m_prim"] / max(a["cells"], 1), 2),
            "matched_cells_sens": a["m_sens"],
            "matched_cells_temp_complete": a["temp_fin"],
            "mean_pairs_if_matched": round(a["pairs_sum"] / max(a["m_prim"], 1), 2) if a["m_prim"] else 0.0,
            "dup_ts_total": a["dup_ts"],
            "max_dup_v_span_V": f"{a['max_dup_v']:.6f}",
            "max_trap_rel_diff": f"{a['max_trap']:.6e}",
            "max_dev_cap_rel_err": f"{a['max_dev']:.6e}",
            "max_identity_err_ah": f"{a['max_id_err']:.6e}",
            "top_match_fail": ";".join(f"{k}:{v}" for k, v in a["m_rej"].most_common(3)),
            "cap_status": ";".join(f"{k}:{v}" for k, v in sorted(a["cap"].items())),
            "top_seg_rej": ";".join(f"{k}:{v}" for k, v in a["rej"].most_common(4)),
        }
        cov_rows.append(row)

    # Also overall per-S summary rows
    for S in PREFIXES:
        subs = [agg[(d, S)] for (d, s_k) in agg if s_k == S]
        cells_t = sum(x["cells"] for x in subs)
        mp_t = sum(x["m_prim"] for x in subs)
        ms_t = sum(x["m_sens"] for x in subs)
        tf_t = sum(x["temp_fin"] for x in subs)
        cov_rows.append({
            "S": S,
            "domain": "ALL_578",
            "cells": cells_t,
            "raw_window_cycles": sum(x["n_raw_w"] for x in subs),
            "prim_segs": sum(x["n_prim_s"] for x in subs),
            "sens_segs": sum(x["n_sens_s"] for x in subs),
            "matched_cells_prim": mp_t,
            "matched_pct_prim": round(100.0 * mp_t / max(cells_t, 1), 2),
            "matched_cells_sens": ms_t,
            "matched_cells_temp_complete": tf_t,
            "mean_pairs_if_matched": round(sum(x["pairs_sum"] for x in subs) / max(mp_t, 1), 2) if mp_t else 0.0,
            "dup_ts_total": sum(x["dup_ts"] for x in subs),
            "max_dup_v_span_V": f"{max(x['max_dup_v'] for x in subs):.6f}",
            "max_trap_rel_diff": f"{max(x['max_trap'] for x in subs):.6e}",
            "max_dev_cap_rel_err": f"{max(x['max_dev'] for x in subs):.6e}",
            "max_identity_err_ah": f"{max(x['max_id_err'] for x in subs):.6e}",
            "top_match_fail": "",
            "cap_status": "",
            "top_seg_rej": ";".join(f"{k}:{sum(x['rej'][k] for x in subs)}" for k in all_rej_keys if sum(x["rej"][k] for x in subs) > 0),
        })

    write_csv_lf(out_cache_dir / "w8_coverage_blind.csv", cov_rows)
    meta_out = {
        "status": "PASS",
        "bundle_file": bundle_p.name,
        "bundle_sha256": sha256_file(bundle_p),
        "n_cells": 578,
        "prefixes": list(PREFIXES),
        "matched_cells_by_S": {str(S): int(matched[:, si].sum()) for si, S in enumerate(PREFIXES)},
        "sens_matched_cells_by_S": {str(S): int(sens_matched[:, si].sum()) for si, S in enumerate(PREFIXES)},
        "max_identity_err_ah": float(max(x["max_id_err"] for x in agg.values())),
        "elapsed_sec": round(time.time() - t0, 2),
        "labels_accessed": False,
        "val_accessed": False,
        "test_accessed": False,
    }
    write_json_lf(out_cache_dir / "w8_coverage_blind.json", meta_out)
    return meta_out

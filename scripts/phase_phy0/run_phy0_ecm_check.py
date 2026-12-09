#!/usr/bin/env python3
"""Phase Phy0: Single-Cycle 1-RC Physical Polarization ODE Pure-CPU Feasibility Check.

Strict Redlines:
  - Pure CPU ONLY, zero GPU/deep-model training.
  - Accesses ONLY Train_578 (c = 1..100). NEVER reads VAL_183 or sealed Test_171.
  - Produces under reports/phase_phy0_ecm_check/:
      * dataset_physics_readiness.csv
      * cell_milestone_ecm.csv
      * sample30_trajectories_ecm.csv
      * fig1_ocv_and_voltage_fit.png
      * fig2_resistance_growth_curves.png
      * fig3_early_similar_pair_ecm.png
      * phy0_audit.json (compact summary stats for automated report checks)
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import concurrent.futures
import csv
import json
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import LOCAL_V10_ROOT, MANIFEST_PATH
from scripts.phase6.common import DEFAULT_BUNDLE_PATH, write_strict_json
from scripts.phase6.vrcss_preflight import load_train_val_whitelist
from scripts.phase_q2.extract_q2_waveforms import DEFAULT_META_PATH, _parse_cycle_branch_q2

OUT_DIR = REPO_ROOT / "reports" / "phase_phy0_ecm_check"
REP_CSV = REPO_ROOT / "reports" / "trajectory_discovery_d1" / "representative_cells_selection.csv"

Z_GRID = np.linspace(0.0, 1.0, 50, dtype=np.float64)
MILESTONES = (3, 25, 50, 75, 100)
BOUNDS_LO = np.array([0.001, 0.001, 5.0], dtype=np.float64)
BOUNDS_HI = np.array([0.500, 0.500, 600.0], dtype=np.float64)
BOUNDS_OFF_LO = np.array([0.001, 0.001, 5.0, -0.15], dtype=np.float64)
BOUNDS_OFF_HI = np.array([0.500, 0.500, 600.0, 0.15], dtype=np.float64)
TAU_INIT_GRID = (8.0, 20.0, 50.0, 120.0, 280.0, 520.0)


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, int]:
    m = np.isfinite(x) & np.isfinite(y)
    n = int(np.sum(m))
    if n < 5 or np.std(x[m]) < 1e-12 or np.std(y[m]) < 1e-12:
        return float("nan"), float("nan"), n
    res = spearmanr(x[m], y[m])
    return float(res.statistic), float(res.pvalue), n


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, int]:
    m = np.isfinite(x) & np.isfinite(y)
    n = int(np.sum(m))
    if n < 5 or np.std(x[m]) < 1e-12 or np.std(y[m]) < 1e-12:
        return float("nan"), float("nan"), n
    r, p = pearsonr(x[m], y[m])
    return float(r), float(p), n


def _sim_1rc_unit(dt: np.ndarray, i_c: np.ndarray, tau: float) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate unit polarization response (Rp=1) and exact d(u_p)/d(tau).

    Recurrence:
        alpha_k = exp(-dt_k / tau)
        u_p[0] = 0
        u_p[k] = alpha_k * u_p[k-1] + (1 - alpha_k) * i_c[k]
    """
    n = int(i_c.size)
    u_p = np.zeros(n, dtype=np.float64)
    du_dtau = np.zeros(n, dtype=np.float64)
    if n <= 1:
        return u_p, du_dtau

    inv_tau = 1.0 / tau
    inv_tau2 = inv_tau * inv_tau
    alphas = np.exp(-dt * inv_tau)
    up_prev = 0.0
    dup_prev = 0.0
    for k in range(1, n):
        a = float(alphas[k])
        ik = float(i_c[k])
        dk = float(dt[k])
        up_curr = a * up_prev + (1.0 - a) * ik
        # d/dtau (a * up_prev + (1 - a) * ik) = a * dup_prev + (dk / tau^2) * a * (up_prev - ik)
        dup_curr = a * dup_prev + (dk * inv_tau2) * a * (up_prev - ik)
        u_p[k] = up_curr
        du_dtau[k] = dup_curr
        up_prev = up_curr
        dup_prev = dup_curr
    return u_p, du_dtau


def verify_analytic_jacobian() -> float:
    """Self-test 1-RC analytic Jacobian against central finite difference before running cells."""
    rng = np.random.default_rng(12345)
    n = 128
    dt = np.concatenate([[0.0], rng.uniform(1.0, 25.0, size=n - 1)])
    i_c = np.concatenate([
        np.full(40, 1.2),
        np.linspace(1.2, 0.05, 20),
        np.zeros(12),
        np.full(36, -1.5),
        np.full(20, -0.5),
    ])
    tau = 47.3
    r0 = 0.035
    rp = 0.062
    b0 = -0.012
    u_p, du_dtau = _sim_1rc_unit(dt, i_c, tau)
    v_hat = r0 * i_c + rp * u_p + b0
    J_ana = np.column_stack([i_c, u_p, rp * du_dtau, np.ones_like(i_c)])

    eps = 1e-6
    J_fd = np.zeros_like(J_ana)
    params = np.array([r0, rp, tau, b0], dtype=np.float64)
    for j in range(4):
        p_hi = params.copy()
        p_lo = params.copy()
        p_hi[j] += eps
        p_lo[j] -= eps
        up_hi, _ = _sim_1rc_unit(dt, i_c, float(p_hi[2]))
        up_lo, _ = _sim_1rc_unit(dt, i_c, float(p_lo[2]))
        v_hi = p_hi[0] * i_c + p_hi[1] * up_hi + p_hi[3]
        v_lo = p_lo[0] * i_c + p_lo[1] * up_lo + p_lo[3]
        J_fd[:, j] = (v_hi - v_lo) / (2.0 * eps)

    max_err = float(np.max(np.abs(J_ana - J_fd)))
    assert max_err < 1e-6, f"Analytic Jacobian mismatch: {max_err}"
    return max_err


def fit_1rc_waveform(
    dt: np.ndarray,
    i_c: np.ndarray,
    v_diff: np.ndarray,
    with_offset: bool = False,
) -> Dict[str, Any]:
    """Fit 1-RC parameters to v_diff = V_obs - U_init(z) via grid-init + analytic-Jacobian TRF."""
    n = int(v_diff.size)
    if n < 6 or float(np.max(np.abs(i_c))) < 1e-4:
        return {"ok": False}

    best_x0: Optional[np.ndarray] = None
    best_sse = float("inf")
    ones = np.ones(n, dtype=np.float64)

    for tau0 in TAU_INIT_GRID:
        up0, _ = _sim_1rc_unit(dt, i_c, tau0)
        A = np.column_stack([i_c, up0, ones]) if with_offset else np.column_stack([i_c, up0])
        try:
            beta, _, _, _ = np.linalg.lstsq(A, v_diff, rcond=None)
        except np.linalg.LinAlgError:
            continue
        r0_c = float(np.clip(beta[0], 0.0011, 0.499))
        rp_c = float(np.clip(beta[1], 0.0011, 0.499))
        if with_offset:
            b0_c = float(np.clip(beta[2], -0.149, 0.149))
            pred = r0_c * i_c + rp_c * up0 + b0_c
            cand = np.array([r0_c, rp_c, tau0, b0_c], dtype=np.float64)
        else:
            pred = r0_c * i_c + rp_c * up0
            cand = np.array([r0_c, rp_c, tau0], dtype=np.float64)
        sse = float(np.sum((pred - v_diff) ** 2))
        if math.isfinite(sse) and sse < best_sse:
            best_sse = sse
            best_x0 = cand

    if best_x0 is None:
        best_x0 = (
            np.array([0.03, 0.03, 50.0, 0.0], dtype=np.float64)
            if with_offset
            else np.array([0.03, 0.03, 50.0], dtype=np.float64)
        )

    cache: Dict[str, Any] = {"tau": None, "up": None, "du": None}

    def _eval_unit(tau: float) -> Tuple[np.ndarray, np.ndarray]:
        if cache["tau"] != tau:
            up_val, du_val = _sim_1rc_unit(dt, i_c, tau)
            cache["tau"] = tau
            cache["up"] = up_val
            cache["du"] = du_val
        return cache["up"], cache["du"]

    if with_offset:
        def res_fn(x: np.ndarray) -> np.ndarray:
            up_v, _ = _eval_unit(float(x[2]))
            return x[0] * i_c + x[1] * up_v + x[3] - v_diff

        def jac_fn(x: np.ndarray) -> np.ndarray:
            up_v, du_v = _eval_unit(float(x[2]))
            return np.column_stack([i_c, up_v, x[1] * du_v, ones])

        lo, hi = BOUNDS_OFF_LO, BOUNDS_OFF_HI
    else:
        def res_fn(x: np.ndarray) -> np.ndarray:
            up_v, _ = _eval_unit(float(x[2]))
            return x[0] * i_c + x[1] * up_v - v_diff

        def jac_fn(x: np.ndarray) -> np.ndarray:
            up_v, du_v = _eval_unit(float(x[2]))
            return np.column_stack([i_c, up_v, x[1] * du_v])

        lo, hi = BOUNDS_LO, BOUNDS_HI

    opt = least_squares(
        res_fn,
        best_x0,
        jac=jac_fn,
        bounds=(lo, hi),
        method="trf",
        ftol=1e-6,
        xtol=1e-6,
        gtol=1e-6,
        max_nfev=60,
    )
    x = opt.x
    r0 = float(x[0])
    rp = float(x[1])
    tau = float(x[2])
    b0 = float(x[3]) if with_offset else 0.0
    r_tot = r0 + rp
    rmse_mv = float(np.sqrt(np.mean(opt.fun ** 2)) * 1000.0)
    up_fin, _ = _sim_1rc_unit(dt, i_c, tau)
    v_diff_hat = r0 * i_c + rp * up_fin + b0

    return {
        "ok": True,
        "R0": r0,
        "Rp": rp,
        "Rtot": r_tot,
        "tau": tau,
        "b0": b0,
        "rmse_mv": rmse_mv,
        "n_pts": n,
        "v_diff_hat": v_diff_hat,
        "hit_R0_lo": bool(r0 <= 0.001 + 1e-4),
        "hit_R0_hi": bool(r0 >= 0.500 - 1e-4),
        "hit_Rp_lo": bool(rp <= 0.001 + 1e-4),
        "hit_Rp_hi": bool(rp >= 0.500 - 1e-4),
        "hit_tau_lo": bool(tau <= 5.0 + 0.5),
        "hit_tau_hi": bool(tau >= 600.0 - 0.5),
    }


def _interp_branch_to_zgrid(parsed: Dict[str, Any], br: int, nom_q: float) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate V(z) and |i_c(z)| onto uniform 50-pt SoC grid z in [0, 1] (0=discharged, 1=charged)."""
    q_cum = parsed["q_cum"]
    q_span = max(float(q_cum[-1] - q_cum[0]), 1e-12)
    z_raw = (q_cum - q_cum[0]) / q_span
    if br == 1:
        # Discharge proceeds from high SoC (z=1) to low SoC (z=0)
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
    z_u = z_s[keep]
    v_u = v_s[keep]
    i_u = i_abs_s[keep]
    if z_u.size < 2:
        v_const = float(np.median(v_s))
        i_const = float(np.median(i_abs_s))
        return np.full_like(Z_GRID, v_const), np.full_like(Z_GRID, i_const)

    v_grid = np.interp(Z_GRID, z_u, v_u)
    i_grid = np.interp(Z_GRID, z_u, i_u)
    return v_grid, i_grid


def _build_u_init_1to3(
    parsed_1to3_chg: List[Optional[Dict[str, Any]]],
    parsed_1to3_dis: List[Optional[Dict[str, Any]]],
    nom_q: float,
) -> Dict[str, Any]:
    """Strictly causal U_init(z) from cycles 1..3 ONLY via rate-weighted cancellation."""
    vc_list: List[np.ndarray] = []
    ic_list: List[np.ndarray] = []
    vd_list: List[np.ndarray] = []
    id_list: List[np.ndarray] = []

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

    has_c = len(vc_list) > 0
    has_d = len(vd_list) > 0
    v_chg = np.median(np.stack(vc_list, axis=0), axis=0) if has_c else None
    i_chg = np.median(np.stack(ic_list, axis=0), axis=0) if has_c else None
    v_dis = np.median(np.stack(vd_list, axis=0), axis=0) if has_d else None
    i_dis = np.median(np.stack(id_list, axis=0), axis=0) if has_d else None

    if has_c and has_d:
        denom = i_chg + i_dis
        u_init = np.where(
            denom > 1e-4,
            (i_dis * v_chg + i_chg * v_dis) / np.maximum(denom, 1e-12),
            0.5 * (v_chg + v_dis),
        )
        status = "dual_branch_ok"
        polarity_frac = float(np.mean(v_chg >= (v_dis - 0.005)))
    elif has_d:
        u_init = v_dis.copy()
        status = "fallback_dis_only"
        polarity_frac = float("nan")
    elif has_c:
        u_init = v_chg.copy()
        status = "fallback_chg_only"
        polarity_frac = float("nan")
    else:
        return {"status": "missing", "u_init": None}

    diffs = np.diff(u_init)
    mono_strict = bool(np.all(diffs >= 0.0))
    mono_5mv = bool(np.all(diffs >= -0.005))
    pos_step_frac = float(np.mean(diffs >= 0.0))
    v_sane = bool((np.min(u_init) >= 1.5) and (np.max(u_init) <= 4.6) and ((u_init[-1] - u_init[0]) > 0.2))

    return {
        "status": status,
        "u_init": u_init,
        "v_chg": v_chg,
        "v_dis": v_dis,
        "mono_strict": mono_strict,
        "mono_5mv": mono_5mv,
        "pos_step_frac": pos_step_frac,
        "v_sane": v_sane,
        "polarity_frac": polarity_frac,
    }


def _resample_branch_inflection(
    parsed: Dict[str, Any],
    br: int,
    nom_q: float,
    n_target: int = 64,
) -> Dict[str, np.ndarray]:
    """Sample ~64 points per branch, preserving current inflection points + uniform SoC coverage."""
    v_b = parsed["v_b"]
    i_c = parsed["i_b"] / nom_q
    q_cum = parsed["q_cum"]
    t_rel = parsed["t_rel"]
    orig_idx = parsed["orig_idx"]
    n = int(v_b.size)
    q_span = max(float(q_cum[-1] - q_cum[0]), 1e-12)
    z = (q_cum - q_cum[0]) / q_span
    if br == 1:
        z = 1.0 - z

    if n <= n_target:
        sel = np.arange(n, dtype=np.int64)
    else:
        anchors = {0, n - 1}
        di = np.abs(np.diff(i_c))
        step_idx = np.flatnonzero(di > 0.05)
        if step_idx.size > 12:
            top = step_idx[np.argsort(di[step_idx])[-12:]]
            step_idx = np.sort(top)
        for idx0 in step_idx:
            anchors.add(int(idx0))
            anchors.add(min(int(idx0) + 1, n - 1))
        need = max(n_target - len(anchors), 0)
        if need > 0:
            grid_pos = np.unique(np.round(np.linspace(0, n - 1, need + 2)).astype(np.int64))
            for g in grid_pos:
                anchors.add(int(g))
        sel = np.array(sorted(anchors), dtype=np.int64)
        if sel.size > n_target:
            # Subsample deterministically while keeping exact endpoints and step anchors
            keep_set = {0, n - 1}
            for idx0 in step_idx:
                keep_set.add(int(idx0))
                keep_set.add(min(int(idx0) + 1, n - 1))
            rest = np.array([x for x in sel if x not in keep_set], dtype=np.int64)
            rem = max(n_target - len(keep_set), 0)
            if rem > 0 and rest.size > 0:
                take = rest[np.round(np.linspace(0, rest.size - 1, min(rem, rest.size))).astype(np.int64)]
                sel = np.array(sorted(keep_set | set(take.tolist())), dtype=np.int64)
            else:
                sel = np.array(sorted(keep_set), dtype=np.int64)

    return {
        "orig_idx": orig_idx[sel],
        "t_rel": t_rel[sel],
        "v": v_b[sel],
        "i_c": i_c[sel],
        "z": z[sel],
        "t_fallback": np.full(sel.size, bool(parsed["t_fallback"]), dtype=bool),
        "branch_id": np.full(sel.size, br, dtype=np.int32),
    }


def _assemble_cycle_waveform(
    cyc: Dict[str, Any],
    p_chg: Optional[Dict[str, Any]],
    p_dis: Optional[Dict[str, Any]],
    u_init: np.ndarray,
    nom_q: float,
) -> Optional[Dict[str, Any]]:
    """Assemble chronological cycle waveform (~128 pts) with rest segment if observed, aligned to U_init(z)."""
    segs: List[Dict[str, np.ndarray]] = []
    if p_chg is not None and p_dis is not None:
        s_chg = _resample_branch_inflection(p_chg, br=0, nom_q=nom_q, n_target=64)
        s_dis = _resample_branch_inflection(p_dis, br=1, nom_q=nom_q, n_target=64)
        chg_first = int(s_chg["orig_idx"][0]) < int(s_dis["orig_idx"][0])
        first_s, second_s = (s_chg, s_dis) if chg_first else (s_dis, s_chg)
        segs.append(first_s)

        # Check for genuine rest samples strictly between the two branches in raw indices
        idx_lo = int(first_s["orig_idx"][-1])
        idx_hi = int(second_s["orig_idx"][0])
        v_raw = np.asarray(cyc.get("voltage_in_V", []), dtype=np.float64)
        i_raw = np.asarray(cyc.get("current_in_A", []), dtype=np.float64)
        t_raw = np.asarray(cyc.get("time_in_s", []), dtype=np.float64)
        n_pts = int(v_raw.size)
        if (
            idx_hi - idx_lo > 2
            and i_raw.size == n_pts
            and t_raw.size == n_pts
            and np.all(np.isfinite(t_raw[[idx_lo, idx_hi]]))
        ):
            r_sl = np.arange(idx_lo + 1, idx_hi, dtype=np.int64)
            i_rc = i_raw[r_sl] / nom_q
            ok_r = np.isfinite(v_raw[r_sl]) & np.isfinite(i_rc) & np.isfinite(t_raw[r_sl]) & (np.abs(i_rc) < 0.02)
            r_idx = r_sl[ok_r]
            if r_idx.size >= 2:
                if r_idx.size > 12:
                    pick = np.unique(np.round(np.linspace(0, r_idx.size - 1, 12)).astype(np.int64))
                    r_idx = r_idx[pick]
                segs.append({
                    "orig_idx": r_idx,
                    "t_rel": t_raw[r_idx],  # raw absolute/cycle time used below if continuous
                    "v": v_raw[r_idx],
                    "i_c": i_raw[r_idx] / nom_q,
                    "z": np.full(r_idx.size, float(first_s["z"][-1]), dtype=np.float64),
                    "t_fallback": np.zeros(r_idx.size, dtype=bool),
                    "branch_id": np.full(r_idx.size, 2, dtype=np.int32),
                    "is_rest_raw_t": np.ones(r_idx.size, dtype=bool),
                })
        segs.append(second_s)
    elif p_dis is not None:
        segs.append(_resample_branch_inflection(p_dis, br=1, nom_q=nom_q, n_target=64))
    elif p_chg is not None:
        segs.append(_resample_branch_inflection(p_chg, br=0, nom_q=nom_q, n_target=64))
    else:
        return None

    # Use raw time_in_s at orig_idx whenever finite and mostly monotone so inter-branch dt is real!
    t_arr = np.asarray(cyc.get("time_in_s", []), dtype=np.float64)
    v_all = np.concatenate([s["v"] for s in segs])
    i_all = np.concatenate([s["i_c"] for s in segs])
    z_all = np.concatenate([s["z"] for s in segs])
    idx_all = np.concatenate([s["orig_idx"] for s in segs])
    br_all = np.concatenate([s["branch_id"] for s in segs])
    tfb_all = np.concatenate([s["t_fallback"] for s in segs])

    use_raw_t = (t_arr.size == len(cyc.get("voltage_in_V", []))) and np.all(np.isfinite(t_arr[idx_all])) and (not np.any(tfb_all))
    dt = np.zeros(v_all.size, dtype=np.float64)
    timer_reset = False
    if use_raw_t:
        t_seq = t_arr[idx_all]
        for k in range(1, t_seq.size):
            d = float(t_seq[k] - t_seq[k - 1])
            if d < -1.0:
                # Cycle segment timer reset between branches: allow polarization to relax
                timer_reset = True
                dt[k] = 3600.0 if br_all[k] != br_all[k - 1] else 0.0
            else:
                dt[k] = min(max(d, 0.0), 7200.0)
        t_plot = np.cumsum(dt)
    else:
        dt[1:] = 1.0
        t_plot = np.arange(v_all.size, dtype=np.float64)

    u_obs = np.interp(z_all, Z_GRID, u_init)
    v_diff = v_all - u_obs
    return {
        "t_plot": t_plot,
        "dt": dt,
        "i_c": i_all,
        "v_obs": v_all,
        "u_obs": u_obs,
        "v_diff": v_diff,
        "z": z_all,
        "time_valid": bool(use_raw_t),
        "timer_reset": bool(timer_reset),
        "has_both": bool((p_chg is not None) and (p_dis is not None)),
    }


def _inspect_cycle_readiness(
    cyc: Dict[str, Any],
    p_chg: Optional[Dict[str, Any]],
    p_dis: Optional[Dict[str, Any]],
    nom_q: float,
) -> Dict[str, Any]:
    """Collect Check 1 cycle-level physics & excitation telemetry."""
    v = np.asarray(cyc.get("voltage_in_V", []), dtype=np.float64)
    cur = np.asarray(cyc.get("current_in_A", []), dtype=np.float64)
    t_arr = np.asarray(cyc.get("time_in_s", []), dtype=np.float64)
    n_pts = int(v.size)

    # Time validity and positive sampling intervals
    time_valid = False
    dt_pos = np.empty(0, dtype=np.float64)
    if t_arr.size == n_pts and n_pts >= 2:
        t_fin = t_arr[np.isfinite(t_arr)]
        if t_fin.size >= 2:
            diffs = np.diff(t_fin)
            pos = diffs[(diffs > 0.0) & (diffs <= 36000.0)]
            if pos.size > 0:
                time_valid = True
                dt_pos = pos

    # Current richness and sign checks
    has_cur = cur.size == n_pts and n_pts >= 2 and np.any(np.isfinite(cur))
    has_cccv = False
    has_multistep = False
    has_rest = False
    chg_med_c = float("nan")
    dis_med_c = float("nan")
    chg_sign_ok = float("nan")
    dis_sign_ok = float("nan")

    if p_chg is not None:
        ic_pos = p_chg["i_b"] / nom_q
        chg_sign_ok = float(np.mean(ic_pos > 0.0))
        act_c = ic_pos[ic_pos > 0.01]
        if act_c.size > 0:
            chg_med_c = float(np.median(act_c))
        if p_chg.get("cv_frac", 0.0) > 0.005:
            has_cccv = True
        else:
            vc = p_chg["v_b"]
            if vc.size >= 4 and act_c.size >= 3:
                vmax = float(np.max(vc))
                cc_c = ic_pos[(vc < vmax - 0.05) & (ic_pos > 0.01)]
                i_ref = float(np.median(cc_c)) if cc_c.size >= 3 else float(np.percentile(act_c, 75))
                if int(np.sum((vc >= vmax - 0.02) & (ic_pos > 0.005) & (ic_pos < 0.8 * i_ref))) >= 2:
                    has_cccv = True
        # Check multistep within active charging (exclude CV taper)
        if act_c.size >= 4:
            if has_cccv:
                vmax = float(np.max(p_chg["v_b"]))
                cc_only = ic_pos[(p_chg["v_b"] < vmax - 0.03) & (ic_pos > 0.02)]
            else:
                cc_only = ic_pos[ic_pos > 0.02]
            if cc_only.size >= 3 and np.any(np.abs(np.diff(cc_only)) > 0.1):
                has_multistep = True

    if p_dis is not None:
        ic_dis = p_dis["i_b"] / nom_q
        dis_sign_ok = float(np.mean(ic_dis < 0.0))
        act_d = ic_dis[ic_dis < -0.01]
        if act_d.size > 0:
            dis_med_c = float(np.median(act_d))
        dis_only = ic_dis[ic_dis < -0.02]
        if dis_only.size >= 3 and np.any(np.abs(np.diff(dis_only)) > 0.1):
            has_multistep = True

    if has_cur:
        fin_i = np.isfinite(cur) & (np.abs(cur) <= 500.0)
        ic_full = cur[fin_i] / nom_q
        rest_mask = np.abs(ic_full) < 0.02
        if int(np.sum(rest_mask)) >= 2:
            if time_valid and t_arr.size == n_pts:
                # Check if at least 2 consecutive rest points exist or rest span >= 10s
                idx_r = np.flatnonzero(np.isfinite(cur) & (np.abs(cur / nom_q) < 0.02) & np.isfinite(t_arr))
                if idx_r.size >= 2:
                    # Any adjacent rest pair spanning >= 1s or >= 2 contiguous samples
                    if np.any(np.diff(idx_r) == 1) or float(np.max(t_arr[idx_r]) - np.min(t_arr[idx_r])) >= 10.0:
                        has_rest = True
            else:
                has_rest = True

    has_rich = has_cccv or has_multistep or has_rest
    is_pure_cc = has_cur and (not has_rich) and ((p_chg is not None) or (p_dis is not None))

    return {
        "valid_chg": p_chg is not None,
        "valid_dis": p_dis is not None,
        "valid_both": (p_chg is not None) and (p_dis is not None),
        "time_valid": time_valid,
        "dt_pos": dt_pos,
        "has_cur": has_cur,
        "has_cccv": has_cccv,
        "has_multistep": has_multistep,
        "has_rest": has_rest,
        "has_rich": has_rich,
        "is_pure_cc": is_pure_cc,
        "chg_med_c": chg_med_c,
        "dis_med_c": dis_med_c,
        "chg_sign_ok": chg_sign_ok,
        "dis_sign_ok": dis_sign_ok,
    }


def _worker_process_cell(task: Dict[str, Any]) -> Dict[str, Any]:
    cell_idx = int(task["cell_idx"])
    fn = str(task["file_name"])
    ds = str(task["dataset"])
    pkl_path = str(task["pkl_path"])
    nom_q = float(task["nom_q"])
    fit_full_100 = bool(task["fit_full_100"])
    need_snapshot = bool(task["need_snapshot"])

    with open(pkl_path, "rb") as f:
        obj = pickle.load(f)
    cycles = obj.get("cycle_data", [])

    cyc_map: Dict[int, Dict[str, Any]] = {}
    for cyc in cycles:
        cn_raw = cyc.get("cycle_number")
        if cn_raw is None:
            continue
        cn = int(cn_raw)
        if 1 <= cn <= 100 and cn not in cyc_map:
            cyc_map[cn] = cyc

    parsed_chg: Dict[int, Optional[Dict[str, Any]]] = {}
    parsed_dis: Dict[int, Optional[Dict[str, Any]]] = {}
    cyc_stats: List[Dict[str, Any]] = []

    for cn in sorted(cyc_map.keys()):
        c_obj = cyc_map[cn]
        pc = _parse_cycle_branch_q2(c_obj, br=0, nom_q=nom_q)
        pd = _parse_cycle_branch_q2(c_obj, br=1, nom_q=nom_q)
        # Preserve cv_frac telemetry if charge parsed
        if pc is not None:
            v_b = pc["v_b"]
            i_b = pc["i_b"]
            if np.any(i_b > 1e-4):
                v_max_c = float(np.max(v_b))
                cc_cand = i_b[(v_b < v_max_c - 0.05) & (i_b > 1e-4)]
                i_cc_med = (
                    float(np.median(cc_cand))
                    if cc_cand.size >= 3
                    else float(np.percentile(i_b[i_b > 1e-4], 75))
                )
                cv_pts = (v_b >= v_max_c - 0.015) & (i_b < 0.8 * i_cc_med) & (i_b > 1e-4)
                dq_steps = np.diff(pc["q_cum"])
                cv_q = float(np.sum(dq_steps[cv_pts[1:]]))
                pc["cv_frac"] = cv_q / max(pc["q_tot"], 1e-12)
        parsed_chg[cn] = pc
        parsed_dis[cn] = pd
        st = _inspect_cycle_readiness(c_obj, pc, pd, nom_q=nom_q)
        st["cn"] = cn
        cyc_stats.append(st)

    # Check 2: strictly causal U_init(z) from c in {1, 2, 3}
    ocv = _build_u_init_1to3(
        [parsed_chg.get(c) for c in (1, 2, 3)],
        [parsed_dis.get(c) for c in (1, 2, 3)],
        nom_q=nom_q,
    )

    milestone_rows: List[Dict[str, Any]] = []
    traj_rows: List[Dict[str, Any]] = []
    snapshot: Optional[Dict[str, Any]] = None

    if ocv["status"] != "missing":
        u_init = ocv["u_init"]
        valid_cns = [
            cn for cn in sorted(cyc_map.keys())
            if (parsed_chg.get(cn) is not None) or (parsed_dis.get(cn) is not None)
        ]

        # Fit milestone cycles {3, 25, 50, 75, 100} (exact match, else nearest within +-2)
        fitted_cache: Dict[int, Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = {}
        for m_target in MILESTONES:
            cand_cn: Optional[int] = None
            if m_target in valid_cns:
                cand_cn = m_target
            else:
                near = [c for c in valid_cns if abs(c - m_target) <= 2]
                if near:
                    cand_cn = min(near, key=lambda c: (abs(c - m_target), c))

            row_base = {
                "cell_idx": cell_idx,
                "file_name": fn,
                "dataset": ds,
                "aging_condition_id": int(task["aging_condition_id"]),
                "eol_cycle_number": int(task["eol_cycle_number"]),
                "right_censored": bool(task["right_censored"]),
                "nom_q_ah": nom_q,
                "ocv_status": ocv["status"],
                "milestone_target": m_target,
                "actual_cycle": cand_cn if cand_cn is not None else -1,
            }

            if cand_cn is None:
                row_base.update({"fit_ok_fixed": False, "fit_ok_off": False})
                milestone_rows.append(row_base)
                continue

            if cand_cn not in fitted_cache:
                wf = _assemble_cycle_waveform(cyc_map[cand_cn], parsed_chg[cand_cn], parsed_dis[cand_cn], u_init, nom_q)
                if wf is None:
                    fitted_cache[cand_cn] = ({"ok": False}, {"ok": False}, {})
                else:
                    res_fix = fit_1rc_waveform(wf["dt"], wf["i_c"], wf["v_diff"], with_offset=False)
                    res_off = fit_1rc_waveform(wf["dt"], wf["i_c"], wf["v_diff"], with_offset=True)
                    fitted_cache[cand_cn] = (res_fix, res_off, wf)

            res_fix, res_off, wf = fitted_cache[cand_cn]
            if res_fix.get("ok"):
                row_base.update({
                    "fit_ok_fixed": True,
                    "n_pts": res_fix["n_pts"],
                    "time_valid": wf["time_valid"],
                    "has_both_branches": wf["has_both"],
                    "R0_fix": res_fix["R0"],
                    "Rp_fix": res_fix["Rp"],
                    "Rtot_fix": res_fix["Rtot"],
                    "tau_fix": res_fix["tau"],
                    "rmse_mv_fix": res_fix["rmse_mv"],
                    "hit_R0_lo_fix": res_fix["hit_R0_lo"],
                    "hit_R0_hi_fix": res_fix["hit_R0_hi"],
                    "hit_Rp_lo_fix": res_fix["hit_Rp_lo"],
                    "hit_Rp_hi_fix": res_fix["hit_Rp_hi"],
                    "hit_tau_lo_fix": res_fix["hit_tau_lo"],
                    "hit_tau_hi_fix": res_fix["hit_tau_hi"],
                })
            else:
                row_base["fit_ok_fixed"] = False

            if res_off.get("ok"):
                row_base.update({
                    "fit_ok_off": True,
                    "R0_off": res_off["R0"],
                    "Rp_off": res_off["Rp"],
                    "Rtot_off": res_off["Rtot"],
                    "tau_off": res_off["tau"],
                    "b0_off": res_off["b0"],
                    "rmse_mv_off": res_off["rmse_mv"],
                    "hit_R0_lo_off": res_off["hit_R0_lo"],
                    "hit_R0_hi_off": res_off["hit_R0_hi"],
                    "hit_Rp_lo_off": res_off["hit_Rp_lo"],
                    "hit_Rp_hi_off": res_off["hit_Rp_hi"],
                    "hit_tau_lo_off": res_off["hit_tau_lo"],
                    "hit_tau_hi_off": res_off["hit_tau_hi"],
                })
            else:
                row_base["fit_ok_off"] = False

            milestone_rows.append(row_base)

        # Save c=50 (or nearest milestone) snapshot for fig1
        if need_snapshot:
            snap_cn = None
            for pref_c in (50, 25, 75, 100, 3):
                if pref_c in fitted_cache and fitted_cache[pref_c][0].get("ok"):
                    snap_cn = pref_c
                    break
            if snap_cn is None and fitted_cache:
                for k_cn, val_tup in fitted_cache.items():
                    if val_tup[0].get("ok"):
                        snap_cn = k_cn
                        break
            if snap_cn is not None:
                rf, ro, wf_s = fitted_cache[snap_cn]
                snapshot = {
                    "dataset": ds,
                    "file_name": fn,
                    "ocv_status": ocv["status"],
                    "u_init": ocv["u_init"].astype(np.float32),
                    "v_chg": ocv["v_chg"].astype(np.float32) if ocv["v_chg"] is not None else None,
                    "v_dis": ocv["v_dis"].astype(np.float32) if ocv["v_dis"] is not None else None,
                    "cycle_number": snap_cn,
                    "t_plot": wf_s["t_plot"].astype(np.float32),
                    "v_obs": wf_s["v_obs"].astype(np.float32),
                    "v_hat_fix": (wf_s["u_obs"] + rf["v_diff_hat"]).astype(np.float32),
                    "v_hat_off": (wf_s["u_obs"] + ro["v_diff_hat"]).astype(np.float32) if ro.get("ok") else None,
                    "i_c": wf_s["i_c"].astype(np.float32),
                    "R0_fix": rf["R0"],
                    "Rp_fix": rf["Rp"],
                    "tau_fix": rf["tau"],
                    "rmse_mv_fix": rf["rmse_mv"],
                    "rmse_mv_off": ro.get("rmse_mv", float("nan")),
                }

        # Part 3.2: Full c=1..100 trajectories on selected representative cells
        if fit_full_100:
            soh_arr = np.asarray(task["soh_100"], dtype=np.float64)
            soh_val = np.asarray(task["soh_valid_100"], dtype=bool)
            for cn in valid_cns:
                if cn in fitted_cache:
                    rf, ro, wf_c = fitted_cache[cn]
                else:
                    wf_c = _assemble_cycle_waveform(cyc_map[cn], parsed_chg[cn], parsed_dis[cn], u_init, nom_q)
                    if wf_c is None:
                        continue
                    rf = fit_1rc_waveform(wf_c["dt"], wf_c["i_c"], wf_c["v_diff"], with_offset=False)
                    ro = fit_1rc_waveform(wf_c["dt"], wf_c["i_c"], wf_c["v_diff"], with_offset=True)
                if not rf.get("ok"):
                    continue
                soh_c = float(soh_arr[cn - 1]) if soh_val[cn - 1] else float("nan")
                traj_rows.append({
                    "cell_idx": cell_idx,
                    "file_name": fn,
                    "dataset": ds,
                    "aging_condition_id": int(task["aging_condition_id"]),
                    "eol_cycle_number": int(task["eol_cycle_number"]),
                    "right_censored": bool(task["right_censored"]),
                    "ocv_status": ocv["status"],
                    "cycle_number": cn,
                    "soh_v10": soh_c,
                    "time_valid": wf_c["time_valid"],
                    "has_both_branches": wf_c["has_both"],
                    "R0_fix": rf["R0"],
                    "Rp_fix": rf["Rp"],
                    "Rtot_fix": rf["Rtot"],
                    "tau_fix": rf["tau"],
                    "rmse_mv_fix": rf["rmse_mv"],
                    "R0_off": ro.get("R0", float("nan")),
                    "Rp_off": ro.get("Rp", float("nan")),
                    "Rtot_off": ro.get("Rtot", float("nan")),
                    "tau_off": ro.get("tau", float("nan")),
                    "b0_off": ro.get("b0", float("nan")),
                    "rmse_mv_off": ro.get("rmse_mv", float("nan")),
                })

    # Compact dt stats (keep up to 2000 samples per cell if very dense, exact quantiles preserved)
    dt_arrays = [s["dt_pos"] for s in cyc_stats if s["dt_pos"].size > 0]
    if dt_arrays:
        dt_cat = np.concatenate(dt_arrays)
        if dt_cat.size > 4000:
            rng = np.random.default_rng(cell_idx + 7)
            dt_cat = dt_cat[rng.choice(dt_cat.size, size=4000, replace=False)]
    else:
        dt_cat = np.empty(0, dtype=np.float64)

    return {
        "cell_idx": cell_idx,
        "file_name": fn,
        "dataset": ds,
        "n_obs_le100": len(cyc_map),
        "cyc_summary": {
            "n_chg": sum(1 for s in cyc_stats if s["valid_chg"]),
            "n_dis": sum(1 for s in cyc_stats if s["valid_dis"]),
            "n_both": sum(1 for s in cyc_stats if s["valid_both"]),
            "n_time": sum(1 for s in cyc_stats if s["time_valid"]),
            "n_cur": sum(1 for s in cyc_stats if s["has_cur"]),
            "n_cccv": sum(1 for s in cyc_stats if s["has_cccv"]),
            "n_multistep": sum(1 for s in cyc_stats if s["has_multistep"]),
            "n_rest": sum(1 for s in cyc_stats if s["has_rest"]),
            "n_rich": sum(1 for s in cyc_stats if s["has_rich"]),
            "n_pure_cc": sum(1 for s in cyc_stats if s["is_pure_cc"]),
            "chg_med_cs": [s["chg_med_c"] for s in cyc_stats if math.isfinite(s["chg_med_c"])],
            "dis_med_cs": [s["dis_med_c"] for s in cyc_stats if math.isfinite(s["dis_med_c"])],
            "chg_sign_oks": [s["chg_sign_ok"] for s in cyc_stats if math.isfinite(s["chg_sign_ok"])],
            "dis_sign_oks": [s["dis_sign_ok"] for s in cyc_stats if math.isfinite(s["dis_sign_ok"])],
            "dt_sample": dt_cat,
        },
        "ocv_meta": {
            "status": ocv["status"],
            "mono_strict": ocv.get("mono_strict", False),
            "mono_5mv": ocv.get("mono_5mv", False),
            "pos_step_frac": ocv.get("pos_step_frac", float("nan")),
            "v_sane": ocv.get("v_sane", False),
            "polarity_frac": ocv.get("polarity_frac", float("nan")),
            "u_min": float(np.min(ocv["u_init"])) if ocv["u_init"] is not None else float("nan"),
            "u_max": float(np.max(ocv["u_init"])) if ocv["u_init"] is not None else float("nan"),
        },
        "milestone_rows": milestone_rows,
        "traj_rows": traj_rows,
        "snapshot": snapshot,
    }


def _select_sample30_and_snapshots(
    fnames: List[str],
    dss: List[str],
    eols: np.ndarray,
    rc_flags: np.ndarray,
    soh_valid_100: np.ndarray,
) -> Tuple[set, Dict[str, str], Dict[str, List[Tuple[str, str, int]]]]:
    """Deterministically pick ~30 representative Train_578 cells (all 4 fig10 pairs + 10 datasets Short/Mid/Long)."""
    fname_to_idx = {fn: i for i, fn in enumerate(fnames)}

    # Load Phase D1 representative selection for exact consistency on fig09/fig10
    fig10_pairs: List[Tuple[str, str, str]] = [
        ("MATR (c=15)", "MATR_b4c16.pkl", "MATR_b4c31.pkl"),
        ("Tongji (c=130)", "Tongji2_CY25-05_1--13.pkl", "Tongji2_CY25-05_1--12.pkl"),
        ("RWTH (c=124)", "RWTH_024.pkl", "RWTH_038.pkl"),
        ("ISU_ILCC (c=260)", "ISU-ILCC_G21C2.pkl", "ISU-ILCC_G21C3.pkl"),
    ]
    preferred_sml: Dict[str, List[Tuple[str, str]]] = {
        "MATR": [("Short", "MATR_b2c44.pkl"), ("Mid", "MATR_b2c36.pkl"), ("Long", "MATR_b4c29.pkl")],
        "Stanford_2": [
            ("Short", "Stanford_Nova_Regular_149.pkl"),
            ("Mid", "Stanford_Nova_Regular_137.pkl"),
            ("Long", "Stanford_Nova_Regular_301.pkl"),
        ],
        "ISU_ILCC": [("Short", "ISU-ILCC_G60C4.pkl"), ("Mid", "ISU-ILCC_G25C1.pkl"), ("Long", "ISU-ILCC_G40C4.pkl")],
    }

    selected: set = set()
    for _, f_long, f_short in fig10_pairs:
        assert f_long in fname_to_idx and f_short in fname_to_idx, f"Missing fig10 pair in Train_578: {f_long}, {f_short}"
        selected.add(f_long)
        selected.add(f_short)

    ds_sml: Dict[str, List[Tuple[str, str, int]]] = {}
    for ds in sorted(set(dss)):
        if ds in preferred_sml:
            lst = []
            for lbl, fn in preferred_sml[ds]:
                assert fn in fname_to_idx
                selected.add(fn)
                lst.append((lbl, fn, int(eols[fname_to_idx[fn]])))
            ds_sml[ds] = lst
            continue

        idxs = [i for i, d in enumerate(dss) if d == ds and int(np.sum(soh_valid_100[i])) >= 50]
        if not idxs:
            idxs = [i for i, d in enumerate(dss) if d == ds]
        idxs_sorted = sorted(idxs, key=lambda i: (int(rc_flags[i]), int(eols[i]), fnames[i]))
        # Prefer True-EOL when available
        true_idxs = [i for i in idxs_sorted if not rc_flags[i]]
        pool = true_idxs if len(true_idxs) >= 3 else idxs_sorted
        if len(pool) == 2:
            picks = [("Short", pool[0]), ("Long", pool[-1])]
        elif len(pool) >= 3:
            p15 = max(0, int(round(0.15 * (len(pool) - 1))))
            p50 = int(round(0.50 * (len(pool) - 1)))
            p85 = min(len(pool) - 1, int(round(0.85 * (len(pool) - 1))))
            if p50 == p15:
                p50 = min(p15 + 1, len(pool) - 1)
            if p85 == p50:
                p85 = min(p50 + 1, len(pool) - 1)
            picks = [("Short", pool[p15]), ("Mid", pool[p50]), ("Long", pool[p85])]
        else:
            picks = [("Single", pool[0])]
        lst = []
        for lbl, i in picks:
            selected.add(fnames[i])
            lst.append((lbl, fnames[i], int(eols[i])))
        ds_sml[ds] = lst

    # 6 typical datasets for fig1 snapshots (pick the Mid cell of each)
    fig1_ds = ["MATR", "Stanford_2", "Tongji", "RWTH", "ISU_ILCC", "CALCE"]
    snap_fn_map: Dict[str, str] = {}
    for ds in fig1_ds:
        cands = ds_sml[ds]
        mid_fn = cands[len(cands) // 2][1]
        snap_fn_map[ds] = mid_fn

    return selected, snap_fn_map, ds_sml


def _build_check1_table(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ds_list = sorted(set(r["dataset"] for r in results)) + ["ALL"]
    rows: List[Dict[str, Any]] = []
    for ds in ds_list:
        sub = results if ds == "ALL" else [r for r in results if r["dataset"] == ds]
        n_cells = len(sub)
        n_nom = n_cells * 100
        n_obs = sum(int(r["n_obs_le100"]) for r in sub)
        n_chg = sum(int(r["cyc_summary"]["n_chg"]) for r in sub)
        n_dis = sum(int(r["cyc_summary"]["n_dis"]) for r in sub)
        n_both = sum(int(r["cyc_summary"]["n_both"]) for r in sub)
        n_time = sum(int(r["cyc_summary"]["n_time"]) for r in sub)
        n_cur = sum(int(r["cyc_summary"]["n_cur"]) for r in sub)
        n_cccv = sum(int(r["cyc_summary"]["n_cccv"]) for r in sub)
        n_multi = sum(int(r["cyc_summary"]["n_multistep"]) for r in sub)
        n_rest = sum(int(r["cyc_summary"]["n_rest"]) for r in sub)
        n_rich = sum(int(r["cyc_summary"]["n_rich"]) for r in sub)
        n_pure = sum(int(r["cyc_summary"]["n_pure_cc"]) for r in sub)

        dts = [r["cyc_summary"]["dt_sample"] for r in sub if r["cyc_summary"]["dt_sample"].size > 0]
        if dts:
            dt_all = np.concatenate(dts)
            dt_p10 = float(np.percentile(dt_all, 10))
            dt_med = float(np.percentile(dt_all, 50))
            dt_p90 = float(np.percentile(dt_all, 90))
        else:
            dt_p10 = dt_med = dt_p90 = float("nan")

        chg_cs = [x for r in sub for x in r["cyc_summary"]["chg_med_cs"]]
        dis_cs = [x for r in sub for x in r["cyc_summary"]["dis_med_cs"]]
        chg_signs = [x for r in sub for x in r["cyc_summary"]["chg_sign_oks"]]
        dis_signs = [x for r in sub for x in r["cyc_summary"]["dis_sign_oks"]]

        def _pct(num: int, den: int) -> float:
            return round(100.0 * num / max(den, 1), 2)

        def _stat_c(arr: List[float]) -> Tuple[Any, Any, Any]:
            if not arr:
                return "", "", ""
            a = np.asarray(arr, dtype=np.float64)
            return round(float(np.median(a)), 3), round(float(np.min(a)), 3), round(float(np.max(a)), 3)

        c_med, c_min, c_max = _stat_c(chg_cs)
        d_med, d_min, d_max = _stat_c(dis_cs)

        rows.append({
            "dataset": ds,
            "n_cells": n_cells,
            "mean_obs_cycles_le100": round(n_obs / max(n_cells, 1), 2),
            "valid_chg_obs_pct": _pct(n_chg, n_obs),
            "valid_dis_obs_pct": _pct(n_dis, n_obs),
            "valid_both_obs_pct": _pct(n_both, n_obs),
            "valid_chg_nom100_pct": _pct(n_chg, n_nom),
            "valid_dis_nom100_pct": _pct(n_dis, n_nom),
            "valid_both_nom100_pct": _pct(n_both, n_nom),
            "time_valid_obs_pct": _pct(n_time, n_obs),
            "dt_p10_s": round(dt_p10, 3) if math.isfinite(dt_p10) else "",
            "dt_median_s": round(dt_med, 3) if math.isfinite(dt_med) else "",
            "dt_p90_s": round(dt_p90, 3) if math.isfinite(dt_p90) else "",
            "cccv_pct": _pct(n_cccv, n_cur),
            "multistep_pct": _pct(n_multi, n_cur),
            "rest_pct": _pct(n_rest, n_cur),
            "rich_excitation_pct": _pct(n_rich, n_cur),
            "pure_single_cc_pct": _pct(n_pure, n_cur),
            "chg_crate_median": c_med,
            "chg_crate_min": c_min,
            "chg_crate_max": c_max,
            "dis_crate_median": d_med,
            "dis_crate_min": d_min,
            "dis_crate_max": d_max,
            "chg_pos_sign_pct": round(float(np.mean(chg_signs) * 100.0), 2) if chg_signs else "",
            "dis_neg_sign_pct": round(float(np.mean(dis_signs) * 100.0), 2) if dis_signs else "",
        })
    return rows


def _make_figures(
    snapshots: Dict[str, Dict[str, Any]],
    traj_rows: List[Dict[str, Any]],
    ds_sml: Dict[str, List[Tuple[str, str, int]]],
    cathodes_by_ds: Dict[str, str],
) -> None:
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "figure.dpi": 180,
    })

    # ------------------------------------------------------------------
    # Fig 1: 6 datasets U_init(z) + c=50 1-RC V_hat(t) vs V_obs(t)
    # ------------------------------------------------------------------
    fig1_ds = ["MATR", "Stanford_2", "Tongji", "RWTH", "ISU_ILCC", "CALCE"]
    fig, axes = plt.subplots(len(fig1_ds), 2, figsize=(12.5, 16.5), constrained_layout=True)
    for r_idx, ds in enumerate(fig1_ds):
        ax_l, ax_r = axes[r_idx, 0], axes[r_idx, 1]
        sn = snapshots.get(ds)
        if sn is None:
            ax_l.set_title(f"{ds}: Missing")
            ax_r.set_title(f"{ds}: Missing")
            continue

        if sn["v_chg"] is not None:
            ax_l.plot(Z_GRID, sn["v_chg"], color="#d62728", ls="--", lw=1.3, label="V_chg (c=1..3)")
        if sn["v_dis"] is not None:
            ax_l.plot(Z_GRID, sn["v_dis"], color="#1f77b4", ls="--", lw=1.3, label="V_dis (c=1..3)")
        ax_l.plot(Z_GRID, sn["u_init"], color="#111111", lw=2.0, label="U_init(z)")
        chem = cathodes_by_ds.get(ds, "")
        short_fn = sn["file_name"].replace(".pkl", "")
        ax_l.set_title(f"{ds} ({chem}) | {short_fn} [{sn['ocv_status']}]")
        ax_l.set_xlabel("Normalized SoC Progress z (0=discharged, 1=charged)")
        ax_l.set_ylabel("Voltage (V)")
        ax_l.grid(True, alpha=0.3)
        ax_l.legend(loc="best", frameon=True, framealpha=0.85)

        t_m = sn["t_plot"] / 60.0
        ax_r.plot(t_m, sn["v_obs"], color="#111111", lw=1.8, label="V_obs (raw)")
        ax_r.plot(t_m, sn["v_hat_fix"], color="#ff7f0e", lw=1.5, ls="-", label=f"1-RC Fixed-OCV ({sn['rmse_mv_fix']:.1f} mV)")
        if sn["v_hat_off"] is not None:
            ax_r.plot(
                t_m,
                sn["v_hat_off"],
                color="#17becf",
                lw=1.3,
                ls="--",
                label=f"1-RC +b0 ({sn['rmse_mv_off']:.1f} mV)",
            )
        ax_r.set_title(
            f"Cycle c={sn['cycle_number']}: R0={sn['R0_fix']:.3f}, Rp={sn['Rp_fix']:.3f} V/C, tau={sn['tau_fix']:.0f}s"
        )
        ax_r.set_xlabel("Elapsed Active+Rest Time (min)")
        ax_r.set_ylabel("Terminal Voltage (V)")
        ax_r.grid(True, alpha=0.3)
        ax_r.legend(loc="best", frameon=True, framealpha=0.85)

    fig.suptitle("Phase Phy0 Fig 1: Rate-Weighted OCV Baseline U_init(z) & 1-RC Terminal Voltage Fit", fontsize=12, fontweight="bold")
    fig.savefig(OUT_DIR / "fig1_ocv_and_voltage_fit.png", dpi=180)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 2: Short/Mid/Long representative resistance growth c=1..100
    # ------------------------------------------------------------------
    by_fn: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in traj_rows:
        by_fn[row["file_name"]].append(row)
    for fn in by_fn:
        by_fn[fn].sort(key=lambda d: int(d["cycle_number"]))

    fig2_ds = ["MATR", "Stanford_2", "ISU_ILCC", "Tongji"]
    colors_sml = {"Short": "#d62728", "Mid": "#ff7f0e", "Long": "#1f77b4"}
    fig, axes = plt.subplots(len(fig2_ds), 3, figsize=(14.5, 13.0), constrained_layout=True)
    col_specs = [
        ("Rtot_fix", "Total Resistance R_tot = R0 + Rp (V/C)"),
        ("R0_fix", "Ohmic Resistance R0 (V/C)"),
        ("Rp_fix", "Polarization Resistance Rp (V/C)"),
    ]
    for r_idx, ds in enumerate(fig2_ds):
        entries = ds_sml[ds]
        for c_idx, (key, ylabel) in enumerate(col_specs):
            ax = axes[r_idx, c_idx]
            for lbl, fn, eol in entries:
                rows_f = by_fn.get(fn, [])
                if not rows_f:
                    continue
                cs = np.array([int(x["cycle_number"]) for x in rows_f], dtype=np.float64)
                ys = np.array([float(x[key]) for x in rows_f], dtype=np.float64)
                short_id = fn.replace(".pkl", "").replace(f"{ds}_", "")
                ax.plot(cs, ys, color=colors_sml.get(lbl, "#333333"), lw=1.4, label=f"{lbl}: {short_id} (EOL={eol})")
            if r_idx == 0:
                ax.set_title(ylabel)
            if c_idx == 0:
                ax.set_ylabel(f"{ds}\nR (V/C)")
            else:
                ax.set_ylabel("R (V/C)")
            if r_idx == len(fig2_ds) - 1:
                ax.set_xlabel("Cycle Number c (1..100)")
            ax.grid(True, alpha=0.3)
            if c_idx == 0:
                ax.legend(loc="best", frameon=True, framealpha=0.85)

    fig.suptitle("Phase Phy0 Fig 2: First-100-Cycle 1-RC Resistance Evolution (Short / Mid / Long Life Cells, Fixed-OCV)", fontsize=12, fontweight="bold")
    fig.savefig(OUT_DIR / "fig2_resistance_growth_curves.png", dpi=180)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 3: Phase D1 fig10 Early-Similar / Late-Divergent Pairs
    # ------------------------------------------------------------------
    pairs = [
        ("ISU_ILCC (cond 260)", "ISU-ILCC_G21C2.pkl", "ISU-ILCC_G21C3.pkl"),
        ("Tongji (cond 130)", "Tongji2_CY25-05_1--13.pkl", "Tongji2_CY25-05_1--12.pkl"),
        ("MATR (cond 15)", "MATR_b4c16.pkl", "MATR_b4c31.pkl"),
        ("RWTH (cond 124)", "RWTH_024.pkl", "RWTH_038.pkl"),
    ]
    fig, axes = plt.subplots(4, 2, figsize=(12.0, 13.0), constrained_layout=True)
    for r_idx, (title_p, fn_long, fn_short) in enumerate(pairs):
        ax_soh, ax_rtot = axes[r_idx, 0], axes[r_idx, 1]
        for lbl, fn, col in (("Long", fn_long, "#1f77b4"), ("Short", fn_short, "#d62728")):
            rows_f = by_fn.get(fn, [])
            if not rows_f:
                continue
            cs = np.array([int(x["cycle_number"]) for x in rows_f], dtype=np.float64)
            sohs = np.array([float(x["soh_v10"]) for x in rows_f], dtype=np.float64)
            rtots = np.array([float(x["Rtot_fix"]) for x in rows_f], dtype=np.float64)
            eol = int(rows_f[0]["eol_cycle_number"])
            short_id = fn.replace(".pkl", "")
            m_soh = np.isfinite(sohs)
            ax_soh.plot(cs[m_soh], sohs[m_soh], color=col, lw=1.6, label=f"{lbl}: {short_id} (EOL={eol})")
            dr = float(rtots[-1] - rtots[0]) if rtots.size >= 2 else float("nan")
            ax_rtot.plot(cs, rtots, color=col, lw=1.6, label=f"{lbl}: EOL={eol}, ΔR_100={dr:+.4f} V/C")

        ax_soh.set_title(f"{title_p} — Early SOH Overlap (c=1..100)")
        ax_soh.set_ylabel("V10 SOH")
        ax_soh.grid(True, alpha=0.3)
        ax_soh.legend(loc="best", frameon=True, framealpha=0.85)

        ax_rtot.set_title(f"{title_p} — 1-RC Total Resistance R_tot(c)")
        ax_rtot.set_ylabel("R_tot (V/C)")
        ax_rtot.grid(True, alpha=0.3)
        ax_rtot.legend(loc="best", frameon=True, framealpha=0.85)

        if r_idx == 3:
            ax_soh.set_xlabel("Cycle Number c (1..100)")
            ax_rtot.set_xlabel("Cycle Number c (1..100)")

    fig.suptitle("Phase Phy0 Fig 3: Early-SOH-Similar / Late-EOL-Divergent Pairs — Does 1-RC R_tot Diverge Early?", fontsize=12, fontweight="bold")
    fig.savefig(OUT_DIR / "fig3_early_similar_pair_ecm.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase Phy0: Pure-CPU 1-RC ECM Feasibility Check")
    parser.add_argument("--bundle", type=str, default=str(DEFAULT_BUNDLE_PATH))
    parser.add_argument("--meta", type=str, default=str(DEFAULT_META_PATH))
    parser.add_argument("--workers", type=int, default=min(12, max(1, (os.cpu_count() or 4) - 2)))
    args = parser.parse_args()

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    jac_err = verify_analytic_jacobian()
    print(f"[Phy0] Analytic 1-RC Jacobian self-test PASS: max_err={jac_err:.3e} < 1e-6")

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    meta = torch.load(args.meta, map_location="cpu", weights_only=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    assert meta.get("test_accessed") is False and "test" not in meta

    # Strictly extract ONLY train split (578 cells); NEVER index val or test
    tr_b = bundle["train"]
    tr_m = meta["train"]
    fnames = list(tr_b["file_name"])
    assert len(fnames) == 578, f"Expected 578 train cells, got {len(fnames)}"
    assert list(tr_m["file_name"]) == fnames
    dss = list(tr_b["dataset"])
    conds = np.asarray(tr_b["aging_condition_id"], dtype=np.int64)
    eols = np.asarray(tr_b["eol_cycle_number"], dtype=np.int64)
    rc_flags = np.asarray(tr_b["right_censored"], dtype=bool)
    soh_target = np.asarray(tr_b["soh_target"], dtype=np.float64)
    soh_valid = np.asarray(tr_b["soh_label_valid"], dtype=bool)
    nom_qs = np.asarray(tr_m["nom_q_ah"], dtype=np.float64)
    cathodes = list(tr_m["cathode_canon"])

    # Drop reference to val from local scope immediately
    del bundle, meta

    wl = load_train_val_whitelist(MANIFEST_PATH, LOCAL_V10_ROOT)
    # Filter whitelist strictly to split == "train" (578 files ONLY)
    train_wl = {k[1]: v for k, v in wl.items() if k[0] == "train"}
    assert len(train_wl) == 578
    del wl

    cathodes_by_ds: Dict[str, str] = {}
    for d, ch in zip(dss, cathodes):
        if d not in cathodes_by_ds:
            cathodes_by_ds[d] = str(ch)

    sample30_set, snap_fn_map, ds_sml = _select_sample30_and_snapshots(
        fnames, dss, eols, rc_flags, soh_valid[:, :100]
    )
    snap_fns = set(snap_fn_map.values())
    print(f"[Phy0] Selected {len(sample30_set)} representative cells for full c=1..100 fits (fig2/fig3).")

    tasks: List[Dict[str, Any]] = []
    for i, fn in enumerate(fnames):
        w = train_wl[fn]
        assert w["split"] == "train" and w["dataset"] == dss[i]
        nq = float(nom_qs[i])
        assert math.isfinite(nq) and nq > 1e-4
        tasks.append({
            "cell_idx": i,
            "file_name": fn,
            "dataset": dss[i],
            "aging_condition_id": int(conds[i]),
            "eol_cycle_number": int(eols[i]),
            "right_censored": bool(rc_flags[i]),
            "nom_q": nq,
            "pkl_path": w["pkl_path"],
            "fit_full_100": fn in sample30_set,
            "need_snapshot": fn in snap_fns,
            "soh_100": soh_target[i, :100].astype(np.float32) if fn in sample30_set else None,
            "soh_valid_100": soh_valid[i, :100] if fn in sample30_set else None,
        })

    print(f"[Phy0] Processing 578 Train cells (c=1..100 ONLY) with {args.workers} CPU workers...")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(_worker_process_cell, tasks, chunksize=8))

    assert len(results) == 578
    t_proc = time.perf_counter() - t0
    print(f"[Phy0] Worker pool finished in {t_proc:.1f}s.")

    # Save Check 1 readiness CSV
    check1_rows = _build_check1_table(results)
    _write_csv(OUT_DIR / "dataset_physics_readiness.csv", check1_rows)

    # Save Check 3 milestone CSV (all 578 cells x 5 milestones) and sample30 trajectory CSV
    milestone_rows = [r for res in results for r in res["milestone_rows"]]
    traj_rows = [r for res in results for r in res["traj_rows"]]
    _write_csv(OUT_DIR / "cell_milestone_ecm.csv", milestone_rows)
    _write_csv(OUT_DIR / "sample30_trajectories_ecm.csv", traj_rows)

    # Check 2 OCV summary
    ocv_summary: Dict[str, Any] = {}
    for ds in sorted(set(dss)) + ["ALL"]:
        sub = results if ds == "ALL" else [r for r in results if r["dataset"] == ds]
        n = len(sub)
        n_dual = sum(1 for r in sub if r["ocv_meta"]["status"] == "dual_branch_ok")
        n_dis = sum(1 for r in sub if r["ocv_meta"]["status"] == "fallback_dis_only")
        n_chg = sum(1 for r in sub if r["ocv_meta"]["status"] == "fallback_chg_only")
        n_miss = sum(1 for r in sub if r["ocv_meta"]["status"] == "missing")
        avail = [r["ocv_meta"] for r in sub if r["ocv_meta"]["status"] != "missing"]
        dual = [r["ocv_meta"] for r in sub if r["ocv_meta"]["status"] == "dual_branch_ok"]
        ocv_summary[ds] = {
            "n_cells": n,
            "dual_branch_ok": n_dual,
            "dual_branch_pct": round(100.0 * n_dual / max(n, 1), 2),
            "fallback_dis_only": n_dis,
            "fallback_chg_only": n_chg,
            "missing": n_miss,
            "mono_strict_pct": round(100.0 * sum(1 for m in avail if m["mono_strict"]) / max(len(avail), 1), 2),
            "mono_5mv_pct": round(100.0 * sum(1 for m in avail if m["mono_5mv"]) / max(len(avail), 1), 2),
            "pos_step_frac_mean": round(float(np.mean([m["pos_step_frac"] for m in avail])), 4) if avail else None,
            "v_sane_pct": round(100.0 * sum(1 for m in avail if m["v_sane"]) / max(len(avail), 1), 2),
            "polarity_vchg_ge_vdis_pct": round(float(np.mean([m["polarity_frac"] for m in dual]) * 100.0), 2) if dual else None,
        }

    # Check 3 diagnostics (Setting A Fixed-OCV and Setting B Offset-OCV)
    by_cell_m: Dict[int, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    for row in milestone_rows:
        by_cell_m[int(row["cell_idx"])][int(row["milestone_target"])] = row

    # Precompute baseline dSOH_100 = SOH(c3_ref) - SOH(100_ref) from bundle['train']
    soh_c3 = np.full(578, np.nan, dtype=np.float64)
    soh_c100 = np.full(578, np.nan, dtype=np.float64)
    for i in range(578):
        for c in (3, 2, 1, 4, 5):
            if soh_valid[i, c - 1]:
                soh_c3[i] = float(soh_target[i, c - 1])
                break
        for c in (100, 99, 98, 101, 102):
            if soh_valid[i, c - 1]:
                soh_c100[i] = float(soh_target[i, c - 1])
                break
    dsoh_100 = soh_c3 - soh_c100

    ecm_diag: Dict[str, Any] = {}
    for setting, suf in (("fixed_ocv", "fix"), ("offset_ocv", "off")):
        ok_key = "fit_ok_fixed" if suf == "fix" else "fit_ok_off"
        all_valid = [r for r in milestone_rows if r.get(ok_key)]
        dual_valid = [r for r in all_valid if r["ocv_status"] == "dual_branch_ok"]

        def _rmse_block(sub_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
            if not sub_rows:
                return {"n": 0}
            arr = np.array([float(r[f"rmse_mv_{suf}"]) for r in sub_rows], dtype=np.float64)
            return {
                "n": int(arr.size),
                "rmse_p50_mv": round(float(np.percentile(arr, 50)), 2),
                "rmse_p90_mv": round(float(np.percentile(arr, 90)), 2),
                "hit_R0_lo_pct": round(float(np.mean([bool(r[f"hit_R0_lo_{suf}"]) for r in sub_rows]) * 100.0), 2),
                "hit_R0_hi_pct": round(float(np.mean([bool(r[f"hit_R0_hi_{suf}"]) for r in sub_rows]) * 100.0), 2),
                "hit_Rp_lo_pct": round(float(np.mean([bool(r[f"hit_Rp_lo_{suf}"]) for r in sub_rows]) * 100.0), 2),
                "hit_Rp_hi_pct": round(float(np.mean([bool(r[f"hit_Rp_hi_{suf}"]) for r in sub_rows]) * 100.0), 2),
                "hit_tau_lo_pct": round(float(np.mean([bool(r[f"hit_tau_lo_{suf}"]) for r in sub_rows]) * 100.0), 2),
                "hit_tau_hi_pct": round(float(np.mean([bool(r[f"hit_tau_hi_{suf}"]) for r in sub_rows]) * 100.0), 2),
            }

        ds_rmse: Dict[str, Any] = {}
        for ds in sorted(set(dss)):
            ds_rmse[ds] = _rmse_block([r for r in all_valid if r["dataset"] == ds])
        ds_rmse["ALL"] = _rmse_block(all_valid)
        ds_rmse["DUAL_OCV_ONLY"] = _rmse_block(dual_valid)

        # Identifiability: corr(R0, Rp) at c=50, c=100, and corr(dR0, dRp) c3->c100
        r0_50 = np.array([by_cell_m[i].get(50, {}).get(f"R0_{suf}", np.nan) for i in range(578)], dtype=np.float64)
        rp_50 = np.array([by_cell_m[i].get(50, {}).get(f"Rp_{suf}", np.nan) for i in range(578)], dtype=np.float64)
        r0_3 = np.array([by_cell_m[i].get(3, {}).get(f"R0_{suf}", np.nan) for i in range(578)], dtype=np.float64)
        rp_3 = np.array([by_cell_m[i].get(3, {}).get(f"Rp_{suf}", np.nan) for i in range(578)], dtype=np.float64)
        rt_3 = np.array([by_cell_m[i].get(3, {}).get(f"Rtot_{suf}", np.nan) for i in range(578)], dtype=np.float64)
        r0_100 = np.array([by_cell_m[i].get(100, {}).get(f"R0_{suf}", np.nan) for i in range(578)], dtype=np.float64)
        rp_100 = np.array([by_cell_m[i].get(100, {}).get(f"Rp_{suf}", np.nan) for i in range(578)], dtype=np.float64)
        rt_100 = np.array([by_cell_m[i].get(100, {}).get(f"Rtot_{suf}", np.nan) for i in range(578)], dtype=np.float64)
        ocv_dual_vec = np.array([results[i]["ocv_meta"]["status"] == "dual_branch_ok" for i in range(578)], dtype=bool)

        dr0 = r0_100 - r0_3
        drp = rp_100 - rp_3
        drtot = rt_100 - rt_3

        # Aging consistency delta Rtot > 0 overall & by dataset
        cons_by_ds: Dict[str, Any] = {}
        for ds in sorted(set(dss)) + ["ALL", "DUAL_OCV_ONLY"]:
            if ds == "ALL":
                mask = np.isfinite(drtot)
            elif ds == "DUAL_OCV_ONLY":
                mask = np.isfinite(drtot) & ocv_dual_vec
            else:
                mask = np.isfinite(drtot) & np.array([d == ds for d in dss], dtype=bool)
            n_m = int(np.sum(mask))
            cons_by_ds[ds] = {
                "n": n_m,
                "pct_dRtot_gt_0": round(float(np.mean(drtot[mask] > 0.0) * 100.0), 2) if n_m > 0 else None,
                "median_dRtot": round(float(np.median(drtot[mask])), 5) if n_m > 0 else None,
                "pct_dR0_gt_0": round(float(np.mean(dr0[mask] > 0.0) * 100.0), 2) if n_m > 0 else None,
                "pct_dRp_gt_0": round(float(np.mean(drp[mask] > 0.0) * 100.0), 2) if n_m > 0 else None,
            }

        # Identifiability correlations (all & within same dataset)
        pr_50, pp_50, n_50 = _safe_pearson(r0_50, rp_50)
        sr_50, sp_50, _ = _safe_spearman(r0_50, rp_50)
        pr_d, pp_d, n_d = _safe_pearson(dr0, drp)
        sr_d, sp_d, _ = _safe_spearman(dr0, drp)

        # True-EOL (477 cells) Spearman vs EOL
        true_eol = ~rc_flags
        assert int(np.sum(true_eol)) == 477
        eol_f = eols.astype(np.float64)

        def _eol_corrs(mask_sub: np.ndarray) -> Dict[str, Any]:
            m_t = true_eol & mask_sub
            s_drt, p_drt, n_drt = _safe_spearman(drtot[m_t], eol_f[m_t])
            s_rt100, p_rt100, n_rt100 = _safe_spearman(rt_100[m_t], eol_f[m_t])
            s_dr0, _, _ = _safe_spearman(dr0[m_t], eol_f[m_t])
            s_drp, _, _ = _safe_spearman(drp[m_t], eol_f[m_t])
            # Evaluate dSOH_100 on the exact same cells having valid drtot
            m_same = m_t & np.isfinite(drtot) & np.isfinite(dsoh_100)
            s_dsoh_same, p_dsoh_same, n_same = _safe_spearman(dsoh_100[m_same], eol_f[m_same])
            s_dsoh_all, _, n_all_soh = _safe_spearman(dsoh_100[m_t], eol_f[m_t])
            return {
                "n_valid_drtot": n_drt,
                "spearman_dRtot_eol": round(s_drt, 4) if math.isfinite(s_drt) else None,
                "pval_dRtot": float(f"{p_drt:.2e}") if math.isfinite(p_drt) else None,
                "spearman_Rtot100_eol": round(s_rt100, 4) if math.isfinite(s_rt100) else None,
                "n_valid_rtot100": n_rt100,
                "spearman_dR0_eol": round(s_dr0, 4) if math.isfinite(s_dr0) else None,
                "spearman_dRp_eol": round(s_drp, 4) if math.isfinite(s_drp) else None,
                "n_matched_dsoh": n_same,
                "spearman_dSOH100_matched_eol": round(s_dsoh_same, 4) if math.isfinite(s_dsoh_same) else None,
                "spearman_dSOH100_all_eol": round(s_dsoh_all, 4) if math.isfinite(s_dsoh_all) else None,
                "n_all_soh": n_all_soh,
            }

        # Within-aging-condition correlations (conditions with >= 5 True-EOL valid cells)
        cond_drt_rhos: List[float] = []
        cond_rt100_rhos: List[float] = []
        cond_dsoh_rhos: List[float] = []
        cond_weights: List[int] = []
        cond_detail: List[Dict[str, Any]] = []
        for cid in sorted(set(int(x) for x in conds[true_eol])):
            mc = true_eol & (conds == cid) & np.isfinite(drtot) & np.isfinite(dsoh_100)
            if int(np.sum(mc)) < 5:
                continue
            r_drt, _, n_c = _safe_spearman(drtot[mc], eol_f[mc])
            r_rt, _, _ = _safe_spearman(rt_100[mc], eol_f[mc])
            r_ds, _, _ = _safe_spearman(dsoh_100[mc], eol_f[mc])
            if math.isfinite(r_drt) and math.isfinite(r_ds):
                cond_drt_rhos.append(r_drt)
                cond_rt100_rhos.append(r_rt if math.isfinite(r_rt) else 0.0)
                cond_dsoh_rhos.append(r_ds)
                cond_weights.append(n_c)
                ds_c = dss[int(np.flatnonzero(mc)[0])]
                cond_detail.append({
                    "dataset": ds_c,
                    "cond_id": cid,
                    "n": n_c,
                    "rho_dRtot": round(r_drt, 4),
                    "rho_Rtot100": round(r_rt, 4) if math.isfinite(r_rt) else None,
                    "rho_dSOH100": round(r_ds, 4),
                })

        # Within-condition pairwise ranking on early-similar / late-divergent pairs (|dSOH_100 diff|<=0.015, |dEOL|>=100)
        pair_tot = 0
        pair_drtot_ok = 0
        pair_rt100_ok = 0
        pair_dsoh_ok = 0
        for cid in sorted(set(int(x) for x in conds[true_eol])):
            idxs_c = np.flatnonzero(true_eol & (conds == cid) & np.isfinite(drtot) & np.isfinite(soh_c100) & np.isfinite(dsoh_100))
            for a_i in range(idxs_c.size):
                ia = int(idxs_c[a_i])
                for b_i in range(a_i + 1, idxs_c.size):
                    ib = int(idxs_c[b_i])
                    if abs(float(soh_c100[ia] - soh_c100[ib])) > 0.015:
                        continue
                    if abs(int(eols[ia] - eols[ib])) < 100:
                        continue
                    pair_tot += 1
                    longer_is_a = eols[ia] > eols[ib]
                    # Smaller resistance growth / smaller SOH drop should predict longer life
                    if (drtot[ia] < drtot[ib]) == longer_is_a:
                        pair_drtot_ok += 1
                    if (rt_100[ia] < rt_100[ib]) == longer_is_a:
                        pair_rt100_ok += 1
                    if (dsoh_100[ia] < dsoh_100[ib]) == longer_is_a:
                        pair_dsoh_ok += 1

        ds_eol_map = {ds: _eol_corrs(np.array([d == ds for d in dss], dtype=bool)) for ds in sorted(set(dss))}
        ds_eol_map["ALL_TRUE_EOL"] = _eol_corrs(np.ones(578, dtype=bool))
        ds_eol_map["DUAL_OCV_TRUE_EOL"] = _eol_corrs(ocv_dual_vec)

        ecm_diag[setting] = {
            "rmse_and_bounds": ds_rmse,
            "identifiability": {
                "c50_pearson_R0_Rp": round(pr_50, 4) if math.isfinite(pr_50) else None,
                "c50_spearman_R0_Rp": round(sr_50, 4) if math.isfinite(sr_50) else None,
                "c50_n": n_50,
                "delta_pearson_dR0_dRp": round(pr_d, 4) if math.isfinite(pr_d) else None,
                "delta_spearman_dR0_dRp": round(sr_d, 4) if math.isfinite(sr_d) else None,
                "delta_n": n_d,
            },
            "aging_consistency_dRtot_gt_0": cons_by_ds,
            "eol_spearman_477": ds_eol_map,
            "within_cond_summary": {
                "n_conds_ge5": len(cond_detail),
                "n_cells_in_conds": int(sum(cond_weights)),
                "macro_mean_rho_dRtot": round(float(np.mean(cond_drt_rhos)), 4) if cond_drt_rhos else None,
                "macro_mean_rho_Rtot100": round(float(np.mean(cond_rt100_rhos)), 4) if cond_rt100_rhos else None,
                "macro_mean_rho_dSOH100": round(float(np.mean(cond_dsoh_rhos)), 4) if cond_dsoh_rhos else None,
                "weighted_mean_rho_dRtot": round(float(np.average(cond_drt_rhos, weights=cond_weights)), 4) if cond_weights else None,
                "weighted_mean_rho_dSOH100": round(float(np.average(cond_dsoh_rhos, weights=cond_weights)), 4) if cond_weights else None,
                "early_similar_pairs_n": pair_tot,
                "early_similar_pair_acc_dRtot": round(pair_drtot_ok / max(pair_tot, 1), 4) if pair_tot > 0 else None,
                "early_similar_pair_acc_Rtot100": round(pair_rt100_ok / max(pair_tot, 1), 4) if pair_tot > 0 else None,
                "early_similar_pair_acc_dSOH100": round(pair_dsoh_ok / max(pair_tot, 1), 4) if pair_tot > 0 else None,
            },
            "within_cond_detail": cond_detail,
        }

    # Build snapshot dict for fig1 and render all 3 figures
    snap_dict = {r["snapshot"]["dataset"]: r["snapshot"] for r in results if r["snapshot"] is not None}
    _make_figures(snap_dict, traj_rows, ds_sml, cathodes_by_ds)
    print("[Phy0] Generated 3 summary figures under reports/phase_phy0_ecm_check/.")

    total_time = time.perf_counter() - t0
    audit_payload = {
        "phase": "Phase Phy0",
        "pure_cpu": True,
        "val_accessed": False,
        "test_accessed": False,
        "n_train_cells": 578,
        "n_true_eol_cells": int(np.sum(~rc_flags)),
        "n_right_censored_cells": int(np.sum(rc_flags)),
        "analytic_jacobian_max_err": jac_err,
        "runtime_seconds": round(total_time, 2),
        "sample30_n_cells": len(sample30_set),
        "sample30_traj_rows": len(traj_rows),
        "ocv_summary": ocv_summary,
        "ecm_diagnostics": ecm_diag,
    }
    write_strict_json(OUT_DIR / "phy0_audit.json", audit_payload)
    print(f"[Phy0] Complete in {total_time:.1f}s. Audit written to {OUT_DIR / 'phy0_audit.json'}.")


if __name__ == "__main__":
    main()

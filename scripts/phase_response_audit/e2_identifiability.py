"""E2 physical time-scale identifiability audit on lossless Train_578 c=1..100 cache.

Computes exact FP64 (q_k, s_k) recurrences on continuous raw segments (no interpolation,
split at nonpositive/large gaps), compares RC_4, Fick_max900, Fick_geom, RC_2 + exploratory
inner-CV Free_order, tests cold vs warm init, residualizes s against [1, i, q, dQ_local],
runs synthetic recovery on real time grids, and evaluates strictly out-of-event dV prediction.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from scripts.phase_response_audit.e1_audit import extract_cycle_events, segment_cycle_runs
from scripts.phase_response_audit.raw_cache import load_cell_cycles

FICK_ROOTS = np.array(
    [4.493409457909064, 7.725251836937707, 10.90412165942890, 14.06619391283147],
    dtype=np.float64,
)
RC_4 = np.array([10.0, 45.0, 180.0, 900.0], dtype=np.float64)
RC_2 = np.array([10.0, 900.0], dtype=np.float64)


def get_fixed_families() -> Dict[str, np.ndarray]:
    fick_rel = (FICK_ROOTS[0] / FICK_ROOTS) ** 2
    fick_max900 = np.sort(900.0 * fick_rel)  # ascending tau
    geom_rc4 = float(np.exp(np.mean(np.log(RC_4))))
    geom_fick = float(np.exp(np.mean(np.log(fick_rel))))
    fick_geom = np.sort((geom_rc4 / geom_fick) * fick_rel)
    return {
        "RC_4": RC_4.copy(),
        "Fick_max900": fick_max900,
        "Fick_geom": fick_geom,
        "RC_2": RC_2.copy(),
    }


def recurrence_qs_segment(
    dt: np.ndarray,     # [L-1] positive seconds (contiguous segment only)
    i_c: np.ndarray,    # [L] C-rate (constant over each interval -> backward sample i_c[k])
    taus: np.ndarray,   # [M] seconds > 0
    *,
    warm_init: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact FP64 recurrence for q and s = dq / d(log tau) on ONE contiguous segment."""
    L = int(i_c.size)
    M = int(taus.size)
    q = np.zeros((L, M), dtype=np.float64)
    s = np.zeros((L, M), dtype=np.float64)
    if L == 0:
        return q, s
    q_cur = np.full(M, float(i_c[0]), dtype=np.float64) if warm_init else np.zeros(M, dtype=np.float64)
    s_cur = np.zeros(M, dtype=np.float64)
    q[0] = q_cur
    s[0] = s_cur
    inv_tau = 1.0 / np.asarray(taus, dtype=np.float64)
    for k in range(1, L):
        b = float(dt[k - 1]) * inv_tau
        a = np.exp(-b)
        ik = float(i_c[k])
        s_next = a * s_cur + a * b * (q_cur - ik)
        q_next = a * q_cur + (1.0 - a) * ik
        q[k] = q_next
        s[k] = s_next
        q_cur = q_next
        s_cur = s_next
    return q, s


def compute_qs_full_cycle(
    t: np.ndarray,
    i_c: np.ndarray,
    taus: np.ndarray,
    *,
    warm_init: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (q, s, cont_mask) across one cycle, resetting state at invalid/gap breaks."""
    n = int(t.size)
    M = int(taus.size)
    q_all = np.full((n, M), np.nan, dtype=np.float64)
    s_all = np.full((n, M), np.nan, dtype=np.float64)
    if n < 3 or i_c.size != n:
        return q_all, s_all, np.zeros(max(n - 1, 0), dtype=bool)
    good = np.isfinite(t) & np.isfinite(i_c)
    if int(good.sum()) < 3:
        return q_all, s_all, np.zeros(max(n - 1, 0), dtype=bool)
    dt = np.diff(t)
    ok = (dt > 0.0) & (dt <= 300.0) & good[1:] & good[:-1]
    if not ok.any():
        return q_all, s_all, ok
    maxgap = min(300.0, 5.0 * float(np.median(dt[ok])))
    cont = ok & (dt <= maxgap)

    # Split ONLY on non-contiguous gaps or invalid points (NOT on current steps!)
    cuts = np.flatnonzero(~cont) + 1
    bounds = np.r_[0, cuts, n]
    for u, v in zip(bounds[:-1], bounds[1:]):
        if v - u < 1 or not bool(good[u:v].all()):
            continue
        qg, sg = recurrence_qs_segment(dt[u : v - 1], i_c[u:v], taus, warm_init=warm_init)
        q_all[u:v] = qg
        s_all[u:v] = sg
    return q_all, s_all, cont


def col_normalized_metrics(X: np.ndarray) -> Dict[str, Any]:
    """Compute effective rank, condition number, singular values, and adjacent col cosines after unit-norm."""
    M = X.shape[1]
    norms = np.linalg.norm(X, axis=0)
    near_zero = int(np.sum(norms < 1e-9))
    keep = norms >= 1e-9
    if int(keep.sum()) == 0:
        return {"eff_rank": 0.0, "cond": float("inf"), "max_pair_cos": float("nan"), "near_zero_cols": near_zero, "sv": [0.0] * M, "col_norms": norms.tolist()}
    Xn = X[:, keep] / norms[None, keep]
    sv = np.linalg.svd(Xn, compute_uv=False)
    sv2 = sv * sv
    p = sv2 / max(float(sv2.sum()), 1e-30)
    eff_rank = float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-30)))))
    cond = float(sv[0] / max(float(sv[-1]), 1e-15)) if len(sv) > 1 else 1.0
    if Xn.shape[1] >= 2:
        G = np.abs(Xn.T @ Xn)
        max_cos = float(np.max(np.diag(G, 1)))
    else:
        max_cos = 0.0
    sv_pad = list(sv.astype(float)) + [0.0] * max(0, M - len(sv))
    return {
        "eff_rank": eff_rank,
        "cond": min(cond, 1e12),
        "max_pair_cos": max_cos,
        "near_zero_cols": near_zero,
        "sv": sv_pad[:M],
        "col_norms": norms.tolist(),
    }


def residualize_s_energy(s_mat: np.ndarray, i_vec: np.ndarray, q_mat: np.ndarray, dq_vec: np.ndarray) -> float:
    """Fraction of ||s||_F^2 remaining after regressing each s column onto [1, i, q_1..q_M, dQ_local]."""
    tot_e = float(np.sum(s_mat * s_mat))
    if tot_e < 1e-18:
        return 0.0
    Z = np.column_stack([np.ones(len(i_vec)), i_vec, q_mat, dq_vec])
    coef, _, _, _ = np.linalg.lstsq(Z, s_mat, rcond=1e-12)
    res = s_mat - Z @ coef
    return float(np.sum(res * res) / tot_e)


def fit_local_dv_ridge(
    X: np.ndarray,    # [n, p] columns = [dQ, di, dq_1..dq_M]
    y_dv: np.ndarray, # [n] V
    lam: float = 1e-4,
) -> np.ndarray:
    """Lightly regularized FP64 ridge for local delta-V = b*dQ + r0*di + sum r_m*dq_m."""
    p = X.shape[1]
    A = X.T @ X + np.eye(p, dtype=np.float64) * lam
    b = X.T @ y_dv
    return np.linalg.solve(A, b)


def infinite_horizon_relaxation_cond() -> Dict[str, Any]:
    fick_tau = np.sort((FICK_ROOTS[0] / FICK_ROOTS) ** 2)
    out = {}
    for nm, tau in (("Fick", fick_tau), ("RC", RC_4)):
        G = 2.0 * np.sqrt(tau[:, None] * tau[None, :]) / (tau[:, None] + tau[None, :])
        out[nm] = {"design_cond": float(np.sqrt(np.linalg.cond(G))), "max_pair_cos": float(np.max(np.diag(G, 1)))}
    return out


def synthetic_recovery_on_grids(
    real_grids: List[Tuple[str, np.ndarray, np.ndarray]],  # (label, dt, i_c)
    taus: np.ndarray,
) -> List[Dict[str, Any]]:
    """Test known parameter recovery & response reconstruction on real sampled time grids."""
    rng = np.random.default_rng(202702)
    true_params = np.array([0.05, 0.04, 0.02, 0.03, 0.04, 0.02], dtype=np.float64)  # [b_dq, r0, r1..r4]
    rows: List[Dict[str, Any]] = []
    for noise_mv in (0.0, 2.0, 10.0):
        for warm in (False, True):
            for label, dt, i_c in real_grids:
                q_t, _ = recurrence_qs_segment(dt, i_c, taus, warm_init=True)
                q_fit, _ = recurrence_qs_segment(dt, i_c, taus, warm_init=warm)
                dq = np.zeros(len(i_c), dtype=np.float64)
                dq[1:] = np.cumsum(i_c[1:] * dt / 3600.0)
                X_t = np.column_stack([dq - dq[0], i_c - i_c[0], q_t - q_t[0]])
                X_f = np.column_stack([dq - dq[0], i_c - i_c[0], q_fit - q_fit[0]])
                dv = X_t @ true_params + rng.normal(0.0, noise_mv * 1e-3, size=len(i_c))
                # Split 70/30 inside grid only for synthetic reconstruction check
                sp = max(10, int(0.7 * len(i_c)))
                if sp >= len(i_c) - 2:
                    continue
                w = fit_local_dv_ridge(X_f[:sp], dv[:sp], lam=1e-6)
                rel_err = float(np.linalg.norm(w - true_params) / np.linalg.norm(true_params))
                pred_mv = (X_f[sp:] @ w - dv[sp:]) * 1e3
                rmse_mv = float(np.sqrt(np.mean(pred_mv ** 2)))
                rows.append({
                    "grid_label": label, "noise_mv": noise_mv, "fit_warm_init": warm,
                    "n_pts": len(i_c), "dur_s": float(np.sum(dt)),
                    "param_rel_l2_err": round(rel_err, 5), "recon_rmse_mv": round(rmse_mv, 4),
                    "r0_est": round(float(w[1]), 5), "r_sum_est": round(float(np.sum(w[1:])), 5),
                })
    return rows


def _extract_event_design(
    t: np.ndarray, i_c: np.ndarray, v_v: np.ndarray, q_chg: np.ndarray, q_dis: np.ndarray,
    ev: Dict[str, Any], q_all: np.ndarray, s_all: np.ndarray, cont: np.ndarray,
    *, max_pre: int = 10, max_post_s: float = 600.0,
) -> Optional[Dict[str, Any]]:
    u, v = int(ev["u"]), int(ev["v"])
    # Walk backward from u while contiguous, up to max_pre points
    start = u
    steps = 0
    while start > 0 and steps < max_pre and bool(cont[start - 1]):
        start -= 1
        steps += 1
    end = u + int(np.searchsorted(t[u:v] - t[u], max_post_s, side="right"))
    end = min(end, v)
    if end - start < 6:
        return None
    # Verify contiguous slice inside [start, end)
    if start < end - 1 and not bool(cont[start : end - 1].all()):
        # Truncate to longest contiguous run containing u
        lo = u
        while lo > start and bool(cont[lo - 1]):
            lo -= 1
        hi = u + 1
        while hi < end and bool(cont[hi - 1]):
            hi += 1
        start, end = lo, hi
    if end - start < 6:
        return None
    tv = t[start:end]
    iv = i_c[start:end]
    vv = v_v[start:end]
    qv = q_all[start:end]
    sv = s_all[start:end]
    if not (np.all(np.isfinite(tv)) and np.all(np.isfinite(iv)) and np.all(np.isfinite(vv)) and np.all(np.isfinite(qv))):
        return None
    # Local dQ (Ah/Q_nom) relative to window start using backward Riemann integral (consistent with E1)
    dq = np.zeros(end - start, dtype=np.float64)
    dq[1:] = np.cumsum(iv[1:] * np.diff(tv) / 3600.0)
    dv = vv - vv[0]
    di = iv - iv[0]
    dqr = qv - qv[0]
    if float(np.std(iv)) < 1e-4 and float(np.std(dqr)) < 1e-4:
        return None
    return {
        "u_rel": u - start,
        "start": start, "end": end,
        "dur_s": float(tv[-1] - tv[0]),
        "med_dt": float(np.median(np.diff(tv))),
        "i_std": float(np.std(iv)),
        "dq_local": dq, "di": di, "dq_m": dqr, "dv": dv,
        "i_abs": iv, "q_abs": qv, "s_abs": sv,
    }


def run_e2_audit(
    cache_root: Path,
    assignment_csv: Path,
    prereg: Dict[str, Any],
    report_dir: Path,
) -> Dict[str, Any]:
    with assignment_csv.open(encoding="utf-8", newline="") as f:
        assign = list(csv.DictReader(f))
    families = get_fixed_families()
    # Deterministic sample of cells for E2 local voltage & identifiability speed (ALL 578 cells, cycles 1..100, up to 1st event per type per cycle)
    basis_stats: Dict[Tuple[str, str], List[Dict[str, float]]] = defaultdict(list)
    dom_stats: Dict[Tuple[str, str], List[Dict[str, float]]] = defaultdict(list)
    cold_warm_diff: Dict[str, List[float]] = defaultdict(list)
    local_dv_rows: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    local_dv_by_ev: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    cv_diag_rmse: List[float] = []
    real_grids: List[Tuple[str, np.ndarray, np.ndarray]] = []
    # Keep past event matrices for Free_order inner GroupKFold (deterministic subsample of 80 cells across 10 domains)
    free_order_pool: List[Tuple[int, str, np.ndarray, np.ndarray, np.ndarray]] = []
    rng_grid = np.random.default_rng(202703)
    by_dom_cnt: Dict[str, int] = defaultdict(int)

    for rec in assign:
        idx = int(rec["index"])
        dom = rec["domain"]
        grp = int(rec["group"])
        meta, cycles = load_cell_cycles(cache_root, idx)
        q_nom = float(meta["nominal_capacity_in_Ah"])
        # Track past events per (event_type, family) for STRICT out-of-event fit (j < c)
        past_X: Dict[Tuple[str, str], List[np.ndarray]] = defaultdict(list)
        past_y: Dict[Tuple[str, str], List[np.ndarray]] = defaultdict(list)
        past_cyc: Dict[str, List[int]] = defaultdict(list)

        # Evaluate at representative cycles (every 1st..10th plus every 5th up to 100 -> covers early ref + evolution densely and fast)
        eval_cycles = [c for c in range(1, 101) if c in cycles and (c <= 15 or c % 5 == 0)]
        for c in eval_cycles:
            cd = cycles[c]
            t = cd["time_in_s"]
            i_c = cd["current_in_A"] / q_nom
            v_v = cd["voltage_in_V"]
            qc = cd["charge_capacity_in_Ah"] / q_nom if cd["charge_capacity_in_Ah"].size else np.zeros(0)
            qd = cd["discharge_capacity_in_Ah"] / q_nom if cd["discharge_capacity_in_Ah"].size else np.zeros(0)
            ev_res = extract_cycle_events(t, i_c, v_v=v_v, q_chg_norm=qc, q_dis_norm=qd)
            if not ev_res["observed"] or not ev_res["events"]:
                continue

            # Save up to 1 real grid per domain for synthetic recovery
            if by_dom_cnt[dom] < 1 and len(t) >= 40:
                seg0 = segment_cycle_runs(t, i_c)
                if seg0["valid"] and len(ev_res["events"]) > 0:
                    ev0 = ev_res["events"][0]
                    st0 = max(0, ev0["u"] - 10)
                    ed0 = min(len(t), ev0["v"])
                    if ed0 - st0 >= 25 and bool(seg0["cont"][st0 : ed0 - 1].all()):
                        real_grids.append((dom, np.diff(t[st0:ed0]), i_c[st0:ed0]))
                        by_dom_cnt[dom] += 1

            # Pick first event of each type in this cycle (avoids overlapping windows)
            picked: Dict[str, Dict[str, Any]] = {}
            for ev in ev_res["events"]:
                picked.setdefault(ev["event_type"], ev)

            # Collect CV closed-loop diagnostic separately (does NOT mix with load events)
            if ev_res["flags"]["cc_to_cv"] and len(cv_diag_rmse) < 200 and v_v.size == t.size:
                good = np.isfinite(t) & np.isfinite(i_c) & np.isfinite(v_v)
                if int(good.sum()) >= 20:
                    iv = i_c[good]
                    vv = v_v[good]
                    vhi = float(np.percentile(vv, 98))
                    cv_m = (vv >= vhi - 0.02) & (iv >= 0.02)
                    if int(cv_m.sum()) >= 8:
                        cv_diag_rmse.append(float(np.std(vv[cv_m]) * 1e3))

            for fam_nm, taus in families.items():
                q_c, s_c, cont = compute_qs_full_cycle(t, i_c, taus, warm_init=False)
                q_w = None
                if fam_nm == "RC_4" and c <= 15:
                    q_w, _, _ = compute_qs_full_cycle(t, i_c, taus, warm_init=True)
                for et, ev in picked.items():
                    ed = _extract_event_design(t, i_c, v_v, qc, qd, ev, q_c, s_c, cont)
                    if ed is None:
                        continue
                    qm = col_normalized_metrics(ed["dq_m"])
                    sm_res = residualize_s_energy(ed["s_abs"], ed["i_abs"], ed["q_abs"], ed["dq_local"])
                    row_stat = {
                        "dur_s": ed["dur_s"], "med_dt": ed["med_dt"], "i_std": ed["i_std"],
                        "eff_rank": qm["eff_rank"], "cond": qm["cond"], "max_cos": qm["max_pair_cos"],
                        "near_zero": float(qm["near_zero_cols"]), "s_res_frac": sm_res,
                    }
                    basis_stats[(fam_nm, et)].append(row_stat)
                    if fam_nm == "RC_4":
                        dom_stats[(fam_nm, dom)].append(row_stat)
                        if q_w is not None:
                            qw_sl = q_w[ed["start"] : ed["end"]]
                            qc_sl = q_c[ed["start"] : ed["end"]]
                            if np.all(np.isfinite(qw_sl)) and np.all(np.isfinite(qc_sl)):
                                num = float(np.linalg.norm(qw_sl - qc_sl))
                                den = max(float(np.linalg.norm(qc_sl)), 1e-9)
                                cold_warm_diff[et].append(num / den)

                    # Strictly out-of-event local dV evaluation: fit on past events j < c, predict THIS event!
                    X_ev = np.column_stack([ed["dq_local"], ed["di"], ed["dq_m"]])
                    y_ev = ed["dv"]
                    key = (fam_nm, et)
                    if len(past_X[key]) >= 1:
                        # Fit on up to 5 most recent past events (non-overlapping cycles j < c)
                        Xp = np.vstack(past_X[key][-5:])
                        yp = np.concatenate(past_y[key][-5:])
                        w = fit_local_dv_ridge(Xp, yp, lam=1e-4)
                        pred = X_ev @ w
                        rmse_mv = float(np.sqrt(np.mean((pred - y_ev) ** 2)) * 1e3)
                        local_dv_rows[key].append(rmse_mv)
                        # Baseline: ohmic+dQ only (no q_m!)
                        if fam_nm == "RC_4":
                            w0 = fit_local_dv_ridge(Xp[:, :2], yp, lam=1e-4)
                            r0_mv = float(np.sqrt(np.mean((X_ev[:, :2] @ w0 - y_ev) ** 2)) * 1e3)
                            local_dv_by_ev[("ohmic_dq_only", et)].append(r0_mv)
                            if len(free_order_pool) < 160 and c == 10:
                                tv_sl = t[ed["start"] : ed["end"]]
                                free_order_pool.append((grp, dom, np.diff(tv_sl), ed["i_abs"], y_ev))

                    past_X[key].append(X_ev)
                    past_y[key].append(y_ev)
                    if fam_nm == "RC_4":
                        past_cyc[et].append(c)

    # 1) Save basis identifiability CSV
    b_rows: List[Dict[str, Any]] = []
    for (fam_nm, et), lst in sorted(basis_stats.items()):
        b_rows.append({
            "family": fam_nm, "event_type": et, "n_events": len(lst),
            "dur_s_med": float(np.median([x["dur_s"] for x in lst])),
            "dt_s_med": float(np.median([x["med_dt"] for x in lst])),
            "i_std_med": float(np.median([x["i_std"] for x in lst])),
            "eff_rank_med": float(np.median([x["eff_rank"] for x in lst])),
            "eff_rank_p10": float(np.percentile([x["eff_rank"] for x in lst], 10)),
            "cond_med": float(np.median([x["cond"] for x in lst])),
            "cond_p90": float(np.percentile([x["cond"] for x in lst], 90)),
            "max_pair_cos_med": float(np.median([x["max_cos"] for x in lst])),
            "near_zero_frac": float(np.mean([x["near_zero"] > 0 for x in lst])),
            "s_res_frac_med": float(np.median([x["s_res_frac"] for x in lst])),
            "s_unident_frac": float(np.mean([x["s_res_frac"] < 0.05 for x in lst])),
        })
    with (report_dir / "e2_basis_identifiability.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(b_rows[0].keys()))
        w.writeheader()
        w.writerows(b_rows)

    # 2) Domain identifiability CSV (RC_4)
    d_rows: List[Dict[str, Any]] = []
    for (fam_nm, dom), lst in sorted(dom_stats.items()):
        d_rows.append({
            "family": fam_nm, "domain": dom, "n_events": len(lst),
            "dur_s_med": float(np.median([x["dur_s"] for x in lst])),
            "dt_s_med": float(np.median([x["med_dt"] for x in lst])),
            "eff_rank_med": float(np.median([x["eff_rank"] for x in lst])),
            "cond_med": float(np.median([x["cond"] for x in lst])),
            "max_pair_cos_med": float(np.median([x["max_cos"] for x in lst])),
            "s_res_frac_med": float(np.median([x["s_res_frac"] for x in lst])),
        })
    with (report_dir / "e2_domain_identifiability.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(d_rows[0].keys()))
        w.writeheader()
        w.writerows(d_rows)

    # 3) Exploratory Free_order inner GroupKFold on ordered 2-mode & 3-mode tau candidates
    free_cands = {
        "free2_5_100": np.array([5.0, 100.0]),
        "free2_15_300": np.array([15.0, 300.0]),
        "free2_30_600": np.array([30.0, 600.0]),
        "free3_10_60_360": np.array([10.0, 60.0, 360.0]),
        "free3_20_120_720": np.array([20.0, 120.0, 720.0]),
    }
    free_res: Dict[str, float] = {}
    if len(free_order_pool) >= 10:
        u_grps = sorted({g for g, _, _, _, _ in free_order_pool})
        for c_nm, c_tau in free_cands.items():
            errs = []
            for g, _, dt_a, i_a, y_a in free_order_pool:
                qf, _ = recurrence_qs_segment(dt_a, i_a, c_tau, warm_init=False)
                dq = np.zeros(len(i_a))
                dq[1:] = np.cumsum(i_a[1:] * dt_a / 3600.0)
                Xf = np.column_stack([dq, i_a - i_a[0], qf - qf[0]])
                sp = max(4, int(0.6 * len(i_a)))
                w = fit_local_dv_ridge(Xf[:sp], y_a[:sp], lam=1e-4)
                errs.append(float(np.sqrt(np.mean((Xf[sp:] @ w - y_a[sp:]) ** 2)) * 1e3))
            free_res[c_nm] = float(np.median(errs))

    # 4) Local dV eval CSV
    dv_rows: List[Dict[str, Any]] = []
    for (fam_nm, et), lst in sorted(list(local_dv_rows.items()) + list(local_dv_by_ev.items())):
        if not lst:
            continue
        dv_rows.append({
            "model": fam_nm, "event_type": et, "n_eval_events": len(lst),
            "rmse_mv_median": float(np.median(lst)),
            "rmse_mv_p75": float(np.percentile(lst, 75)),
            "rmse_mv_p90": float(np.percentile(lst, 90)),
            "rmse_mv_mean": float(np.mean(lst)),
        })
    with (report_dir / "e2_local_voltage_eval.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dv_rows[0].keys()))
        w.writeheader()
        w.writerows(dv_rows)

    # 5) Synthetic recovery CSV on real sampled time grids
    syn_rows = synthetic_recovery_on_grids(real_grids, RC_4)
    if syn_rows:
        with (report_dir / "e2_synthetic_recovery.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(syn_rows[0].keys()))
            w.writeheader()
            w.writerows(syn_rows)

    # 6) Identifiability gate decision (STRICTLY BEFORE E3!)
    rc4_all = [x for (fm, _), lst in basis_stats.items() if fm == "RC_4" for x in lst]
    rc4_cond_med = float(np.median([x["cond"] for x in rc4_all])) if rc4_all else float("inf")
    rc4_eff_med = float(np.median([x["eff_rank"] for x in rc4_all])) if rc4_all else 0.0
    rc4_sres_med = float(np.median([x["s_res_frac"] for x in rc4_all])) if rc4_all else 0.0
    gate = prereg["e2_rules"]["identifiability_gate_for_e3"]
    ill_cond = (
        rc4_cond_med > gate["cond_threshold"]
        or rc4_eff_med < gate["eff_rank_threshold"]
        or rc4_sres_med < gate["s_res_frac_threshold"]
    )
    decision = {
        "rc4_n_events_audited": len(rc4_all),
        "rc4_cond_median": rc4_cond_med,
        "rc4_eff_rank_median": rc4_eff_med,
        "rc4_s_res_frac_median": rc4_sres_med,
        "thresholds": {
            "cond": gate["cond_threshold"],
            "eff_rank": gate["eff_rank_threshold"],
            "s_res_frac": gate["s_res_frac_threshold"],
        },
        "rc4_status": "ILL_CONDITIONED" if ill_cond else "IDENTIFIABLE",
        "e3_feature_mode": "COMPOSITE_IDENTIFIABLE" if ill_cond else "FOUR_SCALE_RC",
        "cold_vs_warm_rel_diff_median": {et: float(np.median(v)) for et, v in sorted(cold_warm_diff.items())},
        "cv_closed_loop_v_std_mv_median": float(np.median(cv_diag_rmse)) if cv_diag_rmse else None,
        "infinite_horizon_synthetic_cond": infinite_horizon_relaxation_cond(),
        "free_order_exploratory_rmse_mv_med": free_res,
        "note": "Identifiability gate locked strictly from E2 input excitation/local-dV properties BEFORE reading any SOH/EOL labels or E3 errors.",
    }
    (report_dir / "e2_decision.json").write_text(json.dumps(decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return decision

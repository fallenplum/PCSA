"""Train_578-only lossless raw c=1..50 extractor for W1/W2(C0,C)/W3.

Strictly enforces:
  - Reads ONLY local off-repo raw_c1_100_train578/cell_000..577.{npz,json}
  - Uses ONLY cycles 1 <= c <= 50 (verified by hard c>50 perturbation test)
  - ZERO access to VAL_183, Test_171, or any future SOH/EOL labels
  - Exports compact anonymized NPZ+JSON bundle for server-side evaluation
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

from scripts.phase_response_audit.e1_audit import segment_cycle_runs
from scripts.phase_response_audit.e2_identifiability import (
    RC_2,
    col_normalized_metrics,
    compute_qs_full_cycle,
    fit_local_dv_ridge,
)
from scripts.phase_response_audit.raw_cache import load_cell_cycles

EVENT_TYPES: Tuple[str, ...] = ("chg_stop", "dis_stop", "loaded_step")
W3_EPI_SEEDS: Tuple[int, ...] = tuple(range(74001, 74021))
W3_D_RESP_DIRECT = 3   # [dV(10s)/dI, dV(30s)/dI, (dV(30s)-dV(10s))/dI]
W3_D_RESP_RC2 = 3      # [r0, r_fast(10s), r_slow(900s)]


def map_chemistry_family(cathode: str) -> str:
    c = str(cathode).upper()
    if "LFP" in c or "LIFEPO4" in c:
        return "LFP"
    if "NCA" in c:
        return "NCA"
    if "LCO" in c or "LICOO2" in c:
        return "LCO"
    if "NMC" in c or "NCM" in c or "LINI" in c:
        return "NMC"
    return "OTHER"


def _causal_spike_hold(vals: Sequence[float], max_drop: float = 0.03) -> List[float]:
    if len(vals) <= 1:
        return list(vals)
    fixed = list(vals)
    for i in range(1, len(vals)):
        if vals[i - 1] - vals[i] > max_drop:
            fixed[i] = fixed[i - 1]
    return fixed


def _theil_sen_slope(x: np.ndarray, y: np.ndarray) -> float:
    n = int(x.size)
    if n < 2:
        return float("nan")
    slopes: List[float] = []
    for i in range(n):
        dx = x[i + 1 :] - x[i]
        ok = np.abs(dx) > 1e-12
        if ok.any():
            slopes.extend(((y[i + 1 :][ok] - y[i]) / dx[ok]).tolist())
    return float(np.median(slopes)) if slopes else float("nan")


def extract_early_soh_and_c(
    meta: Dict[str, Any],
    cycles: Dict[int, Dict[str, np.ndarray]],
    max_s: int = 50,
) -> Dict[str, Any]:
    """Strictly causal c<=50 SOH, C0(13d), anchor(4d), and soh_hist(37d) from raw cache."""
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

    # Strictly iterate c in 1..max_s ONLY (never touch c > max_s!)
    obs_cns: List[int] = []
    obs_raw_soh: List[float] = []
    obs_valid: List[bool] = []
    qd_slot = np.full(max_s, np.nan, dtype=np.float64)
    chg_i_vals: List[np.ndarray] = []
    dis_i_vals: List[np.ndarray] = []
    temp_vals: List[np.ndarray] = []
    chg_plat_c: List[float] = []
    dis_plat_c: List[float] = []

    for c in range(1, max_s + 1):
        cd = cycles.get(c)
        if cd is None:
            continue
        qd = cd["discharge_capacity_in_Ah"]
        if qd.size > 0:
            fin = qd[np.isfinite(qd) & (qd >= 0.0)]
            qmax = float(fin.max()) if fin.size > 0 else 0.0
        else:
            qmax = 0.0
        obs_cns.append(c)
        obs_raw_soh.append(qmax / q_label)
        ok_q = bool(qmax > 0.0 and math.isfinite(qmax))
        obs_valid.append(ok_q)
        if ok_q:
            qd_slot[c - 1] = qmax

        i_a = cd["current_in_A"]
        if i_a.size > 0:
            i_c = i_a / q_nom_raw
            if c <= 10:
                cm = np.isfinite(i_c) & (i_c >= 0.02)
                dm = np.isfinite(i_c) & (i_c <= -0.02)
                if cm.any():
                    chg_i_vals.append(np.abs(i_c[cm]))
                if dm.any():
                    dis_i_vals.append(np.abs(i_c[dm]))
            t = cd["time_in_s"]
            if t.size == i_c.size and t.size >= 3:
                seg = segment_cycle_runs(t, i_c)
                if seg["valid"]:
                    for r in seg["runs"]:
                        if r["n"] >= 3 and r["dur"] >= 60.0 and abs(r["k"]) == 1 and abs(r["med_i"]) >= 0.05:
                            if r["k"] == 1:
                                chg_plat_c.append(r["med_i"])
                            else:
                                dis_plat_c.append(r["med_i"])
        tp = cd["temperature_in_C"]
        if tp.size > 0:
            tf = tp[np.isfinite(tp)]
            if tf.size > 0:
                temp_vals.append(tf)

    fixed_obs = _causal_spike_hold(obs_raw_soh, max_drop=0.03)
    soh_early = np.full(max_s, np.nan, dtype=np.float64)
    soh_early_raw = np.full(max_s, np.nan, dtype=np.float64)
    soh_early_valid = np.zeros(max_s, dtype=bool)
    for cn, sv, rv, ok_q in zip(obs_cns, fixed_obs, obs_raw_soh, obs_valid):
        if ok_q and math.isfinite(sv) and sv > 0.0:
            soh_early[cn - 1] = sv
            soh_early_raw[cn - 1] = rv
            soh_early_valid[cn - 1] = True

    chg_cr = math.log1p(float(np.median(np.concatenate(chg_i_vals)))) if chg_i_vals else float("nan")
    dis_cr = math.log1p(float(np.median(np.concatenate(dis_i_vals)))) if dis_i_vals else float("nan")
    temp_med = float(np.median(np.concatenate(temp_vals))) if temp_vals else float("nan")
    temp_fin = 1.0 if math.isfinite(temp_med) else 0.0

    c0 = np.array([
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

    # Causal anchor a_50 (exact c=50 else latest valid <= 50)
    anc_slot = None
    for s in range(max_s - 1, -1, -1):
        if math.isfinite(qd_slot[s]) and qd_slot[s] > 0.0:
            anc_slot = s
            break
    if anc_slot is not None:
        a_50 = float(qd_slot[anc_slot] / q_label)
        fb_age = float((max_s - (anc_slot + 1)) / float(max_s))
        a_val = 1.0
    else:
        a_50, fb_age, a_val = float("nan"), 1.0, 0.0
    anchor4 = np.array([0.5, a_50, fb_age, a_val], dtype=np.float64)

    # Window A (1..10) & B (41..50), min 8 valid points
    va = soh_early_valid[0:10]
    vb = soh_early_valid[40:50]
    a_ok = int(va.sum()) >= 8
    b_ok = int(vb.sum()) >= 8
    A_val = float(np.mean(soh_early[0:10][va])) if a_ok else float("nan")
    B_val = float(np.mean(soh_early[40:50][vb])) if b_ok else float("nan")
    AB_val = (A_val - B_val) if (a_ok and b_ok) else float("nan")

    # 10 x 5-cycle means & valid rates
    m5 = np.full(10, np.nan, dtype=np.float64)
    r5 = np.zeros(10, dtype=np.float64)
    for b_i in range(10):
        sl_v = soh_early_valid[b_i * 5 : (b_i + 1) * 5]
        r5[b_i] = float(sl_v.sum()) / 5.0
        if sl_v.any():
            m5[b_i] = float(np.mean(soh_early[b_i * 5 : (b_i + 1) * 5][sl_v]))

    v_idx = np.flatnonzero(soh_early_valid)
    if v_idx.size > 0:
        sv_all = soh_early[v_idx]
        s_std = float(np.std(sv_all))
        qs = np.percentile(sv_all, [10, 25, 50, 75, 90])
        ts_sl = _theil_sen_slope((v_idx + 1).astype(np.float64), sv_all)
        s_first = float(sv_all[0])
        s_last = float(sv_all[-1])
        s_diff = s_last - s_first
    else:
        s_std = ts_sl = s_first = s_last = s_diff = float("nan")
        qs = np.full(5, np.nan, dtype=np.float64)
    h1_v = soh_early_valid[:25]
    h2_v = soh_early_valid[25:50]
    h1_m = float(np.mean(soh_early[:25][h1_v])) if h1_v.any() else float("nan")
    h2_m = float(np.mean(soh_early[25:50][h2_v])) if h2_v.any() else float("nan")
    h_diff = (h2_m - h1_m) if (math.isfinite(h1_m) and math.isfinite(h2_m)) else float("nan")

    soh_hist = np.concatenate([
        np.array([A_val, B_val, AB_val], dtype=np.float64),
        m5,
        r5,
        np.array([s_std, qs[0], qs[1], qs[2], qs[3], qs[4], ts_sl, float(v_idx.size) / float(max_s), s_first, s_last, s_diff, h1_m, h2_m, h_diff], dtype=np.float64),
    ])
    assert soh_hist.shape == (37,)

    # Sub-window noise proxy: (mean(1..5)-mean(6..10)), (mean(41..45)-mean(46..50))
    def _sub_diff(lo: int) -> float:
        m1 = soh_early_valid[lo : lo + 5]
        m2 = soh_early_valid[lo + 5 : lo + 10]
        if int(m1.sum()) >= 4 and int(m2.sum()) >= 4:
            return float(np.mean(soh_early[lo : lo + 5][m1]) - np.mean(soh_early[lo + 5 : lo + 10][m2]))
        return float("nan")

    return {
        "c0": c0,
        "anchor4": anchor4,
        "soh_hist": soh_hist,
        "soh_early": soh_early,
        "soh_early_raw": soh_early_raw,
        "soh_early_valid": soh_early_valid,
        "A": A_val, "B": B_val, "A_ok": a_ok, "B_ok": b_ok,
        "a_50": a_50,
        "sub_diff_A": _sub_diff(0),
        "sub_diff_B": _sub_diff(40),
        "nominal": {
            "cathode": str(meta.get("cathode_material") or ""),
            "anode": str(meta.get("anode_material") or ""),
            "q_nom_raw": q_nom_raw,
            "dod": dod,
            "vmin": vmin,
            "vmax": vmax,
            "chg_plat_med": float(np.median(chg_plat_c)) if chg_plat_c else float("nan"),
            "dis_plat_med": float(np.median(dis_plat_c)) if dis_plat_c else float("nan"),
        },
        "early_wave_digest": hashlib.sha256(
            np.nan_to_num(soh_early, nan=-1.0).round(5).tobytes()
        ).hexdigest()[:16],
    }


def _extract_w3_events_for_cell(
    meta: Dict[str, Any],
    cycles: Dict[int, Dict[str, np.ndarray]],
    max_s: int = 50,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, int]]:
    """Extract every valid chg_stop / dis_stop / loaded_step event in c=1..50 using raw timestamps."""
    q_nom = float(meta["nominal_capacity_in_Ah"])
    vmax = float(meta.get("max_voltage_limit_in_V") if meta.get("max_voltage_limit_in_V") is not None else 4.2)
    by_et: Dict[str, List[Dict[str, Any]]] = {et: [] for et in EVENT_TYPES}
    excl = Counter()

    for c in range(1, max_s + 1):
        cd = cycles.get(c)
        if cd is None:
            continue
        t = cd["time_in_s"]
        i_a = cd["current_in_A"]
        v_v = cd["voltage_in_V"]
        temp_c = cd["temperature_in_C"]
        if t.size < 6 or i_a.size != t.size or v_v.size != t.size:
            continue
        i_c = i_a / q_nom
        seg = segment_cycle_runs(t, i_c)
        if not seg["valid"]:
            continue
        runs = seg["runs"]
        cont = seg["cont"]
        st = seg["st"]

        # Precompute RC_2 on continuous segments ONLY for secondary response
        q_rc2, _, cont_rc2 = compute_qs_full_cycle(t, i_c, RC_2, warm_init=False)

        # Track same-direction step cumulative capacity q_pos = integral |i_c| dt / 3600 from segment start
        seg_q_cum = np.zeros(t.size, dtype=np.float64)
        for k in range(1, t.size):
            if bool(cont[k - 1]) and st[k] == st[k - 1] and abs(int(st[k])) == 1:
                seg_q_cum[k] = seg_q_cum[k - 1] + abs(float(i_c[k])) * float(t[k] - t[k - 1]) / 3600.0
            else:
                seg_q_cum[k] = 0.0

        last_load_run: Optional[Dict[str, Any]] = None
        for r in runs:
            u, v, k, n_r, dur = r["u"], r["v"], r["k"], r["n"], r["dur"]
            ev_type: Optional[str] = None
            if k == 0 and n_r >= 3 and dur >= 30.0:
                if u == 0 or last_load_run is None or last_load_run["v"] != u:
                    excl["cycle_start_rest_or_no_preload"] += 1
                elif not (u >= 3 and bool(cont[u - 3 : u].all()) and abs(int(st[u - 1])) == 1 and bool((st[u - 3 : u] == st[u - 1]).all())):
                    excl["gap_or_unstable_preload"] += 1
                else:
                    ev_type = "chg_stop" if int(st[u - 1]) == 1 else "dis_stop"
            elif abs(k) == 1 and n_r >= 3:
                if last_load_run is not None and last_load_run["v"] == u and u >= 3 and bool(cont[u - 3 : u].all()) and bool((st[u - 3 : u] == st[u - 1]).all()):
                    if abs(r["med_i"] * k - last_load_run["k"] * last_load_run["med_i"]) >= 0.10:
                        ev_type = "loaded_step"

            if ev_type is not None:
                excl["raw_candidate_" + ev_type] += 1
                # Exclude CV closed-loop / uncertain CV near vmax during charge
                pre_v = v_v[u - 3 : u]
                pre_i = i_c[u - 3 : u]
                if not (np.all(np.isfinite(pre_v)) and np.all(np.isfinite(pre_i))):
                    excl["nonfinite_pre"] += 1
                else:
                    i_pre = float(np.median(pre_i))
                    i_post = float(np.median(i_c[u : min(v, u + 3)]))
                    di = i_post - i_pre
                    pre_sign = 1 if i_pre >= 0.02 else (-1 if i_pre <= -0.02 else 0)
                    post_sign = 1 if i_post >= 0.02 else (-1 if i_post <= -0.02 else 0)
                    step_dir = 1 if di > 0 else -1

                    is_cv = False
                    if pre_sign == 1 and float(np.max(pre_v)) >= vmax - 0.05:
                        # Either decaying current near vmax or uncertain CV
                        if (abs(pre_i[-1]) < 0.92 * max(abs(pre_i[0]), 1e-6)) or (float(np.std(pre_v)) < 0.005):
                            excl["cv_closed_loop"] += 1
                            is_cv = True
                        else:
                            excl["cv_uncertain"] += 1
                            is_cv = True
                    if not is_cv:
                        if abs(di) < 0.10:
                            excl["small_di_lt_010C"] += 1
                        elif (v - u) < 3 or (float(t[v - 1] - t[u]) < 25.0):
                            excl["short_window_lt_25s"] += 1
                        else:
                            # Clean 30s window from u (no secondary switch, no gap)
                            t_rel = t[u:v] - t[u]
                            idx1_rel = int(np.argmin(np.abs(t_rel - 10.0)))
                            idx2_rel = int(np.argmin(np.abs(t_rel - 30.0)))
                            ok_t1 = abs(float(t_rel[idx1_rel]) - 10.0) <= 2.0
                            ok_t2 = abs(float(t_rel[idx2_rel]) - 30.0) <= 5.0
                            if not (ok_t1 and ok_t2 and idx1_rel != idx2_rel):
                                excl["missing_10s_or_30s_pt"] += 1
                            else:
                                i1 = u + idx1_rel
                                i2 = u + idx2_rel
                                if not (bool(cont[u - 1 : i2].all()) and math.isfinite(float(v_v[i1])) and math.isfinite(float(v_v[i2]))):
                                    excl["gap_or_nan_in_30s"] += 1
                                else:
                                    # Also verify post-window up to max(30s, t[i2]) has no internal switch
                                    v_base = float(np.median(pre_v))
                                    dv10 = float(v_v[i1] - v_base)
                                    dv30 = float(v_v[i2] - v_base)
                                    resp_dir = np.array([dv10 / di, dv30 / di, (dv30 - dv10) / di], dtype=np.float64)
                                    if not np.all(np.isfinite(resp_dir)):
                                        excl["nonfinite_resp"] += 1
                                    else:
                                        # Prior 60s current history (if available contiguously)
                                        lo60 = int(np.searchsorted(t[:u], t[u] - 60.0, side="left"))
                                        has_h60 = (lo60 < u - 2) and bool(cont[lo60 : u].all())
                                        h60_mean = float(np.mean(i_c[lo60:u])) if has_h60 else float("nan")
                                        h60_std = float(np.std(i_c[lo60:u])) if has_h60 else float("nan")
                                        pre_dur = float(t[u - 1] - t[last_load_run["u"]]) if last_load_run is not None else float("nan")
                                        t_ev = float(temp_c[u]) if (temp_c.size == t.size and math.isfinite(float(temp_c[u]))) else float("nan")
                                        q_pos = float(seg_q_cum[u - 1])  # causal Q/Q_nom up to event onset

                                        # Secondary RC_2 ridge fit on [u-3 .. i2] (gated on >=6 pts & cond<=25)
                                        rc2_ok = False
                                        rc2_resp = np.full(W3_D_RESP_RC2, np.nan, dtype=np.float64)
                                        rc2_cond = float("nan")
                                        rc2_rmse_mv = float("nan")
                                        win_lo = u - 3
                                        win_hi = i2 + 1
                                        if (win_hi - win_lo) >= 6 and bool(cont_rc2[win_lo : win_hi - 1].all()) and bool(np.all(np.isfinite(q_rc2[win_lo:win_hi]))):
                                            dq_loc = np.zeros(win_hi - win_lo, dtype=np.float64)
                                            dq_loc[1:] = np.cumsum(i_c[win_lo + 1 : win_hi] * np.diff(t[win_lo:win_hi]) / 3600.0)
                                            dq_m = q_rc2[win_lo:win_hi] - q_rc2[win_lo]
                                            di_v = i_c[win_lo:win_hi] - i_c[win_lo]
                                            dv_v = v_v[win_lo:win_hi] - v_v[win_lo]
                                            cm = col_normalized_metrics(dq_m)
                                            rc2_cond = float(cm["cond"])
                                            if math.isfinite(rc2_cond) and rc2_cond <= 25.0 and cm["near_zero_cols"] == 0 and np.all(np.isfinite(dv_v)):
                                                X_r = np.column_stack([dq_loc, di_v, dq_m])
                                                w_r = fit_local_dv_ridge(X_r, dv_v, lam=1e-2)
                                                if np.all(np.isfinite(w_r)):
                                                    rc2_resp = np.clip(w_r[1:4], -2.0, 2.0)
                                                    rc2_rmse_mv = float(np.sqrt(np.mean((X_r @ w_r - dv_v) ** 2)) * 1000.0)
                                                    rc2_ok = True

                                        excl["kept_" + ev_type] += 1
                                        by_et[ev_type].append({
                                            "cycle": int(c),
                                            "u": int(u),
                                            "i_pre": i_pre,
                                            "i_post": i_post,
                                            "di": di,
                                            "pre_sign": pre_sign,
                                            "post_sign": post_sign,
                                            "step_dir": step_dir,
                                            "q_pos": q_pos,
                                            "pre_dur_s": pre_dur,
                                            "has_h60": float(has_h60),
                                            "h60_mean": h60_mean,
                                            "h60_std": h60_std,
                                            "temp_c": t_ev,
                                            "resp_dir": resp_dir,
                                            "rc2_ok": rc2_ok,
                                            "rc2_resp": rc2_resp,
                                            "rc2_cond": rc2_cond,
                                            "rc2_rmse_mv": rc2_rmse_mv,
                                            # Store raw local design for past-to-future dV generalization test
                                            "dt_10": float(t_rel[idx1_rel]),
                                            "dt_30": float(t_rel[idx2_rel]),
                                            "dv_10": dv10,
                                            "dv_30": dv30,
                                        })

            if abs(k) == 1 and n_r >= 3:
                last_load_run = r
    return by_et, dict(excl)


def match_events_bipartite(
    early: List[Dict[str, Any]],
    late: List[Dict[str, Any]],
    *,
    tol_ipre: float = 0.05,
    tol_ipost: float = 0.05,
    tol_di: float = 0.10,
    tol_qpos: float = 0.05,
    coarse_only: bool = False,
    target_k: Optional[int] = None,
) -> List[Tuple[int, int, float]]:
    """Max-cardinality min-cost bipartite matching (NO voltage, NO future labels)."""
    ne, nl = len(early), len(late)
    if ne == 0 or nl == 0:
        return []
    BIG = 1e6
    UNMATCH = 1e3
    C = np.full((ne, nl + ne), UNMATCH, dtype=np.float64)
    C[:, :nl] = BIG
    feas = False
    for i, e in enumerate(early):
        for j, l in enumerate(late):
            if (e["pre_sign"] != l["pre_sign"]) or (e["post_sign"] != l["post_sign"]) or (e["step_dir"] != l["step_dir"]):
                continue
            if coarse_only:
                # Distance uses cycle-number proximity only (deterministic, zero voltage/label)
                d_cyc = abs(float(l["cycle"] - e["cycle"]) - 25.0) / 50.0
                C[i, j] = d_cyc + 1e-12 * (e["cycle"] * 1000.0 + l["cycle"] + i * 0.01 + j * 0.0001)
                feas = True
            else:
                dip = abs(e["i_pre"] - l["i_pre"])
                dio = abs(e["i_post"] - l["i_post"])
                ddi = abs(e["di"] - l["di"])
                dqp = abs(e["q_pos"] - l["q_pos"])
                if dip <= tol_ipre + 1e-12 and dio <= tol_ipost + 1e-12 and ddi <= tol_di + 1e-12 and dqp <= tol_qpos + 1e-12:
                    d2 = (dip / tol_ipre) ** 2 + (dio / tol_ipost) ** 2 + (ddi / tol_di) ** 2 + (dqp / tol_qpos) ** 2
                    C[i, j] = d2 + 1e-12 * (e["cycle"] * 1000.0 + l["cycle"] + i * 0.01 + j * 0.0001)
                    feas = True
    if not feas:
        return []
    ri, ci = linear_sum_assignment(C)
    pairs = [(int(i), int(j), float(C[i, j])) for i, j in zip(ri, ci) if j < nl and C[i, j] < UNMATCH - 1.0]
    pairs.sort(key=lambda x: (x[2], early[x[0]]["cycle"], late[x[1]]["cycle"]))
    if target_k is not None and len(pairs) > target_k:
        pairs = pairs[:target_k]
    return pairs


def _summarize_w3_pairs(
    early: List[Dict[str, Any]],
    late: List[Dict[str, Any]],
    pairs: List[Tuple[int, int, float]],
    cell_idx: int,
    ei: int,
    *,
    use_rc2: bool = False,
) -> Optional[Dict[str, np.ndarray]]:
    if use_rc2:
        pairs = [(i, j, d) for i, j, d in pairs if early[i]["rc2_ok"] and late[j]["rc2_ok"]]
    if len(pairs) < 2:
        return None
    ec = {early[i]["cycle"] for i, _, _ in pairs}
    lc = {late[j]["cycle"] for _, j, _ in pairs}
    if len(ec) < 2 or len(lc) < 2:
        return None

    r_key = "rc2_resp" if use_rc2 else "resp_dir"
    re = np.stack([early[i][r_key] for i, _, _ in pairs], axis=0)   # [M, 3]
    rl = np.stack([late[j][r_key] for _, j, _ in pairs], axis=0)    # [M, 3]
    dists = np.array([d for _, _, d in pairs], dtype=np.float64)

    # E0: non-voltage sampling/excitation/matching metadata (16d)
    e_objs = [early[i] for i, _, _ in pairs]
    l_objs = [late[j] for _, j, _ in pairs]
    all_objs = e_objs + l_objs
    pre_durs = [o["pre_dur_s"] for o in all_objs if math.isfinite(o["pre_dur_s"])]
    h60_m = [o["h60_mean"] for o in all_objs if math.isfinite(o["h60_mean"])]
    h60_s = [o["h60_std"] for o in all_objs if math.isfinite(o["h60_std"])]
    temps = [o["temp_c"] for o in all_objs if math.isfinite(o["temp_c"])]
    e0 = np.array([
        1.0,
        float(len(pairs)),
        float(np.mean(dists)),
        float(np.mean([o["pre_sign"] for o in all_objs])),
        float(np.mean([o["step_dir"] for o in all_objs])),
        float(np.mean([o["q_pos"] for o in all_objs])),
        float(np.mean([o["q_pos"] for o in l_objs]) - np.mean([o["q_pos"] for o in e_objs])),
        math.log1p(max(float(np.median(pre_durs)), 0.0)) if pre_durs else 0.0,
        float(np.mean([o["has_h60"] for o in all_objs])),
        float(np.median(h60_m)) if h60_m else 0.0,
        float(np.median(h60_s)) if h60_s else 0.0,
        float(np.median([o["i_pre"] for o in all_objs])),
        float(np.median([o["i_post"] for o in all_objs])),
        float(np.median([o["di"] for o in all_objs])),
        float(np.mean([o["di"] for o in l_objs]) - np.mean([o["di"] for o in e_objs])),
        float(np.median(temps)) if temps else 0.0,
    ], dtype=np.float64)

    # E1: unordered pooled stats (median, IQR, MAD) -> 9d (strictly invariant to e<->l swap!)
    pooled = np.concatenate([re, rl], axis=0)
    p_med = np.median(pooled, axis=0)
    p_iqr = np.percentile(pooled, 75, axis=0) - np.percentile(pooled, 25, axis=0)
    p_mad = np.median(np.abs(pooled - p_med[None, :]), axis=0)
    e1_extra = np.concatenate([p_med, p_iqr, p_mad])

    # E2: directional late - early median + Theil-Sen slope over real cycle gaps -> 6d
    diffs = rl - re
    c_gap = np.array([float(late[j]["cycle"] - early[i]["cycle"]) for i, j, _ in pairs], dtype=np.float64)
    med_diff = np.median(diffs, axis=0)
    # Pairwise cycle-normalized slopes (robust median)
    slopes = np.median(diffs / np.maximum(c_gap[:, None], 1.0), axis=0) * 25.0  # per 25 cycles
    e2_extra = np.concatenate([med_diff, slopes])

    # E_pi: 20 repeats randomly swapping (early <-> late) grouped by (c_e, c_l) cycle pair
    cyc_keys = sorted({(early[i]["cycle"], late[j]["cycle"]) for i, j, _ in pairs})
    epi_extra = np.zeros((len(W3_EPI_SEEDS), 6), dtype=np.float64)
    for si, sd in enumerate(W3_EPI_SEEDS):
        rng = np.random.default_rng([sd, cell_idx, ei])
        flip_map = {ck: bool(rng.random() < 0.5) for ck in cyc_keys}
        sign = np.array([-1.0 if flip_map[(early[i]["cycle"], late[j]["cycle"])] else 1.0 for i, j, _ in pairs], dtype=np.float64)
        df = diffs * sign[:, None]
        epi_extra[si] = np.concatenate([np.median(df, axis=0), np.median(df / np.maximum(c_gap[:, None], 1.0), axis=0) * 25.0])

    # Repeatability metrics: split-half correlation & sign agreement across independent cycles
    split_e = np.array_split(np.arange(len(pairs)), 2)
    sh_diff1 = np.median(diffs[split_e[0]], axis=0) if len(split_e[0]) >= 1 else np.zeros(3)
    sh_diff2 = np.median(diffs[split_e[1]], axis=0) if len(split_e[1]) >= 1 else np.zeros(3)
    # Cycle-gap matched within-half repeatability
    return {
        "e0": e0,
        "e1_extra": e1_extra,
        "e2_extra": e2_extra,
        "epi_extra": epi_extra,
        "n_pairs": np.array(len(pairs), dtype=np.int32),
        "med_diff_10s": np.array(med_diff[0], dtype=np.float64),
        "med_diff_30s": np.array(med_diff[1], dtype=np.float64),
        "sh1_30s": np.array(sh_diff1[1], dtype=np.float64),
        "sh2_30s": np.array(sh_diff2[1], dtype=np.float64),
        "mean_abs_el_30s": np.array(float(np.median(np.abs(diffs[:, 1]))), dtype=np.float64),
        "mean_abs_di_gap": np.array(float(np.mean(c_gap)), dtype=np.float64),
        "h60_ok_frac": np.array(float(e0[8]), dtype=np.float64),
        "temp_diff_abs": np.array(
            float(np.median([abs(late[j]["temp_c"] - early[i]["temp_c"]) for i, j, _ in pairs if math.isfinite(early[i]["temp_c"]) and math.isfinite(late[j]["temp_c"])]))
            if any(math.isfinite(early[i]["temp_c"]) and math.isfinite(late[j]["temp_c"]) for i, j, _ in pairs)
            else float("nan"),
            dtype=np.float64,
        ),
        "dv_gen_info": np.array([
            float(np.sqrt(np.mean(((re[:, 1] - rl[:, 1]) * np.array([late[j]["di"] for _, j, _ in pairs]) * 1000.0) ** 2)))
            if len(pairs) > 0 else float("nan"),
        ], dtype=np.float64),
    }


def _within_half_abs_diff(evs: List[Dict[str, Any]], use_rc2: bool = False) -> Tuple[float, int]:
    """Match distinct cycles inside same half (c_a < c_b) with strict excitation tolerance."""
    if len(evs) < 2:
        return float("nan"), 0
    r_key = "rc2_resp" if use_rc2 else "resp_dir"
    used = set()
    diffs = []
    # Sort deterministically by cycle
    ev_s = sorted(evs, key=lambda x: (x["cycle"], x["u"]))
    for i in range(len(ev_s)):
        if i in used:
            continue
        if use_rc2 and not ev_s[i]["rc2_ok"]:
            continue
        best = None
        for j in range(i + 1, len(ev_s)):
            if j in used or ev_s[j]["cycle"] == ev_s[i]["cycle"]:
                continue
            if use_rc2 and not ev_s[j]["rc2_ok"]:
                continue
            a, b = ev_s[i], ev_s[j]
            if a["pre_sign"] != b["pre_sign"] or a["post_sign"] != b["post_sign"] or a["step_dir"] != b["step_dir"]:
                continue
            dip = abs(a["i_pre"] - b["i_pre"])
            dio = abs(a["i_post"] - b["i_post"])
            ddi = abs(a["di"] - b["di"])
            dqp = abs(a["q_pos"] - b["q_pos"])
            if dip <= 0.05 + 1e-12 and dio <= 0.05 + 1e-12 and ddi <= 0.10 + 1e-12 and dqp <= 0.05 + 1e-12:
                d2 = (dip / 0.05) ** 2 + (dio / 0.05) ** 2 + (ddi / 0.10) ** 2 + (dqp / 0.05) ** 2
                if best is None or d2 < best[0]:
                    best = (d2, j)
        if best is not None:
            j = best[1]
            used.add(i)
            used.add(j)
            diffs.append(abs(float(ev_s[j][r_key][1] - ev_s[i][r_key][1])))
    return (float(np.median(diffs)), len(diffs)) if diffs else (float("nan"), 0)


def build_local_c50_w3_bundle(
    cache_root: Path,
    assignment_csv: Path,
    out_npz: Path,
    *,
    run_causal_check: bool = True,
) -> Dict[str, Any]:
    """Extract c<=50 causal early SOH, C0, C, W1 consistency, and full W3 event bundle for Train_578."""
    with assignment_csv.open(encoding="utf-8", newline="") as f:
        assign = list(csv.DictReader(f))
    assert len(assign) == 578

    c0_all = np.zeros((578, 13), dtype=np.float64)
    anc_all = np.zeros((578, 4), dtype=np.float64)
    soh_hist_all = np.zeros((578, 37), dtype=np.float64)
    soh_early = np.full((578, 50), np.nan, dtype=np.float64)
    soh_early_raw = np.full((578, 50), np.nan, dtype=np.float64)
    soh_early_valid = np.zeros((578, 50), dtype=bool)
    A_arr = np.full(578, np.nan, dtype=np.float64)
    B_arr = np.full(578, np.nan, dtype=np.float64)
    A_ok = np.zeros(578, dtype=bool)
    B_ok = np.zeros(578, dtype=bool)
    a50_arr = np.full(578, np.nan, dtype=np.float64)
    sub_diff_A = np.full(578, np.nan, dtype=np.float64)
    sub_diff_B = np.full(578, np.nan, dtype=np.float64)

    # W3 arrays: [578, 3, ...]
    w3_valid = np.zeros((578, 3), dtype=bool)
    w3_e0 = np.zeros((578, 3, 16), dtype=np.float64)
    w3_e1_extra = np.zeros((578, 3, 9), dtype=np.float64)
    w3_e2_extra = np.zeros((578, 3, 6), dtype=np.float64)
    w3_epi_extra = np.zeros((578, 3, len(W3_EPI_SEEDS), 6), dtype=np.float64)
    w3_coarse_valid = np.zeros((578, 3), dtype=bool)
    w3_coarse_e1 = np.zeros((578, 3, 9), dtype=np.float64)
    w3_coarse_e2 = np.zeros((578, 3, 6), dtype=np.float64)
    w3_rc2_valid = np.zeros((578, 3), dtype=bool)
    w3_rc2_e0 = np.zeros((578, 3, 16), dtype=np.float64)
    w3_rc2_e1 = np.zeros((578, 3, 9), dtype=np.float64)
    w3_rc2_e2 = np.zeros((578, 3, 6), dtype=np.float64)
    w3_rc2_epi = np.zeros((578, 3, len(W3_EPI_SEEDS), 6), dtype=np.float64)
    w3_wide_valid = np.zeros((578, 3), dtype=bool)
    w3_npairs = np.zeros((578, 3), dtype=np.int32)
    w3_med_diff_30s = np.full((578, 3), np.nan, dtype=np.float64)
    w3_sh1_30s = np.full((578, 3), np.nan, dtype=np.float64)
    w3_sh2_30s = np.full((578, 3), np.nan, dtype=np.float64)
    w3_el_abs_30s = np.full((578, 3), np.nan, dtype=np.float64)
    w3_ee_abs_30s = np.full((578, 3), np.nan, dtype=np.float64)
    w3_ll_abs_30s = np.full((578, 3), np.nan, dtype=np.float64)
    w3_temp_diff_abs = np.full((578, 3), np.nan, dtype=np.float64)
    w3_dv_past_to_fut_mv = np.full((578, 3), np.nan, dtype=np.float64)

    excl_tot = Counter()
    nom_by_group: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    wave_digests: Dict[str, List[int]] = defaultdict(list)
    domains = np.empty(578, dtype="U16")
    groups = np.zeros(578, dtype=np.int64)
    max_causal_diff = 0.0

    for row in assign:
        idx = int(row["index"])
        domains[idx] = row["domain"]
        groups[idx] = int(row["group"])
        meta, cycles = load_cell_cycles(cache_root, idx)
        assert meta["name_sha256"] == row["name_sha256"] and int(meta["group"]) == int(row["group"])

        res_c = extract_early_soh_and_c(meta, cycles, max_s=50)
        c0_all[idx] = res_c["c0"]
        anc_all[idx] = res_c["anchor4"]
        soh_hist_all[idx] = res_c["soh_hist"]
        soh_early[idx] = res_c["soh_early"]
        soh_early_raw[idx] = res_c["soh_early_raw"]
        soh_early_valid[idx] = res_c["soh_early_valid"]
        A_arr[idx], B_arr[idx] = res_c["A"], res_c["B"]
        A_ok[idx], B_ok[idx] = res_c["A_ok"], res_c["B_ok"]
        a50_arr[idx] = res_c["a_50"]
        sub_diff_A[idx], sub_diff_B[idx] = res_c["sub_diff_A"], res_c["sub_diff_B"]
        nom_by_group[int(row["group"])].append(res_c["nominal"])
        wave_digests[res_c["early_wave_digest"]].append(idx)

        by_et, excl = _extract_w3_events_for_cell(meta, cycles, max_s=50)
        excl_tot.update(excl)

        for ei, et in enumerate(EVENT_TYPES):
            evs = by_et[et]
            early = [e for e in evs if 1 <= e["cycle"] <= 25]
            late = [e for e in evs if 26 <= e["cycle"] <= 50]
            pairs_s = match_events_bipartite(early, late, tol_ipre=0.05, tol_ipost=0.05, tol_di=0.10, tol_qpos=0.05)
            pairs_w = match_events_bipartite(early, late, tol_ipre=0.10, tol_ipost=0.10, tol_di=0.20, tol_qpos=0.10)
            if len(pairs_w) >= 2 and len({early[i]["cycle"] for i, _, _ in pairs_w}) >= 2 and len({late[j]["cycle"] for _, j, _ in pairs_w}) >= 2:
                w3_wide_valid[idx, ei] = True

            sm = _summarize_w3_pairs(early, late, pairs_s, idx, ei, use_rc2=False)
            if sm is not None:
                w3_valid[idx, ei] = True
                w3_e0[idx, ei] = sm["e0"]
                w3_e1_extra[idx, ei] = sm["e1_extra"]
                w3_e2_extra[idx, ei] = sm["e2_extra"]
                w3_epi_extra[idx, ei] = sm["epi_extra"]
                w3_npairs[idx, ei] = int(sm["n_pairs"])
                w3_med_diff_30s[idx, ei] = float(sm["med_diff_30s"])
                w3_sh1_30s[idx, ei] = float(sm["sh1_30s"])
                w3_sh2_30s[idx, ei] = float(sm["sh2_30s"])
                w3_el_abs_30s[idx, ei] = float(sm["mean_abs_el_30s"])
                w3_temp_diff_abs[idx, ei] = float(sm["temp_diff_abs"])
                w3_dv_past_to_fut_mv[idx, ei] = float(sm["dv_gen_info"][0])

                ee_m, ee_n = _within_half_abs_diff(early, use_rc2=False)
                ll_m, ll_n = _within_half_abs_diff(late, use_rc2=False)
                w3_ee_abs_30s[idx, ei] = ee_m
                w3_ll_abs_30s[idx, ei] = ll_m

                # Coarse matching with exact same pair count & same eligible cell!
                pairs_c = match_events_bipartite(early, late, coarse_only=True, target_k=int(sm["n_pairs"]))
                smc = _summarize_w3_pairs(early, late, pairs_c, idx, ei, use_rc2=False)
                if smc is not None and int(smc["n_pairs"]) == int(sm["n_pairs"]):
                    w3_coarse_valid[idx, ei] = True
                    w3_coarse_e1[idx, ei] = smc["e1_extra"]
                    w3_coarse_e2[idx, ei] = smc["e2_extra"]

                # Secondary RC_2 summary on same strict pairs
                sm_r = _summarize_w3_pairs(early, late, pairs_s, idx, ei, use_rc2=True)
                if sm_r is not None:
                    w3_rc2_valid[idx, ei] = True
                    w3_rc2_e0[idx, ei] = sm_r["e0"]
                    w3_rc2_e1[idx, ei] = sm_r["e1_extra"]
                    w3_rc2_e2[idx, ei] = sm_r["e2_extra"]
                    w3_rc2_epi[idx, ei] = sm_r["epi_extra"]

        # Hard c > 50 perturbation test on a deterministic subset of 12 cells across domains
        if run_causal_check and idx in {0, 5, 50, 100, 191, 250, 300, 350, 400, 450, 507, 576}:
            cycles_p = {k: {fk: (fv.copy() if k <= 50 else fv * 999.0 + 7.7) for fk, fv in v.items()} for k, v in cycles.items()}
            rc_p = extract_early_soh_and_c(meta, cycles_p, max_s=50)
            ev_p, _ = _extract_w3_events_for_cell(meta, cycles_p, max_s=50)
            d1 = float(np.max(np.abs(np.nan_to_num(rc_p["c0"], nan=-999.0) - np.nan_to_num(res_c["c0"], nan=-999.0))))
            d2 = float(np.max(np.abs(np.nan_to_num(rc_p["soh_hist"], nan=-999.0) - np.nan_to_num(res_c["soh_hist"], nan=-999.0))))
            d3 = 0.0 if all(len(ev_p[et]) == len(by_et[et]) for et in EVENT_TYPES) else 1.0
            max_causal_diff = max(max_causal_diff, d1, d2, d3)

    assert max_causal_diff == 0.0, f"c>50 causal perturbation FAILED: {max_causal_diff}"

    # W1 nominal within-group consistency audit (repeat groups >= 2)
    nom_audit = Counter()
    repeat_groups_n = 0
    for gid, items in nom_by_group.items():
        if len(items) < 2:
            continue
        repeat_groups_n += 1
        for k in ("cathode", "anode"):
            if len({x[k] for x in items}) > 1:
                nom_audit["diff_" + k] += 1
        for k, tol in (("q_nom_raw", 1e-4), ("dod", 1e-4), ("vmin", 1e-3), ("vmax", 1e-3), ("chg_plat_med", 0.05), ("dis_plat_med", 0.05)):
            vs = [x[k] for x in items if math.isfinite(x[k])]
            if len(vs) >= 2 and (max(vs) - min(vs)) > tol:
                nom_audit["diff_" + k] += 1
            elif len(vs) < len(items):
                nom_audit["missing_" + k] += 1
    dup_groups = sum(1 for v in wave_digests.values() if len(v) > 1)
    dup_cells = sum(len(v) for v in wave_digests.values() if len(v) > 1)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        c0=c0_all,
        anchor4=anc_all,
        soh_hist=soh_hist_all,
        soh_early=soh_early,
        soh_early_raw=soh_early_raw,
        soh_early_valid=soh_early_valid,
        A=A_arr, B=B_arr, A_ok=A_ok, B_ok=B_ok, a50=a50_arr,
        sub_diff_A=sub_diff_A, sub_diff_B=sub_diff_B,
        w3_valid=w3_valid, w3_e0=w3_e0, w3_e1_extra=w3_e1_extra, w3_e2_extra=w3_e2_extra, w3_epi_extra=w3_epi_extra,
        w3_coarse_valid=w3_coarse_valid, w3_coarse_e1=w3_coarse_e1, w3_coarse_e2=w3_coarse_e2,
        w3_rc2_valid=w3_rc2_valid, w3_rc2_e0=w3_rc2_e0, w3_rc2_e1=w3_rc2_e1, w3_rc2_e2=w3_rc2_e2, w3_rc2_epi=w3_rc2_epi,
        w3_wide_valid=w3_wide_valid, w3_npairs=w3_npairs,
        w3_med_diff_30s=w3_med_diff_30s, w3_sh1_30s=w3_sh1_30s, w3_sh2_30s=w3_sh2_30s,
        w3_el_abs_30s=w3_el_abs_30s, w3_ee_abs_30s=w3_ee_abs_30s, w3_ll_abs_30s=w3_ll_abs_30s,
        w3_temp_diff_abs=w3_temp_diff_abs, w3_dv_past_to_fut_mv=w3_dv_past_to_fut_mv,
        w3_epi_seeds=np.asarray(W3_EPI_SEEDS, dtype=np.int64),
        labels_accessed=np.asarray([False]),
        val_accessed=np.asarray([False]),
        test_accessed=np.asarray([False]),
    )

    h = hashlib.sha256()
    with out_npz.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    sha = h.hexdigest()

    # Summarize W3 repeatability per event type
    rep_summary = {}
    for ei, et in enumerate(EVENT_TYPES):
        vm = w3_valid[:, ei]
        sh_m = vm & np.isfinite(w3_sh1_30s[:, ei]) & np.isfinite(w3_sh2_30s[:, ei])
        ee_m = vm & np.isfinite(w3_ee_abs_30s[:, ei])
        ll_m = vm & np.isfinite(w3_ll_abs_30s[:, ei])
        if int(sh_m.sum()) >= 3:
            r_sh = float(spearmanr(w3_sh1_30s[sh_m, ei], w3_sh2_30s[sh_m, ei]).statistic)
            nz = (w3_sh1_30s[sh_m, ei] != 0) & (w3_sh2_30s[sh_m, ei] != 0)
            agree = float(np.mean(np.sign(w3_sh1_30s[sh_m, ei][nz]) == np.sign(w3_sh2_30s[sh_m, ei][nz]))) if nz.any() else float("nan")
        else:
            r_sh = agree = float("nan")
        dom_cov = {d: int((vm & (domains == d)).sum()) for d in sorted(set(domains.tolist()))}
        rep_summary[et] = {
            "n_strict_cells": int(vm.sum()),
            "n_coarse_cells": int(w3_coarse_valid[:, ei].sum()),
            "n_rc2_cells": int(w3_rc2_valid[:, ei].sum()),
            "n_wide_cells": int(w3_wide_valid[:, ei].sum()),
            "pairs_median": float(np.median(w3_npairs[vm, ei])) if vm.any() else 0.0,
            "el_abs_30s_med": float(np.median(w3_el_abs_30s[vm, ei])) if vm.any() else float("nan"),
            "ee_abs_30s_med": float(np.median(w3_ee_abs_30s[ee_m, ei])) if ee_m.any() else float("nan"),
            "ll_abs_30s_med": float(np.median(w3_ll_abs_30s[ll_m, ei])) if ll_m.any() else float("nan"),
            "split_half_spearman": r_sh,
            "split_half_sign_agree": agree,
            "dv_past_to_fut_rmse_mv_med": float(np.nanmedian(w3_dv_past_to_fut_mv[vm, ei])) if vm.any() else float("nan"),
            "domain_strict_cells": dom_cov,
        }

    meta_out = {
        "bundle_sha256": sha,
        "size_mb": round(out_npz.stat().st_size / (1024 * 1024), 3),
        "max_causal_diff": max_causal_diff,
        "A_ok_cells": int(A_ok.sum()),
        "B_ok_cells": int(B_ok.sum()),
        "AB_ok_cells": int((A_ok & B_ok).sum()),
        "repeat_groups_audited": repeat_groups_n,
        "nominal_consistency_flags": dict(nom_audit),
        "exact_early_soh_duplicate_buckets": dup_groups,
        "exact_early_soh_duplicate_cells": dup_cells,
        "w3_exclusions": dict(excl_tot),
        "w3_repeatability": rep_summary,
        "labels_accessed": False,
        "val_accessed": False,
        "test_accessed": False,
    }
    out_npz.with_suffix(".json").write_text(json.dumps(meta_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta_out

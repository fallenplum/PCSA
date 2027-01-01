"""Lossless Train_578 c=1..50 W3 event re-extraction with 3-stage audit:
  1. legacy_v1        : exact original logic for parity verification
  2. signed_step_only : fixes signed current reversal + requires 3 pre points in prior run
  3. strict_30s_fixed : signed_step_only + uninterrupted max(30s, t2) window + monotonic h60 segment

Reads ONLY off-repo raw_c1_100_train578 (c=1..50). ZERO VAL_183 / Test_171 / future label access.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import spearmanr

from scripts.phase_response_audit.e1_audit import segment_cycle_runs
from scripts.phase_response_audit.e2_identifiability import (
    RC_2,
    col_normalized_metrics,
    compute_qs_full_cycle,
    fit_local_dv_ridge,
)
from scripts.phase_response_audit.raw_cache import load_cell_cycles
from scripts.phase_wave_increment.local_raw_features import (
    EVENT_TYPES,
    W3_D_RESP_RC2,
    W3_EPI_SEEDS,
    _summarize_w3_pairs,
    _within_half_abs_diff,
    extract_early_soh_and_c,
    match_events_bipartite,
)
from scripts.phase_wave_increment.wave_pair_core import ASSIGN

W3_STAGES: Tuple[str, ...] = ("legacy_v1", "signed_step_only", "strict_30s_fixed")


def _extract_w3_events_from_prepared_cycle(
    c: int,
    t: np.ndarray,
    i_c: np.ndarray,
    v_v: np.ndarray,
    temp_c: np.ndarray,
    vmax: float,
    seg: Dict[str, Any],
    q_rc2: np.ndarray,
    cont_rc2: np.ndarray,
    seg_q_cum: np.ndarray,
    *,
    mode: str,
) -> Tuple[List[Tuple[str, Dict[str, Any]]], Dict[str, int]]:
    assert mode in W3_STAGES
    runs = seg["runs"]
    cont = seg["cont"]
    st = seg["st"]
    excl = Counter()
    found: List[Tuple[str, Dict[str, Any]]] = []

    last_load_run: Optional[Dict[str, Any]] = None
    for r in runs:
        u, v, k, n_r, dur = r["u"], r["v"], r["k"], r["n"], r["dur"]
        ev_type: Optional[str] = None
        if k == 0 and n_r >= 3 and dur >= 30.0:
            if u == 0 or last_load_run is None or last_load_run["v"] != u:
                excl["cycle_start_rest_or_no_preload"] += 1
            elif mode != "legacy_v1" and u - 3 < last_load_run["u"]:
                excl["pre_3pts_cross_prior_run"] += 1
            elif not (u >= 3 and bool(cont[u - 3 : u].all()) and abs(int(st[u - 1])) == 1 and bool((st[u - 3 : u] == st[u - 1]).all())):
                excl["gap_or_unstable_preload"] += 1
            else:
                ev_type = "chg_stop" if int(st[u - 1]) == 1 else "dis_stop"
        elif abs(k) == 1 and n_r >= 3:
            if last_load_run is not None and last_load_run["v"] == u and u >= 3 and bool(cont[u - 3 : u].all()) and bool((st[u - 3 : u] == st[u - 1]).all()):
                if mode == "legacy_v1":
                    if abs(r["med_i"] * k - last_load_run["k"] * last_load_run["med_i"]) >= 0.10:
                        ev_type = "loaded_step"
                else:
                    if u - 3 < last_load_run["u"]:
                        excl["pre_3pts_cross_prior_run"] += 1
                    else:
                        signed_step = abs(float(np.median(i_c[u : u + 3])) - float(np.median(i_c[u - 3 : u])))
                        if signed_step >= 0.10:
                            ev_type = "loaded_step"

        if ev_type is not None:
            excl["raw_candidate_" + ev_type] += 1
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
                    if (abs(pre_i[-1]) < 0.92 * max(abs(pre_i[0]), 1e-6)) or (float(np.std(pre_v)) < 0.005):
                        excl["cv_closed_loop"] += 1
                        is_cv = True
                    else:
                        excl["cv_uncertain"] += 1
                        is_cv = True

                if not is_cv:
                    min_dur_init = 25.0 if mode != "strict_30s_fixed" else 30.0
                    if abs(di) < 0.10:
                        excl["small_di_lt_010C"] += 1
                    elif (v - u) < 3 or (float(t[v - 1] - t[u]) < min_dur_init - (1e-9 if mode == "strict_30s_fixed" else 0.0)):
                        excl["short_window_lt_30s_or_early_switch" if mode == "strict_30s_fixed" else "short_window_lt_25s"] += 1
                    else:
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
                            win_ok = True
                            if mode == "strict_30s_fixed":
                                t_req = max(30.0, float(t_rel[idx2_rel]))
                                if float(t_rel[-1]) < t_req - 1e-9:
                                    excl["short_window_lt_30s_or_early_switch"] += 1
                                    win_ok = False
                                else:
                                    i_req_rel = int(np.searchsorted(t_rel, t_req - 1e-9, side="left"))
                                    if i_req_rel >= len(t_rel):
                                        excl["short_window_lt_30s_or_early_switch"] += 1
                                        win_ok = False
                                    else:
                                        i_req = u + i_req_rel
                                        if not (bool(cont[u - 1 : i_req].all()) and bool((st[u : i_req + 1] == st[u]).all())):
                                            excl["gap_or_switch_before_30s"] += 1
                                            win_ok = False
                            if win_ok:
                                if not (bool(cont[u - 1 : i2].all()) and math.isfinite(float(v_v[i1])) and math.isfinite(float(v_v[i2]))):
                                    excl["gap_or_nan_in_30s"] += 1
                                else:
                                    v_base = float(np.median(pre_v))
                                    dv10 = float(v_v[i1] - v_base)
                                    dv30 = float(v_v[i2] - v_base)
                                    resp_dir = np.array([dv10 / di, dv30 / di, (dv30 - dv10) / di], dtype=np.float64)
                                    if not np.all(np.isfinite(resp_dir)):
                                        excl["nonfinite_resp"] += 1
                                    else:
                                        if mode == "strict_30s_fixed":
                                            seg_start = u
                                            while seg_start > 0 and bool(cont[seg_start - 1]):
                                                seg_start -= 1
                                            if seg_start > 0:
                                                excl["nonmono_or_gap_h60_protected"] += 1
                                            lo60 = seg_start + int(np.searchsorted(t[seg_start:u], t[u] - 60.0, side="left"))
                                        else:
                                            lo60 = int(np.searchsorted(t[:u], t[u] - 60.0, side="left"))
                                        has_h60 = (lo60 < u - 2) and bool(cont[lo60:u].all())
                                        h60_mean = float(np.mean(i_c[lo60:u])) if has_h60 else float("nan")
                                        h60_std = float(np.std(i_c[lo60:u])) if has_h60 else float("nan")
                                        pre_dur = float(t[u - 1] - t[last_load_run["u"]]) if last_load_run is not None else float("nan")
                                        t_ev = float(temp_c[u]) if (temp_c.size == t.size and math.isfinite(float(temp_c[u]))) else float("nan")
                                        q_pos = float(seg_q_cum[u - 1])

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
                                        found.append((
                                            ev_type,
                                            {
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
                                                "dt_10": float(t_rel[idx1_rel]),
                                                "dt_30": float(t_rel[idx2_rel]),
                                                "dv_10": dv10,
                                                "dv_30": dv30,
                                            },
                                        ))

        if abs(k) == 1 and n_r >= 3:
            last_load_run = r
    return found, dict(excl)


def extract_w3_events_for_cell_mode(
    meta: Dict[str, Any],
    cycles: Dict[int, Dict[str, np.ndarray]],
    max_s: int = 50,
    mode: str = "strict_30s_fixed",
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, int]]:
    """Single-mode W3 event extraction using lossless raw timestamps (c=1..max_s ONLY)."""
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
        cont = seg["cont"]
        st = seg["st"]
        q_rc2, _, cont_rc2 = compute_qs_full_cycle(t, i_c, RC_2, warm_init=False)
        seg_q_cum = np.zeros(t.size, dtype=np.float64)
        for k in range(1, t.size):
            if bool(cont[k - 1]) and st[k] == st[k - 1] and abs(int(st[k])) == 1:
                seg_q_cum[k] = seg_q_cum[k - 1] + abs(float(i_c[k])) * float(t[k] - t[k - 1]) / 3600.0
        found, ex_c = _extract_w3_events_from_prepared_cycle(
            c, t, i_c, v_v, temp_c, vmax, seg, q_rc2, cont_rc2, seg_q_cum, mode=mode
        )
        excl.update(ex_c)
        for et, ev in found:
            by_et[et].append(ev)
    return by_et, dict(excl)


def _process_one_cell(task: Tuple[str, Dict[str, str]]) -> Dict[str, Any]:
    cache_root_s, row = task
    idx = int(row["index"])
    meta, cycles = load_cell_cycles(Path(cache_root_s), idx)
    assert meta["name_sha256"] == row["name_sha256"] and int(meta["group"]) == int(row["group"])
    res_c = extract_early_soh_and_c(meta, cycles, max_s=50)

    q_nom = float(meta["nominal_capacity_in_Ah"])
    vmax = float(meta.get("max_voltage_limit_in_V") if meta.get("max_voltage_limit_in_V") is not None else 4.2)
    by_mode: Dict[str, Dict[str, List[Dict[str, Any]]]] = {m: {et: [] for et in EVENT_TYPES} for m in W3_STAGES}
    excl_mode: Dict[str, Counter] = {m: Counter() for m in W3_STAGES}

    for c in range(1, 51):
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
        cont = seg["cont"]
        st = seg["st"]
        q_rc2, _, cont_rc2 = compute_qs_full_cycle(t, i_c, RC_2, warm_init=False)
        seg_q_cum = np.zeros(t.size, dtype=np.float64)
        for k in range(1, t.size):
            if bool(cont[k - 1]) and st[k] == st[k - 1] and abs(int(st[k])) == 1:
                seg_q_cum[k] = seg_q_cum[k - 1] + abs(float(i_c[k])) * float(t[k] - t[k - 1]) / 3600.0
        for m in W3_STAGES:
            found, ex_c = _extract_w3_events_from_prepared_cycle(
                c, t, i_c, v_v, temp_c, vmax, seg, q_rc2, cont_rc2, seg_q_cum, mode=m
            )
            excl_mode[m].update(ex_c)
            for et, ev in found:
                by_mode[m][et].append(ev)

    # Summarize matching coverage for ALL 3 stages + full arrays for strict_30s_fixed
    stage_valid: Dict[str, List[bool]] = {}
    stage_npairs: Dict[str, List[int]] = {}
    stage_events: Dict[str, List[int]] = {}
    for m in W3_STAGES:
        vm_l, np_l, ev_l = [], [], []
        for et in EVENT_TYPES:
            evs = by_mode[m][et]
            ev_l.append(len(evs))
            early = [e for e in evs if 1 <= e["cycle"] <= 25]
            late = [e for e in evs if 26 <= e["cycle"] <= 50]
            pairs_s = match_events_bipartite(early, late, tol_ipre=0.05, tol_ipost=0.05, tol_di=0.10, tol_qpos=0.05)
            ok_m = (
                len(pairs_s) >= 2
                and len({early[i]["cycle"] for i, _, _ in pairs_s}) >= 2
                and len({late[j]["cycle"] for _, j, _ in pairs_s}) >= 2
            )
            vm_l.append(bool(ok_m))
            np_l.append(int(len(pairs_s)) if ok_m else 0)
        stage_valid[m] = vm_l
        stage_npairs[m] = np_l
        stage_events[m] = ev_l

    # Full Stage C arrays (strict_30s_fixed)
    w3_out: Dict[str, Any] = {
        "valid": np.zeros(3, dtype=bool),
        "e0": np.zeros((3, 16), dtype=np.float64),
        "e1": np.zeros((3, 9), dtype=np.float64),
        "e2": np.zeros((3, 6), dtype=np.float64),
        "epi": np.zeros((3, len(W3_EPI_SEEDS), 6), dtype=np.float64),
        "coarse_valid": np.zeros(3, dtype=bool),
        "coarse_e1": np.zeros((3, 9), dtype=np.float64),
        "coarse_e2": np.zeros((3, 6), dtype=np.float64),
        "rc2_valid": np.zeros(3, dtype=bool),
        "rc2_e0": np.zeros((3, 16), dtype=np.float64),
        "rc2_e1": np.zeros((3, 9), dtype=np.float64),
        "rc2_e2": np.zeros((3, 6), dtype=np.float64),
        "rc2_epi": np.zeros((3, len(W3_EPI_SEEDS), 6), dtype=np.float64),
        "wide_valid": np.zeros(3, dtype=bool),
        "npairs": np.zeros(3, dtype=np.int32),
        "med_diff_30s": np.full(3, np.nan, dtype=np.float64),
        "sh1_30s": np.full(3, np.nan, dtype=np.float64),
        "sh2_30s": np.full(3, np.nan, dtype=np.float64),
        "el_abs_30s": np.full(3, np.nan, dtype=np.float64),
        "ee_abs_30s": np.full(3, np.nan, dtype=np.float64),
        "ll_abs_30s": np.full(3, np.nan, dtype=np.float64),
        "temp_diff_abs": np.full(3, np.nan, dtype=np.float64),
        "dv_past_to_fut_mv": np.full(3, np.nan, dtype=np.float64),
    }
    by_c = by_mode["strict_30s_fixed"]
    for ei, et in enumerate(EVENT_TYPES):
        evs = by_c[et]
        early = [e for e in evs if 1 <= e["cycle"] <= 25]
        late = [e for e in evs if 26 <= e["cycle"] <= 50]
        pairs_s = match_events_bipartite(early, late, tol_ipre=0.05, tol_ipost=0.05, tol_di=0.10, tol_qpos=0.05)
        pairs_w = match_events_bipartite(early, late, tol_ipre=0.10, tol_ipost=0.10, tol_di=0.20, tol_qpos=0.10)
        if len(pairs_w) >= 2 and len({early[i]["cycle"] for i, _, _ in pairs_w}) >= 2 and len({late[j]["cycle"] for _, j, _ in pairs_w}) >= 2:
            w3_out["wide_valid"][ei] = True
        sm = _summarize_w3_pairs(early, late, pairs_s, idx, ei, use_rc2=False)
        if sm is not None:
            w3_out["valid"][ei] = True
            w3_out["e0"][ei] = sm["e0"]
            w3_out["e1"][ei] = sm["e1_extra"]
            w3_out["e2"][ei] = sm["e2_extra"]
            w3_out["epi"][ei] = sm["epi_extra"]
            w3_out["npairs"][ei] = int(sm["n_pairs"])
            w3_out["med_diff_30s"][ei] = float(sm["med_diff_30s"])
            w3_out["sh1_30s"][ei] = float(sm["sh1_30s"])
            w3_out["sh2_30s"][ei] = float(sm["sh2_30s"])
            w3_out["el_abs_30s"][ei] = float(sm["mean_abs_el_30s"])
            w3_out["temp_diff_abs"][ei] = float(sm["temp_diff_abs"])
            w3_out["dv_past_to_fut_mv"][ei] = float(sm["dv_gen_info"][0])
            ee_m, _ = _within_half_abs_diff(early, use_rc2=False)
            ll_m, _ = _within_half_abs_diff(late, use_rc2=False)
            w3_out["ee_abs_30s"][ei] = ee_m
            w3_out["ll_abs_30s"][ei] = ll_m

            pairs_c = match_events_bipartite(early, late, coarse_only=True, target_k=int(sm["n_pairs"]))
            smc = _summarize_w3_pairs(early, late, pairs_c, idx, ei, use_rc2=False)
            if smc is not None and int(smc["n_pairs"]) == int(sm["n_pairs"]):
                w3_out["coarse_valid"][ei] = True
                w3_out["coarse_e1"][ei] = smc["e1_extra"]
                w3_out["coarse_e2"][ei] = smc["e2_extra"]

            sm_r = _summarize_w3_pairs(early, late, pairs_s, idx, ei, use_rc2=True)
            if sm_r is not None:
                w3_out["rc2_valid"][ei] = True
                w3_out["rc2_e0"][ei] = sm_r["e0"]
                w3_out["rc2_e1"][ei] = sm_r["e1_extra"]
                w3_out["rc2_e2"][ei] = sm_r["e2_extra"]
                w3_out["rc2_epi"][ei] = sm_r["epi_extra"]

    max_causal_diff = 0.0
    if idx in {0, 5, 50, 100, 191, 250, 300, 350, 400, 450, 507, 576}:
        cycles_p = {k: {fk: (fv.copy() if k <= 50 else fv * 999.0 + 7.7) for fk, fv in v.items()} for k, v in cycles.items()}
        rc_p = extract_early_soh_and_c(meta, cycles_p, max_s=50)
        ev_p, _ = extract_w3_events_for_cell_mode(meta, cycles_p, max_s=50, mode="strict_30s_fixed")
        d1 = float(np.max(np.abs(np.nan_to_num(rc_p["c0"], nan=-999.0) - np.nan_to_num(res_c["c0"], nan=-999.0))))
        d2 = float(np.max(np.abs(np.nan_to_num(rc_p["soh_hist"], nan=-999.0) - np.nan_to_num(res_c["soh_hist"], nan=-999.0))))
        d3 = 0.0 if all(len(ev_p[et]) == len(by_c[et]) for et in EVENT_TYPES) else 1.0
        max_causal_diff = max(d1, d2, d3)

    return {
        "idx": idx,
        "domain": row["domain"],
        "group": int(row["group"]),
        "res_c": res_c,
        "stage_valid": stage_valid,
        "stage_npairs": stage_npairs,
        "stage_events": stage_events,
        "excl_mode": {m: dict(excl_mode[m]) for m in W3_STAGES},
        "w3_out": w3_out,
        "max_causal_diff": max_causal_diff,
    }


def build_local_c50_w3_fixed_bundle(
    cache_root: Path,
    assignment_csv: Path,
    old_bundle_npz: Path,
    out_npz: Path,
    *,
    max_workers: int = 8,
) -> Dict[str, Any]:
    raw_as = assignment_csv.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    assert hashlib.sha256(raw_as).hexdigest() == ASSIGN
    assign = list(csv.DictReader(io.StringIO(raw_as.decode("utf-8-sig"))))
    assign.sort(key=lambda r: int(r["index"]))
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

    domains = np.empty(578, dtype="U16")
    groups = np.zeros(578, dtype=np.int64)
    stage_valid_mat = {m: np.zeros((578, 3), dtype=bool) for m in W3_STAGES}
    stage_npairs_mat = {m: np.zeros((578, 3), dtype=np.int32) for m in W3_STAGES}
    stage_events_mat = {m: np.zeros((578, 3), dtype=np.int32) for m in W3_STAGES}
    excl_tot = {m: Counter() for m in W3_STAGES}
    max_causal_diff = 0.0

    tasks = [(str(cache_root), row) for row in assign]
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_process_one_cell, tk) for tk in tasks]
        for n_done, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            idx = r["idx"]
            domains[idx] = r["domain"]
            groups[idx] = r["group"]
            rc = r["res_c"]
            c0_all[idx] = rc["c0"]
            anc_all[idx] = rc["anchor4"]
            soh_hist_all[idx] = rc["soh_hist"]
            soh_early[idx] = rc["soh_early"]
            soh_early_raw[idx] = rc["soh_early_raw"]
            soh_early_valid[idx] = rc["soh_early_valid"]
            A_arr[idx], B_arr[idx] = rc["A"], rc["B"]
            A_ok[idx], B_ok[idx] = rc["A_ok"], rc["B_ok"]
            a50_arr[idx] = rc["a_50"]
            for m in W3_STAGES:
                stage_valid_mat[m][idx] = r["stage_valid"][m]
                stage_npairs_mat[m][idx] = r["stage_npairs"][m]
                stage_events_mat[m][idx] = r["stage_events"][m]
                excl_tot[m].update(r["excl_mode"][m])
            wo = r["w3_out"]
            w3_valid[idx] = wo["valid"]
            w3_e0[idx] = wo["e0"]
            w3_e1_extra[idx] = wo["e1"]
            w3_e2_extra[idx] = wo["e2"]
            w3_epi_extra[idx] = wo["epi"]
            w3_coarse_valid[idx] = wo["coarse_valid"]
            w3_coarse_e1[idx] = wo["coarse_e1"]
            w3_coarse_e2[idx] = wo["coarse_e2"]
            w3_rc2_valid[idx] = wo["rc2_valid"]
            w3_rc2_e0[idx] = wo["rc2_e0"]
            w3_rc2_e1[idx] = wo["rc2_e1"]
            w3_rc2_e2[idx] = wo["rc2_e2"]
            w3_rc2_epi[idx] = wo["rc2_epi"]
            w3_wide_valid[idx] = wo["wide_valid"]
            w3_npairs[idx] = wo["npairs"]
            w3_med_diff_30s[idx] = wo["med_diff_30s"]
            w3_sh1_30s[idx] = wo["sh1_30s"]
            w3_sh2_30s[idx] = wo["sh2_30s"]
            w3_el_abs_30s[idx] = wo["el_abs_30s"]
            w3_ee_abs_30s[idx] = wo["ee_abs_30s"]
            w3_ll_abs_30s[idx] = wo["ll_abs_30s"]
            w3_temp_diff_abs[idx] = wo["temp_diff_abs"]
            w3_dv_past_to_fut_mv[idx] = wo["dv_past_to_fut_mv"]
            max_causal_diff = max(max_causal_diff, r["max_causal_diff"])
            if n_done % 100 == 0 or n_done == len(tasks):
                print(f"[W3_FIXED] {n_done}/{len(tasks)} cells done", flush=True)

    assert max_causal_diff == 0.0, f"c>50 causal perturbation FAILED: {max_causal_diff}"

    # Bit-exact parity check against old local_c50_w3_bundle.npz for C/anchor/SOH and Stage A W3
    old_parity: Dict[str, float] = {}
    with np.load(old_bundle_npz, allow_pickle=False) as old:
        for k, arr in (("c0", c0_all), ("anchor4", anc_all), ("soh_hist", soh_hist_all), ("A", A_arr), ("B", B_arr), ("a50", a50_arr)):
            old_a = old[k]
            m = np.isfinite(arr) & np.isfinite(old_a)
            assert np.array_equal(np.isfinite(arr), np.isfinite(old_a)), f"NaN mask mismatch on {k}"
            d = float(np.max(np.abs(arr[m] - old_a[m]))) if m.any() else 0.0
            assert d == 0.0, f"Parity mismatch on {k}: {d}"
            old_parity[k] = d
        leg_eq = bool(np.array_equal(stage_valid_mat["legacy_v1"], old["w3_valid"].astype(bool)))
        old_leg_counts = [int(old["w3_valid"][:, ei].sum()) for ei in range(3)]
        new_leg_counts = [int(stage_valid_mat["legacy_v1"][:, ei].sum()) for ei in range(3)]
        assert leg_eq, f"Stage A legacy_v1 mismatch vs old bundle: {new_leg_counts} vs {old_leg_counts}"

    # Build 3-stage W3 coverage & exclusion summary rows
    dom_list = sorted(set(domains.tolist()))
    stage_rows: List[Dict[str, Any]] = []
    for m in W3_STAGES:
        vm = stage_valid_mat[m]
        np_m = stage_npairs_mat[m]
        ev_m = stage_events_mat[m]
        for ei, et in enumerate(EVENT_TYPES):
            vm_e = vm[:, ei]
            rep_groups = 0
            for gid in np.unique(groups[vm_e]):
                if int((groups[vm_e] == gid).sum()) >= 2:
                    rep_groups += 1
            row_s: Dict[str, Any] = {
                "stage": m,
                "event_type": et,
                "raw_events_kept": int(ev_m[:, ei].sum()),
                "strict_matched_cells": int(vm_e.sum()),
                "strict_matched_repeat_groups_raw": rep_groups,
                "total_matched_pairs": int(np_m[vm_e, ei].sum()),
                "pairs_median": float(np.median(np_m[vm_e, ei])) if vm_e.any() else 0.0,
                "n_domains_covered": int(len({domains[i] for i in np.flatnonzero(vm_e)})),
                "excl_short_lt_25s": int(excl_tot[m].get("short_window_lt_25s", 0)),
                "excl_short_lt_30s_or_switch": int(excl_tot[m].get("short_window_lt_30s_or_early_switch", 0)),
                "excl_gap_or_switch_before_30s": int(excl_tot[m].get("gap_or_switch_before_30s", 0)),
                "excl_pre_3pts_cross_prior_run": int(excl_tot[m].get("pre_3pts_cross_prior_run", 0)),
                "excl_cv_closed_loop": int(excl_tot[m].get("cv_closed_loop", 0)),
                "excl_cv_uncertain": int(excl_tot[m].get("cv_uncertain", 0)),
                "excl_cycle_start_rest": int(excl_tot[m].get("cycle_start_rest_or_no_preload", 0)),
                "nonmono_or_gap_h60_protected": int(excl_tot[m].get("nonmono_or_gap_h60_protected", 0)),
            }
            for dn in dom_list:
                row_s[f"dom_{dn}"] = int((vm_e & (domains == dn)).sum())
            stage_rows.append(row_s)

    # Stage C repeatability stats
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
            "domain_strict_cells": {dn: int((vm & (domains == dn)).sum()) for dn in dom_list},
        }

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        c0=c0_all,
        anchor4=anc_all,
        soh_hist=soh_hist_all,
        soh_early=soh_early,
        soh_early_raw=soh_early_raw,
        soh_early_valid=soh_early_valid,
        A=A_arr,
        B=B_arr,
        A_ok=A_ok,
        B_ok=B_ok,
        a50=a50_arr,
        w3_valid=w3_valid,
        w3_e0=w3_e0,
        w3_e1_extra=w3_e1_extra,
        w3_e2_extra=w3_e2_extra,
        w3_epi_extra=w3_epi_extra,
        w3_coarse_valid=w3_coarse_valid,
        w3_coarse_e1=w3_coarse_e1,
        w3_coarse_e2=w3_coarse_e2,
        w3_rc2_valid=w3_rc2_valid,
        w3_rc2_e0=w3_rc2_e0,
        w3_rc2_e1=w3_rc2_e1,
        w3_rc2_e2=w3_rc2_e2,
        w3_rc2_epi=w3_rc2_epi,
        w3_wide_valid=w3_wide_valid,
        w3_npairs=w3_npairs,
        w3_med_diff_30s=w3_med_diff_30s,
        w3_sh1_30s=w3_sh1_30s,
        w3_sh2_30s=w3_sh2_30s,
        w3_el_abs_30s=w3_el_abs_30s,
        w3_ee_abs_30s=w3_ee_abs_30s,
        w3_ll_abs_30s=w3_ll_abs_30s,
        w3_temp_diff_abs=w3_temp_diff_abs,
        w3_dv_past_to_fut_mv=w3_dv_past_to_fut_mv,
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

    meta_out = {
        "bundle_sha256": sha,
        "size_mb": round(out_npz.stat().st_size / (1024 * 1024), 3),
        "max_causal_diff": max_causal_diff,
        "old_scalar_parity_max_diff": old_parity,
        "legacy_v1_exact_match_old_bundle": leg_eq,
        "legacy_v1_counts": dict(zip(EVENT_TYPES, new_leg_counts)),
        "stage_coverage_rows": stage_rows,
        "w3_exclusions_by_stage": {m: dict(excl_tot[m]) for m in W3_STAGES},
        "w3_repeatability_strict_30s_fixed": rep_summary,
        "labels_accessed": False,
        "val_accessed": False,
        "test_accessed": False,
    }
    out_npz.with_suffix(".json").write_text(json.dumps(meta_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta_out

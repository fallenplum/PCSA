"""E1 full audit on lossless Train_578 c=1..100 cache:
  1. Static cell-level protocol vs per-cycle setpoint absence (confirmed change = NA when no per-cycle logs)
  2. Extended full-plateau sequence & alternating A-B-A-B cycle detection (separate from verbatim E1_train578.csv)
  3. Response-shift vs setpoint separation (CC->CV transition, CV decay, cycle duration, measured temp rise)
  4. Full event coverage matrix by domain x S x {cell, cycle}
  5. Window duration breakdown (30s, 120s, 600s) + baseline stability + truncation causes
  6. Raw quality audit, backward/forward current convention test vs dQ, sign audit, and reconciliation vs V6/IntraMamba/V2.
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from scripts.phase_response_audit.raw_cache import load_cell_cycles

PREFIXES: Tuple[int, ...] = (10, 25, 50, 100)
WINDOWS_S: Tuple[float, ...] = (30.0, 120.0, 600.0)


def segment_cycle_runs(t: np.ndarray, i_c: np.ndarray) -> Dict[str, Any]:
    """Segment one cycle using real timestamps (no interpolation, split at gaps/invalid/polarity/steps)."""
    t = np.asarray(t, dtype=np.float64).ravel()
    i_c = np.asarray(i_c, dtype=np.float64).ravel()
    n = int(t.size)
    if n < 3 or i_c.size != n:
        return {"valid": False, "runs": [], "quality": {"n_pts": n, "dt_neg": 0, "dt_zero": 0, "dt_gt300": 0, "n_nan": int((~np.isfinite(t) | ~np.isfinite(i_c)).sum()), "start_unknown": True}}

    good = np.isfinite(t) & np.isfinite(i_c)
    if int(good.sum()) < 3:
        return {"valid": False, "runs": [], "quality": {"n_pts": n, "dt_neg": 0, "dt_zero": 0, "dt_gt300": 0, "n_nan": int((~good).sum()), "start_unknown": True}}

    st = np.where(~good, 9, np.where(i_c >= 0.02, 1, np.where(i_c <= -0.02, -1, 0)))
    dt = np.diff(t)
    dt_neg = int(np.sum((dt < 0.0) & good[1:] & good[:-1]))
    dt_zero = int(np.sum((dt == 0.0) & good[1:] & good[:-1]))
    dt_gt300 = int(np.sum((dt > 300.0) & good[1:] & good[:-1]))
    n_nan = int((~good).sum())
    ok = (dt > 0.0) & (dt <= 300.0) & good[1:] & good[:-1]
    if not ok.any():
        return {"valid": False, "runs": [], "cont": np.zeros(max(n - 1, 0), dtype=bool), "st": st,
                "maxgap": float("nan"), "med_dt": float("nan"),
                "quality": {"n_pts": n, "dt_neg": dt_neg, "dt_zero": dt_zero, "dt_gt300": dt_gt300, "n_nan": n_nan, "start_unknown": True}}

    med_dt = float(np.median(dt[ok]))
    maxgap = min(300.0, 5.0 * med_dt)
    cont = ok & (dt <= maxgap)
    jump = np.abs(np.diff(i_c)) > np.maximum(0.05, 0.05 * np.abs(i_c[:-1]))
    edges = np.flatnonzero((~cont) | (st[:-1] != st[1:]) | (jump & (st[1:] != 0))) + 1
    bounds = np.r_[0, edges, n]

    runs: List[Dict[str, Any]] = []
    for u, v in zip(bounds[:-1], bounds[1:]):
        k = int(st[u])
        if k == 9:
            continue
        dur = float(t[v - 1] - t[u]) if (v - u) >= 2 else 0.0
        med_i = float(np.median(i_c[u:v]))
        runs.append({"u": int(u), "v": int(v), "k": k, "n": int(v - u), "dur": dur, "med_i": med_i})

    return {
        "valid": True,
        "runs": runs,
        "cont": cont,
        "st": st,
        "maxgap": maxgap,
        "med_dt": med_dt,
        "quality": {
            "n_pts": n, "dt_neg": dt_neg, "dt_zero": dt_zero, "dt_gt300": dt_gt300,
            "n_nan": n_nan, "start_unknown": True,
            "first_run_is_rest": bool(runs and runs[0]["k"] == 0),
        },
    }


def extract_cycle_events(
    t: np.ndarray,
    i_c: np.ndarray,
    v_v: Optional[np.ndarray] = None,
    q_chg_norm: Optional[np.ndarray] = None,
    q_dis_norm: Optional[np.ndarray] = None,
    temp_c: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Extract all events, plateaus, CC->CV proxy, and duration-window stats for ONE cycle."""
    seg = segment_cycle_runs(t, i_c)
    empty = {
        "observed": False,
        "quality": seg["quality"],
        "events": [],
        "plateaus_chg": [],
        "plateaus_dis": [],
        "flags": {
            "low_sample": False, "low_run": False, "after_load": False,
            "chg_stop": False, "dis_stop": False, "loaded_step": False,
            "cc_to_cv": False, "no_event": True,
        },
        "v6_chg_rest_dis": False,
        "cc_cv_metrics": {},
        "win_stats": {},
        "cycle_dur_s": float("nan"),
        "temp_rise_c": float("nan"),
    }
    if not seg["valid"]:
        return empty

    runs = seg["runs"]
    cont = seg["cont"]
    st = seg["st"]
    good = np.isfinite(t) & np.isfinite(i_c)
    cyc_dur = float(t[good][-1] - t[good][0]) if int(good.sum()) >= 2 else float("nan")
    temp_rise = float("nan")
    if temp_c is not None and temp_c.size == t.size:
        tg = np.isfinite(temp_c)
        if int(tg.sum()) >= 3:
            temp_rise = float(np.max(temp_c[tg]) - np.median(temp_c[tg][:3]))

    low_sample = bool((st == 0).any())
    low_run = False
    after_load = False
    chg_stop = False
    dis_stop = False
    loaded_step = False
    cc_to_cv = False
    events: List[Dict[str, Any]] = []
    plateaus_chg: List[float] = []
    plateaus_dis: List[float] = []
    win_stats: Dict[float, List[Dict[str, Any]]] = {w: [] for w in WINDOWS_S}
    cc_cv_info: Dict[str, Any] = {}

    last_stable = None
    for ri, r in enumerate(runs):
        u, v, k, n_r, dur = r["u"], r["v"], r["k"], r["n"], r["dur"]
        if k == 0 and n_r >= 3 and dur >= 30.0:
            low_run = True
            has_onset = (
                u >= 3 and bool(cont[u - 3 : u].all())
                and abs(int(st[u - 1])) == 1 and bool((st[u - 3 : u] == st[u - 1]).all())
            )
            if has_onset:
                after_load = True
                pre_k = int(st[u - 1])
                if pre_k == 1:
                    chg_stop = True
                elif pre_k == -1:
                    dis_stop = True
                i_pre = float(np.median(i_c[u - 3 : u]))
                i_post = float(np.median(i_c[u : min(v, u + 3)]))
                pre_dev = float(np.max(np.abs(i_c[u - 3 : u] - i_pre)))
                pre_stable = bool(pre_dev <= max(0.02, 0.03 * abs(i_pre)))
                ev_type = "chg_stop" if pre_k == 1 else "dis_stop"
                # Truncation cause after event end
                if v == len(t):
                    trunc = "cycle_end"
                elif not bool(cont[v - 1]):
                    trunc = "time_gap"
                else:
                    trunc = "next_load"
                events.append({
                    "event_type": ev_type, "u": u, "v": v, "n": n_r, "dur_s": dur,
                    "i_pre": i_pre, "i_post": i_post, "di": i_post - i_pre,
                    "pre_sign": pre_k, "pre_stable": pre_stable, "trunc": trunc,
                    "has_onset": True,
                })
                # Window durations 30/120/600s from event onset u (including pre_k history up to 10 pts before u)
                for ws in WINDOWS_S:
                    j_end = u + int(np.searchsorted(t[u:v] - t[u], ws, side="right"))
                    w_ok = (j_end <= v) and (dur >= ws) and ((j_end - u) >= 3)
                    w_trunc = "ok" if w_ok else (trunc if dur < ws else "coarse_dt")
                    win_stats[ws].append({
                        "event_type": ev_type, "ok": w_ok, "n_pts": int(max(j_end - u, 0)),
                        "pre_stable": pre_stable, "trunc": w_trunc,
                    })

        # Stable current plateau (same criterion as verbatim E1)
        if abs(k) == 1 and n_r >= 3:
            j = u + int(np.searchsorted(t[u:v] - t[u], 60.0, side="left"))
            j = max(u + 2, j)
            if j < v:
                z = np.abs(i_c[u:j + 1])
                med = float(np.median(z))
                if med >= 0.05 and float(np.max(np.abs(z - med))) <= max(0.02, 0.03 * med):
                    if k == 1:
                        plateaus_chg.append(round(med, 4))
                    else:
                        plateaus_dis.append(round(med, 4))
                    if last_stable is not None and last_stable[0] == u and bool(cont[u - 1]) and abs(k * med - last_stable[1]) >= 0.10:
                        loaded_step = True
                        ev_u = max(0, u - 3)
                        # End of this loaded step event is v
                        if v == len(t):
                            trunc = "cycle_end"
                        elif not bool(cont[v - 1]):
                            trunc = "time_gap"
                        else:
                            trunc = "next_step"
                        events.append({
                            "event_type": "loaded_step", "u": u, "v": v, "n": n_r, "dur_s": dur,
                            "i_pre": float(last_stable[1]), "i_post": float(k * med),
                            "di": float(k * med - last_stable[1]), "pre_sign": int(1 if last_stable[1] > 0 else -1),
                            "pre_stable": True, "trunc": trunc, "has_onset": True,
                        })
                        for ws in WINDOWS_S:
                            j_end = u + int(np.searchsorted(t[u:v] - t[u], ws, side="right"))
                            w_ok = (j_end <= v) and (dur >= ws) and ((j_end - u) >= 3)
                            win_stats[ws].append({
                                "event_type": "loaded_step", "ok": w_ok, "n_pts": int(max(j_end - u, 0)),
                                "pre_stable": True, "trunc": "ok" if w_ok else (trunc if dur < ws else "coarse_dt"),
                            })
                    last_stable = (v, k * med)

    # CC->CV proxy inside contiguous charge segments (current tapering while voltage near plateau max)
    chg_idx = np.flatnonzero((st == 1) & good)
    if chg_idx.size >= 10 and v_v is not None and v_v.size == t.size:
        vi = v_v[chg_idx]
        ii = i_c[chg_idx]
        if np.all(np.isfinite(vi)):
            v_hi = float(np.percentile(vi, 98))
            i_pk = float(np.percentile(ii, 90))
            near_cv = (vi >= v_hi - 0.02) & (ii < 0.85 * i_pk) & (ii >= 0.02)
            # Require contiguous run of >= 3 tapering samples
            if int(near_cv.sum()) >= 3:
                first_cv = int(np.flatnonzero(near_cv)[0])
                if first_cv >= 3 and ii[first_cv] < 0.90 * ii[max(0, first_cv - 3)]:
                    cc_to_cv = True
                    q_at_cv = float(q_chg_norm[chg_idx[first_cv]]) if (q_chg_norm is not None and q_chg_norm.size == t.size and np.isfinite(q_chg_norm[chg_idx[first_cv]])) else float("nan")
                    cv_tail_i = float(np.min(ii[near_cv]))
                    cc_cv_info = {"cc_to_cv_q_norm": q_at_cv, "cv_tail_c": cv_tail_i, "v_hi": v_hi}

    # Strict V6 definition: charge -> rest -> discharge present in order
    has_chg = np.any(st == 1)
    has_dis = np.any(st == -1)
    v6_order = False
    if has_chg and has_dis and low_sample:
        first_chg = int(np.flatnonzero(st == 1)[0])
        last_dis = int(np.flatnonzero(st == -1)[-1])
        first_dis = int(np.flatnonzero(st == -1)[0])
        # Strict charge then rest then discharge
        if first_chg < first_dis:
            between = st[first_chg:first_dis]
            if np.any(between == 0) and last_dis > first_dis:
                v6_order = True

    no_event = not (after_load or loaded_step or cc_to_cv)
    return {
        "observed": True,
        "quality": seg["quality"],
        "events": events,
        "plateaus_chg": plateaus_chg,
        "plateaus_dis": plateaus_dis,
        "flags": {
            "low_sample": low_sample, "low_run": low_run, "after_load": after_load,
            "chg_stop": chg_stop, "dis_stop": dis_stop, "loaded_step": loaded_step,
            "cc_to_cv": cc_to_cv, "no_event": no_event,
        },
        "v6_chg_rest_dis": v6_order,
        "cc_cv_metrics": cc_cv_info,
        "win_stats": win_stats,
        "cycle_dur_s": cyc_dur,
        "temp_rise_c": temp_rise,
    }


def detect_extended_plateau_pattern(seq_list: Sequence[Optional[Tuple[float, ...]]]) -> Dict[str, Any]:
    """Detect multi-step sequence change & alternating A-B-A-B pattern across cycles 1..100."""
    valid = [(c_i, s) for c_i, s in enumerate(seq_list) if s is not None and len(s) > 0]
    if len(valid) < 7:
        return {"seq_change": None, "alternating": None, "n_unique_seqs": len({s for _, s in valid})}
    ref_seq = valid[0][1]
    # Round to 0.1C bins to suppress tiny sensor jitter
    def _bin(tup: Tuple[float, ...]) -> Tuple[int, ...]:
        return tuple(int(round(x / 0.1)) for x in tup)

    binned = [(c_i, _bin(s)) for c_i, s in valid]
    uniq = {b for _, b in binned}
    # Alternating check: >=2 distinct patterns each appearing >=2 times with >=3 switches
    counts = Counter(b for _, b in binned)
    rep = {b for b, cnt in counts.items() if cnt >= 2}
    switches = sum(1 for (_, a), (_, b) in zip(binned[:-1], binned[1:]) if a != b)
    alternating = bool(len(rep) >= 2 and switches >= 3)
    # Multi-step sequence change: differs from first-3 majority length or >=0.1C bin in >=2 adjacent cycles
    ref3 = Counter(b for _, b in binned[:3]).most_common(1)[0][0]
    later = [b != ref3 for _, b in binned[3:]]
    seq_change = bool(any(a and b for a, b in zip(later[:-1], later[1:])))
    return {"seq_change": seq_change, "alternating": alternating, "n_unique_seqs": len(uniq), "switches": switches}


def _check_current_timing_convention(t: np.ndarray, i_a: np.ndarray, q_chg: np.ndarray, q_dis: np.ndarray) -> Tuple[float, float]:
    """Compare forward vs backward Riemann integral of |I|*dt/3600 against dQ on charge steps."""
    good = np.isfinite(t) & np.isfinite(i_a) & np.isfinite(q_chg)
    if int(good.sum()) < 10:
        return float("nan"), float("nan")
    dt = np.diff(t)
    mask = good[:-1] & good[1:] & (dt > 0) & (dt <= 300) & (i_a[:-1] > 0.05) & (i_a[1:] > 0.05) & ((q_chg[1:] - q_chg[:-1]) > 0)
    if int(mask.sum()) < 5:
        return float("nan"), float("nan")
    dq_obs = q_chg[1:][mask] - q_chg[:-1][mask]
    dq_fwd = i_a[:-1][mask] * dt[mask] / 3600.0
    dq_bwd = i_a[1:][mask] * dt[mask] / 3600.0
    err_fwd = float(np.median(np.abs(dq_fwd - dq_obs)))
    err_bwd = float(np.median(np.abs(dq_bwd - dq_obs)))
    return err_fwd, err_bwd


def run_e1_full_audit(
    cache_root: Path,
    assignment_csv: Path,
    report_dir: Path,
) -> Dict[str, Any]:
    with assignment_csv.open(encoding="utf-8", newline="") as f:
        assign = list(csv.DictReader(f))
    assert len(assign) == 578

    flag_names = ["low_sample", "low_run", "after_load", "chg_stop", "dis_stop", "loaded_step", "cc_to_cv", "no_event"]
    # Store per-cell, per-cycle summaries
    dom_cells: Dict[str, List[int]] = defaultdict(list)
    cell_flags: Dict[int, np.ndarray] = {}
    cell_obs: Dict[int, np.ndarray] = {}
    cell_v6: Dict[int, np.ndarray] = {}
    cell_ev_counts: Dict[int, Dict[str, np.ndarray]] = {}
    cell_win_records: Dict[int, List[Tuple[int, float, Dict[str, Any]]]] = defaultdict(list)
    ext_rows_by_dom: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    proto_audit: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    quality_by_dom: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    conv_fwd_err: Dict[str, List[float]] = defaultdict(list)
    conv_bwd_err: Dict[str, List[float]] = defaultdict(list)
    sign_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    cc_cv_drift_by_dom: Dict[str, List[float]] = defaultdict(list)
    dur_drift_by_dom: Dict[str, List[float]] = defaultdict(list)
    temp_rise_by_dom: Dict[str, List[float]] = defaultdict(list)

    for rec in assign:
        idx = int(rec["index"])
        dom = rec["domain"]
        dom_cells[dom].append(idx)
        meta, cycles = load_cell_cycles(cache_root, idx)
        q_nom = float(meta["nominal_capacity_in_Ah"])
        proto_audit[dom]["n_cells"] += 1
        proto_audit[dom]["has_static_chg_proto"] += int(bool(meta["has_charge_protocol_nonempty"]))
        proto_audit[dom]["has_static_dis_proto"] += int(bool(meta["has_discharge_protocol_nonempty"]))
        proto_audit[dom]["has_per_cycle_setpoint_logs"] += int(bool(meta["cycle_has_per_cycle_setpoint_keys"]))

        fl_mat = np.zeros((100, len(flag_names)), dtype=bool)
        obs_vec = np.zeros(100, dtype=bool)
        v6_vec = np.zeros(100, dtype=bool)
        ev_mat = {et: np.zeros(100, dtype=np.int32) for et in ("chg_stop", "dis_stop", "loaded_step")}
        p_chg_seq: List[Optional[Tuple[float, ...]]] = [None] * 100
        p_dis_seq: List[Optional[Tuple[float, ...]]] = [None] * 100
        q_cv_list: List[float] = []
        d_list: List[float] = []
        tr_list: List[float] = []

        for c in range(1, 101):
            if c not in cycles:
                continue
            cd = cycles[c]
            t = cd["time_in_s"]
            i_a = cd["current_in_A"]
            v_v = cd["voltage_in_V"]
            q_chg = cd["charge_capacity_in_Ah"]
            q_dis = cd["discharge_capacity_in_Ah"]
            temp = cd["temperature_in_C"]
            i_c = i_a / q_nom
            if c <= 10:
                ef, eb = _check_current_timing_convention(t, i_a, q_chg, q_dis)
                if math.isfinite(ef) and math.isfinite(eb):
                    conv_fwd_err[dom].append(ef)
                    conv_bwd_err[dom].append(eb)
                # Sign audit: during q_chg increasing, is I > 0?
                g = np.isfinite(q_chg) & np.isfinite(i_c)
                if int(g.sum()) >= 5:
                    dq = np.diff(q_chg)
                    m_inc = g[:-1] & g[1:] & (dq > 1e-4)
                    if m_inc.any():
                        sign_stats[dom]["chg_pos"] += int((i_c[:-1][m_inc] > 0).sum())
                        sign_stats[dom]["chg_neg"] += int((i_c[:-1][m_inc] < 0).sum())

            res = extract_cycle_events(
                t, i_c, v_v=v_v,
                q_chg_norm=q_chg / q_nom if q_chg.size else None,
                q_dis_norm=q_dis / q_nom if q_dis.size else None,
                temp_c=temp,
            )
            q_d = res["quality"]
            quality_by_dom[dom]["cycles"] += 1
            quality_by_dom[dom]["pts"] += q_d["n_pts"]
            quality_by_dom[dom]["dt_neg"] += q_d["dt_neg"]
            quality_by_dom[dom]["dt_zero"] += q_d["dt_zero"]
            quality_by_dom[dom]["dt_gt300"] += q_d["dt_gt300"]
            quality_by_dom[dom]["n_nan"] += q_d["n_nan"]
            quality_by_dom[dom]["first_run_rest"] += int(bool(q_d.get("first_run_is_rest", False)))

            if not res["observed"]:
                continue
            obs_vec[c - 1] = True
            v6_vec[c - 1] = bool(res["v6_chg_rest_dis"])
            for fi, fn in enumerate(flag_names):
                fl_mat[c - 1, fi] = bool(res["flags"][fn])
            for ev in res["events"]:
                ev_mat[ev["event_type"]][c - 1] += 1
            for ws, lst in res["win_stats"].items():
                for witem in lst:
                    cell_win_records[idx].append((c, ws, witem))
            if res["plateaus_chg"]:
                p_chg_seq[c - 1] = tuple(res["plateaus_chg"])
            if res["plateaus_dis"]:
                p_dis_seq[c - 1] = tuple(res["plateaus_dis"])
            if math.isfinite(res["cc_cv_metrics"].get("cc_to_cv_q_norm", float("nan"))):
                q_cv_list.append(res["cc_cv_metrics"]["cc_to_cv_q_norm"])
            if math.isfinite(res["cycle_dur_s"]):
                d_list.append(res["cycle_dur_s"])
            if math.isfinite(res["temp_rise_c"]):
                tr_list.append(res["temp_rise_c"])

        cell_flags[idx] = fl_mat
        cell_obs[idx] = obs_vec
        cell_v6[idx] = v6_vec
        cell_ev_counts[idx] = ev_mat
        ext_rows_by_dom[dom].append({
            "index": idx,
            "chg": detect_extended_plateau_pattern(p_chg_seq),
            "dis": detect_extended_plateau_pattern(p_dis_seq),
        })
        if len(q_cv_list) >= 5:
            cc_cv_drift_by_dom[dom].append(abs(q_cv_list[-1] - float(np.median(q_cv_list[:3]))))
        if len(d_list) >= 5:
            dur_drift_by_dom[dom].append(abs(d_list[-1] - float(np.median(d_list[:3]))) / max(float(np.median(d_list[:3])), 1.0))
        if tr_list:
            temp_rise_by_dom[dom].append(float(np.median(tr_list)))

    # 1) Coverage matrix CSV
    cov_rows: List[Dict[str, Any]] = []
    for scope in ["ALL"] + sorted(dom_cells.keys()):
        ids = list(range(578)) if scope == "ALL" else dom_cells[scope]
        for S in PREFIXES:
            obs_cyc = sum(int(cell_obs[i][:S].sum()) for i in ids)
            row: Dict[str, Any] = {"domain": scope, "S": S, "n_cells": len(ids), "n_obs_cycles": obs_cyc}
            for fi, fn in enumerate(flag_names):
                c_hit = sum(int(cell_flags[i][:S, fi].any()) for i in ids)
                y_hit = sum(int(cell_flags[i][:S, fi].sum()) for i in ids)
                row[f"{fn}_cells"] = c_hit
                row[f"{fn}_cycles"] = y_hit
                row[f"{fn}_cyc_pct"] = round(100.0 * y_hit / max(obs_cyc, 1), 3)
            # Cells with >= 2 comparable same-type events in prefix
            for et in ("chg_stop", "dis_stop", "loaded_step"):
                c_rep = sum(int((cell_ev_counts[i][et][:S] > 0).sum() >= 2) for i in ids)
                row[f"rep2_{et}_cells"] = c_rep
            c_rep_any = sum(
                int(any((cell_ev_counts[i][et][:S] > 0).sum() >= 2 for et in ("chg_stop", "dis_stop", "loaded_step")))
                for i in ids
            )
            row["rep2_any_event_cells"] = c_rep_any
            row["v6_chg_rest_dis_cycles"] = sum(int(cell_v6[i][:S].sum()) for i in ids)
            cov_rows.append(row)

    with (report_dir / "e1_coverage_matrix.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cov_rows[0].keys()))
        w.writeheader()
        w.writerows(cov_rows)

    # 2) Window durations CSV (30, 120, 600s)
    win_rows: List[Dict[str, Any]] = []
    for ws in WINDOWS_S:
        for et in ("ALL_EVENTS", "chg_stop", "dis_stop", "loaded_step"):
            tot = ok_n = pre_st = 0
            pts_list: List[int] = []
            trunc_c = Counter()
            for idx, rlist in cell_win_records.items():
                for c, w_s, it in rlist:
                    if w_s != ws:
                        continue
                    if et != "ALL_EVENTS" and it["event_type"] != et:
                        continue
                    tot += 1
                    ok_n += int(it["ok"])
                    pre_st += int(it["pre_stable"])
                    if it["ok"]:
                        pts_list.append(it["n_pts"])
                    trunc_c[it["trunc"]] += 1
            win_rows.append({
                "window_s": ws, "event_type": et, "n_events_total": tot,
                "n_usable": ok_n, "usable_pct": round(100.0 * ok_n / max(tot, 1), 2),
                "pre_stable_pct": round(100.0 * pre_st / max(tot, 1), 2),
                "median_pts_usable": float(np.median(pts_list)) if pts_list else float("nan"),
                "trunc_cycle_end": trunc_c.get("cycle_end", 0),
                "trunc_next_load": trunc_c.get("next_load", 0),
                "trunc_next_step": trunc_c.get("next_step", 0),
                "trunc_time_gap": trunc_c.get("time_gap", 0),
                "trunc_coarse_dt": trunc_c.get("coarse_dt", 0),
            })
    with (report_dir / "e1_window_durations.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(win_rows[0].keys()))
        w.writeheader()
        w.writerows(win_rows)

    # 3) Extended plateau & alternating-pattern CSV
    ext_csv: List[Dict[str, Any]] = []
    for scope in ["ALL"] + sorted(ext_rows_by_dom.keys()):
        lst = [x for v in ext_rows_by_dom.values() for x in v] if scope == "ALL" else ext_rows_by_dom[scope]
        for branch in ("chg", "dis", "either"):
            if branch == "either":
                sc = [True if (x["chg"]["seq_change"] is True or x["dis"]["seq_change"] is True) else (None if (x["chg"]["seq_change"] is None or x["dis"]["seq_change"] is None) else False) for x in lst]
                al = [True if (x["chg"]["alternating"] is True or x["dis"]["alternating"] is True) else (None if (x["chg"]["alternating"] is None or x["dis"]["alternating"] is None) else False) for x in lst]
            else:
                sc = [x[branch]["seq_change"] for x in lst]
                al = [x[branch]["alternating"] for x in lst]
            ext_csv.append({
                "domain": scope, "branch": branch, "n_cells": len(lst),
                "seq_change_yes": sum(z is True for z in sc),
                "seq_change_no": sum(z is False for z in sc),
                "seq_change_unres": sum(z is None for z in sc),
                "alternating_yes": sum(z is True for z in al),
                "alternating_no": sum(z is False for z in al),
                "alternating_unres": sum(z is None for z in al),
            })
    with (report_dir / "e1_plateau_extended.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ext_csv[0].keys()))
        w.writeheader()
        w.writerows(ext_csv)

    # 4) Quality, protocol-vs-proxy, and prior-coverage reconciliation JSON
    all_s100 = next(r for r in cov_rows if r["domain"] == "ALL" and r["S"] == 100)
    c4_100_obs = sum(int(cell_obs[i][3:100].sum()) for i in range(578))
    c4_100_low_run = sum(int(cell_flags[i][3:100, flag_names.index("low_run")].sum()) for i in range(578))
    reconcile = {
        "confirmed_per_cycle_protocol_change_rate": "NA",
        "reason_protocol_na": "No verified per-cycle commanded setpoint / step-schedule logs exist inside BatteryLife V10 train PKLs (only static cell-level charge_protocol/discharge_protocol fields).",
        "protocol_static_audit_by_domain": {d: dict(v) for d, v in sorted(proto_audit.items())},
        "response_vs_setpoint_summary": {
            d: {
                "cc_to_cv_q_drift_median": float(np.median(cc_cv_drift_by_dom[d])) if cc_cv_drift_by_dom[d] else None,
                "cycle_dur_rel_drift_median": float(np.median(dur_drift_by_dom[d])) if dur_drift_by_dom[d] else None,
                "temp_rise_c_median": float(np.median(temp_rise_by_dom[d])) if temp_rise_by_dom[d] else None,
            }
            for d in sorted(dom_cells.keys())
        },
        "quality_by_domain": {d: dict(v) for d, v in sorted(quality_by_dom.items())},
        "current_timing_convention_by_domain": {
            d: {
                "n_tested_cycles": len(conv_fwd_err[d]),
                "median_abs_err_forward_Ah": float(np.median(conv_fwd_err[d])) if conv_fwd_err[d] else None,
                "median_abs_err_backward_Ah": float(np.median(conv_bwd_err[d])) if conv_bwd_err[d] else None,
                "sign_chg_pos": sign_stats[d]["chg_pos"],
                "sign_chg_neg": sign_stats[d]["chg_neg"],
            }
            for d in sorted(dom_cells.keys())
        },
        "prior_coverage_reconciliation": {
            "raw_c1_100_obs_cycles": int(all_s100["n_obs_cycles"]),
            "raw_low_sample_cycles": int(all_s100["low_sample_cycles"]),
            "raw_low_sample_pct": round(100.0 * all_s100["low_sample_cycles"] / max(all_s100["n_obs_cycles"], 1), 2),
            "raw_low_run_cycles": int(all_s100["low_run_cycles"]),
            "raw_after_load_cycles": int(all_s100["after_load_cycles"]),
            "raw_v6_chg_rest_dis_cycles": int(all_s100["v6_chg_rest_dis_cycles"]),
            "raw_c4_100_obs_cycles": int(c4_100_obs),
            "raw_c4_100_low_run_cycles": int(c4_100_low_run),
            "raw_c4_100_low_run_pct": round(100.0 * c4_100_low_run / max(c4_100_obs, 1), 2),
            "historical_refs": {
                "V6_strict_chg_rest_dis": "18,830 / 57,679 (32.65%)",
                "IntraMamba_any_low_current": "70.19% of 57,679 valid cycles",
                "V2_c4_100_rest_window": "40.71% of 56,015 c=4..100 cycles",
            },
        },
    }
    (report_dir / "e1_quality_reconcile.json").write_text(json.dumps(reconcile, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return reconcile

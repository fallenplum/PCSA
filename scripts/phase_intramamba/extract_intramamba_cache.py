#!/usr/bin/env python3
"""Phase IntraMamba Stage 1: Chronological Single-Cycle Continuous Waveform & Physical Bypass Extractor.

Strict Redlines:
  - Pure CPU extraction strictly from Train_578 + VAL_183 whitelist ONLY (test_accessed = False).
  - Read ONLY cycles 1 <= cycle_number <= 100.
  - Strictly preserves original chronological step sequence (Charge / True Rest |I|<0.02C / Discharge).
    NEVER reorders steps and NEVER inserts synthetic rest tokens.
  - Computes 4-scale exact ZOH polarization filters (tau in {10, 45, 180, 900}s) BEFORE resampling,
    on the full unresampled original timestamps (resetting on missing/non-monotone/>3600s discontinuities).
  - Compacts chronologically into L_MAX=192 (<=88 chg along Q, <=16 true rest along log1p(t), <=88 dis along Q),
    skipping absent rest segments and padding ONLY on the right.
  - Fits ALL standardizers strictly on Train_578 ONLY; audits SVD rank/cond & dt quality strictly on Train_578.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import concurrent.futures
import csv
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import PREFIX_LEN
from scripts.phase6.common import DEFAULT_BUNDLE_PATH, compute_ordered_id_sha256, write_strict_json
from scripts.phase6.vrcss_preflight import load_train_val_whitelist
from scripts.phase_phy_mamba.extract_phy_stage1 import DEFAULT_PHYS_NPZ, _build_u_init_1to3_strict
from scripts.phase_q2.extract_q2_waveforms import DEFAULT_META_PATH, DEFAULT_Q2_HYBRID_NPZ, _parse_cycle_branch_q2

L_MAX = 192
MAX_CHG_PTS = 88
MAX_REST_PTS = 16
MAX_DIS_PTS = 88
TAU_SCALES: Tuple[float, ...] = (10.0, 45.0, 180.0, 900.0)
REST_THRESH_C = 0.02
DT_CLIP_MAX_S = 3600.0

DEFAULT_INTRAMAMBA_NPZ = DEFAULT_BUNDLE_PATH.parent / "intramamba_cache_notest.npz"
OUT_DIR = REPO_ROOT / "reports" / "phase_intramamba"

# x9: [i_c, eta, z, q_over_qnom, u_init_k, q1, q2, q3, q4]
# x10 (model point continuous channels): x9 + [log1p(dt_sec / 10.0)]
D_X9 = 9
D_X10 = 10
D_BYPASS = 41  # [Q_chg/Q_nom, Q_dis/Q_nom, has_chg, has_dis, G_cyc(16), R_ols(16), chg_rcov, dis_rcov, log1p(med_dt/10), ols_rmse, has_rmse]


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _fit_robust_stats_masked(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    d = arr.shape[1]
    if arr.shape[0] == 0:
        return np.zeros(d, dtype=np.float64), np.ones(d, dtype=np.float64)
    med = np.nanmedian(arr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    imp = np.where(np.isfinite(arr), arr, med[None, :])
    iqr = (np.percentile(imp, 75, axis=0) - np.percentile(imp, 25, axis=0)) / 1.349
    sd = np.std(imp, axis=0)
    scale = np.maximum(np.maximum(iqr, sd), 1e-4)
    return med, scale


def _monotone_inc_from_cap(q_slice: np.ndarray, nom_q: float) -> np.ndarray:
    """Compute monotone non-negative capacity increments within an active run, reset-aware."""
    m = int(q_slice.size)
    if m == 0:
        return np.zeros(0, dtype=np.float64)
    q_s = np.clip(np.where(np.isfinite(q_slice), q_slice, 0.0), 0.0, None)
    inc = np.zeros(m, dtype=np.float64)
    if m == 1:
        return inc
    q_ref = max(nom_q if math.isfinite(nom_q) and nom_q > 1e-4 else 1.0, float(np.max(q_s)), 1e-4)
    reset_thresh = max(1e-4, 1e-3 * q_ref)
    has_reset = bool(np.any(np.diff(q_s) < -reset_thresh))
    if not has_reset:
        hwm = float(q_s[0])
        for j in range(1, m):
            val = float(q_s[j])
            if val > hwm:
                inc[j] = val - hwm
                hwm = val
    else:
        cur_max = float(q_s[0])
        for j in range(1, m):
            val = float(q_s[j])
            if val < float(q_s[j - 1]) - reset_thresh:
                cur_max = val
            elif val > cur_max:
                inc[j] = val - cur_max
                cur_max = val
    return inc


def _alloc_budgets(runs: List[Tuple[int, int, int, float]], max_tot: int) -> List[int]:
    """Allocate integer point budgets <= max_tot across runs of the same step type."""
    if not runs or max_tot <= 0:
        return []
    k = len(runs)
    lens = [r[2] - r[1] for r in runs]
    tot_avail = sum(lens)
    if tot_avail <= max_tot:
        return lens

    weights = np.array([max(r[3], 1e-6) if r[0] != 1 else float(r[2] - r[1]) for r in runs], dtype=np.float64)
    w_sum = float(np.sum(weights))
    if w_sum <= 0.0:
        weights = np.ones(k, dtype=np.float64)
        w_sum = float(k)

    raw = (weights / w_sum) * float(max_tot)
    alloc = [min(lens[i], max(1 if max_tot >= k else 0, int(math.floor(raw[i])))) for i in range(k)]
    while sum(alloc) > max_tot:
        # trim from largest alloc > 1
        idx = max(range(k), key=lambda i: alloc[i])
        alloc[idx] -= 1
    rem = max_tot - sum(alloc)
    if rem > 0:
        frac = sorted(range(k), key=lambda i: (raw[i] - alloc[i], lens[i] - alloc[i]), reverse=True)
        for i in frac:
            if rem <= 0:
                break
            add = min(rem, lens[i] - alloc[i])
            if add > 0:
                alloc[i] += add
                rem -= add
    return alloc


def _pick_run_indices(
    step_type: int,
    s_idx: int,
    e_idx: int,
    k_pick: int,
    q_run_cum: np.ndarray,
    t_raw: np.ndarray,
    t_ok: np.ndarray,
) -> np.ndarray:
    """Select k_pick indices inside [s_idx, e_idx) preserving chronological order."""
    n_run = e_idx - s_idx
    if k_pick <= 0:
        return np.zeros(0, dtype=np.int64)
    if k_pick >= n_run:
        return np.arange(s_idx, e_idx, dtype=np.int64)
    if k_pick == 1:
        return np.array([s_idx], dtype=np.int64)

    if step_type in (0, 2):
        # Sample evenly along monotone capacity progress inside this run
        q_span = float(q_run_cum[-1] - q_run_cum[0])
        if q_span > 1e-8:
            targets = np.linspace(q_run_cum[0], q_run_cum[-1], k_pick, dtype=np.float64)
            loc = np.searchsorted(q_run_cum, targets, side="left")
            loc = np.clip(loc, 0, n_run - 1)
            # Enforce strictly unique increasing indices if k_pick <= n_run while preserving endpoints
            used = np.zeros(n_run, dtype=bool)
            out_loc = np.empty(k_pick, dtype=np.int64)
            out_loc[0] = 0
            out_loc[-1] = n_run - 1
            used[0] = True
            used[-1] = True
            prev = 0
            for j in range(1, k_pick - 1):
                cand = int(loc[j])
                lo = prev + 1
                hi = (n_run - 1) - ((k_pick - 1) - j)
                cand = max(lo, min(hi, cand))
                out_loc[j] = cand
                prev = cand
            return s_idx + out_loc
    else:
        # Rest run: sample along log1p(elapsed time from run start)
        if bool(t_ok[s_idx:e_idx].all()):
            tr = np.maximum(t_raw[s_idx:e_idx] - t_raw[s_idx], 0.0)
            if float(tr[-1]) > 1e-6:
                lr = np.log1p(tr)
                targets = np.linspace(lr[0], lr[-1], k_pick, dtype=np.float64)
                loc = np.searchsorted(lr, targets, side="left")
                loc = np.clip(loc, 0, n_run - 1)
                out_loc = np.empty(k_pick, dtype=np.int64)
                out_loc[0] = 0
                out_loc[-1] = n_run - 1
                prev = 0
                for j in range(1, k_pick - 1):
                    cand = max(prev + 1, min((n_run - 1) - ((k_pick - 1) - j), int(loc[j])))
                    out_loc[j] = cand
                    prev = cand
                return s_idx + out_loc

    # Fallback uniform chronological indices
    loc = np.round(np.linspace(0, n_run - 1, k_pick)).astype(np.int64)
    return s_idx + loc


def _extract_single_cell(task: Tuple[str, str, str, int, float, int]) -> Dict[str, Any]:
    split_name, fn, ds, cell_idx, nom_q_meta, pkl_exists_chk = task
    with open(str(pkl_exists_chk), "rb") as f:
        pdata = pickle.load(f)

    nom_q = float(pdata.get("nominal_capacity_in_Ah") or nom_q_meta or 1.0)
    if not (math.isfinite(nom_q) and nom_q > 1e-4):
        nom_q = float(nom_q_meta) if math.isfinite(nom_q_meta) and nom_q_meta > 1e-4 else 1.0

    cyc_map: Dict[int, Dict[str, Any]] = {}
    for cyc in pdata.get("cycle_data", []):
        cn = int(cyc.get("cycle_number", 0) or 0)
        if 1 <= cn <= PREFIX_LEN:
            cyc_map[cn] = cyc

    # 1. Build strictly causal U_init(z) from cycles 1..3 ONLY
    p13_chg: List[Optional[Dict[str, Any]]] = []
    p13_dis: List[Optional[Dict[str, Any]]] = []
    for cn in (1, 2, 3):
        cyc = cyc_map.get(cn)
        if cyc is not None:
            p13_chg.append(_parse_cycle_branch_q2(cyc, br=0, nom_q=nom_q))
            p13_dis.append(_parse_cycle_branch_q2(cyc, br=1, nom_q=nom_q))
    u_init, u_valid = _build_u_init_1to3_strict(p13_chg, p13_dis, nom_q=nom_q)
    z_grid = np.linspace(0.0, 1.0, 50, dtype=np.float64)

    x9 = np.zeros((PREFIX_LEN, L_MAX, D_X9), dtype=np.float16)
    dt_sec = np.zeros((PREFIX_LEN, L_MAX), dtype=np.float32)
    step_id = np.full((PREFIX_LEN, L_MAX), 3, dtype=np.uint8)
    n_valid = np.zeros(PREFIX_LEN, dtype=np.uint8)
    cyc_valid = np.zeros(PREFIX_LEN, dtype=bool)
    time_cont_ok = np.zeros(PREFIX_LEN, dtype=bool)
    q_chg_tot_norm = np.zeros(PREFIX_LEN, dtype=np.float32)
    q_dis_tot_norm = np.zeros(PREFIX_LEN, dtype=np.float32)
    has_chg_cyc = np.zeros(PREFIX_LEN, dtype=bool)
    has_dis_cyc = np.zeros(PREFIX_LEN, dtype=bool)
    med_dt_cyc = np.zeros(PREFIX_LEN, dtype=np.float32)

    # Train-578 audit accumulators
    dt_steps_tot = 0
    dt_le0_cnt = 0
    dt_gt3600_cnt = 0
    dt_missing_cyc = 0
    has_rest_cyc = 0
    n_cyc_present = 0
    svd_eff_ranks: List[float] = []
    svd_num_ranks: List[int] = []
    svd_conds: List[float] = []

    taus = np.array(TAU_SCALES, dtype=np.float64)

    for cn in range(1, PREFIX_LEN + 1):
        c_idx = cn - 1
        cyc = cyc_map.get(cn)
        if cyc is None:
            continue

        v = np.asarray(cyc.get("voltage_in_V", []), dtype=np.float64)
        cur = np.asarray(cyc.get("current_in_A", []), dtype=np.float64)
        qch = np.asarray(cyc.get("charge_capacity_in_Ah", []), dtype=np.float64)
        qdis = np.asarray(cyc.get("discharge_capacity_in_Ah", []), dtype=np.float64)
        t_raw_all = np.asarray(cyc.get("time_in_s", []), dtype=np.float64)

        n_raw = int(v.size)
        if n_raw < 2 or cur.size != n_raw:
            continue

        fin = (
            np.isfinite(v) & (v >= 0.5) & (v <= 6.0)
            & np.isfinite(cur) & (np.abs(cur) <= 500.0)
        )
        if qch.size == n_raw:
            fin = fin & np.isfinite(qch)
        if qdis.size == n_raw:
            fin = fin & np.isfinite(qdis)
        idx = np.flatnonzero(fin)
        if idx.size < 2:
            continue

        n_cyc_present += 1
        v_a = v[idx]
        cur_a = cur[idx]
        i_a = cur_a / nom_q
        qch_a = qch[idx] if qch.size == n_raw else np.zeros(idx.size, dtype=np.float64)
        qdis_a = qdis[idx] if qdis.size == n_raw else np.zeros(idx.size, dtype=np.float64)

        has_t = (t_raw_all.size == n_raw) and (int(np.sum(np.isfinite(t_raw_all[idx]))) >= 2)
        if has_t:
            t_sel = t_raw_all[idx]
            t_fin = np.isfinite(t_sel)
            if not np.all(t_fin):
                pos_g = np.arange(idx.size, dtype=np.float64)
                t_sel = np.interp(pos_g, pos_g[t_fin], t_sel[t_fin])
        else:
            t_sel = np.zeros(idx.size, dtype=np.float64)
            dt_missing_cyc += 1

        # Raw step classification preserving exact recorded order
        step_a = np.where(i_a >= REST_THRESH_C, 0, np.where(i_a <= -REST_THRESH_C, 2, 1)).astype(np.uint8)
        if np.any(step_a == 1):
            has_rest_cyc += 1

        # Clean dt_k on raw sequence
        m_pts = int(idx.size)
        dt_clean = np.zeros(m_pts, dtype=np.float64)
        cont_step = np.zeros(m_pts, dtype=bool)
        if has_t:
            dt_diff = np.diff(t_sel)
            dt_steps_tot += int(dt_diff.size)
            bad_le0 = dt_diff <= 0.0
            bad_gt = dt_diff > DT_CLIP_MAX_S
            dt_le0_cnt += int(np.sum(bad_le0))
            dt_gt3600_cnt += int(np.sum(bad_gt))

            cont_arr = (dt_diff >= -1e-6) & (dt_diff <= DT_CLIP_MAX_S)
            cont_step[1:] = cont_arr
            dt_clean[1:] = np.clip(dt_diff, 0.0, DT_CLIP_MAX_S)
            cyc_t_ok = (float(np.mean(dt_diff > 0.0)) >= 0.80) and (int(np.sum(bad_gt)) == 0)
            pos_dts = dt_clean[1:][dt_clean[1:] > 0.0]
            med_dt_cyc[c_idx] = float(np.median(pos_dts)) if pos_dts.size > 0 else 1.0
        else:
            cyc_t_ok = False
            med_dt_cyc[c_idx] = 0.0
        time_cont_ok[c_idx] = bool(cyc_t_ok)

        # Exact unresampled 4-scale ZOH polarization filters BEFORE resampling
        q_filt = np.zeros((m_pts, 4), dtype=np.float64)
        q_state = np.zeros(4, dtype=np.float64)
        q_filt[0] = (1.0 - np.exp(-0.0 / taus)) * i_a[0]  # 0 at k=0 without continuity history
        for k in range(1, m_pts):
            if not (has_t and cont_step[k]):
                q_state.fill(0.0)
            else:
                dk = dt_clean[k]
                alpha = np.exp(-dk / taus)
                q_state = alpha * q_state + (1.0 - alpha) * i_a[k]
            q_filt[k] = q_state

        # Train-only SVD audit of [i, q_1..q_4] on active points
        if split_name == "train":
            act_m = (step_a == 0) | (step_a == 2)
            if int(np.sum(act_m)) >= 10:
                Bmat = np.column_stack([i_a[act_m], q_filt[act_m]])
                svals = np.linalg.svd(Bmat, compute_uv=False)
                if svals[0] > 1e-9:
                    p_sv = svals / np.sum(svals)
                    p_sv = p_sv[p_sv > 1e-12]
                    eff_r = float(math.exp(-float(np.sum(p_sv * np.log(p_sv)))))
                    num_r = int(np.sum(svals > 1e-3 * svals[0]))
                    cond = float(svals[0] / max(float(svals[-1]), 1e-12))
                    svd_eff_ranks.append(eff_r)
                    svd_num_ranks.append(num_r)
                    svd_conds.append(min(cond, 1e9))

        # Partition into chronological contiguous runs (step_type, start, end, dq_or_dt)
        runs: List[Tuple[int, int, int, float]] = []
        run_inc: List[np.ndarray] = []
        r_start = 0
        for k in range(1, m_pts + 1):
            if k == m_pts or step_a[k] != step_a[r_start]:
                st_r = int(step_a[r_start])
                if st_r == 0:
                    inc_r = _monotone_inc_from_cap(qch_a[r_start:k], nom_q)
                    if float(np.sum(inc_r)) <= 1e-8 and has_t:
                        # Fallback coulomb integration if capacity counter absent
                        inc_r = np.abs(cur_a[r_start:k]) * dt_clean[r_start:k] / 3600.0
                    span_r = float(np.sum(inc_r))
                elif st_r == 2:
                    inc_r = _monotone_inc_from_cap(qdis_a[r_start:k], nom_q)
                    if float(np.sum(inc_r)) <= 1e-8 and has_t:
                        inc_r = np.abs(cur_a[r_start:k]) * dt_clean[r_start:k] / 3600.0
                    span_r = float(np.sum(inc_r))
                else:
                    inc_r = np.zeros(k - r_start, dtype=np.float64)
                    span_r = float(max(t_sel[k - 1] - t_sel[r_start], 0.0)) if has_t else float(k - r_start)
                runs.append((st_r, r_start, k, span_r))
                run_inc.append(inc_r)
                r_start = k

        # Compute cycle cumulative Q_k and relative SOC-like z_k strictly per step chronologically
        q_chg_tot = sum(r[3] for r in runs if r[0] == 0)
        q_dis_tot = sum(r[3] for r in runs if r[0] == 2)
        q_chg_tot_norm[c_idx] = float(q_chg_tot / nom_q)
        q_dis_tot_norm[c_idx] = float(q_dis_tot / nom_q)
        has_chg_cyc[c_idx] = q_chg_tot > max(1e-6 * nom_q, 1e-8)
        has_dis_cyc[c_idx] = q_dis_tot > max(1e-6 * nom_q, 1e-8)

        # First active step determines initial z_prev before any initial rest
        first_act = next((r[0] for r in runs if r[0] in (0, 2)), 0)
        z_all = np.zeros(m_pts, dtype=np.float64)
        q_norm_all = np.zeros(m_pts, dtype=np.float64)
        z_prev = 1.0 if first_act == 2 else 0.0
        q_norm_prev = 0.0
        chg_so_far = 0.0
        dis_so_far = 0.0
        run_q_cum: List[np.ndarray] = []

        for r_idx, (st_r, s_i, e_i, _sp) in enumerate(runs):
            inc_r = run_inc[r_idx]
            cum_local = np.cumsum(inc_r)
            run_q_cum.append(cum_local)
            if st_r == 0:
                q_pts = chg_so_far + cum_local
                if q_chg_tot > 1e-8:
                    z_pts = np.clip(q_pts / q_chg_tot, 0.0, 1.0)
                else:
                    z_pts = np.linspace(0.0, 1.0, e_i - s_i)
                z_all[s_i:e_i] = z_pts
                q_norm_all[s_i:e_i] = q_pts / nom_q
                chg_so_far += float(cum_local[-1])
                z_prev = float(z_pts[-1])
                q_norm_prev = float(q_pts[-1] / nom_q)
            elif st_r == 2:
                q_pts = dis_so_far + cum_local
                if q_dis_tot > 1e-8:
                    z_pts = np.clip(1.0 - q_pts / q_dis_tot, 0.0, 1.0)
                else:
                    z_pts = np.linspace(1.0, 0.0, e_i - s_i)
                z_all[s_i:e_i] = z_pts
                q_norm_all[s_i:e_i] = q_pts / nom_q
                dis_so_far += float(cum_local[-1])
                z_prev = float(z_pts[-1])
                q_norm_prev = float(q_pts[-1] / nom_q)
            else:
                z_all[s_i:e_i] = z_prev
                q_norm_all[s_i:e_i] = q_norm_prev

        # Budget allocation per step type (never inserts missing rest, preserves chronological runs)
        chg_pos = [ri for ri, r in enumerate(runs) if r[0] == 0]
        rest_pos = [ri for ri, r in enumerate(runs) if r[0] == 1]
        dis_pos = [ri for ri, r in enumerate(runs) if r[0] == 2]

        budgets = [0] * len(runs)
        for pos_list, bmax in ((chg_pos, MAX_CHG_PTS), (rest_pos, MAX_REST_PTS), (dis_pos, MAX_DIS_PTS)):
            if pos_list:
                sub_runs = [runs[ri] for ri in pos_list]
                sub_alloc = _alloc_budgets(sub_runs, bmax)
                for ri, al in zip(pos_list, sub_alloc):
                    budgets[ri] = al

        sel_chunks: List[np.ndarray] = []
        for ri, (st_r, s_i, e_i, _) in enumerate(runs):
            kp = budgets[ri]
            if kp > 0:
                sel_chunks.append(_pick_run_indices(st_r, s_i, e_i, kp, run_q_cum[ri], t_sel, np.full(m_pts, has_t)))
        if not sel_chunks:
            continue
        sel = np.concatenate(sel_chunks)
        L_v = int(sel.size)
        assert L_v <= L_MAX, f"Resampled len {L_v} > {L_MAX}"
        if L_v < 2:
            continue

        v_sel = v_a[sel]
        i_sel = i_a[sel]
        z_sel = z_all[sel]
        qn_sel = q_norm_all[sel]
        st_sel = step_a[sel]
        qfilt_sel = q_filt[sel]

        if u_valid and u_init is not None:
            u_sel = np.interp(z_sel, z_grid, u_init)
            eta_sel = v_sel - u_sel
        else:
            u_sel = np.zeros(L_v, dtype=np.float64)
            eta_sel = np.zeros(L_v, dtype=np.float64)

        dt_tok = np.zeros(L_v, dtype=np.float64)
        if has_t and L_v > 1:
            t_res = t_sel[sel]
            raw_d = np.diff(t_res)
            # Check continuity: no discontinuity flags in any intermediate raw step between sel[j-1]..sel[j]
            bad_pref = np.cumsum(~cont_step[1:])
            # ok_interval[j-1] iff all raw steps in (sel[j-1], sel[j]] are continuous
            no_disc = np.ones(L_v - 1, dtype=bool)
            for j in range(L_v - 1):
                a_p, b_p = int(sel[j]), int(sel[j + 1])
                if b_p > a_p:
                    # count bad steps among a_p..b_p-1
                    cnt_bad = int(bad_pref[b_p - 1] - (bad_pref[a_p - 1] if a_p > 0 else 0))
                    if cnt_bad > 0:
                        no_disc[j] = False
            dt_tok[1:] = np.where(no_disc, np.clip(raw_d, 0.0, DT_CLIP_MAX_S), 0.0)

        feats9 = np.column_stack([i_sel, eta_sel, z_sel, qn_sel, u_sel, qfilt_sel])
        x9[c_idx, :L_v, :] = np.clip(feats9, -65000.0, 65000.0).astype(np.float16)
        dt_sec[c_idx, :L_v] = dt_tok.astype(np.float32)
        step_id[c_idx, :L_v] = st_sel
        n_valid[c_idx] = L_v
        cyc_valid[c_idx] = True

    return {
        "split": split_name,
        "cell_idx": cell_idx,
        "dataset": ds,
        "file_name": fn,
        "x9": x9,
        "dt_sec": dt_sec,
        "step_id": step_id,
        "n_valid": n_valid,
        "cyc_valid": cyc_valid,
        "u_init_valid": bool(u_valid),
        "time_cont_ok": time_cont_ok,
        "q_chg_tot_norm": q_chg_tot_norm,
        "q_dis_tot_norm": q_dis_tot_norm,
        "has_chg_cyc": has_chg_cyc,
        "has_dis_cyc": has_dis_cyc,
        "med_dt_cyc": med_dt_cyc,
        "audit": {
            "n_cyc_present": n_cyc_present,
            "dt_steps_tot": dt_steps_tot,
            "dt_le0_cnt": dt_le0_cnt,
            "dt_gt3600_cnt": dt_gt3600_cnt,
            "dt_missing_cyc": dt_missing_cyc,
            "has_rest_cyc": has_rest_cyc,
            "svd_eff_ranks": svd_eff_ranks,
            "svd_num_ranks": svd_num_ranks,
            "svd_conds": svd_conds,
        },
    }


def _build_split_bypass(
    sp_res: List[Dict[str, Any]],
    q2_npz: Any,
    phys_npz: Any,
    prefix: str,  # "train" or "val"
) -> Tuple[np.ndarray, np.ndarray]:
    """Assemble 41-dim per-cycle analytical physical bypass (reuse Q2 G_cyc & closed-form R_ols/RMSE)."""
    n = len(sp_res)
    G_cyc = q2_npz[f"{prefix}_G_cyc"].reshape(n, PREFIX_LEN, 16).astype(np.float64)
    rm = phys_npz[f"{prefix}_phys_reg_mask"].astype(bool)
    v_obs = phys_npz[f"{prefix}_v_obs"].astype(np.float64)
    i_c = phys_npz[f"{prefix}_i_c"].astype(np.float64)
    u_init = phys_npz[f"{prefix}_u_init"].astype(np.float64)
    pm = phys_npz[f"{prefix}_phys_pt_mask"].astype(bool)

    r_min = float(phys_npz["r_min"])
    r_max = float(phys_npz["r_max"])
    r_med_train = float(phys_npz["r_med_train"])

    num = np.sum(np.where(pm, (v_obs - u_init) * i_c, 0.0), axis=-1)
    den = np.sum(np.where(pm, i_c * i_c, 0.0), axis=-1)
    rm_eff = rm & (den > 1e-8)
    r_ols = np.where(rm_eff, np.clip(num / np.maximum(den, 1e-12), r_min, r_max), np.nan)
    r_fill = np.where(rm_eff, r_ols, r_med_train)

    bypass = np.zeros((n, PREFIX_LEN, D_BYPASS), dtype=np.float64)
    for i, res in enumerate(sp_res):
        bypass[i, :, 0] = res["q_chg_tot_norm"]
        bypass[i, :, 1] = res["q_dis_tot_norm"]
        bypass[i, :, 2] = res["has_chg_cyc"].astype(np.float64)
        bypass[i, :, 3] = res["has_dis_cyc"].astype(np.float64)
        bypass[i, :, 4:20] = G_cyc[i]
        bypass[i, :, 20:36] = np.where(rm_eff[i], r_fill[i], 0.0)
        bypass[i, :, 36] = np.mean(rm_eff[i, :, 0:8], axis=-1)
        bypass[i, :, 37] = np.mean(rm_eff[i, :, 8:16], axis=-1)
        bypass[i, :, 38] = np.log1p(np.maximum(res["med_dt_cyc"], 0.0) / 10.0)

        # Per-cycle OLS terminal voltage reconstruction RMSE (V)
        v_hat = u_init[i] + r_fill[i][:, :, None] * i_c[i]
        m_c = pm[i] & rm_eff[i][:, :, None]
        cnt = np.sum(m_c, axis=(1, 2))
        sq = np.sum(np.where(m_c, (v_hat - v_obs[i]) ** 2, 0.0), axis=(1, 2))
        has_r = cnt >= 2
        rmse = np.where(has_r, np.sqrt(sq / np.maximum(cnt, 1)), 0.0)
        bypass[i, :, 39] = rmse
        bypass[i, :, 40] = has_r.astype(np.float64)

    return bypass.astype(np.float32), rm_eff


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, min(12, os.cpu_count() or 4)))
    ap.add_argument("--out-npz", type=str, default=str(DEFAULT_INTRAMAMBA_NPZ))
    ap.add_argument("--report-dir", type=str, default=str(OUT_DIR))
    args = ap.parse_args()

    t0 = time.perf_counter()
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    out_npz = Path(args.out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)

    print("=== Phase IntraMamba Stage 1: Chronological Continuous Waveform Extraction ===")
    bundle = torch.load(DEFAULT_BUNDLE_PATH, map_location="cpu", weights_only=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    meta = torch.load(DEFAULT_META_PATH, map_location="cpu", weights_only=False)
    assert meta.get("test_accessed") is False and "test" not in meta
    wl = load_train_val_whitelist()

    q2_npz = np.load(DEFAULT_Q2_HYBRID_NPZ, allow_pickle=False)
    phys_npz = np.load(DEFAULT_PHYS_NPZ, allow_pickle=False)
    assert bool(np.asarray(q2_npz["test_accessed"]).reshape(-1)[0]) is False
    assert bool(np.asarray(phys_npz["test_accessed"]).reshape(-1)[0]) is False

    tr_sp, va_sp = bundle["train"], bundle["val"]
    tr_sha = compute_ordered_id_sha256(tr_sp["file_name"])
    va_sha = compute_ordered_id_sha256(va_sp["file_name"])
    assert str(np.asarray(phys_npz["train_ordered_id_sha256"]).reshape(-1)[0]) == tr_sha
    assert str(np.asarray(phys_npz["val_ordered_id_sha256"]).reshape(-1)[0]) == va_sha
    assert list(tr_sp["file_name"]) == list(meta["train"]["file_name"])
    assert list(va_sp["file_name"]) == list(meta["val"]["file_name"])

    tasks = []
    for sp_name, sp_data, meta_sp in (("train", tr_sp, meta["train"]), ("val", va_sp, meta["val"])):
        fns = list(sp_data["file_name"])
        dss = list(sp_data["dataset"])
        nom_qs = np.asarray(meta_sp["nom_q_ah"], dtype=np.float64)
        for idx in range(len(fns)):
            info = wl[(sp_name, fns[idx])]
            assert info["dataset"] == dss[idx]
            tasks.append((sp_name, fns[idx], dss[idx], idx, float(nom_qs[idx]), info["pkl_path"]))

    print(f"Extracting {len(tasks)} cells (578 train + 183 val, ZERO test) using {args.workers} workers...")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(_extract_single_cell, tasks, chunksize=8))

    tr_res = sorted([r for r in results if r["split"] == "train"], key=lambda r: r["cell_idx"])
    va_res = sorted([r for r in results if r["split"] == "val"], key=lambda r: r["cell_idx"])
    assert len(tr_res) == 578 and len(va_res) == 183

    # Build raw split arrays
    def _stack(res_list: List[Dict[str, Any]]) -> Dict[str, np.ndarray]:
        return {
            "x9": np.stack([r["x9"] for r in res_list], axis=0),
            "dt_sec": np.stack([r["dt_sec"] for r in res_list], axis=0),
            "step_id": np.stack([r["step_id"] for r in res_list], axis=0),
            "n_valid": np.stack([r["n_valid"] for r in res_list], axis=0),
            "cyc_valid": np.stack([r["cyc_valid"] for r in res_list], axis=0),
            "u_init_valid": np.array([r["u_init_valid"] for r in res_list], dtype=bool),
            "time_cont_ok": np.stack([r["time_cont_ok"] for r in res_list], axis=0),
        }

    tr_arr = _stack(tr_res)
    va_arr = _stack(va_res)
    tr_bypass, _ = _build_split_bypass(tr_res, q2_npz, phys_npz, "train")
    va_bypass, _ = _build_split_bypass(va_res, q2_npz, phys_npz, "val")

    # Fit standardizers STRICTLY on Train_578 ONLY
    tr_valid_pt = tr_arr["step_id"] < 3  # [578, 100, 192] bool
    tr_x9_v = tr_arr["x9"][tr_valid_pt].astype(np.float64)
    tr_dt_log_v = np.log1p(np.maximum(tr_arr["dt_sec"][tr_valid_pt].astype(np.float64), 0.0) / 10.0)
    tr_x10_v = np.column_stack([tr_x9_v, tr_dt_log_v])
    x10_med, x10_scale = _fit_robust_stats_masked(tr_x10_v)

    tr_cyc_v = tr_arr["cyc_valid"]
    bypass_med, bypass_scale = _fit_robust_stats_masked(tr_bypass[tr_cyc_v].astype(np.float64))

    pos_dt_tr = tr_arr["dt_sec"][tr_valid_pt & (tr_arr["dt_sec"] > 0.0)].astype(np.float64)
    global_dt_med_sec = float(np.median(pos_dt_tr)) if pos_dt_tr.size > 0 else 1.0

    # Train_578 per-dataset Stage 1 audit table (NO VAL numbers!)
    ds_buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in tr_res:
        ds_buckets[r["dataset"]].append(r)

    audit_rows: List[Dict[str, Any]] = []
    all_eff_r, all_num_r, all_conds, all_nv = [], [], [], []
    tot_dt_steps = tot_le0 = tot_gt3600 = tot_cycs = tot_tmiss = tot_rest = 0
    for ds in sorted(ds_buckets.keys()) + ["ALL_TRAIN_578"]:
        recs = tr_res if ds == "ALL_TRAIN_578" else ds_buckets[ds]
        cycs = sum(r["audit"]["n_cyc_present"] for r in recs)
        dts = sum(r["audit"]["dt_steps_tot"] for r in recs)
        le0 = sum(r["audit"]["dt_le0_cnt"] for r in recs)
        gt36 = sum(r["audit"]["dt_gt3600_cnt"] for r in recs)
        tmiss = sum(r["audit"]["dt_missing_cyc"] for r in recs)
        restc = sum(r["audit"]["has_rest_cyc"] for r in recs)
        er = [v for r in recs for v in r["audit"]["svd_eff_ranks"]]
        nr = [v for r in recs for v in r["audit"]["svd_num_ranks"]]
        cd = [v for r in recs for v in r["audit"]["svd_conds"]]
        nv = np.concatenate([r["n_valid"][r["cyc_valid"]] for r in recs]) if any(r["cyc_valid"].any() for r in recs) else np.array([0])
        tcont = np.concatenate([r["time_cont_ok"][r["cyc_valid"]] for r in recs]) if any(r["cyc_valid"].any() for r in recs) else np.array([False])
        dts_pos = np.concatenate([r["dt_sec"][(r["step_id"] < 3) & (r["dt_sec"] > 0)] for r in recs])
        audit_rows.append({
            "dataset": ds,
            "n_cells": len(recs),
            "n_valid_cycles": int(sum(r["cyc_valid"].sum() for r in recs)),
            "dt_le0_pct": round(100.0 * le0 / max(dts, 1), 3),
            "dt_gt3600_pct": round(100.0 * gt36 / max(dts, 1), 4),
            "dt_missing_cyc_pct": round(100.0 * tmiss / max(cycs, 1), 3),
            "time_cont_ok_pct": round(100.0 * float(np.mean(tcont)), 2),
            "true_rest_cyc_pct": round(100.0 * restc / max(cycs, 1), 2),
            "dt_tok_med_s": round(float(np.median(dts_pos)) if dts_pos.size else 0.0, 2),
            "n_valid_p10": round(float(np.percentile(nv, 10)), 1),
            "n_valid_med": round(float(np.median(nv)), 1),
            "n_valid_p90": round(float(np.percentile(nv, 90)), 1),
            "basis5_eff_rank_med": round(float(np.median(er)) if er else 0.0, 3),
            "basis5_num_rank_med": round(float(np.median(nr)) if nr else 0.0, 2),
            "basis5_cond_med": round(float(np.median(cd)) if cd else 0.0, 1),
            "basis5_cond_p90": round(float(np.percentile(cd, 90)) if cd else 0.0, 1),
        })

    _write_csv(report_dir / "stage1_waveform_audit.csv", audit_rows)

    # Save compressed npz cache (test_accessed == False)
    np.savez_compressed(
        out_npz,
        test_accessed=np.array([False]),
        train_ordered_id_sha256=np.array([tr_sha]),
        val_ordered_id_sha256=np.array([va_sha]),
        L_max=np.array([L_MAX], dtype=np.int32),
        tau_scales=np.array(TAU_SCALES, dtype=np.float32),
        x10_med=x10_med.astype(np.float32),
        x10_scale=x10_scale.astype(np.float32),
        bypass_med=bypass_med.astype(np.float32),
        bypass_scale=bypass_scale.astype(np.float32),
        global_dt_med_sec=np.array([global_dt_med_sec], dtype=np.float32),
        train_x9=tr_arr["x9"],
        train_dt_sec=tr_arr["dt_sec"],
        train_step_id=tr_arr["step_id"],
        train_n_valid=tr_arr["n_valid"],
        train_cyc_valid=tr_arr["cyc_valid"],
        train_u_init_valid=tr_arr["u_init_valid"],
        train_time_cont_ok=tr_arr["time_cont_ok"],
        train_bypass=tr_bypass,
        val_x9=va_arr["x9"],
        val_dt_sec=va_arr["dt_sec"],
        val_step_id=va_arr["step_id"],
        val_n_valid=va_arr["n_valid"],
        val_cyc_valid=va_arr["cyc_valid"],
        val_u_init_valid=va_arr["u_init_valid"],
        val_time_cont_ok=va_arr["time_cont_ok"],
        val_bypass=va_bypass,
    )

    elapsed = time.perf_counter() - t0
    stage1_meta = {
        "phase": "IntraMamba_Stage1_CPU",
        "test_accessed": False,
        "train_n_cells": 578,
        "val_n_cells": 183,
        "train_ordered_id_sha256": tr_sha,
        "val_ordered_id_sha256": va_sha,
        "L_max": L_MAX,
        "global_dt_med_sec_train": round(global_dt_med_sec, 4),
        "cache_path": str(out_npz),
        "cache_size_mb": round(out_npz.stat().st_size / (1024 * 1024), 2),
        "elapsed_sec": round(elapsed, 2),
        "all_train_578_summary": audit_rows[-1],
    }
    write_strict_json(report_dir / "stage1_cpu_audit.json", stage1_meta)

    print(f"Saved {out_npz} ({stage1_meta['cache_size_mb']} MB) in {elapsed:.1f}s")
    print("Train_578 Stage 1 Summary:", audit_rows[-1])


if __name__ == "__main__":
    main()

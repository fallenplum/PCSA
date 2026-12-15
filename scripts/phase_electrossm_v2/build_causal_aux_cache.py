#!/usr/bin/env python3
"""ElectroSSM v2 Stage 1B: Strictly Causal Auxiliary Short-Term Voltage-Change Cache Builder.

Strict Redlines:
  - Pure CPU extraction from Train_578 + VAL_183 whitelist ONLY (test_accessed = False, ZERO Test_171).
  - Read ONLY cycles 1 <= cycle_number <= 100.
  - Aux windows extracted strictly for cycles cn >= 4 so U_init (built from cycles 1..3) is strictly past.
  - For every cutoff c_pos inside a contiguous raw time segment (breaks on dt < 0 or dt > 3600s):
      * Prefix [0..c_pos]: resampled strictly from indices <= c_pos (<= 64 tokens, ending at c_pos).
        z_causal & q_over_qnom computed strictly causally by Coulomb integration of (i, dt) up to c_pos
        (NEVER uses full-cycle Q_chg_tot / Q_dis_tot!).
        eta = V - U_init(z_causal) uses ONLY V[k <= c_pos] and U_init from cycles 1..3.
      * Driving segment (c_pos .. j_max]: resampled strictly from (c_pos .. j_max] (<= 64 tokens),
        including every valid horizon target j_h in {30s, 120s, 600s} (first measured point in [h, 1.2h]).
        Channel whitelist after cutoff: ONLY i_c, causal Coulomb z_causal & q_over_qnom, exact causal
        4-scale RC filters q1..q4 of (i, dt), log1p(dt/10), and step_onehot from i_c.
        FORBIDDEN channels (eta, u_init, eta_obs_flag) are explicitly zeroed in raw & standardized space
        via is_drv=True!
      * Labels: tgt_dv[m] = V(j_m) - V(c_pos) (Volts), NO interpolation.
  - Stores K_WIN=4 deterministic stratified windows per valid cycle (cn >= 4) for both Train_578 and VAL_183.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import concurrent.futures
import hashlib
import math
import pickle
import sys
import time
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

D_X9 = 9
DT_CLIP_MAX_S = 3600.0
REST_THRESH_C = 0.02
TAU_SCALES: Tuple[float, ...] = (10.0, 45.0, 180.0, 900.0)

HORIZONS_SEC: Tuple[float, ...] = (30.0, 120.0, 600.0)
TOL_FRAC = 0.20
MIN_PREFIX_PTS = 8
L_PRE_MAX = 64
L_DRV_MAX = 64
L_AUX_MAX = L_PRE_MAX + L_DRV_MAX  # 128 (exact multiple of chunk_size=64)
K_WIN = 4
PRE_RECENT_EXACT = 24  # keep last 24 raw samples before & including c_pos verbatim

DEFAULT_AUX_NPZ = DEFAULT_BUNDLE_PATH.parent / "electrossm_v2_aux_cache_notest.npz"
OUT_DIR = REPO_ROOT / "reports" / "phase_electrossm_v2"

DRIVING_CHANNEL_WHITELIST = [
    "ch0: i_c = I / Q_nom",
    "ch2: z_causal (pure causal Coulomb integral from prefix z(t) using future i_c & dt only)",
    "ch3: q_over_qnom_causal (pure causal Coulomb integral of |i_c| & dt only)",
    "ch5..8: q1..q4 (exact unresampled ZOH 4-scale RC filter of i_c & dt only)",
    "ch9: log1p(dt_sec / 10.0)",
    "ch10..12: step_onehot(3) from i_c threshold +/-0.02C",
]
DRIVING_CHANNEL_MASKED_NEUTRAL_ZERO = [
    "ch1: eta = 0.0 (masked to standardized neutral 0.0)",
    "ch4: u_init = 0.0 (masked to standardized neutral 0.0)",
    "ch13: eta_obs_flag = 0.0 (explicit unobserved-voltage flag)",
]


def _pick_prefix_indices_causal(c_pos: int, max_pts: int = L_PRE_MAX) -> np.ndarray:
    """Strictly causal selection of <= max_pts raw indices in [0..c_pos], always ending at c_pos."""
    n_avail = c_pos + 1
    if n_avail <= max_pts:
        return np.arange(0, n_avail, dtype=np.int64)
    recent_k = min(PRE_RECENT_EXACT, max_pts - 2)
    recent_start = c_pos - recent_k + 1
    early_k = max_pts - recent_k
    # Evenly spaced strictly inside [0, recent_start - 1]
    early_idx = np.round(np.linspace(0, recent_start - 1, early_k)).astype(np.int64)
    early_idx = np.unique(early_idx)
    recent_idx = np.arange(recent_start, c_pos + 1, dtype=np.int64)
    sel = np.concatenate([early_idx, recent_idx])
    assert sel[-1] == c_pos and sel.size <= max_pts
    return sel


def _pick_driving_indices_causal(
    c_pos: int,
    tgt_indices: List[int],
    max_pts: int = L_DRV_MAX,
) -> np.ndarray:
    """Select <= max_pts strictly increasing raw indices in (c_pos .. j_max], ALWAYS containing valid tgt_indices."""
    valid_tgts = sorted(set(j for j in tgt_indices if j > c_pos))
    assert len(valid_tgts) > 0
    j_max = valid_tgts[-1]
    n_avail = j_max - c_pos
    if n_avail <= max_pts:
        return np.arange(c_pos + 1, j_max + 1, dtype=np.int64)

    # Start with mandatory target indices, then fill remaining slots evenly across (c_pos..j_max]
    sel_set = set(valid_tgts)
    rem = max_pts - len(sel_set)
    if rem > 0:
        grid = np.round(np.linspace(c_pos + 1, j_max, max_pts)).astype(np.int64)
        for g in grid:
            gi = int(g)
            if gi not in sel_set and c_pos < gi <= j_max:
                sel_set.add(gi)
                if len(sel_set) >= max_pts:
                    break
        # If duplicates left spare slots, scan linearly
        if len(sel_set) < max_pts:
            for gi in range(c_pos + 1, j_max + 1):
                if gi not in sel_set:
                    sel_set.add(gi)
                    if len(sel_set) >= max_pts:
                        break
    sel = np.array(sorted(sel_set), dtype=np.int64)
    assert sel.size <= max_pts and all(j in sel_set for j in valid_tgts)
    return sel


def _compute_causal_seg_states(
    i_seg: np.ndarray,
    t_seg: np.ndarray,
    first_act: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal O(M) computation of (st_use, q_filt[M,4], z_causal[M], q_norm_causal[M]) from (i_seg, t_seg) ONLY."""
    m_pts = int(i_seg.size)
    dt_raw = np.zeros(m_pts, dtype=np.float64)
    if m_pts > 1:
        dt_raw[1:] = np.clip(np.diff(t_seg), 0.0, DT_CLIP_MAX_S)
    st_use = np.where(i_seg >= REST_THRESH_C, 0, np.where(i_seg <= -REST_THRESH_C, 2, 1)).astype(np.uint8)

    # Exact unresampled 4-scale ZOH polarization filters & causal Coulomb state in ONE fast scalar pass
    taus = np.array(TAU_SCALES, dtype=np.float64)
    alpha = np.exp(-dt_raw[:, None] / taus[None, :])  # [M, 4]
    beta_i = (1.0 - alpha) * i_seg[:, None]           # [M, 4]
    dq = (i_seg * dt_raw) / 3600.0
    abs_dq = np.abs(dq)

    q_filt = np.zeros((m_pts, 4), dtype=np.float64)
    z_causal = np.empty(m_pts, dtype=np.float64)
    q_norm_causal = np.empty(m_pts, dtype=np.float64)

    a0_l, a1_l, a2_l, a3_l = alpha[:, 0].tolist(), alpha[:, 1].tolist(), alpha[:, 2].tolist(), alpha[:, 3].tolist()
    b0_l, b1_l, b2_l, b3_l = beta_i[:, 0].tolist(), beta_i[:, 1].tolist(), beta_i[:, 2].tolist(), beta_i[:, 3].tolist()
    dt_l = dt_raw.tolist()
    dq_l = dq.tolist()
    adq_l = abs_dq.tolist()
    st_l = st_use.tolist()

    q_s0 = q_s1 = q_s2 = q_s3 = 0.0
    z_cur = 1.0 if first_act == 2 else 0.0
    q_c = 0.0
    q_d = 0.0
    prev_st = first_act

    qf_rows = [[0.0, 0.0, 0.0, 0.0]]
    zc_l = [0.0] * m_pts
    qn_l = [0.0] * m_pts
    zc_l[0] = z_cur
    qn_l[0] = 0.0

    for k in range(1, m_pts):
        if dt_l[k] > 0.0:
            q_s0 = a0_l[k] * q_s0 + b0_l[k]
            q_s1 = a1_l[k] * q_s1 + b1_l[k]
            q_s2 = a2_l[k] * q_s2 + b2_l[k]
            q_s3 = a3_l[k] * q_s3 + b3_l[k]
        qf_rows.append([q_s0, q_s1, q_s2, q_s3])
        z_cur = z_cur + dq_l[k]
        if z_cur > 1.0:
            z_cur = 1.0
        elif z_cur < 0.0:
            z_cur = 0.0
        zc_l[k] = z_cur
        stk = st_l[k]
        if stk == 0:
            if prev_st != 0:
                q_c = 0.0
                prev_st = 0
            q_c += adq_l[k]
            qn_l[k] = q_c
        elif stk == 2:
            if prev_st != 2:
                q_d = 0.0
                prev_st = 2
            q_d += adq_l[k]
            qn_l[k] = q_d
        else:
            qn_l[k] = q_c if prev_st == 0 else q_d

    q_filt[:] = qf_rows
    z_causal[:] = zc_l
    q_norm_causal[:] = qn_l
    return st_use, q_filt, z_causal, q_norm_causal


def build_single_aux_window_from_raw(
    v_seg: np.ndarray,       # [M] raw voltage in contiguous segment
    i_seg: np.ndarray,       # [M] raw C-rate I / Q_nom
    t_seg: np.ndarray,       # [M] raw timestamps in seconds (monotone non-decreasing, gaps <= 3600s)
    u_init: Optional[np.ndarray],  # [50] strictly from cycles 1..3
    u_valid: bool,
    c_pos: int,
    tgt_indices: List[int],  # len 3: raw index > c_pos or -1 if invalid
    *,
    precomputed: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Pure, standalone, 100% strictly causal window builder from raw contiguous segment arrays.

    Exposed publicly so Stage 2 leakage unit tests can perturb raw v_seg[c_pos+1:] and verify bit-exact
    invariance of all input tensors while labels tgt_dv change!
    """
    m_seg = int(v_seg.size)
    valid_tgts = [j for j in tgt_indices if j > c_pos]
    assert len(valid_tgts) > 0 and c_pos < m_seg
    j_max = max(valid_tgts)
    n_use = j_max + 1

    if precomputed is not None:
        st_use, q_filt, z_causal, q_norm_causal = precomputed
        i_use = i_seg[:n_use]
    else:
        i_use = i_seg[:n_use]
        st_pre = np.where(i_use[: c_pos + 1] >= REST_THRESH_C, 0, np.where(i_use[: c_pos + 1] <= -REST_THRESH_C, 2, 1))
        act_pre = st_pre[(st_pre == 0) | (st_pre == 2)]
        first_act = int(act_pre[0]) if act_pre.size > 0 else 0
        st_use, q_filt, z_causal, q_norm_causal = _compute_causal_seg_states(i_use, t_seg[:n_use], first_act)

    # 3. Causal resampling: prefix strictly <= c_pos, driving strictly in (c_pos .. j_max]
    sel_pre = _pick_prefix_indices_causal(c_pos, L_PRE_MAX)
    sel_drv = _pick_driving_indices_causal(c_pos, tgt_indices, L_DRV_MAX)
    sel = np.concatenate([sel_pre, sel_drv])
    L_pre = int(sel_pre.size)
    L_tot = int(sel.size)
    assert L_tot <= L_AUX_MAX

    # Token-to-token exact real elapsed time (inside the same contiguous segment!)
    dt_tok = np.zeros(L_AUX_MAX, dtype=np.float32)
    if L_tot > 1:
        dt_tok[1:L_tot] = np.clip(np.diff(t_seg[sel]), 0.0, DT_CLIP_MAX_S).astype(np.float32)

    # Assemble raw x9 with STRICT masking on driving segment (eta=0, u_init=0 on is_drv)
    x9 = np.zeros((L_AUX_MAX, D_X9), dtype=np.float16)
    step_id = np.full(L_AUX_MAX, 3, dtype=np.uint8)
    is_drv = np.zeros(L_AUX_MAX, dtype=bool)
    is_drv[L_pre:L_tot] = True

    i_sel = i_use[sel]
    z_sel = z_causal[sel]
    qn_sel = q_norm_causal[sel]
    qf_sel = q_filt[sel]
    st_sel = st_use[sel]

    u_sel = np.zeros(L_tot, dtype=np.float64)
    eta_sel = np.zeros(L_tot, dtype=np.float64)
    if u_valid and u_init is not None:
        z_grid = np.linspace(0.0, 1.0, 50, dtype=np.float64)
        # ONLY prefix indices (0..L_pre-1) read v_seg and u_init! Driving stays strictly 0.0!
        u_pre = np.interp(z_sel[:L_pre], z_grid, u_init)
        v_pre = v_seg[sel_pre]
        u_sel[:L_pre] = u_pre
        eta_sel[:L_pre] = v_pre - u_pre

    feats9 = np.column_stack([i_sel, eta_sel, z_sel, qn_sel, u_sel, qf_sel])
    x9[:L_tot, :] = np.clip(feats9, -65000.0, 65000.0).astype(np.float16)
    step_id[:L_tot] = st_sel

    # Map valid raw target indices to exact positions in sel (all inside [L_pre, L_tot-1])
    pos_map = {int(raw_j): idx_j for idx_j, raw_j in enumerate(sel)}
    tgt_pos = np.zeros(3, dtype=np.uint8)
    tgt_valid = np.zeros(3, dtype=bool)
    tgt_dv = np.zeros(3, dtype=np.float32)
    tgt_dt = np.zeros(3, dtype=np.float32)
    tgt_regime = np.zeros(3, dtype=np.uint8)  # 0=pure_rest, 1=pure_loaded, 2=mixed

    v0 = float(v_seg[c_pos])
    t0 = float(t_seg[c_pos])
    for m_i, j_m in enumerate(tgt_indices):
        if j_m > c_pos:
            tgt_valid[m_i] = True
            tgt_pos[m_i] = int(pos_map[j_m])
            tgt_dv[m_i] = float(v_seg[j_m] - v0)
            tgt_dt[m_i] = float(t_seg[j_m] - t0)
            abs_i_drv = np.abs(i_use[c_pos + 1 : j_m + 1])
            if float(abs_i_drv.max()) < REST_THRESH_C:
                tgt_regime[m_i] = 0
            elif float(abs_i_drv.min()) >= REST_THRESH_C:
                tgt_regime[m_i] = 1
            else:
                tgt_regime[m_i] = 2

    return {
        "x9": x9,
        "dt_sec": dt_tok,
        "step_id": step_id,
        "is_drv": is_drv,
        "cut_pos": int(L_pre - 1),
        "n_valid": int(L_tot),
        "tgt_pos": tgt_pos,
        "tgt_valid": tgt_valid,
        "tgt_dv": tgt_dv,
        "tgt_dt": tgt_dt,
        "tgt_regime": tgt_regime,
    }


def _extract_cell_aux(task: Tuple[str, str, str, int, float, str]) -> Dict[str, Any]:
    from scripts.phase_phy_mamba.extract_phy_stage1 import _build_u_init_1to3_strict
    from scripts.phase_q2.extract_q2_waveforms import _parse_cycle_branch_q2
    split_name, fn, ds, cell_idx, nom_q_meta, pkl_path = task
    with open(pkl_path, "rb") as f:
        pdata = pickle.load(f)

    nom_q = float(pdata.get("nominal_capacity_in_Ah") or nom_q_meta or 1.0)
    if not (math.isfinite(nom_q) and nom_q > 1e-4):
        nom_q = float(nom_q_meta) if math.isfinite(nom_q_meta) and nom_q_meta > 1e-4 else 1.0

    cyc_map: Dict[int, Dict[str, Any]] = {}
    for cyc in pdata.get("cycle_data", []):
        cn = int(cyc.get("cycle_number", 0) or 0)
        if 1 <= cn <= PREFIX_LEN:
            cyc_map[cn] = cyc

    # Strictly causal U_init(z) from cycles 1..3 ONLY (only applied to cn >= 4!)
    p13_chg, p13_dis = [], []
    for cn in (1, 2, 3):
        cyc = cyc_map.get(cn)
        if cyc is not None:
            p13_chg.append(_parse_cycle_branch_q2(cyc, br=0, nom_q=nom_q))
            p13_dis.append(_parse_cycle_branch_q2(cyc, br=1, nom_q=nom_q))
    u_init, u_valid = _build_u_init_1to3_strict(p13_chg, p13_dis, nom_q=nom_q)

    x9_all = np.zeros((PREFIX_LEN, K_WIN, L_AUX_MAX, D_X9), dtype=np.float16)
    dt_all = np.zeros((PREFIX_LEN, K_WIN, L_AUX_MAX), dtype=np.float32)
    st_all = np.full((PREFIX_LEN, K_WIN, L_AUX_MAX), 3, dtype=np.uint8)
    drv_all = np.zeros((PREFIX_LEN, K_WIN, L_AUX_MAX), dtype=bool)
    cut_all = np.zeros((PREFIX_LEN, K_WIN), dtype=np.uint8)
    nv_all = np.zeros((PREFIX_LEN, K_WIN), dtype=np.uint8)
    win_valid = np.zeros((PREFIX_LEN, K_WIN), dtype=bool)
    tgt_pos_all = np.zeros((PREFIX_LEN, K_WIN, 3), dtype=np.uint8)
    tgt_val_all = np.zeros((PREFIX_LEN, K_WIN, 3), dtype=bool)
    tgt_dv_all = np.zeros((PREFIX_LEN, K_WIN, 3), dtype=np.float32)
    tgt_dt_all = np.zeros((PREFIX_LEN, K_WIN, 3), dtype=np.float32)
    tgt_reg_all = np.zeros((PREFIX_LEN, K_WIN, 3), dtype=np.uint8)

    for cn in range(4, PREFIX_LEN + 1):
        c_idx = cn - 1
        cyc = cyc_map.get(cn)
        if cyc is None:
            continue
        v = np.asarray(cyc.get("voltage_in_V", []), dtype=np.float64)
        cur = np.asarray(cyc.get("current_in_A", []), dtype=np.float64)
        t_raw = np.asarray(cyc.get("time_in_s", []), dtype=np.float64)
        n_raw = int(v.size)
        if n_raw < MIN_PREFIX_PTS + 2 or cur.size != n_raw or t_raw.size != n_raw:
            continue

        fin = (
            np.isfinite(v) & (v >= 0.5) & (v <= 6.0)
            & np.isfinite(cur) & (np.abs(cur) <= 500.0)
            & np.isfinite(t_raw)
        )
        idx = np.flatnonzero(fin)
        if idx.size < MIN_PREFIX_PTS + 2:
            continue

        v_a = v[idx]
        i_a = cur[idx] / nom_q
        t_a = t_raw[idx]
        m = int(idx.size)

        dt_raw = np.diff(t_a)
        breaks = np.flatnonzero((dt_raw < -1e-6) | (dt_raw > DT_CLIP_MAX_S))
        seg_starts = np.concatenate([[0], breaks + 1])
        seg_ends = np.concatenate([breaks + 1, [m]])

        # Collect candidate (seg_idx, c_pos, tgt_indices, has_pure_rest) across segments
        cands_all: List[Tuple[int, int, List[int], bool]] = []
        segs_data: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for seg_id_i, (s_i, e_i) in enumerate(zip(seg_starts, seg_ends)):
            s_i, e_i = int(s_i), int(e_i)
            v_seg, i_seg, t_seg = v_a[s_i:e_i], i_a[s_i:e_i], t_a[s_i:e_i]
            segs_data.append((v_seg, i_seg, t_seg))
            seg_len = e_i - s_i
            if seg_len <= MIN_PREFIX_PTS + 1:
                continue

            lo_c, hi_c = MIN_PREFIX_PTS - 1, seg_len - 2
            n_grid = min(48, hi_c - lo_c + 1)
            grid_c = np.unique(np.round(np.linspace(lo_c, hi_c, n_grid)).astype(np.int64))
            for c_pos in grid_c:
                c_pos_i = int(c_pos)
                t0 = float(t_seg[c_pos_i])
                tgts = [-1, -1, -1]
                has_rest = False
                for hi_idx, h_sec in enumerate(HORIZONS_SEC):
                    j = int(np.searchsorted(t_seg, t0 + h_sec, side="left"))
                    if j <= c_pos_i:
                        j = c_pos_i + 1
                    if j < seg_len:
                        dt_act = float(t_seg[j] - t0)
                        if h_sec - 1e-6 <= dt_act <= (1.0 + TOL_FRAC) * h_sec + 1e-6:
                            tgts[hi_idx] = j
                            if float(np.max(np.abs(i_seg[c_pos_i + 1 : j + 1]))) < REST_THRESH_C:
                                has_rest = True
                if any(j > c_pos_i for j in tgts):
                    cands_all.append((seg_id_i, c_pos_i, tgts, has_rest))

        if not cands_all:
            continue

        # Select up to K_WIN=4 deterministic stratified windows (preserving rest if available)
        chosen: List[Tuple[int, int, List[int], bool]] = []
        rest_cands = [c for c in cands_all if c[3]]
        used_keys = set()
        if rest_cands:
            rc = rest_cands[len(rest_cands) // 2]
            chosen.append(rc)
            used_keys.add((rc[0], rc[1]))

        rem_slots = K_WIN - len(chosen)
        pool = [c for c in cands_all if (c[0], c[1]) not in used_keys]
        if pool and rem_slots > 0:
            if len(pool) <= rem_slots:
                chosen.extend(pool)
            else:
                pick_idx = np.round(np.linspace(0, len(pool) - 1, rem_slots)).astype(np.int64)
                for pi in pick_idx:
                    chosen.append(pool[int(pi)])

        seg_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for w_i, (seg_id_i, c_pos_i, tgts, _) in enumerate(chosen[:K_WIN]):
            v_seg, i_seg, t_seg = segs_data[seg_id_i]
            st_pre = np.where(i_seg[: c_pos_i + 1] >= REST_THRESH_C, 0, np.where(i_seg[: c_pos_i + 1] <= -REST_THRESH_C, 2, 1))
            act_pre = st_pre[(st_pre == 0) | (st_pre == 2)]
            first_act = int(act_pre[0]) if act_pre.size > 0 else 0
            key_sc = (seg_id_i, first_act)
            if key_sc not in seg_cache:
                seg_cache[key_sc] = _compute_causal_seg_states(i_seg, t_seg, first_act)
            w = build_single_aux_window_from_raw(
                v_seg, i_seg, t_seg, u_init, bool(u_valid), c_pos_i, tgts,
                precomputed=seg_cache[key_sc],
            )
            x9_all[c_idx, w_i] = w["x9"]
            dt_all[c_idx, w_i] = w["dt_sec"]
            st_all[c_idx, w_i] = w["step_id"]
            drv_all[c_idx, w_i] = w["is_drv"]
            cut_all[c_idx, w_i] = w["cut_pos"]
            nv_all[c_idx, w_i] = w["n_valid"]
            win_valid[c_idx, w_i] = True
            tgt_pos_all[c_idx, w_i] = w["tgt_pos"]
            tgt_val_all[c_idx, w_i] = w["tgt_valid"]
            tgt_dv_all[c_idx, w_i] = w["tgt_dv"]
            tgt_dt_all[c_idx, w_i] = w["tgt_dt"]
            tgt_reg_all[c_idx, w_i] = w["tgt_regime"]

    return {
        "split": split_name,
        "cell_idx": cell_idx,
        "dataset": ds,
        "file_name": fn,
        "u_init_valid": bool(u_valid),
        "x9": x9_all,
        "dt_sec": dt_all,
        "step_id": st_all,
        "is_drv": drv_all,
        "cut_pos": cut_all,
        "n_valid": nv_all,
        "win_valid": win_valid,
        "tgt_pos": tgt_pos_all,
        "tgt_valid": tgt_val_all,
        "tgt_dv": tgt_dv_all,
        "tgt_dt": tgt_dt_all,
        "tgt_regime": tgt_reg_all,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    from scripts.phase6.vrcss_preflight import load_train_val_whitelist
    from scripts.phase_q2.extract_q2_waveforms import DEFAULT_META_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, min(12, os.cpu_count() or 4)))
    ap.add_argument("--out-npz", type=str, default=str(DEFAULT_AUX_NPZ))
    args = ap.parse_args()

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = Path(args.out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)

    bundle = torch.load(DEFAULT_BUNDLE_PATH, map_location="cpu", weights_only=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    meta = torch.load(DEFAULT_META_PATH, map_location="cpu", weights_only=False)
    assert meta.get("test_accessed") is False and "test" not in meta
    wl = load_train_val_whitelist()

    tr_sp, va_sp = bundle["train"], bundle["val"]
    tr_sha = compute_ordered_id_sha256(tr_sp["file_name"])
    va_sha = compute_ordered_id_sha256(va_sp["file_name"])

    tasks = []
    for sp_name, sp_data, meta_sp in (("train", tr_sp, meta["train"]), ("val", va_sp, meta["val"])):
        fns = list(sp_data["file_name"])
        dss = list(sp_data["dataset"])
        nom_qs = np.asarray(meta_sp["nom_q_ah"], dtype=np.float64)
        for i in range(len(fns)):
            info = wl[(sp_name, fns[i])]
            assert info["dataset"] == dss[i]
            tasks.append((sp_name, fns[i], dss[i], i, float(nom_qs[i]), info["pkl_path"]))

    print(f"=== Building Strictly Causal Aux Cache ({len(tasks)} cells, K_WIN={K_WIN}, L_AUX={L_AUX_MAX}, ZERO test) ===")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(_extract_cell_aux, tasks, chunksize=8))

    tr_res = sorted([r for r in results if r["split"] == "train"], key=lambda r: r["cell_idx"])
    va_res = sorted([r for r in results if r["split"] == "val"], key=lambda r: r["cell_idx"])
    assert len(tr_res) == 578 and len(va_res) == 183

    def _stack(res_list: List[Dict[str, Any]], pref: str) -> Dict[str, np.ndarray]:
        keys = ("x9", "dt_sec", "step_id", "is_drv", "cut_pos", "n_valid", "win_valid", "tgt_pos", "tgt_valid", "tgt_dv", "tgt_dt", "tgt_regime")
        out = {f"{pref}_{k}": np.stack([r[k] for r in res_list], axis=0) for k in keys}
        out[f"{pref}_u_init_valid"] = np.array([r["u_init_valid"] for r in res_list], dtype=bool)
        return out

    save_d: Dict[str, Any] = {
        "test_accessed": np.array([False]),
        "train_ordered_id_sha256": np.array([tr_sha]),
        "val_ordered_id_sha256": np.array([va_sha]),
        "horizons_sec": np.array(HORIZONS_SEC, dtype=np.float32),
        "tol_frac": np.array([TOL_FRAC], dtype=np.float32),
        "k_win": np.array([K_WIN], dtype=np.int32),
        "l_pre_max": np.array([L_PRE_MAX], dtype=np.int32),
        "l_drv_max": np.array([L_DRV_MAX], dtype=np.int32),
        "l_aux_max": np.array([L_AUX_MAX], dtype=np.int32),
    }
    save_d.update(_stack(tr_res, "train"))
    save_d.update(_stack(va_res, "val"))

    # Note: we save uncompressed? No, compressed is much smaller for upload (~200 MB vs ~800 MB) and fast to load!
    np.savez_compressed(out_npz, **save_d)
    elapsed = time.perf_counter() - t0
    sz_mb = out_npz.stat().st_size / (1024.0 * 1024.0)
    sha_npz = _sha256_file(out_npz)

    tr_wv = save_d["train_win_valid"]
    va_wv = save_d["val_win_valid"]
    tr_tv = save_d["train_tgt_valid"]
    va_tv = save_d["val_tgt_valid"]
    tr_reg = save_d["train_tgt_regime"]
    va_reg = save_d["val_tgt_regime"]

    meta_out = {
        "cache_path": str(out_npz),
        "cache_size_mb": round(sz_mb, 2),
        "cache_sha256": sha_npz,
        "test_accessed": False,
        "train_ordered_id_sha256": tr_sha,
        "val_ordered_id_sha256": va_sha,
        "horizons_sec": list(HORIZONS_SEC),
        "tol_frac": TOL_FRAC,
        "k_win": K_WIN,
        "l_pre_max": L_PRE_MAX,
        "l_drv_max": L_DRV_MAX,
        "l_aux_max": L_AUX_MAX,
        "min_cycle_for_aux": 4,
        "driving_channel_whitelist": DRIVING_CHANNEL_WHITELIST,
        "driving_channel_masked_neutral_zero": DRIVING_CHANNEL_MASKED_NEUTRAL_ZERO,
        "train_stats": {
            "n_valid_windows": int(tr_wv.sum()),
            "n_valid_cycles_with_win": int(tr_wv.any(axis=-1).sum()),
            "n_valid_targets_by_h": [int(tr_tv[..., h].sum()) for h in range(3)],
            "n_rest_targets_by_h": [int((tr_tv[..., h] & (tr_reg[..., h] == 0)).sum()) for h in range(3)],
            "n_loaded_targets_by_h": [int((tr_tv[..., h] & (tr_reg[..., h] == 1)).sum()) for h in range(3)],
            "n_mixed_targets_by_h": [int((tr_tv[..., h] & (tr_reg[..., h] == 2)).sum()) for h in range(3)],
        },
        "val_stats": {
            "n_valid_windows": int(va_wv.sum()),
            "n_valid_cycles_with_win": int(va_wv.any(axis=-1).sum()),
            "n_valid_targets_by_h": [int(va_tv[..., h].sum()) for h in range(3)],
            "n_rest_targets_by_h": [int((va_tv[..., h] & (va_reg[..., h] == 0)).sum()) for h in range(3)],
            "n_loaded_targets_by_h": [int((va_tv[..., h] & (va_reg[..., h] == 1)).sum()) for h in range(3)],
            "n_mixed_targets_by_h": [int((va_tv[..., h] & (va_reg[..., h] == 2)).sum()) for h in range(3)],
        },
        "elapsed_sec": round(elapsed, 2),
    }
    write_strict_json(OUT_DIR / "aux_cache_manifest.json", meta_out)
    print(f"Saved {out_npz} ({sz_mb:.2f} MB, sha256={sha_npz[:16]}...) in {elapsed:.1f}s")
    print("Train stats:", meta_out["train_stats"])
    print("Val stats:", meta_out["val_stats"])


if __name__ == "__main__":
    main()

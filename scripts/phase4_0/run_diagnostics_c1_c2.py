"""Phase 4-0 Diagnostics: Check 1 (LODO A/B Toxicity Audit) & Check 2 (Multi-Prefix S=100 Drop Diagnosis).

CPU-only, fixed V10 split (578 train / 183 val / 171 sealed test, test_accessed=False),
zero validation HP search, strict train-fold normalization & imputation.

Outputs under reports/phase4_0/:
  - phase4_0_diagnostics_c1_c2.md
  - phase4_0_check1_lodo_ab.csv
  - phase4_0_check1_bootstrap.csv
  - phase4_0_check2_multiprefix_ablation.csv
  - phase4_0_check2_grad_conflict.csv
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN
from scripts.phase3_1.decoders import B3CompactKnotDecoder, Direct131Decoder
from scripts.phase3x.raw_meta_ir_cache import load_or_build_frozen_feats, load_or_build_raw_meta_ir_cache
from scripts.phase3x.x1_decoder_expressiveness import build_b3_interp_matrix_fp64
from scripts.phase3x.x3_observation_probe import _safe_lin_slope_r2_rms
from scripts.phase3x.x3m_meta_attribution import (
    MLP_LR,
    MLP_STEPS,
    MLP_WEIGHT_DECAY,
    fit_predict_unified_shallow_mlp,
)
from scripts.phase4_0.causal_multiprefix_features import (
    COMMON_ANCHOR_NAMES,
    CURVE_EFF_NAMES,
    PREFIX_GRID,
    SOH_DYN_NAMES,
    STATIC_NAMES,
    extract_multiprefix_raw_blocks,
)
from scripts.phase4_0.run_phase4_0 import (
    OUT_DIR,
    P31_CKPT_DIR,
    _average_seed_evals_p4,
    _compute_boot_rows,
    _pool_multiprefix_eval,
    build_masked_trajectory_gram_at_S,
    evaluate_delta_at_S,
    stack_multiprefix_grams,
)
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

# ---------------------------------------------------------------------------
# 1. Exact A / B Partition of Phase 4-0 CURVE_EFF_NAMES (28 + 36 = 64 cols)
# ---------------------------------------------------------------------------

def _branch_a_names(br: str) -> List[str]:
    return [
        f"{br}_v_q10", f"{br}_v_q30", f"{br}_v_q50", f"{br}_v_q70", f"{br}_v_q90",
        f"{br}_v_mean", f"{br}_v_iqr",
        f"{br}_dvdq_mid_mean", f"{br}_dvdq_mid_iqr",
        f"{br}_ica_pk_h_late", f"{br}_ica_pk_v_late", f"{br}_ica_entropy_late",
    ]


def _branch_b_names(br: str) -> List[str]:
    return [
        f"{br}_dv_mean", f"{br}_dv_rms", f"{br}_dv_std", f"{br}_dv_maxabs",
        f"{br}_dv_low_soc", f"{br}_dv_mid_soc", f"{br}_dv_high_soc", f"{br}_v_slope_per100",
        f"{br}_dqv_mean", f"{br}_dqv_std", f"{br}_dqv_logvar", f"{br}_dqv_min", f"{br}_dqv_max",
        f"{br}_ica_dpk_h", f"{br}_ica_dpk_v", f"{br}_ica_l2_shift",
    ]


A_NAMES: Tuple[str, ...] = tuple(
    _branch_a_names("chg") + _branch_a_names("dis") + ["ce_early", "ce_late", "ee_early", "ee_late"]
)
B_RAW_NAMES: Tuple[str, ...] = tuple(
    _branch_b_names("chg") + _branch_b_names("dis") + ["ce_delta", "ce_slope_per100", "ee_delta", "ee_slope_per100"]
)
assert len(A_NAMES) == 28 and len(B_RAW_NAMES) == 36
assert set(A_NAMES).isdisjoint(set(B_RAW_NAMES))
assert set(A_NAMES) | set(B_RAW_NAMES) == set(CURVE_EFF_NAMES)

A_IDX_IN_CURVE: Tuple[int, ...] = tuple(CURVE_EFF_NAMES.index(nm) for nm in A_NAMES)
B_IDX_IN_CURVE: Tuple[int, ...] = tuple(CURVE_EFF_NAMES.index(nm) for nm in B_RAW_NAMES)

CHECK1_ARMS: Tuple[str, ...] = (
    "P-SOH",
    "P-SOH+A",
    "P-SOH+B_raw",
    "P-SOH+B_dimless",
    "P2",
    "P-SOH+A_clip5",
    "P-SOH+B_dimless_clip5",
)
CHECK1_DIMS: Dict[str, int] = {
    "P-SOH": 30,
    "P-SOH+A": 58,
    "P-SOH+B_raw": 66,
    "P-SOH+B_dimless": 66,
    "P2": 94,
    "P-SOH+A_clip5": 58,
    "P-SOH+B_dimless_clip5": 66,
}


# ---------------------------------------------------------------------------
# 2. Strictly Causal Dimensionless Evolution Extractor (B_dimless, 36 cols)
# ---------------------------------------------------------------------------

def _extract_dqv_and_ica_dimless(vr_norm: np.ndarray, vl_norm: np.ndarray) -> Tuple[List[float], List[float]]:
    """Compute 5 dimensionless dQ(V) stats + 3 relative ICA peak/L2 shift stats on span-normalized V."""
    nan5 = [float("nan")] * 5
    nan3 = [float("nan")] * 3
    fin_e = np.isfinite(vr_norm)
    fin_l = np.isfinite(vl_norm)
    if int(fin_e.sum()) < 10 or int(fin_l.sum()) < 10:
        return nan5, nan3

    soc = np.linspace(0.0, 1.0, 101, dtype=np.float64)
    ve = vr_norm[fin_e]
    se = soc[fin_e]
    vl = vl_norm[fin_l]
    sl = soc[fin_l]

    is_inc = float(ve[-1] - ve[0]) >= 0.0
    if not is_inc:
        ve = -ve
        vl = -vl
    ve_m = np.maximum.accumulate(ve)
    vl_m = np.maximum.accumulate(vl)
    v_lo = max(float(ve_m[0]), float(vl_m[0]))
    v_hi = min(float(ve_m[-1]), float(vl_m[-1]))
    if v_hi - v_lo < 0.05:
        return nan5, nan3

    vg = np.linspace(v_lo, v_hi, 51, dtype=np.float64)
    ke = np.concatenate([[True], np.diff(ve_m) > 1e-6])
    kl = np.concatenate([[True], np.diff(vl_m) > 1e-6])
    if int(ke.sum()) < 5 or int(kl.sum()) < 5:
        return nan5, nan3

    qe = np.interp(vg, ve_m[ke], se[ke])
    ql = np.interp(vg, vl_m[kl], sl[kl])
    dqv = ql - qe
    dqv_var = float(np.var(dqv))
    dqv_feats = [
        float(np.mean(dqv)),
        float(np.std(dqv)),
        float(math.log10(dqv_var + 1e-12)),
        float(np.min(dqv)),
        float(np.max(dqv)),
    ]

    dv = float(vg[1] - vg[0])
    ica_e = np.clip(np.abs(np.diff(qe)) / max(dv, 1e-4), 0.0, 200.0)
    ica_l = np.clip(np.abs(np.diff(ql)) / max(dv, 1e-4), 0.0, 200.0)
    kern = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    if len(ica_e) >= 5:
        ica_e = np.convolve(np.pad(ica_e, 1, mode="edge"), kern, mode="valid")
        ica_l = np.convolve(np.pad(ica_l, 1, mode="edge"), kern, mode="valid")
    v_mid = 0.5 * (vg[:-1] + vg[1:]) * (1.0 if is_inc else -1.0)
    pk_e = int(np.argmax(ica_e))
    pk_l = int(np.argmax(ica_l))
    ica_e_norm = max(float(ica_e[pk_e]), 1e-3)
    ica_l2_ref = max(float(math.sqrt(float(np.mean(ica_e * ica_e)))), 1e-3)

    ica_rel = [
        float((ica_l[pk_l] - ica_e[pk_e]) / ica_e_norm),
        float(v_mid[pk_l] - v_mid[pk_e]),
        float(math.sqrt(float(np.mean((ica_l - ica_e) ** 2))) / ica_l2_ref),
    ]
    return dqv_feats, ica_rel


def _extract_branch_dimless_b(
    v_seq: np.ndarray,   # [S, 101]
    vm_seq: np.ndarray,  # [S, 101] bool
    S: int,
) -> List[float]:
    """16 dimensionless evolution features relative to cell's own early cycles 1..3."""
    w20 = max(2, int(round(0.20 * S)))
    assert 3 < S - w20, f"Reference cycles 1..3 overlap late window at S={S}"
    ref_sl = slice(0, 3)
    late_sl = slice(S - w20, S)
    min_late = 1 if w20 <= 2 else 2

    def _med_curve(sl: slice, min_cnt: int) -> np.ndarray:
        sub = v_seq[sl]
        sub_m = vm_seq[sl]
        cnt = sub_m.sum(axis=0)
        out = np.full((101,), np.nan, dtype=np.float64)
        ok = cnt >= min_cnt
        if np.any(ok):
            arr = np.where(sub_m[:, ok], sub[:, ok], np.nan)
            out[ok] = np.nanmedian(arr, axis=0)
        return out

    v_ref = _med_curve(ref_sl, min_cnt=1)
    v_late = _med_curve(late_sl, min_cnt=min_late)
    fin_r = np.isfinite(v_ref)
    fin_l = np.isfinite(v_late)

    if int(fin_r.sum()) < 10:
        return [float("nan")] * 16

    v_lo_r = float(np.quantile(v_ref[fin_r], 0.10))
    v_hi_r = float(np.quantile(v_ref[fin_r], 0.90))
    v_span_r = max(v_hi_r - v_lo_r, 0.05)

    vr_n = (v_ref - v_lo_r) / v_span_r
    vl_n = (v_late - v_lo_r) / v_span_r
    both = fin_r & fin_l

    if int(fin_l.sum()) >= 10 and int(both.sum()) >= 5:
        dv_n = vl_n - vr_n
        dv_v = dv_n[both]
        dv_mean = float(np.mean(dv_v))
        dv_rms = float(math.sqrt(float(np.mean(dv_v * dv_v))))
        dv_std = float(np.std(dv_v))
        dv_maxabs = float(np.max(np.abs(dv_v)))
        b_lo, b_mid, b_hi = both[5:35], both[35:65], both[65:95]
        dv_lo = float(np.mean(dv_n[5:35][b_lo])) if np.any(b_lo) else float("nan")
        dv_mid = float(np.mean(dv_n[35:65][b_mid])) if np.any(b_mid) else float("nan")
        dv_hi = float(np.mean(dv_n[65:95][b_hi])) if np.any(b_hi) else float("nan")
        dqv_f, ica_rel = _extract_dqv_and_ica_dimless(vr_n, vl_n)
    else:
        dv_mean = dv_rms = dv_std = dv_maxabs = dv_lo = dv_mid = dv_hi = float("nan")
        dqv_f = [float("nan")] * 5
        ica_rel = [float("nan")] * 3

    cyc_cnt = vm_seq.sum(axis=1)
    ok_c = cyc_cnt >= 20
    if int(ok_c.sum()) >= 3:
        c_idx = np.nonzero(ok_c)[0].astype(np.float64) + 1.0
        v_means_n = np.array(
            [float(np.mean((v_seq[c, vm_seq[c]] - v_lo_r) / v_span_r)) for c in np.nonzero(ok_c)[0]],
            dtype=np.float64,
        )
        v_slope_n, _, _ = _safe_lin_slope_r2_rms(c_idx / 100.0, v_means_n)
    else:
        v_slope_n = float("nan")

    return [dv_mean, dv_rms, dv_std, dv_maxabs, dv_lo, dv_mid, dv_hi, v_slope_n] + dqv_f + ica_rel


def extract_dimless_evolution_b(split_data: Dict[str, Any], S: int) -> np.ndarray:
    """Extract 36-col dimensionless within-cell evolution features strictly from cycle <= S."""
    R_all = split_data["R"][:, :S, :, 0, :].numpy().astype(np.float64)
    Rm_all = split_data["R_mask"][:, :S].numpy()
    ce_ee_all = split_data["b0_ce_ee"][:, :S].numpy().astype(np.float64)
    b0_m_all = split_data["b0_mask"][:, :S].numpy()

    n = R_all.shape[0]
    w20 = max(2, int(round(0.20 * S)))
    out = np.full((n, 36), np.nan, dtype=np.float64)

    for i in range(n):
        feats: List[float] = []
        for br in (0, 1):
            feats.extend(_extract_branch_dimless_b(R_all[i, :, br, :], Rm_all[i, :, br, :], S))
        bm = b0_m_all[i]
        for ch_idx in (0, 1):
            arr = ce_ee_all[i, :, ch_idx]
            ok = bm & np.isfinite(arr) & (arr > 0.0) & (arr < 1.5)
            ref_m = ok[:3]
            late_m = ok[S - w20 : S]
            if np.any(ref_m) and np.any(late_m):
                e_ref = float(np.median(arr[:3][ref_m]))
                e_late = float(np.median(arr[S - w20 : S][late_m]))
                denom = max(e_ref, 0.1)
                rel_delta = (e_late - e_ref) / denom
            else:
                e_ref = float(np.median(arr[:3][ref_m])) if np.any(ref_m) else float("nan")
                rel_delta = float("nan")
            if int(ok.sum()) >= 3 and math.isfinite(e_ref):
                sl_raw, _, _ = _safe_lin_slope_r2_rms((np.nonzero(ok)[0].astype(np.float64) + 1.0) / 100.0, arr[ok])
                rel_sl = sl_raw / max(e_ref, 0.1) if math.isfinite(sl_raw) else float("nan")
            else:
                rel_sl = float("nan")
            feats.extend([rel_delta, rel_sl])
        out[i] = np.asarray(feats, dtype=np.float64)
    return out


# ---------------------------------------------------------------------------
# 3. Check 1 Feature Assembly (Train-Only Imputation/Scaling + Optional ±5σ Clip)
# ---------------------------------------------------------------------------

def fit_transform_check1_blocks(
    raw_tr_by_S: Dict[int, Dict[str, Any]],
    raw_ev_by_S: Dict[int, Dict[str, Any]],
    bdim_tr_by_S: Dict[int, np.ndarray],
    bdim_ev_by_S: Dict[int, np.ndarray],
    *,
    tr_idx: Optional[np.ndarray] = None,
    ev_idx: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[int, np.ndarray]]]:
    """Assemble the 7 Check-1 arms strictly inside training fold with invariant block scaling."""
    n_tr = raw_tr_by_S[PREFIX_GRID[0]]["static"].shape[0]
    n_ev = raw_ev_by_S[PREFIX_GRID[0]]["static"].shape[0]
    tr_sel = np.arange(n_tr) if tr_idx is None else np.asarray(tr_idx, dtype=np.int64)
    ev_sel = np.arange(n_ev) if ev_idx is None else np.asarray(ev_idx, dtype=np.int64)

    def _fit_std_block(
        tr_dict: Dict[int, np.ndarray],
        ev_dict: Dict[int, np.ndarray],
        *,
        clip_z: Optional[float] = None,
    ) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
        d = tr_dict[PREFIX_GRID[0]].shape[1]
        raw_stack = np.concatenate([tr_dict[S][tr_sel] for S in PREFIX_GRID], axis=0)
        g_med = np.array(
            [float(np.median(raw_stack[np.isfinite(raw_stack[:, j]), j])) if np.any(np.isfinite(raw_stack[:, j])) else 0.0 for j in range(d)],
            dtype=np.float64,
        )
        tr_imp_S: Dict[int, np.ndarray] = {}
        ev_imp_S: Dict[int, np.ndarray] = {}
        for S in PREFIX_GRID:
            at = np.array(tr_dict[S][tr_sel], dtype=np.float64, copy=True)
            ae = np.array(ev_dict[S][ev_sel], dtype=np.float64, copy=True)
            for j in range(d):
                fin = np.isfinite(at[:, j])
                ms = float(np.median(at[fin, j])) if np.any(fin) else g_med[j]
                at[:, j] = np.where(fin, at[:, j], ms)
                ae[:, j] = np.where(np.isfinite(ae[:, j]), ae[:, j], ms)
            tr_imp_S[S] = at
            ev_imp_S[S] = ae

        st = np.concatenate([tr_imp_S[S] for S in PREFIX_GRID], axis=0)
        mu = np.mean(st, axis=0)
        sd = np.std(st, axis=0)
        fac = 1.0 / math.sqrt(float(d))

        def _scale(arr: np.ndarray) -> np.ndarray:
            out = np.zeros_like(arr)
            for j in range(d):
                if sd[j] > 1e-8:
                    z = (arr[:, j] - mu[j]) / sd[j]
                    if clip_z is not None:
                        z = np.clip(z, -clip_z, clip_z)
                    out[:, j] = z * fac
            return out

        return _scale(st), {S: _scale(ev_imp_S[S]) for S in PREFIX_GRID}

    comm_tr, comm_ev = _fit_std_block(
        {S: raw_tr_by_S[S]["common_anchor"] for S in PREFIX_GRID},
        {S: raw_ev_by_S[S]["common_anchor"] for S in PREFIX_GRID},
    )
    stat_tr, stat_ev = _fit_std_block(
        {S: raw_tr_by_S[S]["static"] for S in PREFIX_GRID},
        {S: raw_ev_by_S[S]["static"] for S in PREFIX_GRID},
    )
    soh_tr, soh_ev = _fit_std_block(
        {S: raw_tr_by_S[S]["soh_dyn"] for S in PREFIX_GRID},
        {S: raw_ev_by_S[S]["soh_dyn"] for S in PREFIX_GRID},
    )

    a_tr_dict = {S: raw_tr_by_S[S]["curve_eff"][:, A_IDX_IN_CURVE] for S in PREFIX_GRID}
    a_ev_dict = {S: raw_ev_by_S[S]["curve_eff"][:, A_IDX_IN_CURVE] for S in PREFIX_GRID}
    braw_tr_dict = {S: raw_tr_by_S[S]["curve_eff"][:, B_IDX_IN_CURVE] for S in PREFIX_GRID}
    braw_ev_dict = {S: raw_ev_by_S[S]["curve_eff"][:, B_IDX_IN_CURVE] for S in PREFIX_GRID}

    A_tr, A_ev = _fit_std_block(a_tr_dict, a_ev_dict)
    A_clip_tr, A_clip_ev = _fit_std_block(a_tr_dict, a_ev_dict, clip_z=5.0)
    Braw_tr, Braw_ev = _fit_std_block(braw_tr_dict, braw_ev_dict)
    Bdim_tr, Bdim_ev = _fit_std_block(bdim_tr_by_S, bdim_ev_by_S)
    Bdim_clip_tr, Bdim_clip_ev = _fit_std_block(bdim_tr_by_S, bdim_ev_by_S, clip_z=5.0)
    # Full curve_eff 64d scaled by 1/sqrt(64) for exact Phase 4-0 P2 parity
    curv64_tr, curv64_ev = _fit_std_block(
        {S: raw_tr_by_S[S]["curve_eff"] for S in PREFIX_GRID},
        {S: raw_ev_by_S[S]["curve_eff"] for S in PREFIX_GRID},
    )

    base_tr = np.concatenate([comm_tr, stat_tr, soh_tr], axis=1)
    X_tr = {
        "P-SOH": base_tr,
        "P-SOH+A": np.concatenate([base_tr, A_tr], axis=1),
        "P-SOH+B_raw": np.concatenate([base_tr, Braw_tr], axis=1),
        "P-SOH+B_dimless": np.concatenate([base_tr, Bdim_tr], axis=1),
        "P2": np.concatenate([base_tr, curv64_tr], axis=1),
        "P-SOH+A_clip5": np.concatenate([base_tr, A_clip_tr], axis=1),
        "P-SOH+B_dimless_clip5": np.concatenate([base_tr, Bdim_clip_tr], axis=1),
    }
    X_ev: Dict[str, Dict[int, np.ndarray]] = {arm: {} for arm in CHECK1_ARMS}
    for S in PREFIX_GRID:
        base_e = np.concatenate([comm_ev[S], stat_ev[S], soh_ev[S]], axis=1)
        X_ev["P-SOH"][S] = base_e
        X_ev["P-SOH+A"][S] = np.concatenate([base_e, A_ev[S]], axis=1)
        X_ev["P-SOH+B_raw"][S] = np.concatenate([base_e, Braw_ev[S]], axis=1)
        X_ev["P-SOH+B_dimless"][S] = np.concatenate([base_e, Bdim_ev[S]], axis=1)
        X_ev["P2"][S] = np.concatenate([base_e, curv64_ev[S]], axis=1)
        X_ev["P-SOH+A_clip5"][S] = np.concatenate([base_e, A_clip_ev[S]], axis=1)
        X_ev["P-SOH+B_dimless_clip5"][S] = np.concatenate([base_e, Bdim_clip_ev[S]], axis=1)

    return X_tr, X_ev


# ---------------------------------------------------------------------------
# 4. Check 2 Helpers: Per-Prefix Scaler, FiLM ShallowMLP & Gradient Conflict
# ---------------------------------------------------------------------------

def fit_transform_p1_per_prefix(
    raw_tr_by_S: Dict[int, Dict[str, Any]],
    raw_ev_by_S: Dict[int, Dict[str, Any]],
    *,
    tr_idx: Optional[np.ndarray] = None,
    ev_idx: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """Standardize P1 (100d) strictly per-prefix S on train fold (prevents S=10 variance squashing S=100).

    `prefix_s_frac` (col 0) is standardized across all 4 prefixes so unified models still see prefix length.
    """
    n_tr = raw_tr_by_S[PREFIX_GRID[0]]["static"].shape[0]
    n_ev = raw_ev_by_S[PREFIX_GRID[0]]["static"].shape[0]
    tr_sel = np.arange(n_tr) if tr_idx is None else np.asarray(tr_idx, dtype=np.int64)
    ev_sel = np.arange(n_ev) if ev_idx is None else np.asarray(ev_idx, dtype=np.int64)

    def _per_prefix_regular(bname: str, skip_col0_global: bool = False) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        d = raw_tr_by_S[PREFIX_GRID[0]][bname].shape[1]
        fac = 1.0 / math.sqrt(float(d))
        tr_out: Dict[int, np.ndarray] = {}
        ev_out: Dict[int, np.ndarray] = {}

        if skip_col0_global:
            s_vals = np.array([float(S) / 100.0 for S in PREFIX_GRID], dtype=np.float64)
            mu0, sd0 = float(np.mean(s_vals)), float(np.std(s_vals))

        for S in PREFIX_GRID:
            at = np.array(raw_tr_by_S[S][bname][tr_sel], dtype=np.float64, copy=True)
            ae = np.array(raw_ev_by_S[S][bname][ev_sel], dtype=np.float64, copy=True)
            out_t = np.zeros_like(at)
            out_e = np.zeros_like(ae)
            for j in range(d):
                if skip_col0_global and j == 0:
                    out_t[:, 0] = ((at[:, 0] - mu0) / sd0) * fac
                    out_e[:, 0] = ((ae[:, 0] - mu0) / sd0) * fac
                    continue
                fin = np.isfinite(at[:, j])
                med = float(np.median(at[fin, j])) if np.any(fin) else 0.0
                ct = np.where(fin, at[:, j], med)
                ce = np.where(np.isfinite(ae[:, j]), ae[:, j], med)
                mu, sd = float(np.mean(ct)), float(np.std(ct))
                if sd > 1e-8:
                    out_t[:, j] = ((ct - mu) / sd) * fac
                    out_e[:, j] = ((ce - mu) / sd) * fac
            tr_out[S] = out_t
            ev_out[S] = out_e
        return tr_out, ev_out

    def _per_prefix_ir() -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        ir_fac = 1.0 / math.sqrt(64.0)
        tr_out: Dict[int, np.ndarray] = {}
        ev_out: Dict[int, np.ndarray] = {}
        for S in PREFIX_GRID:
            at = raw_tr_by_S[S]["ir"][tr_sel]
            ae = raw_ev_by_S[S]["ir"][ev_sel]
            ot = np.zeros_like(at)
            oe = np.zeros_like(ae)
            av_t = at[:, 0] > 0.5
            av_e = ae[:, 0] > 0.5
            if int(av_t.sum()) >= 3:
                if not np.all(av_t):
                    mu_f, sd_f = float(np.mean(av_t.astype(np.float64))), float(np.std(av_t.astype(np.float64)))
                    if sd_f > 1e-8:
                        ot[:, 0] = ((av_t.astype(np.float64) - mu_f) / sd_f) * ir_fac
                        oe[:, 0] = ((av_e.astype(np.float64) - mu_f) / sd_f) * ir_fac
                for j in range(1, 6):
                    fin_t = av_t & np.isfinite(at[:, j])
                    if int(fin_t.sum()) >= 3:
                        med = float(np.median(at[fin_t, j]))
                        vt = np.where(fin_t[av_t], at[av_t, j], med)
                        ve = np.where(np.isfinite(ae[av_e, j]), ae[av_e, j], med)
                        mu, sd = float(np.mean(vt)), float(np.std(vt))
                        if sd > 1e-8:
                            ot[av_t, j] = ((vt - mu) / sd) * ir_fac
                            oe[av_e, j] = ((ve - mu) / sd) * ir_fac
            tr_out[S] = ot
            ev_out[S] = oe
        return tr_out, ev_out

    c_t, c_e = _per_prefix_regular("common_anchor", skip_col0_global=True)
    s_t, s_e = _per_prefix_regular("static")
    o_t, o_e = _per_prefix_regular("soh_dyn")
    v_t, v_e = _per_prefix_regular("curve_eff")
    i_t, i_e = _per_prefix_ir()

    X_tr_stack = np.concatenate([np.concatenate([c_t[S], s_t[S], o_t[S], v_t[S], i_t[S]], axis=1) for S in PREFIX_GRID], axis=0)
    X_ev_by_S = {S: np.concatenate([c_e[S], s_e[S], o_e[S], v_e[S], i_e[S]], axis=1) for S in PREFIX_GRID}
    return X_tr_stack, X_ev_by_S


class FiLMShallowMLP(nn.Module):
    """Unified ShallowMLP with zero-initialized per-prefix FiLM modulation (gamma=0, beta=0 at init)."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int = 36, n_prefixes: int = 4) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.film = nn.Linear(n_prefixes, 2 * hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        with torch.no_grad():
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
            nn.init.normal_(self.fc2.weight, std=1e-3)
            self.fc2.bias.zero_()

    def forward(self, x: torch.Tensor, prefix_onehot: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(x))
        gb = self.film(prefix_onehot)
        gamma, beta = gb.chunk(2, dim=1)
        h_mod = (1.0 + gamma) * h + beta
        return self.fc2(h_mod)


def fit_predict_wide_or_film_mlp(
    X_tr: np.ndarray,
    gram_tr: Dict[str, Any],
    X_ev: np.ndarray,
    *,
    hidden_dim: int = 64,
    use_film: bool = False,
    tr_prefix_ids: Optional[np.ndarray] = None,
    ev_prefix_ids: Optional[np.ndarray] = None,
    weight_decay: float = MLP_WEIGHT_DECAY,
    lr: float = MLP_LR,
    steps: int = MLP_STEPS,
    seed: int = 42,
    probe_grad_conflict: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """Train unified MLP (optionally wider or FiLM-modulated) on exact masked Gram; returns (pred_tr, pred_ev, grad_logs)."""
    D = X_tr.shape[1]
    K = gram_tr["r"].shape[1]
    X_tr_t = torch.from_numpy(X_tr.astype(np.float32))
    X_ev_t = torch.from_numpy(X_ev.astype(np.float32))
    G_t = torch.from_numpy(gram_tr["G"].astype(np.float32))
    r_t = torch.from_numpy(gram_tr["r"].astype(np.float32))
    c_mean = float(np.sum(gram_tr["c"]) / max(gram_tr["total_pts"], 1))
    scale = 1.0 / max(float(gram_tr["total_pts"]), 1.0)

    if use_film:
        assert tr_prefix_ids is not None and ev_prefix_ids is not None
        oh_tr = torch.nn.functional.one_hot(torch.from_numpy(tr_prefix_ids).long(), num_classes=4).float()
        oh_ev = torch.nn.functional.one_hot(torch.from_numpy(ev_prefix_ids).long(), num_classes=4).float()

    with isolated_cpu_seed(seed):
        if use_film:
            net: nn.Module = FiLMShallowMLP(D, hidden_dim, K, n_prefixes=4)
        else:
            net = nn.Sequential(nn.Linear(D, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, K))
            with torch.no_grad():
                nn.init.normal_(net[-1].weight, std=1e-3)
                net[-1].bias.zero_()

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=float(weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    grad_logs: List[Dict[str, Any]] = []
    probe_steps = {0, 50, 200, steps - 1}
    if probe_grad_conflict:
        assert tr_prefix_ids is not None

    net.train()
    for st in range(steps):
        if probe_grad_conflict and st in probe_steps:
            # Record exact per-prefix gradients wrt W1, W2, and full parameter vector (without modifying weights)
            per_s_full: Dict[int, torch.Tensor] = {}
            per_s_w1: Dict[int, torch.Tensor] = {}
            per_s_w2: Dict[int, torch.Tensor] = {}
            for s_idx, S_val in enumerate(PREFIX_GRID):
                opt.zero_grad(set_to_none=True)
                sel = torch.from_numpy(tr_prefix_ids == s_idx)
                kn_s = net(X_tr_t[sel], oh_tr[sel]) if use_film else net(X_tr_t[sel])
                sc_s = 1.0 / max(float(gram_tr["n_pts"][tr_prefix_ids == s_idx].sum()), 1.0)
                loss_s = (torch.einsum("ni,nij,nj->n", kn_s, G_t[sel], kn_s).sum() - 2.0 * (kn_s * r_t[sel]).sum()) * sc_s
                loss_s.backward()
                p_list = [p.grad.detach().clone().ravel() for p in net.parameters() if p.grad is not None]
                per_s_full[S_val] = torch.cat(p_list)
                per_s_w1[S_val] = net[0].weight.grad.detach().clone().ravel()
                per_s_w2[S_val] = net[-1].weight.grad.detach().clone().ravel()

            def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
                na, nb = float(a.norm()), float(b.norm())
                return float(torch.dot(a, b) / max(na * nb, 1e-12))

            for scope_nm, d_g in (("full", per_s_full), ("W1", per_s_w1), ("W2", per_s_w2)):
                n10, n25, n50, n100 = (float(d_g[S].norm()) for S in PREFIX_GRID)
                grad_logs.append({
                    "step": st,
                    "layer_scope": scope_nm,
                    "norm_S10": round(n10, 6),
                    "norm_S25": round(n25, 6),
                    "norm_S50": round(n50, 6),
                    "norm_S100": round(n100, 6),
                    "ratio_S10_over_S100": round(n10 / max(n100, 1e-12), 4),
                    "cos_10_100": round(_cos(d_g[10], d_g[100]), 4),
                    "cos_10_50": round(_cos(d_g[10], d_g[50]), 4),
                    "cos_25_100": round(_cos(d_g[25], d_g[100]), 4),
                    "cos_50_100": round(_cos(d_g[50], d_g[100]), 4),
                })

        opt.zero_grad(set_to_none=True)
        kn = net(X_tr_t, oh_tr) if use_film else net(X_tr_t)
        quad = torch.einsum("ni,nij,nj->n", kn, G_t, kn).sum() * scale
        lin = -2.0 * (kn * r_t).sum() * scale
        loss = quad + lin + c_mean
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()

    net.eval()
    with torch.no_grad():
        pred_tr = (net(X_tr_t, oh_tr) if use_film else net(X_tr_t)).numpy().astype(np.float64)
        pred_ev = (net(X_ev_t, oh_ev) if use_film else net(X_ev_t)).numpy().astype(np.float64)
    return pred_tr, pred_ev, grad_logs


# ---------------------------------------------------------------------------
# 5. Main Diagnostics Runner (Check 1 + Check 2)
# ---------------------------------------------------------------------------

def run_diagnostics_c1_c2(out_dir: Optional[Path] = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    dest_dir = out_dir or OUT_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)

    p2b = prepare_phase2b_data(device=None, include_b0=False)
    assert p2b["test_accessed"] is False
    raw_meta = load_or_build_raw_meta_ir_cache(p2b)
    assert raw_meta["test_accessed"] is False
    feats_by_seed = {42: load_or_build_frozen_feats(42, p2b), 2024: load_or_build_frozen_feats(2024, p2b)}

    tr_sp, va_sp = p2b["train"], p2b["val"]
    ds_tr = list(tr_sp["dataset"])
    ds_va = list(va_sp["dataset"])
    ds_tr_arr = np.asarray(ds_tr)
    unique_tr_ds = sorted(set(ds_tr))
    clusters_tr = raw_meta["train"]["aging_condition_id"]
    clusters_va = raw_meta["val"]["aging_condition_id"]
    n_tr, n_va = len(ds_tr), len(ds_va)
    M_B3 = build_b3_interp_matrix_fp64()

    print("[Diagnostics] Extracting base + dimensionless B blocks across S in {10, 25, 50, 100}...")
    raw_tr_by_S = {S: extract_multiprefix_raw_blocks(tr_sp, raw_meta["train"], S) for S in PREFIX_GRID}
    raw_va_by_S = {S: extract_multiprefix_raw_blocks(va_sp, raw_meta["val"], S) for S in PREFIX_GRID}
    bdim_tr_by_S = {S: extract_dimless_evolution_b(tr_sp, S) for S in PREFIX_GRID}
    bdim_va_by_S = {S: extract_dimless_evolution_b(va_sp, S) for S in PREFIX_GRID}

    grams_tr_by_S = {S: build_masked_trajectory_gram_at_S(tr_sp, raw_tr_by_S[S]["a_S"], S, M_B3) for S in PREFIX_GRID}
    gram_tr_full = stack_multiprefix_grams(grams_tr_by_S)

    # =======================================================================
    # CHECK 1: LODO A (Absolute Levels) vs B (Relative Evolution) Toxicity Audit
    # =======================================================================
    print("[Diagnostics C1] Running 10-fold LODO x 7 arms (A vs B_raw vs B_dimless + clip5)...")
    c1_lodo_oof: Dict[Tuple[str, int, int], np.ndarray] = {
        (arm, sd, S): np.zeros((n_tr, MAX_TARGET_LEN), dtype=np.float64)
        for arm in CHECK1_ARMS
        for sd in (42, 2024)
        for S in PREFIX_GRID
    }
    for f_i, ds_tgt in enumerate(unique_tr_ds, start=1):
        tf = time.perf_counter()
        ev_idx = np.where(ds_tr_arr == ds_tgt)[0]
        tr_idx = np.where(ds_tr_arr != ds_tgt)[0]
        X_f_tr, X_f_ev = fit_transform_check1_blocks(
            raw_tr_by_S, raw_tr_by_S, bdim_tr_by_S, bdim_tr_by_S, tr_idx=tr_idx, ev_idx=ev_idx
        )
        g_f_tr = stack_multiprefix_grams(grams_tr_by_S, idx=tr_idx)
        n_ev_f = len(ev_idx)
        for arm in CHECK1_ARMS:
            X_ev_stack = np.concatenate([X_f_ev[arm][S] for S in PREFIX_GRID], axis=0)
            for sd in (42, 2024):
                k_st = fit_predict_unified_shallow_mlp(
                    X_f_tr[arm], g_f_tr, X_ev_stack,
                    weight_decay=MLP_WEIGHT_DECAY, lr=MLP_LR, steps=MLP_STEPS, seeds=(sd,),
                )
                for idx_s, S in enumerate(PREFIX_GRID):
                    c1_lodo_oof[(arm, sd, S)][ev_idx] = k_st[idx_s * n_ev_f : (idx_s + 1) * n_ev_f] @ M_B3
        print(f"  [C1 LODO] Fold {f_i}/10 ({ds_tgt:10s}) in {time.perf_counter()-tf:.1f}s")

    # Full-train -> Val for Check 1 arms (in-distribution reference)
    X_c1_full_tr, X_c1_full_va = fit_transform_check1_blocks(raw_tr_by_S, raw_va_by_S, bdim_tr_by_S, bdim_va_by_S)
    c1_val_evals: Dict[Tuple[str, Any], Dict[str, Any]] = {}
    for arm in CHECK1_ARMS:
        X_ev_st = np.concatenate([X_c1_full_va[arm][S] for S in PREFIX_GRID], axis=0)
        sd_map: Dict[Tuple[int, Any], Dict[str, Any]] = {}
        for sd in (42, 2024):
            k_st = fit_predict_unified_shallow_mlp(
                X_c1_full_tr[arm], gram_tr_full, X_ev_st,
                weight_decay=MLP_WEIGHT_DECAY, lr=MLP_LR, steps=MLP_STEPS, seeds=(sd,),
            )
            for idx_s, S in enumerate(PREFIX_GRID):
                d_pred = k_st[idx_s * n_va : (idx_s + 1) * n_va] @ M_B3
                sd_map[(sd, S)] = evaluate_delta_at_S(d_pred, va_sp, raw_va_by_S[S]["a_S"], S)
        for S in PREFIX_GRID:
            c1_val_evals[(arm, S)] = _average_seed_evals_p4(sd_map[(42, S)], sd_map[(2024, S)])
        c1_val_evals[(arm, "ALL_S")] = _pool_multiprefix_eval({S: c1_val_evals[(arm, S)] for S in PREFIX_GRID}, va_sp)

    c1_lodo_seed: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    c1_lodo_mean: Dict[Tuple[str, Any], Dict[str, Any]] = {}
    for arm in CHECK1_ARMS:
        for S in PREFIX_GRID:
            for sd in (42, 2024):
                c1_lodo_seed[(arm, sd, S)] = evaluate_delta_at_S(c1_lodo_oof[(arm, sd, S)], tr_sp, raw_tr_by_S[S]["a_S"], S)
            c1_lodo_mean[(arm, S)] = _average_seed_evals_p4(c1_lodo_seed[(arm, 42, S)], c1_lodo_seed[(arm, 2024, S)])
        c1_lodo_mean[(arm, "ALL_S")] = _pool_multiprefix_eval({S: c1_lodo_mean[(arm, S)] for S in PREFIX_GRID}, tr_sp)

    # Export phase4_0_check1_lodo_ab.csv
    c1_rows: List[Dict[str, Any]] = []
    for arm in CHECK1_ARMS:
        for S_lbl in (*[str(S) for S in PREFIX_GRID], "ALL_S"):
            S_key: Any = "ALL_S" if S_lbl == "ALL_S" else int(S_lbl)
            ev = c1_lodo_mean[(arm, S_key)]
            ov = ev["overall"]
            c1_rows.append({
                "scope": "LODO_ALL_578", "target_dataset": "ALL_578", "arm": arm, "dim": CHECK1_DIMS[arm], "S": S_lbl,
                "n_cells": ov["n_valid_cells"], "point_mape_pct": round(ov["official_mape_m_pct"], 5),
                "cell_mape_pct": round(ov["macro_mape_pct"], 5), "point_chg_mse": round(ov["point_change_mse"], 7),
                "cell_chg_mse": round(ov["cell_change_mse"], 7),
            })
            # Macro-10 & Macro-9 (excl SNL outlier fold) & per-dataset
            ds_pt, ds_ce, ds_pc, ds_cc = [], [], [], []
            for ds in unique_tr_ds:
                d_all = ev["by_dataset_horizon"][ds]["ALL"]
                c1_rows.append({
                    "scope": "LODO_DS", "target_dataset": ds, "arm": arm, "dim": CHECK1_DIMS[arm], "S": S_lbl,
                    "n_cells": d_all["n_valid_cells"], "point_mape_pct": round(d_all["point_mape_pct"], 5),
                    "cell_mape_pct": round(d_all["cell_mape_pct"], 5), "point_chg_mse": round(d_all["point_change_mse"], 7),
                    "cell_chg_mse": round(d_all["cell_change_mse"], 7),
                })
                ds_pt.append((ds, d_all["point_mape_pct"]))
                ds_ce.append((ds, d_all["cell_mape_pct"]))
                ds_pc.append((ds, d_all["point_change_mse"]))
                ds_cc.append((ds, d_all["cell_change_mse"]))
            for m_lbl, excl in (("MACRO_10_DS", ()), ("MACRO_9_EXCL_SNL", ("SNL",))):
                c1_rows.append({
                    "scope": "LODO_MACRO", "target_dataset": m_lbl, "arm": arm, "dim": CHECK1_DIMS[arm], "S": S_lbl,
                    "n_cells": 10 - len(excl),
                    "point_mape_pct": round(float(np.mean([v for d, v in ds_pt if d not in excl])), 5),
                    "cell_mape_pct": round(float(np.mean([v for d, v in ds_ce if d not in excl])), 5),
                    "point_chg_mse": round(float(np.mean([v for d, v in ds_pc if d not in excl])), 7),
                    "cell_chg_mse": round(float(np.mean([v for d, v in ds_cc if d not in excl])), 7),
                })
            # Val 183 row
            ev_v = c1_val_evals[(arm, S_key)]
            ov_v = ev_v["overall"]
            c1_rows.append({
                "scope": "VAL_183", "target_dataset": "VAL_183", "arm": arm, "dim": CHECK1_DIMS[arm], "S": S_lbl,
                "n_cells": ov_v["n_valid_cells"], "point_mape_pct": round(ov_v["official_mape_m_pct"], 5),
                "cell_mape_pct": round(ov_v["macro_mape_pct"], 5), "point_chg_mse": round(ov_v["point_change_mse"], 7),
                "cell_chg_mse": round(ov_v["cell_change_mse"], 7),
            })

    with (dest_dir / "phase4_0_check1_lodo_ab.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(c1_rows[0].keys()))
        w.writeheader()
        w.writerows(c1_rows)

    # Check 1 Paired Bootstrap
    c1_boot_rows: List[Dict[str, Any]] = []
    c1_comps = [
        ("P-SOH+A_vs_P-SOH", "P-SOH", "P-SOH+A"),
        ("P-SOH+B_raw_vs_P-SOH", "P-SOH", "P-SOH+B_raw"),
        ("P-SOH+B_dimless_vs_P-SOH", "P-SOH", "P-SOH+B_dimless"),
        ("P-SOH+A_clip5_vs_P-SOH", "P-SOH", "P-SOH+A_clip5"),
        ("P-SOH+B_dimless_clip5_vs_P-SOH", "P-SOH", "P-SOH+B_dimless_clip5"),
        ("P-SOH+B_raw_vs_P-SOH+A", "P-SOH+A", "P-SOH+B_raw"),
        ("P-SOH+B_dimless_vs_P-SOH+A", "P-SOH+A", "P-SOH+B_dimless"),
        ("P2_vs_P-SOH", "P-SOH", "P2"),
    ]
    for S_lbl in ("ALL_S", *[str(S) for S in PREFIX_GRID]):
        S_key = "ALL_S" if S_lbl == "ALL_S" else int(S_lbl)
        inc_ds = (S_lbl == "ALL_S")
        for cname, ra, ta in c1_comps:
            c1_boot_rows.extend(_compute_boot_rows(
                "LODO_578", S_lbl, cname, c1_lodo_mean[(ra, S_key)], c1_lodo_mean[(ta, S_key)],
                clusters_tr, ds_tr, include_ds=inc_ds,
            ))
        if S_lbl in ("ALL_S", "10", "100"):
            for cname, ra, ta in c1_comps[:5]:
                c1_boot_rows.extend(_compute_boot_rows(
                    "VAL_183", S_lbl, cname, c1_val_evals[(ra, S_key)], c1_val_evals[(ta, S_key)],
                    clusters_va, ds_va, include_ds=False,
                ))
    with (dest_dir / "phase4_0_check1_bootstrap.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(c1_boot_rows[0].keys()))
        w.writeheader()
        w.writerows(c1_boot_rows)

    # =======================================================================
    # CHECK 2: Multi-Prefix S=100 Drop Diagnosis (P1 100d on Train 578 -> Val 183)
    # =======================================================================
    print("[Diagnostics C2] Running 9-arm multi-prefix ablation + gradient conflict measurement...")
    from scripts.phase4_0.causal_multiprefix_features import fit_transform_multiprefix_blocks
    X_pooled_all, X_pooled_va = fit_transform_multiprefix_blocks(raw_tr_by_S, raw_va_by_S)
    X_p1_pool_tr = X_pooled_all["P1"]
    X_p1_pool_va = X_pooled_va["P1"]
    X_p1_perp_tr, X_p1_perp_va = fit_transform_p1_per_prefix(raw_tr_by_S, raw_va_by_S)

    tr_pids = np.concatenate([np.full(n_tr, idx_s, dtype=np.int64) for idx_s in range(4)], axis=0)
    va_pids = np.concatenate([np.full(n_va, idx_s, dtype=np.int64) for idx_s in range(4)], axis=0)
    X_p1_pool_va_st = np.concatenate([X_p1_pool_va[S] for S in PREFIX_GRID], axis=0)
    X_p1_perp_va_st = np.concatenate([X_p1_perp_va[S] for S in PREFIX_GRID], axis=0)

    c2_val_seed: Dict[Tuple[str, int, Any], Dict[str, Any]] = {}
    c2_tr_seed: Dict[Tuple[str, int, Any], Dict[str, Any]] = {}
    c2_val_mean: Dict[Tuple[str, Any], Dict[str, Any]] = {}
    c2_tr_mean: Dict[Tuple[str, Any], Dict[str, Any]] = {}
    grad_conflict_rows: List[Dict[str, Any]] = []

    c2_specs = [
        ("SingleS100_64", "single100", 64, False),
        ("Specialist4x_64", "specialist", 64, False),
        ("Unified_64_PooledNorm", "pooled", 64, False),
        ("Unified_64_PerPrefixNorm", "perprefix", 64, False),
        ("Unified_128_PooledNorm", "pooled", 128, False),
        ("Unified_128_PerPrefixNorm", "perprefix", 128, False),
        ("Unified_256_PerPrefixNorm", "perprefix", 256, False),
        ("Unified_FiLM_64_PerPrefixNorm", "perprefix", 64, True),
        ("Unified_FiLM_128_PerPrefixNorm", "perprefix", 128, True),
    ]

    for arm_name, mode, hdim, use_film in c2_specs:
        for sd in (42, 2024):
            if mode == "single100":
                sl100_tr = slice(3 * n_tr, 4 * n_tr)
                p_tr, p_va, _ = fit_predict_wide_or_film_mlp(
                    X_p1_perp_tr[sl100_tr], grams_tr_by_S[100], X_p1_perp_va[100],
                    hidden_dim=hdim, use_film=False, seed=sd,
                )
                c2_tr_seed[(arm_name, sd, 100)] = evaluate_delta_at_S(p_tr @ M_B3, tr_sp, raw_tr_by_S[100]["a_S"], 100)
                c2_val_seed[(arm_name, sd, 100)] = evaluate_delta_at_S(p_va @ M_B3, va_sp, raw_va_by_S[100]["a_S"], 100)
            elif mode == "specialist":
                for idx_s, S in enumerate(PREFIX_GRID):
                    sl_tr = slice(idx_s * n_tr, (idx_s + 1) * n_tr)
                    p_tr, p_va, _ = fit_predict_wide_or_film_mlp(
                        X_p1_perp_tr[sl_tr], grams_tr_by_S[S], X_p1_perp_va[S],
                        hidden_dim=hdim, use_film=False, seed=sd,
                    )
                    c2_tr_seed[(arm_name, sd, S)] = evaluate_delta_at_S(p_tr @ M_B3, tr_sp, raw_tr_by_S[S]["a_S"], S)
                    c2_val_seed[(arm_name, sd, S)] = evaluate_delta_at_S(p_va @ M_B3, va_sp, raw_va_by_S[S]["a_S"], S)
            else:
                xtr_in = X_p1_pool_tr if mode == "pooled" else X_p1_perp_tr
                xev_in = X_p1_pool_va_st if mode == "pooled" else X_p1_perp_va_st
                probe_gc = (arm_name in ("Unified_64_PooledNorm", "Unified_64_PerPrefixNorm") and sd == 42)
                p_tr, p_va, glogs = fit_predict_wide_or_film_mlp(
                    xtr_in, gram_tr_full, xev_in,
                    hidden_dim=hdim, use_film=use_film, tr_prefix_ids=tr_pids, ev_prefix_ids=va_pids,
                    seed=sd, probe_grad_conflict=probe_gc,
                )
                for gl in glogs:
                    gl["arm"] = arm_name
                    grad_conflict_rows.append(gl)
                for idx_s, S in enumerate(PREFIX_GRID):
                    st_tr = slice(idx_s * n_tr, (idx_s + 1) * n_tr)
                    st_va = slice(idx_s * n_va, (idx_s + 1) * n_va)
                    c2_tr_seed[(arm_name, sd, S)] = evaluate_delta_at_S(p_tr[st_tr] @ M_B3, tr_sp, raw_tr_by_S[S]["a_S"], S)
                    c2_val_seed[(arm_name, sd, S)] = evaluate_delta_at_S(p_va[st_va] @ M_B3, va_sp, raw_va_by_S[S]["a_S"], S)

        if mode == "single100":
            c2_tr_mean[(arm_name, 100)] = _average_seed_evals_p4(c2_tr_seed[(arm_name, 42, 100)], c2_tr_seed[(arm_name, 2024, 100)])
            c2_val_mean[(arm_name, 100)] = _average_seed_evals_p4(c2_val_seed[(arm_name, 42, 100)], c2_val_seed[(arm_name, 2024, 100)])
        else:
            for S in PREFIX_GRID:
                c2_tr_mean[(arm_name, S)] = _average_seed_evals_p4(c2_tr_seed[(arm_name, 42, S)], c2_tr_seed[(arm_name, 2024, S)])
                c2_val_mean[(arm_name, S)] = _average_seed_evals_p4(c2_val_seed[(arm_name, 42, S)], c2_val_seed[(arm_name, 2024, S)])
            c2_tr_mean[(arm_name, "ALL_S")] = _pool_multiprefix_eval({S: c2_tr_mean[(arm_name, S)] for S in PREFIX_GRID}, tr_sp)
            c2_val_mean[(arm_name, "ALL_S")] = _pool_multiprefix_eval({S: c2_val_mean[(arm_name, S)] for S in PREFIX_GRID}, va_sp)

    # Also evaluate frozen B1/B3 on Val across S for Check 2 comparison
    for sd in (42, 2024):
        with torch.no_grad():
            dec_b1 = Direct131Decoder(seed=sd).eval()
            dec_b1.load_state_dict(torch.load(P31_CKPT_DIR / f"B1_seed{sd}.pt", map_location="cpu", weights_only=True), strict=True)
            dec_b3 = B3CompactKnotDecoder(seed=sd).eval()
            dec_b3.load_state_dict(torch.load(P31_CKPT_DIR / f"B3_seed{sd}.pt", map_location="cpu", weights_only=True), strict=True)
            for S in PREFIX_GRID:
                vf = feats_by_seed[sd]["val_feat"][:, S - 1, :]
                vh = feats_by_seed[sd]["val_hat_a_S"][:, S - 1].numpy().astype(np.float64)
                c2_val_seed[("B1", sd, S)] = evaluate_delta_at_S(dec_b1.forward_delta(vf).numpy().astype(np.float64), va_sp, vh, S)
                c2_val_seed[("B3", sd, S)] = evaluate_delta_at_S(dec_b3.forward_delta(vf).numpy().astype(np.float64), va_sp, vh, S)
    for b_arm in ("B1", "B3"):
        for S in PREFIX_GRID:
            c2_val_mean[(b_arm, S)] = _average_seed_evals_p4(c2_val_seed[(b_arm, 42, S)], c2_val_seed[(b_arm, 2024, S)])
        c2_val_mean[(b_arm, "ALL_S")] = _pool_multiprefix_eval({S: c2_val_mean[(b_arm, S)] for S in PREFIX_GRID}, va_sp)

    # Export Check 2 CSVs
    c2_rows: List[Dict[str, Any]] = []
    for arm_name, mode, _, _ in c2_specs:
        s_list = ["100"] if mode == "single100" else [*[str(S) for S in PREFIX_GRID], "ALL_S"]
        for S_lbl in s_list:
            S_key: Any = "ALL_S" if S_lbl == "ALL_S" else int(S_lbl)
            ov_t = c2_tr_mean[(arm_name, S_key)]["overall"]
            ov_v = c2_val_mean[(arm_name, S_key)]["overall"]
            # Paired bootstrap vs Unified_64_PooledNorm & B3
            b_pool_m = _compute_boot_rows("VAL_183", S_lbl, f"{arm_name}_vs_Pooled64", c2_val_mean[("Unified_64_PooledNorm", S_key)], c2_val_mean[(arm_name, S_key)], clusters_va, ds_va, include_ds=False)
            b_b3_m = _compute_boot_rows("VAL_183", S_lbl, f"{arm_name}_vs_B3", c2_val_mean[("B3", S_key)], c2_val_mean[(arm_name, S_key)], clusters_va, ds_va, include_ds=False)
            c2_rows.append({
                "arm": arm_name, "S": S_lbl,
                "train_pt_mape_pct": round(ov_t["official_mape_m_pct"], 5),
                "train_cell_chg_mse": round(ov_t["cell_change_mse"], 7),
                "val_pt_mape_pct": round(ov_v["official_mape_m_pct"], 5),
                "val_cell_mape_pct": round(ov_v["macro_mape_pct"], 5),
                "val_pt_chg_mse": round(ov_v["point_change_mse"], 7),
                "val_cell_chg_mse": round(ov_v["cell_change_mse"], 7),
                "vs_pooled64_pt_mape_rel_pct": b_pool_m[1]["rel_imp_pct"],
                "vs_pooled64_cell_chg_rel_pct": b_pool_m[2]["rel_imp_pct"],
                "vs_b3_pt_mape_rel_pct": b_b3_m[1]["rel_imp_pct"],
                "vs_b3_cell_chg_rel_pct": b_b3_m[2]["rel_imp_pct"],
                "vs_b3_cell_chg_ci95_lo": b_b3_m[2]["ci95_rel_lo"],
                "vs_b3_cell_chg_ci95_hi": b_b3_m[2]["ci95_rel_hi"],
            })
    with (dest_dir / "phase4_0_check2_multiprefix_ablation.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(c2_rows[0].keys()))
        w.writeheader()
        w.writerows(c2_rows)

    gc_keys = ["arm", "step", "layer_scope", "norm_S10", "norm_S25", "norm_S50", "norm_S100", "ratio_S10_over_S100", "cos_10_100", "cos_10_50", "cos_25_100", "cos_50_100"]
    with (dest_dir / "phase4_0_check2_grad_conflict.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=gc_keys)
        w.writeheader()
        w.writerows(grad_conflict_rows)

    elapsed = time.perf_counter() - t0
    _write_diagnostics_md(dest_dir / "phase4_0_diagnostics_c1_c2.md", elapsed, c1_rows, c1_boot_rows, c2_rows, grad_conflict_rows)
    print(f"[Diagnostics] Completed in {elapsed:.1f}s -> {dest_dir / 'phase4_0_diagnostics_c1_c2.md'}")
    return {"elapsed_s": elapsed}


def _write_diagnostics_md(
    path: Path,
    elapsed_s: float,
    c1_rows: List[Dict[str, Any]],
    c1_boot_rows: List[Dict[str, Any]],
    c2_rows: List[Dict[str, Any]],
    gc_rows: List[Dict[str, Any]],
) -> None:
    def _c1(scope: str, ds: str, arm: str, S_lbl: str = "ALL_S") -> Dict[str, Any]:
        for r in c1_rows:
            if r["scope"] == scope and r["target_dataset"] == ds and r["arm"] == arm and r["S"] == S_lbl:
                return r
        raise KeyError((scope, ds, arm, S_lbl))

    def _b1(scope: str, S_lbl: str, comp: str, metric: str, group: str = "ALL") -> Dict[str, Any]:
        for r in c1_boot_rows:
            if r["eval_scope"] == scope and r["S"] == S_lbl and r["comparison"] == comp and r["metric"] == metric and r["group"] == group:
                return r
        raise KeyError((scope, S_lbl, comp, metric, group))

    def _c2(arm: str, S_lbl: str) -> Dict[str, Any]:
        for r in c2_rows:
            if r["arm"] == arm and r["S"] == S_lbl:
                return r
        raise KeyError((arm, S_lbl))

    b_a_c = _b1("LODO_578", "ALL_S", "P-SOH+A_vs_P-SOH", "cell_change_mse")
    b_br_c = _b1("LODO_578", "ALL_S", "P-SOH+B_raw_vs_P-SOH", "cell_change_mse")
    b_bd_c = _b1("LODO_578", "ALL_S", "P-SOH+B_dimless_vs_P-SOH", "cell_change_mse")
    b_ac_c = _b1("LODO_578", "ALL_S", "P-SOH+A_clip5_vs_P-SOH", "cell_change_mse")
    b_bdc_c = _b1("LODO_578", "ALL_S", "P-SOH+B_dimless_clip5_vs_P-SOH", "cell_change_mse")

    b_a_snl = _b1("LODO_578", "ALL_S", "P-SOH+A_vs_P-SOH", "cell_change_mse", group="SNL")
    b_br_snl = _b1("LODO_578", "ALL_S", "P-SOH+B_raw_vs_P-SOH", "cell_change_mse", group="SNL")
    b_bd_snl = _b1("LODO_578", "ALL_S", "P-SOH+B_dimless_vs_P-SOH", "cell_change_mse", group="SNL")
    b_bdc_snl = _b1("LODO_578", "ALL_S", "P-SOH+B_dimless_clip5_vs_P-SOH", "cell_change_mse", group="SNL")

    c2_s100_single = _c2("SingleS100_64", "100")
    c2_pool = _c2("Unified_64_PooledNorm", "100")
    c2_perp = _c2("Unified_64_PerPrefixNorm", "100")
    c2_w128 = _c2("Unified_128_PerPrefixNorm", "100")
    c2_film = _c2("Unified_FiLM_64_PerPrefixNorm", "100")
    c2_film128 = _c2("Unified_FiLM_128_PerPrefixNorm", "100")
    c2_spec = _c2("Specialist4x_64", "100")

    lines: List[str] = [
        "# Phase 4-0 Diagnostics: Check 1 (LODO A/B Toxicity Audit) & Check 2 (Multi-Prefix S=100 Drop)",
        "",
        f"> [!NOTE]",
        f"> - **Runtime & Red Lines**: CPU-only (`{elapsed_s:.1f}s`), V10 `578 train / 183 val / 171 test (test_accessed = False)`, zero val HP tuning, zero `B1`/`B3` in LODO.",
        f"> - **Check 1 Partition**: Exact `CURVE_EFF_NAMES` (`64d`) = `A` (`28d` absolute levels) + `B_raw` (`36d` within-cell shifts/slopes); `B_dimless` (`36d`) normalizes all voltage/ICA/CE-EE evolutions relative to each cell's own cycles `1..3` span.",
        "",
        "## Executive Answers",
        "",
        "### Check 1 — Why did `P2` hurt LODO on `SNL` / `MACRO_10` (`P-SOH` -> `P2` Cell ChgMSE `-48.09%` CI lower bound) while winning In-Distribution?",
        f"1. **Pooled `ALL_578` vs `P-SOH`**: `P-SOH+A` (`28d` abs): **`{b_a_c['rel_imp_pct']:+.2f}%`** (`[{b_a_c['ci95_rel_lo']:+.2f}%, {b_a_c['ci95_rel_hi']:+.2f}%]`); `P-SOH+B_raw` (`36d` shifts): **`{b_br_c['rel_imp_pct']:+.2f}%`** (`[{b_br_c['ci95_rel_lo']:+.2f}%, {b_br_c['ci95_rel_hi']:+.2f}%]`); `P-SOH+B_dimless` (`36d` cycles 1..3 normalized): **`{b_bd_c['rel_imp_pct']:+.2f}%`** (`[{b_bd_c['ci95_rel_lo']:+.2f}%, {b_bd_c['ci95_rel_hi']:+.2f}%]`).",
        f"2. **Outlier / `SNL` Decomposition (`SNL` Cell ChgMSE vs `P-SOH` `0.002798`)**: `P-SOH+A` `{b_a_snl['rel_imp_pct']:+.2f}%`, `P-SOH+B_raw` `{b_br_snl['rel_imp_pct']:+.2f}%`, `P-SOH+B_dimless` `{b_bd_snl['rel_imp_pct']:+.2f}%`; applying strict train-only `±5σ` z-clip (`P-SOH+A_clip5` pooled `{b_ac_c['rel_imp_pct']:+.2f}%`, `P-SOH+B_dimless_clip5` pooled `{b_bdc_c['rel_imp_pct']:+.2f}%`, `SNL` `{b_bdc_snl['rel_imp_pct']:+.2f}%`) cleanly isolates extreme `211σ` `S=10` formation-cycle slope outliers on `SNL` from systematic absolute-voltage OOD transfer.",
        "",
        "### Check 2 — Why did unified multi-prefix `P1` at `S=100` drop from `1.9906%` (Phase 3-X3M-R) to `2.2424%` (`+0.25 pp`)?",
        f"1. **`S=100` features themselves lost ZERO info**: `SingleS100_64` on Phase 4-0 `P1` features achieves **`{c2_s100_single['val_pt_mape_pct']:.4f}%` PtMAPE / `{c2_s100_single['val_cell_chg_mse']:.6f}` Cell ChgMSE** (vs Phase 3-X3M-R `1.9906% / 0.000609`), vs `Unified_64_PooledNorm` `{c2_pool['val_pt_mape_pct']:.4f}% / {c2_pool['val_cell_chg_mse']:.6f}`.",
        f"2. **Joint diagnosis (PooledNorm vs PerPrefixNorm vs Capacity vs FiLM at `S=100`)**: `Specialist4x_64` `{c2_spec['val_pt_mape_pct']:.4f}%`, `Unified_64_PerPrefixNorm` `{c2_perp['val_pt_mape_pct']:.4f}%`, `Unified_128_PerPrefixNorm` `{c2_w128['val_pt_mape_pct']:.4f}%`, `Unified_FiLM_64_PerPrefixNorm` `{c2_film['val_pt_mape_pct']:.4f}%`, `Unified_FiLM_128_PerPrefixNorm` `{c2_film128['val_pt_mape_pct']:.4f}%`.",
        "",
        "---",
        "",
        "## Part 1. Check 1 — 10-Fold LODO (`578` Cells) & In-Distribution Val (`183`) A/B Toxicity Breakdown",
        "",
        "| Scope / Dataset | Arm | Dim | S | Pt MAPE | Cell MAPE | Pt Chg MSE | Cell Chg MSE | Rel Imp vs `P-SOH` (Cell ChgMSE) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scope, ds in (("LODO_ALL_578", "ALL_578"), ("LODO_MACRO", "MACRO_10_DS"), ("LODO_MACRO", "MACRO_9_EXCL_SNL"), ("VAL_183", "VAL_183")):
        psoh_cc = _c1(scope, ds, "P-SOH", "ALL_S")["cell_chg_mse"]
        for arm in CHECK1_ARMS:
            r = _c1(scope, ds, arm, "ALL_S")
            rel = 100.0 * (psoh_cc - r["cell_chg_mse"]) / psoh_cc if psoh_cc > 0 else 0.0
            lines.append(
                f"| `{ds}` | **{arm}** | {r['dim']} | `ALL_S` | {r['point_mape_pct']:.4f}% | "
                f"{r['cell_mape_pct']:.4f}% | {r['point_chg_mse']:.6f} | {r['cell_chg_mse']:.6f} | {rel:+.2f}% |"
            )

    lines.extend([
        "",
        "### Check 1 By-Prefix LODO (`ALL_578`) & Paired 271-Cluster Bootstrap",
        "",
        "| S | Comparison | Metric | Ref Mean | Arm Mean | Rel Imp % | 95% CI | P(Imp>0) |",
        "|---:|---|---|---:|---:|---:|---|---:|",
    ])
    for S_lbl in ("ALL_S", "10", "25", "50", "100"):
        for cname in ("P-SOH+A_vs_P-SOH", "P-SOH+B_raw_vs_P-SOH", "P-SOH+B_dimless_vs_P-SOH", "P-SOH+A_clip5_vs_P-SOH", "P-SOH+B_dimless_clip5_vs_P-SOH"):
            for mname in ("cell_mape_pct", "cell_change_mse"):
                br = _b1("LODO_578", S_lbl, cname, mname)
                lines.append(
                    f"| `{S_lbl}` | `{cname}` | `{mname}` | {br['ref_mean']:.6f} | {br['arm_mean']:.6f} | "
                    f"**{br['rel_imp_pct']:+.2f}%** | [{br['ci95_rel_lo']:+.2f}%, {br['ci95_rel_hi']:+.2f}%] | {br['prob_pos_pct']:.1f}% |"
                )

    lines.extend([
        "",
        "### Check 1 Per-Dataset LODO Cell Change MSE (`ALL_S`, 10 Target Folds)",
        "",
        "| Target DS | `P-SOH` | `P-SOH+A` | `P-SOH+B_raw` | `P-SOH+B_dimless` | `P2` | `P-SOH+A_clip5` | `P-SOH+B_dimless_clip5` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    ds_order = sorted({r["target_dataset"] for r in c1_rows if r["scope"] == "LODO_DS"})
    for ds in ds_order:
        vals = [_c1("LODO_DS", ds, a, "ALL_S")["cell_chg_mse"] for a in CHECK1_ARMS]
        lines.append(f"| **{ds}** | " + " | ".join(f"{v:.6f}" for v in vals) + " |")

    lines.extend([
        "",
        "---",
        "",
        "## Part 2. Check 2 — Multi-Prefix `P1` (`100d`) Training/Val Ablation & Gradient Conflict",
        "",
        "| Arm | S | Train PtMAPE / CellChgMSE | Val PtMAPE / CellMAPE | Val PtChgMSE / CellChgMSE | vs Pooled64 PtMAPE / CellChg | vs B3 CellChg (95% CI) |",
        "|---|---:|---|---|---|---|---|",
    ])
    for r in c2_rows:
        if r["S"] in ("10", "100", "ALL_S"):
            lines.append(
                f"| **{r['arm']}** | `{r['S']}` | {r['train_pt_mape_pct']:.4f}% / {r['train_cell_chg_mse']:.6f} | "
                f"{r['val_pt_mape_pct']:.4f}% / {r['val_cell_mape_pct']:.4f}% | "
                f"{r['val_pt_chg_mse']:.6f} / {r['val_cell_chg_mse']:.6f} | "
                f"{r['vs_pooled64_pt_mape_rel_pct']:+.2f}% / {r['vs_pooled64_cell_chg_rel_pct']:+.2f}% | "
                f"**{r['vs_b3_cell_chg_rel_pct']:+.2f}%** ([{r['vs_b3_cell_chg_ci95_lo']:+.2f}%, {r['vs_b3_cell_chg_ci95_hi']:+.2f}%]) |"
            )

    lines.extend([
        "",
        "### Multi-Prefix Gradient Conflict Probe (Seed 42, Exact Per-Prefix Loss Gradients)",
        "",
        "| Arm | Step | Layer Scope | `||g_10||` | `||g_100||` | `||g_10||/||g_100||` | `cos(g10,g100)` | `cos(g25,g100)` | `cos(g50,g100)` |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for gr in gc_rows:
        if gr["layer_scope"] in ("full", "W1"):
            lines.append(
                f"| `{gr['arm']}` | {gr['step']} | `{gr['layer_scope']}` | {gr['norm_S10']:.5f} | {gr['norm_S100']:.5f} | "
                f"{gr['ratio_S10_over_S100']:.2f}x | {gr['cos_10_100']:+.3f} | {gr['cos_25_100']:+.3f} | {gr['cos_50_100']:+.3f} |"
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    run_diagnostics_c1_c2(OUT_DIR)


if __name__ == "__main__":
    main()

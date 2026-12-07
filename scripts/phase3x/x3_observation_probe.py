"""X3: Strictly Causal Observation Information Increment Probe (CPU, zero deep training).

Anti-leakage rules:
  - Raw features extracted STRICTLY from 1 <= cycle_number <= 100 (verified by future-tamper test).
  - Real IR features ONLY from genuine `internal_resistance_in_ohm > 0`; hard-zeroed when missing (ZERO fake IR).
  - Train-only aging-condition 5-fold GroupKFold CV ONLY selects probe hyperparameters
    (all imputers & block scalers fit strictly inside each training fold).
  - Primary 3-way comparison (`frozen_latent`, `raw_phys`, `fused`) fits on all 578 train cells
    and evaluates on the 183 validation cells (unseen by A1 encoder) under exact B1/B3 S=100 protocol.
  - Fixed target = B3 36-knot trajectory; reports Linear Ridge (block-standardized) +
    Nonlinear Shallow MLP & LightGBM probes.
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from lightgbm import LGBMRegressor
from scipy.sparse.linalg import LinearOperator, cg
from sklearn.model_selection import GroupKFold
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.birole_pr_mamba_phase0r.v10_causal_pipeline import _causal_spike_hold
from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN, PREFIX_LEN
from scripts.phase3_0.basis_oracle import HORIZON_BUCKETS
from scripts.phase3x.x1_decoder_expressiveness import build_b3_interp_matrix_fp64
from scripts.phaseband_mamba_phase2b.closure_audit import paired_cluster_bootstrap
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

OUT_DIR = REPO_ROOT / "reports" / "phase3x"


# ---------------------------------------------------------------------------
# 1. Strictly Causal Raw Physical Feature Extractor (cycles <= 100 ONLY)
# ---------------------------------------------------------------------------

def _safe_lin_slope_r2_rms(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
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


def _safe_quad_terms(u: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Fit y ~ a0 + a1*u + a2*u^2 for u = (c - 100)/100, returning (a1, a2)."""
    if len(u) < 5 or float(np.std(u)) < 1e-12:
        return float("nan"), float("nan")
    X = np.stack([np.ones_like(u), u, u * u], axis=1)
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return float(beta[1]), float(beta[2])


def _extract_dqv_and_ica(v_early: np.ndarray, v_late: np.ndarray) -> List[float]:
    """Causal Severson Delta-Q(V) + uniform-voltage-bin dQ/dV (ICA) summary (11 floats)."""
    n_nan = [float("nan")] * 11
    fin_e = np.isfinite(v_early)
    fin_l = np.isfinite(v_late)
    if int(fin_e.sum()) < 10 or int(fin_l.sum()) < 10:
        return n_nan

    soc = np.linspace(0.0, 1.0, 101, dtype=np.float64)
    # Use monotonic direction cleanly (charge goes up with SOC, discharge goes down)
    ve = v_early[fin_e]
    se = soc[fin_e]
    vl = v_late[fin_l]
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
        return n_nan

    vg = np.linspace(v_lo, v_hi, 51, dtype=np.float64)
    # Invert monotone V(u) -> u(V) cleanly
    ke = np.concatenate([[True], np.diff(ve_m) > 1e-6])
    kl = np.concatenate([[True], np.diff(vl_m) > 1e-6])
    if int(ke.sum()) < 5 or int(kl.sum()) < 5:
        return n_nan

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

    # Uniform voltage bin dQ/dV with gentle 3-pt kernel [0.25, 0.5, 0.25]
    dv = float(vg[1] - vg[0])
    ica_e = np.clip(np.abs(np.diff(qe)) / max(dv, 1e-4), 0.0, 200.0)
    ica_l = np.clip(np.abs(np.diff(ql)) / max(dv, 1e-4), 0.0, 200.0)
    kern = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    if len(ica_e) >= 5:
        ica_e = np.convolve(np.pad(ica_e, 1, mode="edge"), kern, mode="valid")
        ica_l = np.convolve(np.pad(ica_l, 1, mode="edge"), kern, mode="valid")
    v_mid = 0.5 * (vg[:-1] + vg[1:]) * (1.0 if is_inc else -1.0)
    pk_e_idx = int(np.argmax(ica_e))
    pk_l_idx = int(np.argmax(ica_l))
    p_dist = ica_l / max(float(np.sum(ica_l)), 1e-12)
    p_pos = p_dist[p_dist > 1e-12]
    entropy_l = float(-np.sum(p_pos * np.log(p_pos))) if p_pos.size > 0 else 0.0

    ica_feats = [
        float(ica_l[pk_l_idx]),
        float(v_mid[pk_l_idx]),
        float(ica_l[pk_l_idx] - ica_e[pk_e_idx]),
        float(v_mid[pk_l_idx] - v_mid[pk_e_idx]),
        float(math.sqrt(float(np.mean((ica_l - ica_e) ** 2)))),
        entropy_l,
    ]
    return dqv_feats + ica_feats


def _extract_branch_features(
    v_seq: np.ndarray,   # [100, 101]
    vm_seq: np.ndarray,  # [100, 101] bool
) -> List[float]:
    """Extract V(SOC) quantiles/dV shifts + Severson dQ(V)/ICA + mid-SOC dV/dQ (28 floats)."""
    early_sl = slice(0, 20)
    late_sl = slice(80, 100)

    def _med_curve(sl: slice, min_cnt: int = 2) -> np.ndarray:
        sub = v_seq[sl]
        sub_m = vm_seq[sl]
        cnt = sub_m.sum(axis=0)
        out = np.full((101,), np.nan, dtype=np.float64)
        ok = cnt >= min_cnt
        if np.any(ok):
            arr = np.where(sub_m[:, ok], sub[:, ok], np.nan)
            out[ok] = np.nanmedian(arr, axis=0)
        return out

    v_early = _med_curve(early_sl, min_cnt=2)
    v_late = _med_curve(late_sl, min_cnt=2)
    # Fallback for late window if cell has heavy missingness in 81..100 (still <= 100!)
    if int(np.isfinite(v_late).sum()) < 10:
        cyc_ok = np.nonzero(vm_seq.sum(axis=1) >= 10)[0]
        if len(cyc_ok) >= 2:
            pick = cyc_ok[-min(20, len(cyc_ok)):]
            sub = np.where(vm_seq[pick], v_seq[pick], np.nan)
            cnt = vm_seq[pick].sum(axis=0)
            ok = cnt >= 2
            v_late = np.full((101,), np.nan, dtype=np.float64)
            if np.any(ok):
                v_late[ok] = np.nanmedian(sub[:, ok], axis=0)

    if int(np.isfinite(v_early).sum()) < 10:
        cyc_ok = np.nonzero(vm_seq.sum(axis=1) >= 10)[0]
        if len(cyc_ok) >= 2:
            pick = cyc_ok[:min(20, len(cyc_ok))]
            sub = np.where(vm_seq[pick], v_seq[pick], np.nan)
            cnt = vm_seq[pick].sum(axis=0)
            ok = cnt >= 2
            v_early = np.full((101,), np.nan, dtype=np.float64)
            if np.any(ok):
                v_early[ok] = np.nanmedian(sub[:, ok], axis=0)

    # V_late stats (7)
    fin_l = np.isfinite(v_late)
    vl_q = [float(v_late[idx]) if np.isfinite(v_late[idx]) else float("nan") for idx in (10, 30, 50, 70, 90)]
    if np.any(fin_l):
        vl_mean = float(np.mean(v_late[fin_l]))
        vl_iqr = float(np.quantile(v_late[fin_l], 0.75) - np.quantile(v_late[fin_l], 0.25))
    else:
        vl_mean, vl_iqr = float("nan"), float("nan")

    # dV = V_late - V_early (7) + V_mean slope across 1..100 (1)
    both = np.isfinite(v_early) & fin_l
    if int(both.sum()) >= 5:
        dv = v_late - v_early
        dv_v = dv[both]
        dv_mean = float(np.mean(dv_v))
        dv_rms = float(math.sqrt(float(np.mean(dv_v ** 2))))
        dv_std = float(np.std(dv_v))
        dv_maxabs = float(np.max(np.abs(dv_v)))
        b_lo = both[5:35]
        b_mid = both[35:65]
        b_hi = both[65:95]
        dv_lo = float(np.mean(dv[5:35][b_lo])) if np.any(b_lo) else float("nan")
        dv_mid = float(np.mean(dv[35:65][b_mid])) if np.any(b_mid) else float("nan")
        dv_hi = float(np.mean(dv[65:95][b_hi])) if np.any(b_hi) else float("nan")
    else:
        dv_mean = dv_rms = dv_std = dv_maxabs = dv_lo = dv_mid = dv_hi = float("nan")

    cyc_cnt = vm_seq.sum(axis=1)
    ok_c = cyc_cnt >= 20
    if int(ok_c.sum()) >= 5:
        c_idx = np.nonzero(ok_c)[0].astype(np.float64) + 1.0
        v_means = np.array([float(np.mean(v_seq[c, vm_seq[c]])) for c in np.nonzero(ok_c)[0]], dtype=np.float64)
        v_slope, _, _ = _safe_lin_slope_r2_rms(c_idx / 100.0, v_means)
    else:
        v_slope = float("nan")

    # Mid-SOC dV/dQ (2) from V_late on SOC indices 20..80 (dSOC = 0.01)
    mid_fin = np.isfinite(v_late[20:81])
    if int(mid_fin.sum()) >= 10:
        dv_dq = np.abs(np.diff(v_late[20:81])) / 0.01
        dv_dq = dv_dq[np.isfinite(dv_dq)]
        if dv_dq.size > 0:
            dvdq_mean = float(np.mean(dv_dq))
            dvdq_iqr = float(np.quantile(dv_dq, 0.75) - np.quantile(dv_dq, 0.25))
        else:
            dvdq_mean, dvdq_iqr = float("nan"), float("nan")
    else:
        dvdq_mean, dvdq_iqr = float("nan"), float("nan")

    dqv_ica = _extract_dqv_and_ica(v_early, v_late)  # 11
    return vl_q + [vl_mean, vl_iqr, dv_mean, dv_rms, dv_std, dv_maxabs, dv_lo, dv_mid, dv_hi, v_slope, dvdq_mean, dvdq_iqr] + dqv_ica


def extract_raw_physical_features_s100(
    split_data: Dict[str, Any],
    raw_meta_split: Dict[str, Any],
) -> Dict[str, Any]:
    """Extract strictly causal (cycle_number <= 100) physical features for S=100.

    Returns dict with:
      - `X_raw`: float64 [N, D_raw] (with NaNs only before train-fold imputation; real IR unstandardized)
      - `feature_names`: list[str]
      - `ir_nonflag_indices`: list[int] (indices of real IR columns excluding ir_available flag)
      - `ir_flag_index`: int
      - `ir_available`: bool [N]
      - `sigma_noise_soh`: float64 [N] (causal second-diff SOH noise floor)
    """
    qd_all = split_data["qd_slot"][:, :PREFIX_LEN].numpy().astype(np.float64)
    R_all = split_data["R"][:, :PREFIX_LEN, :, 0, :].numpy().astype(np.float64)    # V only: [N, 100, 2, 101]
    Rm_all = split_data["R_mask"][:, :PREFIX_LEN].numpy()                          # [N, 100, 2, 101]
    ce_ee_all = split_data["b0_ce_ee"][:, :PREFIX_LEN].numpy().astype(np.float64)  # [N, 100, 2]
    b0_m_all = split_data["b0_mask"][:, :PREFIX_LEN].numpy()                       # [N, 100]
    smeta_all = split_data["static_meta"].numpy().astype(np.float64)               # [N, 4]
    ir_vals_all = raw_meta_split["ir_slot_100"].numpy().astype(np.float64)
    ir_mask_all = raw_meta_split["ir_valid_mask_100"].numpy()
    ir_av_all = raw_meta_split["ir_available"]

    names: List[str] = []
    # Build feature name list deterministically
    names.extend([
        "soh_valid_frac", "a_100", "anchor_age_frac", "soh_init_med5", "delta_soh_1_100",
        "soh_min", "soh_max", "soh_std",
        "slope_1_100", "lin_r2_1_100", "lin_resid_rms_1_100",
        "slope_1_50", "slope_51_100", "slope_76_100", "slope_81_100",
        "accel_51_100_vs_1_50", "accel_76_100_vs_1_50",
        "quad_a1_1_100", "quad_a2_1_100", "quad_a1_51_100", "quad_a2_51_100",
        "mad_step_soh", "max_single_drop_soh", "sigma_noise_soh",
    ])
    for br_name in ("chg", "dis"):
        names.extend([
            f"{br_name}_v_q10", f"{br_name}_v_q30", f"{br_name}_v_q50", f"{br_name}_v_q70", f"{br_name}_v_q90",
            f"{br_name}_v_mean", f"{br_name}_v_iqr",
            f"{br_name}_dv_mean", f"{br_name}_dv_rms", f"{br_name}_dv_std", f"{br_name}_dv_maxabs",
            f"{br_name}_dv_low_soc", f"{br_name}_dv_mid_soc", f"{br_name}_dv_high_soc", f"{br_name}_v_slope_1_100",
            f"{br_name}_dvdq_mid_mean", f"{br_name}_dvdq_mid_iqr",
            f"{br_name}_dqv_mean", f"{br_name}_dqv_std", f"{br_name}_dqv_logvar", f"{br_name}_dqv_min", f"{br_name}_dqv_max",
            f"{br_name}_ica_pk_h_late", f"{br_name}_ica_pk_v_late", f"{br_name}_ica_dpk_h", f"{br_name}_ica_dpk_v",
            f"{br_name}_ica_l2_shift", f"{br_name}_ica_entropy_late",
        ])
    names.extend([
        "ce_early", "ce_late", "ce_delta", "ce_slope",
        "ee_early", "ee_late", "ee_delta", "ee_slope",
        "static_log_qnom", "static_dod", "static_vmin", "static_vmax",
    ])
    ir_flag_idx = len(names)
    names.append("ir_available_flag")
    ir_nonflag_start = len(names)
    names.extend(["ir_init_med10", "ir_late_med10", "ir_delta", "ir_rel_change", "ir_slope_1_100"])
    ir_nonflag_indices = list(range(ir_nonflag_start, len(names)))

    n_cells = qd_all.shape[0]
    X = np.full((n_cells, len(names)), np.nan, dtype=np.float64)
    sigma_noise_arr = np.zeros((n_cells,), dtype=np.float64)

    for i in range(n_cells):
        row_feats: List[float] = []

        # (a) Local SOH degradation rate & curvature strictly from qd_slot[:100]
        qd_i = qd_all[i]
        v_slots = np.nonzero(np.isfinite(qd_i) & (qd_i > 0.0))[0]
        if len(v_slots) > 0:
            fixed_list, _ = _causal_spike_hold(qd_i[v_slots].tolist(), max_drop=0.03)
            soh_c = np.asarray(fixed_list, dtype=np.float64)
            c_c = (v_slots + 1).astype(np.float64)
            a_100 = float(soh_c[-1])
            anc_age = float((PREFIX_LEN - int(v_slots[-1]) - 1) / 100.0)
            init_m5 = float(np.median(soh_c[: min(5, len(soh_c))]))
            delta_1_100 = float(a_100 - init_m5)
            s_min, s_max, s_std = float(np.min(soh_c)), float(np.max(soh_c)), float(np.std(soh_c))

            u_c = c_c / 100.0
            sl_all, r2_all, rms_all = _safe_lin_slope_r2_rms(u_c, soh_c)
            m_1_50 = c_c <= 50.0
            m_51_100 = c_c >= 51.0
            m_76_100 = c_c >= 76.0
            m_81_100 = c_c >= 81.0
            sl_1_50, _, _ = _safe_lin_slope_r2_rms(u_c[m_1_50], soh_c[m_1_50])
            sl_51_100, _, _ = _safe_lin_slope_r2_rms(u_c[m_51_100], soh_c[m_51_100])
            sl_76_100, _, _ = _safe_lin_slope_r2_rms(u_c[m_76_100], soh_c[m_76_100])
            sl_81_100, _, _ = _safe_lin_slope_r2_rms(u_c[m_81_100], soh_c[m_81_100])
            acc_51 = (sl_51_100 - sl_1_50) if (math.isfinite(sl_51_100) and math.isfinite(sl_1_50)) else float("nan")
            acc_76 = (sl_76_100 - sl_1_50) if (math.isfinite(sl_76_100) and math.isfinite(sl_1_50)) else float("nan")

            uc_shift = (c_c - 100.0) / 100.0
            qa1_all, qa2_all = _safe_quad_terms(uc_shift, soh_c)
            qa1_51, qa2_51 = _safe_quad_terms(uc_shift[m_51_100], soh_c[m_51_100])

            if len(soh_c) >= 2:
                d1 = np.diff(soh_c) / np.maximum(np.diff(c_c), 1.0)
                mad_step = float(np.median(np.abs(d1 - np.median(d1))))
                max_drop = float(np.max(-d1))
            else:
                mad_step, max_drop = 0.0, 0.0
            if len(soh_c) >= 4:
                d2 = soh_c[2:] - 2.0 * soh_c[1:-1] + soh_c[:-2]
                sigma_n = float(np.median(np.abs(d2)) / (0.67448975 * math.sqrt(6.0)))
                sigma_n = min(max(sigma_n, 1e-6), 0.05)
            else:
                sigma_n = 1e-3
            sigma_noise_arr[i] = sigma_n
            row_feats.extend([
                float(len(v_slots) / 100.0), a_100, anc_age, init_m5, delta_1_100,
                s_min, s_max, s_std,
                sl_all, r2_all, rms_all,
                sl_1_50, sl_51_100, sl_76_100, sl_81_100,
                acc_51, acc_76,
                qa1_all, qa2_all, qa1_51, qa2_51,
                mad_step, max_drop, sigma_n,
            ])
        else:
            sigma_noise_arr[i] = 1e-3
            row_feats.extend([0.0] + [float("nan")] * 23)

        # (b) Voltage V(SOC) + dQ/dV (charge & discharge)
        for br in (0, 1):
            row_feats.extend(_extract_branch_features(R_all[i, :, br, :], Rm_all[i, :, br, :]))

        # CE & EE
        bm = b0_m_all[i]
        for ch_idx in (0, 1):
            arr = ce_ee_all[i, :, ch_idx]
            ok = bm & np.isfinite(arr) & (arr > 0.0) & (arr < 1.5)
            if int(ok.sum()) >= 2:
                e_m = ok[:20]
                l_m = ok[80:]
                e_val = float(np.median(arr[:20][e_m])) if np.any(e_m) else float(np.median(arr[ok][:min(10, int(ok.sum()))]))
                l_val = float(np.median(arr[80:][l_m])) if np.any(l_m) else float(np.median(arr[ok][-min(10, int(ok.sum())):]))
                sl_ce, _, _ = _safe_lin_slope_r2_rms((np.nonzero(ok)[0].astype(np.float64) + 1.0) / 100.0, arr[ok])
                row_feats.extend([e_val, l_val, l_val - e_val, sl_ce])
            else:
                row_feats.extend([float("nan")] * 4)

        # Static metadata
        row_feats.extend(smeta_all[i].tolist())

        # (c) Real measured IR strictly where available (n_valid_ir >= 2); ZERO fake proxy!
        if bool(ir_av_all[i]):
            ir_ok = ir_mask_all[i] & np.isfinite(ir_vals_all[i]) & (ir_vals_all[i] > 0.0)
            slots_ir = np.nonzero(ir_ok)[0]
            vals_ir = ir_vals_all[i, slots_ir]
            ir_init = float(np.median(vals_ir[: min(10, len(vals_ir))]))
            ir_late = float(np.median(vals_ir[-min(10, len(vals_ir)):]))
            ir_delta = ir_late - ir_init
            ir_rel = ir_delta / max(ir_init, 1e-6)
            ir_sl, _, _ = _safe_lin_slope_r2_rms((slots_ir.astype(np.float64) + 1.0) / 100.0, vals_ir)
            row_feats.extend([1.0, ir_init, ir_late, ir_delta, ir_rel, ir_sl])
        else:
            row_feats.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        X[i] = np.asarray(row_feats, dtype=np.float64)

    return {
        "X_raw": X,
        "feature_names": names,
        "ir_flag_index": ir_flag_idx,
        "ir_nonflag_indices": ir_nonflag_indices,
        "ir_available": np.asarray(ir_av_all, dtype=bool),
        "sigma_noise_soh": sigma_noise_arr,
    }


# ---------------------------------------------------------------------------
# 2. Block-Wise Preprocessing (Strictly Fit on Train Fold / Train Split ONLY)
# ---------------------------------------------------------------------------

def fit_transform_block(
    X_tr: np.ndarray,
    X_ev: np.ndarray,
    *,
    ir_flag_idx: int | None = None,
    ir_nonflag_indices: Sequence[int] | None = None,
    scale_by_inv_sqrt_dim: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Median-impute + standardize non-IR cols on X_tr; standardize IR cols ONLY on ir_available==1 & zero missing IR."""
    tr = np.array(X_tr, dtype=np.float64, copy=True)
    ev = np.array(X_ev, dtype=np.float64, copy=True)
    n_tr, d = tr.shape

    ir_set = set(ir_nonflag_indices or ())
    if ir_flag_idx is not None:
        ir_set.add(ir_flag_idx)

    # Regular columns
    for j in range(d):
        if j in ir_set:
            continue
        col = tr[:, j]
        fin = np.isfinite(col)
        med = float(np.median(col[fin])) if np.any(fin) else 0.0
        col_imp = np.where(fin, col, med)
        ev_col = np.where(np.isfinite(ev[:, j]), ev[:, j], med)
        mu = float(np.mean(col_imp))
        sd = float(np.std(col_imp))
        if sd > 1e-8:
            tr[:, j] = (col_imp - mu) / sd
            ev[:, j] = (ev_col - mu) / sd
        else:
            tr[:, j] = 0.0
            ev[:, j] = 0.0

    # IR columns (never pollute non-IR datasets with fake values)
    if ir_flag_idx is not None and ir_nonflag_indices:
        av_tr = tr[:, ir_flag_idx] > 0.5
        av_ev = ev[:, ir_flag_idx] > 0.5
        # Leave ir_flag centered/scaled gently if varied, else 0
        if np.any(av_tr) and not np.all(av_tr):
            mu_f = float(np.mean(av_tr.astype(np.float64)))
            sd_f = max(float(np.std(av_tr.astype(np.float64))), 1e-6)
            tr[:, ir_flag_idx] = (av_tr.astype(np.float64) - mu_f) / sd_f
            ev[:, ir_flag_idx] = (av_ev.astype(np.float64) - mu_f) / sd_f
        else:
            tr[:, ir_flag_idx] = 0.0
            ev[:, ir_flag_idx] = 0.0

        for j in ir_nonflag_indices:
            if int(av_tr.sum()) >= 3:
                vals = tr[av_tr, j]
                fin = np.isfinite(vals)
                med = float(np.median(vals[fin])) if np.any(fin) else 0.0
                vals_imp = np.where(fin, vals, med)
                mu = float(np.mean(vals_imp))
                sd = float(np.std(vals_imp))
                tr_out = np.zeros(len(tr), dtype=np.float64)
                ev_out = np.zeros(len(ev), dtype=np.float64)
                if sd > 1e-8:
                    ev_vals = np.where(np.isfinite(ev[av_ev, j]), ev[av_ev, j], med)
                    tr_out[av_tr] = (vals_imp - mu) / sd
                    ev_out[av_ev] = (ev_vals - mu) / sd
                tr[:, j] = tr_out
                ev[:, j] = ev_out
            else:
                tr[:, j] = 0.0
                ev[:, j] = 0.0

    if scale_by_inv_sqrt_dim and d > 0:
        fac = 1.0 / math.sqrt(float(d))
        tr *= fac
        ev *= fac
    return tr, ev


def prepare_feature_matrix(
    mode: str,
    X_lat_tr: np.ndarray,
    X_lat_ev: np.ndarray,
    X_raw_tr: np.ndarray,
    X_raw_ev: np.ndarray,
    ir_flag_idx: int,
    ir_nonflag_indices: Sequence[int],
    meta_tr: np.ndarray | None = None,
    meta_ev: np.ndarray | None = None,
    *,
    drop_ir: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Standardize feature blocks separately before optional fusion (1/sqrt(d_block) energy balance)."""
    ir_drop = set(ir_nonflag_indices) | {ir_flag_idx}
    keep_raw = [j for j in range(X_raw_tr.shape[1]) if (not drop_ir or j not in ir_drop)]
    new_ir_map = {old: idx for idx, old in enumerate(keep_raw)}

    def _norm_raw(tr_in: np.ndarray, ev_in: np.ndarray, balance: bool) -> Tuple[np.ndarray, np.ndarray]:
        return fit_transform_block(
            tr_in[:, keep_raw],
            ev_in[:, keep_raw],
            ir_flag_idx=None if drop_ir else new_ir_map[ir_flag_idx],
            ir_nonflag_indices=None if drop_ir else [new_ir_map[j] for j in ir_nonflag_indices],
            scale_by_inv_sqrt_dim=balance,
        )

    if mode == "frozen_latent":
        return fit_transform_block(X_lat_tr, X_lat_ev, scale_by_inv_sqrt_dim=False)
    if mode == "raw_phys":
        return _norm_raw(X_raw_tr, X_raw_ev, balance=False)
    if mode == "fused":
        lat_tr, lat_ev = fit_transform_block(X_lat_tr, X_lat_ev, scale_by_inv_sqrt_dim=True)
        raw_tr, raw_ev = _norm_raw(X_raw_tr, X_raw_ev, balance=True)
        return np.concatenate([lat_tr, raw_tr], axis=1), np.concatenate([lat_ev, raw_ev], axis=1)
    if mode == "raw_phys_plus_meta":
        assert meta_tr is not None and meta_ev is not None
        m_tr, m_ev = fit_transform_block(meta_tr, meta_ev, scale_by_inv_sqrt_dim=True)
        r_tr, r_ev = _norm_raw(X_raw_tr, X_raw_ev, balance=True)
        return np.concatenate([m_tr, r_tr], axis=1), np.concatenate([m_ev, r_ev], axis=1)
    raise ValueError(f"Unknown feature mode: {mode!r}")


# ---------------------------------------------------------------------------
# 3. Exact Masked Trajectory Gram Precomputation & Evaluation
# ---------------------------------------------------------------------------

def build_masked_trajectory_gram(
    split_data: Dict[str, Any],
    hat_a_100: np.ndarray,
    M_B3: np.ndarray,  # [36, 5000]
) -> Dict[str, Any]:
    """Precompute exact per-cell (G_i [36,36], r_i [36], c_i) at S=100 on legal pred_mask."""
    n = len(split_data["file_name"])
    K = M_B3.shape[0]
    y_all = split_data["soh_target"].numpy().astype(np.float64)
    lv_all = split_data["soh_label_valid"].numpy()
    eol_all = split_data["eol_cycle_number"].numpy()

    G = np.zeros((n, K, K), dtype=np.float64)
    r = np.zeros((n, K), dtype=np.float64)
    c = np.zeros((n,), dtype=np.float64)
    k_reg = np.zeros((n, K), dtype=np.float64)
    k_weight = np.zeros((n, K), dtype=np.float64)
    n_pts = np.zeros((n,), dtype=np.int64)

    for i in range(n):
        eol_i = int(eol_all[i])
        vc = np.nonzero(lv_all[i, :eol_i])[0] + 1
        fut_c = vc[vc > PREFIX_LEN]
        if len(fut_c) == 0:
            continue
        h_idx = fut_c - PREFIX_LEN - 1
        M_i = M_B3[:, h_idx]
        tgt_i = y_all[i, fut_c - 1] - float(hat_a_100[i])
        G_i = M_i @ M_i.T
        r_i = M_i @ tgt_i
        G[i] = G_i
        r[i] = r_i
        c[i] = float(np.dot(tgt_i, tgt_i))
        n_pts[i] = len(fut_c)
        w_k = M_i.sum(axis=1)
        k_weight[i] = w_k
        # Regularized per-cell knot targets strictly for tree weighting (support weights preserve censoring)
        k_reg[i] = np.linalg.solve(G_i + 1e-4 * np.eye(K, dtype=np.float64), r_i)

    return {
        "G": G,
        "r": r,
        "c": c,
        "k_reg": k_reg,
        "k_weight": k_weight,
        "n_pts": n_pts,
        "total_pts": int(n_pts.sum()),
    }


def eval_knots_s100(
    knots_pred: np.ndarray,   # [N, 36]
    split_data: Dict[str, Any],
    hat_a_100: np.ndarray,    # [N]
    M_B3: np.ndarray,         # [36, 5000]
) -> Dict[str, Any]:
    """Evaluate predicted 36-knot curves at S=100 under exact Phase 3-1 legal horizon protocol."""
    delta_all = knots_pred @ M_B3  # [N, 5000]
    y_all = split_data["soh_target"].numpy().astype(np.float64)
    lv_all = split_data["soh_label_valid"].numpy()
    eol_all = split_data["eol_cycle_number"].numpy()
    n = len(split_data["file_name"])

    cell_mape = np.zeros(n, dtype=np.float64)
    cell_ape_pts = np.zeros(n, dtype=np.int64)
    cell_chg = np.zeros(n, dtype=np.float64)
    cell_nmdec = np.zeros(n, dtype=np.int64)

    ov_sq = 0.0
    ov_nm = 0
    ov_ape = 0.0
    ov_ape_pts = 0
    ov_chg_sq = 0.0
    ov_nmdec = 0
    hrz = {hn: {"n_m": 0, "sq_m": 0.0, "ape_m": 0.0, "ape_pts": 0, "n_mdec": 0, "chg_sq": 0.0} for hn, _, _ in HORIZON_BUCKETS}

    for i in range(n):
        eol_i = int(eol_all[i])
        vc = np.nonzero(lv_all[i, :eol_i])[0] + 1
        fut_c = vc[vc > PREFIX_LEN]
        if len(fut_c) == 0:
            continue
        h_vals = fut_c - PREFIX_LEN
        h_idx = h_vals - 1
        p_f = float(hat_a_100[i]) + delta_all[i, h_idx]
        y_f = y_all[i, fut_c - 1]
        err = p_f - y_f
        am = y_f > 0.01

        ov_nm += len(fut_c)
        ov_sq += float(np.sum(err * err))
        if np.any(am):
            ap = float(np.sum(np.abs(err[am]) / y_f[am]))
            ov_ape += ap
            ov_ape_pts += int(am.sum())
            cell_mape[i] = 100.0 * ap / int(am.sum())
            cell_ape_pts[i] = int(am.sum())

        s_valid = bool(lv_all[i, PREFIX_LEN - 1])
        e_anc = float(hat_a_100[i] - y_all[i, PREFIX_LEN - 1]) if s_valid else 0.0
        if s_valid:
            ech = err - e_anc
            csq = float(np.sum(ech * ech))
            ov_nmdec += len(fut_c)
            ov_chg_sq += csq
            cell_chg[i] = csq / len(fut_c)
            cell_nmdec[i] = len(fut_c)

        for hn, lo_h, hi_h in HORIZON_BUCKETS:
            hsel = (h_vals >= lo_h) & (h_vals <= hi_h)
            if not np.any(hsel):
                continue
            hs = hr = hrz[hn]
            eh = err[hsel]
            yh = y_f[hsel]
            hr["n_m"] += int(hsel.sum())
            hr["sq_m"] += float(np.sum(eh * eh))
            am_h = yh > 0.01
            if np.any(am_h):
                hr["ape_m"] += float(np.sum(np.abs(eh[am_h]) / yh[am_h]))
                hr["ape_pts"] += int(am_h.sum())
            if s_valid:
                ech_h = eh - e_anc
                hr["n_mdec"] += int(hsel.sum())
                hr["chg_sq"] += float(np.sum(ech_h * ech_h))

    valid_chg = cell_nmdec > 0
    return {
        "overall": {
            "official_mape_m_pct": float(100.0 * ov_ape / max(ov_ape_pts, 1)),
            "macro_mape_pct": float(np.mean(cell_mape)),
            "rmse": float(math.sqrt(ov_sq / max(ov_nm, 1))),
            "point_change_mse": float(ov_chg_sq / max(ov_nmdec, 1)),
            "cell_change_mse": float(np.mean(cell_chg[valid_chg])) if np.any(valid_chg) else float("nan"),
        },
        "horizons": {
            hn: {
                "mape_pct": float(100.0 * v["ape_m"] / max(v["ape_pts"], 1)),
                "rmse": float(math.sqrt(v["sq_m"] / max(v["n_m"], 1))),
                "change_mse": float(v["chg_sq"] / max(v["n_mdec"], 1)) if v["n_mdec"] > 0 else float("nan"),
            }
            for hn, v in hrz.items()
        },
        "cell": {
            "cell_mape_pct": cell_mape,
            "cell_change_mse": cell_chg,
            "valid_chg": valid_chg,
        },
    }


# ---------------------------------------------------------------------------
# 4. Probe Models (Linear Ridge CG, Shallow MLP, LightGBM)
# ---------------------------------------------------------------------------

def fit_predict_masked_ridge(
    X_tr: np.ndarray,
    gram_tr: Dict[str, Any],
    X_ev: np.ndarray,
    alpha: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve exact masked-trajectory Ridge via Conjugate Gradient on [D+1, 36] system."""
    N, D = X_tr.shape
    K = gram_tr["r"].shape[1]
    X_aug = np.concatenate([X_tr, np.ones((N, 1), dtype=np.float64)], axis=1)
    G = gram_tr["G"]
    r = gram_tr["r"]
    scale = 1.0 / max(float(gram_tr["total_pts"]), 1.0)

    rhs = (X_aug.T @ r) * scale  # [D+1, K]
    dim_tot = (D + 1) * K

    def _matvec(v_flat: np.ndarray) -> np.ndarray:
        W = v_flat.reshape(D + 1, K)
        KW = X_aug @ W                               # [N, K]
        GKW = np.einsum("nij,nj->ni", G, KW)         # [N, K]
        out = (X_aug.T @ GKW) * scale                # [D+1, K]
        out[:D] += float(alpha) * W[:D]              # intercept unpenalized
        return out.ravel()

    linop = LinearOperator((dim_tot, dim_tot), matvec=_matvec, dtype=np.float64)
    w_flat, info = cg(linop, rhs.ravel(), tol=1e-10, atol=1e-12, maxiter=1000)
    if info != 0:
        w_flat, _ = cg(linop, rhs.ravel(), x0=w_flat, tol=1e-8, atol=1e-10, maxiter=2000)
    W_sol = w_flat.reshape(D + 1, K)

    X_ev_aug = np.concatenate([X_ev, np.ones((len(X_ev), 1), dtype=np.float64)], axis=1)
    return X_aug @ W_sol, X_ev_aug @ W_sol


def fit_predict_shallow_mlp(
    X_tr: np.ndarray,
    gram_tr: Dict[str, Any],
    X_ev: np.ndarray,
    weight_decay: float,
    seeds: Sequence[int] = (42, 1024, 2024),
    steps: int = 350,
) -> np.ndarray:
    """CPU Shallow MLP (D -> 64 -> 36, GELU) on exact masked trajectory loss, 3-seed avg."""
    D = X_tr.shape[1]
    K = gram_tr["r"].shape[1]
    X_tr_t = torch.from_numpy(X_tr.astype(np.float32))
    X_ev_t = torch.from_numpy(X_ev.astype(np.float32))
    G_t = torch.from_numpy(gram_tr["G"].astype(np.float32))
    r_t = torch.from_numpy(gram_tr["r"].astype(np.float32))
    c_mean = float(np.sum(gram_tr["c"]) / max(gram_tr["total_pts"], 1))
    scale = 1.0 / max(float(gram_tr["total_pts"]), 1.0)

    preds = []
    for sd in seeds:
        with isolated_cpu_seed(sd):
            net = nn.Sequential(
                nn.Linear(D, 64),
                nn.GELU(),
                nn.Linear(64, K),
            )
            with torch.no_grad():
                nn.init.normal_(net[-1].weight, std=1e-3)
                net[-1].bias.zero_()

        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=float(weight_decay))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
        net.train()
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            kn = net(X_tr_t)  # [N, K]
            quad = torch.einsum("ni,nij,nj->n", kn, G_t, kn).sum() * scale
            lin = -2.0 * (kn * r_t).sum() * scale
            loss = quad + lin + c_mean
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            preds.append(net(X_ev_t).numpy().astype(np.float64))
    return np.mean(preds, axis=0)


def fit_predict_lightgbm_knots(
    X_tr: np.ndarray,
    gram_tr: Dict[str, Any],
    X_ev: np.ndarray,
    max_depth: int,
    min_child_samples: int,
    reg_lambda: float,
) -> np.ndarray:
    """Support-weighted per-knot LightGBM regressors avoiding zero-filled censored far knots."""
    K = gram_tr["k_reg"].shape[1]
    k_reg = gram_tr["k_reg"]
    k_w = gram_tr["k_weight"]
    out = np.zeros((len(X_ev), K), dtype=np.float64)

    for j in range(K):
        wj = k_w[:, j]
        sup = wj > 1e-6
        n_sup = int(sup.sum())
        if n_sup < max(15, min_child_samples + 2):
            if n_sup > 0:
                out[:, j] = float(np.average(k_reg[sup, j], weights=wj[sup]))
            continue
        mdl = LGBMRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=int(max_depth),
            num_leaves=min(31, (2 ** int(max_depth)) - 1),
            min_child_samples=int(min_child_samples),
            reg_lambda=float(reg_lambda),
            max_bin=63,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=42 + j,
            n_jobs=4,
            verbose=-1,
        )
        mdl.fit(X_tr[sup], k_reg[sup, j], sample_weight=wj[sup])
        out[:, j] = mdl.predict(X_ev)
    return out


# ---------------------------------------------------------------------------
# 5. Train-Only GroupKFold HP Selection + Unseen Validation Evaluation
# ---------------------------------------------------------------------------

def _subset_split_and_gram(split_data: Dict[str, Any], gram: Dict[str, Any], hat: np.ndarray, idx: np.ndarray) -> Tuple[Dict[str, Any], Dict[str, Any], np.ndarray]:
    sub_sp = {
        "file_name": [split_data["file_name"][int(i)] for i in idx],
        "soh_target": split_data["soh_target"][idx],
        "soh_label_valid": split_data["soh_label_valid"][idx],
        "eol_cycle_number": split_data["eol_cycle_number"][idx],
    }
    n_pts = gram["n_pts"][idx]
    sub_gram = {
        "G": gram["G"][idx],
        "r": gram["r"][idx],
        "c": gram["c"][idx],
        "k_reg": gram["k_reg"][idx],
        "k_weight": gram["k_weight"][idx],
        "n_pts": n_pts,
        "total_pts": int(n_pts.sum()),
    }
    return sub_sp, sub_gram, hat[idx]


def run_x3(
    p2b_cpu: Dict[str, Any],
    raw_meta: Dict[str, Any],
    feats_by_seed: Dict[int, Dict[str, Any]],
    *,
    out_dir: Path | None = None,
) -> Dict[str, Any]:
    """Execute X3 observation information probe across Ridge, Shallow MLP, LightGBM + MATR IR ablation."""
    assert p2b_cpu["test_accessed"] is False
    M_B3 = build_b3_interp_matrix_fp64()

    tr_sp = p2b_cpu["train"]
    va_sp = p2b_cpu["val"]
    raw_tr = extract_raw_physical_features_s100(tr_sp, raw_meta["train"])
    raw_va = extract_raw_physical_features_s100(va_sp, raw_meta["val"])

    X_raw_tr = raw_tr["X_raw"]
    X_raw_va = raw_va["X_raw"]
    ir_flag_idx = raw_tr["ir_flag_index"]
    ir_nonflag_idx = raw_tr["ir_nonflag_indices"]

    groups_tr = raw_meta["train"]["aging_condition_id"]
    clusters_val = raw_meta["val"]["aging_condition_id"]
    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(X_raw_tr, groups=groups_tr))
    # Anti-leakage verification: zero aging_condition_id overlap in every fold
    for tr_ix, ev_ix in folds:
        assert set(groups_tr[tr_ix].tolist()).isdisjoint(set(groups_tr[ev_ix].tolist()))

    ridge_alphas = (0.01, 0.1, 1.0, 10.0, 100.0, 500.0)
    mlp_wds = (1e-3, 1e-2, 1e-1, 1.0)
    lgb_grid = ((2, 10, 5.0), (3, 10, 1.0), (3, 20, 10.0), (4, 15, 5.0))

    modes_main = ("frozen_latent", "raw_phys", "fused", "raw_phys_plus_meta")
    comp_rows: List[Dict[str, Any]] = []
    horizon_rows: List[Dict[str, Any]] = []
    val_cell_store: Dict[Tuple[int, str, str], Dict[str, np.ndarray]] = {}
    summary_store: Dict[Tuple[int, str, str], Dict[str, Any]] = {}

    for sd in (42, 2024):
        tr_lat = feats_by_seed[sd]["train_feat_s100"].numpy().astype(np.float64)     # [578, 131]
        va_lat = feats_by_seed[sd]["val_feat"][:, PREFIX_LEN - 1, :].numpy().astype(np.float64)  # [183, 131]
        tr_hat = feats_by_seed[sd]["train_hat_a_100"].numpy().astype(np.float64)
        va_hat = feats_by_seed[sd]["val_hat_a_S"][:, PREFIX_LEN - 1].numpy().astype(np.float64)

        tr_meta_emb = tr_lat[:, 64:128]
        va_meta_emb = va_lat[:, 64:128]

        gram_tr_full = build_masked_trajectory_gram(tr_sp, tr_hat, M_B3)

        # Evaluate each mode x probe family (note raw_phys only depends on seed via frozen hat_a_100)
        for mode in modes_main:
            # --- A. Linear Ridge (5-fold train GroupKFold HP selection -> full train fit -> unseen val) ---
            best_alpha = ridge_alphas[0]
            best_cv_mape = float("inf")
            fold_preds_cache: Dict[float, float] = {}
            for alpha in ridge_alphas:
                cv_mapes = []
                for tr_ix, ev_ix in folds:
                    X_f_tr, X_f_ev = prepare_feature_matrix(
                        mode, tr_lat[tr_ix], tr_lat[ev_ix], X_raw_tr[tr_ix], X_raw_tr[ev_ix],
                        ir_flag_idx, ir_nonflag_idx, tr_meta_emb[tr_ix], tr_meta_emb[ev_ix],
                    )
                    _, g_f_tr, _ = _subset_split_and_gram(tr_sp, gram_tr_full, tr_hat, tr_ix)
                    sp_f_ev, _, hat_f_ev = _subset_split_and_gram(tr_sp, gram_tr_full, tr_hat, ev_ix)
                    _, k_ev = fit_predict_masked_ridge(X_f_tr, g_f_tr, X_f_ev, alpha=alpha)
                    ev_f = eval_knots_s100(k_ev, sp_f_ev, hat_f_ev, M_B3)
                    cv_mapes.append(ev_f["overall"]["official_mape_m_pct"])
                m_cv = float(np.mean(cv_mapes))
                fold_preds_cache[alpha] = m_cv
                if m_cv < best_cv_mape:
                    best_cv_mape = m_cv
                    best_alpha = alpha

            X_full_tr, X_full_va = prepare_feature_matrix(
                mode, tr_lat, va_lat, X_raw_tr, X_raw_va,
                ir_flag_idx, ir_nonflag_idx, tr_meta_emb, va_meta_emb,
            )
            _, k_va_ridge = fit_predict_masked_ridge(X_full_tr, gram_tr_full, X_full_va, alpha=best_alpha)
            ev_va_ridge = eval_knots_s100(k_va_ridge, va_sp, va_hat, M_B3)
            val_cell_store[(sd, "Ridge", mode)] = ev_va_ridge["cell"]
            summary_store[(sd, "Ridge", mode)] = {"train_cv_mape": best_cv_mape, "hp": f"alpha={best_alpha}", "dim": X_full_tr.shape[1], "ev": ev_va_ridge}

            # --- B. Shallow MLP (5-fold train GroupKFold HP selection -> full train fit -> unseen val) ---
            best_wd = mlp_wds[0]
            best_cv_mlp = float("inf")
            for wd in mlp_wds:
                cv_mapes = []
                for tr_ix, ev_ix in folds:
                    X_f_tr, X_f_ev = prepare_feature_matrix(
                        mode, tr_lat[tr_ix], tr_lat[ev_ix], X_raw_tr[tr_ix], X_raw_tr[ev_ix],
                        ir_flag_idx, ir_nonflag_idx, tr_meta_emb[tr_ix], tr_meta_emb[ev_ix],
                    )
                    _, g_f_tr, _ = _subset_split_and_gram(tr_sp, gram_tr_full, tr_hat, tr_ix)
                    sp_f_ev, _, hat_f_ev = _subset_split_and_gram(tr_sp, gram_tr_full, tr_hat, ev_ix)
                    k_ev = fit_predict_shallow_mlp(X_f_tr, g_f_tr, X_f_ev, weight_decay=wd, seeds=(42,), steps=220)
                    ev_f = eval_knots_s100(k_ev, sp_f_ev, hat_f_ev, M_B3)
                    cv_mapes.append(ev_f["overall"]["official_mape_m_pct"])
                m_cv = float(np.mean(cv_mapes))
                if m_cv < best_cv_mlp:
                    best_cv_mlp = m_cv
                    best_wd = wd

            k_va_mlp = fit_predict_shallow_mlp(X_full_tr, gram_tr_full, X_full_va, weight_decay=best_wd, seeds=(42, 1024, 2024), steps=350)
            ev_va_mlp = eval_knots_s100(k_va_mlp, va_sp, va_hat, M_B3)
            val_cell_store[(sd, "ShallowMLP", mode)] = ev_va_mlp["cell"]
            summary_store[(sd, "ShallowMLP", mode)] = {"train_cv_mape": best_cv_mlp, "hp": f"wd={best_wd}", "dim": X_full_tr.shape[1], "ev": ev_va_mlp}

            # --- C. LightGBM (5-fold train GroupKFold HP selection -> full train fit -> unseen val) ---
            best_lgb = lgb_grid[0]
            best_cv_lgb = float("inf")
            for md, mcs, rl in lgb_grid:
                cv_mapes = []
                for tr_ix, ev_ix in folds:
                    X_f_tr, X_f_ev = prepare_feature_matrix(
                        mode, tr_lat[tr_ix], tr_lat[ev_ix], X_raw_tr[tr_ix], X_raw_tr[ev_ix],
                        ir_flag_idx, ir_nonflag_idx, tr_meta_emb[tr_ix], tr_meta_emb[ev_ix],
                    )
                    _, g_f_tr, _ = _subset_split_and_gram(tr_sp, gram_tr_full, tr_hat, tr_ix)
                    sp_f_ev, _, hat_f_ev = _subset_split_and_gram(tr_sp, gram_tr_full, tr_hat, ev_ix)
                    k_ev = fit_predict_lightgbm_knots(X_f_tr, g_f_tr, X_f_ev, md, mcs, rl)
                    ev_f = eval_knots_s100(k_ev, sp_f_ev, hat_f_ev, M_B3)
                    cv_mapes.append(ev_f["overall"]["official_mape_m_pct"])
                m_cv = float(np.mean(cv_mapes))
                if m_cv < best_cv_lgb:
                    best_cv_lgb = m_cv
                    best_lgb = (md, mcs, rl)

            k_va_lgb = fit_predict_lightgbm_knots(X_full_tr, gram_tr_full, X_full_va, *best_lgb)
            ev_va_lgb = eval_knots_s100(k_va_lgb, va_sp, va_hat, M_B3)
            val_cell_store[(sd, "LightGBM", mode)] = ev_va_lgb["cell"]
            summary_store[(sd, "LightGBM", mode)] = {
                "train_cv_mape": best_cv_lgb,
                "hp": f"d={best_lgb[0]},mc={best_lgb[1]},l2={best_lgb[2]}",
                "dim": X_full_tr.shape[1],
                "ev": ev_va_lgb,
            }

    # Build comparison CSV rows (seed 42, 2024, and 2-seed mean)
    for probe in ("Ridge", "ShallowMLP", "LightGBM"):
        for mode in modes_main:
            for sd_label in ("42", "2024", "mean"):
                if sd_label in ("42", "2024"):
                    st = summary_store[(int(sd_label), probe, mode)]
                    ov = st["ev"]["overall"]
                    hz = st["ev"]["horizons"]
                    tr_cv = st["train_cv_mape"]
                    hp = st["hp"]
                    dim = st["dim"]
                else:
                    s42 = summary_store[(42, probe, mode)]
                    s24 = summary_store[(2024, probe, mode)]
                    ov = {k: 0.5 * (s42["ev"]["overall"][k] + s24["ev"]["overall"][k]) for k in s42["ev"]["overall"]}
                    hz = {
                        hn: {k: 0.5 * (s42["ev"]["horizons"][hn][k] + s24["ev"]["horizons"][hn][k]) for k in s42["ev"]["horizons"][hn]}
                        for hn, _, _ in HORIZON_BUCKETS
                    }
                    tr_cv = 0.5 * (s42["train_cv_mape"] + s24["train_cv_mape"])
                    hp = f"{s42['hp']} | {s24['hp']}"
                    dim = s42["dim"]

                comp_rows.append({
                    "subset": "ALL_578tr_183val",
                    "probe": probe,
                    "feature_set": mode,
                    "seed": sd_label,
                    "dim": dim,
                    "hp_selected_by_train_cv": hp,
                    "train_5fold_cv_mape_pct": round(tr_cv, 5),
                    "val_official_mape_pct": round(ov["official_mape_m_pct"], 5),
                    "val_macro_mape_pct": round(ov["macro_mape_pct"], 5),
                    "val_rmse": round(ov["rmse"], 6),
                    "val_point_chg_mse": round(ov["point_change_mse"], 7),
                    "val_cell_chg_mse": round(ov["cell_change_mse"], 7),
                    "H1_mape_pct": round(hz["H1_short_[1,100]"]["mape_pct"], 4),
                    "H1_chg_mse": round(hz["H1_short_[1,100]"]["change_mse"], 7),
                    "H2_mape_pct": round(hz["H2_medium_[101,500]"]["mape_pct"], 4),
                    "H2_chg_mse": round(hz["H2_medium_[101,500]"]["change_mse"], 7),
                    "H3_mape_pct": round(hz["H3_long_[501,1000]"]["mape_pct"], 4),
                    "H3_chg_mse": round(hz["H3_long_[501,1000]"]["change_mse"], 7),
                    "H4_mape_pct": round(hz["H4_ultralong_[1001,5000]"]["mape_pct"], 4),
                    "H4_chg_mse": round(hz["H4_ultralong_[1001,5000]"]["change_mse"], 7),
                    "H34_mape_pct": round(hz["H34_long_all_[501,5000]"]["mape_pct"], 4),
                    "H34_chg_mse": round(hz["H34_long_all_[501,5000]"]["change_mse"], 7),
                })

            for hn, _, _ in HORIZON_BUCKETS:
                h42 = summary_store[(42, probe, mode)]["ev"]["horizons"][hn]
                h24 = summary_store[(2024, probe, mode)]["ev"]["horizons"][hn]
                horizon_rows.append({
                    "probe": probe,
                    "feature_set": mode,
                    "horizon": hn,
                    "val_mape_mean_pct": round(0.5 * (h42["mape_pct"] + h24["mape_pct"]), 4),
                    "val_rmse_mean": round(0.5 * (h42["rmse"] + h24["rmse"]), 6),
                    "val_chg_mse_mean": round(0.5 * (h42["change_mse"] + h24["change_mse"]), 7),
                })

    # 93-cluster paired bootstrap comparisons on 183 validation cells (2-seed mean)
    bootstrap_rows: List[Dict[str, Any]] = []
    for probe in ("Ridge", "ShallowMLP", "LightGBM"):
        for arm_cmp in ("raw_phys", "fused", "raw_phys_plus_meta"):
            for mkey in ("cell_mape_pct", "cell_change_mse"):
                v_ref = 0.5 * (val_cell_store[(42, probe, "frozen_latent")][mkey] + val_cell_store[(2024, probe, "frozen_latent")][mkey])
                v_arm = 0.5 * (val_cell_store[(42, probe, arm_cmp)][mkey] + val_cell_store[(2024, probe, arm_cmp)][mkey])
                if mkey == "cell_change_mse":
                    ok = val_cell_store[(42, probe, "frozen_latent")]["valid_chg"]
                    res_b = paired_cluster_bootstrap(v_ref[ok], v_arm[ok], clusters_val[ok], n_boot=10000, seed=2026)
                else:
                    res_b = paired_cluster_bootstrap(v_ref, v_arm, clusters_val, n_boot=10000, seed=2026)
                bootstrap_rows.append({
                    "probe": probe,
                    "comparison": f"{arm_cmp}_vs_frozen_latent",
                    "metric": mkey,
                    "n_cells": res_b["n_cells"],
                    "n_clusters": res_b["n_clusters"],
                    "ref_mean": round(res_b["a1_mean"], 6),
                    "arm_mean": round(res_b["arm_mean"], 6),
                    "paired_diff": round(res_b["paired_diff_mean"], 6),
                    "rel_imp_pct": round(res_b["rel_imp_pct"], 3),
                    "ci95_rel_lo": round(res_b["rel_ci_95_lo_pct"], 3),
                    "ci95_rel_hi": round(res_b["rel_ci_95_hi_pct"], 3),
                    "prob_pos_pct": round(res_b["prob_positive_pct"], 2),
                    "improved_cell_pct": round(res_b["improved_cell_pct"], 2),
                })

    # MATR-only Real-IR Ablation (where internal_resistance_in_ohm is ~100% present)
    tr_matr_ix = np.nonzero(np.asarray(tr_sp["dataset"]) == "MATR")[0]
    va_matr_ix = np.nonzero(np.asarray(va_sp["dataset"]) == "MATR")[0]
    if len(tr_matr_ix) >= 20 and len(va_matr_ix) >= 10:
        for mode in ("raw_phys", "fused"):
            for drop_ir, ir_tag in ((True, "no_IR"), (False, "with_real_IR")):
                mapes_sd, chgs_sd = [], []
                for sd in (42, 2024):
                    tr_lat = feats_by_seed[sd]["train_feat_s100"].numpy().astype(np.float64)
                    va_lat = feats_by_seed[sd]["val_feat"][:, PREFIX_LEN - 1, :].numpy().astype(np.float64)
                    tr_hat = feats_by_seed[sd]["train_hat_a_100"].numpy().astype(np.float64)
                    va_hat = feats_by_seed[sd]["val_hat_a_S"][:, PREFIX_LEN - 1].numpy().astype(np.float64)
                    gram_tr_full = build_masked_trajectory_gram(tr_sp, tr_hat, M_B3)
                    sp_tr_m, g_tr_m, _ = _subset_split_and_gram(tr_sp, gram_tr_full, tr_hat, tr_matr_ix)
                    sp_va_m = {
                        "file_name": [va_sp["file_name"][int(i)] for i in va_matr_ix],
                        "soh_target": va_sp["soh_target"][va_matr_ix],
                        "soh_label_valid": va_sp["soh_label_valid"][va_matr_ix],
                        "eol_cycle_number": va_sp["eol_cycle_number"][va_matr_ix],
                    }
                    hat_va_m = va_hat[va_matr_ix]
                    gr_m = groups_tr[tr_matr_ix]
                    gkf_m = GroupKFold(n_splits=min(5, len(set(gr_m.tolist()))))
                    folds_m = list(gkf_m.split(tr_matr_ix, groups=gr_m))
                    best_a, best_m = 1.0, float("inf")
                    for a in ridge_alphas:
                        ms = []
                        for f_tr, f_ev in folds_m:
                            g_t_ix, g_e_ix = tr_matr_ix[f_tr], tr_matr_ix[f_ev]
                            X_ft, X_fe = prepare_feature_matrix(
                                mode, tr_lat[g_t_ix], tr_lat[g_e_ix], X_raw_tr[g_t_ix], X_raw_tr[g_e_ix],
                                ir_flag_idx, ir_nonflag_idx, drop_ir=drop_ir,
                            )
                            _, g_sub, _ = _subset_split_and_gram(tr_sp, gram_tr_full, tr_hat, g_t_ix)
                            s_sub, _, h_sub = _subset_split_and_gram(tr_sp, gram_tr_full, tr_hat, g_e_ix)
                            _, ke = fit_predict_masked_ridge(X_ft, g_sub, X_fe, alpha=a)
                            ms.append(eval_knots_s100(ke, s_sub, h_sub, M_B3)["overall"]["official_mape_m_pct"])
                        if float(np.mean(ms)) < best_m:
                            best_m, best_a = float(np.mean(ms)), a
                    Xm_tr, Xm_va = prepare_feature_matrix(
                        mode, tr_lat[tr_matr_ix], va_lat[va_matr_ix], X_raw_tr[tr_matr_ix], X_raw_va[va_matr_ix],
                        ir_flag_idx, ir_nonflag_idx, drop_ir=drop_ir,
                    )
                    _, kva = fit_predict_masked_ridge(Xm_tr, g_tr_m, Xm_va, alpha=best_a)
                    evm = eval_knots_s100(kva, sp_va_m, hat_va_m, M_B3)["overall"]
                    mapes_sd.append(evm["official_mape_m_pct"])
                    chgs_sd.append(evm["cell_change_mse"])
                comp_rows.append({
                    "subset": "MATR_103tr_36val",
                    "probe": "Ridge",
                    "feature_set": f"{mode}_{ir_tag}",
                    "seed": "mean",
                    "dim": Xm_tr.shape[1],
                    "hp_selected_by_train_cv": "train_gkf",
                    "train_5fold_cv_mape_pct": float("nan"),
                    "val_official_mape_pct": round(float(np.mean(mapes_sd)), 5),
                    "val_macro_mape_pct": float("nan"),
                    "val_rmse": float("nan"),
                    "val_point_chg_mse": float("nan"),
                    "val_cell_chg_mse": round(float(np.mean(chgs_sd)), 7),
                    "H1_mape_pct": float("nan"), "H1_chg_mse": float("nan"),
                    "H2_mape_pct": float("nan"), "H2_chg_mse": float("nan"),
                    "H3_mape_pct": float("nan"), "H3_chg_mse": float("nan"),
                    "H4_mape_pct": float("nan"), "H4_chg_mse": float("nan"),
                    "H34_mape_pct": float("nan"), "H34_chg_mse": float("nan"),
                })

    dest_dir = out_dir or OUT_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    for fname, rlist in (
        ("x3_probe_comparison.csv", comp_rows),
        ("x3_probe_horizons.csv", horizon_rows),
        ("x3_probe_bootstrap.csv", bootstrap_rows),
    ):
        with (dest_dir / fname).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rlist[0].keys()))
            w.writeheader()
            w.writerows(rlist)

    return {
        "comp_rows": comp_rows,
        "horizon_rows": horizon_rows,
        "bootstrap_rows": bootstrap_rows,
        "n_raw_features": len(raw_tr["feature_names"]),
        "raw_feature_names": raw_tr["feature_names"],
        "ir_tr_avail_count": int(raw_tr["ir_available"].sum()),
        "ir_va_avail_count": int(raw_va["ir_available"].sum()),
    }


if __name__ == "__main__":
    from scripts.phase3x.raw_meta_ir_cache import load_or_build_frozen_feats, load_or_build_raw_meta_ir_cache
    from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data

    p2b = prepare_phase2b_data(device=None, include_b0=True)
    rm = load_or_build_raw_meta_ir_cache(p2b)
    feats = {sd: load_or_build_frozen_feats(sd, p2b) for sd in (42, 2024)}
    res = run_x3(p2b, rm, feats)
    for r in res["comp_rows"]:
        if r["seed"] == "mean":
            print(r["subset"], r["probe"], r["feature_set"], "cv=", r["train_5fold_cv_mape_pct"], "val=", r["val_official_mape_pct"], "chg=", r["val_cell_chg_mse"])
    for b in res["bootstrap_rows"]:
        print("BOOT:", b)

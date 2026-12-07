"""Strictly causal multi-prefix physical feature extraction, invariant scaling, and OOD diagnostics for Phase 4-0."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance

from scripts.birole_pr_mamba_phase0r.v10_causal_pipeline import _causal_spike_hold
from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN
from scripts.phase3x.x3_observation_probe import _extract_dqv_and_ica, _safe_lin_slope_r2_rms

PREFIX_GRID: Tuple[int, ...] = (10, 25, 50, 100)
LEARNED_ARMS: Tuple[str, ...] = ("P0", "P-SOH", "P2-NoStatic", "P2", "P1")
ALL_ARMS: Tuple[str, ...] = ("Linear", "P0", "P-SOH", "P2-NoStatic", "P2", "P1")

COMMON_ANCHOR_NAMES: Tuple[str, ...] = ("prefix_s_frac", "a_S", "anchor_age_frac", "anchor_valid")
STATIC_NAMES: Tuple[str, ...] = ("static_log_qnom", "static_dod", "static_vmin", "static_vmax")
SOH_DYN_NAMES: Tuple[str, ...] = (
    "soh_valid_frac",
    "soh_init_med",
    "delta_soh_1_S",
    "soh_min",
    "soh_max",
    "soh_std",
    "slope_all",
    "lin_r2_all",
    "lin_resid_rms_all",
    "slope_first_half",
    "slope_second_half",
    "slope_tail25",
    "slope_tail20",
    "accel_half_vs_first",
    "accel_tail25_vs_first",
    "quad_a1_all",
    "quad_a2_all",
    "quad_a1_second_half",
    "quad_a2_second_half",
    "mad_step_soh",
    "max_single_drop_soh",
    "sigma_noise_soh",
)
IR_NAMES: Tuple[str, ...] = (
    "ir_available_flag",
    "ir_init_causal",
    "ir_late_causal",
    "ir_delta_causal",
    "ir_rel_change_causal",
    "ir_slope_causal",
)


def _branch_feature_names(br_name: str) -> List[str]:
    return [
        f"{br_name}_v_q10", f"{br_name}_v_q30", f"{br_name}_v_q50", f"{br_name}_v_q70", f"{br_name}_v_q90",
        f"{br_name}_v_mean", f"{br_name}_v_iqr",
        f"{br_name}_dv_mean", f"{br_name}_dv_rms", f"{br_name}_dv_std", f"{br_name}_dv_maxabs",
        f"{br_name}_dv_low_soc", f"{br_name}_dv_mid_soc", f"{br_name}_dv_high_soc", f"{br_name}_v_slope_per100",
        f"{br_name}_dvdq_mid_mean", f"{br_name}_dvdq_mid_iqr",
        f"{br_name}_dqv_mean", f"{br_name}_dqv_std", f"{br_name}_dqv_logvar", f"{br_name}_dqv_min", f"{br_name}_dqv_max",
        f"{br_name}_ica_pk_h_late", f"{br_name}_ica_pk_v_late", f"{br_name}_ica_dpk_h", f"{br_name}_ica_dpk_v",
        f"{br_name}_ica_l2_shift", f"{br_name}_ica_entropy_late",
    ]


CURVE_EFF_NAMES: Tuple[str, ...] = tuple(
    _branch_feature_names("chg")
    + _branch_feature_names("dis")
    + [
        "ce_early", "ce_late", "ce_delta", "ce_slope_per100",
        "ee_early", "ee_late", "ee_delta", "ee_slope_per100",
    ]
)

ARM_DIMS: Dict[str, int] = {
    "P0": 8,
    "P-SOH": 30,
    "P2-NoStatic": 90,
    "P2": 94,
    "P1": 100,
    "B1": 131,
    "B3": 131,
}


# ---------------------------------------------------------------------------
# 1. Causal Helpers (Consistent Time Scale = per 100 cycles, Zero Fake Fills)
# ---------------------------------------------------------------------------

def _safe_quad_terms_fullrank(c_sub: np.ndarray, y_sub: np.ndarray, S: int) -> Tuple[float, float]:
    """Fit quadratic y ~ b0 + b1*z + b2*z^2 with z=(c-S)/S; convert to (dc/100) derivatives if full-rank."""
    if len(c_sub) < 5 or float(np.std(c_sub)) < 1e-12:
        return float("nan"), float("nan")
    z = (c_sub - float(S)) / float(S)
    X_z = np.stack([np.ones_like(z), z, z * z], axis=1)
    if np.linalg.matrix_rank(X_z) < 3:
        return float("nan"), float("nan")
    if float(np.linalg.cond(X_z)) >= 1e6:
        return float("nan"), float("nan")
    beta, _, _, _ = np.linalg.lstsq(X_z, y_sub, rcond=None)
    # Transform u = (c - S)/100 = (S/100)*z => d/du = (100/S) d/dz, d^2/du^2 = (100/S)^2 d^2/dz^2
    scale_100 = 100.0 / float(S)
    a1 = float(beta[1] * scale_100)
    a2 = float(beta[2] * (scale_100 * scale_100))
    return a1, a2


def _extract_branch_features_causal(
    v_seq: np.ndarray,   # [S, 101]
    vm_seq: np.ndarray,  # [S, 101] bool
    S: int,
) -> List[float]:
    """Extract 28 causal V(SOC)/dQ(V)/ICA features using strict non-overlapping early/late 20% slices."""
    w20 = max(2, int(round(0.20 * S)))
    assert 2 * w20 <= S, f"Early/late windows overlap at S={S}, w20={w20}"
    early_sl = slice(0, w20)
    late_sl = slice(S - w20, S)
    min_cnt = 1 if w20 <= 2 else 2

    def _med_curve(sl: slice) -> np.ndarray:
        sub = v_seq[sl]
        sub_m = vm_seq[sl]
        cnt = sub_m.sum(axis=0)
        out = np.full((101,), np.nan, dtype=np.float64)
        ok = cnt >= min_cnt
        if np.any(ok):
            arr = np.where(sub_m[:, ok], sub[:, ok], np.nan)
            out[ok] = np.nanmedian(arr, axis=0)
        return out

    v_early = _med_curve(early_sl)
    v_late = _med_curve(late_sl)
    fin_e = np.isfinite(v_early)
    fin_l = np.isfinite(v_late)

    # Late V(SOC) quantiles & mid-SOC dV/dQ (strictly require >=10 finite SOC points in late 20% slice)
    if int(fin_l.sum()) >= 10:
        vl_q = [float(v_late[idx]) if np.isfinite(v_late[idx]) else float("nan") for idx in (10, 30, 50, 70, 90)]
        vl_mean = float(np.mean(v_late[fin_l]))
        vl_iqr = float(np.quantile(v_late[fin_l], 0.75) - np.quantile(v_late[fin_l], 0.25))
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
    else:
        vl_q = [float("nan")] * 5
        vl_mean = vl_iqr = dvdq_mean = dvdq_iqr = float("nan")

    # Early vs late shift (strictly NO fallback to overlapping slice!)
    both = fin_e & fin_l
    if int(fin_e.sum()) >= 10 and int(fin_l.sum()) >= 10 and int(both.sum()) >= 5:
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
        dqv_ica = _extract_dqv_and_ica(v_early, v_late)
    else:
        dv_mean = dv_rms = dv_std = dv_maxabs = dv_lo = dv_mid = dv_hi = float("nan")
        dqv_ica = [float("nan")] * 11

    # Consistent per-100-cycle V_mean slope
    cyc_cnt = vm_seq.sum(axis=1)
    ok_c = cyc_cnt >= 20
    if int(ok_c.sum()) >= 3:
        c_idx = np.nonzero(ok_c)[0].astype(np.float64) + 1.0
        v_means = np.array([float(np.mean(v_seq[c, vm_seq[c]])) for c in np.nonzero(ok_c)[0]], dtype=np.float64)
        v_slope, _, _ = _safe_lin_slope_r2_rms(c_idx / 100.0, v_means)
    else:
        v_slope = float("nan")

    return vl_q + [vl_mean, vl_iqr, dv_mean, dv_rms, dv_std, dv_maxabs, dv_lo, dv_mid, dv_hi, v_slope, dvdq_mean, dvdq_iqr] + dqv_ica


def extract_multiprefix_raw_blocks(
    split_data: Dict[str, Any],
    raw_meta_split: Dict[str, Any],
    S: int,
) -> Dict[str, Any]:
    """Extract unimputed, unstandardized causal raw blocks strictly from cycle_number <= S.

    Zero access to soh_target, soh_label_valid, eol_cycle_number, or cycles > S.
    """
    qd_all = split_data["qd_slot"][:, :S].numpy().astype(np.float64)
    R_all = split_data["R"][:, :S, :, 0, :].numpy().astype(np.float64)
    Rm_all = split_data["R_mask"][:, :S].numpy()
    ce_ee_all = split_data["b0_ce_ee"][:, :S].numpy().astype(np.float64)
    b0_m_all = split_data["b0_mask"][:, :S].numpy()
    smeta_all = split_data["static_meta"].numpy().astype(np.float64)
    ir_vals_all = raw_meta_split["ir_slot_100"][:, :S].numpy().astype(np.float64)
    ir_mask_all = raw_meta_split["ir_valid_mask_100"][:, :S].numpy()

    n = qd_all.shape[0]
    B_common = np.zeros((n, len(COMMON_ANCHOR_NAMES)), dtype=np.float64)
    B_soh = np.full((n, len(SOH_DYN_NAMES)), np.nan, dtype=np.float64)
    B_curve = np.full((n, len(CURVE_EFF_NAMES)), np.nan, dtype=np.float64)
    B_ir = np.full((n, len(IR_NAMES)), np.nan, dtype=np.float64)
    B_ir[:, 0] = 0.0  # ir_available_flag explicitly 0 or 1

    early_k = max(2, min(5, int(round(0.20 * S))))
    half_cut = S // 2
    w25 = max(3, int(math.ceil(0.25 * S)))
    w20_soh = max(3, int(math.ceil(0.20 * S)))
    w20_ce = max(2, int(round(0.20 * S)))
    assert 2 * w20_ce <= S

    for i in range(n):
        # 1. Causal SOH anchor + 22d SOH dynamics
        qd_i = qd_all[i]
        v_slots = np.nonzero(np.isfinite(qd_i) & (qd_i > 0.0))[0]
        if len(v_slots) > 0:
            fixed_list, _ = _causal_spike_hold(qd_i[v_slots].tolist(), max_drop=0.03)
            soh_c = np.asarray(fixed_list, dtype=np.float64)
            c_c = (v_slots + 1).astype(np.float64)
            a_S = float(soh_c[-1])
            anc_age = float(S - int(c_c[-1])) / 100.0
            anc_val = 1.0 if int(c_c[-1]) == S else 0.0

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

            B_soh[i] = np.asarray([
                float(len(v_slots) / float(S)), init_m, d_soh,
                s_min, s_max, s_std,
                sl_all, r2_all, rms_all,
                sl_first, sl_second, sl_t25, sl_t20,
                acc_half, acc_t25,
                qa1_all, qa2_all, qa1_sec, qa2_sec,
                mad_step, max_drop, sigma_n,
            ], dtype=np.float64)
        else:
            a_S = 1.0
            anc_age = float(S) / 100.0
            anc_val = 0.0
            B_soh[i, 0] = 0.0

        B_common[i] = np.asarray([float(S) / 100.0, a_S, anc_age, anc_val], dtype=np.float64)

        # 2. Causal Curve (chg/dis V(SOC), dQ(V), ICA) + CE/EE
        curve_vals: List[float] = []
        for br in (0, 1):
            curve_vals.extend(_extract_branch_features_causal(R_all[i, :, br, :], Rm_all[i, :, br, :], S))
        bm = b0_m_all[i]
        for ch_idx in (0, 1):
            arr = ce_ee_all[i, :, ch_idx]
            ok = bm & np.isfinite(arr) & (arr > 0.0) & (arr < 1.5)
            e_m = ok[:w20_ce]
            l_m = ok[S - w20_ce:S]
            e_val = float(np.median(arr[:w20_ce][e_m])) if np.any(e_m) else float("nan")
            l_val = float(np.median(arr[S - w20_ce:S][l_m])) if np.any(l_m) else float("nan")
            d_val = (l_val - e_val) if (math.isfinite(e_val) and math.isfinite(l_val)) else float("nan")
            if int(ok.sum()) >= 3:
                sl_ce, _, _ = _safe_lin_slope_r2_rms((np.nonzero(ok)[0].astype(np.float64) + 1.0) / 100.0, arr[ok])
            else:
                sl_ce = float("nan")
            curve_vals.extend([e_val, l_val, d_val, sl_ce])
        B_curve[i] = np.asarray(curve_vals, dtype=np.float64)

        # 3. Causal Real IR strictly for cycle <= S (disjoint init/late windows, missing -> NaN)
        ir_ok = ir_mask_all[i] & np.isfinite(ir_vals_all[i]) & (ir_vals_all[i] > 0.0)
        if int(ir_ok.sum()) >= 2:
            slots_ir = np.nonzero(ir_ok)[0]
            vals_ir = ir_vals_all[i, slots_ir]
            k_ir = min(10, len(vals_ir) // 2)
            assert k_ir >= 1
            ir_init = float(np.median(vals_ir[:k_ir]))
            ir_late = float(np.median(vals_ir[-k_ir:]))
            ir_delta = ir_late - ir_init
            ir_rel = ir_delta / max(ir_init, 1e-6)
            if len(vals_ir) >= 3:
                ir_sl, _, _ = _safe_lin_slope_r2_rms((slots_ir.astype(np.float64) + 1.0) / 100.0, vals_ir)
            else:
                ir_sl = float("nan")
            B_ir[i] = np.asarray([1.0, ir_init, ir_late, ir_delta, ir_rel, ir_sl], dtype=np.float64)

    return {
        "S": int(S),
        "common_anchor": B_common,
        "static": smeta_all,
        "soh_dyn": B_soh,
        "curve_eff": B_curve,
        "ir": B_ir,
        "a_S": B_common[:, 1].copy(),
        "anchor_age_frac": B_common[:, 2].copy(),
        "anchor_valid": B_common[:, 3].copy(),
        "ir_available": (B_ir[:, 0] > 0.5),
    }


# ---------------------------------------------------------------------------
# 2. Zero-Parameter Linear Baseline (Trailing 50% SOH Extrapolation)
# ---------------------------------------------------------------------------

def predict_linear_baseline_delta(split_data: Dict[str, Any], S: int) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-parameter trailing-50% linear SOH extrapolation from causal anchor a_S.

    Fallback order:
      1) valid obs in (S//2, S] >= 3 -> OLS slope per 1 cycle on trailing 50% window
      2) else total valid obs in [1, S] >= 2 -> OLS slope on all visible prefix obs
      3) else flat prediction (slope = 0.0).
    Never reads eol_cycle_number or soh_target.
    """
    qd_all = split_data["qd_slot"][:, :S].numpy().astype(np.float64)
    n = qd_all.shape[0]
    slopes = np.zeros((n,), dtype=np.float64)
    a_S = np.ones((n,), dtype=np.float64)
    half_cut = S // 2

    def _ols_slope(x: np.ndarray, y: np.ndarray) -> float:
        if len(x) < 2 or float(np.std(x)) <= 1e-12:
            return 0.0
        xm = x - np.mean(x)
        denom = float(np.dot(xm, xm))
        if denom <= 1e-12:
            return 0.0
        return float(np.dot(xm, y - np.mean(y)) / denom)

    for i in range(n):
        qd_i = qd_all[i]
        v_slots = np.nonzero(np.isfinite(qd_i) & (qd_i > 0.0))[0]
        if len(v_slots) == 0:
            a_S[i] = 1.0
            slopes[i] = 0.0
            continue
        fixed_list, _ = _causal_spike_hold(qd_i[v_slots].tolist(), max_drop=0.03)
        soh_c = np.asarray(fixed_list, dtype=np.float64)
        c_c = (v_slots + 1).astype(np.float64)
        a_S[i] = float(soh_c[-1])

        m_tail = c_c > float(half_cut)
        if int(m_tail.sum()) >= 3 and float(np.std(c_c[m_tail])) > 1e-12:
            slopes[i] = _ols_slope(c_c[m_tail], soh_c[m_tail])
        elif len(c_c) >= 2 and float(np.std(c_c)) > 1e-12:
            slopes[i] = _ols_slope(c_c, soh_c)
        else:
            slopes[i] = 0.0

    h_grid = np.arange(1, MAX_TARGET_LEN + 1, dtype=np.float64)[None, :]
    delta_pred = slopes[:, None] * h_grid
    return delta_pred, a_S


# ---------------------------------------------------------------------------
# 3. Invariant Multi-Prefix Imputation & Block Standardization (Strict Train-Only)
# ---------------------------------------------------------------------------

def fit_transform_multiprefix_blocks(
    raw_tr_by_S: Dict[int, Dict[str, Any]],
    raw_ev_by_S: Dict[int, Dict[str, Any]],
    *,
    tr_idx: Optional[np.ndarray] = None,
    ev_idx: Optional[np.ndarray] = None,
    prefix_grid: Sequence[int] = PREFIX_GRID,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[int, np.ndarray]]]:
    """Fit prefix-wise medians and block scalers STRICTLY on training fold; assemble bit-identical arms.

    Stacking order for train arrays: [S=10 all tr cells, S=25 all tr cells, S=50 all tr cells, S=100 all tr cells].
    Fixed block variance scales (invariant across P0 / P-SOH / P2-NoStatic / P2 / P1):
      - common_anchor (4d): 1 / sqrt(4)
      - static        (4d): 1 / sqrt(4)
      - soh_dyn      (22d): 1 / sqrt(22)
      - curve_eff    (64d): 1 / sqrt(64)
      - ir            (6d): 1 / sqrt(64) (flag centered across train; 5 IR stats standardized on available-IR only, 0 else)
    """
    n_tr_all = raw_tr_by_S[prefix_grid[0]]["static"].shape[0]
    n_ev_all = raw_ev_by_S[prefix_grid[0]]["static"].shape[0]
    tr_sel = np.arange(n_tr_all) if tr_idx is None else np.asarray(tr_idx, dtype=np.int64)
    ev_sel = np.arange(n_ev_all) if ev_idx is None else np.asarray(ev_idx, dtype=np.int64)

    def _fit_transform_regular(bname: str, inv_sqrt_d: bool = True) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
        d = raw_tr_by_S[prefix_grid[0]][bname].shape[1]
        tr_imp_by_S: Dict[int, np.ndarray] = {}
        ev_imp_by_S: Dict[int, np.ndarray] = {}

        # Global train median across all prefixes as fallback when one prefix column is 100% NaN
        tr_stack_raw = np.concatenate([raw_tr_by_S[S][bname][tr_sel] for S in prefix_grid], axis=0)
        global_med = np.zeros((d,), dtype=np.float64)
        for j in range(d):
            col = tr_stack_raw[:, j]
            fin = np.isfinite(col)
            global_med[j] = float(np.median(col[fin])) if np.any(fin) else 0.0

        for S in prefix_grid:
            arr_t = np.array(raw_tr_by_S[S][bname][tr_sel], dtype=np.float64, copy=True)
            arr_e = np.array(raw_ev_by_S[S][bname][ev_sel], dtype=np.float64, copy=True)
            for j in range(d):
                col = arr_t[:, j]
                fin = np.isfinite(col)
                med_s = float(np.median(col[fin])) if np.any(fin) else global_med[j]
                arr_t[:, j] = np.where(fin, col, med_s)
                arr_e[:, j] = np.where(np.isfinite(arr_e[:, j]), arr_e[:, j], med_s)
            tr_imp_by_S[S] = arr_t
            ev_imp_by_S[S] = arr_e

        stacked_tr = np.concatenate([tr_imp_by_S[S] for S in prefix_grid], axis=0)
        mu = np.mean(stacked_tr, axis=0)
        sd = np.std(stacked_tr, axis=0)
        fac = (1.0 / math.sqrt(float(d))) if (inv_sqrt_d and d > 0) else 1.0

        tr_scaled = np.zeros_like(stacked_tr)
        for j in range(d):
            if sd[j] > 1e-8:
                tr_scaled[:, j] = ((stacked_tr[:, j] - mu[j]) / sd[j]) * fac
        ev_scaled: Dict[int, np.ndarray] = {}
        for S in prefix_grid:
            ae = np.zeros_like(ev_imp_by_S[S])
            for j in range(d):
                if sd[j] > 1e-8:
                    ae[:, j] = ((ev_imp_by_S[S][:, j] - mu[j]) / sd[j]) * fac
            ev_scaled[S] = ae
        return tr_scaled, ev_scaled

    def _fit_transform_ir() -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
        # Col 0: ir_available_flag; Cols 1..5: real IR stats (missing stays strictly 0.0 after standardization)
        ir_fac = 1.0 / math.sqrt(float(len(CURVE_EFF_NAMES)))
        tr_ir_S = {S: raw_tr_by_S[S]["ir"][tr_sel] for S in prefix_grid}
        ev_ir_S = {S: raw_ev_by_S[S]["ir"][ev_sel] for S in prefix_grid}

        tr_stack_raw = np.concatenate([tr_ir_S[S] for S in prefix_grid], axis=0)
        av_tr_all = tr_stack_raw[:, 0] > 0.5
        tr_out_stack = np.zeros_like(tr_stack_raw)
        ev_out_by_S = {S: np.zeros_like(ev_ir_S[S]) for S in prefix_grid}

        if int(av_tr_all.sum()) >= 3:
            # Flag column (0 if constant across fold, e.g., when MATR is only IR source and held out)
            if not np.all(av_tr_all):
                mu_f = float(np.mean(av_tr_all.astype(np.float64)))
                sd_f = float(np.std(av_tr_all.astype(np.float64)))
                if sd_f > 1e-8:
                    tr_out_stack[:, 0] = ((av_tr_all.astype(np.float64) - mu_f) / sd_f) * ir_fac
                    for S in prefix_grid:
                        av_e = ev_ir_S[S][:, 0] > 0.5
                        ev_out_by_S[S][:, 0] = ((av_e.astype(np.float64) - mu_f) / sd_f) * ir_fac

            for j in range(1, 6):
                # Impute only within available-IR subset using prefix median -> global IR median
                vals_all = tr_stack_raw[av_tr_all, j]
                fin_all = np.isfinite(vals_all)
                g_med = float(np.median(vals_all[fin_all])) if np.any(fin_all) else 0.0

                tr_imp_S: Dict[int, np.ndarray] = {}
                ev_imp_S: Dict[int, np.ndarray] = {}
                av_vals_imp_list: List[np.ndarray] = []
                for S in prefix_grid:
                    av_s = tr_ir_S[S][:, 0] > 0.5
                    col_t = tr_ir_S[S][:, j]
                    fin_s = av_s & np.isfinite(col_t)
                    med_s = float(np.median(col_t[fin_s])) if np.any(fin_s) else g_med
                    tr_imp_S[S] = np.where(fin_s, col_t, med_s)
                    if np.any(av_s):
                        av_vals_imp_list.append(tr_imp_S[S][av_s])
                    col_e = ev_ir_S[S][:, j]
                    av_e = ev_ir_S[S][:, 0] > 0.5
                    ev_imp_S[S] = np.where(av_e & np.isfinite(col_e), col_e, med_s)

                av_imp_all = np.concatenate(av_vals_imp_list, axis=0)
                mu_j = float(np.mean(av_imp_all))
                sd_j = float(np.std(av_imp_all))
                if sd_j > 1e-8:
                    stacked_imp = np.concatenate([tr_imp_S[S] for S in prefix_grid], axis=0)
                    tr_out_stack[av_tr_all, j] = ((stacked_imp[av_tr_all] - mu_j) / sd_j) * ir_fac
                    for S in prefix_grid:
                        av_e = ev_ir_S[S][:, 0] > 0.5
                        ev_out_by_S[S][av_e, j] = ((ev_imp_S[S][av_e] - mu_j) / sd_j) * ir_fac

        return tr_out_stack, ev_out_by_S

    sc_comm_tr, sc_comm_ev = _fit_transform_regular("common_anchor", inv_sqrt_d=True)
    sc_stat_tr, sc_stat_ev = _fit_transform_regular("static", inv_sqrt_d=True)
    sc_soh_tr, sc_soh_ev = _fit_transform_regular("soh_dyn", inv_sqrt_d=True)
    sc_curv_tr, sc_curv_ev = _fit_transform_regular("curve_eff", inv_sqrt_d=True)
    sc_ir_tr, sc_ir_ev = _fit_transform_ir()

    X_tr = {
        "P0": np.concatenate([sc_comm_tr, sc_stat_tr], axis=1),
        "P-SOH": np.concatenate([sc_comm_tr, sc_stat_tr, sc_soh_tr], axis=1),
        "P2-NoStatic": np.concatenate([sc_comm_tr, sc_soh_tr, sc_curv_tr], axis=1),
        "P2": np.concatenate([sc_comm_tr, sc_stat_tr, sc_soh_tr, sc_curv_tr], axis=1),
        "P1": np.concatenate([sc_comm_tr, sc_stat_tr, sc_soh_tr, sc_curv_tr, sc_ir_tr], axis=1),
    }
    X_ev: Dict[str, Dict[int, np.ndarray]] = {arm: {} for arm in LEARNED_ARMS}
    for S in prefix_grid:
        X_ev["P0"][S] = np.concatenate([sc_comm_ev[S], sc_stat_ev[S]], axis=1)
        X_ev["P-SOH"][S] = np.concatenate([sc_comm_ev[S], sc_stat_ev[S], sc_soh_ev[S]], axis=1)
        X_ev["P2-NoStatic"][S] = np.concatenate([sc_comm_ev[S], sc_soh_ev[S], sc_curv_ev[S]], axis=1)
        X_ev["P2"][S] = np.concatenate([sc_comm_ev[S], sc_stat_ev[S], sc_soh_ev[S], sc_curv_ev[S]], axis=1)
        X_ev["P1"][S] = np.concatenate([sc_comm_ev[S], sc_stat_ev[S], sc_soh_ev[S], sc_curv_ev[S], sc_ir_ev[S]], axis=1)

    # Hard bit-level invariance checks on shared columns
    for chk_tr, chk_list_ev in [(X_tr, [X_ev_S for X_ev_S in ({a: X_ev[a][S] for a in LEARNED_ARMS} for S in prefix_grid)])]:
        for ddict in [chk_tr] + chk_list_ev:
            assert np.array_equal(ddict["P1"][:, :8], ddict["P0"])
            assert np.array_equal(ddict["P1"][:, :30], ddict["P-SOH"])
            assert np.array_equal(ddict["P1"][:, :94], ddict["P2"])
            assert np.array_equal(ddict["P2-NoStatic"][:, :4], ddict["P2"][:, :4])
            assert np.array_equal(ddict["P2-NoStatic"][:, 4:], ddict["P2"][:, 8:94])

    return X_tr, X_ev


# ---------------------------------------------------------------------------
# 4. Feature Validity Audit & Static OOD Diagnostics
# ---------------------------------------------------------------------------

def compute_feature_validity_audit(
    raw_tr_by_S: Dict[int, Dict[str, Any]],
    raw_va_by_S: Dict[int, Dict[str, Any]],
    legacy_raw_s100_tr: Dict[str, Any],
    legacy_raw_s100_va: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Audit missingness, constant columns, infs, >10-sigma outliers per (split, S, block), plus S=100 legacy diff."""
    rows: List[Dict[str, Any]] = []
    block_specs = [
        ("common_anchor", COMMON_ANCHOR_NAMES),
        ("static", STATIC_NAMES),
        ("soh_dyn", SOH_DYN_NAMES),
        ("curve_eff", CURVE_EFF_NAMES),
        ("ir", IR_NAMES),
    ]
    for sp_name, raw_by_S in (("train", raw_tr_by_S), ("val", raw_va_by_S)):
        for S in PREFIX_GRID:
            r_s = raw_by_S[S]
            all_blocks: List[np.ndarray] = []
            for bname, names in block_specs:
                arr = r_s[bname]
                if bname == "ir":
                    # Only inspect stats cols (1..5) inside available-IR cells; report overall IR availability separately
                    av = arr[:, 0] > 0.5
                    sub = arr[av, 1:] if np.any(av) else arr[:, 1:]
                    eff_cols = sub.shape[1]
                    n_inf = int(np.isinf(arr).sum())
                    fin_m = np.isfinite(sub) if np.any(av) else np.zeros_like(sub, dtype=bool)
                    miss_pct = 100.0 * float((~fin_m).mean()) if np.any(av) else 100.0
                    cov_pct = 100.0 - miss_pct
                    const_cnt = 0
                    out_num = 0
                    fin_num = int(fin_m.sum())
                    if np.any(av):
                        for j in range(eff_cols):
                            c = sub[fin_m[:, j], j]
                            if len(c) < 2 or float(np.std(c)) <= 1e-12:
                                const_cnt += 1
                            else:
                                med = float(np.median(c))
                                mad = float(np.median(np.abs(c - med))) * 1.4826
                                scale = mad if mad > 1e-12 else float(np.std(c))
                                if scale > 1e-12:
                                    out_num += int((np.abs(c - med) / scale > 10.0).sum())
                    rows.append({
                        "split": sp_name,
                        "S": S,
                        "block": "ir_stats_where_avail",
                        "n_cells": int(arr.shape[0]),
                        "n_avail_ir_cells": int(av.sum()),
                        "n_features": eff_cols,
                        "valid_coverage_pct": round(cov_pct, 3),
                        "missing_rate_pct": round(miss_pct, 3),
                        "constant_col_pct": round(100.0 * const_cnt / max(eff_cols, 1), 3),
                        "nonfinite_inf_rate_pct": round(100.0 * n_inf / max(arr.size, 1), 5),
                        "outlier_gt10sigma_pct": round(100.0 * out_num / max(fin_num, 1), 4) if fin_num > 0 else 0.0,
                    })
                    continue

                all_blocks.append(arr)
                d = arr.shape[1]
                n_inf = int(np.isinf(arr).sum())
                fin_m = np.isfinite(arr)
                cov_pct = 100.0 * float(fin_m.mean())
                miss_pct = 100.0 - cov_pct
                const_cnt = 0
                out_num = 0
                fin_num = int(fin_m.sum())
                for j in range(d):
                    c = arr[fin_m[:, j], j]
                    if len(c) < 2 or float(np.std(c)) <= 1e-12:
                        const_cnt += 1
                    else:
                        med = float(np.median(c))
                        mad = float(np.median(np.abs(c - med))) * 1.4826
                        scale = mad if mad > 1e-12 else float(np.std(c))
                        if scale > 1e-12:
                            out_num += int((np.abs(c - med) / scale > 10.0).sum())
                rows.append({
                    "split": sp_name,
                    "S": S,
                    "block": bname,
                    "n_cells": int(arr.shape[0]),
                    "n_avail_ir_cells": int((r_s["ir"][:, 0] > 0.5).sum()),
                    "n_features": d,
                    "valid_coverage_pct": round(cov_pct, 3),
                    "missing_rate_pct": round(miss_pct, 3),
                    "constant_col_pct": round(100.0 * const_cnt / max(d, 1), 3),
                    "nonfinite_inf_rate_pct": round(100.0 * n_inf / max(arr.size, 1), 5),
                    "outlier_gt10sigma_pct": round(100.0 * out_num / max(fin_num, 1), 4) if fin_num > 0 else 0.0,
                })

            # Non-IR combined P2 summary row per (split, S)
            p2_raw = np.concatenate(all_blocks, axis=1)
            fin_p2 = np.isfinite(p2_raw)
            const_p2 = sum(
                1 for j in range(p2_raw.shape[1])
                if int(fin_p2[:, j].sum()) < 2 or float(np.std(p2_raw[fin_p2[:, j], j])) <= 1e-12
            )
            rows.append({
                "split": sp_name,
                "S": S,
                "block": "P2_all_nonIR_94d",
                "n_cells": int(p2_raw.shape[0]),
                "n_avail_ir_cells": int((r_s["ir"][:, 0] > 0.5).sum()),
                "n_features": int(p2_raw.shape[1]),
                "valid_coverage_pct": round(100.0 * float(fin_p2.mean()), 3),
                "missing_rate_pct": round(100.0 * (1.0 - float(fin_p2.mean())), 3),
                "constant_col_pct": round(100.0 * const_p2 / p2_raw.shape[1], 3),
                "nonfinite_inf_rate_pct": round(100.0 * float(np.isinf(p2_raw).sum()) / p2_raw.size, 5),
                "outlier_gt10sigma_pct": float("nan"),
            })

    # Record exact S=100 discrepancy vs legacy x3_observation_probe.extract_raw_physical_features_s100
    s100_diffs: List[Dict[str, Any]] = []
    # Map legacy feature names that correspond directly to S=100 new features
    leg_map = {
        "soh_valid_frac": "soh_valid_frac",
        "soh_init_med": "soh_init_med5",
        "delta_soh_1_S": "delta_soh_1_100",
        "soh_min": "soh_min",
        "soh_max": "soh_max",
        "soh_std": "soh_std",
        "slope_all": "slope_1_100",
        "lin_r2_all": "lin_r2_1_100",
        "lin_resid_rms_all": "lin_resid_rms_1_100",
        "slope_first_half": "slope_1_50",
        "slope_second_half": "slope_51_100",
        "slope_tail25": "slope_76_100",
        "slope_tail20": "slope_81_100",
        "accel_half_vs_first": "accel_51_100_vs_1_50",
        "accel_tail25_vs_first": "accel_76_100_vs_1_50",
        "quad_a1_all": "quad_a1_1_100",
        "quad_a2_all": "quad_a2_1_100",
        "quad_a1_second_half": "quad_a1_51_100",
        "quad_a2_second_half": "quad_a2_51_100",
        "mad_step_soh": "mad_step_soh",
        "max_single_drop_soh": "max_single_drop_soh",
        "sigma_noise_soh": "sigma_noise_soh",
    }
    for sp_name, raw_s100, leg_s100 in (
        ("train", raw_tr_by_S[100], legacy_raw_s100_tr),
        ("val", raw_va_by_S[100], legacy_raw_s100_va),
    ):
        leg_names = leg_s100["feature_names"]
        leg_idx = {nm: j for j, nm in enumerate(leg_names)}
        # Check SOH + curve_eff + IR cols
        for new_nm, old_nm in list(leg_map.items()) + [
            (cn, cn.replace("_per100", "_1_100")) for cn in CURVE_EFF_NAMES
        ]:
            if new_nm in SOH_DYN_NAMES:
                nv = raw_s100["soh_dyn"][:, SOH_DYN_NAMES.index(new_nm)]
            else:
                nv = raw_s100["curve_eff"][:, CURVE_EFF_NAMES.index(new_nm)]
            if old_nm not in leg_idx:
                continue
            ov = leg_s100["X_raw"][:, leg_idx[old_nm]]
            eq = np.isclose(nv, ov, atol=1e-9, rtol=1e-7, equal_nan=True)
            if not np.all(eq):
                both_fin = np.isfinite(nv) & np.isfinite(ov)
                max_d = float(np.max(np.abs(nv[both_fin] - ov[both_fin]))) if np.any(both_fin) else float("nan")
                nan_mismatch = int((np.isfinite(nv) != np.isfinite(ov)).sum())
                s100_diffs.append({
                    "split": sp_name,
                    "feature": new_nm,
                    "n_diff_cells": int((~eq).sum()),
                    "nan_mismatch_cells": nan_mismatch,
                    "max_abs_diff_when_both_finite": max_d,
                })
    return rows, s100_diffs


def compute_static_ood_stats(sm_tr_all: np.ndarray, ds_tr_all: Sequence[str]) -> List[Dict[str, Any]]:
    """Compute per-dataset OOR fraction, z-shift, Wasserstein-1, KS, and 4D Mahalanobis distance across LODO folds."""
    ds_arr = np.asarray(ds_tr_all)
    rows: List[Dict[str, Any]] = []
    for ds_tgt in sorted(set(ds_tr_all)):
        sel_tgt = ds_arr == ds_tgt
        sel_tr = ~sel_tgt
        X_tr = sm_tr_all[sel_tr]
        X_tg = sm_tr_all[sel_tgt]
        mu = np.mean(X_tr, axis=0)
        sd = np.maximum(np.std(X_tr, axis=0), 1e-8)
        Z_tr = (X_tr - mu) / sd
        Z_tg = (X_tg - mu) / sd

        cov_tr = np.cov(Z_tr, rowvar=False) + 1e-6 * np.eye(4, dtype=np.float64)
        inv_cov = np.linalg.inv(cov_tr)

        oor_any = np.zeros((len(X_tg),), dtype=bool)
        for j, dname in enumerate(STATIC_NAMES):
            tr_min, tr_max = float(np.min(X_tr[:, j])), float(np.max(X_tr[:, j]))
            tg_min, tg_max = float(np.min(X_tg[:, j])), float(np.max(X_tg[:, j]))
            oor_j = (X_tg[:, j] < tr_min) | (X_tg[:, j] > tr_max)
            oor_any |= oor_j
            ks = ks_2samp(X_tr[:, j], X_tg[:, j])
            w1 = float(wasserstein_distance(Z_tr[:, j], Z_tg[:, j]))
            rows.append({
                "target_dataset": ds_tgt,
                "dimension": dname,
                "n_train_cells": int(len(X_tr)),
                "n_target_cells": int(len(X_tg)),
                "train_min": round(tr_min, 5),
                "train_max": round(tr_max, 5),
                "target_min": round(tg_min, 5),
                "target_max": round(tg_max, 5),
                "oor_frac_pct": round(100.0 * float(np.mean(oor_j)), 2),
                "mean_signed_z_shift": round(float(np.mean(Z_tg[:, j])), 4),
                "mean_abs_z_dist": round(float(np.mean(np.abs(Z_tg[:, j]))), 4),
                "max_abs_z_dist": round(float(np.max(np.abs(Z_tg[:, j]))), 4),
                "l2_z_dist_mean": float("nan"),
                "mahalanobis_mean": float("nan"),
                "wasserstein1_z": round(w1, 4),
                "ks_stat": round(float(ks.statistic), 4),
            })

        l2_d = np.linalg.norm(Z_tg, axis=1)
        maha_d = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", Z_tg, inv_cov, Z_tg), 0.0))
        rows.append({
            "target_dataset": ds_tgt,
            "dimension": "ALL_4D_SUMMARY",
            "n_train_cells": int(len(X_tr)),
            "n_target_cells": int(len(X_tg)),
            "train_min": float("nan"),
            "train_max": float("nan"),
            "target_min": float("nan"),
            "target_max": float("nan"),
            "oor_frac_pct": round(100.0 * float(np.mean(oor_any)), 2),
            "mean_signed_z_shift": float("nan"),
            "mean_abs_z_dist": round(float(np.mean(np.abs(Z_tg))), 4),
            "max_abs_z_dist": round(float(np.max(np.abs(Z_tg))), 4),
            "l2_z_dist_mean": round(float(np.mean(l2_d)), 4),
            "mahalanobis_mean": round(float(np.mean(maha_d)), 4),
            "wasserstein1_z": float("nan"),
            "ks_stat": float("nan"),
        })

    return rows

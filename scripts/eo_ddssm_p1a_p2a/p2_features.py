"""Deterministic P2-A source-only feature dictionary (R, V, S, M + raw-scale sensitivity) and invariance QA."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from scripts.eo_ddssm_v1 import geometry as geom_mod

Q_BINS: Tuple[Tuple[str, float, float], ...] = (
    ("lt0", -np.inf, 0.0),
    ("0_025", 0.0, 0.25),
    ("025_050", 0.25, 0.50),
    ("050_075", 0.50, 0.75),
    ("075_100", 0.75, 1.00),
    ("ge1", 1.00, np.inf),
)
EARLY_SLICE = (0, 20)
LATE_SLICE = (80, 100)


def _bin_mask(q_vals: np.ndarray, lo: float, hi: float) -> np.ndarray:
    if np.isneginf(lo):
        return q_vals < hi
    if np.isposinf(hi):
        return q_vals >= lo
    return (q_vals >= lo) & (q_vals < hi)


def _lookup_v_ref_raw(
    v_ref_raw: np.ndarray,
    lookup_idx: np.ndarray,
    lookup_weight: np.ndarray,
    lookup_mask: np.ndarray,
) -> np.ndarray:
    """Evaluate unlearned early-20 V_ref_raw(q) at every [B, K, 2, 150] point strictly on lookup_mask."""
    b, k, ph, pts = lookup_mask.shape
    out = np.zeros((b, k, ph, pts), dtype=np.float64)
    for bi in range(b):
        for s in range(ph):
            lm = lookup_mask[bi, :, s, :]
            if not lm.any():
                continue
            il = lookup_idx[bi, :, s, :, 0][lm]
            ir = lookup_idx[bi, :, s, :, 1][lm]
            wl = lookup_weight[bi, :, s, :, 0][lm].astype(np.float64)
            wr = lookup_weight[bi, :, s, :, 1][lm].astype(np.float64)
            curve = v_ref_raw[bi, s].astype(np.float64)
            out[bi, :, s, :][lm] = wl * curve[il] + wr * curve[ir]
    return out


def _window_med_and_valid(arr_k: np.ndarray, valid_k: np.ndarray, s0: int, s1: int) -> Tuple[float, bool, float]:
    """Equal-weight median across valid records in [s0, s1), plus valid flag and record support fraction."""
    sl_v = valid_k[s0:s1]
    cnt = int(sl_v.sum())
    frac = float(cnt) / float(max(s1 - s0, 1))
    if cnt == 0:
        return np.nan, False, 0.0
    vals = arr_k[s0:s1][sl_v].astype(np.float64)
    return float(np.median(vals)), True, frac


def extract_p2_features(
    physical_viq: np.ndarray,
    point_mask: np.ndarray,
    *,
    qref_fallback_value: float,
    cutoff: int = 100,
) -> Dict[str, Any]:
    """Extract deterministic R, V, S, M, and S_raw_sens feature matrices from physical K100 VIQ.

    Strictly uses only records [0..cutoff-1] and early-20 reference [0..min(20,cutoff)-1].
    No observed SOH, no domain IDs, no future masks, no learned U_ref.
    """
    x = np.asarray(physical_viq, dtype=np.float32)
    m = np.asarray(point_mask, dtype=bool)
    b = x.shape[0]

    qref_info = geom_mod.compute_qref_first20(x, m, fallback_qref=float(qref_fallback_value), cutoff=cutoff)
    qref = qref_info["Qref"].astype(np.float64)
    qref_fb = qref_info["Qref_fallback"].astype(bool)
    qref_cnt = qref_info["Qref_valid_record_count"].astype(np.int64)

    geom, _ = geom_mod.build_geometry(x, m, qref, cutoff=cutoff, block_mode="full")
    ref, _ = geom_mod.build_static_reference(geom, view_mode="clean", cutoff=cutoff)

    q_arr = geom["q"].astype(np.float64)
    u_arr = geom["u"].astype(np.float64)
    v_vis = geom["V_visible"].astype(np.float64)
    vis_mask = geom["visible_v_mask"].astype(bool)
    l_mask = ref["lookup_mask"].astype(bool)
    joint_mask = l_mask & vis_mask
    v_ref_at_pts = _lookup_v_ref_raw(ref["V_ref_raw"], ref["lookup_idx"], ref["lookup_weight"], l_mask)
    dv_rel = np.where(joint_mask, v_vis - v_ref_at_pts, 0.0)

    # Window slices respect cutoff cleanly
    e0, e1 = 0, min(20, cutoff)
    l0, l1 = max(0, cutoff - 20), cutoff

    # Build deterministic column schemas
    r_names: List[str] = []
    v_names: List[str] = []
    m_names: List[str] = []
    s_names: List[str] = ["S_log_Qref_Ah"]
    s_raw_names: List[str] = [
        "Sraw_early_dis_Qspan_Ah_med",
        "Sraw_early_chg_Qspan_Ah_med",
        "Sraw_early_dis_absI_A_med",
        "Sraw_early_chg_absI_A_med",
    ]

    for s in range(2):
        for bname, _, _ in Q_BINS:
            for wtag in ("early", "late", "diff"):
                r_names.extend([
                    f"R_p{s}_{bname}_dVrel_med_{wtag}",
                    f"R_p{s}_{bname}_dVrel_iqr_{wtag}",
                    f"R_p{s}_{bname}_u_med_{wtag}",
                    f"R_p{s}_{bname}_u_iqr_{wtag}",
                ])
                v_names.extend([
                    f"V_p{s}_{bname}_Vabs_med_{wtag}",
                    f"V_p{s}_{bname}_Vabs_iqr_{wtag}",
                ])
            m_names.extend([
                f"M_p{s}_{bname}_valid_early",
                f"M_p{s}_{bname}_valid_late",
                f"M_p{s}_{bname}_valid_diff",
                f"M_p{s}_{bname}_recfrac_early",
                f"M_p{s}_{bname}_recfrac_late",
            ])

    # Add record-level relative spans & integrated_dq to R and their support to M
    for tag in ("S_chg", "S_dis", "int_dq_p0", "int_dq_p1"):
        for wtag in ("early", "late", "diff"):
            r_names.append(f"R_{tag}_med_{wtag}")
        m_names.extend([
            f"M_{tag}_valid_early",
            f"M_{tag}_valid_late",
            f"M_{tag}_valid_diff",
            f"M_{tag}_recfrac_early",
            f"M_{tag}_recfrac_late",
        ])

    # Add per-phase early-20 V_ref_raw medians to V, and global ref/Qref support flags to M
    for s in range(2):
        v_names.append(f"V_p{s}_Vref_raw_med")
        m_names.append(f"M_p{s}_ref_available")
        m_names.append(f"M_p{s}_ref_common_cov")
    m_names.extend(["M_Qref_measured_flag", "M_Qref_valid_rec_frac"])

    R_mat = np.full((b, len(r_names)), np.nan, dtype=np.float64)
    V_mat = np.full((b, len(v_names)), np.nan, dtype=np.float64)
    M_mat = np.zeros((b, len(m_names)), dtype=np.float64)
    S_mat = np.full((b, len(s_names)), np.nan, dtype=np.float64)
    Sraw_mat = np.full((b, len(s_raw_names)), np.nan, dtype=np.float64)

    for bi in range(b):
        # 1. Per-phase, per-q-bin summaries
        r_col = 0
        v_col = 0
        m_col = 0
        for s in range(2):
            q_s = q_arr[bi, :cutoff, s, :]
            jm_s = joint_mask[bi, :cutoff, s, :]
            dv_s = dv_rel[bi, :cutoff, s, :]
            u_s = u_arr[bi, :cutoff, s, :]
            vv_s = v_vis[bi, :cutoff, s, :]
            for _, lo, hi in Q_BINS:
                bm = jm_s & _bin_mask(q_s, lo, hi)
                rec_has = bm.any(axis=-1)  # [cutoff]
                dv_med_k = np.full((cutoff,), np.nan, dtype=np.float64)
                dv_iqr_k = np.full((cutoff,), np.nan, dtype=np.float64)
                u_med_k = np.full((cutoff,), np.nan, dtype=np.float64)
                u_iqr_k = np.full((cutoff,), np.nan, dtype=np.float64)
                vv_med_k = np.full((cutoff,), np.nan, dtype=np.float64)
                vv_iqr_k = np.full((cutoff,), np.nan, dtype=np.float64)
                for k in np.flatnonzero(rec_has):
                    mk = bm[k]
                    dvk = dv_s[k, mk]
                    uk = u_s[k, mk]
                    vvk = vv_s[k, mk]
                    q25_d, q50_d, q75_d = np.percentile(dvk, [25.0, 50.0, 75.0])
                    q25_u, q50_u, q75_u = np.percentile(uk, [25.0, 50.0, 75.0])
                    q25_v, q50_v, q75_v = np.percentile(vvk, [25.0, 50.0, 75.0])
                    dv_med_k[k], dv_iqr_k[k] = q50_d, q75_d - q25_d
                    u_med_k[k], u_iqr_k[k] = q50_u, q75_u - q25_u
                    vv_med_k[k], vv_iqr_k[k] = q50_v, q75_v - q25_v

                e_dvm, e_ok, e_frac = _window_med_and_valid(dv_med_k, rec_has, e0, e1)
                l_dvm, l_ok, l_frac = _window_med_and_valid(dv_med_k, rec_has, l0, l1)
                e_dvi, _, _ = _window_med_and_valid(dv_iqr_k, rec_has, e0, e1)
                l_dvi, _, _ = _window_med_and_valid(dv_iqr_k, rec_has, l0, l1)
                e_um, _, _ = _window_med_and_valid(u_med_k, rec_has, e0, e1)
                l_um, _, _ = _window_med_and_valid(u_med_k, rec_has, l0, l1)
                e_ui, _, _ = _window_med_and_valid(u_iqr_k, rec_has, e0, e1)
                l_ui, _, _ = _window_med_and_valid(u_iqr_k, rec_has, l0, l1)
                e_vm, _, _ = _window_med_and_valid(vv_med_k, rec_has, e0, e1)
                l_vm, _, _ = _window_med_and_valid(vv_med_k, rec_has, l0, l1)
                e_vi, _, _ = _window_med_and_valid(vv_iqr_k, rec_has, e0, e1)
                l_vi, _, _ = _window_med_and_valid(vv_iqr_k, rec_has, l0, l1)

                d_ok = e_ok and l_ok
                R_mat[bi, r_col : r_col + 12] = [
                    e_dvm, e_dvi, e_um, e_ui,
                    l_dvm, l_dvi, l_um, l_ui,
                    (l_dvm - e_dvm) if d_ok else np.nan,
                    (l_dvi - e_dvi) if d_ok else np.nan,
                    (l_um - e_um) if d_ok else np.nan,
                    (l_ui - e_ui) if d_ok else np.nan,
                ]
                r_col += 12
                V_mat[bi, v_col : v_col + 6] = [
                    e_vm, e_vi, l_vm, l_vi,
                    (l_vm - e_vm) if d_ok else np.nan,
                    (l_vi - e_vi) if d_ok else np.nan,
                ]
                v_col += 6
                M_mat[bi, m_col : m_col + 5] = [
                    1.0 if e_ok else 0.0,
                    1.0 if l_ok else 0.0,
                    1.0 if d_ok else 0.0,
                    e_frac,
                    l_frac,
                ]
                m_col += 5

        # 2. Record-level relative spans & integrated_dq
        rec_series = [
            (geom["S_chg"][bi, :cutoff], geom["S_chg_valid"][bi, :cutoff]),
            (geom["S_dis"][bi, :cutoff], geom["S_dis_valid"][bi, :cutoff]),
            (geom["integrated_dq"][bi, :cutoff, 0], geom["integrated_dq_valid"][bi, :cutoff, 0]),
            (geom["integrated_dq"][bi, :cutoff, 1], geom["integrated_dq_valid"][bi, :cutoff, 1]),
        ]
        for arr_k, val_k in rec_series:
            em, eok, efr = _window_med_and_valid(arr_k, val_k, e0, e1)
            lm, lok, lfr = _window_med_and_valid(arr_k, val_k, l0, l1)
            dok = eok and lok
            R_mat[bi, r_col : r_col + 3] = [em, lm, (lm - em) if dok else np.nan]
            r_col += 3
            M_mat[bi, m_col : m_col + 5] = [1.0 if eok else 0.0, 1.0 if lok else 0.0, 1.0 if dok else 0.0, efr, lfr]
            m_col += 5

        # 3. Early-20 V_ref_raw medians + ref support
        for s in range(2):
            cm = ref["ref_common_mask"][bi, s]
            V_mat[bi, v_col] = float(np.median(ref["V_ref_raw"][bi, s, cm].astype(np.float64))) if cm.any() else np.nan
            v_col += 1
            M_mat[bi, m_col] = 1.0 if bool(ref["ref_available"][bi, s]) else 0.0
            M_mat[bi, m_col + 1] = float(cm.mean())
            m_col += 2

        # 4. S block (minimal log(Qref / 1Ah), NaN when fallback) & Qref masks
        M_mat[bi, m_col] = 0.0 if qref_fb[bi] else 1.0
        M_mat[bi, m_col + 1] = float(qref_cnt[bi]) / 20.0
        m_col += 2
        if not qref_fb[bi] and qref[bi] > 0.0:
            S_mat[bi, 0] = float(np.log(qref[bi]))

        # 5. Separate raw absolute I/Q sensitivity block (early-20 valid discharge/charge)
        iq_v = geom["iq_valid"][bi, e0:e1]  # [e1, 2, 150]
        for s_idx, q_col_i, i_col_i in ((1, 0, 2), (0, 1, 3)):
            spans, absi_meds = [], []
            for k in range(e1 - e0):
                mk = iq_v[k, s_idx]
                if int(mk.sum()) >= 2:
                    qv = x[bi, e0 + k, s_idx, mk, 2].astype(np.float64)
                    iv = np.abs(x[bi, e0 + k, s_idx, mk, 1].astype(np.float64))
                    sp = float(qv.max() - qv.min())
                    if sp > 0.0:
                        spans.append(sp)
                    absi_meds.append(float(np.median(iv)))
            if spans:
                Sraw_mat[bi, q_col_i] = float(np.log(np.median(spans)))
            if absi_meds:
                Sraw_mat[bi, i_col_i] = float(np.log1p(np.median(absi_meds)))

    spec = {
        "cutoff": int(cutoff),
        "q_bins": [{"name": n, "lo": (None if np.isneginf(lo) else lo), "hi": (None if np.isposinf(hi) else hi)} for n, lo, hi in Q_BINS],
        "windows": {"early": [e0, e1], "late": [l0, l1]},
        "blocks": {
            "R": {"dim": len(r_names), "columns": r_names},
            "V": {"dim": len(v_names), "columns": v_names},
            "S": {"dim": len(s_names), "columns": s_names},
            "M": {"dim": len(m_names), "columns": m_names},
            "S_raw_sens": {"dim": len(s_raw_names), "columns": s_raw_names},
        },
        "feature_columns_sha256": hashlib.sha256(
            json.dumps({"R": r_names, "V": v_names, "S": s_names, "M": m_names, "S_raw_sens": s_raw_names}, sort_keys=True).encode()
        ).hexdigest(),
    }
    return {
        "R": R_mat,
        "V": V_mat,
        "S": S_mat,
        "M": M_mat,
        "S_raw_sens": Sraw_mat,
        "Qref": qref,
        "Qref_fallback": qref_fb,
        "spec": spec,
    }


def fit_inner_standardizer(X_train: np.ndarray, *, min_finite: int = 10, std_floor: float = 1e-2) -> Tuple[np.ndarray, np.ndarray]:
    """Fit mean/std strictly on finite entries of inner-train with FP32 constant/sparse-column stabilization.

    Columns with fewer than `min_finite` inner-train observations use std=1.0 (centered only);
    columns with `sd < std_floor` floor std at `std_floor` so FP32 rounding noise (e.g. ~1e-7 on
    near-constant bins) cannot amplify held-out deviations by 1e5+. Strictly inner-train only.
    """
    d = X_train.shape[1]
    mean = np.zeros((d,), dtype=np.float64)
    std = np.ones((d,), dtype=np.float64)
    for j in range(d):
        col = X_train[:, j]
        fin = np.isfinite(col)
        n_fin = int(fin.sum())
        if n_fin > 0:
            vals = col[fin]
            mean[j] = float(np.mean(vals))
            if n_fin >= min_finite:
                sd = float(np.std(vals))
                std[j] = max(sd, std_floor) if np.isfinite(sd) else 1.0
            else:
                std[j] = 1.0
    return mean, std


def apply_inner_standardizer(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Standardize finite entries; nonfinite/missing entries become exactly 0.0 (masked explicitly in M)."""
    fin = np.isfinite(X)
    safe = np.where(fin, X, 0.0)
    out = (safe - mean[None, :]) / std[None, :]
    return np.where(fin, out, 0.0)


def run_feature_invariance_qa(
    sample_phys_viq: np.ndarray,
    sample_point_mask: np.ndarray,
    qref_fallback_value: float,
) -> Dict[str, Any]:
    """Section 4.2 Feature QA: (I,Q)->(cI,cQ), V->V+c0, post-cutoff/invalid mask, early20 isolation, inner-scaler isolation."""
    x0 = sample_phys_viq[:16].copy()
    m0 = sample_point_mask[:16].copy()
    base = extract_p2_features(x0, m0, qref_fallback_value=qref_fallback_value, cutoff=100)
    non_fb = ~base["Qref_fallback"]

    def max_fin_diff(a: np.ndarray, b: np.ndarray) -> Tuple[float, bool]:
        fin_a = np.isfinite(a)
        fin_b = np.isfinite(b)
        mask_eq = bool(np.array_equal(fin_a, fin_b))
        both = fin_a & fin_b
        diff = float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0
        return diff, mask_eq

    # 1. Positive (I, Q) scaling by c = 2.5
    c_scale = 2.5
    x_sc = x0.copy()
    x_sc[..., 1] = np.where(m0, x0[..., 1] * c_scale, x0[..., 1])
    x_sc[..., 2] = np.where(m0, x0[..., 2] * c_scale, x0[..., 2])
    res_sc = extract_p2_features(x_sc, m0, qref_fallback_value=qref_fallback_value, cutoff=100)
    r_sc_diff, r_sc_meq = max_fin_diff(base["R"][non_fb], res_sc["R"][non_fb])
    v_sc_diff, v_sc_meq = max_fin_diff(base["V"][non_fb], res_sc["V"][non_fb])
    m_sc_diff, _ = max_fin_diff(base["M"][non_fb], res_sc["M"][non_fb])
    s_sc_delta = float(np.max(np.abs((res_sc["S"][non_fb] - base["S"][non_fb]) - np.log(c_scale))))

    # 2. Constant voltage shift V -> V + 0.5V
    v_shift = 0.5
    x_vs = x0.copy()
    x_vs[..., 0] = np.where(m0, x0[..., 0] + v_shift, x0[..., 0])
    res_vs = extract_p2_features(x_vs, m0, qref_fallback_value=qref_fallback_value, cutoff=100)
    r_vs_diff, r_vs_meq = max_fin_diff(base["R"], res_vs["R"])
    s_vs_diff, s_vs_meq = max_fin_diff(base["S"], res_vs["S"])
    m_vs_diff, _ = max_fin_diff(base["M"], res_vs["M"])
    # Absolute V median columns shift by +0.5; IQR and diff columns stay invariant (0 shift)
    v_med_cols = [i for i, n in enumerate(base["spec"]["blocks"]["V"]["columns"]) if ("_med_early" in n or "_med_late" in n or "_Vref_raw_med" in n)]
    v_med_shift_err, _ = max_fin_diff(res_vs["V"][:, v_med_cols] - base["V"][:, v_med_cols], np.full_like(base["V"][:, v_med_cols], v_shift))

    # 3. Invalid-point perturbation (~point_mask filled with NaN / 1e6)
    x_inv = x0.copy()
    x_inv[~m0] = np.nan
    res_inv = extract_p2_features(x_inv, m0, qref_fallback_value=qref_fallback_value, cutoff=100)
    inv_diff = max(
        max_fin_diff(base["R"], res_inv["R"])[0],
        max_fin_diff(base["V"], res_inv["V"])[0],
        max_fin_diff(base["S"], res_inv["S"])[0],
        max_fin_diff(base["M"], res_inv["M"])[0],
    )

    # 4. Early-20 reference & post-cutoff (K=60) isolation
    base_k60 = extract_p2_features(x0, m0, qref_fallback_value=qref_fallback_value, cutoff=60)
    x_post60 = x0.copy()
    x_post60[:, 60:] = 999.0
    res_post60 = extract_p2_features(x_post60, m0, qref_fallback_value=qref_fallback_value, cutoff=60)
    post60_diff = max(
        max_fin_diff(base_k60["R"], res_post60["R"])[0],
        max_fin_diff(base_k60["V"], res_post60["V"])[0],
        max_fin_diff(base_k60["S"], res_post60["S"])[0],
        max_fin_diff(base_k60["M"], res_post60["M"])[0],
    )
    x_post20 = x0.copy()
    x_post20[:, 20:] = x0[:, 20:] + 3.0
    res_post20 = extract_p2_features(x_post20, m0, qref_fallback_value=qref_fallback_value, cutoff=100)
    early_cols_r = [i for i, n in enumerate(base["spec"]["blocks"]["R"]["columns"]) if n.endswith("_early")]
    early_cols_v = [i for i, n in enumerate(base["spec"]["blocks"]["V"]["columns"]) if (n.endswith("_early") or n.endswith("_Vref_raw_med"))]
    early20_iso_diff = max(
        max_fin_diff(base["R"][:, early_cols_r], res_post20["R"][:, early_cols_r])[0],
        max_fin_diff(base["V"][:, early_cols_v], res_post20["V"][:, early_cols_v])[0],
        max_fin_diff(base["S"], res_post20["S"])[0],
    )

    # 5. Inner-train scaler & fallback isolation (perturbing held-out rows causes 0.0 change in inner-train stats)
    tr_idx = np.arange(0, 12)
    ho_idx = np.arange(12, 16)
    mu1, sd1 = fit_inner_standardizer(base["V"][tr_idx])
    V_pert = base["V"].copy()
    V_pert[ho_idx] = 1e6
    mu2, sd2 = fit_inner_standardizer(V_pert[tr_idx])
    scaler_iso_diff = float(max(np.max(np.abs(mu1 - mu2)), np.max(np.abs(sd1 - sd2))))

    checks = {
        "iq_scale_2p5": {
            "R_max_abs_diff": r_sc_diff,
            "V_max_abs_diff": v_sc_diff,
            "M_max_abs_diff": m_sc_diff,
            "S_shift_vs_log2p5_err": s_sc_delta,
            "masks_equal": bool(r_sc_meq and v_sc_meq),
            "pass": (r_sc_diff < 1e-4) and (v_sc_diff < 1e-4) and (m_sc_diff == 0.0) and (s_sc_delta < 1e-5) and r_sc_meq and v_sc_meq,
        },
        "v_offset_plus_0p5V": {
            "R_max_abs_diff": r_vs_diff,
            "S_max_abs_diff": s_vs_diff,
            "M_max_abs_diff": m_vs_diff,
            "V_med_shift_vs_0p5_err": v_med_shift_err,
            "masks_equal": bool(r_vs_meq and s_vs_meq),
            "pass": (r_vs_diff < 1e-4) and (s_vs_diff == 0.0) and (m_vs_diff == 0.0) and (v_med_shift_err < 1e-4) and r_vs_meq and s_vs_meq,
        },
        "invalid_point_perturbation": {"max_abs_diff": inv_diff, "pass": inv_diff == 0.0},
        "post_cutoff_k60_isolation": {"max_abs_diff": post60_diff, "pass": post60_diff == 0.0},
        "early20_reference_isolation": {"max_abs_diff": early20_iso_diff, "pass": early20_iso_diff == 0.0},
        "inner_train_scaler_isolation": {"max_abs_diff": scaler_iso_diff, "pass": scaler_iso_diff == 0.0},
    }
    return {
        "status": "PASS" if all(v["pass"] for v in checks.values()) else "FAIL",
        "non_fallback_test_cells": int(non_fb.sum()),
        "checks": checks,
    }

"""Read-only P3 failure attribution and physical prior effectiveness audit.

Zero new training, zero parameter updates, zero modifications to certified
historical scores or windows, and zero illegal inference inputs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from scripts.eo_ddssm_final_validation import evaluate_post_seal as eval_mod
from scripts.eo_ddssm_final_validation import p3_data
from scripts.eo_ddssm_p1b import router as r_mod
from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import ROOT, read, sha, write


RESEARCH_DIR = p3_data.RESEARCH_DIR
CACHE_DIR = p3_data.CACHE_DIR
STATIC_CACHE_DIR = p3_data.P3_STATIC_CACHE_DIR
P3_DATA_DIR = p3_data.P3_DATA_DIR
PRED_DIR = eval_mod.PRED_DIR
CALIB_PATH = p3_data.P3_CALIBRATION_PATH

DOMAIN_GROUPS: Dict[str, str] = {
    "RWTH": "LOSING_EXT",
    "CALCE": "LOSING_EXT",
    "Tongji": "LOSING_EXT",
    "UL_PUR": "LOSING_EXT",
    "HUST": "WINNING_EXT",
    "MICH": "WINNING_EXT",
    "MATR": "DEV_EXPOSED",
    "ISU_ILCC": "DEV_EXPOSED",
    "SNL": "NEUTRAL_EXT",
    "Stanford_2": "NEUTRAL_EXT",
}

LOSING_4: Tuple[str, ...] = ("RWTH", "CALCE", "Tongji", "UL_PUR")
WINNING_3: Tuple[str, ...] = ("MATR", "HUST", "MICH")
EXT_8: Tuple[str, ...] = ("CALCE", "HUST", "MICH", "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR")
EXT_7_NO_RWTH: Tuple[str, ...] = ("CALCE", "HUST", "MICH", "SNL", "Stanford_2", "Tongji", "UL_PUR")
DEV_2: Tuple[str, ...] = ("ISU_ILCC", "MATR")

FIVE_MODELS: Tuple[str, ...] = (
    "EO-DDSSM-Route-10",
    "Vanilla-Mamba2-Flow",
    "Mamba3-Direct",
    "Mamba3-Flow",
    "TimeMixerPP-VIQ",
)


def compute_effective_rank_and_corr(x: np.ndarray) -> Dict[str, Any]:
    """Compute off-diagonal correlation summary and PCA effective rank of ``[N, D]``."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 2:
        raise ValueError(f"Expected [N>=3, D>=2], got {arr.shape}")
    centered = arr - arr.mean(axis=0, keepdims=True)
    stds = centered.std(axis=0)
    valid_cols = stds > 1e-12
    d = arr.shape[1]
    if valid_cols.sum() < 2:
        return {
            "mean_abs_offdiag_corr": 0.0,
            "max_abs_offdiag_corr": 0.0,
            "pairs_gt_095": 0,
            "pairs_gt_099": 0,
            "eff_rank_entropy": 1.0,
            "eff_rank_pr": 1.0,
            "var_pc1": 1.0,
            "var_pc12": 1.0,
            "var_pc123": 1.0,
        }
    normed = np.zeros_like(centered)
    normed[:, valid_cols] = centered[:, valid_cols] / stds[valid_cols]
    corr = (normed.T @ normed) / float(arr.shape[0])
    corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
    offdiag = np.abs(corr[~np.eye(d, dtype=bool)])
    iu = np.triu_indices(d, k=1)
    upper = np.abs(corr[iu])

    eigvals = np.linalg.eigvalsh(corr)
    eigvals = np.sort(np.maximum(eigvals, 0.0))[::-1]
    tot = float(eigvals.sum())
    if tot <= 0.0:
        p = np.full((d,), 1.0 / d, dtype=np.float64)
    else:
        p = eigvals / tot
    nz = p[p > 1e-15]
    entropy_rank = float(math.exp(-float(np.sum(nz * np.log(nz)))))
    pr_rank = float(1.0 / float(np.sum(p * p)))
    return {
        "mean_abs_offdiag_corr": float(np.mean(offdiag)),
        "max_abs_offdiag_corr": float(np.max(offdiag)),
        "pairs_gt_095": int(np.sum(upper > 0.95)),
        "pairs_gt_099": int(np.sum(upper > 0.99)),
        "eff_rank_entropy": entropy_rank,
        "eff_rank_pr": pr_rank,
        "var_pc1": float(p[0]),
        "var_pc12": float(p[:2].sum()),
        "var_pc123": float(p[:3].sum()) if d >= 3 else 1.0,
    }


def ols_slope_per_1000(cycles_zero_based: np.ndarray, values: np.ndarray) -> float:
    """Fit 1D OLS slope in units per 1000 cycles; returns nan if < 2 points or degenerate."""
    x = np.asarray(cycles_zero_based, dtype=np.float64) / 1000.0
    y = np.asarray(values, dtype=np.float64)
    if x.size < 2:
        return float("nan")
    dx = x - x.mean()
    denom = float(np.sum(dx * dx))
    if denom <= 1e-18:
        return float("nan")
    return float(np.sum(dx * (y - y.mean())) / denom)


def sigmoid_saturation_rates(ratios: np.ndarray, *, low: float = 0.05, high: float = 0.95) -> Tuple[float, float, float]:
    """Return ``(sat_low_rate, sat_high_rate, sat_total_rate)`` for normalized sigmoid values in ``[0, 1]``."""
    r = np.asarray(ratios, dtype=np.float64)
    lo = float(np.mean(r < low))
    hi = float(np.mean(r > high))
    return lo, hi, float(np.mean((r < low) | (r > high)))


def compute_support_count_reconciliation(
    score_mask: np.ndarray,
    target_encoded: np.ndarray,
    query_records: np.ndarray,
    max_supported_sparse: int,
    max_dense_score: int,
) -> Dict[str, int]:
    """Distinguish dense counts past sparse/dense boundaries vs true sparse QUERY_RECORDS counts."""
    ny = (np.float32(0.8) + np.float32(0.2) * np.asarray(target_encoded, dtype=np.float32)).astype(np.float64)
    base_m = np.asarray(score_mask, dtype=bool) & (np.arange(5000)[None, :] >= 100) & (ny > 0.01)
    out_dense_past_sparse = base_m[:, int(max_supported_sparse) :]
    out_dense_past_dense = base_m[:, int(max_dense_score) :]
    qr = np.asarray(query_records, dtype=np.int64)
    qr_gt = qr[qr > int(max_supported_sparse)]
    out_true_sparse = base_m[:, qr_gt - 1] if qr_gt.size > 0 else np.zeros((base_m.shape[0], 0), dtype=bool)
    return {
        "dense_cells_past_sparse_boundary": int(out_dense_past_sparse.any(axis=1).sum()),
        "dense_points_past_sparse_boundary": int(out_dense_past_sparse.sum()),
        "dense_cells_past_dense_boundary": int(out_dense_past_dense.any(axis=1).sum()),
        "dense_points_past_dense_boundary": int(out_dense_past_dense.sum()),
        "true_sparse_query_coords_past_boundary": int(qr_gt.size),
        "true_sparse_cells_past_sparse_boundary": int(out_true_sparse.any(axis=1).sum()),
        "true_sparse_points_past_sparse_boundary": int(out_true_sparse.sum()),
    }


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.size < 3:
        return 0.0
    da = aa - aa.mean()
    db = bb - bb.mean()
    denom = float(math.sqrt(float(np.sum(da * da)) * float(np.sum(db * db))))
    if denom <= 1e-18:
        return 0.0
    return float(np.sum(da * db) / denom)


def _linear_r2(X: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(X, dtype=np.float64)
    t = np.asarray(y, dtype=np.float64)
    if x.shape[0] < 10:
        return 0.0
    xd = x - x.mean(axis=0, keepdims=True)
    td = t - t.mean()
    ss_tot = float(np.sum(td * td))
    if ss_tot <= 1e-18:
        return 0.0
    # Regularized normal equations prevent conditioning issues on near-collinear modes.
    xtx = xd.T @ xd + 1e-8 * np.eye(xd.shape[1], dtype=np.float64)
    beta = np.linalg.solve(xtx, xd.T @ td)
    res = td - xd @ beta
    return float(1.0 - float(np.sum(res * res)) / ss_tot)


def _load_role_and_cache(domain: str, role: str) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    pack_path = P3_DATA_DIR / domain / f"{role}.npz"
    if role == "test":
        sc_path = STATIC_CACHE_DIR / f"{domain}_test_clean.npz"
    elif role == "val":
        sc_path = STATIC_CACHE_DIR / f"{domain}_val_clean.npz"
    elif role == "train":
        sc_path = STATIC_CACHE_DIR / f"{domain}_train_masked.npz"
    else:
        raise ValueError(f"Unsupported role {role!r}")
    with np.load(pack_path, allow_pickle=False) as zp:
        pack = {k: zp[k] for k in zp.files}
    with np.load(sc_path, allow_pickle=False) as zs:
        cache = {k: zs[k] for k in zs.files}
    return pack, cache


def _summarize_input_row(
    label: str,
    scope: str,
    domain_group: str,
    pack: Mapping[str, np.ndarray],
    cache: Mapping[str, np.ndarray],
) -> Dict[str, Any]:
    qref = np.asarray(cache["Qref"], dtype=np.float64)
    qref_fb = np.asarray(cache["Qref_fallback"], dtype=bool)
    iq = np.asarray(cache["iq_valid"], dtype=bool)
    edg = np.asarray(cache["edge_valid"], dtype=bool)
    lkp = np.asarray(cache["lookup_mask"], dtype=bool)
    fbm = np.asarray(cache["feedback_mask"], dtype=bool)
    ovm = np.asarray(cache["orig_v_valid"], dtype=bool)
    ref_avail = np.asarray(cache["ref_available"], dtype=bool)
    ref_cm = np.asarray(cache["ref_common_mask"], dtype=bool)
    cal_m = np.asarray(cache["calib_mask"], dtype=bool)
    cal_vn = np.asarray(cache["calib_V_norm"], dtype=np.float64)
    sd = np.asarray(cache["S_dis"], dtype=np.float64)
    sdv = np.asarray(cache["S_dis_valid"], dtype=bool)
    sc = np.asarray(cache["S_chg"], dtype=np.float64)
    scv = np.asarray(cache["S_chg_valid"], dtype=bool)
    idq = np.asarray(cache["integrated_dq"], dtype=np.float64)
    idqv = np.asarray(cache["integrated_dq_valid"], dtype=bool)

    sd_nan = np.where(sdv, sd, np.nan)
    sc_nan = np.where(scv, sc, np.nan)
    sd_1_20 = np.nanmedian(sd_nan[:, :20], axis=1)
    sd_81_100 = np.nanmedian(sd_nan[:, 80:100], axis=1)
    sd_1_20_std = np.nanstd(sd_nan[:, :20], axis=1)
    sd_1_5 = np.nanmedian(sd_nan[:, :5], axis=1)
    sd_16_20 = np.nanmedian(sd_nan[:, 15:20], axis=1)
    sd_drift_20 = sd_16_20 - sd_1_5
    sd_drop_100 = sd_81_100 - sd_1_20
    sc_1_20 = np.nanmedian(sc_nan[:, :20], axis=1)
    sc_81_100 = np.nanmedian(sc_nan[:, 80:100], axis=1)
    sc_drop_100 = sc_81_100 - sc_1_20

    # Per-cell edge/lookup/current/voltage statistics
    n = int(qref.shape[0])
    edg_rates, lkp_rates, broken_rates, dt_meds, u_p90s, u_chg_p90s, u_dis_p90s = [], [], [], [], [], [], []
    v_p05s, v_p95s, v_chg_spans, v_dis_spans, vref_devs = [], [], [], [], []
    v_tar = np.asarray(cache["V_target"], dtype=np.float64)
    u_arr = np.asarray(cache["u"], dtype=np.float64)
    dt_arr = np.asarray(cache["dt_h"], dtype=np.float64)
    u_lkp = np.asarray(cache["U_lookup"], dtype=np.float64) if "U_lookup" in cache else None

    for i in range(n):
        iq_i = iq[i]
        iq_cnt = max(int(iq_i.sum()), 1)
        # Excluding index j=0 (segment start by construction), check breaks strictly on valid IQ points.
        edg_rates.append(float(edg[i][iq_i].sum() / iq_cnt))
        broken_rates.append(1.0 - float(edg[i][iq_i].sum() / iq_cnt))
        lkp_rates.append(float(lkp[i][iq_i].sum() / iq_cnt))
        ev_i = edg[i]
        if ev_i.any():
            dt_meds.append(float(np.median(dt_arr[i][ev_i])))
        if iq_i.any():
            u_p90s.append(float(np.percentile(np.abs(u_arr[i][iq_i]), 90)))
        if iq[i, :, 0].any():
            u_chg_p90s.append(float(np.percentile(np.abs(u_arr[i, :, 0][iq[i, :, 0]]), 90)))
        if iq[i, :, 1].any():
            u_dis_p90s.append(float(np.percentile(np.abs(u_arr[i, :, 1][iq[i, :, 1]]), 90)))
        om = ovm[i]
        if om.any():
            vv = v_tar[i][om]
            v_p05s.append(float(np.percentile(vv, 5)))
            v_p95s.append(float(np.percentile(vv, 95)))
        if ovm[i, :, 0].any():
            vc = v_tar[i, :, 0][ovm[i, :, 0]]
            v_chg_spans.append(float(np.percentile(vc, 95) - np.percentile(vc, 5)))
        if ovm[i, :, 1].any():
            vd = v_tar[i, :, 1][ovm[i, :, 1]]
            v_dis_spans.append(float(np.percentile(vd, 95) - np.percentile(vd, 5)))

    # Reference curve deviations computed from visible V and dynamic U_ref via numpy linear lookup
    u_ref_raw = np.asarray(cache["u_ref_raw"], dtype=np.float64)
    v_ref_raw = np.asarray(cache["V_ref_raw"], dtype=np.float64)
    lidx = np.asarray(cache["lookup_idx"], dtype=np.int64)
    lw = np.asarray(cache["lookup_weight"], dtype=np.float64)
    v_vis = np.asarray(cache["V_visible"], dtype=np.float64)
    for i in range(n):
        diffs_i = []
        for s in (0, 1):
            lm_s = fbm[i, :, s]
            if not lm_s.any():
                continue
            v_s = v_vis[i, :, s][lm_s]
            i0 = lidx[i, :, s, :, 0][lm_s]
            i1 = lidx[i, :, s, :, 1][lm_s]
            w0 = lw[i, :, s, :, 0][lm_s]
            w1 = lw[i, :, s, :, 1][lm_s]
            v_ref_pts = v_ref_raw[i, s, i0] * w0 + v_ref_raw[i, s, i1] * w1
            diffs_i.append(np.abs(v_s - v_ref_pts))
        if diffs_i:
            vref_devs.append(float(np.mean(np.concatenate(diffs_i))))

    idq_dis_ratio = np.nanmean(np.where(idqv[:, :, 1] & sdv, idq[:, :, 1] / np.maximum(sd, 1e-6), np.nan), axis=1)

    anc_valid = (pack["anchor_capacity_state"] == 1) & np.isfinite(pack["anchor_label_encoded"])
    true_soh_100 = (np.float32(0.8) + np.float32(0.2) * pack["anchor_label_encoded"][anc_valid].astype(np.float32)).astype(np.float64)
    gap_sd100 = float(np.nanmean(sd_81_100[anc_valid] - true_soh_100)) if anc_valid.any() else float("nan")

    row: Dict[str, Any] = {
        "domain_or_split": label,
        "scope": scope,
        "domain_group": domain_group,
        "cells": n,
        "Qref_mean": float(np.mean(qref)),
        "Qref_median": float(np.median(qref)),
        "Qref_p10": float(np.percentile(qref, 10)),
        "Qref_p90": float(np.percentile(qref, 90)),
        "Qref_fallback_rate": float(np.mean(qref_fb)),
        "S_dis_1_20_median": float(np.nanmedian(sd_1_20)),
        "S_dis_81_100_median": float(np.nanmedian(sd_81_100)),
        "S_dis_drop_100_mean": float(np.nanmean(sd_drop_100)),
        "S_dis_1_20_std_mean": float(np.nanmean(sd_1_20_std)),
        "S_dis_1_20_drift_mean": float(np.nanmean(sd_drift_20)),
        "S_chg_drop_100_mean": float(np.nanmean(sc_drop_100)),
        "integrated_dq_dis_ratio": float(np.nanmean(idq_dis_ratio)),
        "diagnostic_true_SOH_at_100_mean": float(np.mean(true_soh_100)) if true_soh_100.size else float("nan"),
        "diagnostic_gap_Sdis100_minus_trueSOH100": gap_sd100,
        "V_p05_mean": float(np.mean(v_p05s)),
        "V_p95_mean": float(np.mean(v_p95s)),
        "V_span_p95_p05_mean": float(np.mean(np.array(v_p95s) - np.array(v_p05s))),
        "V_chg_span_mean": float(np.mean(v_chg_spans)),
        "V_dis_span_mean": float(np.mean(v_dis_spans)),
        "ref_available_rate": float(np.mean(ref_avail)),
        "ref_common_mask_cov": float(np.mean(ref_cm)),
        "lookup_support_rate": float(np.mean(lkp_rates)),
        "V_ref_abs_dev_mean": float(np.mean(vref_devs)) if vref_devs else float("nan"),
        "calib_V_norm_mean": float(np.mean(cal_vn[cal_m])) if cal_m.any() else float("nan"),
        "calib_V_norm_std": float(np.std(cal_vn[cal_m])) if cal_m.any() else float("nan"),
        "calib_mask_cov": float(np.mean(cal_m)),
        "u_abs_mean": float(np.mean(np.abs(u_arr[iq]))) if iq.any() else 0.0,
        "u_abs_p90_cell_mean": float(np.mean(u_p90s)),
        "u_chg_p90_cell_mean": float(np.mean(u_chg_p90s)),
        "u_dis_p90_cell_mean": float(np.mean(u_dis_p90s)),
        "raw_I_abs_p90_mean_A": float(np.mean(np.array(u_p90s) * qref)),
        "dt_h_median_cell_mean": float(np.mean(dt_meds)),
        "iq_valid_rate": float(np.mean(iq)),
        "orig_v_valid_rate": float(np.mean(ovm)),
        "feedback_mask_rate": float(np.mean(fbm[iq])) if iq.any() else 0.0,
        "edge_valid_rate": float(np.mean(edg_rates)),
        "broken_edge_rate": float(np.mean(broken_rates)),
    }
    return row


@torch.no_grad()
def _run_model_diagnostics(
    ckpt_path: Path,
    cal: Mapping[str, Any],
    seed: int,
    learnable_spectrum: bool,
    cache: Mapping[str, np.ndarray],
    device: torch.device,
) -> Dict[str, Any]:
    t_r3.configure_fp32_precision(device)
    model = r_mod.P1BAsymmetricModel(
        "Route-10", cal, seed=seed, learnable_spectrum=learnable_spectrum
    ).to(device=device, dtype=torch.float32)
    saved = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.core.load_state_dict(saved["model"], strict=True)
    model.eval()

    n = int(cache["q"].shape[0])
    taus, r_vals, g_vals = [], [], []
    a0s, a1s, h0s, h1s = [], [], [], []
    z_open_iq, z_closed_iq, dz_fb = [], [], []
    z_open_norms, dz_norms, e_tot_norms, e_dqs = [], [], [], []
    inn_fb, inn_norm_fb, v_res_open_iq, v_res_ir_iq, c_zopen_iq, c_zclosed_iq, u_iq = [], [], [], [], [], [], []
    c_params = None
    gamma_vals = None

    for s in range(0, n, t_r3.MICROBATCH):
        e = min(s + t_r3.MICROBATCH, n)
        fwd_in = m_r3.extract_arm_forward_inputs(cache, "M10", slice(s, e), cutoff=100, device=device)
        out = model(fwd_in, cutoff=100, return_diagnostics=True)
        obs = out["obs_out"]
        iq = fwd_in["iq_valid"]
        fb = obs["dynamic_feedback_mask"]
        ev = obs["E_valid"]

        taus.append(obs["tau"].cpu().numpy())
        r_vals.append(obs["R"].cpu().numpy())
        g_vals.append(obs["G"].cpu().numpy())
        if gamma_vals is None:
            gamma_vals = obs["gamma"].cpu().numpy().astype(np.float64)
            c_params = obs["C"].cpu().numpy()[0]  # [2, 5] share normalized? Wait C varies by B!
        C_b = obs["C"]  # [B, 2, 5]
        R_b = obs["R"]  # [B, 2]
        cz_open = (obs["z_open"] * C_b[:, None, :, None, :]).sum(dim=-1)
        cz_closed = (obs["z_closed"] * C_b[:, None, :, None, :]).sum(dim=-1)
        ir_b = R_b[:, None, :, None] * fwd_in["u"]
        v_minus_ulookup = fwd_in["V_visible"] - obs["U_lookup"]
        v_minus_base = v_minus_ulookup - ir_b

        m_v_iq = fb  # places where both V_visible and U_lookup exist and edge/lookup are legal!
        z_open_iq.append(obs["z_open"][iq].cpu().numpy())
        z_closed_iq.append(obs["z_closed"][iq].cpu().numpy())
        u_iq.append(fwd_in["u"][iq].cpu().numpy())
        if fb.any():
            dz_fb.append(obs["delta_z"][fb].cpu().numpy())
            inn_fb.append(obs["innovation"][fb].cpu().numpy())
            inn_norm_fb.append(obs["innovation_norm"][fb].cpu().numpy())
            v_res_open_iq.append(v_minus_ulookup[m_v_iq].cpu().numpy())
            v_res_ir_iq.append(v_minus_base[m_v_iq].cpu().numpy())
            c_zopen_iq.append(cz_open[m_v_iq].cpu().numpy())
            c_zclosed_iq.append(cz_closed[m_v_iq].cpu().numpy())

        # Per-cell summary norms
        z_o = obs["z_open"]
        d_z = obs["delta_z"]
        zo_l2 = torch.linalg.vector_norm(z_o, dim=-1)
        dz_l2 = torch.linalg.vector_norm(d_z, dim=-1)
        for bi in range(e - s):
            z_open_norms.append(float(zo_l2[bi][iq[bi]].mean().item()) if iq[bi].any() else 0.0)
            dz_norms.append(float(dz_l2[bi][fb[bi]].mean().item()) if fb[bi].any() else 0.0)
            et = torch.linalg.vector_norm(obs["E_total"][bi], dim=-1)
            e_tot_norms.append(float(et[ev[bi]].mean().item()) if ev[bi].any() else 0.0)
            e_dqs.append(float(obs["exposure_dq"][bi][ev[bi]].mean().item()) if ev[bi].any() else 0.0)

        a0s.append(out["a0"].cpu().numpy())
        a1s.append(out["a1"].cpu().numpy())
        h0s.append(out["H0"].cpu().numpy())
        h1s.append(out["H1"].cpu().numpy())

    mu_t, r_spec_t = model.core.intra_encoder.observer.spectrum_mu_and_r(dtype=torch.float32, device=torch.device("cpu"))
    assert gamma_vals is not None
    return {
        "tau": np.concatenate(taus, axis=0).astype(np.float64),
        "R": np.concatenate(r_vals, axis=0).astype(np.float64),
        "G": np.concatenate(g_vals, axis=0).astype(np.float64),
        "gamma": gamma_vals,
        "mu": mu_t.numpy().astype(np.float64),
        "r_spec": r_spec_t.numpy().astype(np.float64),
        "a0_enc": np.concatenate(a0s, axis=0).astype(np.float64),
        "a1_enc": np.concatenate(a1s, axis=0).astype(np.float64),
        "H0": np.concatenate(h0s, axis=0).astype(np.float64),
        "H1": np.concatenate(h1s, axis=0).astype(np.float64),
        "z_open_iq": np.concatenate(z_open_iq, axis=0).astype(np.float64),
        "z_closed_iq": np.concatenate(z_closed_iq, axis=0).astype(np.float64),
        "dz_fb": np.concatenate(dz_fb, axis=0).astype(np.float64) if dz_fb else np.zeros((0, 5)),
        "u_iq": np.concatenate(u_iq, axis=0).astype(np.float64),
        "inn_fb": np.concatenate(inn_fb, axis=0).astype(np.float64) if inn_fb else np.zeros((0,)),
        "inn_norm_fb": np.concatenate(inn_norm_fb, axis=0).astype(np.float64) if inn_norm_fb else np.zeros((0,)),
        "v_res_open": np.concatenate(v_res_open_iq, axis=0).astype(np.float64) if v_res_open_iq else np.zeros((0,)),
        "v_res_ir": np.concatenate(v_res_ir_iq, axis=0).astype(np.float64) if v_res_ir_iq else np.zeros((0,)),
        "c_zopen": np.concatenate(c_zopen_iq, axis=0).astype(np.float64) if c_zopen_iq else np.zeros((0,)),
        "c_zclosed": np.concatenate(c_zclosed_iq, axis=0).astype(np.float64) if c_zclosed_iq else np.zeros((0,)),
        "z_open_cell_norms": np.asarray(z_open_norms, dtype=np.float64),
        "dz_cell_norms": np.asarray(dz_norms, dtype=np.float64),
        "E_total_cell_norms": np.asarray(e_tot_norms, dtype=np.float64),
        "E_dq_cell_means": np.asarray(e_dqs, dtype=np.float64),
        "model": model,
    }


def _compute_decomposition_and_slopes(
    preds_dense_enc: np.ndarray,
    a_hat_enc: np.ndarray,
    target_encoded: np.ndarray,
    score_mask: np.ndarray,
    anchor_label_encoded: np.ndarray,
    anchor_capacity_state: np.ndarray,
    scorer: Any,
    windows: Sequence[str],
) -> Tuple[Dict[str, Dict[str, Any]], float]:
    native_p = (np.float32(0.8) + np.float32(0.2) * np.asarray(preds_dense_enc, dtype=np.float32)).astype(np.float64)
    native_y = (np.float32(0.8) + np.float32(0.2) * np.asarray(target_encoded, dtype=np.float32)).astype(np.float64)
    a_hat = (np.float32(0.8) + np.float32(0.2) * np.asarray(a_hat_enc, dtype=np.float32)).astype(np.float64)
    a_true = (np.float32(0.8) + np.float32(0.2) * np.asarray(anchor_label_encoded, dtype=np.float32)).astype(np.float64)

    base_mask = np.asarray(score_mask, dtype=bool) & (np.arange(5000)[None, :] >= 100) & (native_y > 0.01)
    anchor_valid = (np.asarray(anchor_capacity_state) == 1) & np.isfinite(a_true) & (a_true > 0.01)

    max_id_gap = 0.0
    out: Dict[str, Dict[str, Any]] = {}
    for w in windows:
        left, right = scorer.WINDOWS[w]
        ww = base_mask.copy()
        if left > 1:
            ww[:, : left - 1] = False
        if right < 5000:
            ww[:, right:] = False

        cell_rows = []
        all_mapes = []
        pred_slopes, true_slopes = [], []
        for i in range(len(native_y)):
            valid = ww[i]
            if not valid.any():
                continue
            y = native_y[i, valid]
            yhat = native_p[i, valid]
            e = yhat - y
            all_mapes.append(float(100.0 * np.mean(np.abs(e) / y)))
            idx = np.flatnonzero(valid)
            ps = ols_slope_per_1000(idx, yhat)
            ts = ols_slope_per_1000(idx, y)
            if math.isfinite(ps) and math.isfinite(ts):
                pred_slopes.append(ps)
                true_slopes.append(ts)

            if not anchor_valid[i]:
                continue
            mse = float(np.mean(e * e))
            bias = float(np.mean(e))
            a = float(a_true[i])
            ah = float(a_hat[i])
            e_a = ah - a
            e_d = (yhat - ah) - (y - a)
            c_bias = float(np.mean(e_d))
            c_mse = float(np.mean(e_d * e_d))
            a_mse = float(e_a * e_a)
            cross = float(2.0 * e_a * c_bias)
            max_id_gap = max(max_id_gap, abs(mse - (a_mse + c_mse + cross)))
            cell_rows.append(
                {
                    "points": int(valid.sum()),
                    "MAPE": float(100.0 * np.mean(np.abs(e) / y)),
                    "MAE": float(np.mean(np.abs(e))),
                    "RMSE": float(math.sqrt(mse)),
                    "signed_bias": bias,
                    "traj_MSE": mse,
                    "anchor_MAE": float(abs(e_a)),
                    "anchor_bias": float(e_a),
                    "anchor_MSE": a_mse,
                    "change_MAE": float(np.mean(np.abs(e_d))),
                    "change_bias": c_bias,
                    "change_MSE": c_mse,
                    "cross_term": cross,
                    "oracle_true_anchor_MAE": float(np.mean(np.abs(e_d))),
                    "pred_slope": ps,
                    "true_slope": ts,
                    "slope_bias": ps - ts if (math.isfinite(ps) and math.isfinite(ts)) else float("nan"),
                }
            )

        if not cell_rows:
            out[w] = {
                "cells_total_window": len(all_mapes),
                "MAPE_all_cells": float(np.mean(all_mapes)) if all_mapes else float("nan"),
                "cells_paired": 0,
                "points": 0,
            }
            continue
        ps_arr = np.asarray([r["pred_slope"] for r in cell_rows], dtype=np.float64)
        sb_arr = np.asarray([r["slope_bias"] for r in cell_rows], dtype=np.float64)
        ts_arr = np.asarray([r["true_slope"] for r in cell_rows], dtype=np.float64)
        mp_arr = np.asarray([r["MAPE"] for r in cell_rows], dtype=np.float64)
        neg_cnt = sum(1 for r in cell_rows if r["cross_term"] < 0.0)
        out[w] = {
            "cells_total_window": len(all_mapes),
            "MAPE_all_cells": float(np.mean(all_mapes)),
            "cells_paired": len(cell_rows),
            "points": int(sum(r["points"] for r in cell_rows)),
            "MAPE": float(np.mean(mp_arr)),
            "MAE": float(np.mean([r["MAE"] for r in cell_rows])),
            "RMSE": float(np.mean([r["RMSE"] for r in cell_rows])),
            "signed_bias": float(np.mean([r["signed_bias"] for r in cell_rows])),
            "traj_MSE": float(np.mean([r["traj_MSE"] for r in cell_rows])),
            "anchor_MAE": float(np.mean([r["anchor_MAE"] for r in cell_rows])),
            "anchor_bias": float(np.mean([r["anchor_bias"] for r in cell_rows])),
            "anchor_MSE": float(np.mean([r["anchor_MSE"] for r in cell_rows])),
            "change_MAE": float(np.mean([r["change_MAE"] for r in cell_rows])),
            "change_bias": float(np.mean([r["change_bias"] for r in cell_rows])),
            "change_MSE": float(np.mean([r["change_MSE"] for r in cell_rows])),
            "cross_term": float(np.mean([r["cross_term"] for r in cell_rows])),
            "neg_cross_cells": int(neg_cnt),
            "neg_cross_frac": float(neg_cnt / len(cell_rows)),
            "oracle_true_anchor_MAE": float(np.mean([r["oracle_true_anchor_MAE"] for r in cell_rows])),
            "pred_slope_per_1000": float(np.nanmean(ps_arr)),
            "true_slope_per_1000": float(np.nanmean(ts_arr)),
            "slope_bias_per_1000": float(np.nanmean(sb_arr)),
            "frac_pred_upward_slope": float(np.nanmean(ps_arr > 0.0)),
            "cell_MAPE_p10": float(np.percentile(mp_arr, 10)),
            "cell_MAPE_p50": float(np.percentile(mp_arr, 50)),
            "cell_MAPE_p90": float(np.percentile(mp_arr, 90)),
            "mse_identity_max_gap": max_id_gap,
        }
    return out, max_id_gap


def run_diagnosis(device_name: str, baseline_manifest: Path) -> Dict[str, Any]:
    seal = p3_data.verify_joint_source_seal()
    cal_doc = read(CALIB_PATH)["folds"]
    scorer = t_r3.load_certified_scorer()
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")

    # --- 1. Section 1: Audit source support sparse vs dense reconciliation & verify baseline manifest ---
    with (RESEARCH_DIR / "P3_SOURCE_SUPPORT_AUDIT.csv").open("r", encoding="utf-8-sig", newline="") as f:
        sup_rows = list(csv.DictReader(f))
    max_sq = {r["fold"]: int(r["source_train_max_supported_query"]) for r in sup_rows}
    max_dn = {r["fold"]: int(r["source_train_max_dense_score_cycle"]) for r in sup_rows}

    isu_pack, _ = _load_role_and_cache("ISU_ILCC", "test")
    isu_recon = compute_support_count_reconciliation(
        isu_pack["score_mask"],
        isu_pack["target_encoded"],
        isu_pack["query_records"],
        max_sq["ISU_ILCC"],
        max_dn["ISU_ILCC"],
    )

    manifest = read(baseline_manifest)
    models_by_name = {(m.get("model") or m.get("name")): m for m in manifest["models"]}
    auth_path = p3_data.WORKSPACE_ROOT / "PCSA" / "research" / "mamba3_direct_10lodo_v1" / "comparison" / "final_validated" / "ARRAY_REPLAY_AUTHENTICATION.json"
    auth_doc = read(auth_path)
    auth_shas = {(a["model"], a["fold"], int(a["seed"])): a["archive_sha256"] for a in auth_doc["arrays"]}

    with (RESEARCH_DIR / "P3_BASELINE_COMPARISON.csv").open("r", encoding="utf-8-sig", newline="") as f:
        base_cmp_rows = {r["Model"].replace(" (time_batched_v2)", ""): r for r in csv.DictReader(f)}

    # --- 2. Section 2 + Supplement 1: 10-domain Input Distribution & Observer Diagnostics ---
    input_rows: List[Dict[str, Any]] = []
    obs_rows: List[Dict[str, Any]] = []
    domain_diag_cache: Dict[str, Dict[str, Any]] = {}
    domain_pack_cache: Dict[str, Dict[str, np.ndarray]] = {}
    srcval_centroids: Dict[str, Tuple[np.ndarray, np.ndarray, float, float]] = {}

    # Compute source-val diagnostics first for every fold (used by both Section 2 OOD and Section 5).
    prior_rows: List[Dict[str, Any]] = []
    for uname, uinfo in sorted(seal["units"].items()):
        fold = str(uinfo["fold"])
        seed = int(uinfo["seed"])
        learnable = bool(uinfo["learnable_spectrum"])
        ckpt_path, _ = eval_mod._resolve_checkpoint(uinfo)
        v_pack, v_cache = _load_role_and_cache(fold, "val")
        v_diag = _run_model_diagnostics(ckpt_path, cal_doc[fold], seed, learnable, v_cache, device)

        if seed == 2024 and not learnable:
            h0_c = v_diag["H0"].mean(axis=0)
            h1_c = v_diag["H1"].mean(axis=0)
            h0_r = float(np.mean(np.linalg.norm(v_diag["H0"] - h0_c[None, :], axis=1)))
            h1_r = float(np.mean(np.linalg.norm(v_diag["H1"] - h1_c[None, :], axis=1)))
            srcval_centroids[fold] = (h0_c, h1_c, h0_r, h1_r)

        # Physical prior diagnostics on legal source-val inputs (Section 5)
        tau = v_diag["tau"]
        r_spec = v_diag["r_spec"]
        mu = v_diag["mu"]
        cal_f = cal_doc[fold]
        sig_tau = (np.log(tau) - math.log(float(cal_f["tau_min_h"]))) / (math.log(float(cal_f["tau_max_h"])) - math.log(float(cal_f["tau_min_h"])))
        sig_rc = v_diag["R"][:, 0] / float(cal_f["phases"]["phase0"]["R_max_Vh"])
        sig_rd = v_diag["R"][:, 1] / float(cal_f["phases"]["phase1"]["R_max_Vh"])
        sig_gc = v_diag["G"][:, 0] / float(cal_f["phases"]["phase0"]["G_max_V"])
        sig_gd = v_diag["G"][:, 1] / float(cal_f["phases"]["phase1"]["G_max_V"])
        _, _, tau_sat = sigmoid_saturation_rates(sig_tau)
        _, _, rc_sat = sigmoid_saturation_rates(sig_rc)
        _, _, rd_sat = sigmoid_saturation_rates(sig_rd)
        _, _, gc_sat = sigmoid_saturation_rates(sig_gc)
        _, _, gd_sat = sigmoid_saturation_rates(sig_gd)

        zo_stat = compute_effective_rank_and_corr(v_diag["z_open_iq"])
        zc_stat = compute_effective_rank_and_corr(v_diag["z_closed_iq"])
        dz_stat = compute_effective_rank_and_corr(v_diag["dz_fb"])

        tau_eff = tau[:, None] / r_spec[None, :]  # [N, 5] in hours
        prow: Dict[str, Any] = {
            "unit": uname,
            "experiment": str(uinfo["experiment"]),
            "fold": fold,
            "arm": str(uinfo["arm_label"]),
            "seed": seed,
            "learnable_spectrum": learnable,
            "val_cells": int(len(tau)),
            "tau_mean_h": float(np.mean(tau)),
            "tau_cv": float(np.std(tau) / max(float(np.mean(tau)), 1e-12)),
            "tau_iqr_h": float(np.percentile(tau, 75) - np.percentile(tau, 25)),
            "tau_sat_total": tau_sat,
            "R_chg_cv": float(np.std(v_diag["R"][:, 0]) / max(float(np.mean(v_diag["R"][:, 0])), 1e-12)),
            "R_dis_cv": float(np.std(v_diag["R"][:, 1]) / max(float(np.mean(v_diag["R"][:, 1])), 1e-12)),
            "G_chg_cv": float(np.std(v_diag["G"][:, 0]) / max(float(np.mean(v_diag["G"][:, 0])), 1e-12)),
            "G_dis_cv": float(np.std(v_diag["G"][:, 1]) / max(float(np.mean(v_diag["G"][:, 1])), 1e-12)),
            "R_sat_max_phase": max(rc_sat, rd_sat),
            "G_sat_max_phase": max(gc_sat, gd_sat),
            "z_open_mean_abs_offdiag_corr": zo_stat["mean_abs_offdiag_corr"],
            "z_open_max_abs_offdiag_corr": zo_stat["max_abs_offdiag_corr"],
            "z_open_pairs_gt_095": zo_stat["pairs_gt_095"],
            "z_open_pairs_gt_099": zo_stat["pairs_gt_099"],
            "z_open_eff_rank_entropy": zo_stat["eff_rank_entropy"],
            "z_open_eff_rank_pr": zo_stat["eff_rank_pr"],
            "z_open_var_pc1": zo_stat["var_pc1"],
            "z_open_var_pc12": zo_stat["var_pc12"],
            "z_closed_eff_rank_entropy": zc_stat["eff_rank_entropy"],
            "z_closed_var_pc1": zc_stat["var_pc1"],
            "dz_eff_rank_entropy": dz_stat["eff_rank_entropy"],
            "dz_var_pc1": dz_stat["var_pc1"],
            "corr_Czopen_V_minus_U": _safe_corr(v_diag["c_zopen"], v_diag["v_res_open"]),
            "corr_Czclosed_V_minus_U": _safe_corr(v_diag["c_zclosed"], v_diag["v_res_open"]),
            "r2_zopen_to_V_minus_U": _linear_r2(v_diag["z_open_iq"][: len(v_diag["v_res_open"])] if False else v_diag["z_open_iq"], np.zeros(len(v_diag["z_open_iq"]))),  # replaced below
            "corr_Czopen_V_minus_U_minus_IR": _safe_corr(v_diag["c_zopen"], v_diag["v_res_ir"]),
            "corr_Czclosed_V_minus_U_minus_IR": _safe_corr(v_diag["c_zclosed"], v_diag["v_res_ir"]),
            "corr_abs_inn_vs_abs_dz": _safe_corr(np.abs(v_diag["inn_fb"]), np.linalg.norm(v_diag["dz_fb"], axis=1)),
            "corr_zopen_norm_vs_abs_u": _safe_corr(np.linalg.norm(v_diag["z_open_iq"], axis=1), np.abs(v_diag["u_iq"])),
            "physical_state_identifiability_proven": False,
        }
        # Recompute R2 strictly on matched valid feedback_mask slice where v_res_open & z_open coexist cleanly!
        zo_fb, zc_fb = [], []
        n_v = int(v_cache["q"].shape[0])
        model_v = v_diag["model"]
        with torch.no_grad():
            for s0 in range(0, n_v, t_r3.MICROBATCH):
                e0 = min(s0 + t_r3.MICROBATCH, n_v)
                fi = m_r3.extract_arm_forward_inputs(v_cache, "M10", slice(s0, e0), cutoff=100, device=device)
                oo = model_v.core.intra_encoder.observer(fi)
                fm = oo["dynamic_feedback_mask"]
                if fm.any():
                    zo_fb.append(oo["z_open"][fm].cpu().numpy())
                    zc_fb.append(oo["z_closed"][fm].cpu().numpy())
        zo_fb_arr = np.concatenate(zo_fb, axis=0).astype(np.float64)
        zc_fb_arr = np.concatenate(zc_fb, axis=0).astype(np.float64)
        prow["r2_zopen_to_V_minus_U"] = _linear_r2(zo_fb_arr, v_diag["v_res_open"])
        prow["r2_zclosed_to_V_minus_U"] = _linear_r2(zc_fb_arr, v_diag["v_res_open"])
        prow["r2_zopen_to_V_minus_U_minus_IR"] = _linear_r2(zo_fb_arr, v_diag["v_res_ir"])
        prow["r2_zclosed_to_V_minus_U_minus_IR"] = _linear_r2(zc_fb_arr, v_diag["v_res_ir"])
        for m in range(5):
            prow[f"mu_{m}"] = float(mu[m])
            prow[f"r_{m}"] = float(r_spec[m])
            prow[f"tau_eff_m{m}_mean_h"] = float(np.mean(tau_eff[:, m]))
            prow[f"tau_eff_m{m}_p10_h"] = float(np.percentile(tau_eff[:, m], 10))
            prow[f"tau_eff_m{m}_p90_h"] = float(np.percentile(tau_eff[:, m], 90))
        prior_rows.append(prow)

        if fold == "RWTH" and seed == 2024 and not learnable:
            rwth_val_pack, rwth_val_cache, rwth_val_diag = v_pack, v_cache, v_diag

    eval_mod._write_csv(RESEARCH_DIR / "PHYSICAL_PRIOR_DIAGNOSTICS.csv", prior_rows)

    # Evaluate observer + inputs across all 10 target domains (seed=2024 Route-10)
    domain_score_decomp: Dict[str, Dict[str, Any]] = {}
    for dom in p3_data.DOMAINS:
        uname = f"{dom}__Route-10__2024"
        uinfo = seal["units"][uname]
        ckpt_path, _ = eval_mod._resolve_checkpoint(uinfo)
        t_pack, t_cache = _load_role_and_cache(dom, "test")
        domain_pack_cache[dom] = t_pack
        input_rows.append(_summarize_input_row(dom, "target_domain", DOMAIN_GROUPS[dom], t_pack, t_cache))

        td = _run_model_diagnostics(ckpt_path, cal_doc[dom], 2024, False, t_cache, device)
        domain_diag_cache[dom] = td

        with np.load(PRED_DIR / f"{uname}.npz", allow_pickle=False) as zp:
            p_enc = zp["prediction_encoded"]
            a_enc = zp["anchor_encoded"]
        dense_p = scorer.dense_from_queries(p_enc)
        d_full, id_gap = _compute_decomposition_and_slopes(
            dense_p,
            a_enc,
            t_pack["target_encoded"],
            t_pack["score_mask"],
            t_pack["anchor_label_encoded"],
            t_pack["anchor_capacity_state"],
            scorer,
            ("full",),
        )
        assert id_gap <= 1e-12
        domain_score_decomp[dom] = d_full["full"]

        # Saturation and OOD distance wrt fold's source-val centroid
        cal_f = cal_doc[dom]
        tau = td["tau"]
        sig_tau = (np.log(tau) - math.log(float(cal_f["tau_min_h"]))) / (math.log(float(cal_f["tau_max_h"])) - math.log(float(cal_f["tau_min_h"])))
        sig_rc = td["R"][:, 0] / float(cal_f["phases"]["phase0"]["R_max_Vh"])
        sig_rd = td["R"][:, 1] / float(cal_f["phases"]["phase1"]["R_max_Vh"])
        sig_gc = td["G"][:, 0] / float(cal_f["phases"]["phase0"]["G_max_V"])
        sig_gd = td["G"][:, 1] / float(cal_f["phases"]["phase1"]["G_max_V"])
        t_lo, t_hi, t_tot = sigmoid_saturation_rates(sig_tau)
        rc_lo, rc_hi, rc_tot = sigmoid_saturation_rates(sig_rc)
        rd_lo, rd_hi, rd_tot = sigmoid_saturation_rates(sig_rd)
        gc_lo, gc_hi, gc_tot = sigmoid_saturation_rates(sig_gc)
        gd_lo, gd_hi, gd_tot = sigmoid_saturation_rates(sig_gd)

        h0_c, h1_c, h0_r, h1_r = srcval_centroids[dom]
        h0_d = np.linalg.norm(td["H0"] - h0_c[None, :], axis=1)
        h1_d = np.linalg.norm(td["H1"] - h1_c[None, :], axis=1)
        h0_h1_cos = np.sum(td["H0"] * td["H1"], axis=1) / np.maximum(
            np.linalg.norm(td["H0"], axis=1) * np.linalg.norm(td["H1"], axis=1), 1e-12
        )
        a0_nat = 0.8 + 0.2 * td["a0_enc"]
        a1_nat = 0.8 + 0.2 * td["a1_enc"]

        obs_rows.append(
            {
                "domain_or_split": dom,
                "scope": "target_domain",
                "domain_group": DOMAIN_GROUPS[dom],
                "cells": int(len(tau)),
                "tau_mean_h": float(np.mean(tau)),
                "tau_p10_h": float(np.percentile(tau, 10)),
                "tau_p90_h": float(np.percentile(tau, 90)),
                "tau_sat_low": t_lo,
                "tau_sat_high": t_hi,
                "tau_sat_total": t_tot,
                "R_chg_mean": float(np.mean(td["R"][:, 0])),
                "R_dis_mean": float(np.mean(td["R"][:, 1])),
                "R_chg_sat_total": rc_tot,
                "R_dis_sat_total": rd_tot,
                "G_chg_mean": float(np.mean(td["G"][:, 0])),
                "G_dis_mean": float(np.mean(td["G"][:, 1])),
                "G_chg_sat_total": gc_tot,
                "G_dis_sat_total": gd_tot,
                "gamma_chg": float(td["gamma"][0]),
                "gamma_dis": float(td["gamma"][1]),
                "z_open_norm_mean": float(np.mean(td["z_open_cell_norms"])),
                "dz_norm_mean": float(np.mean(td["dz_cell_norms"])),
                "dz_over_zopen_ratio": float(np.mean(td["dz_cell_norms"]) / max(float(np.mean(td["z_open_cell_norms"])), 1e-12)),
                "innovation_signed_mean_V": float(np.mean(td["inn_fb"])),
                "innovation_abs_mean_V": float(np.mean(np.abs(td["inn_fb"]))),
                "innovation_norm_abs_mean": float(np.mean(np.abs(td["inn_norm_fb"]))),
                "E_total_norm_mean": float(np.mean(td["E_total_cell_norms"])),
                "E_dq_mean": float(np.mean(td["E_dq_cell_means"])),
                "a0_native_mean": float(np.mean(a0_nat)),
                "a1_native_mean": float(np.mean(a1_nat)),
                "G_view_native_mean": float(np.mean(np.abs(a1_nat - a0_nat))),
                "signed_a1_minus_a0_native": float(np.mean(a1_nat - a0_nat)),
                "H0_norm_mean": float(np.mean(np.linalg.norm(td["H0"], axis=1))),
                "H1_norm_mean": float(np.mean(np.linalg.norm(td["H1"], axis=1))),
                "H0_H1_cos_sim": float(np.mean(h0_h1_cos)),
                "H0_dist_to_srcval_centroid": float(np.mean(h0_d)),
                "H1_dist_to_srcval_centroid": float(np.mean(h1_d)),
                "H0_rel_radius_vs_srcval": float(np.mean(h0_d) / max(h0_r, 1e-12)),
                "H1_rel_radius_vs_srcval": float(np.mean(h1_d) / max(h1_r, 1e-12)),
                "full_MAPE": d_full["full"]["MAPE_all_cells"],
                "anchor_MAE": d_full["full"]["anchor_MAE"],
                "anchor_bias": d_full["full"]["anchor_bias"],
                "change_MAE": d_full["full"]["change_MAE"],
                "change_bias": d_full["full"]["change_bias"],
                "cross_term": d_full["full"]["cross_term"],
                "slope_bias_per_1000": d_full["full"]["slope_bias_per_1000"],
            }
        )

    # Also add RWTH 9-domain source train & val rows
    rwth_tr_pack, rwth_tr_cache = _load_role_and_cache("RWTH", "train")
    input_rows.append(_summarize_input_row("RWTH_source_9dom_train", "source_train_masked", "SOURCE_9DOM", rwth_tr_pack, rwth_tr_cache))
    input_rows.append(_summarize_input_row("RWTH_source_9dom_val", "source_val_clean", "SOURCE_9DOM", rwth_val_pack, rwth_val_cache))

    # Add group means for Input & Observer tables
    def _group_mean_row(rows: List[Dict[str, Any]], dom_list: Tuple[str, ...], name: str, scope: str) -> Dict[str, Any]:
        sub = [r for r in rows if r["domain_or_split"] in dom_list and r["scope"] == "target_domain"]
        out: Dict[str, Any] = {"domain_or_split": name, "scope": scope, "domain_group": name, "cells": sum(int(r["cells"]) for r in sub)}
        for k in rows[0]:
            if k in out:
                continue
            vals = [float(r[k]) for r in sub if isinstance(r[k], (int, float)) and math.isfinite(float(r[k]))]
            out[k] = float(np.mean(vals)) if vals else float("nan")
        return out

    input_rows.append(_group_mean_row(input_rows, LOSING_4, "LOSING_4_DOMAINS_MEAN", "group_mean"))
    input_rows.append(_group_mean_row(input_rows, WINNING_3, "WINNING_3_DOMAINS_MEAN", "group_mean"))
    input_rows.append(_group_mean_row(input_rows, p3_data.DOMAINS, "ALL_10_DOMAINS_EQUAL_MEAN", "group_mean"))

    obs_rows.append(_group_mean_row(obs_rows, LOSING_4, "LOSING_4_DOMAINS_MEAN", "group_mean"))
    obs_rows.append(_group_mean_row(obs_rows, WINNING_3, "WINNING_3_DOMAINS_MEAN", "group_mean"))
    obs_rows.append(_group_mean_row(obs_rows, p3_data.DOMAINS, "ALL_10_DOMAINS_EQUAL_MEAN", "group_mean"))

    # Add RWTH source-val observer snapshot row
    cal_r = cal_doc["RWTH"]
    t_v = rwth_val_diag["tau"]
    sig_tv = (np.log(t_v) - math.log(float(cal_r["tau_min_h"]))) / (math.log(float(cal_r["tau_max_h"])) - math.log(float(cal_r["tau_min_h"])))
    _, _, tv_tot = sigmoid_saturation_rates(sig_tv)
    _, _, rcv_tot = sigmoid_saturation_rates(rwth_val_diag["R"][:, 0] / float(cal_r["phases"]["phase0"]["R_max_Vh"]))
    _, _, rdv_tot = sigmoid_saturation_rates(rwth_val_diag["R"][:, 1] / float(cal_r["phases"]["phase1"]["R_max_Vh"]))
    _, _, gcv_tot = sigmoid_saturation_rates(rwth_val_diag["G"][:, 0] / float(cal_r["phases"]["phase0"]["G_max_V"]))
    _, _, gdv_tot = sigmoid_saturation_rates(rwth_val_diag["G"][:, 1] / float(cal_r["phases"]["phase1"]["G_max_V"]))
    h0_c, h1_c, h0_r, h1_r = srcval_centroids["RWTH"]
    a0v = 0.8 + 0.2 * rwth_val_diag["a0_enc"]
    a1v = 0.8 + 0.2 * rwth_val_diag["a1_enc"]
    obs_rows.append(
        {
            "domain_or_split": "RWTH_source_9dom_val",
            "scope": "source_val_clean",
            "domain_group": "SOURCE_9DOM",
            "cells": int(len(t_v)),
            "tau_mean_h": float(np.mean(t_v)),
            "tau_p10_h": float(np.percentile(t_v, 10)),
            "tau_p90_h": float(np.percentile(t_v, 90)),
            "tau_sat_low": float(np.mean(sig_tv < 0.05)),
            "tau_sat_high": float(np.mean(sig_tv > 0.95)),
            "tau_sat_total": tv_tot,
            "R_chg_mean": float(np.mean(rwth_val_diag["R"][:, 0])),
            "R_dis_mean": float(np.mean(rwth_val_diag["R"][:, 1])),
            "R_chg_sat_total": rcv_tot,
            "R_dis_sat_total": rdv_tot,
            "G_chg_mean": float(np.mean(rwth_val_diag["G"][:, 0])),
            "G_dis_mean": float(np.mean(rwth_val_diag["G"][:, 1])),
            "G_chg_sat_total": gcv_tot,
            "G_dis_sat_total": gdv_tot,
            "gamma_chg": float(rwth_val_diag["gamma"][0]),
            "gamma_dis": float(rwth_val_diag["gamma"][1]),
            "z_open_norm_mean": float(np.mean(rwth_val_diag["z_open_cell_norms"])),
            "dz_norm_mean": float(np.mean(rwth_val_diag["dz_cell_norms"])),
            "dz_over_zopen_ratio": float(np.mean(rwth_val_diag["dz_cell_norms"]) / max(float(np.mean(rwth_val_diag["z_open_cell_norms"])), 1e-12)),
            "innovation_signed_mean_V": float(np.mean(rwth_val_diag["inn_fb"])),
            "innovation_abs_mean_V": float(np.mean(np.abs(rwth_val_diag["inn_fb"]))),
            "innovation_norm_abs_mean": float(np.mean(np.abs(rwth_val_diag["inn_norm_fb"]))),
            "E_total_norm_mean": float(np.mean(rwth_val_diag["E_total_cell_norms"])),
            "E_dq_mean": float(np.mean(rwth_val_diag["E_dq_cell_means"])),
            "a0_native_mean": float(np.mean(a0v)),
            "a1_native_mean": float(np.mean(a1v)),
            "G_view_native_mean": float(np.mean(np.abs(a1v - a0v))),
            "signed_a1_minus_a0_native": float(np.mean(a1v - a0v)),
            "H0_norm_mean": float(np.mean(np.linalg.norm(rwth_val_diag["H0"], axis=1))),
            "H1_norm_mean": float(np.mean(np.linalg.norm(rwth_val_diag["H1"], axis=1))),
            "H0_H1_cos_sim": float(np.mean(np.sum(rwth_val_diag["H0"] * rwth_val_diag["H1"], axis=1) / np.maximum(np.linalg.norm(rwth_val_diag["H0"], axis=1) * np.linalg.norm(rwth_val_diag["H1"], axis=1), 1e-12))),
            "H0_dist_to_srcval_centroid": float(np.mean(np.linalg.norm(rwth_val_diag["H0"] - h0_c[None, :], axis=1))),
            "H1_dist_to_srcval_centroid": float(np.mean(np.linalg.norm(rwth_val_diag["H1"] - h1_c[None, :], axis=1))),
            "H0_rel_radius_vs_srcval": 1.0,
            "H1_rel_radius_vs_srcval": 1.0,
            "full_MAPE": float(seal["units"]["RWTH__Route-10__2024"]["source_macro_MAPE"]),
            "anchor_MAE": float("nan"),
            "anchor_bias": float("nan"),
            "change_MAE": float("nan"),
            "change_bias": float("nan"),
            "cross_term": float("nan"),
            "slope_bias_per_1000": float("nan"),
        }
    )
    eval_mod._write_csv(RESEARCH_DIR / "RWTH_INPUT_DISTRIBUTION.csv", input_rows)
    eval_mod._write_csv(RESEARCH_DIR / "RWTH_OBSERVER_DIAGNOSTICS.csv", obs_rows)

    # --- 3. Section 3: RWTH Frozen-Weight Readout Interventions ---
    rwth_ckpt, _ = eval_mod._resolve_checkpoint(seal["units"]["RWTH__Route-10__2024"])
    rwth_t_pack = domain_pack_cache["RWTH"]
    rwth_td = domain_diag_cache["RWTH"]
    model_rwth = rwth_td["model"]
    head_r = model_rwth.core.head
    t_grid_cpu = r_mod.query_time_grid(head_r, 100, torch.float32).to(device=device)

    h0_t = torch.from_numpy(rwth_td["H0"].astype(np.float32)).to(device=device)
    h1_t = torch.from_numpy(rwth_td["H1"].astype(np.float32)).to(device=device)
    a0_t = torch.from_numpy(rwth_td["a0_enc"].astype(np.float32)).to(device=device)
    a1_t = torch.from_numpy(rwth_td["a1_enc"].astype(np.float32)).to(device=device)

    with torch.no_grad():
        D0_a0 = r_mod.head_delta_at_t(head_r, h0_t, a0_t, t_grid_cpu).cpu().numpy()
        D0_a1 = r_mod.head_delta_at_t(head_r, h0_t, a1_t, t_grid_cpu).cpu().numpy()
        D1_a1 = r_mod.head_delta_at_t(head_r, h1_t, a1_t, t_grid_cpu).cpu().numpy()
        D1_a0 = r_mod.head_delta_at_t(head_r, h1_t, a0_t, t_grid_cpu).cpu().numpy()

    # Cross-check exact equivalence of a1 + D0_a0 with sealed prediction archive
    with np.load(PRED_DIR / "RWTH__Route-10__2024.npz", allow_pickle=False) as zr:
        max_r10_repro_diff = float(np.max(np.abs((rwth_td["a1_enc"][:, None] + D0_a0) - zr["prediction_encoded"])))

    a_true_enc = rwth_t_pack["anchor_label_encoded"].astype(np.float64)
    dense_true_y = rwth_t_pack["target_encoded"].astype(np.float64)
    interventions = [
        ("Route10_original_a1_D0", rwth_td["a1_enc"][:, None] + D0_a0, rwth_td["a1_enc"], False),
        ("Frozen_AnchorOff_00_a0_D0", rwth_td["a0_enc"][:, None] + D0_a0, rwth_td["a0_enc"], False),
        ("Frozen_ChangeOn_11_a1_D1", rwth_td["a1_enc"][:, None] + D1_a1, rwth_td["a1_enc"], False),
        ("Frozen_Cross_01_a0_D1", rwth_td["a0_enc"][:, None] + D1_a1, rwth_td["a0_enc"], False),
        ("Frozen_ChangeH0_with_a1_input", rwth_td["a1_enc"][:, None] + D0_a1, rwth_td["a1_enc"], False),
        ("Oracle_TrueAnchor_atrue_D0", a_true_enc[:, None] + D0_a0, a_true_enc, True),
    ]
    interv_rows: List[Dict[str, Any]] = []
    for mode_name, q_pred_enc, anc_enc, is_oracle in interventions:
        dense_pred = scorer.dense_from_queries(q_pred_enc.astype(np.float32))
        dec, gap = _compute_decomposition_and_slopes(
            dense_pred,
            anc_enc,
            dense_true_y,
            rwth_t_pack["score_mask"],
            a_true_enc,
            rwth_t_pack["anchor_capacity_state"],
            scorer,
            ("full", "near", "mid", "far800", "far1000"),
        )
        assert gap <= 1e-12
        for w in ("full", "near", "mid", "far800", "far1000"):
            interv_rows.append(
                {
                    "domain": "RWTH",
                    "mode": mode_name,
                    "window": w,
                    "is_oracle": is_oracle,
                    "post_hoc_frozen_diagnostic_not_formal_score": True,
                    **dec[w],
                }
            )
    # Oracle TrueChange (`a1 + (y_true - a_true)` evaluated directly on dense grid)
    dense_oracle_change = rwth_td["a1_enc"][:, None] + (dense_true_y - a_true_enc[:, None])
    dec_oc, gap_oc = _compute_decomposition_and_slopes(
        dense_oracle_change.astype(np.float32),
        rwth_td["a1_enc"],
        dense_true_y,
        rwth_t_pack["score_mask"],
        a_true_enc,
        rwth_t_pack["anchor_capacity_state"],
        scorer,
        ("full", "near", "mid", "far800", "far1000"),
    )
    assert gap_oc <= 1e-12
    for w in ("full", "near", "mid", "far800", "far1000"):
        interv_rows.append(
            {
                "domain": "RWTH",
                "mode": "Oracle_TrueChange_a1_trueDelta",
                "window": w,
                "is_oracle": True,
                "post_hoc_frozen_diagnostic_not_formal_score": True,
                **dec_oc[w],
            }
        )
    eval_mod._write_csv(RESEARCH_DIR / "RWTH_FROZEN_INTERVENTIONS.csv", interv_rows)

    # --- 4. Section 4 + Supplements 1 & 2: 5-Model Baseline Decomposition Across RWTH & All 10 Domains ---
    decomp_rows: List[Dict[str, Any]] = []
    max_baseline_cert_diff = 0.0
    max_baseline_id_gap = 0.0

    # Cache per-(model, domain, window) dicts for group summaries
    store: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for dom in p3_data.DOMAINS:
        t_pack = domain_pack_cache[dom]
        wins = ("full", "near", "mid", "far800", "far1000", "tail") if dom == "RWTH" else ("full", "near", "mid", "far800", "far1000", "tail")
        for mname in FIVE_MODELS:
            if mname == "EO-DDSSM-Route-10":
                with np.load(PRED_DIR / f"{dom}__Route-10__2024.npz", allow_pickle=False) as zr:
                    dense_p = scorer.dense_from_queries(zr["prediction_encoded"])
                    a_hat = zr["anchor_encoded"]
                    ids_m = zr["ids"]
                ref_cmp = float(base_cmp_rows[mname][dom])
            else:
                u = [r for r in models_by_name[mname]["units"] if r["fold"] == dom and int(r["seed"]) == 2024][0]
                ap = Path(u["archive"]["path"] if isinstance(u["archive"], dict) else u["archive"])
                if sha(ap) != auth_shas[(mname, dom, 2024)]:
                    raise RuntimeError(f"SHA mismatch on {mname}/{dom}/2024")
                with np.load(ap, allow_pickle=False) as zb:
                    dense_p = zb["prediction"]
                    a_hat = zb["learned_anchor"]
                    ids_m = zb["ids"]
                    if not (np.array_equal(ids_m, t_pack["ids"]) and np.array_equal(zb["score_mask"], t_pack["score_mask"])):
                        raise RuntimeError(f"ID/mask mismatch on {mname}/{dom}")
                ref_cmp = float(base_cmp_rows[mname][dom])

            d_out, g_m = _compute_decomposition_and_slopes(
                dense_p,
                a_hat,
                t_pack["target_encoded"],
                t_pack["score_mask"],
                t_pack["anchor_label_encoded"],
                t_pack["anchor_capacity_state"],
                scorer,
                wins,
            )
            max_baseline_id_gap = max(max_baseline_id_gap, g_m)
            max_baseline_cert_diff = max(max_baseline_cert_diff, abs(d_out["full"]["MAPE_all_cells"] - ref_cmp))
            for w in wins:
                store[(mname, dom, w)] = d_out[w]
                if d_out[w]["cells_paired"] > 0:
                    decomp_rows.append(
                        {
                            "model": mname,
                            "domain_or_group": dom,
                            "domain_group": DOMAIN_GROUPS[dom],
                            "window": w,
                            **d_out[w],
                        }
                    )

    if max_baseline_cert_diff > 1e-10 or max_baseline_id_gap > 1e-12:
        raise RuntimeError(f"Baseline verification failed: cert_diff={max_baseline_cert_diff}, id_gap={max_baseline_id_gap}")

    for grp_name, doms in (
        ("Equal_Domain_10", p3_data.DOMAINS),
        ("EXT_8_Mean", EXT_8),
        ("EXT_7_NoRWTH_Mean", EXT_7_NO_RWTH),
        ("LOSING_4_Mean", LOSING_4),
        ("WINNING_3_Mean", WINNING_3),
        ("DEV_2_Mean", DEV_2),
    ):
        for w in ("full", "near", "mid", "far800", "far1000", "tail"):
            for mname in FIVE_MODELS:
                sub = [store[(mname, d, w)] for d in doms if store[(mname, d, w)]["cells_paired"] > 0]
                if not sub:
                    continue
                row: Dict[str, Any] = {
                    "model": mname,
                    "domain_or_group": grp_name,
                    "domain_group": grp_name,
                    "window": w,
                    "cells_total_window": int(sum(r["cells_total_window"] for r in sub)),
                    "cells_paired": int(sum(r["cells_paired"] for r in sub)),
                    "points": int(sum(r["points"] for r in sub)),
                }
                for k in sub[0]:
                    if k in row:
                        continue
                    if k == "neg_cross_cells":
                        row[k] = int(sum(int(r[k]) for r in sub))
                    elif k == "mse_identity_max_gap":
                        row[k] = float(max(float(r[k]) for r in sub))
                    else:
                        vals = [float(r[k]) for r in sub if isinstance(r[k], (int, float)) and math.isfinite(float(r[k]))]
                        row[k] = float(np.mean(vals)) if vals else float("nan")
                decomp_rows.append(row)

    eval_mod._write_csv(RESEARCH_DIR / "RWTH_BASELINE_DECOMPOSITION.csv", decomp_rows)

    summary = {
        "status": "VERIFIED",
        "max_r10_repro_diff": max_r10_repro_diff,
        "max_baseline_cert_diff": max_baseline_cert_diff,
        "max_baseline_id_gap": max_baseline_id_gap,
        "isu_support_reconciliation": isu_recon,
        "rwth_route10_full": store[("EO-DDSSM-Route-10", "RWTH", "full")],
        "rwth_mamba3_direct_full": store[("Mamba3-Direct", "RWTH", "full")],
        "rwth_vanilla_mamba2_flow_full": store[("Vanilla-Mamba2-Flow", "RWTH", "full")],
    }
    write(CACHE_DIR / "P3_DIAGNOSIS_SUMMARY.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only P3 failure attribution and physical prior audit.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--baseline-manifest", type=Path, required=True)
    args = parser.parse_args()
    summary = run_diagnosis(args.device, args.baseline_manifest)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

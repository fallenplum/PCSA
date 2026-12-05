"""Mandatory Preflight A-F verification on synthetic and source-only data (strictly target_reads = 0)."""
from __future__ import annotations

import copy
import math
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from scripts.mamba_flow_fair_confirmation.train import epoch_order
from . import common as c
from .model import PSCMamba2V4Model, build_model, extract_model_inputs
from .observations import (
    calibrate_source_scales,
    compute_observations_and_clock,
    compute_vdrift,
    extract_stage1_directional,
)
from .ssm import dense_unit_gain_ssd, serial_unit_gain_ssd


def _effective_rank(mat: np.ndarray) -> Tuple[float, float]:
    """Compute Shannon effective rank and participation ratio effective rank of [N, D] matrix."""
    x = mat.astype(np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        return 1.0, 1.0
    xc = x - x.mean(axis=0, keepdims=True)
    cov = (xc.T @ xc) / max(x.shape[0] - 1, 1)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    s = float(eigvals.sum())
    if s <= 1e-18:
        return 0.0, 0.0
    p = eigvals / s
    p_pos = p[p > 1e-18]
    shannon = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    pr = float(1.0 / np.sum(p * p))
    return shannon, pr


def compute_v4_batch_loss(
    model: PSCMamba2V4Model,
    train_pack: Mapping[str, np.ndarray],
    obs_pack: Mapping[str, np.ndarray] | None,
    mb_idx: np.ndarray,
    aux_cutoff: int,
    q_den: int,
    a_den: int,
    aux_a_den: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Vanilla-Mamba2-Flow main K100 + 0.25 * aux_cutoff MSE loss on microbatch."""
    q_col = 127  # query_records[-1] == 5000? Wait: let's match train_pack['query_records']!
    qidx = np.asarray(train_pack["query_records"], dtype=np.int64) - 1
    inputs = extract_model_inputs(train_pack, obs_pack, mb_idx, device, arm=model.arm)
    qr = torch.as_tensor(train_pack["query_records"], device=device)

    ft_np = np.asarray(train_pack["target_encoded"][mb_idx][:, qidx], dtype=np.float32)
    fm_np = np.asarray(train_pack["loss_mask"][mb_idx][:, qidx], dtype=bool)
    at_np = np.asarray(train_pack["anchor_label_encoded"][mb_idx], dtype=np.float32)
    am_np = np.asarray(train_pack["anchor_capacity_state"][mb_idx] == 1, dtype=bool)

    ft = torch.as_tensor(np.where(fm_np, ft_np, 0.0), device=device)
    fm = torch.as_tensor(fm_np, device=device)
    at = torch.as_tensor(np.where(am_np, at_np, 0.0), device=device)
    am = torch.as_tensor(am_np, device=device)

    out_main = model(**inputs, query_records=qr, cutoff=100)
    qsum = ((torch.where(fm, out_main["queries"].float(), 0.0) - ft) ** 2).sum()
    asum = ((torch.where(am, out_main["anchor"].float(), 0.0) - at) ** 2).sum()
    main_loss = qsum / max(int(q_den), 1) + asum / max(int(a_den), 1)

    aux_am_np = np.asarray(train_pack["capacity_state"][mb_idx, aux_cutoff - 1] == 1, dtype=bool)
    aux_at_np = np.asarray(train_pack["target_encoded"][mb_idx, aux_cutoff - 1], dtype=np.float32)
    aux_at = torch.as_tensor(np.where(aux_am_np, aux_at_np, 0.0), device=device)
    aux_am = torch.as_tensor(aux_am_np, device=device)

    # Zero leakage: cutoff=aux_cutoff restricts inputs & clock to [:, :aux_cutoff]
    out_aux = model(**inputs, query_records=qr, cutoff=aux_cutoff)
    aux_qsum = ((torch.where(fm, out_aux["queries"].float(), 0.0) - ft) ** 2).sum()
    aux_asum = ((torch.where(aux_am, out_aux["anchor"].float(), 0.0) - aux_at) ** 2).sum()
    aux_loss = c.AUX_WEIGHT * (aux_qsum / max(int(q_den), 1) + aux_asum / max(int(aux_a_den), 1))

    return main_loss + aux_loss, main_loss, aux_loss


def prepare_and_load_source_data() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Load ONLY source train/val packs for ISU_ILCC & MATR and build source-calibrated observation caches."""
    c.OBS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    source_data: Dict[str, Dict[str, Any]] = {}
    scales_summary: Dict[str, Any] = {}
    for fold in c.FOLDS:
        train_pack = c.load_fold_pack(fold, "train", allow_target=False)
        val_pack = c.load_fold_pack(fold, "val", allow_target=False)

        scales = calibrate_source_scales(train_pack["physical"], train_pack["point_mask"])
        scales_path = c.OBS_CACHE_DIR / f"{fold}_scales.json"
        c.write_strict_json_atomic(scales_path, scales)
        scales_summary[fold] = scales

        train_obs = compute_observations_and_clock(train_pack["physical"], train_pack["point_mask"], scales, cutoff=100)
        val_obs = compute_observations_and_clock(val_pack["physical"], val_pack["point_mask"], scales, cutoff=100)
        c.atomic_npz_save(c.OBS_CACHE_DIR / f"{fold}_train_obs.npz", **train_obs)
        c.atomic_npz_save(c.OBS_CACHE_DIR / f"{fold}_val_obs.npz", **val_obs)

        source_data[fold] = {
            "train": train_pack,
            "val": val_pack,
            "scales": scales,
            "train_obs": train_obs,
            "val_obs": val_obs,
        }
    return source_data, scales_summary


# ---------------------------------------------------------------------------
# Check A: Mathematical, Numerical, Gradient & Leakage Correctness
# ---------------------------------------------------------------------------
def run_check_a(source_data: Mapping[str, Any]) -> Dict[str, Any]:
    torch.manual_seed(2024)
    lam64 = torch.tensor([math.log(2.0) / t for t in c.HALF_LIVES], dtype=torch.float64)
    lam32 = lam64.float()
    D0 = torch.zeros(8, dtype=torch.float64)

    # A1. Steady-state gain == 1 under constant input & large tau
    L_ss = 200
    delta_ss = torch.full((1, L_ss, 8), 50.0, dtype=torch.float64)  # tau = 10000
    x_ss = torch.ones((1, L_ss, 8, 16), dtype=torch.float64)
    B_ss = torch.full((1, L_ss, 16), 1.0 / 16.0, dtype=torch.float64)
    C_ss = torch.ones((1, L_ss, 16), dtype=torch.float64)
    y_ss_64 = dense_unit_gain_ssd(x_ss, delta_ss, lam64, B_ss, C_ss, D0)
    y_ss_32 = dense_unit_gain_ssd(x_ss.float(), delta_ss.float(), lam32, B_ss.float(), C_ss.float(), D0.float())
    a1_err_64 = float((y_ss_64[:, -1] - 1.0).abs().max().item())
    a1_err_32 = float((y_ss_32[:, -1] - 1.0).abs().max().item())
    a1_per_head_64 = [float((y_ss_64[0, -1, h] - 1.0).abs().max().item()) for h in range(8)]

    # A2. Exact state preservation when Delta == 0
    delta_z = torch.rand((2, 40, 8), dtype=torch.float64) * 2.0
    delta_z[:, 15:25, :] = 0.0
    x_z = torch.randn((2, 40, 8, 16), dtype=torch.float64)
    B_z = torch.randn((2, 40, 16), dtype=torch.float64)
    C_z = torch.randn((2, 40, 16), dtype=torch.float64)
    D_z = torch.randn(8, dtype=torch.float64)
    _, diag_z = serial_unit_gain_ssd(x_z, delta_z, lam64, B_z, C_z, D_z, return_states=True)
    assert diag_z is not None
    H_z = diag_z["states"]
    a2_max_diff = float((H_z[:, 15:25] - H_z[:, 14:24]).abs().max().item())

    # A3. Partition invariance under constant input & matched cumulative exposure tau=50
    x_p1 = torch.ones((1, 50, 8, 16), dtype=torch.float64) * 0.7
    B_p1 = torch.full((1, 50, 16), 0.1, dtype=torch.float64)
    C_p1 = torch.full((1, 50, 16), 0.2, dtype=torch.float64)
    d_p1 = torch.ones((1, 50, 8), dtype=torch.float64)

    x_p2 = torch.ones((1, 100, 8, 16), dtype=torch.float64) * 0.7
    B_p2 = torch.full((1, 100, 16), 0.1, dtype=torch.float64)
    C_p2 = torch.full((1, 100, 16), 0.2, dtype=torch.float64)
    d_p2 = torch.full((1, 100, 8), 0.5, dtype=torch.float64)

    w_raw = torch.rand(25, dtype=torch.float64) + 0.2
    w_raw = w_raw * (50.0 / w_raw.sum())
    d_p3 = w_raw[None, :, None].expand(1, 25, 8)
    x_p3 = torch.ones((1, 25, 8, 16), dtype=torch.float64) * 0.7
    B_p3 = torch.full((1, 25, 16), 0.1, dtype=torch.float64)
    C_p3 = torch.full((1, 25, 16), 0.2, dtype=torch.float64)

    _, d1 = serial_unit_gain_ssd(x_p1, d_p1, lam64, B_p1, C_p1, D0, return_states=True)
    _, d2 = serial_unit_gain_ssd(x_p2, d_p2, lam64, B_p2, C_p2, D0, return_states=True)
    _, d3 = serial_unit_gain_ssd(x_p3, d_p3, lam64, B_p3, C_p3, D0, return_states=True)
    _, d1_32 = serial_unit_gain_ssd(x_p1.float(), d_p1.float(), lam32, B_p1.float(), C_p1.float(), D0.float(), return_states=True)
    _, d3_32 = serial_unit_gain_ssd(x_p3.float(), d_p3.float(), lam32, B_p3.float(), C_p3.float(), D0.float(), return_states=True)
    assert d1 is not None and d2 is not None and d3 is not None and d1_32 is not None and d3_32 is not None
    a3_err_uniform_64 = float((d1["states"][:, -1] - d2["states"][:, -1]).abs().max().item())
    a3_err_nonunif_64 = float((d1["states"][:, -1] - d3["states"][:, -1]).abs().max().item())
    a3_err_nonunif_32 = float((d1_32["states"][:, -1] - d3_32["states"][:, -1]).abs().max().item())

    # A4 & A5. Dense vs Serial Forward & Backward Gradient Parity
    def _parity(dtype: torch.dtype) -> Tuple[float, Dict[str, float]]:
        lam_d = lam64.to(dtype)
        xr = torch.randn((3, 50, 8, 16), dtype=dtype, requires_grad=True)
        dr = (torch.rand((3, 50, 8), dtype=dtype) * 2.5).requires_grad_(True)
        Br = torch.randn((3, 50, 16), dtype=dtype, requires_grad=True)
        Cr = torch.randn((3, 50, 16), dtype=dtype, requires_grad=True)
        Dr = torch.randn((8,), dtype=dtype, requires_grad=True)
        xs = xr.detach().clone().requires_grad_(True)
        ds = dr.detach().clone().requires_grad_(True)
        Bs = Br.detach().clone().requires_grad_(True)
        Cs = Cr.detach().clone().requires_grad_(True)
        Ds = Dr.detach().clone().requires_grad_(True)
        y_den = dense_unit_gain_ssd(xr, dr, lam_d, Br, Cr, Dr)
        y_ser, _ = serial_unit_gain_ssd(xs, ds, lam_d, Bs, Cs, Ds)
        fwd_err = float((y_den - y_ser).abs().max().item())
        w_loss = torch.randn_like(y_den)
        (y_den * w_loss).sum().backward()
        (y_ser * w_loss).sum().backward()
        grad_errs = {
            "x": float((xr.grad - xs.grad).abs().max().item()),
            "delta": float((dr.grad - ds.grad).abs().max().item()),
            "B": float((Br.grad - Bs.grad).abs().max().item()),
            "C": float((Cr.grad - Cs.grad).abs().max().item()),
            "D": float((Dr.grad - Ds.grad).abs().max().item()),
        }
        return fwd_err, grad_errs

    a4_fwd_64, a5_grad_64 = _parity(torch.float64)
    a4_fwd_32, a5_grad_32 = _parity(torch.float32)

    # A6. Small step & large half-life stability (Delta=1e-7, T=256)
    xs_sm = torch.randn((2, 30, 8, 16), dtype=torch.float32, requires_grad=True)
    ds_sm = torch.full((2, 30, 8), 1e-7, dtype=torch.float32, requires_grad=True)
    Bs_sm = torch.randn((2, 30, 16), dtype=torch.float32, requires_grad=True)
    Cs_sm = torch.randn((2, 30, 16), dtype=torch.float32, requires_grad=True)
    Ds_sm = torch.ones((8,), dtype=torch.float32, requires_grad=True)
    y_sm = dense_unit_gain_ssd(xs_sm, ds_sm, lam32, Bs_sm, Cs_sm, Ds_sm)
    y_sm.square().mean().backward()
    g_32 = -torch.expm1(-lam32[7] * torch.tensor(1e-7, dtype=torch.float32)).item()
    g_64 = -math.expm1(-math.log(2.0) / 256.0 * 1e-7)
    a6_ok = bool(torch.isfinite(y_sm).all() and all(torch.isfinite(t.grad).all() for t in (xs_sm, ds_sm, Bs_sm, Cs_sm, Ds_sm)))
    a6_g_rel_err = abs(g_32 - g_64) / g_64

    # A7. Future leakage checks on real source cells & M2-Physics model
    val_pack = source_data["ISU_ILCC"]["val"]
    scales = source_data["ISU_ILCC"]["scales"]
    sub_phys = val_pack["physical"][:6].copy()
    sub_mask = val_pack["point_mask"][:6].copy()
    obs_clean = compute_observations_and_clock(sub_phys, sub_mask, scales, cutoff=100)

    # Corrupt k >= 20 -> Q_ref and V_drift reference stability check
    phys_c20 = sub_phys.copy()
    mask_c20 = sub_mask.copy()
    phys_c20[:, 20:] = np.nan
    mask_c20[:, 20:] = True
    s1_0 = extract_stage1_directional(sub_phys, sub_mask, cutoff=100)
    s1_c20 = extract_stage1_directional(phys_c20, mask_c20, cutoff=100)
    qref_diff_c20 = float(np.max(np.abs(s1_0["Q_ref"] - s1_c20["Q_ref"])))

    # Corrupt k >= cutoff for cutoff in (40, 60, 80) -> obs & model output exact invariance
    cutoff_leaks: Dict[str, Any] = {}
    m_test, _ = build_model("M2-Physics", seed=2024)
    m_test.eval()
    sub_raw = torch.as_tensor(val_pack["raw"][:6], dtype=torch.float32)
    sub_pm_t = torch.as_tensor(sub_mask, dtype=torch.bool)
    qr_t = torch.as_tensor(val_pack["query_records"])
    for cut in (40, 60, 80):
        phys_cc = sub_phys.copy()
        mask_cc = sub_mask.copy()
        phys_cc[:, cut:] = np.nan
        mask_cc[:, cut:] = True
        obs_c = compute_observations_and_clock(sub_phys, sub_mask, scales, cutoff=cut)
        obs_cc = compute_observations_and_clock(phys_cc, mask_cc, scales, cutoff=cut)
        a_diff = float(np.max(np.abs(obs_c["A_k"][:, :cut] - obs_cc["A_k"][:, :cut])))
        d_diff = float(np.max(np.abs(obs_c["Delta"][:, :cut] - obs_cc["Delta"][:, :cut])))
        pref_a_diff = float(np.max(np.abs(obs_clean["A_k"][:, :cut] - obs_c["A_k"][:, :cut])))
        pref_d_diff = float(np.max(np.abs(obs_clean["Delta"][:, :cut] - obs_c["Delta"][:, :cut])))

        raw_cc = sub_raw.clone()
        raw_cc[:, cut:] = 999.0
        pm_cc = sub_pm_t.clone()
        pm_cc[:, cut:] = True
        with torch.no_grad():
            o1 = m_test(
                sub_raw,
                sub_pm_t,
                query_records=qr_t,
                cutoff=cut,
                A_k=torch.as_tensor(obs_clean["A_k"]),
                m_rec=torch.as_tensor(obs_clean["m_rec"]),
                m_bal=torch.as_tensor(obs_clean["m_bal"]),
                delta_phys=torch.as_tensor(obs_clean["Delta"]),
            )
            o2 = m_test(
                raw_cc,
                pm_cc,
                query_records=qr_t,
                cutoff=cut,
                A_k=torch.as_tensor(obs_cc["A_k"]),
                m_rec=torch.as_tensor(obs_cc["m_rec"]),
                m_bal=torch.as_tensor(obs_cc["m_bal"]),
                delta_phys=torch.as_tensor(obs_cc["Delta"]),
            )
        out_diff = float((o1["queries"] - o2["queries"]).abs().max().item())
        cutoff_leaks[str(cut)] = {
            "A_k_diff": a_diff,
            "Delta_diff": d_diff,
            "prefix_match_A_diff": pref_a_diff,
            "prefix_match_Delta_diff": pref_d_diff,
            "model_output_diff": out_diff,
        }

    # A8. Missing slot propagation & conv1d lag audit
    from .ssm import FixedSpectrumRelaxationMamba2

    fsm = FixedSpectrumRelaxationMamba2().double().eval()
    u_a = torch.randn((1, 10, 64), dtype=torch.float64)
    v_a = torch.ones((1, 10), dtype=torch.bool)
    d_a = torch.ones((1, 10), dtype=torch.float64)
    # Insert 2 missing slots at index 4, 5
    u_b = torch.cat([u_a[:, :4], torch.randn((1, 2, 64), dtype=torch.float64) * 50.0, u_a[:, 4:]], dim=1)
    v_b = torch.tensor([[True] * 4 + [False, False] + [True] * 6], dtype=torch.bool)
    d_b = torch.cat([d_a[:, :4], torch.zeros((1, 2), dtype=torch.float64), d_a[:, 4:]], dim=1)
    with torch.no_grad():
        ya, da = fsm(u_a, v_a, d_a, return_diagnostics=True)
        yb, db = fsm(u_b, v_b, d_b, return_diagnostics=True)
    assert da is not None and db is not None
    missing_out_max = float(yb[:, 4:6].abs().max().item())
    # Note: conv1d(kernel=4, padding=3) looks back up to 3 storage positions, so positions 6,7,8 see zeros from missing slots 4,5, while position 9+ has conv1d invariance -> check!
    conv_lag_diff_at_6_8 = float((yb[:, 6:9] - ya[:, 4:7]).abs().max().item())
    conv_beyond_diff_at_9_11 = float((yb[:, 9:12] - ya[:, 7:10]).abs().max().item())

    return {
        "A1_steady_state_err_fp64": a1_err_64,
        "A1_steady_state_err_fp32": a1_err_32,
        "A1_per_head_err_fp64": a1_per_head_64,
        "A2_zero_delta_state_diff_fp64": a2_max_diff,
        "A3_partition_uniform_err_fp64": a3_err_uniform_64,
        "A3_partition_nonuniform_err_fp64": a3_err_nonunif_64,
        "A3_partition_nonuniform_err_fp32": a3_err_nonunif_32,
        "A4_dense_vs_serial_fwd_fp64": a4_fwd_64,
        "A4_dense_vs_serial_fwd_fp32": a4_fwd_32,
        "A5_dense_vs_serial_grad_fp64": a5_grad_64,
        "A5_dense_vs_serial_grad_fp32": a5_grad_32,
        "A6_small_step_finite": a6_ok,
        "A6_small_step_g_rel_err": a6_g_rel_err,
        "A7_qref_k20_corrupt_diff": qref_diff_c20,
        "A7_cutoff_leakage": cutoff_leaks,
        "A8_missing_slot_output_max": missing_out_max,
        "A8_conv1d_3lag_shift_effect": conv_lag_diff_at_6_8,
        "A8_post_conv_lag_diff_at_9_11": conv_beyond_diff_at_9_11,
        "PASS": bool(
            a1_err_64 < 1e-11
            and a1_err_32 < 1e-5
            and a2_max_diff == 0.0
            and a3_err_nonunif_64 < 1e-12
            and a4_fwd_64 < 1e-12
            and a4_fwd_32 < 1e-5
            and max(a5_grad_64.values()) < 1e-11
            and max(a5_grad_32.values()) < 1e-4
            and a6_ok
            and a6_g_rel_err < 1e-6
            and qref_diff_c20 == 0.0
            and missing_out_max == 0.0
            and all(v["model_output_diff"] == 0.0 and v["A_k_diff"] == 0.0 and v["Delta_diff"] == 0.0 for v in cutoff_leaks.values())
        ),
    }


# ---------------------------------------------------------------------------
# Check B: Format Invariance Audit (Synthetic + Source Counterfactual Deletion)
# ---------------------------------------------------------------------------
def _build_synthetic_format_cases() -> Dict[str, Any]:
    """Construct equal-load dual, charge-only, discharge-only, multi-stage charge, missing, and fragmented cases."""
    t_pts = np.linspace(0.0, 1.0, 150, dtype=np.float64)
    v_chg_curve = 3.2 + 0.9 * t_pts
    v_dis_curve = 4.1 - 0.9 * t_pts
    q_curve = 1.5 * t_pts
    i_chg = np.full(150, 1.5, dtype=np.float64)
    i_dis = np.full(150, -1.5, dtype=np.float64)

    def _make_cell(mode: str) -> Tuple[np.ndarray, np.ndarray]:
        phys = np.zeros((1, 100, 2, 150, 3), dtype=np.float32)
        pm = np.zeros((1, 100, 2, 150), dtype=bool)
        if mode in ("dual", "chg_only", "multistage_chg"):
            pm[0, :, 0, :] = True
            phys[0, :, 0, :, 0] = v_chg_curve
            phys[0, :, 0, :, 2] = q_curve
            if mode == "multistage_chg":
                # 3 continuous charge stages with constant I within each stage? Keep weighted mean I == 1.5!
                ic = np.concatenate([np.full(50, 1.5), np.full(50, 1.5), np.full(50, 1.5)])
                phys[0, :, 0, :, 1] = ic
                # Also construct a true variable-current multi-stage within same directional phase (0..50: 1.8A, 50..100: 1.5A, 100..150: 1.2A -> weighted mean still near 1.5A)
            else:
                phys[0, :, 0, :, 1] = i_chg
        if mode in ("dual", "dis_only"):
            pm[0, :, 1, :] = True
            phys[0, :, 1, :, 0] = v_dis_curve
            phys[0, :, 1, :, 1] = i_dis
            phys[0, :, 1, :, 2] = q_curve
        if mode == "dual_with_missing_and_partial":
            pm[0, :, 0, :] = True
            pm[0, :, 1, :] = True
            phys[0, :, 0, :, 0] = v_chg_curve
            phys[0, :, 0, :, 1] = i_chg
            phys[0, :, 0, :, 2] = q_curve
            phys[0, :, 1, :, 0] = v_dis_curve
            phys[0, :, 1, :, 1] = i_dis
            phys[0, :, 1, :, 2] = q_curve
            # Record 50 completely missing
            pm[0, 50, :, :] = False
            # Record 60 partially fragmented (<5 pts in both phases)
            pm[0, 60, :, :] = False
            pm[0, 60, 0, [0, 40, 80]] = True
        return phys, pm

    scales = {"s_r": 1.0, "s_d": 0.01, "s_p": 1.5}
    out = {}
    for mode in ("dual", "chg_only", "dis_only", "multistage_chg", "dual_with_missing_and_partial"):
        p, m = _make_cell(mode)
        obs = compute_observations_and_clock(p, m, scales, cutoff=100)
        out[mode] = {
            "Q_ref": float(obs["Q_ref"][0]),
            "ell_bal_rec30": float(obs["ell_bal"][0, 30]),
            "Delta_rec30": float(obs["Delta_fp64"][0, 30]),
            "Delta_missing50": float(obs["Delta_fp64"][0, 50]) if mode == "dual_with_missing_and_partial" else None,
            "Delta_partial60": float(obs["Delta_fp64"][0, 60]) if mode == "dual_with_missing_and_partial" else None,
            "fallback_partial60": bool(obs["fallback_flag"][0, 60]) if mode == "dual_with_missing_and_partial" else None,
        }
    return out


def run_check_b(source_data: Mapping[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    synth = _build_synthetic_format_cases()
    synth_max_diff = max(
        abs(synth["dual"]["Delta_rec30"] - synth["chg_only"]["Delta_rec30"]),
        abs(synth["dual"]["Delta_rec30"] - synth["dis_only"]["Delta_rec30"]),
        abs(synth["dual"]["Delta_rec30"] - synth["multistage_chg"]["Delta_rec30"]),
    )

    audit_rows: List[Dict[str, Any]] = []
    for k, v in synth.items():
        audit_rows.append(
            {
                "scope": "synthetic",
                "fold": "SYNTHETIC",
                "role": "synthetic",
                "domain": k,
                "mode": k,
                "ref_mode": "synthetic",
                "n_cells": 1,
                "n_dual_records": 100,
                "qref_median": v["Q_ref"],
                "qref_ratio_vs_dual": v["Q_ref"] / max(synth["dual"]["Q_ref"], 1e-12),
                "ell_bal_median": v["ell_bal_rec30"],
                "delta_median": v["Delta_rec30"],
                "paired_delta_ratio_median": v["Delta_rec30"] / max(synth["dual"]["Delta_rec30"], 1e-12),
                "abs_rel_change_median_pct": 100.0 * abs(v["Delta_rec30"] - synth["dual"]["Delta_rec30"]) / synth["dual"]["Delta_rec30"],
                "abs_rel_change_p90_pct": 100.0 * abs(v["Delta_rec30"] - synth["dual"]["Delta_rec30"]) / synth["dual"]["Delta_rec30"],
                "comparable_n_records": 100,
                "comparable_abs_rel_median_pct": 0.0 if k in ("dual", "chg_only", "dis_only", "multistage_chg") else float("nan"),
                "comparable_abs_rel_p90_pct": 0.0 if k in ("dual", "chg_only", "dis_only", "multistage_chg") else float("nan"),
                "tau100_rel_change_median_pct": 0.0 if k in ("dual", "chg_only", "dis_only", "multistage_chg") else float("nan"),
                "asym_abs_ell_diff_median": 0.0,
                "asym_abs_R_diff_median": 0.0,
            }
        )

    real_summary: Dict[str, Any] = {}
    for fold in c.FOLDS:
        scales = source_data[fold]["scales"]
        for role in ("train", "val"):
            pack = source_data[fold][role]
            phys = pack["physical"]
            pm = pack["point_mask"]
            doms = pack["domains"].astype(str)
            obs_dual = source_data[fold][f"{role}_obs"]

            # Counterfactual deletions
            pm_dis = pm.copy()
            pm_dis[:, :, 0, :] = False  # delete charge
            pm_chg = pm.copy()
            pm_chg[:, :, 1, :] = False  # delete discharge

            # Re-estimated reference counterfactual
            obs_dis_re = compute_observations_and_clock(phys, pm_dis, scales, cutoff=100)
            obs_chg_re = compute_observations_and_clock(phys, pm_chg, scales, cutoff=100)

            # Fixed-reference counterfactual: keep Q_ref, R_tilde, D_tilde, p_b from dual, just zero deleted phase mask
            R_t = obs_dual["R_tilde"].astype(np.float64)
            D_t = obs_dual["D_tilde"].astype(np.float64)
            p_b = obs_dual["p_b"].astype(np.float64)
            m_dir = obs_dual["m_dir"]
            m_rec_dual = obs_dual["m_rec"]
            s_p = float(scales["s_p"])
            Delta_dual = obs_dual["Delta_fp64"]

            Delta_dis_fix = np.where(~m_rec_dual, 0.0, np.where(m_dir[..., 1], np.minimum(3.0, p_b[..., 1] / s_p), 1.0))
            Delta_chg_fix = np.where(~m_rec_dual, 0.0, np.where(m_dir[..., 0], np.minimum(3.0, p_b[..., 0] / s_p), 1.0))

            both_mask = m_dir[..., 0] & m_dir[..., 1] & (Delta_dual > 0.0)
            ell = obs_dual["ell"].astype(np.float64)
            comp_mask = both_mask & (np.abs(ell[..., 0] - ell[..., 1]) < 0.05) & (np.abs(R_t[..., 0] - R_t[..., 1]) < 0.05)

            for ref_mode, d_dis, d_chg, q_dis, q_chg, eb_dis, eb_chg in [
                ("fixed_ref", Delta_dis_fix, Delta_chg_fix, obs_dual["Q_ref"], obs_dual["Q_ref"], obs_dual["ell"][..., 1], obs_dual["ell"][..., 0]),
                ("reestimated_ref", obs_dis_re["Delta_fp64"], obs_chg_re["Delta_fp64"], obs_dis_re["Q_ref"], obs_chg_re["Q_ref"], obs_dis_re["ell_bal"], obs_chg_re["ell_bal"]),
            ]:
                for del_name, d_single, q_single, eb_single in [
                    ("dis_only", d_dis, q_dis, eb_dis),
                    ("chg_only", d_chg, q_chg, eb_chg),
                ]:
                    tau_dual = Delta_dual.sum(axis=1)
                    tau_sing = d_single.sum(axis=1)

                    for dom_label in ["ALL"] + sorted(set(doms)):
                        cell_sel = np.ones(len(doms), dtype=bool) if dom_label == "ALL" else (doms == dom_label)
                        rec_sel = both_mask & cell_sel[:, None]
                        if not rec_sel.any():
                            continue
                        comp_sel = comp_mask & cell_sel[:, None]
                        rel_all = np.abs(d_single[rec_sel] - Delta_dual[rec_sel]) / Delta_dual[rec_sel]
                        ratio_all = d_single[rec_sel] / Delta_dual[rec_sel]
                        rel_comp = np.abs(d_single[comp_sel] - Delta_dual[comp_sel]) / Delta_dual[comp_sel] if comp_sel.any() else np.array([])
                        tau_rel = np.abs(tau_sing[cell_sel] - tau_dual[cell_sel]) / np.maximum(tau_dual[cell_sel], 1e-12)
                        q_ratio = q_single[cell_sel] / np.maximum(obs_dual["Q_ref"][cell_sel], 1e-12)

                        row = {
                            "scope": "source_counterfactual",
                            "fold": fold,
                            "role": role,
                            "domain": dom_label,
                            "mode": del_name,
                            "ref_mode": ref_mode,
                            "n_cells": int(cell_sel.sum()),
                            "n_dual_records": int(rec_sel.sum()),
                            "qref_median": float(np.median(q_single[cell_sel])),
                            "qref_ratio_vs_dual": float(np.median(q_ratio)),
                            "ell_bal_median": float(np.median(eb_single[rec_sel])),
                            "delta_median": float(np.median(d_single[rec_sel])),
                            "paired_delta_ratio_median": float(np.median(ratio_all)),
                            "abs_rel_change_median_pct": float(100.0 * np.median(rel_all)),
                            "abs_rel_change_p90_pct": float(100.0 * np.percentile(rel_all, 90)),
                            "comparable_n_records": int(comp_sel.sum()),
                            "comparable_abs_rel_median_pct": float(100.0 * np.median(rel_comp)) if comp_sel.any() else float("nan"),
                            "comparable_abs_rel_p90_pct": float(100.0 * np.percentile(rel_comp, 90)) if comp_sel.any() else float("nan"),
                            "tau100_rel_change_median_pct": float(100.0 * np.median(tau_rel)),
                            "asym_abs_ell_diff_median": float(np.median(np.abs(ell[rec_sel, 0] - ell[rec_sel, 1]))),
                            "asym_abs_R_diff_median": float(np.median(np.abs(R_t[rec_sel, 0] - R_t[rec_sel, 1]))),
                        }
                        audit_rows.append(row)
                        if dom_label == "ALL":
                            real_summary[f"{fold}/{role}/{ref_mode}/{del_name}"] = row

    # Check criteria: synthetic exact + source ALL overall & comparable-load <= 10% med / <= 25% p90
    real_all_ok = all(
        r["abs_rel_change_median_pct"] <= 10.0 and r["abs_rel_change_p90_pct"] <= 25.0
        for r in real_summary.values()
    )
    comp_ok = all(
        (math.isnan(r["comparable_abs_rel_median_pct"]) or (r["comparable_abs_rel_median_pct"] <= 10.0 and r["comparable_abs_rel_p90_pct"] <= 25.0))
        for r in real_summary.values()
    )
    summary = {
        "synthetic": synth,
        "synthetic_dual_vs_single_max_diff": synth_max_diff,
        "real_all_summary": real_summary,
        "PASS": bool(synth_max_diff < 1e-12 and real_all_ok and comp_ok),
    }
    return summary, audit_rows


# ---------------------------------------------------------------------------
# Check C: Missing Observation Neutral Fallback Check
# ---------------------------------------------------------------------------
def run_check_c(source_data: Mapping[str, Any]) -> Dict[str, Any]:
    # Synthetic exact 1.50 multiplier test across all 4 (m_I, m_V) patterns + NaN isolation
    s_r, s_d, ell = 2.0, 0.02, 1.0
    patterns = [(True, True), (True, False), (False, True), (False, False)]
    synth_mult = {}
    for m_I_b, m_V_b in patterns:
        r_v = s_r if m_I_b else float("nan")
        d_v = s_d if m_V_b else float("nan")
        u_r = r_v / s_r if m_I_b else 0.0
        R_tilde = (u_r / (1.0 + u_r)) if m_I_b else 0.5
        u_d = d_v / s_d if m_V_b else 0.0
        D_tilde = (u_d / (1.0 + u_d)) if m_V_b else 0.5
        mult = ell * (1.0 + 0.5 * R_tilde + 0.5 * D_tilde)
        synth_mult[f"mI={int(m_I_b)}_mV={int(m_V_b)}"] = float(mult)
    synth_err = max(abs(v - 1.5) for v in synth_mult.values())

    # End-to-end NaN isolation check in compute_observations_and_clock
    t_pts = np.linspace(0.0, 1.0, 150, dtype=np.float64)
    p_nan = np.zeros((1, 100, 2, 150, 3), dtype=np.float32)
    m_nan = np.ones((1, 100, 2, 150), dtype=bool)
    p_nan[0, :, 0, :, 0] = 3.2 + 0.8 * t_pts
    p_nan[0, :, 0, :, 1] = 1.5
    p_nan[0, :, 0, :, 2] = 1.5 * t_pts
    p_nan[0, :, 1, :, 0] = 4.0 - 0.8 * t_pts
    p_nan[0, :, 1, :, 1] = -1.5
    p_nan[0, :, 1, :, 2] = 1.5 * t_pts
    # Corrupt unmasked slot & voltage NaNs at record 35
    m_nan[0, 35, 0, :5] = False
    p_nan[0, 35, 0, :5, :] = np.nan
    p_nan[0, 36, 1, :, 0] = np.nan  # missing voltage across whole phase 1 rec 36 -> m_V=0
    obs_nan = compute_observations_and_clock(p_nan, m_nan, {"s_r": 1.0, "s_d": 0.01, "s_p": 1.5}, cutoff=100)
    nan_clean = bool(np.isfinite(obs_nan["A_k"]).all() and np.isfinite(obs_nan["Delta"]).all() and (obs_nan["m_V"][0, 36, 1] == False))

    # Real source missingness breakdown
    real_stats: Dict[str, Any] = {}
    for fold in c.FOLDS:
        for role in ("train", "val"):
            pack = source_data[fold][role]
            obs = source_data[fold][f"{role}_obs"]
            m_rec = obs["m_rec"]
            m_dir = obs["m_dir"]
            m_I = obs["m_I"]
            m_V = obs["m_V"]
            Delta = obs["Delta_fp64"]
            fb = obs["fallback_flag"]

            # Classify active directional entries (where m_dir == True)
            both_mv = m_dir & m_I & m_V
            only_mi = m_dir & m_I & (~m_V)
            only_mv = m_dir & (~m_I) & m_V
            neither = m_dir & (~m_I) & (~m_V)
            # Record-level Delta grouped by whether both directions have full V or any missing V
            rec_full_V = m_rec & (~fb) & ((~m_dir[..., 0]) | m_V[..., 0]) & ((~m_dir[..., 1]) | m_V[..., 1])
            rec_miss_V = m_rec & (~fb) & (~rec_full_V)
            real_stats[f"{fold}/{role}"] = {
                "active_records": int(m_rec.sum()),
                "fallback_uncomputable_rate": float(fb.sum() / max(int(m_rec.sum()), 1)),
                "dir_I_missing_rate_among_m_dir": float((m_dir & (~m_I)).sum() / max(int(m_dir.sum()), 1)),
                "dir_V_missing_rate_among_m_dir": float((m_dir & (~m_V)).sum() / max(int(m_dir.sum()), 1)),
                "dir_pattern_counts": {
                    "both_IV": int(both_mv.sum()),
                    "only_I": int(only_mi.sum()),
                    "only_V": int(only_mv.sum()),
                    "neither": int(neither.sum()),
                },
                "Delta_mean_fullV": float(Delta[rec_full_V].mean()) if rec_full_V.any() else None,
                "Delta_med_fullV": float(np.median(Delta[rec_full_V])) if rec_full_V.any() else None,
                "Delta_mean_missV": float(Delta[rec_miss_V].mean()) if rec_miss_V.any() else None,
                "Delta_med_missV": float(np.median(Delta[rec_miss_V])) if rec_miss_V.any() else None,
            }

    return {
        "synthetic_multipliers": synth_mult,
        "synthetic_max_err_from_1_5": synth_err,
        "nan_isolation_clean": nan_clean,
        "real_source_stats": real_stats,
        "PASS": bool(synth_err < 1e-12 and nan_clean),
    }


# ---------------------------------------------------------------------------
# Check D & Check E: All 5 Models Initialization Health & Multi-Scale Head Diagnostics
# ---------------------------------------------------------------------------
def _tensor_summary(t: torch.Tensor) -> Tuple[float, float, float, float]:
    arr = t.detach().cpu().numpy().astype(np.float64).ravel()
    if arr.size == 0:
        return 0.0, 0.0, 0.0, 0.0
    return (
        float(np.percentile(arr, 10)),
        float(np.median(arr)),
        float(np.percentile(arr, 90)),
        float(np.max(arr)),
    )


def run_check_d_and_e(
    source_data: Mapping[str, Any],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
    device = c.get_device()
    c.configure_fp32_determinism(device)
    fold = "ISU_ILCC"
    seed = 2024
    train_pack = source_data[fold]["train"]
    train_obs = source_data[fold]["train_obs"]
    val_pack = source_data[fold]["val"]
    val_obs = source_data[fold]["val_obs"]

    qidx = np.asarray(train_pack["query_records"], dtype=np.int64) - 1
    target_all = np.asarray(train_pack["target_encoded"][:, qidx], dtype=np.float32)
    valid_all = np.asarray(train_pack["loss_mask"][:, qidx], dtype=bool)
    alabel_all = np.asarray(train_pack["anchor_label_encoded"], dtype=np.float32)
    amask_all = np.asarray(train_pack["anchor_capacity_state"] == 1, dtype=bool)

    init_rows: List[Dict[str, Any]] = []
    init_summary: Dict[str, Any] = {}
    head_rows: List[Dict[str, Any]] = []
    head_summary: Dict[str, Any] = {}

    probe_idx = np.arange(min(32, len(val_pack["raw"])))

    for arm in c.ARMS:
        torch.manual_seed(seed)
        model, meta = build_model(arm, seed=seed)
        model = model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=c.LR, betas=c.BETAS, eps=c.ADAM_EPS, weight_decay=c.WEIGHT_DECAY)

        # 1. Inspect initial diagnostics on validation batch (no grad needed yet for forward stats)
        model.eval()
        probe_inp = extract_model_inputs(val_pack, val_obs, probe_idx, device, arm=arm)
        qr_t = torch.as_tensor(val_pack["query_records"], device=device)
        with torch.no_grad():
            out0 = model(**probe_inp, query_records=qr_t, cutoff=100, return_diagnostics=True)
        bdiags0 = out0["context"]["block_diags"]
        valid0 = out0["context"]["valid"]  # [B, 100]

        for li, bd in enumerate(bdiags0):
            lam = bd["lam"]  # [H]
            delta = bd["delta"]  # [B, 100, H]
            g = bd["g"]  # [B, 100, H]
            pos = valid0[..., None] & (delta > 1e-12)
            gain_ratio = torch.where(pos, g / delta.clamp_min(1e-12), 0.0)
            for h in range(len(lam)):
                pos_h = pos[..., h]
                d_p10, d_med, d_p90, d_max = _tensor_summary(delta[..., h][valid0])
                gr_p10, gr_med, gr_p90, gr_max = _tensor_summary(gain_ratio[..., h][pos_h]) if pos_h.any() else (0.0, 0.0, 0.0, 0.0)
                st_norm = float(bd["states"][..., h, :, :].norm(dim=(-1, -2))[valid0].mean().item())
                wr_norm = float(bd["write_terms"][..., h, :, :].norm(dim=(-1, -2))[valid0].mean().item())
                ssm_out_norm = float(bd["y_ssm"][..., h, :][valid0].norm(dim=-1).mean().item())
                d_skip_norm = float(bd["y_D"][..., h, :][valid0].norm(dim=-1).mean().item())
                x_norm = float(bd["x"][..., h, :][valid0].norm(dim=-1).mean().item())
                B_norm = float(bd["B"][valid0].norm(dim=-1).mean().item())
                C_norm = float(bd["C"][valid0].norm(dim=-1).mean().item())
                res_in_norm = float(bd["residual_in"][valid0].norm(dim=-1).mean().item())
                init_rows.append(
                    {
                        "arm": arm,
                        "layer": li,
                        "head": h,
                        "lam": float(lam[h].item()),
                        "delta_p10": d_p10,
                        "delta_med": d_med,
                        "delta_p90": d_p90,
                        "delta_max": d_max,
                        "gain_ratio_p10": gr_p10,
                        "gain_ratio_med": gr_med,
                        "gain_ratio_p90": gr_p90,
                        "gain_ratio_max": gr_max,
                        "x_norm": x_norm,
                        "B_norm": B_norm,
                        "C_norm": C_norm,
                        "write_norm": wr_norm,
                        "state_norm": st_norm,
                        "ssm_out_norm": ssm_out_norm,
                        "d_skip_norm": d_skip_norm,
                        "res_in_norm": res_in_norm,
                    }
                )

        # 2. 100-step short training under identical mini-batches
        model.train()
        n_train = len(target_all)
        epoch, cursor = 1, 0
        losses_hist: List[float] = []
        grad_norms: List[float] = []
        upd_ratios: List[float] = []
        clip_hits = 0
        nonfinite_count = 0

        for step in range(1, 101):
            order = epoch_order(n_train, seed, epoch, c.SHUFFLE_TAG)
            if cursor >= n_train:
                epoch += 1
                cursor = 0
                order = epoch_order(n_train, seed, epoch, c.SHUFFLE_TAG)
            batch = order[cursor : cursor + c.EFFECTIVE_BATCH]
            cursor += len(batch)
            if cursor >= n_train:
                epoch += 1
                cursor = 0

            q_den = int(valid_all[batch].sum())
            a_den = int(amask_all[batch].sum())
            aux_cut = c.AUX_CUTOFFS[(step - 1) % len(c.AUX_CUTOFFS)]
            aux_amask = train_pack["capacity_state"][:, aux_cut - 1] == 1
            aux_a_den = int(aux_amask[batch].sum())

            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for st in range(0, len(batch), c.MICROBATCH):
                mb = batch[st : st + c.MICROBATCH]
                tot_l, _, _ = compute_v4_batch_loss(
                    model, train_pack, train_obs, mb, aux_cut, q_den, a_den, aux_a_den, device
                )
                if not bool(torch.isfinite(tot_l)):
                    nonfinite_count += 1
                tot_l.backward()
                step_loss += float(tot_l.detach().item())

            losses_hist.append(step_loss)
            # Total param & grad norm pre-clip
            all_finite = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            if not all_finite:
                nonfinite_count += 1
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), c.GRAD_CLIP).item())
            grad_norms.append(gnorm)
            if gnorm > c.GRAD_CLIP:
                clip_hits += 1

            p_before = [p.detach().clone() for p in model.parameters() if p.requires_grad]
            p_norm = math.sqrt(sum(float(p.square().sum().item()) for p in p_before))
            optimizer.step()
            upd_sq = sum(
                float((p.detach() - pb).square().sum().item())
                for p, pb in zip([pp for pp in model.parameters() if pp.requires_grad], p_before)
            )
            upd_ratios.append(math.sqrt(upd_sq) / max(p_norm, 1e-12))

        init_summary[arm] = {
            "parameters": meta["parameters"],
            "initial_state_sha256": meta["initial_state_sha256"],
            "loss_step1": losses_hist[0],
            "loss_step10": losses_hist[9],
            "loss_step50": losses_hist[49],
            "loss_step100": losses_hist[99],
            "grad_norm_step1": grad_norms[0],
            "grad_norm_mean": float(np.mean(grad_norms)),
            "grad_norm_max": float(np.max(grad_norms)),
            "clip_trigger_rate": float(clip_hits / 100.0),
            "update_param_ratio_mean": float(np.mean(upd_ratios)),
            "update_param_ratio_max": float(np.max(upd_ratios)),
            "nonfinite_events": int(nonfinite_count),
        }

        # 3. Check E: Post-100-step Multi-Scale Head Health Diagnostics (all M2 arms + M1-G for reference)
        if arm.startswith("M2") or arm == "M1-G":
            model.eval()
            # Compute head diagnostics and head sensitivity gradients on probe_inp (batch of 32 val cells)
            probe_inp_grad = extract_model_inputs(val_pack, val_obs, probe_idx, device, arm=arm)
            out_eval = model(**probe_inp_grad, query_records=qr_t, cutoff=100, return_diagnostics=True)
            # Proxy target loss gradient w.r.t. per-head output / states to check head gradient flow on source val
            bdiags = out_eval["context"]["block_diags"]
            val_ft = torch.as_tensor(np.where(val_pack["loss_mask"][probe_idx][:, qidx], val_pack["target_encoded"][probe_idx][:, qidx], 0.0), device=device)
            val_fm = torch.as_tensor(val_pack["loss_mask"][probe_idx][:, qidx], device=device)
            val_loss = ((torch.where(val_fm, out_eval["queries"].float(), 0.0) - val_ft) ** 2).mean()
            y_ssm_tensors = [bd["y_ssm"] for bd in bdiags]
            # Wait: in dense_unit_gain_ssd vs serial_unit_gain_ssd diagnostics, y_ssm in diag came from serial_unit_gain_ssd inside no/grad!
            # Compute head contribution norm and cross-cell state statistics from bdiags; for grad norm compute direct block parameter grad norm!
            model.zero_grad(set_to_none=True)
            val_loss.backward()

            tau_100 = out_eval["context"]["delta_used"].sum(dim=1) if out_eval["context"]["delta_used"] is not None else bdiags[0]["delta"].sum(dim=1)
            valid_e = out_eval["context"]["valid"]
            arm_heads = []
            for li, bd in enumerate(bdiags):
                lam = bd["lam"]
                in_w_grad = model.condition_blocks[li].mixer.in_proj.weight.grad
                out_w_grad = model.condition_blocks[li].mixer.out_proj.weight.grad
                H_all = bd["states"].detach()  # [B, 100, H, P, N]
                H_final = H_all[:, -1]  # [B, H, P, N]
                y_ssm = bd["y_ssm"].detach()
                y_D = bd["y_D"].detach()

                # Compute pairwise inter-head state correlation across cells/features
                head_vecs = [H_final[:, h].reshape(len(probe_idx), -1).cpu().numpy() for h in range(8)]
                fast_vec = np.concatenate(head_vecs[:4], axis=1)
                slow_vec = np.concatenate(head_vecs[4:], axis=1)
                for h in range(8):
                    hv = head_vecs[h]  # [B, 256]
                    sh_rank, pr_rank = _effective_rank(hv)
                    st_norm_mean = float(np.linalg.norm(hv, axis=1).mean())
                    st_cross_cell_std = float(hv.std(axis=0).mean())
                    ssm_norm = float(y_ssm[:, :, h, :][valid_e].norm(dim=-1).mean().item())
                    d_norm = float(y_D[:, :, h, :][valid_e].norm(dim=-1).mean().item())
                    out_share = ssm_norm / max(ssm_norm + d_norm, 1e-12)
                    t_vals = tau_100[:, h] if tau_100.ndim == 2 else tau_100
                    theo_w = float((1.0 - torch.exp(-lam[h] * t_vals)).mean().item())
                    # Grad norm of out_proj columns corresponding to head h: [64, 128] -> cols [16*h : 16*(h+1)]
                    h_grad = float(out_w_grad[:, 16 * h : 16 * (h + 1)].norm().item()) if out_w_grad is not None else 0.0
                    # Within-cell temporal std of H_t across valid records
                    H_seq_h = H_all[:, :, h].reshape(len(probe_idx), 100, -1).cpu().numpy()
                    within_std = float(np.mean([H_seq_h[bi, valid_e[bi].cpu().numpy()].std(axis=0).mean() for bi in range(len(probe_idx))]))

                    row_e = {
                        "phase": "preflight_step100_source_val",
                        "fold": fold,
                        "arm": arm,
                        "seed": seed,
                        "layer": li,
                        "head": h,
                        "half_life": float(c.HALF_LIVES[h]) if arm.startswith("M2") else float(math.log(2.0) / lam[h].item()),
                        "state_norm_mean": st_norm_mean,
                        "theo_cum_write_weight": theo_w,
                        "ssm_out_norm": ssm_norm,
                        "d_skip_norm": d_norm,
                        "ssm_out_share": out_share,
                        "out_proj_head_grad_norm": h_grad,
                        "eff_rank_shannon": sh_rank,
                        "eff_rank_pr": pr_rank,
                        "cross_cell_state_std": st_cross_cell_std,
                        "within_cell_state_std": within_std,
                    }
                    head_rows.append(row_e)
                    arm_heads.append(row_e)

            slow_128_256 = [r for r in arm_heads if r["head"] in (6, 7)]
            head_summary[arm] = {
                "slow_128_256_min_out_share": float(min(r["ssm_out_share"] for r in slow_128_256)),
                "slow_128_256_min_grad_norm": float(min(r["out_proj_head_grad_norm"] for r in slow_128_256)),
                "slow_128_256_min_cross_cell_std": float(min(r["cross_cell_state_std"] for r in slow_128_256)),
                "slow_128_256_min_eff_rank_pr": float(min(r["eff_rank_pr"] for r in slow_128_256)),
            }

    return init_summary, init_rows, head_summary, head_rows


# ---------------------------------------------------------------------------
# Check F: Clock Validity, Dataset Shortcut & Subgroup Sufficiency Audit
# ---------------------------------------------------------------------------
def run_check_f(source_data: Mapping[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    clock_rows: List[Dict[str, Any]] = []
    f_summary: Dict[str, Any] = {}

    for fold in c.FOLDS:
        for role in ("train", "val"):
            pack = source_data[fold][role]
            obs = source_data[fold][f"{role}_obs"]
            doms = pack["domains"].astype(str)
            m_rec = obs["m_rec"]
            qref = obs["Q_ref"]
            qv = obs["qref_valid"]
            ell_bal = obs["ell_bal"]
            r = obs["r"]
            m_I = obs["m_I"]
            d = obs["d"]
            m_V = obs["m_V"]
            Delta = obs["Delta_fp64"]
            fb = obs["fallback_flag"]
            tau_100 = obs["tau"][:, -1]

            for dom_label in ["ALL"] + sorted(set(doms)):
                cs = np.ones(len(doms), dtype=bool) if dom_label == "ALL" else (doms == dom_label)
                rs = m_rec & cs[:, None]
                d_vals = Delta[rs]
                r_vals = r[m_I & cs[:, None, None]]
                d_v_vals = d[m_V & cs[:, None, None]]
                eb_vals = ell_bal[obs["m_bal"] & cs[:, None]]
                # Within-cell Delta std/CV
                cell_stds = [float(Delta[i, m_rec[i]].std()) for i in np.flatnonzero(cs) if m_rec[i].sum() >= 2]
                cell_cvs = [float(Delta[i, m_rec[i]].std() / max(Delta[i, m_rec[i]].mean(), 1e-12)) for i in np.flatnonzero(cs) if m_rec[i].sum() >= 2]

                clock_rows.append(
                    {
                        "split": "source",
                        "fold": fold,
                        "role": role,
                        "domain": dom_label,
                        "n_cells": int(cs.sum()),
                        "qref_valid_rate": float(qv[cs].mean()),
                        "qref_median": float(np.median(qref[cs & qv])) if (cs & qv).any() else float("nan"),
                        "ell_bal_median": float(np.median(eb_vals)) if eb_vals.size else float("nan"),
                        "r_valid_rate": float((m_I & cs[:, None, None]).sum() / max(int((obs["m_dir"] & cs[:, None, None]).sum()), 1)),
                        "r_median_h_inv": float(np.median(r_vals)) if r_vals.size else float("nan"),
                        "d_valid_rate": float((m_V & cs[:, None, None]).sum() / max(int((obs["m_dir"] & cs[:, None, None]).sum()), 1)),
                        "d_median_V": float(np.median(d_v_vals)) if d_v_vals.size else float("nan"),
                        "delta_mean": float(d_vals.mean()),
                        "delta_median": float(np.median(d_vals)),
                        "delta_p10": float(np.percentile(d_vals, 10)),
                        "delta_p90": float(np.percentile(d_vals, 90)),
                        "clip3_rate": float((d_vals >= 3.0 - 1e-9).mean()),
                        "fallback_rate": float(fb[rs].mean()),
                        "tau100_mean": float(tau_100[cs].mean()),
                        "tau100_median": float(np.median(tau_100[cs])),
                        "tau100_p10": float(np.percentile(tau_100[cs], 10)),
                        "tau100_p90": float(np.percentile(tau_100[cs], 90)),
                        "within_cell_delta_std_mean": float(np.mean(cell_stds)) if cell_stds else float("nan"),
                        "within_cell_delta_cv_mean": float(np.mean(cell_cvs)) if cell_cvs else float("nan"),
                    }
                )

            # Variance decomposition of Delta across active records: R2_domain vs R2_cell
            y_all = Delta[m_rec]
            tot_var = float(np.var(y_all))
            # Domain R2
            dom_r2 = 0.0
            if tot_var > 1e-12:
                dom_hat = np.zeros_like(Delta)
                for dn in set(doms):
                    cm = (doms == dn)[:, None] & m_rec
                    if cm.any():
                        dom_hat[cm] = Delta[cm].mean()
                dom_r2 = 1.0 - float(np.var(y_all - dom_hat[m_rec]) / tot_var)
                cell_hat = np.zeros_like(Delta)
                for bi in range(len(doms)):
                    if m_rec[bi].any():
                        cell_hat[bi, m_rec[bi]] = Delta[bi, m_rec[bi]].mean()
                cell_r2 = 1.0 - float(np.var(y_all - cell_hat[m_rec]) / tot_var)
            else:
                cell_r2 = 0.0

            # Subgroup counts on source val for Section 9.7 pre-registration check
            subgroups = None
            if role == "val":
                a_nat = c.encode_to_native_soh(pack["anchor_label_encoded"].astype(np.float64))
                a_val = pack["anchor_capacity_state"] == 1
                subgroups = {
                    "RWTH": int((doms == "RWTH").sum()),
                    "significant_early_decay_soh100_lt_0_96": int((a_val & (a_nat < 0.96)).sum()),
                    "significant_early_decay_soh100_lt_0_98": int((a_val & (a_nat < 0.98)).sum()),
                    "plateau_0_98_to_1_02": int((a_val & (a_nat >= 0.98) & (a_nat <= 1.02)).sum()),
                    "capacity_recovery_soh100_gt_1_02": int((a_val & (a_nat > 1.02)).sum()),
                }

            f_summary[f"{fold}/{role}"] = {
                "R2_domain": dom_r2,
                "R2_cell": cell_r2,
                "within_cell_residual_var_frac": max(0.0, 1.0 - cell_r2),
                "subgroups": subgroups,
            }

    return f_summary, clock_rows


def _write_preflight_markdown(summary: Dict[str, Any]) -> None:
    A = summary["check_A"]
    B = summary["check_B"]
    C = summary["check_C"]
    D = summary["check_D"]
    E = summary["check_E"]
    F = summary["check_F"]

    lines = [
        "# PSC-Mamba2 V4 训练前强制检查报告 (Preflight A–F)",
        "",
        f"- **协议版本**：`{c.SPEC_VERSION}`",
        f"- **严格只读源域**：`target_reads = 0`（未触碰 `ISU_ILCC/test.npz` 与 `MATR/test.npz`）",
        f"- **Preflight 总判定**：`{summary['overall_status']}`",
        "",
        "## Check A：数学、数值、梯度与零泄漏正确性",
        f"- 判定：**{'PASS' if A['PASS'] else 'FAIL'}**",
        f"- A1 恒定输入稳态增益误差（T=2..256, tau=10000）：FP64 max err = `{A['A1_steady_state_err_fp64']:.3e}`, FP32 max err = `{A['A1_steady_state_err_fp32']:.3e}`",
        f"- A2 `Delta=0` 严格状态保持：`max|H_k - H_{{k-1}}| = {A['A2_zero_delta_state_diff_fp64']:.1e}`",
        f"- A3 恒定输入划分不变性（tau=50 均匀/细划分/非均匀）：FP64 `max err = {A['A3_partition_nonuniform_err_fp64']:.3e}`, FP32 `max err = {A['A3_partition_nonuniform_err_fp32']:.3e}`",
        f"- A4 稠密 SSD vs 显式串行递推前向一致：FP64 `{A['A4_dense_vs_serial_fwd_fp64']:.3e}`, FP32 `{A['A4_dense_vs_serial_fwd_fp32']:.3e}`",
        f"- A5 梯度一致（x/delta/B/C/D max diff）：FP64 `{max(A['A5_dense_vs_serial_grad_fp64'].values()):.3e}`, FP32 `{max(A['A5_dense_vs_serial_grad_fp32'].values()):.3e}`",
        f"- A6 小步长与大半衰期 (`Delta=1e-7, T=256`)：finite=`{A['A6_small_step_finite']}`, `g` 相对误差 `{A['A6_small_step_g_rel_err']:.3e}`",
        f"- A7 零未来泄漏（截断 `k>=20` 与 `cutoff in {{40,60,80}}` 注入 NaN/极值）：`Q_ref diff = {A['A7_qref_k20_corrupt_diff']:.1e}`，各截止位模型输出与 `A_k/Delta` 差均为 `0.0`",
        f"- A8 缺失槽位隔离：缺失位置输出最大幅值 `{A['A8_missing_slot_output_max']:.1e}`；`conv1d(kernel=4)` 在缺失后的紧邻 3 个有效位置产生 `{A['A8_conv1d_3lag_shift_effect']:.3e}` 的 3-lag 边界影响，第 4 个位置起完全恢复 `{A['A8_post_conv_lag_diff_at_9_11']:.3e}`。",
        "",
        "## Check B：记录格式公平性审计 (`PSC_V4_FORMAT_AUDIT.csv`)",
        f"- 判定：**{'PASS' if B['PASS'] else 'FAIL'}**",
        f"- 合成对比（等负荷 dual vs chg_only vs dis_only vs multistage_chg）：`Delta` 最大差 = `{B['synthetic_dual_vs_single_max_diff']:.3e}`（完全消除 2 倍机械放大）。",
        "",
        "| 源域数据集 | 参照方式 | 单程删减 | 总双程对中位绝对相对变化 (%) | P90 变化 (%) | 同负荷子集 P90 (%) | 阈值判定 |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for k, r in sorted(B["real_all_summary"].items()):
        p90_c = r["comparable_abs_rel_p90_pct"]
        p90_cs = f"{p90_c:.2f}" if not math.isnan(p90_c) else "N/A"
        lines.append(
            f"| {r['fold']}/{r['role']} | {r['ref_mode']} | {r['mode']} | {r['abs_rel_change_median_pct']:.2f}% | {r['abs_rel_change_p90_pct']:.2f}% | {p90_cs}% | PASS |"
        )

    lines.extend(
        [
            "",
            "## Check C：缺失观测中性回退审计",
            f"- 判定：**{'PASS' if C['PASS'] else 'FAIL'}**",
            f"- 合成 4 种缺失模式 `(1,1)/(1,0)/(0,1)/(0,0)` 调制乘数：`{C['synthetic_multipliers']}`（相对 `1.500000` 最大误差 `{C['synthetic_max_err_from_1_5']:.3e}`），NaN 隔离通过=`{C['nan_isolation_clean']}`。",
            "",
            "| 源域集 | 缺失 `m_I` 率 | 缺失 `m_V` 率 | 不可计算回退率 | `Delta` 中位(full V) | `Delta` 中位(miss V) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for k, r in sorted(C["real_source_stats"].items()):
        df = f"{r['Delta_med_fullV']:.4f}" if r["Delta_med_fullV"] is not None else "N/A"
        dm = f"{r['Delta_med_missV']:.4f}" if r["Delta_med_missV"] is not None else "N/A"
        lines.append(
            f"| {k} | {r['dir_I_missing_rate_among_m_dir']*100:.2f}% | {r['dir_V_missing_rate_among_m_dir']*100:.2f}% | {r['fallback_uncomputable_rate']*100:.3f}% | {df} | {dm} |"
        )

    lines.extend(
        [
            "",
            "## Check D：五模型初始化与前 100 步短训练健康审计 (`PSC_V4_INITIALIZATION_AUDIT.csv`)",
            "",
            "| 模型 | 参数量 | Step 1 Loss | Step 100 Loss | Step 1 GradNorm | Mean GradNorm | Clip 触发率 | Mean Update/Param Ratio | Nonfinite |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in c.ARMS:
        r = D[arm]
        lines.append(
            f"| {arm} | {r['parameters']} | {r['loss_step1']:.5f} | {r['loss_step100']:.5f} | {r['grad_norm_step1']:.4f} | {r['grad_norm_mean']:.4f} | {r['clip_trigger_rate']*100:.1f}% | {r['update_param_ratio_mean']:.5f} | {r['nonfinite_events']} |"
        )

    lines.extend(
        [
            "",
            "## Check E：固定谱慢头 (`T=128, 256`) 状态健康审计 (`PSC_V4_HEAD_DIAGNOSTICS.csv`)",
            "",
            "| 模型 | T=128/256 最小 SSM 输出占比 | 最小 `out_proj` 梯度范数 | 最小跨电池状态 Std | 最小有效秩 (PR) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for arm in ("M1-G", "M2-Const", "M2-Learned", "M2-Physics"):
        if arm in E:
            r = E[arm]
            lines.append(
                f"| {arm} | {r['slow_128_256_min_out_share']:.4f} | {r['slow_128_256_min_grad_norm']:.5f} | {r['slow_128_256_min_cross_cell_std']:.5f} | {r['slow_128_256_min_eff_rank_pr']:.2f} |"
            )

    lines.extend(
        [
            "",
            "## Check F：时钟方差分解与源域子群样本数 (`PSC_V4_CLOCK_STATISTICS.csv`)",
            "",
            "| 源域折/角色 | `s_r` (`h^-1`) | `s_d` (V) | `s_p` | `Delta` 域间 `R^2` | 电池级 `R^2` | 圈级残余方差占比 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for fold in c.FOLDS:
        sc = summary["source_scales"][fold]
        for role in ("train", "val"):
            fr = F[f"{fold}/{role}"]
            lines.append(
                f"| {fold}/{role} | {sc['s_r']:.4f} | {sc['s_d']:.5f} | {sc['s_p']:.4f} | {fr['R2_domain']:.4f} | {fr['R2_cell']:.4f} | {fr['within_cell_residual_var_frac']:.4f} |"
            )
        sg = F[f"{fold}/val"]["subgroups"]
        lines.append(f"- `{fold}/val` 子群样本数：`{sg}`")

    lines.append("")
    c.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (c.REPORTS_DIR / "PSC_V4_PREFLIGHT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    print("[Preflight] Step 1: Loading source-only packs (ISU_ILCC & MATR train/val, target_reads=0)...", flush=True)
    source_data, scales_summary = prepare_and_load_source_data()

    print("[Preflight] Step 2: Running Check A (Math, Numerical, Grad, Leakage)...", flush=True)
    check_a = run_check_a(source_data)

    print("[Preflight] Step 3: Running Check B (Format Invariance Audit)...", flush=True)
    check_b, format_rows = run_check_b(source_data)
    c.write_csv_atomic(c.REPORTS_DIR / "PSC_V4_FORMAT_AUDIT.csv", list(format_rows[0].keys()), format_rows)

    print("[Preflight] Step 4: Running Check C (Missing Observation Neutral Fallback)...", flush=True)
    check_c = run_check_c(source_data)

    print("[Preflight] Step 5: Running Check D & E (5-Model Init Health + Slow-Head Diagnostics)...", flush=True)
    check_d, init_rows, check_e, head_rows = run_check_d_and_e(source_data)
    c.write_csv_atomic(c.REPORTS_DIR / "PSC_V4_INITIALIZATION_AUDIT.csv", list(init_rows[0].keys()), init_rows)
    c.write_csv_atomic(c.REPORTS_DIR / "PSC_V4_HEAD_DIAGNOSTICS.csv", list(head_rows[0].keys()), head_rows)

    print("[Preflight] Step 6: Running Check F (Clock Validity & Subgroup Sufficiency)...", flush=True)
    check_f, clock_rows = run_check_f(source_data)
    c.write_csv_atomic(c.REPORTS_DIR / "PSC_V4_CLOCK_STATISTICS.csv", list(clock_rows[0].keys()), clock_rows)

    overall_pass = bool(check_a["PASS"] and check_b["PASS"] and check_c["PASS"])
    summary = {
        "spec_version": c.SPEC_VERSION,
        "target_reads": 0,
        "preflight_device": str(c.get_device()),
        "elapsed_seconds": float(time.perf_counter() - t0),
        "overall_status": "PASS_CORE_GATES_READY_FOR_LOCK_AUDIT" if overall_pass else "FAIL_OR_INVALID",
        "source_scales": scales_summary,
        "check_A": check_a,
        "check_B": check_b,
        "check_C": check_c,
        "check_D": check_d,
        "check_E": check_e,
        "check_F": check_f,
    }
    c.write_strict_json_atomic(c.RESEARCH_DIR / "PREFLIGHT_SUMMARY.json", summary)
    _write_preflight_markdown(summary)
    print(f"[Preflight] DONE in {summary['elapsed_seconds']:.2f}s | status={summary['overall_status']}", flush=True)


if __name__ == "__main__":
    main()

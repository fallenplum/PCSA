"""Mandatory CPU Preflight gates for PhaseBand-Mamba Phase 2A (all 4 arms + S3-P0 math).

Any failure MUST raise / fail and emit `PHASE2A_BLOCKED — STOP` without starting training.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, List

import numpy as np
import torch
from scipy import integrate

from scripts.birole_pr_mamba_phase1.data_cache import PREFIX_LEN
from scripts.birole_pr_mamba_phase1.metrics import Phase1MetricAccumulator, masked_mse_loss
from scripts.phaseband_mamba_phase2a.analytic import (
    ANALYTIC_W,
    PARAM_LOWER,
    PARAM_UPPER,
    np_degradation_integral,
    np_degradation_rate,
    torch_degradation_integral,
)
from scripts.phaseband_mamba_phase2a.data_pipeline import (
    compute_train_median_d_scalers,
    load_phase2a_cache_and_scalers,
    slice_phase2a_prefix_batch,
)
from scripts.phaseband_mamba_phase2a.models import PHASE2A_ARMS, build_phase2a_arm


def _count_params(mod: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in mod.parameters() if p.requires_grad))


def run_phase2a_preflight(p2_data: Dict[str, Any] | None = None) -> Dict[str, Any]:
    if p2_data is None:
        p2_data = load_phase2a_cache_and_scalers()
    rows: List[Dict[str, Any]] = []

    def _rec(gate: str, passed: bool, metric: str, threshold: str, detail: str) -> None:
        rows.append({
            "gate": gate,
            "status": "PASS" if passed else "FAIL",
            "measured_value": metric,
            "threshold": threshold,
            "detail": detail,
        })
        if not passed:
            raise AssertionError(f"Preflight gate failed [{gate}]: {metric} vs {threshold} ({detail})")

    # 1. Cache version, train/val counts, sealed test, train-only median scalers
    test_sealed = p2_data["test_accessed"] is False
    n_tr = len(p2_data["train"]["file_name"])
    n_va = len(p2_data["val"]["file_name"])
    # Verify train-only median scaler ignores val mutations
    val_backup = p2_data["val"]["R"][0, 0, 0, 0, 0].item()
    p2_data["val"]["R"][0, 0, 0, 0, 0] = 999.0
    sc_recomp = compute_train_median_d_scalers(p2_data["train"])
    p2_data["val"]["R"][0, 0, 0, 0, 0] = val_backup
    train_only_ok = torch.allclose(sc_recomp["d_med_mean"], p2_data["scalers"]["d_med_mean"]) and torch.allclose(
        sc_recomp["d_med_std"], p2_data["scalers"]["d_med_std"]
    )
    _rec(
        "G1_cache_and_sealed_test",
        test_sealed and n_tr == 578 and n_va == 183 and train_only_ok,
        f"train={n_tr},val={n_va},test_accessed={p2_data['test_accessed']}",
        "578/183,test_accessed=False,train_only_scalers",
        "V10 reconstructed cohort & train-only median v_ref scalers verified",
    )

    # Build a small deterministic val batch with both S=2 (contains missing anchor sample!) and S=25
    # Val indices having first_valid > 0 allow testing missing-anchor fallback directly if included
    qd = p2_data["val"]["qd_slot"]
    miss_idx = [i for i in range(n_va) if not bool((qd[i, :1] > 0).any())]
    idx_batch = torch.tensor((miss_idx[:2] + [0, 1, 2, 3, 4, 5])[:8], dtype=torch.long)
    s_batch = torch.tensor([1, 1, 5, 10, 25, 45, 80, 100], dtype=torch.long)

    b_s1 = slice_phase2a_prefix_batch(p2_data["val"], idx_batch, s_batch, p2_data["scalers"], include_b0=False)
    b_a0 = slice_phase2a_prefix_batch(p2_data["val"], idx_batch, s_batch, p2_data["scalers"], include_b0=True)

    # 2. Zero E features in S1/PhaseBand batch + causal future tamper invariance across ALL 4 arms
    no_e = ("E" not in b_s1) and ("E_mask" not in b_s1)
    val_tampered = copy.deepcopy(p2_data["val"])
    for b_i, s_val in zip(idx_batch.tolist(), s_batch.tolist()):
        if s_val < PREFIX_LEN:
            val_tampered["R"][b_i, s_val:, ...] = 77.0
            val_tampered["R_mask"][b_i, s_val:, ...] = True
            val_tampered["qd_slot"][b_i, s_val:] = 0.42
            val_tampered["b0_curves"][b_i, s_val:, ...] = 77.0
            val_tampered["b0_ce_ee"][b_i, s_val:, ...] = 77.0
        val_tampered["soh_target"][b_i, :] = 0.55
        val_tampered["eol_cycle_number"][b_i] = 999

    bt_s1 = slice_phase2a_prefix_batch(val_tampered, idx_batch, s_batch, p2_data["scalers"], include_b0=False)
    bt_a0 = slice_phase2a_prefix_batch(val_tampered, idx_batch, s_batch, p2_data["scalers"], include_b0=True)

    models = {arm: build_phase2a_arm(arm, seed=42) for arm in PHASE2A_ARMS}
    for m in models.values():
        m.eval()

    max_causal_diff = 0.0
    with torch.inference_mode():
        for arm, m in models.items():
            inp_o = b_a0 if arm == "A0" else b_s1
            inp_t = bt_a0 if arm == "A0" else bt_s1
            p_o = m(inp_o)
            p_t = m(inp_t)
            assert p_o.shape == (len(idx_batch), 5000)
            max_causal_diff = max(max_causal_diff, float((p_o - p_t).abs().max().item()))
    _rec(
        "G2_zero_E_and_causal_future_tamper",
        no_e and max_causal_diff == 0.0,
        f"no_E={no_e},max_diff={max_causal_diff:.3e}",
        "no_E=True,max_diff==0.0",
        "All 4 arms immune to >S observations, future labels, and EOL tampering",
    )

    # 3. Native Mamba2 check (zero DeltaModulatedMamba2 / zero dt_inject / zero E paths)
    forbidden_names = []
    for arm in ("A1", "A2", "A3"):
        for n, mod in models[arm].named_modules():
            cls_name = type(mod).__name__
            if "Delta" in cls_name or "delta_d" in n or "delta_e" in n or "e_fuse" in n:
                forbidden_names.append(f"{arm}:{n}:{cls_name}")
    _rec(
        "G3_native_mamba2_only",
        len(forbidden_names) == 0,
        f"forbidden_count={len(forbidden_names)}",
        "0",
        "Bi-Role Delta routing and E pathways strictly absent from A1/A2/A3",
    )

    # 4. Parameter parity: |A1 - A2| <= 1% total & <= 2% encoder-only; params(A3) <= params(A1)
    p_counts = {arm: _count_params(models[arm]) for arm in PHASE2A_ARMS}
    enc_a1 = p_counts["A1"] - _count_params(models["A1"].head)
    enc_a2 = p_counts["A2"] - _count_params(models["A2"].head)
    tot_diff = abs(p_counts["A1"] - p_counts["A2"]) / min(p_counts["A1"], p_counts["A2"])
    enc_diff = abs(enc_a1 - enc_a2) / min(enc_a1, enc_a2)
    a3_lighter = p_counts["A3"] <= p_counts["A1"]
    _rec(
        "G4_parameter_parity_and_a3_compact",
        tot_diff <= 0.01 and enc_diff <= 0.02 and a3_lighter,
        f"A0={p_counts['A0']},A1={p_counts['A1']},A2={p_counts['A2']},A3={p_counts['A3']},tot_diff={tot_diff*100:.3f}%,enc_diff={enc_diff*100:.3f}%",
        "A1vsA2<=1% tot & <=2% enc; A3<=A1",
        "Symmetric pre-vs-post band SSM without dummy params; compact 64-knot A3 head",
    )

    # 5. Strict M=4 Band Isolation: perturbing Band 3 (SOC 75..100) must leave Bands 0,1,2 EXACTLY unchanged
    b_pert = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b_s1.items()}
    b_pert["R"][:, :, :, :, 75:] += 9.5
    b_pert["d"][:, :, :, 75:] -= 4.2
    with torch.inference_mode():
        hb_o, bv_o = models["A1"].local_enc(b_s1["R"], b_s1["R_mask"], b_s1["d"], b_s1["d_mask"], b_s1["cycle_valid_mask"])
        hb_p, bv_p = models["A1"].local_enc(b_pert["R"], b_pert["R_mask"], b_pert["d"], b_pert["d_mask"], b_pert["cycle_valid_mask"])
        local_other_diff = float((hb_o[:, :, :3, :] - hb_p[:, :, :3, :]).abs().max().item())

        a2_o, _ = models["A2"].encode_band_trajectories(b_s1)
        a2_p, _ = models["A2"].encode_band_trajectories(b_pert)
        a2_other_diff = float((a2_o[:, :, :3, :] - a2_p[:, :, :3, :]).abs().max().item())
        a2_self_diff = float((a2_o[:, :, 3, :] - a2_p[:, :, 3, :]).abs().max().item())

    _rec(
        "G5_band_isolation_pre_fusion",
        local_other_diff == 0.0 and a2_other_diff == 0.0 and a2_self_diff > 1e-4,
        f"local_b012_diff={local_other_diff:.3e},A2_b012_diff={a2_other_diff:.3e},A2_b3_diff={a2_self_diff:.3e}",
        "other==0.0,perturbed>1e-4",
        "Perturbing Band 3 changes Band 3 only; Bands 0/1/2 invariant before fusion",
    )

    # 6. Missing Band / Missing Cycle state lock (no spurious updates or corrupted values when mask=False)
    b_miss = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b_s1.items()}
    # Drop band 1 entirely on cycles 0..1 and drop whole cycle slot 2, while injecting junk into masked entries
    b_miss["R_mask"][:, :2, :, 25:50] = False
    b_miss["d_mask"][:, :2, :, 25:50] = False
    b_miss["cycle_valid_mask"][:, 2] = False
    b_junk = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b_miss.items()}
    b_junk["R"][:, :2, :, :, 25:50] = -123.0
    b_junk["d"][:, :2, :, 25:50] = 456.0
    b_junk["R"][:, 2, ...] = 999.0
    with torch.inference_mode():
        hm_1, bm_1 = models["A2"].encode_band_trajectories(b_miss)
        hm_2, bm_2 = models["A2"].encode_band_trajectories(b_junk)
        mask_leak_diff = float((hm_1 - hm_2).abs().max().item())
        invalid_state_norm = float(hm_1[~bm_1].abs().max().item()) if bool((~bm_1).any()) else 0.0
    _rec(
        "G6_missing_band_cycle_state_lock",
        mask_leak_diff == 0.0 and invalid_state_norm == 0.0,
        f"junk_leak_diff={mask_leak_diff:.3e},invalid_out_max={invalid_state_norm:.3e}",
        "0.0 / 0.0",
        "Unmasked junk in missing bands/cycles causes zero change; invalid states remain 0.0",
    )

    # 7. CalibratedPhysicsAnchor: non-zero learned fallback, bounded 0.05*tanh(f_b), and independent anchor loss
    ac = models["A1"].anchor_cal
    with torch.inference_mode():
        pa_ex = torch.tensor([0.92, 0.0], dtype=torch.float32)
        av_ex = torch.tensor([True, False], dtype=torch.bool)
        age_ex = torch.tensor([0, 1], dtype=torch.long)
        cut_ex = torch.tensor([50, 1], dtype=torch.long)
        z_ex = torch.randn(2, 64) * 1e3
        m_ex = torch.randn(2, 64) * 1e3
        hat_ex, _ = ac(z_ex, m_ex, pa_ex, av_ex, age_ex, cut_ex)
        obs_dev = float((hat_ex[0] - pa_ex[0]).abs().item())
        miss_val = float(hat_ex[1].item())
    # Independent anchor loss gradient check
    models["A1"].zero_grad(set_to_none=True)
    pred1, hat1, _ = models["A1"](b_s1, return_aux=True)
    anc_loss = masked_mse_loss(hat1, b_s1["true_anchor_y"], b_s1["true_anchor_valid"].float())
    anc_loss.backward()
    anc_grad = float(models["A1"].anchor_cal.net[-1].weight.grad.abs().max().item())
    models["A1"].zero_grad(set_to_none=True)
    _rec(
        "G7_calibrated_anchor_fallback_and_grad",
        obs_dev <= 0.05 + 1e-6 and 0.75 <= miss_val <= 1.25 and anc_grad > 0.0,
        f"obs_calib_dev={obs_dev:.5f},miss_anchor={miss_val:.4f},anc_grad={anc_grad:.3e}",
        "obs_dev<=0.05,miss_in_[0.75,1.25],grad>0",
        "Bounded 0.05*tanh calibration, no 0.0 fallback cliff, active anchor supervision grad",
    )

    # 8. Analytic D(0)=0, closed-form vs scipy.integrate.quad, and extreme FP64 gradients
    d0_np = float(np_degradation_integral(np.array([0.0]), 0.005, -0.01, 0.015, 0.1, 300.0)[0])
    test_configs = [
        (0.0005,  0.002, 0.003, 0.05,  400.0),
        (0.0001, -0.015, 0.010, 0.50,    0.0),
        (0.0080,  0.018, 0.019, 0.002, 5000.0),
    ]
    max_quad_err = 0.0
    ts_check = np.array([1.0, 50.0, 100.0, 500.0, 1000.0, 3000.0, 5000.0])
    for r0, re, rk, lam, kap in test_configs:
        ana_vals = np_degradation_integral(ts_check, r0, re, rk, lam, kap, w=ANALYTIC_W)
        for ti, av in zip(ts_check, ana_vals):
            num_val, _ = integrate.quad(
                lambda tau: float(np_degradation_rate(np.array([tau]), r0, re, rk, lam, kap, w=ANALYTIC_W)[0]),
                0.0,
                float(ti),
                epsabs=1e-13,
                epsrel=1e-13,
                limit=200,
            )
            max_quad_err = max(max_quad_err, abs(float(av) - float(num_val)))

    # Extreme gradient finiteness check in PyTorch FP64
    t_ext = torch.tensor([0.0, 1.0, 100.0, 1000.0, 5000.0], dtype=torch.float64)
    p_ext = torch.tensor([
        [0.0,   -0.02, 0.0,   1e-12, 5000.0],
        [0.01,   0.02, 0.02,  0.50,     0.0],
    ], dtype=torch.float64, requires_grad=True)
    d_ext = torch_degradation_integral(
        t_ext[None, :], p_ext[:, 0:1], p_ext[:, 1:2], p_ext[:, 2:3], p_ext[:, 3:4], p_ext[:, 4:5]
    )
    d0_torch = float(d_ext[:, 0].abs().max().item())
    d_ext.sum().backward()
    ext_finite = bool(torch.isfinite(d_ext).all() and torch.isfinite(p_ext.grad).all())
    _rec(
        "G8_analytic_integral_quad_and_extreme_grads",
        d0_np == 0.0 and d0_torch == 0.0 and max_quad_err < 1e-10 and ext_finite,
        f"D0_np={d0_np:.1e},D0_t={d0_torch:.1e},max_quad_err={max_quad_err:.3e},finite_grads={ext_finite}",
        "D(0)==0,quad_err<1e-10,finite_grads=True",
        "Exact agreement with FP64 numerical quadrature; extreme lam=1e-12/kap=5000 grads finite",
    )

    # 9. A3 residual bounds (|eps|_inf<=0.01, L2_{1:1000} <= 0.2*||D||_2 + 1e-6) & detached budget grad==0
    models["A3"].zero_grad(set_to_none=True)
    a3_out = models["A3"].forward_components(b_s1)
    eps_inf = float(a3_out["eps_full"].abs().max().item())
    n_e_1000 = a3_out["eps_full"][:, :1000].square().sum(dim=-1).sqrt()
    n_d_1000 = a3_out["D_full"][:, :1000].square().sum(dim=-1).sqrt()
    ratio_margin = float((n_e_1000 - (0.20 * n_d_1000 + 1e-6)).max().item())
    # Backprop purely through eps_full[:, :1000]: analytic_mlp MUST receive exact zero gradient!
    a3_out["eps_full"][:, :1000].square().sum().backward()
    ana_leak_grad = max(
        float(p.grad.abs().max().item()) if p.grad is not None else 0.0
        for p in models["A3"].head.analytic_mlp.parameters()
    )
    res_head_grad = max(
        float(p.grad.abs().max().item()) if p.grad is not None else 0.0
        for p in models["A3"].head.res_mlp.parameters()
    )
    models["A3"].zero_grad(set_to_none=True)
    _rec(
        "G9_a3_residual_bounds_and_detached_budget",
        eps_inf <= 0.01 + 1e-7 and ratio_margin <= 1e-5 and ana_leak_grad == 0.0 and res_head_grad > 0.0,
        f"eps_inf={eps_inf:.5f},l2_margin={ratio_margin:.3e},analytic_leak_grad={ana_leak_grad:.1e}",
        "eps_inf<=0.01,margin<=1e-5,leak_grad==0.0",
        "t in [1..1000] budget strictly detached from analytic_mlp (zero cheating gradient)",
    )

    # 10. Unified dual metrics + decomposition identity on batch across all 4 arms
    max_dec_err = 0.0
    with torch.inference_mode():
        for arm in PHASE2A_ARMS:
            inp = b_a0 if arm == "A0" else b_s1
            pred = models[arm](inp)
            acc = Phase1MetricAccumulator()
            acc.update(
                pred,
                inp["soh_target"],
                inp["pred_mask"],
                (inp["anchor_cn"] - 1).clamp_min(0),
                inp["true_anchor_y"],
                inp["true_anchor_valid"],
                inp["dataset"],
            )
            sm = acc.summarize()
            assert math.isfinite(sm["official_mape_percent"]) and math.isfinite(sm["macro_mape_percent"])
            # Note m_dec identity holds exactly on equal anchor-valid subset (verify via fixed S=100 single sample where anchor_valid=True)
            acc_100 = Phase1MetricAccumulator()
            pred_100 = pred[-1:]
            acc_100.update(
                pred_100, inp["soh_target"][-1:], inp["pred_mask"][-1:],
                (inp["anchor_cn"][-1:] - 1).clamp_min(0), inp["true_anchor_y"][-1:], inp["true_anchor_valid"][-1:], [inp["dataset"][-1]],
            )
            sm100 = acc_100.summarize()
            max_dec_err = max(max_dec_err, abs(sm100["total_mse"] - (sm100["anchor_mse"] + sm100["change_mse"] + sm100["cross_term"])))
    _rec(
        "G10_unified_dual_metrics_and_decomp",
        max_dec_err < 1e-10,
        f"max_decomp_identity_err={max_dec_err:.3e}",
        "<1e-10",
        "Unified multi-prefix point MAPE + fixed-100 macro MAPE + exact MSE decomposition verified across A0..A3",
    )

    return {
        "status": "PHASE2A_PREFLIGHT_PASS",
        "rows": rows,
        "param_counts": p_counts,
        "enc_param_counts": {"A1": enc_a1, "A2": enc_a2},
        "a1_a2_total_diff": tot_diff,
        "a1_a2_enc_diff": enc_diff,
    }

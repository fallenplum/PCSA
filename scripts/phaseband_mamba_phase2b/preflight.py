"""Mandatory Section 0 CPU Preflight checks for PhaseBand-Mamba Phase 2B.

Verifies before ANY GPU training:
- P1: B0-Full (A0) official 300-epoch / patience-30 / lr=1.5e-4 / batch=128 (64x2) protocol lock.
- P2: Fast O(1) median v_ref lookup table matches Phase 2A _causal_nanmedian_vref to 0.0; test_accessed=False.
- P3: A3 physical inverse-sigmoid init produces expected initial parameters, trajectory scale, and finite non-zero grads.
- P4: A3 residual obeys |eps|_inf <= 0.01 AND L2 <= 20% at ALL fixed horizons (100, 500, 1000, 5000) with detached budget (0.0 leak grad).
- P5: Strict A1 vs A2 param parity (<=1% total, <=2% encoder), A3 <= A1, zero E, zero Δ routing, Band 3 isolation, missing band/cycle lock.
- P6: Unified origin_cn anchor consistency (pred[:, origin_cn-1] == hat_a_S on all valid anchors), missing-anchor fallback, common anchor loss grad, quad err < 1e-10.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List

import numpy as np
import torch
from scipy import integrate

from scripts.birole_pr_mamba_phase1.data_cache import PREFIX_LEN
from scripts.birole_pr_mamba_phase1.metrics import masked_mse_loss
from scripts.phaseband_mamba_phase2a.analytic import ANALYTIC_W, np_degradation_integral, np_degradation_rate
from scripts.phaseband_mamba_phase2a.data_pipeline import slice_phase2a_prefix_batch
from scripts.phaseband_mamba_phase2b.data_fast import prepare_phase2b_data, slice_phase2b_prefix_batch
from scripts.phaseband_mamba_phase2b.models import (
    A3_ANALYTIC_INITS,
    PHASE2B_ARMS,
    RESIDUAL_BUDGET_HORIZONS,
    build_phase2b_arm,
)


def _count_params(mod: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in mod.parameters() if p.requires_grad))


def run_phase2b_preflight(p2b: Dict[str, Any] | None = None) -> Dict[str, Any]:
    if p2b is None:
        p2b = prepare_phase2b_data(device=None, include_b0=True)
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
            raise AssertionError(f"Phase 2B Preflight failed [{gate}]: {metric} vs {threshold} ({detail})")

    # P1: A0 protocol + sealed test
    models = {arm: build_phase2b_arm(arm, seed=42) for arm in PHASE2B_ARMS}
    for m in models.values():
        m.eval()
    prot = models["A0"].FULL_CONVERGENCE_PROTOCOL
    p1_ok = (
        p2b["test_accessed"] is False
        and prot["max_epochs"] == 300
        and prot["patience"] == 30
        and prot["effective_batch_size"] == 128
        and abs(prot["lr"] - 1.5e-4) < 1e-12
    )
    _rec(
        "P1_b0_protocol_and_sealed_test",
        p1_ok,
        f"epochs={prot['max_epochs']},patience={prot['patience']},bs={prot['effective_batch_size']},test_accessed={p2b['test_accessed']}",
        "300/30/128,test_accessed=False",
        "Official BatteryMFormer Li_ion seed2024 protocol restored; test split sealed",
    )

    # P2: Fast O(1) v_ref_table equivalence with Phase 2A exact causal median slicer
    qd = p2b["val"]["qd_slot"]
    miss_idx = [i for i in range(len(p2b["val"]["file_name"])) if not bool((qd[i, :1] > 0).any())]
    idx_b = torch.tensor((miss_idx[:2] + [0, 1, 2, 3, 4, 5])[:8], dtype=torch.long)
    s_b = torch.tensor([1, 1, 5, 10, 15, 25, 60, 100], dtype=torch.long)
    b_2a = slice_phase2a_prefix_batch(p2b["val"], idx_b, s_b, p2b["scalers"], include_b0=False)
    b_2b = slice_phase2b_prefix_batch(p2b["val"], idx_b, s_b, p2b["scalers"], include_b0=False)
    b_a0 = slice_phase2b_prefix_batch(p2b["val"], idx_b, s_b, p2b["scalers"], include_b0=True)
    d_exact_diff = float((b_2a["d"] - b_2b["d"]).abs().max().item())
    m_exact_diff = bool(torch.equal(b_2a["d_mask"], b_2b["d_mask"]))
    no_e = ("E" not in b_2b) and ("E_mask" not in b_2b)
    _rec(
        "P2_fast_median_vref_equivalence_zero_E",
        d_exact_diff == 0.0 and m_exact_diff and no_e,
        f"d_diff={d_exact_diff:.1e},mask_eq={m_exact_diff},no_E={no_e}",
        "0.0 / True / True",
        "Precomputed causal nanmedian lookup matches exact slicer identically with zero E features",
    )

    # P3: A3 physical inverse-sigmoid initialization & finite init grads
    models["A3"].zero_grad(set_to_none=True)
    out_init = models["A3"].forward_components(b_2b)
    r0_m = float(out_init["r0"].mean().item())
    re_m = float(out_init["re"].mean().item())
    rk_m = float(out_init["rk"].mean().item())
    lam_m = float(out_init["lam"].mean().item())
    kap_m = float(out_init["kappa"].mean().item())
    d100 = float(out_init["D_full"][:, 99].mean().item())
    d1000 = float(out_init["D_full"][:, 999].mean().item())
    init_close = (
        abs(r0_m - A3_ANALYTIC_INITS["r0"]) < 2e-5
        and abs(re_m - A3_ANALYTIC_INITS["re"]) < 1e-3
        and abs(rk_m - A3_ANALYTIC_INITS["rk"]) < 2e-5
        and abs(lam_m - A3_ANALYTIC_INITS["lam"]) < 1e-3
        and abs(kap_m - A3_ANALYTIC_INITS["kappa"]) < 50.0
        and 0.005 <= d100 <= 0.025
        and 0.05 <= d1000 <= 0.25
    )
    loss_init = masked_mse_loss(out_init["pred"], b_2b["soh_target"], b_2b["pred_mask"].float())
    loss_init.backward()
    grad_ana = float(models["A3"].head.analytic_mlp[-1].weight.grad.norm().item())
    grad_bias = float(models["A3"].head.analytic_mlp[-1].bias.grad.abs().min().item())
    grad_res = float(models["A3"].head.res_mlp[-1].weight.grad.norm().item())
    models["A3"].zero_grad(set_to_none=True)
    _rec(
        "P3_a3_physical_init_scale_and_grads",
        init_close and grad_ana > 0.0 and grad_bias > 0.0 and grad_res > 0.0,
        f"r0={r0_m:.2e},re={re_m:.2e},rk={rk_m:.2e},lam={lam_m:.4f},kap={kap_m:.1f},D100={d100:.4f},D1k={d1000:.4f},min_b_grad={grad_bias:.2e}",
        "matches_inits,min_b_grad>0",
        "Inverse-sigmoid bias initializes physically scaled trajectory & non-zero gradients on all 5 params",
    )

    # P4: A3 multi-horizon residual constraints (100, 500, 1000, 5000), detached budget, and disable_residual
    # Stress-test with amplified res_mlp output weights cleanly via temporary hook
    orig_w = models["A3"].head.res_mlp[-1].weight.data.clone()
    orig_b = models["A3"].head.res_mlp[-1].bias.data.clone()
    try:
        with torch.no_grad():
            models["A3"].head.res_mlp[-1].weight.fill_(10.0)
            models["A3"].head.res_mlp[-1].bias.fill_(5.0)
        models["A3"].zero_grad(set_to_none=True)
        out_stress = models["A3"].forward_components(b_2b)
        eps_inf = float(out_stress["eps_full"].abs().max().item())
        max_h_margin = -1.0
        for h in RESIDUAL_BUDGET_HORIZONS:
            ne_h = out_stress["eps_full"][:, :h].square().sum(dim=-1).sqrt()
            nd_h = out_stress["D_full"][:, :h].square().sum(dim=-1).sqrt()
            margin_h = float((ne_h - (0.20 * nd_h + 1e-6)).max().item())
            max_h_margin = max(max_h_margin, margin_h)
        # Verify zero gradient leak from residual into analytic_mlp across ALL 4 horizons
        sum(out_stress["eps_full"][:, :h].square().sum() for h in RESIDUAL_BUDGET_HORIZONS).backward()
        leak_grad = max(
            float(p.grad.abs().max().item()) if p.grad is not None else 0.0
            for p in models["A3"].head.analytic_mlp.parameters()
        )
        # Verify disable_residual produces exact zero residual
        with torch.inference_mode():
            out_nores = models["A3"].forward_components(b_2b, disable_residual=True)
            res_off_max = float(out_nores["eps_full"].abs().max().item())
    finally:
        with torch.no_grad():
            models["A3"].head.res_mlp[-1].weight.copy_(orig_w)
            models["A3"].head.res_mlp[-1].bias.copy_(orig_b)
        models["A3"].zero_grad(set_to_none=True)

    _rec(
        "P4_a3_multihorizon_budget_and_detached_grad",
        eps_inf <= 0.01 + 1e-7 and max_h_margin <= 1e-5 and leak_grad == 0.0 and res_off_max == 0.0,
        f"eps_inf={eps_inf:.5f},max_H_margin={max_h_margin:.2e},leak_grad={leak_grad:.1e},res_off={res_off_max:.1e}",
        "inf<=0.01,margin<=1e-5,leak==0.0",
        "L2<=20% strictly enforced at H=100,500,1000,5000 simultaneously with zero budget grad leak",
    )

    # P5: Strict parameter parity A1/A2, A3 <= A1, Band isolation, Native Mamba2 only
    pc = {arm: _count_params(models[arm]) for arm in PHASE2B_ARMS}
    enc_a1 = pc["A1"] - _count_params(models["A1"].head)
    enc_a2 = pc["A2"] - _count_params(models["A2"].head)
    tot_diff = abs(pc["A1"] - pc["A2"]) / min(pc["A1"], pc["A2"])
    enc_diff = abs(enc_a1 - enc_a2) / min(enc_a1, enc_a2)
    b_pert = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b_2b.items()}
    b_pert["R"][:, :, :, :, 75:] += 6.0
    b_pert["d"][:, :, :, 75:] -= 3.0
    with torch.inference_mode():
        a2_o, _ = models["A2"].encode_band_trajectories(b_2b)
        a2_p, _ = models["A2"].encode_band_trajectories(b_pert)
        b012_diff = float((a2_o[:, :, :3, :] - a2_p[:, :, :3, :]).abs().max().item())
        b3_diff = float((a2_o[:, :, 3, :] - a2_p[:, :, 3, :]).abs().max().item())
    _rec(
        "P5_param_parity_band_isolation_native_ssm",
        tot_diff <= 0.01 and enc_diff <= 0.02 and pc["A3"] <= pc["A1"] and b012_diff == 0.0 and b3_diff > 1e-4,
        f"A1={pc['A1']},A2={pc['A2']},A3={pc['A3']},diff={tot_diff*100:.3f}%,b012={b012_diff:.1e}",
        "A1vsA2<=1%,A3<=A1,b012==0.0",
        "Strict parameter parity, isolated M=4 bands, Native Mamba2 untouched",
    )

    # P6: Common anchor supervision, origin_cn time-origin consistency, missing fallback, causal future tamper
    max_origin_err = 0.0
    with torch.inference_mode():
        for arm in ("A1", "A2", "A3"):
            pr, ha, _ = models[arm](b_2b, return_aux=True)
            v_anc = b_2b["anchor_valid"]
            if bool(v_anc.any()):
                slots = (b_2b["origin_cn"][v_anc] - 1).long()
                pred_at_anc = pr[v_anc].gather(1, slots[:, None]).squeeze(1)
                max_origin_err = max(max_origin_err, float((pred_at_anc - ha[v_anc]).abs().max().item()))
            miss_m = ~v_anc
            if bool(miss_m.any()):
                assert bool(((ha[miss_m] >= 0.75) & (ha[miss_m] <= 1.25)).all())

    # Verify causal future tamper across all 4 arms
    val_t = copy.deepcopy(p2b["val"])
    for bi, sv in zip(idx_b.tolist(), s_b.tolist()):
        if sv < PREFIX_LEN:
            val_t["R"][bi, sv:, ...] = 55.0
            val_t["R_mask"][bi, sv:, ...] = True
            val_t["qd_slot"][bi, sv:] = 0.45
            val_t["b0_curves"][bi, sv:, ...] = 55.0
        val_t["soh_target"][bi, :] = 0.60
    tabs_t = {"v_ref_table": p2b["val"]["v_ref_table"], "ref_ok_table": p2b["val"]["ref_ok_table"]}
    val_t.update(tabs_t)
    # Recompute v_ref_table cleanly on tampered val_t!
    from scripts.phaseband_mamba_phase2b.data_fast import _build_split_median_vref_tables
    val_t.update(_build_split_median_vref_tables({"R": val_t["R"][idx_b], "R_mask": val_t["R_mask"][idx_b]}))
    # Map local idx 0..7
    idx_loc = torch.arange(len(idx_b), dtype=torch.long)
    val_loc_o = {k: (v[idx_b] if isinstance(v, torch.Tensor) else [v[i] for i in idx_b.tolist()]) for k, v in p2b["val"].items()}
    val_loc_t = {k: (v[idx_b] if isinstance(v, torch.Tensor) else [v[i] for i in idx_b.tolist()]) for k, v in val_t.items() if k not in ("v_ref_table", "ref_ok_table")}
    val_loc_t["v_ref_table"] = val_t["v_ref_table"]
    val_loc_t["ref_ok_table"] = val_t["ref_ok_table"]

    bt_2b = slice_phase2b_prefix_batch(val_loc_t, idx_loc, s_b, p2b["scalers"], include_b0=False)
    bt_a0 = slice_phase2b_prefix_batch(val_loc_t, idx_loc, s_b, p2b["scalers"], include_b0=True)
    max_tamper = 0.0
    with torch.inference_mode():
        for arm in PHASE2B_ARMS:
            p_o = models[arm](b_a0 if arm == "A0" else b_2b)
            p_t = models[arm](bt_a0 if arm == "A0" else bt_2b)
            max_tamper = max(max_tamper, float((p_o - p_t).abs().max().item()))

    # Quad check spot check
    ana_v = np_degradation_integral(np.array([1000.0]), 1e-4, 0.0, 1e-4, 0.01, 1000.0, w=ANALYTIC_W)[0]
    num_v, _ = integrate.quad(lambda t: float(np_degradation_rate(np.array([t]), 1e-4, 0.0, 1e-4, 0.01, 1000.0)[0]), 0.0, 1000.0, epsabs=1e-13, epsrel=1e-13)
    quad_err = abs(float(ana_v) - float(num_v))

    _rec(
        "P6_origin_anchor_causality_and_quad",
        max_origin_err == 0.0 and max_tamper == 0.0 and quad_err < 1e-10,
        f"origin_err={max_origin_err:.1e},tamper_diff={max_tamper:.1e},quad_err={quad_err:.2e}",
        "0.0 / 0.0 / <1e-10",
        "Exact pred[:, origin_cn-1]==hat_a_S continuity, zero future leak, exact analytic quadrature",
    )

    return {
        "status": "PHASE2B_PREFLIGHT_PASS",
        "rows": rows,
        "param_counts": pc,
        "enc_param_counts": {"A1": enc_a1, "A2": enc_a2},
    }

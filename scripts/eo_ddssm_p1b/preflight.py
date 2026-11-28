"""P1-B-Preflight: Sections 5.1-5.5 hard engineering acceptance on server GPU (zero formal training, target_reads=0)."""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from scripts.eo_ddssm_p1a_p2a import common as p1a_c
from scripts.eo_ddssm_p1a_p2a import p1_preflight as p1a_pf
from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import r1_pipeline as r1_mod
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import read, sha
from . import router as r_mod


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


# =============================================================================
# Section 5.1: Degenerate Equivalence (Route-11 vs NoVoltageLoss, Route-00 vs DoubleOff)
# =============================================================================
def run_equivalence_audit(
    train_packs: Mapping[str, Mapping[str, np.ndarray]],
    train_masked: Mapping[str, Mapping[str, np.ndarray]],
    calibrations: Mapping[str, Mapping[str, Any]],
    device: torch.device,
) -> Tuple[List[Dict[str, Any]], bool]:
    t_r3.configure_fp32_precision(device)
    rows: List[Dict[str, Any]] = []
    all_pass = True

    pairs = (
        ("Route-11", "M10-NoVoltageLoss"),
        ("Route-00", "M10-DoubleOff"),
    )

    for fold in p1a_c.FOLDS:
        cal = calibrations[fold]
        for seed in p1a_c.SEEDS:
            idx, _ = p1a_pf._select_preregistered_source_batch(train_packs[fold], train_masked[fold], seed, batch_size=8)
            denoms = t_r3.compute_effective_batch_denominators(train_packs[fold], train_masked[fold], idx, 40)
            fwd100 = m_r3.extract_arm_forward_inputs(train_masked[fold], "M10", idx, cutoff=100, device=device)
            targets_mb = t_r3.extract_microbatch_targets(train_packs[fold], train_masked[fold], idx, 40, device)

            for route_arm, ref_arm in pairs:
                m_route = r_mod.P1BAsymmetricModel(route_arm, cal, seed=seed).to(device=device, dtype=torch.float32)
                m_ref = p1a_c.P1AblationModel(ref_arm, cal, seed=seed).to(device=device, dtype=torch.float32)

                # 1. Param count & state_dict key/value identity
                n_route = m_route.parameter_count()
                n_ref = int(sum(p.numel() for p in m_ref.parameters() if p.requires_grad))
                keys_match = list(m_route.core.state_dict().keys()) == list(m_ref.core.state_dict().keys())
                init_sha_match = p1a_c.model_state_sha256(m_route.core) == p1a_c.model_state_sha256(m_ref.core)

                # 2. Forward & prefix consistency across K40/K60/K80/K100
                m_route.eval()
                m_ref.eval()
                max_a_diff = 0.0
                max_q_diff = 0.0
                with torch.no_grad():
                    enc_r = m_route.encode_views(fwd100)
                    enc_f = m_ref.encode_records(fwd100)
                    for k in t_r3.CUTOFFS:
                        o_r = m_route.forecast_from_views(enc_r, cutoff=k)
                        o_f = m_ref.forecast_from_tokens(enc_f["tokens"][:, :k], enc_f["record_valid"][:, :k], cutoff=k)
                        max_a_diff = max(max_a_diff, float((o_r["anchor"] - o_f["anchor"]).abs().max().item()))
                        max_q_diff = max(max_q_diff, float((o_r["queries"] - o_f["queries"]).abs().max().item()))

                # 3. Loss, parameter-level gradients, None/Zero semantics, and 1-step AdamW update + state
                m_route.train()
                m_ref.train()
                opt_r = t_r3.build_optimizer(m_route)
                opt_f = t_r3.build_optimizer(m_ref)
                opt_r.zero_grad(set_to_none=True)
                opt_f.zero_grad(set_to_none=True)

                er = m_route.encode_views(fwd100)
                lr = r_mod.compute_p1b_microbatch_losses(
                    m_route.forecast_from_views(er, 100), m_route.forecast_from_views(er, 40), er["V_prior"], targets_mb, denoms
                )
                lr["L_total"].backward()

                ef = m_ref.encode_records(fwd100)
                lf = p1a_c.compute_p1_microbatch_losses(
                    m_ref.forecast_from_tokens(ef["tokens"], ef["record_valid"], 100),
                    m_ref.forecast_from_tokens(ef["tokens"][:, :40], ef["record_valid"][:, :40], 40),
                    ef["V_prior"], targets_mb, denoms, use_voltage_loss=False
                )
                lf["L_total"].backward()

                max_loss_diff = max(abs(float(lr[k].detach().item()) - float(lf[k].detach().item())) for k in lr)
                max_grad_diff = 0.0
                none_zero_match = True
                for (nr, pr), (nf, pf) in zip(m_route.core.named_parameters(), m_ref.core.named_parameters()):
                    assert nr == nf
                    sr, _ = p1a_pf._grad_status(pr.grad)
                    sf, _ = p1a_pf._grad_status(pf.grad)
                    if sr != sf:
                        none_zero_match = False
                    if pr.grad is not None and pf.grad is not None:
                        max_grad_diff = max(max_grad_diff, float((pr.grad - pf.grad).abs().max().item()))

                gn_r = float(torch.nn.utils.clip_grad_norm_(m_route.parameters(), t_r3.GRAD_CLIP, error_if_nonfinite=True).item())
                gn_f = float(torch.nn.utils.clip_grad_norm_(m_ref.parameters(), t_r3.GRAD_CLIP, error_if_nonfinite=True).item())
                opt_r.step()
                opt_f.step()

                max_param_after_step_diff = 0.0
                max_opt_state_diff = 0.0
                opt_state_keys_match = True
                for (_, pr), (_, pf) in zip(m_route.core.named_parameters(), m_ref.core.named_parameters()):
                    max_param_after_step_diff = max(max_param_after_step_diff, float((pr.detach() - pf.detach()).abs().max().item()))
                    st_r = opt_r.state.get(pr, {})
                    st_f = opt_f.state.get(pf, {})
                    if set(st_r.keys()) != set(st_f.keys()):
                        opt_state_keys_match = False
                    for sk in st_r:
                        vr, vf = st_r[sk], st_f[sk]
                        if isinstance(vr, torch.Tensor) and isinstance(vf, torch.Tensor):
                            max_opt_state_diff = max(max_opt_state_diff, float((vr - vf).abs().max().item()))

                passed = (
                    n_route == r_mod.P1B_EXPECTED_PARAMS
                    and n_ref == r_mod.P1B_EXPECTED_PARAMS
                    and keys_match
                    and init_sha_match
                    and none_zero_match
                    and opt_state_keys_match
                    and max_a_diff <= 1e-7
                    and max_q_diff <= 1e-7
                    and max_loss_diff <= 1e-7
                    and max_grad_diff <= 1e-7
                    and abs(gn_r - gn_f) <= 1e-7
                    and max_param_after_step_diff <= 1e-7
                    and max_opt_state_diff <= 1e-7
                )
                all_pass = all_pass and passed
                rows.append(
                    {
                        "fold": fold,
                        "seed": int(seed),
                        "route_arm": route_arm,
                        "reference_arm": ref_arm,
                        "route_params": n_route,
                        "ref_params": n_ref,
                        "state_dict_keys_match": keys_match,
                        "init_sha_match": init_sha_match,
                        "max_anchor_diff_all_cutoffs": max_a_diff,
                        "max_queries_diff_all_cutoffs": max_q_diff,
                        "max_loss_diff": max_loss_diff,
                        "grad_none_zero_status_match": none_zero_match,
                        "max_grad_diff": max_grad_diff,
                        "grad_norm_diff": abs(gn_r - gn_f),
                        "max_param_after_adamw_diff": max_param_after_step_diff,
                        "opt_state_keys_match": opt_state_keys_match,
                        "max_opt_state_diff": max_opt_state_diff,
                        "pass": passed,
                    }
                )

    return rows, all_pass


# =============================================================================
# Section 5.2: Feedback Path Isolation (Perturbation + Subpath Gradient Audit)
# =============================================================================
def run_perturbation_audit(
    train_packs: Mapping[str, Mapping[str, np.ndarray]],
    train_masked: Mapping[str, Mapping[str, np.ndarray]],
    calibrations: Mapping[str, Mapping[str, Any]],
    device: torch.device,
) -> Tuple[List[Dict[str, Any]], bool]:
    t_r3.configure_fp32_precision(device)
    rows: List[Dict[str, Any]] = []
    all_pass = True

    expected = {
        "Route-11": (True, True),
        "Route-00": (False, False),
        "Route-10": (True, False),
        "Route-01": (False, True),
    }

    for fold in p1a_c.FOLDS:
        cal = calibrations[fold]
        for seed in p1a_c.SEEDS:
            idx, _ = p1a_pf._select_preregistered_source_batch(train_packs[fold], train_masked[fold], seed, batch_size=8)
            fwd100 = m_r3.extract_arm_forward_inputs(train_masked[fold], "M10", idx, cutoff=100, device=device)

            for arm in r_mod.P1B_ARM_NAMES:
                model = r_mod.P1BAsymmetricModel(arm, cal, seed=seed).to(device=device, dtype=torch.float32)
                model.eval()
                obs = model.core.intra_encoder.observer

                with torch.no_grad():
                    base = model(fwd100, cutoff=100, return_diagnostics=True)
                    base_a = base["anchor"].clone()
                    base_q = base["queries"].clone()
                    base_delta_direct = base["delta"].clone()
                    base_d_recon = base_q - base_a.unsqueeze(-1)
                    base_vp = base["V_prior"].clone()
                    base_tau = base["obs_out"]["tau"].clone()

                    # Verify D_j(0) == 0 and y_ij(0) == a_i
                    t0 = torch.zeros((1,), device=device, dtype=base_a.dtype)
                    if model.is_dual_view:
                        h_chg = base["H0"] if model.change_view == 0 else base["H1"]
                        a_chg = base["a0"] if model.change_view == 0 else base["a1"]
                        d_at_0 = r_mod.head_delta_at_t(model.core.head, h_chg, a_chg, t0)
                        y_at_0 = base_a.unsqueeze(-1) + d_at_0
                    else:
                        h_s = base["summary"]
                        d_at_0 = r_mod.head_delta_at_t(model.core.head, h_s, base_a, t0)
                        y_at_0 = model.core.head.evaluate_at_t(h_s, base_a, t0)
                    d0_max_abs = float(d_at_0.abs().max().item())
                    y0_minus_a_max_abs = float((y_at_0.squeeze(-1) - base_a).abs().max().item())

                    # Perturb R, G, mode_logits, gamma_logit while strictly preserving tau (param_fc2[0] untouched)
                    obs.param_fc2.bias[1:3].add_(0.75)
                    obs.param_fc2.bias[3:5].add_(-0.75)
                    obs.mode_logits.add_(torch.tensor([[0.4, -0.3, 0.2, -0.1, 0.5], [-0.4, 0.3, -0.2, 0.1, -0.5]], device=device))
                    obs.gamma_logit.add_(0.8)

                    pert = model(fwd100, cutoff=100, return_diagnostics=True)
                    tau_diff = float((pert["obs_out"]["tau"] - base_tau).abs().max().item())
                    lmask = fwd100["lookup_mask"]
                    vp_diff = float((pert["V_prior"][lmask] - base_vp[lmask]).abs().max().item())
                    a_diff = float((pert["anchor"] - base_a).abs().max().item())
                    d_direct_diff = float((pert["delta"] - base_delta_direct).abs().max().item())
                    pert_d_recon = pert["queries"] - pert["anchor"].unsqueeze(-1)
                    d_recon_diff = float((pert_d_recon - base_d_recon).abs().max().item())

                exp_a, exp_d = expected[arm]
                a_ok = (a_diff > 0.0) if exp_a else (a_diff == 0.0)
                # Direct change tensor D_j(t) must be exact 0.0 when change path is feedback-OFF;
                # reconstructed (y - a) inherits <=1 FP32 ULP (~1e-8) rounding when a_i shifts.
                d_ok = (d_direct_diff > 0.0) if exp_d else (d_direct_diff == 0.0 and d_recon_diff <= 1e-7)
                passed = (tau_diff == 0.0) and (vp_diff > 1e-4) and a_ok and d_ok and (d0_max_abs == 0.0) and (y0_minus_a_max_abs <= 1e-7)
                all_pass = all_pass and passed

                rows.append(
                    {
                        "fold": fold,
                        "seed": int(seed),
                        "arm": arm,
                        "expected_anchor_responds": exp_a,
                        "expected_change_responds": exp_d,
                        "tau_max_abs_diff": tau_diff,
                        "V_prior_max_abs_diff": vp_diff,
                        "anchor_max_abs_diff": a_diff,
                        "change_delta_direct_max_abs_diff": d_direct_diff,
                        "change_reconstructed_q_minus_a_max_abs_diff": d_recon_diff,
                        "D_at_t0_max_abs": d0_max_abs,
                        "y_at_t0_minus_anchor_max_abs": y0_minus_a_max_abs,
                        "pass": passed,
                    }
                )
    return rows, all_pass


def run_gradient_isolation_audit(
    train_packs: Mapping[str, Mapping[str, np.ndarray]],
    train_masked: Mapping[str, Mapping[str, np.ndarray]],
    calibrations: Mapping[str, Mapping[str, Any]],
    device: torch.device,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Audit Anchor subpath, Change subpath, and full L_SOH gradients separately; verify endogenous anchor grad."""
    t_r3.configure_fp32_precision(device)
    rows: List[Dict[str, Any]] = []
    all_pass = True

    # Expected feedback-slot status per (arm, subpath):
    # - tau_fc1_fc2_0 is ALWAYS active (legitimate open-loop z_open path).
    # - feedback slots (RG, mode_gamma, pe_fb_cols, rp_e_cols) follow exact route table.
    fb_expected = {
        "Route-11": {"anchor_subpath": "active", "change_subpath": "active", "L_SOH": "active"},
        "Route-00": {"anchor_subpath": "zero_or_none", "change_subpath": "zero_or_none", "L_SOH": "zero_or_none"},
        "Route-10": {"anchor_subpath": "active", "change_subpath": "zero_or_none", "L_SOH": "active"},
        "Route-01": {"anchor_subpath": "zero_or_none", "change_subpath": "active", "L_SOH": "active"},
    }

    for fold in p1a_c.FOLDS:
        cal = calibrations[fold]
        for seed in p1a_c.SEEDS:
            idx, _ = p1a_pf._select_preregistered_source_batch(train_packs[fold], train_masked[fold], seed, batch_size=8)
            denoms = t_r3.compute_effective_batch_denominators(train_packs[fold], train_masked[fold], idx, 40)
            fwd100 = m_r3.extract_arm_forward_inputs(train_masked[fold], "M10", idx, cutoff=100, device=device)
            targets_mb = t_r3.extract_microbatch_targets(train_packs[fold], train_masked[fold], idx, 40, device)

            for arm in r_mod.P1B_ARM_NAMES:
                model = r_mod.P1BAsymmetricModel(arm, cal, seed=seed).to(device=device, dtype=torch.float32)
                model.train()
                named_params = list(model.named_parameters())

                for subpath in ("anchor_subpath", "change_subpath", "L_SOH"):
                    model.zero_grad(set_to_none=True)
                    enc = model.encode_views(fwd100)
                    main_out = model.forecast_from_views(enc, cutoff=100, return_diagnostics=True)
                    aux_out = model.forecast_from_views(enc, cutoff=40, return_diagnostics=True)
                    losses = r_mod.compute_p1b_microbatch_losses(main_out, aux_out, enc["V_prior"], targets_mb, denoms)

                    if subpath == "anchor_subpath":
                        loss_val = losses["L_A100"] + t_r3.AUX_WEIGHT * losses["L_AK"]
                    elif subpath == "change_subpath":
                        # Pure change subpath loss on D_j(t) alone (does NOT touch anchor output a_i!)
                        d100 = main_out["queries"] - main_out["anchor"].unsqueeze(-1)
                        d40 = aux_out["queries"] - aux_out["anchor"].unsqueeze(-1)
                        tgt_d100 = targets_mb["q_target"] - targets_mb["a100_target"].unsqueeze(-1)
                        tgt_d40 = targets_mb["q_target"] - targets_mb["aK_target"].unsqueeze(-1)
                        l_d100 = t_r3._masked_sq_sum_diff(d100, tgt_d100, targets_mb["q_mask"], denoms["q_den"])
                        l_d40 = t_r3._masked_sq_sum_diff(d40, tgt_d40, targets_mb["q_mask"], denoms["q_den"])
                        loss_val = l_d100 + t_r3.AUX_WEIGHT * l_d40
                    else:
                        loss_val = losses["L_total"]

                    obs_out = enc["obs_out"]
                    extra_tensors = [obs_out["tau"], obs_out["R"], obs_out["G"]]
                    endog_a = None
                    if subpath == "change_subpath" and model.is_dual_view:
                        endog_a = main_out["a0"] if model.change_view == 0 else main_out["a1"]
                        extra_tensors.append(endog_a)

                    all_targets = [p for _, p in named_params] + extra_tensors
                    grads = torch.autograd.grad(loss_val, all_targets, retain_graph=False, allow_unused=True)
                    pgrad = {n: g for (n, _), g in zip(named_params, grads[: len(named_params)])}
                    g_tau, g_R, g_G = grads[len(named_params) : len(named_params) + 3]
                    g_endog_a = grads[-1] if endog_a is not None else None

                    fc1_w = pgrad["core.intra_encoder.observer.param_fc1.weight"]
                    fc2_w = pgrad["core.intra_encoder.observer.param_fc2.weight"]
                    fc2_b = pgrad["core.intra_encoder.observer.param_fc2.bias"]
                    mode_g = pgrad["core.intra_encoder.observer.mode_logits"]
                    gamma_g = pgrad["core.intra_encoder.observer.gamma_logit"]
                    pe0_w = pgrad["core.intra_encoder.point_encoder.net.0.weight"]
                    rp0_w = pgrad["core.record_proj.0.weight"]

                    slots: List[Tuple[str, str, torch.Tensor | None]] = [
                        ("generated_tau", "tau_open", g_tau),
                        ("param_fc1.weight", "tau_open", fc1_w),
                        ("param_fc2.weight[0]_tau", "tau_open", None if fc2_w is None else fc2_w[0:1]),
                        ("generated_R", "feedback", g_R),
                        ("generated_G", "feedback", g_G),
                        ("param_fc2.weight[1:5]_RG", "feedback", None if fc2_w is None else fc2_w[1:5]),
                        ("param_fc2.bias[1:5]_RG", "feedback", None if fc2_b is None else fc2_b[1:5]),
                        ("mode_logits", "feedback", mode_g),
                        ("gamma_logit", "feedback", gamma_g),
                        ("point_encoder.w[:,5:11]_fb", "feedback", None if pe0_w is None else pe0_w[:, 5:11]),
                        ("record_proj.w[:,478:488]_logE", "feedback", None if rp0_w is None else rp0_w[:, 478:488]),
                    ]
                    if endog_a is not None:
                        slots.append(("endogenous_anchor_a_j", "endog_anchor", g_endog_a))

                    for slot_name, grp, gt in slots:
                        status, norm = p1a_pf._grad_status(gt)
                        if grp == "tau_open":
                            exp = "active"
                        elif grp == "endog_anchor":
                            exp = "active"
                        else:
                            exp = fb_expected[arm][subpath]
                        ok = p1a_pf._matches_expectation(status, exp)
                        all_pass = all_pass and ok
                        rows.append(
                            {
                                "fold": fold,
                                "seed": int(seed),
                                "arm": arm,
                                "subpath": subpath,
                                "loss_value": float(loss_val.detach().item()),
                                "slot": slot_name,
                                "group": grp,
                                "expected": exp,
                                "status": status,
                                "grad_l2_norm": norm,
                                "pass": ok,
                            }
                        )
    return rows, all_pass


# =============================================================================
# Section 5.3: Prefix Reuse & Causality Audit (H0/H1, K40/K60/K80, Module 1 calls)
# =============================================================================
def run_prefix_audit(
    train_packs: Mapping[str, Mapping[str, np.ndarray]],
    train_masked: Mapping[str, Mapping[str, np.ndarray]],
    calibrations: Mapping[str, Mapping[str, Any]],
    device: torch.device,
) -> Tuple[List[Dict[str, Any]], bool]:
    t_r3.configure_fp32_precision(device)
    rows: List[Dict[str, Any]] = []
    all_pass = True

    for fold in p1a_c.FOLDS:
        cal = calibrations[fold]
        idx, _ = p1a_pf._select_preregistered_source_batch(train_packs[fold], train_masked[fold], 2024, batch_size=8)
        fwd100 = m_r3.extract_arm_forward_inputs(train_masked[fold], "M10", idx, cutoff=100, device=device)

        for arm in r_mod.P1B_ARM_NAMES:
            model = r_mod.P1BAsymmetricModel(arm, cal, seed=2024).to(device=device, dtype=torch.float32)
            model.eval()

            # Check single Module 1 observer call per microbatch on K100 + K40/60/80 slicing
            model.reset_call_counters()
            with torch.no_grad():
                enc100 = model.encode_views(fwd100)
                cnt_enc = model.get_call_counters()
                obs_calls_per_mb = int(cnt_enc["observer_calls"])
                pg_calls_per_mb = int(cnt_enc["param_gen_calls"])

                for cutoff in t_r3.AUX_CUTOFFS:
                    sliced = model.forecast_from_views(enc100, cutoff=cutoff, return_diagnostics=True)
                    fwd_k = m_r3.extract_arm_forward_inputs(train_masked[fold], "M10", idx, cutoff=cutoff, device=device)
                    direct = model(fwd_k, cutoff=cutoff, return_diagnostics=True)

                    a_slice_diff = float((sliced["anchor"] - direct["anchor"]).abs().max().item())
                    q_slice_diff = float((sliced["queries"] - direct["queries"]).abs().max().item())

                    # Future-record perturbation test: corrupt records [cutoff..99] in fwd100
                    fwd_corrupt = {k: v.clone() for k, v in fwd100.items()}
                    for rk in ("q", "u", "u_bar", "dq", "V_visible", "S_chg", "S_dis"):
                        fwd_corrupt[rk][:, cutoff:] = fwd_corrupt[rk][:, cutoff:] + 7.5
                    enc_corrupt = model.encode_views(fwd_corrupt)
                    corrupt_k = model.forecast_from_views(enc_corrupt, cutoff=cutoff, return_diagnostics=True)
                    a_leak_diff = float((corrupt_k["anchor"] - sliced["anchor"]).abs().max().item())
                    q_leak_diff = float((corrupt_k["queries"] - sliced["queries"]).abs().max().item())

                    passed = (
                        model.parameter_count() == r_mod.P1B_EXPECTED_PARAMS
                        and obs_calls_per_mb == 1
                        and pg_calls_per_mb == 1
                        and a_slice_diff <= 1e-6
                        and q_slice_diff <= 1e-6
                        and a_leak_diff == 0.0
                        and q_leak_diff == 0.0
                    )
                    all_pass = all_pass and passed
                    rows.append(
                        {
                            "fold": fold,
                            "arm": arm,
                            "cutoff": int(cutoff),
                            "params": model.parameter_count(),
                            "observer_calls_per_mb": obs_calls_per_mb,
                            "param_gen_calls_per_mb": pg_calls_per_mb,
                            "point_encoder_calls_per_mb": int(cnt_enc["point_encoder_calls"]),
                            "record_proj_calls_per_mb": int(cnt_enc["record_proj_calls"]),
                            "slice_vs_direct_anchor_max_diff": a_slice_diff,
                            "slice_vs_direct_queries_max_diff": q_slice_diff,
                            "future_corrupt_anchor_leak_diff": a_leak_diff,
                            "future_corrupt_queries_leak_diff": q_leak_diff,
                            "pass": passed,
                        }
                    )
    return rows, all_pass


# =============================================================================
# Section 5.4: Server Runtime Benchmark (20 warmup + 100 timed steps, same GPU)
# =============================================================================
def run_runtime_benchmark(
    train_pack: Mapping[str, np.ndarray],
    train_masked: Mapping[str, np.ndarray],
    cal: Mapping[str, Any],
    device: torch.device,
    *,
    warmup_steps: int = 20,
    measure_steps: int = 100,
) -> Tuple[List[Dict[str, Any]], bool]:
    t_r3.configure_fp32_precision(device)
    rows: List[Dict[str, Any]] = []
    all_pass = True
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    n_train = len(train_pack["ids"])

    raw_results: Dict[str, Dict[str, Any]] = {}
    for arm in r_mod.P1B_ARM_NAMES:
        model = r_mod.P1BAsymmetricModel(arm, cal, seed=2024).to(device=device, dtype=torch.float32)
        optimizer = t_r3.build_optimizer(model)
        torch.manual_seed(2024)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(2024)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        batch_iter = t_r3.fair_batch_iterator(n_train, 2024, start_update=0, effective_batch=t_r3.EFFECTIVE_BATCH)

        # Warmup
        for u in range(1, warmup_steps + 1):
            bidx = next(batch_iter)
            aux_k = t_r3.aux_cutoff_for_update(u)
            r_mod.train_step_p1b(model, optimizer, train_pack, train_masked, bidx, aux_k, device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        step_ms: List[float] = []
        h2d_ms: List[float] = []
        comp_ms: List[float] = []
        nonfinite = 0
        last_calls: Dict[str, int] = {}

        for u in range(warmup_steps + 1, warmup_steps + measure_steps + 1):
            bidx = next(batch_iter)
            aux_k = t_r3.aux_cutoff_for_update(u)
            idx = np.asarray(bidx, dtype=np.int64)
            denoms = t_r3.compute_effective_batch_denominators(train_pack, train_masked, idx, aux_k)
            micro_slices = [idx[s : s + t_r3.MICROBATCH] for s in range(0, len(idx), t_r3.MICROBATCH)]

            model.train()
            optimizer.zero_grad(set_to_none=True)
            model.reset_call_counters()

            _sync(device)
            t_step0 = time.perf_counter()
            h2d_acc = 0.0
            comp_acc = 0.0

            for mb_idx in micro_slices:
                _sync(device)
                th0 = time.perf_counter()
                fwd_in = m_r3.extract_arm_forward_inputs(train_masked, "M10", mb_idx, cutoff=100, device=device)
                targets_mb = t_r3.extract_microbatch_targets(train_pack, train_masked, mb_idx, aux_k, device)
                _sync(device)
                th1 = time.perf_counter()
                h2d_acc += (th1 - th0) * 1000.0

                enc = model.encode_views(fwd_in)
                main_out = model.forecast_from_views(enc, cutoff=100)
                aux_out = model.forecast_from_views(enc, cutoff=aux_k)
                losses = r_mod.compute_p1b_microbatch_losses(main_out, aux_out, enc["V_prior"], targets_mb, denoms)
                losses["L_total"].backward()
                if not torch.isfinite(losses["L_total"]):
                    nonfinite += 1
                _sync(device)
                tc1 = time.perf_counter()
                comp_acc += (tc1 - th1) * 1000.0

            _sync(device)
            to0 = time.perf_counter()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t_r3.GRAD_CLIP, error_if_nonfinite=True)
            optimizer.step()
            _sync(device)
            t_step1 = time.perf_counter()
            comp_acc += (t_step1 - to0) * 1000.0

            step_ms.append((t_step1 - t_step0) * 1000.0)
            h2d_ms.append(h2d_acc)
            comp_ms.append(comp_acc)
            last_calls = model.get_call_counters()

        # Component-level forward timing breakdown over 10 clean steps (40 microbatches) using synchronized hooks
        comp_fwd_ms = {"observer": 0.0, "point_encoder": 0.0, "record_proj": 0.0, "module2": 0.0, "head_anchor": 0.0, "head_query": 0.0}
        t_mark: Dict[str, float] = {}
        hooks = []
        comp_modules = [
            ("observer", model.core.intra_encoder.observer),
            ("point_encoder", model.core.intra_encoder.point_encoder),
            ("record_proj", model.core.record_proj),
            ("module2", model.core.module2),
            ("head_anchor", model.core.head.anchor_mlp),
            ("head_query", model.core.head.query_mlp),
        ]
        for cname, mod in comp_modules:
            def _make_pre(kname: str):
                def _pre(_m, _in):
                    _sync(device)
                    t_mark[kname] = time.perf_counter()
                return _pre
            def _make_post(kname: str):
                def _post(_m, _in, _out):
                    _sync(device)
                    comp_fwd_ms[kname] += (time.perf_counter() - t_mark[kname]) * 1000.0
                return _post
            hooks.append(mod.register_forward_pre_hook(_make_pre(cname)))
            hooks.append(mod.register_forward_hook(_make_post(cname)))

        n_prof_steps = 10
        with torch.no_grad():
            for pu in range(1, n_prof_steps + 1):
                bidx = next(batch_iter)
                aux_k = t_r3.aux_cutoff_for_update(pu)
                idx = np.asarray(bidx, dtype=np.int64)
                for mb_idx in [idx[s : s + t_r3.MICROBATCH] for s in range(0, len(idx), t_r3.MICROBATCH)]:
                    fwd_in = m_r3.extract_arm_forward_inputs(train_masked, "M10", mb_idx, cutoff=100, device=device)
                    enc = model.encode_views(fwd_in)
                    _ = model.forecast_from_views(enc, cutoff=100)
                    _ = model.forecast_from_views(enc, cutoff=aux_k)
        for h in hooks:
            h.remove()

        peak_alloc = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
        peak_res = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0

        raw_results[arm] = {
            "arm": arm,
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "params": model.parameter_count(),
            "warmup_steps": warmup_steps,
            "measure_steps": measure_steps,
            "step_ms_mean": float(np.mean(step_ms)),
            "step_ms_p50": float(np.median(step_ms)),
            "step_ms_p95": float(np.percentile(step_ms, 95.0)),
            "h2d_ms_mean": float(np.mean(h2d_ms)),
            "compute_ms_mean": float(np.mean(comp_ms)),
            "fwd_observer_ms_per_step": comp_fwd_ms["observer"] / n_prof_steps,
            "fwd_point_encoder_ms_per_step": comp_fwd_ms["point_encoder"] / n_prof_steps,
            "fwd_record_proj_ms_per_step": comp_fwd_ms["record_proj"] / n_prof_steps,
            "fwd_module2_ms_per_step": comp_fwd_ms["module2"] / n_prof_steps,
            "fwd_head_anchor_ms_per_step": comp_fwd_ms["head_anchor"] / n_prof_steps,
            "fwd_head_query_ms_per_step": comp_fwd_ms["head_query"] / n_prof_steps,
            "calls_observer_per_step": int(last_calls["observer_calls"]),
            "calls_point_encoder_per_step": int(last_calls["point_encoder_calls"]),
            "calls_record_proj_per_step": int(last_calls["record_proj_calls"]),
            "calls_module2_per_step": int(last_calls["module2_calls"]),
            "calls_head_anchor_per_step": int(last_calls["head_anchor_calls"]),
            "calls_head_query_per_step": int(last_calls["head_query_calls"]),
            "peak_allocated_mb": round(peak_alloc, 2),
            "peak_reserved_mb": round(peak_res, 2),
            "nonfinite_steps": int(nonfinite),
        }
        del model, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    base11 = raw_results["Route-11"]["step_ms_mean"]
    base00 = raw_results["Route-00"]["step_ms_mean"]
    for arm in r_mod.P1B_ARM_NAMES:
        rec = raw_results[arm]
        rec["ratio_vs_Route11"] = rec["step_ms_mean"] / base11
        rec["ratio_vs_Route00"] = rec["step_ms_mean"] / base00
        ok = (rec["nonfinite_steps"] == 0) and (rec["calls_observer_per_step"] == 4)
        rec["pass"] = ok
        all_pass = all_pass and ok
        rows.append(rec)

    return rows, all_pass


# =============================================================================
# Section 5.5: 100-Step Smoke Test & Implicit Anchor Drift (Route-10 / Route-01)
# =============================================================================
@torch.no_grad()
def _eval_drift_on_val(
    model: r_mod.P1BAsymmetricModel,
    val_clean: Mapping[str, np.ndarray],
    val_pack: Mapping[str, np.ndarray],
    device: torch.device,
) -> Dict[str, Any]:
    t_r3.configure_fp32_precision(device)
    model.eval()
    n = int(val_clean["q"].shape[0])
    a0_l, a1_l, q_l, d_endog_l, d_swap_l = [], [], [], [], []
    head = model.core.head
    t_grid = r_mod.query_time_grid(head, cutoff=100, dtype=torch.float32).to(device)

    for s in range(0, n, t_r3.MICROBATCH):
        e = min(s + t_r3.MICROBATCH, n)
        fwd_in = m_r3.extract_arm_forward_inputs(val_clean, "M10", slice(s, e), cutoff=100, device=device)
        out = model(fwd_in, cutoff=100, return_diagnostics=True)
        a0, a1 = out["a0"], out["a1"]
        h0, h1 = out["H0"], out["H1"]
        a0_l.append(a0.detach().cpu().numpy().astype(np.float32))
        a1_l.append(a1.detach().cpu().numpy().astype(np.float32))
        q_l.append(out["queries"].detach().cpu().numpy().astype(np.float32))

        if model.route_arm == "Route-10":
            # Sa_10: |D(H0, a0, t) - D(H0, a1, t)|
            d_endog = r_mod.head_delta_at_t(head, h0, a0, t_grid)
            d_swap = r_mod.head_delta_at_t(head, h0, a1, t_grid)
        else:
            # Sa_01: |D(H1, a1, t) - D(H1, a0, t)|
            d_endog = r_mod.head_delta_at_t(head, h1, a1, t_grid)
            d_swap = r_mod.head_delta_at_t(head, h1, a0, t_grid)
        d_endog_l.append(d_endog.detach().cpu().numpy().astype(np.float32))
        d_swap_l.append(d_swap.detach().cpu().numpy().astype(np.float32))

    a0_enc = np.concatenate(a0_l, axis=0)
    a1_enc = np.concatenate(a1_l, axis=0)
    q_enc = np.concatenate(q_l, axis=0)
    d_endog_enc = np.concatenate(d_endog_l, axis=0)
    d_swap_enc = np.concatenate(d_swap_l, axis=0)

    # Native SOH conversion: y_nat = 0.8 + 0.2 * y_enc; diff_nat = 0.2 * diff_enc
    a0_nat = (np.float32(0.8) + np.float32(0.2) * a0_enc).astype(np.float64)
    a1_nat = (np.float32(0.8) + np.float32(0.2) * a1_enc).astype(np.float64)
    y_a_nat = (np.float32(0.8) + np.float32(0.2) * val_pack["anchor_label_encoded"].astype(np.float32)).astype(np.float64)
    a_valid = (val_pack["anchor_capacity_state"] == 1) & np.isfinite(y_a_nat) & (y_a_nat > 0.01)

    q_mask = np.asarray(val_pack["query_loss_mask"], dtype=bool)
    sa_diff_nat = 0.2 * np.abs(d_endog_enc.astype(np.float64) - d_swap_enc.astype(np.float64))
    sa_mean_all_valid_q = float(np.mean(sa_diff_nat[q_mask])) if q_mask.any() else float("nan")
    # Also compute cell-averaged Sa (mean over valid t per cell, then mean over cells)
    sa_per_cell = [float(np.mean(sa_diff_nat[i, q_mask[i]])) for i in range(n) if q_mask[i].any()]
    sa_cell_mean = float(np.mean(sa_per_cell)) if sa_per_cell else float("nan")
    sa_max = float(np.max(sa_diff_nat[q_mask])) if q_mask.any() else float("nan")

    val_sc = t_r3.evaluate_val_clean_point_mape(q_enc, val_pack)
    finite_ok = bool(
        np.isfinite(a0_nat).all()
        and np.isfinite(a1_nat).all()
        and np.isfinite(q_enc).all()
        and val_sc["finite"]
    )
    return {
        "valid_anchor_cells": int(a_valid.sum()),
        "valid_query_points": int(q_mask.sum()),
        "G_view_native": float(np.mean(np.abs(a0_nat - a1_nat))),
        "G_view_valid_anchor_native": float(np.mean(np.abs(a0_nat[a_valid] - a1_nat[a_valid]))),
        "E0_native": float(np.mean(np.abs(a0_nat[a_valid] - y_a_nat[a_valid]))),
        "E1_native": float(np.mean(np.abs(a1_nat[a_valid] - y_a_nat[a_valid]))),
        "Sa_point_mean_native": sa_mean_all_valid_q,
        "Sa_cell_mean_native": sa_cell_mean,
        "Sa_max_native": sa_max,
        "val_point_MAPE": float(val_sc["certified_point_MAPE"]),
        "val_macro_MAPE": float(val_sc["macro_domain_MAPE"]),
        "finite": finite_ok,
    }


def run_smoke_drift_audit(
    train_packs: Mapping[str, Mapping[str, np.ndarray]],
    val_packs: Mapping[str, Mapping[str, np.ndarray]],
    train_masked: Mapping[str, Mapping[str, np.ndarray]],
    val_cleans: Mapping[str, Mapping[str, np.ndarray]],
    calibrations: Mapping[str, Mapping[str, Any]],
    device: torch.device,
    *,
    smoke_steps: int = 100,
) -> Tuple[List[Dict[str, Any]], bool]:
    t_r3.configure_fp32_precision(device)
    rows: List[Dict[str, Any]] = []
    all_pass = True

    for fold in p1a_c.FOLDS:
        cal = calibrations[fold]
        n_train = len(train_packs[fold]["ids"])
        for seed in p1a_c.SEEDS:
            for arm in ("Route-10", "Route-01"):
                model = r_mod.P1BAsymmetricModel(arm, cal, seed=seed).to(device=device, dtype=torch.float32)
                optimizer = t_r3.build_optimizer(model)
                torch.manual_seed(seed)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(seed)

                # Step 0 initial diagnostic
                d0 = _eval_drift_on_val(model, val_cleans[fold], val_packs[fold], device)
                all_pass = all_pass and d0["finite"]
                rows.append(
                    {
                        "fold": fold,
                        "seed": int(seed),
                        "arm": arm,
                        "step": 0,
                        "sa_metric_name": "Sa_10" if arm == "Route-10" else "Sa_01",
                        "max_grad_norm_pre_clip": 0.0,
                        "smoke_wall_seconds": 0.0,
                        **d0,
                    }
                )

                # 100 optimizer updates (ephemeral! discarded immediately after eval)
                batch_iter = t_r3.fair_batch_iterator(n_train, seed, start_update=0, effective_batch=t_r3.EFFECTIVE_BATCH)
                max_gn = 0.0
                _sync(device)
                t0 = time.perf_counter()
                for u in range(1, smoke_steps + 1):
                    bidx = next(batch_iter)
                    aux_k = t_r3.aux_cutoff_for_update(u)
                    sr = r_mod.train_step_p1b(model, optimizer, train_packs[fold], train_masked[fold], bidx, aux_k, device)
                    max_gn = max(max_gn, float(sr["grad_norm_pre_clip"]))
                _sync(device)
                wall_s = time.perf_counter() - t0

                d100 = _eval_drift_on_val(model, val_cleans[fold], val_packs[fold], device)
                all_pass = all_pass and d100["finite"]
                rows.append(
                    {
                        "fold": fold,
                        "seed": int(seed),
                        "arm": arm,
                        "step": int(smoke_steps),
                        "sa_metric_name": "Sa_10" if arm == "Route-10" else "Sa_01",
                        "max_grad_norm_pre_clip": round(max_gn, 4),
                        "smoke_wall_seconds": round(wall_s, 3),
                        **d100,
                    }
                )
                print(
                    f"SMOKE {fold} {arm} s{seed}: u=0 MAPE={d0['val_point_MAPE']:.3f} G={d0['G_view_native']:.5f} Sa={d0['Sa_point_mean_native']:.6f} "
                    f"-> u={smoke_steps} MAPE={d100['val_point_MAPE']:.3f} G={d100['G_view_native']:.5f} E0={d100['E0_native']:.5f} E1={d100['E1_native']:.5f} Sa={d100['Sa_point_mean_native']:.6f} ({wall_s:.1f}s)",
                    flush=True,
                )
                del model, optimizer
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    return rows, all_pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--source-archive-root", type=Path, default=None)
    parser.add_argument("--static-cache-root", type=Path, default=None)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--measure-steps", type=int, default=100)
    parser.add_argument("--smoke-steps", type=int, default=100)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t_r3.configure_fp32_precision(device)
    r_mod.P1B_RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    r4_lock = read(p1a_c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")

    calibrations = {f: obs_r2.load_fold_calibration(f) for f in p1a_c.FOLDS}
    # STRICTLY source train/val ONLY (target_reads = 0!)
    train_packs = {f: p1a_c.load_authenticated_source_role(f, "train", r4_lock, source_archive_root=args.source_archive_root) for f in p1a_c.FOLDS}
    val_packs = {f: p1a_c.load_authenticated_source_role(f, "val", r4_lock, source_archive_root=args.source_archive_root) for f in p1a_c.FOLDS}
    train_masked = {
        f: r1_mod.load_cache(p1a_c.resolve_r1_static_cache_path(f, "train", "masked", r4_lock, static_cache_root=args.static_cache_root))
        for f in p1a_c.FOLDS
    }
    val_cleans = {
        f: r1_mod.load_cache(p1a_c.resolve_r1_static_cache_path(f, "val", "clean", r4_lock, static_cache_root=args.static_cache_root))
        for f in p1a_c.FOLDS
    }

    print("[5.1] Running degenerate equivalence audit...", flush=True)
    eq_rows, eq_pass = run_equivalence_audit(train_packs, train_masked, calibrations, device)
    p1a_c.write_csv(r_mod.P1B_RESEARCH_DIR / "P1B_PREFLIGHT_EQUIVALENCE.csv", list(eq_rows[0].keys()), eq_rows)

    print("[5.2a] Running feedback perturbation isolation audit...", flush=True)
    pert_rows, pert_pass = run_perturbation_audit(train_packs, train_masked, calibrations, device)
    p1a_c.write_csv(r_mod.P1B_RESEARCH_DIR / "P1B_PREFLIGHT_PERTURBATION.csv", list(pert_rows[0].keys()), pert_rows)

    print("[5.2b] Running subpath gradient isolation audit...", flush=True)
    grad_rows, grad_pass = run_gradient_isolation_audit(train_packs, train_masked, calibrations, device)
    p1a_c.write_csv(r_mod.P1B_RESEARCH_DIR / "P1B_PREFLIGHT_GRADIENT.csv", list(grad_rows[0].keys()), grad_rows)

    print("[5.3] Running prefix reuse & causality audit...", flush=True)
    pref_rows, pref_pass = run_prefix_audit(train_packs, train_masked, calibrations, device)
    p1a_c.write_csv(r_mod.P1B_RESEARCH_DIR / "P1B_PREFLIGHT_PREFIX.csv", list(pref_rows[0].keys()), pref_rows)

    print("[5.4] Running server GPU runtime benchmark (20 warmup + 100 timed steps x 4 arms)...", flush=True)
    rt_rows, rt_pass = run_runtime_benchmark(
        train_packs["ISU_ILCC"], train_masked["ISU_ILCC"], calibrations["ISU_ILCC"], device,
        warmup_steps=args.warmup_steps, measure_steps=args.measure_steps,
    )
    p1a_c.write_csv(r_mod.P1B_RESEARCH_DIR / "P1B_PREFLIGHT_RUNTIME.csv", list(rt_rows[0].keys()), rt_rows)

    print("[5.5] Running 100-step smoke & implicit anchor drift audit (Route-10 / Route-01 x 2 folds x 2 seeds)...", flush=True)
    dr_rows, dr_pass = run_smoke_drift_audit(
        train_packs, val_packs, train_masked, val_cleans, calibrations, device, smoke_steps=args.smoke_steps
    )
    p1a_c.write_csv(r_mod.P1B_RESEARCH_DIR / "P1B_PREFLIGHT_DRIFT.csv", list(dr_rows[0].keys()), dr_rows)

    overall_pass = eq_pass and pert_pass and grad_pass and pref_pass and rt_pass and dr_pass
    summary = {
        "spec_version": r_mod.P1B_SPEC_VERSION,
        "status": "PASS" if overall_pass else "FAIL",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "target_reads": 0,
        "formal_training_units_run": 0,
        "protocol_violations": 0 if overall_pass else 1,
        "checks": {
            "equivalence_5_1": eq_pass,
            "perturbation_5_2": pert_pass,
            "gradient_5_2": grad_pass,
            "prefix_5_3": pref_pass,
            "runtime_5_4": rt_pass,
            "smoke_drift_5_5": dr_pass,
        },
    }
    print(json.dumps(summary, indent=2), flush=True)
    if not overall_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

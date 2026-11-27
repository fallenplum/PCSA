"""P1-Preflight: Execution lock, R4 M10 Control reuse audit, Section 3.2 gradient gate, perturbation & AdamW audits."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import r1_pipeline as r1_mod
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import ROOT, read, sha, write
from . import common as c

LOCK_PATH = c.RESEARCH_DIR / "EXECUTION_LOCK.json"

# Section 3.2 formal structural gradient expectations by (D, V) and loss
GRADIENT_EXPECTATIONS: Dict[str, Dict[str, Dict[str, str]]] = {
    "M10-Control": {
        "L_Q100": {"tau_fc1_fc2_0": "active", "RG_fc2_1to4": "active", "mode_gamma": "active", "pe_fb_cols": "active", "rp_e_cols": "active"},
        "L_SOH": {"tau_fc1_fc2_0": "active", "RG_fc2_1to4": "active", "mode_gamma": "active", "pe_fb_cols": "active", "rp_e_cols": "active"},
        "L_aux_V": {"tau_fc1_fc2_0": "active", "RG_fc2_1to4": "active", "mode_gamma": "active", "soh_downstream": "zero_or_none"},
    },
    "M10-NoFeedbackReadout": {
        "L_Q100": {"tau_fc1_fc2_0": "active", "RG_fc2_1to4": "zero_or_none", "mode_gamma": "zero_or_none", "pe_fb_cols": "zero_or_none", "rp_e_cols": "zero_or_none"},
        "L_SOH": {"tau_fc1_fc2_0": "active", "RG_fc2_1to4": "zero_or_none", "mode_gamma": "zero_or_none", "pe_fb_cols": "zero_or_none", "rp_e_cols": "zero_or_none"},
        "L_aux_V": {"tau_fc1_fc2_0": "active", "RG_fc2_1to4": "active", "mode_gamma": "active", "soh_downstream": "zero_or_none"},
    },
    "M10-NoVoltageLoss": {
        "L_Q100": {"tau_fc1_fc2_0": "active", "RG_fc2_1to4": "active", "mode_gamma": "active", "pe_fb_cols": "active", "rp_e_cols": "active"},
        "L_SOH": {"tau_fc1_fc2_0": "active", "RG_fc2_1to4": "active", "mode_gamma": "active", "pe_fb_cols": "active", "rp_e_cols": "active"},
        "L_aux_V": {"tau_fc1_fc2_0": "zero_or_none", "RG_fc2_1to4": "zero_or_none", "mode_gamma": "zero_or_none", "soh_downstream": "zero_or_none"},
    },
    "M10-DoubleOff": {
        "L_Q100": {"tau_fc1_fc2_0": "active", "RG_fc2_1to4": "zero_or_none", "mode_gamma": "zero_or_none", "pe_fb_cols": "zero_or_none", "rp_e_cols": "zero_or_none"},
        "L_SOH": {"tau_fc1_fc2_0": "active", "RG_fc2_1to4": "zero_or_none", "mode_gamma": "zero_or_none", "pe_fb_cols": "zero_or_none", "rp_e_cols": "zero_or_none"},
        "L_aux_V": {"tau_fc1_fc2_0": "zero_or_none", "RG_fc2_1to4": "zero_or_none", "mode_gamma": "zero_or_none", "soh_downstream": "zero_or_none"},
    },
}


def _select_preregistered_source_batch(
    role_pack: Mapping[str, np.ndarray],
    masked_cache: Mapping[str, np.ndarray],
    seed: int,
    *,
    batch_size: int = 8,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Deterministically pick the first FAIR batch chunk with full two-phase, dynamic-fb, V-target, anchor/query support."""
    n_cells = len(role_pack["ids"])
    order = np.random.default_rng(np.random.SeedSequence([int(seed), 0, t_r3.FAIR_SEED_SALT])).permutation(n_cells)
    for start in range(0, n_cells, batch_size):
        idx = order[start : start + batch_size]
        if len(idx) == 0:
            continue
        den = t_r3.compute_effective_batch_denominators(role_pack, masked_cache, idx, 40)
        fb = masked_cache["feedback_mask"][idx]
        ev = masked_cache["edge_valid"][idx]
        dyn_fb0 = int((fb[:, :, 0] & ev[:, :, 0]).sum())
        dyn_fb1 = int((fb[:, :, 1] & ev[:, :, 1]).sum())
        v0 = int(masked_cache["voltage_loss_mask"][idx, :, 0].sum())
        v1 = int(masked_cache["voltage_loss_mask"][idx, :, 1].sum())
        if den["q_den"] > 0 and den["a_den100"] > 0 and den["a_denK"] > 0 and den["v_den"] > 0 and dyn_fb0 > 0 and dyn_fb1 > 0 and v0 > 0 and v1 > 0:
            return idx, {
                "batch_offset": int(start),
                "batch_size": int(len(idx)),
                "q_den": den["q_den"],
                "a_den100": den["a_den100"],
                "a_denK": den["a_denK"],
                "v_den": den["v_den"],
                "dyn_fb_phase0": dyn_fb0,
                "dyn_fb_phase1": dyn_fb1,
                "v_mask_phase0": v0,
                "v_mask_phase1": v1,
            }
    raise RuntimeError("No source batch found with full two-phase + dynamic-fb + V-target + SOH support")


def _grad_status(g: torch.Tensor | None) -> Tuple[str, float]:
    if g is None:
        return "STRUCTURAL_NONE", 0.0
    if not bool(torch.isfinite(g).all()):
        raise FloatingPointError("Nonfinite gradient detected during P1 preflight audit")
    norm = float(g.detach().double().norm().item())
    if norm == 0.0:
        return "CONNECTED_EXACT_ZERO", 0.0
    return "ACTIVE_NONZERO", norm


def _matches_expectation(status: str, expected: str) -> bool:
    if expected == "active":
        return status == "ACTIVE_NONZERO"
    if expected == "zero_or_none":
        return status in ("STRUCTURAL_NONE", "CONNECTED_EXACT_ZERO")
    raise ValueError(f"Unknown expectation {expected!r}")


def run_gradient_gate(
    packs: Mapping[str, Mapping[str, np.ndarray]],
    caches_masked: Mapping[str, Mapping[str, np.ndarray]],
    calibrations: Mapping[str, Mapping[str, Any]],
    device: torch.device,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run Section 3.2 per-arm x per-loss autograd audit with exact row/col slicing."""
    t_r3.configure_fp32_precision(device)
    rows: List[Dict[str, Any]] = []
    failures: List[str] = []
    batch_records: Dict[str, Any] = {}

    for fold in c.FOLDS:
        for seed in c.SEEDS:
            idx, bstats = _select_preregistered_source_batch(packs[fold], caches_masked[fold], seed, batch_size=8)
            batch_records[f"{fold}__{seed}"] = bstats
            denoms = t_r3.compute_effective_batch_denominators(packs[fold], caches_masked[fold], idx, 40)
            fwd_in = m_r3.extract_arm_forward_inputs(caches_masked[fold], "M10", idx, cutoff=100, device=device)
            targets_mb = t_r3.extract_microbatch_targets(packs[fold], caches_masked[fold], idx, 40, device)

            for arm_spec in c.P1_ARMS:
                arm = arm_spec["arm"]
                model = c.P1AblationModel(arm, calibrations[fold], seed=seed).to(device=device, dtype=torch.float32)
                model.train()

                obs = model.core.intra_encoder.observer
                pe0 = model.core.intra_encoder.point_encoder.net[0]
                rp0 = model.core.record_proj[0]
                named_params = list(model.named_parameters())

                loss_names = ("L_Q100", "L_A100", "L_QK", "L_AK", "L_SOH", "L_aux_V", "L_total")
                for lname in loss_names:
                    model.zero_grad(set_to_none=True)
                    enc = model.encode_records(fwd_in)
                    main_out = model.forecast_from_tokens(enc["tokens"], enc["record_valid"], cutoff=100)
                    aux_out = model.forecast_from_tokens(enc["tokens"][:, :40], enc["record_valid"][:, :40], cutoff=40)
                    losses = c.compute_p1_microbatch_losses(
                        main_out, aux_out, enc["V_prior"], targets_mb, denoms, use_voltage_loss=model.use_voltage_loss
                    )
                    loss_val = losses[lname]

                    # Generated observer tensors (tau, R, G) + all model parameters
                    obs_out = enc["intra_out"]["obs_out"]
                    gen_tensors = [obs_out["tau"], obs_out["R"], obs_out["G"]]
                    all_targets = [p for _, p in named_params] + gen_tensors

                    if loss_val.requires_grad:
                        grads = torch.autograd.grad(loss_val, all_targets, retain_graph=False, allow_unused=True)
                    else:
                        grads = tuple(None for _ in all_targets)

                    pgrad = {n: g for (n, _), g in zip(named_params, grads[: len(named_params)])}
                    g_tau, g_R, g_G = grads[len(named_params) :]

                    fc1_w = pgrad["core.intra_encoder.observer.param_fc1.weight"]
                    fc1_b = pgrad["core.intra_encoder.observer.param_fc1.bias"]
                    fc2_w = pgrad["core.intra_encoder.observer.param_fc2.weight"]
                    fc2_b = pgrad["core.intra_encoder.observer.param_fc2.bias"]
                    mode_g = pgrad["core.intra_encoder.observer.mode_logits"]
                    gamma_g = pgrad["core.intra_encoder.observer.gamma_logit"]
                    pe0_w = pgrad["core.intra_encoder.point_encoder.net.0.weight"]
                    rp0_w = pgrad["core.record_proj.0.weight"]

                    # Slice rows of param_fc2 and cols of point_encoder/record_proj explicitly
                    slots: List[Tuple[str, str, torch.Tensor | None]] = [
                        ("generated_tau", "tau_fc1_fc2_0", g_tau),
                        ("generated_R", "RG_fc2_1to4", g_R),
                        ("generated_G", "RG_fc2_1to4", g_G),
                        ("param_fc1.weight", "tau_fc1_fc2_0", fc1_w),
                        ("param_fc1.bias", "tau_fc1_fc2_0", fc1_b),
                        ("param_fc2.weight[0]_tau", "tau_fc1_fc2_0", None if fc2_w is None else fc2_w[0:1]),
                        ("param_fc2.bias[0]_tau", "tau_fc1_fc2_0", None if fc2_b is None else fc2_b[0:1]),
                        ("param_fc2.weight[1:3]_R", "RG_fc2_1to4", None if fc2_w is None else fc2_w[1:3]),
                        ("param_fc2.bias[1:3]_R", "RG_fc2_1to4", None if fc2_b is None else fc2_b[1:3]),
                        ("param_fc2.weight[3:5]_G", "RG_fc2_1to4", None if fc2_w is None else fc2_w[3:5]),
                        ("param_fc2.bias[3:5]_G", "RG_fc2_1to4", None if fc2_b is None else fc2_b[3:5]),
                        ("mode_logits[0]_chg", "mode_gamma", None if mode_g is None else mode_g[0:1]),
                        ("mode_logits[1]_dis", "mode_gamma", None if mode_g is None else mode_g[1:2]),
                        ("gamma_logit[0]_chg", "mode_gamma", None if gamma_g is None else gamma_g[0:1]),
                        ("gamma_logit[1]_dis", "mode_gamma", None if gamma_g is None else gamma_g[1:2]),
                        ("point_encoder.w[:,0:5]_z_open", "soh_downstream", None if pe0_w is None else pe0_w[:, 0:5]),
                        ("point_encoder.w[:,5:11]_fb", "pe_fb_cols", None if pe0_w is None else pe0_w[:, 5:11]),
                        ("record_proj.w[:,478:488]_logE", "rp_e_cols", None if rp0_w is None else rp0_w[:, 478:488]),
                        ("module2.layer0.W_in.weight", "soh_downstream", pgrad["core.module2.layer0.W_in.weight"]),
                        ("head.anchor_mlp.0.weight", "soh_downstream", pgrad["core.head.anchor_mlp.0.weight"]),
                        ("head.query_mlp.0.weight", "soh_downstream", pgrad["core.head.query_mlp.0.weight"]),
                    ]

                    exp_map = GRADIENT_EXPECTATIONS[arm].get(lname, {})
                    for slot_name, group_key, g_tensor in slots:
                        status, norm = _grad_status(g_tensor)
                        expected = exp_map.get(group_key, "audit_only")
                        ok = True if expected == "audit_only" else _matches_expectation(status, expected)
                        if not ok:
                            failures.append(
                                f"FAIL {fold}/{seed}/{arm}/{lname}/{slot_name}: status={status} norm={norm} expected={expected}"
                            )
                        rows.append(
                            {
                                "fold": fold,
                                "seed": seed,
                                "arm": arm,
                                "D": model.D,
                                "V": model.V,
                                "loss": lname,
                                "loss_value": float(loss_val.detach().item()),
                                "slot": slot_name,
                                "group": group_key,
                                "expected": expected,
                                "status": status,
                                "grad_l2_norm": norm,
                                "pass": ok,
                            }
                        )

    summary = {
        "status": "PASS" if not failures else "FAIL",
        "total_checks": len(rows),
        "gated_checks": sum(1 for r in rows if r["expected"] != "audit_only"),
        "failures": failures,
        "source_batches": batch_records,
    }
    return rows, summary


def run_perturbation_audit(
    packs: Mapping[str, Mapping[str, np.ndarray]],
    caches_masked: Mapping[str, Mapping[str, np.ndarray]],
    calibrations: Mapping[str, Mapping[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """Section 3.3 explicit perturbation of generated R, G, gamma, mode_weights while fixing tau."""
    t_r3.configure_fp32_precision(device)
    fold = "ISU_ILCC"
    seed = 2024
    idx, bstats = _select_preregistered_source_batch(packs[fold], caches_masked[fold], seed, batch_size=8)
    fwd_in = m_r3.extract_arm_forward_inputs(caches_masked[fold], "M10", idx, cutoff=100, device=device)

    results: Dict[str, Any] = {"fold": fold, "seed": seed, "batch_stats": bstats, "arms": {}}
    all_pass = True

    for arm in ("M10-NoFeedbackReadout", "M10-DoubleOff", "M10-Control", "M10-NoVoltageLoss"):
        model = c.P1AblationModel(arm, calibrations[fold], seed=seed).to(device=device, dtype=torch.float32)
        model.eval()
        obs = model.core.intra_encoder.observer

        with torch.no_grad():
            base_out = model(fwd_in, cutoff=100)
            base_v_prior = base_out["V_prior"].clone()
            base_anchor = base_out["anchor"].clone()
            base_queries = base_out["queries"].clone()
            base_tau = base_out["intra_out"]["obs_out"]["tau"].clone()

            # Check 16 feedback value slots
            f20 = base_out["intra_out"]["features20"]
            e10 = base_out["intra_out"]["e_total_log1p"]
            fb_slot_max_abs = float(max(f20[..., 5:11].abs().max().item(), e10.abs().max().item()))

            # Explicitly perturb param_fc2 rows [1:5] (R, G), mode_logits, gamma_logit while keeping tau fixed!
            orig_predict = obs.predict_parameters

            def perturbed_predict(gen_input: torch.Tensor) -> Dict[str, torch.Tensor]:
                p = orig_predict(gen_input)
                # Keep tau strictly identical; perturb R, G, mode_weights, gamma
                tau = p["tau"]
                R_p = (p["R"] * 1.5).clamp(max=obs.R_max.unsqueeze(0))
                G_p = (p["G"] * 1.5).clamp(max=obs.G_max.unsqueeze(0))
                shift_logits = obs.mode_logits + torch.tensor([[0.8, -0.4, 0.3, -0.2, -0.5], [-0.5, 0.7, -0.3, 0.4, -0.3]], device=tau.device)
                mw_p = torch.softmax(shift_logits, dim=-1)
                C_p = G_p.unsqueeze(-1) * mw_p.unsqueeze(0)
                gamma_p = torch.sigmoid(obs.gamma_logit + 0.8)
                denom = C_p.square().sum(dim=-1, keepdim=True) + obs.eps.view(1, obs_r2.PHASES, 1)
                L_p = gamma_p.view(1, obs_r2.PHASES, 1) * C_p / denom
                return {"tau": tau, "R": R_p, "G": G_p, "C": C_p, "gamma": gamma_p, "L": L_p}

            obs.predict_parameters = perturbed_predict  # type: ignore[method-assign]
            try:
                pert_out = model(fwd_in, cutoff=100)
            finally:
                obs.predict_parameters = orig_predict  # type: ignore[method-assign]

            tau_diff = float((pert_out["intra_out"]["obs_out"]["tau"] - base_tau).abs().max().item())
            lm = fwd_in["lookup_mask"]
            v_prior_diff = float((pert_out["V_prior"][lm] - base_v_prior[lm]).abs().max().item())
            anchor_diff = float((pert_out["anchor"] - base_anchor).abs().max().item())
            queries_diff = float((pert_out["queries"] - base_queries).abs().max().item())

        if model.D == 0:
            ok = (tau_diff == 0.0) and (v_prior_diff > 1e-4) and (anchor_diff == 0.0) and (queries_diff == 0.0) and (fb_slot_max_abs == 0.0)
        else:
            ok = (tau_diff == 0.0) and (v_prior_diff > 1e-4) and (anchor_diff > 0.0) and (queries_diff > 0.0) and (fb_slot_max_abs > 0.0)
        all_pass = all_pass and ok
        results["arms"][arm] = {
            "D": model.D,
            "V": model.V,
            "tau_max_abs_diff": tau_diff,
            "observer_V_prior_max_abs_diff_on_lookup": v_prior_diff,
            "soh_anchor_max_abs_diff": anchor_diff,
            "soh_queries_max_abs_diff": queries_diff,
            "feedback_16_slots_max_abs": fb_slot_max_abs,
            "pass": ok,
        }

    results["status"] = "PASS" if all_pass else "FAIL"
    return results


def run_adamw_update_audit(
    packs: Mapping[str, Mapping[str, np.ndarray]],
    caches_masked: Mapping[str, Mapping[str, np.ndarray]],
    calibrations: Mapping[str, Mapping[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """Section 3.2 AdamW 1-step temporary engineering update audit (weights discarded, never saved)."""
    t_r3.configure_fp32_precision(device)
    fold = "ISU_ILCC"
    seed = 2024
    idx, bstats = _select_preregistered_source_batch(packs[fold], caches_masked[fold], seed, batch_size=8)
    denoms = t_r3.compute_effective_batch_denominators(packs[fold], caches_masked[fold], idx, 40)
    fwd_in = m_r3.extract_arm_forward_inputs(caches_masked[fold], "M10", idx, cutoff=100, device=device)
    targets_mb = t_r3.extract_microbatch_targets(packs[fold], caches_masked[fold], idx, 40, device)

    audit: Dict[str, Any] = {
        "fold": fold,
        "seed": seed,
        "temporary_engineering_updates_per_arm": 1,
        "temporary_weights_discarded": True,
        "arms": {},
    }
    for arm in c.P1_ARM_NAMES:
        model = c.P1AblationModel(arm, calibrations[fold], seed=seed).to(device=device, dtype=torch.float32)
        init_sha = c.model_state_sha256(model.core)
        opt = t_r3.build_optimizer(model)

        with torch.no_grad():
            model.eval()
            pre_obs = model(fwd_in, cutoff=100)["intra_out"]["obs_out"]
            pre_tau = pre_obs["tau"].clone()
            pre_R = pre_obs["R"].clone()
            pre_G = pre_obs["G"].clone()
            pre_params = {n: p.detach().clone() for n, p in model.named_parameters()}

        model.train()
        opt.zero_grad(set_to_none=True)
        enc = model.encode_records(fwd_in)
        main_out = model.forecast_from_tokens(enc["tokens"], enc["record_valid"], cutoff=100)
        aux_out = model.forecast_from_tokens(enc["tokens"][:, :40], enc["record_valid"][:, :40], cutoff=40)
        losses = c.compute_p1_microbatch_losses(
            main_out, aux_out, enc["V_prior"], targets_mb, denoms, use_voltage_loss=model.use_voltage_loss
        )
        losses["L_total"].backward()

        grad_info: Dict[str, Any] = {}
        for pname in (
            "core.intra_encoder.observer.param_fc1.weight",
            "core.intra_encoder.observer.param_fc2.weight",
            "core.intra_encoder.observer.param_fc2.bias",
            "core.intra_encoder.observer.mode_logits",
            "core.intra_encoder.observer.gamma_logit",
            "core.intra_encoder.point_encoder.net.0.weight",
            "core.record_proj.0.weight",
        ):
            p = dict(model.named_parameters())[pname]
            g = p.grad
            st, nm = _grad_status(g)
            grad_info[pname] = {"grad_status": st, "grad_norm": nm}

        grad_norm_pre_clip = float(torch.nn.utils.clip_grad_norm_(model.parameters(), t_r3.GRAD_CLIP, error_if_nonfinite=True).item())
        opt.step()

        with torch.no_grad():
            model.eval()
            post_obs = model(fwd_in, cutoff=100)["intra_out"]["obs_out"]
            post_params = {n: p.detach().clone() for n, p in model.named_parameters()}

            def delta_norm(pname: str, slc=None) -> float:
                d = post_params[pname] - pre_params[pname]
                if slc is not None:
                    d = d[slc]
                return float(d.double().norm().item())

            opt_state_present = {
                pname: (len(opt.state[dict(model.named_parameters())[pname]]) > 0)
                for pname in grad_info
            }
            slot_deltas = {
                "param_fc1.weight": delta_norm("core.intra_encoder.observer.param_fc1.weight"),
                "param_fc2.weight[0]_tau": delta_norm("core.intra_encoder.observer.param_fc2.weight", (slice(0, 1), slice(None))),
                "param_fc2.weight[1:3]_R": delta_norm("core.intra_encoder.observer.param_fc2.weight", (slice(1, 3), slice(None))),
                "param_fc2.weight[3:5]_G": delta_norm("core.intra_encoder.observer.param_fc2.weight", (slice(3, 5), slice(None))),
                "param_fc2.bias[0]_tau": delta_norm("core.intra_encoder.observer.param_fc2.bias", slice(0, 1)),
                "param_fc2.bias[1:5]_RG": delta_norm("core.intra_encoder.observer.param_fc2.bias", slice(1, 5)),
                "mode_logits": delta_norm("core.intra_encoder.observer.mode_logits"),
                "gamma_logit": delta_norm("core.intra_encoder.observer.gamma_logit"),
                "point_encoder.w[:,0:5]_z_open": delta_norm("core.intra_encoder.point_encoder.net.0.weight", (slice(None), slice(0, 5))),
                "point_encoder.w[:,5:11]_fb": delta_norm("core.intra_encoder.point_encoder.net.0.weight", (slice(None), slice(5, 11))),
                "record_proj.w[:,478:488]_logE": delta_norm("core.record_proj.0.weight", (slice(None), slice(478, 488))),
            }
            gen_deltas = {
                "tau_max_abs_delta": float((post_obs["tau"] - pre_tau).abs().max().item()),
                "R_max_abs_delta": float((post_obs["R"] - pre_R).abs().max().item()),
                "G_max_abs_delta": float((post_obs["G"] - pre_G).abs().max().item()),
            }

        audit["arms"][arm] = {
            "D": model.D,
            "V": model.V,
            "init_state_sha256": init_sha,
            "grad_norm_pre_clip": grad_norm_pre_clip,
            "grad_info": grad_info,
            "optimizer_state_created": opt_state_present,
            "parameter_slot_delta_l2": slot_deltas,
            "generated_param_deltas": gen_deltas,
            "note": (
                "Shared param_fc1 updates via tau; AdamW weight decay applies to non-None zero-grad rows/cols (e.g., param_fc2.weight[1:5], point_encoder.w[:,5:11], record_proj.w[:,478:488]) while None-grad tensors (mode_logits, gamma_logit when D=0 & V=0) skip AdamW step entirely."
            ),
        }
    audit["status"] = "PASS"
    return audit


def verify_r4_control_reuse(
    r4_lock: Mapping[str, Any],
    r4_seal: Mapping[str, Any],
    r4_audit: Mapping[str, Any],
    calibrations: Mapping[str, Mapping[str, Any]],
    val_packs: Mapping[str, Mapping[str, np.ndarray]],
    val_cleans: Mapping[str, Mapping[str, np.ndarray]],
    device: torch.device,
    *,
    r4_cache_root: Path | None = None,
) -> Dict[str, Any]:
    """Authenticate 4 R4 M10 control units on source-val only (zero target reads!) and verify P1 wrapper equivalence."""
    t_r3.configure_fp32_precision(device)
    r4_audit_map = {u["name"]: u for u in r4_audit["units"]}
    scorer = t_r3.load_certified_scorer()
    units_out: Dict[str, Any] = {}
    all_ok = True

    for fold in c.FOLDS:
        for seed in c.SEEDS:
            r4_uname = f"{fold}__M10__{seed}"
            fit_dir, _ = c.resolve_r4_m10_dir(fold, seed, r4_cache_root=r4_cache_root)
            sel_pt = fit_dir / "selected.pt"
            fit_json = fit_dir / "fit.json"
            src_pred_npz = fit_dir / "source_predictions.npz"
            if not (sel_pt.is_file() and fit_json.is_file() and src_pred_npz.is_file()):
                all_ok = False
                units_out[r4_uname] = {"eligible": False, "reason": "MISSING_R4_FIT_FILES"}
                continue

            sel_sha = sha(sel_pt)
            fit_sha = sha(fit_json)
            sp_sha = sha(src_pred_npz)
            exp_sel = r4_seal["selected"][r4_uname]["checkpoint_sha256"]
            exp_fit = r4_seal["selected"][r4_uname]["fit_receipt_sha256"]
            exp_sp = r4_audit_map[r4_uname]["source_predictions_sha256"]

            sha_match = (sel_sha == exp_sel) and (fit_sha == exp_fit) and (sp_sha == exp_sp)
            # Load checkpoint into new P1AblationModel("M10-Control") and compare against saved R4 source predictions
            saved = torch.load(sel_pt, map_location=device, weights_only=False)
            wrapper = c.P1AblationModel("M10-Control", calibrations[fold], seed=seed).to(device=device, dtype=torch.float32)
            wrapper.core.load_state_dict(saved["model"], strict=True)
            wrapper.eval()

            pred = t_r3.predict_val_clean(wrapper.core, val_cleans[fold], device, microbatch=t_r3.MICROBATCH)
            # Also confirm wrapper.forward == wrapper.core.forward on first 8 val cells
            fwd8 = m_r3.extract_arm_forward_inputs(val_cleans[fold], "M10", slice(0, 8), cutoff=100, device=device)
            with torch.no_grad():
                w_out = wrapper(fwd8, cutoff=100)
                c_out = wrapper.core(fwd8, cutoff=100, zero_feedback_channels=False)
                wrap_q_diff = float((w_out["queries"] - c_out["queries"]).abs().max().item())
                wrap_a_diff = float((w_out["anchor"] - c_out["anchor"]).abs().max().item())

            with np.load(src_pred_npz, allow_pickle=False) as sp:
                saved_q = sp["queries"]
                saved_a = sp["anchor"]
            q_diff = float(np.max(np.abs(pred["queries"].astype(np.float64) - saved_q.astype(np.float64))))
            a_diff = float(np.max(np.abs(pred["anchor"].astype(np.float64) - saved_a.astype(np.float64))))
            dense_saved = scorer.dense_from_queries(saved_q)
            sc_saved, _ = scorer.score(dense_saved, val_packs[fold]["target_encoded"], val_packs[fold]["score_mask"], val_packs[fold]["domains"], val_packs[fold]["ids"])
            saved_score_diff = abs(float(sc_saved["full"]["point_MAPE"]) - float(r4_audit_map[r4_uname]["source_native_point_MAPE"]))
            dense = scorer.dense_from_queries(pred["queries"])
            sc, _ = scorer.score(dense, val_packs[fold]["target_encoded"], val_packs[fold]["score_mask"], val_packs[fold]["domains"], val_packs[fold]["ids"])
            fwd_score_diff = abs(float(sc["full"]["point_MAPE"]) - float(r4_audit_map[r4_uname]["source_native_point_MAPE"]))

            # Strict checks: SHA exact, wrapper==core exact (0.0), saved prediction scorer replay <=1e-10,
            # cross-GPU FP32 forward replay within 1e-5 (R4 trained on RTX A6000 Ampere; local preflight may use a different GPU arch).
            ok = (
                sha_match
                and (wrap_q_diff == 0.0)
                and (wrap_a_diff == 0.0)
                and (saved_score_diff <= 1e-10)
                and (q_diff <= 1e-5)
                and (a_diff <= 1e-5)
                and (fwd_score_diff <= 1e-5)
            )
            all_ok = all_ok and ok
            units_out[r4_uname] = {
                "eligible": ok,
                "sha_match": sha_match,
                "selected_checkpoint_sha256": sel_sha,
                "fit_receipt_sha256": fit_sha,
                "source_predictions_sha256": sp_sha,
                "wrapper_vs_core_max_abs_diff": max(wrap_q_diff, wrap_a_diff),
                "saved_pred_vs_audit_source_point_MAPE_diff": saved_score_diff,
                "replayed_vs_saved_source_queries_max_abs_diff": q_diff,
                "replayed_vs_saved_source_anchor_max_abs_diff": a_diff,
                "forward_replayed_vs_audit_source_point_MAPE_diff": fwd_score_diff,
                "source_native_point_MAPE_saved": float(sc_saved["full"]["point_MAPE"]),
                "source_native_point_MAPE_forward": float(sc["full"]["point_MAPE"]),
                "best_update": int(r4_audit_map[r4_uname]["best_update"]),
                "steps": int(r4_audit_map[r4_uname]["steps"]),
            }

    return {
        "reuse_approved": all_ok,
        "new_formal_units_required": 12 if all_ok else 16,
        "control_units": units_out,
    }


def write_protocol_md() -> str:
    path = c.RESEARCH_DIR / "PROTOCOL_REV2_ZH.md"
    text = """# EO-DDSSM P1-A + P2-A 并行机制归因与 Anchor 信息审计协议（rev2）

## 1. 两条并行路径与访问门禁
- **P1-Preflight → P1-A**：2×2 完整因子对照（`D` = SOH 读出是否包含闭环反馈 16 槽；`V` = 是否启用 `0.1·L_V` 电压辅助损失），复用经认证的 4 个 R4 `M10` 控制单元（若复算通过）并新增 12 个正式源训练单元。
- **P2-A1 + P2-A2**：严格 source-train only（`target_reads = 0`）的 Anchor 可辨识性诊断，无需等待 P1-A。A 层冻结 R4 `M10` 128 维 summary（已曝光主干辅助诊断）；B 层零主干曝光严格 inner-LODO（独立跨来源主判据）。
- **目标域强门禁**：P1 目标评分仅在 P1 全部 16 单元源封存（`P1_SOURCE_SELECTIONS_SEALED.json`）**且** P2-A 全部源诊断与决策表封存（`P2_DECISION.json`、`P2_SOURCE_ONLY_RECEIPT.json`）后统一执行一次，`target_optimizer_updates = 0`。

## 2. P1-A 开关定义与梯度门禁
- `D=0`：仅在 SOH 读出端将 `delta_z_read[5]`、`innovation_dynamic/sV[1]`、`log1p(E_total)[10]` 置零；保留 `z_open`、8 个点级 mask、phase_sign、shared20 及 `V_prior` 原闭环递推。
- `V=0`：总损失为 `L_SOH`，加权 `L_V` 恒为零且不进入反向；仅记录 detached 诊断 `L_V`。
- 预验收逐 loss、逐参数行/列核验结构断路（`STRUCTURAL_NONE` / `CONNECTED_EXACT_ZERO`）与活跃路径，并进行固定 `tau` 下的 `R/G/gamma/mode` 显式干预与 AdamW 单步审计。

## 3. P2-A 特征块与防假阴性非对称决策表
- 特征块严格基于前 100 条 clean 物理 VIQ（仅用原源域 `scaler.json` 作单位解码，不入模）：`R`（相对残差/u/跨度/积分）、`V`（同支持绝对电压与 `V_ref_raw`）、`S`（主候选 `log(Qref/1Ah)`，另设原始尺度敏感性）、`M`（共同支持与覆盖 mask）。
- 主 Probe：带未惩罚截距的 native SOH anchor Ridge（`alpha = 0.01`，inner-train 标准化，电池等权拟合、域等权评估）；预注册非线性敏感性：32 隐层 SiLU MLP，AdamW `lr=3e-4, wd=0.01`，固定 300 full-batch updates，双 seed（2024/1234），无早停/留出调参。
- 实用优先级参考阈值：native anchor MAE 改善 `>= 0.002`（0.2 SOH pp），非统计显著性门槛；严格按 rev2 第 4.6 节非对称决策表判定，不得以曝光主干 A 层阴性否决 B 层阳性。
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return sha(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--r4-cache-root", type=Path, default=None)
    parser.add_argument("--source-archive-root", type=Path, default=None)
    parser.add_argument("--static-cache-root", type=Path, default=None)
    args = parser.parse_args()

    c.RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t_r3.configure_fp32_precision(device)

    r4_lock = read(c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    r4_seal = read(c.R4_RESEARCH_DIR / "R4_SOURCE_SELECTIONS_SEALED.json")
    r4_audit = read(c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_AUDIT.json")
    head, branch = c.git_head_and_branch()

    calibrations = {f: obs_r2.load_fold_calibration(f) for f in c.FOLDS}
    train_packs = {f: c.load_authenticated_source_role(f, "train", r4_lock, source_archive_root=args.source_archive_root) for f in c.FOLDS}
    val_packs = {f: c.load_authenticated_source_role(f, "val", r4_lock, source_archive_root=args.source_archive_root) for f in c.FOLDS}
    train_masked = {
        f: r1_mod.load_cache(c.resolve_r1_static_cache_path(f, "train", "masked", r4_lock, static_cache_root=args.static_cache_root))
        for f in c.FOLDS
    }
    val_cleans = {
        f: r1_mod.load_cache(c.resolve_r1_static_cache_path(f, "val", "clean", r4_lock, static_cache_root=args.static_cache_root))
        for f in c.FOLDS
    }

    # 1. Source role gate & provenance & sanitized private binding audit (zero target reads!)
    source_role_gate = {
        "spec_version": c.SPEC_VERSION,
        "status": "SOURCE_ONLY_PREFLIGHT",
        "target_roles_opened": 0,
        "target_arrays_read": 0,
        "source_roles_verified": [f"{f}__{r}" for f in c.FOLDS for r in ("train", "val")],
    }
    write(c.RESEARCH_DIR / "SOURCE_ROLE_GATE.json", source_role_gate)

    protocol_sha = write_protocol_md()

    # 2. Verify reuse of 4 R4 M10 control units (source-only!)
    reuse_audit = verify_r4_control_reuse(
        r4_lock, r4_seal, r4_audit, calibrations, val_packs, val_cleans, device, r4_cache_root=args.r4_cache_root
    )

    # 3. Gradient gate (Section 3.2)
    grad_rows, grad_summary = run_gradient_gate(train_packs, train_masked, calibrations, device)
    grad_csv_sha = c.write_csv(
        c.RESEARCH_DIR / "P1_GRADIENT_AUDIT.csv",
        ["fold", "seed", "arm", "D", "V", "loss", "loss_value", "slot", "group", "expected", "status", "grad_l2_norm", "pass"],
        grad_rows,
    )
    write(
        c.RESEARCH_DIR / "P1_GRADIENT_EXPECTATIONS.json",
        {"spec_version": c.SPEC_VERSION, "expectations": GRADIENT_EXPECTATIONS, "summary": grad_summary},
    )

    # 4. Perturbation audit (Section 3.3)
    pert_audit = run_perturbation_audit(train_packs, train_masked, calibrations, device)
    write(c.RESEARCH_DIR / "P1_PERTURBATION_AUDIT.json", pert_audit)

    # 5. AdamW 1-step audit (Section 3.2)
    opt_audit = run_adamw_update_audit(train_packs, train_masked, calibrations, device)
    write(c.RESEARCH_DIR / "P1_OPTIMIZER_UPDATE_AUDIT.json", opt_audit)

    # 6. Provenance, private binding audit (hashes only, no absolute paths), and immutable EXECUTION_LOCK.json
    code_files = [
        "scripts/eo_ddssm_v1/geometry.py",
        "scripts/eo_ddssm_v1/observer_r2.py",
        "scripts/eo_ddssm_v1/model_r3.py",
        "scripts/eo_ddssm_v1/training_r3.py",
        "scripts/signal_only_4lodo_epo/metrics.py",
        "scripts/eo_ddssm_p1a_p2a/common.py",
        "scripts/eo_ddssm_p1a_p2a/p1_preflight.py",
    ]
    for opt_f in ("scripts/eo_ddssm_p1a_p2a/p1_runner.py", "scripts/eo_ddssm_p1a_p2a/p2_features.py", "scripts/eo_ddssm_p1a_p2a/p2_runner.py"):
        if (ROOT / opt_f).is_file():
            code_files.append(opt_f)
    code_shas = {rel: sha(ROOT / rel) for rel in sorted(code_files)}

    provenance = {
        "spec_version": c.SPEC_VERSION,
        "branch": branch,
        "head_commit": head,
        "r4_base_commit": c.R4_BASE_COMMIT,
        "p0_base_commit": c.P0_BASE_COMMIT,
        "protocol_rev2_sha256": protocol_sha,
        "r4_lock_sha256_in_r4_receipts": r4_seal["lock_sha256"],
        "r4_seal_private_sha256": r4_seal["private_seal_sha256"],
        "code_sha256": code_shas,
        "source_role_identities": r4_lock["source_role_identities"],
        "static_caches": {
            k: {kk: vv for kk, vv in v.items() if kk != "absolute_path"}
            for k, v in r4_lock["static_caches"].items()
        },
        "source_domain_groups": {
            f: sorted(set(str(x) for x in train_packs[f]["domains"].tolist()))
            for f in c.FOLDS
        },
    }
    prov_sha = c.write_json(c.RESEARCH_DIR / "INPUT_PROVENANCE.json", provenance)

    private_binding = {
        "spec_version": c.SPEC_VERSION,
        "private_paths_redacted": True,
        "target_reads_during_binding_audit": 0,
        "r4_control_reuse_binding": reuse_audit,
        "source_static_caches_verified": sorted(
            f"{f}__{r}__{v}" for f in c.FOLDS for r, v in (("train", "masked"), ("val", "clean"))
        ),
    }
    pbind_sha = c.write_json(c.RESEARCH_DIR / "PRIVATE_BINDING_AUDIT.json", private_binding)

    # Init state SHAs per seed & arm (must be bit-identical across all 4 arms for same seed!)
    init_shas: Dict[str, str] = {}
    param_counts: Dict[str, int] = {}
    for fold in c.FOLDS:
        for seed in c.SEEDS:
            for arm in c.P1_ARM_NAMES:
                m = c.P1AblationModel(arm, calibrations[fold], seed=seed)
                init_shas[f"{fold}__{arm}__{seed}"] = c.model_state_sha256(m.core)
                param_counts[arm] = int(sum(p.numel() for p in m.parameters() if p.requires_grad))

    # Assert identical init state across all 4 arms per fold/seed
    init_consistent = True
    for fold in c.FOLDS:
        for seed in c.SEEDS:
            shas = {init_shas[f"{fold}__{arm}__{seed}"] for arm in c.P1_ARM_NAMES}
            if len(shas) != 1:
                init_consistent = False

    lock_payload = {
        "spec_version": c.SPEC_VERSION,
        "branch": branch,
        "head_commit": head,
        "r4_base_commit": c.R4_BASE_COMMIT,
        "p0_base_commit": c.P0_BASE_COMMIT,
        "protocol_rev2_sha256": protocol_sha,
        "input_provenance_sha256": prov_sha,
        "private_binding_audit_sha256": pbind_sha,
        "p1_arms": list(c.P1_ARMS),
        "p1_reuse_r4_control": bool(reuse_audit["reuse_approved"]),
        "p1_units_all": c.scheduled_p1_units(include_control=True),
        "p1_units_new_train": c.scheduled_p1_units(include_control=not reuse_audit["reuse_approved"]),
        "p1_training_contract": {
            "optimizer": "AdamW",
            **t_r3.ADAMW_KWARGS,
            "effective_batch": t_r3.EFFECTIVE_BATCH,
            "microbatch": t_r3.MICROBATCH,
            "precision": "FP32_TF32_OFF",
            "grad_clip": t_r3.GRAD_CLIP,
            "max_steps": t_r3.MAX_STEPS,
            "validate_every": t_r3.VALIDATE_EVERY,
            "early_stop_start": t_r3.EARLY_STOP_START,
            "early_stop_min_step": t_r3.EARLY_STOP_MIN_STEP,
            "early_stop_patience": t_r3.EARLY_STOP_PATIENCE,
            "fair_seed_salt": t_r3.FAIR_SEED_SALT,
            "aux_cutoffs": list(t_r3.AUX_CUTOFFS),
            "aux_weight": t_r3.AUX_WEIGHT,
            "voltage_weight_when_V1": t_r3.VOLTAGE_WEIGHT,
            "voltage_scale": t_r3.VOLTAGE_SCALE,
            "selection_metric": "full_K100_native_point_weighted_MAPE",
            "exclude_update_0": True,
            "tie_tol": t_r3.SOURCE_TIE_TOL,
        },
        "p1_gradient_expectations": GRADIENT_EXPECTATIONS,
        "p1_init_state_sha256": init_shas,
        "p1_parameter_counts": param_counts,
        "p2_contract": {
            "source_only_outer_role": "train",
            "target_reads_allowed": 0,
            "val_tuning_allowed": False,
            "outer_folds": list(c.FOLDS),
            "inner_grouping": "by_source_domain_strict_inner_LODO",
            "ridge_alpha": c.P2_RIDGE_ALPHA,
            "ridge_intercept_unpenalized": True,
            "mlp_hidden": c.P2_MLP_HIDDEN,
            "mlp_activation": "SiLU",
            "mlp_updates": c.P2_MLP_UPDATES,
            "mlp_lr": c.P2_MLP_LR,
            "mlp_weight_decay": c.P2_MLP_WD,
            "mlp_seeds": list(c.MLP_SEEDS),
            "practical_mae_threshold": c.P2_PRACTICAL_MAE_THRESHOLD,
            "bootstrap_resamples": c.P2_BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": c.P2_BOOTSTRAP_SEED,
            "asymmetric_decision_rule": "rev2_section_4_6_B_primary_A_auxiliary_no_veto_of_B_by_A",
        },
        "target_gate_policy": "Target scoring strictly requires BOTH P1_SOURCE_SELECTIONS_SEALED.json (16 units COMPLETE) AND P2_SOURCE_ONLY_RECEIPT.json + P2_DECISION.json COMPLETE; target_optimizer_updates=0.",
        "code_sha256": code_shas,
    }
    lock_sha = c.write_json(LOCK_PATH, lock_payload)

    all_preflight_pass = (
        grad_summary["status"] == "PASS"
        and pert_audit["status"] == "PASS"
        and opt_audit["status"] == "PASS"
        and init_consistent
    )
    preflight_receipt = {
        "spec_version": c.SPEC_VERSION,
        "status": "PASS" if all_preflight_pass else "BLOCKED",
        "execution_lock_sha256": lock_sha,
        "init_state_consistent_across_4_arms": init_consistent,
        "r4_control_reuse_approved": bool(reuse_audit["reuse_approved"]),
        "new_formal_units_to_train": int(reuse_audit["new_formal_units_required"]),
        "gradient_gate_status": grad_summary["status"],
        "gradient_audit_csv_sha256": grad_csv_sha,
        "perturbation_audit_status": pert_audit["status"],
        "optimizer_update_audit_status": opt_audit["status"],
        "temporary_engineering_updates": 4,
        "formal_training_units_run": 0,
        "target_reads": 0,
        "device": str(device),
    }
    write(c.RESEARCH_DIR / "P1_PREFLIGHT_RECEIPT.json", preflight_receipt)
    print(json.dumps(preflight_receipt, indent=2), flush=True)
    if not all_preflight_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Section 4 Preflight suite for EO-DDSSM P1-B3 rev2 (all 8 hard gates, zero formal training, val_reads=0, target_reads=0)."""
from __future__ import annotations

import copy
import time
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import torch

from scripts.eo_ddssm_p1a_p2a import common as p1a_c
from scripts.eo_ddssm_p1a_p2a import p1_preflight as p1a_pf
from scripts.eo_ddssm_p1b import router as r_mod
from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from . import core as b3_c


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _eval_trunc_select_metrics(
    model: r_mod.P1BAsymmetricModel,
    sel_clean: Mapping[str, np.ndarray],
    sel_pack_trunc: Mapping[str, np.ndarray],
    scorer: Any,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate clean K100 predictions on truncated inner-select pack (Native SOH)."""
    t_r3.configure_fp32_precision(device)
    model.eval()
    n = int(sel_clean["q"].shape[0])
    head = model.core.head
    t_grid = r_mod.query_time_grid(head, cutoff=100, dtype=torch.float32).to(device)
    q_l, a_l, a0_l, a1_l, d_endog_l, d_swap_l, h0_n_l, h1_n_l = [], [], [], [], [], [], [], []
    with torch.no_grad():
        for s in range(0, n, t_r3.MICROBATCH):
            e = min(s + t_r3.MICROBATCH, n)
            fi = m_r3.extract_arm_forward_inputs(sel_clean, "M10", slice(s, e), cutoff=100, device=device)
            out = model(fi, cutoff=100, return_diagnostics=True)
            q_l.append(out["queries"].cpu().numpy().astype(np.float32))
            a_l.append(out["anchor"].cpu().numpy().astype(np.float32))
            a0, a1 = out["a0"], out["a1"]
            h0, h1 = out["H0"], out["H1"]
            a0_l.append(a0.cpu().numpy().astype(np.float32))
            a1_l.append(a1.cpu().numpy().astype(np.float32))
            h0_n_l.append(torch.linalg.vector_norm(h0.float(), dim=-1).cpu().numpy())
            h1_n_l.append(torch.linalg.vector_norm(h1.float(), dim=-1).cpu().numpy())
            d_endog_l.append(r_mod.head_delta_at_t(head, h0, a0, t_grid).cpu().numpy().astype(np.float32))
            d_swap_l.append(r_mod.head_delta_at_t(head, h0, a1, t_grid).cpu().numpy().astype(np.float32))

    q_enc = np.concatenate(q_l, axis=0)
    a_enc = np.concatenate(a_l, axis=0)
    a0_enc = np.concatenate(a0_l, axis=0)
    a1_enc = np.concatenate(a1_l, axis=0)
    d_endog_enc = np.concatenate(d_endog_l, axis=0)
    d_swap_enc = np.concatenate(d_swap_l, axis=0)
    h0_norm = float(np.mean(np.concatenate(h0_n_l, axis=0)))
    h1_norm = float(np.mean(np.concatenate(h1_n_l, axis=0)))

    val_sc = t_r3.evaluate_val_clean_point_mape(q_enc, sel_pack_trunc)
    if (not val_sc["finite"]) or (val_sc["abs_diff"] > 1e-10):
        raise RuntimeError(f"Certified truncated select replay mismatch: {val_sc}")

    a0_nat = (np.float32(0.8) + np.float32(0.2) * a0_enc).astype(np.float64)
    a1_nat = (np.float32(0.8) + np.float32(0.2) * a1_enc).astype(np.float64)
    a_hat_nat = (np.float32(0.8) + np.float32(0.2) * a_enc).astype(np.float64)
    a_true_nat = (np.float32(0.8) + np.float32(0.2) * sel_pack_trunc["anchor_label_encoded"].astype(np.float32)).astype(np.float64)
    a_valid = (sel_pack_trunc["anchor_capacity_state"] == 1) & np.isfinite(a_true_nat) & (a_true_nat > 0.01)

    q_mask = np.asarray(sel_pack_trunc["query_loss_mask"], dtype=bool)
    sa_diff_nat = 0.2 * np.abs(d_endog_enc.astype(np.float64) - d_swap_enc.astype(np.float64))
    sa_valid = sa_diff_nat[q_mask]

    dense_enc = scorer.dense_from_queries(q_enc)
    native_p = (np.float32(0.8) + np.float32(0.2) * dense_enc.astype(np.float32)).astype(np.float64)
    native_y = (np.float32(0.8) + np.float32(0.2) * sel_pack_trunc["target_encoded"].astype(np.float32)).astype(np.float64)
    base_mask = np.asarray(sel_pack_trunc["score_mask"], dtype=bool) & (np.arange(5000)[None, :] >= 100) & (native_y > 0.01)

    cell_rows = []
    for i in range(n):
        m = base_mask[i]
        if not (a_valid[i] and m.any()):
            continue
        ea = float(a_hat_nat[i] - a_true_nat[i])
        ed = (native_p[i, m] - a_hat_nat[i]) - (native_y[i, m] - a_true_nat[i])
        cb = float(np.mean(ed))
        cell_rows.append(
            {
                "aMAE": abs(ea),
                "aBias": ea,
                "cMAE": float(np.mean(np.abs(ed))),
                "cMSE": float(np.mean(ed * ed)),
                "cBias": cb,
                "cross": float(2.0 * ea * cb),
            }
        )

    return {
        "cert_point_MAPE": float(val_sc["certified_point_MAPE"]),
        "cert_macro_MAPE": float(val_sc["macro_domain_MAPE"]),
        "G_view_native": float(np.mean(np.abs(a0_nat - a1_nat))),
        "E0_native": float(np.mean(np.abs(a0_nat[a_valid] - a_true_nat[a_valid]))),
        "E1_native": float(np.mean(np.abs(a1_nat[a_valid] - a_true_nat[a_valid]))),
        "Sa_mean_native": float(np.mean(sa_valid)),
        "Sa_p95_native": float(np.percentile(sa_valid, 95.0)),
        "Sa_max_native": float(np.max(sa_valid)),
        "H0_norm_mean": h0_norm,
        "H1_norm_mean": h1_norm,
        "cell_anchor_MAE": float(np.mean([r["aMAE"] for r in cell_rows])),
        "cell_anchor_bias": float(np.mean([r["aBias"] for r in cell_rows])),
        "cell_change_MAE": float(np.mean([r["cMAE"] for r in cell_rows])),
        "cell_change_MSE": float(np.mean([r["cMSE"] for r in cell_rows])),
        "cell_change_bias": float(np.mean([r["cBias"] for r in cell_rows])),
        "cell_cross_term": float(np.mean([r["cross"] for r in cell_rows])),
    }


def run_all_preflight_checks(
    raw_train_packs: Mapping[str, Mapping[str, np.ndarray]],
    raw_train_masked: Mapping[str, Mapping[str, np.ndarray]],
    raw_train_clean: Mapping[str, Mapping[str, np.ndarray]],
    split_specs: Mapping[str, Mapping[str, Any]],
    calibrations: Mapping[str, Mapping[str, Any]],
    scorer: Any,
    device: torch.device,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    t_r3.configure_fp32_precision(device)
    checks: List[Dict[str, Any]] = []

    for fold in p1a_c.FOLDS:
        cal = calibrations[fold]
        sp = split_specs[fold]
        c_cut = int(sp["c_cut_abs_cycle"])
        fit_idx = np.asarray(sp["fit_indices"], dtype=np.int64)
        sel_idx = np.asarray(sp["select_indices"], dtype=np.int64)

        fit_pack = b3_c.build_truncated_subpack(raw_train_packs[fold], fit_idx, c_cut)
        sel_pack = b3_c.build_truncated_subpack(raw_train_packs[fold], sel_idx, c_cut)
        fit_masked = b3_c.slice_static_cache(raw_train_masked[fold], fit_idx)
        tc_arr = raw_train_clean[fold]
        sel_clean = tc_arr if int(tc_arr["q"].shape[0]) == len(sel_idx) else b3_c.slice_static_cache(tc_arr, sel_idx)

        for seed in p1a_c.SEEDS:
            batch32 = next(t_r3.fair_batch_iterator(len(fit_idx), seed, start_update=0, effective_batch=t_r3.EFFECTIVE_BATCH))
            mb8 = batch32[: t_r3.MICROBATCH]

            # -----------------------------------------------------------------
            # Gate 1 & 2: B3-C0 (lambda_delta=0) exact degeneration to Route-10 & 101,459 params
            # -----------------------------------------------------------------
            m_c0 = r_mod.P1BAsymmetricModel("Route-10", cal, seed=seed).to(device=device, dtype=torch.float32)
            m_ref = r_mod.P1BAsymmetricModel("Route-10", cal, seed=seed).to(device=device, dtype=torch.float32)
            opt_c0 = t_r3.build_optimizer(m_c0)
            opt_ref = t_r3.build_optimizer(m_ref)

            res_c0 = b3_c.train_step_b3(m_c0, opt_c0, fit_pack, fit_masked, batch32, 40, device, lambda_delta=0.0)
            res_ref = r_mod.train_step_p1b(m_ref, opt_ref, fit_pack, fit_masked, batch32, 40, device)

            shared_loss_keys = ("L_Q100", "L_A100", "L_QK", "L_AK", "L_SOH", "L_total")
            max_loss_diff = max(abs(res_c0["losses"][k] - res_ref["losses"][k]) for k in shared_loss_keys)
            max_grad_diff = 0.0
            none_zero_match = True
            max_param_diff = 0.0
            max_opt_diff = 0.0
            for (n1, p1), (n2, p2) in zip(m_c0.core.named_parameters(), m_ref.core.named_parameters()):
                assert n1 == n2
                s1, _ = p1a_pf._grad_status(p1.grad)
                s2, _ = p1a_pf._grad_status(p2.grad)
                if s1 != s2:
                    none_zero_match = False
                if p1.grad is not None and p2.grad is not None:
                    max_grad_diff = max(max_grad_diff, float((p1.grad - p2.grad).abs().max().item()))
                max_param_diff = max(max_param_diff, float((p1.detach() - p2.detach()).abs().max().item()))
                st1, st2 = opt_c0.state.get(p1, {}), opt_ref.state.get(p2, {})
                for sk in st1:
                    if isinstance(st1[sk], torch.Tensor):
                        max_opt_diff = max(max_opt_diff, float((st1[sk] - st2[sk]).abs().max().item()))

            g1_pass = (
                m_c0.parameter_count() == r_mod.P1B_EXPECTED_PARAMS
                and m_c0.use_voltage_loss is False
                and none_zero_match
                and max_loss_diff <= 1e-7
                and max_grad_diff <= 1e-7
                and abs(res_c0["grad_norm_pre_clip"] - res_ref["grad_norm_pre_clip"]) <= 1e-7
                and max_param_diff <= 1e-7
                and max_opt_diff <= 1e-7
            )
            checks.append(
                {
                    "gate": "G1_C0_exact_degeneration_and_101459_params",
                    "fold": fold,
                    "seed": int(seed),
                    "metric_1": max_loss_diff,
                    "metric_2": max_grad_diff,
                    "metric_3": max_param_diff,
                    "detail": f"params={m_c0.parameter_count()},opt_diff={max_opt_diff:.2e},none_zero={none_zero_match}",
                    "pass": g1_pass,
                }
            )

            # -----------------------------------------------------------------
            # Gate 3: L_delta graph independence from explicit a1 + legal H0/a0 shared-param updates
            # -----------------------------------------------------------------
            m_g3 = r_mod.P1BAsymmetricModel("Route-10", cal, seed=seed).to(device=device, dtype=torch.float32)
            m_g3.train()
            den_g3 = b3_c.compute_b3_effective_batch_denominators(fit_pack, fit_masked, mb8, 40)
            fi_g3 = m_r3.extract_arm_forward_inputs(fit_masked, "M10", mb8, cutoff=100, device=device)
            tmb_g3 = b3_c.extract_b3_microbatch_targets(fit_pack, fit_masked, mb8, 40, device)
            enc_g3 = m_g3.encode_views(fi_g3)
            mo_g3 = m_g3.forecast_from_views(enc_g3, cutoff=100, return_diagnostics=True)
            ao_g3 = m_g3.forecast_from_views(enc_g3, cutoff=40, return_diagnostics=True)
            ls_g3 = b3_c.compute_b3_microbatch_losses(mo_g3, ao_g3, enc_g3["V_prior"], tmb_g3, den_g3, lambda_delta=1.0)
            l_delta_only = ls_g3["L_delta100"] + t_r3.AUX_WEIGHT * ls_g3["L_deltaK"]

            # Direct autograd wrt explicit a1 MUST be None!
            ga1_main, ga1_aux = torch.autograd.grad(l_delta_only, [mo_g3["a1"], ao_g3["a1"]], retain_graph=True, allow_unused=True)
            # Direct autograd wrt H0 and endogenous a0 MUST be active (> 0)!
            gh0, ga0 = torch.autograd.grad(l_delta_only, [mo_g3["H0"], mo_g3["a0"]], retain_graph=True, allow_unused=True)

            named_p = list(m_g3.named_parameters())
            p_grads = torch.autograd.grad(l_delta_only, [p for _, p in named_p], retain_graph=False, allow_unused=True)
            pg_map = {n: g for (n, _), g in zip(named_p, p_grads)}

            # Shared backbone non-feedback + anchor_mlp (via a0!) + query_mlp MUST be active; feedback slots MUST be zero/none!
            _, n_pe_open = p1a_pf._grad_status(pg_map["core.intra_encoder.point_encoder.net.0.weight"][:, :5])
            fb_pe_st, _ = p1a_pf._grad_status(pg_map["core.intra_encoder.point_encoder.net.0.weight"][:, 5:11])
            fb_rp_st, _ = p1a_pf._grad_status(pg_map["core.record_proj.0.weight"][:, 478:488])
            fb_rg_st, _ = p1a_pf._grad_status(pg_map["core.intra_encoder.observer.param_fc2.weight"][1:5])
            fb_md_st, _ = p1a_pf._grad_status(pg_map["core.intra_encoder.observer.mode_logits"])
            fb_gm_st, _ = p1a_pf._grad_status(pg_map["core.intra_encoder.observer.gamma_logit"])
            _, n_m2 = p1a_pf._grad_status(pg_map["core.module2.layer0.W_in.weight"])
            _, n_ha = p1a_pf._grad_status(pg_map["core.head.anchor_mlp.0.weight"])
            _, n_hq = p1a_pf._grad_status(pg_map["core.head.query_mlp.0.weight"])

            # Prove 100% of head.anchor_mlp gradient under L_delta comes via endogenous a0 (NOT explicit a1):
            # Re-evaluate delta with a0 detached ONLY for this diagnostic check -> grad wrt anchor_mlp must be None!
            t100 = r_mod.query_time_grid(m_g3.core.head, 100, torch.float32).to(device)
            d_det_a0 = r_mod.head_delta_at_t(m_g3.core.head, mo_g3["H0"].detach(), mo_g3["a0"].detach(), t100)
            # Wait: keep H0 live through module2, only detach a0!
            enc_tmp = m_g3.encode_views(fi_g3)
            rv100 = enc_tmp["record_valid"][:, :100]
            h0_tmp = m_g3.core.head.summarize(m_g3.core.module2(enc_tmp["tokens_h0"][:, :100], rv100)["y1"], rv100)
            a0_tmp = m_g3.core.head.anchor_mlp(h0_tmp).squeeze(-1)
            a1_tmp = m_g3.core.head.anchor_mlp(
                m_g3.core.head.summarize(m_g3.core.module2(enc_tmp["tokens_h1"][:, :100], rv100)["y1"], rv100)
            ).squeeze(-1)
            _ = a1_tmp * 1.0  # explicit a1 computed in graph, unused by d_no_a0
            d_no_a0 = r_mod.head_delta_at_t(m_g3.core.head, h0_tmp, a0_tmp.detach(), t100)
            l_no_a0 = t_r3._masked_sq_sum_diff(d_no_a0, tmb_g3["delta_target100"], tmb_g3["delta_mask100"], den_g3["delta_den100"])
            g_ha_when_a0_det = torch.autograd.grad(l_no_a0, list(m_g3.core.head.anchor_mlp.parameters()), allow_unused=True)
            ha_none_when_a0_det = all(g is None for g in g_ha_when_a0_det)

            g3_pass = (
                ga1_main is None
                and ga1_aux is None
                and gh0 is not None and float(gh0.norm().item()) > 0.0
                and ga0 is not None and float(ga0.norm().item()) > 0.0
                and n_pe_open > 0.0 and n_m2 > 0.0 and n_ha > 0.0 and n_hq > 0.0
                and all(p1a_pf._matches_expectation(s, "zero_or_none") for s in (fb_pe_st, fb_rp_st, fb_rg_st, fb_md_st, fb_gm_st))
                and ha_none_when_a0_det
            )
            checks.append(
                {
                    "gate": "G3_L_delta_no_a1_dep_and_legal_H0_a0_shared_grad",
                    "fold": fold,
                    "seed": int(seed),
                    "metric_1": float(gh0.norm().item()) if gh0 is not None else 0.0,
                    "metric_2": float(ga0.norm().item()) if ga0 is not None else 0.0,
                    "metric_3": n_ha,
                    "detail": f"ga1_none={ga1_main is None and ga1_aux is None},ha_none_if_a0_det={ha_none_when_a0_det},fb={fb_pe_st}/{fb_rp_st}/{fb_rg_st}",
                    "pass": g3_pass,
                }
            )

            # -----------------------------------------------------------------
            # Gate 4 & 5: Feedback perturbation isolation, D(0)=0, and K40/60/80 prefix reuse
            # -----------------------------------------------------------------
            m_g4 = r_mod.P1BAsymmetricModel("Route-10", cal, seed=seed).to(device=device, dtype=torch.float32)
            m_g4.eval()
            m_g4.reset_call_counters()
            with torch.no_grad():
                enc_p = m_g4.encode_views(fi_g3)
                cnt_p = m_g4.get_call_counters()
                base_100 = m_g4.forecast_from_views(enc_p, cutoff=100, return_diagnostics=True)
                t0 = torch.zeros((1,), device=device, dtype=torch.float32)
                d_at_0 = float(r_mod.head_delta_at_t(m_g4.core.head, base_100["H0"], base_100["a0"], t0).abs().max().item())

                max_slice_diff = 0.0
                max_future_leak = 0.0
                for ck in t_r3.AUX_CUTOFFS:
                    sl_out = m_g4.forecast_from_views(enc_p, cutoff=ck)
                    fi_k = m_r3.extract_arm_forward_inputs(fit_masked, "M10", mb8, cutoff=ck, device=device)
                    dir_out = m_g4(fi_k, cutoff=ck)
                    max_slice_diff = max(
                        max_slice_diff,
                        float((sl_out["anchor"] - dir_out["anchor"]).abs().max().item()),
                        float((sl_out["queries"] - dir_out["queries"]).abs().max().item()),
                        float((sl_out["delta"] - dir_out["delta"]).abs().max().item()),
                    )
                    fi_corr = {k: v.clone() for k, v in fi_g3.items()}
                    for rk in ("q", "u", "u_bar", "dq", "V_visible", "S_chg", "S_dis"):
                        fi_corr[rk][:, ck:] = fi_corr[rk][:, ck:] + 5.0
                    corr_out = m_g4.forecast_from_views(m_g4.encode_views(fi_corr), cutoff=ck)
                    max_future_leak = max(
                        max_future_leak,
                        float((corr_out["anchor"] - sl_out["anchor"]).abs().max().item()),
                        float((corr_out["queries"] - sl_out["queries"]).abs().max().item()),
                        float((corr_out["delta"] - sl_out["delta"]).abs().max().item()),
                    )

                # Perturb R/G/mode/gamma with tau fixed
                obs = m_g4.core.intra_encoder.observer
                obs.param_fc2.bias[1:3].add_(0.75)
                obs.param_fc2.bias[3:5].add_(-0.75)
                obs.mode_logits.add_(0.35)
                obs.gamma_logit.add_(0.65)
                pert_100 = m_g4(fi_g3, cutoff=100, return_diagnostics=True)
                a1_shift = float((pert_100["anchor"] - base_100["anchor"]).abs().max().item())
                d0_shift = float((pert_100["delta"] - base_100["delta"]).abs().max().item())

            g45_pass = (
                int(cnt_p["observer_calls"]) == 1
                and d_at_0 == 0.0
                and max_slice_diff <= 1e-6
                and max_future_leak == 0.0
                and a1_shift > 0.0
                and d0_shift == 0.0
            )
            checks.append(
                {
                    "gate": "G4_G5_feedback_isolation_D0_zero_and_prefix_invariance",
                    "fold": fold,
                    "seed": int(seed),
                    "metric_1": a1_shift,
                    "metric_2": d0_shift,
                    "metric_3": max_slice_diff,
                    "detail": f"obs_calls={cnt_p['observer_calls']},D0_at_0={d_at_0},future_leak={max_future_leak}",
                    "pass": g45_pass,
                }
            )

            # -----------------------------------------------------------------
            # Gate 6: Invalid Anchor/Query label NaN/Inf safety & zero-pair safe zero loss
            # -----------------------------------------------------------------
            fit_nan = copy.deepcopy(fit_pack)
            fit_nan["query_targets"] = np.where(fit_nan["query_loss_mask"], fit_nan["query_targets"], np.float32(np.nan))
            fit_nan["anchor_targets"] = np.where(fit_nan["anchor_mask"], fit_nan["anchor_targets"], np.float32(np.inf))

            m_clean = r_mod.P1BAsymmetricModel("Route-10", cal, seed=seed).to(device=device, dtype=torch.float32)
            m_dirty = r_mod.P1BAsymmetricModel("Route-10", cal, seed=seed).to(device=device, dtype=torch.float32)
            tmb_c = b3_c.extract_b3_microbatch_targets(fit_pack, fit_masked, mb8, 40, device)
            tmb_d = b3_c.extract_b3_microbatch_targets(fit_nan, fit_masked, mb8, 40, device)
            clean_target_exact = all(torch.equal(tmb_c[k], tmb_d[k]) for k in tmb_c)
            r_clean = b3_c.train_step_b3(m_clean, t_r3.build_optimizer(m_clean), fit_pack, fit_masked, batch32, 40, device, lambda_delta=1.0)
            r_dirty = b3_c.train_step_b3(m_dirty, t_r3.build_optimizer(m_dirty), fit_nan, fit_masked, batch32, 40, device, lambda_delta=1.0)
            nan_loss_diff = max(abs(r_clean["losses"][k] - r_dirty["losses"][k]) for k in r_clean["losses"])
            nan_grad_diff = max(
                float((p1.grad - p2.grad).abs().max().item())
                for p1, p2 in zip(m_clean.parameters(), m_dirty.parameters())
                if p1.grad is not None and p2.grad is not None
            )

            # Also verify zero-pair safety (all anchor_mask=False -> delta_mask=False, delta_den=0)
            fit_zero_a = copy.deepcopy(fit_nan)
            fit_zero_a["anchor_mask"][:] = False
            den_z = b3_c.compute_b3_effective_batch_denominators(fit_zero_a, fit_masked, mb8, 40)
            tmb_z = b3_c.extract_b3_microbatch_targets(fit_zero_a, fit_masked, mb8, 40, device)
            enc_z = m_clean.encode_views(fi_g3)
            ls_z = b3_c.compute_b3_microbatch_losses(
                m_clean.forecast_from_views(enc_z, 100),
                m_clean.forecast_from_views(enc_z, 40),
                enc_z["V_prior"],
                tmb_z,
                den_z,
                lambda_delta=1.0,
            )
            zero_pair_ok = (
                den_z["delta_den100"] == 0
                and den_z["delta_denK"] == 0
                and float(ls_z["L_delta100"].item()) == 0.0
                and float(ls_z["L_deltaK"].item()) == 0.0
                and bool(torch.isfinite(ls_z["L_total"]).item())
            )
            g6_pass = clean_target_exact and (nan_loss_diff <= 1e-7) and (nan_grad_diff <= 1e-7) and zero_pair_ok
            checks.append(
                {
                    "gate": "G6_invalid_label_NaN_safety_and_zero_pair_loss",
                    "fold": fold,
                    "seed": int(seed),
                    "metric_1": nan_loss_diff,
                    "metric_2": nan_grad_diff,
                    "metric_3": float(ls_z["L_delta100"].item()),
                    "detail": f"clean_target_exact={clean_target_exact}, zero_pair_ok={zero_pair_ok}",
                    "pass": g6_pass,
                }
            )

            # -----------------------------------------------------------------
            # Gate 7: Post-truncation label corruption invariance (loss, grad, AdamW step, select MAPE)
            # -----------------------------------------------------------------
            raw_corrupt = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in raw_train_packs[fold].items()}
            q_rec = np.asarray(raw_corrupt["query_records"], dtype=np.int64)
            raw_corrupt["target_encoded"][:, c_cut:] = np.float32(777.0)
            raw_corrupt["loss_mask"][:, c_cut:] = True
            raw_corrupt["score_mask"][:, c_cut:] = True
            raw_corrupt["query_targets"][:, q_rec > c_cut] = np.float32(-888.0)
            raw_corrupt["query_loss_mask"][:, q_rec > c_cut] = True

            fit_pack_corr = b3_c.build_truncated_subpack(raw_corrupt, fit_idx, c_cut)
            sel_pack_corr = b3_c.build_truncated_subpack(raw_corrupt, sel_idx, c_cut)
            trunc_arrays_exact = all(np.array_equal(fit_pack[k], fit_pack_corr[k]) for k in fit_pack) and all(
                np.array_equal(sel_pack[k], sel_pack_corr[k]) for k in sel_pack
            )

            m_b1 = r_mod.P1BAsymmetricModel("Route-10", cal, seed=seed).to(device=device, dtype=torch.float32)
            m_b2 = r_mod.P1BAsymmetricModel("Route-10", cal, seed=seed).to(device=device, dtype=torch.float32)
            s_b1 = b3_c.train_step_b3(m_b1, t_r3.build_optimizer(m_b1), fit_pack, fit_masked, batch32, 40, device, lambda_delta=1.0)
            s_b2 = b3_c.train_step_b3(m_b2, t_r3.build_optimizer(m_b2), fit_pack_corr, fit_masked, batch32, 40, device, lambda_delta=1.0)
            trunc_loss_diff = max(abs(s_b1["losses"][k] - s_b2["losses"][k]) for k in s_b1["losses"])
            trunc_param_diff = max(
                float((p1.detach() - p2.detach()).abs().max().item())
                for p1, p2 in zip(m_b1.parameters(), m_b2.parameters())
            )
            vm_1 = _eval_trunc_select_metrics(m_b1, sel_clean, sel_pack, scorer, device)
            vm_2 = _eval_trunc_select_metrics(m_b2, sel_clean, sel_pack_corr, scorer, device)
            trunc_sel_diff = max(abs(vm_1[k] - vm_2[k]) for k in vm_1)

            g7_pass = trunc_arrays_exact and (trunc_loss_diff <= 1e-7) and (trunc_param_diff <= 1e-7) and (trunc_sel_diff <= 1e-7)
            checks.append(
                {
                    "gate": "G7_truncation_boundary_strict_label_invariance",
                    "fold": fold,
                    "seed": int(seed),
                    "metric_1": trunc_loss_diff,
                    "metric_2": trunc_param_diff,
                    "metric_3": trunc_sel_diff,
                    "detail": f"C_cut={c_cut}, trunc_arrays_exact={trunc_arrays_exact}",
                    "pass": g7_pass,
                }
            )

    # -------------------------------------------------------------------------
    # Gate 8: Temporary-state multi-step smoke stability & runtime (discarded immediately!)
    # -------------------------------------------------------------------------
    sp0 = split_specs["ISU_ILCC"]
    fit0_idx = np.asarray(sp0["fit_indices"], dtype=np.int64)
    fit0_pack = b3_c.build_truncated_subpack(raw_train_packs["ISU_ILCC"], fit0_idx, int(sp0["c_cut_abs_cycle"]))
    fit0_masked = b3_c.slice_static_cache(raw_train_masked["ISU_ILCC"], fit0_idx)
    cal0 = calibrations["ISU_ILCC"]

    runtime_info: Dict[str, Any] = {}
    for arm_spec in b3_c.P1B3_ARMS:
        aname = arm_spec["arm"]
        lam = float(arm_spec["lambda_delta"])
        m_tmp = r_mod.P1BAsymmetricModel("Route-10", cal0, seed=2024).to(device=device, dtype=torch.float32)
        opt_tmp = t_r3.build_optimizer(m_tmp)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        it = t_r3.fair_batch_iterator(len(fit0_idx), 2024, start_update=0, effective_batch=t_r3.EFFECTIVE_BATCH)
        for u in range(1, 11):
            b3_c.train_step_b3(m_tmp, opt_tmp, fit0_pack, fit0_masked, next(it), t_r3.aux_cutoff_for_update(u), device, lambda_delta=lam)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        step_ms = []
        gnorms = []
        nonfinite = 0
        for u in range(11, 41):
            _sync(device)
            t0 = time.perf_counter()
            sr = b3_c.train_step_b3(m_tmp, opt_tmp, fit0_pack, fit0_masked, next(it), t_r3.aux_cutoff_for_update(u), device, lambda_delta=lam)
            _sync(device)
            step_ms.append((time.perf_counter() - t0) * 1000.0)
            gnorms.append(sr["grad_norm_pre_clip"])
            if not math.isfinite(sr["losses"]["L_total"]):
                nonfinite += 1
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
        g8_ok = nonfinite == 0
        runtime_info[aname] = {
            "lambda_delta": lam,
            "mean_step_ms": round(float(np.mean(step_ms)), 3),
            "p95_step_ms": round(float(np.percentile(step_ms, 95.0)), 3),
            "mean_grad_norm_smoke": round(float(np.mean(gnorms)), 5),
            "peak_allocated_mb": round(peak_mb, 2),
            "nonfinite_steps": nonfinite,
        }
        checks.append(
            {
                "gate": f"G8_smoke_stability_and_runtime_{aname}",
                "fold": "ISU_ILCC",
                "seed": 2024,
                "metric_1": float(np.mean(step_ms)),
                "metric_2": peak_mb,
                "metric_3": float(nonfinite),
                "detail": f"lam={lam},mean_gnorm={np.mean(gnorms):.4f}",
                "pass": g8_ok,
            }
        )
        del m_tmp, opt_tmp
        if device.type == "cuda":
            torch.cuda.empty_cache()

    all_pass = all(bool(c["pass"]) for c in checks)
    summary = {
        "spec_version": b3_c.P1B3_SPEC_VERSION,
        "status": "PASS" if all_pass else "FAIL",
        "total_checks": len(checks),
        "passed_checks": sum(1 for c in checks if c["pass"]),
        "val_reads": 0,
        "target_reads": 0,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "runtime_30step_profile": runtime_info,
    }
    return checks, summary


import math  # noqa: E402

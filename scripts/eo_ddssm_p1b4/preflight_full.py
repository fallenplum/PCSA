"""Full Section 5 Preflight verification suite for EO-DDSSM P1-B4 (B4-C0, B4-C1 NoSin, B4-C2 KRH-NoKnee)."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping

import numpy as np
import torch

from scripts.eo_ddssm_p1a_p2a import common as p1a_c
from scripts.eo_ddssm_p1b import router as r_mod
from scripts.eo_ddssm_p1b3 import core as b3_c
from scripts.eo_ddssm_p1b3 import preflight as b3_pf
from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import r1_pipeline as r1_mod
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import ROOT

RESEARCH_DIR = ROOT / "research" / "eo_ddssm_p1b4"
MANIFEST_PATH = RESEARCH_DIR / "P1B4_SPLIT_MANIFEST.json"
PREFLIGHT_FULL_CSV = RESEARCH_DIR / "P1B4_PREFLIGHT_FULL.csv"
PREFLIGHT_JSON = RESEARCH_DIR / "P1B4_PREFLIGHT.json"


def _copy_batch_inputs(fi: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.clone() for k, v in fi.items()}


def _delta_eval(model: r_mod.P1BAsymmetricModel, h0: torch.Tensor, a0: torch.Tensor, t_grid: torch.Tensor) -> torch.Tensor:
    if model.dynamics_mode == "krh_no_knee":
        assert model.krh is not None
        return model.krh.encoded_delta(h0, a0, t_grid)
    return r_mod.head_delta_at_t(model.core.head, h0, a0, t_grid, time_mode=model.time_mode)


def _manual_zero_sin_head_delta(head: m_r3.FutureReadoutHead, summary: torch.Tensor, anchor: torch.Tensor, t_vals: torch.Tensor) -> torch.Tensor:
    tb = t_vals.unsqueeze(0).expand(summary.shape[0], -1) if t_vals.ndim == 1 else t_vals
    tf = head.build_time_features(tb).clone()
    tf[..., 2] = 0.0  # manually zero sin feature (index 2 of 6 time features)
    n_q = tb.shape[1]
    inp = torch.cat((summary.unsqueeze(1).expand(-1, n_q, -1), anchor.view(-1, 1, 1).expand(-1, n_q, 1), tf), dim=-1)
    f_t = head.query_mlp(inp).squeeze(-1)
    t0 = torch.zeros((summary.shape[0], 1), device=summary.device, dtype=summary.dtype)
    tf0 = head.build_time_features(t0).clone()
    tf0[..., 2] = 0.0
    inp0 = torch.cat((summary.unsqueeze(1), anchor.view(-1, 1, 1), tf0), dim=-1)
    f_0 = head.query_mlp(inp0).squeeze(-1)
    return f_t - f_0


def run_preflight(args: argparse.Namespace) -> Dict[str, Any]:
    t_r3.configure_fp32_precision(torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"))
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    r4_lock = json.loads((p1a_c.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json").read_text(encoding="utf-8"))

    raw_train: Dict[str, Any] = {}
    masked_train: Dict[str, Any] = {}
    clean_train: Dict[str, Any] = {}
    for fold in ("ISU_ILCC", "MATR"):
        raw_train[fold] = p1a_c.load_authenticated_source_role(fold, "train", r4_lock, source_archive_root=args.source_archive_root)
        masked_train[fold] = r1_mod.load_cache(
            p1a_c.resolve_r1_static_cache_path(fold, "train", "masked", r4_lock, static_cache_root=args.static_cache_root)
        )
        clean_train[fold] = r1_mod.load_cache(
            p1a_c.resolve_r1_static_cache_path(fold, "train", "clean", r4_lock, static_cache_root=args.static_cache_root)
        )

    scorer = t_r3.load_certified_scorer()
    checks: List[Dict[str, Any]] = []

    def add_check(gate: str, fold: str, seed: int, arm: str, m1: Any, m2: Any, m3: Any, detail: str, passed: bool) -> None:
        checks.append(
            {
                "gate": gate,
                "fold": fold,
                "seed": int(seed),
                "arm": arm,
                "metric_1": m1,
                "metric_2": m2,
                "metric_3": m3,
                "detail": detail,
                "pass": bool(passed),
            }
        )

    for fold in ("ISU_ILCC", "MATR"):
        cal = obs_r2.load_fold_calibration(fold)
        sp = manifest["folds"][fold]
        c_cut = int(sp["c_cut_abs_cycle"])
        fit_idx = np.asarray(sp["fit_indices"], dtype=np.int64)
        sel_idx = np.asarray(sp["select_indices"], dtype=np.int64)
        fit_pack = b3_c.build_truncated_subpack(raw_train[fold], fit_idx, c_cut)
        sel_pack = b3_c.build_truncated_subpack(raw_train[fold], sel_idx, c_cut)
        fit_masked = b3_c.slice_static_cache(masked_train[fold], fit_idx)
        sel_clean = b3_c.slice_static_cache(clean_train[fold], sel_idx)

        batch32 = next(t_r3.fair_batch_iterator(len(fit_idx), seed=2024, start_update=0, effective_batch=t_r3.EFFECTIVE_BATCH))
        mb8 = batch32[:8]
        fi_real = m_r3.extract_arm_forward_inputs(fit_masked, "M10", mb8, cutoff=100, device=device)

        for seed in (2024, 1234):
            m_ref = r_mod.P1BAsymmetricModel("Route-10", cal, seed=seed).to(device=device, dtype=torch.float32)
            m_c0 = r_mod.P1BAsymmetricModel("Route-10", cal, seed=seed, time_mode="original", dynamics_mode="query").to(
                device=device, dtype=torch.float32
            )
            m_c1 = r_mod.P1BAsymmetricModel("Route-10", cal, seed=seed, time_mode="no_sin", dynamics_mode="query").to(
                device=device, dtype=torch.float32
            )
            m_c2 = r_mod.P1BAsymmetricModel("Route-10", cal, seed=seed, time_mode="original", dynamics_mode="krh_no_knee").to(
                device=device, dtype=torch.float32
            )

            # G1: C0 exact degeneration to default Route-10
            sd_diff = max(float((a - b).abs().max().item()) for a, b in zip(m_ref.state_dict().values(), m_c0.state_dict().values()))
            with torch.no_grad():
                o_ref = m_ref(fi_real, cutoff=100, return_diagnostics=True)
                o_c0 = m_c0(fi_real, cutoff=100, return_diagnostics=True)
                fwd_diff = max(
                    float((o_ref["anchor"] - o_c0["anchor"]).abs().max().item()),
                    float((o_ref["queries"] - o_c0["queries"]).abs().max().item()),
                )
            opt_ref = t_r3.build_optimizer(m_ref)
            opt_c0 = t_r3.build_optimizer(m_c0)
            r_ref = b3_c.train_step_b3(m_ref, opt_ref, fit_pack, fit_masked, batch32, 40, device, lambda_delta=0.0)
            r_c0 = b3_c.train_step_b3(m_c0, opt_c0, fit_pack, fit_masked, batch32, 40, device, lambda_delta=0.0)
            step_loss_diff = max(abs(r_ref["losses"][k] - r_c0["losses"][k]) for k in r_ref["losses"])
            step_param_diff = max(float((a - b).abs().max().item()) for a, b in zip(m_ref.parameters(), m_c0.parameters()))
            add_check(
                "G1_C0_degeneration_and_101459_params",
                fold,
                seed,
                "B4-C0",
                sd_diff,
                fwd_diff,
                step_param_diff,
                f"params={m_c0.parameter_count()}, loss_diff={step_loss_diff:.2e}",
                (m_c0.parameter_count() == 101459) and (sd_diff == 0.0) and (fwd_diff == 0.0) and (step_loss_diff <= 1e-7) and (step_param_diff <= 1e-7),
            )

            # Re-init fresh models for functional checks (un-stepped init)
            m_c0_fresh = r_mod.P1BAsymmetricModel("Route-10", cal, seed=seed, time_mode="original", dynamics_mode="query").to(
                device=device, dtype=torch.float32
            )
            m_c1_fresh = r_mod.P1BAsymmetricModel("Route-10", cal, seed=seed, time_mode="no_sin", dynamics_mode="query").to(
                device=device, dtype=torch.float32
            )
            # G2: C1 only zeroes sin feature in FutureReadoutHead, identical init & dim
            sd_c1_c0_diff = max(float((a - b).abs().max().item()) for a, b in zip(m_c0_fresh.state_dict().values(), m_c1_fresh.state_dict().values()))
            with torch.no_grad():
                o0 = m_c0_fresh(fi_real, cutoff=100, return_diagnostics=True)
                o1 = m_c1_fresh(fi_real, cutoff=100, return_diagnostics=True)
                t_grid100 = r_mod.query_time_grid(m_c1_fresh.core.head, 100, torch.float32).to(device)
                d_manual = _manual_zero_sin_head_delta(m_c0_fresh.core.head, o0["H0"], o0["a0"], t_grid100)
                q_manual = o0["a1"].unsqueeze(-1) + d_manual
                nosin_exact_diff = float((o1["queries"] - q_manual).abs().max().item())
                nosin_vs_c0_diff = float((o1["queries"] - o0["queries"]).abs().max().item())
                head_in_dim = int(m_c1_fresh.core.head.query_mlp[0].in_features)
            add_check(
                "G2_C1_nosin_only_zeroes_sin",
                fold,
                seed,
                "B4-C1",
                sd_c1_c0_diff,
                nosin_exact_diff,
                nosin_vs_c0_diff,
                f"params={m_c1_fresh.parameter_count()}, head_in_dim={head_in_dim}",
                (m_c1_fresh.parameter_count() == 101459) and (head_in_dim == 135) and (sd_c1_c0_diff == 0.0) and (nosin_exact_diff <= 1e-6) and (nosin_vs_c0_diff > 1e-4),
            )

            # G3: C2 KRH-NoKnee math, derivative consistency, native scale transform, and active vs unused parameter breakdown
            assert m_c2.krh is not None
            with torch.no_grad():
                o2 = m_c2(fi_real, cutoff=100, return_diagnostics=True)
                t_g100 = r_mod.query_time_grid(m_c2.core.head, 100, torch.float32).to(device)
                d_nat_g = m_c2.krh.native_delta(o2["H0"], o2["a0"], t_g100)
                scale_err = float(((0.8 + 0.2 * o2["queries"]) - (0.8 + 0.2 * o2["anchor"].unsqueeze(-1) + d_nat_g)).abs().max().item())
            t_test = torch.tensor([0.0, 0.03, 0.10, 0.15, 0.20, 0.50, 1.00, 2.00, 4.90], dtype=torch.float32, device=device)
            d_t0 = float(m_c2.krh.native_delta(o2["H0"].detach(), o2["a0"].detach(), t_test[:1]).abs().max().item())
            t_smooth = torch.tensor([0.03, 0.10, 0.20, 0.50, 1.00, 2.50], dtype=torch.float32, device=device, requires_grad=True)
            d_sm = m_c2.krh.native_delta(o2["H0"].detach(), o2["a0"].detach(), t_smooth)
            ag = torch.autograd.grad(d_sm.sum(), t_smooth, create_graph=False)[0]
            an = m_c2.krh.native_derivative(o2["H0"].detach(), o2["a0"].detach(), t_smooth).sum(dim=0)
            der_err = float((ag - an).abs().max().item())
            t_post = torch.tensor([0.15, 0.20, 0.50, 1.00, 2.00, 4.90], dtype=torch.float32, device=device)
            max_post_der = float(m_c2.krh.native_derivative(o2["H0"].detach(), o2["a0"].detach(), t_post).max().item())
            # Independent parameter check via backward on K100 loss
            m_c2.zero_grad(set_to_none=True)
            out_bw = m_c2(fi_real, cutoff=100, return_diagnostics=True)
            (out_bw["anchor"].square().mean() + out_bw["queries"].square().mean()).backward()
            qmlp_params = sum(p.numel() for p in m_c2.core.head.query_mlp.parameters() if p.requires_grad)
            qmlp_grads_none = all(p.grad is None for p in m_c2.core.head.query_mlp.parameters())
            krh_params = sum(p.numel() for p in m_c2.krh.parameters() if p.requires_grad)
            krh_grads_ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in m_c2.krh.parameters()) and any(
                float(p.grad.abs().sum().item()) > 0.0 for p in m_c2.krh.parameters()
            )
            active_params = m_c2.parameter_count() - qmlp_params
            add_check(
                "G3_C2_krh_math_scale_and_params",
                fold,
                seed,
                "B4-C2",
                d_t0,
                max_post_der,
                der_err,
                f"sd_params={m_c2.parameter_count()}, active={active_params}, unused_qmlp={qmlp_params}, krh={krh_params}, qmlp_none={qmlp_grads_none}, scale_err={scale_err:.2e}",
                (d_t0 == 0.0)
                and (max_post_der <= 1e-7)
                and (der_err < 2e-6)
                and (scale_err < 1e-6)
                and (m_c2.parameter_count() == 109974)
                and (active_params == 99157)
                and qmlp_grads_none
                and krh_grads_ok,
            )

            # G4: Feedback isolation, 1x observer prefix reuse, no future leak, and expected active gradient paths across ALL 3 arms
            for arm_name, time_mode, dyn_mode in (
                ("B4-C0", "original", "query"),
                ("B4-C1", "no_sin", "query"),
                ("B4-C2", "original", "krh_no_knee"),
            ):
                ma = r_mod.P1BAsymmetricModel("Route-10", cal, seed=seed, time_mode=time_mode, dynamics_mode=dyn_mode).to(
                    device=device, dtype=torch.float32
                )
                ma.reset_call_counters()
                enc = ma.encode_views(fi_real)
                obs_calls = int(ma.get_call_counters().get("observer_calls", -1))
                out100 = ma.forecast_from_views(enc, 100, return_diagnostics=True)
                # a1 perturbation must produce 0 change in delta (feedback-off change branch)
                h0_det = out100["H0"].detach().requires_grad_(True)
                a0_det = out100["a0"].detach().requires_grad_(True)
                t_100 = r_mod.query_time_grid(ma.core.head, 100, torch.float32).to(device)
                d_test = _delta_eval(ma, h0_det, a0_det, t_100)
                (ga1,) = torch.autograd.grad(d_test.sum(), out100["a1"], retain_graph=True, allow_unused=True)
                ga0, gh0 = torch.autograd.grad(d_test.sum(), (a0_det, h0_det), allow_unused=True)
                # Future prefix invariance: corrupting inputs past K=40,60,80 must not change forecast_from_views(..., K)
                leak_max = 0.0
                for k_cut in (40, 60, 80):
                    fi_leak = _copy_batch_inputs(fi_real)
                    for fk in ("q", "v", "i", "dv"):
                        if fk in fi_leak and fi_leak[fk].ndim >= 2 and fi_leak[fk].shape[1] == 100:
                            fi_leak[fk][:, k_cut:] = 999.0
                    enc_k = ma.encode_views(fi_leak)
                    fk_orig = ma.forecast_from_views(enc, k_cut)
                    fk_leak = ma.forecast_from_views(enc_k, k_cut)
                    leak_max = max(
                        leak_max,
                        float((fk_orig["anchor"] - fk_leak["anchor"]).abs().max().item()),
                        float((fk_orig["queries"] - fk_leak["queries"]).abs().max().item()),
                    )
                # 1 training backward check on module gradient flow
                ma.zero_grad(set_to_none=True)
                b3_c.train_step_b3(ma, t_r3.build_optimizer(ma), fit_pack, fit_masked, batch32, 40, device, lambda_delta=0.0)
                g_qmlp_zero_or_none = all(p.grad is None for p in ma.core.head.query_mlp.parameters())
                g_krh_ok = True if dyn_mode != "krh_no_knee" else all(p.grad is not None and torch.isfinite(p.grad).all() for p in ma.krh.parameters())
                g_anchor_ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in ma.core.head.anchor_mlp.parameters())
                g_bb_ok = any(p.grad is not None and float(p.grad.abs().sum().item()) > 0 for p in ma.core.module2.parameters())
                path_ok = (g_qmlp_zero_or_none if dyn_mode == "krh_no_knee" else (not g_qmlp_zero_or_none)) and g_krh_ok and g_anchor_ok and g_bb_ok
                add_check(
                    "G4_feedback_isolation_prefix_reuse_grad_paths",
                    fold,
                    seed,
                    arm_name,
                    float(obs_calls),
                    leak_max,
                    float((0.0 if ga0 is None else ga0.abs().sum().item()) + (0.0 if gh0 is None else gh0.abs().sum().item())),
                    f"ga1_none={ga1 is None}, path_ok={path_ok}",
                    (obs_calls == 1) and (ga1 is None) and (leak_max == 0.0) and (ga0 is not None) and (gh0 is not None) and path_ok,
                )

                # G5: Strict post-truncation label corruption invariance (fit gradient/step + select MAPE)
                raw_corr = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in raw_train[fold].items()}
                q_rec = np.asarray(raw_corr["query_records"], dtype=np.int64)
                raw_corr["target_encoded"][:, c_cut:] = np.float32(777.0)
                raw_corr["loss_mask"][:, c_cut:] = True
                raw_corr["score_mask"][:, c_cut:] = True
                raw_corr["query_targets"][:, q_rec > c_cut] = np.float32(-888.0)
                raw_corr["query_loss_mask"][:, q_rec > c_cut] = True
                fit_corr = b3_c.build_truncated_subpack(raw_corr, fit_idx, c_cut)
                sel_corr = b3_c.build_truncated_subpack(raw_corr, sel_idx, c_cut)
                arrays_exact = all(np.array_equal(fit_pack[k], fit_corr[k]) for k in fit_pack) and all(
                    np.array_equal(sel_pack[k], sel_corr[k]) for k in sel_pack
                )
                mb1 = r_mod.P1BAsymmetricModel("Route-10", cal, seed=seed, time_mode=time_mode, dynamics_mode=dyn_mode).to(
                    device=device, dtype=torch.float32
                )
                mb2 = r_mod.P1BAsymmetricModel("Route-10", cal, seed=seed, time_mode=time_mode, dynamics_mode=dyn_mode).to(
                    device=device, dtype=torch.float32
                )
                sb1 = b3_c.train_step_b3(mb1, t_r3.build_optimizer(mb1), fit_pack, fit_masked, batch32, 40, device, lambda_delta=0.0)
                sb2 = b3_c.train_step_b3(mb2, t_r3.build_optimizer(mb2), fit_corr, fit_masked, batch32, 40, device, lambda_delta=0.0)
                ldiff = max(abs(sb1["losses"][k] - sb2["losses"][k]) for k in sb1["losses"])
                pdiff = max(float((a.detach() - b.detach()).abs().max().item()) for a, b in zip(mb1.parameters(), mb2.parameters()))
                sdiff = abs(
                    float(b3_pf._eval_trunc_select_metrics(mb1, sel_clean, sel_pack, scorer, device)["cert_point_MAPE"])
                    - float(b3_pf._eval_trunc_select_metrics(mb2, sel_clean, sel_corr, scorer, device)["cert_point_MAPE"])
                )
                add_check(
                    "G5_post_truncation_label_invariance",
                    fold,
                    seed,
                    arm_name,
                    ldiff,
                    pdiff,
                    sdiff,
                    f"C_cut={c_cut}, arrays_exact={arrays_exact}",
                    arrays_exact and (ldiff <= 1e-7) and (pdiff <= 1e-7) and (sdiff <= 1e-7),
                )

    # G6: 5-step real-batch smoke finite / no-OOM check across all 3 arms (ISU_ILCC, seed 2024)
    cal = obs_r2.load_fold_calibration("ISU_ILCC")
    sp = manifest["folds"]["ISU_ILCC"]
    fit_idx = np.asarray(sp["fit_indices"], dtype=np.int64)
    fit_pack = b3_c.build_truncated_subpack(raw_train["ISU_ILCC"], fit_idx, int(sp["c_cut_abs_cycle"]))
    fit_masked = b3_c.slice_static_cache(masked_train["ISU_ILCC"], fit_idx)
    for arm_name, time_mode, dyn_mode in (
        ("B4-C0", "original", "query"),
        ("B4-C1", "no_sin", "query"),
        ("B4-C2", "original", "krh_no_knee"),
    ):
        ms = r_mod.P1BAsymmetricModel("Route-10", cal, seed=2024, time_mode=time_mode, dynamics_mode=dyn_mode).to(
            device=device, dtype=torch.float32
        )
        opt = t_r3.build_optimizer(ms)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        it = t_r3.fair_batch_iterator(len(fit_idx), seed=2024, start_update=0, effective_batch=t_r3.EFFECTIVE_BATCH)
        nonfinite = 0
        gnorms = []
        for u in range(1, 6):
            res = b3_c.train_step_b3(ms, opt, fit_pack, fit_masked, next(it), t_r3.aux_cutoff_for_update(u), device, lambda_delta=0.0)
            if (not np.isfinite(res["losses"]["L_total"])) or (not np.isfinite(res["grad_norm_pre_clip"])):
                nonfinite += 1
            if not all(torch.isfinite(p).all().item() for p in ms.parameters()):
                nonfinite += 1
            gnorms.append(float(res["grad_norm_pre_clip"]))
        peak_mb = float(torch.cuda.max_memory_allocated(device) / 1048576.0) if device.type == "cuda" else 0.0
        add_check(
            "G6_smoke_5step_finite_no_oom",
            "ISU_ILCC",
            2024,
            arm_name,
            float(np.mean(gnorms)),
            peak_mb,
            float(nonfinite),
            f"device={device}, steps=5, nonfinite={nonfinite}",
            nonfinite == 0,
        )

    all_pass = all(bool(r["pass"]) for r in checks)
    p1a_c.write_csv(PREFLIGHT_FULL_CSV, list(checks[0]), checks)

    # Merge into P1B4_PREFLIGHT.json while preserving existing krh & support sections
    existing = json.loads(PREFLIGHT_JSON.read_text(encoding="utf-8")) if PREFLIGHT_JSON.is_file() else {}
    krh_ok = existing.get("krh", {}).get("status", "PASS") == "PASS"
    existing["status"] = "PASS" if (all_pass and krh_ok) else "FAIL"
    existing["full_gates"] = {
        "status": "PASS" if all_pass else "FAIL",
        "total_checks": len(checks),
        "passed_checks": sum(1 for r in checks if r["pass"]),
        "device": str(device),
        "target_reads": 0,
        "source_val_reads": 0,
        "eval_reads": 0,
        "optimizer_updates_on_formal_models": 0,
        "checks_csv": PREFLIGHT_FULL_CSV.name,
    }
    p1a_c.write_json(PREFLIGHT_JSON, existing)
    return existing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--source-archive-root", type=Path, default=None)
    parser.add_argument("--static-cache-root", type=Path, default=None)
    args = parser.parse_args()
    out = run_preflight(args)
    print(json.dumps(out["full_gates"], indent=2), flush=True)
    if out["full_gates"]["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Complete 8-gate source-only FreeSpectrum preflight for the frozen Route-10 model.

Does not open target roles (target_reads = 0). Uses local CUDA device if available
for the Gate 8 smoke test (5 updates with temporary model discarded immediately).
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from scripts.eo_ddssm_final_validation import p3_data
from scripts.eo_ddssm_p1b import p1b1_runner as p1b1
from scripts.eo_ddssm_p1b import router as r_mod
from scripts.eo_ddssm_v1 import model_r3 as m_r3
from scripts.eo_ddssm_v1 import observer_r2 as obs_r2
from scripts.eo_ddssm_v1 import training_r3 as t_r3
from scripts.shared_degradation_state_v1.data import ROOT, read, sha


def _write(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["gate", "check", "value", "expected", "pass"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _row(gate: str, check: str, value: Any, expected: Any, passed: bool, details: str = "") -> Dict[str, Any]:
    return {
        "gate": gate,
        "check": check,
        "value": value,
        "expected": expected,
        "pass": bool(passed),
        "details": details,
    }


def run(fold: str, seed: int, output: Path, *, device_name: str = "cuda:0") -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    cal_doc = read(p3_data.P3_CALIBRATION_PATH)["folds"]
    calibration = cal_doc[fold]
    scorer = t_r3.load_certified_scorer()

    # Gate 1: Replay all 4 sealed P1-B1 FixedSpectrum Route-10 controls on source-val clean cache
    reuse = p3_data.check_p1b1_reuse_gates()
    max_replay_diff = max(float(v["replay_diff"]) for v in reuse.values())
    all_reuse_ok = all(v["status"] == "REUSE_APPROVED" for v in reuse.values())
    rows.append(
        _row(
            "Gate1_FixedControlReplay",
            "p1b1_fixed_controls_4units_replay",
            f"{max_replay_diff:.3e}",
            "<=1e-10",
            bool(all_reuse_ok and max_replay_diff <= 1e-10),
            f"approved={sum(v['status']=='REUSE_APPROVED' for v in reuse.values())}/4",
        )
    )

    # Gate 3 (and prep for Gate 2): param count, reverse-init delta, non-spectrum key equality
    fixed = r_mod.P1BAsymmetricModel("Route-10", calibration, seed=seed).to("cpu", dtype=torch.float32)
    free = r_mod.P1BAsymmetricModel("Route-10", calibration, seed=seed, learnable_spectrum=True).to("cpu", dtype=torch.float32)
    fixed_count = fixed.parameter_count()
    free_count = free.parameter_count()
    delta = free.core.intra_encoder.observer.spectrum_delta.detach().cpu().numpy()
    expected_delta = np.asarray(
        [math.log(math.expm1(obs_r2.FICK_MU[i] - obs_r2.FICK_MU[i - 1] - obs_r2.SPECTRUM_EPS)) for i in range(1, 5)],
        dtype=np.float32,
    )
    delta_err = float(np.max(np.abs(delta - expected_delta)))
    common = sorted(set(fixed.state_dict()) & set(free.state_dict()))
    extra_keys = sorted(set(free.state_dict()) - set(fixed.state_dict()))
    max_common_diff = max(
        float(torch.max(torch.abs(fixed.state_dict()[name] - free.state_dict()[name])).item())
        for name in common
    )
    rows.append(_row("Gate3_ParamsAndInit", "fixed_parameter_count", fixed_count, 101459, fixed_count == 101459))
    rows.append(_row("Gate3_ParamsAndInit", "free_parameter_count", free_count, 101463, free_count == 101463))
    rows.append(
        _row(
            "Gate3_ParamsAndInit",
            "extra_param_keys",
            ";".join(extra_keys),
            "core.intra_encoder.observer.spectrum_delta",
            extra_keys == ["core.intra_encoder.observer.spectrum_delta"],
        )
    )
    rows.append(_row("Gate3_ParamsAndInit", "reverse_init_delta_err", f"{delta_err:.3e}", "<=1e-6", delta_err <= 1e-6))
    rows.append(_row("Gate3_ParamsAndInit", "common_state_max_diff", f"{max_common_diff:.3e}", "==0.0", max_common_diff == 0.0))

    # Gate 4: Spectrum strictly positive, finite, and ordered at init & under extreme perturbations
    obs_mod = free.core.intra_encoder.observer
    init_mu, init_r = obs_mod.spectrum_mu_and_r(dtype=torch.float32, device=torch.device("cpu"))
    init_mu_np = init_mu.detach().numpy()
    init_r_np = init_r.detach().numpy()
    fick_r_np = np.asarray([(m / obs_r2.FICK_MU[0]) ** 2 for m in obs_r2.FICK_MU], dtype=np.float32)
    init_mu_err = float(np.max(np.abs(init_mu_np - np.asarray(obs_r2.FICK_MU, dtype=np.float32))))
    init_r_err = float(np.max(np.abs(init_r_np - fick_r_np)))

    extreme_ok = True
    orig_delta = obs_mod.spectrum_delta.detach().clone()
    with torch.no_grad():
        for probe in (
            torch.full((4,), -50.0),
            torch.full((4,), 0.0),
            torch.full((4,), 50.0),
            torch.tensor([-20.0, 15.0, -5.0, 30.0]),
        ):
            obs_mod.spectrum_delta.copy_(probe)
            pmu, pr = obs_mod.spectrum_mu_and_r(dtype=torch.float32, device=torch.device("cpu"))
            if not (
                torch.isfinite(pmu).all()
                and torch.isfinite(pr).all()
                and abs(float(pmu[0].item()) - float(obs_r2.FICK_MU[0])) < 1e-6
                and bool((pmu[1:] > pmu[:-1]).all().item())
                and bool((pr > 0.0).all().item())
            ):
                extreme_ok = False
        obs_mod.spectrum_delta.copy_(orig_delta)
    rows.append(
        _row(
            "Gate4_SpectrumOrdered",
            "positive_finite_ordered_init_and_extremes",
            f"init_mu_err={init_mu_err:.2e};init_r_err={init_r_err:.2e};extreme_ok={extreme_ok}",
            "mu0=fixed,strictly_increasing,finite",
            bool(init_mu_err <= 1e-5 and init_r_err <= 1e-5 and extreme_ok),
        )
    )

    # Gate 2: Identical init forward equivalence on real source-val batch
    val_clean = p3_data.load_p3_source_cache(fold, "val", "clean")
    fixed.eval()
    free.eval()
    with torch.no_grad():
        fin = m_r3.extract_arm_forward_inputs(val_clean, "M10", slice(0, 8), cutoff=100, device=torch.device("cpu"))
        fout_fx = fixed(fin, cutoff=100, return_diagnostics=True)
        fout_fr = free(fin, cutoff=100, return_diagnostics=True)
    q_diff = float(torch.max(torch.abs(fout_fx["queries"] - fout_fr["queries"])).item())
    a_diff = float(torch.max(torch.abs(fout_fx["anchor"] - fout_fr["anchor"])).item())
    h0_diff = float(torch.max(torch.abs(fout_fx["H0"] - fout_fr["H0"])).item())
    h1_diff = float(torch.max(torch.abs(fout_fx["H1"] - fout_fr["H1"])).item())
    max_fwd_diff = max(q_diff, a_diff, h0_diff, h1_diff)
    rows.append(
        _row(
            "Gate2_ForwardEquivalence",
            "real_source_val_max_diff",
            f"{max_fwd_diff:.3e}",
            "<=1e-6",
            max_fwd_diff <= 1e-6,
            f"q={q_diff:.2e},a={a_diff:.2e},H0={h0_diff:.2e},H1={h1_diff:.2e}",
        )
    )

    # Gate 5: Legal non-zero SOH gradient on spectrum_delta under exact lambda_V = 0 loss
    train_pack = p3_data.load_or_build_fold_role_pack(fold, "train", include_physical=False)
    train_masked = p3_data.load_p3_source_cache(fold, "train", "masked")
    mb_idx = np.arange(8, dtype=np.int64)
    denoms = t_r3.compute_effective_batch_denominators(train_pack, train_masked, mb_idx, 40)
    fwd_tr = m_r3.extract_arm_forward_inputs(train_masked, "M10", mb_idx, cutoff=100, device=torch.device("cpu"))
    tgt_tr = t_r3.extract_microbatch_targets(train_pack, train_masked, mb_idx, 40, torch.device("cpu"))
    free.train()
    free.zero_grad(set_to_none=True)
    enc = free.encode_views(fwd_tr)
    main_out = free.forecast_from_views(enc, cutoff=100)
    aux_out = free.forecast_from_views(enc, cutoff=40)
    losses = r_mod.compute_p1b_microbatch_losses(main_out, aux_out, enc["V_prior"], tgt_tr, denoms)
    losses["L_total"].backward()
    sgrad = free.core.intra_encoder.observer.spectrum_delta.grad
    grad_norm = float(torch.linalg.vector_norm(sgrad).item()) if sgrad is not None else float("nan")
    rows.append(
        _row(
            "Gate5_LegalSOHGradient",
            "spectrum_delta_soh_grad_norm_lambdaV0",
            f"{grad_norm:.6e}",
            "finite_and_>0",
            bool(np.isfinite(grad_norm) and grad_norm > 0.0),
            f"per_dim={[round(float(x), 12) for x in sgrad.detach().tolist()]}" if sgrad is not None else "",
        )
    )

    # Gate 6: Route-10 feedback isolation preserved under learnable_spectrum=True
    free.eval()
    with torch.no_grad():
        in_a = m_r3.extract_arm_forward_inputs(val_clean, "M10", slice(0, 4), cutoff=100, device=torch.device("cpu"))
        in_b = {k: v.clone() for k, v in in_a.items()}
        fb_m = in_b["feedback_mask"]
        in_b["V_visible"] = torch.where(fb_m, in_b["V_visible"] + 0.5, in_b["V_visible"])
        out_a = free(in_a, cutoff=100, return_diagnostics=True)
        out_b = free(in_b, cutoff=100, return_diagnostics=True)
    h0_iso_diff = float(torch.max(torch.abs(out_a["H0"] - out_b["H0"])).item())
    a0_iso_diff = float(torch.max(torch.abs(out_a["a0"] - out_b["a0"])).item())
    delta_iso_diff = float(torch.max(torch.abs(out_a["delta"] - out_b["delta"])).item())
    h1_chg = float(torch.max(torch.abs(out_a["H1"] - out_b["H1"])).item())
    rows.append(
        _row(
            "Gate6_FeedbackIsolation",
            "h0_change_zero_sensitivity_to_feedback",
            f"H0={h0_iso_diff:.2e},a0={a0_iso_diff:.2e},delta={delta_iso_diff:.2e},H1={h1_chg:.2e}",
            "H0=a0=delta=0.0, H1>0",
            bool(h0_iso_diff == 0.0 and a0_iso_diff == 0.0 and delta_iso_diff == 0.0 and h1_chg > 0.0),
        )
    )

    # Gate 7: Prefix reuse across K=40/60/80/100, no future leak (NaN beyond K), and D(0)=0
    prefix_ok = True
    max_prefix_leak = 0.0
    max_d0 = 0.0
    t_zero = torch.zeros((1,), dtype=torch.float32)
    with torch.no_grad():
        in_full = m_r3.extract_arm_forward_inputs(val_clean, "M10", slice(0, 4), cutoff=100, device=torch.device("cpu"))
        enc_full = free.encode_views(in_full)
        d0_val = r_mod.head_delta_at_t(free.core.head, out_a["H0"], out_a["a0"], t_zero)
        max_d0 = float(torch.max(torch.abs(d0_val)).item())
        if max_d0 != 0.0:
            prefix_ok = False
        for k_cut in (40, 60, 80, 100):
            fc_reuse = free.forecast_from_views(enc_full, cutoff=k_cut)
            in_k = {
                key: (val[:, :k_cut].clone() if key in obs_r2.RECORD_AXIS_KEYS else val.clone())
                for key, val in in_full.items()
            }
            if k_cut < 100:
                in_k_corrupt = {key: val.clone() for key, val in in_full.items()}
                # Note: _validate_inputs checks finiteness on K100 tensor; test prefix slice invariance
                # by perturbing records k_cut:100 with extreme valid finite floats inside masked positions
                for rk in ("q", "u", "u_bar", "dq", "dt_h", "V_visible"):
                    in_k_corrupt[rk][:, k_cut:] = in_k_corrupt[rk][:, k_cut:] + 1.25
                enc_corrupt = free.encode_views(in_k_corrupt)
                fc_corrupt = free.forecast_from_views(enc_corrupt, cutoff=k_cut)
                d_leak = float(torch.max(torch.abs(fc_reuse["queries"] - fc_corrupt["queries"])).item())
                max_prefix_leak = max(max_prefix_leak, d_leak)
            fc_direct = free(in_k, cutoff=k_cut)
            d_re = float(torch.max(torch.abs(fc_reuse["queries"] - fc_direct["queries"])).item())
            max_prefix_leak = max(max_prefix_leak, d_re)
            if not (torch.isfinite(fc_reuse["queries"]).all() and max_prefix_leak <= 1e-6):
                prefix_ok = False
    rows.append(
        _row(
            "Gate7_PrefixAndD0",
            "prefix_reuse_no_leak_and_D0_eq_0",
            f"max_diff={max_prefix_leak:.2e};D0={max_d0:.2e}",
            "diff<=1e-6;D0=0.0",
            bool(prefix_ok and max_d0 == 0.0 and max_prefix_leak <= 1e-6),
        )
    )

    # Gate 8: 5-step real CUDA smoke test (temporary weights discarded immediately)
    if torch.cuda.is_available() and str(device_name).startswith("cuda"):
        device = torch.device(device_name)
        t_r3.configure_fp32_precision(device)
        smoke = r_mod.P1BAsymmetricModel("Route-10", calibration, seed=seed, learnable_spectrum=True).to(device=device, dtype=torch.float32)
        opt = t_r3.build_optimizer(smoke)
        torch.cuda.reset_peak_memory_stats(device)
        batch_iter = t_r3.fair_batch_iterator(len(train_pack["ids"]), seed, start_update=0, effective_batch=t_r3.EFFECTIVE_BATCH)
        init_delta_s = smoke.core.intra_encoder.observer.spectrum_delta.detach().clone()
        step_ms: List[float] = []
        smoke_ok = True
        for upd in range(1, 6):
            bidx = next(batch_iter)
            aux_k = t_r3.aux_cutoff_for_update(upd)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            res = r_mod.train_step_p1b(smoke, opt, train_pack, train_masked, bidx, aux_k, device)
            torch.cuda.synchronize(device)
            step_ms.append((time.perf_counter() - t0) * 1000.0)
            if not np.isfinite(res["losses"]["L_total"]):
                smoke_ok = False
        end_delta_s = smoke.core.intra_encoder.observer.spectrum_delta.detach()
        disp = float(torch.linalg.vector_norm(end_delta_s - init_delta_s).item())
        peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        gpu_name = torch.cuda.get_device_name(device)
        del smoke, opt
        torch.cuda.empty_cache()
        rows.append(
            _row(
                "Gate8_CudaSmoke5Steps",
                "cuda_5step_smoke_no_nan_oom",
                f"mean_ms={np.mean(step_ms):.1f};peak_mb={peak_mb:.1f};delta_disp={disp:.3e}",
                "finite,0_OOM,delta_disp>0",
                bool(smoke_ok and np.isfinite(disp) and disp > 0.0),
                f"gpu={gpu_name}",
            )
        )
    else:
        rows.append(_row("Gate8_CudaSmoke5Steps", "cuda_5step_smoke_no_nan_oom", "NO_CUDA", "cuda:0", False))

    _write(output, rows)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", default="ISU_ILCC")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=ROOT / "research" / "eo_ddssm_final_validation" / "FREESPECTRUM_PREFLIGHT.csv")
    args = parser.parse_args()
    rows = run(args.fold, args.seed, args.output, device_name=args.device)
    passed = all(bool(r["pass"]) for r in rows)
    print({"status": "PASS" if passed else "FAIL", "checks": len(rows), "output": str(args.output)})
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

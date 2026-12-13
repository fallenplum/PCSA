#!/usr/bin/env python3
"""Phase Core Ablation II: Precheck (9 Hard Gates), Training (20 New Runs), and Complete Multi-Seed Evaluation.

Modes:
  - precheck : Run all 9 mandatory pre-training hard gates -> core_ablation_ii_precheck.json.
  - train    : Train specified variant/seed in dedicated runs/phase_core_ablation_ii/ (never overwrites history).
  - evaluate : Aggregate historical s={42,2024} (A0, A1, A2, A5) + 20 new runs; compute multi-seed stats,
               fixed-seed & joint-seed+cluster 10,000-resample Bootstrap, 2x2 factorial effects (A0/A1/A2/A8),
               aux gradient/vRMSE diagnostics (incl. A10 unclipped ratio curve), and all required CSVs/JSONs.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

# Clean lightgbm stub
try:
    import lightgbm  # noqa: F401
except ImportError:
    import types as _types
    _lgbm_stub = _types.ModuleType("lightgbm")
    class _MissingLGBMRegressor:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("lightgbm is not installed")
    _lgbm_stub.LGBMRegressor = _MissingLGBMRegressor  # type: ignore[attr-defined]
    sys.modules["lightgbm"] = _lgbm_stub

from scripts.phase6.common import (
    PREFIX_GRID,
    resolve_and_verify_device,
    set_strict_fp32_determinism,
    summarize_dataset_equal,
    write_strict_json,
)
from scripts.phase_core_ablation.run_core_ablation import (
    _build_param_groups_safe,
    _compute_train_iq_norm_stats,
    _verify_a0_artifacts,
)
from scripts.phase_core_ablation_ii.core_ablation_ii_models import (
    CA2_SPECS,
    CA2_VARIANTS,
    build_ca2_model,
    count_train_and_infer_params,
)
from scripts.phase_electrossm_lite.electrossm_lite_models import build_variant_from_full_init
from scripts.phase_electrossm_lite.run_electrossm_lite import (
    BATCH_SIZE,
    BOOT_SEED,
    N_BOOT,
    _eval_variant_predictions,
    _load_common_data,
    _sha256_file,
)
from scripts.phase_intramamba.run_phase_intramamba import (
    AUX_GRAD_CAP_RATIO,
    _build_batch_tensors,
    _compute_soh_loss,
    _run_aux_packed,
)
from scripts.phase_q1.run_phase_q1 import (
    EPOCHS,
    ETA_MIN,
    LR,
    MAX_GRAD_NORM,
    WARMUP_FRAC,
    _write_csv,
    evaluate_predictions_full,
)

SEEDS_5: Tuple[int, ...] = (7, 42, 123, 2024, 3407)
SEEDS_2: Tuple[int, ...] = (42, 2024)


def _eval_single_seed(delta_pred: np.ndarray, va_sp: Dict[str, Any], anchor_va: np.ndarray) -> Dict[str, Any]:
    """Evaluate a single seed's [183, 4, MAX_TARGET_LEN] predictions via certified evaluate_predictions_full."""
    ev = evaluate_predictions_full({42: delta_pred, 2024: delta_pred}, va_sp, anchor_va)
    p42 = ev["pooled_by_seed"][42]
    mds = summarize_dataset_equal(p42)["macro_ds_cell_chg_mse"]
    cell_vec = np.asarray(p42["cell"]["eq_cell_chg_mse"], dtype=np.float64)
    valid_chg = np.asarray(p42["cell"]["valid_chg"], dtype=bool)
    ov = p42["overall"]
    assert abs(float(np.mean(cell_vec[valid_chg])) - float(ov["cell_change_mse"])) < 1e-12
    return {
        "overall": ov,
        "mae": ev["mae_mean"],
        "macro_ds_mse": float(mds),
        "by_S": {S: ev["by_S_mean"][S]["overall"] for S in PREFIX_GRID},
        "mae_by_S": {S: ev["mae_by_S_mean"][S] for S in PREFIX_GRID},
        "by_dataset": p42["by_dataset"],
        "cell_vec": cell_vec,
        "valid_chg": valid_chg,
    }


def run_precheck(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Gate 1: Verify historical A0 SHA256 & exact 0.0005733 reproduction
    _, a0_info = _verify_a0_artifacts(args, data)
    iq_mean, iq_std = _compute_train_iq_norm_stats(data["tr_dev"])

    tr_dev = data["tr_dev"]
    tr_macro_dev, stats_dev = data["tr_macro_dev"], data["stats_dev"]
    gram = data["gram_dev"]

    ci_b = torch.arange(8, dtype=torch.long, device=device)
    si_b = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long, device=device)
    s_b = torch.tensor([PREFIX_GRID[int(k)] for k in si_b.cpu()], dtype=torch.long, device=device)
    bt = _build_batch_tensors(tr_dev, tr_macro_dev, stats_dev, ci_b, si_b, int(s_b.max().item()))
    cyc_idx = torch.arange(1, int(s_b.max().item()) + 1, device=device).unsqueeze(0)
    act_b, act_c = torch.nonzero(bt["cyc_valid"] & (cyc_idx <= s_b.view(-1, 1)), as_tuple=True)

    # Gate 2: Exact parity between new runner A0 and original ElectroSSMLiteNet("ElectroSSM-Lite")
    orig_a0 = build_variant_from_full_init("ElectroSSM-Lite", 42, device)
    new_a0 = build_ca2_model("A0", 42, device, iq_mean, iq_std)
    orig_a0.eval()
    new_a0.eval()
    with torch.no_grad():
        k_orig, _ = orig_a0.forward_b3_knots(bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_b)
        k_new, _ = new_a0.forward_b3_knots(bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_b)
        a0_fwd_diff = float((k_orig - k_new).abs().max().item())
        ao_orig = _run_aux_packed(orig_a0, bt, act_b, act_c)
        ao_new = _run_aux_packed(new_a0, bt, act_b, act_c)
        a0_aux_diff = abs(float(ao_orig["loss_aux"].item()) - float(ao_new["loss_aux"].item()))
    assert a0_fwd_diff < 1e-6 and a0_aux_diff < 1e-6, f"A0 parity failed: fwd={a0_fwd_diff}, aux={a0_aux_diff}"
    print(f"[GATE 2 PASS] New runner A0 == original ElectroSSMLiteNet: fwd_diff={a0_fwd_diff:.2e}, aux_diff={a0_aux_diff:.2e}", flush=True)

    ref_sd = orig_a0.state_dict()
    gate_results: Dict[str, Any] = {}

    for var in CA2_VARIANTS:
        spec = CA2_SPECS[var]
        model = build_ca2_model(var, 42, device, iq_mean, iq_std)
        tr_p, inf_p = count_train_and_infer_params(model)
        # Gate 3: Exact parameter count check
        assert tr_p == spec["expected_train_params"], f"{var} train_params {tr_p} != {spec['expected_train_params']}"
        assert inf_p == spec["expected_infer_params"], f"{var} infer_params {inf_p} != {spec['expected_infer_params']}"
        if var == "A7":
            rel_p_diff = abs(tr_p - CA2_SPECS["A1"]["expected_train_params"]) / CA2_SPECS["A1"]["expected_train_params"]
            assert rel_p_diff < 0.05, f"A7 param diff {rel_p_diff:.4f} >= 5%"

        # Gate 4: Shared module initialization parity with A0
        max_init_diff = 0.0
        for k, v in model.state_dict().items():
            if k in ref_sd and ref_sd[k].shape == v.shape:
                max_init_diff = max(max_init_diff, float((v.cpu() - ref_sd[k].cpu()).abs().max().item()))
        assert max_init_diff == 0.0, f"{var} shared init mismatch: {max_init_diff}"

        # Gate 5: Forward, backward, finite values & gradients
        model.train()
        model.zero_grad()
        kn, _ = model.forward_b3_knots(bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_b)
        assert torch.isfinite(kn).all()
        l_soh = _compute_soh_loss(kn, gram, ci_b, si_b)
        l_soh.backward()
        gn_main = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.parameters() if p.grad is not None)).item())
        assert math.isfinite(gn_main) and gn_main > 0.0

        aux_gn = 0.0
        if model.use_aux:
            model.zero_grad()
            ao = _run_aux_packed(model, bt, act_b, act_c)
            ao["loss_aux"].backward()
            aux_gn = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.parameters() if p.grad is not None)).item())
            assert math.isfinite(aux_gn) and aux_gn > 0.0

        # Gate 6: Padding & c > S causality invariance
        model.eval()
        with torch.no_grad():
            pt_o = bt["pt_in"].clone()
            pt_p = bt["pt_in"].clone()
            pad_m = bt["step_id"] >= 3
            if pad_m.any():
                pt_p[pad_m] = 123.456
            ko, _ = model.forward_b3_knots(pt_o, bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_b)
            kp, _ = model.forward_b3_knots(pt_p, bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_b)
            pad_diff = float((ko - kp).abs().max().item())

            pt_c = bt["pt_in"].clone()
            for bi in range(ci_b.shape[0]):
                S_i = int(s_b[bi].item())
                if S_i < pt_c.shape[1]:
                    pt_c[bi, S_i:, :, :] = 99.0
            kc, _ = model.forward_b3_knots(pt_c, bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_b)
            causal_diff = float((ko - kc).abs().max().item())
        assert pad_diff < 1e-6 and causal_diff < 1e-6, f"{var} pad={pad_diff}, causal={causal_diff}"

        extra: Dict[str, Any] = {}
        # Gate 7: A7 cross-cycle chronological recurrence order check
        if var == "A7":
            with torch.no_grad():
                # Reverse valid cycle order inside prefix S=100 (row index 3) -> must change output!
                pt_rev = bt["pt_in"].clone()
                st_rev = bt["step_id"].clone()
                z_rev = bt["z_raw"].clone()
                cv_rev = bt["cyc_valid"].clone()
                for bi in range(ci_b.shape[0]):
                    S_i = int(s_b[bi].item())
                    v_idx = torch.nonzero(cv_rev[bi, :S_i], as_tuple=True)[0]
                    if v_idx.numel() > 2:
                        rev_idx = torch.flip(v_idx, dims=[0])
                        pt_rev[bi, v_idx] = pt_rev[bi, rev_idx]
                        st_rev[bi, v_idx] = st_rev[bi, rev_idx]
                        z_rev[bi, v_idx] = z_rev[bi, rev_idx]
                k_rev, _ = model.forward_b3_knots(pt_rev, bt["dt_sec"], st_rev, z_rev, bt["bypass"], cv_rev, bt["x_macro"], s_b)
                order_diff = float((ko - k_rev).abs().max().item())
            assert order_diff > 1e-6, f"A7 cross-cycle order invariance unexpectedly 0: {order_diff}"
            extra["a7_cycle_order_sensitivity_diff"] = round(order_diff, 6)

        # Gate 8: A8 RC channel zeroing & zero aux gradient
        if var == "A8":
            with torch.no_grad():
                pt_rc = bt["pt_in"].clone()
                pt_rc[:, :, :, 5:9] = 77.7
                krc, _ = model.forward_b3_knots(pt_rc, bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_b)
                rc_diff = float((ko - krc).abs().max().item())
            assert rc_diff == 0.0 and not model.use_aux and aux_gn == 0.0
            extra["a8_rc_mask_diff"] = rc_diff

        # Gate 9: A9 only changes aux voltage masking (identical main forward to A0, aux differs when eta != 0)
        if var == "A9":
            with torch.no_grad():
                main_vs_a0 = float((ko - k_orig).abs().max().item())
                ao_a9 = _run_aux_packed(model, bt, act_b, act_c)
                aux_vs_a0 = abs(float(ao_a9["loss_aux"].item()) - float(ao_orig["loss_aux"].item()))
            assert main_vs_a0 == 0.0 and aux_vs_a0 > 1e-6, f"A9 gate failed: main={main_vs_a0}, aux={aux_vs_a0}"
            extra["a9_main_vs_a0_diff"] = main_vs_a0
            extra["a9_aux_vs_a0_diff"] = round(aux_vs_a0, 6)

        gate_results[var] = {
            "train_params": tr_p, "infer_params": inf_p, "shared_init_diff": max_init_diff,
            "main_grad_norm": round(gn_main, 6), "aux_grad_norm": round(aux_gn, 6),
            "pad_diff": pad_diff, "causal_diff": causal_diff, **extra, "status": "PASS",
        }
        print(f"  [GATE PASS] {var:3s} | tot={tr_p:,} inf={inf_p:,} init=0 pad={pad_diff:.1e} causal={causal_diff:.1e} {extra}", flush=True)

    write_strict_json(out_dir / "core_ablation_ii_precheck.json", {
        "experiment": "Phase Core Ablation II Precheck (All 9 Hard Gates)",
        "test_accessed": False,
        "train_ordered_id_sha256": data["tr_sha"],
        "val_ordered_id_sha256": data["va_sha"],
        "a0_verified_artifacts": a0_info,
        "a0_runner_parity": {"fwd_diff": a0_fwd_diff, "aux_diff": a0_aux_diff},
        "iq_norm_train_mean": [round(float(x), 6) for x in iq_mean.cpu()],
        "iq_norm_train_std": [round(float(x), 6) for x in iq_std.cpu()],
        "gates": gate_results,
    })
    print("[PRECHECK_II_DONE] All 9 hard gates PASSED!", flush=True)


def run_train(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    var = args.variant
    assert var in CA2_VARIANTS
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)

    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    tr_dev, ev_dev = data["tr_dev"], data["ev_dev"]
    tr_macro_dev, ev_macro_dev, stats_dev = data["tr_macro_dev"], data["ev_macro_dev"], data["stats_dev"]
    M_B3_dev, gram = data["M_B3_dev"], data["gram_dev"]
    iq_mean, iq_std = _compute_train_iq_norm_stats(tr_dev)

    N_tr = tr_dev["x9"].shape[0]
    n_pairs = N_tr * len(PREFIX_GRID)
    steps_per_epoch = math.ceil(n_pairs / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = max(1, int(round(WARMUP_FRAC * total_steps)))
    assert total_steps == 4380

    all_c = torch.arange(N_tr, device=device).repeat_interleave(len(PREFIX_GRID))
    all_si = torch.arange(len(PREFIX_GRID), device=device).repeat(N_tr)
    prefix_vals = torch.tensor(PREFIX_GRID, dtype=torch.long, device=device)

    seeds_to_run = [int(args.only_seed)] if args.only_seed else list(SEEDS_2)
    for sd in seeds_to_run:
        ckpt_path = runs_dir / f"{var}_s{sd}_ckpt.pt"
        pred_path = runs_dir / f"{var}_s{sd}_val_{va_tag}.npz"
        log_path = runs_dir / f"{var}_s{sd}_train_log.json"
        if args.skip_existing and pred_path.exists() and log_path.exists():
            print(f"[SKIP] {var} s={sd} already exists.", flush=True)
            continue

        print(f"\n=== Training {var} ({CA2_SPECS[var]['display_name']}) seed={sd} on {torch.cuda.get_device_name(device.index or 0)} ===", flush=True)
        set_strict_fp32_determinism()
        torch.manual_seed(sd)
        torch.cuda.manual_seed_all(sd)

        # For A0 new seeds, instantiate exact original ElectroSSMLiteNet ("ElectroSSM-Lite")!
        if var == "A0":
            model: nn.Module = build_variant_from_full_init("ElectroSSM-Lite", sd, device)
            use_aux = True
            use_cap = True
        else:
            model = build_ca2_model(var, sd, device, iq_mean, iq_std)
            use_aux = bool(CA2_SPECS[var]["use_aux"])
            use_cap = bool(CA2_SPECS[var]["use_aux_grad_cap"])

        tr_p, inf_p = count_train_and_infer_params(model)
        assert tr_p == CA2_SPECS[var]["expected_train_params"]

        opt = torch.optim.AdamW(_build_param_groups_safe(model), lr=LR)

        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
            cos_w = 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))
            return (ETA_MIN / LR) + (1.0 - (ETA_MIN / LR)) * cos_w

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
        enc_params = model.shared_encoder_params()
        rng = torch.Generator(device="cpu").manual_seed(sd + 10007)

        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        raw_ratios: List[float] = []
        eff_ratios: List[float] = []
        clip_hits: List[float] = []
        main_gns: List[float] = []
        aux_gns_raw: List[float] = []
        epoch_logs: List[Dict[str, Any]] = []
        last_soh, last_aux = float("nan"), 0.0

        for ep in range(1, EPOCHS + 1):
            model.train()
            perm = torch.randperm(n_pairs, generator=rng).to(device)
            ep_raw_r, ep_eff_r, ep_clip, ep_gn_m, ep_gn_a = [], [], [], [], []
            for step_start in range(0, n_pairs, BATCH_SIZE):
                opt.zero_grad(set_to_none=True)
                b_idx = perm[step_start : min(n_pairs, step_start + BATCH_SIZE)]
                ci = all_c[b_idx]
                si = all_si[b_idx]
                s_batch = prefix_vals[si]
                s_max_b = int(s_batch.max().item())

                bt = _build_batch_tensors(tr_dev, tr_macro_dev, stats_dev, ci, si, s_max_b)
                kn, _ = model.forward_b3_knots(
                    bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"],
                    bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_batch,
                )
                l_soh = _compute_soh_loss(kn, gram, ci, si)
                last_soh = float(l_soh.detach().item())
                l_soh.backward()

                if use_aux:
                    g_main = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_params]
                    for p in enc_params:
                        if p.grad is not None:
                            p.grad.zero_()

                    cyc_idx = torch.arange(1, s_max_b + 1, device=device).unsqueeze(0)
                    act_b, act_c = torch.nonzero(bt["cyc_valid"] & (cyc_idx <= s_batch.view(-1, 1)), as_tuple=True)
                    ao = _run_aux_packed(model, bt, act_b, act_c)
                    last_aux = float(ao["loss_aux"].detach().item())
                    ao["loss_aux"].backward()

                    g_aux = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_params]
                    nm = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_main))
                    na = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_aux))
                    raw_r = na / max(nm, 1e-12)
                    if use_cap:
                        cap_scale = min(1.0, (AUX_GRAD_CAP_RATIO * nm) / na) if (na > 1e-12 and nm > 0.0) else 0.0
                        was_clipped = 1.0 if cap_scale < 1.0 - 1e-9 else 0.0
                    else:
                        # A10: w/o 15% aux grad clip (alpha = 1.0)
                        cap_scale = 1.0
                        was_clipped = 0.0
                    eff_r = (cap_scale * na) / max(nm, 1e-12)

                    raw_ratios.append(raw_r)
                    eff_ratios.append(eff_r)
                    clip_hits.append(was_clipped)
                    main_gns.append(nm)
                    aux_gns_raw.append(na)
                    ep_raw_r.append(raw_r)
                    ep_eff_r.append(eff_r)
                    ep_clip.append(was_clipped)
                    ep_gn_m.append(nm)
                    ep_gn_a.append(na)

                    for p, gm, ga in zip(enc_params, g_main, g_aux):
                        p.grad = gm + cap_scale * ga

                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                opt.step()
                sched.step()

            if ep in (1, 5, 10, 20, 30, 45, 60):
                rec: Dict[str, Any] = {"epoch": ep, "last_soh_loss": round(last_soh, 6), "last_aux_loss": round(last_aux, 6)}
                if use_aux:
                    rec.update({
                        "raw_aux_to_main_ratio_mean": round(float(np.mean(ep_raw_r)), 4),
                        "raw_aux_to_main_ratio_p90": round(float(np.percentile(ep_raw_r, 90)), 4),
                        "eff_aux_to_main_ratio_mean": round(float(np.mean(ep_eff_r)), 4),
                        "clip_activation_pct": round(100.0 * float(np.mean(ep_clip)), 2),
                        "main_grad_norm_mean": round(float(np.mean(ep_gn_m)), 6),
                        "aux_grad_norm_raw_mean": round(float(np.mean(ep_gn_a)), 6),
                    })
                    if ep in (5, 30, 60):
                        _, tr_rmse = _eval_variant_predictions(model, tr_dev, tr_macro_dev, stats_dev, M_B3_dev, device, eval_aux=True)
                        _, va_rmse = _eval_variant_predictions(model, ev_dev, ev_macro_dev, stats_dev, M_B3_dev, device, eval_aux=True)
                        rec["train_v_rmse_mv"] = round(float(tr_rmse or float("nan")), 3)
                        rec["val_v_rmse_mv"] = round(float(va_rmse or float("nan")), 3)
                        print(f"  [{var} s={sd} ep={ep:2d}] tr_v={tr_rmse:.2f}mV va_v={va_rmse:.2f}mV raw_r={rec['raw_aux_to_main_ratio_mean']:.2f} eff_r={rec['eff_aux_to_main_ratio_mean']:.3f} clip={rec['clip_activation_pct']:.1f}%", flush=True)
                else:
                    if ep in (5, 30, 60):
                        print(f"  [{var} s={sd} ep={ep:2d}] last_soh={last_soh:.6f}", flush=True)
                epoch_logs.append(rec)

        torch.cuda.synchronize(device)
        train_sec = time.perf_counter() - t0
        peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))

        torch.cuda.synchronize(device)
        t_inf = time.perf_counter()
        deltas_val, val_v_rmse_mv = _eval_variant_predictions(model, ev_dev, ev_macro_dev, stats_dev, M_B3_dev, device, eval_aux=use_aux)
        torch.cuda.synchronize(device)
        val_infer_ms = (time.perf_counter() - t_inf) * 1000.0

        ev_s = _eval_single_seed(deltas_val, va_sp, anchor_va)
        ov = ev_s["overall"]
        mds = ev_s["macro_ds_mse"]

        torch.save({
            "variant": var, "seed": sd,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "train_ordered_id_sha256": data["tr_sha"], "val_ordered_id_sha256": data["va_sha"],
            "test_accessed": False,
        }, ckpt_path)
        np.savez_compressed(pred_path, delta_pred=deltas_val)

        write_strict_json(log_path, {
            "variant": var, "display_name": CA2_SPECS[var]["display_name"], "seed": sd,
            "total_params": tr_p, "infer_params": inf_p, "use_aux": use_aux, "use_aux_grad_cap": use_cap,
            "epochs": EPOCHS, "steps": total_steps, "batch_size": BATCH_SIZE,
            "train_sec": round(train_sec, 2), "train_peak_vram_gb": round(peak_vram_gb, 3),
            "val_infer_ms": round(val_infer_ms, 2),
            "val_v_rmse_mv": round(float(val_v_rmse_mv), 3) if val_v_rmse_mv is not None else None,
            "raw_aux_to_main_ratio_mean": round(float(np.mean(raw_ratios)), 4) if raw_ratios else 0.0,
            "raw_aux_to_main_ratio_median": round(float(np.median(raw_ratios)), 4) if raw_ratios else 0.0,
            "eff_aux_to_main_ratio_mean": round(float(np.mean(eff_ratios)), 4) if eff_ratios else 0.0,
            "clip_activation_pct": round(100.0 * float(np.mean(clip_hits)), 2) if clip_hits else 0.0,
            "main_grad_norm_mean": round(float(np.mean(main_gns)), 6) if main_gns else 0.0,
            "aux_grad_norm_raw_mean": round(float(np.mean(aux_gns_raw)), 6) if aux_gns_raw else 0.0,
            "val_cell_chg_mse": round(float(ov["cell_change_mse"]), 7),
            "val_point_mape_pct": round(float(ov["point_mape_pct"]), 4),
            "val_macro_ds_mse": round(float(mds), 7),
            "ckpt_path": str(ckpt_path), "ckpt_sha256": _sha256_file(ckpt_path),
            "pred_path": str(pred_path), "pred_sha256": _sha256_file(pred_path),
            "test_accessed": False, "epoch_logs": epoch_logs,
        })
        print(
            f"  [DONE {var} s={sd}] CellChgMSE={ov['cell_change_mse']:.7f} | PtMAPE={ov['point_mape_pct']:.4f}% | "
            f"MacroDS={mds:.7f} | vRMSE={val_v_rmse_mv if val_v_rmse_mv is not None else -1:.2f}mV | time={train_sec:.1f}s | VRAM={peak_vram_gb:.2f}GB",
            flush=True,
        )


def _multi_seed_bootstrap(
    ref_mat: np.ndarray,   # [n_seeds, n_valid_cells]
    cand_mat: np.ndarray,  # [n_seeds, n_valid_cells]
    clusters: np.ndarray,  # [n_valid_cells]
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> Dict[str, Any]:
    """Compute BOTH (1) fixed-seed-set cluster-resampled 95% CI and (2) joint matched-seed + cluster sensitivity 95% CI."""
    n_sd = ref_mat.shape[0]
    ref_mean_cell = np.mean(ref_mat, axis=0)
    cand_mean_cell = np.mean(cand_mat, axis=0)
    r_pt = float(np.mean(ref_mean_cell))
    c_pt = float(np.mean(cand_mean_cell))
    abs_diff = c_pt - r_pt  # negative means cand improves over ref
    rel_err_red_pct = 100.0 * (r_pt - c_pt) / max(r_pt, 1e-12)  # positive means cand lowers MSE

    uniq = np.unique(clusters)
    c_idx = [np.nonzero(clusters == c)[0] for c in uniq]
    n_c = len(uniq)
    rng = np.random.default_rng(seed)

    # 1. Fixed seed set, cluster-resampled
    b_fixed = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([c_idx[k] for k in pick])
        rm = float(np.mean(ref_mean_cell[idx]))
        cm = float(np.mean(cand_mean_cell[idx]))
        b_fixed[b] = 100.0 * (rm - cm) / max(rm, 1e-12)

    # 2. Joint matched-seed + cluster-resampled sensitivity
    b_joint = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_pick = rng.integers(0, n_sd, size=n_sd)
        c_pick = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([c_idx[k] for k in c_pick])
        rm = float(np.mean(ref_mat[s_pick][:, idx]))
        cm = float(np.mean(cand_mat[s_pick][:, idx]))
        b_joint[b] = 100.0 * (rm - cm) / max(rm, 1e-12)

    # Per-seed win count
    seed_wins = int(np.sum(np.mean(cand_mat, axis=1) < np.mean(ref_mat, axis=1)))
    return {
        "n_seeds": n_sd,
        "seed_wins": f"{seed_wins}/{n_sd}",
        "ref_mse": round(r_pt, 7),
        "cand_mse": round(c_pt, 7),
        "diff_cand_minus_ref": round(abs_diff, 7),
        "rel_error_reduction_pct": round(rel_err_red_pct, 3),
        "fixed_seed_ci95_lo_pct": round(float(np.percentile(b_fixed, 2.5)), 3),
        "fixed_seed_ci95_hi_pct": round(float(np.percentile(b_fixed, 97.5)), 3),
        "fixed_seed_boot_positive_rate_pct": round(100.0 * float(np.mean(b_fixed > 0.0)), 2),
        "joint_seed_cluster_ci95_lo_pct": round(float(np.percentile(b_joint, 2.5)), 3),
        "joint_seed_cluster_ci95_hi_pct": round(float(np.percentile(b_joint, 97.5)), 3),
        "joint_seed_cluster_positive_rate_pct": round(100.0 * float(np.mean(b_joint > 0.0)), 2),
        "improved_cell_pct": round(100.0 * float(np.mean(cand_mean_cell < ref_mean_cell)), 2),
    }


def run_evaluate(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    ac_va = va_sp["aging_condition_id"].numpy()
    ds_va = list(va_sp["dataset"])
    fn_va = list(va_sp["file_name"])
    eol_va = va_sp["eol_cycle_number"].numpy().astype(np.int64)

    lite_runs = Path(args.lite_runs_dir)
    ca1_runs = Path(args.ca1_runs_dir)
    ca2_runs = Path(args.runs_dir)

    # Locate every variant x seed artifact cleanly (reusing historical s={42,2024} for A0/A1/A2/A5!)
    variant_seeds: Dict[str, Tuple[int, ...]] = {
        "A0": SEEDS_5, "A1": SEEDS_5, "A5": SEEDS_5, "A7": SEEDS_5,
        "A2": SEEDS_2, "A8": SEEDS_2, "A9": SEEDS_2, "A10": SEEDS_2,
    }
    display_map = {
        "A0": "ElectroSSM-Lite (A0)", "A1": "w/o Physics Loss (A1)", "A2": "w/o RC Features (A2)",
        "A5": "MLP Reconstruction (A5)", "A7": "Cross-Cycle Mamba2 (A7)",
        "A8": "w/o RC & w/o Physics (A8)", "A9": "w/o Aux Voltage Mask (A9)", "A10": "w/o 15% Aux Grad Clip (A10)",
    }

    def _resolve_paths(var: str, sd: int) -> Tuple[Path, Path]:
        if var == "A0" and sd in SEEDS_2:
            return lite_runs / f"ElectroSSM-Lite_s{sd}_val_{va_tag}.npz", lite_runs / f"ElectroSSM-Lite_s{sd}_train_log.json"
        if var in ("A1", "A2", "A5") and sd in SEEDS_2:
            return ca1_runs / f"{var}_s{sd}_val_{va_tag}.npz", ca1_runs / f"{var}_s{sd}_train_log.json"
        return ca2_runs / f"{var}_s{sd}_val_{va_tag}.npz", ca2_runs / f"{var}_s{sd}_train_log.json"

    evals_by_vs: Dict[str, Dict[int, Dict[str, Any]]] = {}
    logs_by_vs: Dict[str, Dict[int, Dict[str, Any]]] = {}
    artifacts_receipt: Dict[str, Any] = {}

    for var, sds in variant_seeds.items():
        evals_by_vs[var] = {}
        logs_by_vs[var] = {}
        artifacts_receipt[var] = {}
        for sd in sds:
            pp, lp = _resolve_paths(var, sd)
            assert pp.exists(), f"Missing pred: {pp}"
            dp = np.load(pp, allow_pickle=False)["delta_pred"].astype(np.float32)
            evals_by_vs[var][sd] = _eval_single_seed(dp, va_sp, anchor_va)
            lg = json.loads(lp.read_text(encoding="utf-8")) if lp.exists() else {}
            logs_by_vs[var][sd] = lg
            artifacts_receipt[var][f"s{sd}"] = {
                "pred_path": str(pp), "pred_sha256": _sha256_file(pp),
                "ckpt_path": lg.get("ckpt_path", ""), "ckpt_sha256": lg.get("ckpt_sha256", ""),
            }

    # Verify A0 historical 2-seed exact parity
    a0_2s_mse = 0.5 * (evals_by_vs["A0"][42]["overall"]["cell_change_mse"] + evals_by_vs["A0"][2024]["overall"]["cell_change_mse"])
    assert abs(a0_2s_mse - 0.0005733) < 1e-6, f"A0 2-seed mismatch: {a0_2s_mse}"

    summary_rows, seed_rows, prefix_rows, domain_rows, cell_seed_rows, aux_rows = [], [], [], [], [], []
    ds_names = sorted(evals_by_vs["A0"][42]["by_dataset"].keys())
    valid_chg = evals_by_vs["A0"][42]["valid_chg"]

    print("\n=== PHASE CORE ABLATION II UNIFIED SUMMARY ===", flush=True)
    for var, sds in variant_seeds.items():
        c_mses = [float(evals_by_vs[var][sd]["overall"]["cell_change_mse"]) for sd in sds]
        p_mses = [float(evals_by_vs[var][sd]["overall"]["point_change_mse"]) for sd in sds]
        pt_mapes = [float(evals_by_vs[var][sd]["overall"]["point_mape_pct"]) for sd in sds]
        c_mapes = [float(evals_by_vs[var][sd]["overall"]["cell_mape_pct"]) for sd in sds]
        pt_maes = [float(evals_by_vs[var][sd]["mae"]["point_mae"]) for sd in sds]
        c_maes = [float(evals_by_vs[var][sd]["mae"]["cell_mae"]) for sd in sds]
        macros = [float(evals_by_vs[var][sd]["macro_ds_mse"]) for sd in sds]

        lgs = [logs_by_vs[var][sd] for sd in sds]
        tot_p = int(lgs[-1].get("total_params", CA2_SPECS.get(var, {}).get("expected_train_params", 176042)))
        inf_p = int(lgs[-1].get("infer_params", CA2_SPECS.get(var, {}).get("expected_infer_params", 170788)))
        t_secs = [float(l.get("train_sec", 0.0)) for l in lgs]
        vrams = [float(l.get("train_peak_vram_gb", l.get("train_peak_vram_mb", 0.0) / 1024.0)) for l in lgs]
        inf_ms = [float(l.get("val_infer_ms", l.get("val_infer_total_ms", 0.0))) for l in lgs]
        v_rmses = [float(l["val_v_rmse_mv"]) for l in lgs if l.get("val_v_rmse_mv") is not None]

        summary_rows.append({
            "variant": var, "display_name": display_map[var], "n_seeds": len(sds),
            "seeds": ",".join(str(s) for s in sds),
            "total_params": tot_p, "infer_params": inf_p,
            "cell_change_mse_mean": round(float(np.mean(c_mses)), 7),
            "cell_change_mse_std": round(float(np.std(c_mses, ddof=1)) if len(sds) > 1 else 0.0, 7),
            "point_change_mse_mean": round(float(np.mean(p_mses)), 7),
            "point_mape_pct_mean": round(float(np.mean(pt_mapes)), 4),
            "cell_mape_pct_mean": round(float(np.mean(c_mapes)), 4),
            "point_mae_mean": round(float(np.mean(pt_maes)), 5),
            "cell_mae_mean": round(float(np.mean(c_maes)), 5),
            "macro_ds_mse_mean": round(float(np.mean(macros)), 7),
            "val_aux_v_rmse_mv_mean": round(float(np.mean(v_rmses)), 3) if v_rmses else "",
            "train_sec_mean": round(float(np.mean(t_secs)), 2),
            "train_peak_vram_gb_max": round(float(np.max(vrams)), 3),
            "val_infer_ms_mean": round(float(np.mean(inf_ms)), 2),
        })
        print(
            f"  {var:3s} ({len(sds)} seeds) | CellMSE={np.mean(c_mses):.7f} ± {np.std(c_mses, ddof=1):.7f} | "
            f"PtMAPE={np.mean(pt_mapes):.4f}% | Macro={np.mean(macros):.7f}",
            flush=True,
        )

        for sd in sds:
            ev = evals_by_vs[var][sd]
            lg = logs_by_vs[var][sd]
            seed_rows.append({
                "variant": var, "seed": sd,
                "cell_change_mse": round(float(ev["overall"]["cell_change_mse"]), 7),
                "point_change_mse": round(float(ev["overall"]["point_change_mse"]), 7),
                "point_mape_pct": round(float(ev["overall"]["point_mape_pct"]), 4),
                "cell_mape_pct": round(float(ev["overall"]["cell_mape_pct"]), 4),
                "point_mae": round(float(ev["mae"]["point_mae"]), 5),
                "cell_mae": round(float(ev["mae"]["cell_mae"]), 5),
                "macro_ds_mse": round(float(ev["macro_ds_mse"]), 7),
                "val_aux_v_rmse_mv": lg.get("val_v_rmse_mv", ""),
            })
            if var in ("A0", "A2", "A5", "A9", "A10"):
                aux_rows.append({
                    "variant": var, "seed": sd,
                    "val_cell_chg_mse": round(float(ev["overall"]["cell_change_mse"]), 7),
                    "val_aux_v_rmse_mv": lg.get("val_v_rmse_mv", ""),
                    "raw_aux_to_main_ratio_mean": lg.get("raw_aux_to_main_ratio_mean", ""),
                    "raw_aux_to_main_ratio_median": lg.get("raw_aux_to_main_ratio_median", ""),
                    "eff_aux_to_main_ratio_mean": lg.get("eff_aux_to_main_ratio_mean", lg.get("aux_main_grad_ratio_mean", "")),
                    "clip_activation_pct": lg.get("clip_activation_pct", ""),
                    "main_grad_norm_mean": lg.get("main_grad_norm_mean", ""),
                    "aux_grad_norm_raw_mean": lg.get("aux_grad_norm_raw_mean", ""),
                })
            for i in range(len(fn_va)):
                cell_seed_rows.append({
                    "variant": var, "seed": sd, "cell_idx": i, "dataset": ds_va[i],
                    "file_name": fn_va[i], "aging_condition_id": int(ac_va[i]), "eol_cycle": int(eol_va[i]),
                    "eq_cell_chg_mse": round(float(ev["cell_vec"][i]), 8) if np.isfinite(ev["cell_vec"][i]) else "",
                })

        for S in PREFIX_GRID:
            prefix_rows.append({
                "variant": var, "n_seeds": len(sds), "S": S,
                "cell_change_mse_mean": round(float(np.mean([evals_by_vs[var][sd]["by_S"][S]["cell_change_mse"] for sd in sds])), 7),
                "point_mape_pct_mean": round(float(np.mean([evals_by_vs[var][sd]["by_S"][S]["point_mape_pct"] for sd in sds])), 4),
                "point_mae_mean": round(float(np.mean([evals_by_vs[var][sd]["mae_by_S"][S]["point_mae"] for sd in sds])), 5),
            })
        for d in ds_names:
            domain_rows.append({
                "variant": var, "n_seeds": len(sds), "dataset": d,
                "n_cells": int(evals_by_vs[var][sds[0]]["by_dataset"][d]["n_cells"]),
                "cell_change_mse_mean": round(float(np.mean([evals_by_vs[var][sd]["by_dataset"][d]["cell_change_mse"] for sd in sds])), 7),
                "point_mape_pct_mean": round(float(np.mean([evals_by_vs[var][sd]["by_dataset"][d]["point_mape_pct"] for sd in sds])), 4),
            })

    # Preset paired Bootstrap comparisons (both fixed-seed & joint-seed+cluster!)
    comps = [
        ("A0 vs A1 (5-seed: Physics Loss Gain)", "A1", "A0", SEEDS_5),
        ("A0 vs A5 (5-seed: RC Eq vs MLP Recon)", "A5", "A0", SEEDS_5),
        ("A5 vs A1 (5-seed: MLP Recon vs No Aux)", "A1", "A5", SEEDS_5),
        ("A1 vs A7 (5-seed: Intra-Cycle vs Cross-Cycle Mamba2)", "A7", "A1", SEEDS_5),
        ("A0 vs A9 (2-seed: Aux Voltage Masking Gain)", "A9", "A0", SEEDS_2),
        ("A0 vs A10 (2-seed: 15% Aux Grad Clip Gain)", "A10", "A0", SEEDS_2),
    ]
    boot_rows = []
    print("\n=== MULTI-SEED PAIRED CLUSTER BOOTSTRAP (10,000 resamples) ===", flush=True)
    for label, ref_k, cand_k, sds in comps:
        r_mat = np.stack([evals_by_vs[ref_k][sd]["cell_vec"][valid_chg] for sd in sds], axis=0)
        c_mat = np.stack([evals_by_vs[cand_k][sd]["cell_vec"][valid_chg] for sd in sds], axis=0)
        b = _multi_seed_bootstrap(r_mat, c_mat, ac_va[valid_chg])
        boot_rows.append({"comparison": label, "ref": ref_k, "cand": cand_k, **b})
        print(
            f"  {label:52s} | red={b['rel_error_reduction_pct']:+.2f}% | "
            f"fixed95=[{b['fixed_seed_ci95_lo_pct']:+.2f}%, {b['fixed_seed_ci95_hi_pct']:+.2f}%] | "
            f"joint95=[{b['joint_seed_cluster_ci95_lo_pct']:+.2f}%, {b['joint_seed_cluster_ci95_hi_pct']:+.2f}%] | wins={b['seed_wins']}",
            flush=True,
        )

    # 2x2 Factorial Analysis on {RC Input} x {Physics Loss} using common 2 seeds {42, 2024}: A0(1,1), A1(1,0), A2(0,1), A8(0,0)
    def _m2(v: str) -> np.ndarray:
        return 0.5 * (evals_by_vs[v][42]["cell_vec"][valid_chg] + evals_by_vs[v][2024]["cell_vec"][valid_chg])

    v00, v01, v10, v11 = _m2("A8"), _m2("A2"), _m2("A1"), _m2("A0")
    # Main effect of RC input = 0.5 * ((A0 - A2) + (A1 - A8))  (negative = RC lowers MSE)
    # Main effect of Physics  = 0.5 * ((A0 - A1) + (A2 - A8))  (negative = Physics lowers MSE)
    # Interaction             = (A0 - A1) - (A2 - A8)          (negative = positive synergy)
    eff_rc = 0.5 * ((v11 - v01) + (v10 - v00))
    eff_ph = 0.5 * ((v11 - v10) + (v01 - v00))
    eff_int = (v11 - v10) - (v01 - v00)

    uniq = np.unique(ac_va[valid_chg])
    c_idx = [np.nonzero(ac_va[valid_chg] == c)[0] for c in uniq]
    n_c = len(uniq)
    rng = np.random.default_rng(BOOT_SEED)
    fac_rows = []
    for name, vec in (
        ("Main Effect: RC Input Features (mean(A0-A2, A1-A8))", eff_rc),
        ("Main Effect: Physics Aux Training (mean(A0-A1, A2-A8))", eff_ph),
        ("Interaction: RC Input x Physics ((A0-A1) - (A2-A8))", eff_int),
    ):
        boots = np.empty(N_BOOT, dtype=np.float64)
        for b in range(N_BOOT):
            pick = rng.integers(0, n_c, size=n_c)
            idx = np.concatenate([c_idx[k] for k in pick])
            boots[b] = float(np.mean(vec[idx]))
        pt = float(np.mean(vec))
        lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        fac_rows.append({
            "effect": name, "seeds": "42,2024",
            "a0_rc1_ph1": round(float(np.mean(v11)), 7), "a1_rc1_ph0": round(float(np.mean(v10)), 7),
            "a2_rc0_ph1": round(float(np.mean(v01)), 7), "a8_rc0_ph0": round(float(np.mean(v00)), 7),
            "effect_delta_mse": round(pt, 7), "ci95_lo": round(lo, 7), "ci95_hi": round(hi, 7),
            "boot_negative_rate_pct": round(100.0 * float(np.mean(boots < 0.0)), 2),
        })
        print(f"  [2x2] {name:56s} | delta={pt:+.7f} | 95% CI=[{lo:+.7f}, {hi:+.7f}]", flush=True)

    _write_csv(out_dir / "core_ablation_ii_summary.csv", summary_rows)
    _write_csv(out_dir / "core_ablation_ii_per_seed.csv", seed_rows)
    _write_csv(out_dir / "core_ablation_ii_per_prefix.csv", prefix_rows)
    _write_csv(out_dir / "core_ablation_ii_per_domain.csv", domain_rows)
    _write_csv(out_dir / "core_ablation_ii_per_cell_seed.csv", cell_seed_rows)
    _write_csv(out_dir / "core_ablation_ii_paired_bootstrap.csv", boot_rows)
    _write_csv(out_dir / "core_ablation_ii_factorial_effects.csv", fac_rows)
    _write_csv(out_dir / "core_ablation_ii_aux_diagnostics.csv", aux_rows)

    write_strict_json(out_dir / "core_ablation_ii_repro_receipt.json", {
        "experiment": "Phase Core Ablation II (Multi-Seed + A7 Cross-Cycle Mamba2 + A8/A9/A10 Mechanism)",
        "base_commit": "b0ff0d8bfbd02909c12892f0a7a54906f3a0d96a",
        "test_accessed": False,
        "train_ordered_id_sha256": data["tr_sha"],
        "val_ordered_id_sha256": data["va_sha"],
        "artifacts": artifacts_receipt,
        "a10_unclipped_ratio_curves": {
            f"s{sd}": logs_by_vs["A10"][sd].get("epoch_logs", []) for sd in SEEDS_2
        },
        "a9_epoch_curves": {
            f"s{sd}": logs_by_vs["A9"][sd].get("epoch_logs", []) for sd in SEEDS_2
        },
    })
    print(f"\n[CORE_ABLATION_II_EVAL_DONE] Saved all 10 CSV/JSON files to {out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase Core Ablation II")
    ap.add_argument("--mode", type=str, required=True, choices=["precheck", "train", "evaluate"])
    ap.add_argument("--variant", type=str, default="A0")
    ap.add_argument("--only-seed", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--meta", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/phase3x_raw_meta_ir.pt")
    ap.add_argument("--temp", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/d3_causal_temp_notest.npz")
    ap.add_argument("--intramamba-npz", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/intramamba_cache_notest.npz")
    ap.add_argument("--lite-manifest", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_electrossm_lite/electrossm_lite_artifacts_manifest.json")
    ap.add_argument("--lite-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_electrossm_lite")
    ap.add_argument("--ca1-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_core_ablation")
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_core_ablation_ii")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_core_ablation_ii")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    args = ap.parse_args()

    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    data = _load_common_data(args, device)
    if args.mode == "precheck":
        run_precheck(args, data, device)
    elif args.mode == "train":
        run_train(args, data, device)
    else:
        run_evaluate(args, data, device)


if __name__ == "__main__":
    main()

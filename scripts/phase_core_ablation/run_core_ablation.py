#!/usr/bin/env python3
"""Phase Core Ablation: Precheck Gates, Training (A1..A6 x 2 seeds), and Certified Evaluation + Bootstrap.

Strict Protocol (exact inheritance of ElectroSSM-Lite 7f7dc6be):
  - BatteryLife V10, Liion_split_seed2024 (Train_578 -> VAL_183), Test_171 sealed (test_accessed=False).
  - S in {10, 25, 50, 100}, seed in {42, 2024}, 60 epochs, bs=32, 4380 steps, strict FP32, NO VAL early stopping.
  - A0 reuses certified ElectroSSM-Lite dual-seed artifacts (0 retraining).
  - A1..A6 trained cleanly (12 runs total) with exact shared initial weights & identical batch permutation.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import hashlib
import json
import math
import socket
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

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN, PREFIX_LEN
from scripts.phase6.common import (
    PREFIX_GRID,
    compute_ordered_id_sha256,
    resolve_and_verify_device,
    set_strict_fp32_determinism,
    summarize_dataset_equal,
    write_strict_json,
)
from scripts.phase_core_ablation.core_ablation_models import (
    CORE_SPECS,
    CORE_VARIANTS,
    TRAIN_VARIANTS,
    CoreAblationNet,
    build_core_ablation_model,
    build_intramamba_param_groups,
    count_train_and_infer_params,
)
from scripts.phase_electrossm_lite.electrossm_lite_models import ElectroSSMLiteNet
from scripts.phase_electrossm_lite.run_electrossm_lite import (
    BATCH_SIZE,
    BOOT_SEED,
    N_BOOT,
    _bootstrap_row,
    _eval_variant_predictions,
    _extract_exact_cell_change_mse_vec,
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
    SEEDS,
    WARMUP_FRAC,
    WD_B3,
    WD_MAIN,
    _write_csv,
    evaluate_predictions_full,
)


def _compute_train_iq_norm_stats(tr_dev: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Patch 7.1: Compute 5-d iq_raw mean & std strictly on valid Train_578 points (ZERO VAL/Test access)."""
    # x9 channels: 0=i_c, 5=q1, 6=q2, 7=q3, 8=q4
    x9 = tr_dev["x9"]               # [578, 100, 192, 9]
    st = tr_dev["step_id"]          # [578, 100, 192]
    cv = tr_dev["cyc_valid"]        # [578, 100]
    vm = cv.unsqueeze(-1) & (st < 3)
    iq = torch.stack([x9[..., 0], x9[..., 5], x9[..., 6], x9[..., 7], x9[..., 8]], dim=-1)  # [578, 100, 192, 5]
    vals = iq[vm].float()
    iq_mean = vals.mean(dim=0)
    iq_std = vals.std(dim=0).clamp_min(1e-6)
    return iq_mean, iq_std


def _build_param_groups_safe(model: CoreAblationNet) -> List[Dict[str, Any]]:
    """Exact same AdamW weight-decay grouping as ElectroSSM-Lite (WD=0 for Mamba specials/Norms/biases, WD=0.05 main, WD=0.10 b3_head.weight)."""
    wd_zero, wd_main, wd_b3 = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name == "b3_head.weight":
            wd_b3.append(p)
        elif (
            p.ndim <= 1
            or name.endswith(".bias")
            or any(tok in name for tok in ("norm", "Norm", "A_log", ".D", "dt_bias"))
        ):
            wd_zero.append(p)
        else:
            wd_main.append(p)
    return [
        {"params": wd_zero, "weight_decay": 0.0},
        {"params": wd_main, "weight_decay": WD_MAIN},
        {"params": wd_b3, "weight_decay": WD_B3},
    ]


def _verify_a0_artifacts(args: argparse.Namespace, data: Dict[str, Any]) -> Tuple[Dict[int, np.ndarray], Dict[str, Any]]:
    manifest = json.loads(Path(args.lite_manifest).read_text(encoding="utf-8"))
    assert manifest["test_accessed"] is False
    assert manifest["val_ordered_id_sha256"] == data["va_sha"]
    art_by_sd = {int(a["seed"]): a for a in manifest["artifacts"] if a["variant"] == "ElectroSSM-Lite"}
    lite_runs = Path(args.lite_runs_dir)
    a0_preds: Dict[int, np.ndarray] = {}
    a0_info: Dict[str, Any] = {}
    for sd in SEEDS:
        p = lite_runs / f"ElectroSSM-Lite_s{sd}_val_{data['va_tag']}.npz"
        sha = _sha256_file(p)
        assert sha == art_by_sd[sd]["pred_sha256"], f"A0 s={sd} SHA mismatch"
        a0_preds[sd] = np.load(p, allow_pickle=False)["delta_pred"].astype(np.float32)
        a0_info[f"s{sd}"] = {"pred_path": str(p), "pred_sha256": sha, "ckpt_path": art_by_sd[sd]["ckpt_path"], "ckpt_sha256": art_by_sd[sd]["ckpt_sha256"]}
    ev = evaluate_predictions_full(a0_preds, data["va_sp"], data["anchor_va"])
    c_mse = float(ev["pooled_mean"]["overall"]["cell_change_mse"])
    pt_mape = float(ev["pooled_mean"]["overall"]["point_mape_pct"])
    m42 = summarize_dataset_equal(ev["pooled_by_seed"][42])["macro_ds_cell_chg_mse"]
    m24 = summarize_dataset_equal(ev["pooled_by_seed"][2024])["macro_ds_cell_chg_mse"]
    macro_m = 0.5 * (m42 + m24)
    assert abs(c_mse - 0.0005733) < 1e-6, f"A0 Cell MSE mismatch: {c_mse}"
    assert abs(pt_mape - 1.8820) < 1e-3, f"A0 PtMAPE mismatch: {pt_mape}"
    assert abs(macro_m - 0.0005115) < 1e-6, f"A0 Macro MSE mismatch: {macro_m}"
    print(f"[A0 VERIFY PASS] CellChgMSE={c_mse:.7f} | PtMAPE={pt_mape:.4f}% | MacroDS={macro_m:.7f}", flush=True)
    return a0_preds, a0_info


def run_precheck(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _, a0_info = _verify_a0_artifacts(args, data)
    iq_mean, iq_std = _compute_train_iq_norm_stats(data["tr_dev"])
    print(f"[IQ_NORM Train_578] mean={[round(float(x), 4) for x in iq_mean.cpu()]}, std={[round(float(x), 4) for x in iq_std.cpu()]}", flush=True)

    tr_dev, ev_dev = data["tr_dev"], data["ev_dev"]
    tr_macro_dev, ev_macro_dev, stats_dev = data["tr_macro_dev"], data["ev_macro_dev"], data["stats_dev"]
    gram = data["gram_dev"]

    ci_b = torch.arange(8, dtype=torch.long, device=device)
    si_b = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long, device=device)
    s_b = torch.tensor([PREFIX_GRID[int(k)] for k in si_b.cpu()], dtype=torch.long, device=device)
    bt_tr = _build_batch_tensors(tr_dev, tr_macro_dev, stats_dev, ci_b, si_b, int(s_b.max().item()))
    cyc_idx = torch.arange(1, int(s_b.max().item()) + 1, device=device).unsqueeze(0)
    act_b, act_c = torch.nonzero(bt_tr["cyc_valid"] & (cyc_idx <= s_b.view(-1, 1)), as_tuple=True)

    # Reference supervision count from A0
    a0_ref = build_core_ablation_model("A0", 42, device, iq_mean, iq_std)
    a0_ref.eval()
    with torch.no_grad():
        ao_ref = _run_aux_packed(a0_ref, bt_tr, act_b, act_c)
    ref_n_sup = int(ao_ref["n_sup_pts"].item())

    gate_results: Dict[str, Any] = {}
    for var in CORE_VARIANTS:
        spec = CORE_SPECS[var]
        model = build_core_ablation_model(var, 42, device, iq_mean, iq_std)
        tr_p, inf_p = count_train_and_infer_params(model)
        bb_p = int(sum(p.numel() for p in model.cycle_backbone.parameters() if p.requires_grad))
        assert tr_p == spec["expected_train_params"], f"{var} train_params {tr_p} != {spec['expected_train_params']}"
        assert inf_p == spec["expected_infer_params"], f"{var} infer_params {inf_p} != {spec['expected_infer_params']}"
        assert bb_p == spec["expected_backbone_params"], f"{var} bb_params {bb_p} != {spec['expected_backbone_params']}"
        if var == "A5":
            mlp_p = int(sum(p.numel() for p in model.aux_mlp_head.parameters()))
            assert mlp_p == 4209, f"A5 aux_mlp_head params {mlp_p} != 4209"

        # 1. Forward + backward + finite grad check
        model.train()
        model.zero_grad()
        kn, _ = model.forward_b3_knots(
            bt_tr["pt_in"], bt_tr["dt_sec"], bt_tr["step_id"], bt_tr["z_raw"],
            bt_tr["bypass"], bt_tr["cyc_valid"], bt_tr["x_macro"], s_b,
        )
        assert torch.isfinite(kn).all()
        l_soh = _compute_soh_loss(kn, gram, ci_b, si_b)
        l_soh.backward()
        gn_main = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.parameters() if p.grad is not None)).item())
        assert math.isfinite(gn_main) and gn_main > 0.0

        aux_gn = 0.0
        n_sup = 0
        if model.use_aux:
            model.zero_grad()
            ao = _run_aux_packed(model, bt_tr, act_b, act_c)
            n_sup = int(ao["n_sup_pts"].item())
            assert n_sup == ref_n_sup, f"{var} n_sup {n_sup} != A0 ref {ref_n_sup}"
            ao["loss_aux"].backward()
            aux_gn = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.parameters() if p.grad is not None)).item())
            assert math.isfinite(aux_gn) and aux_gn > 0.0
        else:
            assert model.aux_r_head is None and model.aux_mlp_head is None and model.aux_eps_head is None

        # 2. Padding isolation check
        model.eval()
        with torch.no_grad():
            pt_o = bt_tr["pt_in"].clone()
            pt_p = bt_tr["pt_in"].clone()
            pad_m = bt_tr["step_id"] >= 3
            if pad_m.any():
                pt_p[pad_m] = 123.456
            ko, _ = model.forward_b3_knots(pt_o, bt_tr["dt_sec"], bt_tr["step_id"], bt_tr["z_raw"], bt_tr["bypass"], bt_tr["cyc_valid"], bt_tr["x_macro"], s_b)
            kp, _ = model.forward_b3_knots(pt_p, bt_tr["dt_sec"], bt_tr["step_id"], bt_tr["z_raw"], bt_tr["bypass"], bt_tr["cyc_valid"], bt_tr["x_macro"], s_b)
            pad_diff = float((ko - kp).abs().max().item())
        assert pad_diff < 1e-6, f"{var} padding leak: {pad_diff}"

        # 3. Causality c > S perturbation check
        with torch.no_grad():
            pt_c = bt_tr["pt_in"].clone()
            for bi in range(ci_b.shape[0]):
                S_i = int(s_b[bi].item())
                if S_i < pt_c.shape[1]:
                    pt_c[bi, S_i:, :, :] = 99.0
            kc, _ = model.forward_b3_knots(pt_c, bt_tr["dt_sec"], bt_tr["step_id"], bt_tr["z_raw"], bt_tr["bypass"], bt_tr["cyc_valid"], bt_tr["x_macro"], s_b)
            causal_diff = float((ko - kc).abs().max().item())
        assert causal_diff < 1e-6, f"{var} causality leak: {causal_diff}"

        # 4. A2 specific check: perturbing RC channels 5:9 changes output by 0.0
        rc_mask_diff = None
        if var == "A2":
            with torch.no_grad():
                pt_rc = bt_tr["pt_in"].clone()
                pt_rc[:, :, :, 5:9] = 77.7
                krc, _ = model.forward_b3_knots(pt_rc, bt_tr["dt_sec"], bt_tr["step_id"], bt_tr["z_raw"], bt_tr["bypass"], bt_tr["cyc_valid"], bt_tr["x_macro"], s_b)
                rc_mask_diff = float((ko - krc).abs().max().item())
            assert rc_mask_diff == 0.0, f"A2 RC masking failed: {rc_mask_diff}"

        gate_results[var] = {
            "train_params": tr_p,
            "infer_params": inf_p,
            "backbone_params": bb_p,
            "use_aux": model.use_aux,
            "main_grad_norm": round(gn_main, 6),
            "aux_grad_norm": round(aux_gn, 6),
            "aux_n_sup_pts": n_sup,
            "pad_diff": pad_diff,
            "causal_diff": causal_diff,
            "rc_mask_diff": rc_mask_diff,
            "status": "PASS",
        }
        print(
            f"  [GATE PASS] {var:3s} ({spec['display_name']:26s}) | tot={tr_p:,} inf={inf_p:,} bb={bb_p:,} | "
            f"gn={gn_main:.4f} aux_gn={aux_gn:.4f} pad={pad_diff:.1e} causal={causal_diff:.1e}",
            flush=True,
        )

    write_strict_json(out_dir / "core_ablation_precheck.json", {
        "experiment": "Phase Core Ablation Precheck",
        "test_accessed": False,
        "train_ordered_id_sha256": data["tr_sha"],
        "val_ordered_id_sha256": data["va_sha"],
        "iq_norm_train_mean": [round(float(x), 6) for x in iq_mean.cpu()],
        "iq_norm_train_std": [round(float(x), 6) for x in iq_std.cpu()],
        "a0_verified_artifacts": a0_info,
        "gates": gate_results,
    })
    print(f"[PRECHECK_DONE] All A0..A6 hard gates passed! Saved to {out_dir / 'core_ablation_precheck.json'}", flush=True)


def run_train_variant(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    var = args.variant
    assert var in TRAIN_VARIANTS, f"Invalid variant {var}"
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

    for sd in SEEDS:
        if args.only_seed and int(args.only_seed) != int(sd):
            continue
        ckpt_path = runs_dir / f"{var}_s{sd}_ckpt.pt"
        pred_path = runs_dir / f"{var}_s{sd}_val_{va_tag}.npz"
        log_path = runs_dir / f"{var}_s{sd}_train_log.json"
        if args.skip_existing and pred_path.exists() and log_path.exists():
            print(f"[SKIP] {var} s={sd} already exists.", flush=True)
            continue

        print(f"\n=== Training {var} ({CORE_SPECS[var]['display_name']}) seed={sd} on {torch.cuda.get_device_name(device.index or 0)} ===", flush=True)
        set_strict_fp32_determinism()
        torch.manual_seed(sd)
        torch.cuda.manual_seed_all(sd)

        model = build_core_ablation_model(var, sd, device, iq_mean, iq_std)
        tr_p, inf_p = count_train_and_infer_params(model)
        bb_p = int(sum(p.numel() for p in model.cycle_backbone.parameters() if p.requires_grad))
        assert tr_p == CORE_SPECS[var]["expected_train_params"]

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

        aux_ratios: List[float] = []
        aux_grad_norms: List[float] = []
        epoch_logs: List[Dict[str, Any]] = []
        last_soh, last_aux = float("nan"), 0.0

        for ep in range(1, EPOCHS + 1):
            model.train()
            perm = torch.randperm(n_pairs, generator=rng).to(device)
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

                if model.use_aux:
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
                    cap_scale = min(1.0, (AUX_GRAD_CAP_RATIO * nm) / na) if (na > 1e-12 and nm > 0.0) else 0.0
                    aux_ratios.append((cap_scale * na) / max(nm, 1e-12))
                    aux_grad_norms.append(cap_scale * na)
                    for p, gm, ga in zip(enc_params, g_main, g_aux):
                        p.grad = gm + cap_scale * ga

                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                opt.step()
                sched.step()

            if ep in (5, 30, 60):
                if model.use_aux:
                    _, tr_rmse = _eval_variant_predictions(model, tr_dev, tr_macro_dev, stats_dev, M_B3_dev, device, eval_aux=True)
                    _, va_rmse = _eval_variant_predictions(model, ev_dev, ev_macro_dev, stats_dev, M_B3_dev, device, eval_aux=True)
                    r_arr = np.asarray(aux_ratios, dtype=np.float64)
                    gn_arr = np.asarray(aux_grad_norms, dtype=np.float64)
                    epoch_logs.append({
                        "epoch": ep,
                        "train_v_rmse_mv": round(float(tr_rmse or float("nan")), 3),
                        "val_v_rmse_mv": round(float(va_rmse or float("nan")), 3),
                        "aux_main_grad_ratio_mean": round(float(np.mean(r_arr)), 4),
                        "aux_grad_norm_mean": round(float(np.mean(gn_arr)), 6),
                        "last_soh_loss": round(last_soh, 6),
                        "last_aux_loss": round(last_aux, 6),
                    })
                    print(f"  [{var} s={sd} ep={ep:2d}] tr_vRMSE={tr_rmse:.2f}mV va_vRMSE={va_rmse:.2f}mV aux/main={np.mean(r_arr):.4f}", flush=True)
                else:
                    epoch_logs.append({"epoch": ep, "last_soh_loss": round(last_soh, 6), "last_aux_loss": 0.0})
                    print(f"  [{var} s={sd} ep={ep:2d}] last_soh={last_soh:.6f} (no aux)", flush=True)

        torch.cuda.synchronize(device)
        train_sec = time.perf_counter() - t0
        peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))

        # Final fixed-epoch evaluation (NO VAL epoch selection!)
        torch.cuda.synchronize(device)
        t_inf = time.perf_counter()
        deltas_val, val_v_rmse_mv = _eval_variant_predictions(model, ev_dev, ev_macro_dev, stats_dev, M_B3_dev, device, eval_aux=model.use_aux)
        torch.cuda.synchronize(device)
        val_infer_ms = (time.perf_counter() - t_inf) * 1000.0

        ev_sd = evaluate_predictions_full({42: deltas_val, 2024: deltas_val}, va_sp, anchor_va)
        ov = ev_sd["pooled_by_seed"][42]["overall"]
        mds = summarize_dataset_equal(ev_sd["pooled_by_seed"][42])["macro_ds_cell_chg_mse"]

        torch.save({
            "variant": var,
            "seed": sd,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "train_ordered_id_sha256": data["tr_sha"],
            "val_ordered_id_sha256": data["va_sha"],
            "test_accessed": False,
        }, ckpt_path)
        np.savez_compressed(pred_path, delta_pred=deltas_val)

        write_strict_json(log_path, {
            "variant": var,
            "display_name": CORE_SPECS[var]["display_name"],
            "seed": sd,
            "total_params": tr_p,
            "infer_params": inf_p,
            "backbone_params": bb_p,
            "use_aux": model.use_aux,
            "epochs": EPOCHS,
            "steps": total_steps,
            "batch_size": BATCH_SIZE,
            "train_sec": round(train_sec, 2),
            "train_peak_vram_gb": round(peak_vram_gb, 3),
            "val_infer_ms": round(val_infer_ms, 2),
            "val_v_rmse_mv": round(float(val_v_rmse_mv), 3) if val_v_rmse_mv is not None else None,
            "aux_main_grad_ratio_mean": round(float(np.mean(aux_ratios)), 4) if aux_ratios else 0.0,
            "aux_grad_norm_mean": round(float(np.mean(aux_grad_norms)), 6) if aux_grad_norms else 0.0,
            "val_cell_chg_mse": round(float(ov["cell_change_mse"]), 7),
            "val_point_mape_pct": round(float(ov["point_mape_pct"]), 4),
            "val_macro_ds_mse": round(float(mds), 7),
            "ckpt_path": str(ckpt_path),
            "ckpt_sha256": _sha256_file(ckpt_path),
            "pred_path": str(pred_path),
            "pred_sha256": _sha256_file(pred_path),
            "test_accessed": False,
            "epoch_logs": epoch_logs,
        })
        print(
            f"  [DONE {var} s={sd}] CellChgMSE={ov['cell_change_mse']:.7f} | PtMAPE={ov['point_mape_pct']:.4f}% | "
            f"MacroDS={mds:.7f} | vRMSE={val_v_rmse_mv if val_v_rmse_mv is not None else -1:.2f}mV | time={train_sec:.1f}s | VRAM={peak_vram_gb:.2f}GB",
            flush=True,
        )


def _paired_interaction_bootstrap(
    v_a0: np.ndarray, v_a1: np.ndarray, v_a3: np.ndarray, v_a4: np.ndarray, clusters: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED
) -> Dict[str, Any]:
    """2x2 interaction effect: I = (A0 - A1) - (A3 - A4) = physics gain on Mamba2 minus physics gain on CNN.
    Negative I means physics loss reduces MSE MORE on Mamba2 than on CNN (synergy).
    """
    diff_mamba = v_a0 - v_a1  # negative if physics helps Mamba2
    diff_cnn = v_a3 - v_a4    # negative if physics helps CNN
    inter_vec = diff_mamba - diff_cnn
    point_est = float(np.mean(inter_vec))

    uniq = np.unique(clusters)
    c_idx = [np.nonzero(clusters == c)[0] for c in uniq]
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    n_c = len(uniq)
    for b in range(n_boot):
        pick = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([c_idx[k] for k in pick])
        boots[b] = float(np.mean(inter_vec[idx]))
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    return {
        "mamba_physics_delta_mse": round(float(np.mean(diff_mamba)), 7),
        "cnn_physics_delta_mse": round(float(np.mean(diff_cnn)), 7),
        "interaction_delta_mse": round(point_est, 7),
        "ci95_lo": round(lo, 7),
        "ci95_hi": round(hi, 7),
        "prob_negative_synergy_pct": round(100.0 * float(np.mean(boots < 0.0)), 2),
        "strictly_nonzero_95": bool((hi < 0.0) or (lo > 0.0)),
    }


def run_evaluate(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = Path(args.runs_dir)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    ac_va = va_sp["aging_condition_id"].numpy()
    ds_va = list(va_sp["dataset"])
    fn_va = list(va_sp["file_name"])
    eol_va = va_sp["eol_cycle_number"].numpy().astype(np.int64)

    a0_preds, a0_info = _verify_a0_artifacts(args, data)

    # Compute A0 frozen VAL_183 aux voltage RMSE (mV) from certified ElectroSSM-Lite checkpoints for A0 vs A5 comparison
    a0_v_rmses = []
    lite_logs = []
    lite_runs = Path(args.lite_runs_dir)
    for sd in SEEDS:
        ckpt_obj = torch.load(a0_info[f"s{sd}"]["ckpt_path"], map_location="cpu", weights_only=False)
        m_a0 = ElectroSSMLiteNet("ElectroSSM-Lite").to(device)
        m_a0.load_state_dict(ckpt_obj["state_dict"], strict=True)
        _, va_rmse = _eval_variant_predictions(m_a0, data["ev_dev"], data["ev_macro_dev"], data["stats_dev"], data["M_B3_dev"], device, eval_aux=True)
        a0_v_rmses.append(float(va_rmse or float("nan")))
        lite_logs.append(json.loads((lite_runs / f"ElectroSSM-Lite_s{sd}_train_log.json").read_text(encoding="utf-8")))
    a0_v_rmse_mean = float(np.mean(a0_v_rmses))
    print(f"[A0 FROZEN AUX vRMSE] VAL_183 = {a0_v_rmse_mean:.3f} mV (s42={a0_v_rmses[0]:.3f}, s2024={a0_v_rmses[1]:.3f})", flush=True)

    preds: Dict[str, Dict[int, np.ndarray]] = {"A0": a0_preds}
    meta_info: Dict[str, Dict[str, Any]] = {
        "A0": {
            "total_params": 176042,
            "infer_params": 170788,
            "backbone_params": 56432,
            "train_sec_mean": round(float(np.mean([r["train_sec"] for r in lite_logs])), 2),
            "train_peak_vram_gb": round(float(np.max([r.get("train_peak_vram_mb", 0.0) for r in lite_logs])) / 1024.0, 3),
            "val_v_rmse_mv": round(a0_v_rmse_mean, 3),
            "aux_grad_ratio": round(float(np.mean([r["epoch_logs"][-1]["aux_main_grad_ratio_mean"] for r in lite_logs if r.get("epoch_logs")])), 4),
        }
    }
    run_logs_all: Dict[str, Any] = {}

    for var in TRAIN_VARIANTS:
        preds[var] = {}
        logs = []
        for sd in SEEDS:
            p = runs_dir / f"{var}_s{sd}_val_{va_tag}.npz"
            preds[var][sd] = np.load(p, allow_pickle=False)["delta_pred"].astype(np.float32)
            logs.append(json.loads((runs_dir / f"{var}_s{sd}_train_log.json").read_text(encoding="utf-8")))
        run_logs_all[var] = logs
        v_list = [r["val_v_rmse_mv"] for r in logs if r["val_v_rmse_mv"] is not None]
        meta_info[var] = {
            "total_params": int(logs[0]["total_params"]),
            "infer_params": int(logs[0]["infer_params"]),
            "backbone_params": int(logs[0]["backbone_params"]),
            "train_sec_mean": round(float(np.mean([r["train_sec"] for r in logs])), 2),
            "train_peak_vram_gb": round(float(np.max([r["train_peak_vram_gb"] for r in logs])), 3),
            "val_v_rmse_mv": round(float(np.mean(v_list)), 3) if v_list else None,
            "aux_grad_ratio": round(float(np.mean([r["aux_main_grad_ratio_mean"] for r in logs])), 4),
        }

    evals = {v: evaluate_predictions_full(preds[v], va_sp, anchor_va) for v in CORE_VARIANTS}
    ref_ev = evals["A0"]
    ref_cell_mse = float(ref_ev["pooled_mean"]["overall"]["cell_change_mse"])
    ref_vec, ref_m = _extract_exact_cell_change_mse_vec(ref_ev)
    ds_names = sorted(ref_ev["pooled_mean"]["by_dataset"].keys())

    summary_rows, seed_rows, prefix_rows, domain_rows = [], [], [], []
    per_cell_rows = [
        {"cell_idx": i, "dataset": ds_va[i], "file_name": fn_va[i], "aging_condition_id": int(ac_va[i]), "eol_cycle": int(eol_va[i]), "valid_chg": bool(ref_m[i])}
        for i in range(len(fn_va))
    ]

    print("\n=== PHASE CORE ABLATION (A0..A6) UNIFIED RESULTS ===", flush=True)
    vecs = {}
    for var in CORE_VARIANTS:
        ev = evals[var]
        pm = ev["pooled_mean"]["overall"]
        mm = ev["mae_mean"]
        c42 = float(ev["pooled_by_seed"][42]["overall"]["cell_change_mse"])
        c24 = float(ev["pooled_by_seed"][2024]["overall"]["cell_change_mse"])
        m42 = summarize_dataset_equal(ev["pooled_by_seed"][42])["macro_ds_cell_chg_mse"]
        m24 = summarize_dataset_equal(ev["pooled_by_seed"][2024])["macro_ds_cell_chg_mse"]
        macro_m = 0.5 * (m42 + m24)
        c_mean = float(pm["cell_change_mse"])
        delta_vs_a0_pct = 100.0 * (c_mean - ref_cell_mse) / max(ref_cell_mse, 1e-12) if var != "A0" else 0.0
        mi = meta_info[var]

        v_vec, v_m = _extract_exact_cell_change_mse_vec(ev)
        vecs[var] = v_vec
        for i in range(len(fn_va)):
            per_cell_rows[i][f"{var}_eq_cell_chg_mse"] = round(float(v_vec[i]), 8) if np.isfinite(v_vec[i]) else ""

        summary_rows.append({
            "variant": var,
            "display_name": CORE_SPECS[var]["display_name"],
            "total_params": mi["total_params"],
            "infer_params": mi["infer_params"],
            "backbone_params": mi["backbone_params"],
            "cell_change_mse": round(c_mean, 7),
            "seed42_cell_mse": round(c42, 7),
            "seed2024_cell_mse": round(c24, 7),
            "seed_abs_diff": round(abs(c42 - c24), 7),
            "point_change_mse": round(float(pm["point_change_mse"]), 7),
            "point_mape_pct": round(float(pm["point_mape_pct"]), 4),
            "cell_mape_pct": round(float(pm["cell_mape_pct"]), 4),
            "point_mae": round(float(mm["point_mae"]), 5),
            "macro_ds_mse": round(macro_m, 7),
            "delta_vs_a0_pct": round(delta_vs_a0_pct, 2),
            "val_aux_v_rmse_mv": mi["val_v_rmse_mv"] if mi["val_v_rmse_mv"] is not None else "",
            "aux_grad_ratio_mean": mi["aux_grad_ratio"],
            "train_sec_mean": mi["train_sec_mean"],
            "train_peak_vram_gb": mi["train_peak_vram_gb"],
        })
        v_str = f"{mi['val_v_rmse_mv']:.2f}mV" if mi["val_v_rmse_mv"] is not None else "   N/A"
        print(
            f"  {var:3s} {CORE_SPECS[var]['display_name']:26s} | CellMSE={c_mean:.7f} ({delta_vs_a0_pct:+.2f}%) | "
            f"PtMAPE={pm['point_mape_pct']:.4f}% | Macro={macro_m:.7f} | vRMSE={v_str}",
            flush=True,
        )

        for sd in SEEDS:
            os_d = ev["pooled_by_seed"][sd]["overall"]
            ms_d = summarize_dataset_equal(ev["pooled_by_seed"][sd])["macro_ds_cell_chg_mse"]
            seed_rows.append({
                "variant": var, "seed": sd,
                "cell_change_mse": round(float(os_d["cell_change_mse"]), 7),
                "point_change_mse": round(float(os_d["point_change_mse"]), 7),
                "point_mape_pct": round(float(os_d["point_mape_pct"]), 4),
                "cell_mape_pct": round(float(os_d["cell_mape_pct"]), 4),
                "macro_ds_mse": round(float(ms_d), 7),
            })
        for S in PREFIX_GRID:
            ovS = ev["by_S_mean"][S]["overall"]
            mS = ev["mae_by_S_mean"][S]
            prefix_rows.append({
                "variant": var, "S": S,
                "cell_change_mse": round(float(ovS["cell_change_mse"]), 7),
                "point_change_mse": round(float(ovS["point_change_mse"]), 7),
                "point_mape_pct": round(float(ovS["point_mape_pct"]), 4),
                "point_mae": round(float(mS["point_mae"]), 5),
            })
        for d in ds_names:
            dv = ev["pooled_mean"]["by_dataset"][d]
            domain_rows.append({
                "variant": var, "dataset": d, "n_cells": int(dv["n_cells"]),
                "cell_change_mse": round(float(dv["cell_change_mse"]), 7),
                "point_mape_pct": round(float(dv["point_mape_pct"]), 4),
                "point_mae": round(float(mm["by_dataset"][d]["point_mae"]), 5),
            })

    # Preset paired Cluster Bootstrap comparisons (positive rel_imp_pct means cand improves over ref!)
    preset_pairs = [
        ("A0 vs A1 (Physics Loss Gain)", "A1", "A0"),
        ("A0 vs A2 (RC Input Features Gain)", "A2", "A0"),
        ("A0 vs A3 (Mamba2 vs CNN w/ Physics)", "A3", "A0"),
        ("A1 vs A4 (Mamba2 vs CNN w/o Physics)", "A4", "A1"),
        ("A3 vs A4 (Physics Loss Gain on CNN)", "A4", "A3"),
        ("A0 vs A5 (RC Physics Eq vs MLP Recon)", "A5", "A0"),
        ("A0 vs A6 (Mamba2 vs Transformer w/ Physics)", "A6", "A0"),
    ]
    boot_rows = [_bootstrap_row(label, evals[ref_k], evals[cand_k], ac_va) for label, ref_k, cand_k in preset_pairs]

    # 2x2 interaction effect (A0, A1, A3, A4)
    ok_2x2 = ref_m & np.isfinite(vecs["A0"]) & np.isfinite(vecs["A1"]) & np.isfinite(vecs["A3"]) & np.isfinite(vecs["A4"])
    inter_2x2 = _paired_interaction_bootstrap(vecs["A0"][ok_2x2], vecs["A1"][ok_2x2], vecs["A3"][ok_2x2], vecs["A4"][ok_2x2], ac_va[ok_2x2])
    print(f"\n[2x2 INTERACTION] Mamba2 phys delta={inter_2x2['mamba_physics_delta_mse']:+.7f}, CNN phys delta={inter_2x2['cnn_physics_delta_mse']:+.7f}, Interaction={inter_2x2['interaction_delta_mse']:+.7f}, 95% CI=[{inter_2x2['ci95_lo']:+.7f}, {inter_2x2['ci95_hi']:+.7f}]", flush=True)

    _write_csv(out_dir / "core_ablation_summary.csv", summary_rows)
    _write_csv(out_dir / "core_ablation_per_seed.csv", seed_rows)
    _write_csv(out_dir / "core_ablation_per_prefix.csv", prefix_rows)
    _write_csv(out_dir / "core_ablation_per_domain.csv", domain_rows)
    _write_csv(out_dir / "core_ablation_per_cell.csv", per_cell_rows)
    _write_csv(out_dir / "core_ablation_paired_bootstrap.csv", boot_rows)

    write_strict_json(out_dir / "core_ablation_repro_receipt.json", {
        "experiment": "Phase Core Ablation (A0..A6)",
        "reference_commit": "7f7dc6be820c29084006ea6cb576b13746bd804e",
        "test_accessed": False,
        "train_ordered_id_sha256": data["tr_sha"],
        "val_ordered_id_sha256": data["va_sha"],
        "interaction_2x2_mamba_cnn_x_physics": inter_2x2,
        "a0_verified_artifacts": a0_info,
        "a0_frozen_val_v_rmse_mv": {"s42": round(a0_v_rmses[0], 3), "s2024": round(a0_v_rmses[1], 3), "mean": round(a0_v_rmse_mean, 3)},
        "model_meta": meta_info,
        "run_logs": run_logs_all,
    })
    print(f"\n[CORE_ABLATION_EVAL_DONE] Saved all outputs to {out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase Core Ablation (A0..A6)")
    ap.add_argument("--mode", type=str, required=True, choices=["precheck", "train", "evaluate"])
    ap.add_argument("--variant", type=str, default="A1")
    ap.add_argument("--only-seed", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--meta", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/phase3x_raw_meta_ir.pt")
    ap.add_argument("--temp", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/d3_causal_temp_notest.npz")
    ap.add_argument("--intramamba-npz", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/intramamba_cache_notest.npz")
    ap.add_argument("--lite-manifest", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_electrossm_lite/electrossm_lite_artifacts_manifest.json")
    ap.add_argument("--lite-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_electrossm_lite")
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_core_ablation")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_core_ablation")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    args = ap.parse_args()

    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    data = _load_common_data(args, device)
    if args.mode == "precheck":
        run_precheck(args, data, device)
    elif args.mode == "train":
        run_train_variant(args, data, device)
    else:
        run_evaluate(args, data, device)


if __name__ == "__main__":
    main()

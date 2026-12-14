#!/usr/bin/env python3
"""Phase Core Ablation III — Stage I: Precheck (with exact WD-group audit) & 6 New Trainings (A2, A8 x {7, 123, 3407}).

Strict Protocol:
  - A2 directly reuses Phase Core Ablation's CoreAblationNet("A2") (RC channels 5:9 zeroed on main & aux inputs,
    iq_raw & full RC equation intact, 176,042 / 170,788 params) and logs real-training cos(g_main, g_aux) at the
    existing g_main/g_aux computation site (zero extra backward pass).
  - A8 directly reuses Phase Core Ablation II's CoreAblationIINet("A8") (RC channels 5:9 zeroed, use_aux=False,
    170,788 params).
  - Saves all new checkpoints/predictions into dedicated runs/phase_core_ablation_iii/ (zero overwrite of history).
  - Test_171 strictly sealed (test_accessed = False).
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
from typing import Any, Dict, List, Tuple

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
from scripts.phase_core_ablation.core_ablation_models import (
    CORE_SPECS,
    build_core_ablation_model,
    count_train_and_infer_params,
)
from scripts.phase_core_ablation.run_core_ablation import (
    _build_param_groups_safe,
    _compute_train_iq_norm_stats,
    _verify_a0_artifacts,
)
from scripts.phase_core_ablation_ii.core_ablation_ii_models import build_ca2_model
from scripts.phase_core_ablation_ii.run_core_ablation_ii import _eval_single_seed
from scripts.phase_electrossm_lite.electrossm_lite_models import build_variant_from_full_init
from scripts.phase_electrossm_lite.run_electrossm_lite import (
    BATCH_SIZE,
    _eval_variant_predictions,
    _load_common_data,
    _sha256_file,
)
from scripts.phase_intramamba.intramamba_models import build_intramamba_param_groups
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
    WD_B3,
    WD_MAIN,
)


def _audit_weight_decay_groups(device: torch.device) -> Dict[str, Any]:
    """Parameter-by-parameter audit comparing original A0 build_intramamba_param_groups vs _build_param_groups_safe."""
    m_orig = build_variant_from_full_init("ElectroSSM-Lite", 42, device)
    m_a2 = build_core_ablation_model("A2", 42, device)

    g_orig = build_intramamba_param_groups(m_orig, wd_main=WD_MAIN, wd_b3=WD_B3)
    g_safe = _build_param_groups_safe(m_orig)

    def _map_wd(model: nn.Module, groups: List[Dict[str, Any]]) -> Dict[str, float]:
        id_to_wd = {}
        for grp in groups:
            wd = float(grp["weight_decay"])
            for p in grp["params"]:
                id_to_wd[id(p)] = wd
        out = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                out[name] = id_to_wd[id(p)]
        return out

    wd_orig = _map_wd(m_orig, g_orig)
    wd_safe = _map_wd(m_orig, g_safe)
    wd_a2 = _map_wd(m_a2, _build_param_groups_safe(m_a2))

    diffs = []
    param_rows = []
    for name, p in m_orig.named_parameters():
        if not p.requires_grad:
            continue
        no_wd_attr = getattr(p, "_no_weight_decay", None)
        w1 = wd_orig[name]
        w2 = wd_safe[name]
        w3 = wd_a2.get(name, None)
        if abs(w1 - w2) > 1e-12 or (w3 is not None and abs(w1 - w3) > 1e-12):
            diffs.append({"name": name, "shape": list(p.shape), "_no_weight_decay": no_wd_attr, "orig_wd": w1, "safe_wd": w2, "a2_wd": w3})
        param_rows.append({"name": name, "numel": int(p.numel()), "ndim": int(p.ndim), "_no_weight_decay": no_wd_attr, "orig_wd": w1, "safe_wd": w2})

    return {
        "n_trainable_params": len(param_rows),
        "n_wd_mismatches": len(diffs),
        "mismatches": diffs,
        "summary_counts_orig": {
            "wd_0.0": sum(1 for r in param_rows if r["orig_wd"] == 0.0),
            "wd_0.05": sum(1 for r in param_rows if r["orig_wd"] == WD_MAIN),
            "wd_0.10": sum(1 for r in param_rows if r["orig_wd"] == WD_B3),
        },
        "summary_counts_safe": {
            "wd_0.0": sum(1 for r in param_rows if r["safe_wd"] == 0.0),
            "wd_0.05": sum(1 for r in param_rows if r["safe_wd"] == WD_MAIN),
            "wd_0.10": sum(1 for r in param_rows if r["safe_wd"] == WD_B3),
        },
        "param_table": param_rows,
    }


def run_precheck(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _, a0_info = _verify_a0_artifacts(args, data)
    wd_audit = _audit_weight_decay_groups(device)
    print(f"[WD AUDIT] n_params={wd_audit['n_trainable_params']}, n_mismatches={wd_audit['n_wd_mismatches']}", flush=True)
    if wd_audit["mismatches"]:
        for m in wd_audit["mismatches"]:
            print(f"  [WD DIFF] {m}", flush=True)

    tr_dev, tr_macro_dev, stats_dev, gram = data["tr_dev"], data["tr_macro_dev"], data["stats_dev"], data["gram_dev"]
    ci_b = torch.arange(8, dtype=torch.long, device=device)
    si_b = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long, device=device)
    s_b = torch.tensor([PREFIX_GRID[int(k)] for k in si_b.cpu()], dtype=torch.long, device=device)
    bt = _build_batch_tensors(tr_dev, tr_macro_dev, stats_dev, ci_b, si_b, int(s_b.max().item()))
    cyc_idx = torch.arange(1, int(s_b.max().item()) + 1, device=device).unsqueeze(0)
    act_b, act_c = torch.nonzero(bt["cyc_valid"] & (cyc_idx <= s_b.view(-1, 1)), as_tuple=True)

    gates = {}
    for var in ("A2", "A8"):
        model = build_core_ablation_model("A2", 42, device) if var == "A2" else build_ca2_model("A8", 42, device)
        tr_p, inf_p = count_train_and_infer_params(model)
        exp_tr = 176042 if var == "A2" else 170788
        assert tr_p == exp_tr and inf_p == 170788

        model.train()
        model.zero_grad()
        kn, _ = model.forward_b3_knots(bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_b)
        _compute_soh_loss(kn, gram, ci_b, si_b).backward()
        gn_m = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.parameters() if p.grad is not None)).item())

        gn_a = 0.0
        if var == "A2":
            assert model.use_aux and model.aux_mode == "rc_linear" and model.mask_rc_input
            model.zero_grad()
            ao = _run_aux_packed(model, bt, act_b, act_c)
            ao["loss_aux"].backward()
            gn_a = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.parameters() if p.grad is not None)).item())
            assert gn_a > 0.0
        else:
            assert not model.use_aux and model.mask_rc_input

        model.eval()
        with torch.no_grad():
            ko, _ = model.forward_b3_knots(bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_b)
            pt_rc = bt["pt_in"].clone()
            pt_rc[:, :, :, 5:9] = 99.9
            krc, _ = model.forward_b3_knots(pt_rc, bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_b)
            rc_diff = float((ko - krc).abs().max().item())

            pt_c = bt["pt_in"].clone()
            for bi in range(ci_b.shape[0]):
                S_i = int(s_b[bi].item())
                if S_i < pt_c.shape[1]:
                    pt_c[bi, S_i:, :, :] = 88.8
            kc, _ = model.forward_b3_knots(pt_c, bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_b)
            causal_diff = float((ko - kc).abs().max().item())
        assert rc_diff == 0.0 and causal_diff < 1e-6
        gates[var] = {
            "train_params": tr_p, "infer_params": inf_p, "use_aux": model.use_aux, "mask_rc_input": model.mask_rc_input,
            "main_grad_norm": round(gn_m, 6), "aux_grad_norm": round(gn_a, 6),
            "rc_mask_diff": rc_diff, "causal_diff": causal_diff, "status": "PASS",
        }
        print(f"  [GATE PASS] {var} | tot={tr_p:,} inf={inf_p:,} rc_diff={rc_diff} causal={causal_diff:.1e} gn_a={gn_a:.4f}", flush=True)

    write_strict_json(out_dir / "core_ablation_iii_precheck.json", {
        "experiment": "Phase Core Ablation III Precheck",
        "base_commit": "45a13b3ad81d977097eb85035f5bf214bb1a70ef",
        "test_accessed": False,
        "train_ordered_id_sha256": data["tr_sha"],
        "val_ordered_id_sha256": data["va_sha"],
        "a0_verified_artifacts": a0_info,
        "weight_decay_audit": wd_audit,
        "gates": gates,
    })
    print("[CA3 PRECHECK DONE]", flush=True)


def run_train(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    var = args.variant
    assert var in ("A2", "A8")
    sd = int(args.only_seed)
    assert sd in (7, 123, 3407), f"Only new seeds {7, 123, 3407} allowed, got {sd}"

    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    tr_dev, ev_dev = data["tr_dev"], data["ev_dev"]
    tr_macro_dev, ev_macro_dev, stats_dev = data["tr_macro_dev"], data["ev_macro_dev"], data["stats_dev"]
    M_B3_dev, gram = data["M_B3_dev"], data["gram_dev"]

    ckpt_path = runs_dir / f"{var}_s{sd}_ckpt.pt"
    pred_path = runs_dir / f"{var}_s{sd}_val_{va_tag}.npz"
    log_path = runs_dir / f"{var}_s{sd}_train_log.json"
    if args.skip_existing and pred_path.exists() and log_path.exists():
        print(f"[SKIP] {var} s={sd} already exists.", flush=True)
        return

    print(f"\n=== Training {var} seed={sd} on {torch.cuda.get_device_name(device.index or 0)} ===", flush=True)
    set_strict_fp32_determinism()
    torch.manual_seed(sd)
    torch.cuda.manual_seed_all(sd)

    # Directly reuse CoreAblationNet("A2") or CoreAblationIINet("A8")
    model = build_core_ablation_model("A2", sd, device) if var == "A2" else build_ca2_model("A8", sd, device)
    use_aux = bool(model.use_aux)
    tr_p, inf_p = count_train_and_infer_params(model)

    N_tr = tr_dev["x9"].shape[0]
    n_pairs = N_tr * len(PREFIX_GRID)
    steps_per_epoch = math.ceil(n_pairs / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = max(1, int(round(WARMUP_FRAC * total_steps)))
    assert total_steps == 4380

    all_c = torch.arange(N_tr, device=device).repeat_interleave(len(PREFIX_GRID))
    all_si = torch.arange(len(PREFIX_GRID), device=device).repeat(N_tr)
    prefix_vals = torch.tensor(PREFIX_GRID, dtype=torch.long, device=device)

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

    # For A2, log real-training cos(g_main, g_aux) directly at existing g_main/g_aux site (ZERO extra backprop)
    train_cos_all: List[float] = []
    train_raw_r_all: List[float] = []
    epoch_logs: List[Dict[str, Any]] = []
    last_soh, last_aux = float("nan"), 0.0

    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(n_pairs, generator=rng).to(device)
        ep_cos, ep_raw_r = [], []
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
                if nm > 1e-12 and na > 1e-12:
                    dot_ma = sum(float(torch.sum(gm * ga).item()) for gm, ga in zip(g_main, g_aux))
                    cos_v = dot_ma / (nm * na)
                    train_cos_all.append(cos_v)
                    ep_cos.append(cos_v)
                    train_raw_r_all.append(na / nm)
                    ep_raw_r.append(na / nm)
                cap_scale = min(1.0, (AUX_GRAD_CAP_RATIO * nm) / na) if (na > 1e-12 and nm > 0.0) else 0.0
                for p, gm, ga in zip(enc_params, g_main, g_aux):
                    p.grad = gm + cap_scale * ga

            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            opt.step()
            sched.step()

        if ep in (5, 30, 60):
            rec: Dict[str, Any] = {"epoch": ep, "last_soh_loss": round(last_soh, 6), "last_aux_loss": round(last_aux, 6)}
            if use_aux:
                _, tr_rmse = _eval_variant_predictions(model, tr_dev, tr_macro_dev, stats_dev, M_B3_dev, device, eval_aux=True)
                _, va_rmse = _eval_variant_predictions(model, ev_dev, ev_macro_dev, stats_dev, M_B3_dev, device, eval_aux=True)
                rec.update({
                    "train_v_rmse_mv": round(float(tr_rmse or float("nan")), 3),
                    "val_v_rmse_mv": round(float(va_rmse or float("nan")), 3),
                    "real_train_cos_mean": round(float(np.mean(ep_cos)), 5) if ep_cos else None,
                    "real_train_neg_cos_pct": round(100.0 * float(np.mean(np.array(ep_cos) < 0.0)), 2) if ep_cos else None,
                    "real_train_raw_ratio_mean": round(float(np.mean(ep_raw_r)), 3) if ep_raw_r else None,
                })
                print(f"  [{var} s={sd} ep={ep:2d}] tr_v={tr_rmse:.2f}mV va_v={va_rmse:.2f}mV cos={rec['real_train_cos_mean']:+.4f} neg%={rec['real_train_neg_cos_pct']:.1f}%", flush=True)
            else:
                print(f"  [{var} s={sd} ep={ep:2d}] last_soh={last_soh:.6f}", flush=True)
            epoch_logs.append(rec)

    torch.cuda.synchronize(device)
    train_sec = time.perf_counter() - t0
    peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))

    deltas_val, val_v_rmse_mv = _eval_variant_predictions(model, ev_dev, ev_macro_dev, stats_dev, M_B3_dev, device, eval_aux=use_aux)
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
        "variant": var, "seed": sd, "total_params": tr_p, "infer_params": inf_p, "use_aux": use_aux,
        "epochs": EPOCHS, "steps": total_steps, "batch_size": BATCH_SIZE,
        "train_sec": round(train_sec, 2), "train_peak_vram_gb": round(peak_vram_gb, 3),
        "val_v_rmse_mv": round(float(val_v_rmse_mv), 3) if val_v_rmse_mv is not None else None,
        "real_train_cos_mean": round(float(np.mean(train_cos_all)), 5) if train_cos_all else None,
        "real_train_cos_median": round(float(np.median(train_cos_all)), 5) if train_cos_all else None,
        "real_train_neg_cos_pct": round(100.0 * float(np.mean(np.array(train_cos_all) < 0.0)), 2) if train_cos_all else None,
        "real_train_raw_ratio_mean": round(float(np.mean(train_raw_r_all)), 3) if train_raw_r_all else None,
        "val_cell_chg_mse": round(float(ov["cell_change_mse"]), 7),
        "val_point_mape_pct": round(float(ov["point_mape_pct"]), 4),
        "val_macro_ds_mse": round(float(mds), 7),
        "ckpt_path": str(ckpt_path), "ckpt_sha256": _sha256_file(ckpt_path),
        "pred_path": str(pred_path), "pred_sha256": _sha256_file(pred_path),
        "test_accessed": False, "epoch_logs": epoch_logs,
    })
    print(f"  [DONE {var} s={sd}] CellChgMSE={ov['cell_change_mse']:.7f} | PtMAPE={ov['point_mape_pct']:.4f}% | MacroDS={mds:.7f} | time={train_sec:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase Core Ablation III: Precheck & 6-Run Trainer")
    ap.add_argument("--mode", type=str, required=True, choices=["precheck", "train"])
    ap.add_argument("--variant", type=str, default="A2")
    ap.add_argument("--only-seed", type=int, default=7)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--meta", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/phase3x_raw_meta_ir.pt")
    ap.add_argument("--temp", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/d3_causal_temp_notest.npz")
    ap.add_argument("--intramamba-npz", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/intramamba_cache_notest.npz")
    ap.add_argument("--lite-manifest", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_electrossm_lite/electrossm_lite_artifacts_manifest.json")
    ap.add_argument("--lite-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_electrossm_lite")
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_core_ablation_iii")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_core_ablation_iii")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    args = ap.parse_args()

    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    data = _load_common_data(args, device)
    if args.mode == "precheck":
        run_precheck(args, data, device)
    else:
        run_train(args, data, device)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Phase FastSlow-Iso: Precheck, 5-Seed Controlled Training, Evaluation & Interpretability Export.

Strict Protocol & Redlines:
  - Test_171 strictly sealed (test_accessed = False).
  - Read-only reuse of historical 5-seed A0 (599.44) & G7 (642.47) with SHA256 verification.
  - Exact A0 training protocol: 60 epochs, 4380 steps, bs=32, strict FP32, AdamW lr=1e-3,
    5% warmup + cosine to 1e-5, max_norm=1.0, 15% aux grad cap, NO VAL early stopping.
  - 4 controlled variants x 5 seeds {7, 42, 123, 2024, 3407}:
      FS1_Reg  : A0 + Mamba2 LayerScale(0.5) + Branch Dropout(0.1)
      FS2_PA   : A0 + PA-PhaseAttn
      FS3_RA   : A0 + RA-ExpEvo
      FS4_Full : ElectroSSM-Iso (Modules 1 + 2 + 3 combined)
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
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
import torch.nn.functional as F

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
    resolve_and_verify_device,
    set_strict_fp32_determinism,
    summarize_dataset_equal,
    write_strict_json,
)
from scripts.phase_arch_attribution_final.run_arch_attribution_final import (
    SEEDS_2,
    _paired_bootstrap_dual_mode,
    _seed_cell_matrix,
)
from scripts.phase_core_ablation_ii.run_core_ablation_ii import SEEDS_5, _eval_single_seed
from scripts.phase_electrossm_lite.run_electrossm_lite import (
    BATCH_SIZE,
    BOOT_SEED,
    N_BOOT,
    _load_common_data,
    _sha256_file,
)
from scripts.phase_fastslow_iso.fastslow_iso_models import (
    FS_SPECS,
    FS_VARIANTS,
    FastSlowIsoNet,
    build_fastslow_model,
    build_fastslow_param_groups,
    count_train_and_infer_params,
)
from scripts.phase_intramamba.intramamba_models import D_POINT_IN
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
    _write_csv,
)

ALL_MODELS: Tuple[str, ...] = ("A0", "G7", "FS1_Reg", "FS2_PA", "FS3_RA", "FS4_Full")
HIST_REFS: Dict[str, float] = {"A0": 599.44, "G7": 642.47}


def _resolve_pred_path(base_root: Path, fs_runs_dir: Path, model_key: str, seed: int, va_tag: str) -> Path:
    if model_key == "A0":
        return (
            (base_root / "runs/phase_electrossm_lite" / f"ElectroSSM-Lite_s{seed}_val_{va_tag}.npz")
            if seed in SEEDS_2
            else (base_root / "runs/phase_core_ablation_ii" / f"A0_s{seed}_val_{va_tag}.npz")
        )
    if model_key == "G7":
        return (
            (base_root / "runs/phase_arch_attribution" / f"G7_s{seed}_val_{va_tag}.npz")
            if seed in SEEDS_2
            else (base_root / "runs/phase_arch_attribution_final" / f"G7_s{seed}_val_{va_tag}.npz")
        )
    return fs_runs_dir / f"{model_key}_s{seed}_val_{va_tag}.npz"


def _eval_fs_split(
    model: FastSlowIsoNet,
    sp_dev: Dict[str, torch.Tensor],
    macro_dev: torch.Tensor,
    stats_dev: Dict[str, torch.Tensor],
    M_B3_dev: torch.Tensor,
    device: torch.device,
    *,
    eval_aux: bool = False,
) -> Tuple[np.ndarray, Optional[float]]:
    model.eval()
    n = sp_dev["x9"].shape[0]
    out = np.zeros((n, len(PREFIX_GRID), MAX_TARGET_LEN), dtype=np.float32)
    chunk_ev = 64
    with torch.no_grad():
        for si_i, S in enumerate(PREFIX_GRID):
            for st_i in range(0, n, chunk_ev):
                ed_i = min(n, st_i + chunk_ev)
                ci = torch.arange(st_i, ed_i, dtype=torch.long, device=device)
                si_v = torch.full((ed_i - st_i,), si_i, dtype=torch.long, device=device)
                s_len = torch.full((ed_i - st_i,), S, dtype=torch.long, device=device)
                bt = _build_batch_tensors(sp_dev, macro_dev, stats_dev, ci, si_v, S)
                kn, _ = model.forward_b3_knots(
                    bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"],
                    bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_len,
                )
                out[st_i:ed_i, si_i, :] = (kn @ M_B3_dev).cpu().numpy().astype(np.float32)

    aux_rmse_mv: Optional[float] = None
    if eval_aux:
        sq_sum, pts_sum = 0.0, 0
        with torch.no_grad():
            for st_i in range(0, n, chunk_ev):
                ed_i = min(n, st_i + chunk_ev)
                ci = torch.arange(st_i, ed_i, dtype=torch.long, device=device)
                si_v = torch.full((ed_i - st_i,), 3, dtype=torch.long, device=device)
                bt = _build_batch_tensors(sp_dev, macro_dev, stats_dev, ci, si_v, PREFIX_LEN)
                act_b, act_c = torch.nonzero(bt["cyc_valid"], as_tuple=True)
                ao = _run_aux_packed(model, bt, act_b, act_c)
                np_c = int(ao["n_sup_pts"].item())
                rv = float(ao["rmse_v"].item())
                if np_c > 0:
                    sq_sum += (rv * rv) * np_c
                    pts_sum += np_c
        if pts_sum > 0:
            aux_rmse_mv = math.sqrt(sq_sum / pts_sum) * 1000.0
    return out, aux_rmse_mv


def run_precheck(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_root = Path(args.base_root)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]

    print("\n=== Stage 0: Historical Parity + FastSlow-Iso Mathematical & Engineering Hard Assertions ===", flush=True)
    ref_check: Dict[str, Any] = {}
    for mk, exp_val in HIST_REFS.items():
        mses = []
        for sd in SEEDS_5:
            p = _resolve_pred_path(base_root, Path(args.runs_dir), mk, sd, va_tag)
            assert p.exists(), f"Missing historical pred: {p}"
            arr = np.load(p, allow_pickle=False)["delta_pred"].astype(np.float32)
            ev = _eval_single_seed(arr, va_sp, anchor_va)
            mses.append(ev["overall"]["cell_change_mse"] * 1e6)
        mean_v = round(float(np.mean(mses)), 2)
        assert abs(mean_v - exp_val) <= 0.02, f"{mk} mismatch: {mean_v} vs {exp_val}"
        ref_check[mk] = {"verified_5seed_x1e6": mean_v}
        print(f"  [REF PASS] {mk}: 5-seed verified = {mean_v:.2f} x1e-6", flush=True)

    # Synthetic padding + empty-rest test tensors
    rng = torch.Generator(device=device).manual_seed(2026)
    B_syn, L_syn = 6, 128
    nv_syn = torch.tensor([65, 90, 128, 72, 100, 110], device=device)
    pos_grid = torch.arange(L_syn, device=device).unsqueeze(0)
    valid_syn = pos_grid < nv_syn.unsqueeze(1)
    # Row 0..2 have rest (step==1), Row 3..5 have ZERO rest (like HUST!)
    st_with_rest = torch.where(pos_grid < 40, 0, torch.where(pos_grid < 50, 1, 2)).to(torch.uint8)
    st_no_rest = torch.where(pos_grid < 50, 0, 2).to(torch.uint8)
    st_syn = torch.cat([st_with_rest.expand(3, L_syn), st_no_rest.expand(3, L_syn)], dim=0)
    st_syn = torch.where(valid_syn, st_syn, torch.tensor(3, dtype=torch.uint8, device=device))
    z_syn = torch.linspace(1.0, 0.0, L_syn, device=device).unsqueeze(0).expand(B_syn, L_syn).clone()
    pt_syn1 = torch.randn((B_syn, L_syn, D_POINT_IN), device=device) * 0.5
    dt_syn1 = torch.where(valid_syn, torch.rand((B_syn, L_syn), generator=rng, device=device) * 100.0, 0.0)
    pt_syn2, dt_syn2 = pt_syn1.clone(), dt_syn1.clone()
    pt_syn2[~valid_syn] = 999.0
    dt_syn2[~valid_syn] = 3600.0

    ci_c = torch.arange(8, device=device)
    si_c = torch.full((8,), 3, dtype=torch.long, device=device)
    bt_c = _build_batch_tensors(data["tr_dev"], data["tr_macro_dev"], data["stats_dev"], ci_c, si_c, PREFIX_LEN)

    variant_reports: Dict[str, Any] = {}
    for var in FS_VARIANTS:
        set_strict_fp32_determinism()
        m = build_fastslow_model(var, seed=42, device=device)
        tr_p, inf_p = count_train_and_infer_params(m)

        # 1. Right-pad zero pollution & PA-PhaseAttn empty-rest / zero-init checks
        m.eval()
        with torch.no_grad():
            ha, ra, _, alpha_a = m.encode_cycles_packed(pt_syn1, dt_syn1, st_syn, z_syn, return_attn=True)
            hb, rb, _, _ = m.encode_cycles_packed(pt_syn2, dt_syn2, st_syn, z_syn, return_attn=True)
            pad_h_diff = float((ha[valid_syn] - hb[valid_syn]).abs().max().item())
            pad_r_diff = float((ra - rb).abs().max().item())
        assert pad_h_diff < 1e-5 and pad_r_diff < 1e-5, f"{var} pad pollution: h={pad_h_diff}, r={pad_r_diff}"

        pa_checks: Dict[str, Any] = {}
        if m.phase_attn is not None:
            assert alpha_a is not None and torch.isfinite(alpha_a).all()
            # Row 3 (no rest, nv=72): phase m=1 (0-based idx 1) must be uniform 1/72 over valid tokens & 0 on pad!
            a_norest = alpha_a[3, 1]
            assert abs(float(a_norest.sum().item()) - 1.0) < 1e-5
            assert float(a_norest[72:].abs().max().item()) == 0.0
            unif_err = float((a_norest[:72] - (1.0 / 72.0)).abs().max().item())
            assert unif_err < 1e-5, f"Empty-rest uniform degradation failed: {unif_err}"
            # Row 0 (has rest, nv=65, rest=40..49): outside/inside ratio should be exp(-5) ~= 0.006738
            a_hasrest = alpha_a[0, 1]
            ratio_out_in = float(a_hasrest[0].item() / a_hasrest[45].item())
            assert abs(ratio_out_in - math.exp(-5.0)) < 1e-4, f"Zero-init exp(-5) check failed: {ratio_out_in}"
            pa_checks = {
                "empty_rest_uniform_max_err": round(unif_err, 8),
                "out_over_in_weight_ratio": round(ratio_out_in, 6),
                "expected_exp_minus5": round(math.exp(-5.0), 6),
            }

        # 2. Prefix causality across all S in {10, 25, 50, 100}
        max_causal = 0.0
        for s_idx, S in enumerate(PREFIX_GRID):
            s_v = torch.full((8,), S, dtype=torch.long, device=device)
            mac_s = data["tr_macro_dev"][ci_c, s_idx]
            pt_p = bt_c["pt_in"].clone()
            cv_p = bt_c["cyc_valid"].clone()
            if S < PREFIX_LEN:
                pt_p[:, S:] = 7.77
                cv_p[:, S:] = False
            with torch.no_grad():
                ka, info_a = m.forward_b3_knots(
                    bt_c["pt_in"], bt_c["dt_sec"], bt_c["step_id"], bt_c["z_raw"],
                    bt_c["bypass"], bt_c["cyc_valid"], mac_s, s_v, return_interpret=True,
                )
                kb, _ = m.forward_b3_knots(
                    pt_p, bt_c["dt_sec"], bt_c["step_id"], bt_c["z_raw"],
                    bt_c["bypass"], cv_p, mac_s, s_v,
                )
                max_causal = max(max_causal, float((ka - kb).abs().max().item()))
        assert max_causal < 1e-6, f"{var} causality failed: {max_causal}"

        ra_checks: Dict[str, Any] = {}
        if m.ra_expevo is not None:
            rw = info_a["ra_weights"]
            assert rw is not None
            w1_sum = float(rw["w1"].sum(dim=-1).sub(1.0).abs().max().item())
            w2_sum = float(rw["w2"].sum(dim=-1).sub(1.0).abs().max().item())
            diff_sum = float((rw["w3_pos"] - rw["w3_neg"]).sum(dim=-1).abs().max().item())
            assert w1_sum < 1e-5 and w2_sum < 1e-5 and diff_sum < 1e-5
            ra_checks = {
                "w1_sum_err": round(w1_sum, 8),
                "w2_sum_err": round(w2_sum, 8),
                "w3_diff_zero_sum_err": round(diff_sum, 8),
            }

        # 3. Aux eta zero-shortcut check
        bt_10 = {k: (v[:, :10] if v.ndim >= 2 and v.shape[1] == PREFIX_LEN else v) for k, v in bt_c.items()}
        bt_10_p = dict(bt_10)
        pt_ep = bt_10["pt_in"].clone()
        pt_ep[:, :, :, 1] += 100.0
        bt_10_p["pt_in"] = pt_ep
        ab10, ac10 = torch.nonzero(bt_10["cyc_valid"], as_tuple=True)
        with torch.no_grad():
            o1 = _run_aux_packed(m, bt_10, ab10, ac10)
            o2 = _run_aux_packed(m, bt_10_p, ab10, ac10)
            eta_diff = float((o1["loss_aux"] - o2["loss_aux"]).abs().item())
        assert eta_diff == 0.0, f"{var} aux eta shortcut leak: {eta_diff}"

        # 4. 2-Step Optimization Gradient Flow Check (verifies zero-init params get non-zero grad by step 2!)
        m.train()
        opt_test = torch.optim.AdamW(build_fastslow_param_groups(m, wd_main=WD_MAIN, wd_b3=WD_B3), lr=LR)
        s_vec = torch.full((8,), 100, dtype=torch.long, device=device)
        grad_norms_step2: Dict[str, float] = {}
        eff_ratio = 0.0
        for step_i in range(2):
            opt_test.zero_grad(set_to_none=True)
            kn, _ = m.forward_b3_knots(
                bt_c["pt_in"], bt_c["dt_sec"], bt_c["step_id"], bt_c["z_raw"],
                bt_c["bypass"], bt_c["cyc_valid"], bt_c["x_macro"], s_vec,
            )
            _compute_soh_loss(kn, data["gram_dev"], ci_c, si_c).backward()
            enc_p = m.shared_encoder_params()
            g_main = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_p]
            g_other = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}

            m.zero_grad(set_to_none=True)
            ab, ac = torch.nonzero(bt_c["cyc_valid"], as_tuple=True)
            ao = _run_aux_packed(m, bt_c, ab, ac)
            ao["loss_aux"].backward()
            g_aux = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_p]
            nm = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_main))
            na = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_aux))
            cap_s = min(1.0, (AUX_GRAD_CAP_RATIO * nm) / max(na, 1e-12))
            eff_ratio = (cap_s * na) / max(nm, 1e-12)
            assert eff_ratio <= AUX_GRAD_CAP_RATIO + 1e-6

            for p, gm, ga in zip(enc_p, g_main, g_aux):
                p.grad = gm + cap_s * ga
            for n, p in m.named_parameters():
                if n in g_other and p.grad is None:
                    p.grad = g_other[n]
            for n, p in m.named_parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"Non-finite grad in {var}.{n}"
            if step_i == 1:
                for n, p in m.named_parameters():
                    if any(k in n for k in ("layer_scale", "phase_attn", "ra_expevo")):
                        gn = float(p.grad.norm().item()) if p.grad is not None else 0.0
                        grad_norms_step2[n] = round(gn, 7)
                        assert gn > 0.0, f"Zero grad at step 2 in {var}.{n}!"
            opt_test.step()

        variant_reports[var] = {
            "train_params": tr_p,
            "infer_params": inf_p,
            "delta_params_vs_A0": tr_p - 176042,
            "pad_h_diff": pad_h_diff,
            "pad_r_diff": pad_r_diff,
            "max_causal_diff": max_causal,
            "aux_eta_shortcut_diff": eta_diff,
            "aux_grad_cap_eff_ratio": round(eff_ratio, 6),
            "pa_checks": pa_checks,
            "ra_checks": ra_checks,
            "step2_new_param_grad_norms": grad_norms_step2,
            "status": "PASS",
        }
        print(
            f"  [GATE PASS] {var:9s}: params={tr_p} (+{tr_p-176042}) | pad={pad_r_diff:.1e} | "
            f"causal={max_causal:.1e} | eta=0 | cap={eff_ratio:.4f} | new_grads_nonzero={len(grad_norms_step2)}",
            flush=True,
        )

    write_strict_json(out_dir / "precheck.json", {
        "phase": "Phase FastSlow-Iso Precheck",
        "test_accessed": False,
        "historical_refs": ref_check,
        "variants": variant_reports,
        "all_passed": True,
    })
    print(f"[PRECHECK_ALL_PASS] Saved {out_dir / 'precheck.json'}", flush=True)


def run_train(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    variant = args.variant
    sd = int(args.only_seed)
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    va_tag = data["va_tag"]
    pred_p = runs_dir / f"{variant}_s{sd}_val_{va_tag}.npz"
    ckpt_p = runs_dir / f"{variant}_s{sd}_ckpt.pt"
    log_p = runs_dir / f"{variant}_s{sd}_train_log.json"

    if args.skip_existing and pred_p.exists() and ckpt_p.exists():
        print(f"[SKIP] {variant} s={sd} already exists: {pred_p}", flush=True)
        return

    set_strict_fp32_determinism()
    model = build_fastslow_model(variant, seed=sd, device=device)
    tr_p, inf_p = count_train_and_infer_params(model)
    param_groups = build_fastslow_param_groups(model, wd_main=WD_MAIN, wd_b3=WD_B3)
    opt = torch.optim.AdamW(param_groups, lr=LR)

    n_tr = data["tr_dev"]["x9"].shape[0]
    n_pairs = n_tr * len(PREFIX_GRID)
    steps_per_ep = (n_pairs + BATCH_SIZE - 1) // BATCH_SIZE
    total_steps = EPOCHS * steps_per_ep
    warmup_steps = max(1, int(round(WARMUP_FRAC * total_steps)))

    def _lr_mult(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cos_v = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
        return (ETA_MIN / LR) + (1.0 - (ETA_MIN / LR)) * cos_v

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    enc_params = model.shared_encoder_params()
    enc_ids = {id(p) for p in enc_params}

    all_ci = np.repeat(np.arange(n_tr, dtype=np.int64), len(PREFIX_GRID))
    all_si = np.tile(np.arange(len(PREFIX_GRID), dtype=np.int64), n_tr)
    rng = np.random.default_rng(sd + 1000)

    print(
        f"\n[TRAIN START] {variant} s={sd} | params={tr_p}/{inf_p} | epochs={EPOCHS} | steps={total_steps} | dev={device}",
        flush=True,
    )
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats(device)
    ep_logs: List[Dict[str, Any]] = []
    step = 0

    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = rng.permutation(n_pairs)
        soh_losses, aux_rmses, cap_ratios = [], [], []

        for st_b in range(0, n_pairs, BATCH_SIZE):
            idx = perm[st_b : st_b + BATCH_SIZE]
            ci_t = torch.from_numpy(all_ci[idx]).to(device=device, dtype=torch.long)
            si_t = torch.from_numpy(all_si[idx]).to(device=device, dtype=torch.long)
            s_len_t = torch.tensor([PREFIX_GRID[int(x)] for x in all_si[idx]], device=device, dtype=torch.long)
            s_max_b = int(s_len_t.max().item())

            bt = _build_batch_tensors(data["tr_dev"], data["tr_macro_dev"], data["stats_dev"], ci_t, si_t, s_max_b)

            # 1. Main SOH trajectory loss backward
            opt.zero_grad(set_to_none=True)
            kn, _ = model.forward_b3_knots(
                bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"],
                bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_len_t,
            )
            loss_soh = _compute_soh_loss(kn, data["gram_dev"], ci_t, si_t)
            loss_soh.backward()

            g_main_enc = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_params]
            g_main_other = {
                id(p): p.grad.detach().clone()
                for p in model.parameters()
                if (id(p) not in enc_ids) and (p.grad is not None)
            }

            # 2. Pure-excitation aux overpotential forward & backward with 15% grad cap on shared encoder
            opt.zero_grad(set_to_none=True)
            cyc_idx_b = torch.arange(1, s_max_b + 1, device=device).unsqueeze(0)
            causal_m = bt["cyc_valid"] & (cyc_idx_b <= s_len_t.view(-1, 1))
            act_b, act_c = torch.nonzero(causal_m, as_tuple=True)
            ao = _run_aux_packed(model, bt, act_b, act_c)
            ao["loss_aux"].backward()

            g_aux_enc = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_params]
            nm = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_main_enc))
            na = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_aux_enc))
            cap_s = min(1.0, (AUX_GRAD_CAP_RATIO * nm) / max(na, 1e-12))

            for p, gm, ga in zip(enc_params, g_main_enc, g_aux_enc):
                p.grad = gm + cap_s * ga
            for p in model.parameters():
                if id(p) in g_main_other:
                    if p.grad is None:
                        p.grad = g_main_other[id(p)]
                    else:
                        p.grad = p.grad + g_main_other[id(p)]

            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            opt.step()
            sched.step()
            step += 1

            soh_losses.append(float(loss_soh.item()))
            aux_rmses.append(float(ao["rmse_v"].item()) * 1000.0)
            cap_ratios.append((cap_s * na) / max(nm, 1e-12))

        if ep in (1, 20, 40, 60):
            ep_logs.append({
                "epoch": ep,
                "step": step,
                "lr": round(float(sched.get_last_lr()[0]), 7),
                "mean_soh_loss": round(float(np.mean(soh_losses)), 7),
                "mean_aux_rmse_mv": round(float(np.mean(aux_rmses)), 3),
                "mean_aux_grad_ratio": round(float(np.mean(cap_ratios)), 4),
            })
            print(
                f"  [{variant} s={sd}] ep={ep:2d}/{EPOCHS} | soh={np.mean(soh_losses):.6f} | "
                f"aux_rmse={np.mean(aux_rmses):.2f}mV | elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    elapsed = time.time() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

    # Frozen VAL_183 evaluation
    val_pred, val_aux_mv = _eval_fs_split(
        model, data["ev_dev"], data["ev_macro_dev"], data["stats_dev"], data["M_B3_dev"], device, eval_aux=True
    )
    ev = _eval_single_seed(val_pred, data["va_sp"], data["anchor_va"])
    ov = ev["overall"]
    mds = summarize_dataset_equal(ev)["macro_ds_cell_chg_mse"] * 1e6

    # Extract learned interpretability scalars
    learned_params: Dict[str, Any] = {}
    if model.use_reg:
        for li, lyr in enumerate(model.cycle_backbone.layers):
            ls = lyr.layer_scale.detach().cpu().numpy()
            learned_params[f"layer{li}_scale_mean"] = round(float(ls.mean()), 4)
            learned_params[f"layer{li}_scale_abs_mean"] = round(float(np.abs(ls).mean()), 4)
            learned_params[f"layer{li}_scale_min"] = round(float(ls.min()), 4)
            learned_params[f"layer{li}_scale_max"] = round(float(ls.max()), 4)
    if model.phase_attn is not None:
        gam = F.softplus(model.phase_attn.gamma_raw).detach().cpu().numpy()
        qn = model.phase_attn.phase_queries.detach().norm(dim=-1).cpu().numpy()
        learned_params["pa_gamma"] = [round(float(x), 4) for x in gam]
        learned_params["pa_query_norm"] = [round(float(x), 4) for x in qn]
    if model.ra_expevo is not None:
        learned_params["ra_beta1"] = round(float(model.ra_expevo.beta1.item()), 4)
        learned_params["ra_beta2"] = round(float(model.ra_expevo.beta2.item()), 4)
        learned_params["ra_beta3_pos"] = round(float(F.softplus(model.ra_expevo.beta3_pos_raw).item()), 4)
        learned_params["ra_beta3_neg"] = round(float(F.softplus(model.ra_expevo.beta3_neg_raw).item()), 4)

    torch.save({
        "variant": variant,
        "seed": sd,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "train_params": tr_p,
        "infer_params": inf_p,
        "learned_params": learned_params,
        "test_accessed": False,
    }, ckpt_p)
    np.savez_compressed(pred_p, delta_pred=val_pred, test_accessed=np.array([False]))
    write_strict_json(log_p, {
        "variant": variant,
        "seed": sd,
        "train_params": tr_p,
        "infer_params": inf_p,
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_mb": round(peak_mb, 1),
        "val_cell_chg_mse_x1e6": round(ov["cell_change_mse"] * 1e6, 2),
        "val_point_mape_pct": round(ov["point_mape_pct"], 4),
        "val_macro_ds_x1e6": round(mds, 2),
        "val_aux_rmse_mv": round(val_aux_mv, 3) if val_aux_mv is not None else None,
        "learned_params": learned_params,
        "epoch_logs": ep_logs,
        "test_accessed": False,
    })
    print(
        f"[TRAIN DONE] {variant} s={sd} | VAL CellMSE={ov['cell_change_mse']*1e6:.2f} | "
        f"MAPE={ov['point_mape_pct']:.4f}% | MacroDS={mds:.2f} | aux={val_aux_mv:.2f}mV | "
        f"VRAM={peak_mb:.0f}MB | {elapsed:.1f}s | learned={learned_params}",
        flush=True,
    )


def run_evaluate(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = Path(args.runs_dir)
    base_root = Path(args.base_root)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    tr_sp, anchor_tr = data["tr_sp"], data["anchor_tr"]
    ds_va = np.asarray(va_sp["dataset"], dtype=object)
    ac_va = va_sp["aging_condition_id"].numpy()
    ds_tr = np.asarray(tr_sp["dataset"], dtype=object)
    val_domains = sorted(set(str(d) for d in ds_va))

    print("\n=== Stage 2: 5-Seed Unified Evaluation, Train/Val Gap Audit & Interpretability Export ===", flush=True)
    evals5: Dict[str, Dict[int, Dict[str, Any]]] = {}
    files5: Dict[str, Dict[str, Any]] = {}
    param_counts: Dict[str, Tuple[int, int]] = {"A0": (176042, 170788), "G7": (175980, 170726)}
    learned_summary: Dict[str, List[Dict[str, Any]]] = {}

    for mk in ALL_MODELS:
        evals5[mk] = {}
        files5[mk] = {}
        for sd in SEEDS_5:
            p = _resolve_pred_path(base_root, runs_dir, mk, sd, va_tag)
            assert p.exists(), f"Missing prediction: {p}"
            arr = np.load(p, allow_pickle=False)["delta_pred"].astype(np.float32)
            evals5[mk][sd] = _eval_single_seed(arr, va_sp, anchor_va)
            files5[mk][f"s{sd}"] = {"pred_path": str(p), "pred_sha256": _sha256_file(p)}
            if mk in FS_VARIANTS:
                lp = runs_dir / f"{mk}_s{sd}_train_log.json"
                if lp.exists():
                    lj = json.loads(lp.read_text(encoding="utf-8"))
                    param_counts[mk] = (int(lj["train_params"]), int(lj["infer_params"]))
                    learned_summary.setdefault(mk, []).append({"seed": sd, **lj.get("learned_params", {})})

    # Verify historical A0 & G7
    for mk, exp_v in HIST_REFS.items():
        mv = round(float(np.mean([evals5[mk][sd]["overall"]["cell_change_mse"] * 1e6 for sd in SEEDS_5])), 2)
        assert abs(mv - exp_v) <= 0.02, f"{mk} mismatch: {mv} vs {exp_v}"

    mats_and_v = {mk: _seed_cell_matrix(evals5[mk], SEEDS_5) for mk in ALL_MODELS}
    mats = {mk: mats_and_v[mk][0] * 1e6 for mk in ALL_MODELS}  # [5, 183] in x1e-6
    valid_m = mats_and_v["A0"][1] & np.all(np.isfinite(mats["A0"]), axis=0)
    mask_all = valid_m.copy()
    mask_ns6 = valid_m & (ds_va != "Stanford_2")
    mask_st2 = valid_m & (ds_va == "Stanford_2")

    # 1. Summary table
    summary_rows: List[Dict[str, Any]] = []
    for mk in ALL_MODELS:
        s_all = mats[mk][:, mask_all].mean(axis=1)
        s_ns6 = mats[mk][:, mask_ns6].mean(axis=1)
        s_st2 = mats[mk][:, mask_st2].mean(axis=1)
        mapes = [evals5[mk][sd]["overall"]["point_mape_pct"] for sd in SEEDS_5]
        mdss = [summarize_dataset_equal(evals5[mk][sd])["macro_ds_cell_chg_mse"] * 1e6 for sd in SEEDS_5]
        tr_p, inf_p = param_counts[mk]
        disp = FS_SPECS[mk]["display_name"] if mk in FS_SPECS else ("ElectroSSM-Lite (A0)" if mk == "A0" else "Pointwise MLP (G7)")
        summary_rows.append({
            "model": mk,
            "display_name": disp,
            "train_params": tr_p,
            "infer_params": inf_p,
            "all7_mean_x1e6": round(float(s_all.mean()), 2),
            "all7_sd_x1e6": round(float(np.std(s_all, ddof=1)), 2),
            "s7": round(float(s_all[0]), 2),
            "s42": round(float(s_all[1]), 2),
            "s123": round(float(s_all[2]), 2),
            "s2024": round(float(s_all[3]), 2),
            "s3407": round(float(s_all[4]), 2),
            "ns6_mean_x1e6": round(float(s_ns6.mean()), 2),
            "ns6_sd_x1e6": round(float(np.std(s_ns6, ddof=1)), 2),
            "st2_mean_x1e6": round(float(s_st2.mean()), 2),
            "st2_sd_x1e6": round(float(np.std(s_st2, ddof=1)), 2),
            "point_mape_mean_pct": round(float(np.mean(mapes)), 4),
            "macro_ds_mean_x1e6": round(float(np.mean(mdss)), 2),
            "vs_a0_all7_pct": round(float((s_all.mean() - mats["A0"][:, mask_all].mean()) / mats["A0"][:, mask_all].mean() * 100.0), 2),
            "vs_a0_ns6_pct": round(float((s_ns6.mean() - mats["A0"][:, mask_ns6].mean()) / mats["A0"][:, mask_ns6].mean() * 100.0), 2),
            "vs_a0_st2_pct": round(float((s_st2.mean() - mats["A0"][:, mask_st2].mean()) / mats["A0"][:, mask_st2].mean() * 100.0), 2),
        })

    # 2. Per-domain & Per-prefix table
    per_dom_rows: List[Dict[str, Any]] = []
    for d in val_domains + ["NON_STANFORD_6", "ALL_7_DOMAINS"]:
        sm = mask_ns6 if d == "NON_STANFORD_6" else (mask_all if d == "ALL_7_DOMAINS" else (valid_m & (ds_va == d)))
        row: Dict[str, Any] = {"kind": "domain", "slice": d, "n_cells": int(sm.sum())}
        a0_s = mats["A0"][:, sm].mean(axis=1)
        for mk in ALL_MODELS:
            ms = mats[mk][:, sm].mean(axis=1)
            row[f"{mk}_mean"] = round(float(ms.mean()), 2)
            row[f"{mk}_sd"] = round(float(np.std(ms, ddof=1)), 2)
            if mk in FS_VARIANTS:
                row[f"{mk}_wins_vs_A0"] = f"{int(np.sum(ms < a0_s))}/5"
        per_dom_rows.append(row)

    for S in PREFIX_GRID:
        row = {"kind": "prefix", "slice": f"S={S}", "n_cells": int(valid_m.sum())}
        a0_s = np.array([evals5["A0"][sd]["by_S"][S]["cell_change_mse"] * 1e6 for sd in SEEDS_5])
        for mk in ALL_MODELS:
            ms = np.array([evals5[mk][sd]["by_S"][S]["cell_change_mse"] * 1e6 for sd in SEEDS_5])
            row[f"{mk}_mean"] = round(float(ms.mean()), 2)
            row[f"{mk}_sd"] = round(float(np.std(ms, ddof=1)), 2)
            if mk in FS_VARIANTS:
                row[f"{mk}_wins_vs_A0"] = f"{int(np.sum(ms < a0_s))}/5"
        per_dom_rows.append(row)

    # 3. Paired Cluster Bootstrap (Fixed-Seed & Joint Seed x Cluster) for all FS variants vs A0 (and FS4_Full vs G7)
    boot_rows: List[Dict[str, Any]] = []
    scopes = [("ALL_7_DOMAINS", mask_all), ("NON_STANFORD_6", mask_ns6), ("STANFORD_2", mask_st2)]
    pairs = [(v, "A0") for v in FS_VARIANTS] + [("FS4_Full", "G7"), ("FS1_Reg", "G7")]
    for sc_nm, sm in scopes:
        for cand, ref in pairs:
            b = _paired_bootstrap_dual_mode(
                mats_and_v[ref][0][:, sm], mats_and_v[cand][0][:, sm], ac_va[sm], n_boot=N_BOOT, seed=BOOT_SEED
            )
            c_s = mats[cand][:, sm].mean(axis=1)
            r_s = mats[ref][:, sm].mean(axis=1)
            boot_rows.append({
                "scope": sc_nm,
                "comparison": f"{cand} - {ref}",
                "n_cells": int(sm.sum()),
                "n_clusters": int(b["n_clusters"]),
                "ref_mean_x1e6": round(float(r_s.mean()), 2),
                "cand_mean_x1e6": round(float(c_s.mean()), 2),
                "diff_cand_minus_ref_x1e6": round(float(c_s.mean() - r_s.mean()), 2),
                "rel_change_pct": round(float((c_s.mean() - r_s.mean()) / r_s.mean() * 100.0), 2),
                "cand_seed_wins": f"{int(np.sum(c_s < r_s))}/5",
                "fixed_ci95_lo_x1e6": round(float(b["fixed_ci95_diff_lo_x1e6"]), 2),
                "fixed_ci95_hi_x1e6": round(float(b["fixed_ci95_diff_hi_x1e6"]), 2),
                "fixed_boot_better_pct": round(float(100.0 - b["fixed_boot_cand_worse_share_pct"]), 2),
                "joint_ci95_lo_x1e6": round(float(b["joint_ci95_diff_lo_x1e6"]), 2),
                "joint_ci95_hi_x1e6": round(float(b["joint_ci95_diff_hi_x1e6"]), 2),
                "joint_boot_better_pct": round(float(100.0 - b["joint_boot_cand_worse_share_pct"]), 2),
            })

    # 4. Frozen Train_578 vs VAL_183 Generalization Gap Audit on all 4 new FS variants (same口径 as Phase Curve-Diagnostics)
    print("  Running frozen Train_578 generalization-gap audit for FS1..FS4...", flush=True)
    gap_rows: List[Dict[str, Any]] = []
    tr_common_m = np.isin(ds_tr, val_domains)
    tr_ns6_m = tr_common_m & (ds_tr != "Stanford_2")
    tr_st2_m = ds_tr == "Stanford_2"
    for mk in FS_VARIANTS:
        tr_all_s, tr_ns6_s, tr_st2_s = [], [], []
        for sd in SEEDS_5:
            ckpt = torch.load(runs_dir / f"{mk}_s{sd}_ckpt.pt", map_location="cpu", weights_only=False)
            m = FastSlowIsoNet(mk).to(device)
            m.load_state_dict(ckpt["state_dict"], strict=True)
            m.eval()
            tr_pred, _ = _eval_fs_split(
                m, data["tr_dev"], data["tr_macro_dev"], data["stats_dev"], data["M_B3_dev"], device, eval_aux=False
            )
            ev_tr = _eval_single_seed(tr_pred, tr_sp, anchor_tr)
            vec_tr = np.asarray(ev_tr["cell_vec"], dtype=np.float64) * 1e6
            tr_all_s.append(float(np.nanmean(vec_tr[tr_common_m])))
            tr_ns6_s.append(float(np.nanmean(vec_tr[tr_ns6_m])))
            tr_st2_s.append(float(np.nanmean(vec_tr[tr_st2_m])))
        for sc_nm, tr_s, vm in [
            ("ALL_7_COMMON", np.array(tr_all_s), mats[mk][:, mask_all].mean(axis=1)),
            ("NON_STANFORD_6", np.array(tr_ns6_s), mats[mk][:, mask_ns6].mean(axis=1)),
            ("STANFORD_2", np.array(tr_st2_s), mats[mk][:, mask_st2].mean(axis=1)),
        ]:
            tr_m, va_m = float(tr_s.mean()), float(vm.mean())
            gap_rows.append({
                "scope": sc_nm,
                "model": mk,
                "train_mse_x1e6": round(tr_m, 2),
                "train_sd_x1e6": round(float(np.std(tr_s, ddof=1)), 2),
                "val_mse_x1e6": round(va_m, 2),
                "val_sd_x1e6": round(float(np.std(vm, ddof=1)), 2),
                "gap_val_minus_train_x1e6": round(va_m - tr_m, 2),
                "ratio_val_over_train": round(va_m / max(tr_m, 1e-9), 3),
            })

    # 5. Export compact interpretability pack for FS4_Full (seed=42) on 6 representative VAL cells at S=100
    #    (Stanford_284, Stanford_270, HUST_4-7 [no rest!], MATR_b1c41, ISU_G49C2, Tongji3_CY25-05_4--1)
    rep_cells = [152, 138, 14, 68, 52, 180]
    ckpt_42 = torch.load(runs_dir / "FS4_Full_s42_ckpt.pt", map_location="cpu", weights_only=False)
    m42 = FastSlowIsoNet("FS4_Full").to(device)
    m42.load_state_dict(ckpt_42["state_dict"], strict=True)
    m42.eval()
    ci_rep = torch.tensor(rep_cells, dtype=torch.long, device=device)
    si_rep = torch.full((len(rep_cells),), 3, dtype=torch.long, device=device)
    s_len_rep = torch.full((len(rep_cells),), 100, dtype=torch.long, device=device)
    bt_rep = _build_batch_tensors(data["ev_dev"], data["ev_macro_dev"], data["stats_dev"], ci_rep, si_rep, 100)
    with torch.no_grad():
        _, interp = m42.forward_b3_knots(
            bt_rep["pt_in"], bt_rep["dt_sec"], bt_rep["step_id"], bt_rep["z_raw"],
            bt_rep["bypass"], bt_rep["cyc_valid"], bt_rep["x_macro"], s_len_rep, return_interpret=True,
        )
    L_t = int(interp["L_trim"])
    alpha_grid = np.zeros((len(rep_cells), 100, 4, L_t), dtype=np.float32)
    ab_np = interp["act_b"].cpu().numpy()
    ac_np = interp["act_c"].cpu().numpy()
    al_np = interp["alpha_act"].cpu().numpy()
    alpha_grid[ab_np, ac_np] = al_np
    rw = interp["ra_weights"]
    np.savez_compressed(
        runs_dir / "fs4_full_s42_interpret_pack.npz",
        cell_idx=np.array(rep_cells, dtype=np.int32),
        file_name=np.array([str(va_sp["file_name"][i]) for i in rep_cells]),
        dataset=np.array([str(va_sp["dataset"][i]) for i in rep_cells]),
        cyc_valid=bt_rep["cyc_valid"].cpu().numpy(),
        step_id=bt_rep["step_id"][:, :, :L_t].cpu().numpy(),
        z_raw=bt_rep["z_raw"][:, :, :L_t].cpu().numpy(),
        alpha_grid=alpha_grid,
        u_c=rw["u_c"].cpu().numpy(),
        w1=rw["w1"].cpu().numpy(),
        w2=rw["w2"].cpu().numpy(),
        w3_pos=rw["w3_pos"].cpu().numpy(),
        w3_neg=rw["w3_neg"].cpu().numpy(),
        test_accessed=np.array([False]),
    )

    _write_csv(out_dir / "fastslow_iso_summary.csv", summary_rows)
    _write_csv(out_dir / "fastslow_iso_per_domain.csv", per_dom_rows)
    _write_csv(out_dir / "fastslow_iso_bootstrap.csv", boot_rows)
    _write_csv(out_dir / "fastslow_iso_train_val_gap.csv", gap_rows)

    write_strict_json(out_dir / "fastslow_iso_receipt.json", {
        "phase": "Phase FastSlow-Iso (ElectroSSM-Iso: LayerScale+Drop + PA-PhaseAttn + RA-ExpEvo)",
        "test_accessed": False,
        "seeds_5": list(SEEDS_5),
        "n_bootstrap": N_BOOT,
        "boot_seed": BOOT_SEED,
        "train_ordered_id_sha256": data["tr_sha"],
        "val_ordered_id_sha256": data["va_sha"],
        "learned_params_by_variant": learned_summary,
        "reused_and_new_files": files5,
        "output_csv_sha256": {
            fn: _sha256_file(out_dir / fn)
            for fn in (
                "fastslow_iso_summary.csv",
                "fastslow_iso_per_domain.csv",
                "fastslow_iso_bootstrap.csv",
                "fastslow_iso_train_val_gap.csv",
            )
        },
    })

    print("\n=== Phase FastSlow-Iso 5-Seed Summary (eq_cell_chg_mse x1e-6) ===", flush=True)
    for r in summary_rows:
        print(
            f"  {r['model']:9s} ({r['train_params']:6d}) | ALL7={r['all7_mean_x1e6']:6.2f}+/-{r['all7_sd_x1e6']:5.2f} "
            f"({r['vs_a0_all7_pct']:+5.2f}%) | NS6={r['ns6_mean_x1e6']:6.2f} ({r['vs_a0_ns6_pct']:+5.2f}%) | "
            f"ST2={r['st2_mean_x1e6']:7.2f} ({r['vs_a0_st2_pct']:+6.2f}%) | MAPE={r['point_mape_mean_pct']:.4f}% | MacroDS={r['macro_ds_mean_x1e6']:6.2f}",
            flush=True,
        )
    print(f"[FASTSLOW_ISO_EVAL_DONE] Saved all CSVs & receipt to {out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase FastSlow-Iso Runner")
    ap.add_argument("--mode", type=str, required=True, choices=["precheck", "train", "evaluate"])
    ap.add_argument("--variant", type=str, default="FS4_Full", choices=list(FS_VARIANTS))
    ap.add_argument("--only-seed", type=int, default=42)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    ap.add_argument("--base-root", type=str, default="/data1/chen_home/phase6_ce_mamba")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--meta", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/phase3x_raw_meta_ir.pt")
    ap.add_argument("--temp", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/d3_causal_temp_notest.npz")
    ap.add_argument("--intramamba-npz", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/intramamba_cache_notest.npz")
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_fastslow_iso")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_fastslow_iso")
    args = ap.parse_args()

    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    print(f"[ENV] host={socket.gethostname()} | device={device} ({torch.cuda.get_device_name(device.index or 0)}) | mode={args.mode}", flush=True)
    data = _load_common_data(args, device)

    if args.mode == "precheck":
        run_precheck(args, data, device)
    elif args.mode == "train":
        run_train(args, data, device)
    elif args.mode == "evaluate":
        run_evaluate(args, data, device)


if __name__ == "__main__":
    main()

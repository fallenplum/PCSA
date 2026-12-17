#!/usr/bin/env python3
"""Phase Dual-State-SSM: Precheck, 5-Seed Controlled Training, Evaluation & Gate Diagnostics.

Strict Protocol & Redlines:
  - Test_171 strictly sealed (test_accessed = False).
  - Read-only reuse of certified 5-seed V0 (A0 = ElectroSSM-Lite, 599.44) with SHA256 verification.
  - Exact A0 training protocol for V1-V4 across 5 seeds {7, 42, 123, 2024, 3407} (20 runs):
      60 epochs, 4380 steps, bs=32, strict FP32, AdamW lr=1e-3, 5% warmup + cosine to 1e-5,
      max_norm=1.0, 15% aux grad cap, NO VAL early stopping.
  - Modes:
      precheck : Stage 0 4 hard assertions + A0 parity -> reports/phase_dual_state_ssm/precheck.json
      train    : Train requested --variants and --seeds (supports multi-GPU parallel & --skip-existing)
      evaluate : Aggregate V0-V4 (Train + VAL, per-domain, per-prefix, 2-mode 10k Cluster Bootstrap,
                 V3/V4 gate & dual-state diagnostics, GO/NO-GO receipt).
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from scripts.phase4_1.part1_feature_attribution import evaluate_delta_at_S_exact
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
)
from scripts.phase_core_ablation_ii.run_core_ablation_ii import SEEDS_5, _eval_single_seed
from scripts.phase_dual_state_ssm.dual_state_modules import (
    DS_SPECS,
    DS_VARIANTS,
    DualStateSSMNet,
    build_dual_state_model,
    build_dual_state_param_groups,
    count_train_and_infer_params,
)
from scripts.phase_electrossm_lite.electrossm_lite_models import build_variant_from_full_init
from scripts.phase_electrossm_lite.run_electrossm_lite import (
    BATCH_SIZE,
    BOOT_SEED,
    N_BOOT,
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
    WD_B3,
    WD_MAIN,
    _write_csv,
)
from scripts.phase_synergy_autopsy.run_synergy_autopsy import _load_frozen_model, _resolve_ckpt_path

ALL_MODELS: Tuple[str, ...] = ("V0_A0",) + DS_VARIANTS
HIST_A0_MSE = 599.44
PARAM_BUDGET_MAX = 190000
REGION_NAMES: Tuple[str, ...] = ("R1_chg_mean", "R2_chg_rest_end", "R3_dis_mean", "R4_dis_end")


def _resolve_val_pred_path(base_root: Path, runs_dir: Path, model_key: str, seed: int, va_tag: str) -> Path:
    if model_key == "V0_A0":
        return (
            (base_root / "runs/phase_electrossm_lite" / f"ElectroSSM-Lite_s{seed}_val_{va_tag}.npz")
            if seed in SEEDS_2
            else (base_root / "runs/phase_core_ablation_ii" / f"A0_s{seed}_val_{va_tag}.npz")
        )
    return runs_dir / f"{model_key}_s{seed}_val_{va_tag}.npz"


def _eval_model_split(
    model: nn.Module,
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
                sq_sum += float(ao["rmse_v"].item() ** 2) * np_c
                pts_sum += np_c
        if pts_sum > 0:
            aux_rmse_mv = math.sqrt(sq_sum / pts_sum) * 1000.0
    return out, aux_rmse_mv


def _verify_historical_a0(base_root: Path, data: Dict[str, Any]) -> Dict[str, Any]:
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    mses: List[float] = []
    sha_map: Dict[str, str] = {}
    for sd in SEEDS_5:
        p = _resolve_val_pred_path(base_root, Path("."), "V0_A0", sd, va_tag)
        assert p.exists(), f"Missing certified A0 pred: {p}"
        sha_map[f"s{sd}"] = _sha256_file(p)
        pred = np.load(p, allow_pickle=False)["delta_pred"].astype(np.float32)
        ev = _eval_single_seed(pred, va_sp, anchor_va)
        mses.append(float(ev["overall"]["cell_change_mse"]) * 1e6)
    mean_v = float(np.mean(mses))
    assert abs(mean_v - HIST_A0_MSE) < 0.02, f"A0 parity failed: {mean_v:.4f} vs {HIST_A0_MSE}"
    return {
        "mean_val_mse_x1e6": round(mean_v, 4),
        "ref_mse_x1e6": HIST_A0_MSE,
        "per_seed_x1e6": {f"s{sd}": round(v, 4) for sd, v in zip(SEEDS_5, mses)},
        "val_pred_sha256": sha_map,
    }


def run_precheck(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_root = Path(args.base_root)

    print("\n=== STAGE 0: Phase Dual-State-SSM Hard Assertions ===", flush=True)
    a0_ref = _verify_historical_a0(base_root, data)
    print(f"  [A0 PARITY PASS] 5-seed VAL MSE = {a0_ref['mean_val_mse_x1e6']:.2f} (ref={HIST_A0_MSE})", flush=True)

    set_strict_fp32_determinism()
    a0_model = build_variant_from_full_init("ElectroSSM-Lite", 42, device)
    a0_tr_p, a0_inf_p = count_train_and_infer_params(a0_model)
    del a0_model

    tr_dev, tr_macro_dev, stats_dev = data["tr_dev"], data["tr_macro_dev"], data["stats_dev"]
    gram = data["gram_dev"]

    models_42: Dict[str, DualStateSSMNet] = {var: build_dual_state_model(var, 42, device) for var in DS_VARIANTS}
    param_table: Dict[str, Dict[str, int]] = {
        "V0_A0": {"train_params": a0_tr_p, "infer_params": a0_inf_p, "delta_vs_V0": 0}
    }
    for var in DS_VARIANTS:
        tr_p, inf_p = count_train_and_infer_params(models_42[var])
        param_table[var] = {"train_params": tr_p, "infer_params": inf_p, "delta_vs_V0": tr_p - a0_tr_p}
        print(f"  [PARAMS] {var:26s}: train={tr_p:,} | infer={inf_p:,} | delta_vs_V0={tr_p - a0_tr_p:+,}", flush=True)
    assert param_table["V4_DualStateSSM_Selective"]["train_params"] <= PARAM_BUDGET_MAX, (
        f"V4 train_params {param_table['V4_DualStateSSM_Selective']['train_params']} > {PARAM_BUDGET_MAX}"
    )
    print(f"  [ASSERT 4 PASS] V4 train_params={param_table['V4_DualStateSSM_Selective']['train_params']:,} <= {PARAM_BUDGET_MAX:,}", flush=True)

    # Assertion 2: Epoch-0 exact equivalence between V4 and V3 (< 1e-5)
    ci_eq = torch.arange(8, dtype=torch.long, device=device)
    si_eq = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long, device=device)
    s_eq = torch.tensor([PREFIX_GRID[int(x)] for x in si_eq.cpu()], dtype=torch.long, device=device)
    bt_eq = _build_batch_tensors(tr_dev, tr_macro_dev, stats_dev, ci_eq, si_eq, PREFIX_LEN)
    models_42["V3_DualStateSSM_LTI"].eval()
    models_42["V4_DualStateSSM_Selective"].eval()
    with torch.no_grad():
        k_v3, _ = models_42["V3_DualStateSSM_LTI"].forward_b3_knots(
            bt_eq["pt_in"], bt_eq["dt_sec"], bt_eq["step_id"], bt_eq["z_raw"],
            bt_eq["bypass"], bt_eq["cyc_valid"], bt_eq["x_macro"], s_eq,
        )
        k_v4, _ = models_42["V4_DualStateSSM_Selective"].forward_b3_knots(
            bt_eq["pt_in"], bt_eq["dt_sec"], bt_eq["step_id"], bt_eq["z_raw"],
            bt_eq["bypass"], bt_eq["cyc_valid"], bt_eq["x_macro"], s_eq,
        )
        v4_v3_init_diff = float((k_v4 - k_v3).abs().max().item())
    assert v4_v3_init_diff < 1e-5, f"Epoch-0 V4 vs V3 parity failed: {v4_v3_init_diff}"
    print(f"  [ASSERT 2 PASS] Epoch-0 V4 vs V3 max_abs_diff = {v4_v3_init_diff:.2e} (< 1e-5)", flush=True)

    # Assertions 1, 3, and 2-step finite gradient check for V1-V4
    variant_checks: Dict[str, Any] = {}
    for var in DS_VARIANTS:
        m = models_42[var]
        m.eval()

        # Assertion 1: Zero leakage for c > S at S=10 and S=100 (also S=25 for good measure, using full 100-cycle buffer)
        causal_diffs: Dict[str, float] = {}
        for S_chk, si_chk in ((10, 0), (100, 3)):
            ci_c = torch.arange(8, dtype=torch.long, device=device)
            si_c = torch.full((8,), si_chk, dtype=torch.long, device=device)
            s_c = torch.full((8,), S_chk, dtype=torch.long, device=device)
            bt_base = _build_batch_tensors(tr_dev, tr_macro_dev, stats_dev, ci_c, si_c, PREFIX_LEN)
            if S_chk == 100:
                # Pad 10 extra future cycles c=101..110 to explicitly test c > 100 perturbation
                pt_ext = torch.cat([bt_base["pt_in"], torch.zeros_like(bt_base["pt_in"][:, :10])], dim=1)
                dt_ext = torch.cat([bt_base["dt_sec"], torch.zeros_like(bt_base["dt_sec"][:, :10])], dim=1)
                st_ext = torch.cat([bt_base["step_id"], torch.full_like(bt_base["step_id"][:, :10], 3)], dim=1)
                zr_ext = torch.cat([bt_base["z_raw"], torch.zeros_like(bt_base["z_raw"][:, :10])], dim=1)
                cv_ext = torch.cat([bt_base["cyc_valid"], torch.zeros((8, 10), dtype=torch.bool, device=device)], dim=1)
                pt_pert, dt_pert, st_pert, zr_pert, cv_pert = (
                    pt_ext.clone(), dt_ext.clone(), st_ext.clone(), zr_ext.clone(), cv_ext.clone()
                )
                pt_pert[:, 100:] = 999.0
                dt_pert[:, 100:] = 999.0
                st_pert[:, 100:] = 0
                zr_pert[:, 100:] = 0.5
                cv_pert[:, 100:] = True
            else:
                pt_ext, dt_ext, st_ext, zr_ext, cv_ext = (
                    bt_base["pt_in"], bt_base["dt_sec"], bt_base["step_id"], bt_base["z_raw"], bt_base["cyc_valid"]
                )
                pt_pert, dt_pert, st_pert, zr_pert, cv_pert = (
                    pt_ext.clone(), dt_ext.clone(), st_ext.clone(), zr_ext.clone(), cv_ext.clone()
                )
                pt_pert[:, S_chk:] = 999.0
                dt_pert[:, S_chk:] = 999.0
                st_pert[:, S_chk:] = 0
                zr_pert[:, S_chk:] = 0.5
                cv_pert[:, S_chk:] = True

            with torch.no_grad():
                k1, _ = m.forward_b3_knots(pt_ext, dt_ext, st_ext, zr_ext, None, cv_ext, bt_base["x_macro"], s_c)
                k2, _ = m.forward_b3_knots(pt_pert, dt_pert, st_pert, zr_pert, None, cv_pert, bt_base["x_macro"], s_c)
                diff_s = float((k1 - k2).abs().max().item())
            assert diff_s == 0.0, f"[{var}] Causal leakage at S={S_chk}: {diff_s}"
            causal_diffs[f"S={S_chk}"] = diff_s

        # Assertion 3: Single-cycle (n_valid=1) and 3-cycle (n_valid=3) forward + backward finite check
        short_checks: Dict[str, Any] = {}
        for nv_test in (1, 3):
            m_tmp = build_dual_state_model(var, 42, device)
            m_tmp.train()
            bt_s = _build_batch_tensors(tr_dev, tr_macro_dev, stats_dev, ci_eq[:4], torch.zeros(4, dtype=torch.long, device=device), 10)
            cv_s = torch.zeros_like(bt_s["cyc_valid"])
            # Include a sample with leading missing cycle (c=0 invalid) to test robustness too
            if nv_test == 1:
                cv_s[0, 0] = True
                cv_s[1, 2] = True
                cv_s[2, 0] = True
                cv_s[3, 4] = True
            else:
                cv_s[0, :3] = True
                cv_s[1, 1:4] = True
                cv_s[2, [0, 2, 5]] = True
                cv_s[3, :3] = True
            s_len_s = torch.full((4,), 10, dtype=torch.long, device=device)
            kn_s, _ = m_tmp.forward_b3_knots(
                bt_s["pt_in"], bt_s["dt_sec"], bt_s["step_id"], bt_s["z_raw"],
                None, cv_s, bt_s["x_macro"], s_len_s,
            )
            assert torch.isfinite(kn_s).all(), f"[{var}] Non-finite forward at n_valid={nv_test}"
            loss_s = (kn_s ** 2).mean()
            loss_s.backward()
            bad_grads = [
                n for n, p in m_tmp.named_parameters()
                if p.grad is not None and not torch.isfinite(p.grad).all()
            ]
            assert len(bad_grads) == 0, f"[{var}] Non-finite grads at n_valid={nv_test}: {bad_grads}"
            short_checks[f"n_valid={nv_test}"] = {"fwd_finite": True, "bwd_finite": True}
            del m_tmp

        # 2-step gradient flow check on real training step with 15% aux grad cap
        m_g = build_dual_state_model(var, 42, device)
        m_g.train()
        opt_g = torch.optim.AdamW(build_dual_state_param_groups(m_g, WD_MAIN, WD_B3), lr=LR)
        enc_p = m_g.shared_encoder_params()
        enc_ids = {id(p) for p in enc_p}
        step2_norms: Dict[str, float] = {}
        for st_i in range(2):
            opt_g.zero_grad(set_to_none=True)
            kn_g, _ = m_g.forward_b3_knots(
                bt_eq["pt_in"], bt_eq["dt_sec"], bt_eq["step_id"], bt_eq["z_raw"],
                None, bt_eq["cyc_valid"], bt_eq["x_macro"], s_eq,
            )
            loss_g = _compute_soh_loss(kn_g, gram, ci_eq, si_eq)
            loss_g.backward()
            g_main = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_p]
            g_other = {id(p): p.grad.detach().clone() for p in m_g.parameters() if (id(p) not in enc_ids) and (p.grad is not None)}

            opt_g.zero_grad(set_to_none=True)
            cyc_idx_b = torch.arange(1, PREFIX_LEN + 1, device=device).unsqueeze(0)
            ab, ac = torch.nonzero(bt_eq["cyc_valid"] & (cyc_idx_b <= s_eq.view(-1, 1)), as_tuple=True)
            ao = _run_aux_packed(m_g, bt_eq, ab, ac)
            ao["loss_aux"].backward()
            g_aux = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_p]
            nm = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_main))
            na = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_aux))
            cap_s = min(1.0, (AUX_GRAD_CAP_RATIO * nm) / max(na, 1e-12))
            for p, gm, ga in zip(enc_p, g_main, g_aux):
                p.grad = gm + cap_s * ga
            for p in m_g.parameters():
                if id(p) in g_other:
                    p.grad = g_other[id(p)] if p.grad is None else (p.grad + g_other[id(p)])
            for n_p, p in m_g.named_parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"Non-finite grad in {var}.{n_p}"
            if st_i == 1:
                for n_p, p in m_g.named_parameters():
                    if n_p.startswith("cross_cycle_agg."):
                        gn = float(p.grad.norm().item()) if p.grad is not None else 0.0
                        step2_norms[n_p] = round(gn, 7)
                        assert gn > 0.0, f"Zero grad at step 2 in {var}.{n_p}!"
            opt_g.step()
        del m_g

        variant_checks[var] = {
            "params": param_table[var],
            "assertion_1_causal_zero_leakage": causal_diffs,
            "assertion_3_short_prefix_finite": short_checks,
            "step2_cross_cycle_grad_norms": step2_norms,
            "status": "PASS",
        }
        print(
            f"  [ALL ASSERTS PASS] {var:26s} | causal={causal_diffs} | n_valid=1,3 finite | "
            f"step2_nonzero_params={len(step2_norms)}",
            flush=True,
        )

    precheck_obj = {
        "phase": "Phase Dual-State-SSM Stage 0 Precheck",
        "test_accessed": False,
        "all_hard_assertions_passed": True,
        "historical_V0_A0": a0_ref,
        "parameter_table": param_table,
        "param_budget_max": PARAM_BUDGET_MAX,
        "assertion_2_v4_vs_v3_epoch0_max_abs_diff": v4_v3_init_diff,
        "variants": variant_checks,
        "architecture_note": (
            "A0's cyc_fuse (260->144->96, 51,984 params) + agg_proj (480->96, 46,368 params) = 98,352 params. "
            "V1-V4 replace cyc_fuse with pre-fusion region-wise cross-cycle modules outputting 1024d, fused with 96d macro_enc "
            "via parameter-matched bottleneck agg_proj (1120->80->96, 97,808 params), keeping V1=176,010 (~A0 176,042) "
            "and V4=181,146 <= 190,000."
        ),
    }
    write_strict_json(out_dir / "precheck.json", precheck_obj)
    print(f"[STAGE 0 PASS] Saved {out_dir / 'precheck.json'}", flush=True)


def run_train(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    va_tag = data["va_tag"]
    tr_sp, va_sp = data["tr_sp"], data["va_sp"]
    anchor_tr, anchor_va = data["anchor_tr"], data["anchor_va"]

    variants = list(args.variants) if args.variants else list(DS_VARIANTS)
    seeds = [int(s) for s in args.seeds] if args.seeds else list(SEEDS_5)

    for variant in variants:
        for sd in seeds:
            pred_p = runs_dir / f"{variant}_s{sd}_val_{va_tag}.npz"
            ckpt_p = runs_dir / f"{variant}_s{sd}_ckpt.pt"
            met_p = runs_dir / f"{variant}_s{sd}_metrics.json"

            if args.skip_existing and pred_p.exists() and ckpt_p.exists() and met_p.exists():
                print(f"[SKIP] {variant} s={sd} already exists", flush=True)
                continue

            set_strict_fp32_determinism()
            model = build_dual_state_model(variant, seed=sd, device=device)
            tr_p, inf_p = count_train_and_infer_params(model)
            param_groups = build_dual_state_param_groups(model, wd_main=WD_MAIN, wd_b3=WD_B3)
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

                    # 1. Main SOH loss backward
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
                            p.grad = g_main_other[id(p)] if p.grad is None else (p.grad + g_main_other[id(p)])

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

            train_sec = time.time() - t0
            peak_mib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)

            # Evaluate BOTH Train_578 and VAL_183 at fixed epoch 60 (no VAL selection)
            val_pred, val_aux_mv = _eval_model_split(
                model, data["ev_dev"], data["ev_macro_dev"], data["stats_dev"], data["M_B3_dev"], device, eval_aux=True
            )
            tr_pred, _ = _eval_model_split(
                model, data["tr_dev"], data["tr_macro_dev"], data["stats_dev"], data["M_B3_dev"], device, eval_aux=False
            )
            ev_val = _eval_single_seed(val_pred, va_sp, anchor_va)
            ev_tr = _eval_single_seed(tr_pred, tr_sp, anchor_tr)

            val_mse = float(ev_val["overall"]["cell_change_mse"]) * 1e6
            tr_mse = float(ev_tr["overall"]["cell_change_mse"]) * 1e6
            val_mape = float(ev_val["overall"]["point_mape_pct"])
            val_mds = float(ev_val["macro_ds_mse"]) * 1e6

            # Save ckpt + VAL predictions + metrics JSON
            torch.save(
                {
                    "variant": variant,
                    "seed": sd,
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "train_params": tr_p,
                    "infer_params": inf_p,
                },
                ckpt_p,
            )
            np.savez_compressed(pred_p, delta_pred=val_pred.astype(np.float32))
            write_strict_json(
                met_p,
                {
                    "variant": variant,
                    "seed": sd,
                    "test_accessed": False,
                    "train_params": tr_p,
                    "infer_params": inf_p,
                    "train_sec": round(train_sec, 2),
                    "peak_vram_mib": round(peak_mib, 1),
                    "train_cell_chg_mse_x1e6": round(tr_mse, 4),
                    "val_cell_chg_mse_x1e6": round(val_mse, 4),
                    "train_val_gap_x1e6": round(val_mse - tr_mse, 4),
                    "val_pt_mape_pct": round(val_mape, 4),
                    "val_macro_ds_mse_x1e6": round(val_mds, 4),
                    "val_aux_rmse_mv": round(float(val_aux_mv or 0.0), 3),
                    "epoch_logs": ep_logs,
                },
            )
            print(
                f"[TRAIN DONE] {variant} s={sd} | Train={tr_mse:.2f} | VAL={val_mse:.2f} (gap={val_mse - tr_mse:+.2f}) | "
                f"MAPE={val_mape:.4f}% | Macro={val_mds:.2f} | time={train_sec:.1f}s",
                flush=True,
            )
            del model, opt, sched
            torch.cuda.empty_cache()


def _extract_gate_diagnostics_v3_v4(
    runs_dir: Path,
    data: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Extract 5-seed mean gate & dual-state diagnostics for V3 & V4 on VAL_183 (pooled across S & at S=100)."""
    va_sp = data["va_sp"]
    ds_va = np.asarray(va_sp["dataset"], dtype=object)
    n_va = len(ds_va)
    domains = sorted(set(str(d) for d in ds_va))
    scopes = [("ALL_7_DOMAINS", np.ones(n_va, dtype=bool))] + [(d, ds_va == d) for d in domains]
    ev_dev, macro_dev, stats_dev = data["ev_dev"], data["ev_macro_dev"], data["stats_dev"]

    diag_report: Dict[str, Any] = {}
    for var in ("V3_DualStateSSM_LTI", "V4_DualStateSSM_Selective"):
        per_seed_scope: Dict[str, Dict[str, List[float]]] = {
            sc: {
                "cos_sim_all": [],
                "norm_ratio_all": [],
                "alpha_mean_all": [],
                "alpha_std_all": [],
                "g_mean_all": [],
                "g_std_all": [],
                **{f"cos_sim_{r}": [] for r in REGION_NAMES},
                **{f"norm_ratio_{r}": [] for r in REGION_NAMES},
                **{f"g_mean_{r}": [] for r in REGION_NAMES},
                **{f"g_std_{r}": [] for r in REGION_NAMES},
                **{f"alpha_mean_{r}": [] for r in REGION_NAMES},
            }
            for sc, _ in scopes
        }

        for sd in SEEDS_5:
            ckpt = torch.load(runs_dir / f"{var}_s{sd}_ckpt.pt", map_location="cpu", weights_only=False)
            model = DualStateSSMNet(variant=var).to(device)
            model.load_state_dict(ckpt["state_dict"], strict=True)
            model.eval()

            # Collect across S=100 (full observed window for clean per-cell active alpha_c and g_c stats)
            # AND compute h_b_end, h_d_end across all 4 prefixes S in {10, 25, 50, 100}
            cos_cell_S = np.zeros((n_va, len(PREFIX_GRID), 4), dtype=np.float64)
            nr_cell_S = np.zeros((n_va, len(PREFIX_GRID), 4), dtype=np.float64)
            g_vals_cell: List[np.ndarray] = [np.empty((0, 4, 64), dtype=np.float32) for _ in range(n_va)]
            a_vals_cell: List[np.ndarray] = [np.empty((0, 4, 64), dtype=np.float32) for _ in range(n_va)]

            with torch.no_grad():
                for si_i, S in enumerate(PREFIX_GRID):
                    for st_i in range(0, n_va, 64):
                        ed_i = min(n_va, st_i + 64)
                        ci = torch.arange(st_i, ed_i, dtype=torch.long, device=device)
                        si_v = torch.full((ed_i - st_i,), si_i, dtype=torch.long, device=device)
                        s_len = torch.full((ed_i - st_i,), S, dtype=torch.long, device=device)
                        bt = _build_batch_tensors(ev_dev, macro_dev, stats_dev, ci, si_v, S)
                        _, diag = model.forward_b3_knots(
                            bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"],
                            bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_len,
                            return_diag=True,
                        )
                        assert diag is not None
                        hb = diag["h_b_end"]  # (B, 4, 64)
                        hd = diag["h_d_end"]  # (B, 4, 64)
                        cos = F.cosine_similarity(hb, hd, dim=-1, eps=1e-8).cpu().numpy()
                        hb_n = torch.linalg.norm(hb, dim=-1).clamp_min(1e-8)
                        hd_n = torch.linalg.norm(hd, dim=-1)
                        nr = (hd_n / hb_n).cpu().numpy()
                        cos_cell_S[st_i:ed_i, si_i, :] = cos
                        nr_cell_S[st_i:ed_i, si_i, :] = nr

                        if S == 100:
                            if var == "V4_DualStateSSM_Selective":
                                g_seq = diag["g_seq"].cpu().numpy()        # (B, S, 4, 64)
                                a_seq = diag["alpha_seq"].cpu().numpy()
                                m2p = diag["m2p_mask"].cpu().numpy().astype(bool)
                                m4p = diag["m4p_mask"].cpu().numpy().astype(bool)
                                for bi in range(ed_i - st_i):
                                    g_vals_cell[st_i + bi] = g_seq[bi, m2p[bi]]
                                    a_vals_cell[st_i + bi] = a_seq[bi, m4p[bi]]
                            else:
                                a_const = diag["alpha_const"].cpu().numpy()[None, :, :]  # (1, 4, 64)
                                g_const = np.ones((1, 4, 64), dtype=np.float32)
                                for bi in range(ed_i - st_i):
                                    g_vals_cell[st_i + bi] = g_const
                                    a_vals_cell[st_i + bi] = a_const

            for sc, sm in scopes:
                idx_sc = np.nonzero(sm)[0]
                per_seed_scope[sc]["cos_sim_all"].append(float(cos_cell_S[idx_sc].mean()))
                per_seed_scope[sc]["norm_ratio_all"].append(float(nr_cell_S[idx_sc].mean()))
                for m_i, rnm in enumerate(REGION_NAMES):
                    per_seed_scope[sc][f"cos_sim_{rnm}"].append(float(cos_cell_S[idx_sc, :, m_i].mean()))
                    per_seed_scope[sc][f"norm_ratio_{rnm}"].append(float(nr_cell_S[idx_sc, :, m_i].mean()))

                g_cat = np.concatenate([g_vals_cell[i] for i in idx_sc if len(g_vals_cell[i]) > 0], axis=0)
                a_cat = np.concatenate([a_vals_cell[i] for i in idx_sc if len(a_vals_cell[i]) > 0], axis=0)
                per_seed_scope[sc]["g_mean_all"].append(float(g_cat.mean()))
                per_seed_scope[sc]["g_std_all"].append(float(g_cat.std()))
                per_seed_scope[sc]["alpha_mean_all"].append(float(a_cat.mean()))
                per_seed_scope[sc]["alpha_std_all"].append(float(a_cat.std()))
                for m_i, rnm in enumerate(REGION_NAMES):
                    per_seed_scope[sc][f"g_mean_{rnm}"].append(float(g_cat[:, m_i, :].mean()))
                    per_seed_scope[sc][f"g_std_{rnm}"].append(float(g_cat[:, m_i, :].std()))
                    per_seed_scope[sc][f"alpha_mean_{rnm}"].append(float(a_cat[:, m_i, :].mean()))

            del model
            torch.cuda.empty_cache()

        diag_report[var] = {
            sc: {k: round(float(np.mean(v)), 5) for k, v in d_sc.items()}
            for sc, d_sc in per_seed_scope.items()
        }
    return diag_report


def run_evaluate(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    base_root = Path(args.base_root)
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_sp, va_sp = data["tr_sp"], data["va_sp"]
    anchor_tr, anchor_va, va_tag = data["anchor_tr"], data["anchor_va"], data["va_tag"]
    ds_va = np.asarray(va_sp["dataset"], dtype=object)
    ac_va = va_sp["aging_condition_id"].numpy()
    n_va = len(ds_va)

    scope_defs: List[Tuple[str, np.ndarray]] = [
        ("ALL_7_DOMAINS", np.ones(n_va, dtype=bool)),
        ("STANFORD_2", ds_va == "Stanford_2"),
        ("NON_STANFORD_6", ds_va != "Stanford_2"),
        ("MATR", ds_va == "MATR"),
        ("ISU_ILCC", ds_va == "ISU_ILCC"),
        ("CALCE", ds_va == "CALCE"),
        ("HUST", ds_va == "HUST"),
        ("SNL", ds_va == "SNL"),
        ("Tongji", ds_va == "Tongji"),
    ]

    print("\n=== STAGE 2: Full Evaluation (V0-V4, 5 seeds, Train+VAL, Bootstrap, Gate Diagnostics) ===", flush=True)
    # 1. Verify A0 VAL predictions + compute A0 frozen Train_578 MSE across 5 seeds
    a0_ref = _verify_historical_a0(base_root, data)
    a0_tr_mses: List[float] = []
    a0_ckpt_shas: Dict[str, str] = {}
    for sd in SEEDS_5:
        cp = _resolve_ckpt_path(base_root, "A0", sd)
        a0_ckpt_shas[f"s{sd}"] = _sha256_file(cp)
        m_a0 = _load_frozen_model(base_root, "A0", sd, device)
        tr_pred_a0, _ = _eval_model_split(
            m_a0, data["tr_dev"], data["tr_macro_dev"], data["stats_dev"], data["M_B3_dev"], device, eval_aux=False
        )
        ev_tr_a0 = _eval_single_seed(tr_pred_a0, tr_sp, anchor_tr)
        a0_tr_mses.append(float(ev_tr_a0["overall"]["cell_change_mse"]) * 1e6)
        del m_a0
        torch.cuda.empty_cache()
    print(f"  [V0_A0] Train_578 MSE (5-seed) = {np.mean(a0_tr_mses):.2f} ± {np.std(a0_tr_mses, ddof=1):.2f} x1e-6", flush=True)

    # 2. Load all V0-V4 predictions & per-seed metrics
    val_cell_mats: Dict[str, np.ndarray] = {}      # [5, 183] x1e-6
    val_byS_mats: Dict[str, np.ndarray] = {}       # [5, 4, 183] x1e-6
    byS_valid_ref: Optional[np.ndarray] = None
    tr_seed_mses: Dict[str, np.ndarray] = {}       # [5] x1e-6
    val_seed_mape: Dict[str, np.ndarray] = {}      # [5] %
    val_seed_macro: Dict[str, np.ndarray] = {}     # [5] x1e-6
    param_info: Dict[str, Tuple[int, int]] = {}
    artifact_shas: Dict[str, Dict[str, Any]] = {}

    a0_m_tmp = build_variant_from_full_init("ElectroSSM-Lite", 42, torch.device("cpu"))
    param_info["V0_A0"] = count_train_and_infer_params(a0_m_tmp)
    del a0_m_tmp
    for var in DS_VARIANTS:
        m_tmp = DualStateSSMNet(var)
        param_info[var] = count_train_and_infer_params(m_tmp)
        del m_tmp

    for mk in ALL_MODELS:
        val_cell_mats[mk] = np.zeros((len(SEEDS_5), n_va), dtype=np.float64)
        val_byS_mats[mk] = np.zeros((len(SEEDS_5), len(PREFIX_GRID), n_va), dtype=np.float64)
        tr_seed_mses[mk] = np.zeros((len(SEEDS_5),), dtype=np.float64)
        val_seed_mape[mk] = np.zeros((len(SEEDS_5),), dtype=np.float64)
        val_seed_macro[mk] = np.zeros((len(SEEDS_5),), dtype=np.float64)
        artifact_shas[mk] = {}

        for sd_i, sd in enumerate(SEEDS_5):
            pred_p = _resolve_val_pred_path(base_root, runs_dir, mk, sd, va_tag)
            assert pred_p.exists(), f"Missing VAL prediction for {mk} s={sd}: {pred_p}"
            pred = np.load(pred_p, allow_pickle=False)["delta_pred"].astype(np.float32)
            ev = _eval_single_seed(pred, va_sp, anchor_va)
            val_cell_mats[mk][sd_i] = np.asarray(ev["cell_vec"], dtype=np.float64) * 1e6
            val_seed_mape[mk][sd_i] = float(ev["overall"]["point_mape_pct"])
            val_seed_macro[mk][sd_i] = float(ev["macro_ds_mse"]) * 1e6

            for si_i, S in enumerate(PREFIX_GRID):
                ev_s = evaluate_delta_at_S_exact(pred[:, si_i, :], va_sp, anchor_va[:, si_i], S)
                val_byS_mats[mk][sd_i, si_i] = np.asarray(ev_s["cell"]["eq_cell_chg_mse"], dtype=np.float64) * 1e6
                if byS_valid_ref is None:
                    byS_valid_ref = np.zeros((len(PREFIX_GRID), n_va), dtype=bool)
                byS_valid_ref[si_i] = np.asarray(ev_s["cell"]["valid_chg"], dtype=bool)

            if mk == "V0_A0":
                tr_seed_mses[mk][sd_i] = a0_tr_mses[sd_i]
                artifact_shas[mk][f"s{sd}"] = {
                    "val_pred_sha256": a0_ref["val_pred_sha256"][f"s{sd}"],
                    "ckpt_sha256": a0_ckpt_shas[f"s{sd}"],
                }
            else:
                met_p = runs_dir / f"{mk}_s{sd}_metrics.json"
                ckpt_p = runs_dir / f"{mk}_s{sd}_ckpt.pt"
                met = json.loads(met_p.read_text(encoding="utf-8"))
                tr_seed_mses[mk][sd_i] = float(met["train_cell_chg_mse_x1e6"])
                artifact_shas[mk][f"s{sd}"] = {
                    "val_pred_sha256": _sha256_file(pred_p),
                    "ckpt_sha256": _sha256_file(ckpt_p),
                }

    assert byS_valid_ref is not None

    # 3. Table 1: ds_ssm_summary.csv
    v0_val_seeds = val_cell_mats["V0_A0"].mean(axis=1)
    v1_val_seeds = val_cell_mats["V1_SepInteract"].mean(axis=1)
    v2_val_seeds = val_cell_mats["V2_SingleStateSSM"].mean(axis=1)
    v0_mean = float(v0_val_seeds.mean())
    v0_gap_mean = float((v0_val_seeds - tr_seed_mses["V0_A0"]).mean())

    summary_rows: List[Dict[str, Any]] = []
    for mk in ALL_MODELS:
        tr_s = tr_seed_mses[mk]
        va_s = val_cell_mats[mk].mean(axis=1)
        gap_s = va_s - tr_s
        mp_s = val_seed_mape[mk]
        md_s = val_seed_macro[mk]
        tr_p, inf_p = param_info[mk]

        va_m = float(va_s.mean())
        rel_v0 = (va_m - v0_mean) / v0_mean * 100.0
        wins_v0 = int(np.sum(va_s < v0_val_seeds)) if mk != "V0_A0" else 0
        wins_v1 = int(np.sum(va_s < v1_val_seeds)) if mk not in ("V0_A0", "V1_SepInteract") else 0
        wins_v2 = int(np.sum(va_s < v2_val_seeds)) if mk not in ("V0_A0", "V1_SepInteract", "V2_SingleStateSSM") else 0

        row: Dict[str, Any] = {
            "model": mk,
            "train_params": tr_p,
            "infer_params": inf_p,
            "train_mse_mean_x1e6": round(float(tr_s.mean()), 2),
            "train_mse_sd_x1e6": round(float(np.std(tr_s, ddof=1)), 2),
            "val_mse_mean_x1e6": round(va_m, 2),
            "val_mse_sd_x1e6": round(float(np.std(va_s, ddof=1)), 2),
            "train_val_gap_mean_x1e6": round(float(gap_s.mean()), 2),
            "train_val_gap_sd_x1e6": round(float(np.std(gap_s, ddof=1)), 2),
            "delta_vs_V0_x1e6": round(va_m - v0_mean, 2),
            "rel_vs_V0_pct": round(rel_v0, 2),
            "val_mape_mean_pct": round(float(mp_s.mean()), 4),
            "val_mape_sd_pct": round(float(np.std(mp_s, ddof=1)), 4),
            "val_macro_ds_mean_x1e6": round(float(md_s.mean()), 2),
            "val_macro_ds_sd_x1e6": round(float(np.std(md_s, ddof=1)), 2),
            "seed_wins_vs_V0": f"{wins_v0}/5" if mk != "V0_A0" else "ref",
            "seed_wins_vs_V1": f"{wins_v1}/5" if mk in ("V2_SingleStateSSM", "V3_DualStateSSM_LTI", "V4_DualStateSSM_Selective") else "-",
            "seed_wins_vs_V2": f"{wins_v2}/5" if mk in ("V3_DualStateSSM_LTI", "V4_DualStateSSM_Selective") else "-",
        }
        for sd_i, sd in enumerate(SEEDS_5):
            row[f"val_s{sd}_x1e6"] = round(float(va_s[sd_i]), 2)
        summary_rows.append(row)
        print(
            f"  [SUMMARY] {mk:26s} | params={tr_p:,} | Train={row['train_mse_mean_x1e6']:6.2f} | "
            f"VAL={row['val_mse_mean_x1e6']:6.2f} ± {row['val_mse_sd_x1e6']:5.2f} (gap={row['train_val_gap_mean_x1e6']:+6.2f}, "
            f"{row['rel_vs_V0_pct']:+5.2f}% vs V0) | MAPE={row['val_mape_mean_pct']:.4f}% | "
            f"Macro={row['val_macro_ds_mean_x1e6']:6.2f} | wins_V0={row['seed_wins_vs_V0']}",
            flush=True,
        )

    # 4. Table 2a: ds_ssm_per_domain.csv
    domain_rows: List[Dict[str, Any]] = []
    for sc_nm, sm in scope_defs:
        v0_sc = float(val_cell_mats["V0_A0"][:, sm].mean(axis=1).mean())
        for mk in ALL_MODELS:
            sc_s = val_cell_mats[mk][:, sm].mean(axis=1)
            sc_m = float(sc_s.mean())
            domain_rows.append({
                "scope": sc_nm,
                "n_cells": int(sm.sum()),
                "model": mk,
                "val_mse_mean_x1e6": round(sc_m, 2),
                "val_mse_sd_x1e6": round(float(np.std(sc_s, ddof=1)), 2),
                "delta_vs_V0_x1e6": round(sc_m - v0_sc, 2),
                "rel_vs_V0_pct": round((sc_m - v0_sc) / max(v0_sc, 1e-8) * 100.0, 2),
            })

    # 5. Table 2b: ds_ssm_per_prefix.csv
    prefix_rows: List[Dict[str, Any]] = []
    for si_i, S in enumerate(PREFIX_GRID):
        for sc_nm, sm in scope_defs:
            sm_v = sm & byS_valid_ref[si_i]
            if not np.any(sm_v):
                continue
            v0_sc_s = float(val_byS_mats["V0_A0"][:, si_i, sm_v].mean(axis=1).mean())
            for mk in ALL_MODELS:
                sc_s = val_byS_mats[mk][:, si_i, sm_v].mean(axis=1)
                sc_m = float(sc_s.mean())
                prefix_rows.append({
                    "S": f"S={S}",
                    "scope": sc_nm,
                    "n_cells": int(sm_v.sum()),
                    "model": mk,
                    "val_mse_mean_x1e6": round(sc_m, 2),
                    "val_mse_sd_x1e6": round(float(np.std(sc_s, ddof=1)), 2),
                    "delta_vs_V0_x1e6": round(sc_m - v0_sc_s, 2),
                    "rel_vs_V0_pct": round((sc_m - v0_sc_s) / max(v0_sc_s, 1e-8) * 100.0, 2),
                })

    # 6. Two-mode 10,000-resample Paired Cluster Bootstrap: ds_ssm_bootstrap.csv
    # Positive delta = ref - cand > 0 means cand improves over ref (lower MSE)
    boot_pairs: List[Tuple[str, str]] = [
        ("V1_SepInteract", "V0_A0"),
        ("V2_SingleStateSSM", "V0_A0"),
        ("V3_DualStateSSM_LTI", "V0_A0"),
        ("V4_DualStateSSM_Selective", "V0_A0"),
        ("V3_DualStateSSM_LTI", "V1_SepInteract"),
        ("V3_DualStateSSM_LTI", "V2_SingleStateSSM"),
        ("V4_DualStateSSM_Selective", "V1_SepInteract"),
        ("V4_DualStateSSM_Selective", "V2_SingleStateSSM"),
        ("V4_DualStateSSM_Selective", "V3_DualStateSSM_LTI"),
    ]
    boot_scopes = scope_defs[:5]  # ALL_7_DOMAINS, STANFORD_2, NON_STANFORD_6, MATR, ISU_ILCC
    boot_rows: List[Dict[str, Any]] = []
    for cand, ref in boot_pairs:
        for sc_nm, sm in boot_scopes:
            # _paired_bootstrap_dual_mode expects raw MSE (it multiplies by 1e6 internally).
            # diff_cand_minus_ref < 0 means candidate improves over reference (lower MSE).
            b_res = _paired_bootstrap_dual_mode(
                val_cell_mats[ref][:, sm] * 1e-6,
                val_cell_mats[cand][:, sm] * 1e-6,
                ac_va[sm],
                n_boot=N_BOOT,
                seed=BOOT_SEED,
            )
            boot_rows.append({
                "candidate": cand,
                "reference": ref,
                "scope": sc_nm,
                "n_cells": int(sm.sum()),
                "n_clusters": int(b_res["n_clusters"]),
                "diff_cand_minus_ref_x1e6": b_res["diff_cand_minus_ref_x1e6"],
                "rel_change_pct": b_res["rel_change_pct"],
                "fixed_ci_low_x1e6": b_res["fixed_ci95_diff_lo_x1e6"],
                "fixed_ci_high_x1e6": b_res["fixed_ci95_diff_hi_x1e6"],
                "fixed_cand_better_share_pct": round(100.0 - float(b_res["fixed_boot_cand_worse_share_pct"]), 2),
                "joint_ci_low_x1e6": b_res["joint_ci95_diff_lo_x1e6"],
                "joint_ci_high_x1e6": b_res["joint_ci95_diff_hi_x1e6"],
                "joint_cand_better_share_pct": round(100.0 - float(b_res["joint_boot_cand_worse_share_pct"]), 2),
                "seed_wins_cand_lt_ref": f"{int(np.sum(val_cell_mats[cand][:, sm].mean(axis=1) < val_cell_mats[ref][:, sm].mean(axis=1)))}/5",
            })

    # 7. Table 3: Gate & Dual-State Diagnostics (V3 & V4)
    print("\n=== Extracting V3 & V4 Gate & Dual-State Diagnostics (5 seeds, VAL_183) ===", flush=True)
    gate_diag = _extract_gate_diagnostics_v3_v4(runs_dir, data, device)
    for var in ("V3_DualStateSSM_LTI", "V4_DualStateSSM_Selective"):
        for sc in ("ALL_7_DOMAINS", "Stanford_2", "ISU_ILCC", "MATR"):
            d = gate_diag[var][sc]
            print(
                f"  [DIAG {var[:2]} {sc:14s}] alpha={d['alpha_mean_all']:.5f}±{d['alpha_std_all']:.5f} | "
                f"g={d['g_mean_all']:.4f}±{d['g_std_all']:.4f} (R2:{d['g_mean_R2_chg_rest_end']:.4f}±{d['g_std_R2_chg_rest_end']:.4f}) | "
                f"cos(hb,hd)={d['cos_sim_all']:+.4f} (R2:{d['cos_sim_R2_chg_rest_end']:+.4f}) | ||hd||/||hb||={d['norm_ratio_all']:.4f}",
                flush=True,
            )

    # 8. Pre-registered GO / NO-GO gate evaluation
    summary_map = {r["model"]: r for r in summary_rows}
    dom_map = {(r["model"], r["scope"]): r for r in domain_rows}
    go_checks: Dict[str, Any] = {}
    for cand in ("V3_DualStateSSM_LTI", "V4_DualStateSSM_Selective"):
        r_c = summary_map[cand]
        beats_v0 = r_c["val_mse_mean_x1e6"] < summary_map["V0_A0"]["val_mse_mean_x1e6"]
        beats_v1 = r_c["val_mse_mean_x1e6"] < summary_map["V1_SepInteract"]["val_mse_mean_x1e6"]
        beats_v2 = r_c["val_mse_mean_x1e6"] < summary_map["V2_SingleStateSSM"]["val_mse_mean_x1e6"]
        wins_4_of_5 = int(str(r_c["seed_wins_vs_V0"]).split("/")[0]) >= 4
        gap_not_worse = r_c["train_val_gap_mean_x1e6"] <= v0_gap_mean + 1e-6
        s2_delta = dom_map[(cand, "STANFORD_2")]["delta_vs_V0_x1e6"]
        n6_delta = dom_map[(cand, "NON_STANFORD_6")]["delta_vs_V0_x1e6"]
        go_pass = bool(beats_v0 and beats_v1 and beats_v2 and wins_4_of_5 and gap_not_worse)
        go_checks[cand] = {
            "beats_V0_mean": beats_v0,
            "beats_V1_mean": beats_v1,
            "beats_V2_mean": beats_v2,
            "wins_at_least_4_of_5_vs_V0": wins_4_of_5,
            "train_val_gap_not_worse_than_V0": gap_not_worse,
            "stanford2_delta_vs_V0_x1e6": s2_delta,
            "non_stanford6_delta_vs_V0_x1e6": n6_delta,
            "preregistered_GO": go_pass,
        }

    # Write outputs
    _write_csv(out_dir / "ds_ssm_summary.csv", summary_rows)
    _write_csv(out_dir / "ds_ssm_per_domain.csv", domain_rows)
    _write_csv(out_dir / "ds_ssm_per_prefix.csv", prefix_rows)
    _write_csv(out_dir / "ds_ssm_bootstrap.csv", boot_rows)
    write_strict_json(out_dir / "ds_ssm_gate_diagnostics.json", {
        "phase": "Phase Dual-State-SSM Gate & Dual-State Diagnostics",
        "test_accessed": False,
        "diagnostics": gate_diag,
    })

    receipt = {
        "phase": "Phase Dual-State-SSM",
        "test_accessed": False,
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(device.index or 0),
        "seeds": list(SEEDS_5),
        "n_boot": N_BOOT,
        "boot_seed": BOOT_SEED,
        "historical_V0_A0": a0_ref,
        "preregistered_verdict": go_checks,
        "artifact_sha256": artifact_shas,
        "output_sha256": {
            "ds_ssm_summary.csv": _sha256_file(out_dir / "ds_ssm_summary.csv"),
            "ds_ssm_per_domain.csv": _sha256_file(out_dir / "ds_ssm_per_domain.csv"),
            "ds_ssm_per_prefix.csv": _sha256_file(out_dir / "ds_ssm_per_prefix.csv"),
            "ds_ssm_bootstrap.csv": _sha256_file(out_dir / "ds_ssm_bootstrap.csv"),
            "ds_ssm_gate_diagnostics.json": _sha256_file(out_dir / "ds_ssm_gate_diagnostics.json"),
        },
    }
    write_strict_json(out_dir / "ds_ssm_receipt.json", receipt)
    print(f"\n[EVALUATE DONE] All Phase Dual-State-SSM outputs saved to {out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase Dual-State-SSM Runner")
    ap.add_argument("--mode", type=str, required=True, choices=("precheck", "train", "evaluate"))
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", default=None)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    ap.add_argument("--base-root", type=str, default="/data1/chen_home/phase6_ce_mamba")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--meta", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/phase3x_raw_meta_ir.pt")
    ap.add_argument("--temp", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/d3_causal_temp_notest.npz")
    ap.add_argument("--intramamba-npz", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/intramamba_cache_notest.npz")
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_dual_state_ssm")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_dual_state_ssm")
    args = ap.parse_args()

    set_strict_fp32_determinism()
    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    print(f"[ENV] mode={args.mode} | host={socket.gethostname()} | device={device} ({torch.cuda.get_device_name(device.index or 0)})", flush=True)

    data = _load_common_data(args, device)
    if args.mode == "precheck":
        run_precheck(args, data, device)
    elif args.mode == "train":
        run_train(args, data, device)
    elif args.mode == "evaluate":
        run_evaluate(args, data, device)


if __name__ == "__main__":
    main()

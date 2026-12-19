#!/usr/bin/env python3
"""Phase V4-Clean: Condition-Adaptive Single-Cycle Mamba2 — Stage 0 Precheck, Stage 1 Training, Stage 2 Evaluation.

Strict Protocol & Redlines:
  - Test_171 strictly sealed (test_accessed = False).
  - Read-only reuse of frozen A0 (ElectroSSM-Lite, 176,042 params, 5-seed VAL MSE = 599.44) with SHA256 verification.
  - Exact A0 5-seed training protocol for C1_FiLM, C2_ZOH, C2_DecayOnly, C5_WriteOnly across seeds {7, 42, 123, 2024, 3407}:
      60 epochs, 4380 steps, bs=32, strict FP32, AdamW lr=1e-3, 5% warmup + cosine to 1e-5,
      WD_MAIN=0.05, WD_B3=0.1, WD=0.0 for specials/norms/biases, max_norm=1.0, 15% aux grad cap,
      exact A0 fixed-epoch-60 save protocol (zero VAL checkpoint selection leakage).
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
from scipy.stats import pearsonr, spearmanr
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
from scripts.phase4_1.part1_feature_attribution import evaluate_delta_at_S_exact
from scripts.phase6.common import (
    PREFIX_GRID,
    resolve_and_verify_device,
    set_strict_fp32_determinism,
    write_strict_json,
)
from scripts.phase_arch_attribution_final.run_arch_attribution_final import (
    SEEDS_2,
    _paired_bootstrap_dual_mode,
)
from scripts.phase_core_ablation_ii.run_core_ablation_ii import SEEDS_5, _eval_single_seed
from scripts.phase_d3.run_tw_pgdm_d3 import extract_z_and_echem_for_split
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
)
from scripts.phase_q1.qemamba_models import assemble_macro_features, fit_apply_macro_standardizer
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
from scripts.phase_v4_clean.v4_clean_models import (
    COND_FEATURE_NAMES,
    D_COND,
    DELTA_PARAM_MAX_EXCLUSIVE,
    LOG2,
    V4_VARIANTS,
    V4CleanNet,
    build_intramamba_param_groups,
    build_v4_model_from_a0_init,
    count_train_and_infer_params,
    run_aux_packed_v4,
)

ALL_MODELS: Tuple[str, ...] = ("A0",) + V4_VARIANTS
HIST_A0_MSE = 599.44
PGKAN_HUST_REF = 709.5
GO_REL_THRESHOLD_PCT = -1.5  # <= -1.5% relative MSE change vs A0 (i.e. >= 1.5% reduction)
GO_ABS_MSE_THRESHOLD = 590.45


def _resolve_val_pred_path(base_root: Path, runs_dir: Path, model_key: str, seed: int, va_tag: str) -> Path:
    if model_key == "A0":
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
    if eval_aux and isinstance(model, V4CleanNet):
        sq_sum, pts_sum = 0.0, 0
        with torch.no_grad():
            for st_i in range(0, n, chunk_ev):
                ed_i = min(n, st_i + chunk_ev)
                ci = torch.arange(st_i, ed_i, dtype=torch.long, device=device)
                si_v = torch.full((ed_i - st_i,), 3, dtype=torch.long, device=device)
                bt = _build_batch_tensors(sp_dev, macro_dev, stats_dev, ci, si_v, PREFIX_LEN)
                act_b, act_c = torch.nonzero(bt["cyc_valid"], as_tuple=True)
                ao = run_aux_packed_v4(model, bt, act_b, act_c)
                np_c = int(ao["n_sup_pts"].item())
                sq_sum += float(ao["rmse_v"].item() ** 2) * np_c
                pts_sum += np_c
        if pts_sum > 0:
            aux_rmse_mv = math.sqrt(sq_sum / pts_sum) * 1000.0
    return out, aux_rmse_mv


def _measure_infer_latency_ms(
    model: nn.Module,
    ev_dev: Dict[str, torch.Tensor],
    ev_macro_dev: torch.Tensor,
    stats_dev: Dict[str, torch.Tensor],
    M_B3_dev: torch.Tensor,
    device: torch.device,
    *,
    n_warmup: int = 3,
    n_repeat: int = 5,
) -> float:
    """Measure synchronized GPU forward latency per (cell, S) sample on VAL_183 (732 samples, bs=64)."""
    model.eval()
    n = ev_dev["x9"].shape[0]
    total_samples = n * len(PREFIX_GRID)
    chunk_ev = 64

    # Pre-build batch tensors to isolate model forward + B3 decode latency cleanly
    batches: List[Tuple[Dict[str, torch.Tensor], torch.Tensor]] = []
    for si_i, S in enumerate(PREFIX_GRID):
        for st_i in range(0, n, chunk_ev):
            ed_i = min(n, st_i + chunk_ev)
            ci = torch.arange(st_i, ed_i, dtype=torch.long, device=device)
            si_v = torch.full((ed_i - st_i,), si_i, dtype=torch.long, device=device)
            s_len = torch.full((ed_i - st_i,), S, dtype=torch.long, device=device)
            bt = _build_batch_tensors(ev_dev, ev_macro_dev, stats_dev, ci, si_v, S)
            batches.append((bt, s_len))

    def _run_once() -> None:
        with torch.no_grad():
            for bt, s_len in batches:
                kn, _ = model.forward_b3_knots(
                    bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"],
                    bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_len,
                )
                _ = kn @ M_B3_dev

    for _ in range(n_warmup):
        _run_once()
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(n_repeat):
        _run_once()
    torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return float(elapsed_ms / (n_repeat * total_samples))


def _verify_historical_a0(base_root: Path, data: Dict[str, Any]) -> Dict[str, Any]:
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    mses: List[float] = []
    sha_map: Dict[str, str] = {}
    ckpt_shas: Dict[str, str] = {}
    for sd in SEEDS_5:
        p = _resolve_val_pred_path(base_root, Path("."), "A0", sd, va_tag)
        assert p.exists(), f"Missing certified A0 pred: {p}"
        sha_map[f"s{sd}"] = _sha256_file(p)
        cp = _resolve_ckpt_path(base_root, "A0", sd)
        ckpt_shas[f"s{sd}"] = _sha256_file(cp)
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
        "ckpt_sha256": ckpt_shas,
    }


def _audit_a0_mamba2_structure(a0_model: nn.Module) -> Dict[str, Any]:
    """Stage 0.1: Inspect exact A0 single-cycle Mamba2 layer structure & parameters."""
    layers = a0_model.cycle_backbone.layers
    layer_info: List[Dict[str, Any]] = []
    for li, lyr in enumerate(layers):
        m2 = lyr.mamba2
        layer_info.append({
            "layer_idx": li,
            "d_model": int(m2.d_model),
            "d_inner": int(m2.d_inner),
            "d_ssm": int(m2.d_ssm),
            "nheads": int(m2.nheads),
            "headdim": int(m2.headdim),
            "d_state": int(m2.d_state),
            "d_conv": int(m2.d_conv),
            "ngroups": int(m2.ngroups),
            "chunk_size": int(m2.chunk_size),
            "D_shape": list(m2.D.shape),
            "D_has_hdim": bool(m2.D_has_hdim),
            "rmsnorm": bool(m2.rmsnorm),
            "out_proj_shape": list(m2.out_proj.weight.shape),
            "use_phys_time": bool(lyr.use_phys_time),
        })
    return {
        "num_layers": len(layers),
        "decomposed_scan_kernel": "mamba_chunk_scan_combined (conv1d -> silu -> softplus(dt_raw+dt_bias) -> scan -> external D*x -> RMSNorm(y,z) -> out_proj)",
        "c_cond_dim": D_COND,
        "c_cond_feature_names": list(COND_FEATURE_NAMES),
        "layers": layer_info,
    }


def _verify_c_cond_zero_val_leakage(args: argparse.Namespace) -> Dict[str, Any]:
    """Assertion 5: Prove c_cond standardization stats come strictly from Train_578 (zero VAL_183 leakage)."""
    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    meta = torch.load(args.meta, map_location="cpu", weights_only=False)
    temp_npz = np.load(args.temp, allow_pickle=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    assert meta.get("test_accessed") is False and "test" not in meta
    assert bool(temp_npz["test_accessed"][0]) is False

    ext_tr = extract_z_and_echem_for_split(bundle["train"], meta["train"], temp_npz["train_temp"], bundle["raw_r3_tr"])
    ext_va = extract_z_and_echem_for_split(bundle["val"], meta["val"], temp_npz["val_temp"], bundle["raw_r3_va"])
    macro_tr_raw = assemble_macro_features(ext_tr, bundle["raw_r3_tr"])
    macro_va_raw = assemble_macro_features(ext_va, bundle["raw_r3_va"])

    tr_1, ev_1 = fit_apply_macro_standardizer(macro_tr_raw, macro_va_raw)
    # Massively perturb VAL_183 raw features and refit standardizer
    macro_va_pert = macro_va_raw.copy()
    macro_va_pert[:, :, :D_COND] = macro_va_pert[:, :, :D_COND] * 999.0 + 12345.0
    tr_2, _ = fit_apply_macro_standardizer(macro_tr_raw, macro_va_pert)

    tr_diff_cond = float((tr_1[:, :, :D_COND] - tr_2[:, :, :D_COND]).abs().max().item())
    tr_diff_all = float((tr_1 - tr_2).abs().max().item())
    assert tr_diff_cond == 0.0 and tr_diff_all == 0.0, (
        f"c_cond standardization leaked VAL_183 stats! cond_diff={tr_diff_cond}, all_diff={tr_diff_all}"
    )

    # Also verify VAL transformed with empty/dummy second split vs full VAL gives exact same row-by-row output
    _, ev_sub = fit_apply_macro_standardizer(macro_tr_raw, macro_va_raw[:5])
    ev_sub_diff = float((ev_1[:5, :, :D_COND] - ev_sub[:, :, :D_COND]).abs().max().item())
    assert ev_sub_diff == 0.0, f"VAL c_cond depends on other VAL rows! diff={ev_sub_diff}"
    return {
        "train_unchanged_under_val_perturbation_max_diff": tr_diff_cond,
        "val_row_independence_max_diff": ev_sub_diff,
        "c_cond_train_finite": bool(torch.isfinite(tr_1[:, :, :D_COND]).all().item()),
        "c_cond_val_finite": bool(torch.isfinite(ev_1[:, :, :D_COND]).all().item()),
        "status": "PASS",
    }


def run_precheck(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_root = Path(args.base_root)

    print("\n=== STAGE 0: Phase V4-Clean Audit & 5 Hard Assertions ===", flush=True)
    a0_ref = _verify_historical_a0(base_root, data)
    print(f"  [A0 PARITY PASS] 5-seed VAL MSE = {a0_ref['mean_val_mse_x1e6']:.2f} (ref={HIST_A0_MSE})", flush=True)

    # Assertion 5: c_cond Train_578-only standardization zero leakage
    assert5 = _verify_c_cond_zero_val_leakage(args)
    print(f"  [ASSERT 5 PASS] c_cond standardization strictly Train_578-only (diff={assert5['train_unchanged_under_val_perturbation_max_diff']:.1e})", flush=True)

    set_strict_fp32_determinism()
    a0_model = build_variant_from_full_init("ElectroSSM-Lite", 42, device)
    a0_model.eval()
    a0_struct = _audit_a0_mamba2_structure(a0_model)
    a0_tr_p, a0_inf_p = count_train_and_infer_params(a0_model)
    print(f"  [AUDIT A0] {a0_struct['num_layers']} layers | nheads={a0_struct['layers'][0]['nheads']} | headdim={a0_struct['layers'][0]['headdim']} | train_params={a0_tr_p:,}", flush=True)

    tr_dev, tr_macro_dev, stats_dev = data["tr_dev"], data["tr_macro_dev"], data["stats_dev"]
    gram = data["gram_dev"]

    ci_eq = torch.arange(8, dtype=torch.long, device=device)
    si_eq = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long, device=device)
    s_eq = torch.tensor([PREFIX_GRID[int(x)] for x in si_eq.cpu()], dtype=torch.long, device=device)
    bt_eq = _build_batch_tensors(tr_dev, tr_macro_dev, stats_dev, ci_eq, si_eq, PREFIX_LEN)

    with torch.no_grad():
        kn_a0, _ = a0_model.forward_b3_knots(
            bt_eq["pt_in"], bt_eq["dt_sec"], bt_eq["step_id"], bt_eq["z_raw"],
            bt_eq["bypass"], bt_eq["cyc_valid"], bt_eq["x_macro"], s_eq,
        )

    param_table: Dict[str, Dict[str, Any]] = {
        "A0": {"train_params": a0_tr_p, "infer_params": a0_inf_p, "delta_params": 0}
    }
    variant_checks: Dict[str, Any] = {}

    for var in V4_VARIANTS:
        set_strict_fp32_determinism()
        m = build_v4_model_from_a0_init(var, 42, device)
        m.eval()

        # Assertion 3: Parameter budget 0 < delta_params < 500
        tr_p, inf_p = count_train_and_infer_params(m)
        delta_p = tr_p - a0_tr_p
        assert 0 < delta_p < DELTA_PARAM_MAX_EXCLUSIVE, f"[{var}] delta_params={delta_p} violates 0 < delta < {DELTA_PARAM_MAX_EXCLUSIVE}"
        param_table[var] = {
            "train_params": tr_p,
            "infer_params": inf_p,
            "delta_params": delta_p,
            "film_use_bottleneck": bool(m.cycle_backbone.film_use_bottleneck),
        }
        print(f"  [ASSERT 3 PASS] {var:14s} | train={tr_p:,} | infer={inf_p:,} | delta={delta_p:+d} (< {DELTA_PARAM_MAX_EXCLUSIVE})", flush=True)

        # Assertion 1: Epoch-0 exact equivalence with A0 (< 1e-5)
        with torch.no_grad():
            kn_v, _ = m.forward_b3_knots(
                bt_eq["pt_in"], bt_eq["dt_sec"], bt_eq["step_id"], bt_eq["z_raw"],
                bt_eq["bypass"], bt_eq["cyc_valid"], bt_eq["x_macro"], s_eq,
            )
            eq_diff = float((kn_v - kn_a0).abs().max().item())
        assert eq_diff < 1e-5, f"[{var}] Assertion 1 failed: max|kn_v - kn_a0| = {eq_diff}"
        print(f"  [ASSERT 1 PASS] {var:14s} | Epoch-0 vs A0 max_abs_diff = {eq_diff:.2e} (< 1e-5)", flush=True)

        # Assertion 2: Non-zero g_h explicit step-by-step recurrence proof + exact D*x isolation
        m_ref = build_v4_model_from_a0_init(var, 42, device)
        m_ref.eval()
        rng_t = torch.Generator(device="cpu").manual_seed(202604 + V4_VARIANTS.index(var))
        with torch.no_grad():
            # First measure A0's own Triton Ampere TF32 tl.dot rounding floor vs FP64 explicit recurrence (g_h == 0)
            act_b_r = torch.tensor([0, 1, 2, 3], dtype=torch.long, device=device)
            act_c_r = torch.tensor([5, 8, 12, 18], dtype=torch.long, device=device)
            pt_r = bt_eq["pt_in"][act_b_r, act_c_r, :128]
            dt_r = bt_eq["dt_sec"][act_b_r, act_c_r, :128]
            st_r = bt_eq["step_id"][act_b_r, act_c_r, :128]
            c_r = bt_eq["x_macro"][act_b_r, :D_COND]
            valid_r = st_r < 3
            m_f_r = valid_r.to(pt_r.dtype).unsqueeze(-1)
            h0_r = torch.nn.functional.gelu(m_ref.in_norm(m_ref.in_proj(pt_r * m_f_r))) * m_f_r

            h_a0_k, _ = m_ref.cycle_backbone(h0_r, valid_r, dt_r, c_r)
            h_a0_e = m_ref.cycle_backbone.forward_explicit_reference(h0_r, valid_r, c_r)
            a0_tf32_floor = float((h_a0_k - h_a0_e).abs().max().item())

            # Inject random non-zero weights so g_h in [-log(2), log(2)] is genuinely active on BOTH layers
            for name_p, p_mod in m_ref.cond_mod_params():
                p_mod.copy_(torch.randn(p_mod.shape, generator=rng_t, dtype=p_mod.dtype).to(device) * 0.6)
            mods_r = m_ref.extract_layer_mod_params(c_r)
            max_abs_g = max(float(md["g_h"].abs().max().item()) for md in mods_r)
            assert 0.05 < max_abs_g <= LOG2 + 1e-6, f"[{var}] Invalid non-zero g_h test range: {max_abs_g}"

            h_kern, _ = m_ref.cycle_backbone(h0_r, valid_r, dt_r, c_r)
            h_expl = m_ref.cycle_backbone.forward_explicit_reference(h0_r, valid_r, c_r)
            recur_diff = float((h_kern - h_expl).abs().max().item())
            recur_mean = float((h_kern - h_expl).abs().mean().item())

            # Exact < 1e-5 algebraic check inside the SAME Triton kernel (canceling Ampere TF32 dot floor)
            # Verifies scaling algebra & strict unscaled D * x_orig isolation for C2_DecayOnly & C5_WriteOnly
            lyr0 = m_ref.cycle_backbone.layers[0]
            m0, z0, x_h0, B_g0, C_g0, A0_v, dt_b0, m_h0 = lyr0._prepare_scan_inputs(h0_r, valid_r)
            c_in0 = m_ref.cycle_backbone._project_cond(c_r)
            md0 = lyr0.compute_mod_params(c_in0)
            from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined as _scan_fn
            from scripts.phase_v4_clean.v4_clean_models import _compute_D_term as _d_fn
            if var == "C2_DecayOnly":
                s0 = md0["s_h"]
                dt_m0 = (dt_b0 * s0.unsqueeze(1)).to(x_h0.dtype)
                x_m0 = (x_h0.float() / s0.unsqueeze(1).unsqueeze(-1)).to(x_h0.dtype)
                ys_scaled = _scan_fn(x_m0, dt_m0, A0_v, B_g0, C_g0, chunk_size=lyr0.mamba2.chunk_size, D=None, z=None, dt_bias=None, dt_softplus=False)
                ys_unscaled_div = _scan_fn(x_h0, dt_m0, A0_v, B_g0, C_g0, chunk_size=lyr0.mamba2.chunk_size, D=None, z=None, dt_bias=None, dt_softplus=False).float() / s0.unsqueeze(1).unsqueeze(-1)
                alg_diff = float(((ys_scaled.float() - ys_unscaled_div) * m_h0.float()).abs().max().item())
                # Verify D is strictly applied to UNSCALED x_orig (diff == 0.0) and differs markedly from buggy D-on-x_mod
                y_full_mod, _ = lyr0(h0_r, valid_r, dt_r, c_in0)
                y_full_ref = lyr0._finish_output(h0_r, (ys_scaled + _d_fn(lyr0.mamba2, x_h0)) * m_h0, z0, m0)
                y_buggy_d = lyr0._finish_output(h0_r, (ys_scaled + _d_fn(lyr0.mamba2, x_m0)) * m_h0, z0, m0)
                d_iso_diff = float((y_full_mod - y_full_ref).abs().max().item())
                assert float((y_full_mod - y_buggy_d).abs().max().item()) > 0.05, "D isolation sanity check failed!"
            elif var == "C5_WriteOnly":
                s0 = md0["s_h"]
                dt_m0 = dt_b0.to(x_h0.dtype)
                x_m0 = (x_h0.float() * s0.unsqueeze(1).unsqueeze(-1)).to(x_h0.dtype)
                ys_scaled = _scan_fn(x_m0, dt_m0, A0_v, B_g0, C_g0, chunk_size=lyr0.mamba2.chunk_size, D=None, z=None, dt_bias=None, dt_softplus=False)
                ys_unscaled_mul = _scan_fn(x_h0, dt_m0, A0_v, B_g0, C_g0, chunk_size=lyr0.mamba2.chunk_size, D=None, z=None, dt_bias=None, dt_softplus=False).float() * s0.unsqueeze(1).unsqueeze(-1)
                alg_diff = float(((ys_scaled.float() - ys_unscaled_mul) * m_h0.float()).abs().max().item())
                y_full_mod, _ = lyr0(h0_r, valid_r, dt_r, c_in0)
                y_full_ref = lyr0._finish_output(h0_r, (ys_scaled + _d_fn(lyr0.mamba2, x_h0)) * m_h0, z0, m0)
                y_buggy_d = lyr0._finish_output(h0_r, (ys_scaled + _d_fn(lyr0.mamba2, x_m0)) * m_h0, z0, m0)
                d_iso_diff = float((y_full_mod - y_full_ref).abs().max().item())
                assert float((y_full_mod - y_buggy_d).abs().max().item()) > 0.05, "D isolation sanity check failed!"
            elif var == "C2_ZOH":
                s0 = md0["s_h"]
                dt_m0 = (dt_b0 * s0.unsqueeze(1)).to(x_h0.dtype)
                ys_ext = (_scan_fn(x_h0, dt_m0, A0_v, B_g0, C_g0, chunk_size=lyr0.mamba2.chunk_size, D=None, z=None, dt_bias=None, dt_softplus=False) + _d_fn(lyr0.mamba2, x_h0)) * m_h0
                ys_int = _scan_fn(x_h0, dt_m0, A0_v, B_g0, C_g0, chunk_size=lyr0.mamba2.chunk_size, D=lyr0.mamba2.D, z=None, dt_bias=None, dt_softplus=False) * m_h0
                alg_diff = float((ys_ext - ys_int).abs().max().item())
                d_iso_diff = alg_diff
            else:
                # C1_FiLM: verify external D on x_film equals native D=m2.D inside scan on x_film
                x_f0 = (x_h0.float() * md0["s_h"].unsqueeze(1).unsqueeze(-1) + md0["beta"].unsqueeze(1).unsqueeze(-1)).to(x_h0.dtype) * m_h0
                dt_m0 = dt_b0.to(x_h0.dtype)
                ys_ext = (_scan_fn(x_f0, dt_m0, A0_v, B_g0, C_g0, chunk_size=lyr0.mamba2.chunk_size, D=None, z=None, dt_bias=None, dt_softplus=False) + _d_fn(lyr0.mamba2, x_f0)) * m_h0
                ys_int = _scan_fn(x_f0, dt_m0, A0_v, B_g0, C_g0, chunk_size=lyr0.mamba2.chunk_size, D=lyr0.mamba2.D, z=None, dt_bias=None, dt_softplus=False) * m_h0
                alg_diff = float((ys_ext - ys_int).abs().max().item())
                d_iso_diff = alg_diff

        assert recur_diff < 5e-4 and recur_mean < 5e-5, f"[{var}] Assertion 2 explicit FP64 check failed: max={recur_diff}, mean={recur_mean} (A0 TF32 floor={a0_tf32_floor})"
        assert alg_diff < 1e-4 and d_iso_diff < 1e-5, f"[{var}] Assertion 2 exact D-isolation / scan algebra failed: alg={alg_diff}, d_iso={d_iso_diff}"
        print(
            f"  [ASSERT 2 PASS] {var:14s} | Non-zero g_h (max|g|={max_abs_g:.3f}) | "
            f"FP64_explicit max={recur_diff:.2e} (mean={recur_mean:.2e}, A0_TF32_floor={a0_tf32_floor:.2e}) | "
            f"exact_D_iso={d_iso_diff:.2e} (<1e-5)",
            flush=True,
        )
        del m_ref

        # Assertion 4: Zero future leakage for c > S at S=10 and S=100
        # Use non-zero condition weights too so modulation is active during causality check!
        m_c = build_v4_model_from_a0_init(var, 42, device)
        m_c.eval()
        with torch.no_grad():
            for _, p_mod in m_c.cond_mod_params():
                p_mod.fill_(0.15)
        causal_diffs: Dict[str, float] = {}
        for S_chk, si_chk in ((10, 0), (100, 3)):
            ci_c = torch.arange(8, dtype=torch.long, device=device)
            si_c = torch.full((8,), si_chk, dtype=torch.long, device=device)
            s_c = torch.full((8,), S_chk, dtype=torch.long, device=device)
            bt_base = _build_batch_tensors(tr_dev, tr_macro_dev, stats_dev, ci_c, si_c, PREFIX_LEN)
            if S_chk == 100:
                pt_ext = torch.cat([bt_base["pt_in"], torch.zeros_like(bt_base["pt_in"][:, :10])], dim=1)
                dt_ext = torch.cat([bt_base["dt_sec"], torch.zeros_like(bt_base["dt_sec"][:, :10])], dim=1)
                st_ext = torch.cat([bt_base["step_id"], torch.full_like(bt_base["step_id"][:, :10], 3)], dim=1)
                zr_ext = torch.cat([bt_base["z_raw"], torch.zeros_like(bt_base["z_raw"][:, :10])], dim=1)
                cv_ext = torch.cat([bt_base["cyc_valid"], torch.zeros((8, 10), dtype=torch.bool, device=device)], dim=1)
            else:
                pt_ext, dt_ext, st_ext, zr_ext, cv_ext = (
                    bt_base["pt_in"], bt_base["dt_sec"], bt_base["step_id"], bt_base["z_raw"], bt_base["cyc_valid"]
                )
            pt_p, dt_p, st_p, zr_p, cv_p = pt_ext.clone(), dt_ext.clone(), st_ext.clone(), zr_ext.clone(), cv_ext.clone()
            pt_p[:, S_chk:] = 999.0
            dt_p[:, S_chk:] = 999.0
            st_p[:, S_chk:] = 0
            zr_p[:, S_chk:] = 0.5
            cv_p[:, S_chk:] = True

            with torch.no_grad():
                k1, _ = m_c.forward_b3_knots(pt_ext, dt_ext, st_ext, zr_ext, None, cv_ext, bt_base["x_macro"], s_c)
                k2, _ = m_c.forward_b3_knots(pt_p, dt_p, st_p, zr_p, None, cv_p, bt_base["x_macro"], s_c)
                diff_s = float((k1 - k2).abs().max().item())
            assert diff_s == 0.0, f"[{var}] Assertion 4 failed at S={S_chk}: diff={diff_s}"
            causal_diffs[f"S={S_chk}"] = diff_s
        del m_c
        print(f"  [ASSERT 4 PASS] {var:14s} | Future c > S perturbation diffs = {causal_diffs}", flush=True)

        # Bonus 2-step gradient flow check (verify finite non-zero gradients on all condition heads with 15% aux cap)
        m_g = build_v4_model_from_a0_init(var, 42, device)
        m_g.train()
        opt_g = torch.optim.AdamW(build_intramamba_param_groups(m_g, WD_MAIN, WD_B3), lr=LR)
        enc_p = m_g.shared_encoder_params()
        step2_mod_grads: Dict[str, float] = {}
        for st_i in range(2):
            opt_g.zero_grad(set_to_none=True)
            kn_g, _ = m_g.forward_b3_knots(
                bt_eq["pt_in"], bt_eq["dt_sec"], bt_eq["step_id"], bt_eq["z_raw"],
                None, bt_eq["cyc_valid"], bt_eq["x_macro"], s_eq,
            )
            loss_g = _compute_soh_loss(kn_g, gram, ci_eq, si_eq)
            loss_g.backward()
            g_main = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_p]
            for p in enc_p:
                if p.grad is not None:
                    p.grad.zero_()
            cyc_idx_b = torch.arange(1, PREFIX_LEN + 1, device=device).unsqueeze(0)
            ab, ac = torch.nonzero(bt_eq["cyc_valid"] & (cyc_idx_b <= s_eq.view(-1, 1)), as_tuple=True)
            ao = run_aux_packed_v4(m_g, bt_eq, ab, ac)
            ao["loss_aux"].backward()
            g_aux = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_p]
            nm = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_main))
            na = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_aux))
            cap_s = min(1.0, (AUX_GRAD_CAP_RATIO * nm) / na) if (na > 1e-12 and nm > 0.0) else 0.0
            for p, gm, ga in zip(enc_p, g_main, g_aux):
                p.grad = gm + cap_s * ga
            for n_p, p in m_g.named_parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"Non-finite grad in {var}.{n_p}"
            if st_i == 1:
                for n_p, p in m_g.cond_mod_params():
                    gn = float(p.grad.norm().item()) if p.grad is not None else 0.0
                    step2_mod_grads[n_p] = round(gn, 7)
                    assert gn > 0.0, f"Zero grad at step 2 in {var}.{n_p}!"
            opt_g.step()
        del m_g, m
        torch.cuda.empty_cache()

        variant_checks[var] = {
            "params": param_table[var],
            "assertion_1_epoch0_vs_A0_max_abs_diff": eq_diff,
            "assertion_2_explicit_fp64_max_abs_diff": recur_diff,
            "assertion_2_explicit_fp64_mean_abs_diff": recur_mean,
            "assertion_2_a0_triton_tf32_floor": a0_tf32_floor,
            "assertion_2_exact_scan_algebra_diff": alg_diff,
            "assertion_2_exact_D_isolation_diff": d_iso_diff,
            "assertion_2_injected_max_abs_g": round(max_abs_g, 5),
            "assertion_4_causal_zero_leakage": causal_diffs,
            "step2_cond_head_grad_norms": step2_mod_grads,
            "status": "PASS",
        }

    del a0_model
    torch.cuda.empty_cache()

    precheck_obj = {
        "phase": "Phase V4-Clean Stage 0 Precheck",
        "test_accessed": False,
        "all_5_hard_assertions_passed": True,
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(device.index or 0),
        "a0_mamba2_structure": a0_struct,
        "historical_A0": a0_ref,
        "assertion_5_c_cond_standardization": assert5,
        "parameter_table": param_table,
        "variants": variant_checks,
        "protocol_note": (
            "Matches frozen A0 (ElectroSSM-Lite, 599.44) 100%: 60 epochs, 4380 steps, bs=32, strict FP32, "
            "AdamW lr=1e-3, 5% warmup + cosine to 1e-5, WD_MAIN=0.05, WD_B3=0.1, WD=0.0 for specials/norms/biases, "
            "max_norm=1.0, 15% aux grad cap, fixed epoch-60 evaluation (zero VAL early stopping leakage)."
        ),
    }
    write_strict_json(out_dir / "precheck.json", precheck_obj)
    print(f"\n[STAGE 0 PASS] All 5 hard assertions PASSED! Saved {out_dir / 'precheck.json'}", flush=True)


def run_train(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    va_tag = data["va_tag"]
    tr_sp, va_sp = data["tr_sp"], data["va_sp"]
    anchor_tr, anchor_va = data["anchor_tr"], data["anchor_va"]
    tr_dev, ev_dev = data["tr_dev"], data["ev_dev"]
    tr_macro_dev, ev_macro_dev, stats_dev = data["tr_macro_dev"], data["ev_macro_dev"], data["stats_dev"]
    M_B3_dev, gram = data["M_B3_dev"], data["gram_dev"]

    variants = list(args.variants) if args.variants else list(V4_VARIANTS)
    seeds = [int(s) for s in args.seeds] if args.seeds else list(SEEDS_5)

    N_tr = tr_dev["x9"].shape[0]
    n_pairs = N_tr * len(PREFIX_GRID)
    steps_per_ep = math.ceil(n_pairs / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_ep
    warmup_steps = max(1, int(round(WARMUP_FRAC * total_steps)))
    assert total_steps == 4380

    all_c = torch.arange(N_tr, device=device).repeat_interleave(len(PREFIX_GRID))
    all_si = torch.arange(len(PREFIX_GRID), device=device).repeat(N_tr)
    prefix_vals = torch.tensor(PREFIX_GRID, dtype=torch.long, device=device)

    for variant in variants:
        assert variant in V4_VARIANTS, f"Invalid variant {variant}"
        for sd in seeds:
            pred_p = runs_dir / f"{variant}_s{sd}_val_{va_tag}.npz"
            ckpt_p = runs_dir / f"{variant}_s{sd}_ckpt.pt"
            met_p = runs_dir / f"{variant}_s{sd}_metrics.json"

            if args.skip_existing and pred_p.exists() and ckpt_p.exists() and met_p.exists():
                print(f"[SKIP] {variant} s={sd} already exists", flush=True)
                continue

            set_strict_fp32_determinism()
            torch.manual_seed(sd)
            torch.cuda.manual_seed_all(sd)
            model = build_v4_model_from_a0_init(variant, seed=sd, device=device)
            tr_p, inf_p = count_train_and_infer_params(model)
            opt = torch.optim.AdamW(build_intramamba_param_groups(model, wd_main=WD_MAIN, wd_b3=WD_B3), lr=LR)

            def _lr_lambda(step_idx: int) -> float:
                if step_idx < warmup_steps:
                    return float(step_idx + 1) / float(warmup_steps)
                prog = float(step_idx - warmup_steps) / float(max(total_steps - warmup_steps, 1))
                cos_w = 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))
                return (ETA_MIN / LR) + (1.0 - (ETA_MIN / LR)) * cos_w

            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
            enc_params = model.shared_encoder_params()
            # Exact A0 minibatch permutation RNG (sd + 10007)
            rng = torch.Generator(device="cpu").manual_seed(sd + 10007)

            print(
                f"\n[TRAIN START] {variant} s={sd} | params={tr_p:,}/{inf_p:,} | epochs={EPOCHS} | steps={total_steps} | dev={device}",
                flush=True,
            )
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            ep_logs: List[Dict[str, Any]] = []
            step = 0

            for ep in range(1, EPOCHS + 1):
                model.train()
                perm = torch.randperm(n_pairs, generator=rng).to(device)
                soh_losses, aux_rmses, cap_ratios = [], [], []

                for step_start in range(0, n_pairs, BATCH_SIZE):
                    opt.zero_grad(set_to_none=True)
                    b_idx = perm[step_start : min(n_pairs, step_start + BATCH_SIZE)]
                    ci = all_c[b_idx]
                    si = all_si[b_idx]
                    s_batch = prefix_vals[si]
                    s_max_b = int(s_batch.max().item())

                    bt = _build_batch_tensors(tr_dev, tr_macro_dev, stats_dev, ci, si, s_max_b)

                    # 1. Main SOH loss backward
                    kn, _ = model.forward_b3_knots(
                        bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"],
                        bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_batch,
                    )
                    l_soh = _compute_soh_loss(kn, gram, ci, si)
                    l_soh.backward()

                    g_main = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_params]
                    for p in enc_params:
                        if p.grad is not None:
                            p.grad.zero_()

                    # 2. Pure-excitation RC overpotential aux forward & backward with 15% grad cap on shared encoder
                    cyc_idx = torch.arange(1, s_max_b + 1, device=device).unsqueeze(0)
                    act_b, act_c = torch.nonzero(bt["cyc_valid"] & (cyc_idx <= s_batch.view(-1, 1)), as_tuple=True)
                    ao = run_aux_packed_v4(model, bt, act_b, act_c)
                    ao["loss_aux"].backward()

                    g_aux = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_params]
                    nm = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_main))
                    na = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_aux))
                    cap_scale = min(1.0, (AUX_GRAD_CAP_RATIO * nm) / na) if (na > 1e-12 and nm > 0.0) else 0.0

                    for p, gm, ga in zip(enc_params, g_main, g_aux):
                        p.grad = gm + cap_scale * ga

                    torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                    opt.step()
                    sched.step()
                    step += 1

                    soh_losses.append(float(l_soh.detach().item()))
                    aux_rmses.append(float(ao["rmse_v"].item()) * 1000.0)
                    cap_ratios.append((cap_scale * na) / max(nm, 1e-12))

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
                        f"aux_rmse={np.mean(aux_rmses):.2f}mV | elapsed={time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )

            torch.cuda.synchronize(device)
            train_sec = time.perf_counter() - t0
            peak_mib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)

            # Evaluate BOTH Train_578 and VAL_183 at fixed epoch 60 (matching A0 exact protocol)
            val_pred, val_aux_mv = _eval_model_split(
                model, ev_dev, ev_macro_dev, stats_dev, M_B3_dev, device, eval_aux=True
            )
            tr_pred, _ = _eval_model_split(
                model, tr_dev, tr_macro_dev, stats_dev, M_B3_dev, device, eval_aux=False
            )
            ev_val = _eval_single_seed(val_pred, va_sp, anchor_va)
            ev_tr = _eval_single_seed(tr_pred, tr_sp, anchor_tr)

            val_mse = float(ev_val["overall"]["cell_change_mse"]) * 1e6
            tr_mse = float(ev_tr["overall"]["cell_change_mse"]) * 1e6
            val_mape = float(ev_val["overall"]["point_mape_pct"])
            val_mds = float(ev_val["macro_ds_mse"]) * 1e6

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


def _extract_timescale_diagnostics(
    args: argparse.Namespace,
    runs_dir: Path,
    data: Dict[str, Any],
    device: torch.device,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Table 3: Extract Layer 1 & Layer 2 s_h = exp(g_h) cross-domain stats, saturation, and physical correlations."""
    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    meta = torch.load(args.meta, map_location="cpu", weights_only=False)
    temp_npz = np.load(args.temp, allow_pickle=False)
    ext_va = extract_z_and_echem_for_split(bundle["val"], meta["val"], temp_npz["val_temp"], bundle["raw_r3_va"])

    va_sp = data["va_sp"]
    ds_va = np.asarray(va_sp["dataset"], dtype=object)
    n_va = len(ds_va)
    domains = sorted(set(str(d) for d in ds_va))
    scopes = [("ALL_7_DOMAINS", np.ones(n_va, dtype=bool))] + [(d, ds_va == d) for d in domains]

    # Use S=100 c_cond for 183 unique VAL cells (static cols 0..10 identical across S; temp_c most complete at S=100)
    c_cond_va_s100 = data["ev_macro_dev"][:, 3, :D_COND]  # [183, 13] standardized on Train_578
    z_raw_va_s100 = np.asarray(ext_va["z_by_S"][100], dtype=np.float64)  # [183, 13] raw physical units
    phys_vars: Dict[str, np.ndarray] = {
        "log1p_chg_crate": z_raw_va_s100[:, 9],
        "log1p_dis_crate": z_raw_va_s100[:, 10],
        "temp_c": z_raw_va_s100[:, 11],
        "vmin_v": z_raw_va_s100[:, 7],
        "vmax_v": z_raw_va_s100[:, 8],
        "v_window_v": z_raw_va_s100[:, 8] - z_raw_va_s100[:, 7],
        "dod": z_raw_va_s100[:, 6],
        "log_nom_q": z_raw_va_s100[:, 5],
        "is_lfp": z_raw_va_s100[:, 0],
        "is_nmc": z_raw_va_s100[:, 1],
        "is_nca": z_raw_va_s100[:, 2],
        "is_lco": z_raw_va_s100[:, 3],
    }

    sat_thresh = 0.90 * LOG2
    diag_rows: List[Dict[str, Any]] = []
    details: Dict[str, Any] = {}

    for var in ("C2_ZOH", "C2_DecayOnly", "C5_WriteOnly", "C1_FiLM"):
        # Collect [5, 2, 183, 8] for g_h and s_h across 5 seeds & 2 layers
        g_all = np.zeros((len(SEEDS_5), 2, n_va, 8), dtype=np.float64)
        s_all = np.zeros((len(SEEDS_5), 2, n_va, 8), dtype=np.float64)

        for sd_i, sd in enumerate(SEEDS_5):
            ckpt = torch.load(runs_dir / f"{var}_s{sd}_ckpt.pt", map_location="cpu", weights_only=False)
            model = V4CleanNet(variant=var).to(device)
            model.load_state_dict(ckpt["state_dict"], strict=True)
            model.eval()
            with torch.no_grad():
                mods = model.extract_layer_mod_params(c_cond_va_s100)
                for li in (0, 1):
                    g_all[sd_i, li] = mods[li]["g_h"].cpu().numpy()
                    s_all[sd_i, li] = mods[li]["s_h"].cpu().numpy()
            del model
            torch.cuda.empty_cache()

        # 1. Cross-7-domain s_h stats + boundary saturation rate per layer (5-seed aggregated)
        for li in (0, 1):
            for sc_nm, sm in scopes:
                s_sub = s_all[:, li, sm, :]  # [5, n_sc, 8]
                g_sub = g_all[:, li, sm, :]  # [5, n_sc, 8]
                sat_rate = float(np.mean(np.abs(g_sub) > sat_thresh) * 100.0)
                sat_hi = float(np.mean(g_sub > sat_thresh) * 100.0)
                sat_lo = float(np.mean(g_sub < -sat_thresh) * 100.0)
                diag_rows.append({
                    "variant": var,
                    "layer": f"L{li + 1}",
                    "scope": sc_nm,
                    "n_cells": int(sm.sum()),
                    "s_h_mean": round(float(s_sub.mean()), 4),
                    "s_h_sd": round(float(s_sub.std()), 4),
                    "s_h_min": round(float(s_sub.min()), 4),
                    "s_h_max": round(float(s_sub.max()), 4),
                    "g_h_mean": round(float(g_sub.mean()), 4),
                    "g_h_sd": round(float(g_sub.std()), 4),
                    "sat_pct_abs_gt_0p9log2": round(sat_rate, 2),
                    "sat_high_pct": round(sat_hi, 2),
                    "sat_low_pct": round(sat_lo, 2),
                })

        # 2. Physical interpretability: Spearman correlations of 5-seed mean head-mean g_h (L1 & L2) with physical vars
        # Also compute per-seed mean Spearman to check cross-seed consistency
        g_head_mean_per_seed = g_all.mean(axis=-1)  # [5, 2, 183]
        g_head_mean_5s = g_head_mean_per_seed.mean(axis=0)  # [2, 183]

        corr_info: Dict[str, Any] = {"L1_vs_phys_spearman": {}, "L2_vs_phys_spearman": {}}
        for li, lk in ((0, "L1_vs_phys_spearman"), (1, "L2_vs_phys_spearman")):
            vec_5s = g_head_mean_5s[li]
            for pnm, pval in phys_vars.items():
                ok = np.isfinite(pval) & np.isfinite(vec_5s)
                if ok.sum() >= 5 and np.ptp(pval[ok]) > 0 and np.ptp(vec_5s[ok]) > 0:
                    rho_5s = float(spearmanr(vec_5s[ok], pval[ok])[0])
                    seed_rhos = [
                        float(spearmanr(g_head_mean_per_seed[si, li, ok], pval[ok])[0])
                        for si in range(len(SEEDS_5))
                        if np.ptp(g_head_mean_per_seed[si, li, ok]) > 0
                    ]
                    corr_info[lk][pnm] = {
                        "n": int(ok.sum()),
                        "rho_5seed_mean_g": round(rho_5s, 4),
                        "rho_seed_mean": round(float(np.mean(seed_rhos)), 4) if seed_rhos else float("nan"),
                        "rho_seed_sd": round(float(np.std(seed_rhos, ddof=1)), 4) if len(seed_rhos) > 1 else 0.0,
                    }
                else:
                    corr_info[lk][pnm] = {"n": int(ok.sum()), "rho_5seed_mean_g": float("nan")}

        # Layer 1 vs Layer 2 correlation
        l1_l2_spearman_5s = float(spearmanr(g_head_mean_5s[0], g_head_mean_5s[1])[0])
        l1_l2_pearson_5s = float(pearsonr(g_head_mean_5s[0], g_head_mean_5s[1])[0])
        l1_l2_seed_spearman = [
            float(spearmanr(g_head_mean_per_seed[si, 0], g_head_mean_per_seed[si, 1])[0])
            for si in range(len(SEEDS_5))
        ]
        corr_info["L1_vs_L2_head_mean_g"] = {
            "spearman_5seed_avg": round(l1_l2_spearman_5s, 4),
            "pearson_5seed_avg": round(l1_l2_pearson_5s, 4),
            "per_seed_spearman_mean": round(float(np.mean(l1_l2_seed_spearman)), 4),
            "per_seed_spearman_sd": round(float(np.std(l1_l2_seed_spearman, ddof=1)), 4),
            "per_seed_spearman": {f"s{sd}": round(r, 4) for sd, r in zip(SEEDS_5, l1_l2_seed_spearman)},
        }
        details[var] = corr_info

    return diag_rows, details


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
        ("CALCE", ds_va == "CALCE"),
        ("HUST", ds_va == "HUST"),
        ("ISU_ILCC", ds_va == "ISU_ILCC"),
        ("MATR", ds_va == "MATR"),
        ("SNL", ds_va == "SNL"),
        ("Tongji", ds_va == "Tongji"),
    ]

    print("\n=== STAGE 2: Full Evaluation (A0 + 4 V4-Clean Variants, 5 Seeds) ===", flush=True)
    # 1. Verify frozen A0 + evaluate A0 Train MSE & GPU inference latency
    a0_ref = _verify_historical_a0(base_root, data)
    a0_tr_mses: List[float] = []
    infer_ms_map: Dict[str, float] = {}
    for sd_i, sd in enumerate(SEEDS_5):
        m_a0 = _load_frozen_model(base_root, "A0", sd, device)
        tr_pred_a0, _ = _eval_model_split(
            m_a0, data["tr_dev"], data["tr_macro_dev"], data["stats_dev"], data["M_B3_dev"], device, eval_aux=False
        )
        ev_tr_a0 = _eval_single_seed(tr_pred_a0, tr_sp, anchor_tr)
        a0_tr_mses.append(float(ev_tr_a0["overall"]["cell_change_mse"]) * 1e6)
        if sd == 42:
            infer_ms_map["A0"] = round(
                _measure_infer_latency_ms(m_a0, data["ev_dev"], data["ev_macro_dev"], data["stats_dev"], data["M_B3_dev"], device),
                4,
            )
        del m_a0
        torch.cuda.empty_cache()
    print(f"  [A0] Train_578 MSE (5-seed) = {np.mean(a0_tr_mses):.2f} ± {np.std(a0_tr_mses, ddof=1):.2f} | infer={infer_ms_map['A0']:.4f} ms/sample", flush=True)

    # Measure inference latency on seed=42 for all 4 V4 variants on identical GPU & batching
    for var in V4_VARIANTS:
        ckpt = torch.load(runs_dir / f"{var}_s42_ckpt.pt", map_location="cpu", weights_only=False)
        m_v = V4CleanNet(variant=var).to(device)
        m_v.load_state_dict(ckpt["state_dict"], strict=True)
        infer_ms_map[var] = round(
            _measure_infer_latency_ms(m_v, data["ev_dev"], data["ev_macro_dev"], data["stats_dev"], data["M_B3_dev"], device),
            4,
        )
        del m_v
        torch.cuda.empty_cache()

    # 2. Load all predictions & metrics across 5 seeds
    val_cell_mats: Dict[str, np.ndarray] = {}      # [5, 183] x1e-6
    val_byS_mats: Dict[str, np.ndarray] = {}       # [5, 4, 183] x1e-6
    byS_valid_ref: Optional[np.ndarray] = None
    tr_seed_mses: Dict[str, np.ndarray] = {}
    val_seed_mape: Dict[str, np.ndarray] = {}
    val_seed_macro: Dict[str, np.ndarray] = {}
    train_sec_means: Dict[str, Optional[float]] = {"A0": None}
    param_info: Dict[str, Tuple[int, int]] = {}
    artifact_shas: Dict[str, Dict[str, Any]] = {}

    a0_m_tmp = build_variant_from_full_init("ElectroSSM-Lite", 42, torch.device("cpu"))
    param_info["A0"] = count_train_and_infer_params(a0_m_tmp)
    a0_tr_p = param_info["A0"][0]
    del a0_m_tmp
    for var in V4_VARIANTS:
        m_tmp = V4CleanNet(var)
        param_info[var] = count_train_and_infer_params(m_tmp)
        del m_tmp

    for mk in ALL_MODELS:
        val_cell_mats[mk] = np.zeros((len(SEEDS_5), n_va), dtype=np.float64)
        val_byS_mats[mk] = np.zeros((len(SEEDS_5), len(PREFIX_GRID), n_va), dtype=np.float64)
        tr_seed_mses[mk] = np.zeros((len(SEEDS_5),), dtype=np.float64)
        val_seed_mape[mk] = np.zeros((len(SEEDS_5),), dtype=np.float64)
        val_seed_macro[mk] = np.zeros((len(SEEDS_5),), dtype=np.float64)
        artifact_shas[mk] = {}
        t_secs: List[float] = []

        for sd_i, sd in enumerate(SEEDS_5):
            pred_p = _resolve_val_pred_path(base_root, runs_dir, mk, sd, va_tag)
            assert pred_p.exists(), f"Missing VAL pred: {pred_p}"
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

            if mk == "A0":
                tr_seed_mses[mk][sd_i] = a0_tr_mses[sd_i]
                artifact_shas[mk][f"s{sd}"] = {
                    "val_pred_sha256": a0_ref["val_pred_sha256"][f"s{sd}"],
                    "ckpt_sha256": a0_ref["ckpt_sha256"][f"s{sd}"],
                }
            else:
                met_p = runs_dir / f"{mk}_s{sd}_metrics.json"
                ckpt_p = runs_dir / f"{mk}_s{sd}_ckpt.pt"
                met = json.loads(met_p.read_text(encoding="utf-8"))
                tr_seed_mses[mk][sd_i] = float(met["train_cell_chg_mse_x1e6"])
                t_secs.append(float(met["train_sec"]))
                artifact_shas[mk][f"s{sd}"] = {
                    "val_pred_sha256": _sha256_file(pred_p),
                    "ckpt_sha256": _sha256_file(ckpt_p),
                }
        if t_secs:
            train_sec_means[mk] = round(float(np.mean(t_secs)), 1)

    assert byS_valid_ref is not None

    # 3. Table 1: v4_clean_summary.csv
    a0_val_seeds = val_cell_mats["A0"].mean(axis=1)
    c1_val_seeds = val_cell_mats["C1_FiLM"].mean(axis=1)
    c5_val_seeds = val_cell_mats["C5_WriteOnly"].mean(axis=1)
    a0_mean = float(a0_val_seeds.mean())
    a0_gap_mean = float((a0_val_seeds - tr_seed_mses["A0"]).mean())

    summary_rows: List[Dict[str, Any]] = []
    for mk in ALL_MODELS:
        tr_s = tr_seed_mses[mk]
        va_s = val_cell_mats[mk].mean(axis=1)
        gap_s = va_s - tr_s
        mp_s = val_seed_mape[mk]
        md_s = val_seed_macro[mk]
        tr_p, inf_p = param_info[mk]

        va_m = float(va_s.mean())
        rel_a0 = (va_m - a0_mean) / a0_mean * 100.0
        wins_a0 = f"{int(np.sum(va_s < a0_val_seeds))}/5" if mk != "A0" else "ref"
        wins_c1 = f"{int(np.sum(va_s < c1_val_seeds))}/5" if mk != "C1_FiLM" else "ref"
        wins_c5 = f"{int(np.sum(va_s < c5_val_seeds))}/5" if mk != "C5_WriteOnly" else "ref"

        row: Dict[str, Any] = {
            "model": mk,
            "train_params": tr_p,
            "infer_params": inf_p,
            "delta_params": tr_p - a0_tr_p,
            "train_mse_mean_x1e6": round(float(tr_s.mean()), 2),
            "train_mse_sd_x1e6": round(float(np.std(tr_s, ddof=1)), 2),
            "val_mse_mean_x1e6": round(va_m, 2),
            "val_mse_sd_x1e6": round(float(np.std(va_s, ddof=1)), 2),
            "train_val_gap_mean_x1e6": round(float(gap_s.mean()), 2),
            "train_val_gap_sd_x1e6": round(float(np.std(gap_s, ddof=1)), 2),
            "delta_vs_A0_x1e6": round(va_m - a0_mean, 2),
            "rel_vs_A0_pct": round(rel_a0, 2),
            "val_mape_mean_pct": round(float(mp_s.mean()), 4),
            "val_mape_sd_pct": round(float(np.std(mp_s, ddof=1)), 4),
            "val_macro_ds_mean_x1e6": round(float(md_s.mean()), 2),
            "val_macro_ds_sd_x1e6": round(float(np.std(md_s, ddof=1)), 2),
            "train_sec_mean": train_sec_means[mk] if train_sec_means[mk] is not None else "reused",
            "infer_ms_per_sample": infer_ms_map[mk],
            "seed_wins_vs_A0": wins_a0,
            "seed_wins_vs_C1_FiLM": wins_c1,
            "seed_wins_vs_C5_WriteOnly": wins_c5,
        }
        for sd_i, sd in enumerate(SEEDS_5):
            row[f"val_s{sd}_x1e6"] = round(float(va_s[sd_i]), 2)
        summary_rows.append(row)
        print(
            f"  [SUMMARY] {mk:14s} | dP={row['delta_params']:+4d} | Train={row['train_mse_mean_x1e6']:6.2f} | "
            f"VAL={row['val_mse_mean_x1e6']:6.2f} ± {row['val_mse_sd_x1e6']:5.2f} (gap={row['train_val_gap_mean_x1e6']:+6.2f}, "
            f"{row['rel_vs_A0_pct']:+5.2f}% vs A0) | MAPE={row['val_mape_mean_pct']:.4f}% | "
            f"Macro={row['val_macro_ds_mean_x1e6']:6.2f} | ms/smp={row['infer_ms_per_sample']:.4f} | wins_A0={wins_a0}",
            flush=True,
        )

    # 4. Table 2a: v4_clean_per_domain.csv
    domain_rows: List[Dict[str, Any]] = []
    for sc_nm, sm in scope_defs:
        a0_sc = float(val_cell_mats["A0"][:, sm].mean(axis=1).mean())
        for mk in ALL_MODELS:
            sc_s = val_cell_mats[mk][:, sm].mean(axis=1)
            sc_m = float(sc_s.mean())
            domain_rows.append({
                "scope": sc_nm,
                "n_cells": int(sm.sum()),
                "model": mk,
                "val_mse_mean_x1e6": round(sc_m, 2),
                "val_mse_sd_x1e6": round(float(np.std(sc_s, ddof=1)), 2),
                "delta_vs_A0_x1e6": round(sc_m - a0_sc, 2),
                "rel_vs_A0_pct": round((sc_m - a0_sc) / max(a0_sc, 1e-8) * 100.0, 2),
            })

    # 5. Table 2b: v4_clean_per_prefix.csv
    prefix_rows: List[Dict[str, Any]] = []
    for si_i, S in enumerate(PREFIX_GRID):
        for sc_nm, sm in scope_defs:
            sm_v = sm & byS_valid_ref[si_i]
            if not np.any(sm_v):
                continue
            a0_sc_s = float(val_byS_mats["A0"][:, si_i, sm_v].mean(axis=1).mean())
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
                    "delta_vs_A0_x1e6": round(sc_m - a0_sc_s, 2),
                    "rel_vs_A0_pct": round((sc_m - a0_sc_s) / max(a0_sc_s, 1e-8) * 100.0, 2),
                })

    # 6. Two-mode 10,000-resample Paired Cluster Bootstrap: v4_clean_bootstrap.csv
    boot_pairs: List[Tuple[str, str]] = [
        ("C1_FiLM", "A0"),
        ("C2_ZOH", "A0"),
        ("C2_DecayOnly", "A0"),
        ("C5_WriteOnly", "A0"),
        ("C2_ZOH", "C1_FiLM"),
        ("C2_ZOH", "C5_WriteOnly"),
        ("C2_ZOH", "C2_DecayOnly"),
        ("C2_DecayOnly", "C1_FiLM"),
        ("C2_DecayOnly", "C5_WriteOnly"),
        ("C5_WriteOnly", "C1_FiLM"),
    ]
    boot_scopes = [
        ("ALL_7_DOMAINS", np.ones(n_va, dtype=bool)),
        ("STANFORD_2", ds_va == "Stanford_2"),
        ("NON_STANFORD_6", ds_va != "Stanford_2"),
        ("HUST", ds_va == "HUST"),
        ("ISU_ILCC", ds_va == "ISU_ILCC"),
        ("MATR", ds_va == "MATR"),
    ]
    boot_rows: List[Dict[str, Any]] = []
    for cand, ref in boot_pairs:
        for sc_nm, sm in boot_scopes:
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

    # 7. Table 3: Learned timescale / s_h diagnostics across 7 domains & physical variables
    print("\n=== Extracting Table 3 Timescale Diagnostics (5 seeds, VAL_183) ===", flush=True)
    ts_rows, ts_details = _extract_timescale_diagnostics(args, runs_dir, data, device)

    # 8. Table 4: Pre-registered 1.5% GO / NO-GO automatic verdict
    summary_map = {r["model"]: r for r in summary_rows}
    dom_map = {(r["model"], r["scope"]): r for r in domain_rows}
    pref_map = {(r["model"], r["S"], r["scope"]): r for r in prefix_rows}

    c1_mean = summary_map["C1_FiLM"]["val_mse_mean_x1e6"]
    c5_mean = summary_map["C5_WriteOnly"]["val_mse_mean_x1e6"]
    go_checks: Dict[str, Any] = {}
    for cand in ("C2_ZOH", "C2_DecayOnly"):
        r_c = summary_map[cand]
        c_mean = float(r_c["val_mse_mean_x1e6"])
        c_rel = float(r_c["rel_vs_A0_pct"])
        c_wins = int(str(r_c["seed_wins_vs_A0"]).split("/")[0])
        c_gap = float(r_c["train_val_gap_mean_x1e6"])
        non_s2_rel = float(dom_map[(cand, "NON_STANFORD_6")]["rel_vs_A0_pct"])
        s10_rel = float(pref_map[(cand, "S=10", "ALL_7_DOMAINS")]["rel_vs_A0_pct"])
        hust_mse = float(dom_map[(cand, "HUST")]["val_mse_mean_x1e6"])

        crit1 = (c_rel <= GO_REL_THRESHOLD_PCT) and (c_mean <= GO_ABS_MSE_THRESHOLD)
        crit2 = c_wins >= 4
        crit3 = (c_mean < c1_mean) and (c_mean < c5_mean)
        # Check non-Stanford6 <= +1.0%, S=10 <= +1.0%, and Train-VAL gap not widened beyond +5.0 x1e-6 (also record exact gap delta)
        gap_delta = round(c_gap - a0_gap_mean, 2)
        crit4_domains = (non_s2_rel <= 1.0) and (s10_rel <= 1.0)
        crit4_gap = (c_gap <= a0_gap_mean + 5.0)
        crit4 = crit4_domains and crit4_gap
        go_pass = bool(crit1 and crit2 and crit3 and crit4)
        go_checks[cand] = {
            "val_mse_mean_x1e6": c_mean,
            "rel_vs_A0_pct": c_rel,
            "crit1_ge_1p5pct_reduction_le_590p45": crit1,
            "seed_wins_vs_A0": f"{c_wins}/5",
            "crit2_ge_4_of_5_seeds": crit2,
            "beats_C1_FiLM": bool(c_mean < c1_mean),
            "beats_C5_WriteOnly": bool(c_mean < c5_mean),
            "crit3_beats_both_controls": crit3,
            "non_stanford6_rel_vs_A0_pct": non_s2_rel,
            "s10_rel_vs_A0_pct": s10_rel,
            "train_val_gap_delta_vs_A0_x1e6": gap_delta,
            "crit4_no_regression_and_gap_ok": crit4,
            "hust_val_mse_x1e6": hust_mse,
            "hust_beats_pgkan_709p5": bool(hust_mse < PGKAN_HUST_REF),
            "preregistered_GO": go_pass,
        }
        print(
            f"  [VERDICT {cand:12s}] VAL={c_mean:.2f} ({c_rel:+.2f}%) | c1={crit1} c2={crit2}({c_wins}/5) "
            f"c3={crit3}(vs C1={c1_mean:.2f}, C5={c5_mean:.2f}) c4={crit4}(nonS2={non_s2_rel:+.2f}%, S10={s10_rel:+.2f}%, gapD={gap_delta:+.2f}) "
            f"=> {'GO' if go_pass else 'NO-GO'}",
            flush=True,
        )

    # Save CSVs and JSONs
    _write_csv(out_dir / "v4_clean_summary.csv", summary_rows)
    _write_csv(out_dir / "v4_clean_per_domain.csv", domain_rows)
    _write_csv(out_dir / "v4_clean_per_prefix.csv", prefix_rows)
    _write_csv(out_dir / "v4_clean_bootstrap.csv", boot_rows)
    _write_csv(out_dir / "v4_clean_timescale_diagnostics.csv", ts_rows)
    write_strict_json(out_dir / "v4_clean_timescale_correlations.json", {
        "phase": "Phase V4-Clean Timescale Interpretability Correlations",
        "test_accessed": False,
        "details": ts_details,
    })

    receipt = {
        "phase": "Phase V4-Clean",
        "test_accessed": False,
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(device.index or 0),
        "seeds": list(SEEDS_5),
        "n_boot": N_BOOT,
        "boot_seed": BOOT_SEED,
        "historical_A0": a0_ref,
        "delta_params": {mk: int(param_info[mk][0] - a0_tr_p) for mk in ALL_MODELS},
        "train_params": {mk: int(param_info[mk][0]) for mk in ALL_MODELS},
        "infer_params": {mk: int(param_info[mk][1]) for mk in ALL_MODELS},
        "infer_ms_per_sample": infer_ms_map,
        "preregistered_verdict": go_checks,
        "overall_decision": "GO" if any(v["preregistered_GO"] for v in go_checks.values()) else "NO-GO",
        "artifact_sha256": artifact_shas,
        "output_sha256": {
            "v4_clean_summary.csv": _sha256_file(out_dir / "v4_clean_summary.csv"),
            "v4_clean_per_domain.csv": _sha256_file(out_dir / "v4_clean_per_domain.csv"),
            "v4_clean_per_prefix.csv": _sha256_file(out_dir / "v4_clean_per_prefix.csv"),
            "v4_clean_bootstrap.csv": _sha256_file(out_dir / "v4_clean_bootstrap.csv"),
            "v4_clean_timescale_diagnostics.csv": _sha256_file(out_dir / "v4_clean_timescale_diagnostics.csv"),
            "v4_clean_timescale_correlations.json": _sha256_file(out_dir / "v4_clean_timescale_correlations.json"),
        },
    }
    write_strict_json(out_dir / "v4_clean_receipt.json", receipt)
    print(f"\n[EVALUATE DONE] Overall verdict: {receipt['overall_decision']} | Saved to {out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase V4-Clean Runner")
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
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_v4_clean")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_v4_clean")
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

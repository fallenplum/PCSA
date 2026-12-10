#!/usr/bin/env python3
"""Phase IntraMamba Stage 1.2 (RTX A6000 Hard Gate) + Stage 2 (4-Arm Training) + Stage 3 (Eval & Diagnostics).

Arms (Train_578 -> VAL_183, seed={42, 2024}, 60 epochs, AdamW + WD grouping, B3 36-knot head):
  - A0: Multi-Scale Dilated Causal 1D-CNN (~178k)
  - A1: Native 2-layer official mamba_ssm.Mamba2 (~179k)
  - A2: A1 + Linear Physics-Time ZOH Mamba2 (~179k)
  - A3: A2 + Train-only Zero-Shortcut Pure-Excitation Overpotential Aux (15% encoder grad norm cap) (~184k)
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
import math
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
            raise RuntimeError("lightgbm is not installed in this environment")

    _lgbm_stub.LGBMRegressor = _MissingLGBMRegressor  # type: ignore[attr-defined]
    sys.modules["lightgbm"] = _lgbm_stub

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN, PREFIX_LEN
from scripts.phase6.common import (
    PREFIX_GRID,
    compute_fixed_horizon_metrics,
    compute_ordered_id_sha256,
    resolve_and_verify_device,
    set_strict_fp32_determinism,
    summarize_dataset_equal,
    write_strict_json,
)
from scripts.phase_d3.run_tw_pgdm_d3 import extract_z_and_echem_for_split
from scripts.phase_intramamba.intramamba_models import (
    D_BYPASS,
    D_MACRO,
    D_POINT_CONT,
    D_POINT_IN,
    INTRA_ARMS,
    L_MAX,
    build_intramamba_param_groups,
    make_intramamba_model,
)
from scripts.phase_q1.qemamba_models import assemble_macro_features, fit_apply_macro_standardizer
from scripts.phase_q1.run_phase_q1 import (
    EPOCHS,
    ETA_MIN,
    HIST_ARM_B_VAL_CELL_CHG,
    LR,
    MAX_GRAD_NORM,
    SEEDS,
    WARMUP_FRAC,
    WD_B3,
    WD_MAIN,
    _write_csv,
    evaluate_predictions_full,
    precompute_cell_prefix_gram,
)
from scripts.phaseband_mamba_phase2b.closure_audit import paired_cluster_bootstrap
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

HIST_M0_VAL_CELL_CHG = 0.0007225
AUX_GRAD_CAP_RATIO = 0.15
VRAM_BATCH32_LIMIT_GB = 36.0


def _load_intramamba_cache(npz_path: Path, tr_sha: str, va_sha: str) -> Dict[str, Any]:
    z = np.load(npz_path, allow_pickle=False)
    assert bool(np.asarray(z["test_accessed"]).reshape(-1)[0]) is False
    assert str(np.asarray(z["train_ordered_id_sha256"]).reshape(-1)[0]) == tr_sha
    assert str(np.asarray(z["val_ordered_id_sha256"]).reshape(-1)[0]) == va_sha

    return {
        "x10_med": torch.from_numpy(z["x10_med"].astype(np.float32)),
        "x10_scale": torch.from_numpy(z["x10_scale"].astype(np.float32)),
        "bypass_med": torch.from_numpy(z["bypass_med"].astype(np.float32)),
        "bypass_scale": torch.from_numpy(z["bypass_scale"].astype(np.float32)),
        "global_dt_med_sec": float(np.asarray(z["global_dt_med_sec"]).reshape(-1)[0]),
        "tr": {
            "x9": torch.from_numpy(z["train_x9"]),
            "dt_sec": torch.from_numpy(z["train_dt_sec"]),
            "step_id": torch.from_numpy(z["train_step_id"]),
            "cyc_valid": torch.from_numpy(z["train_cyc_valid"].astype(bool)),
            "u_init_valid": torch.from_numpy(z["train_u_init_valid"].astype(bool)),
            "bypass": torch.from_numpy(z["train_bypass"].astype(np.float32)),
        },
        "ev": {
            "x9": torch.from_numpy(z["val_x9"]),
            "dt_sec": torch.from_numpy(z["val_dt_sec"]),
            "step_id": torch.from_numpy(z["val_step_id"]),
            "cyc_valid": torch.from_numpy(z["val_cyc_valid"].astype(bool)),
            "u_init_valid": torch.from_numpy(z["val_u_init_valid"].astype(bool)),
            "bypass": torch.from_numpy(z["val_bypass"].astype(np.float32)),
        },
    }


def _to_dev_split(sp_dict: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    # Keeps x9 as float16 (~200 MB train, ~65 MB val) on GPU; expanded per batch in float32 cleanly
    return {k: v.to(device, non_blocking=True) for k, v in sp_dict.items()}


def _build_batch_tensors(
    sp_dev: Dict[str, torch.Tensor],
    macro_dev: torch.Tensor,
    stats_dev: Dict[str, torch.Tensor],
    ci: torch.Tensor,
    si: torch.Tensor,
    s_max: int,
    *,
    const_dt_sec: Optional[float] = None,
) -> Dict[str, torch.Tensor]:
    """Slice [B, s_max, L_MAX] batch, compute standardized 14d pt_in & 41d bypass + raw physics targets."""
    x9_raw = sp_dev["x9"][ci, :s_max].float()          # [B, S, L, 9]
    dt_raw = sp_dev["dt_sec"][ci, :s_max].float()      # [B, S, L]
    st = sp_dev["step_id"][ci, :s_max]                 # [B, S, L]
    cyc_v = sp_dev["cyc_valid"][ci, :s_max]            # [B, S]
    u_val = sp_dev["u_init_valid"][ci]                 # [B]
    bp_raw = sp_dev["bypass"][ci, :s_max].float()      # [B, S, 41]

    valid_m = (st < 3)
    if const_dt_sec is not None:
        dt_use = torch.where(valid_m, float(const_dt_sec), 0.0)
    else:
        dt_use = dt_raw

    # Keep input feature log1p(dt_raw/10) unchanged during flat-dt PhysicsTimeZOH sensitivity test
    dt_log = torch.log1p(dt_raw.clamp_min(0.0) / 10.0).unsqueeze(-1)  # [B, S, L, 1]
    x10 = torch.cat([x9_raw, dt_log], dim=-1)                         # [B, S, L, 10]

    med10 = stats_dev["x10_med"].view(1, 1, 1, D_POINT_CONT)
    sc10 = stats_dev["x10_scale"].view(1, 1, 1, D_POINT_CONT)
    x10_st = 5.0 * torch.tanh((x10 - med10) / (5.0 * sc10))
    x10_st = torch.where(valid_m.unsqueeze(-1), x10_st, 0.0)

    oh_chg = (st == 0).float()
    oh_rst = (st == 1).float()
    oh_dis = (st == 2).float()
    eta_flag = (u_val.view(-1, 1, 1) & valid_m).float()
    # Zero eta_k on points without valid U_init
    x10_st_clean = x10_st.clone()
    x10_st_clean[:, :, :, 1] = x10_st[:, :, :, 1] * eta_flag

    pt_in = torch.cat(
        [x10_st_clean, torch.stack([oh_chg, oh_rst, oh_dis, eta_flag], dim=-1)],
        dim=-1,
    )  # [B, S, L, 14]

    med_bp = stats_dev["bypass_med"].view(1, 1, D_BYPASS)
    sc_bp = stats_dev["bypass_scale"].view(1, 1, D_BYPASS)
    bp_st = 5.0 * torch.tanh((bp_raw - med_bp) / (5.0 * sc_bp))
    bp_st = torch.where(cyc_v.unsqueeze(-1), bp_st, 0.0)

    # Raw [i, q1, q2, q3, q4] for A3 linear polarization equation
    iq_raw = torch.cat([x9_raw[:, :, :, 0:1], x9_raw[:, :, :, 5:9]], dim=-1)  # [B, S, L, 5]
    eta_raw = x9_raw[:, :, :, 1]                                              # [B, S, L]
    z_raw = x9_raw[:, :, :, 2]                                                # [B, S, L]

    return {
        "pt_in": pt_in,
        "dt_sec": dt_use,
        "step_id": st,
        "z_raw": z_raw,
        "bypass": bp_st,
        "cyc_valid": cyc_v,
        "x_macro": macro_dev[ci, si],
        "iq_raw": iq_raw,
        "eta_raw": eta_raw,
        "u_valid": u_val,
    }


def _run_aux_packed(model: Any, bt: Dict[str, torch.Tensor], act_b: torch.Tensor, act_c: torch.Tensor) -> Dict[str, torch.Tensor]:
    st_act = bt["step_id"][act_b, act_c]
    max_nv = int((st_act < 3).sum(dim=1).max().item())
    L_trim = min(int(st_act.shape[1]), max(64, ((max_nv + 63) // 64) * 64))
    u_mask = bt["u_valid"][act_b].unsqueeze(1) & (st_act[:, :L_trim] < 3)
    return model.compute_aux_overpotential_loss(
        bt["pt_in"][act_b, act_c, :L_trim],
        bt["dt_sec"][act_b, act_c, :L_trim],
        st_act[:, :L_trim],
        bt["z_raw"][act_b, act_c, :L_trim],
        bt["iq_raw"][act_b, act_c, :L_trim],
        bt["eta_raw"][act_b, act_c, :L_trim],
        u_mask,
    )


def _compute_soh_loss(knots: torch.Tensor, gram: Dict[str, Any], ci: torch.Tensor, si: torch.Tensor) -> torch.Tensor:
    G_b = gram["G"][ci, si]
    r_b = gram["r"][ci, si]
    ysq_b = gram["y_sq"][ci, si]
    npts_b = gram["n_pts"][ci, si]
    quad = (knots.unsqueeze(1) @ G_b @ knots.unsqueeze(2)).squeeze(-1).squeeze(-1)
    lin = -2.0 * torch.sum(knots * r_b, dim=-1)
    return (quad + lin + ysq_b).sum() / npts_b.sum().clamp_min(1.0)


def run_stage1_hard_gates(
    tr_dev: Dict[str, torch.Tensor],
    tr_macro_dev: torch.Tensor,
    stats_dev: Dict[str, torch.Tensor],
    gram: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Run all 4 mandatory RTX A6000 Stage 1.2 hard gate assertions + param spread check."""
    print("\n=== Stage 1.2: GPU Hard Assertions (Extreme dt / Zero-Pad / Prefix Causality / VRAM) ===")
    receipt: Dict[str, Any] = {"arms": {}}

    try:
        # 1) Parameter parity check (180k +/- 5%)
        param_counts = {}
        for arm in INTRA_ARMS:
            m = make_intramamba_model(arm).to(device)
            cnt = sum(p.numel() for p in m.parameters() if p.requires_grad)
            param_counts[arm] = int(cnt)
            assert 171000 <= cnt <= 189000, f"Param count out of 180k+/-5%: {arm}={cnt}"
        receipt["param_counts"] = param_counts
        print(f"  [Gate 1.2.0 PASS] Param counts (target 180k +/-5%): {param_counts}")

        # 2) Assertion 1 & 2: Extreme dt_k={0, 5, 120, 3600} NaN/Inf + Right-Padding Zero Pollution
        rng = torch.Generator(device=device).manual_seed(2026)
        B_syn, L_syn = 6, 128
        nv_syn = torch.tensor([65, 90, 128, 72, 100, 110], device=device)
        pos_grid = torch.arange(L_syn, device=device).unsqueeze(0)
        valid_syn = pos_grid < nv_syn.unsqueeze(1)
        st_syn = torch.where(pos_grid < 40, 0, torch.where(pos_grid < 50, 1, 2)).to(torch.uint8)
        st_syn = torch.where(valid_syn, st_syn, torch.tensor(3, dtype=torch.uint8, device=device))
        z_syn = torch.linspace(0.0, 1.0, L_syn, device=device).unsqueeze(0).expand(B_syn, L_syn).clone()

        pt_syn1 = torch.randn((B_syn, L_syn, D_POINT_IN), device=device) * 0.5
        dt_syn1 = torch.zeros((B_syn, L_syn), device=device)
        # Inject extreme mixed intervals {0, 5, 120, 3600} on valid positions
        ext_choices = torch.tensor([0.0, 5.0, 120.0, 3600.0], device=device)
        dt_rand = ext_choices[torch.randint(0, 4, (B_syn, L_syn), generator=rng, device=device)]
        dt_syn1 = torch.where(valid_syn, dt_rand, 0.0)
        # Mutated right padding
        pt_syn2 = pt_syn1.clone()
        dt_syn2 = dt_syn1.clone()
        pad_mask = ~valid_syn
        pt_syn2[pad_mask] = 999.0 * torch.randn_like(pt_syn2[pad_mask])
        dt_syn2[pad_mask] = 3600.0

        for arm in INTRA_ARMS:
            set_strict_fp32_determinism()
            with isolated_cpu_seed(42):
                m = make_intramamba_model(arm).to(device)
            m.train()
            h1, rf1, _ = m.encode_cycles_packed(pt_syn1, dt_syn1, st_syn, z_syn)
            loss = (h1.sum() + rf1.sum()) * 1e-2
            loss.backward()
            for pname, p in m.named_parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"NaN/Inf grad in {arm}.{pname}!"

            m.eval()
            with torch.no_grad():
                ha, rfa, _ = m.encode_cycles_packed(pt_syn1, dt_syn1, st_syn, z_syn)
                hb, rfb, _ = m.encode_cycles_packed(pt_syn2, dt_syn2, st_syn, z_syn)
                diff_tok = float((ha[valid_syn] - hb[valid_syn]).abs().max().item())
                diff_rf = float((rfa - rfb).abs().max().item())
            assert diff_tok < 1e-5 and diff_rf < 1e-5, f"Right-pad pollution in {arm}: tok={diff_tok}, rf={diff_rf}"
            receipt["arms"][arm] = {"pad_tok_diff": diff_tok, "pad_readout_diff": diff_rf, "grad_finite": True}
            print(f"  [Gate 1.2.1/2 PASS] {arm}: finite extreme-dt grads, max pad diff={diff_tok:.2e} (<1e-5)")

        # 3) Assertion 3: Prefix causality (perturbing c > S for S in {10, 25, 50, 100}) + A3 zero-eta shortcut check
        ci_c = torch.arange(8, device=device)
        si_c = torch.zeros(8, dtype=torch.long, device=device)
        b_orig = _build_batch_tensors(tr_dev, tr_macro_dev, stats_dev, ci_c, si_c, PREFIX_LEN)
        for arm in INTRA_ARMS:
            set_strict_fp32_determinism()
            m = make_intramamba_model(arm).to(device)
            m.eval()
            max_causal_diff = 0.0
            for s_idx, S in enumerate(PREFIX_GRID):
                s_vec = torch.full((8,), S, dtype=torch.long, device=device)
                mac_s = tr_macro_dev[ci_c, s_idx]
                pt_p = b_orig["pt_in"].clone()
                dt_p = b_orig["dt_sec"].clone()
                bp_p = b_orig["bypass"].clone()
                cv_p = b_orig["cyc_valid"].clone()
                if S < PREFIX_LEN:
                    pt_p[:, S:] = 7.77
                    dt_p[:, S:] = 3600.0
                    bp_p[:, S:] = -9.9
                    cv_p[:, S:] = False
                with torch.no_grad():
                    k1, _ = m.forward_b3_knots(b_orig["pt_in"], b_orig["dt_sec"], b_orig["step_id"], b_orig["z_raw"], b_orig["bypass"], b_orig["cyc_valid"], mac_s, s_vec)
                    k2, _ = m.forward_b3_knots(pt_p, dt_p, b_orig["step_id"], b_orig["z_raw"], bp_p, cv_p, mac_s, s_vec)
                    max_causal_diff = max(max_causal_diff, float((k1 - k2).abs().max().item()))
            assert max_causal_diff < 1e-6, f"Causal leakage in {arm}: {max_causal_diff}"
            receipt["arms"][arm]["max_causal_diff"] = max_causal_diff

            if arm == "A3":
                # Verify A3 aux forward completely ignores input eta_k
                bt_10 = {k: (v[:, :10] if v.ndim >= 2 and v.shape[1] == PREFIX_LEN else v) for k, v in b_orig.items()}
                bt_10_pert = dict(bt_10)
                pt_eta_pert = bt_10["pt_in"].clone()
                pt_eta_pert[:, :, :, 1] += 100.0
                bt_10_pert["pt_in"] = pt_eta_pert
                act_b, act_c = torch.nonzero(bt_10["cyc_valid"], as_tuple=True)
                with torch.no_grad():
                    o1 = _run_aux_packed(m, bt_10, act_b, act_c)
                    o2 = _run_aux_packed(m, bt_10_pert, act_b, act_c)
                    eta_shortcut_diff = float((o1["loss_aux"] - o2["loss_aux"]).abs().item())
                assert eta_shortcut_diff == 0.0, f"A3 aux forward leaked input eta_k: {eta_shortcut_diff}"
                receipt["arms"][arm]["aux_eta_shortcut_diff"] = eta_shortcut_diff
            print(f"  [Gate 1.2.3 PASS] {arm}: prefix causal max_diff={max_causal_diff:.2e} (<1e-6)")

        # 4) Assertion 4: Worst-case A3 S=100 packed step VRAM check (B=32 vs B=16+accum2)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        m3 = make_intramamba_model("A3").to(device)
        m3.train()
        ci32 = torch.arange(32, device=device)
        si32 = torch.full((32,), 3, dtype=torch.long, device=device)  # worst-case S=100
        s32 = torch.full((32,), 100, dtype=torch.long, device=device)
        bt = _build_batch_tensors(tr_dev, tr_macro_dev, stats_dev, ci32, si32, 100)
        kn, _ = m3.forward_b3_knots(bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s32)
        _compute_soh_loss(kn, gram, ci32, si32).backward()
        m3.zero_grad(set_to_none=True)
        act_b, act_c = torch.nonzero(bt["cyc_valid"], as_tuple=True)
        ao = _run_aux_packed(m3, bt, act_b, act_c)
        ao["loss_aux"].backward()
        peak_gb_32 = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))
        del m3, bt, kn, ao
        torch.cuda.empty_cache()

        if peak_gb_32 <= VRAM_BATCH32_LIMIT_GB:
            batch_size, grad_accum = 32, 1
        else:
            batch_size, grad_accum = 16, 2
        receipt["worst_case_a3_s100_b32_peak_gb"] = round(peak_gb_32, 3)
        receipt["selected_batch_size"] = batch_size
        receipt["selected_grad_accum"] = grad_accum
        print(f"  [Gate 1.2.4 PASS] Worst-case A3(S=100, B=32) peak VRAM = {peak_gb_32:.3f} GB -> batch_size={batch_size}, grad_accum={grad_accum}")
    except Exception as exc:
        print(f"\nSTAGE1_BLOCKED — STOP: {exc}", flush=True)
        sys.exit(1)

    return receipt


def _eval_split_predictions_and_aux(
    model: nn.Module,
    sp_dev: Dict[str, torch.Tensor],
    macro_dev: torch.Tensor,
    stats_dev: Dict[str, torch.Tensor],
    M_B3_dev: torch.Tensor,
    device: torch.device,
    *,
    const_dt_sec: Optional[float] = None,
    eval_aux: bool = False,
) -> Tuple[np.ndarray, Optional[float]]:
    """Run VAL/Train inference (and optional A3 pure-excitation voltage RMSE at S=100)."""
    model.eval()
    n = sp_dev["x9"].shape[0]
    deltas = np.zeros((n, len(PREFIX_GRID), MAX_TARGET_LEN), dtype=np.float32)
    chunk_ev = 64

    with torch.no_grad():
        for si_i, S in enumerate(PREFIX_GRID):
            for st_i in range(0, n, chunk_ev):
                ed_i = min(n, st_i + chunk_ev)
                ci = torch.arange(st_i, ed_i, dtype=torch.long, device=device)
                si_v = torch.full((ed_i - st_i,), si_i, dtype=torch.long, device=device)
                s_len = torch.full((ed_i - st_i,), S, dtype=torch.long, device=device)
                bt = _build_batch_tensors(sp_dev, macro_dev, stats_dev, ci, si_v, S, const_dt_sec=const_dt_sec)
                kn, _ = model.forward_b3_knots(
                    bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"],
                    bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_len,
                )
                deltas[st_i:ed_i, si_i, :] = (kn @ M_B3_dev).cpu().numpy().astype(np.float32)

    aux_rmse_mv: Optional[float] = None
    if eval_aux and getattr(model, "use_aux", False):
        sq_sum = 0.0
        pts_sum = 0
        with torch.no_grad():
            for st_i in range(0, n, chunk_ev):
                ed_i = min(n, st_i + chunk_ev)
                ci = torch.arange(st_i, ed_i, dtype=torch.long, device=device)
                si_v = torch.full((ed_i - st_i,), 3, dtype=torch.long, device=device)
                bt = _build_batch_tensors(sp_dev, macro_dev, stats_dev, ci, si_v, PREFIX_LEN, const_dt_sec=const_dt_sec)
                act_b, act_c = torch.nonzero(bt["cyc_valid"], as_tuple=True)
                ao = _run_aux_packed(model, bt, act_b, act_c)
                np_c = int(ao["n_sup_pts"].item())
                rv = float(ao["rmse_v"].item())
                if np_c > 0:
                    sq_sum += (rv * rv) * np_c
                    pts_sum += np_c
        if pts_sum > 0:
            aux_rmse_mv = math.sqrt(sq_sum / pts_sum) * 1000.0
    return deltas, aux_rmse_mv


def train_one_run(
    arm: str,
    seed: int,
    *,
    tr_dev: Dict[str, torch.Tensor],
    ev_dev: Dict[str, torch.Tensor],
    tr_macro_dev: torch.Tensor,
    ev_macro_dev: torch.Tensor,
    stats_dev: Dict[str, torch.Tensor],
    global_dt_med_sec: float,
    gram: Dict[str, Any],
    M_B3_dev: torch.Tensor,
    tr_sha: str,
    va_sha: str,
    batch_size: int,
    grad_accum: int,
    runs_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    set_strict_fp32_determinism()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    with isolated_cpu_seed(seed):
        model = make_intramamba_model(arm).to(device)

    param_groups = build_intramamba_param_groups(model, wd_main=WD_MAIN, wd_b3=WD_B3)
    opt = torch.optim.AdamW(param_groups, lr=LR)

    N_tr = tr_dev["x9"].shape[0]
    n_pairs = N_tr * len(PREFIX_GRID)
    eff_bs = batch_size * grad_accum
    steps_per_epoch = math.ceil(n_pairs / eff_bs)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = max(1, int(round(WARMUP_FRAC * total_steps)))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        cos_w = 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))
        min_ratio = ETA_MIN / LR
        return min_ratio + (1.0 - min_ratio) * cos_w

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    all_c = torch.arange(N_tr, device=device).repeat_interleave(len(PREFIX_GRID))
    all_si = torch.arange(len(PREFIX_GRID), device=device).repeat(N_tr)
    prefix_vals = torch.tensor(PREFIX_GRID, dtype=torch.long, device=device)

    enc_params = model.shared_encoder_params() if model.use_aux else []
    rng = torch.Generator(device="cpu").manual_seed(seed + 10007)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    aux_ratios: List[float] = []
    aux_diag_rows: List[Dict[str, Any]] = []
    last_soh_loss = float("nan")
    last_aux_loss = float("nan")

    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(n_pairs, generator=rng).to(device)
        for step_start in range(0, n_pairs, eff_bs):
            opt.zero_grad(set_to_none=True)
            chunk_end = min(n_pairs, step_start + eff_bs)
            n_micro = math.ceil((chunk_end - step_start) / batch_size)

            # Accumulate grads across microbatches cleanly
            g_main_acc: Optional[List[torch.Tensor]] = None
            if model.use_aux:
                g_main_acc = [torch.zeros_like(p) for p in enc_params]

            for m_i in range(n_micro):
                ms = step_start + m_i * batch_size
                me = min(chunk_end, ms + batch_size)
                b_idx = perm[ms:me]
                ci = all_c[b_idx]
                si = all_si[b_idx]
                s_batch = prefix_vals[si]
                s_max_b = int(s_batch.max().item())

                bt = _build_batch_tensors(tr_dev, tr_macro_dev, stats_dev, ci, si, s_max_b)
                kn, _ = model.forward_b3_knots(
                    bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"],
                    bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_batch,
                )
                l_soh = _compute_soh_loss(kn, gram, ci, si) / float(n_micro)
                last_soh_loss = float(l_soh.detach().item() * n_micro)
                l_soh.backward()

                if model.use_aux:
                    assert g_main_acc is not None
                    for idx_p, p in enumerate(enc_params):
                        if p.grad is not None:
                            g_main_acc[idx_p].add_(p.grad.detach())
                            p.grad.zero_()

                    # Sequential Pass 2: pure-excitation forward (eta_k zeroed) & Huber loss
                    cyc_idx = torch.arange(1, s_max_b + 1, device=device).unsqueeze(0)
                    act_b, act_c = torch.nonzero(bt["cyc_valid"] & (cyc_idx <= s_batch.view(-1, 1)), as_tuple=True)
                    ao = _run_aux_packed(model, bt, act_b, act_c)
                    l_aux = ao["loss_aux"] / float(n_micro)
                    last_aux_loss = float(ao["loss_aux"].detach().item())
                    l_aux.backward()

            if model.use_aux:
                assert g_main_acc is not None
                g_aux_raw = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_params]
                norm_main = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_main_acc))
                norm_aux = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_aux_raw))
                if norm_aux > 1e-12 and norm_main > 0.0:
                    cap_scale = min(1.0, (AUX_GRAD_CAP_RATIO * norm_main) / norm_aux)
                else:
                    cap_scale = 0.0
                eff_ratio = (cap_scale * norm_aux) / max(norm_main, 1e-12)
                aux_ratios.append(eff_ratio)
                for p, gm, ga in zip(enc_params, g_main_acc, g_aux_raw):
                    p.grad = gm + cap_scale * ga

            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            opt.step()
            sched.step()

        if model.use_aux and ep in (5, 30, 60):
            _, tr_rmse = _eval_split_predictions_and_aux(
                model, tr_dev, tr_macro_dev, stats_dev, M_B3_dev, device, eval_aux=True
            )
            _, va_rmse = _eval_split_predictions_and_aux(
                model, ev_dev, ev_macro_dev, stats_dev, M_B3_dev, device, eval_aux=True
            )
            r_arr = np.array(aux_ratios, dtype=np.float64)
            aux_diag_rows.append({
                "arm": arm,
                "seed": seed,
                "epoch": ep,
                "train_v_rmse_mv": round(float(tr_rmse or float("nan")), 3),
                "val_v_rmse_mv": round(float(va_rmse or float("nan")), 3),
                "aux_main_grad_ratio_mean": round(float(np.mean(r_arr)), 4),
                "aux_main_grad_ratio_p95": round(float(np.percentile(r_arr, 95)), 4),
                "aux_main_grad_ratio_max": round(float(np.max(r_arr)), 4),
            })
            print(f"    [{arm} s={seed} ep={ep}] tr_vRMSE={tr_rmse:.2f}mV va_vRMSE={va_rmse:.2f}mV aux/main_ratio_mean={np.mean(r_arr):.4f}")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_sec = time.perf_counter() - t0
    peak_mem_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if device.type == "cuda" else 0.0

    # Evaluate VAL_183 main predictions + zero-retrain flat-dt sensitivity for A2/A3
    deltas_val, _ = _eval_split_predictions_and_aux(model, ev_dev, ev_macro_dev, stats_dev, M_B3_dev, device)
    deltas_const_dt: Optional[np.ndarray] = None
    if arm in ("A2", "A3"):
        deltas_const_dt, _ = _eval_split_predictions_and_aux(
            model, ev_dev, ev_macro_dev, stats_dev, M_B3_dev, device, const_dt_sec=global_dt_med_sec
        )

    # Save complete checkpoint & stats
    ckpt_path = runs_dir / f"{arm}_s{seed}_ckpt.pt"
    torch.save({
        "arm": arm,
        "seed": seed,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "x10_med": stats_dev["x10_med"].cpu(),
        "x10_scale": stats_dev["x10_scale"].cpu(),
        "bypass_med": stats_dev["bypass_med"].cpu(),
        "bypass_scale": stats_dev["bypass_scale"].cpu(),
        "global_dt_med_sec": global_dt_med_sec,
        "train_ordered_id_sha256": tr_sha,
        "val_ordered_id_sha256": va_sha,
        "config": {
            "epochs": EPOCHS,
            "steps": total_steps,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "lr": LR,
            "wd_main": WD_MAIN,
            "wd_b3": WD_B3,
            "aux_grad_cap": AUX_GRAD_CAP_RATIO if model.use_aux else 0.0,
        },
    }, ckpt_path)
    save_npz_kwargs: Dict[str, Any] = {"delta_pred": deltas_val}
    if deltas_const_dt is not None:
        save_npz_kwargs["delta_pred_const_dt"] = deltas_const_dt
    np.savez_compressed(runs_dir / f"{arm}_s{seed}_val_{va_sha[:12]}.npz", **save_npz_kwargs)

    return {
        "delta_pred": deltas_val,
        "delta_pred_const_dt": deltas_const_dt,
        "aux_diag_rows": aux_diag_rows,
        "aux_ratios": aux_ratios,
        "train_sec": train_sec,
        "peak_mem_mb": peak_mem_mb,
        "total_steps": total_steps,
        "final_soh_loss": last_soh_loss,
        "final_aux_loss": last_aux_loss,
        "param_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


def _load_m0_preds(phy_mamba_runs_dir: Path, va_sha: str) -> Dict[int, np.ndarray]:
    tag = va_sha[:12]
    out: Dict[int, np.ndarray] = {}
    for sd in SEEDS:
        p = phy_mamba_runs_dir / f"M0_s{sd}_val_{tag}.npz"
        z = np.load(p, allow_pickle=False)
        out[sd] = z["delta_pred"].astype(np.float32)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase IntraMamba: Stage 1.2 Gate + Stage 2 4-Arm Training + Stage 3 Eval")
    ap.add_argument("--bundle", type=str, required=True)
    ap.add_argument("--meta", type=str, required=True)
    ap.add_argument("--temp", type=str, required=True)
    ap.add_argument("--intramamba-npz", type=str, required=True)
    ap.add_argument("--phy-mamba-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_phy_mamba")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_intramamba")
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_intramamba")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--require-gpu", action="store_true", default=True)
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    args = ap.parse_args()

    t_start = time.perf_counter()
    out_dir = Path(args.out_dir)
    runs_dir = Path(args.runs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_and_verify_device(args.device, require_gpu=args.require_gpu, expected_gpu_substr=args.expected_gpu)
    dev_name = torch.cuda.get_device_name(device.index or 0)
    props = torch.cuda.get_device_properties(device.index or 0)
    gpu_uuid = str(getattr(props, "uuid", ""))
    if not gpu_uuid:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[device.index or 0]
        sp = subprocess.run(["nvidia-smi", f"--id={vis}", "--query-gpu=uuid", "--format=csv,noheader"], capture_output=True, text=True, check=False)
        gpu_uuid = sp.stdout.strip()
    hostname = socket.gethostname()
    import mamba_ssm
    m_ver = str(getattr(mamba_ssm, "__version__", ""))
    print(f"[ENV] host={hostname}, gpu={dev_name}, uuid={gpu_uuid}, torch={torch.__version__}, mamba_ssm={m_ver}")

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    meta = torch.load(args.meta, map_location="cpu", weights_only=False)
    temp_npz = np.load(args.temp, allow_pickle=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    assert meta.get("test_accessed") is False and "test" not in meta
    assert bool(temp_npz["test_accessed"][0]) is False
    assert list(bundle["train"]["file_name"]) == list(meta["train"]["file_name"]) == list(temp_npz["train_files"].astype(str))
    assert list(bundle["val"]["file_name"]) == list(meta["val"]["file_name"]) == list(temp_npz["val_files"].astype(str))

    tr_sp, va_sp = bundle["train"], bundle["val"]
    tr_sha = compute_ordered_id_sha256(tr_sp["file_name"])
    va_sha = compute_ordered_id_sha256(va_sp["file_name"])

    cache = _load_intramamba_cache(Path(args.intramamba_npz), tr_sha, va_sha)

    # Assemble & standardize causal macro branch strictly on Train_578
    ext_tr = extract_z_and_echem_for_split(tr_sp, meta["train"], temp_npz["train_temp"], bundle["raw_r3_tr"])
    ext_va = extract_z_and_echem_for_split(va_sp, meta["val"], temp_npz["val_temp"], bundle["raw_r3_va"])
    macro_tr_raw = assemble_macro_features(ext_tr, bundle["raw_r3_tr"])
    macro_va_raw = assemble_macro_features(ext_va, bundle["raw_r3_va"])
    tr_macro_t, ev_macro_t = fit_apply_macro_standardizer(macro_tr_raw, macro_va_raw)

    anchor_tr = np.stack([bundle["raw_r3_tr"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float64)
    anchor_va = np.stack([bundle["raw_r3_va"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float64)

    from scripts.phase3x.x1_decoder_expressiveness import build_b3_interp_matrix_fp64
    M_B3 = build_b3_interp_matrix_fp64()
    M_B3_dev = torch.from_numpy(M_B3.astype(np.float32)).to(device)
    gram_dev = precompute_cell_prefix_gram(bundle, torch.from_numpy(anchor_tr).float(), M_B3_dev, device)

    tr_dev = _to_dev_split(cache["tr"], device)
    ev_dev = _to_dev_split(cache["ev"], device)
    tr_macro_dev = tr_macro_t.to(device)
    ev_macro_dev = ev_macro_t.to(device)
    stats_dev = {
        "x10_med": cache["x10_med"].to(device),
        "x10_scale": cache["x10_scale"].to(device),
        "bypass_med": cache["bypass_med"].to(device),
        "bypass_scale": cache["bypass_scale"].to(device),
    }

    gate_receipt = run_stage1_hard_gates(tr_dev, tr_macro_dev, stats_dev, gram_dev, device)
    batch_size = int(gate_receipt["selected_batch_size"])
    grad_accum = int(gate_receipt["selected_grad_accum"])

    prov_obj = {
        "phase": "IntraMamba",
        "hostname": hostname,
        "gpu_name": dev_name,
        "gpu_uuid": gpu_uuid,
        "mamba_ssm_version": m_ver,
        "train_ordered_id_sha256": tr_sha,
        "val_ordered_id_sha256": va_sha,
        "test_accessed": False,
        "stage1_2_gate": gate_receipt,
    }
    write_strict_json(out_dir / "intramamba_gate_provenance.json", prov_obj)

    # =========================================================================
    # Stage 2: Train A0..A3 x 2 Seeds = 8 Controlled Runs
    # =========================================================================
    print("\n=== Stage 2: 4-Arm Controlled Ablation Training (8 Runs on RTX A6000) ===")
    val_preds: Dict[str, Dict[int, np.ndarray]] = {arm: {} for arm in INTRA_ARMS}
    const_dt_preds: Dict[str, Dict[int, np.ndarray]] = {"A2": {}, "A3": {}}
    run_meta_rows: List[Dict[str, Any]] = []
    aux_diag_all: List[Dict[str, Any]] = []

    for arm in INTRA_ARMS:
        for sd in SEEDS:
            print(f"\n  [Train] {arm} seed={sd} (batch={batch_size}x{grad_accum})...")
            res = train_one_run(
                arm, sd,
                tr_dev=tr_dev, ev_dev=ev_dev,
                tr_macro_dev=tr_macro_dev, ev_macro_dev=ev_macro_dev,
                stats_dev=stats_dev, global_dt_med_sec=cache["global_dt_med_sec"],
                gram=gram_dev, M_B3_dev=M_B3_dev,
                tr_sha=tr_sha, va_sha=va_sha,
                batch_size=batch_size, grad_accum=grad_accum,
                runs_dir=runs_dir, device=device,
            )
            val_preds[arm][sd] = res["delta_pred"]
            if res["delta_pred_const_dt"] is not None:
                const_dt_preds[arm][sd] = res["delta_pred_const_dt"]
            aux_diag_all.extend(res["aux_diag_rows"])
            run_meta_rows.append({
                "arm": arm,
                "seed": sd,
                "param_count": res["param_count"],
                "train_sec": round(res["train_sec"], 2),
                "peak_mem_mb": round(res["peak_mem_mb"], 1),
                "total_steps": res["total_steps"],
                "final_soh_loss": round(res["final_soh_loss"], 7),
                "final_aux_loss": round(res["final_aux_loss"], 5) if math.isfinite(res["final_aux_loss"]) else "",
            })
            print(
                f"  [Done ] {arm} s={sd}: params={res['param_count']} time={res['train_sec']:.1f}s "
                f"peakVRAM={res['peak_mem_mb']:.1f}MB final_soh={res['final_soh_loss']:.6f}"
            )

    _write_csv(out_dir / "intramamba_aux_diagnostics.csv", aux_diag_all)
    _write_csv(out_dir / "intramamba_run_meta.csv", run_meta_rows)

    # =========================================================================
    # Stage 3: Full Evaluation, Paired Bootstrap, Horizons & Flat-dt Sensitivity
    # =========================================================================
    print("\n=== Stage 3: Full Evaluation & Mechanism Diagnostics (VAL_183) ===")
    evals_val: Dict[str, Dict[str, Any]] = {}
    for arm in INTRA_ARMS:
        evals_val[arm] = evaluate_predictions_full(val_preds[arm], va_sp, anchor_va)
    m0_preds = _load_m0_preds(Path(args.phy_mamba_runs_dir), va_sha)
    evals_val["M0"] = evaluate_predictions_full(m0_preds, va_sp, anchor_va)

    summary_rows: List[Dict[str, Any]] = []
    meta_by_arm = {arm: [r for r in run_meta_rows if r["arm"] == arm] for arm in INTRA_ARMS}
    for arm in ("A0", "A1", "A2", "A3", "M0"):
        ev = evals_val[arm]
        pm = ev["pooled_mean"]["overall"]
        mm = ev["mae_mean"]
        mds = summarize_dataset_equal(ev["pooled_mean"])
        p_cnt = meta_by_arm[arm][0]["param_count"] if arm in meta_by_arm else 147574
        t_mean = float(np.mean([r["train_sec"] for r in meta_by_arm[arm]])) if arm in meta_by_arm else float("nan")
        vram_max = float(np.max([r["peak_mem_mb"] for r in meta_by_arm[arm]])) if arm in meta_by_arm else float("nan")

        summary_rows.append({
            "arm": arm,
            "S": "ALL_S",
            "params": p_cnt,
            "cell_change_mse": round(pm["cell_change_mse"], 7),
            "point_change_mse": round(pm["point_change_mse"], 7),
            "point_total_mse": round(pm["point_total_mse"], 7),
            "cell_mape_pct": round(pm["cell_mape_pct"], 4),
            "point_mape_pct": round(pm["point_mape_pct"], 4),
            "cell_mae": round(mm["cell_mae"], 5),
            "point_mae": round(mm["point_mae"], 5),
            "macro_ds_cell_change_mse": round(mds["macro_ds_cell_chg_mse"], 7),
            "macro_ds_point_mape_pct": round(mds["macro_ds_point_mape_pct"], 4),
            "seed42_cell_chg_mse": round(ev["pooled_by_seed"][42]["overall"]["cell_change_mse"], 7),
            "seed2024_cell_chg_mse": round(ev["pooled_by_seed"][2024]["overall"]["cell_change_mse"], 7),
            "mean_train_sec": round(t_mean, 1) if math.isfinite(t_mean) else "",
            "peak_mem_mb": round(vram_max, 1) if math.isfinite(vram_max) else "",
        })
        for S in PREFIX_GRID:
            ovS = ev["by_S_mean"][S]["overall"]
            mS = ev["mae_by_S_mean"][S]
            summary_rows.append({
                "arm": arm,
                "S": f"S={S}",
                "params": p_cnt,
                "cell_change_mse": round(ovS["cell_change_mse"], 7),
                "point_change_mse": round(ovS["point_change_mse"], 7),
                "point_total_mse": round(ovS["point_total_mse"], 7),
                "cell_mape_pct": round(ovS["cell_mape_pct"], 4),
                "point_mape_pct": round(ovS["point_mape_pct"], 4),
                "cell_mae": round(mS["cell_mae"], 5),
                "point_mae": round(mS["point_mae"], 5),
                "macro_ds_cell_change_mse": "",
                "macro_ds_point_mape_pct": "",
                "seed42_cell_chg_mse": round(ev["evals_by_seed"][42][S]["overall"]["cell_change_mse"], 7),
                "seed2024_cell_chg_mse": round(ev["evals_by_seed"][2024][S]["overall"]["cell_change_mse"], 7),
                "mean_train_sec": "",
                "peak_mem_mb": "",
            })
    _write_csv(out_dir / "intramamba_summary.csv", summary_rows)

    # Paired Cluster Bootstrap
    best_intra = min(INTRA_ARMS, key=lambda a: evals_val[a]["pooled_mean"]["overall"]["cell_change_mse"])
    ac_va = va_sp["aging_condition_id"].numpy()
    boot_comps = [
        ("A1_vs_A0", "A0", "A1"),
        ("A2_vs_A1", "A1", "A2"),
        ("A3_vs_A2", "A2", "A3"),
        ("A3_vs_A0", "A0", "A3"),
        (f"{best_intra}_vs_M0", "M0", best_intra),
    ]
    boot_rows: List[Dict[str, Any]] = []
    for cname, r_arm, t_arm in boot_comps:
        c_r = evals_val[r_arm]["pooled_mean"]["cell"]
        c_t = evals_val[t_arm]["pooled_mean"]["cell"]
        m_v = c_r["valid_chg"] & c_t["valid_chg"]
        m_a = (c_r["ape_pts"] > 0) & (c_t["ape_pts"] > 0)
        for mname, r_arr, t_arr, wt_arr, mask in (
            ("cell_change_mse", c_r["eq_cell_chg_mse"], c_t["eq_cell_chg_mse"], None, m_v),
            ("point_change_mse", c_r["pt_cell_chg_mse"], c_t["pt_cell_chg_mse"], c_r["n_mdec"], m_v),
            ("point_mape_pct", c_r["pt_cell_mape_pct"], c_t["pt_cell_mape_pct"], c_r["ape_pts"], m_a),
        ):
            wt = None if wt_arr is None else wt_arr[mask]
            b = paired_cluster_bootstrap(r_arr[mask], t_arr[mask], ac_va[mask], weights=wt, n_boot=10000, seed=2026)
            boot_rows.append({
                "comparison": cname,
                "metric": mname,
                "n_cells": b["n_cells"],
                "n_clusters": b["n_clusters"],
                "ref_mean": round(b["a1_mean"], 7),
                "arm_mean": round(b["arm_mean"], 7),
                "paired_diff": round(b["paired_diff_mean"], 7),
                "rel_imp_pct": round(b["rel_imp_pct"], 3),
                "ci95_rel_lo_pct": round(b["rel_ci_95_lo_pct"], 3),
                "ci95_rel_hi_pct": round(b["rel_ci_95_hi_pct"], 3),
                "prob_positive_pct": round(b["prob_positive_pct"], 2),
                "improved_cell_pct": round(b["improved_cell_pct"], 2),
            })
    _write_csv(out_dir / "intramamba_paired_bootstrap.csv", boot_rows)

    # 10-Dataset Breakdown
    by_ds_rows: List[Dict[str, Any]] = []
    for ds in sorted(evals_val["A0"]["pooled_mean"]["by_dataset"].keys()):
        row: Dict[str, Any] = {"dataset": ds, "n_cells": evals_val["A0"]["pooled_mean"]["by_dataset"][ds]["n_cells"]}
        for arm in ("M0", "A0", "A1", "A2", "A3"):
            bd = evals_val[arm]["pooled_mean"]["by_dataset"][ds]
            row[f"{arm}_cell_chg_mse"] = round(bd["cell_change_mse"], 7)
            row[f"{arm}_pt_mape_pct"] = round(bd["point_mape_pct"], 4)
        row["A3_vs_A0_rel_pct"] = round(100.0 * (row["A0_cell_chg_mse"] - row["A3_cell_chg_mse"]) / max(row["A0_cell_chg_mse"], 1e-12), 2)
        row["best_vs_M0_rel_pct"] = round(100.0 * (row["M0_cell_chg_mse"] - row[f"{best_intra}_cell_chg_mse"]) / max(row["M0_cell_chg_mse"], 1e-12), 2)
        by_ds_rows.append(row)
    _write_csv(out_dir / "intramamba_by_dataset.csv", by_ds_rows)

    # Fixed-Horizon Metrics (h=100, 500, 1000, ALL_FUTURE; two-seed average)
    hrz_all: List[Dict[str, Any]] = []
    anchor_va_dict = {S: anchor_va[:, si] for si, S in enumerate(PREFIX_GRID)}
    for arm, pdict in (("M0", m0_preds), ("A0", val_preds["A0"]), ("A1", val_preds["A1"]), ("A2", val_preds["A2"]), ("A3", val_preds["A3"])):
        h42 = compute_fixed_horizon_metrics(va_sp, {S: pdict[42][:, si, :] for si, S in enumerate(PREFIX_GRID)}, anchor_va_dict, arm=arm)
        h24 = compute_fixed_horizon_metrics(va_sp, {S: pdict[2024][:, si, :] for si, S in enumerate(PREFIX_GRID)}, anchor_va_dict, arm=arm)
        for r42, r24 in zip(h42, h24):
            rm = dict(r42)
            for k in ("total_mse", "between_bias_mse", "within_demeaned_mse", "between_share_pct", "max_abs_domain_bias", "within_spearman_macro", "within_spearman_pooled"):
                if math.isfinite(float(r42[k])) and math.isfinite(float(r24[k])):
                    rm[k] = round(0.5 * (float(r42[k]) + float(r24[k])), 7 if "mse" in k else 4)
            hrz_all.append(rm)
    _write_csv(out_dir / "intramamba_horizons.csv", hrz_all)

    # Zero-retraining flat-constant dt_k sensitivity on A2 & A3
    dt_sens_rows: List[Dict[str, Any]] = []
    for arm in ("A2", "A3"):
        ev_orig = evals_val[arm]["pooled_mean"]["overall"]
        ev_flat = evaluate_predictions_full(const_dt_preds[arm], va_sp, anchor_va)
        ov_flat = ev_flat["pooled_mean"]["overall"]
        c_o = evals_val[arm]["pooled_mean"]["cell"]
        c_f = ev_flat["pooled_mean"]["cell"]
        m_v = c_o["valid_chg"] & c_f["valid_chg"]
        b_dt = paired_cluster_bootstrap(c_f["eq_cell_chg_mse"][m_v], c_o["eq_cell_chg_mse"][m_v], ac_va[m_v], n_boot=10000, seed=2026)
        dt_sens_rows.append({
            "arm": arm,
            "const_dt_sec": round(cache["global_dt_med_sec"], 3),
            "orig_cell_chg_mse": round(ev_orig["cell_change_mse"], 7),
            "flat_dt_cell_chg_mse": round(ov_flat["cell_change_mse"], 7),
            "delta_mse_flat_minus_orig": round(ov_flat["cell_change_mse"] - ev_orig["cell_change_mse"], 7),
            "rel_degradation_pct": round(b_dt["rel_imp_pct"], 3),
            "ci95_rel_lo_pct": round(b_dt["rel_ci_95_lo_pct"], 3),
            "ci95_rel_hi_pct": round(b_dt["rel_ci_95_hi_pct"], 3),
            "orig_pt_mape_pct": round(ev_orig["point_mape_pct"], 4),
            "flat_dt_pt_mape_pct": round(ov_flat["point_mape_pct"], 4),
        })
    _write_csv(out_dir / "intramamba_dt_sensitivity.csv", dt_sens_rows)

    tot_sec = time.perf_counter() - t_start
    print("\n=== VAL_183 Overall Summary (2-Seed Mean) ===")
    for r in summary_rows:
        if r["S"] == "ALL_S":
            print(
                f"  {r['arm']:3s} ({r['params']:6d}): CellChg={r['cell_change_mse']:.7f} "
                f"PtChg={r['point_change_mse']:.7f} PtMAPE={r['point_mape_pct']:.4f}% "
                f"CellMAE={r['cell_mae']:.5f} MacroDS={r['macro_ds_cell_change_mse']:.7f}"
            )
    print(f"Completed cleanly in {tot_sec:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()

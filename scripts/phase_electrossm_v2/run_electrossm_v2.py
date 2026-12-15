#!/usr/bin/env python3
"""ElectroSSM v2: Precheck Verification Gates (Section 6) & Controlled Training Runner (Section 7).

Modes:
  - precheck : Runs EVERY mandatory Section 6 verification gate (historical A0/B0 SHA256 + metric
               recomputation + weight replay; B0==A1 parity; B2(zero)==B1 parity; aux-removal parity;
               small-tensor explicit FP64/FP32 vs Triton scan forward/backward alignment incl. dt=0,
               dt=3600s, padding, seg_id resets, short seq, & time-step subdivision invariance;
               raw-record future-voltage perturbation aux leakage test; c>S prefix causality test;
               aux grad reachability to tau_proj & shared scan; WD param-group audit; 2-step save/resume
               parity test) and writes immutable config_and_env_manifest.json + precheck_report.json.
  - train    : Trains one (variant, seed) among B1..B5 x {7, 42, 123, 2024, 3407} with exact
               ElectroSSM-Lite protocol (FP32, bs=32, 60 epochs, 4380 steps, AdamW lr=1e-3,
               5% warmup + cosine to 1e-5, max_grad_norm=1.0, 15% aux grad norm cap on shared encoder
               including tau_proj, final-epoch weights, ZERO VAL early stopping, ZERO Test_171 access).
               Supports --skip-existing and --resume.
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
import platform
import socket
import subprocess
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
    compute_ordered_id_sha256,
    resolve_and_verify_device,
    set_strict_fp32_determinism,
    summarize_dataset_equal,
    write_strict_json,
)
from scripts.phase_core_ablation.core_ablation_models import CoreAblationNet, build_core_ablation_model
from scripts.phase_core_ablation_ii.run_core_ablation_ii import SEEDS_2, SEEDS_5, _eval_single_seed
from scripts.phase_electrossm_lite.electrossm_lite_models import ElectroSSMLiteNet, build_variant_from_full_init
from scripts.phase_electrossm_lite.run_electrossm_lite import (
    BATCH_SIZE,
    _eval_variant_predictions,
    _load_common_data,
    _sha256_file,
)
from scripts.phase_electrossm_v2.build_causal_aux_cache import (
    DRIVING_CHANNEL_MASKED_NEUTRAL_ZERO,
    DRIVING_CHANNEL_WHITELIST,
    HORIZONS_SEC,
    K_WIN,
    L_AUX_MAX,
    TOL_FRAC,
    build_single_aux_window_from_raw,
)
from scripts.phase_electrossm_v2.electrossm_v2_models import (
    TAU0_GEOM_MEAN,
    TAU0_MULTISCALE,
    V2_ALL_VARIANTS,
    V2_SPECS,
    V2_TRAIN_VARIANTS,
    ElectroSSMv2Net,
    HybridPhysMamba2Layer,
    build_v2_model,
    build_v2_param_groups,
    count_v2_params,
)
from scripts.phase_intramamba.intramamba_models import D_POINT_CONT, D_POINT_IN, build_intramamba_param_groups
from scripts.phase_intramamba.run_phase_intramamba import (
    AUX_GRAD_CAP_RATIO,
    _build_batch_tensors,
    _compute_soh_loss,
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
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

AUX_CHUNK_SIZE = 512  # micro-chunk windows for bounded VRAM with mathematically exact mean gradient
AUX_LOSS_WEIGHT = 1.0


def load_aux_cache(aux_npz_path: Path, tr_sha: str, va_sha: str) -> Dict[str, Any]:
    z = np.load(aux_npz_path, allow_pickle=False)
    assert bool(np.asarray(z["test_accessed"]).reshape(-1)[0]) is False
    assert str(np.asarray(z["train_ordered_id_sha256"]).reshape(-1)[0]) == tr_sha
    assert str(np.asarray(z["val_ordered_id_sha256"]).reshape(-1)[0]) == va_sha

    def _sp(pref: str) -> Dict[str, torch.Tensor]:
        return {
            "x9": torch.from_numpy(z[f"{pref}_x9"]),                 # [N, 100, K_WIN, L_AUX, 9] fp16
            "dt_sec": torch.from_numpy(z[f"{pref}_dt_sec"]),         # [N, 100, K_WIN, L_AUX] fp32
            "step_id": torch.from_numpy(z[f"{pref}_step_id"]),       # [N, 100, K_WIN, L_AUX] uint8
            "is_drv": torch.from_numpy(z[f"{pref}_is_drv"].astype(bool)),
            "cut_pos": torch.from_numpy(z[f"{pref}_cut_pos"]),       # [N, 100, K_WIN] uint8
            "win_valid": torch.from_numpy(z[f"{pref}_win_valid"].astype(bool)),  # [N, 100, K_WIN]
            "u_init_valid": torch.from_numpy(z[f"{pref}_u_init_valid"].astype(bool)),  # [N]
            "tgt_pos": torch.from_numpy(z[f"{pref}_tgt_pos"]),       # [N, 100, K_WIN, 3] uint8
            "tgt_valid": torch.from_numpy(z[f"{pref}_tgt_valid"].astype(bool)),
            "tgt_dv": torch.from_numpy(z[f"{pref}_tgt_dv"]),         # [N, 100, K_WIN, 3] fp32
            "tgt_dt": torch.from_numpy(z[f"{pref}_tgt_dt"]),         # [N, 100, K_WIN, 3] fp32
            "tgt_regime": torch.from_numpy(z[f"{pref}_tgt_regime"]), # [N, 100, K_WIN, 3] uint8
        }

    return {
        "tr": _sp("train"),
        "va": _sp("val"),
        "horizons_sec": [float(v) for v in z["horizons_sec"]],
        "tol_frac": float(np.asarray(z["tol_frac"]).reshape(-1)[0]),
        "k_win": int(np.asarray(z["k_win"]).reshape(-1)[0]),
        "l_aux_max": int(np.asarray(z["l_aux_max"]).reshape(-1)[0]),
    }


def build_aux_pt_in_from_raw_tensors(
    x9_raw: torch.Tensor,      # [N_win, L, 9] float32
    dt_raw: torch.Tensor,      # [N_win, L] float32
    st: torch.Tensor,          # [N_win, L] uint8
    is_drv: torch.Tensor,      # [N_win, L] bool (True on driving segment k > t_cut)
    u_val: torch.Tensor,       # [N_win] bool
    stats_dev: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Standardize aux windows with Train_578 stats and STRICTLY zero forbidden channels on driving segment."""
    valid_m = st < 3
    dt_log = torch.log1p(dt_raw.clamp_min(0.0) / 10.0).unsqueeze(-1)
    x10 = torch.cat([x9_raw, dt_log], dim=-1)  # [N_win, L, 10]

    med10 = stats_dev["x10_med"].view(1, 1, D_POINT_CONT)
    sc10 = stats_dev["x10_scale"].view(1, 1, D_POINT_CONT)
    x10_st = 5.0 * torch.tanh((x10 - med10) / (5.0 * sc10))
    x10_st = torch.where(valid_m.unsqueeze(-1), x10_st, 0.0)

    oh_chg = (st == 0).float()
    oh_rst = (st == 1).float()
    oh_dis = (st == 2).float()

    # Prefix voltage visibility: ONLY on valid prefix tokens where u_init is valid (NEVER on is_drv!)
    prefix_v_vis = u_val.view(-1, 1) & valid_m & (~is_drv)
    eta_flag = prefix_v_vis.float()

    # Enforce strict driving-segment neutral 0.0 for ch1 (eta) & ch4 (u_init) & ch13 (eta_obs_flag)
    x10_clean = x10_st.clone()
    x10_clean[:, :, 1] = x10_st[:, :, 1] * eta_flag
    x10_clean[:, :, 4] = x10_st[:, :, 4] * eta_flag

    pt_in = torch.cat(
        [x10_clean, torch.stack([oh_chg, oh_rst, oh_dis, eta_flag], dim=-1)],
        dim=-1,
    )  # [N_win, L, 14]
    return pt_in


def select_batch_aux_windows_deterministic(
    aux_tr: Dict[str, torch.Tensor],
    ci_cpu: torch.Tensor,          # [B] int64 cell indices
    s_batch_cpu: torch.Tensor,     # [B] int64 prefix lengths (10/25/50/100)
    cyc_valid_cpu: torch.Tensor,   # [B, s_max] bool
    seed: int,
    epoch: int,
) -> Optional[Dict[str, torch.Tensor]]:
    """Deterministically pick <=1 valid aux window per active cycle (c<=S) keyed by (seed, epoch, cell, cycle, S).

    Shared identically across B3, B4, B5; uses pure deterministic integer hash (ZERO effect on global RNG).
    """
    B, s_max = cyc_valid_cpu.shape
    cyc_idx = torch.arange(1, s_max + 1, dtype=torch.long).unsqueeze(0)  # [1, s_max]
    causal_m = cyc_valid_cpu & (cyc_idx <= s_batch_cpu.view(B, 1))
    act_b, act_c = torch.nonzero(causal_m, as_tuple=True)
    if act_b.numel() == 0:
        return None

    cells = ci_cpu[act_b]            # [N_act]
    s_vals = s_batch_cpu[act_b]      # [N_act]
    wv = aux_tr["win_valid"][cells, act_c]  # [N_act, K_WIN] bool
    n_avail = wv.sum(dim=-1)         # [N_act]
    keep = n_avail > 0
    if not keep.any():
        return None

    cells = cells[keep]
    cycs = act_c[keep]
    s_vals = s_vals[keep]
    n_av = n_avail[keep]

    # Deterministic integer hash strictly keyed by (seed, epoch, cell_idx, cycle_idx, S)
    h = (
        (int(seed) * 1000003)
        ^ (int(epoch) * 9176)
        ^ (cells.to(torch.int64) * 1315423911)
        ^ (cycs.to(torch.int64) * 2654435761)
        ^ (s_vals.to(torch.int64) * 40503)
    ) & 0x7FFFFFFF
    k_pick = (h % n_av).to(torch.long)

    # Note: valid windows are packed contiguously at slots 0..n_avail-1 in build_causal_aux_cache.py
    return {
        "x9": aux_tr["x9"][cells, cycs, k_pick],
        "dt_sec": aux_tr["dt_sec"][cells, cycs, k_pick],
        "step_id": aux_tr["step_id"][cells, cycs, k_pick],
        "is_drv": aux_tr["is_drv"][cells, cycs, k_pick],
        "u_valid": aux_tr["u_init_valid"][cells],
        "tgt_pos": aux_tr["tgt_pos"][cells, cycs, k_pick],
        "tgt_valid": aux_tr["tgt_valid"][cells, cycs, k_pick],
        "tgt_dv": aux_tr["tgt_dv"][cells, cycs, k_pick],
    }


def run_aux_dyn_step_chunked(
    model: ElectroSSMv2Net,
    win_cpu: Dict[str, torch.Tensor],
    stats_dev: Dict[str, torch.Tensor],
    device: torch.device,
    *,
    do_backward: bool = True,
    loss_weight: float = AUX_LOSS_WEIGHT,
    chunk_size: int = AUX_CHUNK_SIZE,
) -> Dict[str, float]:
    """Compute exact mean L_dyn over all sampled windows (chunked for bounded VRAM, exact gradient)."""
    tgt_valid_all = win_cpu["tgt_valid"]  # [N_w, 3]
    win_ok_all = tgt_valid_all.any(dim=-1)
    n_ok_tot = int(win_ok_all.sum().item())
    if n_ok_tot == 0:
        return {"loss_dyn": 0.0, "rmse_mv": float("nan"), "n_wins": 0}

    idx_ok = torch.nonzero(win_ok_all, as_tuple=True)[0]
    n_tot = int(idx_ok.numel())
    loss_sum = 0.0
    sq_sum = 0.0
    tgt_cnt = 0

    for st_i in range(0, n_tot, chunk_size):
        sl = idx_ok[st_i : min(n_tot, st_i + chunk_size)]
        x9_c = win_cpu["x9"][sl].to(device, dtype=torch.float32, non_blocking=True)
        dt_c = win_cpu["dt_sec"][sl].to(device, dtype=torch.float32, non_blocking=True)
        st_c = win_cpu["step_id"][sl].to(device, non_blocking=True)
        drv_c = win_cpu["is_drv"][sl].to(device, non_blocking=True)
        uv_c = win_cpu["u_valid"][sl].to(device, non_blocking=True)
        tp_c = win_cpu["tgt_pos"][sl].to(device, non_blocking=True)
        tv_c = win_cpu["tgt_valid"][sl].to(device, non_blocking=True)
        dv_c = win_cpu["tgt_dv"][sl].to(device, dtype=torch.float32, non_blocking=True)

        pt_c = build_aux_pt_in_from_raw_tensors(x9_c, dt_c, st_c, drv_c, uv_c, stats_dev)
        out = model.compute_aux_dyn_loss(pt_c, dt_c, st_c, tp_c, tv_c, dv_c)
        n_c = int(out["n_valid_wins"].item())
        scale_c = (float(n_c) / float(n_ok_tot)) * float(loss_weight)
        if do_backward:
            (out["loss_dyn"] * scale_c).backward()
        loss_sum += float(out["loss_dyn"].detach().item()) * float(n_c)
        nt_c = int(out["n_valid_tgts"].item())
        rv_c = float(out["rmse_v"].item())
        sq_sum += (rv_c * rv_c) * nt_c
        tgt_cnt += nt_c

    return {
        "loss_dyn": loss_sum / max(n_ok_tot, 1),
        "rmse_mv": (math.sqrt(sq_sum / max(tgt_cnt, 1)) * 1000.0) if tgt_cnt > 0 else float("nan"),
        "n_wins": n_ok_tot,
    }


def eval_aux_val_rmse_mv(
    model: ElectroSSMv2Net,
    aux_va: Dict[str, torch.Tensor],
    stats_dev: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate fixed VAL_183 aux dynamics windows (overall + per-horizon RMSE in mV)."""
    model.eval()
    wv = aux_va["win_valid"]  # [183, 100, K_WIN]
    c_i, cyc_i, k_i = torch.nonzero(wv, as_tuple=True)
    n_tot = int(c_i.numel())
    sq_h = np.zeros(3, dtype=np.float64)
    cnt_h = np.zeros(3, dtype=np.int64)

    with torch.no_grad():
        for st_i in range(0, n_tot, AUX_CHUNK_SIZE):
            ed_i = min(n_tot, st_i + AUX_CHUNK_SIZE)
            cc, yy, kk = c_i[st_i:ed_i], cyc_i[st_i:ed_i], k_i[st_i:ed_i]
            x9_c = aux_va["x9"][cc, yy, kk].to(device, dtype=torch.float32)
            dt_c = aux_va["dt_sec"][cc, yy, kk].to(device, dtype=torch.float32)
            st_c = aux_va["step_id"][cc, yy, kk].to(device)
            drv_c = aux_va["is_drv"][cc, yy, kk].to(device)
            uv_c = aux_va["u_init_valid"][cc].to(device)
            tp_c = aux_va["tgt_pos"][cc, yy, kk].to(device)
            tv_c = aux_va["tgt_valid"][cc, yy, kk].to(device)
            dv_c = aux_va["tgt_dv"][cc, yy, kk].to(device, dtype=torch.float32)

            pt_c = build_aux_pt_in_from_raw_tensors(x9_c, dt_c, st_c, drv_c, uv_c, stats_dev)
            dv_hat = model.forward_aux_dyn_dv(pt_c, dt_c, st_c, tp_c)
            sq = ((dv_hat - dv_c) ** 2).cpu().numpy()
            tv = tv_c.cpu().numpy()
            for h in range(3):
                m_h = tv[:, h]
                if m_h.any():
                    sq_h[h] += float(sq[m_h, h].sum())
                    cnt_h[h] += int(m_h.sum())

    res = {
        "overall_rmse_mv": round(math.sqrt(float(sq_h.sum()) / max(int(cnt_h.sum()), 1)) * 1000.0, 3),
        "n_windows": n_tot,
    }
    for h, h_sec in enumerate(HORIZONS_SEC):
        res[f"h{int(h_sec)}_rmse_mv"] = round(math.sqrt(float(sq_h[h]) / max(int(cnt_h[h]), 1)) * 1000.0, 3)
    return res


def _explicit_hybrid_layer_forward(
    layer: HybridPhysMamba2Layer,
    x: torch.Tensor,
    valid_mask: torch.Tensor,
    dt_sec: torch.Tensor,
    seg_id: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """FP64 reference explicit recurrence for HybridPhysMamba2Layer (returns h_out, y_scan_flat)."""
    N, L, _ = x.shape
    m = valid_mask.to(x.dtype).unsqueeze(-1)
    u = layer.pre_norm(x) * m
    assert layer.is_hybrid

    zxb = layer.in_proj_zxb(u) * m
    z, xBC = torch.split(zxb, [layer.d_ssm, layer.d_ssm + 2 * layer.ngroups * layer.d_state], dim=-1)
    dt_raw_nat = layer.in_proj_dt_nat(u) * m

    from scripts.phase_electrossm_v2.electrossm_v2_models import _causal_depthwise_conv1d_seg_aware
    xBC_conv = _causal_depthwise_conv1d_seg_aware(xBC * m, layer.conv1d.weight, layer.conv1d.bias, seg_id)
    xBC_act = layer.act(xBC_conv) * m
    x_ssm, B_ssm, C_ssm = torch.split(xBC_act, [layer.d_ssm, layer.d_state, layer.d_state], dim=-1)
    x_h = x_ssm.view(N, L, 8, 16)

    if layer.is_adaptive and layer.tau_proj is not None:
        tau = layer.tau0.view(1, 1, 4) * torch.exp(math.log(2.0) * torch.tanh(layer.tau_proj(u).float()))
    else:
        tau = layer.tau0.view(1, 1, 4).expand(N, L, 4)

    dt_clean = dt_sec.float().clamp_min(0.0).clone()
    dt_clean[:, 0] = 0.0
    if seg_id is not None and L > 1:
        dt_clean[:, 1:] = torch.where(seg_id[:, 1:] != seg_id[:, :-1], 0.0, dt_clean[:, 1:])

    r = (dt_clean.unsqueeze(-1) / tau) * valid_mask.float().unsqueeze(-1)
    dt_nat = F.softplus(dt_raw_nat.float() + layer.dt_bias_nat.float().view(1, 1, 4)) * valid_mask.float().unsqueeze(-1)
    A_nat = -torch.exp(layer.A_log_nat.float())

    H_st = torch.zeros((N, 8, 16, 16), device=x.device, dtype=torch.float64)
    ys = []
    for t in range(L):
        if seg_id is not None and t > 0:
            rst = (seg_id[:, t] != seg_id[:, t - 1]).to(torch.float64).view(N, 1, 1, 1)
            H_st = H_st * (1.0 - rst)
        mt = valid_mask[:, t].to(torch.float64).view(N, 1, 1, 1)
        Bt = B_ssm[:, t, :].to(torch.float64)
        Ct = C_ssm[:, t, :].to(torch.float64)

        rt = r[:, t, :].to(torch.float64)
        a_p = torch.exp(-rt).view(N, 4, 1, 1)
        b_p = (-torch.expm1(-rt)).view(N, 4, 1, 1)
        H_p = a_p * H_st[:, :4] + b_p * (x_h[:, t, :4, :].to(torch.float64).unsqueeze(-1) * Bt.view(N, 1, 1, 16))

        dtn = dt_nat[:, t, :].to(torch.float64)
        a_n = torch.exp(A_nat.to(torch.float64).view(1, 4) * dtn).view(N, 4, 1, 1)
        H_n = a_n * H_st[:, 4:] + dtn.view(N, 4, 1, 1) * (x_h[:, t, 4:, :].to(torch.float64).unsqueeze(-1) * Bt.view(N, 1, 1, 16))

        H_new = torch.cat([H_p, H_n], dim=1)
        H_st = mt * H_new + (1.0 - mt) * H_st
        yt = torch.einsum("bhpn,bn->bhp", H_st, Ct) * mt.squeeze(-1)
        ys.append(yt)

    y_scan = torch.stack(ys, dim=1).to(x.dtype)
    D_term = layer.D.view(1, 1, 8, 1) * x_h
    y_h = (y_scan + D_term) * m.unsqueeze(-1)
    y_flat = y_h.reshape(N, L, 128)
    y_normed = layer.norm(y_flat, z * m) if layer.rmsnorm else y_flat * F.silu(z * m)
    out = layer.out_proj(y_normed) * m
    return (x + out) * m, y_scan.reshape(N, L, 128)


def _resolve_hist_paths(var: str, sd: int, va_tag: str, lite_runs: Path, ca1_runs: Path, ca2_runs: Path) -> Tuple[Path, Path, Path]:
    """Resolve certified historical A0 & B0 (=Core Ablation III A1) artifacts (ZERO modification)."""
    if var == "A0":
        if sd in SEEDS_2:
            return (
                lite_runs / f"ElectroSSM-Lite_s{sd}_val_{va_tag}.npz",
                lite_runs / f"ElectroSSM-Lite_s{sd}_ckpt.pt",
                lite_runs / f"ElectroSSM-Lite_s{sd}_train_log.json",
            )
        return (
            ca2_runs / f"A0_s{sd}_val_{va_tag}.npz",
            ca2_runs / f"A0_s{sd}_ckpt.pt",
            ca2_runs / f"A0_s{sd}_train_log.json",
        )
    elif var == "B0":
        if sd in SEEDS_2:
            return (
                ca1_runs / f"A1_s{sd}_val_{va_tag}.npz",
                ca1_runs / f"A1_s{sd}_ckpt.pt",
                ca1_runs / f"A1_s{sd}_train_log.json",
            )
        return (
            ca2_runs / f"A1_s{sd}_val_{va_tag}.npz",
            ca2_runs / f"A1_s{sd}_ckpt.pt",
            ca2_runs / f"A1_s{sd}_train_log.json",
        )
    raise ValueError(var)


def run_precheck(args: argparse.Namespace, data: Dict[str, Any], aux_cache: Dict[str, Any], device: torch.device) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    tr_dev, ev_dev = data["tr_dev"], data["ev_dev"]
    tr_macro_dev, ev_macro_dev, stats_dev = data["tr_macro_dev"], data["ev_macro_dev"], data["stats_dev"]
    M_B3_dev, gram = data["M_B3_dev"], data["gram_dev"]

    print("\n================ ELECTROSSM V2 PRE-TRAINING VERIFICATION GATES ================", flush=True)
    report: Dict[str, Any] = {"test_accessed": False, "gates": {}}

    # -------------------------------------------------------------------------
    # Gate 1: Verify Historical A0 & B0 (5 seeds SHA256 + recompute + weight replay spot-check)
    # -------------------------------------------------------------------------
    hist_audit: Dict[str, Any] = {}
    for hv in ("A0", "B0"):
        hist_audit[hv] = {"seeds": {}}
        c_mses = []
        for sd in SEEDS_5:
            pp, cp, lp = _resolve_hist_paths(hv, sd, va_tag, Path(args.lite_runs_dir), Path(args.ca1_runs_dir), Path(args.ca2_runs_dir))
            assert pp.exists() and cp.exists(), f"Missing historical {hv} s={sd}: {pp} / {cp}"
            dp = np.load(pp, allow_pickle=False)["delta_pred"].astype(np.float32)
            ev = _eval_single_seed(dp, va_sp, anchor_va)
            cm = float(ev["overall"]["cell_change_mse"])
            c_mses.append(cm)
            entry = {
                "pred_path": str(pp), "pred_sha256": _sha256_file(pp),
                "ckpt_path": str(cp), "ckpt_sha256": _sha256_file(cp),
                "cell_change_mse_x1e6": round(cm * 1e6, 3),
                "point_mape_pct": round(float(ev["overall"]["point_mape_pct"]), 4),
                "macro_ds_mse_x1e6": round(float(ev["macro_ds_mse"]) * 1e6, 3),
            }
            # Weight replay spot-check on seeds 42 and 2024
            if sd in SEEDS_2:
                ckpt = torch.load(cp, map_location="cpu", weights_only=False)
                if hv == "A0":
                    m_rep: nn.Module = ElectroSSMLiteNet("ElectroSSM-Lite").to(device)
                    m_rep.load_state_dict(ckpt["state_dict"], strict=True)
                else:
                    # Load historical A1 weights directly into ElectroSSMv2Net("B0")!
                    m_rep = ElectroSSMv2Net("B0").to(device)
                    sd_clean = {k: v for k, v in ckpt["state_dict"].items() if k not in ("iq_mean", "iq_std")}
                    m_rep.load_state_dict(sd_clean, strict=True)
                m_rep.eval()
                re_pred, _ = _eval_variant_predictions(m_rep, ev_dev, ev_macro_dev, stats_dev, M_B3_dev, device)
                rep_diff = float(np.max(np.abs(re_pred - dp)))
                assert rep_diff < 5e-5, f"{hv} s={sd} replay mismatch: {rep_diff}"
                entry["replay_max_abs_diff"] = rep_diff
            hist_audit[hv]["seeds"][f"s{sd}"] = entry
        mean_x1e6 = float(np.mean(c_mses) * 1e6)
        hist_audit[hv]["mean_5seed_cell_chg_mse_x1e6"] = round(mean_x1e6, 3)
        print(f"  [GATE 1 PASS] Historical {hv} 5-seed verified & spot-replayed: mean={mean_x1e6:.2f} x1e-6", flush=True)
    assert abs(hist_audit["A0"]["mean_5seed_cell_chg_mse_x1e6"] - 599.4) < 0.2
    assert abs(hist_audit["B0"]["mean_5seed_cell_chg_mse_x1e6"] - 607.0) < 0.2
    report["gates"]["hist_a0_b0_reuse"] = hist_audit

    # -------------------------------------------------------------------------
    # Gate 2: B0==A1 parity, B2(zero)==B1 parity, Aux-removal parity
    # -------------------------------------------------------------------------
    set_strict_fp32_determinism()
    ci_b = torch.arange(8, dtype=torch.long, device=device)
    si_b = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long, device=device)
    s_b = torch.tensor([PREFIX_GRID[int(k)] for k in si_b.cpu()], dtype=torch.long, device=device)
    bt = _build_batch_tensors(tr_dev, tr_macro_dev, stats_dev, ci_b, si_b, int(s_b.max().item()))

    m_a1 = build_core_ablation_model("A1", 42, device).eval()
    m_b0 = build_v2_model("B0", 42, device).eval()
    m_b1 = build_v2_model("B1", 42, device).eval()
    m_b2 = build_v2_model("B2", 42, device).eval()
    m_b3 = build_v2_model("B3", 42, device).eval()
    m_b4 = build_v2_model("B4", 42, device).eval()
    with torch.no_grad():
        ka1, _ = m_a1.forward_b3_knots(bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_b)
        kb0, _ = m_b0.forward_b3_knots(bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_b)
        kb1, _ = m_b1.forward_b3_knots(bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_b)
        kb2, _ = m_b2.forward_b3_knots(bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_b)
        kb3, _ = m_b3.forward_b3_knots(bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_b)
        kb4, _ = m_b4.forward_b3_knots(bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_b)
    d_b0_a1 = float((kb0 - ka1).abs().max().item())
    d_b2_b1 = float((kb2 - kb1).abs().max().item())
    d_b3_b0 = float((kb3 - kb0).abs().max().item())
    d_b4_b2 = float((kb4 - kb2).abs().max().item())
    assert d_b0_a1 < 1e-6 and d_b2_b1 < 1e-6 and d_b3_b0 < 1e-6 and d_b4_b2 < 1e-6
    report["gates"]["structural_parity"] = {
        "b0_vs_hist_a1_max_diff": d_b0_a1,
        "b2_zero_vs_b1_max_diff": d_b2_b1,
        "b3_vs_b0_aux_removed_max_diff": d_b3_b0,
        "b4_vs_b2_aux_removed_max_diff": d_b4_b2,
        "status": "PASS",
    }
    print(f"  [GATE 2 PASS] Parity: B0-A1={d_b0_a1:.1e}, B2(0)-B1={d_b2_b1:.1e}, B3-B0={d_b3_b0:.1e}, B4-B2={d_b4_b2:.1e}", flush=True)

    # -------------------------------------------------------------------------
    # Gate 3: Small-Tensor FP32 Explicit Recurrence vs Fast Triton Scan (Fwd + Bwd + Subdivision)
    # -------------------------------------------------------------------------
    set_strict_fp32_determinism()
    torch.manual_seed(123)
    lay_fast = HybridPhysMamba2Layer(d_model=64, layer_mode="hybrid_adaptive", tau0=TAU0_MULTISCALE).to(device)
    # Give non-zero tau_proj weights so tau_proj gradients are thoroughly tested!
    with torch.no_grad():
        nn.init.normal_(lay_fast.tau_proj.weight, std=0.2)
        nn.init.normal_(lay_fast.tau_proj.bias, std=0.2)
    lay_ref = HybridPhysMamba2Layer(d_model=64, layer_mode="hybrid_adaptive", tau0=TAU0_MULTISCALE).to(device)
    lay_ref.load_state_dict(lay_fast.state_dict(), strict=True)

    # Test cases: zero dt, long 3600s dt, padding, cross-segment reset, short seq (17 padded to 64)
    B_t, L_t = 4, 128
    x_t1 = (torch.randn(B_t, L_t, 64, device=device) * 0.5).detach().requires_grad_(True)
    x_t2 = x_t1.detach().clone().requires_grad_(True)
    dt_choices = torch.tensor([0.0, 1.0, 10.0, 120.0, 3600.0], device=device)
    dt_t = dt_choices[torch.randint(0, 5, (B_t, L_t), device=device)]
    lens = [128, 85, 64, 17]
    vm_t = torch.zeros(B_t, L_t, dtype=torch.bool, device=device)
    seg_t = torch.zeros(B_t, L_t, dtype=torch.int32, device=device)
    for bi, lv in enumerate(lens):
        vm_t[bi, :lv] = True
        dt_t[bi, 0] = 0.0
        dt_t[bi, lv:] = 0.0
        if lv > 40:
            seg_t[bi, 40:] = 1
            dt_t[bi, 40] = 0.0

    y_f, sc_f, _ = lay_fast(x_t1, vm_t, dt_t, seg_id=seg_t, return_scan_out=True)
    y_e, sc_e = _explicit_hybrid_layer_forward(lay_ref, x_t2, vm_t, dt_t, seg_id=seg_t)
    w_loss = torch.randn_like(y_f)
    ((y_f * w_loss).sum() + 0.1 * (sc_f * torch.randn_like(sc_f)).sum())
    w_sc = torch.randn_like(sc_f)
    ((y_f * w_loss).sum() + 0.1 * (sc_f * w_sc).sum()).backward()
    ((y_e * w_loss).sum() + 0.1 * (sc_e * w_sc).sum()).backward()

    fwd_y_abs = float((y_f - y_e).abs().max().item())
    fwd_y_rel = fwd_y_abs / max(float(y_e.abs().max().item()), 1e-8)
    fwd_sc_abs = float((sc_f - sc_e).abs().max().item())
    fwd_sc_rel = fwd_sc_abs / max(float(sc_e.abs().max().item()), 1e-8)
    assert torch.isfinite(y_f).all() and torch.isfinite(sc_f).all()
    assert fwd_y_rel < 5e-3 and fwd_sc_rel < 5e-3, f"Scan vs explicit fwd mismatch: y_rel={fwd_y_rel}, sc_rel={fwd_sc_rel}"

    grad_errs: Dict[str, Any] = {}
    max_g_rel = 0.0
    for (n1, p1), (n2, p2) in zip(lay_fast.named_parameters(), lay_ref.named_parameters()):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        assert torch.isfinite(p1.grad).all(), f"NaN/Inf grad in {n1}"
        ga = float((p1.grad - p2.grad).abs().max().item())
        gr = ga / max(float(p2.grad.abs().max().item()), 1e-8)
        max_g_rel = max(max_g_rel, gr)
        grad_errs[n1] = {"max_abs": round(ga, 6), "max_rel": round(gr, 6)}
    assert max_g_rel < 5e-3, f"Scan vs explicit grad mismatch: max_g_rel={max_g_rel}"

    # Subdivision invariance test: fixed tau, constant X & B, 1 step of 100s vs 4 steps [10,20,30,40]s
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
    with torch.no_grad():
        tau_c = torch.tensor(TAU0_MULTISCALE, device=device, dtype=torch.float32)  # [4]
        x_const = torch.randn(1, 1, 4, 16, device=device)
        B_const = torch.randn(1, 1, 1, 16, device=device)
        C_const = torch.randn(1, 1, 1, 16, device=device)
        A_p = -torch.ones(4, device=device)
        # Pad to L=64
        def _run_steps(dt_list: List[float]) -> torch.Tensor:
            dts = torch.zeros(1, 64, 4, device=device)
            for ti, d in enumerate(dt_list):
                dts[0, ti, :] = d
            r_s = dts / tau_c.view(1, 1, 4)
            phi_s = torch.where(r_s > 1e-5, -torch.expm1(-r_s) / r_s.clamp_min(1e-5), 1.0 - 0.5 * r_s + (r_s * r_s) / 6.0)
            xs = x_const.expand(1, 64, 4, 16) * phi_s.unsqueeze(-1)
            ys = mamba_chunk_scan_combined(xs, r_s, A_p, B_const.expand(1, 64, 1, 16), C_const.expand(1, 64, 1, 16), 64, dt_softplus=False)
            return ys[0, len(dt_list) - 1]  # [4, 16]
        y_merged = _run_steps([100.0])
        y_split = _run_steps([10.0, 20.0, 30.0, 40.0])
        subdiv_abs = float((y_merged - y_split).abs().max().item())
        subdiv_rel = subdiv_abs / max(float(y_merged.abs().max().item()), 1e-8)
    assert subdiv_rel < 2e-3, f"Time-step subdivision invariance failed: rel={subdiv_rel}"

    report["gates"]["scan_vs_explicit_and_subdivision"] = {
        "fwd_h_out_max_abs": round(fwd_y_abs, 6),
        "fwd_h_out_max_rel": round(fwd_y_rel, 6),
        "fwd_scan_out_max_abs": round(fwd_sc_abs, 6),
        "fwd_scan_out_max_rel": round(fwd_sc_rel, 6),
        "bwd_max_rel_across_all_params": round(max_g_rel, 6),
        "bwd_note": "Triton mamba_chunk_scan_combined uses TF32 tl.dot (~1-2e-3 rel precision); zero NaN/Inf on dt=0/3600/pad/seg_reset/short_seq",
        "subdivision_100s_vs_10_20_30_40s_max_abs": round(subdiv_abs, 6),
        "subdivision_100s_vs_10_20_30_40s_max_rel": round(subdiv_rel, 6),
        "param_grad_details": grad_errs,
        "status": "PASS",
    }
    print(f"  [GATE 3 PASS] Scan vs Explicit: fwd_rel={fwd_y_rel:.2e}, bwd_max_rel={max_g_rel:.2e}, subdiv_rel={subdiv_rel:.2e}", flush=True)

    # -------------------------------------------------------------------------
    # Gate 4: Raw-Record Future-Voltage Perturbation Aux Leakage Test & c>S Causality & Padding
    # -------------------------------------------------------------------------
    # Build synthetic realistic raw segment, fix c_pos=40 and target indices, perturb v_seg[41:] += 0.5V
    rng_np = np.random.default_rng(2026)
    M_raw = 250
    t_seg = np.arange(M_raw, dtype=np.float64) * 5.0
    i_seg = np.concatenate([np.full(100, 1.0), np.zeros(30), np.full(120, -1.0)])
    v_seg_orig = 3.5 + 0.002 * np.arange(M_raw) + 0.05 * i_seg
    v_seg_pert = v_seg_orig.copy()
    v_seg_pert[41:] += 0.50  # HUGE future voltage perturbation strictly after c_pos=40!
    u_init_syn = np.linspace(3.0, 4.2, 50, dtype=np.float64)
    c_pos_test = 40
    tgts_test = [46, 64, 160]  # 30s, 120s, 600s
    w_orig = build_single_aux_window_from_raw(v_seg_orig, i_seg, t_seg, u_init_syn, True, c_pos_test, tgts_test)
    w_pert = build_single_aux_window_from_raw(v_seg_pert, i_seg, t_seg, u_init_syn, True, c_pos_test, tgts_test)

    # Inputs MUST be bit-identical, labels MUST change by +0.50V!
    raw_in_diff = float(np.max(np.abs(w_orig["x9"].astype(np.float32) - w_pert["x9"].astype(np.float32))))
    raw_lbl_diff = float(np.max(np.abs(w_orig["tgt_dv"] - w_pert["tgt_dv"])))
    assert raw_in_diff == 0.0 and abs(raw_lbl_diff - 0.50) < 1e-4

    def _to_aux_dev(w: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x9_t = torch.from_numpy(w["x9"]).unsqueeze(0).to(device, dtype=torch.float32)
        dt_t = torch.from_numpy(w["dt_sec"]).unsqueeze(0).to(device, dtype=torch.float32)
        st_t = torch.from_numpy(w["step_id"]).unsqueeze(0).to(device)
        dr_t = torch.from_numpy(w["is_drv"]).unsqueeze(0).to(device)
        uv_t = torch.tensor([True], device=device)
        tp_t = torch.from_numpy(w["tgt_pos"]).unsqueeze(0).to(device)
        pt_t = build_aux_pt_in_from_raw_tensors(x9_t, dt_t, st_t, dr_t, uv_t, stats_dev)
        return pt_t, dt_t, st_t, tp_t

    pt1, dt1, st1, tp1 = _to_aux_dev(w_orig)
    pt2, dt2, st2, tp2 = _to_aux_dev(w_pert)
    with torch.no_grad():
        pred_b3_1 = m_b3.forward_aux_dyn_dv(pt1, dt1, st1, tp1)
        pred_b3_2 = m_b3.forward_aux_dyn_dv(pt2, dt2, st2, tp2)
        pred_b4_1 = m_b4.forward_aux_dyn_dv(pt1, dt1, st1, tp1)
        pred_b4_2 = m_b4.forward_aux_dyn_dv(pt2, dt2, st2, tp2)
    b3_aux_leak = float((pred_b3_1 - pred_b3_2).abs().max().item())
    b4_aux_leak = float((pred_b4_1 - pred_b4_2).abs().max().item())
    assert b3_aux_leak == 0.0 and b4_aux_leak == 0.0
    report["gates"]["raw_aux_future_v_perturbation"] = {
        "raw_x9_input_diff": raw_in_diff,
        "label_dv_change_V": round(raw_lbl_diff, 5),
        "b3_pred_diff": b3_aux_leak,
        "b4_pred_diff": b4_aux_leak,
        "status": "PASS",
    }
    print(f"  [GATE 4 PASS] Raw future-V perturbation (+0.5V): input_diff=0.0, B3/B4 pred_diff=0.0, label_diff={raw_lbl_diff:.4f}V", flush=True)

    # -------------------------------------------------------------------------
    # Gate 5: All Variants (B0..B5) Params, WD Audit, Padding, c>S Causality, Aux Grad Reachability
    # -------------------------------------------------------------------------
    tr_aux = aux_cache["tr"]
    win_sample = select_batch_aux_windows_deterministic(
        tr_aux, ci_b.cpu(), s_b.cpu(), bt["cyc_valid"].cpu(), seed=42, epoch=1
    )
    assert win_sample is not None

    # Verify c>S perturbation doesn't change sampled aux windows
    cv_pert = bt["cyc_valid"].cpu().clone()
    for bi in range(ci_b.shape[0]):
        S_i = int(s_b[bi].item())
        if S_i < cv_pert.shape[1]:
            cv_pert[bi, S_i:] = False
    win_sample_pert = select_batch_aux_windows_deterministic(
        tr_aux, ci_b.cpu(), s_b.cpu(), cv_pert, seed=42, epoch=1
    )
    assert win_sample_pert is not None
    assert torch.equal(win_sample["x9"], win_sample_pert["x9"]) and torch.equal(win_sample["tgt_dv"], win_sample_pert["tgt_dv"])

    # WD parity on B0 vs historical build_intramamba_param_groups
    g_orig = build_intramamba_param_groups(m_b0, wd_main=WD_MAIN, wd_b3=WD_B3)
    g_v2 = build_v2_param_groups(m_b0, wd_main=WD_MAIN, wd_b3=WD_B3)
    map_orig = {id(p): float(g["weight_decay"]) for g in g_orig for p in g["params"]}
    map_v2 = {id(p): float(g["weight_decay"]) for g in g_v2 for p in g["params"]}
    wd_mismatches_b0 = sum(1 for _, p in m_b0.named_parameters() if p.requires_grad and abs(map_orig[id(p)] - map_v2[id(p)]) > 1e-12)
    assert wd_mismatches_b0 == 0, f"B0 WD group mismatch: {wd_mismatches_b0}"

    var_gates: Dict[str, Any] = {}
    for var in V2_ALL_VARIANTS:
        spec = V2_SPECS[var]
        m = build_v2_model(var, 42, device)
        pc = count_v2_params(m)
        assert pc["total_params"] == spec["expected_total_params"], f"{var} total {pc}"
        assert pc["effective_trainable_params"] == spec["expected_eff_params"]
        assert pc["infer_params"] == spec["expected_infer_params"]

        # Audit WD grouping of special & new params
        gv = build_v2_param_groups(m, wd_main=WD_MAIN, wd_b3=WD_B3)
        wd_by_name = {}
        id_wd = {id(p): float(g["weight_decay"]) for g in gv for p in g["params"]}
        for pn, p in m.named_parameters():
            if p.requires_grad:
                wd_by_name[pn] = id_wd[id(p)]
        for pn, p in m.named_parameters():
            if not p.requires_grad:
                continue
            wval = wd_by_name[pn]
            if p.ndim <= 1 or any(tok in pn for tok in ("A_log", "dt_bias", ".D", "norm", "Norm", ".bias")):
                assert wval == 0.0, f"Non-zero WD on {var}.{pn}: {wval}"
            elif pn == "b3_head.weight":
                assert wval == WD_B3, f"Wrong WD on {var}.{pn}: {wval}"
            else:
                assert wval == WD_MAIN, f"Wrong WD on {var}.{pn}: {wval}"

        # Main & Aux gradients
        m.train()
        m.zero_grad(set_to_none=True)
        kn, _ = m.forward_b3_knots(bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"], None, bt["cyc_valid"], bt["x_macro"], s_b)
        _compute_soh_loss(kn, gram, ci_b, si_b).backward()
        gn_main = math.sqrt(sum(float((p.grad.detach() ** 2).sum().item()) for p in m.parameters() if p.grad is not None))
        assert math.isfinite(gn_main) and gn_main > 0.0

        gn_aux = 0.0
        tau_proj_aux_gn = 0.0
        scan_aux_gn = 0.0
        if m.use_aux:
            m.zero_grad(set_to_none=True)
            run_aux_dyn_step_chunked(m, win_sample, stats_dev, device, do_backward=True)
            gn_aux = math.sqrt(sum(float((p.grad.detach() ** 2).sum().item()) for p in m.parameters() if p.grad is not None))
            assert math.isfinite(gn_aux) and gn_aux > 0.0
            scan_aux_gn = math.sqrt(sum(float((p.grad.detach() ** 2).sum().item()) for n, p in m.cycle_backbone.named_parameters() if p.grad is not None))
            assert scan_aux_gn > 0.0
            if m.layer_mode == "hybrid_adaptive":
                tau_proj_aux_gn = math.sqrt(sum(float((p.grad.detach() ** 2).sum().item()) for n, p in m.cycle_backbone.named_parameters() if "tau_proj" in n and p.grad is not None))
                assert tau_proj_aux_gn > 0.0, f"Aux grad did not reach tau_proj in {var}!"
        else:
            assert m.aux_dyn_head is None

        # Padding & c>S causality invariance
        m.eval()
        with torch.no_grad():
            ko, _ = m.forward_b3_knots(bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"], None, bt["cyc_valid"], bt["x_macro"], s_b)
            pt_pad = bt["pt_in"].clone()
            dt_pad = bt["dt_sec"].clone()
            pad_m = bt["step_id"] >= 3
            if pad_m.any():
                pt_pad[pad_m] = 999.0
                dt_pad[pad_m] = 3600.0
            kp, _ = m.forward_b3_knots(pt_pad, dt_pad, bt["step_id"], bt["z_raw"], None, bt["cyc_valid"], bt["x_macro"], s_b)
            pad_diff = float((ko - kp).abs().max().item())

            pt_c = bt["pt_in"].clone()
            dt_c = bt["dt_sec"].clone()
            for bi in range(ci_b.shape[0]):
                S_i = int(s_b[bi].item())
                if S_i < pt_c.shape[1]:
                    pt_c[bi, S_i:] = 77.7
                    dt_c[bi, S_i:] = 3600.0
            kc, _ = m.forward_b3_knots(pt_c, dt_c, bt["step_id"], bt["z_raw"], None, bt["cyc_valid"], bt["x_macro"], s_b)
            causal_diff = float((ko - kc).abs().max().item())
        assert pad_diff < 1e-5 and causal_diff < 1e-6

        var_gates[var] = {
            **pc,
            "main_grad_norm": round(gn_main, 6),
            "aux_grad_norm": round(gn_aux, 6),
            "aux_scan_grad_norm": round(scan_aux_gn, 6),
            "aux_tau_proj_grad_norm": round(tau_proj_aux_gn, 6),
            "pad_diff": pad_diff,
            "causal_diff": causal_diff,
            "status": "PASS",
        }
        print(f"  [GATE 5 PASS] {var} | tot={pc['total_params']:,} inf={pc['infer_params']:,} | aux_gn={gn_aux:.4f} tau_gn={tau_proj_aux_gn:.4f} | pad={pad_diff:.1e} causal={causal_diff:.1e}", flush=True)
    report["gates"]["variants"] = var_gates
    report["gates"]["b0_wd_mismatches_vs_hist"] = wd_mismatches_b0

    # -------------------------------------------------------------------------
    # Gate 6: Short 2-Step Training & Save/Resume Parity Test on B4
    # -------------------------------------------------------------------------
    def _step_once(m: ElectroSSMv2Net, opt: torch.optim.Optimizer, ci_s: torch.Tensor, si_s: torch.Tensor, ep_i: int) -> None:
        m.train()
        opt.zero_grad(set_to_none=True)
        s_vec = torch.tensor([PREFIX_GRID[int(k)] for k in si_s.cpu()], dtype=torch.long, device=device)
        bt_s = _build_batch_tensors(tr_dev, tr_macro_dev, stats_dev, ci_s, si_s, int(s_vec.max().item()))
        kn, _ = m.forward_b3_knots(bt_s["pt_in"], bt_s["dt_sec"], bt_s["step_id"], bt_s["z_raw"], None, bt_s["cyc_valid"], bt_s["x_macro"], s_vec)
        _compute_soh_loss(kn, gram, ci_s, si_s).backward()
        enc_p = m.shared_encoder_params()
        gm = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_p]
        for p in enc_p:
            if p.grad is not None:
                p.grad.zero_()
        w_s = select_batch_aux_windows_deterministic(tr_aux, ci_s.cpu(), s_vec.cpu(), bt_s["cyc_valid"].cpu(), 42, ep_i)
        if w_s is not None:
            run_aux_dyn_step_chunked(m, w_s, stats_dev, device, do_backward=True)
            ga = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_p]
            nm = math.sqrt(sum(float((g * g).sum().item()) for g in gm))
            na = math.sqrt(sum(float((g * g).sum().item()) for g in ga))
            cs = min(1.0, (AUX_GRAD_CAP_RATIO * nm) / na) if (na > 1e-12 and nm > 0.0) else 0.0
            for p, g1, g2 in zip(enc_p, gm, ga):
                p.grad = g1 + cs * g2
        torch.nn.utils.clip_grad_norm_(m.parameters(), MAX_GRAD_NORM)
        opt.step()

    set_strict_fp32_determinism()
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    m_full = build_v2_model("B4", 42, device)
    o_full = torch.optim.AdamW(build_v2_param_groups(m_full, WD_MAIN, WD_B3), lr=LR)
    _step_once(m_full, o_full, ci_b, si_b, 1)
    tmp_ckpt = Path(args.runs_dir) / "_tmp_resume_gate_test.pt"
    tmp_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": m_full.state_dict(), "opt": o_full.state_dict(),
        "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device),
    }, tmp_ckpt)
    _step_once(m_full, o_full, ci_b, si_b, 2)

    m_res = build_v2_model("B4", 42, device)
    o_res = torch.optim.AdamW(build_v2_param_groups(m_res, WD_MAIN, WD_B3), lr=LR)
    ck = torch.load(tmp_ckpt, map_location=device, weights_only=False)
    m_res.load_state_dict(ck["model"])
    o_res.load_state_dict(ck["opt"])
    torch.set_rng_state(ck["cpu_rng"].cpu())
    torch.cuda.set_rng_state(ck["cuda_rng"].cpu(), device)
    _step_once(m_res, o_res, ci_b, si_b, 2)
    tmp_ckpt.unlink(missing_ok=True)

    resume_diff = max(float((m_full.state_dict()[k] - m_res.state_dict()[k]).abs().max().item()) for k in m_full.state_dict())
    assert resume_diff < 1e-5, f"Save/resume parity failed: {resume_diff}"
    report["gates"]["short_train_save_resume"] = {"max_param_diff_after_resume": resume_diff, "status": "PASS"}
    print(f"  [GATE 6 PASS] 2-step B4 save/resume exact parity: max_param_diff={resume_diff:.2e}", flush=True)

    # Save immutable config & environment manifest + precheck report
    import mamba_ssm
    dev_idx = device.index or 0
    gpu_name = torch.cuda.get_device_name(dev_idx)
    manifest = {
        "experiment": "ElectroSSM v2 (Frozen Pre-Training Configuration & Environment Manifest)",
        "reference_commit": "8596e172dc1b1a13d8f65b91be54909caebbc066",
        "test_accessed": False,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "mamba_ssm_version": str(getattr(mamba_ssm, "__version__", "")),
        "gpu_name": gpu_name,
        "train_ordered_id_sha256": data["tr_sha"],
        "val_ordered_id_sha256": data["va_sha"],
        "data_hashes": {
            "bundle_sha256": _sha256_file(Path(args.bundle)),
            "meta_sha256": _sha256_file(Path(args.meta)),
            "temp_sha256": _sha256_file(Path(args.temp)),
            "intramamba_npz_sha256": _sha256_file(Path(args.intramamba_npz)),
            "aux_v2_npz_sha256": _sha256_file(Path(args.aux_npz)),
        },
        "protocol": {
            "split": "BatteryLife V10 Liion_split_seed2024 (Train_578 -> VAL_183, Test_171 sealed)",
            "prefixes": list(PREFIX_GRID),
            "seeds_phase1": list(SEEDS_2),
            "seeds_all5": list(SEEDS_5),
            "precision": "strict FP32",
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "optimizer_steps": 4380,
            "checkpoint_selection": "final epoch 60 (NO VAL early stopping)",
            "optimizer": "AdamW",
            "lr": LR,
            "eta_min": ETA_MIN,
            "warmup_frac": WARMUP_FRAC,
            "wd_main": WD_MAIN,
            "wd_b3": WD_B3,
            "wd_special_norm_bias": 0.0,
            "max_grad_norm": MAX_GRAD_NORM,
            "aux_loss_type": "Huber((dv_hat - dv_true)/0.1V, delta=1), mean over valid horizons then valid windows",
            "aux_loss_weight": AUX_LOSS_WEIGHT,
            "aux_grad_cap_ratio": AUX_GRAD_CAP_RATIO,
            "aux_horizons_sec": list(HORIZONS_SEC),
            "aux_tol_frac": TOL_FRAC,
            "aux_k_win": K_WIN,
            "aux_l_max": L_AUX_MAX,
            "tau0_multiscale_sec": list(TAU0_MULTISCALE),
            "tau0_b5_geom_mean_sec": round(TAU0_GEOM_MEAN, 6),
            "driving_channel_whitelist": DRIVING_CHANNEL_WHITELIST,
            "driving_channel_masked_neutral_zero": DRIVING_CHANNEL_MASKED_NEUTRAL_ZERO,
        },
        "variants": V2_SPECS,
    }
    write_strict_json(out_dir / "config_and_env_manifest.json", manifest)
    write_strict_json(out_dir / "precheck_report.json", report)
    print(f"\n[ELECTROSSM_V2_PRECHECK_ALL_PASS] Saved manifest & precheck report to {out_dir}", flush=True)


def run_train(args: argparse.Namespace, data: Dict[str, Any], aux_cache: Dict[str, Any], device: torch.device) -> None:
    var = args.variant
    assert var in V2_TRAIN_VARIANTS, f"Train variant must be in {V2_TRAIN_VARIANTS}, got {var}"
    sd = int(args.only_seed)
    assert sd in SEEDS_5, f"Seed must be in {SEEDS_5}, got {sd}"

    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    tr_dev, ev_dev = data["tr_dev"], data["ev_dev"]
    tr_macro_dev, ev_macro_dev, stats_dev = data["tr_macro_dev"], data["ev_macro_dev"], data["stats_dev"]
    M_B3_dev, gram = data["M_B3_dev"], data["gram_dev"]
    aux_tr, aux_va = aux_cache["tr"], aux_cache["va"]

    ckpt_path = runs_dir / f"{var}_s{sd}_ckpt.pt"
    pred_path = runs_dir / f"{var}_s{sd}_val_{va_tag}.npz"
    log_path = runs_dir / f"{var}_s{sd}_train_log.json"
    resume_path = runs_dir / f"{var}_s{sd}_resume.pt"

    if args.skip_existing and ckpt_path.exists() and pred_path.exists() and log_path.exists():
        print(f"[SKIP] {var} s={sd} already completed.", flush=True)
        return

    print(f"\n=== Training {var} ({V2_SPECS[var]['display_name']}) seed={sd} on {torch.cuda.get_device_name(device.index or 0)} ===", flush=True)
    set_strict_fp32_determinism()
    torch.manual_seed(sd)
    torch.cuda.manual_seed_all(sd)

    model = build_v2_model(var, sd, device)
    pc = count_v2_params(model)
    assert pc["total_params"] == V2_SPECS[var]["expected_total_params"]
    use_aux = bool(model.use_aux)

    N_tr = tr_dev["x9"].shape[0]
    n_pairs = N_tr * len(PREFIX_GRID)
    steps_per_epoch = math.ceil(n_pairs / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = max(1, int(round(WARMUP_FRAC * total_steps)))
    assert total_steps == 4380

    all_c = torch.arange(N_tr, device=device).repeat_interleave(len(PREFIX_GRID))
    all_si = torch.arange(len(PREFIX_GRID), device=device).repeat(N_tr)
    prefix_vals = torch.tensor(PREFIX_GRID, dtype=torch.long, device=device)

    opt = torch.optim.AdamW(build_v2_param_groups(model, wd_main=WD_MAIN, wd_b3=WD_B3), lr=LR)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        cos_w = 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))
        return (ETA_MIN / LR) + (1.0 - (ETA_MIN / LR)) * cos_w

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    enc_params = model.shared_encoder_params()
    rng_perm = torch.Generator(device="cpu").manual_seed(sd + 10007)

    start_ep = 1
    cos_all: List[float] = []
    raw_r_all: List[float] = []
    eff_r_all: List[float] = []
    clip_all: List[float] = []
    epoch_logs: List[Dict[str, Any]] = []
    elapsed_prev = 0.0

    if args.resume and resume_path.exists():
        rk = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(rk["model"])
        opt.load_state_dict(rk["opt"])
        sched.load_state_dict(rk["sched"])
        rng_perm.set_state(rk["rng_perm"].cpu())
        torch.set_rng_state(rk["cpu_rng"].cpu())
        torch.cuda.set_rng_state(rk["cuda_rng"].cpu(), device)
        start_ep = int(rk["next_epoch"])
        cos_all = list(rk.get("cos_all", []))
        raw_r_all = list(rk.get("raw_r_all", []))
        eff_r_all = list(rk.get("eff_r_all", []))
        clip_all = list(rk.get("clip_all", []))
        epoch_logs = list(rk.get("epoch_logs", []))
        elapsed_prev = float(rk.get("elapsed_sec", 0.0))
        print(f"  [RESUME] Loaded {resume_path}, continuing from epoch {start_ep}/{EPOCHS}", flush=True)

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    last_soh = float("nan")
    last_dyn = 0.0

    for ep in range(start_ep, EPOCHS + 1):
        model.train()
        perm = torch.randperm(n_pairs, generator=rng_perm).to(device)
        ep_cos, ep_raw_r, ep_clip = [], [], []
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
                None, bt["cyc_valid"], bt["x_macro"], s_batch,
            )
            l_soh = _compute_soh_loss(kn, gram, ci, si)
            last_soh = float(l_soh.detach().item())
            l_soh.backward()

            if use_aux:
                win_cpu = select_batch_aux_windows_deterministic(
                    aux_tr, ci.cpu(), s_batch.cpu(), bt["cyc_valid"].cpu(), sd, ep
                )
                if win_cpu is not None:
                    g_main = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_params]
                    for p in enc_params:
                        if p.grad is not None:
                            p.grad.zero_()

                    ao = run_aux_dyn_step_chunked(model, win_cpu, stats_dev, device, do_backward=True)
                    last_dyn = float(ao["loss_dyn"])
                    g_aux = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_params]

                    nm = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_main))
                    na = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_aux))
                    if nm > 1e-12 and na > 1e-12:
                        dot_ma = sum(float(torch.sum(gm * ga).item()) for gm, ga in zip(g_main, g_aux))
                        cv = dot_ma / (nm * na)
                        rr = na / nm
                        cap_s = min(1.0, (AUX_GRAD_CAP_RATIO * nm) / na)
                        er = (cap_s * na) / nm
                        wc = 1.0 if cap_s < 1.0 - 1e-9 else 0.0
                        cos_all.append(cv)
                        raw_r_all.append(rr)
                        eff_r_all.append(er)
                        clip_all.append(wc)
                        ep_cos.append(cv)
                        ep_raw_r.append(rr)
                        ep_clip.append(wc)
                    else:
                        cap_s = 0.0

                    for p, gm, ga in zip(enc_params, g_main, g_aux):
                        p.grad = gm + cap_s * ga

            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            opt.step()
            sched.step()

        if ep in (1, 10, 20, 30, 40, 60):
            rec: Dict[str, Any] = {"epoch": ep, "last_soh_loss": round(last_soh, 6), "last_dyn_loss": round(last_dyn, 6)}
            if use_aux and ep_cos:
                rec.update({
                    "cos_mean": round(float(np.mean(ep_cos)), 5),
                    "neg_cos_pct": round(100.0 * float(np.mean(np.array(ep_cos) < 0.0)), 2),
                    "raw_ratio_mean": round(float(np.mean(ep_raw_r)), 3),
                    "clip_pct": round(100.0 * float(np.mean(ep_clip)), 2),
                })
                if ep in (10, 30, 60):
                    av = eval_aux_val_rmse_mv(model, aux_va, stats_dev, device)
                    rec["val_aux_dv_rmse_mv"] = av["overall_rmse_mv"]
                    print(
                        f"  [{var} s={sd} ep={ep:2d}] soh={last_soh:.5f} dyn={last_dyn:.4f} | "
                        f"va_dV={av['overall_rmse_mv']:.2f}mV (30/120/600={av['h30_rmse_mv']:.1f}/{av['h120_rmse_mv']:.1f}/{av['h600_rmse_mv']:.1f}) | "
                        f"cos={rec['cos_mean']:+.4f} raw_r={rec['raw_ratio_mean']:.2f} clip={rec['clip_pct']:.1f}%",
                        flush=True,
                    )
            elif ep in (10, 30, 60):
                print(f"  [{var} s={sd} ep={ep:2d}] last_soh={last_soh:.6f}", flush=True)
            epoch_logs.append(rec)

        if ep in (20, 40):
            torch.save({
                "next_epoch": ep + 1,
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "rng_perm": rng_perm.get_state(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device),
                "cos_all": cos_all, "raw_r_all": raw_r_all, "eff_r_all": eff_r_all, "clip_all": clip_all,
                "epoch_logs": epoch_logs, "elapsed_sec": elapsed_prev + (time.perf_counter() - t0),
            }, resume_path)

    torch.cuda.synchronize(device)
    train_sec = elapsed_prev + (time.perf_counter() - t0)
    peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))

    # Timed VAL_183 main-task inference (aux removed / never invoked during inference!)
    _eval_variant_predictions(model, ev_dev, ev_macro_dev, stats_dev, M_B3_dev, device)  # warmup
    torch.cuda.synchronize(device)
    t_inf = time.perf_counter()
    deltas_val, _ = _eval_variant_predictions(model, ev_dev, ev_macro_dev, stats_dev, M_B3_dev, device)
    torch.cuda.synchronize(device)
    val_infer_ms = (time.perf_counter() - t_inf) * 1000.0

    aux_val_stats = eval_aux_val_rmse_mv(model, aux_va, stats_dev, device) if use_aux else None
    ev_s = _eval_single_seed(deltas_val, va_sp, anchor_va)
    ov = ev_s["overall"]
    mds = ev_s["macro_ds_mse"]

    torch.save({
        "variant": var, "seed": sd,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "train_ordered_id_sha256": data["tr_sha"], "val_ordered_id_sha256": data["va_sha"],
        "test_accessed": False,
        "config": {
            "variant": var, "epochs": EPOCHS, "steps": total_steps, "batch_size": BATCH_SIZE,
            "lr": LR, "wd_main": WD_MAIN, "wd_b3": WD_B3, "aux_grad_cap": AUX_GRAD_CAP_RATIO if use_aux else 0.0,
        },
    }, ckpt_path)
    np.savez_compressed(pred_path, delta_pred=deltas_val)
    resume_path.unlink(missing_ok=True)

    write_strict_json(log_path, {
        "variant": var, "display_name": V2_SPECS[var]["display_name"], "seed": sd,
        **pc, "use_aux": use_aux,
        "epochs": EPOCHS, "steps": total_steps, "batch_size": BATCH_SIZE,
        "train_sec": round(train_sec, 2), "train_peak_vram_gb": round(peak_vram_gb, 3),
        "val_infer_ms": round(val_infer_ms, 2),
        "val_cell_chg_mse": round(float(ov["cell_change_mse"]), 7),
        "val_cell_chg_mse_x1e6": round(float(ov["cell_change_mse"]) * 1e6, 3),
        "val_point_mape_pct": round(float(ov["point_mape_pct"]), 4),
        "val_macro_ds_mse": round(float(mds), 7),
        "val_macro_ds_mse_x1e6": round(float(mds) * 1e6, 3),
        "aux_val_stats": aux_val_stats,
        "grad_cos_mean": round(float(np.mean(cos_all)), 5) if cos_all else None,
        "grad_cos_neg_pct": round(100.0 * float(np.mean(np.array(cos_all) < 0.0)), 2) if cos_all else None,
        "grad_raw_ratio_mean": round(float(np.mean(raw_r_all)), 4) if raw_r_all else None,
        "grad_eff_ratio_mean": round(float(np.mean(eff_r_all)), 4) if eff_r_all else None,
        "grad_clip_pct": round(100.0 * float(np.mean(clip_all)), 2) if clip_all else None,
        "ckpt_path": str(ckpt_path), "ckpt_sha256": _sha256_file(ckpt_path),
        "pred_path": str(pred_path), "pred_sha256": _sha256_file(pred_path),
        "test_accessed": False, "epoch_logs": epoch_logs,
    })
    print(
        f"  [DONE {var} s={sd}] CellChgMSE={ov['cell_change_mse']*1e6:.2f}x1e-6 | PtMAPE={ov['point_mape_pct']:.4f}% | "
        f"MacroDS={mds*1e6:.2f}x1e-6 | time={train_sec:.1f}s | VRAM={peak_vram_gb:.2f}GB | inf={val_infer_ms:.1f}ms",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="ElectroSSM v2: Precheck Gates & Controlled Trainer")
    ap.add_argument("--mode", type=str, required=True, choices=["precheck", "train"])
    ap.add_argument("--variant", type=str, default="B4")
    ap.add_argument("--only-seed", type=int, default=42)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--meta", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/phase3x_raw_meta_ir.pt")
    ap.add_argument("--temp", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/d3_causal_temp_notest.npz")
    ap.add_argument("--intramamba-npz", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/intramamba_cache_notest.npz")
    ap.add_argument("--aux-npz", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/electrossm_v2_aux_cache_notest.npz")
    ap.add_argument("--lite-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_electrossm_lite")
    ap.add_argument("--ca1-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_core_ablation")
    ap.add_argument("--ca2-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_core_ablation_ii")
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_electrossm_v2")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_electrossm_v2")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    args = ap.parse_args()

    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    data = _load_common_data(args, device)
    aux_cache = load_aux_cache(Path(args.aux_npz), data["tr_sha"], data["va_sha"])
    if args.mode == "precheck":
        run_precheck(args, data, aux_cache, device)
    else:
        run_train(args, data, aux_cache, device)


if __name__ == "__main__":
    main()

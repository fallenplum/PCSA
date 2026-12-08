#!/usr/bin/env python3
"""Phase D3-Bridge: 2x2 Encoder x Decoder Cross-Attribution (B00, B01, B10, B11).

Goal:
  Isolate whether D3's LODO regression relative to CE0 came from:
    (a) Encoder gap: Historical CE0 C2SeqPoolNet encoder (E0) vs D3 compact 49d physical encoder (E1), OR
    (b) Decoder gap: Historical B3 36-knot linear decoder (D0) vs TW closed-form 1D bounded time-warp decoder (D1).

2x2 Factorial Design (equal 400 steps, AdamW lr=3e-3, WD=1.0, Cosine eta_min=1e-4, clip=1.0, point-equal Future Change MSE):
  - B00: E0 (CE0 encoder, 78d r3 + V_seq endpoints) + D0 (B3 36-knot decoder)
  - B01: E0 (CE0 encoder)                            + D1 (TW closed-form 1D time-warp decoder, TemplateNet(13) + Linear(64,1))
  - B10: E1 (D3 49d physical encoder: [Z(13), a_S(1), soh_dyn(22), echem(12), S/100(1)], joint [N_tr*4,49] std!) + D0 (B3)
  - B11: E1 (D3 49d physical encoder)                + D1 (TW closed-form 1D time-warp decoder)

Mandatory Execution Protocol:
  - Designated Server GPU ONLY (--require-gpu --expected-gpu "RTX A6000").
  - Strictly NO access to sealed 171 test cells (test_accessed == False).
  - B00 runs FIRST across 10 LODO folds + VAL_183 (seeds 42, 2024) and MUST recover historical CE0 within <= 1.0% rel error
    on all 4 reference metrics; otherwise outputs "B00_RECOVERY_FAILED — STOP" and exits BEFORE running B01/B10/B11.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
import json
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
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Ensure historical Phase 4/6 evaluation modules import cleanly without optional lightgbm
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

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN
from scripts.phase4_1.part1_feature_attribution import (
    average_seed_evals_exact,
    evaluate_delta_at_S_exact,
    pool_multiprefix_exact,
)
from scripts.phase4_2.initial_vs_latest import EXCL_STANFORD2_RWTH, summarize_subset_eval
from scripts.phase5_0_stage2.temporal_models import EXCL_HUST_ISU_ILCC
from scripts.phase6.ce_mamba_models import CAL_LR, CAL_STEPS, CAL_WD
from scripts.phase6.common import (
    C2SeqPoolNet,
    D_SEQ,
    H_PHI,
    PREFIX_GRID,
    build_raw_r3_and_seq,
    compute_fixed_horizon_metrics,
    compute_ordered_id_sha256,
    compute_preprocess_version_hash,
    compute_run_config_hash,
    prepare_fold_calibration_tensors,
    resolve_and_verify_device,
    set_strict_fp32_determinism,
    summarize_dataset_equal,
    write_strict_json,
)
from scripts.phase_d2_final.run_tw_pgdm_d2_final import build_810_early_similar_pairs
from scripts.phase_d3.run_tw_pgdm_d3 import (
    BASIS_POWERS,
    DATASET_ORDER,
    EPS_BASIS,
    LOG_V_MAX,
    LOG_V_MIN,
    T0_REF,
    TemplateNet,
    V_MAX,
    V_MIN,
    apply_standardizer,
    compute_implied_eol_batch,
    eval_810_pairs_rate_vs_eol,
    extract_z_and_echem_for_split,
    fit_standardizer,
    resolve_default_paths,
)
from scripts.phaseband_mamba_phase2b.closure_audit import paired_cluster_bootstrap
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

# Locked D3-Bridge Config
SEEDS: Tuple[int, ...] = (42, 2024)
BRIDGE_ARMS: Tuple[str, ...] = ("B00", "B01", "B10", "B11")
STEPS = CAL_STEPS       # 400
LR = CAL_LR             # 3e-3
WD = CAL_WD             # 1.0
ETA_MIN = 1e-4

# Historical Phase 5-0 / 6B-1 References for Gate B00 Recovery Check
HIST_CE0_REF = {
    "lodo_cell_chg_mse": 0.0018448,
    "lodo_pt_chg_mse": 0.0026185,
    "lodo_pt_mape_pct": 4.07831,
    "val_cell_chg_mse": 0.0008253,
}
HIST_C2_GPU_REF = {
    "lodo_cell_chg_mse": 0.0017990,
    "lodo_pt_chg_mse": 0.0025220,
    "lodo_pt_mape_pct": 3.9890,
}
GATE_B00_REL_TOL = 0.01  # <= 1.0%


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _rel_err(val: float, ref: float) -> float:
    return abs(float(val) - float(ref)) / max(abs(float(ref)), 1e-12)


# =============================================================================
# Encoders & Decoders for the 2x2 Matrix
# =============================================================================

class E0CE0Encoder(nn.Module):
    """Exact CE0 sequence-endpoint + R3 encoder (78d + 16d -> 64d)."""

    def __init__(self) -> None:
        super().__init__()
        self.core = C2SeqPoolNet(
            d_c1=78,
            d_step=24,
            d_seq=D_SEQ,
            h_phi=H_PHI,
            hidden_dim=64,
            k_knots=36,
        )

    def encode_hidden(
        self,
        x_r3: torch.Tensor,
        x_s0: torch.Tensor,
        m0: torch.Tensor,
        x_s1: torch.Tensor,
        m1: torch.Tensor,
        S: int,
    ) -> torch.Tensor:
        L_S = int(S) - 2
        n_init = float(L_S // 2)
        n_late = float(L_S - (L_S // 2))
        z_end = self.core.encode_seq_steps(torch.stack([x_s0, x_s1], dim=1))
        w0 = (n_init * m0.to(z_end.dtype)).unsqueeze(-1)
        w1 = (n_late * m1.to(z_end.dtype)).unsqueeze(-1)
        pooled = (z_end[:, 0, :] * w0 + z_end[:, 1, :] * w1) / (w0 + w1).clamp_min(1.0)
        h_seq = self.core.seq_norm(pooled) / math.sqrt(float(self.core.d_seq))
        return F.gelu(self.core.head[0](torch.cat([x_r3, h_seq], dim=1)))

    def forward_b3_knots(
        self,
        x_r3: torch.Tensor,
        x_s0: torch.Tensor,
        m0: torch.Tensor,
        x_s1: torch.Tensor,
        m1: torch.Tensor,
        S: int,
    ) -> torch.Tensor:
        return self.core.head[2](self.encode_hidden(x_r3, x_s0, m0, x_s1, m1, S))


class E1PhysicalEncoder(nn.Module):
    """D3 compact 49d physical encoder (49 -> 64 -> 64, GELU)."""

    def __init__(self, in_dim: int = 49, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        # B3 decoder linear head (unused in B11 TW decoder, kept symmetric if needed or attached cleanly)

    def encode_hidden(self, x_e1: torch.Tensor) -> torch.Tensor:
        return self.net(x_e1)


class BridgeB10Model(nn.Module):
    """E1 physical encoder (49 -> 64 -> 64) + D0 B3 36-knot linear decoder."""

    def __init__(self, in_dim: int = 49, hidden_dim: int = 64, k_knots: int = 36) -> None:
        super().__init__()
        self.encoder = E1PhysicalEncoder(in_dim=in_dim, hidden_dim=hidden_dim)
        self.b3_head = nn.Linear(hidden_dim, k_knots)

    def forward_b3_knots(self, x_e1: torch.Tensor) -> torch.Tensor:
        return self.b3_head(self.encoder.encode_hidden(x_e1))


class TWClosedFormDecoder(nn.Module):
    """TW closed-form 1D bounded time-warp decoder conditioned on static physics Z (13d) + rate from hidden (64d)."""

    def __init__(self, hidden_dim: int = 64, z_dim: int = 13) -> None:
        super().__init__()
        self.template = TemplateNet(z_dim=z_dim)
        self.rate_head = nn.Linear(hidden_dim, 1)
        nn.init.normal_(self.rate_head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.rate_head.bias)

        self.register_buffer("powers", torch.tensor(BASIS_POWERS, dtype=torch.float32))
        self.register_buffer("eps_p", torch.tensor([EPS_BASIS ** p for p in BASIS_POWERS], dtype=torch.float32))

    def _eval_basis(self, u: torch.Tensor) -> torch.Tensor:
        arg = torch.clamp((torch.clamp(u, min=0.0) + EPS_BASIS) ** self.powers - self.eps_p, min=0.0, max=80.0)
        return 1.0 - torch.exp(-arg)

    def forward(
        self,
        h_hid: torch.Tensor,     # [B, 64]
        z_static: torch.Tensor,  # [B, 13]
        a_S: torch.Tensor,       # [B]
        t_S: torch.Tensor,       # [B]
        h_grid: torch.Tensor,    # [H]
    ) -> Dict[str, torch.Tensor]:
        w, log_v0 = self.template(z_static)
        dlog_v = 3.5 * torch.tanh(self.rate_head(h_hid).squeeze(-1))
        log_v = torch.clamp(log_v0 + dlog_v, LOG_V_MIN, LOG_V_MAX)
        v = torch.exp(log_v)

        t_fut = t_S[:, None] + h_grid[None, :]  # [B, H]
        u_S = v[:, None, None] * (t_S[:, None, None] / T0_REF)
        u_fut = v[:, None, None] * (t_fut[:, :, None] / T0_REF)
        dB = self._eval_basis(u_fut) - self._eval_basis(u_S)  # [B, H, 4]

        delta_raw = -torch.sum(w[:, None, :] * dB, dim=-1)
        soh_raw = a_S[:, None] + delta_raw
        soh_hat = torch.clamp(soh_raw, min=0.0)
        delta_pred = soh_hat - a_S[:, None]
        return {
            "delta_pred": delta_pred,
            "delta_raw": delta_raw,
            "soh_raw": soh_raw,
            "soh_hat": soh_hat,
            "v": v,
            "log_v": log_v,
            "log_v0": log_v0,
            "dlog_v": dlog_v,
            "w": w,
        }


class BridgeB01Model(nn.Module):
    """E0 CE0 encoder + D1 TW closed-form 1D time-warp decoder."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = E0CE0Encoder()
        # Note: in B01, core.head[2] (b3 linear head) is NOT used; freeze it out of optimizer cleanly
        for p in self.encoder.core.head[2].parameters():
            p.requires_grad = False
        self.tw_decoder = TWClosedFormDecoder(hidden_dim=64, z_dim=13)

    def forward_all_prefixes(
        self,
        X_r3: torch.Tensor,      # [N, 4, 78]
        X_seq: torch.Tensor,     # [N, 98, 24]
        m_seq: torch.Tensor,     # [N, 98]
        Z_all: torch.Tensor,     # [N, 4, 13]
        a_S: torch.Tensor,       # [N, 4]
        t_S: torch.Tensor,       # [N, 4]
        h_grid: torch.Tensor,    # [H]
    ) -> Dict[str, torch.Tensor]:
        N = X_r3.shape[0]
        h_list = [
            self.encoder.encode_hidden(
                X_r3[:, si, :],
                X_seq[:, 0, :], m_seq[:, 0],
                X_seq[:, S - 3, :], m_seq[:, S - 3],
                S,
            )
            for si, S in enumerate(PREFIX_GRID)
        ]
        h_st = torch.stack(h_list, dim=1).reshape(N * 4, 64)
        out = self.tw_decoder(
            h_st,
            Z_all.reshape(N * 4, 13),
            a_S.reshape(N * 4),
            t_S.reshape(N * 4),
            h_grid,
        )
        H = h_grid.shape[0]
        return {
            "delta_pred": out["delta_pred"].reshape(N, 4, H),
            "delta_raw": out["delta_raw"].reshape(N, 4, H),
            "soh_raw": out["soh_raw"].reshape(N, 4, H),
            "v": out["v"].reshape(N, 4),
            "log_v": out["log_v"].reshape(N, 4),
            "log_v0": out["log_v0"].reshape(N, 4),
            "dlog_v": out["dlog_v"].reshape(N, 4),
        }


class BridgeB11Model(nn.Module):
    """E1 physical encoder (49 -> 64 -> 64) + D1 TW closed-form 1D time-warp decoder."""

    def __init__(self, in_dim: int = 49) -> None:
        super().__init__()
        self.encoder = E1PhysicalEncoder(in_dim=in_dim, hidden_dim=64)
        self.tw_decoder = TWClosedFormDecoder(hidden_dim=64, z_dim=13)

    def forward_all_prefixes(
        self,
        X_e1: torch.Tensor,      # [N, 4, 49]
        Z_all: torch.Tensor,     # [N, 4, 13]
        a_S: torch.Tensor,       # [N, 4]
        t_S: torch.Tensor,       # [N, 4]
        h_grid: torch.Tensor,    # [H]
    ) -> Dict[str, torch.Tensor]:
        N = X_e1.shape[0]
        h_st = self.encoder.encode_hidden(X_e1.reshape(N * 4, X_e1.shape[-1]))
        out = self.tw_decoder(
            h_st,
            Z_all.reshape(N * 4, 13),
            a_S.reshape(N * 4),
            t_S.reshape(N * 4),
            h_grid,
        )
        H = h_grid.shape[0]
        return {
            "delta_pred": out["delta_pred"].reshape(N, 4, H),
            "delta_raw": out["delta_raw"].reshape(N, 4, H),
            "soh_raw": out["soh_raw"].reshape(N, 4, H),
            "v": out["v"].reshape(N, 4),
            "log_v": out["log_v"].reshape(N, 4),
            "log_v0": out["log_v0"].reshape(N, 4),
            "dlog_v": out["dlog_v"].reshape(N, 4),
        }


# =============================================================================
# Fold Feature Builder (E1 49d Joint Standardization + Joint 13d Z)
# =============================================================================

def assemble_raw_e1_matrix(ext: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble raw unstandardized [N, 4, 49] E1 features, [N, 4, 13] Z, [N, 4] a_S, [N, 4] t_S."""
    n = ext["c_init"].size
    Z_all = np.zeros((n, 4, 13), dtype=np.float64)
    E1_all = np.zeros((n, 4, 49), dtype=np.float64)
    a_all = np.zeros((n, 4), dtype=np.float64)
    t_all = np.zeros((n, 4), dtype=np.float64)

    for si, S in enumerate(PREFIX_GRID):
        z_s = ext["z_by_S"][S]
        a_s = ext["a_S_by_S"][S][:, None]
        sdyn_s = ext["soh_dyn_by_S"][S]
        ec_s = ext["echem_by_S"][S]
        s_norm = np.full((n, 1), float(S) / 100.0, dtype=np.float64)
        e1_s = np.hstack([z_s, a_s, sdyn_s, ec_s, s_norm])
        assert e1_s.shape[1] == 49, f"Expected 49d E1 feature vector, got {e1_s.shape[1]}"

        Z_all[:, si, :] = z_s
        E1_all[:, si, :] = e1_s
        a_all[:, si] = a_s[:, 0]
        t_all[:, si] = float(S) - ext["c_init"].astype(np.float64)

    return Z_all, E1_all, a_all, t_all


def fit_apply_joint_e1_and_z(
    Z_tr_raw: np.ndarray,    # [N_tr_full, 4, 13]
    E1_tr_raw: np.ndarray,   # [N_tr_full, 4, 49]
    Z_ev_raw: np.ndarray,    # [N_ev_full, 4, 13]
    E1_ev_raw: np.ndarray,   # [N_ev_full, 4, 49]
    tr_sel: np.ndarray,
    ev_sel: np.ndarray,
) -> Dict[str, Any]:
    """Fit Z(13d) and E1(49d) standardizers STRICTLY on stacked [len(tr_sel)*4, D] so S_norm is NOT collapsed to zero."""
    nt = len(tr_sel)
    ne = len(ev_sel)
    z_tr_flat = Z_tr_raw[tr_sel].reshape(nt * 4, 13)
    e1_tr_flat = E1_tr_raw[tr_sel].reshape(nt * 4, 49)

    z_stats = fit_standardizer(z_tr_flat)
    e1_stats = fit_standardizer(e1_tr_flat)

    Z_tr_std = apply_standardizer(z_tr_flat, *z_stats).reshape(nt, 4, 13)
    E1_tr_std = apply_standardizer(e1_tr_flat, *e1_stats).reshape(nt, 4, 49)
    Z_ev_std = apply_standardizer(Z_ev_raw[ev_sel].reshape(ne * 4, 13), *z_stats).reshape(ne, 4, 13)
    E1_ev_std = apply_standardizer(E1_ev_raw[ev_sel].reshape(ne * 4, 49), *e1_stats).reshape(ne, 4, 49)

    # Hard assertion: S_norm column (index 48) MUST preserve variance across S
    sn_col = E1_tr_std[:, :, 48]
    sn_std = float(np.std(sn_col))
    sn_span = float(np.max(np.abs(sn_col[:, 3] - sn_col[:, 0])))
    assert sn_std > 0.5, f"Prefix-constant S_norm standardization collapsed! std={sn_std}"
    assert sn_span > 1.5, f"Prefix span |S=100 - S=10| too small after std: {sn_span}"

    return {
        "Z_tr": torch.from_numpy(Z_tr_std),
        "E1_tr": torch.from_numpy(E1_tr_std),
        "Z_ev": torch.from_numpy(Z_ev_std),
        "E1_ev": torch.from_numpy(E1_ev_std),
        "sn_std": sn_std,
        "sn_span": sn_span,
    }


# =============================================================================
# Gram Builder & Point-Equal Supervision Helpers
# =============================================================================

def precompute_gram_and_point_targets(
    soh_target: torch.Tensor,  # [N, 5000]
    soh_valid: torch.Tensor,   # [N, 5000] bool
    a_anchor: torch.Tensor,    # [N, 4]
    M_B3_dev: torch.Tensor,    # [36, 5000]
) -> Dict[str, Any]:
    """Build exact algebraic Gram tensors (G_all, r_all) + direct future mask/target for point-equal Change MSE."""
    N = soh_target.shape[0]
    dev = soh_target.device
    tgt_delta = torch.zeros((N, 4, MAX_TARGET_LEN), dtype=torch.float32, device=dev)
    mask_soh = torch.zeros((N, 4, MAX_TARGET_LEN), dtype=torch.bool, device=dev)
    G_list, r_list = [], []
    total_pts = 0
    for si, S in enumerate(PREFIX_GRID):
        H_len = MAX_TARGET_LEN - S
        m_s = soh_valid[:, S:]  # [N, H_len]
        y_s = torch.where(m_s, soh_target[:, S:] - a_anchor[:, si : si + 1], 0.0)
        tgt_delta[:, si, :H_len] = y_s
        mask_soh[:, si, :H_len] = m_s
        M_sub = M_B3_dev[:, :H_len]  # [36, H_len]
        r_s = y_s @ M_sub.T          # [N, 36]
        G_s = torch.einsum("nh,kh,jh->nkj", m_s.float(), M_sub, M_sub)
        G_list.append(G_s)
        r_list.append(r_s)
        total_pts += int(m_s.sum().item())

    return {
        "G_all": torch.stack(G_list, dim=1),  # [N, 4, 36, 36]
        "r_all": torch.stack(r_list, dim=1),  # [N, 4, 36]
        "tgt_delta": tgt_delta,               # [N, 4, 5000]
        "mask_soh": mask_soh,                 # [N, 4, 5000]
        "mask_f": mask_soh.float(),
        "total_pts": total_pts,
        "scale": 1.0 / max(float(total_pts), 1.0),
    }


def train_and_eval_b00(
    fold_cal: Dict[str, Any],
    gram: Dict[str, Any],
    M_B3_dev: torch.Tensor,
    seed: int,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    set_strict_fp32_determinism()
    with isolated_cpu_seed(seed):
        net = E0CE0Encoder()
    net = net.to(device)

    X_r3_tr = fold_cal["X_r3_tr"].to(device)
    X_seq_tr = fold_cal["X_seq_tr"].to(device)
    m_seq_tr = fold_cal["m_seq_tr"].to(device)
    X_r3_ev = fold_cal["X_r3_ev"].to(device)
    X_seq_ev = fold_cal["X_seq_ev"].to(device)
    m_seq_ev = fold_cal["m_seq_ev"].to(device)
    a_ev = fold_cal["a_ev"].to(device)

    G_all = gram["G_all"]
    r_all = gram["r_all"]
    scale = gram["scale"]

    params = list(net.parameters())
    opt = torch.optim.AdamW(params, lr=float(LR), weight_decay=float(WD))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=ETA_MIN)

    net.train()
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        ks = [
            net.forward_b3_knots(
                X_r3_tr[:, si, :],
                X_seq_tr[:, 0, :], m_seq_tr[:, 0],
                X_seq_tr[:, S - 3, :], m_seq_tr[:, S - 3],
                S,
            )
            for si, S in enumerate(PREFIX_GRID)
        ]
        k_st = torch.stack(ks, dim=1)  # [N, 4, 36]
        quad = (k_st.unsqueeze(2) @ G_all @ k_st.unsqueeze(3)).sum() * scale
        lin = -2.0 * (k_st * r_all).sum() * scale
        loss = quad + lin
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

    net.eval()
    with torch.no_grad():
        deltas, raw_sohs = [], []
        for si, S in enumerate(PREFIX_GRID):
            k_s = net.forward_b3_knots(
                X_r3_ev[:, si, :],
                X_seq_ev[:, 0, :], m_seq_ev[:, 0],
                X_seq_ev[:, S - 3, :], m_seq_ev[:, S - 3],
                S,
            )
            d_s = k_s @ M_B3_dev  # [N_ev, 5000]
            deltas.append(d_s)
            raw_sohs.append(a_ev[:, si : si + 1] + d_s)
        delta_arr = torch.stack(deltas, dim=1).cpu().numpy()
        soh_raw_arr = torch.stack(raw_sohs, dim=1).cpu().numpy()

    n_ev = delta_arr.shape[0]
    return {
        "delta_pred": delta_arr.astype(np.float32),
        "soh_raw": soh_raw_arr.astype(np.float32),
        "v": np.full((n_ev, 4), np.nan, dtype=np.float32),
        "log_v": np.full((n_ev, 4), np.nan, dtype=np.float32),
    }


def train_and_eval_b10(
    e1_tensors: Dict[str, Any],
    fold_cal: Dict[str, Any],
    gram: Dict[str, Any],
    M_B3_dev: torch.Tensor,
    seed: int,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    set_strict_fp32_determinism()
    with isolated_cpu_seed(seed):
        net = BridgeB10Model(in_dim=49, hidden_dim=64, k_knots=36)
    net = net.to(device)

    E1_tr = e1_tensors["E1_tr"].to(device)
    E1_ev = e1_tensors["E1_ev"].to(device)
    a_ev = fold_cal["a_ev"].to(device)

    G_all = gram["G_all"]
    r_all = gram["r_all"]
    scale = gram["scale"]

    params = list(net.parameters())
    opt = torch.optim.AdamW(params, lr=float(LR), weight_decay=float(WD))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=ETA_MIN)

    net.train()
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        k_st = net.forward_b3_knots(E1_tr)  # [N, 4, 36]
        quad = (k_st.unsqueeze(2) @ G_all @ k_st.unsqueeze(3)).sum() * scale
        lin = -2.0 * (k_st * r_all).sum() * scale
        loss = quad + lin
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

    net.eval()
    with torch.no_grad():
        k_ev = net.forward_b3_knots(E1_ev)  # [N_ev, 4, 36]
        delta_t = torch.einsum("nsk,kh->nsh", k_ev, M_B3_dev)
        soh_raw_t = a_ev[:, :, None] + delta_t
        delta_arr = delta_t.cpu().numpy()
        soh_raw_arr = soh_raw_t.cpu().numpy()

    n_ev = delta_arr.shape[0]
    return {
        "delta_pred": delta_arr.astype(np.float32),
        "soh_raw": soh_raw_arr.astype(np.float32),
        "v": np.full((n_ev, 4), np.nan, dtype=np.float32),
        "log_v": np.full((n_ev, 4), np.nan, dtype=np.float32),
    }


def train_and_eval_b01(
    fold_cal: Dict[str, Any],
    e1_tensors: Dict[str, Any],
    t_S_tr: torch.Tensor,
    t_S_ev: torch.Tensor,
    gram: Dict[str, Any],
    seed: int,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    set_strict_fp32_determinism()
    with isolated_cpu_seed(seed):
        net = BridgeB01Model()
    net = net.to(device)

    X_r3_tr = fold_cal["X_r3_tr"].to(device)
    X_seq_tr = fold_cal["X_seq_tr"].to(device)
    m_seq_tr = fold_cal["m_seq_tr"].to(device)
    Z_tr = e1_tensors["Z_tr"].to(device)
    a_tr = fold_cal["a_tr"].to(device)

    X_r3_ev = fold_cal["X_r3_ev"].to(device)
    X_seq_ev = fold_cal["X_seq_ev"].to(device)
    m_seq_ev = fold_cal["m_seq_ev"].to(device)
    Z_ev = e1_tensors["Z_ev"].to(device)
    a_ev = fold_cal["a_ev"].to(device)

    tgt_delta = gram["tgt_delta"]
    mask_f = gram["mask_f"]
    scale = gram["scale"]
    h_grid = torch.arange(1, MAX_TARGET_LEN + 1, dtype=torch.float32, device=device)

    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(LR), weight_decay=float(WD))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=ETA_MIN)

    net.train()
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        out = net.forward_all_prefixes(X_r3_tr, X_seq_tr, m_seq_tr, Z_tr, a_tr, t_S_tr, h_grid)
        diff = out["delta_pred"] - tgt_delta
        loss = torch.sum(mask_f * (diff * diff)) * scale
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

    net.eval()
    with torch.no_grad():
        out_ev = net.forward_all_prefixes(X_r3_ev, X_seq_ev, m_seq_ev, Z_ev, a_ev, t_S_ev, h_grid)
        return {
            "delta_pred": out_ev["delta_pred"].cpu().numpy().astype(np.float32),
            "soh_raw": out_ev["soh_raw"].cpu().numpy().astype(np.float32),
            "v": out_ev["v"].cpu().numpy().astype(np.float32),
            "log_v": out_ev["log_v"].cpu().numpy().astype(np.float32),
        }


def train_and_eval_b11(
    fold_cal: Dict[str, Any],
    e1_tensors: Dict[str, Any],
    t_S_tr: torch.Tensor,
    t_S_ev: torch.Tensor,
    gram: Dict[str, Any],
    seed: int,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    set_strict_fp32_determinism()
    with isolated_cpu_seed(seed):
        net = BridgeB11Model(in_dim=49)
    net = net.to(device)

    E1_tr = e1_tensors["E1_tr"].to(device)
    Z_tr = e1_tensors["Z_tr"].to(device)
    a_tr = fold_cal["a_tr"].to(device)

    E1_ev = e1_tensors["E1_ev"].to(device)
    Z_ev = e1_tensors["Z_ev"].to(device)
    a_ev = fold_cal["a_ev"].to(device)

    tgt_delta = gram["tgt_delta"]
    mask_f = gram["mask_f"]
    scale = gram["scale"]
    h_grid = torch.arange(1, MAX_TARGET_LEN + 1, dtype=torch.float32, device=device)

    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(LR), weight_decay=float(WD))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=ETA_MIN)

    net.train()
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        out = net.forward_all_prefixes(E1_tr, Z_tr, a_tr, t_S_tr, h_grid)
        diff = out["delta_pred"] - tgt_delta
        loss = torch.sum(mask_f * (diff * diff)) * scale
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

    net.eval()
    with torch.no_grad():
        out_ev = net.forward_all_prefixes(E1_ev, Z_ev, a_ev, t_S_ev, h_grid)
        return {
            "delta_pred": out_ev["delta_pred"].cpu().numpy().astype(np.float32),
            "soh_raw": out_ev["soh_raw"].cpu().numpy().astype(np.float32),
            "v": out_ev["v"].cpu().numpy().astype(np.float32),
            "log_v": out_ev["log_v"].cpu().numpy().astype(np.float32),
        }


# =============================================================================
# Physical Legality & Gate 0 Pre-flight Checks
# =============================================================================

def compute_physical_legality(
    sp_data: Dict[str, Any],
    preds_delta_map: Dict[int, np.ndarray],
    preds_soh_raw_map: Dict[int, np.ndarray],
    a_S_map: Dict[int, np.ndarray],
    v_arr: np.ndarray,  # [N, 4]
) -> Dict[str, float]:
    """Compute physical legality & stability metrics over valid points & h=5000 endpoints."""
    lv = sp_data["soh_label_valid"].numpy().astype(bool)
    eol = sp_data["eol_cycle_number"].numpy()
    n = lv.shape[0]

    total_valid_pts = 0
    raw_neg_pts = 0
    raw_over_pts = 0
    total_step_diffs = 0
    mono_viol_steps = 0
    h5000_oob = 0
    total_curves = n * len(PREFIX_GRID)

    for si, S in enumerate(PREFIX_GRID):
        H_len = MAX_TARGET_LEN - S
        dp = preds_delta_map[S][:, :H_len]
        sr = preds_soh_raw_map[S][:, :H_len]
        a_s = a_S_map[S][:, None]

        # Valid future points inside cell lifecycle (c <= eol & soh_label_valid)
        val_m = np.zeros((n, H_len), dtype=bool)
        for i in range(n):
            hi = min(H_len, max(0, int(eol[i]) - S))
            if hi > 0:
                val_m[i, :hi] = lv[i, S : S + hi]

        total_valid_pts += int(val_m.sum())
        raw_neg_pts += int(np.sum((sr < 0.0) & val_m))
        raw_over_pts += int(np.sum((sr > a_s + 1e-4) & val_m))

        # Monotonicity violation on consecutive valid trajectory points (or full valid horizon)
        if H_len > 1:
            step_m = val_m[:, :-1] & val_m[:, 1:]
            total_step_diffs += int(step_m.sum())
            mono_viol_steps += int(np.sum(((dp[:, 1:] - dp[:, :-1]) > 1e-5) & step_m))

        # Long-horizon endpoint (c = 5000 -> h = 5000 - S -> idx H_len - 1) OOB check
        end_sr = sr[:, -1]
        oob_mask = (end_sr < 0.0) | (end_sr > np.maximum(1.05, a_s[:, 0] + 0.02))
        h5000_oob += int(np.sum(oob_mask))

    fin_v = v_arr[np.isfinite(v_arr)]
    v_lo_hit = float(np.mean(fin_v <= V_MIN * 1.01) * 100.0) if fin_v.size > 0 else 0.0
    v_hi_hit = float(np.mean(fin_v >= V_MAX * 0.99) * 100.0) if fin_v.size > 0 else 0.0
    v_med = float(np.median(fin_v)) if fin_v.size > 0 else float("nan")

    return {
        "raw_neg_pct": 100.0 * float(raw_neg_pts) / max(total_valid_pts, 1),
        "raw_overshoot_pct": 100.0 * float(raw_over_pts) / max(total_valid_pts, 1),
        "mono_viol_pct": 100.0 * float(mono_viol_steps) / max(total_step_diffs, 1),
        "h5000_oob_pct": 100.0 * float(h5000_oob) / max(total_curves, 1),
        "v_lo_hit_pct": v_lo_hit,
        "v_hi_hit_pct": v_hi_hit,
        "v_med": v_med,
    }


def run_gate0_checks(
    bundle: Dict[str, Any],
    meta: Dict[str, Any],
    temp_npz: Any,
    pre: Dict[str, Any],
    ext_tr: Dict[str, Any],
    Z_tr_raw: np.ndarray,
    E1_tr_raw: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    """Verify Gate 0 engineering invariants before B00 & full 2x2 run."""
    print("\n=== Running Phase D3-Bridge Gate 0 Checks ===")
    tr_sp = bundle["train"]
    n_tr = len(tr_sp["file_name"])
    assert bundle.get("test_accessed") is False and "test" not in bundle
    assert meta.get("test_accessed") is False and "test" not in meta
    assert bool(temp_npz["test_accessed"][0]) is False

    # 1. Joint E1 standardization check (fix D3 zero-variance S_norm)
    dummy_e1 = fit_apply_joint_e1_and_z(
        Z_tr_raw, E1_tr_raw, Z_tr_raw, E1_tr_raw,
        tr_sel=np.arange(n_tr), ev_sel=np.arange(min(16, n_tr)),
    )

    # 2. Future perturbation invariance on raw E1 features
    for S in PREFIX_GRID:
        b_pert = {
            "file_name": list(tr_sp["file_name"][:6]),
            "R": tr_sp["R"][:6].clone(),
            "R_mask": tr_sp["R_mask"][:6].clone(),
            "V_seq_v3_100": tr_sp["V_seq_v3_100"][:6].clone(),
            "V_valid_v3_100": tr_sp["V_valid_v3_100"][:6].clone(),
            "q_prefix": tr_sp["q_prefix"][:6].clone(),
            "q_prefix_valid": tr_sp["q_prefix_valid"][:6].clone(),
            "cycle_valid_mask": tr_sp["cycle_valid_mask"][:6].clone(),
            "soh_label_valid": tr_sp["soh_label_valid"][:6].clone(),
        }
        if S < 100:
            b_pert["R"][:, S:] += 9.9
            b_pert["R_mask"][:, S:] = False
            b_pert["q_prefix"][:, S:] += 9.9
            b_pert["q_prefix_valid"][:, S:] = False
            b_pert["V_seq_v3_100"][:, S - 2 :] += 9.9
            b_pert["V_valid_v3_100"][:, S - 2 :] = False
        b_pert["soh_label_valid"][:, S:] = False
        m_sub = {k: v[:6] for k, v in meta["train"].items() if hasattr(v, "__len__") and len(v) == n_tr}
        r3_sub = {S2: {k: v[:6] for k, v in bundle["raw_r3_tr"][S2].items()} for S2 in PREFIX_GRID}
        ext_p = extract_z_and_echem_for_split(b_pert, m_sub, temp_npz["train_temp"][:6], r3_sub)
        for fk in ("z_by_S", "echem_by_S", "a_S_by_S", "soh_dyn_by_S"):
            a0 = ext_tr[fk][S][:6]
            a1 = ext_p[fk][S]
            both = np.isfinite(a0) & np.isfinite(a1)
            assert np.array_equal(np.isfinite(a0), np.isfinite(a1))
            maxd = float(np.max(np.abs(a0[both] - a1[both]))) if np.any(both) else 0.0
            assert maxd < 1e-7, f"Future perturbation leaked at S={S} ({fk}): {maxd}"

    # 3. Exact h=0 anchor and non-negative TW decoder contract on GPU
    tw_test = TWClosedFormDecoder().to(device)
    tw_test.eval()
    h0 = torch.tensor([0.0], device=device)
    hl = torch.arange(1, 5001, dtype=torch.float32, device=device)
    hz = torch.randn(4, 64, device=device)
    zz = torch.randn(4, 13, device=device)
    az = torch.full((4,), 0.94, device=device)
    tz = torch.tensor([8.0, 23.0, 48.0, 98.0], device=device)
    out0 = tw_test(hz, zz, az, tz, h0)
    outl = tw_test(hz, zz, az, tz, hl)
    assert float(out0["delta_raw"].abs().max().item()) < 1e-7
    assert float(outl["soh_hat"].min().item()) >= 0.0

    # 4. Exact trainable param counts across E0/E1/D0/D1
    with isolated_cpu_seed(42):
        m_b00 = E0CE0Encoder()
        m_b01 = BridgeB01Model()
        m_b10 = BridgeB10Model()
        m_b11 = BridgeB11Model()

    param_counts = {
        "B00_trainable": sum(p.numel() for p in m_b00.parameters() if p.requires_grad),
        "B01_trainable": sum(p.numel() for p in m_b01.parameters() if p.requires_grad),
        "B10_trainable": sum(p.numel() for p in m_b10.parameters() if p.requires_grad),
        "B11_trainable": sum(p.numel() for p in m_b11.parameters() if p.requires_grad),
        "E0_encoder": sum(p.numel() for p in m_b00.parameters()) - sum(p.numel() for p in m_b00.core.head[2].parameters()),
        "E1_encoder": sum(p.numel() for p in m_b10.encoder.parameters()),
        "D0_b3_head": sum(p.numel() for p in m_b00.core.head[2].parameters()),
        "D1_tw_decoder": sum(p.numel() for p in m_b11.tw_decoder.parameters()),
    }
    print(f"  [Gate 0 PASS] S_norm_std={dummy_e1['sn_std']:.4f}, S_norm_span={dummy_e1['sn_span']:.4f}, param_counts={param_counts}")
    return {
        "status": "PASS",
        "test_accessed": False,
        "s_norm_std": round(dummy_e1["sn_std"], 6),
        "s_norm_span": round(dummy_e1["sn_span"], 6),
        "future_invariance_max_diff": "<1e-7",
        "tw_h0_max_diff": round(float(out0["delta_raw"].abs().max().item()), 9),
        "param_counts": param_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase D3-Bridge: 2x2 Encoder x Decoder Cross-Attribution")
    parser.add_argument("--bundle", type=str, default=None)
    parser.add_argument("--meta", type=str, default=None)
    parser.add_argument("--temp", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="reports/tw_pgdm_d3_bridge")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--require-gpu", action="store_true", default=True)
    parser.add_argument("--expected-gpu", type=str, default="RTX A6000")
    args = parser.parse_args()

    t_start = time.perf_counter()
    bp, mp, tp = resolve_default_paths(args.bundle, args.meta, args.temp)
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    try:
        device = resolve_and_verify_device(
            args.device, require_gpu=args.require_gpu, expected_gpu_substr=args.expected_gpu
        )
    except Exception as exc:
        print(f"BLOCKED — STOP: GPU verification failed: {exc}", flush=True)
        sys.exit(2)

    dev_name, gpu_uuid = "cpu", "cpu"
    if device.type == "cuda":
        dev_name = torch.cuda.get_device_name(device.index or 0)
        props = torch.cuda.get_device_properties(device.index or 0)
        gpu_uuid = str(getattr(props, "uuid", ""))
        if not gpu_uuid:
            vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[device.index or 0]
            sp = subprocess.run(["nvidia-smi", f"--id={vis}", "--query-gpu=uuid", "--format=csv,noheader"], capture_output=True, text=True, check=False)
            gpu_uuid = sp.stdout.strip()
    hostname = socket.gethostname()
    print(f"[ENV] host={hostname}, device={device}, gpu_name={dev_name}, gpu_uuid={gpu_uuid}")

    bundle = torch.load(bp, map_location="cpu", weights_only=False)
    meta = torch.load(mp, map_location="cpu", weights_only=False)
    temp_npz = np.load(tp, allow_pickle=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    assert meta.get("test_accessed") is False and "test" not in meta
    assert bool(temp_npz["test_accessed"][0]) is False
    assert list(bundle["train"]["file_name"]) == list(meta["train"]["file_name"]) == list(temp_npz["train_files"].astype(str))
    assert list(bundle["val"]["file_name"]) == list(meta["val"]["file_name"]) == list(temp_npz["val_files"].astype(str))

    tr_sp = bundle["train"]
    va_sp = bundle["val"]
    n_tr = len(tr_sp["file_name"])
    n_va = len(va_sp["file_name"])
    assert n_tr == 578 and n_va == 183

    pre = build_raw_r3_and_seq(bundle)
    M_B3_dev = torch.tensor(pre["M_B3"], dtype=torch.float32, device=device)

    ext_tr = extract_z_and_echem_for_split(tr_sp, meta["train"], temp_npz["train_temp"], bundle["raw_r3_tr"])
    ext_va = extract_z_and_echem_for_split(va_sp, meta["val"], temp_npz["val_temp"], bundle["raw_r3_va"])
    Z_tr_raw, E1_tr_raw, _, tS_tr_raw = assemble_raw_e1_matrix(ext_tr)
    Z_va_raw, E1_va_raw, _, tS_va_raw = assemble_raw_e1_matrix(ext_va)

    gate0_receipt = run_gate0_checks(bundle, meta, temp_npz, pre, ext_tr, Z_tr_raw, E1_tr_raw, device)

    run_cfg = {
        "phase": "D3-Bridge",
        "arms": list(BRIDGE_ARMS),
        "prefixes": list(PREFIX_GRID),
        "seeds": list(SEEDS),
        "steps": STEPS,
        "lr": LR,
        "wd": WD,
        "eta_min": ETA_MIN,
        "loss": "point_equal_future_change_mse",
        "hostname": hostname,
        "gpu_name": dev_name,
        "gpu_uuid": gpu_uuid,
        "train_ordered_id_sha256": compute_ordered_id_sha256(tr_sp["file_name"]),
        "val_ordered_id_sha256": compute_ordered_id_sha256(va_sp["file_name"]),
        "data_version_hash": bundle.get("data_version_hash", ""),
        "preprocess_version_hash": compute_preprocess_version_hash(REPO_ROOT),
    }
    run_cfg["run_config_hash"] = compute_run_config_hash(run_cfg)
    print(f"[CONFIG] run_config_hash={run_cfg['run_config_hash'][:16]}")

    # Build contexts: 10 LODO folds + full-578 -> VAL_183
    dset_tr = np.asarray(tr_sp["dataset"])
    contexts: List[Tuple[str, np.ndarray, np.ndarray, str]] = [
        (f"lodo_{ds}", dset_tr != ds, dset_tr == ds, "lodo") for ds in DATASET_ORDER
    ]
    contexts.append(("full578_val", np.ones(n_tr, dtype=bool), np.ones(n_va, dtype=bool), "val"))

    # Storage buffers for all 4 arms
    preds_delta = {(sp, arm, sd): {S: np.zeros((n_tr if sp == "lodo" else n_va, MAX_TARGET_LEN), dtype=np.float32) for S in PREFIX_GRID}
                   for sp in ("lodo", "val") for arm in BRIDGE_ARMS for sd in SEEDS}
    preds_raw = {(sp, arm, sd): {S: np.zeros((n_tr if sp == "lodo" else n_va, MAX_TARGET_LEN), dtype=np.float32) for S in PREFIX_GRID}
                 for sp in ("lodo", "val") for arm in BRIDGE_ARMS for sd in SEEDS}
    lat_params = {(sp, arm, sd): {k: np.full((n_tr if sp == "lodo" else n_va, 4), np.nan, dtype=np.float32) for k in ("v", "log_v")}
                  for sp in ("lodo", "val") for arm in BRIDGE_ARMS for sd in SEEDS}

    # Pre-build per-context prepared fold tensors & Grams (cached in RAM per fold cleanly)
    def _prepare_ctx(tr_mask: np.ndarray, ev_mask: np.ndarray, eval_sp: str) -> Dict[str, Any]:
        tr_idx = np.where(tr_mask)[0]
        ev_idx = np.where(ev_mask)[0]
        ev_sp = tr_sp if eval_sp == "lodo" else va_sp
        raw_ev_sp = pre["raw_tr"] if eval_sp == "lodo" else pre["raw_va"]
        V_seq_ev = pre["V_seq_tr"] if eval_sp == "lodo" else pre["V_seq_va"]
        V_val_ev = pre["V_val_tr"] if eval_sp == "lodo" else pre["V_val_va"]
        Z_ev_in = Z_tr_raw if eval_sp == "lodo" else Z_va_raw
        E1_ev_in = E1_tr_raw if eval_sp == "lodo" else E1_va_raw
        tS_ev_in = tS_tr_raw if eval_sp == "lodo" else tS_va_raw

        fold_cal = prepare_fold_calibration_tensors(
            bundle, pre,
            tr_sp=tr_sp, ev_sp=ev_sp,
            raw_tr_sp=pre["raw_tr"], raw_ev_sp=raw_ev_sp,
            V_seq_tr_raw=pre["V_seq_tr"], V_val_tr_raw=pre["V_val_tr"],
            V_seq_ev_raw=V_seq_ev, V_val_ev_raw=V_val_ev,
            tr_idx=tr_idx, ev_idx=ev_idx,
        )
        e1_tensors = fit_apply_joint_e1_and_z(
            Z_tr_raw, E1_tr_raw, Z_ev_in, E1_ev_in, tr_sel=tr_idx, ev_sel=ev_idx
        )
        gram = precompute_gram_and_point_targets(
            fold_cal["soh_target_tr"].to(device),
            fold_cal["soh_valid_tr"].to(device),
            fold_cal["a_tr"].to(device),
            M_B3_dev,
        )
        tS_tr = torch.tensor(tS_tr_raw[tr_idx], dtype=torch.float32, device=device)
        tS_ev = torch.tensor(tS_ev_in[ev_idx], dtype=torch.float32, device=device)
        return {
            "tr_idx": tr_idx,
            "ev_idx": ev_idx,
            "eval_sp": eval_sp,
            "fold_cal": fold_cal,
            "e1_tensors": e1_tensors,
            "gram": gram,
            "tS_tr": tS_tr,
            "tS_ev": tS_ev,
        }

    # =========================================================================
    # STEP 1 (MANDATORY GATE): Run B00 FIRST & verify <= 1.0% CE0 parity
    # =========================================================================
    print("\n=== STAGE 1 (MANDATORY GATE): Running B00 (E0 + D0) across 10 LODO + VAL_183 x 2 Seeds ===")
    t_b00 = time.perf_counter()
    for ctx_name, tr_mask, ev_mask, eval_sp in contexts:
        tr_idx = np.where(tr_mask)[0]
        ev_idx = np.where(ev_mask)[0]
        b00_ckpt = runs_dir / f"B00_{ctx_name}_{run_cfg['run_config_hash'][:12]}.npz"
        if b00_ckpt.is_file():
            ck = np.load(b00_ckpt, allow_pickle=False)
            for sd in SEEDS:
                dp = ck[f"s{sd}_delta"]
                sr = ck[f"s{sd}_soh_raw"]
                for si, S in enumerate(PREFIX_GRID):
                    preds_delta[(eval_sp, "B00", sd)][S][ev_idx] = dp[:, si, :]
                    preds_raw[(eval_sp, "B00", sd)][S][ev_idx] = sr[:, si, :]
            print(f"  [B00 {ctx_name:15s}] loaded ckpt")
            continue

        ctx_d = _prepare_ctx(tr_mask, ev_mask, eval_sp)
        save_d: Dict[str, np.ndarray] = {}
        for sd in SEEDS:
            out = train_and_eval_b00(ctx_d["fold_cal"], ctx_d["gram"], M_B3_dev, sd, device)
            save_d[f"s{sd}_delta"] = out["delta_pred"]
            save_d[f"s{sd}_soh_raw"] = out["soh_raw"]
            for si, S in enumerate(PREFIX_GRID):
                preds_delta[(eval_sp, "B00", sd)][S][ev_idx] = out["delta_pred"][:, si, :]
                preds_raw[(eval_sp, "B00", sd)][S][ev_idx] = out["soh_raw"][:, si, :]
        np.savez_compressed(b00_ckpt, **save_d)
        print(f"  [B00 {ctx_name:15s}] done")

    # Verify Gate B00 strictly against HIST_CE0_REF
    a_tr_S = ext_tr["a_S_by_S"]
    a_va_S = ext_va["a_S_by_S"]
    b00_eval_cache: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for sp_lbl, sp_data, a_S_map in (("LODO_578", tr_sp, a_tr_S), ("VAL_183", va_sp, a_va_S)):
        sp_key = "lodo" if sp_lbl == "LODO_578" else "val"
        for sd in SEEDS:
            by_S = {S: evaluate_delta_at_S_exact(preds_delta[(sp_key, "B00", sd)][S], sp_data, a_S_map[S], S) for S in PREFIX_GRID}
            b00_eval_cache[(sp_lbl, sd)] = pool_multiprefix_exact(by_S, sp_data)
        b00_eval_cache[(sp_lbl, -1)] = average_seed_evals_exact(b00_eval_cache[(sp_lbl, 42)], b00_eval_cache[(sp_lbl, 2024)])

    b00_lodo_ov = summarize_subset_eval(b00_eval_cache[("LODO_578", -1)], list(tr_sp["dataset"]), ())
    b00_val_ov = summarize_subset_eval(b00_eval_cache[("VAL_183", -1)], list(va_sp["dataset"]), ())

    b00_obs = {
        "lodo_cell_chg_mse": round(b00_lodo_ov["cell_change_mse"], 7),
        "lodo_pt_chg_mse": round(b00_lodo_ov["point_change_mse"], 7),
        "lodo_pt_mape_pct": round(b00_lodo_ov["point_mape_pct"], 5),
        "val_cell_chg_mse": round(b00_val_ov["cell_change_mse"], 7),
    }
    b00_rel = {k: round(_rel_err(b00_obs[k], HIST_CE0_REF[k]) * 100.0, 4) for k in HIST_CE0_REF}
    b00_pass = all(_rel_err(b00_obs[k], HIST_CE0_REF[k]) <= GATE_B00_REL_TOL for k in HIST_CE0_REF)

    gate_b00_receipt = {
        "status": "PASS" if b00_pass else "B00_RECOVERY_FAILED — STOP",
        "elapsed_s": round(time.perf_counter() - t_b00, 2),
        "observed_2seed": b00_obs,
        "historical_ce0_ref": HIST_CE0_REF,
        "relative_error_pct": b00_rel,
        "tolerance_pct": 1.0,
    }
    print(f"\n[GATE B00] status={gate_b00_receipt['status']} | elapsed={gate_b00_receipt['elapsed_s']}s")
    print(f"  Observed : {b00_obs}")
    print(f"  CE0 Ref  : {HIST_CE0_REF}")
    print(f"  RelErr % : {b00_rel}")

    write_strict_json(
        out_dir / "d3_bridge_provenance.json",
        {"config": run_cfg, "gate0": gate0_receipt, "gate_b00": gate_b00_receipt},
    )
    if not b00_pass:
        print("B00_RECOVERY_FAILED — STOP")
        sys.exit(2)

    # =========================================================================
    # STEP 2: Run Remaining 3 Arms (B01, B10, B11) under Identical Budget & Loss
    # =========================================================================
    print("\n=== STAGE 2: Running B01, B10, B11 across 10 LODO + VAL_183 x 2 Seeds ===")
    for ctx_name, tr_mask, ev_mask, eval_sp in contexts:
        t_c = time.perf_counter()
        tr_idx = np.where(tr_mask)[0]
        ev_idx = np.where(ev_mask)[0]
        rest_ckpt = runs_dir / f"REST_{ctx_name}_{run_cfg['run_config_hash'][:12]}.npz"
        if rest_ckpt.is_file():
            ck = np.load(rest_ckpt, allow_pickle=False)
            for arm in ("B01", "B10", "B11"):
                for sd in SEEDS:
                    dp = ck[f"{arm}_s{sd}_delta"]
                    sr = ck[f"{arm}_s{sd}_soh_raw"]
                    for si, S in enumerate(PREFIX_GRID):
                        preds_delta[(eval_sp, arm, sd)][S][ev_idx] = dp[:, si, :]
                        preds_raw[(eval_sp, arm, sd)][S][ev_idx] = sr[:, si, :]
                    for lk in ("v", "log_v"):
                        lat_params[(eval_sp, arm, sd)][lk][ev_idx] = ck[f"{arm}_s{sd}_{lk}"]
            print(f"  [REST {ctx_name:15s}] loaded ckpt")
            continue

        ctx_d = _prepare_ctx(tr_mask, ev_mask, eval_sp)
        save_r: Dict[str, np.ndarray] = {}
        for sd in SEEDS:
            o01 = train_and_eval_b01(ctx_d["fold_cal"], ctx_d["e1_tensors"], ctx_d["tS_tr"], ctx_d["tS_ev"], ctx_d["gram"], sd, device)
            o10 = train_and_eval_b10(ctx_d["e1_tensors"], ctx_d["fold_cal"], ctx_d["gram"], M_B3_dev, sd, device)
            o11 = train_and_eval_b11(ctx_d["fold_cal"], ctx_d["e1_tensors"], ctx_d["tS_tr"], ctx_d["tS_ev"], ctx_d["gram"], sd, device)
            for arm, out in (("B01", o01), ("B10", o10), ("B11", o11)):
                save_r[f"{arm}_s{sd}_delta"] = out["delta_pred"]
                save_r[f"{arm}_s{sd}_soh_raw"] = out["soh_raw"]
                save_r[f"{arm}_s{sd}_v"] = out["v"]
                save_r[f"{arm}_s{sd}_log_v"] = out["log_v"]
                for si, S in enumerate(PREFIX_GRID):
                    preds_delta[(eval_sp, arm, sd)][S][ev_idx] = out["delta_pred"][:, si, :]
                    preds_raw[(eval_sp, arm, sd)][S][ev_idx] = out["soh_raw"][:, si, :]
                lat_params[(eval_sp, arm, sd)]["v"][ev_idx] = out["v"]
                lat_params[(eval_sp, arm, sd)]["log_v"][ev_idx] = out["log_v"]

        np.savez_compressed(rest_ckpt, **save_r)
        print(f"  [REST {ctx_name:15s}] finished B01/B10/B11 x 2 seeds in {time.perf_counter() - t_c:.1f}s")

    # =========================================================================
    # STEP 3: Unified Evaluation, Physical Legality, Horizon & Paired Bootstrap
    # =========================================================================
    print("\n=== Computing Unified 2x2 Evaluation & Diagnostics ===")
    summary_rows: List[Dict[str, Any]] = []
    by_ds_rows: List[Dict[str, Any]] = []
    eval_cache: Dict[Tuple[str, str, int], Dict[str, Any]] = {}

    for sp_lbl, sp_data, a_S_map in (("LODO_578", tr_sp, a_tr_S), ("VAL_183", va_sp, a_va_S)):
        sp_key = "lodo" if sp_lbl == "LODO_578" else "val"
        ds_list = list(sp_data["dataset"])
        ds_arr = np.asarray(ds_list)
        rc_arr = sp_data["right_censored"].numpy().astype(bool)

        for arm in BRIDGE_ARMS:
            seed_pooled = {}
            seed_leg = {}
            for sd in SEEDS:
                by_S_ev = {
                    S: evaluate_delta_at_S_exact(preds_delta[(sp_key, arm, sd)][S], sp_data, a_S_map[S], S)
                    for S in PREFIX_GRID
                }
                pooled = pool_multiprefix_exact(by_S_ev, sp_data)
                seed_pooled[sd] = pooled
                eval_cache[(sp_lbl, arm, sd)] = pooled

                leg = compute_physical_legality(
                    sp_data,
                    preds_delta[(sp_key, arm, sd)],
                    preds_raw[(sp_key, arm, sd)],
                    a_S_map,
                    lat_params[(sp_key, arm, sd)]["v"],
                )
                seed_leg[sd] = leg

                for S in PREFIX_GRID:
                    ov_s = by_S_ev[S]["overall"]
                    ds_s = summarize_dataset_equal(by_S_ev[S])
                    summary_rows.append(
                        {
                            "scope": sp_lbl,
                            "subset": "ALL",
                            "arm": arm,
                            "seed": str(sd),
                            "S": str(S),
                            "n_cells": int(ov_s["n_valid_cells"]),
                            "pt_mape_pct": round(ov_s["point_mape_pct"], 5),
                            "cell_mape_pct": round(ov_s["cell_mape_pct"], 5),
                            "pt_chg_mse": round(ov_s["point_change_mse"], 7),
                            "cell_chg_mse": round(ov_s["cell_change_mse"], 7),
                            "ds_macro_cell_chg_mse": round(ds_s["macro_ds_cell_chg_mse"], 7),
                            "raw_neg_pct": np.nan,
                            "raw_overshoot_pct": np.nan,
                            "mono_viol_pct": np.nan,
                            "h5000_oob_pct": np.nan,
                            "v_lo_hit_pct": np.nan,
                            "v_hi_hit_pct": np.nan,
                            "v_med": np.nan,
                        }
                    )

                for sub_lbl, excl in (("ALL", ()), ("EXCL_STANFORD2_RWTH", EXCL_STANFORD2_RWTH), ("EXCL_HUST_ISU_ILCC", EXCL_HUST_ISU_ILCC)):
                    sub = summarize_subset_eval(pooled, ds_list, excl)
                    summary_rows.append(
                        {
                            "scope": sp_lbl,
                            "subset": sub_lbl,
                            "arm": arm,
                            "seed": str(sd),
                            "S": "ALL_S",
                            "n_cells": int(np.sum(~np.isin(ds_arr, list(excl)))),
                            "pt_mape_pct": round(sub["point_mape_pct"], 5),
                            "cell_mape_pct": round(sub["cell_mape_pct"], 5),
                            "pt_chg_mse": round(sub["point_change_mse"], 7),
                            "cell_chg_mse": round(sub["cell_change_mse"], 7),
                            "ds_macro_cell_chg_mse": round(sub["macro_cell_change_mse"], 7),
                            "raw_neg_pct": round(leg["raw_neg_pct"], 4) if sub_lbl == "ALL" else np.nan,
                            "raw_overshoot_pct": round(leg["raw_overshoot_pct"], 4) if sub_lbl == "ALL" else np.nan,
                            "mono_viol_pct": round(leg["mono_viol_pct"], 4) if sub_lbl == "ALL" else np.nan,
                            "h5000_oob_pct": round(leg["h5000_oob_pct"], 3) if sub_lbl == "ALL" else np.nan,
                            "v_lo_hit_pct": round(leg["v_lo_hit_pct"], 3) if sub_lbl == "ALL" else np.nan,
                            "v_hi_hit_pct": round(leg["v_hi_hit_pct"], 3) if sub_lbl == "ALL" else np.nan,
                            "v_med": round(leg["v_med"], 4) if (sub_lbl == "ALL" and math.isfinite(leg["v_med"])) else np.nan,
                        }
                    )

            mean_pooled = average_seed_evals_exact(seed_pooled[42], seed_pooled[2024])
            eval_cache[(sp_lbl, arm, -1)] = mean_pooled
            mean_leg = {k: 0.5 * (seed_leg[42][k] + seed_leg[2024][k]) for k in seed_leg[42]}

            for sub_lbl, excl in (("ALL", ()), ("EXCL_STANFORD2_RWTH", EXCL_STANFORD2_RWTH), ("EXCL_HUST_ISU_ILCC", EXCL_HUST_ISU_ILCC)):
                sub = summarize_subset_eval(mean_pooled, ds_list, excl)
                summary_rows.append(
                    {
                        "scope": sp_lbl,
                        "subset": sub_lbl,
                        "arm": arm,
                        "seed": "mean",
                        "S": "ALL_S",
                        "n_cells": int(np.sum(~np.isin(ds_arr, list(excl)))),
                        "pt_mape_pct": round(sub["point_mape_pct"], 5),
                        "cell_mape_pct": round(sub["cell_mape_pct"], 5),
                        "pt_chg_mse": round(sub["point_change_mse"], 7),
                        "cell_chg_mse": round(sub["cell_change_mse"], 7),
                        "ds_macro_cell_chg_mse": round(sub["macro_cell_change_mse"], 7),
                        "raw_neg_pct": round(mean_leg["raw_neg_pct"], 4) if sub_lbl == "ALL" else np.nan,
                        "raw_overshoot_pct": round(mean_leg["raw_overshoot_pct"], 4) if sub_lbl == "ALL" else np.nan,
                        "mono_viol_pct": round(mean_leg["mono_viol_pct"], 4) if sub_lbl == "ALL" else np.nan,
                        "h5000_oob_pct": round(mean_leg["h5000_oob_pct"], 3) if sub_lbl == "ALL" else np.nan,
                        "v_lo_hit_pct": round(mean_leg["v_lo_hit_pct"], 3) if sub_lbl == "ALL" else np.nan,
                        "v_hi_hit_pct": round(mean_leg["v_hi_hit_pct"], 3) if sub_lbl == "ALL" else np.nan,
                        "v_med": round(mean_leg["v_med"], 4) if (sub_lbl == "ALL" and math.isfinite(mean_leg["v_med"])) else np.nan,
                    }
                )

            if np.any(rc_arr):
                rc_c_chg = 0.5 * (
                    float(np.nanmean(seed_pooled[42]["cell"]["eq_cell_chg_mse"][rc_arr & seed_pooled[42]["cell"]["valid_chg"]]))
                    + float(np.nanmean(seed_pooled[2024]["cell"]["eq_cell_chg_mse"][rc_arr & seed_pooled[2024]["cell"]["valid_chg"]]))
                )
                rc_p_map = 0.5 * (
                    100.0 * float(np.sum(seed_pooled[42]["cell"]["ape_sum"][rc_arr])) / max(int(np.sum(seed_pooled[42]["cell"]["ape_pts"][rc_arr])), 1)
                    + 100.0 * float(np.sum(seed_pooled[2024]["cell"]["ape_sum"][rc_arr])) / max(int(np.sum(seed_pooled[2024]["cell"]["ape_pts"][rc_arr])), 1)
                )
                summary_rows.append(
                    {
                        "scope": sp_lbl,
                        "subset": "RIGHT_CENSORED_ONLY",
                        "arm": arm,
                        "seed": "mean",
                        "S": "ALL_S",
                        "n_cells": int(np.sum(rc_arr)),
                        "pt_mape_pct": round(rc_p_map, 5),
                        "cell_mape_pct": np.nan,
                        "pt_chg_mse": np.nan,
                        "cell_chg_mse": round(rc_c_chg, 7),
                        "ds_macro_cell_chg_mse": np.nan,
                        "raw_neg_pct": np.nan,
                        "raw_overshoot_pct": np.nan,
                        "mono_viol_pct": np.nan,
                        "h5000_oob_pct": np.nan,
                        "v_lo_hit_pct": np.nan,
                        "v_hi_hit_pct": np.nan,
                        "v_med": np.nan,
                    }
                )

            # By-dataset table
            for ds in sorted(mean_pooled["by_dataset"].keys()):
                bd = mean_pooled["by_dataset"][ds]
                b00_ref = eval_cache[(sp_lbl, "B00", -1)]["by_dataset"][ds]
                b01_ref = eval_cache[(sp_lbl, "B01", -1)]["by_dataset"][ds] if (sp_lbl, "B01", -1) in eval_cache else None
                b10_ref = eval_cache[(sp_lbl, "B10", -1)]["by_dataset"][ds] if (sp_lbl, "B10", -1) in eval_cache else None
                m_ds = ds_arr == ds
                v_ds = np.concatenate([
                    lat_params[(sp_key, arm, 42)]["v"][m_ds].ravel(),
                    lat_params[(sp_key, arm, 2024)]["v"][m_ds].ravel(),
                ])
                fin_v_ds = v_ds[np.isfinite(v_ds)]
                by_ds_rows.append(
                    {
                        "scope": sp_lbl,
                        "arm": arm,
                        "seed": "mean",
                        "dataset": ds,
                        "n_cells": bd["n_cells"],
                        "n_right_censored": int(np.sum(rc_arr[m_ds])),
                        "pt_mape_pct": round(bd["point_mape_pct"], 5),
                        "cell_mape_pct": round(bd["cell_mape_pct"], 5),
                        "pt_chg_mse": round(bd["point_change_mse"], 7),
                        "cell_chg_mse": round(bd["cell_change_mse"], 7),
                        "delta_vs_b00_cell_chg": round(bd["cell_change_mse"] - b00_ref["cell_change_mse"], 7),
                        "delta_vs_b01_cell_chg": round(bd["cell_change_mse"] - b01_ref["cell_change_mse"], 7) if b01_ref else np.nan,
                        "delta_vs_b10_cell_chg": round(bd["cell_change_mse"] - b10_ref["cell_change_mse"], 7) if b10_ref else np.nan,
                        "v_med": round(float(np.median(fin_v_ds)), 4) if fin_v_ds.size > 0 else np.nan,
                    }
                )

    # Fixed Horizon Decomposition (LODO_578)
    hrz_rows: List[Dict[str, Any]] = []
    for arm in BRIDGE_ARMS:
        h42 = compute_fixed_horizon_metrics(tr_sp, preds_delta[("lodo", arm, 42)], a_tr_S, arm=arm)
        h24 = compute_fixed_horizon_metrics(tr_sp, preds_delta[("lodo", arm, 2024)], a_tr_S, arm=arm)
        m24 = {(r["subset"], r["S"], r["horizon"]): r for r in h24}
        for r42 in h42:
            r24 = m24[(r42["subset"], r42["S"], r42["horizon"])]
            hrz_rows.append(
                {
                    "arm": arm,
                    "seed": "mean",
                    "subset": r42["subset"],
                    "S": r42["S"],
                    "horizon": r42["horizon"],
                    "n_valid_cells": r42["n_valid_cells"],
                    "n_valid_datasets": r42["n_valid_datasets"],
                    "total_mse": round(0.5 * (r42["total_mse"] + r24["total_mse"]), 7),
                    "between_bias_mse": round(0.5 * (r42["between_bias_mse"] + r24["between_bias_mse"]), 7),
                    "within_demeaned_mse": round(0.5 * (r42["within_demeaned_mse"] + r24["within_demeaned_mse"]), 7),
                    "between_share_pct": round(0.5 * (r42["between_share_pct"] + r24["between_share_pct"]), 2),
                    "max_abs_domain_bias": round(0.5 * (r42["max_abs_domain_bias"] + r24["max_abs_domain_bias"]), 6),
                    "within_spearman_macro": round(0.5 * (r42["within_spearman_macro"] + r24["within_spearman_macro"]), 4)
                    if (math.isfinite(r42["within_spearman_macro"]) and math.isfinite(r24["within_spearman_macro"])) else np.nan,
                    "within_spearman_pooled": round(0.5 * (r42["within_spearman_pooled"] + r24["within_spearman_pooled"]), 4)
                    if (math.isfinite(r42["within_spearman_pooled"]) and math.isfinite(r24["within_spearman_pooled"])) else np.nan,
                }
            )

    # Paired Cluster Bootstrap & 810-pair Implied-EOL / Rate Diagnostics
    boot_rows: List[Dict[str, Any]] = []
    comparisons = (("B00", "B01"), ("B00", "B10"), ("B01", "B11"), ("B10", "B11"), ("B00", "B11"), ("B01", "B10"))
    for sp_lbl, sp_data in (("LODO_578", tr_sp), ("VAL_183", va_sp)):
        cids = [f"{d}_{int(c)}" for d, c in zip(sp_data["dataset"], sp_data["aging_condition_id"].numpy())]
        for base_arm, tgt_arm in comparisons:
            b_cell = eval_cache[(sp_lbl, base_arm, -1)]["cell"]
            t_cell = eval_cache[(sp_lbl, tgt_arm, -1)]["cell"]
            vc = b_cell["valid_chg"] & t_cell["valid_chg"]
            bc = paired_cluster_bootstrap(
                b_cell["eq_cell_chg_mse"][vc],
                t_cell["eq_cell_chg_mse"][vc],
                [cids[i] for i in np.where(vc)[0]],
                n_boot=10000,
                seed=2026,
            )
            boot_rows.append(
                {
                    "test_type": "trajectory_cell_chg_mse",
                    "scope": sp_lbl,
                    "comparison": f"{tgt_arm} vs {base_arm}",
                    "S": "ALL_S",
                    "metric_base": round(bc["a1_mean"], 7),
                    "metric_target": round(bc["arm_mean"], 7),
                    "diff_improvement": round(bc["paired_diff_mean"], 7),
                    "ci_lo": round(bc["ci_95_lo"], 7),
                    "ci_hi": round(bc["ci_95_hi"], 7),
                    "prob_positive_pct": round(bc["prob_positive_pct"], 2),
                    "macro7_base": np.nan,
                    "macro7_target": np.nan,
                    "notes": f"rel_imp={bc['rel_imp_pct']:+.2f}%, improved_cells={bc['improved_cells']}/{bc['n_cells']}",
                }
            )

    pairs_810 = build_810_early_similar_pairs(tr_sp)
    eol_tr = tr_sp["eol_cycle_number"].numpy()
    for si, S in enumerate(PREFIX_GRID):
        for base_arm, tgt_arm in comparisons:
            dp_b = 0.5 * (preds_delta[("lodo", base_arm, 42)][S] + preds_delta[("lodo", base_arm, 2024)][S])
            dp_t = 0.5 * (preds_delta[("lodo", tgt_arm, 42)][S] + preds_delta[("lodo", tgt_arm, 2024)][S])
            eol_b = compute_implied_eol_batch(dp_b, a_tr_S[S], S)
            eol_t = compute_implied_eol_batch(dp_t, a_tr_S[S], S)
            r_eol = eval_810_pairs_rate_vs_eol(pairs_810, eol_tr, eol_b, eol_t, higher_is_longer=True, n_boot=2000, seed=42)
            boot_rows.append(
                {
                    "test_type": "pair810_implied_eol_ordering",
                    "scope": "LODO_810_PAIRS",
                    "comparison": f"{tgt_arm} vs {base_arm}",
                    "S": str(S),
                    "metric_base": round(r_eol["acc_base"], 4),
                    "metric_target": round(r_eol["acc_echem"], 4),
                    "diff_improvement": round(r_eol["delta_acc"], 4),
                    "ci_lo": round(r_eol["delta_ci_lo"], 4),
                    "ci_hi": round(r_eol["delta_ci_hi"], 4),
                    "prob_positive_pct": np.nan,
                    "macro7_base": round(r_eol["macro7_acc_base"], 4),
                    "macro7_target": round(r_eol["macro7_acc_echem"], 4),
                    "notes": f"implied EOL_hat ordering; target CI=[{r_eol['acc_echem_ci_lo']:.4f},{r_eol['acc_echem_ci_hi']:.4f}]",
                }
            )
            if base_arm in ("B01", "B11") and tgt_arm in ("B01", "B11"):
                lv_b = 0.5 * (lat_params[("lodo", base_arm, 42)]["log_v"][:, si] + lat_params[("lodo", base_arm, 2024)]["log_v"][:, si])
                lv_t = 0.5 * (lat_params[("lodo", tgt_arm, 42)]["log_v"][:, si] + lat_params[("lodo", tgt_arm, 2024)]["log_v"][:, si])
                r_rate = eval_810_pairs_rate_vs_eol(pairs_810, eol_tr, lv_b, lv_t, higher_is_longer=False, n_boot=2000, seed=42)
                boot_rows.append(
                    {
                        "test_type": "pair810_rate_ordering",
                        "scope": "LODO_810_PAIRS",
                        "comparison": f"{tgt_arm} vs {base_arm}",
                        "S": str(S),
                        "metric_base": round(r_rate["acc_base"], 4),
                        "metric_target": round(r_rate["acc_echem"], 4),
                        "diff_improvement": round(r_rate["delta_acc"], 4),
                        "ci_lo": round(r_rate["delta_ci_lo"], 4),
                        "ci_hi": round(r_rate["delta_ci_hi"], 4),
                        "prob_positive_pct": np.nan,
                        "macro7_base": round(r_rate["macro7_acc_base"], 4),
                        "macro7_target": round(r_rate["macro7_acc_echem"], 4),
                        "notes": f"rate v_i ordering; target CI=[{r_rate['acc_echem_ci_lo']:.4f},{r_rate['acc_echem_ci_hi']:.4f}]",
                    }
                )

    _write_csv(out_dir / "d3_bridge_summary.csv", summary_rows)
    _write_csv(out_dir / "d3_bridge_by_dataset.csv", by_ds_rows)
    _write_csv(out_dir / "d3_bridge_horizon_decomposition.csv", hrz_rows)
    _write_csv(out_dir / "d3_bridge_paired_bootstrap.csv", boot_rows)

    # Save complete 2x2 factorial attribution summary into provenance JSON
    def _get_mean_all(sp_lbl: str, arm: str) -> Dict[str, Any]:
        for r in summary_rows:
            if r["scope"] == sp_lbl and r["subset"] == "ALL" and r["arm"] == arm and r["seed"] == "mean" and r["S"] == "ALL_S":
                return r
        raise KeyError((sp_lbl, arm))

    lodo_2x2 = {arm: _get_mean_all("LODO_578", arm) for arm in BRIDGE_ARMS}
    val_2x2 = {arm: _get_mean_all("VAL_183", arm) for arm in BRIDGE_ARMS}
    attribution_2x2 = {
        "lodo_decoder_effect_under_E0_B01_minus_B00": round(lodo_2x2["B01"]["cell_chg_mse"] - lodo_2x2["B00"]["cell_chg_mse"], 7),
        "lodo_decoder_effect_under_E1_B11_minus_B10": round(lodo_2x2["B11"]["cell_chg_mse"] - lodo_2x2["B10"]["cell_chg_mse"], 7),
        "lodo_encoder_effect_under_D0_B10_minus_B00": round(lodo_2x2["B10"]["cell_chg_mse"] - lodo_2x2["B00"]["cell_chg_mse"], 7),
        "lodo_encoder_effect_under_D1_B11_minus_B01": round(lodo_2x2["B11"]["cell_chg_mse"] - lodo_2x2["B01"]["cell_chg_mse"], 7),
        "val_decoder_effect_under_E0_B01_minus_B00": round(val_2x2["B01"]["cell_chg_mse"] - val_2x2["B00"]["cell_chg_mse"], 7),
        "val_decoder_effect_under_E1_B11_minus_B10": round(val_2x2["B11"]["cell_chg_mse"] - val_2x2["B10"]["cell_chg_mse"], 7),
        "val_encoder_effect_under_D0_B10_minus_B00": round(val_2x2["B10"]["cell_chg_mse"] - val_2x2["B00"]["cell_chg_mse"], 7),
        "val_encoder_effect_under_D1_B11_minus_B01": round(val_2x2["B11"]["cell_chg_mse"] - val_2x2["B01"]["cell_chg_mse"], 7),
    }

    write_strict_json(
        out_dir / "d3_bridge_provenance.json",
        {
            "config": run_cfg,
            "gate0": gate0_receipt,
            "gate_b00": gate_b00_receipt,
            "hist_ce0_ref": HIST_CE0_REF,
            "hist_c2_gpu_ref": HIST_C2_GPU_REF,
            "lodo_2x2": lodo_2x2,
            "val_2x2": val_2x2,
            "attribution_2x2": attribution_2x2,
            "total_elapsed_s": round(time.perf_counter() - t_start, 2),
        },
    )

    print("\n=== Phase D3-Bridge 2x2 Summary (2-seed mean, ALL_S) ===")
    for sp_lbl in ("LODO_578", "VAL_183"):
        for arm in BRIDGE_ARMS:
            r = _get_mean_all(sp_lbl, arm)
            print(
                f"  {sp_lbl:8s} {arm:4s} | CellChg={r['cell_chg_mse']:.7f} PtChg={r['pt_chg_mse']:.7f} "
                f"PtMAPE={r['pt_mape_pct']:.4f}% MacroCellChg={r['ds_macro_cell_chg_mse']:.7f} | "
                f"neg={r['raw_neg_pct']:.3f}% over={r['raw_overshoot_pct']:.3f}% mono={r['mono_viol_pct']:.3f}% h5k_oob={r['h5000_oob_pct']:.2f}%"
            )
    print(f"\n[DONE] Phase D3-Bridge completed in {time.perf_counter() - t_start:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()

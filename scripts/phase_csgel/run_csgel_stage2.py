#!/usr/bin/env python3
"""CSGEL Stage 2: Designated Server RTX A6000 Decisive 3-Arm Experiment (A, B, C).

Research Hypothesis:
  Condition- and degradation-state-guided low-rank modulation (CSGEL) on top of
  Quantile-VRCSS (delta_p) improves cross-domain electrochemical transferability over
  both raw CE0 (Arm A) and unconditioned Quantile-VRCSS shared mapping (Arm B).

Locked Architecture & Strict Protocol:
  - Designated Server GPU ONLY (--require-gpu --expected-gpu "RTX A6000").
  - Test set STRICTLY sealed (test_accessed == False everywhere).
  - Equal AdamW(lr=0.003, weight_decay=1.0), CosineAnnealingLR(T_max=400, eta_min=1e-4),
    400 steps, clip_grad_norm_(1.0), exact Gram Future Change MSE loss across all 3 arms.
  - Strict parameter-matched low-rank conditioning (R=2, +962 new params < 2,000):
      Arm A: CE0 + B3 (11,052 params)
      Arm B: CE0 + Quantile-VRCSS shared mapping:   u = W0(e) + U(V(e) + gamma(c))           (12,014 params)
      Arm C: CE0 + CSGEL conditioned interaction:   u = W0(e) + U(V(e) + gamma(c) + gamma*V(e)) (12,014 params)
    ONLY g[-1] (the output layer of gamma(c)) is zero-initialized.
  - Arm A runs FIRST as Gate A (<= 1.0% rel error vs historical CE0); STOP immediately if failed.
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
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Stub optional lightgbm cleanly for BARRE server environment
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
    DATASET_ORDER,
    compute_implied_eol_batch,
    eval_810_pairs_rate_vs_eol,
    extract_z_and_echem_for_split,
    resolve_default_paths,
)
from scripts.phase_d3_bridge.run_d3_bridge import precompute_gram_and_point_targets
from scripts.phaseband_mamba_phase2b.closure_audit import paired_cluster_bootstrap
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

CSGEL_ARMS: Tuple[str, ...] = ("A", "B", "C")
SEEDS: Tuple[int, ...] = (42, 2024)
STEPS = CAL_STEPS       # 400
LR = CAL_LR             # 3e-3
WD = CAL_WD             # 1.0
ETA_MIN = 1e-4

RANK_R = 2
D_E = 8
D_Z = 13
D_S = 3
D_C = D_Z + D_S         # 16
D_HID = 64

HIST_CE0_REF = {
    "lodo_cell_chg_mse": 0.0018448,
    "lodo_pt_chg_mse": 0.0026185,
    "lodo_pt_mape_pct": 4.07831,
    "val_cell_chg_mse": 0.0008253,
}
GATE_A_REL_TOL = 0.01


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _rel_err(val: float, ref: float) -> float:
    return abs(float(val) - float(ref)) / max(abs(float(ref)), 1e-12)


# =============================================================================
# Robust Source-Fold Standardization & Input Construction
# =============================================================================

def _fit_robust_stats(arr_flat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fit median and max(IQR/1.349, std, 1e-4) strictly on source-fold valid rows."""
    med = np.nanmedian(arr_flat, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    imp = np.where(np.isfinite(arr_flat), arr_flat, med[None, :])
    q75 = np.percentile(imp, 75, axis=0)
    q25 = np.percentile(imp, 25, axis=0)
    iqr_scale = (q75 - q25) / 1.349
    std_scale = np.std(imp, axis=0)
    scale = np.maximum(np.maximum(iqr_scale, std_scale), 1e-4)
    return med, scale


def _apply_robust_bounded(arr: np.ndarray, med: np.ndarray, scale: np.ndarray, bound: float = 3.0) -> np.ndarray:
    imp = np.where(np.isfinite(arr), arr, med[None, :])
    z = (imp - med[None, :]) / scale[None, :]
    return (bound * np.tanh(z / bound)).astype(np.float32)


def build_raw_csgel_arrays(
    ext: Dict[str, Any],
    a1: np.ndarray,
    dp_by_S: np.ndarray,       # [N, 4, 8]
    dp_valid: np.ndarray,      # [N, 4] bool
) -> Dict[str, np.ndarray]:
    """Build unstandardized [N, 4, 8] e=Delta_p, [N, 4, 13] z, and [N, 4, 3] s=[a1-aS, aS-0.80, log(S)]."""
    n = a1.size
    e_raw = np.where(dp_valid[:, :, None], dp_by_S.astype(np.float64), np.nan)
    z_raw = np.zeros((n, 4, D_Z), dtype=np.float64)
    s_raw = np.zeros((n, 4, D_S), dtype=np.float64)

    for si, S in enumerate(PREFIX_GRID):
        z_raw[:, si, :] = ext["z_by_S"][S]
        a_s = ext["a_S_by_S"][S]
        s_raw[:, si, 0] = a1.astype(np.float64) - a_s
        s_raw[:, si, 1] = a_s - 0.80
        s_raw[:, si, 2] = math.log(float(S))

    return {"e_raw": e_raw, "z_raw": z_raw, "s_raw": s_raw}


def fit_apply_csgel_fold_tensors(
    raw_tr: Dict[str, np.ndarray],
    raw_ev: Dict[str, np.ndarray],
    tr_sel: np.ndarray,
    ev_sel: np.ndarray,
) -> Dict[str, Any]:
    """Fit all CSGEL e/z/s standardization strictly on outer source-fold tr_sel."""
    nt = len(tr_sel)
    ne = len(ev_sel)

    # 1. e = Delta_p [N*4, 8]
    e_tr_flat = raw_tr["e_raw"][tr_sel].reshape(nt * 4, D_E)
    e_ev_flat = raw_ev["e_raw"][ev_sel].reshape(ne * 4, D_E)
    e_med, e_scale = _fit_robust_stats(e_tr_flat)
    E_tr = _apply_robust_bounded(e_tr_flat, e_med, e_scale, bound=3.0).reshape(nt, 4, D_E)
    E_ev = _apply_robust_bounded(e_ev_flat, e_med, e_scale, bound=3.0).reshape(ne, 4, D_E)

    # 2. z [N*4, 13]: cols 0..4 (chem one-hots) & col 12 (temp_is_finite) stay {0,1}; cols 5..11 continuous bounded via tanh(z/3)
    cont_cols = [5, 6, 7, 8, 9, 10, 11]
    z_tr_flat = raw_tr["z_raw"][tr_sel].reshape(nt * 4, D_Z)
    z_ev_flat = raw_ev["z_raw"][ev_sel].reshape(ne * 4, D_Z)
    zc_med, zc_scale = _fit_robust_stats(z_tr_flat[:, cont_cols])
    Z_tr = z_tr_flat.astype(np.float32).copy()
    Z_ev = z_ev_flat.astype(np.float32).copy()
    Z_tr[:, cont_cols] = _apply_robust_bounded(z_tr_flat[:, cont_cols], zc_med, zc_scale, bound=1.0)
    Z_ev[:, cont_cols] = _apply_robust_bounded(z_ev_flat[:, cont_cols], zc_med, zc_scale, bound=1.0)
    Z_tr = Z_tr.reshape(nt, 4, D_Z)
    Z_ev = Z_ev.reshape(ne, 4, D_Z)

    # 3. s [N*4, 3]: [a1-aS, aS-0.80, log(S)], fit jointly across all 4 S
    s_tr_flat = raw_tr["s_raw"][tr_sel].reshape(nt * 4, D_S)
    s_ev_flat = raw_ev["s_raw"][ev_sel].reshape(ne * 4, D_S)
    s_med, s_scale = _fit_robust_stats(s_tr_flat)
    S_tr = _apply_robust_bounded(s_tr_flat, s_med, s_scale, bound=1.0).reshape(nt, 4, D_S)
    S_ev = _apply_robust_bounded(s_ev_flat, s_med, s_scale, bound=1.0).reshape(ne, 4, D_S)

    # Guard against prefix collapse on log(S)
    ls_std = float(np.std(S_tr[:, :, 2]))
    ls_span = float(np.max(np.abs(S_tr[:, 3, 2] - S_tr[:, 0, 2])))
    assert ls_std > 0.3 and ls_span > 0.8, f"State log(S) standardization collapsed: std={ls_std}, span={ls_span}"

    C_tr = np.concatenate([Z_tr, S_tr], axis=-1)
    C_ev = np.concatenate([Z_ev, S_ev], axis=-1)
    return {
        "E_tr": torch.from_numpy(E_tr),
        "C_tr": torch.from_numpy(C_tr),
        "E_ev": torch.from_numpy(E_ev),
        "C_ev": torch.from_numpy(C_ev),
        "logS_std": ls_std,
        "logS_span": ls_span,
    }


# =============================================================================
# Models: Arm A (CE0), Arm B (Shared VRCSS Mapping), Arm C (CSGEL Interaction)
# =============================================================================

class CSGELModule(nn.Module):
    """Parameter-matched low-rank R=2 conditioning module (+962 trainable params < 2,000)."""

    def __init__(self, interact: bool) -> None:
        super().__init__()
        self.interact = bool(interact)
        self.W0 = nn.Linear(D_E, D_HID, bias=False)       # 8 * 64 = 512
        self.V = nn.Linear(D_E, RANK_R, bias=False)       # 8 * 2  = 16
        self.U = nn.Linear(RANK_R, D_HID, bias=False)     # 2 * 64 = 128
        self.g = nn.Sequential(                           # 16*16+16 + 16*2+2 = 306
            nn.Linear(D_C, 16),
            nn.GELU(),
            nn.Linear(16, RANK_R),
        )
        with torch.no_grad():
            nn.init.normal_(self.W0.weight, std=0.02)
            nn.init.normal_(self.V.weight, std=0.10)      # Non-zero V
            nn.init.normal_(self.U.weight, std=0.05)      # Non-zero U
            # ONLY output layer of gamma(c) is zero-initialized -> B & C match identically at step 0
            nn.init.zeros_(self.g[2].weight)
            nn.init.zeros_(self.g[2].bias)

    def forward(self, e: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        v_e = self.V(e)                                   # [B, 2]
        gamma = 0.25 * torch.tanh(self.g(c))              # [B, 2]
        inter = (gamma * v_e) if self.interact else 0.0
        u = self.W0(e) + self.U(v_e + gamma + inter)      # [B, 64]
        return u, gamma, v_e


class CSGELCalibrationModel(nn.Module):
    """Unified Arm A / B / C calibration network sharing exact CE0 C2SeqPoolNet backbone."""

    def __init__(self, arm: str) -> None:
        super().__init__()
        assert arm in CSGEL_ARMS
        self.arm = arm
        # Always initialize CE0 core first under RNG isolation for exact Arm A weight parity
        self.core = C2SeqPoolNet(
            d_c1=78,
            d_step=24,
            d_seq=D_SEQ,
            h_phi=H_PHI,
            hidden_dim=D_HID,
            k_knots=36,
        )
        if arm in ("B", "C"):
            self.csgel = CSGELModule(interact=(arm == "C"))
        else:
            self.csgel = None

    def forward_b3_knots(
        self,
        x_r3: torch.Tensor,
        x_s0: torch.Tensor,
        m0: torch.Tensor,
        x_s1: torch.Tensor,
        m1: torch.Tensor,
        S: int,
        e: Optional[torch.Tensor] = None,
        c: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        L_S = int(S) - 2
        n_init = float(L_S // 2)
        n_late = float(L_S - (L_S // 2))
        z_end = self.core.encode_seq_steps(torch.stack([x_s0, x_s1], dim=1))
        w0 = (n_init * m0.to(z_end.dtype)).unsqueeze(-1)
        w1 = (n_late * m1.to(z_end.dtype)).unsqueeze(-1)
        pooled = (z_end[:, 0, :] * w0 + z_end[:, 1, :] * w1) / (w0 + w1).clamp_min(1.0)
        h_seq = self.core.seq_norm(pooled) / math.sqrt(float(self.core.d_seq))
        h_hid = F.gelu(self.core.head[0](torch.cat([x_r3, h_seq], dim=1)))

        if self.csgel is not None:
            assert e is not None and c is not None
            u, gamma, _ = self.csgel(e, c)
            h_fused = h_hid + u
        else:
            h_fused = h_hid
            gamma = None
        return self.core.head[2](h_fused), gamma


def train_and_eval_arm(
    arm: str,
    fold_cal: Dict[str, Any],
    csgel_t: Dict[str, Any],
    gram: Dict[str, Any],
    M_B3_dev: torch.Tensor,
    seed: int,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    set_strict_fp32_determinism()
    with isolated_cpu_seed(seed):
        net = CSGELCalibrationModel(arm)
    net = net.to(device)

    X_r3_tr = fold_cal["X_r3_tr"].to(device)
    X_seq_tr = fold_cal["X_seq_tr"].to(device)
    m_seq_tr = fold_cal["m_seq_tr"].to(device)
    E_tr = csgel_t["E_tr"].to(device)
    C_tr = csgel_t["C_tr"].to(device)

    X_r3_ev = fold_cal["X_r3_ev"].to(device)
    X_seq_ev = fold_cal["X_seq_ev"].to(device)
    m_seq_ev = fold_cal["m_seq_ev"].to(device)
    E_ev = csgel_t["E_ev"].to(device)
    C_ev = csgel_t["C_ev"].to(device)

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
                e=E_tr[:, si, :],
                c=C_tr[:, si, :],
            )[0]
            for si, S in enumerate(PREFIX_GRID)
        ]
        k_st = torch.stack(ks, dim=1)
        quad = (k_st.unsqueeze(2) @ G_all @ k_st.unsqueeze(3)).sum() * scale
        lin = -2.0 * (k_st * r_all).sum() * scale
        loss = quad + lin
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

    net.eval()
    n_ev = X_r3_ev.shape[0]
    gammas = np.zeros((n_ev, 4, RANK_R), dtype=np.float32)
    with torch.no_grad():
        deltas = []
        for si, S in enumerate(PREFIX_GRID):
            k_s, g_s = net.forward_b3_knots(
                X_r3_ev[:, si, :],
                X_seq_ev[:, 0, :], m_seq_ev[:, 0],
                X_seq_ev[:, S - 3, :], m_seq_ev[:, S - 3],
                S,
                e=E_ev[:, si, :],
                c=C_ev[:, si, :],
            )
            deltas.append(k_s @ M_B3_dev)
            if g_s is not None:
                gammas[:, si, :] = g_s.cpu().numpy()
        delta_arr = torch.stack(deltas, dim=1).cpu().numpy().astype(np.float32)

    return {"delta_pred": delta_arr, "gamma": gammas}


# =============================================================================
# Pre-Run GPU Smoke Checks (Parameter Match, Zero-Init Equivalence, Non-Zero Grads)
# =============================================================================

def run_gpu_smoke_checks(device: torch.device) -> Dict[str, Any]:
    set_strict_fp32_determinism()
    with isolated_cpu_seed(42):
        m_a = CSGELCalibrationModel("A").to(device)
    with isolated_cpu_seed(42):
        m_b = CSGELCalibrationModel("B").to(device)
    with isolated_cpu_seed(42):
        m_c = CSGELCalibrationModel("C").to(device)

    pa = sum(p.numel() for p in m_a.parameters() if p.requires_grad)
    pb = sum(p.numel() for p in m_b.parameters() if p.requires_grad)
    pc = sum(p.numel() for p in m_c.parameters() if p.requires_grad)
    new_p = pb - pa
    assert pb == pc, f"Parameter mismatch between B ({pb}) and C ({pc})!"
    assert new_p < 2000, f"Added parameters {new_p} >= 2000 limit!"

    xr = torch.randn(12, 78, device=device)
    x0 = torch.randn(12, 24, device=device)
    m0 = torch.ones(12, dtype=torch.bool, device=device)
    x1 = torch.randn(12, 24, device=device)
    m1 = torch.ones(12, dtype=torch.bool, device=device)
    e = torch.randn(12, D_E, device=device)
    c = torch.randn(12, D_C, device=device)
    tgt = torch.randn(12, 36, device=device)

    with torch.no_grad():
        kb0, gb0 = m_b.forward_b3_knots(xr, x0, m0, x1, m1, 10, e=e, c=c)
        kc0, gc0 = m_c.forward_b3_knots(xr, x0, m0, x1, m1, 10, e=e, c=c)
        diff_step0 = float((kb0 - kc0).abs().max().item())
        max_gamma0 = float(gc0.abs().max().item())
    assert diff_step0 == 0.0 and max_gamma0 == 0.0, f"B/C step-0 equivalence failed: diff={diff_step0}, gamma={max_gamma0}"

    # Verify non-zero learning gradient on g[-1] at Step 1, and non-zero gradient on g[0] + interaction term at Step 2
    opt_c = torch.optim.AdamW(m_c.parameters(), lr=LR, weight_decay=WD)
    opt_c.zero_grad(set_to_none=True)
    kc1, _ = m_c.forward_b3_knots(xr, x0, m0, x1, m1, 10, e=e, c=c)
    loss1 = F.mse_loss(kc1, tgt)
    loss1.backward()
    g_out_step1 = float(m_c.csgel.g[2].weight.grad.abs().max().item())
    assert g_out_step1 > 0.0, "Zero gradient on g[-1] at step 1!"
    opt_c.step()

    opt_c.zero_grad(set_to_none=True)
    kc2, gc2 = m_c.forward_b3_knots(xr, x0, m0, x1, m1, 10, e=e, c=c)
    loss2 = F.mse_loss(kc2, tgt)
    loss2.backward()
    g_hid_step2 = float(m_c.csgel.g[0].weight.grad.abs().max().item())
    v_grad_step2 = float(m_c.csgel.V.weight.grad.abs().max().item())
    assert g_hid_step2 > 0.0 and v_grad_step2 > 0.0, "Zero gradient on g[0] or V at step 2!"

    # Isolate ONLY the multiplicative interaction term gamma * V(e) and verify non-zero grad wrt V and g
    opt_c.zero_grad(set_to_none=True)
    _, gamma_2, v_e_2 = m_c.csgel(e, c)
    inter_only = m_c.csgel.U(gamma_2 * v_e_2)
    inter_only.square().sum().backward()
    inter_grad_g = float(m_c.csgel.g[2].weight.grad.abs().max().item())
    inter_grad_v = float(m_c.csgel.V.weight.grad.abs().max().item())
    assert inter_grad_g > 0.0 and inter_grad_v > 0.0, "Multiplicative interaction gradient is zero!"

    res = {
        "status": "PASS",
        "params_A": pa,
        "params_B": pb,
        "params_C": pc,
        "new_params": new_p,
        "step0_max_diff_B_C": diff_step0,
        "step1_g_out_grad": round(g_out_step1, 6),
        "step2_g_hid_grad": round(g_hid_step2, 6),
        "step2_V_grad": round(v_grad_step2, 6),
        "inter_only_grad_g": round(inter_grad_g, 6),
        "inter_only_grad_V": round(inter_grad_v, 6),
    }
    print(f"[GPU SMOKE CHECK PASS] {res}")
    return res


def _add_summary(
    rows: List[Dict[str, Any]],
    *,
    scope: str,
    eval_regime: str,
    subset: str,
    arm: str,
    seed: str,
    S: str,
    n_cells: int,
    pt_mape_pct: Any = "",
    cell_mape_pct: Any = "",
    pt_chg_mse: Any = "",
    cell_chg_mse: Any = "",
    ds_macro_cell_chg_mse: Any = "",
    gamma_rms: Any = "",
    notes: str = "",
) -> None:
    rows.append(
        {
            "scope": scope,
            "eval_regime": eval_regime,
            "subset": subset,
            "arm": arm,
            "seed": seed,
            "S": S,
            "n_cells": n_cells,
            "pt_mape_pct": pt_mape_pct,
            "cell_mape_pct": cell_mape_pct,
            "pt_chg_mse": pt_chg_mse,
            "cell_chg_mse": cell_chg_mse,
            "ds_macro_cell_chg_mse": ds_macro_cell_chg_mse,
            "gamma_rms": gamma_rms,
            "notes": notes,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="CSGEL Stage 2: 3-Arm GPU Experiment on RTX A6000")
    parser.add_argument("--bundle", type=str, required=True)
    parser.add_argument("--meta", type=str, required=True)
    parser.add_argument("--temp", type=str, required=True)
    parser.add_argument("--stage1-cache", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/csgel")
    parser.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/csgel")
    parser.add_argument("--prov-json", type=str, default="/data1/chen_home/phase6_ce_mamba/tmp/csgel_provenance.json")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--require-gpu", action="store_true", default=True)
    parser.add_argument("--expected-gpu", type=str, default="RTX A6000")
    args = parser.parse_args()

    t_start = time.perf_counter()
    out_dir = Path(args.out_dir)
    runs_dir = Path(args.runs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    Path(args.prov_json).parent.mkdir(parents=True, exist_ok=True)

    device = resolve_and_verify_device(args.device, require_gpu=args.require_gpu, expected_gpu_substr=args.expected_gpu)
    dev_name = torch.cuda.get_device_name(device.index or 0) if device.type == "cuda" else "cpu"
    props = torch.cuda.get_device_properties(device.index or 0) if device.type == "cuda" else None
    gpu_uuid = str(getattr(props, "uuid", "")) if props else "cpu"
    if device.type == "cuda" and not gpu_uuid:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[device.index or 0]
        sp = subprocess.run(["nvidia-smi", f"--id={vis}", "--query-gpu=uuid", "--format=csv,noheader"], capture_output=True, text=True, check=False)
        gpu_uuid = sp.stdout.strip()
    hostname = socket.gethostname()
    print(f"[ENV] host={hostname}, device={device}, gpu_name={dev_name}, gpu_uuid={gpu_uuid}")

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    meta = torch.load(args.meta, map_location="cpu", weights_only=False)
    temp_npz = np.load(args.temp, allow_pickle=False)
    st1 = np.load(args.stage1_cache, allow_pickle=False)

    assert bundle.get("test_accessed") is False and "test" not in bundle
    assert meta.get("test_accessed") is False and "test" not in meta
    assert bool(temp_npz["test_accessed"][0]) is False
    assert bool(st1["test_accessed"][0]) is False
    assert list(bundle["train"]["file_name"]) == list(meta["train"]["file_name"]) == list(temp_npz["train_files"].astype(str))
    assert list(bundle["val"]["file_name"]) == list(meta["val"]["file_name"]) == list(temp_npz["val_files"].astype(str))
    assert compute_ordered_id_sha256(bundle["train"]["file_name"]) == str(st1["train_ordered_id_sha256"][0])
    assert compute_ordered_id_sha256(bundle["val"]["file_name"]) == str(st1["val_ordered_id_sha256"][0])

    tr_sp = bundle["train"]
    va_sp = bundle["val"]
    n_tr, n_va = len(tr_sp["file_name"]), len(va_sp["file_name"])
    assert n_tr == 578 and n_va == 183

    smoke_receipt = run_gpu_smoke_checks(device)

    pre = build_raw_r3_and_seq(bundle)
    M_B3_dev = torch.tensor(pre["M_B3"], dtype=torch.float32, device=device)

    ext_tr = extract_z_and_echem_for_split(tr_sp, meta["train"], temp_npz["train_temp"], bundle["raw_r3_tr"])
    ext_va = extract_z_and_echem_for_split(va_sp, meta["val"], temp_npz["val_temp"], bundle["raw_r3_va"])

    raw_csgel_tr = build_raw_csgel_arrays(ext_tr, st1["train_a1"], st1["train_dp_by_S"], st1["train_dp_valid_by_S"])
    raw_csgel_va = build_raw_csgel_arrays(ext_va, st1["val_a1"], st1["val_dp_by_S"], st1["val_dp_valid_by_S"])

    run_cfg = {
        "phase": "CSGEL_Stage2",
        "arms": list(CSGEL_ARMS),
        "prefixes": list(PREFIX_GRID),
        "seeds": list(SEEDS),
        "steps": STEPS,
        "lr": LR,
        "wd": WD,
        "eta_min": ETA_MIN,
        "rank_R": RANK_R,
        "hostname": hostname,
        "gpu_name": dev_name,
        "gpu_uuid": gpu_uuid,
        "train_ordered_id_sha256": str(st1["train_ordered_id_sha256"][0]),
        "val_ordered_id_sha256": str(st1["val_ordered_id_sha256"][0]),
        "preprocess_version_hash": compute_preprocess_version_hash(REPO_ROOT),
    }
    run_cfg["run_config_hash"] = compute_run_config_hash(run_cfg)
    print(f"[CONFIG] run_config_hash={run_cfg['run_config_hash'][:16]}")

    dset_tr = np.asarray(tr_sp["dataset"])
    contexts: List[Tuple[str, np.ndarray, np.ndarray, str]] = [
        (f"lodo_{ds}", dset_tr != ds, dset_tr == ds, "lodo") for ds in DATASET_ORDER
    ]
    contexts.append(("full578_val", np.ones(n_tr, dtype=bool), np.ones(n_va, dtype=bool), "val"))

    preds_delta = {(sp, arm, sd): {S: np.zeros((n_tr if sp == "lodo" else n_va, MAX_TARGET_LEN), dtype=np.float32) for S in PREFIX_GRID}
                   for sp in ("lodo", "val") for arm in CSGEL_ARMS for sd in SEEDS}
    gamma_norms = {(sp, arm, sd): np.zeros((n_tr if sp == "lodo" else n_va, 4, RANK_R), dtype=np.float32)
                   for sp in ("lodo", "val") for arm in ("B", "C") for sd in SEEDS}

    def _prep_ctx(tr_mask: np.ndarray, ev_mask: np.ndarray, eval_sp: str) -> Dict[str, Any]:
        tr_idx = np.where(tr_mask)[0]
        ev_idx = np.where(ev_mask)[0]
        ev_sp = tr_sp if eval_sp == "lodo" else va_sp
        raw_ev_sp = pre["raw_tr"] if eval_sp == "lodo" else pre["raw_va"]
        V_seq_ev = pre["V_seq_tr"] if eval_sp == "lodo" else pre["V_seq_va"]
        V_val_ev = pre["V_val_tr"] if eval_sp == "lodo" else pre["V_val_va"]
        raw_cg_ev = raw_csgel_tr if eval_sp == "lodo" else raw_csgel_va

        fold_cal = prepare_fold_calibration_tensors(
            bundle, pre,
            tr_sp=tr_sp, ev_sp=ev_sp,
            raw_tr_sp=pre["raw_tr"], raw_ev_sp=raw_ev_sp,
            V_seq_tr_raw=pre["V_seq_tr"], V_val_tr_raw=pre["V_val_tr"],
            V_seq_ev_raw=V_seq_ev, V_val_ev_raw=V_val_ev,
            tr_idx=tr_idx, ev_idx=ev_idx,
        )
        csgel_t = fit_apply_csgel_fold_tensors(raw_csgel_tr, raw_cg_ev, tr_sel=tr_idx, ev_sel=ev_idx)
        gram = precompute_gram_and_point_targets(
            fold_cal["soh_target_tr"].to(device),
            fold_cal["soh_valid_tr"].to(device),
            fold_cal["a_tr"].to(device),
            M_B3_dev,
        )
        return {"ev_idx": ev_idx, "fold_cal": fold_cal, "csgel_t": csgel_t, "gram": gram}

    # =========================================================================
    # 1. MANDATORY GATE A FIRST (<= 1.0% rel error vs historical CE0)
    # =========================================================================
    print("\n=== GATE A: Running Arm A (CE0 + B3) across 10 LODO + VAL_183 x 2 Seeds ===")
    t_a = time.perf_counter()
    for ctx_name, tr_mask, ev_mask, eval_sp in contexts:
        ev_idx = np.where(ev_mask)[0]
        ckpt_a = runs_dir / f"A_{ctx_name}_{run_cfg['run_config_hash'][:12]}.npz"
        if ckpt_a.is_file():
            ck = np.load(ckpt_a, allow_pickle=False)
            for sd in SEEDS:
                dp = ck[f"s{sd}_delta"]
                for si, S in enumerate(PREFIX_GRID):
                    preds_delta[(eval_sp, "A", sd)][S][ev_idx] = dp[:, si, :]
            print(f"  [Arm A {ctx_name:15s}] loaded ckpt")
            continue
        ctx_d = _prep_ctx(tr_mask, ev_mask, eval_sp)
        save_a = {}
        for sd in SEEDS:
            out = train_and_eval_arm("A", ctx_d["fold_cal"], ctx_d["csgel_t"], ctx_d["gram"], M_B3_dev, sd, device)
            save_a[f"s{sd}_delta"] = out["delta_pred"]
            for si, S in enumerate(PREFIX_GRID):
                preds_delta[(eval_sp, "A", sd)][S][ev_idx] = out["delta_pred"][:, si, :]
        np.savez_compressed(ckpt_a, **save_a)
        print(f"  [Arm A {ctx_name:15s}] done")

    a_tr_S = ext_tr["a_S_by_S"]
    a_va_S = ext_va["a_S_by_S"]
    gate_eval = {}
    for sp_lbl, sp_data, a_S_map in (("LODO_578", tr_sp, a_tr_S), ("VAL_183", va_sp, a_va_S)):
        sp_key = "lodo" if sp_lbl == "LODO_578" else "val"
        e42 = pool_multiprefix_exact({S: evaluate_delta_at_S_exact(preds_delta[(sp_key, "A", 42)][S], sp_data, a_S_map[S], S) for S in PREFIX_GRID}, sp_data)
        e24 = pool_multiprefix_exact({S: evaluate_delta_at_S_exact(preds_delta[(sp_key, "A", 2024)][S], sp_data, a_S_map[S], S) for S in PREFIX_GRID}, sp_data)
        gate_eval[sp_lbl] = summarize_subset_eval(average_seed_evals_exact(e42, e24), list(sp_data["dataset"]), ())

    a_obs = {
        "lodo_cell_chg_mse": round(gate_eval["LODO_578"]["cell_change_mse"], 7),
        "lodo_pt_chg_mse": round(gate_eval["LODO_578"]["point_change_mse"], 7),
        "lodo_pt_mape_pct": round(gate_eval["LODO_578"]["point_mape_pct"], 5),
        "val_cell_chg_mse": round(gate_eval["VAL_183"]["cell_change_mse"], 7),
    }
    a_rel = {k: round(_rel_err(a_obs[k], HIST_CE0_REF[k]) * 100.0, 4) for k in HIST_CE0_REF}
    a_pass = all(_rel_err(a_obs[k], HIST_CE0_REF[k]) <= GATE_A_REL_TOL for k in HIST_CE0_REF)
    gate_a_receipt = {
        "status": "PASS" if a_pass else "GATE_A_FAILED — STOP",
        "elapsed_s": round(time.perf_counter() - t_a, 2),
        "observed": a_obs,
        "ce0_ref": HIST_CE0_REF,
        "rel_err_pct": a_rel,
    }
    print(f"[GATE A] {gate_a_receipt}")
    write_strict_json(Path(args.prov_json), {"config": run_cfg, "smoke": smoke_receipt, "gate_a": gate_a_receipt})
    if not a_pass:
        print("GATE_A_FAILED — STOP")
        sys.exit(2)

    # =========================================================================
    # 2. TRAIN ARMS B & C ACROSS ALL 10 LODO FOLDS + VAL_183 x 2 SEEDS
    # =========================================================================
    print("\n=== STAGE 2: Running Arms B & C across 10 LODO + VAL_183 x 2 Seeds ===")
    for ctx_name, tr_mask, ev_mask, eval_sp in contexts:
        t_c = time.perf_counter()
        ev_idx = np.where(ev_mask)[0]
        ckpt_bc = runs_dir / f"BC_{ctx_name}_{run_cfg['run_config_hash'][:12]}.npz"
        if ckpt_bc.is_file():
            ck = np.load(ckpt_bc, allow_pickle=False)
            for arm in ("B", "C"):
                for sd in SEEDS:
                    dp = ck[f"{arm}_s{sd}_delta"]
                    gm = ck[f"{arm}_s{sd}_gamma"]
                    for si, S in enumerate(PREFIX_GRID):
                        preds_delta[(eval_sp, arm, sd)][S][ev_idx] = dp[:, si, :]
                    gamma_norms[(eval_sp, arm, sd)][ev_idx] = gm
            print(f"  [B/C {ctx_name:15s}] loaded ckpt")
            continue

        ctx_d = _prep_ctx(tr_mask, ev_mask, eval_sp)
        save_bc = {}
        for sd in SEEDS:
            for arm in ("B", "C"):
                out = train_and_eval_arm(arm, ctx_d["fold_cal"], ctx_d["csgel_t"], ctx_d["gram"], M_B3_dev, sd, device)
                save_bc[f"{arm}_s{sd}_delta"] = out["delta_pred"]
                save_bc[f"{arm}_s{sd}_gamma"] = out["gamma"]
                for si, S in enumerate(PREFIX_GRID):
                    preds_delta[(eval_sp, arm, sd)][S][ev_idx] = out["delta_pred"][:, si, :]
                gamma_norms[(eval_sp, arm, sd)][ev_idx] = out["gamma"]
        np.savez_compressed(ckpt_bc, **save_bc)
        print(f"  [B/C {ctx_name:15s}] done in {time.perf_counter() - t_c:.1f}s")

    # =========================================================================
    # 3. COMPREHENSIVE EVALUATION: ORIG, DQ-CORRECTED & CLEAN-CORE
    # =========================================================================
    print("\n=== Evaluating Arms A / B / C (Orig, DQ-Corrected, Clean-Core) ===")
    # Construct DQ-Corrected shallow views preserving exact valid pre-fault trajectories
    tr_sp_dq = dict(tr_sp)
    tr_sp_dq["right_censored"] = torch.from_numpy(st1["train_rc_dq"].copy())
    tr_sp_dq["eol_cycle_number"] = torch.from_numpy(st1["train_eol_dq"].copy())
    va_sp_dq = dict(va_sp)
    va_sp_dq["right_censored"] = torch.from_numpy(st1["val_rc_dq"].copy())
    va_sp_dq["eol_cycle_number"] = torch.from_numpy(st1["val_eol_dq"].copy())

    summary_rows: List[Dict[str, Any]] = []
    by_ds_rows: List[Dict[str, Any]] = []
    boot_rows: List[Dict[str, Any]] = []
    eval_cache: Dict[Tuple[str, str, str, int], Dict[str, Any]] = {}

    clean_masks = {"LODO_578": st1["train_clean_core"].astype(bool), "VAL_183": st1["val_clean_core"].astype(bool)}

    for regime_lbl, tr_obj, va_obj in (("Orig", tr_sp, va_sp), ("DQ_Corrected", tr_sp_dq, va_sp_dq)):
        for sp_lbl, sp_data, a_S_map in (("LODO_578", tr_obj, a_tr_S), ("VAL_183", va_obj, a_va_S)):
            sp_key = "lodo" if sp_lbl == "LODO_578" else "val"
            ds_list = list(sp_data["dataset"])
            ds_arr = np.asarray(ds_list)
            rc_arr = sp_data["right_censored"].numpy().astype(bool)
            cc_mask = clean_masks[sp_lbl]

            for arm in CSGEL_ARMS:
                seed_pooled = {}
                for sd in SEEDS:
                    by_S = {S: evaluate_delta_at_S_exact(preds_delta[(sp_key, arm, sd)][S], sp_data, a_S_map[S], S) for S in PREFIX_GRID}
                    pooled = pool_multiprefix_exact(by_S, sp_data)
                    seed_pooled[sd] = pooled
                    eval_cache[(regime_lbl, sp_lbl, arm, sd)] = pooled

                    g_rms = round(float(np.sqrt(np.mean(gamma_norms[(sp_key, arm, sd)] ** 2))), 5) if arm in ("B", "C") else 0.0
                    if regime_lbl == "Orig":
                        for S in PREFIX_GRID:
                            ovs = by_S[S]["overall"]
                            dss = summarize_dataset_equal(by_S[S])
                            _add_summary(
                                summary_rows,
                                scope=sp_lbl, eval_regime=regime_lbl, subset="ALL", arm=arm, seed=str(sd), S=str(S),
                                n_cells=int(ovs["n_valid_cells"]),
                                pt_mape_pct=round(ovs["point_mape_pct"], 5),
                                cell_mape_pct=round(ovs["cell_mape_pct"], 5),
                                pt_chg_mse=round(ovs["point_change_mse"], 7),
                                cell_chg_mse=round(ovs["cell_change_mse"], 7),
                                ds_macro_cell_chg_mse=round(dss["macro_ds_cell_chg_mse"], 7),
                            )
                        for sub_lbl, excl in (("ALL", ()), ("EXCL_STANFORD2_RWTH", EXCL_STANFORD2_RWTH), ("EXCL_HUST_ISU_ILCC", EXCL_HUST_ISU_ILCC)):
                            sub = summarize_subset_eval(pooled, ds_list, excl)
                            _add_summary(
                                summary_rows,
                                scope=sp_lbl, eval_regime=regime_lbl, subset=sub_lbl, arm=arm, seed=str(sd), S="ALL_S",
                                n_cells=int(np.sum(~np.isin(ds_arr, list(excl)))),
                                pt_mape_pct=round(sub["point_mape_pct"], 5),
                                cell_mape_pct=round(sub["cell_mape_pct"], 5),
                                pt_chg_mse=round(sub["point_change_mse"], 7),
                                cell_chg_mse=round(sub["cell_change_mse"], 7),
                                ds_macro_cell_chg_mse=round(sub["macro_cell_change_mse"], 7),
                                gamma_rms=g_rms if sub_lbl == "ALL" else "",
                            )

                mean_pooled = average_seed_evals_exact(seed_pooled[42], seed_pooled[2024])
                eval_cache[(regime_lbl, sp_lbl, arm, -1)] = mean_pooled
                g_rms_mean = round(
                    0.5 * (
                        float(np.sqrt(np.mean(gamma_norms[(sp_key, arm, 42)] ** 2)))
                        + float(np.sqrt(np.mean(gamma_norms[(sp_key, arm, 2024)] ** 2)))
                    ), 5
                ) if arm in ("B", "C") else 0.0

                for sub_lbl, excl in (("ALL", ()), ("EXCL_STANFORD2_RWTH", EXCL_STANFORD2_RWTH), ("EXCL_HUST_ISU_ILCC", EXCL_HUST_ISU_ILCC)):
                    if regime_lbl == "DQ_Corrected" and sub_lbl != "ALL":
                        continue
                    sub = summarize_subset_eval(mean_pooled, ds_list, excl)
                    _add_summary(
                        summary_rows,
                        scope=sp_lbl, eval_regime=regime_lbl, subset=sub_lbl, arm=arm, seed="mean", S="ALL_S",
                        n_cells=int(np.sum(~np.isin(ds_arr, list(excl)))),
                        pt_mape_pct=round(sub["point_mape_pct"], 5),
                        cell_mape_pct=round(sub["cell_mape_pct"], 5),
                        pt_chg_mse=round(sub["point_change_mse"], 7),
                        cell_chg_mse=round(sub["cell_change_mse"], 7),
                        ds_macro_cell_chg_mse=round(sub["macro_cell_change_mse"], 7),
                        gamma_rms=g_rms_mean if sub_lbl == "ALL" else "",
                    )

                # Right-censored & Clean-Core & Abnormal-term 2 cells
                extra_masks: List[Tuple[str, np.ndarray]] = []
                if np.any(rc_arr):
                    extra_masks.append(("RIGHT_CENSORED_ONLY", rc_arr))
                if regime_lbl == "Orig":
                    extra_masks.append(("CLEAN_CORE", cc_mask))
                if sp_lbl == "LODO_578" and regime_lbl == "DQ_Corrected":
                    extra_masks.append(("ABNORMAL_TERM_2CELLS", st1["train_is_abn_term"].astype(bool)))

                for m_lbl, m_vec in extra_masks:
                    vc = m_vec & mean_pooled["cell"]["valid_chg"]
                    va = m_vec & (mean_pooled["cell"]["ape_pts"] > 0)
                    pts = int(np.sum(mean_pooled["cell"]["ape_pts"][m_vec]))
                    pt_map = 100.0 * float(np.sum(mean_pooled["cell"]["ape_sum"][m_vec])) / max(pts, 1)
                    ce_map = float(np.mean(100.0 * mean_pooled["cell"]["ape_sum"][va] / mean_pooled["cell"]["ape_pts"][va])) if np.any(va) else float("nan")
                    ce_mse = float(np.nanmean(mean_pooled["cell"]["eq_cell_chg_mse"][vc])) if np.any(vc) else float("nan")
                    # Compute dataset-macro CellChg over mask
                    ds_vals = []
                    for ds_u in sorted(set(ds_arr[m_vec].tolist())):
                        dm = m_vec & (ds_arr == ds_u) & mean_pooled["cell"]["valid_chg"]
                        if np.any(dm):
                            ds_vals.append(float(np.nanmean(mean_pooled["cell"]["eq_cell_chg_mse"][dm])))
                    _add_summary(
                        summary_rows,
                        scope=sp_lbl, eval_regime=regime_lbl, subset=m_lbl, arm=arm, seed="mean", S="ALL_S",
                        n_cells=int(np.sum(m_vec)),
                        pt_mape_pct=round(pt_map, 5),
                        cell_mape_pct=round(ce_map, 5) if math.isfinite(ce_map) else "",
                        cell_chg_mse=round(ce_mse, 7) if math.isfinite(ce_mse) else "",
                        ds_macro_cell_chg_mse=round(float(np.mean(ds_vals)), 7) if ds_vals else "",
                    )

                if regime_lbl == "Orig":
                    for ds in sorted(mean_pooled["by_dataset"].keys()):
                        bd = mean_pooled["by_dataset"][ds]
                        a_ref = eval_cache[(regime_lbl, sp_lbl, "A", -1)]["by_dataset"][ds]
                        b_ref = eval_cache[(regime_lbl, sp_lbl, "B", -1)]["by_dataset"][ds] if (regime_lbl, sp_lbl, "B", -1) in eval_cache else None
                        m_ds = ds_arr == ds
                        by_ds_rows.append(
                            {
                                "scope": sp_lbl,
                                "arm": arm,
                                "seed": "mean",
                                "dataset": ds,
                                "n_cells": bd["n_cells"],
                                "pt_mape_pct": round(bd["point_mape_pct"], 5),
                                "cell_mape_pct": round(bd["cell_mape_pct"], 5),
                                "pt_chg_mse": round(bd["point_change_mse"], 7),
                                "cell_chg_mse": round(bd["cell_change_mse"], 7),
                                "delta_vs_A_cell_chg": round(bd["cell_change_mse"] - a_ref["cell_change_mse"], 7),
                                "delta_vs_B_cell_chg": round(bd["cell_change_mse"] - b_ref["cell_change_mse"], 7) if b_ref else "",
                                "gamma_rms": round(0.5 * (float(np.sqrt(np.mean(gamma_norms[(sp_key, arm, 42)][m_ds] ** 2))) + float(np.sqrt(np.mean(gamma_norms[(sp_key, arm, 2024)][m_ds] ** 2)))), 5) if arm in ("B", "C") else 0.0,
                            }
                        )

    # Fixed horizon decomposition on LODO_578 (Orig = DQ_Corrected for pre-fault valid mask, record cleanly)
    for arm in CSGEL_ARMS:
        h42 = compute_fixed_horizon_metrics(tr_sp, preds_delta[("lodo", arm, 42)], a_tr_S, arm=arm)
        h24 = compute_fixed_horizon_metrics(tr_sp, preds_delta[("lodo", arm, 2024)], a_tr_S, arm=arm)
        m24 = {(r["subset"], r["S"], r["horizon"]): r for r in h24}
        for r42 in h42:
            if r42["subset"] != "ALL_VALID_DS":
                continue
            r24 = m24[(r42["subset"], r42["S"], r42["horizon"])]
            sp_mac = round(0.5 * (r42["within_spearman_macro"] + r24["within_spearman_macro"]), 4) if (math.isfinite(r42["within_spearman_macro"]) and math.isfinite(r24["within_spearman_macro"])) else ""
            _add_summary(
                summary_rows,
                scope="LODO_578", eval_regime="HORIZON", subset=str(r42["horizon"]), arm=arm, seed="mean", S=str(r42["S"]),
                n_cells=int(r42["n_valid_cells"]),
                pt_chg_mse=round(0.5 * (r42["total_mse"] + r24["total_mse"]), 7),
                cell_chg_mse=round(0.5 * (r42["between_bias_mse"] + r24["between_bias_mse"]), 7),
                ds_macro_cell_chg_mse=round(0.5 * (r42["within_demeaned_mse"] + r24["within_demeaned_mse"]), 7),
                gamma_rms=sp_mac,
                notes="pt_chg_mse=total_mse, cell_chg_mse=between_bias_mse, ds_macro=within_demeaned_mse, gamma_rms=within_spearman_macro",
            )

    # Paired Cluster Bootstrap & 810-pair Implied-EOL Diagnostics
    comps = (("A", "B"), ("B", "C"), ("A", "C"))
    for regime_lbl, sp_lbl, sub_lbl, mask_fn in (
        ("Orig", "LODO_578", "ALL", lambda s: np.ones(n_tr, dtype=bool)),
        ("Orig", "LODO_578", "CLEAN_CORE", lambda s: clean_masks["LODO_578"]),
        ("Orig", "VAL_183", "ALL", lambda s: np.ones(n_va, dtype=bool)),
        ("Orig", "VAL_183", "CLEAN_CORE", lambda s: clean_masks["VAL_183"]),
        ("DQ_Corrected", "LODO_578", "ALL", lambda s: np.ones(n_tr, dtype=bool)),
    ):
        sp_data = tr_sp if sp_lbl == "LODO_578" else va_sp
        cids = [f"{d}_{int(c)}" for d, c in zip(sp_data["dataset"], sp_data["aging_condition_id"].numpy())]
        m_v = mask_fn(sp_lbl)
        for base_arm, tgt_arm in comps:
            b_cell = eval_cache[(regime_lbl, sp_lbl, base_arm, -1)]["cell"]
            t_cell = eval_cache[(regime_lbl, sp_lbl, tgt_arm, -1)]["cell"]
            vc = m_v & b_cell["valid_chg"] & t_cell["valid_chg"]
            bt = paired_cluster_bootstrap(
                b_cell["eq_cell_chg_mse"][vc],
                t_cell["eq_cell_chg_mse"][vc],
                [cids[i] for i in np.where(vc)[0]],
                n_boot=10000,
                seed=2026,
            )
            boot_rows.append(
                {
                    "test_type": "trajectory_cell_chg_mse",
                    "eval_regime": regime_lbl,
                    "scope": sp_lbl,
                    "subset": sub_lbl,
                    "comparison": f"{tgt_arm} vs {base_arm}",
                    "S": "ALL_S",
                    "metric_base": round(bt["a1_mean"], 7),
                    "metric_target": round(bt["arm_mean"], 7),
                    "diff_improvement": round(bt["paired_diff_mean"], 7),
                    "ci_lo": round(bt["ci_95_lo"], 7),
                    "ci_hi": round(bt["ci_95_hi"], 7),
                    "prob_positive_pct": round(bt["prob_positive_pct"], 2),
                    "macro7_base": "",
                    "macro7_target": "",
                    "notes": f"rel_imp={bt['rel_imp_pct']:+.2f}%, improved_cells={bt['improved_cells']}/{bt['n_cells']}",
                }
            )

    # 810-pair Implied-EOL Ranking: (1) Orig 810 pairs, (2) DQ-Corrected excluding G21C3/G43C3, (3) DQ-Corrected post-gap EOL (634/2541)
    pairs_orig = build_810_early_similar_pairs(tr_sp)
    abn_set = set(np.where(st1["train_is_abn_term"].astype(bool))[0].tolist())
    pairs_dq_excl = [p for p in pairs_orig if (p[0] not in abn_set and p[1] not in abn_set)]
    eol_orig = tr_sp["eol_cycle_number"].numpy().astype(int)
    eol_post = st1["train_eol_post_gap_dq"].astype(int)

    for reg_p, p_list, eol_vec in (
        ("Orig_810", pairs_orig, eol_orig),
        ("DQ_ExclAbn", pairs_dq_excl, eol_orig),
        ("DQ_PostGapEOL", pairs_orig, eol_post),
    ):
        for S in PREFIX_GRID:
            for base_arm, tgt_arm in comps:
                dp_b = 0.5 * (preds_delta[("lodo", base_arm, 42)][S] + preds_delta[("lodo", base_arm, 2024)][S])
                dp_t = 0.5 * (preds_delta[("lodo", tgt_arm, 42)][S] + preds_delta[("lodo", tgt_arm, 2024)][S])
                eb = compute_implied_eol_batch(dp_b, a_tr_S[S], S)
                et = compute_implied_eol_batch(dp_t, a_tr_S[S], S)
                rp = eval_810_pairs_rate_vs_eol(p_list, eol_vec, eb, et, higher_is_longer=True, n_boot=2000, seed=42)
                boot_rows.append(
                    {
                        "test_type": "pair810_implied_eol_ordering",
                        "eval_regime": reg_p,
                        "scope": "LODO_PAIRS",
                        "subset": f"n_pairs={len(p_list)}",
                        "comparison": f"{tgt_arm} vs {base_arm}",
                        "S": str(S),
                        "metric_base": round(rp["acc_base"], 4),
                        "metric_target": round(rp["acc_echem"], 4),
                        "diff_improvement": round(rp["delta_acc"], 4),
                        "ci_lo": round(rp["delta_ci_lo"], 4),
                        "ci_hi": round(rp["delta_ci_hi"], 4),
                        "prob_positive_pct": "",
                        "macro7_base": round(rp["macro7_acc_base"], 4),
                        "macro7_target": round(rp["macro7_acc_echem"], 4),
                        "notes": f"target_CI=[{rp['acc_echem_ci_lo']:.4f},{rp['acc_echem_ci_hi']:.4f}]",
                    }
                )

    _write_csv(out_dir / "csgel_summary.csv", summary_rows)
    _write_csv(out_dir / "csgel_by_dataset.csv", by_ds_rows)
    _write_csv(out_dir / "csgel_paired_bootstrap.csv", boot_rows)

    # =========================================================================
    # 4. PRE-REGISTERED C vs B VERDICT
    # =========================================================================
    def _find_row(sc: str, reg: str, sub: str, arm: str, sd: str) -> Dict[str, Any]:
        return next(r for r in summary_rows if r["scope"] == sc and r["eval_regime"] == reg and r["subset"] == sub and r["arm"] == arm and r["seed"] == sd and r["S"] == "ALL_S")

    lodo_b_mean = _find_row("LODO_578", "Orig", "ALL", "B", "mean")
    lodo_c_mean = _find_row("LODO_578", "Orig", "ALL", "C", "mean")
    lodo_b_42 = _find_row("LODO_578", "Orig", "ALL", "B", "42")
    lodo_c_42 = _find_row("LODO_578", "Orig", "ALL", "C", "42")
    lodo_b_24 = _find_row("LODO_578", "Orig", "ALL", "B", "2024")
    lodo_c_24 = _find_row("LODO_578", "Orig", "ALL", "C", "2024")
    val_b_mean = _find_row("VAL_183", "Orig", "ALL", "B", "mean")
    val_c_mean = _find_row("VAL_183", "Orig", "ALL", "C", "mean")
    boot_lodo_cb = next(r for r in boot_rows if r["test_type"] == "trajectory_cell_chg_mse" and r["eval_regime"] == "Orig" and r["scope"] == "LODO_578" and r["subset"] == "ALL" and r["comparison"] == "C vs B")

    crit1_cell = lodo_c_mean["cell_chg_mse"] < lodo_b_mean["cell_chg_mse"]
    crit1_macro = lodo_c_mean["ds_macro_cell_chg_mse"] < lodo_b_mean["ds_macro_cell_chg_mse"]
    crit2_s42 = lodo_c_42["cell_chg_mse"] < lodo_b_42["cell_chg_mse"]
    crit2_s24 = lodo_c_24["cell_chg_mse"] < lodo_b_24["cell_chg_mse"]
    crit3_ci = boot_lodo_cb["ci_lo"] > 0.0
    crit4_val = (val_c_mean["cell_chg_mse"] <= val_b_mean["cell_chg_mse"] * 1.02)

    verdict = {
        "hypothesis_supported": bool(crit1_cell and crit1_macro and crit2_s42 and crit2_s24 and crit3_ci and crit4_val),
        "c1_lodo_cell_chg_improves": crit1_cell,
        "c1_lodo_macro_cell_chg_improves": crit1_macro,
        "c2_seed42_improves": crit2_s42,
        "c2_seed2024_improves": crit2_s24,
        "c3_bootstrap_95ci_strictly_positive": crit3_ci,
        "c3_bootstrap_row": boot_lodo_cb,
        "c4_val183_no_degradation_2pct": crit4_val,
    }

    write_strict_json(
        Path(args.prov_json),
        {
            "config": run_cfg,
            "smoke": smoke_receipt,
            "gate_a": gate_a_receipt,
            "verdict_C_vs_B": verdict,
            "elapsed_s": round(time.perf_counter() - t_start, 2),
        },
    )

    print("\n=== CSGEL Stage 2 Overall Summary (2-seed mean, ALL_S) ===")
    for reg in ("Orig", "DQ_Corrected"):
        for sc in ("LODO_578", "VAL_183"):
            for arm in CSGEL_ARMS:
                r = _find_row(sc, reg, "ALL", arm, "mean")
                print(
                    f"  {reg:12s} {sc:8s} Arm {arm} | CellChg={r['cell_chg_mse']:.7f} PtChg={r['pt_chg_mse']:.7f} "
                    f"PtMAPE={r['pt_mape_pct']:.4f}% MacroCellChg={r['ds_macro_cell_chg_mse']:.7f} gamma_rms={r['gamma_rms']}"
                )
    print(f"[VERDICT C vs B] {verdict}")
    print(f"[DONE] CSGEL Stage 2 finished in {time.perf_counter() - t_start:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()

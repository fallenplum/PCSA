#!/usr/bin/env python3
"""Phase D3: TW-PGDM Formal Controlled Experiment (Gate 0 + 5 Arms + Unified Eval).

Strict Protocol & Chief-Architect Lock-In Patches:
  - Designated Server GPU ONLY (--require-gpu --expected-gpu "RTX A6000"). Never fallback to 4060.
  - Gate 0: 6 mandatory fixes & hard assertions (any failure -> "GATE0_BLOCKED — STOP", exit 1):
      1. C-rate read directly from R[:,:,:,1,:] (NO double division by nom_q_ah).
      2. Causal temperature <= S from d3_causal_temp_notest.npz + missingness indicator.
      3. Verify D2 surgical fixes (O1_Trans sign on 20 MICH cells, LODO O0 out-of-fold log_v0).
      4. Relative horizon h = c - S, causal anchor a_S, unified Phase 4/6 exact evaluation functions.
      5. 12d compact causal electrochemical features over common support of relative discharge progress s in [0,1].
      6. Future-perturbation invariance, non-negative SOH output, exact anchoring, long-horizon bounds,
         and 2-step zero-init gradient test on D3-2 & D3-4.
  - Patch #1 (Eliminate D3-0 Jensen flattening): D3-0 trained independently; D3-1 jointly trains
    TemplateNet (warm-started from D3-0) + SOHRateNet; D3-2/D3-3/D3-4 freeze D3-1's TemplateNet
    and share exact D3-1 SOHRateNet initial state.
  - Patch #2 (Explicit regularization & bounded echem residual): AdamW(lr=0.003), cosine 300 epochs,
    WD=0.1 for TemplateNet/SOHRateNet/TransNet weights, WD=1.0 for EChemRateNet weights, WD=0.0 biases;
    log(v_i) = clamp(log(v_soh) + 0.7 * tanh(g_elec), log(0.005), log(12.0)).
  - 578 train / 183 val / 171 sealed test strictly enforced (test_accessed == False everywhere).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import copy
import csv
import inspect
import json
import math
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Ensure historical pure-NumPy/PyTorch Phase 4/6 evaluation modules import cleanly
# even on server GPU envs without optional LightGBM installed.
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

from scripts.birole_pr_mamba_phase1.data_cache import MANIFEST_PATH, MAX_TARGET_LEN
from scripts.phase4_1.part1_feature_attribution import (
    average_seed_evals_exact,
    evaluate_delta_at_S_exact,
    pool_multiprefix_exact,
)
from scripts.phase4_2.initial_vs_latest import EXCL_STANFORD2_RWTH, summarize_subset_eval
from scripts.phase5_0_stage2.temporal_models import EXCL_HUST_ISU_ILCC
from scripts.phaseband_mamba_phase2b.closure_audit import paired_cluster_bootstrap
from scripts.phase6.common import (
    DEFAULT_BUNDLE_PATH,
    PREFIX_GRID,
    build_raw_r3_and_seq,
    compute_data_version_hash,
    compute_fixed_horizon_metrics,
    compute_ordered_id_sha256,
    compute_preprocess_version_hash,
    compute_run_config_hash,
    resolve_and_verify_device,
    set_strict_fp32_determinism,
    summarize_dataset_equal,
    write_strict_json,
)
from scripts.phase_d2_final.run_tw_pgdm_d2_final import (
    build_810_early_similar_pairs,
    evaluate_810_pair_ranking,
    fit_single_cell_oracle,
    map_chemistry_family,
    prepare_cell_obs,
)

# Frozen Physics & Optimization Constants
T0_REF = 1000.0
EPS_BASIS = 1e-4
BASIS_POWERS = (0.5, 1.0, 2.0, 3.0)

V_MIN = 0.005
V_MAX = 12.0
LOG_V_MIN = math.log(V_MIN)
LOG_V_MAX = math.log(V_MAX)
LOG_V_MID = 0.5 * (LOG_V_MIN + LOG_V_MAX)
LOG_V_HALF = 0.5 * (LOG_V_MAX - LOG_V_MIN)

TAU_FAST = 15.0
TAU_SLOW = 120.0
_T_PEAK = (TAU_FAST * TAU_SLOW) / (TAU_SLOW - TAU_FAST) * math.log(TAU_SLOW / TAU_FAST)
PHI_NORM = math.exp(-_T_PEAK / TAU_SLOW) - math.exp(-_T_PEAK / TAU_FAST)
A_TRANS_MAX = 0.08
ECHEM_DELTA_BOUND = 0.7  # Patch #2: exp(+-0.7) in [0.497x, 2.014x]

EPOCHS = 300
LR = 0.003
WD_MAIN = 0.1
WD_ECHEM = 1.0
SEEDS: Tuple[int, ...] = (42, 2024)
D3_ARMS: Tuple[str, ...] = ("D3-0", "D3-1", "D3-2", "D3-3", "D3-4")
DATASET_ORDER: Tuple[str, ...] = (
    "CALCE",
    "HUST",
    "ISU_ILCC",
    "MATR",
    "MICH",
    "RWTH",
    "SNL",
    "Stanford_2",
    "Tongji",
    "UL_PUR",
)

# Historical References (Phase 5-0 / 6B-1)
HIST_C2_GPU_LODO_CELL_CHG = 0.0017990
HIST_CE0_S42_LODO_CELL_CHG = 0.0017714
HIST_CE0_2SEED_LODO_CELL_CHG = 0.0018451
HIST_CE0_2SEED_VAL_CELL_CHG = 0.0008253


def resolve_default_paths(
    bundle_arg: Optional[str],
    meta_arg: Optional[str],
    temp_arg: Optional[str],
) -> Tuple[Path, Path, Path]:
    if bundle_arg:
        bp = Path(bundle_arg)
    elif DEFAULT_BUNDLE_PATH.is_file():
        bp = DEFAULT_BUNDLE_PATH
    elif (REPO_ROOT / "phase6_bundle_notest.pt").is_file():
        bp = REPO_ROOT / "phase6_bundle_notest.pt"
    else:
        bp = DEFAULT_BUNDLE_PATH

    if meta_arg:
        mp = Path(meta_arg)
    elif (REPO_ROOT / ".cache" / "phase3x_raw_meta_ir.pt").is_file():
        mp = REPO_ROOT / ".cache" / "phase3x_raw_meta_ir.pt"
    else:
        mp = REPO_ROOT / "cache" / "phase3x_raw_meta_ir.pt"

    if temp_arg:
        tp = Path(temp_arg)
    elif (DEFAULT_BUNDLE_PATH.parent / "d3_causal_temp_notest.npz").is_file():
        tp = DEFAULT_BUNDLE_PATH.parent / "d3_causal_temp_notest.npz"
    elif (REPO_ROOT / "cache" / "d3_causal_temp_notest.npz").is_file():
        tp = REPO_ROOT / "cache" / "d3_causal_temp_notest.npz"
    else:
        tp = DEFAULT_BUNDLE_PATH.parent / "d3_causal_temp_notest.npz"

    return bp, mp, tp


def extract_z_and_echem_for_split(
    sp_data: Dict[str, Any],
    meta_sp: Dict[str, Any],
    temp_mat: np.ndarray,
    raw_r3_sp: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    """Extract strictly causal Z(13d), a_S(1d), soh_dyn(22d), e_S(12d), and c_init per prefix S."""
    n = len(sp_data["file_name"])
    R = sp_data["R"].numpy()
    Rm = sp_data["R_mask"].numpy()
    Vseq = sp_data["V_seq_v3_100"].numpy()
    Vval = sp_data["V_valid_v3_100"].numpy()
    qp = sp_data["q_prefix"].numpy()
    qpv = sp_data["q_prefix_valid"].numpy()
    cyc_m = sp_data["cycle_valid_mask"].numpy()
    sv = sp_data["soh_label_valid"].numpy()

    nom_q = np.asarray(meta_sp["nom_q_ah"], dtype=np.float64)
    dod = np.asarray(meta_sp["dod"], dtype=np.float64)
    vmin = np.asarray(meta_sp["vmin_v"], dtype=np.float64)
    vmax = np.asarray(meta_sp["vmax_v"], dtype=np.float64)

    chem_fam = [map_chemistry_family(c) for c in meta_sp["cathode_canon"]]
    is_lfp = np.array([1.0 if c == "LFP" else 0.0 for c in chem_fam], dtype=np.float64)
    is_nmc = np.array([1.0 if c == "NMC" else 0.0 for c in chem_fam], dtype=np.float64)
    is_nca = np.array([1.0 if c == "NCA" else 0.0 for c in chem_fam], dtype=np.float64)
    is_lco = np.array([1.0 if c == "LCO" else 0.0 for c in chem_fam], dtype=np.float64)
    is_si = np.array(["si" in str(a).lower() for a in meta_sp["anode_canon"]], dtype=np.float64)

    # First valid cycle <= S (strictly <= 2 in V10)
    c_init = np.array([int(np.where(sv[i])[0][0]) + 1 for i in range(n)], dtype=np.int64)
    assert np.all(c_init <= min(PREFIX_GRID)), f"Non-causal c_init found: {c_init.max()}"

    def _nearest_valid(mask_vec: np.ndarray, lo: int, hi: int, target: int) -> Optional[int]:
        cands = [c for c in range(max(0, lo), min(mask_vec.size - 1, hi) + 1) if mask_vec[c]]
        return min(cands, key=lambda c: abs(c - target)) if cands else None

    z_by_S: Dict[int, np.ndarray] = {}
    echem_by_S: Dict[int, np.ndarray] = {}
    a_S_by_S: Dict[int, np.ndarray] = {}
    soh_dyn_by_S: Dict[int, np.ndarray] = {}
    common_pts_by_S: Dict[int, np.ndarray] = {}
    raw_dis_crate_10 = np.full(n, np.nan, dtype=np.float64)

    for s_idx, S in enumerate(PREFIX_GRID):
        # Gate 0.1: R[:,:,:,1,:] is ALREADY C-rate (I / Q_nom), do NOT divide by nom_q_ah!
        s_cr = min(S, 10)
        chg_cr = np.full(n, np.nan, dtype=np.float64)
        dis_cr = np.full(n, np.nan, dtype=np.float64)
        for i in range(n):
            sm_c = Rm[i, :s_cr, 0, :]
            if sm_c.any():
                chg_cr[i] = math.log1p(float(np.nanmedian(np.abs(R[i, :s_cr, 0, 1, :][sm_c]))))
            sm_d = Rm[i, :s_cr, 1, :]
            if sm_d.any():
                raw_dc = float(np.nanmedian(np.abs(R[i, :s_cr, 1, 1, :][sm_d])))
                dis_cr[i] = math.log1p(raw_dc)
                if S == 10:
                    raw_dis_crate_10[i] = raw_dc

        # Gate 0.2: Causal temperature <= S
        t_col = temp_mat[:, s_idx]
        t_fin = np.isfinite(t_col).astype(np.float64)

        Z_S = np.column_stack(
            [
                is_lfp,
                is_nmc,
                is_nca,
                is_lco,
                is_si,
                np.log(np.maximum(nom_q, 1e-4)),
                dod,
                vmin,
                vmax,
                chg_cr,
                dis_cr,
                t_col,
                t_fin,
            ]
        )
        z_by_S[S] = Z_S
        a_S_by_S[S] = np.asarray(raw_r3_sp[S]["a_S"], dtype=np.float64)
        soh_dyn_by_S[S] = np.asarray(raw_r3_sp[S]["soh_dyn"], dtype=np.float64)

        # Gate 0.5: 12d compact causal electrochemical evolution features over relative discharge capacity progress s in [0, 1]
        E12 = np.full((n, 12), np.nan, dtype=np.float64)
        comm_cnt = np.zeros(n, dtype=np.int64)
        s_slots = max(1, S - 2)
        for i in range(n):
            # 1-6: Discharge dV(s) over common support Rm[c_e, 1] & Rm[c_l, 1] for cycles <= S
            r_ok = cyc_m[i, :S] & (Rm[i, :S, 1].sum(axis=1) >= 20)
            ce = _nearest_valid(r_ok, 0, min(4, S - 1), min(2, S - 1))
            cl = _nearest_valid(r_ok, max(0, S - 6), S - 1, S - 1)
            if ce is None and np.any(r_ok):
                ce = int(np.where(r_ok)[0][0])
            if cl is None and np.any(r_ok):
                cl = int(np.where(r_ok)[0][-1])
            if ce is not None and cl is not None:
                common = Rm[i, ce, 1] & Rm[i, cl, 1]
                comm_cnt[i] = int(common.sum())
                if comm_cnt[i] >= 10:
                    dv = np.where(common, R[i, cl, 1, 0] - R[i, ce, 1, 0], np.nan)
                    dv_f = dv[common]
                    tail_mask = common.copy()
                    tail_mask[:79] = False
                    tail_mask[96:] = False
                    tail_f = dv[tail_mask] if np.any(tail_mask) else dv_f
                    E12[i, 0] = float(np.mean(dv_f))
                    E12[i, 1] = float(np.std(dv_f))
                    E12[i, 2] = math.log(float(np.var(dv_f)) + 1e-8)
                    E12[i, 3] = float(np.percentile(dv_f, 10))
                    E12[i, 4] = float(np.mean(tail_f))
                    E12[i, 5] = float(np.min(tail_f))

            # 7-10: VRCSS 8-bin evolution <= S
            q_ok = qpv[i, :S]
            qce = _nearest_valid(q_ok, 0, min(4, S - 1), min(2, S - 1))
            qcl = _nearest_valid(q_ok, max(0, S - 6), S - 1, S - 1)
            if qce is None and np.any(q_ok):
                qce = int(np.where(q_ok)[0][0])
            if qcl is None and np.any(q_ok):
                qcl = int(np.where(q_ok)[0][-1])
            if qce is not None and qcl is not None:
                dq = qp[i, qcl].astype(np.float64) - qp[i, qce].astype(np.float64)
                E12[i, 6] = float(np.sum(np.abs(dq)))
                E12[i, 7] = float(np.sqrt(np.sum(dq * dq)))
                E12[i, 8] = math.log(float(np.var(dq)) + 1e-8)
                E12[i, 9] = float(np.sum(dq[4:8]) - np.sum(dq[0:4]))

            # 11-12: Discharge ICA peak height (col 21) and peak voltage (col 22) delta <= S
            v_ok = np.where(Vval[i, :s_slots])[0]
            if v_ok.size > 0:
                dh = float(Vseq[i, v_ok[-1], 21] - Vseq[i, v_ok[0], 21])
                dvp = float(Vseq[i, v_ok[-1], 22] - Vseq[i, v_ok[0], 22])
                if math.isfinite(dh) and math.isfinite(dvp):
                    E12[i, 10] = dh
                    E12[i, 11] = dvp

        echem_by_S[S] = E12
        common_pts_by_S[S] = comm_cnt

    return {
        "c_init": c_init,
        "z_by_S": z_by_S,
        "echem_by_S": echem_by_S,
        "a_S_by_S": a_S_by_S,
        "soh_dyn_by_S": soh_dyn_by_S,
        "common_pts_by_S": common_pts_by_S,
        "raw_dis_crate_10": raw_dis_crate_10,
    }


def fit_standardizer(arr_tr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute source-fold median imputation & mean/std."""
    med = np.nanmedian(arr_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    imp = np.where(np.isfinite(arr_tr), arr_tr, med[None, :])
    mu = np.mean(imp, axis=0)
    sd = np.std(imp, axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return med, mu, sd


def apply_standardizer(arr: np.ndarray, med: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    imp = np.where(np.isfinite(arr), arr, med[None, :])
    return ((imp - mu[None, :]) / sd[None, :]).astype(np.float32)


class TemplateNet(nn.Module):
    """Static-physics smooth convex combination template w_k(z_i) & prior rate v_0(z_i)."""

    def __init__(self, z_dim: int = 13):
        super().__init__()
        self.w_head = nn.Linear(z_dim, 4)
        self.v_head = nn.Linear(z_dim, 1)
        nn.init.zeros_(self.w_head.weight)
        nn.init.zeros_(self.w_head.bias)
        nn.init.zeros_(self.v_head.weight)
        nn.init.constant_(self.v_head.bias, 0.0)  # tanh(0)=0 -> log_v0 = LOG_V_MID

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        w = torch.softmax(self.w_head(z), dim=-1)
        raw_v = self.v_head(z).squeeze(-1)
        log_v0 = LOG_V_MID + LOG_V_HALF * torch.tanh(raw_v / LOG_V_HALF)
        return w, log_v0


class SOHRateNet(nn.Module):
    """SOH + Static rate modifier Delta_log_v_soh."""

    def __init__(self, in_dim: int = 37):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, 32)
        self.act = nn.SiLU()
        self.out_proj = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 3.5 * torch.tanh(self.out_proj(self.act(self.in_proj(x))).squeeze(-1))


class EChemRateNet(nn.Module):
    """Compact 12d EChem residual modifier; ONLY out_proj is zero-initialized (Patch #3)."""

    def __init__(self, in_dim: int = 13):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, 16)
        self.act = nn.SiLU()
        self.out_proj = nn.Linear(16, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ECHEM_DELTA_BOUND * torch.tanh(self.out_proj(self.act(self.in_proj(x))).squeeze(-1))


class TransNet(nn.Module):
    """Bounded zero-init far-decaying transient amplitude a_i; ONLY out_proj is zero-initialized."""

    def __init__(self, in_dim: int = 37):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, 16)
        self.act = nn.SiLU()
        self.out_proj = nn.Linear(16, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return A_TRANS_MAX * torch.tanh(self.out_proj(self.act(self.in_proj(x))).squeeze(-1))


class TWPGDMModel(nn.Module):
    """Frozen TW-PGDM architecture supporting all 5 arms D3-0..D3-4."""

    def __init__(self, arm: str, z_dim: int = 13, soh_dim: int = 37, echem_dim: int = 13):
        super().__init__()
        assert arm in D3_ARMS
        self.arm = arm
        self.template = TemplateNet(z_dim)
        self.use_soh_rate = arm in ("D3-1", "D3-2", "D3-3", "D3-4")
        self.use_echem = arm in ("D3-2", "D3-4")
        self.use_trans = arm in ("D3-3", "D3-4")

        self.soh_net = SOHRateNet(soh_dim) if self.use_soh_rate else None
        self.echem_net = EChemRateNet(echem_dim) if self.use_echem else None
        self.trans_net = TransNet(soh_dim) if self.use_trans else None

        self.register_buffer("powers", torch.tensor(BASIS_POWERS, dtype=torch.float32))
        self.register_buffer("eps_p", torch.tensor([EPS_BASIS ** p for p in BASIS_POWERS], dtype=torch.float32))

    def _eval_basis(self, u: torch.Tensor) -> torch.Tensor:
        # u: (..., 1) -> returns (..., 4)
        arg = torch.clamp((torch.clamp(u, min=0.0) + EPS_BASIS) ** self.powers - self.eps_p, min=0.0, max=80.0)
        return 1.0 - torch.exp(-arg)

    def _eval_phi(self, t: torch.Tensor) -> torch.Tensor:
        tp = torch.clamp(t, min=0.0)
        return (torch.exp(-tp / TAU_SLOW) - torch.exp(-tp / TAU_FAST)) / PHI_NORM

    def forward(
        self,
        z: torch.Tensor,          # (B, 13)
        x_soh: torch.Tensor,      # (B, 37)
        x_echem: torch.Tensor,    # (B, 13)
        a_S: torch.Tensor,        # (B,)
        t_S: torch.Tensor,        # (B,)
        h_grid: torch.Tensor,     # (H,)
    ) -> Dict[str, torch.Tensor]:
        w, log_v0 = self.template(z)
        if self.soh_net is not None:
            log_v_soh = torch.clamp(log_v0 + self.soh_net(x_soh), LOG_V_MIN, LOG_V_MAX)
        else:
            log_v_soh = log_v0

        if self.echem_net is not None:
            g_elec = self.echem_net(x_echem)
            log_v = torch.clamp(log_v_soh + g_elec, LOG_V_MIN, LOG_V_MAX)
        else:
            g_elec = torch.zeros_like(log_v_soh)
            log_v = log_v_soh

        v = torch.exp(log_v)
        if self.trans_net is not None:
            a_trans = self.trans_net(x_soh)
        else:
            a_trans = torch.zeros_like(v)

        # Evaluate B_k(u_fut) - B_k(u_S) over h_grid: (B, H)
        t_fut = t_S[:, None] + h_grid[None, :]  # (B, H)
        u_S = v[:, None, None] * (t_S[:, None, None] / T0_REF)
        u_fut = v[:, None, None] * (t_fut[:, :, None] / T0_REF)
        dB = self._eval_basis(u_fut) - self._eval_basis(u_S)  # (B, H, 4)
        d_phi = self._eval_phi(t_fut) - self._eval_phi(t_S)[:, None]  # (B, H)

        delta_raw = -torch.sum(w[:, None, :] * dB, dim=-1) + a_trans[:, None] * d_phi
        soh_raw = a_S[:, None] + delta_raw
        nonneg_act = soh_raw < 0.0
        soh_hat = torch.clamp(soh_raw, min=0.0)
        delta_pred = soh_hat - a_S[:, None]

        return {
            "delta_pred": delta_pred,
            "delta_raw": delta_raw,
            "soh_hat": soh_hat,
            "nonneg_act": nonneg_act,
            "v": v,
            "log_v": log_v,
            "log_v0": log_v0,
            "log_v_soh": log_v_soh,
            "g_elec": g_elec,
            "a_trans": a_trans,
            "w": w,
        }


def build_tensor_pack_for_split(
    sp_data: Dict[str, Any],
    ext: Dict[str, Any],
    std_stats: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    """Stack [N, 4, D] standardized inputs for S in {10, 25, 50, 100} cleanly."""
    n = len(sp_data["file_name"])
    Z_all = np.zeros((n, 4, 13), dtype=np.float32)
    X_soh_all = np.zeros((n, 4, 37), dtype=np.float32)
    X_echem_all = np.zeros((n, 4, 13), dtype=np.float32)
    a_S_all = np.zeros((n, 4), dtype=np.float32)
    t_S_all = np.zeros((n, 4), dtype=np.float32)

    for s_idx, S in enumerate(PREFIX_GRID):
        z_std = apply_standardizer(ext["z_by_S"][S], *std_stats["z"][S])
        a_col = ext["a_S_by_S"][S][:, None]
        sdyn_col = ext["soh_dyn_by_S"][S]
        x_soh_raw = np.hstack([ext["z_by_S"][S], a_col, sdyn_col, np.full((n, 1), S / 100.0)])
        x_soh_std = apply_standardizer(x_soh_raw, *std_stats["soh"][S])

        x_ech_raw = np.hstack([ext["echem_by_S"][S], np.full((n, 1), S / 100.0)])
        x_ech_std = apply_standardizer(x_ech_raw, *std_stats["echem"][S])

        Z_all[:, s_idx] = z_std
        X_soh_all[:, s_idx] = x_soh_std
        X_echem_all[:, s_idx] = x_ech_std
        a_S_all[:, s_idx] = a_col[:, 0].astype(np.float32)
        t_S_all[:, s_idx] = (float(S) - ext["c_init"]).astype(np.float32)

    return {
        "Z": Z_all,
        "X_soh": X_soh_all,
        "X_echem": X_echem_all,
        "a_S": a_S_all,
        "t_S": t_S_all,
    }


def fit_fold_standardizers(ext_tr: Dict[str, Any], tr_mask: np.ndarray) -> Dict[str, Any]:
    """Fit imputation + standardization stats strictly on outer source fold cells."""
    z_stats, soh_stats, ech_stats = {}, {}, {}
    n = ext_tr["c_init"].size
    for S in PREFIX_GRID:
        z_stats[S] = fit_standardizer(ext_tr["z_by_S"][S][tr_mask])
        x_soh_raw = np.hstack(
            [ext_tr["z_by_S"][S], ext_tr["a_S_by_S"][S][:, None], ext_tr["soh_dyn_by_S"][S], np.full((n, 1), S / 100.0)]
        )
        soh_stats[S] = fit_standardizer(x_soh_raw[tr_mask])
        x_ech_raw = np.hstack([ext_tr["echem_by_S"][S], np.full((n, 1), S / 100.0)])
        ech_stats[S] = fit_standardizer(x_ech_raw[tr_mask])
    return {"z": z_stats, "soh": soh_stats, "echem": ech_stats}


def build_supervision_tensors(
    sp_data: Dict[str, Any],
    ext: Dict[str, Any],
    sel_mask: np.ndarray,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build exact cell-equal, prefix-equal future Change MSE target & weights over S in {10,25,50,100}."""
    idx = np.where(sel_mask)[0]
    n_sel = idx.size
    y_all = sp_data["soh_target"].numpy().astype(np.float64)
    lv_all = sp_data["soh_label_valid"].numpy()
    eol_all = sp_data["eol_cycle_number"].numpy()

    target = np.zeros((n_sel, 4, MAX_TARGET_LEN), dtype=np.float32)
    weights = np.zeros((n_sel, 4, MAX_TARGET_LEN), dtype=np.float32)

    valid_pairs = 0
    for row_i, ci in enumerate(idx):
        eol_i = int(eol_all[ci])
        vc = np.nonzero(lv_all[ci, :eol_i])[0] + 1
        for s_idx, S in enumerate(PREFIX_GRID):
            fut_c = vc[vc > S]
            if fut_c.size == 0:
                continue
            h_idx = fut_c - S - 1
            anc_ref = float(y_all[ci, S - 1]) if bool(lv_all[ci, S - 1]) else float(ext["a_S_by_S"][S][ci])
            target[row_i, s_idx, h_idx] = (y_all[ci, fut_c - 1] - anc_ref).astype(np.float32)
            weights[row_i, s_idx, h_idx] = 1.0 / float(fut_c.size)
            valid_pairs += 1

    weights = weights / float(max(valid_pairs, 1))
    return torch.tensor(target, device=device), torch.tensor(weights, device=device)


def make_param_groups(model: TWPGDMModel) -> List[Dict[str, Any]]:
    """Explicitly lock WD=0.1 (template/SOH/trans weights), WD=1.0 (echem weights), WD=0.0 (biases)."""
    w_main, w_echem, biases = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith(".bias") or p.ndim == 1:
            biases.append(p)
        elif name.startswith("echem_net."):
            w_echem.append(p)
        else:
            w_main.append(p)
    groups = []
    if w_main:
        groups.append({"params": w_main, "weight_decay": WD_MAIN})
    if w_echem:
        groups.append({"params": w_echem, "weight_decay": WD_ECHEM})
    if biases:
        groups.append({"params": biases, "weight_decay": 0.0})
    return groups


def train_single_arm(
    arm: str,
    pack_tr: Dict[str, np.ndarray],
    sup_target: torch.Tensor,
    sup_weights: torch.Tensor,
    tr_sel_idx: np.ndarray,
    seed: int,
    device: torch.device,
    *,
    warm_template_state: Optional[Dict[str, torch.Tensor]] = None,
    freeze_template: bool = False,
    init_soh_state: Optional[Dict[str, torch.Tensor]] = None,
) -> TWPGDMModel:
    """Train one TW-PGDM arm strictly under locked 300-epoch AdamW + CosineAnnealingLR."""
    set_strict_fp32_determinism()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = TWPGDMModel(arm).to(device)
    if warm_template_state is not None:
        model.template.load_state_dict(copy.deepcopy(warm_template_state))
    if freeze_template:
        for p in model.template.parameters():
            p.requires_grad = False
    if init_soh_state is not None and model.soh_net is not None:
        model.soh_net.load_state_dict(copy.deepcopy(init_soh_state))

    Z_t = torch.tensor(pack_tr["Z"][tr_sel_idx], device=device).reshape(-1, 13)
    Xs_t = torch.tensor(pack_tr["X_soh"][tr_sel_idx], device=device).reshape(-1, 37)
    Xe_t = torch.tensor(pack_tr["X_echem"][tr_sel_idx], device=device).reshape(-1, 13)
    aS_t = torch.tensor(pack_tr["a_S"][tr_sel_idx], device=device).reshape(-1)
    tS_t = torch.tensor(pack_tr["t_S"][tr_sel_idx], device=device).reshape(-1)
    tgt_flat = sup_target.reshape(-1, MAX_TARGET_LEN)
    w_flat = sup_weights.reshape(-1, MAX_TARGET_LEN)
    h_grid = torch.arange(1, MAX_TARGET_LEN + 1, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(make_param_groups(model), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    model.train()
    for _ in range(EPOCHS):
        opt.zero_grad(set_to_none=True)
        out = model(Z_t, Xs_t, Xe_t, aS_t, tS_t, h_grid)
        loss = torch.sum(w_flat * (out["delta_pred"] - tgt_flat) ** 2)
        loss.backward()
        opt.step()
        sched.step()

    return model


@torch.no_grad()
def predict_arm_split(
    model: TWPGDMModel,
    pack_ev: Dict[str, np.ndarray],
    ev_idx: np.ndarray,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    model.eval()
    Z_t = torch.tensor(pack_ev["Z"][ev_idx], device=device).reshape(-1, 13)
    Xs_t = torch.tensor(pack_ev["X_soh"][ev_idx], device=device).reshape(-1, 37)
    Xe_t = torch.tensor(pack_ev["X_echem"][ev_idx], device=device).reshape(-1, 13)
    aS_t = torch.tensor(pack_ev["a_S"][ev_idx], device=device).reshape(-1)
    tS_t = torch.tensor(pack_ev["t_S"][ev_idx], device=device).reshape(-1)
    h_grid = torch.arange(1, MAX_TARGET_LEN + 1, dtype=torch.float32, device=device)

    out = model(Z_t, Xs_t, Xe_t, aS_t, tS_t, h_grid)
    m = ev_idx.size
    return {
        "delta_pred": out["delta_pred"].reshape(m, 4, MAX_TARGET_LEN).cpu().numpy(),
        "v": out["v"].reshape(m, 4).cpu().numpy(),
        "log_v": out["log_v"].reshape(m, 4).cpu().numpy(),
        "a_trans": out["a_trans"].reshape(m, 4).cpu().numpy(),
        "g_elec": out["g_elec"].reshape(m, 4).cpu().numpy(),
        "nonneg_cnt": out["nonneg_act"].sum(dim=-1).reshape(m, 4).cpu().numpy(),
    }


def run_gate0_hard_checks(
    bundle: Dict[str, Any],
    meta: Dict[str, Any],
    temp_npz: Any,
    ext_tr: Dict[str, Any],
    ext_va: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Execute all 6 Gate 0 fixes and hard assertions; any failure triggers GATE0_BLOCKED — STOP."""
    print("\n=== Running Gate 0 Mandatory Engineering Checks ===")
    receipt: Dict[str, Any] = {}
    try:
        # Gate 0.1: C-rate double-division fix check (verify R_I matches certified E[:,:10,1] c_rate_dis_mean!)
        raw_dc10 = ext_tr["raw_dis_crate_10"]
        med_dc = float(np.nanmedian(raw_dc10))
        dset_tr = np.asarray(bundle["train"]["dataset"])
        med_ilcc = float(np.nanmedian(raw_dc10[dset_tr == "ISU_ILCC"]))
        e_dis_ilcc = float(np.nanmedian(np.abs(bundle["train"]["E"][dset_tr == "ISU_ILCC", :10, 1].numpy())))
        e_dis_stf = float(np.nanmedian(np.abs(bundle["train"]["E"][dset_tr == "Stanford_2", :10, 1].numpy())))
        med_stf = float(np.nanmedian(raw_dc10[dset_tr == "Stanford_2"]))
        assert np.isfinite(raw_dc10).sum() == 578, "Gate 0.1 failed: missing train dis C-rate"
        assert 0.4 <= med_dc <= 2.5, f"Gate 0.1 failed: anomalous median dis C-rate {med_dc:.3f}"
        assert med_ilcc < 1.5 and abs(med_ilcc - e_dis_ilcc) < 1e-3, (
            f"Gate 0.1 failed: ISU_ILCC dis C-rate {med_ilcc:.4f} vs E_c_rate {e_dis_ilcc:.4f}"
        )
        assert abs(med_stf - e_dis_stf) < 1e-3, (
            f"Gate 0.1 failed: Stanford_2 dis C-rate {med_stf:.4f} vs E_c_rate {e_dis_stf:.4f}"
        )
        receipt["gate0_1_crate"] = {"med_dis_crate": med_dc, "med_ilcc_dis_crate": med_ilcc, "med_stf_dis_crate": med_stf, "status": "PASS"}
        print(f"  [Gate 0.1 PASS] C-rate direct from R matches E: train={med_dc:.4f} C, ISU_ILCC={med_ilcc:.4f} C, Stanford_2={med_stf:.4f} C")

        # Gate 0.2: Causal temperature verification <= S
        assert bool(temp_npz["test_accessed"][0]) is False, "Gate 0.2 failed: test_accessed != False"
        for sp, ext in (("train", ext_tr), ("val", ext_va)):
            ref100 = np.asarray(meta[sp]["temp_med_c_le100"], dtype=np.float64)
            t100 = ext["z_by_S"][100][:, 11]
            fin = np.isfinite(ref100)
            assert np.array_equal(fin, np.isfinite(t100)), f"Gate 0.2 failed: finite mismatch at S=100 ({sp})"
            maxd = float(np.max(np.abs(t100[fin] - ref100[fin])))
            assert maxd < 1e-5, f"Gate 0.2 failed: S=100 temp mismatch {maxd}"
            # Verify temp_is_finite column matches finite temp
            assert np.all(ext["z_by_S"][10][:, 12] == np.isfinite(ext["z_by_S"][10][:, 11]).astype(np.float64))
        receipt["gate0_2_temp"] = {
            "train_finite_by_S": {int(S): int(np.isfinite(ext_tr["z_by_S"][S][:, 11]).sum()) for S in PREFIX_GRID},
            "val_finite_by_S": {int(S): int(np.isfinite(ext_va["z_by_S"][S][:, 11]).sum()) for S in PREFIX_GRID},
            "status": "PASS",
        }
        print(f"  [Gate 0.2 PASS] Causal temperature <= S matches S=100 metadata (<1e-5); finite={receipt['gate0_2_temp']['train_finite_by_S']}")

        # Gate 0.3: Verify surgical D2 fixes (O1_Trans sign & LODO O0 log_v0) without re-running D2
        b_tr = bundle["train"]
        cells_tr = prepare_cell_obs(b_tr["soh_target"].numpy(), b_tr["soh_label_valid"].numpy())
        mich_idx = np.where(dset_tr == "MICH")[0][:20]
        w_unif = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
        logits_z = np.zeros(4, dtype=np.float64)
        for ci in mich_idx:
            r1 = fit_single_cell_oracle(cells_tr[ci], logits_z, w_unif, 0.0, "O1")
            r1t = fit_single_cell_oracle(cells_tr[ci], logits_z, w_unif, 0.0, "O1_Trans")
            assert r1t["mse"] <= r1["mse"] + 1e-9, f"Gate 0.3 failed: O1_Trans mse {r1t['mse']} > O1 {r1['mse']} on cell {ci}"
        d2_src = (REPO_ROOT / "scripts" / "phase_d2_final" / "run_tw_pgdm_d2_final.py").read_text(encoding="utf-8")
        assert "log_v0_override=lodo_o0_logv" in d2_src and "(-r_grid) @ phi" not in d2_src, "Gate 0.3 failed: D2 source missing surgical fixes"
        receipt["gate0_3_d2_fixes"] = {"mich_20_o1_trans_ok": True, "d2_src_verified": True, "status": "PASS"}
        print("  [Gate 0.3 PASS] D2 surgical fixes verified (20 MICH cells mse(O1_Trans)<=mse(O1), LODO O0 log_v0 override present)")

        # Gate 0.4: Legal causal anchor a_S, soh_dyn & unified Phase 4/6 eval functions
        for sp, ext in (("train", ext_tr), ("val", ext_va)):
            for S in PREFIX_GRID:
                assert np.all(np.isfinite(ext["a_S_by_S"][S])), f"Gate 0.4 failed: non-finite a_S ({sp}, S={S})"
                assert np.all(np.isfinite(ext["soh_dyn_by_S"][S])), f"Gate 0.4 failed: non-finite soh_dyn ({sp}, S={S})"
        assert callable(evaluate_delta_at_S_exact) and callable(compute_fixed_horizon_metrics) and callable(paired_cluster_bootstrap)
        receipt["gate0_4_eval_anchor"] = {"status": "PASS"}
        print("  [Gate 0.4 PASS] Causal anchor a_S, 22d soh_dyn, and unified Phase 4/6 evaluation functions verified")

        # Gate 0.5: 12d compact causal echem features coverage & relative progress semantics
        cov_report = {}
        for sp, ext in (("train", ext_tr), ("val", ext_va)):
            for S in PREFIX_GRID:
                e12 = ext["echem_by_S"][S]
                fin_pct = 100.0 * np.mean(np.isfinite(e12), axis=0)
                min_cov = float(np.min(fin_pct))
                med_comm = float(np.median(ext["common_pts_by_S"][S]))
                assert min_cov >= 95.0, f"Gate 0.5 failed: {sp} S={S} min feature coverage {min_cov:.2f}% < 95%"
                cov_report[f"{sp}_S{S}"] = {"min_feat_cov_pct": round(min_cov, 2), "med_common_pts": med_comm}
        receipt["gate0_5_echem12"] = cov_report
        receipt["gate0_5_echem12"]["status"] = "PASS"
        print(f"  [Gate 0.5 PASS] 12d EChem features >=95% finite across all S (train/val): {cov_report}")

        # Gate 0.6: Future-perturbation invariance + nonneg + exact anchor + long-horizon + 2-step zero-init grad test
        # A. Perturb future (>S) tensors on a tiny copy and assert zero change in extracted features up to S
        for S in PREFIX_GRID:
            b_pert = {
                "file_name": list(b_tr["file_name"][:6]),
                "R": b_tr["R"][:6].clone(),
                "R_mask": b_tr["R_mask"][:6].clone(),
                "V_seq_v3_100": b_tr["V_seq_v3_100"][:6].clone(),
                "V_valid_v3_100": b_tr["V_valid_v3_100"][:6].clone(),
                "q_prefix": b_tr["q_prefix"][:6].clone(),
                "q_prefix_valid": b_tr["q_prefix_valid"][:6].clone(),
                "cycle_valid_mask": b_tr["cycle_valid_mask"][:6].clone(),
                "soh_label_valid": b_tr["soh_label_valid"][:6].clone(),
            }
            if S < 100:
                b_pert["R"][:, S:] += 9.9
                b_pert["R_mask"][:, S:] = False
                b_pert["q_prefix"][:, S:] += 9.9
                b_pert["q_prefix_valid"][:, S:] = False
                b_pert["V_seq_v3_100"][:, S - 2 :] += 9.9
                b_pert["V_valid_v3_100"][:, S - 2 :] = False
            b_pert["soh_label_valid"][:, S:] = False
            m_sub = {k: v[:6] for k, v in meta["train"].items() if hasattr(v, "__len__") and len(v) == 578}
            r3_sub = {S2: {k: v[:6] for k, v in bundle["raw_r3_tr"][S2].items()} for S2 in PREFIX_GRID}
            t_sub = temp_npz["train_temp"][:6]
            ext_p = extract_z_and_echem_for_split(b_pert, m_sub, t_sub, r3_sub)
            for feat_k in ("z_by_S", "echem_by_S", "a_S_by_S", "soh_dyn_by_S"):
                a0 = ext_tr[feat_k][S][:6]
                a1 = ext_p[feat_k][S]
                both_fin = np.isfinite(a0) & np.isfinite(a1)
                assert np.array_equal(np.isfinite(a0), np.isfinite(a1)), f"Gate 0.6 invariance finite mismatch at S={S} ({feat_k})"
                maxd = float(np.max(np.abs(a0[both_fin] - a1[both_fin]))) if np.any(both_fin) else 0.0
                assert maxd < 1e-7, f"Gate 0.6 future leakage at S={S} ({feat_k}): max|diff|={maxd}"

        # B. Mathematical contract checks on TWPGDMModel on target GPU
        m_test = TWPGDMModel("D3-4").to(device)
        m_test.eval()
        z_dummy = torch.randn(4, 13, device=device)
        xs_dummy = torch.randn(4, 37, device=device)
        xe_dummy = torch.randn(4, 13, device=device)
        aS_dummy = torch.full((4,), 0.95, device=device)
        tS_dummy = torch.tensor([9.0, 24.0, 49.0, 99.0], device=device)
        h_zero = torch.tensor([0.0], device=device)
        h_long = torch.arange(1, 5001, dtype=torch.float32, device=device)

        out0 = m_test(z_dummy, xs_dummy, xe_dummy, aS_dummy, tS_dummy, h_zero)
        assert float(out0["delta_raw"].abs().max().item()) < 1e-7, "Gate 0.6 failed: h=0 anchoring nonzero"

        outL = m_test(z_dummy, xs_dummy, xe_dummy, aS_dummy, tS_dummy, h_long)
        assert float(outL["soh_hat"].min().item()) >= 0.0, "Gate 0.6 failed: negative SOH output"
        assert float(outL["soh_hat"].max().item()) <= float(aS_dummy.max().item()) + A_TRANS_MAX + 1e-5, "Gate 0.6 failed: long-horizon bound violated"
        # Extreme stress non-negativity check: v=12.0, a=-0.08, h=5000
        d_stress = -torch.tensor(1.0, device=device) + (-A_TRANS_MAX) * m_test._eval_phi(torch.tensor([5000.0], device=device))
        soh_stress = torch.clamp(torch.tensor([0.80], device=device) + d_stress, min=0.0)
        assert float(soh_stress.min().item()) >= 0.0 and abs(float(m_test._eval_phi(torch.tensor([5000.0], device=device)).item())) < 1e-6

        # C. Patch #3: 2-Step Zero-Init Gradient Test for D3-2 and D3-4
        grad_receipt = {}
        for arm_chk in ("D3-2", "D3-4"):
            set_strict_fp32_determinism()
            torch.manual_seed(42)
            m_base = TWPGDMModel("D3-1").to(device)
            torch.manual_seed(42)
            m_chk = TWPGDMModel(arm_chk).to(device)
            # Load exact D3-1 weights into template + soh_net (D3-2/D3-4 start identical to D3-1)
            m_chk.template.load_state_dict(m_base.template.state_dict())
            m_chk.soh_net.load_state_dict(m_base.soh_net.state_dict())
            # Zero-init ONLY out_proj (single multiplicative/linear factor, avoid dead gating)
            assert m_chk.echem_net.out_proj.weight.abs().max().item() == 0.0
            if m_chk.trans_net is not None:
                assert m_chk.trans_net.out_proj.weight.abs().max().item() == 0.0

            xb_z = torch.randn(16, 13, device=device)
            xb_s = torch.randn(16, 37, device=device)
            xb_e = torch.randn(16, 13, device=device)
            xb_aS = torch.full((16,), 0.96, device=device)
            xb_tS = torch.full((16,), 24.0, device=device)
            hb = torch.arange(1, 501, dtype=torch.float32, device=device)
            tgt_b = torch.linspace(-0.001, -0.15, 500, device=device)[None, :].expand(16, 500)

            with torch.no_grad():
                p_base = m_base(xb_z, xb_s, xb_e, xb_aS, xb_tS, hb)["delta_pred"]
                p_chk = m_chk(xb_z, xb_s, xb_e, xb_aS, xb_tS, hb)["delta_pred"]
                diff_s1 = float((p_chk - p_base).abs().max().item())
            assert diff_s1 < 1e-6, f"Gate 0.6 Step-1 equivalence failed for {arm_chk}: {diff_s1}"

            opt = torch.optim.AdamW(make_param_groups(m_chk), lr=LR)
            # Step 1
            opt.zero_grad(set_to_none=True)
            loss1 = torch.mean((m_chk(xb_z, xb_s, xb_e, xb_aS, xb_tS, hb)["delta_pred"] - tgt_b) ** 2)
            loss1.backward()
            g1_echem_out = float(m_chk.echem_net.out_proj.weight.grad.abs().max().item())
            assert g1_echem_out > 0.0, f"Gate 0.6 Step-1 zero grad on echem out_proj ({arm_chk})"
            if m_chk.trans_net is not None:
                g1_tr_out = float(m_chk.trans_net.out_proj.weight.grad.abs().max().item())
                assert g1_tr_out > 0.0, f"Gate 0.6 Step-1 zero grad on trans out_proj ({arm_chk})"
            opt.step()

            # Step 2: ALL upstream params of echem_net and trans_net MUST have non-zero gradients
            opt.zero_grad(set_to_none=True)
            loss2 = torch.mean((m_chk(xb_z, xb_s, xb_e, xb_aS, xb_tS, hb)["delta_pred"] - tgt_b) ** 2)
            loss2.backward()
            s2_echem = {n: float(p.grad.abs().max().item()) for n, p in m_chk.echem_net.named_parameters()}
            assert all(v > 0.0 for v in s2_echem.values()), f"Gate 0.6 Step-2 dead gradient in echem_net ({arm_chk}): {s2_echem}"
            s2_trans = {}
            if m_chk.trans_net is not None:
                s2_trans = {n: float(p.grad.abs().max().item()) for n, p in m_chk.trans_net.named_parameters()}
                assert all(v > 0.0 for v in s2_trans.values()), f"Gate 0.6 Step-2 dead gradient in trans_net ({arm_chk}): {s2_trans}"
            grad_receipt[arm_chk] = {"step1_eq_diff": diff_s1, "step1_echem_out_grad": g1_echem_out, "step2_echem": s2_echem, "step2_trans": s2_trans}

        receipt["gate0_6_contract_and_2step_grad"] = {**grad_receipt, "status": "PASS"}
        print("  [Gate 0.6 PASS] Future invariance, non-negativity, exact anchor, bounds, and 2-step zero-init grads all PASS!")
    except Exception as exc:
        print(f"\nGATE0_BLOCKED — STOP: {exc}", flush=True)
        sys.exit(1)

    return receipt


def compute_implied_eol_batch(delta_pred: np.ndarray, a_S: np.ndarray, S: int) -> np.ndarray:
    """Compute trajectory-implied EOL on cycles > S (c = S+1..5000); ties >5000 ordered by final SOH."""
    n = delta_pred.shape[0]
    soh_fut = a_S[:, None] + delta_pred[:, : MAX_TARGET_LEN - S]  # (N, 5000-S)
    eol_hat = np.empty(n, dtype=np.float64)
    for i in range(n):
        hit = np.where(soh_fut[i] <= 0.80)[0]
        if hit.size > 0:
            eol_hat[i] = float(S + 1 + int(hit[0]))
        else:
            eol_hat[i] = 5000.0 + max(0.0, float(soh_fut[i, -1]) - 0.80) * 10000.0
    return eol_hat


def eval_810_pairs_rate_vs_eol(
    pairs: List[Tuple[int, int, str]],
    eol_arr: np.ndarray,
    val_base: np.ndarray,
    val_arm: np.ndarray,
    higher_is_longer: bool,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate 810-pair accuracy cleanly separating rate ordering vs implied-EOL ordering."""
    # evaluate_810_pair_ranking expects lower score = longer life (`lv_i < lv_j => EOL_i > EOL_j`),
    # so pass -val when higher score means longer life (implied EOL).
    s_b = -val_base if higher_is_longer else val_base
    s_a = -val_arm if higher_is_longer else val_arm
    return evaluate_810_pair_ranking(pairs, eol_arr, s_b, s_a, n_boot=n_boot, seed=seed)


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-path", type=str, default=None)
    ap.add_argument("--meta-path", type=str, default=None)
    ap.add_argument("--temp-cache", type=str, default=None)
    ap.add_argument("--runs-dir", type=str, default=str(REPO_ROOT / "tmp_d3_runs"))
    ap.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "reports" / "tw_pgdm_d3"))
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--require-gpu", action="store_true")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    ap.add_argument("--gate0-only", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    bp, mp, tp = resolve_default_paths(args.bundle_path, args.meta_path, args.temp_cache)
    out_dir = Path(args.out_dir)
    runs_dir = Path(args.runs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    # Hardware Verification (Strict Designated Server GPU; never fallback to 4060!)
    try:
        device = resolve_and_verify_device(args.device, require_gpu=args.require_gpu, expected_gpu_substr=args.expected_gpu)
    except Exception as exc:
        print(f"BLOCKED — STOP: GPU verification failed: {exc}", flush=True)
        sys.exit(2)

    dev_name, gpu_uuid = "cpu", "cpu"
    if device.type == "cuda":
        dev_name = torch.cuda.get_device_name(device.index or 0)
        props = torch.cuda.get_device_properties(device.index or 0)
        gpu_uuid = str(getattr(props, "uuid", ""))
        if not gpu_uuid:
            try:
                vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[device.index or 0]
                sp = subprocess.run(
                    ["nvidia-smi", f"--id={vis}", "--query-gpu=uuid", "--format=csv,noheader"],
                    capture_output=True, text=True, check=False
                )
                gpu_uuid = sp.stdout.strip()
            except Exception:
                gpu_uuid = "unknown"
    hostname = socket.gethostname()
    print(f"[ENV] host={hostname}, device={device}, gpu_name={dev_name}, gpu_uuid={gpu_uuid}")

    # Load verified test-free caches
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

    ext_tr = extract_z_and_echem_for_split(tr_sp, meta["train"], temp_npz["train_temp"], bundle["raw_r3_tr"])
    ext_va = extract_z_and_echem_for_split(va_sp, meta["val"], temp_npz["val_temp"], bundle["raw_r3_va"])

    gate0_receipt = run_gate0_hard_checks(bundle, meta, temp_npz, ext_tr, ext_va, device)

    run_cfg = {
        "phase": "D3",
        "arms": list(D3_ARMS),
        "prefixes": list(PREFIX_GRID),
        "seeds": list(SEEDS),
        "epochs": EPOCHS,
        "lr": LR,
        "wd_main": WD_MAIN,
        "wd_echem": WD_ECHEM,
        "T0": T0_REF,
        "eps": EPS_BASIS,
        "p": list(BASIS_POWERS),
        "A": 1.0,
        "v_bounds": [V_MIN, V_MAX],
        "echem_delta_bound": ECHEM_DELTA_BOUND,
        "tau_fast": TAU_FAST,
        "tau_slow": TAU_SLOW,
        "a_trans_max": A_TRANS_MAX,
        "hostname": hostname,
        "gpu_name": dev_name,
        "gpu_uuid": gpu_uuid,
        "train_ordered_id_sha256": compute_ordered_id_sha256(tr_sp["file_name"]),
        "val_ordered_id_sha256": compute_ordered_id_sha256(va_sp["file_name"]),
        "data_version_hash": bundle.get("data_version_hash", ""),
        "preprocess_version_hash": compute_preprocess_version_hash(REPO_ROOT),
    }
    run_cfg["run_config_hash"] = compute_run_config_hash(run_cfg)
    write_strict_json(out_dir / "d3_provenance_and_gate0.json", {"config": run_cfg, "gate0": gate0_receipt})
    print(f"[CONFIG] run_config_hash={run_cfg['run_config_hash'][:16]}")

    if args.gate0_only:
        print("[GATE0-ONLY] All Gate 0 checks passed cleanly. Exiting (--gate0-only).")
        return

    # =========================================================================
    # Formal Training: 10-Fold LODO (train 578) + Full-578 Fit (eval VAL_183)
    # =========================================================================
    print("\n=== Starting Formal TW-PGDM Training on GPU (5 Arms x 11 Contexts x 2 Seeds) ===")
    dset_tr = np.asarray(tr_sp["dataset"])
    rc_tr = tr_sp["right_censored"].numpy().astype(bool)
    eol_tr = tr_sp["eol_cycle_number"].numpy()

    # Allocate storage for predictions & learned latent parameters
    preds_delta = {(sp, arm, sd): {S: np.zeros((n_tr if sp == "lodo" else n_va, MAX_TARGET_LEN), dtype=np.float32) for S in PREFIX_GRID}
                   for sp in ("lodo", "val") for arm in D3_ARMS for sd in SEEDS}
    diag_params = {(sp, arm, sd): {k: np.zeros((n_tr if sp == "lodo" else n_va, 4), dtype=np.float32)
                                   for k in ("v", "log_v", "a_trans", "g_elec", "nonneg_cnt")}
                   for sp in ("lodo", "val") for arm in D3_ARMS for sd in SEEDS}

    contexts: List[Tuple[str, np.ndarray, np.ndarray, str]] = []
    for ds in DATASET_ORDER:
        te_m = dset_tr == ds
        contexts.append((f"lodo_{ds}", ~te_m, te_m, "lodo"))
    contexts.append(("full578_val", np.ones(n_tr, dtype=bool), np.ones(n_va, dtype=bool), "val"))

    for ctx_name, tr_mask, ev_mask, eval_sp in contexts:
        t_ctx = time.perf_counter()
        tr_idx = np.where(tr_mask)[0]
        ev_idx = np.where(ev_mask)[0]
        ctx_ckpt = runs_dir / f"{ctx_name}_{run_cfg['run_config_hash'][:12]}.npz"
        if ctx_ckpt.is_file():
            ck = np.load(ctx_ckpt, allow_pickle=False)
            for arm_name in D3_ARMS:
                for sd in SEEDS:
                    dp_arr = ck[f"{arm_name}_s{sd}_delta"]
                    for s_idx, S in enumerate(PREFIX_GRID):
                        preds_delta[(eval_sp, arm_name, sd)][S][ev_idx] = dp_arr[:, s_idx, :]
                    for pk in ("v", "log_v", "a_trans", "g_elec", "nonneg_cnt"):
                        diag_params[(eval_sp, arm_name, sd)][pk][ev_idx] = ck[f"{arm_name}_s{sd}_{pk}"]
            print(f"  [Context {ctx_name:15s}] loaded verified ckpt ({ctx_ckpt.name})")
            continue

        ev_raw_sp = tr_sp if eval_sp == "lodo" else va_sp
        ev_ext = ext_tr if eval_sp == "lodo" else ext_va

        std_stats = fit_fold_standardizers(ext_tr, tr_mask)
        pack_tr = build_tensor_pack_for_split(tr_sp, ext_tr, std_stats)
        pack_ev = build_tensor_pack_for_split(ev_raw_sp, ev_ext, std_stats)
        sup_tgt, sup_w = build_supervision_tensors(tr_sp, ext_tr, tr_mask, device)

        ck_save: Dict[str, np.ndarray] = {}
        for sd in SEEDS:
            # 1. D3-0: Static template only
            m0 = train_single_arm("D3-0", pack_tr, sup_tgt, sup_w, tr_idx, sd, device)
            p0 = predict_arm_split(m0, pack_ev, ev_idx, device)

            # Sample shared D3-1 SOHRateNet init once per (context, seed)
            set_strict_fp32_determinism()
            torch.manual_seed(sd + 10000)
            init_soh_state = copy.deepcopy(SOHRateNet(37).state_dict())

            # 2. D3-1: Jointly train TemplateNet (warm-started from D3-0) + SOHRateNet (Patch #1)
            m1 = train_single_arm(
                "D3-1", pack_tr, sup_tgt, sup_w, tr_idx, sd, device,
                warm_template_state=m0.template.state_dict(),
                freeze_template=False,
                init_soh_state=init_soh_state,
            )
            p1 = predict_arm_split(m1, pack_ev, ev_idx, device)
            frozen_tpl_state = copy.deepcopy(m1.template.state_dict())

            # 3. D3-2, D3-3, D3-4: Frozen D3-1 template + exact same init_soh_state (Patch #1)
            m2 = train_single_arm(
                "D3-2", pack_tr, sup_tgt, sup_w, tr_idx, sd, device,
                warm_template_state=frozen_tpl_state, freeze_template=True, init_soh_state=init_soh_state,
            )
            p2 = predict_arm_split(m2, pack_ev, ev_idx, device)

            m3 = train_single_arm(
                "D3-3", pack_tr, sup_tgt, sup_w, tr_idx, sd, device,
                warm_template_state=frozen_tpl_state, freeze_template=True, init_soh_state=init_soh_state,
            )
            p3 = predict_arm_split(m3, pack_ev, ev_idx, device)

            m4 = train_single_arm(
                "D3-4", pack_tr, sup_tgt, sup_w, tr_idx, sd, device,
                warm_template_state=frozen_tpl_state, freeze_template=True, init_soh_state=init_soh_state,
            )
            p4 = predict_arm_split(m4, pack_ev, ev_idx, device)

            for arm_name, p_dict in zip(D3_ARMS, (p0, p1, p2, p3, p4)):
                ck_save[f"{arm_name}_s{sd}_delta"] = p_dict["delta_pred"].astype(np.float32)
                for s_idx, S in enumerate(PREFIX_GRID):
                    preds_delta[(eval_sp, arm_name, sd)][S][ev_idx] = p_dict["delta_pred"][:, s_idx, :]
                for pk in ("v", "log_v", "a_trans", "g_elec", "nonneg_cnt"):
                    diag_params[(eval_sp, arm_name, sd)][pk][ev_idx] = p_dict[pk]
                    ck_save[f"{arm_name}_s{sd}_{pk}"] = p_dict[pk].astype(np.float32)

        np.savez_compressed(ctx_ckpt, **ck_save)
        print(f"  [Context {ctx_name:15s}] finished 2 seeds x 5 arms in {time.perf_counter() - t_ctx:.1f}s")

    # =========================================================================
    # Unified Phase 4/6 Exact Evaluation & Diagnostic Tables
    # =========================================================================
    print("\n=== Computing Unified Phase D3 Evaluation & Diagnostics ===")
    a_tr_S = ext_tr["a_S_by_S"]
    a_va_S = ext_va["a_S_by_S"]

    summary_rows: List[Dict[str, Any]] = []
    by_ds_rows: List[Dict[str, Any]] = []
    eval_cache: Dict[Tuple[str, str, int], Dict[str, Any]] = {}

    for sp_lbl, sp_data, a_S_map in (("LODO_578", tr_sp, a_tr_S), ("VAL_183", va_sp, a_va_S)):
        sp_key = "lodo" if sp_lbl == "LODO_578" else "val"
        ds_list = list(sp_data["dataset"])
        ds_arr = np.asarray(ds_list)
        rc_arr = sp_data["right_censored"].numpy().astype(bool)

        for arm in D3_ARMS:
            seed_pooled = {}
            for sd in SEEDS:
                by_S_ev = {
                    S: evaluate_delta_at_S_exact(preds_delta[(sp_key, arm, sd)][S], sp_data, a_S_map[S], S)
                    for S in PREFIX_GRID
                }
                pooled = pool_multiprefix_exact(by_S_ev, sp_data)
                seed_pooled[sd] = pooled
                eval_cache[(sp_lbl, arm, sd)] = pooled

                # Parameter diagnostics averaged across S
                dp = diag_params[(sp_key, arm, sd)]
                v_all = dp["v"]
                at_all = dp["a_trans"]
                v_lo_hit = float(np.mean(v_all <= V_MIN * 1.01) * 100.0)
                v_hi_hit = float(np.mean(v_all >= V_MAX * 0.99) * 100.0)
                a_hit = float(np.mean(np.abs(at_all) >= A_TRANS_MAX * 0.99) * 100.0) if arm in ("D3-3", "D3-4") else 0.0
                # Non-negative clamp fraction across valid predicted points
                nonneg_pct = float(np.mean(dp["nonneg_cnt"]) / MAX_TARGET_LEN * 100.0)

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
                            "anchor_mse": round(ov_s["anchor_mse"], 7),
                            "v_med": np.nan,
                            "a_trans_rms": np.nan,
                            "v_lo_hit_pct": np.nan,
                            "v_hi_hit_pct": np.nan,
                            "a_hit_pct": np.nan,
                            "nonneg_proj_pct": np.nan,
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
                            "anchor_mse": 0.0,
                            "v_med": round(float(np.median(v_all)), 4) if sub_lbl == "ALL" else np.nan,
                            "a_trans_rms": round(float(np.sqrt(np.mean(at_all ** 2))), 5) if (sub_lbl == "ALL" and arm in ("D3-3", "D3-4")) else (0.0 if sub_lbl == "ALL" else np.nan),
                            "v_lo_hit_pct": round(v_lo_hit, 3) if sub_lbl == "ALL" else np.nan,
                            "v_hi_hit_pct": round(v_hi_hit, 3) if sub_lbl == "ALL" else np.nan,
                            "a_hit_pct": round(a_hit, 3) if sub_lbl == "ALL" else np.nan,
                            "nonneg_proj_pct": round(nonneg_pct, 4) if sub_lbl == "ALL" else np.nan,
                        }
                    )

                # Independent 101 Right-Censored subset row (on LODO_578) & VAL_183 right-censored
                if np.any(rc_arr):
                    rc_cell_chg = float(np.nanmean(pooled["cell"]["eq_cell_chg_mse"][rc_arr & pooled["cell"]["valid_chg"]]))
                    rc_pt_mape = 100.0 * float(np.sum(pooled["cell"]["ape_sum"][rc_arr])) / max(int(np.sum(pooled["cell"]["ape_pts"][rc_arr])), 1)
                    summary_rows.append(
                        {
                            "scope": sp_lbl,
                            "subset": "RIGHT_CENSORED_ONLY",
                            "arm": arm,
                            "seed": str(sd),
                            "S": "ALL_S",
                            "n_cells": int(np.sum(rc_arr)),
                            "pt_mape_pct": round(rc_pt_mape, 5),
                            "cell_mape_pct": np.nan,
                            "pt_chg_mse": np.nan,
                            "cell_chg_mse": round(rc_cell_chg, 7),
                            "ds_macro_cell_chg_mse": np.nan,
                            "anchor_mse": np.nan,
                            "v_med": round(float(np.median(v_all[rc_arr])), 4),
                            "a_trans_rms": round(float(np.sqrt(np.mean(at_all[rc_arr] ** 2))), 5) if arm in ("D3-3", "D3-4") else 0.0,
                            "v_lo_hit_pct": round(float(np.mean(v_all[rc_arr] <= V_MIN * 1.01) * 100.0), 3),
                            "v_hi_hit_pct": round(float(np.mean(v_all[rc_arr] >= V_MAX * 0.99) * 100.0), 3),
                            "a_hit_pct": round(float(np.mean(np.abs(at_all[rc_arr]) >= A_TRANS_MAX * 0.99) * 100.0), 3) if arm in ("D3-3", "D3-4") else 0.0,
                            "nonneg_proj_pct": round(float(np.mean(dp["nonneg_cnt"][rc_arr]) / MAX_TARGET_LEN * 100.0), 4),
                        }
                    )

            # 2-seed mean
            mean_pooled = average_seed_evals_exact(seed_pooled[42], seed_pooled[2024])
            eval_cache[(sp_lbl, arm, -1)] = mean_pooled
            v_mean_p = 0.5 * (diag_params[(sp_key, arm, 42)]["v"] + diag_params[(sp_key, arm, 2024)]["v"])
            at_mean_p = 0.5 * (diag_params[(sp_key, arm, 42)]["a_trans"] + diag_params[(sp_key, arm, 2024)]["a_trans"])
            nn_mean_p = 0.5 * (diag_params[(sp_key, arm, 42)]["nonneg_cnt"] + diag_params[(sp_key, arm, 2024)]["nonneg_cnt"])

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
                        "anchor_mse": 0.0,
                        "v_med": round(float(np.median(v_mean_p)), 4) if sub_lbl == "ALL" else np.nan,
                        "a_trans_rms": round(float(np.sqrt(np.mean(at_mean_p ** 2))), 5) if (sub_lbl == "ALL" and arm in ("D3-3", "D3-4")) else (0.0 if sub_lbl == "ALL" else np.nan),
                        "v_lo_hit_pct": round(float(np.mean(v_mean_p <= V_MIN * 1.01) * 100.0), 3) if sub_lbl == "ALL" else np.nan,
                        "v_hi_hit_pct": round(float(np.mean(v_mean_p >= V_MAX * 0.99) * 100.0), 3) if sub_lbl == "ALL" else np.nan,
                        "a_hit_pct": round(float(np.mean(np.abs(at_mean_p) >= A_TRANS_MAX * 0.99) * 100.0), 3) if (sub_lbl == "ALL" and arm in ("D3-3", "D3-4")) else (0.0 if sub_lbl == "ALL" else np.nan),
                        "nonneg_proj_pct": round(float(np.mean(nn_mean_p) / MAX_TARGET_LEN * 100.0), 4) if sub_lbl == "ALL" else np.nan,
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
                        "anchor_mse": np.nan,
                        "v_med": round(float(np.median(v_mean_p[rc_arr])), 4),
                        "a_trans_rms": round(float(np.sqrt(np.mean(at_mean_p[rc_arr] ** 2))), 5) if arm in ("D3-3", "D3-4") else 0.0,
                        "v_lo_hit_pct": np.nan, "v_hi_hit_pct": np.nan, "a_hit_pct": np.nan, "nonneg_proj_pct": np.nan,
                    }
                )

            # By-dataset rows (2-seed mean + per seed)
            for ds in sorted(mean_pooled["by_dataset"].keys()):
                bd = mean_pooled["by_dataset"][ds]
                d1_ref = eval_cache[(sp_lbl, "D3-1", -1)]["by_dataset"][ds] if arm != "D3-1" and (sp_lbl, "D3-1", -1) in eval_cache else None
                d3_ref = eval_cache[(sp_lbl, "D3-3", -1)]["by_dataset"][ds] if arm == "D3-4" and (sp_lbl, "D3-3", -1) in eval_cache else None
                m_ds = ds_arr == ds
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
                        "delta_vs_d3_1_cell_chg": round(d1_ref["cell_change_mse"] - bd["cell_change_mse"], 7) if d1_ref else np.nan,
                        "delta_vs_d3_3_cell_chg": round(d3_ref["cell_change_mse"] - bd["cell_change_mse"], 7) if d3_ref else np.nan,
                        "v_med": round(float(np.median(v_mean_p[m_ds])), 4),
                        "a_trans_rms": round(float(np.sqrt(np.mean(at_mean_p[m_ds] ** 2))), 5) if arm in ("D3-3", "D3-4") else 0.0,
                    }
                )

    # Horizon Decomposition (h=100, 500, 1000, ALL_FUTURE relative spans on LODO_578)
    hrz_rows: List[Dict[str, Any]] = []
    for arm in D3_ARMS:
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
                    "within_spearman_macro": round(0.5 * (r42["within_spearman_macro"] + r24["within_spearman_macro"]), 4) if (math.isfinite(r42["within_spearman_macro"]) and math.isfinite(r24["within_spearman_macro"])) else np.nan,
                    "within_spearman_pooled": round(0.5 * (r42["within_spearman_pooled"] + r24["within_spearman_pooled"]), 4) if (math.isfinite(r42["within_spearman_pooled"]) and math.isfinite(r24["within_spearman_pooled"])) else np.nan,
                }
            )

    # Paired Cluster Bootstrap: Trajectory Comparisons + 810-Pair Rate vs Implied-EOL Diagnostics
    boot_rows: List[Dict[str, Any]] = []
    pairs_810 = build_810_early_similar_pairs(tr_sp)
    cond_tr = tr_sp["aging_condition_id"].numpy()
    dset_tr_list = list(tr_sp["dataset"])

    # Trajectory paired cluster bootstrap (2-seed mean cell_chg_mse & cell_mape_pct)
    for sp_lbl, sp_data in (("LODO_578", tr_sp), ("VAL_183", va_sp)):
        cids = [f"{d}_{int(c)}" for d, c in zip(sp_data["dataset"], sp_data["aging_condition_id"].numpy())]
        for base_arm, tgt_arm in (("D3-0", "D3-1"), ("D3-1", "D3-2"), ("D3-1", "D3-3"), ("D3-2", "D3-4"), ("D3-3", "D3-4")):
            b_cell = eval_cache[(sp_lbl, base_arm, -1)]["cell"]
            t_cell = eval_cache[(sp_lbl, tgt_arm, -1)]["cell"]
            vc = b_cell["valid_chg"] & t_cell["valid_chg"]
            bc_chg = paired_cluster_bootstrap(
                b_cell["eq_cell_chg_mse"][vc],
                t_cell["eq_cell_chg_mse"][vc],
                [cids[i] for i in np.where(vc)[0]],
                n_boot=5000,
                seed=2026,
            )
            boot_rows.append(
                {
                    "test_type": "trajectory_cell_chg_mse",
                    "scope": sp_lbl,
                    "comparison": f"{tgt_arm} vs {base_arm}",
                    "S": "ALL_S",
                    "metric_base": round(bc_chg["a1_mean"], 7),
                    "metric_target": round(bc_chg["arm_mean"], 7),
                    "diff_improvement": round(bc_chg["paired_diff_mean"], 7),
                    "ci_lo": round(bc_chg["ci_95_lo"], 7),
                    "ci_hi": round(bc_chg["ci_95_hi"], 7),
                    "prob_positive_pct": round(bc_chg["prob_positive_pct"], 2),
                    "macro7_base": np.nan,
                    "macro7_target": np.nan,
                    "notes": f"rel_imp={bc_chg['rel_imp_pct']:+.2f}%, improved_cells={bc_chg['improved_cells']}/{bc_chg['n_cells']}",
                }
            )

    # 810-pair Rate Ordering vs Trajectory-Implied EOL Ordering (strictly separated!)
    for s_idx, S in enumerate(PREFIX_GRID):
        for base_arm, tgt_arm in (("D3-0", "D3-1"), ("D3-1", "D3-2"), ("D3-3", "D3-4"), ("D3-1", "D3-4")):
            # 2-seed average log_v and delta_pred
            lv_b = 0.5 * (diag_params[("lodo", base_arm, 42)]["log_v"][:, s_idx] + diag_params[("lodo", base_arm, 2024)]["log_v"][:, s_idx])
            lv_t = 0.5 * (diag_params[("lodo", tgt_arm, 42)]["log_v"][:, s_idx] + diag_params[("lodo", tgt_arm, 2024)]["log_v"][:, s_idx])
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

            dp_b = 0.5 * (preds_delta[("lodo", base_arm, 42)][S] + preds_delta[("lodo", base_arm, 2024)][S])
            dp_t = 0.5 * (preds_delta[("lodo", tgt_arm, 42)][S] + preds_delta[("lodo", tgt_arm, 2024)][S])
            eol_hat_b = compute_implied_eol_batch(dp_b, a_tr_S[S], S)
            eol_hat_t = compute_implied_eol_batch(dp_t, a_tr_S[S], S)
            r_eol = eval_810_pairs_rate_vs_eol(pairs_810, eol_tr, eol_hat_b, eol_hat_t, higher_is_longer=True, n_boot=2000, seed=42)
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

    _write_csv(out_dir / "d3_summary.csv", summary_rows)
    _write_csv(out_dir / "d3_by_dataset.csv", by_ds_rows)
    _write_csv(out_dir / "d3_horizon_decomposition.csv", hrz_rows)
    _write_csv(out_dir / "d3_paired_bootstrap.csv", boot_rows)

    print("\n=== D3 2-Seed Mean Summary (LODO_578 ALL & VAL_183 ALL) ===")
    for r in summary_rows:
        if r["seed"] == "mean" and r["subset"] in ("ALL", "RIGHT_CENSORED_ONLY") and r["S"] == "ALL_S":
            print(
                f"  {r['scope']:8s} {r['subset']:19s} {r['arm']:5s} | CellChg={r['cell_chg_mse']:.7f} "
                f"PtChg={r['pt_chg_mse']} PtMAPE={r['pt_mape_pct']:.4f}% MacroCellChg={r['ds_macro_cell_chg_mse']}"
            )
    print(f"\n[DONE] Phase D3 completed in {time.perf_counter() - t_start:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()

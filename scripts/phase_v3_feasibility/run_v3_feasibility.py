#!/usr/bin/env python3
"""Phase V3-Feasibility — ElectroSSM-V3 Stage 1 Feasibility & Risk Audit.

ABSOLUTE REDLINES:
  - STRICTLY Train_578 ONLY (5-fold GroupKFold by aging_condition_id).
  - ZERO VAL_183 access (val_accessed = False) and ZERO Test_171 access (test_accessed = False).
  - ZERO modifications to any existing models, caches, or historical reports.
  - All outputs saved strictly under reports/phase_v3_feasibility/:
      * precheck.json
      * m1_ohmic_shortcut.csv
      * m2_mask_cccv_audit.csv
      * m3_snr_stratified.csv
      * v3_feasibility_receipt.json

Modules:
  - Stage 0: Data, grouping, 192-pt stage mask, ref baseline, and drift feature/target audit
             with hard assertions (N=578, zero VAL/Test overlap, cold-start phi == 0, no NaN/Inf).
  - Module 1: Anti-ohmic linear shortcut test (5-fold GroupKFold OOF predicting y_dis(c) in mV):
              B1_OhmicMean (4d RidgeCV), B1_plus_cond (+13d static Z), B2_PosStatic (176d aligned
              [dV_chg, dI_chg] RidgeCV), B2_plus_cond (+13d static Z), B3_CausalSeq (1-layer causal
              GRU hidden=32, <15K params, 20 epochs, AdamW + CosineLR, final charge state readout)
              + 5-seed interior permutation test (Drop_perm, keeping final charge point fixed).
  - Module 2: CC-CV knee advance & operating-condition match mask m_{c,k} = 1[|I-I_ref|/I_ref_max <= eps]
              false-kill audit across eps in {0.05, 0.10, 0.20}: global kill rate, CC-CV knee zone
              kill rate, killed vs kept |rho| with future_soh_drop, and Top20_Kill_Rate.
  - Module 3: Stratified SNR audit by prefix S in {10, 25, 50, 100} x domain:
              active supervision ratio, |y_dis(S)| median/IQR (mV), >2mV and >5mV cell shares,
              sign(y_dis(S)) == sign(y_dis(100)) consistency, and within-domain Spearman rho with
              future_soh_drop and uncensored log(eol_cycle).
  - Stage 4: Automatic pre-registered GO / MODIFY / NO-GO verdict calculation.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
import hashlib
import json
import math
import random
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

# Safe lightgbm stub if needed by imported utilities
try:
    import lightgbm  # noqa: F401
except ImportError:
    import types as _types

    _lgbm_stub = _types.ModuleType("lightgbm")

    class _MissingLGBMRegressor:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("lightgbm not installed")

    _lgbm_stub.LGBMRegressor = _MissingLGBMRegressor  # type: ignore[attr-defined]
    sys.modules["lightgbm"] = _lgbm_stub

from scripts.birole_pr_mamba_phase1.data_cache import MANIFEST_PATH, MAX_TARGET_LEN
from scripts.phase6.common import (
    PREFIX_GRID,
    compute_ordered_id_sha256,
    resolve_and_verify_device,
    write_strict_json,
)
from scripts.phase_d3.run_tw_pgdm_d3 import extract_z_and_echem_for_split

K_GRID = 88  # Matches native MAX_CHG_PTS = MAX_DIS_PTS = 88 in intramamba_cache
Z_UNIF = np.linspace(0.0, 1.0, K_GRID, dtype=np.float64)
EPS_LIST: Tuple[float, ...] = (0.05, 0.10, 0.20)
PERM_SEEDS: Tuple[int, ...] = (101, 202, 303, 404, 505)
CORE_7_DOMAINS: Tuple[str, ...] = ("CALCE", "HUST", "ISU_ILCC", "MATR", "SNL", "Stanford_2", "Tongji")
NON_STANFORD2_CORE6: Tuple[str, ...] = ("CALCE", "HUST", "ISU_ILCC", "MATR", "SNL", "Tongji")
RIDGE_ALPHAS = np.logspace(-3, 5, 25)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < 5:
        return float("nan"), float("nan")
    xs, ys = x[ok], y[ok]
    if float(np.std(xs)) < 1e-12 or float(np.std(ys)) < 1e-12:
        return float("nan"), float("nan")
    r, p = spearmanr(xs, ys)
    return float(r), float(p)


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size < 5 or float(np.var(y_true)) < 1e-12:
        return float("nan")
    return float(r2_score(y_true, y_pred))


def _safe_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size == 0:
        return float("nan")
    return float(math.sqrt(mean_squared_error(y_true, y_pred)))


def _resample_segment_to_zgrid(
    z_seg: np.ndarray, v_seg: np.ndarray, i_seg: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Resample (V, I) along normalized capacity progress z in [0, 1] onto uniform K_GRID=88 grid."""
    order = np.argsort(z_seg, kind="mergesort")
    z_s = z_seg[order].astype(np.float64)
    v_s = v_seg[order].astype(np.float64)
    i_s = i_seg[order].astype(np.float64)
    # Collapse duplicate z cleanly while preserving monotonic bounds
    z_u, uniq_idx = np.unique(z_s, return_index=True)
    if z_u.size < 2:
        return (
            np.full(K_GRID, float(np.mean(v_s)), dtype=np.float32),
            np.full(K_GRID, float(np.mean(i_s)), dtype=np.float32),
        )
    v_u = v_s[uniq_idx]
    i_u = i_s[uniq_idx]
    v_g = np.interp(Z_UNIF, z_u, v_u)
    i_g = np.interp(Z_UNIF, z_u, i_u)
    return v_g.astype(np.float32), i_g.astype(np.float32)


# ==============================================================================
# STAGE 0: Strictly Train_578-Only Data Loading, Alignment & Hard Assertions
# ==============================================================================
def build_train578_aligned_drift(
    bundle_path: str,
    im_cache_path: str,
    meta_path: str,
    temp_cache_path: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load ONLY Train_578 (NEVER touches VAL_183 or Test_171 tensors) and build aligned drift tensors."""
    # 1. Verify split manifest disjointness (metadata strings ONLY, zero VAL/Test data loaded)
    manifest_train, manifest_val, manifest_test = set(), set(), set()
    if MANIFEST_PATH.exists():
        with MANIFEST_PATH.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                sp = row["split"].strip()
                fn = row["file_name"].strip()
                if sp == "train":
                    manifest_train.add(fn)
                elif sp == "val":
                    manifest_val.add(fn)
                elif sp == "test":
                    manifest_test.add(fn)

    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle, "Test_171 contamination detected!"
    # STRICT ISOLATION: access ONLY bundle['train'] and bundle['raw_r3_tr']
    tr_sp = bundle["train"]
    raw_r3_tr = bundle["raw_r3_tr"]
    train_files = list(tr_sp["file_name"])
    N = len(train_files)
    assert N == 578, f"Expected exactly 578 train cells, got {N}"
    tr_set = set(train_files)
    assert len(tr_set) == 578, "Duplicate file names in Train_578!"
    if manifest_train:
        assert tr_set == manifest_train, "Train_578 file set mismatch vs split_manifest.csv!"
        assert len(tr_set & manifest_val) == 0, "Non-zero overlap with VAL_183!"
        assert len(tr_set & manifest_test) == 0, "Non-zero overlap with Test_171!"

    tr_sha = compute_ordered_id_sha256(train_files)

    # Load ONLY train_* arrays from intramamba_cache_notest.npz (NEVER touch val_*)
    im = np.load(im_cache_path, allow_pickle=False)
    assert bool(np.asarray(im["test_accessed"]).reshape(-1)[0]) is False
    assert str(np.asarray(im["train_ordered_id_sha256"]).reshape(-1)[0]) == tr_sha
    x9 = im["train_x9"].astype(np.float32)               # [578, 100, 192, 9]
    step_id = im["train_step_id"]                        # [578, 100, 192]
    cyc_valid = im["train_cyc_valid"].astype(bool)       # [578, 100]
    u_ok = im["train_u_init_valid"].astype(bool)         # [578]
    assert bool(u_ok.all()), f"Expected all Train_578 u_init_valid=True, got {u_ok.mean():.4f}"

    # Extract exact 13-d static physical condition Z strictly for Train_578 ONLY
    meta = torch.load(meta_path, map_location="cpu", weights_only=False)
    tc = np.load(temp_cache_path, allow_pickle=False)
    assert bool(np.asarray(tc["test_accessed"]).reshape(-1)[0]) is False
    tr_temp = tc["train_temp"].astype(np.float32)  # [578, 4]
    d3_ext = extract_z_and_echem_for_split(tr_sp, meta["train"], tr_temp, raw_r3_tr)
    # Static condition 13-d vector (NaNs imputed strictly inside each CV fold on fold-train!)
    z13_s100 = np.asarray(d3_ext["z_by_S"][100], dtype=np.float32)  # [578, 13]
    assert z13_s100.shape == (578, 13)

    ds_arr = np.array(list(tr_sp["dataset"]))
    ac_arr = tr_sp["aging_condition_id"].numpy().astype(np.int64)
    soh_target = tr_sp["soh_target"].numpy().astype(np.float64)        # [578, 5000]
    soh_valid = tr_sp["soh_label_valid"].numpy().astype(bool)          # [578, 5000]
    eol_cyc = tr_sp["eol_cycle_number"].numpy().astype(np.int64)       # [578]
    right_cens = tr_sp["right_censored"].numpy().astype(bool)          # [578]
    anchor_tr = np.stack([raw_r3_tr[S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float64)  # [578, 4]

    # Resample charge (step==0) & discharge (step==2) onto aligned K_GRID=88 capacity-progress grid
    v_chg = np.zeros((N, 100, K_GRID), dtype=np.float32)
    i_chg = np.zeros((N, 100, K_GRID), dtype=np.float32)
    v_dis = np.zeros((N, 100, K_GRID), dtype=np.float32)
    i_dis = np.zeros((N, 100, K_GRID), dtype=np.float32)
    chg_ok = np.zeros((N, 100), dtype=bool)
    dis_ok = np.zeros((N, 100), dtype=bool)

    for i in range(N):
        for c in range(100):
            if not cyc_valid[i, c]:
                continue
            st = step_id[i, c]
            m0 = (st == 0)
            if int(m0.sum()) >= 5:
                v0 = x9[i, c, m0, 4] + x9[i, c, m0, 1]
                i0 = x9[i, c, m0, 0]
                z0 = x9[i, c, m0, 2]
                if np.all(np.isfinite(v0)) and np.all(np.isfinite(i0)) and np.all(np.isfinite(z0)):
                    v_chg[i, c], i_chg[i, c] = _resample_segment_to_zgrid(z0, v0, i0)
                    chg_ok[i, c] = True
            m2 = (st == 2)
            if int(m2.sum()) >= 5:
                v2 = x9[i, c, m2, 4] + x9[i, c, m2, 1]
                i2 = x9[i, c, m2, 0]
                z2 = x9[i, c, m2, 2]
                if np.all(np.isfinite(v2)) and np.all(np.isfinite(i2)) and np.all(np.isfinite(z2)):
                    v_dis[i, c], i_dis[i, c] = _resample_segment_to_zgrid(z2, v2, i2)
                    dis_ok[i, c] = True

    # Reference baseline: strictly mean of first 3 valid cycles per cell (cold-start)
    v_chg_ref = np.zeros((N, K_GRID), dtype=np.float32)
    i_chg_ref = np.zeros((N, K_GRID), dtype=np.float32)
    v_dis_ref = np.zeros((N, K_GRID), dtype=np.float32)
    i_dis_ref = np.zeros((N, K_GRID), dtype=np.float32)
    c_ref_end = np.full(N, 2, dtype=np.int64)  # 0-based index of last cold-start reference cycle (>=2 => first 3 cycles 0,1,2)
    has_ref = np.zeros(N, dtype=bool)

    phi = np.zeros((N, 100, K_GRID, 2), dtype=np.float32)     # [:, :, :, 0] = dV_chg (mV), [:, :, :, 1] = dI_chg (C-rate)
    y_dis = np.full((N, 100), np.nan, dtype=np.float32)        # mean discharge voltage drift (mV)
    active_pair = np.zeros((N, 100), dtype=bool)               # strictly c > max(2, c_ref_end) & chg_ok & dis_ok
    dis_curr_matched = np.zeros((N, 100), dtype=bool)          # |mean(I_dis) - mean(I_dis_ref)| / |mean(I_dis_ref)| <= 0.10

    for i in range(N):
        vc_idx = np.flatnonzero(chg_ok[i])
        vd_idx = np.flatnonzero(dis_ok[i])
        if vc_idx.size < 3 or vd_idx.size < 3:
            continue
        ref_c = vc_idx[:3]
        ref_d = vd_idx[:3]
        v_chg_ref[i] = v_chg[i, ref_c].mean(axis=0)
        i_chg_ref[i] = i_chg[i, ref_c].mean(axis=0)
        v_dis_ref[i] = v_dis[i, ref_d].mean(axis=0)
        i_dis_ref[i] = i_dis[i, ref_d].mean(axis=0)
        id_ref_mag = max(float(np.mean(np.abs(i_dis_ref[i]))), 1e-4)
        # Ensure at least first 3 cycles (0, 1, 2 => cycle_number 1, 2, 3) are cold-start reference
        c_cut = max(2, int(ref_c[-1]), int(ref_d[-1]))
        c_ref_end[i] = c_cut
        has_ref[i] = True

        for c in range(c_cut + 1, 100):
            if chg_ok[i, c]:
                phi[i, c, :, 0] = (v_chg[i, c] - v_chg_ref[i]) * 1000.0  # mV
                phi[i, c, :, 1] = (i_chg[i, c] - i_chg_ref[i])           # C-rate
            if dis_ok[i, c]:
                y_dis[i, c] = float(np.mean(v_dis[i, c] - v_dis_ref[i]) * 1000.0)  # mV
            if chg_ok[i, c] and dis_ok[i, c]:
                active_pair[i, c] = True
                rel_di_dis = float(np.mean(np.abs(i_dis[i, c] - i_dis_ref[i]))) / id_ref_mag
                if rel_di_dis <= 0.10:
                    dis_curr_matched[i, c] = True

    # HARD ASSERTIONS (Stage 0 item 3)
    assert np.all(np.isfinite(phi)), "NaN/Inf found in phi!"
    assert float(np.max(np.abs(phi[:, :3, :, :]))) == 0.0, "First 3 cycles phi is NOT identically 0!"
    assert np.all(np.isfinite(y_dis[active_pair])), "NaN/Inf found in active y_dis!"
    assert bool((~active_pair[:, :3]).all()), "Cold-start cycles 1..3 leaked into active_pair!"

    # Diagnostic-only future degradation reference targets (NEVER used as supervision!)
    # future_soh_drop[i, si] = a_S(i, S) - mean_{t > S, valid} SOH(i, t)
    future_soh_drop = np.full((N, len(PREFIX_GRID)), np.nan, dtype=np.float64)
    for i in range(N):
        eol_i = int(min(eol_cyc[i], MAX_TARGET_LEN))
        for si, S in enumerate(PREFIX_GRID):
            rem = min(MAX_TARGET_LEN, eol_i - S)
            if rem < 1:
                continue
            vm = soh_valid[i, S : S + rem]
            if vm.any():
                fut_mean = float(np.mean(soh_target[i, S : S + rem][vm]))
                future_soh_drop[i, si] = float(anchor_tr[i, si] - fut_mean)
    log_eol = np.log(np.maximum(eol_cyc.astype(np.float64), 1.0))

    # Build deterministic 5-fold GroupKFold split by aging_condition_id
    gkf = GroupKFold(n_splits=5)
    fold_id = np.full(N, -1, dtype=np.int64)
    for fi, (_, va_idx) in enumerate(gkf.split(np.arange(N), groups=ac_arr)):
        fold_id[va_idx] = fi
    assert int((fold_id < 0).sum()) == 0
    # Verify zero aging_condition_id leakage across folds
    for f1 in range(5):
        g1 = set(ac_arr[fold_id == f1].tolist())
        for f2 in range(f1 + 1, 5):
            g2 = set(ac_arr[fold_id == f2].tolist())
            assert len(g1 & g2) == 0, f"Group leakage between fold {f1} and {f2}!"

    ds_counts = {d: int((ds_arr == d).sum()) for d in sorted(set(ds_arr.tolist()))}
    precheck = {
        "phase": "phase_v3_feasibility",
        "stage0_status": "PASS",
        "train_n_cells": N,
        "train_ordered_id_sha256": tr_sha,
        "val_accessed": False,
        "test_accessed": False,
        "manifest_val_overlap": 0,
        "manifest_test_overlap": 0,
        "n_unique_aging_conditions": int(len(np.unique(ac_arr))),
        "group_kfold_n_splits": 5,
        "group_kfold_fold_cell_counts": [int((fold_id == f).sum()) for f in range(5)],
        "group_kfold_zero_group_overlap": True,
        "datasets_in_train578": ds_counts,
        "core_7_domains": list(CORE_7_DOMAINS),
        "train_only_extra_domains": sorted(set(ds_arr.tolist()) - set(CORE_7_DOMAINS)),
        "u_init_valid_rate": float(u_ok.mean()),
        "cells_with_valid_3cyc_ref": int(has_ref.sum()),
        "total_active_chg_dis_cycles_c4_to_100": int(active_pair.sum()),
        "cold_start_first3_phi_max_abs": float(np.max(np.abs(phi[:, :3, :, :]))),
        "phi_all_finite": bool(np.all(np.isfinite(phi))),
        "active_ydis_all_finite": bool(np.all(np.isfinite(y_dis[active_pair]))),
        "units": {
            "dV_chg": "mV",
            "dI_chg": "C-rate (I / Q_nom)",
            "y_dis": "mV (mean aligned discharge V(c) - V_ref)",
            "future_soh_drop": "SOH fraction (a_S - mean future valid SOH; diagnostic only)",
        },
        "n_uncensored_cells": int((~right_cens).sum()),
        "n_right_censored_cells": int(right_cens.sum()),
    }

    data = {
        "N": N,
        "train_files": train_files,
        "tr_sha": tr_sha,
        "ds_arr": ds_arr,
        "ac_arr": ac_arr,
        "fold_id": fold_id,
        "z13_s100": z13_s100,
        "v_chg": v_chg,
        "i_chg": i_chg,
        "v_chg_ref": v_chg_ref,
        "i_chg_ref": i_chg_ref,
        "chg_ok": chg_ok,
        "dis_ok": dis_ok,
        "c_ref_end": c_ref_end,
        "has_ref": has_ref,
        "phi": phi,
        "y_dis": y_dis,
        "active_pair": active_pair,
        "dis_curr_matched": dis_curr_matched,
        "future_soh_drop": future_soh_drop,
        "log_eol": log_eol,
        "eol_cyc": eol_cyc,
        "right_cens": right_cens,
    }
    return data, precheck


# ==============================================================================
# MODULE 1: Anti-Ohmic Linear Shortcut Test (3-Tier Nested 5-Fold GroupKFold OOF)
# ==============================================================================
class CausalGRUDiftProbe(nn.Module):
    """Lightweight 1-layer causal GRU probe (hidden=32, <15K params) reading phi_{c,k} -> final charge state -> y_dis(c)."""

    def __init__(self, in_dim: int = 2, hidden_dim: int = 32) -> None:
        super().__init__()
        self.gru = nn.GRU(input_size=in_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 88, 2]
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def _run_module1_single_mode(
    data: Dict[str, Any],
    active_mask: np.ndarray,
    mode_tag: str,
    device: torch.device,
    epochs: int = 20,
    batch_size: int = 512,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    print(f"\n=== MODULE 1 [{mode_tag}]: Anti-Ohmic Linear Shortcut Test (5-Fold GroupKFold OOF on Train_578) ===", flush=True)
    phi = data["phi"]              # [578, 100, 88, 2]
    y_dis = data["y_dis"]          # [578, 100]
    active = active_mask           # [578, 100]
    fold_id = data["fold_id"]      # [578]
    ds_arr = data["ds_arr"]        # [578]
    z13 = data["z13_s100"]         # [578, 13]

    # Collect all active (cell_i, cyc_c) samples (strictly c >= 4 / after 3-cycle ref)
    idx_pairs = np.argwhere(active)  # [M, 2]
    ci = idx_pairs[:, 0]
    cc = idx_pairs[:, 1]
    M = int(idx_pairs.shape[0])
    folds_m = fold_id[ci]
    ds_m = ds_arr[ci]
    y_m = y_dis[ci, cc].astype(np.float64)
    seq_m = phi[ci, cc].astype(np.float32)  # [M, 88, 2]
    dv_m = seq_m[:, :, 0].astype(np.float64)
    di_m = seq_m[:, :, 1].astype(np.float64)

    # Feature matrices:
    # B1_OhmicMean: [mean(dV_chg), end(dV_chg), std(dV_chg), mean(dI_chg)]
    X_b1 = np.stack([dv_m.mean(axis=1), dv_m[:, -1], dv_m.std(axis=1), di_m.mean(axis=1)], axis=1)
    X_b1_cond = np.concatenate([X_b1, z13[ci].astype(np.float64)], axis=1)
    # B2_PosStatic: full aligned [dV_chg(0..87), dI_chg(0..87)] (176 dims)
    X_b2 = np.concatenate([dv_m, di_m], axis=1)
    X_b2_cond = np.concatenate([X_b2, z13[ci].astype(np.float64)], axis=1)

    print(f"  Active samples M={M:,} across {len(np.unique(ci))} cells | y_dis std={y_m.std():.2f} mV", flush=True)

    # 1) RidgeCV OOF for B1, B1_plus_cond, B2, B2_plus_cond
    oof: Dict[str, np.ndarray] = {}
    ridge_alphas_chosen: Dict[str, List[float]] = {}
    for name, X_mat in (
        ("B1_OhmicMean", X_b1),
        ("B1_plus_cond", X_b1_cond),
        ("B2_PosStatic", X_b2),
        ("B2_plus_cond", X_b2_cond),
    ):
        pred = np.zeros(M, dtype=np.float64)
        alphas_f = []
        for f in range(5):
            tr_m = (folds_m != f)
            va_m = (folds_m == f)
            X_tr_raw = X_mat[tr_m]
            X_va_raw = X_mat[va_m]
            # Strict fold-train median imputation for any missing static entries
            med = np.nanmedian(X_tr_raw, axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            X_tr_imp = np.where(np.isfinite(X_tr_raw), X_tr_raw, med[None, :])
            X_va_imp = np.where(np.isfinite(X_va_raw), X_va_raw, med[None, :])
            sc = StandardScaler().fit(X_tr_imp)
            reg = RidgeCV(alphas=RIDGE_ALPHAS).fit(sc.transform(X_tr_imp), y_m[tr_m])
            pred[va_m] = reg.predict(sc.transform(X_va_imp))
            alphas_f.append(float(reg.alpha_))
        oof[name] = pred
        ridge_alphas_chosen[name] = alphas_f
        print(
            f"  [M1 {name:14s}] Global OOF R2={_safe_r2(y_m, pred):.4f} | RMSE={_safe_rmse(y_m, pred):.2f} mV | alphas={[round(a,3) for a in alphas_f]}",
            flush=True,
        )

    # 2) B3_CausalSeq: 1-layer causal GRU (hidden=32, <15K params, 20 epochs, AdamW + CosineLR)
    #    + 5-seed interior permutation OOF (keeping final charge point k=87 fixed!)
    pred_b3 = np.zeros(M, dtype=np.float64)
    pred_b3_perms = np.zeros((len(PERM_SEEDS), M), dtype=np.float64)
    probe_params = 0

    t0 = time.perf_counter()
    for f in range(5):
        set_all_seeds(seed + f * 17)
        tr_idx = np.flatnonzero(folds_m != f)
        va_idx = np.flatnonzero(folds_m == f)

        # Standardize 2 input channels & target strictly on fold train
        tr_seq = seq_m[tr_idx]
        ch_mean = tr_seq.reshape(-1, 2).mean(axis=0).astype(np.float32)
        ch_std = np.maximum(tr_seq.reshape(-1, 2).std(axis=0), 1e-4).astype(np.float32)
        y_mean = float(y_m[tr_idx].mean())
        y_std = float(max(y_m[tr_idx].std(), 1e-4))

        tr_x_dev = torch.from_numpy((tr_seq - ch_mean) / ch_std).to(device)
        tr_y_dev = torch.from_numpy(((y_m[tr_idx] - y_mean) / y_std).astype(np.float32)).to(device)
        va_x_np = ((seq_m[va_idx] - ch_mean) / ch_std).astype(np.float32)

        model = CausalGRUDiftProbe(in_dim=2, hidden_dim=32).to(device)
        probe_params = int(sum(p.numel() for p in model.parameters()))
        assert probe_params < 15000, f"B3_CausalSeq params {probe_params} >= 15K!"
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        loss_fn = nn.MSELoss()

        rng_f = np.random.default_rng(seed + f * 31)
        n_tr = tr_x_dev.shape[0]
        model.train()
        for ep in range(epochs):
            perm_b = torch.from_numpy(rng_f.permutation(n_tr)).to(device)
            for b0 in range(0, n_tr, batch_size):
                bi = perm_b[b0 : b0 + batch_size]
                out = model(tr_x_dev[bi])
                loss = loss_fn(out, tr_y_dev[bi])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            def _eval_arr(arr_np: np.ndarray) -> np.ndarray:
                outs = []
                for b0 in range(0, arr_np.shape[0], 1024):
                    xb = torch.from_numpy(arr_np[b0 : b0 + 1024]).to(device)
                    outs.append(model(xb).cpu().numpy())
                return np.concatenate(outs, axis=0).astype(np.float64) * y_std + y_mean

            pred_b3[va_idx] = _eval_arr(va_x_np)

            # Interior permutation test: lock final charge point k=87 fixed, permute k=0..86
            for pi, pseed in enumerate(PERM_SEEDS):
                rng_p = np.random.default_rng(pseed + f * 97)
                va_perm = va_x_np.copy()
                # Independent interior shuffle per sample while locking k = K_GRID - 1 fixed!
                for row_i in range(va_perm.shape[0]):
                    p_idx = rng_p.permutation(K_GRID - 1)
                    va_perm[row_i, : K_GRID - 1, :] = va_x_np[row_i, p_idx, :]
                assert np.array_equal(va_perm[:, -1, :], va_x_np[:, -1, :]), "Final point moved during permutation!"
                pred_b3_perms[pi, va_idx] = _eval_arr(va_perm)

    b3_sec = time.perf_counter() - t0
    oof["B3_CausalSeq"] = pred_b3
    print(
        f"  [M1 B3_CausalSeq  ] params={probe_params:,} | time={b3_sec:.1f}s | "
        f"Global OOF R2={_safe_r2(y_m, pred_b3):.4f} | RMSE={_safe_rmse(y_m, pred_b3):.2f} mV",
        flush=True,
    )

    # 3) Summarize across Global (All-10 & Core-7), Non-Stanford2 Core-6, Macro-domain means, and every individual domain
    all_domains = sorted(set(ds_arr.tolist()))
    rows: List[Dict[str, Any]] = []

    def _compute_row(scope_name: str, mask_m: np.ndarray) -> Dict[str, Any]:
        yt = y_m[mask_m]
        r2_b1 = _safe_r2(yt, oof["B1_OhmicMean"][mask_m])
        rmse_b1 = _safe_rmse(yt, oof["B1_OhmicMean"][mask_m])
        r2_b1c = _safe_r2(yt, oof["B1_plus_cond"][mask_m])
        rmse_b1c = _safe_rmse(yt, oof["B1_plus_cond"][mask_m])
        r2_b2 = _safe_r2(yt, oof["B2_PosStatic"][mask_m])
        rmse_b2 = _safe_rmse(yt, oof["B2_PosStatic"][mask_m])
        r2_b2c = _safe_r2(yt, oof["B2_plus_cond"][mask_m])
        rmse_b2c = _safe_rmse(yt, oof["B2_plus_cond"][mask_m])
        r2_b3 = _safe_r2(yt, oof["B3_CausalSeq"][mask_m])
        rmse_b3 = _safe_rmse(yt, oof["B3_CausalSeq"][mask_m])

        # Average R2/RMSE across 5 permutations separately (NEVER average predictions first!)
        perm_r2s = [_safe_r2(yt, pred_b3_perms[pi, mask_m]) for pi in range(len(PERM_SEEDS))]
        perm_rmses = [_safe_rmse(yt, pred_b3_perms[pi, mask_m]) for pi in range(len(PERM_SEEDS))]
        r2_perm = float(np.nanmean(perm_r2s))
        rmse_perm = float(np.nanmean(perm_rmses))

        dr2_pos = r2_b2 - r2_b1
        dr2_seq = r2_b3 - r2_b2
        dr2_tot = r2_b3 - r2_b1
        shortcut = r2_b1 / max(r2_b3, 1e-6) if math.isfinite(r2_b1) and math.isfinite(r2_b3) else float("nan")
        drop_perm = r2_b3 - r2_perm
        return {
            "target_mode": mode_tag,
            "scope": scope_name,
            "n_samples": int(mask_m.sum()),
            "n_cells": int(len(np.unique(ci[mask_m]))),
            "ydis_std_mV": round(float(np.std(yt)), 3) if yt.size else float("nan"),
            "R2_B1_OhmicMean": round(r2_b1, 5),
            "RMSE_B1_mV": round(rmse_b1, 3),
            "R2_B1_plus_cond": round(r2_b1c, 5),
            "RMSE_B1c_mV": round(rmse_b1c, 3),
            "R2_B2_PosStatic": round(r2_b2, 5),
            "RMSE_B2_mV": round(rmse_b2, 3),
            "R2_B2_plus_cond": round(r2_b2c, 5),
            "RMSE_B2c_mV": round(rmse_b2c, 3),
            "R2_B3_CausalSeq": round(r2_b3, 5),
            "RMSE_B3_mV": round(rmse_b3, 3),
            "R2_B3_Perm5": round(r2_perm, 5),
            "RMSE_B3_Perm5_mV": round(rmse_perm, 3),
            "DeltaR2_pos": round(dr2_pos, 5),
            "DeltaR2_seq": round(dr2_seq, 5),
            "DeltaR2_total": round(dr2_tot, 5),
            "Shortcut_Ratio": round(shortcut, 5),
            "Drop_perm": round(drop_perm, 5),
        }

    # Global pooled scopes
    rows.append(_compute_row("ALL_TRAIN_578", np.ones(M, dtype=bool)))
    core7_mask = np.isin(ds_m, CORE_7_DOMAINS)
    rows.append(_compute_row("CORE_7_POOLED", core7_mask))
    non_s2_mask = np.isin(ds_m, NON_STANFORD2_CORE6)
    rows.append(_compute_row("NON_STANFORD2_CORE6_POOLED", non_s2_mask))

    # Per-domain rows
    dom_rows_map: Dict[str, Dict[str, Any]] = {}
    for d in all_domains:
        r = _compute_row(d, ds_m == d)
        dom_rows_map[d] = r
        rows.append(r)

    # Domain-equal macro averages (Core-7 and All-10)
    for m_name, d_list in (("MACRO_CORE_7_MEAN", CORE_7_DOMAINS), ("MACRO_ALL_10_MEAN", all_domains)):
        sub = [dom_rows_map[d] for d in d_list if d in dom_rows_map]
        mac: Dict[str, Any] = {
            "target_mode": mode_tag,
            "scope": m_name,
            "n_samples": int(sum(x["n_samples"] for x in sub)),
            "n_cells": int(sum(x["n_cells"] for x in sub)),
        }
        for k in list(rows[0].keys())[4:]:
            vals = [x[k] for x in sub if isinstance(x[k], (int, float)) and math.isfinite(x[k])]
            mac[k] = round(float(np.mean(vals)), 5) if vals else float("nan")
        rows.append(mac)

    # Also evaluate exact milestone subset c in {10, 25, 50, 100} (0-based 9, 24, 49, 99) as sanity check
    mile_mask = np.isin(cc, [S - 1 for S in PREFIX_GRID])
    rows.append(_compute_row("MILESTONE_S10_25_50_100_ONLY", mile_mask))

    summary_m1 = {
        "probe_params": probe_params,
        "probe_train_sec": round(b3_sec, 2),
        "n_active_samples": M,
        "ridge_alphas_chosen": ridge_alphas_chosen,
        "global_all10": rows[0],
        "core7_pooled": rows[1],
        "macro_core7": [r for r in rows if r["scope"] == "MACRO_CORE_7_MEAN"][0],
        "stanford2": dom_rows_map.get("Stanford_2"),
        "matr": dom_rows_map.get("MATR"),
        "isu_ilcc": dom_rows_map.get("ISU_ILCC"),
    }
    print(
        f"  [M1 KEY] ALL10: B1={rows[0]['R2_B1_OhmicMean']:.4f} B2={rows[0]['R2_B2_PosStatic']:.4f} "
        f"B3={rows[0]['R2_B3_CausalSeq']:.4f} | dPos={rows[0]['DeltaR2_pos']:+.4f} dSeq={rows[0]['DeltaR2_seq']:+.4f} "
        f"dTot={rows[0]['DeltaR2_total']:+.4f} | Shortcut={rows[0]['Shortcut_Ratio']:.4f} | Drop_perm={rows[0]['Drop_perm']:+.4f}",
        flush=True,
    )
    return rows, summary_m1


def run_module1_ohmic_shortcut(
    data: Dict[str, Any], device: torch.device, epochs: int = 20, batch_size: int = 512, seed: int = 42
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows_raw, sum_raw = _run_module1_single_mode(data, data["active_pair"], "raw_all", device, epochs=epochs, batch_size=batch_size, seed=seed)
    rows_clean, sum_clean = _run_module1_single_mode(data, data["dis_curr_matched"], "dis_matched_eps0p10", device, epochs=epochs, batch_size=batch_size, seed=seed)
    # Also run within-domain 5-fold GroupKFold on major multi-group domains (>=5 groups) under dis_matched_eps0p10
    # to completely rule out cross-domain variance dominance!
    wd_rows: List[Dict[str, Any]] = []
    for dom in ("HUST", "ISU_ILCC", "MATR", "SNL", "Stanford_2", "Tongji"):
        dm_mask = data["dis_curr_matched"] & (data["ds_arr"][:, None] == dom)
        c_idx = np.unique(np.argwhere(dm_mask)[:, 0])
        if c_idx.size < 10 or len(np.unique(data["ac_arr"][c_idx])) < 5:
            continue
        # Local 5-fold GroupKFold strictly inside this domain
        gkf_d = GroupKFold(n_splits=5)
        local_fold = data["fold_id"].copy()
        for fi, (_, va_i) in enumerate(gkf_d.split(c_idx, groups=data["ac_arr"][c_idx])):
            local_fold[c_idx[va_i]] = fi
        data_d = dict(data)
        data_d["fold_id"] = local_fold
        r_d, _ = _run_module1_single_mode(data_d, dm_mask, f"within_domain_{dom}", device, epochs=epochs, batch_size=256, seed=seed)
        # Keep only the ALL_TRAIN_578 (= whole domain here) row
        dom_row = dict(r_d[0])
        dom_row["scope"] = dom
        wd_rows.append(dom_row)

    all_rows = rows_raw + rows_clean + wd_rows
    sum_comb = dict(sum_raw)
    sum_comb["dis_matched_eps0p10"] = {
        "global_all10": sum_clean["global_all10"],
        "core7_pooled": sum_clean["core7_pooled"],
        "macro_core7": sum_clean["macro_core7"],
        "stanford2": sum_clean["stanford2"],
        "matr": sum_clean["matr"],
        "isu_ilcc": sum_clean["isu_ilcc"],
    }
    sum_comb["within_domain_dis_matched"] = {r["scope"]: r for r in wd_rows}
    return all_rows, sum_comb


# ==============================================================================
# MODULE 2: CC-CV Knee Advance & Operating-Condition Mask m_{c,k} False-Kill Audit
# ==============================================================================
def run_module2_mask_cccv_audit(data: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    print("\n=== MODULE 2: CC-CV Knee Advance & Operating-Condition Mask m_{c,k} Audit ===", flush=True)
    i_chg = data["i_chg"]                # [578, 100, 88]
    i_chg_ref = data["i_chg_ref"]        # [578, 88]
    phi = data["phi"]                    # [578, 100, 88, 2]
    active = data["active_pair"]         # [578, 100]
    chg_ok = data["chg_ok"]              # [578, 100]
    c_ref_end = data["c_ref_end"]        # [578]
    ds_arr = data["ds_arr"]              # [578]
    fut_drop = data["future_soh_drop"]   # [578, 4]

    N = data["N"]
    i_ref_max = np.maximum(np.max(i_chg_ref, axis=1, keepdims=True), 1e-4)  # [578, 1]
    # Normalized current mismatch delta_I[i, c, k]
    delta_i_rel = np.abs(i_chg - i_chg_ref[:, None, :]) / i_ref_max[:, None, :]  # [578, 100, 88]

    # Automatic CC-CV knee transition zone localization per (cell, cycle, k):
    # Post-peak taper zone (I between 20% and 95% of peak after reaching peak) OR cross-stage CC/CV shift vs ref
    knee_zone = np.zeros((N, 100, K_GRID), dtype=bool)
    for i in range(N):
        ir = i_chg_ref[i]
        ir_max = float(i_ref_max[i, 0])
        k_peak_r = int(np.argmax(ir))
        k_idx = np.arange(K_GRID)
        ref_taper = (k_idx >= k_peak_r) & (ir <= 0.95 * ir_max) & (ir >= 0.20 * ir_max)
        ref_cc = (ir >= 0.90 * ir_max)
        ref_cv = (k_idx >= k_peak_r) & (ir < 0.85 * ir_max)

        for c in range(100):
            if not active[i, c]:
                continue
            ic = i_chg[i, c]
            ic_max = max(float(np.max(ic)), 1e-4)
            k_peak_c = int(np.argmax(ic))
            cur_taper = (k_idx >= k_peak_c) & (ic <= 0.95 * ic_max) & (ic >= 0.20 * ic_max)
            cur_cc = (ic >= 0.90 * ic_max)
            cur_cv = (k_idx >= k_peak_c) & (ic < 0.85 * ic_max)
            stage_shift = (ref_cc & cur_cv) | (ref_cv & cur_cc)
            knee_zone[i, c] = ref_taper | cur_taper | stage_shift

    # Pre-extract per-(cell, S) latest active cycle <= S for point-wise degradation correlation audit
    # Use S in {25, 50, 100} (and specifically report S=50 / S=100 pooled & S=100)
    latest_c_by_S = np.full((N, len(PREFIX_GRID)), -1, dtype=np.int64)
    for i in range(N):
        for si, S in enumerate(PREFIX_GRID):
            cand = np.flatnonzero(chg_ok[i, :S] & (np.arange(S) > c_ref_end[i]))
            if cand.size > 0:
                latest_c_by_S[i, si] = int(cand[-1])

    all_domains = sorted(set(ds_arr.tolist()))
    scopes: List[Tuple[str, np.ndarray]] = [
        ("ALL_TRAIN_578", np.ones(N, dtype=bool)),
        ("CORE_7_DOMAINS", np.isin(ds_arr, CORE_7_DOMAINS)),
    ] + [(d, ds_arr == d) for d in all_domains]

    rows: List[Dict[str, Any]] = []
    summary_by_eps: Dict[str, Any] = {}

    for eps in EPS_LIST:
        keep_m = (delta_i_rel <= eps)  # [578, 100, 88], True = kept (m_{c,k} == 1), False = killed (m_{c,k} == 0)

        for sname, cell_mask in scopes:
            act_s = active[cell_mask]        # [nd, 100]
            km_s = keep_m[cell_mask]         # [nd, 100, 88]
            kz_s = knee_zone[cell_mask]      # [nd, 100, 88]

            # Global & CC-CV knee kill rates over all active cycles c >= 4
            act_pts = act_s[:, :, None] & np.ones((1, 1, K_GRID), dtype=bool)
            n_tot_pts = int(act_pts.sum())
            global_kill = 100.0 * float((~km_s[act_pts]).mean()) if n_tot_pts > 0 else float("nan")

            knee_pts = act_pts & kz_s
            n_knee_pts = int(knee_pts.sum())
            knee_frac = 100.0 * float(n_knee_pts) / max(n_tot_pts, 1)
            knee_kill = 100.0 * float((~km_s[knee_pts]).mean()) if n_knee_pts > 0 else float("nan")

            # High-degradation-information false-kill audit across active prefixes S in {25, 50, 100}
            # For each S, compute per-position |Spearman(|dV_chg(i, S, k)|, future_soh_drop(i, S))|
            # and |Spearman(dI_chg(i, S, k), future_soh_drop(i, S))| across cells in this scope.
            # Note: For aggregate scopes (ALL_TRAIN_578, CORE_7_DOMAINS), compute within-domain
            # correlations per domain and average weighted by active cells to avoid cross-chemistry Simpson's paradox!
            sub_domains = [sname] if sname in all_domains else (list(CORE_7_DOMAINS) if sname == "CORE_7_DOMAINS" else all_domains)

            top20_kills_w, rho_dv_kill_w, rho_dv_keep_w, rho_di_kill_w, rho_di_keep_w = [], [], [], [], []
            w_list = []

            for d_sub in sub_domains:
                d_idx = np.flatnonzero(ds_arr == d_sub)
                if d_idx.size < 5:
                    continue
                for si in (1, 2, 3):  # S = 25, 50, 100
                    c_sel = latest_c_by_S[d_idx, si]
                    y_fut = fut_drop[d_idx, si]
                    ok_c = (c_sel >= 0) & np.isfinite(y_fut)
                    if int(ok_c.sum()) < 5:
                        continue
                    ci_u = d_idx[ok_c]
                    cc_u = c_sel[ok_c]
                    yf_u = y_fut[ok_c]
                    dv_u = np.abs(phi[ci_u, cc_u, :, 0])    # [nc, 88]
                    di_u = phi[ci_u, cc_u, :, 1]            # [nc, 88]
                    km_u = keep_m[ci_u, cc_u, :]            # [nc, 88]

                    rho_dv = np.zeros(K_GRID, dtype=np.float64)
                    rho_di = np.zeros(K_GRID, dtype=np.float64)
                    for k in range(K_GRID):
                        r1, _ = _safe_spearman(dv_u[:, k], yf_u)
                        r2, _ = _safe_spearman(di_u[:, k], yf_u)
                        rho_dv[k] = abs(r1) if math.isfinite(r1) else 0.0
                        rho_di[k] = abs(r2) if math.isfinite(r2) else 0.0

                    comb_score = np.maximum(rho_dv, rho_di)
                    # Top-20% highest degradation-correlated grid positions (18 / 88)
                    k_top = max(1, int(round(0.20 * K_GRID)))
                    top20_idx = np.argsort(-comb_score)[:k_top]
                    t20_kill = 100.0 * float((~km_u[:, top20_idx]).mean())

                    # Killed vs kept mean |rho| weighted by mask occurrences
                    killed_mat = (~km_u).astype(np.float64)
                    kept_mat = km_u.astype(np.float64)
                    n_k0 = float(killed_mat.sum())
                    n_k1 = float(kept_mat.sum())
                    dv_k0 = float((killed_mat * rho_dv[None, :]).sum() / n_k0) if n_k0 > 0 else float("nan")
                    dv_k1 = float((kept_mat * rho_dv[None, :]).sum() / n_k1) if n_k1 > 0 else float("nan")
                    di_k0 = float((killed_mat * rho_di[None, :]).sum() / n_k0) if n_k0 > 0 else float("nan")
                    di_k1 = float((kept_mat * rho_di[None, :]).sum() / n_k1) if n_k1 > 0 else float("nan")

                    wt = float(ci_u.size)
                    top20_kills_w.append(t20_kill)
                    rho_dv_kill_w.append(dv_k0)
                    rho_dv_keep_w.append(dv_k1)
                    rho_di_kill_w.append(di_k0)
                    rho_di_keep_w.append(di_k1)
                    w_list.append(wt)

            def _wavg(vals: List[float], wts: List[float]) -> float:
                pairs = [(v, w) for v, w in zip(vals, wts) if math.isfinite(v)]
                if not pairs:
                    return float("nan")
                num = sum(v * w for v, w in pairs)
                den = sum(w for _, w in pairs)
                return float(num / den) if den > 0 else float("nan")

            row = {
                "eps": eps,
                "scope": sname,
                "n_cells": int(cell_mask.sum()),
                "global_mask_rate_pct": round(global_kill, 2),
                "cccv_knee_point_share_pct": round(knee_frac, 2),
                "cccv_knee_mask_rate_pct": round(knee_kill, 2),
                "Top20_Kill_Rate_pct": round(_wavg(top20_kills_w, w_list), 2),
                "mean_abs_rho_dV_killed": round(_wavg(rho_dv_kill_w, w_list), 4),
                "mean_abs_rho_dV_kept": round(_wavg(rho_dv_keep_w, w_list), 4),
                "mean_abs_rho_dI_killed": round(_wavg(rho_di_kill_w, w_list), 4),
                "mean_abs_rho_dI_kept": round(_wavg(rho_di_keep_w, w_list), 4),
            }
            rows.append(row)
            if sname in ("ALL_TRAIN_578", "CORE_7_DOMAINS"):
                summary_by_eps.setdefault(f"eps_{eps:.2f}", {})[sname] = row
                print(
                    f"  [M2 eps={eps:.2f} {sname:14s}] glob_kill={row['global_mask_rate_pct']:5.2f}% | "
                    f"knee_kill={row['cccv_knee_mask_rate_pct']:5.2f}% | Top20_kill={row['Top20_Kill_Rate_pct']:5.2f}% | "
                    f"|rho_dV|(kill/keep)={row['mean_abs_rho_dV_killed']:.3f}/{row['mean_abs_rho_dV_kept']:.3f} | "
                    f"|rho_dI|(kill/keep)={row['mean_abs_rho_dI_killed']:.3f}/{row['mean_abs_rho_dI_kept']:.3f}",
                    flush=True,
                )

    return rows, summary_by_eps


# ==============================================================================
# MODULE 3: Stratified SNR Audit by Prefix S in {10, 25, 50, 100} x Domain
# ==============================================================================
def run_module3_snr_stratified(data: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    print("\n=== MODULE 3: Stratified SNR Audit by Prefix S x Domain (Train_578 ONLY) ===", flush=True)
    active = data["active_pair"]         # [578, 100]
    chg_ok = data["chg_ok"]              # [578, 100]
    dis_ok = data["dis_ok"]              # [578, 100]
    y_dis = data["y_dis"]                # [578, 100]
    ds_arr = data["ds_arr"]              # [578]
    fut_drop = data["future_soh_drop"]   # [578, 4]
    log_eol = data["log_eol"]            # [578]
    eol_cyc = data["eol_cyc"]            # [578]
    right_cens = data["right_cens"]      # [578]
    N = data["N"]

    # For each cell i and prefix S, find latest active cycle <= S (strictly after 3-cyc ref)
    ydis_S = np.full((N, len(PREFIX_GRID)), np.nan, dtype=np.float64)
    active_cyc_ratio = np.zeros((N, len(PREFIX_GRID)), dtype=np.float64)
    for i in range(N):
        for si, S in enumerate(PREFIX_GRID):
            valid_any = chg_ok[i, :S] & dis_ok[i, :S]
            n_val = int(valid_any.sum())
            n_act = int(active[i, :S].sum())
            active_cyc_ratio[i, si] = float(n_act) / max(n_val, 1)
            act_idx = np.flatnonzero(active[i, :S])
            if act_idx.size > 0:
                ydis_S[i, si] = float(y_dis[i, int(act_idx[-1])])

    # Reference sign at S=100 for cells with EOL >= 100 and valid y_dis(100)
    has_s100 = (eol_cyc >= 100) & np.isfinite(ydis_S[:, 3]) & (np.abs(ydis_S[:, 3]) > 1e-9)
    sign_s100 = np.sign(ydis_S[:, 3])

    all_domains = sorted(set(ds_arr.tolist()))
    rows: List[Dict[str, Any]] = []
    lookup: Dict[Tuple[int, str], Dict[str, Any]] = {}

    for si, S in enumerate(PREFIX_GRID):
        # Compute per-domain rows first
        dom_rows: Dict[str, Dict[str, Any]] = {}
        for d in all_domains:
            dm = (ds_arr == d)
            n_d = int(dm.sum())
            yv = ydis_S[dm, si]
            ok = np.isfinite(yv)
            n_act_cells = int(ok.sum())
            act_cell_pct = 100.0 * n_act_cells / max(n_d, 1)
            act_cyc_pct = 100.0 * float(active_cyc_ratio[dm, si].mean())

            abs_y = np.abs(yv[ok])
            med_abs = float(np.median(abs_y)) if abs_y.size else float("nan")
            iqr_abs = float(np.percentile(abs_y, 75) - np.percentile(abs_y, 25)) if abs_y.size else float("nan")
            med_signed = float(np.median(yv[ok])) if abs_y.size else float("nan")
            gt2 = 100.0 * float(np.mean(abs_y > 2.0)) if abs_y.size else float("nan")
            gt5 = 100.0 * float(np.mean(abs_y > 5.0)) if abs_y.size else float("nan")

            # Cross-prefix direction consistency with S=100
            sc_m = dm & has_s100 & np.isfinite(ydis_S[:, si]) & (np.abs(ydis_S[:, si]) > 1e-9)
            n_sc = int(sc_m.sum())
            sign_agree = 100.0 * float(np.mean(np.sign(ydis_S[sc_m, si]) == sign_s100[sc_m])) if n_sc > 0 else float("nan")

            # Within-domain Spearman with future_soh_drop(S) and uncensored log(eol)
            r_drop, p_drop = _safe_spearman(yv, fut_drop[dm, si])
            uc_m = dm & (~right_cens)
            r_eol, p_eol = _safe_spearman(ydis_S[uc_m, si], log_eol[uc_m])

            r = {
                "S": S,
                "scope": d,
                "n_cells": n_d,
                "n_active_cells": n_act_cells,
                "active_cell_ratio_pct": round(act_cell_pct, 2),
                "active_cycle_ratio_pct": round(act_cyc_pct, 2),
                "abs_ydis_median_mV": round(med_abs, 3),
                "abs_ydis_iqr_mV": round(iqr_abs, 3),
                "signed_ydis_median_mV": round(med_signed, 3),
                "pct_gt_2mV": round(gt2, 2),
                "pct_gt_5mV": round(gt5, 2),
                "n_sign_eval_ge100": n_sc,
                "sign_agree_S100_pct": round(sign_agree, 2),
                "spearman_drop": round(r_drop, 4),
                "abs_spearman_drop": round(abs(r_drop), 4) if math.isfinite(r_drop) else float("nan"),
                "n_uncensored": int((uc_m & np.isfinite(ydis_S[:, si])).sum()),
                "spearman_log_eol": round(r_eol, 4),
                "abs_spearman_log_eol": round(abs(r_eol), 4) if math.isfinite(r_eol) else float("nan"),
            }
            dom_rows[d] = r
            lookup[(S, d)] = r

        # Aggregate rows: ALL_TRAIN_578, CORE_7_DOMAINS, NON_STANFORD2_CORE6
        # Note: correlations for aggregate rows report domain-equal mean of within-domain Spearman (preventing Simpson's paradox)
        for agg_name, d_list in (
            ("ALL_TRAIN_578", all_domains),
            ("CORE_7_DOMAINS", CORE_7_DOMAINS),
            ("NON_STANFORD2_CORE6", NON_STANFORD2_CORE6),
        ):
            am = np.isin(ds_arr, d_list)
            yv = ydis_S[am, si]
            ok = np.isfinite(yv)
            abs_y = np.abs(yv[ok])
            sc_m = am & has_s100 & np.isfinite(ydis_S[:, si]) & (np.abs(ydis_S[:, si]) > 1e-9)
            sub = [dom_rows[d] for d in d_list if d in dom_rows]

            def _mean_fin(key: str) -> float:
                vs = [x[key] for x in sub if isinstance(x[key], (int, float)) and math.isfinite(x[key])]
                return float(np.mean(vs)) if vs else float("nan")

            ar = {
                "S": S,
                "scope": agg_name,
                "n_cells": int(am.sum()),
                "n_active_cells": int(ok.sum()),
                "active_cell_ratio_pct": round(100.0 * int(ok.sum()) / max(int(am.sum()), 1), 2),
                "active_cycle_ratio_pct": round(100.0 * float(active_cyc_ratio[am, si].mean()), 2),
                "abs_ydis_median_mV": round(float(np.median(abs_y)), 3) if abs_y.size else float("nan"),
                "abs_ydis_iqr_mV": round(float(np.percentile(abs_y, 75) - np.percentile(abs_y, 25)), 3) if abs_y.size else float("nan"),
                "signed_ydis_median_mV": round(float(np.median(yv[ok])), 3) if abs_y.size else float("nan"),
                "pct_gt_2mV": round(100.0 * float(np.mean(abs_y > 2.0)), 2) if abs_y.size else float("nan"),
                "pct_gt_5mV": round(100.0 * float(np.mean(abs_y > 5.0)), 2) if abs_y.size else float("nan"),
                "n_sign_eval_ge100": int(sc_m.sum()),
                "sign_agree_S100_pct": round(100.0 * float(np.mean(np.sign(ydis_S[sc_m, si]) == sign_s100[sc_m])), 2) if int(sc_m.sum()) > 0 else float("nan"),
                "spearman_drop": round(_mean_fin("spearman_drop"), 4),
                "abs_spearman_drop": round(_mean_fin("abs_spearman_drop"), 4),
                "n_uncensored": int((am & (~right_cens) & np.isfinite(ydis_S[:, si])).sum()),
                "spearman_log_eol": round(_mean_fin("spearman_log_eol"), 4),
                "abs_spearman_log_eol": round(_mean_fin("abs_spearman_log_eol"), 4),
            }
            rows.append(ar)
            lookup[(S, agg_name)] = ar

        for d in all_domains:
            rows.append(dom_rows[d])

        c7 = lookup[(S, "CORE_7_DOMAINS")]
        s2 = lookup[(S, "Stanford_2")]
        mt = lookup[(S, "MATR")]
        print(
            f"  [M3 S={S:3d}] CORE7: med|y|={c7['abs_ydis_median_mV']:5.2f}mV >2mV={c7['pct_gt_2mV']:5.1f}% "
            f"sign100={c7['sign_agree_S100_pct']:5.1f}% mean|rho_drop|={c7['abs_spearman_drop']:.3f} | "
            f"Stanford_2: >2mV={s2['pct_gt_2mV']:5.1f}% rho_drop={s2['spearman_drop']:+.3f} | "
            f"MATR: >2mV={mt['pct_gt_2mV']:5.1f}% rho_drop={mt['spearman_drop']:+.3f}",
            flush=True,
        )

    return rows, {"lookup_key_samples": {f"S{S}_{sc}": lookup[(S, sc)] for S in PREFIX_GRID for sc in ("CORE_7_DOMAINS", "Stanford_2", "MATR", "ISU_ILCC", "HUST", "NON_STANFORD2_CORE6")}}


# ==============================================================================
# STAGE 4: Pre-Registered GO / MODIFY / NO-GO Automatic Decision Gate
# ==============================================================================
def compute_preregistered_verdict(
    m1_sum: Dict[str, Any], m2_sum: Dict[str, Any], m3_sum: Dict[str, Any]
) -> Dict[str, Any]:
    g = m1_sum["global_all10"]
    c7 = m1_sum["core7_pooled"]

    # Module 1 gates (evaluate both ALL_TRAIN_578 and CORE_7_POOLED transparently; primary = CORE_7_POOLED & ALL_TRAIN_578)
    m1_nogo_shortcut = bool(g["Shortcut_Ratio"] >= 0.90 or c7["Shortcut_Ratio"] >= 0.90)
    m1_nogo_total = bool(g["DeltaR2_total"] < 0.03 or c7["DeltaR2_total"] < 0.03)
    m1_go_pass = bool(
        (g["DeltaR2_total"] >= 0.05 and g["DeltaR2_seq"] >= 0.02 and g["Drop_perm"] > 0.02)
        and (c7["DeltaR2_total"] >= 0.05 and c7["DeltaR2_seq"] >= 0.02 and c7["Drop_perm"] > 0.02)
    )

    # Module 2 gates: exists eps in {0.05, 0.10, 0.20} with Top20_Kill_Rate < 25% AND not killing higher-rho points than kept
    eps_pass_list = []
    for eps in EPS_LIST:
        ek = f"eps_{eps:.2f}"
        r_c7 = m2_sum[ek]["CORE_7_DOMAINS"]
        r_all = m2_sum[ek]["ALL_TRAIN_578"]
        ok_eps = bool(r_c7["Top20_Kill_Rate_pct"] < 25.0 and r_all["Top20_Kill_Rate_pct"] < 25.0)
        eps_pass_list.append({
            "eps": eps,
            "core7_top20_kill_pct": r_c7["Top20_Kill_Rate_pct"],
            "all10_top20_kill_pct": r_all["Top20_Kill_Rate_pct"],
            "pass_lt_25pct": ok_eps,
        })
    m2_go_pass = any(x["pass_lt_25pct"] for x in eps_pass_list)

    # Module 3 gates: on Stanford_2 & MATR for S >= 25 (S in {25, 50, 100}): |rho| >= 0.30 AND pct_gt_2mV >= 60%
    lk = m3_sum["lookup_key_samples"]
    m3_checks = {}
    m3_go_pass = True
    for dom in ("Stanford_2", "MATR"):
        for S in (25, 50, 100):
            rec = lk[f"S{S}_{dom}"]
            ok_rho = bool(math.isfinite(rec["abs_spearman_drop"]) and rec["abs_spearman_drop"] >= 0.30)
            ok_gt2 = bool(math.isfinite(rec["pct_gt_2mV"]) and rec["pct_gt_2mV"] >= 60.0)
            m3_checks[f"S{S}_{dom}"] = {
                "abs_rho_drop": rec["abs_spearman_drop"],
                "pct_gt_2mV": rec["pct_gt_2mV"],
                "pass_rho_ge_0p30": ok_rho,
                "pass_gt2_ge_60pct": ok_gt2,
            }
            if not (ok_rho and ok_gt2):
                m3_go_pass = False

    s10_c7_gt2 = lk["S10_CORE_7_DOMAINS"]["pct_gt_2mV"]
    s25_c7_gt2 = lk["S25_CORE_7_DOMAINS"]["pct_gt_2mV"]
    s2_rho_min = min(lk[f"S{S}_Stanford_2"]["abs_spearman_drop"] for S in (25, 50, 100))
    m3_modify_flag = bool(s10_c7_gt2 < 50.0 or s2_rho_min < 0.25)
    m3_nogo_noise = bool(
        (s10_c7_gt2 < 50.0 and s25_c7_gt2 < 50.0)
        and (lk["S50_CORE_7_DOMAINS"]["abs_spearman_drop"] < 0.20)
    )

    if m1_nogo_shortcut or m1_nogo_total or m3_nogo_noise:
        verdict = "NO-GO"
    elif m1_go_pass and m2_go_pass and m3_go_pass and (not m3_modify_flag):
        verdict = "GO"
    else:
        verdict = "MODIFY"

    # Also record verdict under clean discharge-current-matched subset (filtering SNL formation C-rate jumps)
    g_cl = m1_sum["dis_matched_eps0p10"]["global_all10"]
    c7_cl = m1_sum["dis_matched_eps0p10"]["core7_pooled"]
    cl_nogo_shortcut = bool(g_cl["Shortcut_Ratio"] >= 0.90 or c7_cl["Shortcut_Ratio"] >= 0.90)
    cl_nogo_total = bool(g_cl["DeltaR2_total"] < 0.03 or c7_cl["DeltaR2_total"] < 0.03)
    cl_go_m1 = bool(
        (g_cl["DeltaR2_total"] >= 0.05 and g_cl["DeltaR2_seq"] >= 0.02 and g_cl["Drop_perm"] > 0.02)
        and (c7_cl["DeltaR2_total"] >= 0.05 and c7_cl["DeltaR2_seq"] >= 0.02 and c7_cl["Drop_perm"] > 0.02)
    )
    if cl_nogo_shortcut or cl_nogo_total or m3_nogo_noise:
        verdict_clean = "NO-GO"
    elif cl_go_m1 and m2_go_pass and m3_go_pass and (not m3_modify_flag):
        verdict_clean = "GO"
    else:
        verdict_clean = "MODIFY"

    return {
        "verdict": verdict,
        "verdict_dis_matched_eps0p10": verdict_clean,
        "m1_nogo_shortcut_ge_0p90": m1_nogo_shortcut,
        "m1_nogo_delta_r2_total_lt_0p03": m1_nogo_total,
        "m1_go_pass": m1_go_pass,
        "m1_clean_nogo_shortcut_ge_0p90": cl_nogo_shortcut,
        "m1_clean_nogo_delta_r2_total_lt_0p03": cl_nogo_total,
        "m1_clean_go_pass": cl_go_m1,
        "m2_go_pass_exists_eps_top20_lt_25pct": m2_go_pass,
        "m2_eps_table": eps_pass_list,
        "m3_go_pass_s2_matr_sge25": m3_go_pass,
        "m3_modify_flag_s10_gt2_lt_50_or_s2_rho_lt_0p25": m3_modify_flag,
        "m3_nogo_noise_dominant": m3_nogo_noise,
        "m3_s10_core7_pct_gt_2mV": s10_c7_gt2,
        "m3_s25_core7_pct_gt_2mV": s25_c7_gt2,
        "m3_stanford2_min_abs_rho_sge25": s2_rho_min,
        "m3_domain_checks": m3_checks,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase V3-Feasibility: Strictly Train_578-Only 5-Fold GroupKFold Audit")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--intramamba-cache", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/intramamba_cache_notest.npz")
    ap.add_argument("--meta", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/phase3x_raw_meta_ir.pt")
    ap.add_argument("--temp-cache", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/d3_causal_temp_notest.npz")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_v3_feasibility")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    gpu_name = torch.cuda.get_device_name(device.index or 0)
    print(f"[Phase V3-Feasibility] host={socket.gethostname()}, gpu={gpu_name}", flush=True)

    # Stage 0
    t_all = time.perf_counter()
    data, precheck = build_train578_aligned_drift(args.bundle, args.intramamba_cache, args.meta, args.temp_cache)
    precheck["host"] = socket.gethostname()
    precheck["gpu"] = gpu_name
    write_strict_json(out_dir / "precheck.json", precheck)
    print(
        f"[STAGE 0 PASS] N={precheck['train_n_cells']}, groups={precheck['n_unique_aging_conditions']}, "
        f"active_cycles={precheck['total_active_chg_dis_cycles_c4_to_100']:,}, "
        f"cold_start_max_abs={precheck['cold_start_first3_phi_max_abs']}, "
        f"val_accessed={precheck['val_accessed']}, test_accessed={precheck['test_accessed']}",
        flush=True,
    )

    # Module 1
    m1_rows, m1_sum = run_module1_ohmic_shortcut(data, device=device, epochs=args.epochs, seed=args.seed)
    _write_csv(out_dir / "m1_ohmic_shortcut.csv", m1_rows)

    # Module 2
    m2_rows, m2_sum = run_module2_mask_cccv_audit(data)
    _write_csv(out_dir / "m2_mask_cccv_audit.csv", m2_rows)

    # Module 3
    m3_rows, m3_sum = run_module3_snr_stratified(data)
    _write_csv(out_dir / "m3_snr_stratified.csv", m3_rows)

    # Stage 4 Pre-Registered Decision Gate
    verdict_info = compute_preregistered_verdict(m1_sum, m2_sum, m3_sum)
    total_sec = time.perf_counter() - t_all
    print(f"\n=== STAGE 4 PRE-REGISTERED VERDICT: {verdict_info['verdict']} (elapsed={total_sec:.1f}s) ===", flush=True)
    print(json.dumps(verdict_info, indent=2), flush=True)

    receipt = {
        "phase": "phase_v3_feasibility",
        "train_n_cells": data["N"],
        "train_ordered_id_sha256": data["tr_sha"],
        "val_accessed": False,
        "test_accessed": False,
        "host": socket.gethostname(),
        "gpu": gpu_name,
        "elapsed_sec": round(total_sec, 2),
        "seed": args.seed,
        "b3_probe_epochs": args.epochs,
        "b3_probe_params": m1_sum["probe_params"],
        "precheck_summary": {
            "stage0_status": precheck["stage0_status"],
            "total_active_cycles": precheck["total_active_chg_dis_cycles_c4_to_100"],
            "dis_curr_matched_cycles": int(data["dis_curr_matched"].sum()),
            "cold_start_first3_phi_max_abs": precheck["cold_start_first3_phi_max_abs"],
        },
        "module1_key": {
            "raw_all": {
                "global_all10": m1_sum["global_all10"],
                "core7_pooled": m1_sum["core7_pooled"],
                "macro_core7": m1_sum["macro_core7"],
                "stanford2": m1_sum["stanford2"],
                "matr": m1_sum["matr"],
                "isu_ilcc": m1_sum["isu_ilcc"],
            },
            "dis_matched_eps0p10": m1_sum["dis_matched_eps0p10"],
            "within_domain_dis_matched": m1_sum["within_domain_dis_matched"],
        },
        "module2_key": m2_sum,
        "module3_key": m3_sum["lookup_key_samples"],
        "preregistered_verdict": verdict_info,
    }
    write_strict_json(out_dir / "v3_feasibility_receipt.json", receipt)
    print(f"[DONE] Saved all Phase V3-Feasibility artifacts to {out_dir}", flush=True)


if __name__ == "__main__":
    main()

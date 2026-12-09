#!/usr/bin/env python3
"""Phase Q1: Stage 1 GPU Hard-Assertion Gate + Stage 3-4 Q-EMamba+ 5-Arm Experiment on RTX A6000.

Strict Protocol:
  - Designated Server RTX A6000 ONLY (--require-gpu --expected-gpu "RTX A6000").
  - Official mamba_ssm.Mamba2 ONLY; zero Dense SSD fallback.
  - Sealed test 171 strictly untouched (test_accessed == False).
  - Runs Stage 1 GPU Hard-Assertion Gate FIRST; ANY failure prints "STAGE1_BLOCKED — STOP" and exits 2.
  - Stage 3 trains Q0..Q4 x seeds {42, 2024} on Train_578 -> VAL_183:
      * AdamW grouped WD: 0.0 (Mamba2 A_log/D/dt_bias/_no_weight_decay, norms, biases, embeddings),
                          0.05 (CNN/Mamba2/Attention/MLP weights), 0.1 (b3_head.weight).
      * lr=1e-3, 5% linear warmup + cosine decay to 1e-5, max_norm=1.0, batch_size=32, 60 epochs (4,380 steps).
  - Stage 4 evaluates MAE, MAPE, Cell/Point Change MSE vs certified CE0 & CSGEL Arm B, paired cluster bootstrap,
    and no-retrain region-occlusion + attention interpretability on frozen Q4.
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
from mamba_ssm import Mamba2
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

# Stub optional lightgbm cleanly for server env parity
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
from scripts.phase6.common import (
    PREFIX_GRID,
    build_raw_r3_and_seq,
    compute_ordered_id_sha256,
    resolve_and_verify_device,
    set_strict_fp32_determinism,
    summarize_dataset_equal,
    write_strict_json,
)
from scripts.phase_d3.run_tw_pgdm_d3 import extract_z_and_echem_for_split, resolve_default_paths
from scripts.phase_q1.qemamba_models import (
    C_WAVE,
    D_MACRO,
    D_MODEL,
    K_BINS,
    L_GRID,
    N_REGIONS,
    Q1_ARMS,
    QEMambaPlusNet,
    assemble_macro_features,
    build_adamw_param_groups,
    fit_apply_macro_standardizer,
    fit_apply_wave_standardizer,
)
from scripts.phaseband_mamba_phase2b.closure_audit import paired_cluster_bootstrap
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

SEEDS: Tuple[int, ...] = (42, 2024)
EPOCHS = 60
BATCH_SIZE = 32
LR = 1e-3
ETA_MIN = 1e-5
WARMUP_FRAC = 0.05
WD_MAIN = 0.05
WD_B3 = 0.10
MAX_GRAD_NORM = 1.0

HIST_ARM_B_VAL_CELL_CHG = 0.0007879
HIST_ARM_B_VAL_PT_MAPE = 2.15704
HIST_CE0_VAL_CELL_CHG = 0.0008253


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def compute_mae_exact(
    delta_pred: np.ndarray,
    split_data: Dict[str, Any],
    pred_anchor_S: np.ndarray,
    S: int,
) -> Dict[str, Any]:
    """Compute exact per-cell, point-equal, and per-dataset future MAE over identical valid future points."""
    y_all = split_data["soh_target"].numpy().astype(np.float64)
    lv_all = split_data["soh_label_valid"].numpy()
    eol_all = split_data["eol_cycle_number"].numpy()
    n = len(split_data["file_name"])
    datasets = list(split_data["dataset"])

    abs_sum = np.zeros(n, dtype=np.float64)
    pts = np.zeros(n, dtype=np.int64)
    cell_mae = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        eol_i = int(eol_all[i])
        vc = np.nonzero(lv_all[i, :eol_i])[0] + 1
        fut_c = vc[vc > S]
        if len(fut_c) == 0:
            continue
        p_f = float(pred_anchor_S[i]) + delta_pred[i, fut_c - S - 1]
        y_f = y_all[i, fut_c - 1]
        abs_sum[i] = float(np.sum(np.abs(p_f - y_f)))
        pts[i] = len(fut_c)
        cell_mae[i] = abs_sum[i] / pts[i]

    sel = pts > 0
    ds_arr = np.asarray(datasets)
    by_ds = {}
    for ds in sorted(set(datasets)):
        sd = sel & (ds_arr == ds)
        by_ds[ds] = {
            "point_mae": float(abs_sum[sd].sum() / max(int(pts[sd].sum()), 1)),
            "cell_mae": float(np.nanmean(cell_mae[sd])),
        }
    return {
        "S": int(S),
        "point_mae": float(abs_sum[sel].sum() / max(int(pts[sel].sum()), 1)),
        "cell_mae": float(np.nanmean(cell_mae[sel])),
        "by_dataset": by_ds,
        "abs_sum": abs_sum,
        "pts": pts,
        "cell_mae_vec": cell_mae,
    }


def pool_mae_exact(mae_by_S: Dict[int, Dict[str, Any]], datasets: Sequence[str]) -> Dict[str, Any]:
    tot_abs = sum(mae_by_S[S]["abs_sum"] for S in PREFIX_GRID)
    tot_pts = sum(mae_by_S[S]["pts"] for S in PREFIX_GRID)
    eq_cell_mae = np.nanmean(np.stack([mae_by_S[S]["cell_mae_vec"] for S in PREFIX_GRID], axis=0), axis=0)
    pt_cell_mae = np.where(tot_pts > 0, tot_abs / np.maximum(tot_pts, 1), np.nan)
    sel = tot_pts > 0
    ds_arr = np.asarray(datasets)
    by_ds = {}
    for ds in sorted(set(datasets)):
        sd = sel & (ds_arr == ds)
        by_ds[ds] = {
            "point_mae": float(tot_abs[sd].sum() / max(int(tot_pts[sd].sum()), 1)),
            "cell_mae": float(np.nanmean(eq_cell_mae[sd])),
        }
    return {
        "point_mae": float(tot_abs[sel].sum() / max(int(tot_pts[sel].sum()), 1)),
        "cell_mae": float(np.nanmean(eq_cell_mae[sel])),
        "by_dataset": by_ds,
        "abs_sum": tot_abs,
        "pts": tot_pts,
        "pt_cell_mae_vec": pt_cell_mae,
        "eq_cell_mae_vec": eq_cell_mae,
    }


def average_seed_mae(m42: Dict[str, Any], m24: Dict[str, Any]) -> Dict[str, Any]:
    by_ds = {
        ds: {
            "point_mae": 0.5 * (m42["by_dataset"][ds]["point_mae"] + m24["by_dataset"][ds]["point_mae"]),
            "cell_mae": 0.5 * (m42["by_dataset"][ds]["cell_mae"] + m24["by_dataset"][ds]["cell_mae"]),
        }
        for ds in m42["by_dataset"]
    }
    return {
        "point_mae": 0.5 * (m42["point_mae"] + m24["point_mae"]),
        "cell_mae": 0.5 * (m42["cell_mae"] + m24["cell_mae"]),
        "by_dataset": by_ds,
        "pts": m42["pts"],
        "pt_cell_mae_vec": 0.5 * (m42["pt_cell_mae_vec"] + m24["pt_cell_mae_vec"]),
        "eq_cell_mae_vec": 0.5 * (m42["eq_cell_mae_vec"] + m24["eq_cell_mae_vec"]),
    }


def evaluate_predictions_full(
    delta_pred_seed_dict: Dict[int, np.ndarray],
    split_data: Dict[str, Any],
    anchor_all_S: np.ndarray,   # [N, 4]
) -> Dict[str, Any]:
    evals_by_seed: Dict[int, Dict[int, Dict[str, Any]]] = {}
    mae_by_seed: Dict[int, Dict[int, Dict[str, Any]]] = {}
    pooled_by_seed: Dict[int, Dict[str, Any]] = {}
    mae_pooled_by_seed: Dict[int, Dict[str, Any]] = {}
    datasets = list(split_data["dataset"])

    for sd, d_arr in delta_pred_seed_dict.items():
        evals_by_seed[sd] = {}
        mae_by_seed[sd] = {}
        for si, S in enumerate(PREFIX_GRID):
            evals_by_seed[sd][S] = evaluate_delta_at_S_exact(d_arr[:, si, :], split_data, anchor_all_S[:, si], S)
            mae_by_seed[sd][S] = compute_mae_exact(d_arr[:, si, :], split_data, anchor_all_S[:, si], S)
        pooled_by_seed[sd] = pool_multiprefix_exact(evals_by_seed[sd], split_data)
        mae_pooled_by_seed[sd] = pool_mae_exact(mae_by_seed[sd], datasets)

    pooled_mean = average_seed_evals_exact(pooled_by_seed[SEEDS[0]], pooled_by_seed[SEEDS[1]])
    mae_mean = average_seed_mae(mae_pooled_by_seed[SEEDS[0]], mae_pooled_by_seed[SEEDS[1]])
    by_S_mean = {
        S: average_seed_evals_exact(evals_by_seed[SEEDS[0]][S], evals_by_seed[SEEDS[1]][S])
        for S in PREFIX_GRID
    }
    mae_by_S_mean = {
        S: {
            "point_mae": 0.5 * (mae_by_seed[SEEDS[0]][S]["point_mae"] + mae_by_seed[SEEDS[1]][S]["point_mae"]),
            "cell_mae": 0.5 * (mae_by_seed[SEEDS[0]][S]["cell_mae"] + mae_by_seed[SEEDS[1]][S]["cell_mae"]),
        }
        for S in PREFIX_GRID
    }
    return {
        "pooled_by_seed": pooled_by_seed,
        "mae_pooled_by_seed": mae_pooled_by_seed,
        "pooled_mean": pooled_mean,
        "mae_mean": mae_mean,
        "by_S_mean": by_S_mean,
        "mae_by_S_mean": mae_by_S_mean,
        "evals_by_seed": evals_by_seed,
        "mae_by_seed": mae_by_seed,
    }


def _extract_lr_data_dict(
    npz_path: Path,
    split_prefix: str,
    expected_sha: str,
) -> Dict[str, np.ndarray]:
    z = np.load(npz_path, allow_pickle=False)
    assert bool(z["test_accessed"][0]) is False, f"Refusing cache with test_accessed != False: {npz_path}"
    got_sha = str(z[f"{split_prefix}_ordered_id_sha256"][0])
    assert got_sha == expected_sha, f"ordered_id_sha256 mismatch in {npz_path}: {got_sha} != {expected_sha}"
    keys = ("wave", "wave_mask", "cap_mask", "branch_valid", "p_cyc", "dp_cyc", "G_cyc", "G_abs_cyc", "p_ref")
    return {k: z[f"{split_prefix}_{k}"] for k in keys}


def prepare_variant_tensors(
    hyb_or_uni_npz: Path,
    tr_sha: str,
    va_sha: str,
    macro_tr: torch.Tensor,
    macro_ev: torch.Tensor,
) -> Dict[str, Any]:
    raw_tr = _extract_lr_data_dict(hyb_or_uni_npz, "train", tr_sha)
    raw_ev = _extract_lr_data_dict(hyb_or_uni_npz, "val", va_sha)
    wave_tr_t, wave_ev_t = fit_apply_wave_standardizer(
        raw_tr["wave"], raw_tr["wave_mask"], raw_ev["wave"], raw_ev["wave_mask"]
    )
    n_tr, s_max = raw_tr["wave"].shape[:2]
    n_ev = raw_ev["wave"].shape[0]
    return {
        "wave_tr": wave_tr_t,
        "wmask_tr": torch.from_numpy(raw_tr["wave_mask"].reshape(n_tr, s_max, N_REGIONS).astype(bool)),
        "cmask_tr": torch.from_numpy(raw_tr["cap_mask"].reshape(n_tr, s_max, N_REGIONS).astype(bool)),
        "p_tr": torch.from_numpy(raw_tr["p_cyc"].reshape(n_tr, s_max, N_REGIONS).astype(np.float32)),
        "dp_tr": torch.from_numpy(raw_tr["dp_cyc"].reshape(n_tr, s_max, N_REGIONS).astype(np.float32)),
        "g_rel_tr": torch.from_numpy(raw_tr["G_cyc"].reshape(n_tr, s_max, N_REGIONS).astype(np.float32)),
        "g_abs_tr": torch.from_numpy(raw_tr["G_abs_cyc"].reshape(n_tr, s_max, N_REGIONS).astype(np.float32)),
        "p_ref_tr": torch.from_numpy(raw_tr["p_ref"].reshape(n_tr, N_REGIONS).astype(np.float32)),
        "macro_tr": macro_tr,
        "wave_ev": wave_ev_t,
        "wmask_ev": torch.from_numpy(raw_ev["wave_mask"].reshape(n_ev, s_max, N_REGIONS).astype(bool)),
        "cmask_ev": torch.from_numpy(raw_ev["cap_mask"].reshape(n_ev, s_max, N_REGIONS).astype(bool)),
        "p_ev": torch.from_numpy(raw_ev["p_cyc"].reshape(n_ev, s_max, N_REGIONS).astype(np.float32)),
        "dp_ev": torch.from_numpy(raw_ev["dp_cyc"].reshape(n_ev, s_max, N_REGIONS).astype(np.float32)),
        "g_rel_ev": torch.from_numpy(raw_ev["G_cyc"].reshape(n_ev, s_max, N_REGIONS).astype(np.float32)),
        "g_abs_ev": torch.from_numpy(raw_ev["G_abs_cyc"].reshape(n_ev, s_max, N_REGIONS).astype(np.float32)),
        "p_ref_ev": torch.from_numpy(raw_ev["p_ref"].reshape(n_ev, N_REGIONS).astype(np.float32)),
        "macro_ev": macro_ev,
    }


def _to_device_dict(d: Dict[str, Any], prefix: str, device: torch.device) -> Dict[str, torch.Tensor]:
    sfx = "_tr" if prefix == "tr" else "_ev"
    keys = ("wave", "wmask", "cmask", "p", "dp", "g_rel", "g_abs", "p_ref", "macro")
    return {k: d[k + sfx].to(device, non_blocking=True) for k in keys}


def run_stage1_gpu_gate(
    device: torch.device,
    hyb_data: Dict[str, Any],
    M_B3_fp64: np.ndarray,
) -> Dict[str, Any]:
    """Run all mandatory Stage 1 CUDA & structural hard assertions; raise/exit immediately if ANY fails."""
    set_strict_fp32_determinism()
    param_counts: Dict[str, int] = {}
    wd_audit: Dict[str, Any] = {}

    # 1. Instantiate all 5 arms + check official Mamba2 + parameter parity +-5%
    models: Dict[str, QEMambaPlusNet] = {}
    for arm in Q1_ARMS:
        with isolated_cpu_seed(42):
            m = QEMambaPlusNet(arm).to(device)
        m.eval()
        if arm != "Q2":
            assert isinstance(m.mamba2, Mamba2), f"{arm} does not use official mamba_ssm.Mamba2!"
        param_counts[arm] = sum(p.numel() for p in m.parameters() if p.requires_grad)
        models[arm] = m

    p_q4 = param_counts["Q4"]
    assert 80_000 <= p_q4 <= 300_000, f"Q4 params {p_q4} outside [80k, 300k]"
    max_rel_diff_pct = 0.0
    for arm, cnt in param_counts.items():
        rel = abs(cnt - p_q4) / float(p_q4) * 100.0
        max_rel_diff_pct = max(max_rel_diff_pct, rel)
        assert rel <= 5.0, f"Parameter disparity too large: {arm}={cnt} vs Q4={p_q4} ({rel:.2f}% > 5%)"

    # Verify strict AdamW WD grouping on Q4
    groups_q4, names_q4 = build_adamw_param_groups(models["Q4"], wd_main=WD_MAIN, wd_b3=WD_B3)
    for req_nm in ("mamba2.A_log", "mamba2.D", "mamba2.dt_bias", "b3_head.bias", "e_mod", "e_bin"):
        assert req_nm in names_q4["wd_0"], f"{req_nm} missing from WD=0.0 group!"
    assert "b3_head.weight" in names_q4["wd_b3"]
    wd_audit = {
        "n_wd0_tensors": len(names_q4["wd_0"]),
        "n_wd_main_tensors": len(names_q4["wd_main"]),
        "n_wd_b3_tensors": len(names_q4["wd_b3"]),
        "wd0_numel": sum(p.numel() for p in groups_q4[0]["params"]),
        "wd_main_numel": sum(p.numel() for p in groups_q4[1]["params"]),
        "wd_b3_numel": sum(p.numel() for p in groups_q4[2]["params"]),
    }

    tr_dev = _to_device_dict(hyb_data, "tr", device)
    idx_b = torch.tensor([0, 5, 20, 60, 120, 200, 350, 500], dtype=torch.long, device=device)
    S_test = 50
    w_b = tr_dev["wave"][idx_b, :S_test]
    wm_b = tr_dev["wmask"][idx_b, :S_test]
    cm_b = tr_dev["cmask"][idx_b, :S_test]
    p_b = tr_dev["p"][idx_b, :S_test]
    dp_b = tr_dev["dp"][idx_b, :S_test]
    gr_b = tr_dev["g_rel"][idx_b, :S_test]
    ga_b = tr_dev["g_abs"][idx_b, :S_test]
    pr_b = tr_dev["p_ref"][idx_b]
    mac_b = tr_dev["macro"][idx_b, 2]

    # 2. Mamba2 right-padding zero-pollution assertion (direct packed corruption at t >= n_valid)
    m_q4 = models["Q4"]
    with torch.no_grad():
        B_t, S_t, M_t = w_b.shape[:3]
        z_abs = m_q4.local_cnn(w_b, wm_b)
        step_core = torch.cat([z_abs, dp_b.unsqueeze(-1), gr_b.unsqueeze(-1), wm_b.float().unsqueeze(-1)], dim=-1)
        # Artificially force varying n_valid lengths so L_pack has genuine right padding
        cm_var = cm_b.clone()
        cm_var[0, 10:, :8] = False
        cm_var[1, 22:, 8:] = False
        packed, n_val_act, act_bm, _ = m_q4._compact_pack_cycles(step_core, cm_var)
        L_pack = packed.shape[1]
        pos_p = torch.arange(L_pack, device=device).unsqueeze(0)
        pad_mask = pos_p >= n_val_act.unsqueeze(1)
        assert bool(pad_mask.any()), "No right-padding slots generated in test!"
        h_clean = m_q4.mamba2(m_q4.mamba_norm(m_q4.step_norm(m_q4.step_proj(packed))))
        ext_clean = h_clean[torch.arange(act_bm.shape[0], device=device), n_val_act - 1]
        packed_bad = packed.clone()
        packed_bad[pad_mask] = torch.randn_like(packed_bad[pad_mask]) * 100.0
        h_bad = m_q4.mamba2(m_q4.mamba_norm(m_q4.step_norm(m_q4.step_proj(packed_bad))))
        ext_bad = h_bad[torch.arange(act_bm.shape[0], device=device), n_val_act - 1]
        pad_diff = float((ext_clean - ext_bad).abs().max().item())
        assert pad_diff < 1e-6, f"Mamba2 right-padding polluted valid output: max_diff={pad_diff}"

        # Also test s_len mixed-batch causal masking in forward_b3_knots
        s_len_vec = torch.tensor([10, 25, 50, 10, 25, 50, 10, 25], dtype=torch.long, device=device)
        k_mix, _ = m_q4.forward_b3_knots(w_b, wm_b, cm_b, p_b, dp_b, gr_b, ga_b, pr_b, mac_b, s_len=s_len_vec)
        w_cor = tr_dev["wave"][idx_b, :100].clone()
        wm_cor = tr_dev["wmask"][idx_b, :100].clone()
        cm_cor = tr_dev["cmask"][idx_b, :100].clone()
        p_cor = tr_dev["p"][idx_b, :100].clone()
        dp_cor = tr_dev["dp"][idx_b, :100].clone()
        gr_cor = tr_dev["g_rel"][idx_b, :100].clone()
        ga_cor = tr_dev["g_abs"][idx_b, :100].clone()
        for bi in range(8):
            sv = int(s_len_vec[bi].item())
            w_cor[bi, sv:] = torch.randn_like(w_cor[bi, sv:]) * 50.0
            wm_cor[bi, sv:] = ~wm_cor[bi, sv:]
            cm_cor[bi, sv:] = ~cm_cor[bi, sv:]
            p_cor[bi, sv:] = 99.0
            dp_cor[bi, sv:] = -99.0
        k_cor, _ = m_q4.forward_b3_knots(w_cor, wm_cor, cm_cor, p_cor, dp_cor, gr_cor, ga_cor, pr_b, mac_b, s_len=s_len_vec)
        prefix_causal_diff = float((k_mix - k_cor).abs().max().item())
        assert prefix_causal_diff < 1e-6, f"Prefix causal slicing leaked future slots: diff={prefix_causal_diff}"

    # 3. Q2 Permutation Invariance assertion
    m_q2 = models["Q2"]
    with torch.no_grad():
        hs = torch.randn(6, 20, D_MODEL, device=device)
        nv = torch.tensor([10, 5, 20, 1, 15, 8], dtype=torch.long, device=device)
        hs_perm = hs.clone()
        for bi in range(6):
            nvi = int(nv[bi].item())
            perm = torch.randperm(nvi, device=device)
            hs_perm[bi, :nvi] = hs[bi, perm]
        q2_a = m_q2.unordered_pool(hs, nv)
        q2_b = m_q2.unordered_pool(hs_perm, nv)
        q2_perm_diff = float((q2_a - q2_b).abs().max().item())
        assert q2_perm_diff < 1e-6, f"Q2 UnorderedPool permutation invariance failed: {q2_perm_diff}"

    # 4. Empty bins / all-missing-charge / all-missing-sample / finite & non-zero gradients across all 5 arms
    w_adv = w_b[:4, :25].clone()
    wm_adv = wm_b[:4, :25].clone()
    cm_adv = cm_b[:4, :25].clone()
    p_adv = p_b[:4, :25].clone()
    dp_adv = dp_b[:4, :25].clone()
    gr_adv = gr_b[:4, :25].clone()
    ga_adv = ga_b[:4, :25].clone()
    pr_adv = pr_b[:4].clone()
    mac_adv = mac_b[:4].clone()

    # Row 0: all charge tokens missing
    cm_adv[0, :, :8] = False
    wm_adv[0, :, :8] = False
    w_adv[0, :, :8] = 0.0
    # Row 1: empty zero-capacity discharge bins (cap_mask=True, wave_mask=False)
    cm_adv[1, :, 8:11] = True
    wm_adv[1, :, 8:11] = False
    w_adv[1, :, 8:11] = 0.0
    p_adv[1, :, 8:11] = 0.0
    # Row 2: ALL 16 tokens missing
    cm_adv[2, :, :] = False
    wm_adv[2, :, :] = False
    w_adv[2, :, :] = 0.0

    grad_report: Dict[str, Any] = {}
    for arm, m in models.items():
        m.train()
        m.zero_grad(set_to_none=True)
        knots, attn = m.forward_b3_knots(w_adv, wm_adv, cm_adv, p_adv, dp_adv, gr_adv, ga_adv, pr_adv, mac_adv)
        assert torch.all(torch.isfinite(knots)), f"{arm} produced non-finite knots on adversarial batch!"
        if attn is not None:
            assert torch.all(torch.isfinite(attn)), f"{arm} produced non-finite attention weights!"
            assert float(attn[2].abs().max().item()) == 0.0, f"{arm} all-missing row attention != 0!"
        loss = knots.square().mean()
        loss.backward()
        max_g = 0.0
        for pnm, p in m.named_parameters():
            assert p.grad is not None, f"{arm} param {pnm} received None grad!"
            assert torch.all(torch.isfinite(p.grad)), f"{arm} param {pnm} received non-finite grad!"
            max_g = max(max_g, float(p.grad.abs().max().item()))
        assert float(m.local_cnn.conv[0].weight.grad.abs().max()) > 0.0
        assert float(m.b3_head.weight.grad.abs().max()) > 0.0
        assert float(m.macro_enc[0].weight.grad.abs().max()) > 0.0
        if arm != "Q2":
            assert float(m.mamba2.in_proj.weight.grad.abs().max()) > 0.0
            assert float(m.mamba2.A_log.grad.abs().max()) > 0.0
        else:
            assert float(m.unordered_pool.mlp[0].weight.grad.abs().max()) > 0.0
        grad_report[arm] = round(max_g, 6)

    # 5. Anchor consistency check on M_B3 interpolation (linear extrap back to h=0 equals 0.0)
    h1 = M_B3_fp64[:, 0]
    h2 = M_B3_fp64[:, 1]
    h0_extrap = 2.0 * h1 - h2
    anchor_err = float(np.max(np.abs(h0_extrap)))
    assert anchor_err < 1e-12, f"B3 h=0 anchor consistency violated: {anchor_err}"

    # Free GPU memory
    del models, tr_dev
    torch.cuda.empty_cache()

    return {
        "status": "PASS",
        "param_counts": param_counts,
        "max_param_rel_diff_pct": round(max_rel_diff_pct, 3),
        "wd_audit": wd_audit,
        "mamba2_right_pad_max_diff": pad_diff,
        "prefix_causal_max_diff": prefix_causal_diff,
        "q2_perm_invariance_max_diff": q2_perm_diff,
        "b3_anchor_h0_err": anchor_err,
        "adv_grad_max": grad_report,
    }


def precompute_cell_prefix_gram(
    bundle: Dict[str, Any],
    a_tr: torch.Tensor,   # [578, 4]
    M_B3_dev: torch.Tensor,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Precompute per-(cell, S) Gram matrices (G [N,4,36,36], r [N,4,36], y_sq [N,4], n_pts [N,4])."""
    tr = bundle["train"]
    soh_target = tr["soh_target"].to(device)
    soh_valid = tr["soh_label_valid"].to(device)
    a_tr_dev = a_tr.to(device)
    N = soh_target.shape[0]
    G_list, r_list, ysq_list, npts_list = [], [], [], []
    for si, S in enumerate(PREFIX_GRID):
        H_len = MAX_TARGET_LEN - S
        m_s = soh_valid[:, S:]
        y_s = torch.where(m_s, soh_target[:, S:] - a_tr_dev[:, si : si + 1], 0.0)
        M_sub = M_B3_dev[:, :H_len]
        r_s = y_s @ M_sub.T
        G_s = torch.einsum("nh,kh,jh->nkj", m_s.float(), M_sub, M_sub)
        ysq_s = (y_s * y_s).sum(dim=1)
        npts_s = m_s.sum(dim=1).float()
        G_list.append(G_s)
        r_list.append(r_s)
        ysq_list.append(ysq_s)
        npts_list.append(npts_s)
    return {
        "G": torch.stack(G_list, dim=1),          # [578, 4, 36, 36]
        "r": torch.stack(r_list, dim=1),          # [578, 4, 36]
        "y_sq": torch.stack(ysq_list, dim=1),     # [578, 4]
        "n_pts": torch.stack(npts_list, dim=1),   # [578, 4]
    }


def train_and_eval_arm_seed(
    arm: str,
    seed: int,
    variant_data: Dict[str, Any],
    gram: Dict[str, torch.Tensor],
    M_B3_dev: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    set_strict_fp32_determinism()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with isolated_cpu_seed(seed):
        model = QEMambaPlusNet(arm).to(device)
    groups, _ = build_adamw_param_groups(model, wd_main=WD_MAIN, wd_b3=WD_B3)
    opt = torch.optim.AdamW(groups, lr=LR)

    tr_dev = _to_device_dict(variant_data, "tr", device)
    N_tr = tr_dev["wave"].shape[0]
    n_pairs = N_tr * len(PREFIX_GRID)
    steps_per_epoch = math.ceil(n_pairs / BATCH_SIZE)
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

    rng = torch.Generator(device="cpu").manual_seed(seed + 10007)
    t0 = time.perf_counter()
    model.train()
    last_loss = float("nan")
    for _ep in range(EPOCHS):
        perm = torch.randperm(n_pairs, generator=rng).to(device)
        for st in range(0, n_pairs, BATCH_SIZE):
            b_idx = perm[st : st + BATCH_SIZE]
            ci = all_c[b_idx]
            si = all_si[b_idx]
            s_batch = prefix_vals[si]
            s_max_b = int(s_batch.max().item())

            opt.zero_grad(set_to_none=True)
            knots, _ = model.forward_b3_knots(
                tr_dev["wave"][ci, :s_max_b],
                tr_dev["wmask"][ci, :s_max_b],
                tr_dev["cmask"][ci, :s_max_b],
                tr_dev["p"][ci, :s_max_b],
                tr_dev["dp"][ci, :s_max_b],
                tr_dev["g_rel"][ci, :s_max_b],
                tr_dev["g_abs"][ci, :s_max_b],
                tr_dev["p_ref"][ci],
                tr_dev["macro"][ci, si],
                s_len=s_batch,
            )  # [B, 36]
            G_b = gram["G"][ci, si]       # [B, 36, 36]
            r_b = gram["r"][ci, si]       # [B, 36]
            ysq_b = gram["y_sq"][ci, si]  # [B]
            npts_b = gram["n_pts"][ci, si]
            quad = (knots.unsqueeze(1) @ G_b @ knots.unsqueeze(2)).squeeze(-1).squeeze(-1)
            lin = -2.0 * (knots * r_b).sum(dim=-1)
            loss = (quad + lin + ysq_b).sum() / npts_b.sum().clamp_min(1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            opt.step()
            sched.step()
            last_loss = float(loss.detach().item())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_sec = time.perf_counter() - t0
    peak_mem_mb = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if device.type == "cuda" else 0.0

    # Strict final-epoch (epoch 60) evaluation on VAL_183
    ev_dev = _to_device_dict(variant_data, "ev", device)
    model.eval()
    n_ev = ev_dev["wave"].shape[0]
    deltas = np.zeros((n_ev, 4, MAX_TARGET_LEN), dtype=np.float32)
    attns = np.full((n_ev, 4, N_REGIONS), np.nan, dtype=np.float32)
    with torch.no_grad():
        for si, S in enumerate(PREFIX_GRID):
            knots_ev, attn_ev = model.forward_b3_knots(
                ev_dev["wave"][:, :S],
                ev_dev["wmask"][:, :S],
                ev_dev["cmask"][:, :S],
                ev_dev["p"][:, :S],
                ev_dev["dp"][:, :S],
                ev_dev["g_rel"][:, :S],
                ev_dev["g_abs"][:, :S],
                ev_dev["p_ref"],
                ev_dev["macro"][:, si],
            )
            deltas[:, si, :] = (knots_ev @ M_B3_dev).cpu().numpy().astype(np.float32)
            if attn_ev is not None:
                attns[:, si, :] = attn_ev.cpu().numpy().astype(np.float32)

    state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return {
        "delta_pred": deltas,
        "attn_weights": attns,
        "state_dict": state_cpu,
        "train_sec": train_sec,
        "peak_mem_mb": peak_mem_mb,
        "total_steps": total_steps,
        "final_loss": last_loss,
        "param_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


@torch.no_grad()
def predict_val_with_occlusion(
    arm: str,
    state_dict: Dict[str, torch.Tensor],
    variant_data: Dict[str, Any],
    M_B3_dev: torch.Tensor,
    device: torch.device,
    occlude_regions: Sequence[int],
) -> np.ndarray:
    model = QEMambaPlusNet(arm).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    ev_dev = _to_device_dict(variant_data, "ev", device)
    n_ev = ev_dev["wave"].shape[0]
    override_mask = torch.ones((n_ev, N_REGIONS), dtype=torch.bool, device=device)
    for m in occlude_regions:
        override_mask[:, int(m)] = False

    deltas = np.zeros((n_ev, 4, MAX_TARGET_LEN), dtype=np.float32)
    for si, S in enumerate(PREFIX_GRID):
        knots_ev, _ = model.forward_b3_knots(
            ev_dev["wave"][:, :S],
            ev_dev["wmask"][:, :S],
            ev_dev["cmask"][:, :S],
            ev_dev["p"][:, :S],
            ev_dev["dp"][:, :S],
            ev_dev["g_rel"][:, :S],
            ev_dev["g_abs"][:, :S],
            ev_dev["p_ref"],
            ev_dev["macro"][:, si],
            override_tok_valid=override_mask,
        )
        deltas[:, si, :] = (knots_ev @ M_B3_dev).cpu().numpy().astype(np.float32)
    return deltas


def _load_csgel_references(
    csgel_runs_dir: Path,
    va_sha: str,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Load certified CSGEL Arm A (CE0) and Arm B VAL_183 2-seed predictions (verified downstream against exact 0.0008253/0.0007879)."""
    a_p = csgel_runs_dir / "A_full578_val_b8f72311ca3a.npz"
    bc_p = csgel_runs_dir / "BC_full578_val_b8f72311ca3a.npz"
    if not (a_p.is_file() and bc_p.is_file()):
        a_cands = sorted(csgel_runs_dir.glob("A_full578_val_*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)
        bc_cands = sorted(csgel_runs_dir.glob("BC_full578_val_*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)
        assert a_cands and bc_cands, f"Missing CSGEL VAL references in {csgel_runs_dir}"
        a_p, bc_p = a_cands[0], bc_cands[0]
    za = np.load(a_p, allow_pickle=False)
    zbc = np.load(bc_p, allow_pickle=False)
    ref_a = {42: za["s42_delta"].astype(np.float32), 2024: za["s2024_delta"].astype(np.float32)}
    ref_b = {42: zbc["B_s42_delta"].astype(np.float32), 2024: zbc["B_s2024_delta"].astype(np.float32)}
    return ref_a, ref_b


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase Q1: Stage 1 Gate + Stage 3-4 Experiment on RTX A6000")
    parser.add_argument("--bundle", type=str, required=True)
    parser.add_argument("--meta", type=str, required=True)
    parser.add_argument("--temp", type=str, required=True)
    parser.add_argument("--hybrid-npz", type=str, required=True)
    parser.add_argument("--uniform-npz", type=str, required=True)
    parser.add_argument("--csgel-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/csgel")
    parser.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_q1")
    parser.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_q1")
    parser.add_argument("--prov-json", type=str, default="/data1/chen_home/phase6_ce_mamba/tmp/q1_provenance.json")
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

    # Hardware & Mamba2 import check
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
    print(f"[ENV] host={hostname}, gpu={dev_name}, uuid={gpu_uuid}, torch={torch.__version__}, mamba_ssm={getattr(mamba_ssm, '__version__', '?')}")

    # Load certified test-free bundles
    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    meta = torch.load(args.meta, map_location="cpu", weights_only=False)
    temp_npz = np.load(args.temp, allow_pickle=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    assert meta.get("test_accessed") is False and "test" not in meta
    assert bool(temp_npz["test_accessed"][0]) is False
    assert list(bundle["train"]["file_name"]) == list(meta["train"]["file_name"]) == list(temp_npz["train_files"].astype(str))
    assert list(bundle["val"]["file_name"]) == list(meta["val"]["file_name"]) == list(temp_npz["val_files"].astype(str))

    tr_sha = compute_ordered_id_sha256(bundle["train"]["file_name"])
    va_sha = compute_ordered_id_sha256(bundle["val"]["file_name"])
    if "train_ordered_id_sha256" in bundle:
        assert tr_sha == bundle["train_ordered_id_sha256"]
    if "val_ordered_id_sha256" in bundle:
        assert va_sha == bundle["val_ordered_id_sha256"]

    # Build macro features [Z(13), common_anchor(4), soh_dyn(22)] = 39d fit strictly on Train_578
    pre = build_raw_r3_and_seq(bundle)
    M_B3_fp64 = pre["M_B3"]
    M_B3_dev = torch.from_numpy(M_B3_fp64.astype(np.float32)).to(device)
    t_key_tr = "train_temp" if "train_temp" in temp_npz.files else "train_temp_le100_c"
    t_key_va = "val_temp" if "val_temp" in temp_npz.files else "val_temp_le100_c"
    ext_tr = extract_z_and_echem_for_split(bundle["train"], meta["train"], temp_npz[t_key_tr], pre["raw_tr"])
    ext_va = extract_z_and_echem_for_split(bundle["val"], meta["val"], temp_npz[t_key_va], pre["raw_va"])
    macro_tr_raw = assemble_macro_features(ext_tr, pre["raw_tr"])
    macro_va_raw = assemble_macro_features(ext_va, pre["raw_va"])
    macro_tr_t, macro_va_t = fit_apply_macro_standardizer(macro_tr_raw, macro_va_raw)

    a_tr = np.stack([pre["raw_tr"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float32)
    a_va = np.stack([pre["raw_va"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float32)

    hyb_data = prepare_variant_tensors(Path(args.hybrid_npz), tr_sha, va_sha, macro_tr_t, macro_va_t)
    uni_data = prepare_variant_tensors(Path(args.uniform_npz), tr_sha, va_sha, macro_tr_t, macro_va_t)

    # Verify CSGEL references exist and match exact expected VAL_183 CellChgMSE before burning compute
    ref_ce0_preds, ref_armb_preds = _load_csgel_references(Path(args.csgel_runs_dir), va_sha)
    eval_ce0 = evaluate_predictions_full(ref_ce0_preds, bundle["val"], a_va)
    eval_armb = evaluate_predictions_full(ref_armb_preds, bundle["val"], a_va)
    assert abs(eval_ce0["pooled_mean"]["overall"]["cell_change_mse"] - HIST_CE0_VAL_CELL_CHG) < 1e-5
    assert abs(eval_armb["pooled_mean"]["overall"]["cell_change_mse"] - HIST_ARM_B_VAL_CELL_CHG) < 1e-5
    print(f"[REF VERIFIED] CE0 VAL CellChg={eval_ce0['pooled_mean']['overall']['cell_change_mse']:.7f}, "
          f"Arm B VAL CellChg={eval_armb['pooled_mean']['overall']['cell_change_mse']:.7f}, "
          f"Arm B PtMAPE={eval_armb['pooled_mean']['overall']['point_mape_pct']:.4f}%, "
          f"Arm B PtMAE={eval_armb['mae_mean']['point_mae']:.5f}")

    # =========================================================================
    # Stage 1 Automated GPU Hard-Assertion Gate
    # =========================================================================
    try:
        gate_res = run_stage1_gpu_gate(device, hyb_data, M_B3_fp64)
        print(f"[STAGE1_GATE PASS] {gate_res}")
    except Exception as exc:
        print(f"STAGE1_BLOCKED — STOP: {exc}", file=sys.stderr)
        sys.exit(2)

    # =========================================================================
    # Stage 3 Formal Controlled Training (5 Arms x 2 Seeds on Train_578 -> VAL_183)
    # =========================================================================
    gram = precompute_cell_prefix_gram(bundle, torch.from_numpy(a_tr), M_B3_dev, device)
    arm_preds: Dict[str, Dict[int, np.ndarray]] = {}
    arm_evals: Dict[str, Dict[str, Any]] = {}
    q4_states: Dict[int, Dict[str, torch.Tensor]] = {}
    q4_attns: Dict[int, np.ndarray] = {}
    runtime_logs: List[Dict[str, Any]] = []

    for arm in Q1_ARMS:
        vdata = uni_data if arm == "Q0" else hyb_data
        arm_preds[arm] = {}
        for seed in SEEDS:
            res = train_and_eval_arm_seed(arm, seed, vdata, gram, M_B3_dev, device)
            arm_preds[arm][seed] = res["delta_pred"]
            if arm == "Q4":
                q4_states[seed] = res["state_dict"]
                q4_attns[seed] = res["attn_weights"]
            runtime_logs.append({
                "arm": arm,
                "seed": seed,
                "params": res["param_count"],
                "steps": res["total_steps"],
                "train_sec": round(res["train_sec"], 2),
                "peak_mem_mb": round(res["peak_mem_mb"], 1),
                "final_loss": round(res["final_loss"], 7),
            })
            # Save per-arm predictions cleanly to server runs dir
            np.savez_compressed(
                runs_dir / f"{arm}_s{seed}_val_{va_sha[:12]}.npz",
                delta_pred=res["delta_pred"],
                attn_weights=res["attn_weights"],
            )
            print(f"[DONE {arm} seed={seed}] sec={res['train_sec']:.1f}s peak_mem={res['peak_mem_mb']:.1f}MB loss={res['final_loss']:.6f}")

        arm_evals[arm] = evaluate_predictions_full(arm_preds[arm], bundle["val"], a_va)
        ov = arm_evals[arm]["pooled_mean"]["overall"]
        mv = arm_evals[arm]["mae_mean"]
        s42 = arm_evals[arm]["pooled_by_seed"][42]["overall"]["cell_change_mse"]
        s24 = arm_evals[arm]["pooled_by_seed"][2024]["overall"]["cell_change_mse"]
        print(f"==> [{arm}] 2-Seed VAL_183: CellChg={ov['cell_change_mse']:.7f} (s42={s42:.7f}, s2024={s24:.7f}), "
              f"PtMAPE={ov['point_mape_pct']:.4f}%, PtMAE={mv['point_mae']:.5f}, CellMAE={mv['cell_mae']:.5f}")

    # Include CE0 and Arm B in uniform evaluation structure
    all_evals: Dict[str, Dict[str, Any]] = {"CE0": eval_ce0, "ArmB": eval_armb}
    all_evals.update(arm_evals)

    # Build q1_summary.csv & q1_by_dataset.csv
    summary_rows: List[Dict[str, Any]] = []
    by_ds_rows: List[Dict[str, Any]] = []
    ordered_labels = ["CE0", "ArmB", "Q0", "Q1", "Q2", "Q3", "Q4"]
    val_ds_names = sorted(set(bundle["val"]["dataset"]))

    for lbl in ordered_labels:
        ev = all_evals[lbl]
        p_cnt = 11052 if lbl == "CE0" else (12014 if lbl == "ArmB" else gate_res["param_counts"][lbl])
        # Pooled 2-seed & per-seed
        for sd_lbl, p_ev, m_ev in (
            ("42", ev["pooled_by_seed"][42], ev["mae_pooled_by_seed"][42]),
            ("2024", ev["pooled_by_seed"][2024], ev["mae_pooled_by_seed"][2024]),
            ("MEAN_2SEED", ev["pooled_mean"], ev["mae_mean"]),
        ):
            ov = p_ev["overall"]
            mc = summarize_dataset_equal(p_ev)
            summary_rows.append({
                "arm": lbl,
                "params": p_cnt,
                "seed": sd_lbl,
                "S": "ALL_S",
                "n_cells": ov["n_valid_cells"],
                "point_mae": round(m_ev["point_mae"], 6),
                "cell_mae": round(m_ev["cell_mae"], 6),
                "point_mape_pct": round(ov["point_mape_pct"], 5),
                "cell_mape_pct": round(ov["cell_mape_pct"], 5),
                "point_change_mse": round(ov["point_change_mse"], 7),
                "cell_change_mse": round(ov["cell_change_mse"], 7),
                "ds_macro_cell_chg_mse": round(mc["macro_ds_cell_chg_mse"], 7),
            })

        # Per-prefix 2-seed mean
        for S in PREFIX_GRID:
            ov_s = ev["by_S_mean"][S]["overall"]
            m_s = ev["mae_by_S_mean"][S]
            summary_rows.append({
                "arm": lbl,
                "params": p_cnt,
                "seed": "MEAN_2SEED",
                "S": f"S={S}",
                "n_cells": ov_s["n_valid_cells"],
                "point_mae": round(m_s["point_mae"], 6),
                "cell_mae": round(m_s["cell_mae"], 6),
                "point_mape_pct": round(ov_s["point_mape_pct"], 5),
                "cell_mape_pct": round(ov_s["cell_mape_pct"], 5),
                "point_change_mse": round(ov_s["point_change_mse"], 7),
                "cell_change_mse": round(ov_s["cell_change_mse"], 7),
                "ds_macro_cell_chg_mse": "",
            })

        # Per-dataset 2-seed mean
        for ds in val_ds_names:
            d_p = ev["pooled_mean"]["by_dataset"][ds]
            d_m = ev["mae_mean"]["by_dataset"][ds]
            by_ds_rows.append({
                "arm": lbl,
                "dataset": ds,
                "n_cells": d_p["n_cells"],
                "point_mae": round(d_m["point_mae"], 6),
                "cell_mae": round(d_m["cell_mae"], 6),
                "point_mape_pct": round(d_p["point_mape_pct"], 5),
                "cell_mape_pct": round(d_p["cell_mape_pct"], 5),
                "point_change_mse": round(d_p["point_change_mse"], 7),
                "cell_change_mse": round(d_p["cell_change_mse"], 7),
            })

    # =========================================================================
    # Stage 4: Paired Cluster Bootstrap + No-Retrain Region Occlusion & Attention
    # =========================================================================
    val_clusters = bundle["val"]["aging_condition_id"].numpy()
    boot_rows: List[Dict[str, Any]] = []
    for ref_lbl in ("Q0", "Q1", "Q2", "Q3", "ArmB", "CE0"):
        ev_r = all_evals[ref_lbl]["pooled_mean"]["cell"]
        ev_a = all_evals["Q4"]["pooled_mean"]["cell"]
        m_r = all_evals[ref_lbl]["mae_mean"]
        m_a = all_evals["Q4"]["mae_mean"]
        val_a = (ev_r["ape_pts"] > 0) & (ev_a["ape_pts"] > 0)
        val_c = ev_r["valid_chg"] & ev_a["valid_chg"]
        val_m = ev_r["ape_pts"] > 0

        specs = [
            ("cell_change_mse", ev_r["eq_cell_chg_mse"], ev_a["eq_cell_chg_mse"], None, val_c),
            ("point_change_mse", ev_r["pt_cell_chg_mse"], ev_a["pt_cell_chg_mse"], ev_r["n_mdec"], val_c),
            ("point_mape_pct", ev_r["pt_cell_mape_pct"], ev_a["pt_cell_mape_pct"], ev_r["ape_pts"], val_a),
            ("cell_mape_pct", ev_r["eq_cell_mape_pct"], ev_a["eq_cell_mape_pct"], None, val_a),
            ("point_mae", m_r["pt_cell_mae_vec"], m_a["pt_cell_mae_vec"], m_r["pts"], val_m),
            ("cell_mae", m_r["eq_cell_mae_vec"], m_a["eq_cell_mae_vec"], None, val_m),
        ]
        for mname, r_vec, a_vec, w_vec, mask_vec in specs:
            wt = None if w_vec is None else w_vec[mask_vec]
            b = paired_cluster_bootstrap(r_vec[mask_vec], a_vec[mask_vec], val_clusters[mask_vec], weights=wt, n_boot=10000, seed=2026)
            boot_rows.append({
                "comparison": f"Q4 vs {ref_lbl}",
                "metric": mname,
                "n_cells": b["n_cells"],
                "n_clusters": b["n_clusters"],
                "ref_mean": round(b["a1_mean"], 7),
                "q4_mean": round(b["arm_mean"], 7),
                "paired_diff_imp": round(b["paired_diff_mean"], 7),
                "rel_imp_pct": round(b["rel_imp_pct"], 3),
                "ci95_rel_lo": round(b["rel_ci_95_lo_pct"], 3),
                "ci95_rel_hi": round(b["rel_ci_95_hi_pct"], 3),
                "prob_pos_pct": round(b["prob_positive_pct"], 2),
                "improved_cell_pct": round(b["improved_cell_pct"], 2),
            })

    # Frozen Q4 no-retrain region occlusion + attention weights
    base_ov = arm_evals["Q4"]["pooled_mean"]["overall"]
    base_mae = arm_evals["Q4"]["mae_mean"]
    attn_mean_2seed = 0.5 * (q4_attns[42] + q4_attns[2024])  # [183, 4, 16]
    # Note: overall & stratified by chemistry family
    from scripts.phase_d2_final.run_tw_pgdm_d2_final import map_chemistry_family
    val_chem = np.asarray([map_chemistry_family(c) for c in meta["val"]["cathode_canon"]])

    occ_rows: List[Dict[str, Any]] = []
    occ_cases: List[Tuple[str, List[int]]] = [(f"region_{m}", [m]) for m in range(N_REGIONS)]
    occ_cases.append(("all_charge", list(range(8))))
    occ_cases.append(("all_discharge", list(range(8, 16))))

    single_deltas: List[float] = []
    single_attns: List[float] = []

    for case_name, reg_list in occ_cases:
        occ_preds = {
            sd: predict_val_with_occlusion("Q4", q4_states[sd], hyb_data, M_B3_dev, device, reg_list)
            for sd in SEEDS
        }
        ev_occ = evaluate_predictions_full(occ_preds, bundle["val"], a_va)
        ov_o = ev_occ["pooled_mean"]["overall"]
        mv_o = ev_occ["mae_mean"]
        d_cell_chg = float(ov_o["cell_change_mse"] - base_ov["cell_change_mse"])
        d_pt_mape = float(ov_o["point_mape_pct"] - base_ov["point_mape_pct"])
        d_pt_mae = float(mv_o["point_mae"] - base_mae["point_mae"])

        if len(reg_list) == 1:
            m_idx = reg_list[0]
            br_lbl = "charge" if m_idx < 8 else "discharge"
            bin_lbl = m_idx if m_idx < 8 else (m_idx - 8)
            w_all = float(np.nanmean(attn_mean_2seed[:, :, m_idx]))
            w_lfp = float(np.nanmean(attn_mean_2seed[val_chem == "LFP", :, m_idx])) if np.any(val_chem == "LFP") else float("nan")
            w_nmc = float(np.nanmean(attn_mean_2seed[val_chem == "NMC", :, m_idx])) if np.any(val_chem == "NMC") else float("nan")
            w_nca = float(np.nanmean(attn_mean_2seed[val_chem == "NCA", :, m_idx])) if np.any(val_chem == "NCA") else float("nan")
            single_deltas.append(d_cell_chg)
            single_attns.append(w_all)
        else:
            br_lbl = case_name
            bin_lbl = -1
            w_all = float(np.nanmean(np.sum(attn_mean_2seed[:, :, reg_list], axis=-1)))
            w_lfp = float(np.nanmean(np.sum(attn_mean_2seed[val_chem == "LFP"][:, :, reg_list], axis=-1))) if np.any(val_chem == "LFP") else float("nan")
            w_nmc = float(np.nanmean(np.sum(attn_mean_2seed[val_chem == "NMC"][:, :, reg_list], axis=-1))) if np.any(val_chem == "NMC") else float("nan")
            w_nca = float(np.nanmean(np.sum(attn_mean_2seed[val_chem == "NCA"][:, :, reg_list], axis=-1))) if np.any(val_chem == "NCA") else float("nan")

        occ_rows.append({
            "case": case_name,
            "branch": br_lbl,
            "bin": bin_lbl,
            "attn_weight_mean": round(w_all, 6),
            "attn_weight_LFP": round(w_lfp, 6) if math.isfinite(w_lfp) else "",
            "attn_weight_NMC": round(w_nmc, 6) if math.isfinite(w_nmc) else "",
            "attn_weight_NCA": round(w_nca, 6) if math.isfinite(w_nca) else "",
            "occ_cell_chg_mse": round(ov_o["cell_change_mse"], 7),
            "delta_cell_chg_mse": round(d_cell_chg, 7),
            "rel_deg_cell_chg_pct": round(100.0 * d_cell_chg / max(base_ov["cell_change_mse"], 1e-12), 2),
            "delta_pt_mape_pp": round(d_pt_mape, 5),
            "delta_pt_mae": round(d_pt_mae, 6),
        })

    rho_attn_occ = float(spearmanr(single_attns, single_deltas).statistic)

    _write_csv(out_dir / "q1_summary.csv", summary_rows)
    _write_csv(out_dir / "q1_by_dataset.csv", by_ds_rows)
    _write_csv(out_dir / "q1_paired_bootstrap.csv", boot_rows)
    _write_csv(out_dir / "q1_occlusion_attention.csv", occ_rows)

    q4_s42 = arm_evals["Q4"]["pooled_by_seed"][42]["overall"]
    q4_s24 = arm_evals["Q4"]["pooled_by_seed"][2024]["overall"]
    q4_ov = arm_evals["Q4"]["pooled_mean"]["overall"]
    b_s42 = eval_armb["pooled_by_seed"][42]["overall"]
    b_s24 = eval_armb["pooled_by_seed"][2024]["overall"]

    beats_b_both_mse = (q4_s42["cell_change_mse"] < b_s42["cell_change_mse"]) and (q4_s24["cell_change_mse"] < b_s24["cell_change_mse"])
    beats_b_both_mape = (q4_s42["point_mape_pct"] < b_s42["point_mape_pct"]) and (q4_s24["point_mape_pct"] < b_s24["point_mape_pct"])

    prov = {
        "status": "PHASE_Q1_DONE",
        "test_accessed": False,
        "hostname": hostname,
        "gpu_name": dev_name,
        "gpu_uuid": gpu_uuid,
        "torch_version": torch.__version__,
        "mamba_ssm_version": str(getattr(mamba_ssm, "__version__", "unknown")),
        "train_ordered_id_sha256": tr_sha,
        "val_ordered_id_sha256": va_sha,
        "stage1_gate": gate_res,
        "runtime_logs": runtime_logs,
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
        "verdict": {
            "q4_2seed_cell_chg_mse": round(q4_ov["cell_change_mse"], 7),
            "armb_2seed_cell_chg_mse": round(eval_armb["pooled_mean"]["overall"]["cell_change_mse"], 7),
            "q4_2seed_pt_mape_pct": round(q4_ov["point_mape_pct"], 5),
            "armb_2seed_pt_mape_pct": round(eval_armb["pooled_mean"]["overall"]["point_mape_pct"], 5),
            "q4_2seed_pt_mae": round(arm_evals["Q4"]["mae_mean"]["point_mae"], 6),
            "armb_2seed_pt_mae": round(eval_armb["mae_mean"]["point_mae"], 6),
            "beats_arm_b_both_seeds_cell_chg_mse": bool(beats_b_both_mse),
            "beats_arm_b_both_seeds_pt_mape": bool(beats_b_both_mape),
            "spearman_attn_vs_occlusion_16reg": round(rho_attn_occ, 4),
        },
    }
    write_strict_json(Path(args.prov_json), prov)
    print(f"PHASE_Q1_DONE — STOP (wall={prov['total_wall_sec']}s, rho_attn_occ={rho_attn_occ:.4f})")


if __name__ == "__main__":
    main()

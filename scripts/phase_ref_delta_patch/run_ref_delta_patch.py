#!/usr/bin/env python3
"""Phase Ref-Delta-Patch: Zero-Retrain Bidirectional r_ref / delta_r Split Activation Patching.

Strict Protocol & Redlines:
  - ZERO model training; strictly read-only frozen eval() + torch.no_grad() on certified 5-seed A0 & A8 checkpoints.
  - Test_171 strictly sealed (test_accessed = False).
  - Stage 0 (precheck.json):
      1. Exact reproduction of phase_probe_patch perm_chg baselines (orig, perm_chg, restore_r2, restore_r1) < 1e-2 (x1e-6).
      2. Identity recomposition assertion: max |r_orig_ref + (r_orig - r_orig_ref) - r_orig| < 1e-5 for R1 & R2.
      3. Cross-cycle difference invariance assertion: max |half_diff_r(r_orig_ref + delta_r_perm) - half_diff_r(r_perm)| < 1e-5
         (plus transparent logging of post-cyc_fuse nonlinear c_half_diff sensitivity).
  - Stage 1 (Bidirectional x Dual-Region R2 & R1 pure forward inference on VAL_183, 5 seeds x 5 perm seeds):
      Baselines: orig, perm_chg, restore_full_m, corrupt_full_m.
      Direction A (perm_chg bg): restore_ref_only_m, restore_delta_only_m.
      Direction B (orig bg):     corrupt_ref_only_m, corrupt_delta_only_m.
      Lightweight diagnostic:    ||r_perm_ref - r_orig_ref||_2 vs mean_c ||delta_r_perm[c] - delta_r_orig[c]||_2.
  - Stage 2: ref_delta_summary.csv, ref_delta_per_domain.csv, ref_delta_per_prefix.csv, ref_delta_receipt.json.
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
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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
            raise RuntimeError("lightgbm is not installed")
    _lgbm_stub.LGBMRegressor = _MissingLGBMRegressor  # type: ignore[attr-defined]
    sys.modules["lightgbm"] = _lgbm_stub

from scripts.birole_pr_mamba_phase1.data_cache import MAX_TARGET_LEN
from scripts.phase4_1.part1_feature_attribution import (
    evaluate_delta_at_S_exact,
    pool_multiprefix_exact,
)
from scripts.phase6.common import (
    PREFIX_GRID,
    resolve_and_verify_device,
    set_strict_fp32_determinism,
    write_strict_json,
)
from scripts.phase_core_ablation_ii.run_core_ablation_ii import SEEDS_5
from scripts.phase_electrossm_lite.electrossm_lite_models import D_MACRO_LITE
from scripts.phase_electrossm_lite.run_electrossm_lite import _load_common_data, _sha256_file
from scripts.phase_intramamba.intramamba_models import D_CYC_OUT
from scripts.phase_intramamba.run_phase_intramamba import _build_batch_tensors
from scripts.phase_probe_patch.run_probe_patch import _forward_from_readout
from scripts.phase_q1.run_phase_q1 import _write_csv
from scripts.phase_synergy_autopsy.run_synergy_autopsy import (
    PERM_SEEDS,
    _build_perturbed_val_split,
    _load_frozen_model,
    _resolve_ckpt_path,
)

REGION_SLICES: Dict[str, slice] = {
    "R1": slice(0, 64),
    "R2": slice(64, 128),
}

KEY_SCOPES: Tuple[str, ...] = (
    "ALL_7_DOMAINS",
    "STANFORD_2",
    "ISU_ILCC",
    "MATR",
    "NON_STANFORD_6",
)


def _compute_4stat_on_grid(
    grid: torch.Tensor,          # [B, S_max, D]
    causal_mask: torch.Tensor,   # [B, S_max]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 4-stat cross-cycle aggregator matching ElectroSSMLiteNet."""
    B, S_max, D = grid.shape
    cyc_idx = torch.arange(1, S_max + 1, device=grid.device).unsqueeze(0)
    cm_f = causal_mask.to(grid.dtype).unsqueeze(-1)
    cnt_tot = causal_mask.sum(dim=1).clamp_min(1).to(grid.dtype).unsqueeze(-1)
    c_full_mean = (grid * cm_f).sum(dim=1) / cnt_tot

    m_ref = causal_mask & (cyc_idx <= 3)
    cnt_ref = m_ref.sum(dim=1).to(grid.dtype).unsqueeze(-1)
    sum_ref = (grid * m_ref.to(grid.dtype).unsqueeze(-1)).sum(dim=1)
    c_ref = torch.where(cnt_ref > 0, sum_ref / cnt_ref.clamp_min(1.0), c_full_mean)

    last_idx = torch.where(causal_mask, cyc_idx - 1, -1).argmax(dim=1).clamp_min(0)
    c_end = grid.gather(1, last_idx.view(B, 1, 1).expand(B, 1, D)).squeeze(1)

    rk = torch.cumsum(causal_mask.to(torch.long), dim=1) - 1
    half_pt = (causal_mask.sum(dim=1, keepdim=True) + 1) // 2
    m_first = causal_mask & (rk < half_pt)
    m_second = causal_mask & (rk >= half_pt)
    c_h1 = (grid * m_first.to(grid.dtype).unsqueeze(-1)).sum(dim=1) / m_first.sum(dim=1).clamp_min(1).to(grid.dtype).unsqueeze(-1)
    c_h2 = (grid * m_second.to(grid.dtype).unsqueeze(-1)).sum(dim=1) / m_second.sum(dim=1).clamp_min(1).to(grid.dtype).unsqueeze(-1)
    has_both = (m_first.any(dim=1) & m_second.any(dim=1)).to(grid.dtype).unsqueeze(-1)
    c_half_diff = (c_h2 - c_h1) * has_both
    return c_ref, c_end, c_full_mean, c_half_diff


def _compute_cyc_lat_4stat(
    model: nn.Module,
    r_feats: torch.Tensor,
    r_flags: torch.Tensor,
    act_b: torch.Tensor,
    act_c: torch.Tensor,
    B: int,
    S_max: int,
    causal_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cyc_lat = model.cyc_fuse(torch.cat([r_feats, r_flags], dim=-1))
    grid = torch.zeros((B, S_max, D_CYC_OUT), dtype=cyc_lat.dtype, device=r_feats.device)
    grid[act_b, act_c] = cyc_lat
    return _compute_4stat_on_grid(grid, causal_mask)


def _all_condition_names() -> List[str]:
    names = ["orig", "perm_chg"]
    for reg in ("R2", "R1"):
        for op in (
            "restore_full",
            "restore_ref_only",
            "restore_delta_only",
            "corrupt_full",
            "corrupt_ref_only",
            "corrupt_delta_only",
        ):
            names.append(f"{op}_{reg}")
    return names


def _eval_ref_delta_pair(
    model: nn.Module,
    sp_orig_dev: Dict[str, torch.Tensor],
    sp_pert_dev: Dict[str, torch.Tensor],
    macro_dev: torch.Tensor,
    stats_dev: Dict[str, torch.Tensor],
    M_B3_dev: torch.Tensor,
    device: torch.device,
    *,
    run_assertions: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, np.ndarray]], Dict[str, Any]]:
    """Run all 14 patching conditions in ONE synchronized pass per (S, chunk).

    Returns:
      preds: dict[cond_name] -> [N, 4, MAX_TARGET_LEN] float32 delta predictions
      norms: dict[reg] -> dict of [N, 4] arrays:
             ref_diff_l2, delta_diff_l2, orig_ref_l2, orig_delta_l2
      assert_stats: max diffs for Stage 0 assertions (populated if run_assertions=True)
    """
    model.eval()
    n = sp_orig_dev["x9"].shape[0]
    conds = _all_condition_names()
    preds = {k: np.zeros((n, len(PREFIX_GRID), MAX_TARGET_LEN), dtype=np.float32) for k in conds}
    norms: Dict[str, Dict[str, np.ndarray]] = {
        reg: {
            "ref_diff_l2": np.zeros((n, len(PREFIX_GRID)), dtype=np.float64),
            "delta_diff_l2": np.zeros((n, len(PREFIX_GRID)), dtype=np.float64),
            "orig_ref_l2": np.zeros((n, len(PREFIX_GRID)), dtype=np.float64),
            "orig_delta_l2": np.zeros((n, len(PREFIX_GRID)), dtype=np.float64),
        }
        for reg in ("R2", "R1")
    }

    assert_stats: Dict[str, Any] = {
        "max_flag_diff": 0.0,
        "cnt_ref_zero_samples": 0,
        "total_cell_prefix_samples": 0,
        "by_region": {
            reg: {
                "max_identity_recomp_diff": 0.0,
                "max_r_space_ref_restore_diff": 0.0,
                "max_r_space_half_diff_invariance_err": 0.0,
                "max_r_space_end_minus_ref_invariance_err": 0.0,
                "max_r_space_delta_restore_half_diff_err": 0.0,
                "post_cycfuse_c_half_diff_max_abs_diff": 0.0,
                "post_cycfuse_c_half_diff_l2_rel_sum": 0.0,
                "post_cycfuse_batches": 0,
            }
            for reg in ("R2", "R1")
        },
    }

    chunk_ev = 64
    with torch.no_grad():
        for si_i, S in enumerate(PREFIX_GRID):
            for st_i in range(0, n, chunk_ev):
                ed_i = min(n, st_i + chunk_ev)
                B_c = ed_i - st_i
                ci = torch.arange(st_i, ed_i, dtype=torch.long, device=device)
                si_v = torch.full((B_c,), si_i, dtype=torch.long, device=device)
                s_len = torch.full((B_c,), S, dtype=torch.long, device=device)

                bt_o = _build_batch_tensors(sp_orig_dev, macro_dev, stats_dev, ci, si_v, S)
                bt_p = _build_batch_tensors(sp_pert_dev, macro_dev, stats_dev, ci, si_v, S)

                cyc_idx = torch.arange(1, S + 1, device=device).unsqueeze(0)
                causal_m = bt_o["cyc_valid"] & (cyc_idx <= s_len.view(B_c, 1))
                act_b, act_c = torch.nonzero(causal_m, as_tuple=True)

                st_act = bt_o["step_id"][act_b, act_c]
                max_nv = int((st_act < 3).sum(dim=1).max().item())
                L_trim = min(int(st_act.shape[1]), max(64, ((max_nv + 63) // 64) * 64))

                _, rf_o, fl_o = model.encode_cycles_packed(
                    bt_o["pt_in"][act_b, act_c, :L_trim],
                    bt_o["dt_sec"][act_b, act_c, :L_trim],
                    st_act[:, :L_trim],
                    bt_o["z_raw"][act_b, act_c, :L_trim],
                )
                _, rf_p, fl_p = model.encode_cycles_packed(
                    bt_p["pt_in"][act_b, act_c, :L_trim],
                    bt_p["dt_sec"][act_b, act_c, :L_trim],
                    bt_p["step_id"][act_b, act_c, :L_trim],
                    bt_p["z_raw"][act_b, act_c, :L_trim],
                )

                if run_assertions:
                    assert_stats["max_flag_diff"] = max(
                        assert_stats["max_flag_diff"],
                        float((fl_o - fl_p).abs().max().item()),
                    )
                    m_ref_chk = causal_m & (cyc_idx <= 3)
                    assert_stats["cnt_ref_zero_samples"] += int((m_ref_chk.sum(dim=1) == 0).sum().item())
                    assert_stats["total_cell_prefix_samples"] += B_c

                # Run orig and perm_chg baselines
                for k_base, rf_b, fl_b in (("orig", rf_o, fl_o), ("perm_chg", rf_p, fl_p)):
                    kn = _forward_from_readout(model, rf_b, fl_b, act_b, act_c, B_c, S, causal_m, bt_o["x_macro"])
                    preds[k_base][st_i:ed_i, si_i, :] = (kn @ M_B3_dev).cpu().numpy().astype(np.float32)

                if run_assertions:
                    _, _, _, c_hd_perm = _compute_cyc_lat_4stat(model, rf_p, fl_p, act_b, act_c, B_c, S, causal_m)

                # Per-region r_ref / delta_r split
                for reg in ("R2", "R1"):
                    sl = REGION_SLICES[reg]
                    r_o_act = rf_o[:, sl]  # [N_act, 64]
                    r_p_act = rf_p[:, sl]  # [N_act, 64]

                    r_o_grid = torch.zeros((B_c, S, 64), dtype=rf_o.dtype, device=device)
                    r_p_grid = torch.zeros((B_c, S, 64), dtype=rf_p.dtype, device=device)
                    r_o_grid[act_b, act_c] = r_o_act
                    r_p_grid[act_b, act_c] = r_p_act

                    r_o_ref, r_o_end, _, r_o_hd = _compute_4stat_on_grid(r_o_grid, causal_m)
                    r_p_ref, r_p_end, _, r_p_hd = _compute_4stat_on_grid(r_p_grid, causal_m)

                    r_o_ref_act = r_o_ref[act_b]
                    r_p_ref_act = r_p_ref[act_b]
                    d_o_act = r_o_act - r_o_ref_act
                    d_p_act = r_p_act - r_p_ref_act

                    r_orig_recomp = r_o_ref_act + d_o_act
                    r_orig_ref_perm_delta = r_o_ref_act + d_p_act
                    r_perm_ref_orig_delta = r_p_ref_act + d_o_act

                    # Lightweight perturbation norm diagnostics
                    ref_diff_l2 = torch.linalg.norm(r_p_ref - r_o_ref, dim=-1)  # [B_c]
                    orig_ref_l2 = torch.linalg.norm(r_o_ref, dim=-1)            # [B_c]

                    d_diff_grid = torch.zeros((B_c, S), dtype=rf_o.dtype, device=device)
                    d_orig_grid = torch.zeros((B_c, S), dtype=rf_o.dtype, device=device)
                    d_diff_grid[act_b, act_c] = torch.linalg.norm(d_p_act - d_o_act, dim=-1)
                    d_orig_grid[act_b, act_c] = torch.linalg.norm(d_o_act, dim=-1)
                    cnt_v = causal_m.sum(dim=1).clamp_min(1).to(rf_o.dtype)
                    delta_diff_l2 = d_diff_grid.sum(dim=1) / cnt_v
                    orig_delta_l2 = d_orig_grid.sum(dim=1) / cnt_v

                    norms[reg]["ref_diff_l2"][st_i:ed_i, si_i] = ref_diff_l2.cpu().numpy().astype(np.float64)
                    norms[reg]["delta_diff_l2"][st_i:ed_i, si_i] = delta_diff_l2.cpu().numpy().astype(np.float64)
                    norms[reg]["orig_ref_l2"][st_i:ed_i, si_i] = orig_ref_l2.cpu().numpy().astype(np.float64)
                    norms[reg]["orig_delta_l2"][st_i:ed_i, si_i] = orig_delta_l2.cpu().numpy().astype(np.float64)

                    if run_assertions:
                        st_reg = assert_stats["by_region"][reg]
                        st_reg["max_identity_recomp_diff"] = max(
                            st_reg["max_identity_recomp_diff"],
                            float((r_orig_recomp - r_o_act).abs().max().item()),
                        )
                        # Check r-space 4-stat invariants for restore_ref_only (r_orig_ref + delta_r_perm)
                        r_rr_grid = torch.zeros((B_c, S, 64), dtype=rf_o.dtype, device=device)
                        r_rr_grid[act_b, act_c] = r_orig_ref_perm_delta
                        rr_ref, rr_end, _, rr_hd = _compute_4stat_on_grid(r_rr_grid, causal_m)
                        st_reg["max_r_space_ref_restore_diff"] = max(
                            st_reg["max_r_space_ref_restore_diff"],
                            float((rr_ref - r_o_ref).abs().max().item()),
                        )
                        st_reg["max_r_space_half_diff_invariance_err"] = max(
                            st_reg["max_r_space_half_diff_invariance_err"],
                            float((rr_hd - r_p_hd).abs().max().item()),
                        )
                        st_reg["max_r_space_end_minus_ref_invariance_err"] = max(
                            st_reg["max_r_space_end_minus_ref_invariance_err"],
                            float(((rr_end - rr_ref) - (r_p_end - r_p_ref)).abs().max().item()),
                        )
                        # Symmetric check for restore_delta_only (r_perm_ref + delta_r_orig)
                        r_rd_grid = torch.zeros((B_c, S, 64), dtype=rf_o.dtype, device=device)
                        r_rd_grid[act_b, act_c] = r_perm_ref_orig_delta
                        _, _, _, rd_hd = _compute_4stat_on_grid(r_rd_grid, causal_m)
                        st_reg["max_r_space_delta_restore_half_diff_err"] = max(
                            st_reg["max_r_space_delta_restore_half_diff_err"],
                            float((rd_hd - r_o_hd).abs().max().item()),
                        )

                    # Build the 6 region-m patched tensors
                    rf_rest_full = rf_p.clone()
                    rf_rest_full[:, sl] = r_o_act

                    rf_rest_ref = rf_p.clone()
                    rf_rest_ref[:, sl] = r_orig_ref_perm_delta

                    rf_rest_delta = rf_p.clone()
                    rf_rest_delta[:, sl] = r_perm_ref_orig_delta

                    rf_corr_full = rf_o.clone()
                    rf_corr_full[:, sl] = r_p_act

                    rf_corr_ref = rf_o.clone()
                    rf_corr_ref[:, sl] = r_perm_ref_orig_delta

                    rf_corr_delta = rf_o.clone()
                    rf_corr_delta[:, sl] = r_orig_ref_perm_delta

                    if run_assertions:
                        st_reg = assert_stats["by_region"][reg]
                        _, _, _, c_hd_rr = _compute_cyc_lat_4stat(model, rf_rest_ref, fl_p, act_b, act_c, B_c, S, causal_m)
                        st_reg["post_cycfuse_c_half_diff_max_abs_diff"] = max(
                            st_reg["post_cycfuse_c_half_diff_max_abs_diff"],
                            float((c_hd_rr - c_hd_perm).abs().max().item()),
                        )
                        denom_l2 = torch.linalg.norm(c_hd_perm, dim=-1).clamp_min(1e-8)
                        rel_l2 = (torch.linalg.norm(c_hd_rr - c_hd_perm, dim=-1) / denom_l2).mean().item()
                        st_reg["post_cycfuse_c_half_diff_l2_rel_sum"] += float(rel_l2)
                        st_reg["post_cycfuse_batches"] += 1

                    for op, rf_use, fl_use in (
                        ("restore_full", rf_rest_full, fl_p),
                        ("restore_ref_only", rf_rest_ref, fl_p),
                        ("restore_delta_only", rf_rest_delta, fl_p),
                        ("corrupt_full", rf_corr_full, fl_o),
                        ("corrupt_ref_only", rf_corr_ref, fl_o),
                        ("corrupt_delta_only", rf_corr_delta, fl_o),
                    ):
                        kn = _forward_from_readout(model, rf_use, fl_use, act_b, act_c, B_c, S, causal_m, bt_o["x_macro"])
                        preds[f"{op}_{reg}"][st_i:ed_i, si_i, :] = (kn @ M_B3_dev).cpu().numpy().astype(np.float32)

    if run_assertions:
        for reg in ("R2", "R1"):
            st_reg = assert_stats["by_region"][reg]
            nb = max(int(st_reg.pop("post_cycfuse_batches")), 1)
            st_reg["post_cycfuse_c_half_diff_mean_rel_l2"] = round(st_reg.pop("post_cycfuse_c_half_diff_l2_rel_sum") / nb, 6)

    return preds, norms, assert_stats


def _eval_pooled_and_by_S(
    delta_pred: np.ndarray,
    va_sp: Dict[str, Any],
    anchor_va: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (pooled_cell_x1e6 [N], by_S_cell_x1e6 [4, N], by_S_valid [4, N])."""
    evals_by_S: Dict[int, Dict[str, Any]] = {}
    n = delta_pred.shape[0]
    by_S_cell = np.full((len(PREFIX_GRID), n), np.nan, dtype=np.float64)
    by_S_valid = np.zeros((len(PREFIX_GRID), n), dtype=bool)
    for si, S in enumerate(PREFIX_GRID):
        ev_s = evaluate_delta_at_S_exact(delta_pred[:, si, :], va_sp, anchor_va[:, si], S)
        evals_by_S[S] = ev_s
        by_S_cell[si] = np.asarray(ev_s["cell"]["eq_cell_chg_mse"], dtype=np.float64) * 1e6
        by_S_valid[si] = np.asarray(ev_s["cell"]["valid_chg"], dtype=bool)
    pooled = pool_multiprefix_exact(evals_by_S, va_sp)
    pooled_vec = np.asarray(pooled["cell"]["eq_cell_chg_mse"], dtype=np.float64) * 1e6
    return pooled_vec, by_S_cell, by_S_valid


def _safe_pct(num: float, den: float) -> Any:
    if abs(den) < 1e-6 or not (math.isfinite(num) and math.isfinite(den)):
        return ""
    return round(num / den * 100.0, 2)


def _summarize_split_row(
    mk: str,
    reg: str,
    scope: str,
    n_cells: int,
    s_label: str,
    vals_by_seed: Dict[str, np.ndarray],
    norm_vals: Dict[str, float],
) -> Dict[str, Any]:
    """Compute exact Direction A & Direction B split metrics from [5] per-seed MSE arrays (x1e-6)."""
    def _ms(k: str) -> Tuple[float, float]:
        arr = vals_by_seed[k]
        return float(np.mean(arr)), float(np.std(arr, ddof=1))

    o_m, o_sd = _ms("orig")
    p_m, p_sd = _ms("perm_chg")
    rf_m, rf_sd = _ms(f"restore_full_{reg}")
    rr_m, rr_sd = _ms(f"restore_ref_only_{reg}")
    rd_m, rd_sd = _ms(f"restore_delta_only_{reg}")
    cf_m, cf_sd = _ms(f"corrupt_full_{reg}")
    cr_m, cr_sd = _ms(f"corrupt_ref_only_{reg}")
    cd_m, cd_sd = _ms(f"corrupt_delta_only_{reg}")

    d_tot = p_m - o_m
    d_rest_full = p_m - rf_m
    d_rest_ref = p_m - rr_m
    d_rest_delta = p_m - rd_m

    rec_full_pct = _safe_pct(d_rest_full, d_tot)
    share_ref_pct = _safe_pct(d_rest_ref, d_rest_full)
    share_delta_pct = _safe_pct(d_rest_delta, d_rest_full)
    synergy_gap_pct = (
        round(100.0 - float(share_ref_pct) - float(share_delta_pct), 2)
        if (share_ref_pct != "" and share_delta_pct != "")
        else ""
    )

    d_corr_full = cf_m - o_m
    d_corr_ref = cr_m - o_m
    d_corr_delta = cd_m - o_m
    corr_share_ref_pct = _safe_pct(d_corr_ref, d_corr_full)
    corr_share_delta_pct = _safe_pct(d_corr_delta, d_corr_full)
    corr_synergy_gap_pct = (
        round(100.0 - float(corr_share_ref_pct) - float(corr_share_delta_pct), 2)
        if (corr_share_ref_pct != "" and corr_share_delta_pct != "")
        else ""
    )

    ref_d_l2 = norm_vals["ref_diff_l2"]
    del_d_l2 = norm_vals["delta_diff_l2"]
    orig_r_l2 = norm_vals["orig_ref_l2"]
    orig_d_l2 = norm_vals["orig_delta_l2"]

    return {
        "model": mk,
        "region": reg,
        "scope": scope,
        "S": s_label,
        "n_cells": int(n_cells),
        "orig_mean_x1e6": round(o_m, 2),
        "orig_sd_x1e6": round(o_sd, 2),
        "perm_chg_mean_x1e6": round(p_m, 2),
        "perm_chg_sd_x1e6": round(p_sd, 2),
        "delta_total_x1e6": round(d_tot, 2),
        # Direction A: Restore on perm_chg bg
        "restore_full_mean_x1e6": round(rf_m, 2),
        "restore_full_sd_x1e6": round(rf_sd, 2),
        "recovery_full_pct": rec_full_pct,
        "restore_ref_only_mean_x1e6": round(rr_m, 2),
        "restore_ref_only_sd_x1e6": round(rr_sd, 2),
        "restore_delta_only_mean_x1e6": round(rd_m, 2),
        "restore_delta_only_sd_x1e6": round(rd_sd, 2),
        "share_ref_pct": share_ref_pct,
        "share_delta_pct": share_delta_pct,
        "synergy_gap_pct": synergy_gap_pct,
        # Direction B: Corrupt on orig bg
        "corrupt_full_mean_x1e6": round(cf_m, 2),
        "corrupt_full_sd_x1e6": round(cf_sd, 2),
        "delta_corrupt_full_x1e6": round(d_corr_full, 2),
        "corrupt_ref_only_mean_x1e6": round(cr_m, 2),
        "corrupt_ref_only_sd_x1e6": round(cr_sd, 2),
        "delta_corrupt_ref_x1e6": round(d_corr_ref, 2),
        "corrupt_delta_only_mean_x1e6": round(cd_m, 2),
        "corrupt_delta_only_sd_x1e6": round(cd_sd, 2),
        "delta_corrupt_delta_x1e6": round(d_corr_delta, 2),
        "corrupt_share_ref_pct": corr_share_ref_pct,
        "corrupt_share_delta_pct": corr_share_delta_pct,
        "corrupt_synergy_gap_pct": corr_synergy_gap_pct,
        # Perturbation norm diagnostics
        "ref_diff_l2": round(ref_d_l2, 4),
        "delta_diff_l2": round(del_d_l2, 4),
        "ref_to_delta_pert_ratio": round(ref_d_l2 / max(del_d_l2, 1e-8), 4),
        "ref_rel_pert": round(ref_d_l2 / max(orig_r_l2, 1e-8), 4),
        "delta_rel_pert": round(del_d_l2 / max(orig_d_l2, 1e-8), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase Ref-Delta-Patch (Zero-Retrain r_ref / delta_r Split Patching)")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    ap.add_argument("--base-root", type=str, default="/data1/chen_home/phase6_ce_mamba")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--meta", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/phase3x_raw_meta_ir.pt")
    ap.add_argument("--temp", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/d3_causal_temp_notest.npz")
    ap.add_argument("--intramamba-npz", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/intramamba_cache_notest.npz")
    ap.add_argument(
        "--ref-probe-patch-csv",
        type=str,
        default="/data1/chen_home/phase6_ce_mamba/reports/phase_probe_patch/m1_activation_patching.csv",
    )
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_ref_delta_patch")
    args = ap.parse_args()

    t0_all = time.time()
    set_strict_fp32_determinism()
    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    print(f"[ENV] host={socket.gethostname()} | device={device} ({torch.cuda.get_device_name(device.index or 0)})", flush=True)

    base_root = Path(args.base_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = _load_common_data(args, device)
    va_sp = data["va_sp"]
    anchor_va = data["anchor_va"]
    ds_va = np.asarray(va_sp["dataset"], dtype=object)
    n_va = len(ds_va)

    valid_m = np.ones(n_va, dtype=bool)
    scope_defs: List[Tuple[str, np.ndarray]] = [
        ("ALL_7_DOMAINS", valid_m),
        ("STANFORD_2", ds_va == "Stanford_2"),
        ("ISU_ILCC", ds_va == "ISU_ILCC"),
        ("MATR", ds_va == "MATR"),
        ("NON_STANFORD_6", ds_va != "Stanford_2"),
        ("CALCE", ds_va == "CALCE"),
        ("HUST", ds_va == "HUST"),
        ("SNL", ds_va == "SNL"),
        ("Tongji", ds_va == "Tongji"),
    ]

    # Record checkpoint SHA256s
    ckpt_receipt: Dict[str, Dict[str, Any]] = {}
    for mk in ("A0", "A8"):
        ckpt_receipt[mk] = {}
        for sd in SEEDS_5:
            cp = _resolve_ckpt_path(base_root, mk, sd)
            ckpt_receipt[mk][f"s{sd}"] = {"ckpt_path": str(cp), "ckpt_sha256": _sha256_file(cp)}

    # Build perm_chg perturbed VAL_183 splits (exact match to phase_probe_patch)
    ev_cpu = data["cache"]["ev"]
    orig_dev = data["ev_dev"]
    pert_dev_map: Dict[int, Dict[str, torch.Tensor]] = {}
    for ps in PERM_SEEDS:
        sp_c = _build_perturbed_val_split(ev_cpu, "perm_chg", ps)
        pert_dev_map[ps] = {k: v.to(device) for k, v in sp_c.items()}

    conds = _all_condition_names()
    all_domain_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    prefix_rows: List[Dict[str, Any]] = []

    precheck_assertions: Dict[str, Any] = {}
    # Load reference phase_probe_patch m1 CSV for Stage 0 baseline verification
    ref_csv_path = Path(args.ref_probe_patch_csv)
    ref_lookup: Dict[Tuple[str, str], Dict[str, float]] = {}
    with ref_csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["pert_family"] == "perm_chg":
                ref_lookup[(row["model"], row["scope"])] = {
                    "orig": float(row["orig_mean_x1e6"]),
                    "perm_chg": float(row["pert_mean_x1e6"]),
                    "restore_full_R2": float(row["restore_r2_mean_x1e6"]),
                    "restore_full_R1": float(row["restore_r1_mean_x1e6"]),
                    "corrupt_full_R2": float(row["corrupt_r2_only_mean_x1e6"]),
                }

    baseline_parity_checks: Dict[str, Any] = {}

    for mk in ("A0", "A8"):
        print(f"\n=== Running Bidirectional r_ref / delta_r Split Patching: {mk} (5 seeds x 5 perm seeds) ===", flush=True)
        # pooled_mats[cond] = [5, N]
        pooled_mats = {c: np.zeros((len(SEEDS_5), n_va), dtype=np.float64) for c in conds}
        # byS_mats[cond] = [5, 4, N]
        byS_mats = {c: np.zeros((len(SEEDS_5), len(PREFIX_GRID), n_va), dtype=np.float64) for c in conds}
        byS_valid_ref: np.ndarray | None = None

        # norms_acc[reg][metric] = [5, N, 4]
        norm_keys = ("ref_diff_l2", "delta_diff_l2", "orig_ref_l2", "orig_delta_l2")
        norms_acc: Dict[str, Dict[str, np.ndarray]] = {
            reg: {nk: np.zeros((len(SEEDS_5), n_va, len(PREFIX_GRID)), dtype=np.float64) for nk in norm_keys}
            for reg in ("R2", "R1")
        }

        for sd_i, sd in enumerate(SEEDS_5):
            t_sd = time.time()
            model = _load_frozen_model(base_root, mk, sd, device)
            acc_pooled = {c: [] for c in conds}
            acc_byS = {c: [] for c in conds}
            acc_norms: Dict[str, Dict[str, List[np.ndarray]]] = {
                reg: {nk: [] for nk in norm_keys} for reg in ("R2", "R1")
            }

            for ps_i, ps in enumerate(PERM_SEEDS):
                do_assert = (mk == "A0" and sd_i == 0 and ps_i == 0) or (mk == "A8" and sd_i == 0 and ps_i == 0)
                p_dict, n_dict, a_stats = _eval_ref_delta_pair(
                    model,
                    orig_dev,
                    pert_dev_map[ps],
                    data["ev_macro_dev"],
                    data["stats_dev"],
                    data["M_B3_dev"],
                    device,
                    run_assertions=do_assert,
                )
                if do_assert:
                    # Hard assertions #2 & #3
                    assert a_stats["max_flag_diff"] == 0.0, f"r_flags changed under perm_chg: {a_stats['max_flag_diff']}"
                    for reg in ("R2", "R1"):
                        sr = a_stats["by_region"][reg]
                        assert sr["max_identity_recomp_diff"] < 1e-5, (
                            f"[{mk} {reg}] Identity recomposition failed: {sr['max_identity_recomp_diff']}"
                        )
                        assert sr["max_r_space_ref_restore_diff"] < 1e-5, (
                            f"[{mk} {reg}] r_ref restore failed: {sr['max_r_space_ref_restore_diff']}"
                        )
                        assert sr["max_r_space_half_diff_invariance_err"] < 1e-5, (
                            f"[{mk} {reg}] r-space half_diff invariance failed: {sr['max_r_space_half_diff_invariance_err']}"
                        )
                        assert sr["max_r_space_end_minus_ref_invariance_err"] < 1e-5, (
                            f"[{mk} {reg}] r-space (end-ref) invariance failed: {sr['max_r_space_end_minus_ref_invariance_err']}"
                        )
                        assert sr["max_r_space_delta_restore_half_diff_err"] < 1e-5, (
                            f"[{mk} {reg}] r-space delta_restore half_diff failed: {sr['max_r_space_delta_restore_half_diff_err']}"
                        )
                    precheck_assertions[mk] = a_stats
                    print(
                        f"  [ASSERT PASS {mk} s={sd} ps={ps}] flag_diff={a_stats['max_flag_diff']:.1e} | "
                        f"R2 id={a_stats['by_region']['R2']['max_identity_recomp_diff']:.2e}, "
                        f"r_hd_inv={a_stats['by_region']['R2']['max_r_space_half_diff_invariance_err']:.2e} "
                        f"(post-cyc_fuse rel_l2={a_stats['by_region']['R2']['post_cycfuse_c_half_diff_mean_rel_l2']:.4f}) | "
                        f"R1 id={a_stats['by_region']['R1']['max_identity_recomp_diff']:.2e}, "
                        f"r_hd_inv={a_stats['by_region']['R1']['max_r_space_half_diff_invariance_err']:.2e}",
                        flush=True,
                    )

                for c in conds:
                    pv, bsv, bsm = _eval_pooled_and_by_S(p_dict[c], va_sp, anchor_va)
                    acc_pooled[c].append(pv)
                    acc_byS[c].append(bsv)
                    if byS_valid_ref is None:
                        byS_valid_ref = bsm

                for reg in ("R2", "R1"):
                    for nk in norm_keys:
                        acc_norms[reg][nk].append(n_dict[reg][nk])

            for c in conds:
                pooled_mats[c][sd_i] = np.mean(np.stack(acc_pooled[c], axis=0), axis=0)
                byS_mats[c][sd_i] = np.mean(np.stack(acc_byS[c], axis=0), axis=0)
            for reg in ("R2", "R1"):
                for nk in norm_keys:
                    norms_acc[reg][nk][sd_i] = np.mean(np.stack(acc_norms[reg][nk], axis=0), axis=0)

            del model
            torch.cuda.empty_cache()
            print(f"  [{mk} seed={sd}] done in {time.time() - t_sd:.1f}s", flush=True)

        assert byS_valid_ref is not None

        # Stage 0 Assertion #1: Baseline reproduction vs phase_probe_patch (< 1e-2 x1e-6)
        max_base_err = 0.0
        base_detail: Dict[str, Any] = {}
        for sc_nm, sm in scope_defs:
            ref_vals = ref_lookup[(mk, sc_nm)]
            sc_errs = {}
            for k_chk, ref_v in ref_vals.items():
                cur_v = float(pooled_mats[k_chk][:, sm].mean(axis=1).mean())
                err = abs(cur_v - ref_v)
                max_base_err = max(max_base_err, err)
                sc_errs[k_chk] = {"ref": ref_v, "cur": round(cur_v, 4), "abs_err": round(err, 5)}
                assert err < 1e-2, f"Stage 0 Baseline parity failed [{mk} {sc_nm} {k_chk}]: cur={cur_v} vs ref={ref_v}"
            if sc_nm in KEY_SCOPES:
                base_detail[sc_nm] = sc_errs
        baseline_parity_checks[mk] = {
            "pass": True,
            "max_abs_err_x1e6": round(max_base_err, 5),
            "threshold_x1e6": 1e-2,
            "key_scopes": base_detail,
        }
        print(f"  [STAGE 0 BASELINE PARITY PASS {mk}] max_abs_err={max_base_err:.5f} x1e-6 (< 0.01)", flush=True)

        # Aggregate pooled (all S) rows for R2 and R1 across all 9 scopes
        for reg in ("R2", "R1"):
            for sc_nm, sm in scope_defs:
                vals_seed = {c: pooled_mats[c][:, sm].mean(axis=1) for c in conds}
                nv = {
                    nk: float(norms_acc[reg][nk][:, sm, :].mean())
                    for nk in norm_keys
                }
                row = _summarize_split_row(mk, reg, sc_nm, int(sm.sum()), "ALL", vals_seed, nv)
                all_domain_rows.append(row)
                if sc_nm in KEY_SCOPES:
                    summary_rows.append(row)

            # Print concise console table for key scopes
            print(f"\n  --- [{mk} | Region {reg}] Pooled (All S) Key Scopes ---", flush=True)
            for sc_nm in KEY_SCOPES:
                r = next(x for x in summary_rows if x["model"] == mk and x["region"] == reg and x["scope"] == sc_nm)
                print(
                    f"    {sc_nm:14s} | orig={r['orig_mean_x1e6']:6.1f} perm={r['perm_chg_mean_x1e6']:7.1f} | "
                    f"DirA Rec={str(r['recovery_full_pct']):>6s}% (Ref={str(r['share_ref_pct']):>6s}%, "
                    f"Delta={str(r['share_delta_pct']):>6s}%, Gap={str(r['synergy_gap_pct']):>6s}%) | "
                    f"DirB dFull={r['delta_corrupt_full_x1e6']:+7.1f} (dRef={r['delta_corrupt_ref_x1e6']:+7.1f} "
                    f"[{str(r['corrupt_share_ref_pct']):>6s}%], dDelta={r['delta_corrupt_delta_x1e6']:+7.1f} "
                    f"[{str(r['corrupt_share_delta_pct']):>6s}%]) | pert_ratio(ref/del)={r['ref_to_delta_pert_ratio']:.2f}",
                    flush=True,
                )

            # Aggregate per-prefix (S in {10, 25, 50, 100}) rows across all 9 scopes
            for si_i, S in enumerate(PREFIX_GRID):
                for sc_nm, sm in scope_defs:
                    sm_valid = sm & byS_valid_ref[si_i]
                    if not np.any(sm_valid):
                        continue
                    vals_seed = {c: byS_mats[c][:, si_i, sm_valid].mean(axis=1) for c in conds}
                    nv = {
                        nk: float(norms_acc[reg][nk][:, sm_valid, si_i].mean())
                        for nk in norm_keys
                    }
                    prefix_rows.append(_summarize_split_row(mk, reg, sc_nm, int(sm_valid.sum()), f"S={S}", vals_seed, nv))

    # Write precheck.json
    precheck_obj = {
        "phase": "Phase Ref-Delta-Patch (Stage 0 Precheck)",
        "test_accessed": False,
        "all_hard_assertions_passed": True,
        "assertion_1_baseline_parity": baseline_parity_checks,
        "assertion_2_and_3_identity_and_invariance": precheck_assertions,
        "notes": [
            "r_ref is computed identically to ElectroSSMLiteNet c_ref: mean over valid cycles c <= 3 (fallback to full mean if cnt_ref == 0).",
            "In r-space (input to cyc_fuse), restore_ref_only (r_orig_ref + delta_r_perm) has exact identity recomposition (<1e-5) and strictly invariant cross-cycle half-difference r_half_diff (<1e-5) and (r_end - r_ref) (<1e-5).",
            "After nonlinear cyc_fuse (Linear->LN->GELU->Linear->LN), a constant baseline shift in r_m induces a secondary nonlinear change in 96d c_half_diff, logged transparently as post_cycfuse_c_half_diff_mean_rel_l2.",
        ],
    }
    write_strict_json(out_dir / "precheck.json", precheck_obj)

    # Write CSVs
    _write_csv(out_dir / "ref_delta_summary.csv", summary_rows)
    _write_csv(out_dir / "ref_delta_per_domain.csv", all_domain_rows)
    _write_csv(out_dir / "ref_delta_per_prefix.csv", prefix_rows)

    # Write receipt JSON
    elapsed = time.time() - t0_all
    receipt = {
        "phase": "Phase Ref-Delta-Patch",
        "test_accessed": False,
        "zero_retraining": True,
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(device.index or 0),
        "elapsed_sec": round(elapsed, 2),
        "seeds": list(SEEDS_5),
        "perm_seeds": list(PERM_SEEDS),
        "ref_probe_patch_csv": str(ref_csv_path),
        "ref_probe_patch_csv_sha256": _sha256_file(ref_csv_path),
        "checkpoints": ckpt_receipt,
        "outputs": {
            "precheck_json": str(out_dir / "precheck.json"),
            "ref_delta_summary_csv": str(out_dir / "ref_delta_summary.csv"),
            "ref_delta_per_domain_csv": str(out_dir / "ref_delta_per_domain.csv"),
            "ref_delta_per_prefix_csv": str(out_dir / "ref_delta_per_prefix.csv"),
        },
        "output_sha256": {
            "precheck.json": _sha256_file(out_dir / "precheck.json"),
            "ref_delta_summary.csv": _sha256_file(out_dir / "ref_delta_summary.csv"),
            "ref_delta_per_domain.csv": _sha256_file(out_dir / "ref_delta_per_domain.csv"),
            "ref_delta_per_prefix.csv": _sha256_file(out_dir / "ref_delta_per_prefix.csv"),
        },
    }
    write_strict_json(out_dir / "ref_delta_receipt.json", receipt)
    print(f"\n[ALL DONE] Phase Ref-Delta-Patch finished in {elapsed:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()

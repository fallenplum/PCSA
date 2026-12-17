#!/usr/bin/env python3
"""Phase Probe-Patch: Zero-Retrain Activation Patching (M1) + Dual Linear Probe (M2) + EOL Fix (M3).

Strict Protocol & Redlines:
  - ZERO model training; strictly read-only frozen eval() + torch.no_grad() on certified 5-seed checkpoints.
  - Test_171 strictly sealed (test_accessed = False).
  - Module 1: Bidirectional Activation Patching on 5-seed A0 & A8 (perm_chg 5 perm seeds + rev_chg):
      orig, pert, patch_restore_r2, patch_restore_r1 (negative control), patch_corrupt_r2_only (pure causal injection).
  - Module 2: Dual Linear Probe on frozen r2 representations (r2_end, delta_r2, r2_4stat) of A0, G7, A8, M1 (5 seeds):
      Probe A (Degradation Utility): Ridge (GroupKFold alpha on Train_578) -> mean_future_soh_drop & log(eol_cycle).
      Probe B (Protocol/Domain Fingerprint): LogisticRegression -> 7-domain Acc/Macro-F1; Ridge -> static 13d protocol R^2.
  - Module 3: Fix stanford2_cell_synergy_fixed.csv using authentic eol_cycle_number & right_censored (assert eol > 0).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import math
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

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
    resolve_and_verify_device,
    set_strict_fp32_determinism,
    write_strict_json,
)
from scripts.phase_arch_attribution_final.run_arch_attribution_final import _seed_cell_matrix
from scripts.phase_core_ablation_ii.run_core_ablation_ii import SEEDS_5, _eval_single_seed
from scripts.phase_electrossm_lite.electrossm_lite_models import D_MACRO_LITE
from scripts.phase_electrossm_lite.run_electrossm_lite import _load_common_data, _sha256_file
from scripts.phase_intramamba.intramamba_models import D_CYC_OUT
from scripts.phase_intramamba.run_phase_intramamba import _build_batch_tensors
from scripts.phase_q1.run_phase_q1 import _write_csv
from scripts.phase_synergy_autopsy.run_synergy_autopsy import (
    PERM_SEEDS,
    _build_perturbed_val_split,
    _load_frozen_model,
    _resolve_ckpt_path,
    _resolve_pred_path,
)

RIDGE_ALPHAS: Tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3)
LOGREG_CS: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)


def _forward_from_readout(
    model: nn.Module,
    r_feats: torch.Tensor,      # [N_act, 256]
    r_flags: torch.Tensor,      # [N_act, 4]
    act_b: torch.Tensor,
    act_c: torch.Tensor,
    B: int,
    S_max: int,
    causal_mask: torch.Tensor,  # [B, S_max]
    x_macro: torch.Tensor,      # [B, 39]
) -> torch.Tensor:
    """Run exact downstream head from (r_feats, r_flags) -> 36 B3 knots."""
    cyc_lat = model.cyc_fuse(torch.cat([r_feats, r_flags], dim=-1))
    grid = torch.zeros((B, S_max, D_CYC_OUT), dtype=cyc_lat.dtype, device=r_feats.device)
    grid[act_b, act_c] = cyc_lat

    cyc_idx = torch.arange(1, S_max + 1, device=r_feats.device).unsqueeze(0)
    cm_f = causal_mask.to(cyc_lat.dtype).unsqueeze(-1)
    cnt_tot = causal_mask.sum(dim=1).clamp_min(1).to(cyc_lat.dtype).unsqueeze(-1)
    c_full_mean = (grid * cm_f).sum(dim=1) / cnt_tot

    m_ref = causal_mask & (cyc_idx <= 3)
    cnt_ref = m_ref.sum(dim=1).to(cyc_lat.dtype).unsqueeze(-1)
    sum_ref = (grid * m_ref.to(cyc_lat.dtype).unsqueeze(-1)).sum(dim=1)
    c_ref = torch.where(cnt_ref > 0, sum_ref / cnt_ref.clamp_min(1.0), c_full_mean)

    last_idx = torch.where(causal_mask, cyc_idx - 1, -1).argmax(dim=1).clamp_min(0)
    c_end = grid.gather(1, last_idx.view(B, 1, 1).expand(B, 1, D_CYC_OUT)).squeeze(1)

    rk = torch.cumsum(causal_mask.to(torch.long), dim=1) - 1
    half_pt = (causal_mask.sum(dim=1, keepdim=True) + 1) // 2
    m_first = causal_mask & (rk < half_pt)
    m_second = causal_mask & (rk >= half_pt)
    c_h1 = (grid * m_first.to(cyc_lat.dtype).unsqueeze(-1)).sum(dim=1) / m_first.sum(dim=1).clamp_min(1).to(cyc_lat.dtype).unsqueeze(-1)
    c_h2 = (grid * m_second.to(cyc_lat.dtype).unsqueeze(-1)).sum(dim=1) / m_second.sum(dim=1).clamp_min(1).to(cyc_lat.dtype).unsqueeze(-1)
    has_both = (m_first.any(dim=1) & m_second.any(dim=1)).to(cyc_lat.dtype).unsqueeze(-1)
    c_half_diff = (c_h2 - c_h1) * has_both

    h_mac = model.macro_enc(x_macro[:, :D_MACRO_LITE])
    h_fin = model.agg_proj(torch.cat([c_ref, c_end, c_full_mean, c_half_diff, h_mac], dim=-1))
    return model.b3_head(h_fin)


def _eval_patching_pair(
    model: nn.Module,
    sp_orig_dev: Dict[str, torch.Tensor],
    sp_pert_dev: Dict[str, torch.Tensor],
    macro_dev: torch.Tensor,
    stats_dev: Dict[str, torch.Tensor],
    M_B3_dev: torch.Tensor,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Run all 5 patching conditions in ONE synchronized pass per (S, chunk) -> dict of [N, 4, 5000] delta preds."""
    model.eval()
    n = sp_orig_dev["x9"].shape[0]
    conds = ("orig", "pert", "patch_restore_r2", "patch_restore_r1", "patch_corrupt_r2_only")
    preds = {k: np.zeros((n, len(PREFIX_GRID), MAX_TARGET_LEN), dtype=np.float32) for k in conds}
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

                rf_rest_r2 = rf_p.clone()
                rf_rest_r2[:, 64:128] = rf_o[:, 64:128]

                rf_rest_r1 = rf_p.clone()
                rf_rest_r1[:, 0:64] = rf_o[:, 0:64]

                rf_corr_r2 = rf_o.clone()
                rf_corr_r2[:, 64:128] = rf_p[:, 64:128]

                for k, rf_use, fl_use in [
                    ("orig", rf_o, fl_o),
                    ("pert", rf_p, fl_p),
                    ("patch_restore_r2", rf_rest_r2, fl_p),
                    ("patch_restore_r1", rf_rest_r1, fl_p),
                    ("patch_corrupt_r2_only", rf_corr_r2, fl_o),
                ]:
                    kn = _forward_from_readout(model, rf_use, fl_use, act_b, act_c, B_c, S, causal_m, bt_o["x_macro"])
                    preds[k][st_i:ed_i, si_i, :] = (kn @ M_B3_dev).cpu().numpy().astype(np.float32)

    return preds


def _extract_r2_views(
    model: nn.Module,
    sp_dev: Dict[str, torch.Tensor],
    macro_dev: torch.Tensor,
    stats_dev: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Extract frozen r2 features across all (cell, S in {10,25,50,100}) -> [N*4, D] arrays."""
    model.eval()
    n = sp_dev["x9"].shape[0]
    ci_all = torch.arange(n, dtype=torch.long, device=device)
    si_100 = torch.full((n,), 3, dtype=torch.long, device=device)
    bt = _build_batch_tensors(sp_dev, macro_dev, stats_dev, ci_all, si_100, PREFIX_LEN)
    cv_t = bt["cyc_valid"]  # [N, 100]
    act_b, act_c = torch.nonzero(cv_t, as_tuple=True)
    n_act = int(act_b.numel())

    r2_chunks = []
    with torch.no_grad():
        for st_i in range(0, n_act, 512):
            ed_i = min(n_act, st_i + 512)
            ab, ac = act_b[st_i:ed_i], act_c[st_i:ed_i]
            _, rf, _ = model.encode_cycles_packed(
                bt["pt_in"][ab, ac],
                bt["dt_sec"][ab, ac],
                bt["step_id"][ab, ac],
                bt["z_raw"][ab, ac],
            )
            r2_chunks.append(rf[:, 64:128].cpu().numpy().astype(np.float32))
    r2_act = np.concatenate(r2_chunks, axis=0)
    r2_grid = np.zeros((n, PREFIX_LEN, 64), dtype=np.float32)
    r2_grid[act_b.cpu().numpy(), act_c.cpu().numpy()] = r2_act
    cv_np = cv_t.cpu().numpy().astype(bool)

    r2_end_rows, delta_r2_rows, r2_4stat_rows = [], [], []
    for i in range(n):
        for S in PREFIX_GRID:
            cm = cv_np[i, :S]
            vc = np.nonzero(cm)[0]
            assert len(vc) > 0, f"Empty valid cycles for cell {i} S={S}"
            g = r2_grid[i, vc]  # [n_v, 64]
            c_mean = g.mean(axis=0)
            ref_m = vc < 3
            c_ref = g[ref_m].mean(axis=0) if ref_m.any() else c_mean
            c_end = g[-1]
            half_pt = (len(vc) + 1) // 2
            if half_pt > 0 and half_pt < len(vc):
                c_diff = g[half_pt:].mean(axis=0) - g[:half_pt].mean(axis=0)
            else:
                c_diff = np.zeros(64, dtype=np.float32)
            r2_end_rows.append(c_end)
            delta_r2_rows.append(c_end - c_ref)
            r2_4stat_rows.append(np.concatenate([c_ref, c_end, c_mean, c_diff], axis=0))

    return {
        "r2_end": np.stack(r2_end_rows, axis=0),
        "delta_r2": np.stack(delta_r2_rows, axis=0),
        "r2_4stat": np.stack(r2_4stat_rows, axis=0),
    }


def _fit_eval_ridge_groupcv(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
) -> Tuple[float, float, float, float]:
    """Fit StandardScaler + Ridge strictly on Train via GroupKFold alpha selection; return (R2, Spearman, RMSE, best_alpha)."""
    uniq_g = np.unique(groups_tr)
    n_splits = min(5, len(uniq_g))
    best_alpha = 1.0
    if n_splits >= 2:
        gkf = GroupKFold(n_splits=n_splits)
        best_mse = float("inf")
        for alpha in RIDGE_ALPHAS:
            fold_mses = []
            for ti, vi in gkf.split(X_tr, y_tr, groups_tr):
                sc = StandardScaler()
                Xt = sc.fit_transform(X_tr[ti])
                Xv = sc.transform(X_tr[vi])
                reg = Ridge(alpha=alpha)
                reg.fit(Xt, y_tr[ti])
                pred = reg.predict(Xv)
                fold_mses.append(float(np.mean((pred - y_tr[vi]) ** 2)))
            m_mse = float(np.mean(fold_mses))
            if m_mse < best_mse:
                best_mse = m_mse
                best_alpha = float(alpha)

    sc = StandardScaler()
    Xt_all = sc.fit_transform(X_tr)
    Xv_all = sc.transform(X_va)
    reg = Ridge(alpha=best_alpha)
    reg.fit(Xt_all, y_tr)
    pred_va = reg.predict(Xv_all)

    r2 = float(r2_score(y_va, pred_va))
    rmse = float(np.sqrt(np.mean((pred_va - y_va) ** 2)))
    rho = float(spearmanr(y_va, pred_va).statistic)
    if not np.isfinite(rho):
        rho = 0.0
    return r2, rho, rmse, best_alpha


def _fit_eval_logreg_groupcv(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
) -> Tuple[float, float, float]:
    """Fit StandardScaler + L2 LogisticRegression strictly on Train via GroupKFold C selection; return (Acc%, MacroF1%, best_C)."""
    uniq_g = np.unique(groups_tr)
    n_splits = min(5, len(uniq_g))
    best_c = 1.0
    if n_splits >= 2:
        gkf = GroupKFold(n_splits=n_splits)
        best_f1 = -1.0
        for c_val in LOGREG_CS:
            fold_f1s = []
            for ti, vi in gkf.split(X_tr, y_tr, groups_tr):
                if len(np.unique(y_tr[ti])) < 2:
                    continue
                sc = StandardScaler()
                Xt = sc.fit_transform(X_tr[ti])
                Xv = sc.transform(X_tr[vi])
                clf = LogisticRegression(C=c_val, max_iter=1000, random_state=42)
                clf.fit(Xt, y_tr[ti])
                pred = clf.predict(Xv)
                fold_f1s.append(float(f1_score(y_tr[vi], pred, average="macro", zero_division=0)))
            if fold_f1s and float(np.mean(fold_f1s)) > best_f1:
                best_f1 = float(np.mean(fold_f1s))
                best_c = float(c_val)

    sc = StandardScaler()
    Xt_all = sc.fit_transform(X_tr)
    Xv_all = sc.transform(X_va)
    clf = LogisticRegression(C=best_c, max_iter=1000, random_state=42)
    clf.fit(Xt_all, y_tr)
    pred_va = clf.predict(Xv_all)
    acc = float(accuracy_score(y_va, pred_va)) * 100.0
    mf1 = float(f1_score(y_va, pred_va, average="macro", zero_division=0)) * 100.0
    return acc, mf1, best_c


def _fit_eval_multidim_ridge_r2(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    groups_tr: np.ndarray,
    X_va: np.ndarray,
    Y_va: np.ndarray,
) -> Tuple[float, int]:
    """Fit per-dim StandardScaler + Ridge (GroupKFold alpha on Train) on all non-constant dims; return (mean R2, n_active_dims)."""
    r2s = []
    for d in range(Y_tr.shape[1]):
        if float(np.std(Y_tr[:, d])) < 1e-4 or float(np.std(Y_va[:, d])) < 1e-4:
            continue
        r2_d, _, _, _ = _fit_eval_ridge_groupcv(X_tr, Y_tr[:, d], groups_tr, X_va, Y_va[:, d])
        r2s.append(r2_d)
    if not r2s:
        return float("nan"), 0
    return float(np.mean(r2s)), int(len(r2s))


def _compute_mean_future_soh_drop(sp: Dict[str, Any], anchor: np.ndarray) -> np.ndarray:
    """Compute [N*4] mean_future_soh_drop = mean_{t > S, valid}(a_S - SOH_target[t]) for every (cell, S)."""
    soh = sp["soh_target"].numpy().astype(np.float64)
    lv = sp["soh_label_valid"].numpy().astype(bool)
    n = soh.shape[0]
    vals = []
    for i in range(n):
        for si, S in enumerate(PREFIX_GRID):
            m = lv[i, S:]
            assert m.any(), f"No future valid SOH for cell {i} S={S}"
            drop = float(np.mean(anchor[i, si] - soh[i, S:][m]))
            vals.append(drop)
    return np.asarray(vals, dtype=np.float64)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase Probe-Patch (Zero-Retrain M1 + M2 + M3)")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    ap.add_argument("--base-root", type=str, default="/data1/chen_home/phase6_ce_mamba")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--meta", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/phase3x_raw_meta_ir.pt")
    ap.add_argument("--temp", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/d3_causal_temp_notest.npz")
    ap.add_argument("--intramamba-npz", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/intramamba_cache_notest.npz")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_probe_patch")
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
    tr_sp, va_sp = data["tr_sp"], data["va_sp"]
    anchor_tr, anchor_va, va_tag = data["anchor_tr"], data["anchor_va"], data["va_tag"]
    ds_tr = np.asarray(tr_sp["dataset"], dtype=object)
    ds_va = np.asarray(va_sp["dataset"], dtype=object)
    ac_tr = tr_sp["aging_condition_id"].numpy()
    ac_va = va_sp["aging_condition_id"].numpy()
    val_domains = sorted(set(str(d) for d in ds_va))

    ckpt_receipt: Dict[str, Dict[str, Any]] = {}
    for mk in ("A0", "G7", "A8", "M1"):
        ckpt_receipt[mk] = {}
        for sd in SEEDS_5:
            cp = _resolve_ckpt_path(base_root, mk, sd)
            ckpt_receipt[mk][f"s{sd}"] = {"ckpt_path": str(cp), "ckpt_sha256": _sha256_file(cp)}

    # =========================================================================
    # MODULE 1: Bidirectional Activation Patching on 5-seed A0 & A8
    # =========================================================================
    print("\n=== MODULE 1: Bidirectional Activation Patching (A0 & A8, 5 seeds) ===", flush=True)
    ev_cpu = data["cache"]["ev"]
    orig_dev = data["ev_dev"]
    pert_dev_map: Dict[Tuple[str, int], Dict[str, torch.Tensor]] = {}
    pert_families: List[Tuple[str, Tuple[int, ...]]] = [("perm_chg", PERM_SEEDS), ("rev_chg", (0,))]
    for fam, p_seeds in pert_families:
        for ps in p_seeds:
            sp_c = _build_perturbed_val_split(ev_cpu, fam, ps)
            pert_dev_map[(fam, ps)] = {k: v.to(device) for k, v in sp_c.items()}

    n_va = len(ds_va)
    valid_m = np.ones(n_va, dtype=bool)
    scope_defs_m1 = [
        ("ALL_7_DOMAINS", valid_m),
        ("STANFORD_2", ds_va == "Stanford_2"),
        ("MATR", ds_va == "MATR"),
        ("ISU_ILCC", ds_va == "ISU_ILCC"),
        ("NON_STANFORD_6", ds_va != "Stanford_2"),
        ("CALCE", ds_va == "CALCE"),
        ("HUST", ds_va == "HUST"),
        ("SNL", ds_va == "SNL"),
        ("Tongji", ds_va == "Tongji"),
    ]
    patch_conds = ("orig", "pert", "patch_restore_r2", "patch_restore_r1", "patch_corrupt_r2_only")
    m1_rows: List[Dict[str, Any]] = []

    for mk in ("A0", "A8"):
        # mats[fam][cond] = [5, 183] cell MSE in x1e-6
        mats_m1: Dict[str, Dict[str, np.ndarray]] = {
            fam: {c: np.zeros((len(SEEDS_5), n_va), dtype=np.float64) for c in patch_conds}
            for fam, _ in pert_families
        }
        for sd_i, sd in enumerate(SEEDS_5):
            model = _load_frozen_model(base_root, mk, sd, device)
            saved_p = np.load(_resolve_pred_path(base_root, out_dir, mk, sd, va_tag), allow_pickle=False)["delta_pred"].astype(np.float32)

            for fam, p_seeds in pert_families:
                acc_vecs = {c: [] for c in patch_conds}
                for ps in p_seeds:
                    p_dict = _eval_patching_pair(
                        model, orig_dev, pert_dev_map[(fam, ps)], data["ev_macro_dev"], data["stats_dev"], data["M_B3_dev"], device
                    )
                    if fam == "rev_chg" and ps == 0:
                        diff_saved = float(np.max(np.abs(p_dict["orig"] - saved_p)))
                        assert diff_saved < 1e-4, f"Patching orig parity failed on {mk} s={sd}: {diff_saved}"
                    for c in patch_conds:
                        ev_c = _eval_single_seed(p_dict[c], va_sp, anchor_va)
                        acc_vecs[c].append(np.asarray(ev_c["cell_vec"], dtype=np.float64) * 1e6)
                for c in patch_conds:
                    mats_m1[fam][c][sd_i] = np.mean(np.stack(acc_vecs[c], axis=0), axis=0)
            del model
            torch.cuda.empty_cache()

        for fam, _ in pert_families:
            for sc_nm, sm in scope_defs_m1:
                o_s = mats_m1[fam]["orig"][:, sm].mean(axis=1)
                p_s = mats_m1[fam]["pert"][:, sm].mean(axis=1)
                r2_s = mats_m1[fam]["patch_restore_r2"][:, sm].mean(axis=1)
                r1_s = mats_m1[fam]["patch_restore_r1"][:, sm].mean(axis=1)
                inj_s = mats_m1[fam]["patch_corrupt_r2_only"][:, sm].mean(axis=1)

                o_m, p_m, r2_m, r1_m, inj_m = float(o_s.mean()), float(p_s.mean()), float(r2_s.mean()), float(r1_s.mean()), float(inj_s.mean())
                d_tot = p_m - o_m
                rec_r2 = ((p_m - r2_m) / d_tot * 100.0) if abs(d_tot) > 1e-6 else float("nan")
                rec_r1 = ((p_m - r1_m) / d_tot * 100.0) if abs(d_tot) > 1e-6 else float("nan")
                d_inj = inj_m - o_m
                inj_ratio = (d_inj / d_tot * 100.0) if abs(d_tot) > 1e-6 else float("nan")

                m1_rows.append({
                    "model": mk,
                    "pert_family": fam,
                    "scope": sc_nm,
                    "n_cells": int(sm.sum()),
                    "orig_mean_x1e6": round(o_m, 2),
                    "orig_sd_x1e6": round(float(np.std(o_s, ddof=1)), 2),
                    "pert_mean_x1e6": round(p_m, 2),
                    "pert_sd_x1e6": round(float(np.std(p_s, ddof=1)), 2),
                    "delta_total_x1e6": round(d_tot, 2),
                    "restore_r2_mean_x1e6": round(r2_m, 2),
                    "restore_r2_sd_x1e6": round(float(np.std(r2_s, ddof=1)), 2),
                    "recovery_r2_pct": round(rec_r2, 2) if np.isfinite(rec_r2) else "",
                    "restore_r1_mean_x1e6": round(r1_m, 2),
                    "restore_r1_sd_x1e6": round(float(np.std(r1_s, ddof=1)), 2),
                    "recovery_r1_pct": round(rec_r1, 2) if np.isfinite(rec_r1) else "",
                    "corrupt_r2_only_mean_x1e6": round(inj_m, 2),
                    "corrupt_r2_only_sd_x1e6": round(float(np.std(inj_s, ddof=1)), 2),
                    "delta_inject_r2_x1e6": round(d_inj, 2),
                    "inject_vs_total_pct": round(inj_ratio, 2) if np.isfinite(inj_ratio) else "",
                })
            # Print key headline
            for sc_nm in ("ALL_7_DOMAINS", "STANFORD_2", "MATR", "ISU_ILCC", "NON_STANFORD_6"):
                r = next(x for x in m1_rows if x["model"] == mk and x["pert_family"] == fam and x["scope"] == sc_nm)
                print(
                    f"  [M1 {mk} {fam:8s} {sc_nm:14s}] orig={r['orig_mean_x1e6']:6.1f} | pert={r['pert_mean_x1e6']:7.1f} (Δ={r['delta_total_x1e6']:+7.1f}) | "
                    f"Rec_r2={r['recovery_r2_pct']:6.1f}% vs Rec_r1={r['recovery_r1_pct']:6.1f}% | Inj_r2={r['delta_inject_r2_x1e6']:+7.1f}",
                    flush=True,
                )

    _write_csv(out_dir / "m1_activation_patching.csv", m1_rows)

    # =========================================================================
    # MODULE 2: Dual Linear Probe on Frozen r2 Latents (A0, G7, A8, M1 x 5 seeds)
    # =========================================================================
    print("\n=== MODULE 2: Dual Linear Probe (Probe A Degradation vs Probe B Domain/Protocol) ===", flush=True)
    y_drop_tr = _compute_mean_future_soh_drop(tr_sp, anchor_tr)  # [578*4]
    y_drop_va = _compute_mean_future_soh_drop(va_sp, anchor_va)  # [183*4]

    eol_tr_cell = tr_sp["eol_cycle_number"].numpy().astype(np.int64)
    rc_tr_cell = tr_sp["right_censored"].numpy().astype(bool)
    eol_va_cell = va_sp["eol_cycle_number"].numpy().astype(np.int64)
    rc_va_cell = va_sp["right_censored"].numpy().astype(bool)

    assert bool((eol_tr_cell[~rc_tr_cell] > 0).all()), "Non-censored Train cell has eol <= 0!"
    assert bool((eol_va_cell[~rc_va_cell] > 0).all()), "Non-censored VAL cell has eol <= 0!"

    # Expand cell-level metadata to (cell, S) rows [N*4]
    ds_tr_exp = np.repeat(ds_tr, len(PREFIX_GRID))
    ds_va_exp = np.repeat(ds_va, len(PREFIX_GRID))
    ac_tr_exp = np.repeat(ac_tr, len(PREFIX_GRID))
    ac_va_exp = np.repeat(ac_va, len(PREFIX_GRID))
    eol_tr_exp = np.repeat(eol_tr_cell, len(PREFIX_GRID))
    rc_tr_exp = np.repeat(rc_tr_cell, len(PREFIX_GRID))
    eol_va_exp = np.repeat(eol_va_cell, len(PREFIX_GRID))
    rc_va_exp = np.repeat(rc_va_cell, len(PREFIX_GRID))

    # Original 13d static condition features (same across prefixes S, extracted from standardized macro[:, :, :13])
    static_tr_exp = data["tr_macro_dev"][:, :, :13].cpu().numpy().reshape(-1, 13).astype(np.float64)
    static_va_exp = data["ev_macro_dev"][:, :, :13].cpu().numpy().reshape(-1, 13).astype(np.float64)

    # 7-domain integer labels on common domains
    dom_to_id = {d: i for i, d in enumerate(val_domains)}
    tr_common_exp = np.isin(ds_tr_exp, val_domains)
    y_dom_tr = np.array([dom_to_id[str(d)] for d in ds_tr_exp[tr_common_exp]], dtype=np.int64)
    y_dom_va = np.array([dom_to_id[str(d)] for d in ds_va_exp], dtype=np.int64)

    probe_scopes = [
        ("GLOBAL", np.ones(len(ds_tr_exp), dtype=bool), np.ones(len(ds_va_exp), dtype=bool)),
        ("STANFORD_2", ds_tr_exp == "Stanford_2", ds_va_exp == "Stanford_2"),
        ("MATR", ds_tr_exp == "MATR", ds_va_exp == "MATR"),
        ("ISU_ILCC", ds_tr_exp == "ISU_ILCC", ds_va_exp == "ISU_ILCC"),
        ("NON_STANFORD_6", tr_common_exp & (ds_tr_exp != "Stanford_2"), ds_va_exp != "Stanford_2"),
    ]

    # Collect per-seed metrics then aggregate 5-seed Mean +/- SD
    m2_acc: Dict[Tuple[str, str, str, str, str], Dict[str, Any]] = {}

    def _rec(probe_type: str, target: str, scope: str, model: str, feat: str, metrics: Dict[str, float], meta: Dict[str, Any]) -> None:
        key = (probe_type, target, scope, model, feat)
        slot = m2_acc.setdefault(key, {"meta": meta, "vals": {k: [] for k in metrics}})
        for k, v in metrics.items():
            slot["vals"][k].append(v)

    for mk in ("A0", "G7", "A8", "M1"):
        for sd in SEEDS_5:
            model = _load_frozen_model(base_root, mk, sd, device)
            tr_views = _extract_r2_views(model, data["tr_dev"], data["tr_macro_dev"], data["stats_dev"], device)
            va_views = _extract_r2_views(model, data["ev_dev"], data["ev_macro_dev"], data["stats_dev"], device)
            del model
            torch.cuda.empty_cache()

            for feat in ("r2_end", "delta_r2", "r2_4stat"):
                X_tr_all, X_va_all = tr_views[feat], va_views[feat]

                # --- Probe A1 (mean_future_soh_drop) & A2 (log_eol_cycle) ---
                for sc_nm, m_tr, m_va in probe_scopes:
                    n_tr_c = int(m_tr.sum() // len(PREFIX_GRID))
                    n_va_c = int(m_va.sum() // len(PREFIX_GRID))
                    r2, rho, rmse, _ = _fit_eval_ridge_groupcv(
                        X_tr_all[m_tr], y_drop_tr[m_tr], ac_tr_exp[m_tr], X_va_all[m_va], y_drop_va[m_va]
                    )
                    _rec("ProbeA_Deg", "A1_mean_future_soh_drop", sc_nm, mk, feat,
                         {"r2": r2, "spearman": rho, "rmse": rmse},
                         {"n_tr_cells": n_tr_c, "n_va_cells": n_va_c, "n_active_dims": 1})

                    # A2: non-censored log(eol_cycle)
                    m_tr_nc = m_tr & (~rc_tr_exp) & (eol_tr_exp > 0)
                    m_va_nc = m_va & (~rc_va_exp) & (eol_va_exp > 0)
                    n_tr_nc = int(m_tr_nc.sum() // len(PREFIX_GRID))
                    n_va_nc = int(m_va_nc.sum() // len(PREFIX_GRID))
                    if n_tr_nc >= 10 and n_va_nc >= 5:
                        r2_e, rho_e, rmse_e, _ = _fit_eval_ridge_groupcv(
                            X_tr_all[m_tr_nc], np.log(eol_tr_exp[m_tr_nc].astype(np.float64)),
                            ac_tr_exp[m_tr_nc], X_va_all[m_va_nc], np.log(eol_va_exp[m_va_nc].astype(np.float64))
                        )
                        _rec("ProbeA_Deg", "A2_log_eol_cycle", sc_nm, mk, feat,
                             {"r2": r2_e, "spearman": rho_e, "rmse": rmse_e},
                             {"n_tr_cells": n_tr_nc, "n_va_cells": n_va_nc, "n_active_dims": 1})

                # --- Probe B1 (7-Domain Classification: Train common 7 domains -> VAL_183) ---
                acc, mf1, _ = _fit_eval_logreg_groupcv(
                    X_tr_all[tr_common_exp], y_dom_tr, ac_tr_exp[tr_common_exp], X_va_all, y_dom_va
                )
                _rec("ProbeB_Proto", "B1_domain_7cls", "GLOBAL_7DOM", mk, feat,
                     {"acc_pct": acc, "macro_f1_pct": mf1},
                     {"n_tr_cells": int(tr_common_exp.sum() // len(PREFIX_GRID)), "n_va_cells": n_va, "n_active_dims": 7})

                # --- Probe B2 (Static 13d Protocol Decoding: Global & Within-Domain) ---
                for sc_nm, m_tr, m_va in probe_scopes:
                    n_tr_c = int(m_tr.sum() // len(PREFIX_GRID))
                    n_va_c = int(m_va.sum() // len(PREFIX_GRID))
                    mean_r2_s, n_act_d = _fit_eval_multidim_ridge_r2(
                        X_tr_all[m_tr], static_tr_exp[m_tr], ac_tr_exp[m_tr], X_va_all[m_va], static_va_exp[m_va]
                    )
                    if n_act_d > 0 and np.isfinite(mean_r2_s):
                        _rec("ProbeB_Proto", "B2_static_13d_protocol", sc_nm, mk, feat,
                             {"r2": mean_r2_s},
                             {"n_tr_cells": n_tr_c, "n_va_cells": n_va_c, "n_active_dims": n_act_d})
        print(f"  [M2 PROBE DONE] Finished 5 seeds for {mk}", flush=True)

    m2_rows: List[Dict[str, Any]] = []
    for (pt, tgt, sc_nm, mk, feat), slot in sorted(m2_acc.items()):
        v = slot["vals"]
        meta = slot["meta"]
        row: Dict[str, Any] = {
            "probe_type": pt,
            "target": tgt,
            "scope": sc_nm,
            "model": mk,
            "feature": feat,
            "n_tr_cells": meta["n_tr_cells"],
            "n_va_cells": meta["n_va_cells"],
            "n_active_dims": meta["n_active_dims"],
            "r2_mean": round(float(np.mean(v["r2"])), 4) if "r2" in v else "",
            "r2_sd": round(float(np.std(v["r2"], ddof=1)), 4) if "r2" in v else "",
            "spearman_mean": round(float(np.mean(v["spearman"])), 4) if "spearman" in v else "",
            "spearman_sd": round(float(np.std(v["spearman"], ddof=1)), 4) if "spearman" in v else "",
            "rmse_mean": round(float(np.mean(v["rmse"])), 5) if "rmse" in v else "",
            "rmse_sd": round(float(np.std(v["rmse"], ddof=1)), 5) if "rmse" in v else "",
            "acc_mean_pct": round(float(np.mean(v["acc_pct"])), 2) if "acc_pct" in v else "",
            "acc_sd_pct": round(float(np.std(v["acc_pct"], ddof=1)), 2) if "acc_pct" in v else "",
            "macro_f1_mean_pct": round(float(np.mean(v["macro_f1_pct"])), 2) if "macro_f1_pct" in v else "",
            "macro_f1_sd_pct": round(float(np.std(v["macro_f1_pct"], ddof=1)), 2) if "macro_f1_pct" in v else "",
        }
        m2_rows.append(row)

    _write_csv(out_dir / "m2_dual_linear_probe.csv", m2_rows)

    # Print Probe A vs Probe B headline comparison on Stanford_2 vs ISU_ILCC
    print("\n--- Probe A (A1_mean_future_soh_drop) vs Probe B (B2_static_13d_protocol) Headline (A0 vs G7) ---", flush=True)
    for sc in ("GLOBAL", "STANFORD_2", "MATR", "ISU_ILCC"):
        for feat in ("r2_end", "delta_r2", "r2_4stat"):
            pa_a0 = next((r for r in m2_rows if r["target"] == "A1_mean_future_soh_drop" and r["scope"] == sc and r["model"] == "A0" and r["feature"] == feat), None)
            pa_g7 = next((r for r in m2_rows if r["target"] == "A1_mean_future_soh_drop" and r["scope"] == sc and r["model"] == "G7" and r["feature"] == feat), None)
            pb_a0 = next((r for r in m2_rows if r["target"] == "B2_static_13d_protocol" and r["scope"] == sc and r["model"] == "A0" and r["feature"] == feat), None)
            pb_g7 = next((r for r in m2_rows if r["target"] == "B2_static_13d_protocol" and r["scope"] == sc and r["model"] == "G7" and r["feature"] == feat), None)
            if pa_a0 and pa_g7:
                b_str = f" | B2_R2 A0={pb_a0['r2_mean']:+.3f} vs G7={pb_g7['r2_mean']:+.3f} (d={pb_a0['n_active_dims']})" if (pb_a0 and pb_g7) else ""
                print(
                    f"  {sc:10s} {feat:8s} | A1_R2 A0={pa_a0['r2_mean']:+.4f} vs G7={pa_g7['r2_mean']:+.4f} | "
                    f"rho A0={pa_a0['spearman_mean']:+.4f} vs G7={pa_g7['spearman_mean']:+.4f}{b_str}",
                    flush=True,
                )

    # =========================================================================
    # MODULE 3: Fixed Stanford_2 41-Cell Synergy Table with Authentic EOL & Right-Censored Flag
    # =========================================================================
    print("\n=== MODULE 3: Fixing Stanford_2 41-Cell Synergy Table (Authentic eol_cycle_number) ===", flush=True)
    sa_runs = base_root / "runs/phase_synergy_autopsy"
    m3_models = ("A0", "G2", "G7", "P0_3_MLP_MeanPool", "P0_2_NoChgEnd", "P0_4_MLP_NoChgEnd")
    mats_m3: Dict[str, np.ndarray] = {}
    for mk in m3_models:
        ev_s = {}
        for sd in SEEDS_5:
            p = _resolve_pred_path(base_root, sa_runs, mk, sd, va_tag)
            arr = np.load(p, allow_pickle=False)["delta_pred"].astype(np.float32)
            ev_s[sd] = _eval_single_seed(arr, va_sp, anchor_va)
        mats_m3[mk] = _seed_cell_matrix(ev_s, SEEDS_5)[0] * 1e6

    st2_idx = np.nonzero(ds_va == "Stanford_2")[0]
    st2_rows: List[Dict[str, Any]] = []
    for ci_i in st2_idx:
        eol_c = int(eol_va_cell[ci_i])
        rc_c = bool(rc_va_cell[ci_i])
        if not rc_c:
            assert eol_c > 0, f"Non-censored Stanford_2 cell {ci_i} has eol_cycle <= 0: {eol_c}"
        a0_v = float(mats_m3["A0"][:, ci_i].mean())
        g2_v = float(mats_m3["G2"][:, ci_i].mean())
        g7_v = float(mats_m3["G7"][:, ci_i].mean())
        p3_v = float(mats_m3["P0_3_MLP_MeanPool"][:, ci_i].mean())
        p2_v = float(mats_m3["P0_2_NoChgEnd"][:, ci_i].mean())
        p4_v = float(mats_m3["P0_4_MLP_NoChgEnd"][:, ci_i].mean())
        dm = g2_v - a0_v
        dp = p3_v - g7_v
        st2_rows.append({
            "cell_idx": int(ci_i),
            "file_name": str(va_sp["file_name"][ci_i]),
            "aging_condition_id": int(ac_va[ci_i]),
            "eol_cycle": eol_c,
            "right_censored": rc_c,
            "A0_x1e6": round(a0_v, 2),
            "G2_x1e6": round(g2_v, 2),
            "G7_x1e6": round(g7_v, 2),
            "P0_3_x1e6": round(p3_v, 2),
            "Delta_Mamba_x1e6": round(dm, 2),
            "Delta_MLP_x1e6": round(dp, 2),
            "I_syn_cell_x1e6": round(dm - dp, 2),
            "I_r2_cell_x1e6": round((p2_v - a0_v) - (p4_v - g7_v), 2),
        })
    st2_rows.sort(key=lambda r: r["I_syn_cell_x1e6"], reverse=True)
    _write_csv(out_dir / "stanford2_cell_synergy_fixed.csv", st2_rows)
    eols_st2 = [r["eol_cycle"] for r in st2_rows]
    print(f"  [M3 FIXED PASS] Stanford_2 41 cells: eol_cycle range=[{min(eols_st2)}, {max(eols_st2)}], right_censored={sum(r['right_censored'] for r in st2_rows)}/41", flush=True)

    write_strict_json(out_dir / "probe_patch_receipt.json", {
        "phase": "Phase Probe-Patch (Zero-Retrain Activation Patching + Dual Linear Probe + EOL Fix)",
        "zero_retraining": True,
        "test_accessed": False,
        "seeds_5": list(SEEDS_5),
        "perm_seeds_5": list(PERM_SEEDS),
        "ridge_alphas": list(RIDGE_ALPHAS),
        "logreg_cs": list(LOGREG_CS),
        "train_ordered_id_sha256": data["tr_sha"],
        "val_ordered_id_sha256": data["va_sha"],
        "frozen_checkpoints_sha256": ckpt_receipt,
        "m3_eol_fix_check": {
            "source_fields": ["eol_cycle_number", "right_censored"],
            "stanford2_n_cells": len(st2_rows),
            "stanford2_eol_min": int(min(eols_st2)),
            "stanford2_eol_max": int(max(eols_st2)),
            "stanford2_right_censored_count": int(sum(r["right_censored"] for r in st2_rows)),
            "non_censored_eol_gt_zero": True,
        },
        "output_csv_sha256": {
            fn: _sha256_file(out_dir / fn)
            for fn in ("m1_activation_patching.csv", "m2_dual_linear_probe.csv", "stanford2_cell_synergy_fixed.csv")
        },
        "elapsed_sec": round(time.time() - t0_all, 2),
    })
    print(f"[PROBE_PATCH_ALL_DONE] Total elapsed={time.time()-t0_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()

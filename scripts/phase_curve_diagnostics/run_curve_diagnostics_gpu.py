#!/usr/bin/env python3
"""Phase Curve-Diagnostics (Server GPU Read-Only Execution — ZERO Retraining, ZERO Test_171 Access).

Modules:
  - Module 1 (m1_train_val_gap.csv):
      Frozen eval() + torch.no_grad() inference on Train_578 (and exact parity check on VAL_183)
      across 5 seeds {7, 42, 123, 2024, 3407} for A0 (Mamba2), G7 (Pointwise MLP), G2, G3, A8.
      Reports Train MSE, Val MSE, Val - Train, Val / Train across ALL-7 common domains,
      NON_STANFORD_6, and each of the 7 individual domains + fixed-60-epoch training log audit.
  - Module 2 (m2_early_deg_stratification.csv):
      Strictly causal early observed degradation |SOH(c_last<=S) - SOH(c_first<=S)| tertiles
      (Weak / Medium / Strong) under pooled VAL_183, NON_STANFORD_6, per-prefix, and within-domain.
      Compares A0, G7, G2, G3 with 5-seed mean/SD, per-seed win rate, and 10,000-resample
      Fixed-Seed & Matched Seed x Cluster Paired Bootstrap 95% CI.
  - Module 3 Data Pack (m3_cell_pathology_manifest.csv + val_curves_pack.npz):
      Exports all 183 validation cells' ground-truth SOH trajectories, anchors, early degradation,
      and 5-seed predicted SOH trajectories for A0, G7, G2, G3 for 300-DPI bucket visualization.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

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
from scripts.phase_arch_attribution.arch_attribution_models import ArchAttributionNet
from scripts.phase_arch_attribution_final.run_arch_attribution_final import (
    SEEDS_2,
    _paired_bootstrap_dual_mode,
    _seed_cell_matrix,
)
from scripts.phase_core_ablation_ii.core_ablation_ii_models import build_ca2_model
from scripts.phase_core_ablation_ii.run_core_ablation_ii import SEEDS_5, _eval_single_seed
from scripts.phase_electrossm_lite.electrossm_lite_models import ElectroSSMLiteNet
from scripts.phase_electrossm_lite.run_electrossm_lite import (
    BOOT_SEED,
    N_BOOT,
    _load_common_data,
    _sha256_file,
)
from scripts.phase_intramamba.run_phase_intramamba import _build_batch_tensors
from scripts.phase_q1.run_phase_q1 import _write_csv

DIAG_MODELS: Tuple[str, ...] = ("A0", "G7", "G2", "G3", "A8")
PLOT_MODELS: Tuple[str, ...] = ("A0", "G7", "G2", "G3")


def _resolve_paths(base_root: Path, model_key: str, seed: int, va_tag: str) -> Tuple[Path, Path, Path]:
    """Return (ckpt_path, val_pred_path, train_log_path) for read-only loading."""
    if model_key == "A0":
        if seed in SEEDS_2:
            d = base_root / "runs/phase_electrossm_lite"
            return d / f"ElectroSSM-Lite_s{seed}_ckpt.pt", d / f"ElectroSSM-Lite_s{seed}_val_{va_tag}.npz", d / f"ElectroSSM-Lite_s{seed}_train_log.json"
        d = base_root / "runs/phase_core_ablation_ii"
        return d / f"A0_s{seed}_ckpt.pt", d / f"A0_s{seed}_val_{va_tag}.npz", d / f"A0_s{seed}_train_log.json"
    if model_key == "A8":
        d = base_root / ("runs/phase_core_ablation_ii" if seed in SEEDS_2 else "runs/phase_core_ablation_iii")
        return d / f"A8_s{seed}_ckpt.pt", d / f"A8_s{seed}_val_{va_tag}.npz", d / f"A8_s{seed}_train_log.json"
    if model_key in ("G2", "G3", "G7"):
        d = base_root / ("runs/phase_arch_attribution" if seed in SEEDS_2 else "runs/phase_arch_attribution_final")
        return d / f"{model_key}_s{seed}_ckpt.pt", d / f"{model_key}_s{seed}_val_{va_tag}.npz", d / f"{model_key}_s{seed}_train_log.json"
    raise ValueError(model_key)


def _load_frozen_model(model_key: str, ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt.get("test_accessed") is False
    if model_key == "A0":
        m = ElectroSSMLiteNet("ElectroSSM-Lite")
    elif model_key == "A8":
        m = build_ca2_model("A8", 42, torch.device("cpu"))
    elif model_key in ("G2", "G3", "G7"):
        m = ArchAttributionNet(model_key)
    else:
        raise ValueError(model_key)
    m.load_state_dict(ckpt["state_dict"], strict=True)
    m = m.to(device)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _frozen_predict_split(
    model: torch.nn.Module,
    sp_dev: Dict[str, torch.Tensor],
    macro_dev: torch.Tensor,
    stats_dev: Dict[str, torch.Tensor],
    M_B3_dev: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """Strictly eval() + torch.no_grad() frozen inference returning delta_pred [N, 4, 5000]."""
    model.eval()
    n = sp_dev["x9"].shape[0]
    deltas = np.zeros((n, len(PREFIX_GRID), MAX_TARGET_LEN), dtype=np.float32)
    chunk = 64
    with torch.no_grad():
        for si_i, S in enumerate(PREFIX_GRID):
            for st_i in range(0, n, chunk):
                ed_i = min(n, st_i + chunk)
                ci = torch.arange(st_i, ed_i, dtype=torch.long, device=device)
                si_v = torch.full((ed_i - st_i,), si_i, dtype=torch.long, device=device)
                s_len = torch.full((ed_i - st_i,), S, dtype=torch.long, device=device)
                bt = _build_batch_tensors(sp_dev, macro_dev, stats_dev, ci, si_v, S)
                kn, _ = model.forward_b3_knots(
                    bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"],
                    bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_len,
                )
                deltas[st_i:ed_i, si_i, :] = (kn @ M_B3_dev).cpu().numpy().astype(np.float32)
    return deltas


def _compute_causal_early_deg(va_sp: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal observed early degradation magnitude |SOH(c_last<=S) - SOH(c_first<=S)|
    AND signed drop (SOH(c_first<=S) - SOH(c_last<=S)) for each (cell, S in {10,25,50,100}).
    Uses ONLY valid observations with cycle_number <= S (ZERO future info!).
    """
    y_all = va_sp["soh_target"].numpy().astype(np.float64)        # [183, 5000]
    lv_all = va_sp["soh_label_valid"].numpy().astype(bool)        # [183, 5000]
    n = y_all.shape[0]
    abs_deg = np.full((n, len(PREFIX_GRID)), np.nan, dtype=np.float64)
    signed_drop = np.full((n, len(PREFIX_GRID)), np.nan, dtype=np.float64)
    for i in range(n):
        for si, S in enumerate(PREFIX_GRID):
            vc = np.nonzero(lv_all[i, :S])[0]  # 0-based indices strictly < S (cycle <= S)
            if len(vc) >= 2:
                y0 = float(y_all[i, vc[0]])
                yS = float(y_all[i, vc[-1]])
                signed_drop[i, si] = y0 - yS
                abs_deg[i, si] = abs(yS - y0)
            elif len(vc) == 1:
                signed_drop[i, si] = 0.0
                abs_deg[i, si] = 0.0
            else:
                signed_drop[i, si] = 0.0
                abs_deg[i, si] = 0.0
    return abs_deg, signed_drop


def _assign_tertiles(vals: np.ndarray) -> np.ndarray:
    """Assign 0=Weak, 1=Medium, 2=Strong tertiles by exact rank order (equal-sized thirds)."""
    n = len(vals)
    order = np.argsort(vals, kind="mergesort")
    labels = np.zeros(n, dtype=np.int64)
    t1 = n // 3
    t2 = (2 * n) // 3
    labels[order[:t1]] = 0
    labels[order[t1:t2]] = 1
    labels[order[t2:]] = 2
    return labels


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase Curve-Diagnostics (Zero-Retrain Frozen GPU + Stratification)")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    ap.add_argument("--base-root", type=str, default="/data1/chen_home/phase6_ce_mamba")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--meta", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/phase3x_raw_meta_ir.pt")
    ap.add_argument("--temp", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/d3_causal_temp_notest.npz")
    ap.add_argument("--intramamba-npz", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/intramamba_cache_notest.npz")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_curve_diagnostics")
    ap.add_argument("--pack-out", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_curve_diagnostics/val_curves_pack.npz")
    args = ap.parse_args()

    t0 = time.perf_counter()
    set_strict_fp32_determinism()
    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    data = _load_common_data(args, device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pack_path = Path(args.pack_out)
    pack_path.parent.mkdir(parents=True, exist_ok=True)
    base_root = Path(args.base_root)

    tr_sp, va_sp = data["tr_sp"], data["va_sp"]
    anchor_tr, anchor_va, va_tag = data["anchor_tr"], data["anchor_va"], data["va_tag"]
    tr_ds = np.asarray(list(tr_sp["dataset"]))
    va_ds = np.asarray(list(va_sp["dataset"]))
    ac_va = va_sp["aging_condition_id"].numpy()
    val_domains = sorted(set(va_ds.tolist()))  # 7 common domains

    # =========================================================================
    # MODULE 1: Frozen Train_578 vs VAL_183 Generalization Gap Audit
    # =========================================================================
    print("\n=== MODULE 1: Frozen Train_578 vs VAL_183 Inference (25 Checkpoints, ZERO Weight Updates) ===", flush=True)
    tr_mats: Dict[str, np.ndarray] = {}
    va_mats: Dict[str, np.ndarray] = {}
    va_by_S_mats: Dict[str, Dict[int, np.ndarray]] = {}  # model -> S -> [5, 183]
    val_deltas_plot: Dict[str, np.ndarray] = {}          # model -> [5, 183, 4, max_h_save]
    ckpt_receipts: Dict[str, Any] = {}
    train_log_summary: Dict[str, Any] = {}

    va_eol = va_sp["eol_cycle_number"].numpy().astype(np.int64)
    max_h_save = int(min(MAX_TARGET_LEN, int(va_eol.max()) + 50))  # covers 100% of true curves compactly

    tr_valid_m = None
    va_valid_m = None

    for mk in DIAG_MODELS:
        tr_ev_s: Dict[int, Dict[str, Any]] = {}
        va_ev_s: Dict[int, Dict[str, Any]] = {}
        ckpt_receipts[mk] = {}
        train_log_summary[mk] = {}
        va_by_S_mats[mk] = {S: np.zeros((len(SEEDS_5), len(va_sp["file_name"])), dtype=np.float64) for S in PREFIX_GRID}
        if mk in PLOT_MODELS:
            val_deltas_plot[mk] = np.zeros((len(SEEDS_5), len(va_sp["file_name"]), len(PREFIX_GRID), max_h_save), dtype=np.float32)

        for idx_s, sd in enumerate(SEEDS_5):
            ckpt_p, pred_p, log_p = _resolve_paths(base_root, mk, sd, va_tag)
            assert ckpt_p.exists() and pred_p.exists(), f"Missing {mk} s={sd}: {ckpt_p} / {pred_p}"

            model = _load_frozen_model(mk, ckpt_p, device)
            # 1) Frozen inference on VAL_183 and assert parity vs saved .npz
            d_va_re = _frozen_predict_split(model, data["ev_dev"], data["ev_macro_dev"], data["stats_dev"], data["M_B3_dev"], device)
            d_va_saved = np.load(pred_p, allow_pickle=False)["delta_pred"].astype(np.float32)
            max_va_diff = float(np.max(np.abs(d_va_re - d_va_saved)))
            assert max_va_diff < 1e-4, f"{mk} s={sd} frozen VAL mismatch: {max_va_diff}"

            # 2) Frozen inference on Train_578 (ZERO updates!)
            d_tr = _frozen_predict_split(model, data["tr_dev"], data["tr_macro_dev"], data["stats_dev"], data["M_B3_dev"], device)

            # Evaluate both splits with identical certified evaluator
            tr_ev_s[sd] = _eval_single_seed(d_tr, tr_sp, anchor_tr)
            va_ev_s[sd] = _eval_single_seed(d_va_saved, va_sp, anchor_va)

            # Per-prefix exact per-cell eq_cell_chg_mse on VAL_183 (for Module 2 stratification!)
            from scripts.phase4_1.part1_feature_attribution import evaluate_delta_at_S_exact
            for si_i, S in enumerate(PREFIX_GRID):
                ev_S = evaluate_delta_at_S_exact(d_va_saved[:, si_i, :], va_sp, anchor_va[:, si_i], S)
                va_by_S_mats[mk][S][idx_s] = np.asarray(ev_S["cell"]["eq_cell_chg_mse"], dtype=np.float64)

            if mk in PLOT_MODELS:
                val_deltas_plot[mk][idx_s] = d_va_saved[:, :, :max_h_save]

            ckpt_receipts[mk][f"s{sd}"] = {
                "ckpt_path": str(ckpt_p),
                "ckpt_sha256": _sha256_file(ckpt_p),
                "val_pred_path": str(pred_p),
                "val_pred_sha256": _sha256_file(pred_p),
                "frozen_val_parity_max_diff": max_va_diff,
            }
            if log_p.exists():
                lg = json.loads(log_p.read_text(encoding="utf-8"))
                e_logs = lg.get("epoch_logs", [])
                train_log_summary[mk][f"s{sd}"] = {
                    "fixed_eval_epoch": int(lg.get("epochs") or 60),
                    "early_stopping_used": False,
                    "n_logged_checkpoints": len(e_logs),
                    "ep60_last_soh_loss": e_logs[-1].get("last_soh_loss") if e_logs else None,
                    "ep60_train_v_rmse_mv": e_logs[-1].get("train_v_rmse_mv") if e_logs else None,
                    "ep60_val_v_rmse_mv": e_logs[-1].get("val_v_rmse_mv") if e_logs else None,
                }

            del model
            torch.cuda.empty_cache()

        tr_m, tvm = _seed_cell_matrix(tr_ev_s, SEEDS_5)
        va_m, vvm = _seed_cell_matrix(va_ev_s, SEEDS_5)
        tr_mats[mk] = tr_m
        va_mats[mk] = va_m
        tr_valid_m = tvm if tr_valid_m is None else (tr_valid_m & tvm)
        va_valid_m = vvm if va_valid_m is None else (va_valid_m & vvm)
        print(
            f"  [{mk:3s}] Train_578(all10)={tr_m[:, tvm].mean()*1e6:6.2f} | "
            f"Train_7common={tr_m[:, tvm & np.isin(tr_ds, val_domains)].mean()*1e6:6.2f} | "
            f"VAL_183={va_m[:, vvm].mean()*1e6:6.2f} (x1e-6)",
            flush=True,
        )

    assert tr_valid_m is not None and va_valid_m is not None

    # Build m1_train_val_gap.csv
    m1_rows: List[Dict[str, Any]] = []
    tr_7common_m = tr_valid_m & np.isin(tr_ds, val_domains)
    tr_ns6_m = tr_valid_m & np.isin(tr_ds, [d for d in val_domains if d != "Stanford_2"])
    va_ns6_m = va_valid_m & (va_ds != "Stanford_2")

    scopes_m1: List[Tuple[str, np.ndarray, np.ndarray]] = [
        ("ALL_7_COMMON_DOMAINS", tr_7common_m, va_valid_m),
        ("ALL_10_TRAIN_VS_VAL7", tr_valid_m, va_valid_m),
        ("NON_STANFORD_6", tr_ns6_m, va_ns6_m),
    ] + [(d, tr_valid_m & (tr_ds == d), va_valid_m & (va_ds == d)) for d in val_domains]

    for sc_nm, tm, vm in scopes_m1:
        for mk in DIAG_MODELS:
            tr_s = tr_mats[mk][:, tm].mean(axis=1) * 1e6
            va_s = va_mats[mk][:, vm].mean(axis=1) * 1e6
            tr_mean = float(tr_s.mean())
            va_mean = float(va_s.mean())
            gap = va_mean - tr_mean
            ratio = va_mean / max(tr_mean, 1e-9)
            m1_rows.append({
                "scope": sc_nm,
                "n_train_cells": int(tm.sum()),
                "n_val_cells": int(vm.sum()),
                "model": mk,
                "train_mse_x1e6": round(tr_mean, 2),
                "train_sd_x1e6": round(float(np.std(tr_s, ddof=1)), 2),
                "val_mse_x1e6": round(va_mean, 2),
                "val_sd_x1e6": round(float(np.std(va_s, ddof=1)), 2),
                "gap_val_minus_train_x1e6": round(gap, 2),
                "ratio_val_over_train": round(ratio, 3),
                "fixed_eval_epoch": 60,
                "early_stopping_used": False,
            })
    _write_csv(out_dir / "m1_train_val_gap.csv", m1_rows)
    print(f"  [M1 DONE] Saved {len(m1_rows)} rows to m1_train_val_gap.csv", flush=True)

    # =========================================================================
    # MODULE 2: Strictly Causal Early Degradation Tertile Stratification
    # =========================================================================
    print("\n=== MODULE 2: Causal Early Degradation Stratification (Tertiles: Weak / Medium / Strong) ===", flush=True)
    abs_deg, signed_drop = _compute_causal_early_deg(va_sp)  # [183, 4]
    mean_abs_deg = np.nanmean(abs_deg, axis=1)               # [183] cell-level pooled early deg across S

    m2_rows: List[Dict[str, Any]] = []
    tertile_names = ("Weak (T1)", "Medium (T2)", "Strong (T3)")

    def _eval_strat_group(scope_label: str, prefix_label: str, base_mask: np.ndarray, deg_vec: np.ndarray, mat_dict: Dict[str, np.ndarray]) -> None:
        idxs = np.nonzero(base_mask & np.isfinite(deg_vec))[0]
        if len(idxs) < 9:
            return
        t_lbl = _assign_tertiles(deg_vec[idxs])
        for t_id, t_nm in enumerate(tertile_names):
            sub_idx = idxs[t_lbl == t_id]
            d_vals = deg_vec[sub_idx]
            a0_sub = mat_dict["A0"][:, sub_idx]
            for mk in ("A0", "G7", "G2", "G3"):
                m_sub = mat_dict[mk][:, sub_idx]
                s_means = m_sub.mean(axis=1) * 1e6
                if mk == "A0":
                    diff_x, rel_p, wins_s = 0.0, 0.0, "-"
                    f_lo, f_hi, j_lo, j_hi = 0.0, 0.0, 0.0, 0.0
                else:
                    bd = _paired_bootstrap_dual_mode(a0_sub, m_sub, ac_va[sub_idx])
                    diff_x = bd["diff_cand_minus_ref_x1e6"]
                    rel_p = bd["rel_change_pct"]
                    wins_s = bd["ref_seed_wins_over_cand"]
                    f_lo, f_hi = bd["fixed_ci95_rel_lo_pct"], bd["fixed_ci95_rel_hi_pct"]
                    j_lo, j_hi = bd["joint_ci95_rel_lo_pct"], bd["joint_ci95_rel_hi_pct"]
                m2_rows.append({
                    "scope": scope_label,
                    "prefix": prefix_label,
                    "tertile": t_nm,
                    "n_cells": int(len(sub_idx)),
                    "n_clusters": int(len(np.unique(ac_va[sub_idx]))),
                    "early_deg_min_pct": round(float(np.min(d_vals)) * 100.0, 3),
                    "early_deg_median_pct": round(float(np.median(d_vals)) * 100.0, 3),
                    "early_deg_max_pct": round(float(np.max(d_vals)) * 100.0, 3),
                    "model": mk,
                    "mse_mean_x1e6": round(float(s_means.mean()), 2),
                    "mse_sd_x1e6": round(float(np.std(s_means, ddof=1)), 2),
                    "diff_vs_a0_x1e6": diff_x,
                    "rel_vs_a0_pct": rel_p,
                    "a0_seed_wins": wins_s,
                    "fixed_ci95_rel_lo_pct": f_lo,
                    "fixed_ci95_rel_hi_pct": f_hi,
                    "joint_ci95_rel_lo_pct": j_lo,
                    "joint_ci95_rel_hi_pct": j_hi,
                })

    # 1) Cell-pooled across prefixes: ALL_183, NON_STANFORD_6, and each major domain (n >= 10)
    _eval_strat_group("ALL_183", "POOLED_S", va_valid_m, mean_abs_deg, va_mats)
    _eval_strat_group("NON_STANFORD_6", "POOLED_S", va_ns6_m, mean_abs_deg, va_mats)
    for d in val_domains:
        dm = va_valid_m & (va_ds == d)
        if int(dm.sum()) >= 10:
            _eval_strat_group(f"DOMAIN_{d}", "POOLED_S", dm, mean_abs_deg, va_mats)

    # 2) Per-prefix S in {10, 25, 50, 100}: ALL_183 and NON_STANFORD_6 using exact per-S early deg & per-S MSE
    for si_i, S in enumerate(PREFIX_GRID):
        mat_S = {mk: va_by_S_mats[mk][S] for mk in ("A0", "G7", "G2", "G3")}
        ok_S = np.all([np.isfinite(mat_S[mk]).all(axis=0) for mk in ("A0", "G7", "G2", "G3")], axis=0)
        _eval_strat_group("ALL_183", f"S={S}", va_valid_m & ok_S, abs_deg[:, si_i], mat_S)
        _eval_strat_group("NON_STANFORD_6", f"S={S}", va_ns6_m & ok_S, abs_deg[:, si_i], mat_S)

    _write_csv(out_dir / "m2_early_deg_stratification.csv", m2_rows)
    print(f"  [M2 DONE] Saved {len(m2_rows)} rows to m2_early_deg_stratification.csv", flush=True)

    # =========================================================================
    # MODULE 3: Per-Cell Pathology Manifest & Compact Curve Visualization Pack
    # =========================================================================
    print("\n=== MODULE 3: Building Cell Pathology Manifest & Compact Visualization Pack ===", flush=True)
    fn_va = list(va_sp["file_name"])
    rc_va = va_sp["right_censored"].numpy().astype(bool) if "right_censored" in va_sp else np.zeros(len(fn_va), dtype=bool)

    a0_m_cell = va_mats["A0"].mean(axis=0) * 1e6
    a0_sd_cell = va_mats["A0"].std(axis=0, ddof=1) * 1e6
    g7_m_cell = va_mats["G7"].mean(axis=0) * 1e6
    g7_sd_cell = va_mats["G7"].std(axis=0, ddof=1) * 1e6
    g2_m_cell = va_mats["G2"].mean(axis=0) * 1e6
    g3_m_cell = va_mats["G3"].mean(axis=0) * 1e6

    # Bucket selection rules (deterministic, transparent)
    st_idxs = np.nonzero(va_ds == "Stanford_2")[0]
    ns_idxs = np.nonzero(va_ds != "Stanford_2")[0]

    # Bucket 1: Mamba2 wins (top 4 Stanford_2 + top 4 non-Stanford_2 by G7 - A0)
    b1_st = st_idxs[np.argsort(-(g7_m_cell[st_idxs] - a0_m_cell[st_idxs]))[:4]].tolist()
    b1_ns = ns_idxs[np.argsort(-(g7_m_cell[ns_idxs] - a0_m_cell[ns_idxs]))[:4]].tolist()
    b1_cells = b1_st + b1_ns

    # Bucket 2: Pointwise MLP wins (top 8 by A0 - G7, ensuring Tongji, CALCE, MATR coverage)
    diff_a0_g7 = a0_m_cell - g7_m_cell
    b2_order = np.argsort(-diff_a0_g7).tolist()
    b2_cells: List[int] = []
    # First pick top-6 overall, then ensure at least 1 each from Tongji, CALCE, MATR if not already in
    for ci in b2_order[:6]:
        b2_cells.append(ci)
    for req_d in ("Tongji", "CALCE", "MATR"):
        if not any(va_ds[ci] == req_d for ci in b2_cells):
            d_cands = [ci for ci in b2_order if va_ds[ci] == req_d and ci not in b2_cells]
            if d_cands:
                b2_cells.append(d_cands[0])
    for ci in b2_order:
        if len(b2_cells) >= 8:
            break
        if ci not in b2_cells:
            b2_cells.append(ci)
    b2_cells = b2_cells[:8]

    # Bucket 3: Mamba2 seed instability (top 6 by A0 5-seed SD; MUST include Stanford_Nova_Regular_270.pkl)
    b3_order = np.argsort(-a0_sd_cell).tolist()
    idx_270 = next(i for i, f in enumerate(fn_va) if "270" in f and va_ds[i] == "Stanford_2")
    b3_cells = b3_order[:6]
    if idx_270 not in b3_cells:
        b3_cells[-1] = idx_270

    # Bucket 4: Both fail (top 6 by 0.5*(A0 + G7); MUST include ISU-ILCC_G49C1.pkl)
    both_avg = 0.5 * (a0_m_cell + g7_m_cell)
    b4_order = np.argsort(-both_avg).tolist()
    idx_g49 = next(i for i, f in enumerate(fn_va) if "G49C1" in f)
    b4_cells = b4_order[:6]
    if idx_g49 not in b4_cells:
        b4_cells[-1] = idx_g49

    b1_set, b2_set, b3_set, b4_set = set(b1_cells), set(b2_cells), set(b3_cells), set(b4_cells)
    m3_rows: List[Dict[str, Any]] = []
    for i in range(len(fn_va)):
        tags = []
        if i in b1_set: tags.append("B1_MambaWins")
        if i in b2_set: tags.append("B2_MLPWins")
        if i in b3_set: tags.append("B3_SeedInstab")
        if i in b4_set: tags.append("B4_BothFail")
        m3_rows.append({
            "cell_idx": i,
            "file_name": fn_va[i],
            "dataset": str(va_ds[i]),
            "aging_condition_id": int(ac_va[i]),
            "eol_cycle": int(va_eol[i]),
            "right_censored": bool(rc_va[i]),
            "early_abs_deg_S10_pct": round(float(abs_deg[i, 0]) * 100.0, 3),
            "early_abs_deg_S50_pct": round(float(abs_deg[i, 2]) * 100.0, 3),
            "early_abs_deg_S100_pct": round(float(abs_deg[i, 3]) * 100.0, 3),
            "early_signed_drop_S100_pct": round(float(signed_drop[i, 3]) * 100.0, 3),
            "A0_mean_mse_x1e6": round(float(a0_m_cell[i]), 2),
            "A0_sd_mse_x1e6": round(float(a0_sd_cell[i]), 2),
            "A0_s7_x1e6": round(float(va_mats["A0"][0, i] * 1e6), 2),
            "A0_s42_x1e6": round(float(va_mats["A0"][1, i] * 1e6), 2),
            "A0_s123_x1e6": round(float(va_mats["A0"][2, i] * 1e6), 2),
            "A0_s2024_x1e6": round(float(va_mats["A0"][3, i] * 1e6), 2),
            "A0_s3407_x1e6": round(float(va_mats["A0"][4, i] * 1e6), 2),
            "G7_mean_mse_x1e6": round(float(g7_m_cell[i]), 2),
            "G7_sd_mse_x1e6": round(float(g7_sd_cell[i]), 2),
            "G2_mean_mse_x1e6": round(float(g2_m_cell[i]), 2),
            "G3_mean_mse_x1e6": round(float(g3_m_cell[i]), 2),
            "G7_minus_A0_x1e6": round(float(g7_m_cell[i] - a0_m_cell[i]), 2),
            "both_avg_mse_x1e6": round(float(both_avg[i]), 2),
            "buckets": ";".join(tags),
        })
    _write_csv(out_dir / "m3_cell_pathology_manifest.csv", m3_rows)

    # Save compact curve visualization pack (float16 deltas + float32 true SOH)
    np.savez_compressed(
        pack_path,
        test_accessed=np.array([False]),
        val_ordered_id_sha256=np.array([data["va_sha"]]),
        file_name=np.array(fn_va),
        dataset=np.array(va_ds),
        aging_condition_id=ac_va.astype(np.int64),
        eol_cycle=va_eol,
        right_censored=rc_va,
        soh_target=va_sp["soh_target"].numpy()[:, :max_h_save].astype(np.float32),
        soh_label_valid=va_sp["soh_label_valid"].numpy()[:, :max_h_save].astype(bool),
        anchor_va=anchor_va.astype(np.float32),
        early_abs_deg=abs_deg.astype(np.float32),
        early_signed_drop=signed_drop.astype(np.float32),
        prefix_grid=np.array(PREFIX_GRID, dtype=np.int64),
        seeds=np.array(SEEDS_5, dtype=np.int64),
        bucket1_cells=np.array(b1_cells, dtype=np.int64),
        bucket2_cells=np.array(b2_cells, dtype=np.int64),
        bucket3_cells=np.array(b3_cells, dtype=np.int64),
        bucket4_cells=np.array(b4_cells, dtype=np.int64),
        special_cells=np.array([idx_270, idx_g49], dtype=np.int64),
        A0_deltas=val_deltas_plot["A0"].astype(np.float16),
        G7_deltas=val_deltas_plot["G7"].astype(np.float16),
        G2_deltas=val_deltas_plot["G2"].astype(np.float16),
        G3_deltas=val_deltas_plot["G3"].astype(np.float16),
        A0_cell_mse_by_seed=(va_mats["A0"] * 1e6).astype(np.float32),
        G7_cell_mse_by_seed=(va_mats["G7"] * 1e6).astype(np.float32),
        G2_cell_mse_by_seed=(va_mats["G2"] * 1e6).astype(np.float32),
        G3_cell_mse_by_seed=(va_mats["G3"] * 1e6).astype(np.float32),
        A0_by_S_mse=(np.stack([va_by_S_mats["A0"][S] for S in PREFIX_GRID], axis=2) * 1e6).astype(np.float32),
        G7_by_S_mse=(np.stack([va_by_S_mats["G7"][S] for S in PREFIX_GRID], axis=2) * 1e6).astype(np.float32),
    )
    print(f"  [M3 DONE] Saved compact curve pack ({pack_path.stat().st_size / 1e6:.1f} MB) -> {pack_path}", flush=True)
    print(f"  Buckets: B1={b1_cells} | B2={b2_cells} | B3={b3_cells} | B4={b4_cells}", flush=True)

    write_strict_json(out_dir / "curve_diagnostics_receipt.json", {
        "phase": "Phase Curve-Diagnostics (Zero-Retrain Train/Val Gap, Early-Deg Stratification, Curve Buckets)",
        "zero_retraining": True,
        "test_accessed": False,
        "train_ordered_id_sha256": data["tr_sha"],
        "val_ordered_id_sha256": data["va_sha"],
        "cache_sha256": {
            "bundle": _sha256_file(Path(args.bundle)),
            "intramamba_npz": _sha256_file(Path(args.intramamba_npz)),
        },
        "frozen_checkpoints_verified": ckpt_receipts,
        "train_log_epoch_audit": train_log_summary,
        "bucket_selected_cells": {
            "bucket1_mamba_wins": [(ci, fn_va[ci], str(va_ds[ci])) for ci in b1_cells],
            "bucket2_mlp_wins": [(ci, fn_va[ci], str(va_ds[ci])) for ci in b2_cells],
            "bucket3_seed_instability": [(ci, fn_va[ci], str(va_ds[ci])) for ci in b3_cells],
            "bucket4_both_fail": [(ci, fn_va[ci], str(va_ds[ci])) for ci in b4_cells],
            "special_2cells": [(idx_270, fn_va[idx_270]), (idx_g49, fn_va[idx_g49])],
        },
        "output_csv_sha256": {
            fn: _sha256_file(out_dir / fn)
            for fn in ("m1_train_val_gap.csv", "m2_early_deg_stratification.csv", "m3_cell_pathology_manifest.csv")
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    })
    print(f"[CURVE_DIAG_GPU_DONE] Completed in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()

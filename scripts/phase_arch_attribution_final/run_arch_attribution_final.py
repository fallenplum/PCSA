#!/usr/bin/env python3
"""Phase Arch-Attribution-Final:
  - Stage 0 (--mode stage0)   : Zero-train historical audit of G1 (2-seed full detail + G1 vs A0/A1 bootstrap)
                                and per-seed domain pathology of A0 / G2 / G3 / G7 ({42, 2024}).
  - Stage 1 (--mode precheck) : Verify code/config hashes + exact 0.0 causality at S=10 & S=100 for G2, G3, G7.
  - Stage 1 (--mode train)    : Train ONLY G2, G3, G7 on new seeds {7, 123, 3407} (9 runs total) on RTX A6000,
                                100% inheriting frozen scripts/phase_arch_attribution/ models & A0 training protocol.
  - Stage 2 (--mode evaluate) : Merge {42, 2024} + {7, 123, 3407} for G2, G3, G7 alongside read-only 5-seed A0/A1/A8;
                                compute 5-seed mean/SD, per-seed win rates, Fixed-Seed Cluster & Matched SeedxCluster
                                Joint Bootstrap (10,000 resamples, 95% CI), 7-domain / Stanford_2 / Non-Stanford_6 /
                                Worst-Domain tables, and full SHA256 receipt (test_accessed = False).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import math
import socket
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
    summarize_dataset_equal,
    write_strict_json,
)
from scripts.phase_arch_attribution.arch_attribution_models import (
    G_SPECS,
    build_arch_attribution_model,
    count_train_and_infer_params,
)
from scripts.phase_arch_attribution.run_arch_attribution import (
    _build_param_groups_safe,
    _eval_g_variant,
    _measure_single_sample_latency_ms,
)
from scripts.phase_core_ablation_ii.run_core_ablation_ii import SEEDS_5, _eval_single_seed
from scripts.phase_electrossm_lite.run_electrossm_lite import (
    BATCH_SIZE,
    BOOT_SEED,
    N_BOOT,
    _load_common_data,
    _sha256_file,
)
from scripts.phase_intramamba.run_phase_intramamba import (
    AUX_GRAD_CAP_RATIO,
    _build_batch_tensors,
    _compute_soh_loss,
    _run_aux_packed,
)
from scripts.phase_q1.run_phase_q1 import (
    EPOCHS,
    ETA_MIN,
    LR,
    MAX_GRAD_NORM,
    WARMUP_FRAC,
    _write_csv,
)

SEEDS_2: Tuple[int, ...] = (42, 2024)
SEEDS_NEW3: Tuple[int, ...] = (7, 123, 3407)
P0_VARIANTS: Tuple[str, ...] = ("G2", "G3", "G7")
ALL_5SEED_MODELS: Tuple[str, ...] = ("A0", "A1", "A8", "G2", "G3", "G7")

MODEL_META: Dict[str, Dict[str, Any]] = {
    "A0": {"display_name": "ElectroSSM-Lite (A0)", "total_params": 176042, "infer_params": 170788, "backbone_params": 56432},
    "A1": {"display_name": "w/o Physics Loss (A1)", "total_params": 170788, "infer_params": 170788, "backbone_params": 56432},
    "A8": {"display_name": "w/o RC & w/o Physics (A8)", "total_params": 170788, "infer_params": 170788, "backbone_params": 56432},
    "G1": {"display_name": "w/o Relative Voltage (G1)", "total_params": 170788, "infer_params": 170788, "backbone_params": 56432},
    "G2": {"display_name": "w/o 4-Region Readout (G2)", "total_params": 192618, "infer_params": 187364, "backbone_params": 56432},
    "G3": {"display_name": "w/o Cross-Cycle 4-Stats (G3)", "total_params": 148394, "infer_params": 143140, "backbone_params": 56432},
    "G7": {"display_name": "Intra-Cycle Pointwise MLP (G7)", "total_params": 175980, "infer_params": 170726, "backbone_params": 56370},
}


def _resolve_pred_path(base_root: Path, final_runs_dir: Path, model_key: str, seed: int, va_tag: str) -> Path:
    """Resolve exact read-only path for historical seeds and final_runs_dir for new {7,123,3407} G2/G3/G7."""
    if model_key == "A0":
        if seed in SEEDS_2:
            return base_root / "runs/phase_electrossm_lite" / f"ElectroSSM-Lite_s{seed}_val_{va_tag}.npz"
        return base_root / "runs/phase_core_ablation_ii" / f"A0_s{seed}_val_{va_tag}.npz"
    if model_key == "A1":
        if seed in SEEDS_2:
            return base_root / "runs/phase_core_ablation" / f"A1_s{seed}_val_{va_tag}.npz"
        return base_root / "runs/phase_core_ablation_ii" / f"A1_s{seed}_val_{va_tag}.npz"
    if model_key == "A8":
        if seed in SEEDS_2:
            return base_root / "runs/phase_core_ablation_ii" / f"A8_s{seed}_val_{va_tag}.npz"
        return base_root / "runs/phase_core_ablation_iii" / f"A8_s{seed}_val_{va_tag}.npz"
    if model_key in ("G1", "G2", "G3", "G7"):
        if seed in SEEDS_2:
            return base_root / "runs/phase_arch_attribution" / f"{model_key}_s{seed}_val_{va_tag}.npz"
        return final_runs_dir / f"{model_key}_s{seed}_val_{va_tag}.npz"
    raise ValueError(f"Unknown model_key={model_key}")


def _paired_bootstrap_dual_mode(
    ref_mat: np.ndarray,      # [n_seeds, n_sub] eq_cell_chg_mse
    cand_mat: np.ndarray,     # [n_seeds, n_sub] eq_cell_chg_mse
    clusters: np.ndarray,     # [n_sub] aging_condition_id
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> Dict[str, Any]:
    """Compute BOTH Fixed-Seed Cluster Bootstrap AND Matched Seed x Cluster Joint Bootstrap (10,000 resamples).

    Convention:
      - diff_cand_minus_ref = cand_mean - ref_mean (positive = cand worse than ref).
      - rel_change_pct = (cand_mean - ref_mean) / ref_mean * 100 (positive = cand worse than ref).
      - Strictly reports boot_cand_worse_share_pct & boot_cand_better_share_pct (NEVER called p-value!).
    """
    n_s, n_cells = ref_mat.shape
    uniq = np.unique(clusters)
    c_idx = [np.nonzero(clusters == u)[0] for u in uniq]
    n_c = len(uniq)
    c_cnt = np.array([len(ix) for ix in c_idx], dtype=np.float64)

    # [n_s, n_c] sums per seed & cluster
    r_cs = np.stack([ref_mat[:, ix].sum(axis=1) for ix in c_idx], axis=1)
    c_cs = np.stack([cand_mat[:, ix].sum(axis=1) for ix in c_idx], axis=1)

    rng = np.random.default_rng(seed)
    cpicks = rng.integers(0, n_c, size=(n_boot, n_c))
    spicks = rng.integers(0, n_s, size=(n_boot, n_s))
    tot_cells = c_cnt[cpicks].sum(axis=1)

    # 1. Fixed-Seed Cluster Resampling (average across fixed seeds, resample clusters)
    r_bf = r_cs.mean(axis=0)[cpicks].sum(axis=1) / tot_cells
    c_bf = c_cs.mean(axis=0)[cpicks].sum(axis=1) / tot_cells
    diff_f = c_bf - r_bf
    rel_f = 100.0 * diff_f / np.maximum(r_bf, 1e-12)

    # 2. Matched Seed x Cluster Joint Resampling (resample matched seeds AND clusters jointly)
    r_bj = np.empty(n_boot, dtype=np.float64)
    c_bj = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        d = tot_cells[b] * float(n_s)
        r_bj[b] = r_cs[np.ix_(spicks[b], cpicks[b])].sum() / d
        c_bj[b] = c_cs[np.ix_(spicks[b], cpicks[b])].sum() / d
    diff_j = c_bj - r_bj
    rel_j = 100.0 * diff_j / np.maximum(r_bj, 1e-12)

    r_seed_means = ref_mat.mean(axis=1)
    c_seed_means = cand_mat.mean(axis=1)
    r_pt = float(r_seed_means.mean())
    c_pt = float(c_seed_means.mean())
    ref_wins = int(np.sum(r_seed_means < c_seed_means))  # e.g. A0 beats cand in k/5 seeds

    return {
        "n_seeds": int(n_s),
        "n_cells": int(n_cells),
        "n_clusters": int(n_c),
        "ref_mse_x1e6": round(r_pt * 1e6, 2),
        "cand_mse_x1e6": round(c_pt * 1e6, 2),
        "diff_cand_minus_ref_x1e6": round((c_pt - r_pt) * 1e6, 2),
        "rel_change_pct": round(100.0 * (c_pt - r_pt) / max(r_pt, 1e-12), 2),
        "ref_seed_wins_over_cand": f"{ref_wins}/{n_s}",
        "fixed_ci95_diff_lo_x1e6": round(float(np.percentile(diff_f, 2.5)) * 1e6, 2),
        "fixed_ci95_diff_hi_x1e6": round(float(np.percentile(diff_f, 97.5)) * 1e6, 2),
        "fixed_ci95_rel_lo_pct": round(float(np.percentile(rel_f, 2.5)), 2),
        "fixed_ci95_rel_hi_pct": round(float(np.percentile(rel_f, 97.5)), 2),
        "fixed_boot_cand_worse_share_pct": round(float(np.mean(diff_f > 0.0) * 100.0), 2),
        "joint_ci95_diff_lo_x1e6": round(float(np.percentile(diff_j, 2.5)) * 1e6, 2),
        "joint_ci95_diff_hi_x1e6": round(float(np.percentile(diff_j, 97.5)) * 1e6, 2),
        "joint_ci95_rel_lo_pct": round(float(np.percentile(rel_j, 2.5)), 2),
        "joint_ci95_rel_hi_pct": round(float(np.percentile(rel_j, 97.5)), 2),
        "joint_boot_cand_worse_share_pct": round(float(np.mean(diff_j > 0.0) * 100.0), 2),
    }


def _eval_model_seeds(
    base_root: Path,
    final_runs_dir: Path,
    model_key: str,
    seeds: Sequence[int],
    va_sp: Dict[str, Any],
    anchor_va: np.ndarray,
    va_tag: str,
) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, Any]]:
    """Read-only load predictions for model_key across seeds and evaluate each seed via certified evaluator."""
    evals_by_seed: Dict[int, Dict[str, Any]] = {}
    files_info: Dict[str, Any] = {}
    for sd in seeds:
        p = _resolve_pred_path(base_root, final_runs_dir, model_key, sd, va_tag)
        assert p.exists(), f"Missing prediction file for {model_key} s={sd}: {p}"
        sha = _sha256_file(p)
        delta_arr = np.load(p, allow_pickle=False)["delta_pred"].astype(np.float32)
        assert delta_arr.shape == (len(va_sp["file_name"]), len(PREFIX_GRID), MAX_TARGET_LEN)
        ev = _eval_single_seed(delta_arr, va_sp, anchor_va)
        evals_by_seed[sd] = ev
        files_info[f"s{sd}"] = {"pred_path": str(p), "pred_sha256": sha}
    return evals_by_seed, files_info


def _seed_cell_matrix(evals_by_seed: Dict[int, Dict[str, Any]], seeds: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """Return (mat [n_seeds, 183] eq_cell_chg_mse, valid_mask [183])."""
    mats = []
    valid = None
    for sd in seeds:
        vec = np.asarray(evals_by_seed[sd]["cell_vec"], dtype=np.float64)
        vm = np.asarray(evals_by_seed[sd]["valid_chg"], dtype=bool)
        ov = float(evals_by_seed[sd]["overall"]["cell_change_mse"])
        assert abs(float(np.mean(vec[vm])) - ov) < 1e-12
        mats.append(vec)
        valid = vm if valid is None else (valid & vm)
    assert valid is not None
    return np.stack(mats, axis=0), valid


# =============================================================================
# STAGE 0: Zero-Train Historical Audit (G1 Full Details + G7/G3/G2 Per-Seed)
# =============================================================================

def run_stage0(args: argparse.Namespace, data: Dict[str, Any]) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_root = Path(args.base_root)
    final_runs = Path(args.runs_dir)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    ac_va = va_sp["aging_condition_id"].numpy()
    ds_va = np.asarray(list(va_sp["dataset"]))
    ds_names = sorted(set(ds_va.tolist()))

    print("\n=== STAGE 0: Zero-Train Historical Audit (G1 Completeness + Per-Seed Domain Pathology) ===", flush=True)

    # 1. Check G1 artifact completeness (ckpt, npz, train_log)
    g1_dir = base_root / "runs/phase_arch_attribution"
    g1_artifact_status: Dict[str, Any] = {}
    for sd in SEEDS_2:
        ckpt_p = g1_dir / f"G1_s{sd}_ckpt.pt"
        pred_p = g1_dir / f"G1_s{sd}_val_{va_tag}.npz"
        log_p = g1_dir / f"G1_s{sd}_train_log.json"
        g1_artifact_status[f"s{sd}"] = {
            "ckpt_exists": ckpt_p.exists(),
            "ckpt_sha256": _sha256_file(ckpt_p) if ckpt_p.exists() else None,
            "pred_exists": pred_p.exists(),
            "pred_sha256": _sha256_file(pred_p) if pred_p.exists() else None,
            "log_exists": log_p.exists(),
            "log_sha256": _sha256_file(log_p) if log_p.exists() else None,
        }
        assert ckpt_p.exists() and pred_p.exists() and log_p.exists(), f"G1 s={sd} artifact missing!"
    print("  [PASS] G1 s42 & s2024 checkpoints, .npz predictions, and train logs are 100% intact.", flush=True)

    # 2. Load read-only 2-seed evaluations for A0, A1, G1, G2, G3, G7
    ev2: Dict[str, Dict[int, Dict[str, Any]]] = {}
    files2: Dict[str, Any] = {}
    mats2: Dict[str, np.ndarray] = {}
    valid_m = None
    for mk in ("A0", "A1", "G1", "G2", "G3", "G7"):
        e_k, f_k = _eval_model_seeds(base_root, final_runs, mk, SEEDS_2, va_sp, anchor_va, va_tag)
        ev2[mk] = e_k
        files2[mk] = f_k
        mat_k, vm_k = _seed_cell_matrix(e_k, SEEDS_2)
        mats2[mk] = mat_k
        valid_m = vm_k if valid_m is None else (valid_m & vm_k)
    assert valid_m is not None

    # 3. G1 Full Per-Seed, Per-Domain, Per-Prefix breakdown
    g1_per_seed: Dict[str, Any] = {}
    for idx_s, sd in enumerate(SEEDS_2):
        ov = ev2["G1"][sd]["overall"]
        mds = ev2["G1"][sd]["macro_ds_mse"]
        vec = mats2["G1"][idx_s]
        g1_per_seed[f"s{sd}"] = {
            "cell_chg_mse_x1e6": round(float(ov["cell_change_mse"]) * 1e6, 2),
            "point_mape_pct": round(float(ov["point_mape_pct"]), 4),
            "macro_ds_mse_x1e6": round(float(mds) * 1e6, 2),
            "non_stanford_6_mse_x1e6": round(float(np.mean(vec[valid_m & (ds_va != "Stanford_2")])) * 1e6, 2),
            "stanford_2_mse_x1e6": round(float(np.mean(vec[valid_m & (ds_va == "Stanford_2")])) * 1e6, 2),
        }
    g1_mean = {
        "cell_chg_mse_x1e6": round(0.5 * (g1_per_seed["s42"]["cell_chg_mse_x1e6"] + g1_per_seed["s2024"]["cell_chg_mse_x1e6"]), 2),
        "point_mape_pct": round(0.5 * (g1_per_seed["s42"]["point_mape_pct"] + g1_per_seed["s2024"]["point_mape_pct"]), 4),
        "macro_ds_mse_x1e6": round(0.5 * (g1_per_seed["s42"]["macro_ds_mse_x1e6"] + g1_per_seed["s2024"]["macro_ds_mse_x1e6"]), 2),
        "non_stanford_6_mse_x1e6": round(0.5 * (g1_per_seed["s42"]["non_stanford_6_mse_x1e6"] + g1_per_seed["s2024"]["non_stanford_6_mse_x1e6"]), 2),
        "stanford_2_mse_x1e6": round(0.5 * (g1_per_seed["s42"]["stanford_2_mse_x1e6"] + g1_per_seed["s2024"]["stanford_2_mse_x1e6"]), 2),
    }

    g1_by_domain: Dict[str, Any] = {}
    for ds in ds_names:
        dm = valid_m & (ds_va == ds)
        v42, v24 = float(np.mean(mats2["G1"][0, dm])) * 1e6, float(np.mean(mats2["G1"][1, dm])) * 1e6
        g1_by_domain[ds] = {"n_cells": int(dm.sum()), "s42": round(v42, 2), "s2024": round(v24, 2), "mean": round(0.5 * (v42 + v24), 2)}
    g1_by_prefix: Dict[str, Any] = {}
    for S in PREFIX_GRID:
        o42 = ev2["G1"][42]["by_S"][S]
        o24 = ev2["G1"][2024]["by_S"][S]
        g1_by_prefix[f"S={S}"] = {
            "s42_mse_x1e6": round(float(o42["cell_change_mse"]) * 1e6, 2),
            "s2024_mse_x1e6": round(float(o24["cell_change_mse"]) * 1e6, 2),
            "mean_mse_x1e6": round(0.5 * (float(o42["cell_change_mse"]) + float(o24["cell_change_mse"])) * 1e6, 2),
            "mean_mape_pct": round(0.5 * (float(o42["point_mape_pct"]) + float(o24["point_mape_pct"])), 4),
        }

    # 4. G1 vs A0 & G1 vs A1 dual-seed Paired Cluster Bootstrap (ALL_7, Stanford_2, NON_STANFORD_6)
    g1_bootstrap: Dict[str, Any] = {}
    for scope_nm, smask in (
        ("ALL_7_DOMAINS", valid_m),
        ("NON_STANFORD_6", valid_m & (ds_va != "Stanford_2")),
        ("STANFORD_2", valid_m & (ds_va == "Stanford_2")),
    ):
        g1_bootstrap[f"G1_vs_A0__{scope_nm}"] = _paired_bootstrap_dual_mode(mats2["A0"][:, smask], mats2["G1"][:, smask], ac_va[smask])
        g1_bootstrap[f"G1_vs_A1__{scope_nm}"] = _paired_bootstrap_dual_mode(mats2["A1"][:, smask], mats2["G1"][:, smask], ac_va[smask])

    # 5. Per-Seed x 7-Domain pathology for A0, A1, G1, G2, G3, G7
    per_seed_domain_pathology: Dict[str, Any] = {}
    for mk in ("A0", "A1", "G1", "G2", "G3", "G7"):
        per_seed_domain_pathology[mk] = {}
        for idx_s, sd in enumerate(SEEDS_2):
            vec = mats2[mk][idx_s]
            row = {ds: round(float(np.mean(vec[valid_m & (ds_va == ds)])) * 1e6, 2) for ds in ds_names}
            row["NON_STANFORD_6"] = round(float(np.mean(vec[valid_m & (ds_va != "Stanford_2")])) * 1e6, 2)
            row["ALL_7_DOMAINS"] = round(float(np.mean(vec[valid_m])) * 1e6, 2)
            row["WORST_DOMAIN"] = max(row[ds] for ds in ds_names)
            row["WORST_DOMAIN_NAME"] = max(ds_names, key=lambda d: row[d])
            per_seed_domain_pathology[mk][f"s{sd}"] = row

    stage0_payload = {
        "stage": "Stage 0 Zero-Train Historical Audit",
        "test_accessed": False,
        "zero_retraining": True,
        "reused_files": files2,
        "g1_artifact_completeness": g1_artifact_status,
        "g1_per_seed_summary": g1_per_seed,
        "g1_dual_seed_mean": g1_mean,
        "g1_by_domain": g1_by_domain,
        "g1_by_prefix": g1_by_prefix,
        "g1_paired_bootstrap_2seed": g1_bootstrap,
        "dual_seed_per_domain_pathology": per_seed_domain_pathology,
    }
    write_strict_json(out_dir / "stage0_missing_audit.json", stage0_payload)

    print("\n--- Stage 0 Key Readout: G1 vs A0 & G1 vs A1 (2-seed {42, 2024}) ---", flush=True)
    for k in ("G1_vs_A0__ALL_7_DOMAINS", "G1_vs_A1__ALL_7_DOMAINS", "G1_vs_A1__NON_STANFORD_6", "G1_vs_A1__STANFORD_2"):
        b = g1_bootstrap[k]
        print(
            f"  {k:28s}: ref={b['ref_mse_x1e6']:6.2f} cand={b['cand_mse_x1e6']:6.2f} diff={b['diff_cand_minus_ref_x1e6']:+6.2f} "
            f"({b['rel_change_pct']:+6.2f}%) | Fixed CI=[{b['fixed_ci95_rel_lo_pct']:+.2f}%, {b['fixed_ci95_rel_hi_pct']:+.2f}%]",
            flush=True,
        )
    print("\n--- Stage 0 Key Readout: Per-Seed Domain Pathology (Stanford_2 vs NON_STANFORD_6) ---", flush=True)
    for mk in ("A0", "G7", "G3", "G2", "G1"):
        for sk in ("s42", "s2024"):
            r = per_seed_domain_pathology[mk][sk]
            print(
                f"  {mk:3s} {sk:5s} | ALL={r['ALL_7_DOMAINS']:6.2f} | NS6={r['NON_STANFORD_6']:6.2f} | "
                f"Stanford_2={r['Stanford_2']:7.2f} | MATR={r['MATR']:6.2f} | HUST={r['HUST']:7.2f} | CALCE={r['CALCE']:6.2f}",
                flush=True,
            )
    print(f"[STAGE0_DONE] Saved to {out_dir / 'stage0_missing_audit.json'}", flush=True)


# =============================================================================
# STAGE 1 PRECHECK: Hash Parity + Exact 0.0 Causality at S=10 & S=100
# =============================================================================

def run_precheck(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_root = Path(args.base_root)

    models_py = base_root / "scripts/phase_arch_attribution/arch_attribution_models.py"
    runner_py = base_root / "scripts/phase_arch_attribution/run_arch_attribution.py"
    code_hashes = {
        "arch_attribution_models.py": _sha256_file(models_py),
        "run_arch_attribution.py": _sha256_file(runner_py),
        "run_arch_attribution_final.py": _sha256_file(Path(__file__).resolve()),
    }

    tr_dev, tr_macro_dev, stats_dev = data["tr_dev"], data["tr_macro_dev"], data["stats_dev"]
    gram_anc = data["gram_dev"]
    ci_b = torch.arange(8, dtype=torch.long, device=device)

    print("\n=== STAGE 1 PRECHECK: Hash Parity & Exact 0.0 Causality (S=10 & S=100) for G2, G3, G7 ===", flush=True)
    gate_res: Dict[str, Any] = {}
    for var in P0_VARIANTS:
        set_strict_fp32_determinism()
        model = build_arch_attribution_model(var, 7, device)
        tr_p, inf_p = count_train_and_infer_params(model)
        bb_p = model.backbone_param_count()
        assert tr_p == MODEL_META[var]["total_params"]
        assert inf_p == MODEL_META[var]["infer_params"]
        assert bb_p == MODEL_META[var]["backbone_params"]

        # Verify exact 0.0 future perturbation diff at BOTH S=10 (si=0) AND S=100 (si=3)
        # Note: for S=100, extend synthetic tensor to 105 cycles to test c > 100 perturbation explicitly too!
        model.eval()
        causal_diffs: Dict[str, float] = {}
        with torch.no_grad():
            for si_idx, S_val in ((0, 10), (3, 100)):
                si_b = torch.full((8,), si_idx, dtype=torch.long, device=device)
                s_b = torch.full((8,), S_val, dtype=torch.long, device=device)
                bt = _build_batch_tensors(tr_dev, tr_macro_dev, stats_dev, ci_b, si_b, PREFIX_LEN)
                # Append 4 dummy future cycles beyond PREFIX_LEN when S_val==100 so c > 100 exists in tensor
                if S_val == 100:
                    pt_ext = torch.cat([bt["pt_in"], torch.zeros_like(bt["pt_in"][:, :4])], dim=1)
                    dt_ext = torch.cat([bt["dt_sec"], torch.zeros_like(bt["dt_sec"][:, :4])], dim=1)
                    st_ext = torch.cat([bt["step_id"], torch.zeros_like(bt["step_id"][:, :4])], dim=1)
                    zr_ext = torch.cat([bt["z_raw"], torch.zeros_like(bt["z_raw"][:, :4])], dim=1)
                    bp_ext = torch.cat([bt["bypass"], torch.zeros_like(bt["bypass"][:, :4])], dim=1)
                    cv_ext = torch.cat([bt["cyc_valid"], torch.ones_like(bt["cyc_valid"][:, :4])], dim=1)
                else:
                    pt_ext, dt_ext, st_ext, zr_ext, bp_ext, cv_ext = (
                        bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"], bt["bypass"], bt["cyc_valid"]
                    )
                k_clean, _ = model.forward_b3_knots(pt_ext, dt_ext, st_ext, zr_ext, bp_ext, cv_ext, bt["x_macro"], s_b)
                pt_pert = pt_ext.clone()
                pt_pert[:, S_val:, :, :] = 123.456
                dt_pert = dt_ext.clone()
                dt_pert[:, S_val:] = 999.0
                k_pert, _ = model.forward_b3_knots(pt_pert, dt_pert, st_ext, zr_ext, bp_ext, cv_ext, bt["x_macro"], s_b)
                diff = float((k_clean - k_pert).abs().max().item())
                assert diff == 0.0, f"{var} S={S_val} causality diff {diff} != 0.0!"
                causal_diffs[f"S={S_val}"] = diff

        # Finite forward + backward check
        model.train()
        model.zero_grad()
        si_m = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long, device=device)
        s_m = torch.tensor([PREFIX_GRID[int(k)] for k in si_m.cpu()], dtype=torch.long, device=device)
        bt_m = _build_batch_tensors(tr_dev, tr_macro_dev, stats_dev, ci_b, si_m, PREFIX_LEN)
        kn, _ = model.forward_b3_knots(
            bt_m["pt_in"], bt_m["dt_sec"], bt_m["step_id"], bt_m["z_raw"],
            bt_m["bypass"], bt_m["cyc_valid"], bt_m["x_macro"], s_m,
        )
        l_soh = _compute_soh_loss(kn, gram_anc, ci_b, si_m)
        l_soh.backward()
        gn = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.parameters() if p.grad is not None)).item())
        assert math.isfinite(gn) and gn > 0.0

        gate_res[var] = {
            "total_params": tr_p,
            "infer_params": inf_p,
            "backbone_params": bb_p,
            "causality_c_gt_S_max_diff": causal_diffs,
            "main_grad_norm": round(gn, 6),
            "status": "PASS",
        }
        print(f"  [PRECHECK PASS] {var} | tot={tr_p:,} bb={bb_p:,} | causal(S=10)={causal_diffs['S=10']:.1e} causal(S=100)={causal_diffs['S=100']:.1e} | gn={gn:.4f}", flush=True)

    write_strict_json(out_dir / "precheck.json", {
        "phase": "Phase Arch-Attribution-Final Precheck (G2, G3, G7 x {7, 123, 3407})",
        "test_accessed": False,
        "train_ordered_id_sha256": data["tr_sha"],
        "val_ordered_id_sha256": data["va_sha"],
        "code_sha256": code_hashes,
        "protocol_parity": {
            "epochs": EPOCHS,
            "steps": 4380,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "eta_min": ETA_MIN,
            "warmup_frac": WARMUP_FRAC,
            "aux_grad_cap_ratio": AUX_GRAD_CAP_RATIO,
            "new_seeds": list(SEEDS_NEW3),
        },
        "gates": gate_res,
    })
    print(f"[PRECHECK_DONE] Saved to {out_dir / 'precheck.json'}", flush=True)


# =============================================================================
# STAGE 1 TRAIN: Exact A0/Phase-Arch-Attribution Training for New Seeds {7,123,3407}
# =============================================================================

def run_train(args: argparse.Namespace, data: Dict[str, Any], device: torch.device) -> None:
    var = args.variant
    sd = int(args.only_seed)
    assert var in P0_VARIANTS, f"Only P0 variants {P0_VARIANTS} allowed, got {var}"
    assert sd in SEEDS_NEW3, f"Only new seeds {SEEDS_NEW3} allowed (historical 42/2024 strictly read-only!), got {sd}"

    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    tr_dev, ev_dev = data["tr_dev"], data["ev_dev"]
    tr_macro_dev, ev_macro_dev, stats_dev = data["tr_macro_dev"], data["ev_macro_dev"], data["stats_dev"]
    M_interp_dev, gram = data["M_B3_dev"], data["gram_dev"]

    ckpt_path = runs_dir / f"{var}_s{sd}_ckpt.pt"
    pred_path = runs_dir / f"{var}_s{sd}_val_{va_tag}.npz"
    log_path = runs_dir / f"{var}_s{sd}_train_log.json"
    if args.skip_existing and ckpt_path.exists() and pred_path.exists() and log_path.exists():
        print(f"[SKIP] {var} s={sd} already exists.", flush=True)
        return

    N_tr = tr_dev["x9"].shape[0]
    n_pairs = N_tr * len(PREFIX_GRID)
    steps_per_epoch = math.ceil(n_pairs / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = max(1, int(round(WARMUP_FRAC * total_steps)))
    assert total_steps == 4380

    all_c = torch.arange(N_tr, device=device).repeat_interleave(len(PREFIX_GRID))
    all_si = torch.arange(len(PREFIX_GRID), device=device).repeat(N_tr)
    prefix_vals = torch.tensor(PREFIX_GRID, dtype=torch.long, device=device)

    print(f"\n=== Training {var} ({G_SPECS[var]['display_name']}) seed={sd} on {torch.cuda.get_device_name(device.index or 0)} ===", flush=True)
    set_strict_fp32_determinism()
    torch.manual_seed(sd)
    torch.cuda.manual_seed_all(sd)

    model = build_arch_attribution_model(var, sd, device)
    tr_p, inf_p = count_train_and_infer_params(model)
    bb_p = model.backbone_param_count()
    assert tr_p == MODEL_META[var]["total_params"]

    opt = torch.optim.AdamW(_build_param_groups_safe(model), lr=LR)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        cos_w = 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))
        return (ETA_MIN / LR) + (1.0 - (ETA_MIN / LR)) * cos_w

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    enc_params = model.shared_encoder_params()
    rng = torch.Generator(device="cpu").manual_seed(sd + 10007)

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    aux_ratios: List[float] = []
    epoch_logs: List[Dict[str, Any]] = []
    last_soh, last_aux = float("nan"), 0.0

    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(n_pairs, generator=rng).to(device)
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
                bt["bypass"], bt["cyc_valid"], bt["x_macro"], s_batch,
            )
            l_soh = _compute_soh_loss(kn, gram, ci, si)
            last_soh = float(l_soh.detach().item())
            l_soh.backward()

            if model.use_aux:
                g_main = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_params]
                for p in enc_params:
                    if p.grad is not None:
                        p.grad.zero_()

                cyc_idx = torch.arange(1, s_max_b + 1, device=device).unsqueeze(0)
                act_b, act_c = torch.nonzero(bt["cyc_valid"] & (cyc_idx <= s_batch.view(-1, 1)), as_tuple=True)
                ao = _run_aux_packed(model, bt, act_b, act_c)
                last_aux = float(ao["loss_aux"].detach().item())
                ao["loss_aux"].backward()

                g_aux = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in enc_params]
                nm = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_main))
                na = math.sqrt(sum(float(torch.sum(g * g).item()) for g in g_aux))
                cap_scale = min(1.0, (AUX_GRAD_CAP_RATIO * nm) / na) if (na > 1e-12 and nm > 0.0) else 0.0
                aux_ratios.append((cap_scale * na) / max(nm, 1e-12))
                for p, gm, ga in zip(enc_params, g_main, g_aux):
                    p.grad = gm + cap_scale * ga

            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            opt.step()
            sched.step()

        if ep in (5, 30, 60):
            _, _, tr_rmse = _eval_g_variant(model, tr_dev, tr_macro_dev, stats_dev, M_interp_dev, data["anchor_tr"], device, eval_aux=True)
            _, _, va_rmse = _eval_g_variant(model, ev_dev, ev_macro_dev, stats_dev, M_interp_dev, anchor_va, device, eval_aux=True)
            epoch_logs.append({
                "epoch": ep,
                "train_v_rmse_mv": round(float(tr_rmse or float("nan")), 3),
                "val_v_rmse_mv": round(float(va_rmse or float("nan")), 3),
                "last_soh_loss": round(last_soh, 6),
                "last_aux_loss": round(last_aux, 6),
            })
            print(f"  [{var} s={sd} ep={ep:2d}] last_soh={last_soh:.6f} tr_vRMSE={tr_rmse:.2f}mV va_vRMSE={va_rmse:.2f}mV", flush=True)

    torch.cuda.synchronize(device)
    train_sec = time.perf_counter() - t0
    peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))

    deltas_val, _, val_v_rmse_mv = _eval_g_variant(model, ev_dev, ev_macro_dev, stats_dev, M_interp_dev, anchor_va, device, eval_aux=True)
    single_sample_ms = _measure_single_sample_latency_ms(model, ev_dev, ev_macro_dev, stats_dev, M_interp_dev, device)

    ev_sd = _eval_single_seed(deltas_val, va_sp, anchor_va)
    ov = ev_sd["overall"]
    mds = ev_sd["macro_ds_mse"]

    torch.save({
        "variant": var,
        "seed": sd,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "train_ordered_id_sha256": data["tr_sha"],
        "val_ordered_id_sha256": data["va_sha"],
        "test_accessed": False,
    }, ckpt_path)
    np.savez_compressed(pred_path, delta_pred=deltas_val)

    write_strict_json(log_path, {
        "variant": var,
        "display_name": G_SPECS[var]["display_name"],
        "seed": sd,
        "total_params": tr_p,
        "infer_params": inf_p,
        "backbone_params": bb_p,
        "epochs": EPOCHS,
        "steps": total_steps,
        "batch_size": BATCH_SIZE,
        "train_sec": round(train_sec, 2),
        "train_peak_vram_gb": round(peak_vram_gb, 3),
        "single_sample_infer_ms": single_sample_ms,
        "val_v_rmse_mv": round(float(val_v_rmse_mv), 3) if val_v_rmse_mv is not None else None,
        "aux_main_grad_ratio_mean": round(float(np.mean(aux_ratios)), 4) if aux_ratios else 0.0,
        "val_cell_chg_mse": round(float(ov["cell_change_mse"]), 7),
        "val_point_mape_pct": round(float(ov["point_mape_pct"]), 4),
        "val_macro_ds_mse": round(float(mds), 7),
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": _sha256_file(ckpt_path),
        "pred_path": str(pred_path),
        "pred_sha256": _sha256_file(pred_path),
        "test_accessed": False,
        "epoch_logs": epoch_logs,
    })
    print(
        f"  [DONE {var} s={sd}] CellChgMSE={ov['cell_change_mse']:.7f} | PtMAPE={ov['point_mape_pct']:.4f}% | "
        f"MacroDS={mds:.7f} | vRMSE={val_v_rmse_mv:.2f}mV | time={train_sec:.1f}s | VRAM={peak_vram_gb:.2f}GB",
        flush=True,
    )


# =============================================================================
# STAGE 2 EVALUATE: 5-Seed Final Tables, Dual Bootstrap & Worst-Domain Audit
# =============================================================================

def run_evaluate(args: argparse.Namespace, data: Dict[str, Any]) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_root = Path(args.base_root)
    final_runs = Path(args.runs_dir)
    va_sp, anchor_va, va_tag = data["va_sp"], data["anchor_va"], data["va_tag"]
    ac_va = va_sp["aging_condition_id"].numpy()
    ds_va = np.asarray(list(va_sp["dataset"]))
    ds_names = sorted(set(ds_va.tolist()))

    print("\n=== STAGE 2 EVALUATE: 5-Seed Final Analysis (A0, A1, A8, G2, G3, G7) ===", flush=True)
    evals5: Dict[str, Dict[int, Dict[str, Any]]] = {}
    files5: Dict[str, Any] = {}
    mats5: Dict[str, np.ndarray] = {}
    valid_m = None

    for mk in ALL_5SEED_MODELS:
        e_k, f_k = _eval_model_seeds(base_root, final_runs, mk, SEEDS_5, va_sp, anchor_va, va_tag)
        evals5[mk] = e_k
        files5[mk] = f_k
        mat_k, vm_k = _seed_cell_matrix(e_k, SEEDS_5)
        mats5[mk] = mat_k
        valid_m = vm_k if valid_m is None else (valid_m & vm_k)
    assert valid_m is not None

    # Sanity parity check on historical 5-seed A0/A1/A8
    a0_mean5 = float(mats5["A0"][:, valid_m].mean())
    a1_mean5 = float(mats5["A1"][:, valid_m].mean())
    a8_mean5 = float(mats5["A8"][:, valid_m].mean())
    assert abs(a0_mean5 - 0.0005994) < 2e-6, f"5-seed A0 mismatch: {a0_mean5}"
    assert abs(a1_mean5 - 0.0006070) < 2e-6, f"5-seed A1 mismatch: {a1_mean5}"
    assert abs(a8_mean5 - 0.0006233) < 2e-6, f"5-seed A8 mismatch: {a8_mean5}"
    print(f"  [5-SEED REF VERIFY PASS] A0={a0_mean5*1e6:.2f} | A1={a1_mean5*1e6:.2f} | A8={a8_mean5*1e6:.2f} (x1e-6)", flush=True)

    ns6_m = valid_m & (ds_va != "Stanford_2")
    st2_m = valid_m & (ds_va == "Stanford_2")

    summary_rows: List[Dict[str, Any]] = []
    domain_rows: List[Dict[str, Any]] = []
    boot_rows: List[Dict[str, Any]] = []

    a0_mat = mats5["A0"]
    for mk in ALL_5SEED_MODELS:
        mat = mats5[mk]  # [5, 183]
        seed_mses = [float(mat[i, valid_m].mean()) * 1e6 for i in range(len(SEEDS_5))]
        seed_mapes = [float(evals5[mk][sd]["overall"]["point_mape_pct"]) for sd in SEEDS_5]
        seed_macros = [float(evals5[mk][sd]["macro_ds_mse"]) * 1e6 for sd in SEEDS_5]
        seed_ns6 = [float(mat[i, ns6_m].mean()) * 1e6 for i in range(len(SEEDS_5))]
        seed_st2 = [float(mat[i, st2_m].mean()) * 1e6 for i in range(len(SEEDS_5))]

        # Domain 5-seed means & Worst-Domain MSE
        dom_means_5 = {ds: float(mat[:, valid_m & (ds_va == ds)].mean()) * 1e6 for ds in ds_names}
        worst_dom_name = max(ds_names, key=lambda d: dom_means_5[d])
        worst_dom_mean = dom_means_5[worst_dom_name]
        per_seed_worst = [
            max(float(mat[i, valid_m & (ds_va == ds)].mean()) * 1e6 for ds in ds_names)
            for i in range(len(SEEDS_5))
        ]

        if mk != "A0":
            b_all = _paired_bootstrap_dual_mode(a0_mat[:, valid_m], mat[:, valid_m], ac_va[valid_m])
            b_ns6 = _paired_bootstrap_dual_mode(a0_mat[:, ns6_m], mat[:, ns6_m], ac_va[ns6_m])
            b_st2 = _paired_bootstrap_dual_mode(a0_mat[:, st2_m], mat[:, st2_m], ac_va[st2_m])
            for sc_nm, b_d in (("ALL_7_DOMAINS", b_all), ("NON_STANFORD_6", b_ns6), ("STANFORD_2", b_st2)):
                boot_rows.append({"comparison": f"{mk} vs A0", "scope": sc_nm, **b_d})
        else:
            b_all = {
                "diff_cand_minus_ref_x1e6": 0.0,
                "rel_change_pct": 0.0,
                "ref_seed_wins_over_cand": "-",
                "fixed_ci95_rel_lo_pct": 0.0,
                "fixed_ci95_rel_hi_pct": 0.0,
                "fixed_boot_cand_worse_share_pct": 0.0,
                "joint_ci95_rel_lo_pct": 0.0,
                "joint_ci95_rel_hi_pct": 0.0,
                "joint_boot_cand_worse_share_pct": 0.0,
            }

        summary_rows.append({
            "model": mk,
            "display_name": MODEL_META[mk]["display_name"],
            "total_params": MODEL_META[mk]["total_params"],
            "infer_params": MODEL_META[mk]["infer_params"],
            "backbone_params": MODEL_META[mk]["backbone_params"],
            "mse_mean_x1e6": round(float(np.mean(seed_mses)), 2),
            "mse_sd_x1e6": round(float(np.std(seed_mses, ddof=1)), 2),
            "s7_mse_x1e6": round(seed_mses[0], 2),
            "s42_mse_x1e6": round(seed_mses[1], 2),
            "s123_mse_x1e6": round(seed_mses[2], 2),
            "s2024_mse_x1e6": round(seed_mses[3], 2),
            "s3407_mse_x1e6": round(seed_mses[4], 2),
            "point_mape_mean_pct": round(float(np.mean(seed_mapes)), 4),
            "point_mape_sd_pct": round(float(np.std(seed_mapes, ddof=1)), 4),
            "macro_ds_mean_x1e6": round(float(np.mean(seed_macros)), 2),
            "macro_ds_sd_x1e6": round(float(np.std(seed_macros, ddof=1)), 2),
            "non_stanford_6_mean_x1e6": round(float(np.mean(seed_ns6)), 2),
            "non_stanford_6_sd_x1e6": round(float(np.std(seed_ns6, ddof=1)), 2),
            "stanford_2_mean_x1e6": round(float(np.mean(seed_st2)), 2),
            "stanford_2_sd_x1e6": round(float(np.std(seed_st2, ddof=1)), 2),
            "worst_domain_name": worst_dom_name,
            "worst_domain_5seed_mean_x1e6": round(worst_dom_mean, 2),
            "per_seed_worst_domain_mean_x1e6": round(float(np.mean(per_seed_worst)), 2),
            "delta_vs_a0_x1e6": b_all["diff_cand_minus_ref_x1e6"],
            "rel_change_vs_a0_pct": b_all["rel_change_pct"],
            "a0_seed_wins": b_all["ref_seed_wins_over_cand"],
            "fixed_ci95_rel_lo_pct": b_all["fixed_ci95_rel_lo_pct"],
            "fixed_ci95_rel_hi_pct": b_all["fixed_ci95_rel_hi_pct"],
            "fixed_boot_cand_worse_share_pct": b_all["fixed_boot_cand_worse_share_pct"],
            "joint_ci95_rel_lo_pct": b_all["joint_ci95_rel_lo_pct"],
            "joint_ci95_rel_hi_pct": b_all["joint_ci95_rel_hi_pct"],
            "joint_boot_cand_worse_share_pct": b_all["joint_boot_cand_worse_share_pct"],
        })

        # Per-domain rows (7 domains + NON_STANFORD_6 + ALL_7_DOMAINS)
        for scope_nm, smask in [(d, valid_m & (ds_va == d)) for d in ds_names] + [
            ("NON_STANFORD_6", ns6_m),
            ("ALL_7_DOMAINS", valid_m),
        ]:
            s_vals = [float(mat[i, smask].mean()) * 1e6 for i in range(len(SEEDS_5))]
            a0_vals = [float(a0_mat[i, smask].mean()) * 1e6 for i in range(len(SEEDS_5))]
            m_val = float(np.mean(s_vals))
            a0_m = float(np.mean(a0_vals))
            a0_wins_sc = int(np.sum(np.array(a0_vals) < np.array(s_vals)))
            domain_rows.append({
                "model": mk,
                "display_name": MODEL_META[mk]["display_name"],
                "domain": scope_nm,
                "n_cells": int(smask.sum()),
                "mean_mse_x1e6": round(m_val, 2),
                "sd_mse_x1e6": round(float(np.std(s_vals, ddof=1)), 2),
                "s7": round(s_vals[0], 2),
                "s42": round(s_vals[1], 2),
                "s123": round(s_vals[2], 2),
                "s2024": round(s_vals[3], 2),
                "s3407": round(s_vals[4], 2),
                "delta_vs_a0_x1e6": round(m_val - a0_m, 2),
                "rel_change_vs_a0_pct": round(100.0 * (m_val - a0_m) / max(a0_m, 1e-12), 2),
                "a0_seed_wins": "-" if mk == "A0" else f"{a0_wins_sc}/5",
            })

    # Extra pairwise cross-comparisons among P0 models (5-seed)
    for ref_k, cand_k in (("G7", "G2"), ("G7", "G3"), ("G2", "G3")):
        for sc_nm, smask in (("ALL_7_DOMAINS", valid_m), ("NON_STANFORD_6", ns6_m), ("STANFORD_2", st2_m)):
            boot_rows.append({
                "comparison": f"{cand_k} vs {ref_k}",
                "scope": sc_nm,
                **_paired_bootstrap_dual_mode(mats5[ref_k][:, smask], mats5[cand_k][:, smask], ac_va[smask]),
            })

    _write_csv(out_dir / "arch_attribution_final_summary.csv", summary_rows)
    _write_csv(out_dir / "arch_attribution_final_per_domain.csv", domain_rows)
    _write_csv(out_dir / "arch_attribution_final_bootstrap.csv", boot_rows)

    # Also collect aux vRMSE & train logs for new G2/G3/G7 runs
    train_meta: Dict[str, Any] = {}
    for var in P0_VARIANTS:
        train_meta[var] = {}
        for sd in SEEDS_5:
            lp = (
                base_root / "runs/phase_arch_attribution" / f"{var}_s{sd}_train_log.json"
                if sd in SEEDS_2
                else final_runs / f"{var}_s{sd}_train_log.json"
            )
            if lp.exists():
                lg = json.loads(lp.read_text(encoding="utf-8"))
                train_meta[var][f"s{sd}"] = {
                    "log_path": str(lp),
                    "log_sha256": _sha256_file(lp),
                    "ckpt_sha256": lg.get("ckpt_sha256"),
                    "val_v_rmse_mv": lg.get("val_v_rmse_mv"),
                    "train_sec": lg.get("train_sec"),
                    "peak_vram_gb": lg.get("train_peak_vram_gb"),
                }

    write_strict_json(out_dir / "arch_attribution_final_receipt.json", {
        "phase": "Phase Arch-Attribution-Final (Stage 0 G1/G7 Audit + 5-Seed G2/G3/G7 Verification)",
        "test_accessed": False,
        "zero_retrain_historical": True,
        "seeds_5": list(SEEDS_5),
        "n_bootstrap": N_BOOT,
        "boot_seed": BOOT_SEED,
        "train_ordered_id_sha256": data["tr_sha"],
        "val_ordered_id_sha256": data["va_sha"],
        "cache_sha256": {
            "bundle": _sha256_file(Path(args.bundle)),
            "intramamba_npz": _sha256_file(Path(args.intramamba_npz)),
        },
        "reused_and_new_predictions": files5,
        "p0_train_logs_meta": train_meta,
        "output_csv_sha256": {
            fn: _sha256_file(out_dir / fn)
            for fn in (
                "arch_attribution_final_summary.csv",
                "arch_attribution_final_per_domain.csv",
                "arch_attribution_final_bootstrap.csv",
            )
        },
    })

    print("\n=== 5-SEED FINAL SUMMARY (Cell Change MSE x1e-6) ===", flush=True)
    for r in summary_rows:
        print(
            f"  {r['model']:3s} | {r['mse_mean_x1e6']:6.2f} +/- {r['mse_sd_x1e6']:5.2f} "
            f"[{r['s7_mse_x1e6']:.1f}, {r['s42_mse_x1e6']:.1f}, {r['s123_mse_x1e6']:.1f}, {r['s2024_mse_x1e6']:.1f}, {r['s3407_mse_x1e6']:.1f}] | "
            f"NS6={r['non_stanford_6_mean_x1e6']:6.2f} | ST2={r['stanford_2_mean_x1e6']:7.2f} | "
            f"Worst={r['worst_domain_5seed_mean_x1e6']:7.2f}({r['worst_domain_name']}) | "
            f"vsA0={r['rel_change_vs_a0_pct']:+6.2f}% ({r['a0_seed_wins']}) | "
            f"FixCI=[{r['fixed_ci95_rel_lo_pct']:+.2f},{r['fixed_ci95_rel_hi_pct']:+.2f}] "
            f"JntCI=[{r['joint_ci95_rel_lo_pct']:+.2f},{r['joint_ci95_rel_hi_pct']:+.2f}]",
            flush=True,
        )
    print(f"\n[STAGE2_EVAL_DONE] Saved all final CSVs & receipt to {out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase Arch-Attribution-Final")
    ap.add_argument("--mode", type=str, required=True, choices=["stage0", "precheck", "train", "evaluate"])
    ap.add_argument("--variant", type=str, default="G2")
    ap.add_argument("--only-seed", type=int, default=7)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-gpu", type=str, default="RTX A6000")
    ap.add_argument("--base-root", type=str, default="/data1/chen_home/phase6_ce_mamba")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--meta", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/phase3x_raw_meta_ir.pt")
    ap.add_argument("--temp", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/d3_causal_temp_notest.npz")
    ap.add_argument("--intramamba-npz", type=str, default="/data1/chen_home/phase6_ce_mamba/cache/intramamba_cache_notest.npz")
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_arch_attribution_final")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_arch_attribution_final")
    args = ap.parse_args()

    device = resolve_and_verify_device(args.device, require_gpu=True, expected_gpu_substr=args.expected_gpu)
    print(f"[ENV] host={socket.gethostname()} | device={device} ({torch.cuda.get_device_name(device.index or 0)}) | mode={args.mode}", flush=True)
    data = _load_common_data(args, device)

    if args.mode == "stage0":
        run_stage0(args, data)
    elif args.mode == "precheck":
        run_precheck(args, data, device)
    elif args.mode == "train":
        run_train(args, data, device)
    elif args.mode == "evaluate":
        run_evaluate(args, data)


if __name__ == "__main__":
    main()

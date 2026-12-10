#!/usr/bin/env python3
"""Phase IntraMamba-Final Stage 4: Unified 9-Model Evaluation & Delivery Tables.

Reuses certified historical predictions for CE0, Arm B, M0, A0, A1, A2, A3 and combines with
newly trained A4 and BatteryMFormer-Full-V10 (ZERO Test_171 access).

Outputs to reports/phase_intramamba_final/:
  - unified_summary.csv (ALL_S + per-prefix S={10,25,50,100}, Cell/Point Change MSE, MAE, MAPE, RMSE, MacroDS, per-seed, compute)
  - unified_by_dataset.csv (all 9 models x 10 domains)
  - unified_horizons.csv (h=100/500/1000 & ALL_FUTURE between-bias, within-MSE, within-Spearman)
  - unified_paired_bootstrap.csv (key pairwise Cluster Bootstrap 95% CIs across all 9 models)
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

from scripts.phase6.common import (
    PREFIX_GRID,
    compute_fixed_horizon_metrics,
    compute_ordered_id_sha256,
    summarize_dataset_equal,
    write_strict_json,
)
from scripts.phase_intramamba_final.stage1_zero_retrain_audit import _per_cell_prefix_metrics
from scripts.phase_q1.run_phase_q1 import SEEDS, _write_csv, evaluate_predictions_full
from scripts.phaseband_mamba_phase2b.closure_audit import paired_cluster_bootstrap

MODEL_ORDER = (
    "CE0",
    "Arm_B",
    "M0",
    "A0",
    "A1",
    "A2",
    "A3",
    "A4",
    "BatteryMFormer-Full-V10",
)


def _find_csgel_pair(csgel_dir: Path, va_sp: Dict[str, Any], anchor_va: np.ndarray) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Select the certified CSGEL VAL NPZ whose CE0 & Arm B match historical 0.0008253 / 0.0007879."""
    best_a, best_b = None, None
    best_err = float("inf")
    for p_a in sorted(csgel_dir.glob("A_full578_val_*.npz")):
        suffix = p_a.name.replace("A_full578_val_", "")
        p_bc = csgel_dir / f"BC_full578_val_{suffix}"
        if not p_bc.exists():
            continue
        za = np.load(p_a, allow_pickle=False)
        zbc = np.load(p_bc, allow_pickle=False)
        pa = {42: za["s42_delta"].astype(np.float32), 2024: za["s2024_delta"].astype(np.float32)}
        pb = {42: zbc["B_s42_delta"].astype(np.float32), 2024: zbc["B_s2024_delta"].astype(np.float32)}
        ev_a = evaluate_predictions_full(pa, va_sp, anchor_va)["pooled_mean"]["overall"]["cell_change_mse"]
        ev_b = evaluate_predictions_full(pb, va_sp, anchor_va)["pooled_mean"]["overall"]["cell_change_mse"]
        err = abs(ev_a - 0.0008253) + abs(ev_b - 0.0007879)
        if err < best_err:
            best_err = err
            best_a, best_b = pa, pb
    assert best_a is not None and best_b is not None, f"Could not load CE0/Arm B from {csgel_dir}"
    return best_a, best_b


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase IntraMamba-Final Stage 4: Unified 9-Model Summary")
    ap.add_argument("--bundle", type=str, required=True)
    ap.add_argument("--csgel-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/csgel")
    ap.add_argument("--phy-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_phy_mamba")
    ap.add_argument("--intra-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_intramamba")
    ap.add_argument("--bmf-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_intramamba_bmf")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_intramamba_final")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    va_sp = bundle["val"]
    va_sha = compute_ordered_id_sha256(va_sp["file_name"])
    va_tag = va_sha[:12]
    ds_va = list(va_sp["dataset"])
    anchor_va = np.stack([bundle["raw_r3_va"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float64)
    anc_by_S = {S: anchor_va[:, si] for si, S in enumerate(PREFIX_GRID)}

    # Load all 9 models' VAL_183 predictions
    ce0_p, armb_p = _find_csgel_pair(Path(args.csgel_runs_dir), va_sp, anchor_va)
    preds: Dict[str, Dict[int, np.ndarray]] = {"CE0": ce0_p, "Arm_B": armb_p}

    preds["M0"] = {
        sd: np.load(Path(args.phy_runs_dir) / f"M0_s{sd}_val_{va_tag}.npz", allow_pickle=False)["delta_pred"].astype(np.float32)
        for sd in SEEDS
    }
    for arm in ("A0", "A1", "A2", "A3", "A4"):
        preds[arm] = {
            sd: np.load(Path(args.intra_runs_dir) / f"{arm}_s{sd}_val_{va_tag}.npz", allow_pickle=False)["delta_pred"].astype(np.float32)
            for sd in SEEDS
        }
    preds["BatteryMFormer-Full-V10"] = {
        sd: np.load(Path(args.bmf_runs_dir) / f"BMF_Full_V10_s{sd}_val_{va_tag}.npz", allow_pickle=False)["delta_pred"].astype(np.float32)
        for sd in SEEDS
    }

    # Load compute metadata from Stage 1 / Stage 2 / Stage 3 receipts + historical Phase IntraMamba summary
    compute_meta: Dict[str, Dict[str, Any]] = {
        "CE0": {"train_params": 11524, "infer_params": 11524, "train_sec_mean": "", "infer_ms": "", "peak_vram_mb": ""},
        "Arm_B": {"train_params": 12456, "infer_params": 12456, "train_sec_mean": "", "infer_ms": "", "peak_vram_mb": ""},
        "M0": {"train_params": 147574, "infer_params": 147574, "train_sec_mean": 77.0, "infer_ms": "", "peak_vram_mb": 1068.0},
    }
    s1_json_path = out_dir / "stage1_diagnostics_summary.json"
    if s1_json_path.exists():
        s1_j = json.loads(s1_json_path.read_text(encoding="utf-8"))
        for arm in ("A0", "A1", "A2", "A3"):
            rows = [r for r in s1_j["stage1_0_verification"] if r["arm"] == arm]
            if rows:
                compute_meta[arm] = {
                    "train_params": rows[0]["train_params"],
                    "infer_params": rows[0]["infer_params"],
                    "train_sec_mean": "",
                    "infer_ms": round(float(np.mean([r["val_infer_total_ms"] for r in rows])), 2),
                    "peak_vram_mb": round(float(np.max([r["val_infer_peak_vram_mb"] for r in rows])), 1),
                }
    # Fill A0..A3 train_sec & train VRAM from Phase IntraMamba historical summary if present
    hist_intra_csv = Path("/data1/chen_home/phase6_ce_mamba/reports/phase_intramamba/intramamba_summary.csv")
    if hist_intra_csv.exists():
        import csv
        with hist_intra_csv.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("S") == "ALL_S" and r.get("arm") in compute_meta:
                    if r.get("mean_train_sec"):
                        compute_meta[r["arm"]]["train_sec_mean"] = float(r["mean_train_sec"])
                    if r.get("peak_mem_mb"):
                        compute_meta[r["arm"]]["train_peak_vram_mb"] = float(r["peak_mem_mb"])

    s2_json_path = out_dir / "stage2_a4_summary.json"
    if s2_json_path.exists():
        s2_j = json.loads(s2_json_path.read_text(encoding="utf-8"))
        rows = s2_j["a4_compute_stats"]
        compute_meta["A4"] = {
            "train_params": rows[0]["train_params"],
            "infer_params": rows[0]["infer_params"],
            "train_sec_mean": round(float(np.mean([r["train_sec"] for r in rows])), 2),
            "train_peak_vram_mb": round(float(np.max([r["train_peak_vram_mb"] for r in rows])), 1),
            "infer_ms": round(float(np.mean([r["val_infer_total_ms"] for r in rows])), 2),
            "peak_vram_mb": round(float(np.max([r["val_infer_peak_vram_mb"] for r in rows])), 1),
        }

    s3_json_path = out_dir / "stage3_bmf_repro_receipt.json"
    if s3_json_path.exists():
        s3_j = json.loads(s3_json_path.read_text(encoding="utf-8"))
        rows = s3_j["runs"]
        compute_meta["BatteryMFormer-Full-V10"] = {
            "train_params": rows[0]["total_train_params"],
            "infer_params": rows[0]["active_infer_params"],
            "train_sec_mean": round(float(np.mean([r["train_sec"] for r in rows])), 2),
            "train_peak_vram_mb": round(float(np.max([r["train_peak_vram_mb"] for r in rows])), 1),
            "infer_ms": round(float(np.mean([r["val_infer_total_ms"] for r in rows])), 2),
            "peak_vram_mb": round(float(np.max([r["val_infer_peak_vram_mb"] for r in rows])), 1),
        }

    # Evaluate all 9 models uniformly
    summary_rows: List[Dict[str, Any]] = []
    by_ds_rows: List[Dict[str, Any]] = []
    hz_rows: List[Dict[str, Any]] = []
    cell_vecs: Dict[str, np.ndarray] = {}

    for name in MODEL_ORDER:
        ev = evaluate_predictions_full(preds[name], va_sp, anchor_va)
        pm = ev["pooled_mean"]["overall"]
        mm = ev["mae_mean"]
        p42 = ev["pooled_by_seed"][42]["overall"]
        p24 = ev["pooled_by_seed"][2024]["overall"]
        mds42 = summarize_dataset_equal(ev["pooled_by_seed"][42])
        mds24 = summarize_dataset_equal(ev["pooled_by_seed"][2024])
        cm_meta = compute_meta.get(name, {})

        # Cell-level vector for paired Cluster Bootstrap
        c42 = np.nanmean(_per_cell_prefix_metrics(preds[name][42], va_sp, anchor_va)["cell_mse"], axis=1)
        c24 = np.nanmean(_per_cell_prefix_metrics(preds[name][2024], va_sp, anchor_va)["cell_mse"], axis=1)
        cell_vecs[name] = 0.5 * (c42 + c24)

        summary_rows.append({
            "model": name,
            "S": "ALL_S",
            "train_params": cm_meta.get("train_params", ""),
            "infer_params": cm_meta.get("infer_params", ""),
            "cell_change_mse": round(float(pm["cell_change_mse"]), 7),
            "point_change_mse": round(float(pm["point_change_mse"]), 7),
            "point_rmse": round(math.sqrt(float(pm["point_change_mse"])), 6),
            "cell_mae": round(float(mm["cell_mae"]), 5),
            "point_mae": round(float(mm["point_mae"]), 5),
            "cell_mape_pct": round(float(pm["cell_mape_pct"]), 4),
            "point_mape_pct": round(float(pm["point_mape_pct"]), 4),
            "macro_ds_cell_mse": round(0.5 * (mds42["macro_ds_cell_chg_mse"] + mds24["macro_ds_cell_chg_mse"]), 7),
            "macro_ds_point_mape_pct": round(0.5 * (mds42["macro_ds_point_mape_pct"] + mds24["macro_ds_point_mape_pct"]), 4),
            "seed42_cell_mse": round(float(p42["cell_change_mse"]), 7),
            "seed2024_cell_mse": round(float(p24["cell_change_mse"]), 7),
            "seed42_point_mape": round(float(p42["point_mape_pct"]), 4),
            "seed2024_point_mape": round(float(p24["point_mape_pct"]), 4),
            "seed42_macro_ds_mse": round(float(mds42["macro_ds_cell_chg_mse"]), 7),
            "seed2024_macro_ds_mse": round(float(mds24["macro_ds_cell_chg_mse"]), 7),
            "train_sec_mean": cm_meta.get("train_sec_mean", ""),
            "train_peak_vram_mb": cm_meta.get("train_peak_vram_mb", ""),
            "val_infer_ms": cm_meta.get("infer_ms", ""),
            "val_infer_peak_vram_mb": cm_meta.get("peak_vram_mb", ""),
        })

        for S in PREFIX_GRID:
            ovS = ev["by_S_mean"][S]["overall"]
            mS = ev["mae_by_S_mean"][S]
            summary_rows.append({
                "model": name,
                "S": f"S={S}",
                "train_params": cm_meta.get("train_params", ""),
                "infer_params": cm_meta.get("infer_params", ""),
                "cell_change_mse": round(float(ovS["cell_change_mse"]), 7),
                "point_change_mse": round(float(ovS["point_change_mse"]), 7),
                "point_rmse": round(math.sqrt(float(ovS["point_change_mse"])), 6),
                "cell_mae": round(float(mS["cell_mae"]), 5),
                "point_mae": round(float(mS["point_mae"]), 5),
                "cell_mape_pct": round(float(ovS["cell_mape_pct"]), 4),
                "point_mape_pct": round(float(ovS["point_mape_pct"]), 4),
                "macro_ds_cell_mse": "",
                "macro_ds_point_mape_pct": "",
                "seed42_cell_mse": round(float(ev["evals_by_seed"][42][S]["overall"]["cell_change_mse"]), 7),
                "seed2024_cell_mse": round(float(ev["evals_by_seed"][2024][S]["overall"]["cell_change_mse"]), 7),
                "seed42_point_mape": round(float(ev["evals_by_seed"][42][S]["overall"]["point_mape_pct"]), 4),
                "seed2024_point_mape": round(float(ev["evals_by_seed"][2024][S]["overall"]["point_mape_pct"]), 4),
                "seed42_macro_ds_mse": "",
                "seed2024_macro_ds_mse": "",
                "train_sec_mean": "",
                "train_peak_vram_mb": "",
                "val_infer_ms": "",
                "val_infer_peak_vram_mb": "",
            })

        # Per-dataset
        for ds, dv in sorted(ev["pooled_mean"]["by_dataset"].items()):
            by_ds_rows.append({
                "model": name,
                "dataset": ds,
                "cell_change_mse": round(float(dv["cell_change_mse"]), 7),
                "point_change_mse": round(float(dv["point_change_mse"]), 7),
                "point_rmse": round(math.sqrt(float(dv["point_change_mse"])), 6),
                "point_mape_pct": round(float(dv["point_mape_pct"]), 4),
                "cell_mae": round(float(mm["by_dataset"][ds]["cell_mae"]), 5),
                "point_mae": round(float(mm["by_dataset"][ds]["point_mae"]), 5),
            })

        # Fixed horizons (ALL_VALID_DS)
        h42 = {
            (r["S"], r["horizon"]): r
            for r in compute_fixed_horizon_metrics(va_sp, {S: preds[name][42][:, si, :] for si, S in enumerate(PREFIX_GRID)}, anc_by_S, arm=name)
            if r["subset"] == "ALL_VALID_DS"
        }
        h24 = {
            (r["S"], r["horizon"]): r
            for r in compute_fixed_horizon_metrics(va_sp, {S: preds[name][2024][:, si, :] for si, S in enumerate(PREFIX_GRID)}, anc_by_S, arm=name)
            if r["subset"] == "ALL_VALID_DS"
        }
        for (S, h_lbl), r42 in sorted(h42.items()):
            r24 = h24[(S, h_lbl)]
            hz_rows.append({
                "model": name,
                "S": S,
                "horizon": h_lbl,
                "n_valid_cells": int(r42["n_valid_cells"]),
                "total_mse": round(0.5 * (float(r42["total_mse"]) + float(r24["total_mse"])), 7),
                "between_bias_mse": round(0.5 * (float(r42["between_bias_mse"]) + float(r24["between_bias_mse"])), 7),
                "within_demeaned_mse": round(0.5 * (float(r42["within_demeaned_mse"]) + float(r24["within_demeaned_mse"])), 7),
                "within_spearman_macro": round(0.5 * (float(r42["within_spearman_macro"]) + float(r24["within_spearman_macro"])), 4),
            })

        print(
            f"  {name:24s} | CellMSE={pm['cell_change_mse']:.6f} | PtMSE={pm['point_change_mse']:.6f} | "
            f"PtMAPE={pm['point_mape_pct']:.4f}% | PtMAE={mm['point_mae']:.5f} | "
            f"MacroDS={0.5 * (mds42['macro_ds_cell_chg_mse'] + mds24['macro_ds_cell_chg_mse']):.6f}"
        )

    # Paired Cluster Bootstrap across key pairs
    pairs = [
        ("A4", "A1"),
        ("A4", "A3"),
        ("A4", "A2"),
        ("A4", "A0"),
        ("A4", "M0"),
        ("A4", "Arm_B"),
        ("A4", "CE0"),
        ("A3", "A2"),
        ("A3", "A1"),
        ("A3", "M0"),
        ("A2", "A1"),
        ("A1", "A0"),
        ("A4", "BatteryMFormer-Full-V10"),
        ("A3", "BatteryMFormer-Full-V10"),
        ("A2", "BatteryMFormer-Full-V10"),
        ("A1", "BatteryMFormer-Full-V10"),
        ("M0", "BatteryMFormer-Full-V10"),
        ("Arm_B", "BatteryMFormer-Full-V10"),
        ("CE0", "BatteryMFormer-Full-V10"),
    ]
    ac_va = va_sp["aging_condition_id"].numpy()
    boot_rows = []
    for cand, base in pairs:
        bs = paired_cluster_bootstrap(cell_vecs[base], cell_vecs[cand], ac_va, n_boot=10000, seed=2026)
        boot_rows.append({
            "comparison": f"{cand} vs {base}",
            "base_cell_mse": round(float(bs["a1_mean"]), 7),
            "cand_cell_mse": round(float(bs["arm_mean"]), 7),
            "paired_diff_base_minus_cand": round(float(bs["paired_diff_mean"]), 7),
            "rel_imp_pct": round(float(bs["rel_imp_pct"]), 3),
            "ci95_rel_lo_pct": round(float(bs["rel_ci_95_lo_pct"]), 3),
            "ci95_rel_hi_pct": round(float(bs["rel_ci_95_hi_pct"]), 3),
            "prob_positive_pct": round(float(bs["prob_positive_pct"]), 2),
            "improved_cell_pct": round(float(bs["improved_cell_pct"]), 2),
        })

    _write_csv(out_dir / "unified_summary.csv", summary_rows)
    _write_csv(out_dir / "unified_by_dataset.csv", by_ds_rows)
    _write_csv(out_dir / "unified_horizons.csv", hz_rows)
    _write_csv(out_dir / "unified_paired_bootstrap.csv", boot_rows)
    print(f"\n[STAGE4_TABLES_DONE] Wrote unified CSVs to {out_dir}")


if __name__ == "__main__":
    main()

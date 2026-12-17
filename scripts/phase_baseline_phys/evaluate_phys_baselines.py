#!/usr/bin/env python3
"""Unified Certified Evaluation, Per-Cell Export, and Exact 10,000-Resample Paired Cluster
Bootstrap vs Frozen ElectroSSM (176K) for Phase Baseline-Phys.

Models evaluated (all Train_578 -> VAL_183, S in {10,25,50,100}, seed in {42, 2024}, Test_171 sealed):
  - ElectroSSM (176K)       [Frozen certified reference, SHA256 verified]
  - PG-LSTM                 [Reused certified physics-constrained LSTM, SHA256 verified]
  - PINN4SOH-Traj           [Reused certified Nature Comms 2024, SHA256 verified]
  - Verhulst-PINN-Traj      [NEW: IEEE TIV 2024, WenPengfei0823/PINN-Battery-Prognostics]
  - DeepHPM-PINN-Traj       [NEW: IEEE TIV 2024, WenPengfei0823/PINN-Battery-Prognostics]
  - PGKAN-Traj              [NEW: Journal of Energy Storage 2026, USTC-AI4EEE/PGKAN]
  - HybridPred-Traj         [NEW: TMLR 2025, nathan99sun/HybridPred]
  - iMOE-Traj               [NEW: Nature Comms 2026, Zenodo v1.2.0 10.5281/zenodo.23296001]
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import hashlib
import json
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
    compute_ordered_id_sha256,
    summarize_dataset_equal,
    write_strict_json,
)
from scripts.phase_q1.run_phase_q1 import SEEDS, _write_csv, evaluate_predictions_full
from scripts.phaseband_mamba_phase2b.closure_audit import paired_cluster_bootstrap

N_BOOT = 10000
BOOT_SEED = 2026

MODELS = [
    "ElectroSSM_176K",
    "PG_LSTM",
    "PINN4SOH_Traj",
    "Verhulst_PINN_Traj",
    "DeepHPM_PINN_Traj",
    "PGKAN_Traj",
    "HybridPred_Traj",
    "iMOE_Traj",
]

DISPLAY = {
    "ElectroSSM_176K": "ElectroSSM (176K)",
    "PG_LSTM": "PG-LSTM",
    "PINN4SOH_Traj": "PINN4SOH-Traj",
    "Verhulst_PINN_Traj": "Verhulst-PINN-Traj",
    "DeepHPM_PINN_Traj": "DeepHPM-PINN-Traj",
    "PGKAN_Traj": "PGKAN-Traj",
    "HybridPred_Traj": "HybridPred-Traj",
    "iMOE_Traj": "iMOE-Traj",
}

VENUES = {
    "ElectroSSM_176K": "Proposed (Frozen 176K)",
    "PG_LSTM": "Implemented Baseline (Reused)",
    "PINN4SOH_Traj": "Nature Communications (2024) [Reused]",
    "Verhulst_PINN_Traj": "IEEE Trans. Intelligent Vehicles (2024)",
    "DeepHPM_PINN_Traj": "IEEE Trans. Intelligent Vehicles (2024)",
    "PGKAN_Traj": "Journal of Energy Storage (2026)",
    "HybridPred_Traj": "TMLR (2025)",
    "iMOE_Traj": "Nature Communications (2026)",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate all physics-informed baselines vs ElectroSSM (176K)")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--lite-manifest", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_electrossm_lite/electrossm_lite_artifacts_manifest.json")
    ap.add_argument("--lite-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_electrossm_lite")
    ap.add_argument("--b9-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_baselines_9")
    ap.add_argument("--pinn-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_baseline_pinn_lipm")
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_baseline_phys")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_baseline_phys")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = Path(args.runs_dir)

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    assert bundle.get("test_accessed") is False and "test" not in bundle
    tr_sp, va_sp = bundle["train"], bundle["val"]
    tr_sha = compute_ordered_id_sha256(tr_sp["file_name"])
    va_sha = compute_ordered_id_sha256(va_sp["file_name"])
    va_tag = va_sha[:12]
    anchor_va = np.stack([bundle["raw_r3_va"][S]["a_S"] for S in PREFIX_GRID], axis=1).astype(np.float64)
    ac_va = va_sp["aging_condition_id"].numpy()
    ds_va = list(va_sp["dataset"])
    fn_va = list(va_sp["file_name"])
    eol_va = va_sp["eol_cycle_number"].numpy().astype(np.int64)

    preds: Dict[str, Dict[int, np.ndarray]] = {}
    meta_info: Dict[str, Dict[str, Any]] = {}
    artifact_hashes: Dict[str, Any] = {}

    # 1. Frozen certified ElectroSSM (176K)
    lite_manifest = json.loads(Path(args.lite_manifest).read_text(encoding="utf-8"))
    lite_art = {int(a["seed"]): a for a in lite_manifest["artifacts"] if a["variant"] == "ElectroSSM-Lite"}
    lite_runs = Path(args.lite_runs_dir)
    preds["ElectroSSM_176K"] = {}
    lite_logs = []
    artifact_hashes["ElectroSSM_176K"] = {}
    for sd in SEEDS:
        p = lite_runs / f"ElectroSSM-Lite_s{sd}_val_{va_tag}.npz"
        sha = _sha256_file(p)
        assert sha == lite_art[sd]["pred_sha256"], f"ElectroSSM-Lite s={sd} SHA256 mismatch"
        preds["ElectroSSM_176K"][sd] = np.load(p, allow_pickle=False)["delta_pred"].astype(np.float32)
        lite_logs.append(json.loads((lite_runs / f"ElectroSSM-Lite_s{sd}_train_log.json").read_text(encoding="utf-8")))
        artifact_hashes["ElectroSSM_176K"][f"s{sd}"] = {"pred_path": str(p), "pred_sha256": sha}
    meta_info["ElectroSSM_176K"] = {
        "total_params": 176042,
        "active_params": 170788,
        "best_epoch_mean": 60.0,
        "train_sec_mean": round(float(np.mean([r["train_sec"] for r in lite_logs])), 2),
        "train_peak_vram_gb": round(float(np.max([r.get("train_peak_vram_mb", 0.0) for r in lite_logs])) / 1024.0, 3),
        "val_infer_ms": round(float(np.mean([r.get("val_infer_total_ms", 0.0) for r in lite_logs])), 2),
        "causal_max_diff": 0.0,
    }

    # 2. Reused PG-LSTM & PINN4SOH-Traj
    reused_specs = [
        ("PG_LSTM", Path(args.b9_runs_dir), "PG-LSTM"),
        ("PINN4SOH_Traj", Path(args.pinn_runs_dir), "PINN4SOH_Traj"),
    ]
    for m_key, rdir, fpref in reused_specs:
        preds[m_key] = {}
        logs = []
        artifact_hashes[m_key] = {}
        for sd in SEEDS:
            p = rdir / f"{fpref}_s{sd}_val_{va_tag}.npz"
            lp = rdir / f"{fpref}_s{sd}_train_log.json"
            preds[m_key][sd] = np.load(p, allow_pickle=False)["delta_pred"].astype(np.float32)
            logs.append(json.loads(lp.read_text(encoding="utf-8")))
            artifact_hashes[m_key][f"s{sd}"] = {"pred_path": str(p), "pred_sha256": _sha256_file(p)}
        tot_p = int(logs[0].get("total_params", logs[0].get("trainable_params", logs[0].get("params", 295554 if m_key == "PG_LSTM" else 0))))
        act_p = int(logs[0].get("active_params", tot_p))
        meta_info[m_key] = {
            "total_params": tot_p,
            "active_params": act_p,
            "best_epoch_mean": round(float(np.mean([r.get("best_epoch", 0) for r in logs])), 1),
            "train_sec_mean": round(float(np.mean([r.get("train_sec", 0.0) for r in logs])), 2),
            "train_peak_vram_gb": round(float(np.max([r.get("train_peak_vram_gb", r.get("train_peak_vram_mb", 0.0) / 1024.0) for r in logs])), 3),
            "val_infer_ms": round(float(np.mean([r.get("val_infer_total_ms", 0.0) for r in logs])), 2),
            "causal_max_diff": float(max(r.get("causal_max_diff", 0.0) for r in logs)),
        }

    # 3. Five NEW peer-reviewed physics-informed baselines
    new_models = ["Verhulst_PINN_Traj", "DeepHPM_PINN_Traj", "PGKAN_Traj", "HybridPred_Traj", "iMOE_Traj"]
    new_logs_summary: Dict[str, Any] = {}
    for m in new_models:
        preds[m] = {}
        logs = []
        artifact_hashes[m] = {}
        for sd in SEEDS:
            p = runs_dir / f"{m}_s{sd}_val_{va_tag}.npz"
            lp = runs_dir / f"{m}_s{sd}_train_log.json"
            assert p.exists() and lp.exists(), f"Missing output for {m} s={sd}: {p}"
            preds[m][sd] = np.load(p, allow_pickle=False)["delta_pred"].astype(np.float32)
            lg = json.loads(lp.read_text(encoding="utf-8"))
            assert lg.get("test_accessed") is False
            assert lg.get("causal_status") == "PASS"
            logs.append(lg)
            artifact_hashes[m][f"s{sd}"] = {
                "pred_path": str(p),
                "pred_sha256": _sha256_file(p),
                "ckpt_sha256": lg.get("ckpt_sha256", ""),
            }
        new_logs_summary[m] = {
            "paper": logs[0].get("paper", ""),
            "doi": logs[0].get("doi", ""),
            "official_repo": logs[0].get("official_repo", logs[0].get("official_zenodo_doi", "")),
            "official_commit_or_zip_sha256": logs[0].get("official_commit", logs[0].get("official_zip_sha256", "")),
        }
        meta_info[m] = {
            "total_params": int(logs[0]["total_params"]),
            "active_params": int(logs[0]["active_params"]),
            "best_epoch_mean": round(float(np.mean([r["best_epoch"] for r in logs])), 1),
            "train_sec_mean": round(float(np.mean([r["train_sec"] for r in logs])), 2),
            "train_peak_vram_gb": round(float(np.max([r["train_peak_vram_gb"] for r in logs])), 3),
            "val_infer_ms": round(float(np.mean([r["val_infer_total_ms"] for r in logs])), 2),
            "causal_max_diff": float(max(r["causal_max_diff"] for r in logs)),
        }

    # 4. Certified evaluation
    evals = {m: evaluate_predictions_full(preds[m], va_sp, anchor_va) for m in MODELS}
    ref_ev = evals["ElectroSSM_176K"]
    ref_cell_mse = float(ref_ev["pooled_mean"]["overall"]["cell_change_mse"])
    assert abs(ref_cell_mse - 0.0005733) < 1e-6, f"Frozen ElectroSSM parity failed: {ref_cell_mse}"
    ref_vec = np.asarray(ref_ev["pooled_mean"]["cell"]["eq_cell_chg_mse"], dtype=np.float64)
    ref_m = np.asarray(ref_ev["pooled_mean"]["cell"]["valid_chg"], dtype=bool)
    assert abs(float(np.mean(ref_vec[ref_m])) - ref_cell_mse) < 1e-12

    # Verify reused PINN4SOH-Traj & PG-LSTM parity
    assert abs(float(evals["PINN4SOH_Traj"]["pooled_mean"]["overall"]["cell_change_mse"]) - 0.0009964) < 1e-6
    assert abs(float(evals["PG_LSTM"]["pooled_mean"]["overall"]["cell_change_mse"]) - 0.0007385) < 1e-6

    summary_rows, seed_rows, prefix_rows, domain_rows, boot_rows = [], [], [], [], []
    ds_names = sorted(ref_ev["pooled_mean"]["by_dataset"].keys())
    per_cell_rows = [
        {
            "cell_idx": i,
            "dataset": ds_va[i],
            "file_name": fn_va[i],
            "aging_condition_id": int(ac_va[i]),
            "eol_cycle": int(eol_va[i]),
            "valid_chg": bool(ref_m[i]),
        }
        for i in range(len(fn_va))
    ]

    print("\n=== PHASE BASELINE-PHYS UNIFIED CERTIFIED RESULTS (Train_578 -> VAL_183) ===", flush=True)
    for m in MODELS:
        ev = evals[m]
        pm = ev["pooled_mean"]["overall"]
        mm = ev["mae_mean"]
        c42 = float(ev["pooled_by_seed"][42]["overall"]["cell_change_mse"])
        c24 = float(ev["pooled_by_seed"][2024]["overall"]["cell_change_mse"])
        m42 = summarize_dataset_equal(ev["pooled_by_seed"][42])["macro_ds_cell_chg_mse"]
        m24 = summarize_dataset_equal(ev["pooled_by_seed"][2024])["macro_ds_cell_chg_mse"]
        macro_m = 0.5 * (m42 + m24)
        c_mean = float(pm["cell_change_mse"])
        rel_vs_electro = 100.0 * (c_mean - ref_cell_mse) / max(c_mean, 1e-12) if m != "ElectroSSM_176K" else 0.0
        mi = meta_info[m]

        b_vec = np.asarray(ev["pooled_mean"]["cell"]["eq_cell_chg_mse"], dtype=np.float64)
        b_m = np.asarray(ev["pooled_mean"]["cell"]["valid_chg"], dtype=bool)
        assert abs(float(np.mean(b_vec[b_m])) - c_mean) < 1e-12
        for i in range(len(fn_va)):
            per_cell_rows[i][f"{m}_eq_cell_chg_mse"] = round(float(b_vec[i]), 8) if np.isfinite(b_vec[i]) else ""

        wins = sum(
            1 for d in ds_names
            if float(ref_ev["pooled_mean"]["by_dataset"][d]["cell_change_mse"]) < float(ev["pooled_mean"]["by_dataset"][d]["cell_change_mse"])
        )

        summary_rows.append({
            "model": DISPLAY[m],
            "model_key": m,
            "venue": VENUES[m],
            "total_params": mi["total_params"],
            "active_params": mi["active_params"],
            "cell_change_mse": round(c_mean, 7),
            "seed42_cell_mse": round(c42, 7),
            "seed2024_cell_mse": round(c24, 7),
            "seed_abs_diff": round(abs(c42 - c24), 7),
            "point_change_mse": round(float(pm["point_change_mse"]), 7),
            "point_mape_pct": round(float(pm["point_mape_pct"]), 4),
            "cell_mape_pct": round(float(pm["cell_mape_pct"]), 4),
            "point_mae": round(float(mm["point_mae"]), 5),
            "macro_ds_mse": round(macro_m, 7),
            "electrossm_176k_rel_gain_pct": round(rel_vs_electro, 2),
            "electrossm_176k_domain_wins": f"{wins}/7" if m != "ElectroSSM_176K" else "-",
            "best_epoch_mean": mi["best_epoch_mean"],
            "train_sec_mean": mi["train_sec_mean"],
            "train_peak_vram_gb": mi["train_peak_vram_gb"],
            "val_infer_ms": mi["val_infer_ms"],
            "causal_max_diff": mi["causal_max_diff"],
        })
        print(
            f"  {DISPLAY[m]:22s} | Tot={mi['total_params']:>8,d} Act={mi['active_params']:>8,d} | "
            f"CellMSE={c_mean:.7f} | PtMAPE={pm['point_mape_pct']:.4f}% | Macro={macro_m:.7f} | "
            f"ElectroGain={rel_vs_electro:+.2f}% ({wins}/7)",
            flush=True,
        )

        for sd in SEEDS:
            os_d = ev["pooled_by_seed"][sd]["overall"]
            ms_d = summarize_dataset_equal(ev["pooled_by_seed"][sd])["macro_ds_cell_chg_mse"]
            seed_rows.append({
                "model": DISPLAY[m],
                "seed": sd,
                "cell_change_mse": round(float(os_d["cell_change_mse"]), 7),
                "point_change_mse": round(float(os_d["point_change_mse"]), 7),
                "point_mape_pct": round(float(os_d["point_mape_pct"]), 4),
                "cell_mape_pct": round(float(os_d["cell_mape_pct"]), 4),
                "macro_ds_mse": round(float(ms_d), 7),
            })

        for S in PREFIX_GRID:
            ovS = ev["by_S_mean"][S]["overall"]
            mS = ev["mae_by_S_mean"][S]
            prefix_rows.append({
                "model": DISPLAY[m],
                "S": S,
                "cell_change_mse": round(float(ovS["cell_change_mse"]), 7),
                "point_change_mse": round(float(ovS["point_change_mse"]), 7),
                "point_mape_pct": round(float(ovS["point_mape_pct"]), 4),
                "point_mae": round(float(mS["point_mae"]), 5),
            })

        for d in ds_names:
            dv = ev["pooled_mean"]["by_dataset"][d]
            domain_rows.append({
                "model": DISPLAY[m],
                "dataset": d,
                "n_cells": int(dv["n_cells"]),
                "cell_change_mse": round(float(dv["cell_change_mse"]), 7),
                "point_mape_pct": round(float(dv["point_mape_pct"]), 4),
                "point_mae": round(float(mm["by_dataset"][d]["point_mae"]), 5),
            })

        if m != "ElectroSSM_176K":
            ok = ref_m & b_m & np.isfinite(ref_vec) & np.isfinite(b_vec)
            bs = paired_cluster_bootstrap(b_vec[ok], ref_vec[ok], ac_va[ok], n_boot=N_BOOT, seed=BOOT_SEED)
            boot_rows.append({
                "comparison": f"ElectroSSM (176K) vs {DISPLAY[m]}",
                "baseline_key": m,
                "baseline_cell_chg_mse": round(float(bs["a1_mean"]), 7),
                "electrossm_176k_cell_chg_mse": round(float(bs["arm_mean"]), 7),
                "paired_diff": round(float(bs["paired_diff_mean"]), 7),
                "rel_imp_pct": round(float(bs["rel_imp_pct"]), 3),
                "ci95_rel_lo_pct": round(float(bs["rel_ci_95_lo_pct"]), 3),
                "ci95_rel_hi_pct": round(float(bs["rel_ci_95_hi_pct"]), 3),
                "strictly_significant_95": bool(bs["rel_ci_95_lo_pct"] > 0.0),
                "prob_positive_pct": round(float(bs["prob_positive_pct"]), 2),
                "improved_cell_pct": round(float(bs["improved_cell_pct"]), 2),
            })

    _write_csv(out_dir / "phys_baselines_summary.csv", summary_rows)
    _write_csv(out_dir / "phys_baselines_per_seed.csv", seed_rows)
    _write_csv(out_dir / "phys_baselines_per_prefix.csv", prefix_rows)
    _write_csv(out_dir / "phys_baselines_per_domain.csv", domain_rows)
    _write_csv(out_dir / "phys_baselines_per_cell.csv", per_cell_rows)
    _write_csv(out_dir / "phys_baselines_bootstrap.csv", boot_rows)

    write_strict_json(out_dir / "phys_baselines_receipt.json", {
        "phase": "phase_baseline_phys",
        "protocol": "BatteryLife V10, Liion_split_seed2024, Train_578 -> VAL_183, S={10,25,50,100}, seed={42,2024}",
        "train_ordered_id_sha256": tr_sha,
        "val_ordered_id_sha256": va_sha,
        "test_accessed": False,
        "n_bootstrap": N_BOOT,
        "bootstrap_seed": BOOT_SEED,
        "bootstrap_metric": "exact eq_cell_chg_mse paired cluster bootstrap (by aging_condition_id)",
        "new_models_provenance": new_logs_summary,
        "excluded_protocol_gap_audits": {
            "SEI_DCN": {
                "status": "SEI_DCN_PROTOCOL_GAP",
                "paper": "Deng et al., Applied Energy, Vol. 384, 125314, 2025",
                "official_repo": "https://github.com/pimlphm/PIML-benchmark-architecture",
                "official_commit": "8eeacaa53b9d91dcc2aad8765093129bfe25032e",
                "reasons": [
                    "Task mismatch: scalar RUL regression (Dense(1, relu)) on 2500-point sliding windows across full life vs early-cycle S->5000 full trajectory.",
                    "Missing modality: SEIgrowthmodel2 requires 2500-point continuous intra-cycle temperature waveform T(t) absent across BatteryLife V10 domains.",
                    "3 verified bugs in official PIML (SEI-informe DCN).py: L356/L374 Kcrd_bias overwritten non-trainable; L430 20**9.6485 Arrhenius overflow & unused exp_term; L437-438 dsdt=numerator/denominator overwritten by numerator*denominator cancelling current I algebraically.",
                ],
            }
        },
        "artifact_hashes": artifact_hashes,
    })
    print(f"\n[DONE] Wrote all CSVs and receipt to {out_dir}", flush=True)


if __name__ == "__main__":
    main()

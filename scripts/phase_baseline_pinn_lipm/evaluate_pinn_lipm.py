#!/usr/bin/env python3
"""Stage 3: Unified Evaluation, Per-Cell Export, Exact 10,000-Resample Cluster Bootstrap vs ElectroSSM (176K),
and Complete Repro Receipt for Phase Baseline-PINN-LiPM.

Models evaluated:
  - ElectroSSM (176K) [frozen certified reference from phase_electrossm_lite]
  - PINN4SOH-Traj (seed=42, 2024)
  - LiPM-Scratch (seed=42, 2024)
  - LiPM-TrainOnly (seed=42, 2024)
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

MODELS = ["ElectroSSM_176K", "PINN4SOH_Traj", "LiPM_Scratch", "LiPM_TrainOnly"]
DISPLAY = {
    "ElectroSSM_176K": "ElectroSSM (176K)",
    "PINN4SOH_Traj": "PINN4SOH-Traj",
    "LiPM_Scratch": "LiPM-Scratch",
    "LiPM_TrainOnly": "LiPM-TrainOnly",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate PINN4SOH-Traj, LiPM-Scratch, LiPM-TrainOnly vs ElectroSSM (176K)")
    ap.add_argument("--bundle", type=str, default="/data1/chen_home/phase6_ce_mamba/phase6_bundle_notest.pt")
    ap.add_argument("--lite-manifest", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_electrossm_lite/electrossm_lite_artifacts_manifest.json")
    ap.add_argument("--lite-runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_electrossm_lite")
    ap.add_argument("--runs-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/runs/phase_baseline_pinn_lipm")
    ap.add_argument("--lipm-repo-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/third_party/lipm_official")
    ap.add_argument("--out-dir", type=str, default="/data1/chen_home/phase6_ce_mamba/reports/phase_baseline_pinn_lipm")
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
    run_logs: Dict[str, Any] = {}

    # 1. Load certified ElectroSSM (176K)
    lite_manifest = json.loads(Path(args.lite_manifest).read_text(encoding="utf-8"))
    lite_art = {int(a["seed"]): a for a in lite_manifest["artifacts"] if a["variant"] == "ElectroSSM-Lite"}
    lite_runs = Path(args.lite_runs_dir)
    preds["ElectroSSM_176K"] = {}
    lite_logs = []
    for sd in SEEDS:
        p = lite_runs / f"ElectroSSM-Lite_s{sd}_val_{va_tag}.npz"
        assert _sha256_file(p) == lite_art[sd]["pred_sha256"]
        preds["ElectroSSM_176K"][sd] = np.load(p, allow_pickle=False)["delta_pred"].astype(np.float32)
        lite_logs.append(json.loads((lite_runs / f"ElectroSSM-Lite_s{sd}_train_log.json").read_text(encoding="utf-8")))
    meta_info["ElectroSSM_176K"] = {
        "total_params": 176042,
        "active_params": 170788,
        "best_epoch_mean": 60.0,
        "train_sec_mean": round(float(np.mean([r["train_sec"] for r in lite_logs])), 2),
        "pretrain_sec_mean": 0.0,
        "train_peak_vram_gb": round(float(np.max([r.get("train_peak_vram_mb", 0.0) for r in lite_logs])) / 1024.0, 3),
        "val_infer_ms": round(float(np.mean([r.get("val_infer_total_ms", 0.0) for r in lite_logs])), 2),
        "causal_max_diff": 0.0,
    }

    # 2. Load PINN4SOH-Traj, LiPM-Scratch, LiPM-TrainOnly
    pretrain_logs = {}
    for sd in SEEDS:
        pl = runs_dir / f"LiPM_TrainOnly_pretrain_s{sd}_log.json"
        if pl.exists():
            pretrain_logs[f"s{sd}"] = json.loads(pl.read_text(encoding="utf-8"))

    for m in ("PINN4SOH_Traj", "LiPM_Scratch", "LiPM_TrainOnly"):
        preds[m] = {}
        logs = []
        for sd in SEEDS:
            p = runs_dir / f"{m}_s{sd}_val_{va_tag}.npz"
            preds[m][sd] = np.load(p, allow_pickle=False)["delta_pred"].astype(np.float32)
            logs.append(json.loads((runs_dir / f"{m}_s{sd}_train_log.json").read_text(encoding="utf-8")))
        run_logs[m] = logs
        pre_sec = float(np.mean([pretrain_logs[f"s{sd}"]["pretrain_sec"] for sd in SEEDS])) if m == "LiPM_TrainOnly" and len(pretrain_logs) == len(SEEDS) else 0.0
        meta_info[m] = {
            "total_params": int(logs[0]["total_params"]),
            "active_params": int(logs[0]["active_params"]),
            "best_epoch_mean": round(float(np.mean([r["best_epoch"] for r in logs])), 1),
            "train_sec_mean": round(float(np.mean([r["train_sec"] for r in logs])), 2),
            "pretrain_sec_mean": round(pre_sec, 2),
            "train_peak_vram_gb": round(float(np.max([r["train_peak_vram_gb"] for r in logs])), 3),
            "val_infer_ms": round(float(np.mean([r["val_infer_total_ms"] for r in logs])), 2),
            "causal_max_diff": float(max(r["causal_max_diff"] for r in logs)),
        }

    # 3. Certified evaluation
    evals = {m: evaluate_predictions_full(preds[m], va_sp, anchor_va) for m in MODELS}
    ref_ev = evals["ElectroSSM_176K"]
    ref_cell_mse = float(ref_ev["pooled_mean"]["overall"]["cell_change_mse"])
    assert abs(ref_cell_mse - 0.0005733) < 1e-6
    ref_vec = np.asarray(ref_ev["pooled_mean"]["cell"]["eq_cell_chg_mse"], dtype=np.float64)
    ref_m = np.asarray(ref_ev["pooled_mean"]["cell"]["valid_chg"], dtype=bool)
    assert abs(float(np.mean(ref_vec[ref_m])) - ref_cell_mse) < 1e-12

    summary_rows, seed_rows, prefix_rows, domain_rows, boot_rows = [], [], [], [], []
    ds_names = sorted(ref_ev["pooled_mean"]["by_dataset"].keys())
    per_cell_rows = [
        {
            "cell_idx": i, "dataset": ds_va[i], "file_name": fn_va[i],
            "aging_condition_id": int(ac_va[i]), "eol_cycle": int(eol_va[i]), "valid_chg": bool(ref_m[i]),
        }
        for i in range(len(fn_va))
    ]

    print("\n=== PHASE BASELINE-PINN-LiPM UNIFIED RESULTS ===", flush=True)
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
            "pretrain_sec_mean": mi["pretrain_sec_mean"],
            "train_sec_mean": mi["train_sec_mean"],
            "train_peak_vram_gb": mi["train_peak_vram_gb"],
            "val_infer_ms": mi["val_infer_ms"],
            "causal_max_diff": mi["causal_max_diff"],
        })
        print(
            f"  {DISPLAY[m]:20s} | Tot={mi['total_params']:>10,d} Act={mi['active_params']:>10,d} | "
            f"CellMSE={c_mean:.7f} | PtMAPE={pm['point_mape_pct']:.4f}% | Macro={macro_m:.7f} | Gain={rel_vs_electro:+.2f}%",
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

    # Also add LiPM-TrainOnly vs LiPM-Scratch paired Bootstrap!
    s_vec = np.asarray(evals["LiPM_Scratch"]["pooled_mean"]["cell"]["eq_cell_chg_mse"], dtype=np.float64)
    t_vec = np.asarray(evals["LiPM_TrainOnly"]["pooled_mean"]["cell"]["eq_cell_chg_mse"], dtype=np.float64)
    ok_st = ref_m & np.isfinite(s_vec) & np.isfinite(t_vec)
    bs_st = paired_cluster_bootstrap(s_vec[ok_st], t_vec[ok_st], ac_va[ok_st], n_boot=N_BOOT, seed=BOOT_SEED)
    boot_rows.append({
        "comparison": "LiPM-TrainOnly vs LiPM-Scratch",
        "baseline_key": "LiPM_Scratch",
        "baseline_cell_chg_mse": round(float(bs_st["a1_mean"]), 7),
        "electrossm_176k_cell_chg_mse": round(float(bs_st["arm_mean"]), 7),
        "paired_diff": round(float(bs_st["paired_diff_mean"]), 7),
        "rel_imp_pct": round(float(bs_st["rel_imp_pct"]), 3),
        "ci95_rel_lo_pct": round(float(bs_st["rel_ci_95_lo_pct"]), 3),
        "ci95_rel_hi_pct": round(float(bs_st["rel_ci_95_hi_pct"]), 3),
        "strictly_significant_95": bool(bs_st["rel_ci_95_lo_pct"] > 0.0),
        "prob_positive_pct": round(float(bs_st["prob_positive_pct"]), 2),
        "improved_cell_pct": round(float(bs_st["improved_cell_pct"]), 2),
    })

    _write_csv(out_dir / "pinn_lipm_summary.csv", summary_rows)
    _write_csv(out_dir / "pinn_lipm_per_seed.csv", seed_rows)
    _write_csv(out_dir / "pinn_lipm_per_prefix.csv", prefix_rows)
    _write_csv(out_dir / "pinn_lipm_per_domain.csv", domain_rows)
    _write_csv(out_dir / "pinn_lipm_per_cell.csv", per_cell_rows)
    _write_csv(out_dir / "pinn_lipm_paired_bootstrap.csv", boot_rows)

    lipm_repo = Path(args.lipm_repo_dir)
    src_hashes = {
        "PINN4SOH_Traj_script": {
            "path": str(REPO_ROOT / "scripts/phase_baseline_pinn_lipm/run_pinn4soh_traj.py"),
            "sha256": _sha256_file(REPO_ROOT / "scripts/phase_baseline_pinn_lipm/run_pinn4soh_traj.py"),
            "official_commit": "cc3cc5053caf38f04e0665f7f88cb109144d035e",
        },
        "LiPM_runner_script": {
            "path": str(REPO_ROOT / "scripts/phase_baseline_pinn_lipm/run_lipm.py"),
            "sha256": _sha256_file(REPO_ROOT / "scripts/phase_baseline_pinn_lipm/run_lipm.py"),
            "official_commit": "0c0acba145c9fbe6b65d1f4699d671eca1142a9f",
        },
    }
    for fn in ("battery_model.py", "iTransformer.py"):
        p = lipm_repo / "LiPM" / fn
        if p.exists():
            src_hashes[f"LiPM_official_{fn}"] = {"path": str(p), "sha256": _sha256_file(p)}

    write_strict_json(out_dir / "pinn_lipm_repro_receipt.json", {
        "experiment": "Phase Baseline-PINN-LiPM",
        "test_accessed": False,
        "train_ordered_id_sha256": tr_sha,
        "val_ordered_id_sha256": va_sha,
        "official_commits": {
            "PINN4SOH": "cc3cc5053caf38f04e0665f7f88cb109144d035e",
            "LiPM": "0c0acba145c9fbe6b65d1f4699d671eca1142a9f",
        },
        "source_hashes": src_hashes,
        "model_meta": meta_info,
        "pretrain_logs_summary": {
            k: {kk: vv for kk, vv in v.items() if kk != "history"} for k, v in pretrain_logs.items()
        },
        "pretrain_curves": {k: v["history"] for k, v in pretrain_logs.items()},
        "run_logs_summary": {
            m: [{kk: vv for kk, vv in r.items() if kk != "history"} for r in logs] for m, logs in run_logs.items()
        },
        "pinn_loss_curves": {
            f"s{r['seed']}": r["history"] for r in run_logs["PINN4SOH_Traj"]
        },
    })
    print(f"\n[EVAL_DONE] Wrote all outputs to {out_dir}", flush=True)


if __name__ == "__main__":
    main()

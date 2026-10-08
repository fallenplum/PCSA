"""Python-only M0 figures from verified COMPLETE source-validation cells."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from m0_common import OUT, LOCK, FOLDS, read_json, verify_complete, write_csv, write_json

FIG = ROOT / "report/figures/m0_anchored_mamba2"
COLORS = {"R0": "#484878", "R1": "#7884B4", "R2": "#B4C0E4", "R3": "#B97592"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "svg.fonttype": "none", "pdf.fonttype": 42,
    "axes.spines.right": False, "axes.spines.top": False, "legend.frameon": False, "axes.linewidth": 0.8})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for fmt in ("svg", "pdf", "png"):
        fig.savefig(FIG / f"{name}.{fmt}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    config = read_json(LOCK); records = []
    for variant in config["variants"]:
        for fold in FOLDS:
            run = OUT / variant / fold / "seed2024"
            if not (run / "COMPLETE.json").exists(): continue
            manifest, metrics = verify_complete(run)
            records.append({"variant": variant, "fold": fold, "manifest": manifest, "metrics": metrics,
                "profile": read_json(run / "runtime_profile.json")})
    if not records: raise SystemExit("NOT_RUN_NO_VERIFIED_RESULTS")
    matched = read_json(ROOT / "audit/M0_MATCHED_INPUT_RUNTIME_PROFILE.json")
    if matched["status"] != "PASS": raise RuntimeError("matched-input resource audit required")
    for r in records:
        r["matched_profile"] = [p for p in matched["records"] if p["variant"] == r["variant"] and p["fold"] == r["fold"]]
    write_json(FIG / "FIGURE_CONTRACT.json", {"backend": "Python/matplotlib", "archetype": "quantitative grid, separate figures",
        "conclusion": "observed fold consistency, available-horizon risk and measured K100 resources determine the M0 development decision",
        "scope": "development_source_validation", "seed": 2024, "fold_count": 4,
        "statistical_unit": "configuration; physical batteries overlap across configurations",
        "intervals": "no confidence intervals or independent-fold inference; timing median across four profiles, each with 30 technical repeats",
        "resource_inputs": "identical synthetic input bytes across variants; FP32 full 5000-step trajectory including interpolation",
        "exports": ["editable SVG", "PDF", "PNG 300dpi"], "dimensions_mm": [183, 90],
        "review_risks": ["validation selection", "repeated batteries", "conditional horizon missingness", "capacity-state confounding"]})
    gains = []
    fig, ax = plt.subplots(figsize=(7.2, 3.5), layout="constrained")
    for v in config["variants"][1:]:
        x, y = [], []
        for j, fold in enumerate(FOLDS):
            base = next((r for r in records if r["variant"] == "R0" and r["fold"] == fold), None)
            candidate = next((r for r in records if r["variant"] == v and r["fold"] == fold), None)
            if base is None or candidate is None: continue
            gain = base["metrics"]["dataset_macro_mape_percent"] - candidate["metrics"]["dataset_macro_mape_percent"]
            x.append(j); y.append(gain); gains.append({"variant": v, "fold": fold, "seed": 2024, "gain_pp": gain})
        ax.plot(x, y, marker="o", label=v, color=COLORS[v])
    ax.axhline(0, color="#606060", lw=0.8); ax.axhline(-0.2, color="#A8A8A8", lw=0.6, ls="--")
    ax.set(xticks=range(4), xticklabels=FOLDS, ylabel="R0 - candidate MAPE (percentage points)", title="Four development source-validation configurations; seed 2024")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.10), ncol=3); save(fig, "fold_gain")
    write_csv(FIG / "fold_gain_source_data.csv", gains)
    horizon_rows = []; names = ("h50", "h100", "h200", "h400", "long")
    fig, ax = plt.subplots(figsize=(7.2, 3.5), layout="constrained")
    for v in config["variants"]:
        rs = [r for r in records if r["variant"] == v]
        if len(rs) != 4: continue
        values = []
        for name in names:
            key = name + "_mape_percent"; vals = [r["metrics"][key] for r in rs if r["metrics"][key] is not None]
            val = float(np.mean(vals)) if vals else np.nan; values.append(val)
            horizon_rows.append({"variant": v, "horizon": name, "four_fold_macro_mape_percent": val,
                "summed_battery_appearances_with_support": sum(r["metrics"][key + "_battery_support"] for r in rs),
                "support_note": "overlapping battery appearances, not unique batteries"})
        ax.plot(range(5), values, marker="o", color=COLORS[v], label=v)
    ax.set(xticks=range(5), xticklabels=("1-50", "1-100", "1-200", "1-400", ">400"),
           xlabel="Future-cycle interval (conditional on label availability)", ylabel="Domain-macro MAPE (%)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15)); save(fig, "horizon_mape")
    write_csv(FIG / "horizon_source_data.csv", horizon_rows)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), layout="constrained")
    resource_rows = []
    for v in config["variants"]:
        rs = [r for r in records if r["variant"] == v]
        if not rs: continue
        profile = [next(p for p in r["matched_profile"] if p["batch_size"] == 32 and p["mode"] == "trajectory5000") for r in rs]
        x = config["variants"].index(v)
        median = float(np.median([p["median_ms"] for p in profile]))
        vram = float(np.max([r["manifest"]["peak_allocated_bytes"] for r in rs])) / 1024**3
        axes[0].bar(x, median, color=COLORS[v]); axes[1].bar(x, vram, color=COLORS[v])
        resource_rows.append({"variant": v, "B32_median_inference_ms_across_fold_profiles": median, "max_training_allocated_GiB": vram,
            "fold_profiles": len(rs), "precision": "FP32 inference; AMP FP16 training with FP32 loss",
            "inference_mode": "full trajectory5000 including interpolation", "identical_input_bytes": True})
    for ax in axes: ax.set(xticks=range(len(config["variants"])), xticklabels=config["variants"])
    axes[0].set_ylabel("B32 full-trajectory latency (ms), FP32"); axes[1].set_ylabel("Peak allocated training VRAM (GiB)")
    axes[0].set_xlabel("Median across four profiles; seed 2024")
    axes[1].set_xlabel("Includes first-fit compilation peak")
    for label, ax in zip(("a", "b"), axes):
        ax.text(-0.11, 1.01, label, transform=ax.transAxes, fontweight="bold", fontsize=9)
    save(fig, "time_memory"); write_csv(FIG / "resource_source_data.csv", resource_rows)
    write_json(FIG / "QA.json", {"status": "GENERATED_PENDING_VISUAL_REVIEW", "verified_cells": len(records),
        "target_test_content": False, "source_data_csv": True, "legend_outside_dense_data": True, "editable_svg_text": True})
    print(f"Generated 3 figures from {len(records)} verified cells")


if __name__ == "__main__": main()

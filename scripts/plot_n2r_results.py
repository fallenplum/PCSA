"""Create the preregistered N2R diagnostic figures without embedded titles."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
VARIANTS = ("N2R-R0_BASE", "N2R-R1_GCONV_DUALABS", "N2R-R2_GCONV_AD", "N2R-R3_GCONV_AMF")
SHORT = {"N2R-R0_BASE": "R0", "N2R-R1_GCONV_DUALABS": "R1", "N2R-R2_GCONV_AD": "R2", "N2R-R3_GCONV_AMF": "R3"}
COLORS = {"N2R-R0_BASE": "#333333", "N2R-R1_GCONV_DUALABS": "#0072B2", "N2R-R2_GCONV_AD": "#009E73", "N2R-R3_GCONV_AMF": "#D55E00"}


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save(fig, name: str) -> None:
    out = ROOT / "results" / "n2r_plots"
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def paired(path: Path, left: str, right: str, name: str, ylabel: str = "Validation MAPE (%)") -> None:
    rs = rows(path)
    lookup = {(r["variant"], r["fold"]): float(r["dataset_macro_mape_percent"]) for r in rs}
    x = [lookup[(left, f)] for f in FOLDS]; y = [lookup[(right, f)] for f in FOLDS]
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for i, fold in enumerate(FOLDS):
        ax.plot([0, 1], [x[i], y[i]], marker="o", color="#777777", linewidth=1)
        ax.text(1.02, y[i], fold, fontsize=8, va="center")
    ax.set_xticks([0, 1], [SHORT[left], SHORT[right]])
    ax.set_ylabel(ylabel); ax.grid(axis="y", alpha=.25)
    save(fig, name)


def main() -> int:
    dev = ROOT / "results" / "n2r_dev"
    summary = rows(dev / "summary.csv")
    effects = rows(dev / "incremental_effects.csv")
    # 1. Fold-wise MAPE.
    fig, ax = plt.subplots(figsize=(7.2, 4.3)); x = np.arange(len(FOLDS)); width = .19
    for j, variant in enumerate(VARIANTS):
        vals = [float(next(r["dataset_macro_mape_percent"] for r in summary if r["variant"] == variant and r["fold"] == f)) for f in FOLDS]
        ax.bar(x + (j - 1.5) * width, vals, width, label=SHORT[variant], color=COLORS[variant])
    ax.set_xticks(x, FOLDS); ax.set_ylabel("Validation MAPE (%)"); ax.legend(ncol=4, frameon=False); ax.grid(axis="y", alpha=.25)
    save(fig, "01_foldwise_mape.png")
    # 2. Incremental waterfall.
    fig, ax = plt.subplots(figsize=(6.4, 4.0)); labels = ["R0→R1", "R1→R2", "R2→R3", "R0→R3"]
    vals = [float(next(r["mean_gain_pp"] for r in effects if r["contrast"] == c)) for c in ("R0_to_R1", "R1_to_R2", "R2_to_R3", "R0_to_R3")]
    ax.axhline(0, color="#222222", linewidth=.8); ax.bar(labels, vals, color=["#777777", "#009E73", "#D55E00", "#333333"])
    ax.set_ylabel("MAPE gain (percentage points)"); ax.grid(axis="y", alpha=.25)
    save(fig, "02_incremental_gain_waterfall.png")
    paired(dev / "summary.csv", "N2R-R1_GCONV_DUALABS", "N2R-R2_GCONV_AD", "03_paired_r1_r2_deformation.png")
    paired(dev / "summary.csv", "N2R-R2_GCONV_AD", "N2R-R3_GCONV_AMF", "04_paired_r2_r3_adaptive.png")
    paired(dev / "summary.csv", "N2R-R0_BASE", "N2R-R3_GCONV_AMF", "05_paired_r0_r3_promotion.png")
    # 6. Per-horizon errors.
    horizon = rows(dev / "per_horizon.csv")
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    for variant in VARIANTS:
        sub = [r for r in horizon if r["variant"] == variant]
        grouped = {}
        for r in sub:
            grouped.setdefault(int(r["cycle_index"]), []).append(float(r["mape_percent"]))
        xx = sorted(grouped); yy = [np.mean(grouped[k]) for k in xx]
        ax.plot(xx, yy, label=SHORT[variant], color=COLORS[variant], linewidth=1.5)
    ax.set_xlabel("Future cycle index"); ax.set_ylabel("MAPE (%)"); ax.legend(frameon=False, ncol=4); ax.grid(alpha=.25)
    save(fig, "06_per_horizon_error.png")
    # 7. Representative validation trajectories, one panel per fold.
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.0), sharex=False, sharey=True)
    for ax, fold in zip(axes.flat, FOLDS):
        p0 = ROOT / "results" / "n1a_input_attribution" / "N1A-V4_SOH_RAW" / fold / "seed2024" / "latent_representation.npz"
        z0 = np.load(p0, allow_pickle=True); bid = str(z0["val_battery_id"][0]); target = z0["val_target"][0]; mask = z0["val_target_mask"][0]
        xx = np.arange(len(target))[mask] + 100
        ax.plot(xx, target[mask], color="#000000", linewidth=1.3, label="target")
        for variant, label in (("N2R-R0_BASE", "R0"), ("N2R-R3_GCONV_AMF", "R3")):
            if variant == "N2R-R0_BASE": pred = z0["val_prediction"][0]
            else:
                p = ROOT / "results" / "n2r_dev" / variant / fold / "seed2024" / "validation_representation.npz"; pred = np.load(p, allow_pickle=True)["prediction"][0]
            ax.plot(xx, pred[mask], linewidth=1.0, label=label)
        ax.set_xlabel("Cycle"); ax.set_ylabel("Encoded SOH"); ax.grid(alpha=.2); ax.text(.02, .95, fold, transform=ax.transAxes, va="top", fontsize=9)
    axes[0, 0].legend(frameon=False, fontsize=8)
    save(fig, "07_representative_trajectories.png")
    # 8. Cosine by cycle.
    cosine = rows(ROOT / "results" / "n2r_representation" / "cosine_by_cycle.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for variant in VARIANTS[1:]:
        sub = [r for r in cosine if r["variant"] == variant]; grouped = {}
        for r in sub: grouped.setdefault(int(r["cycle_index"]), []).append(float(r["cosine_mean"]))
        xx = sorted(grouped); ax.plot(xx, [np.mean(grouped[k]) for k in xx], label=SHORT[variant], color=COLORS[variant])
    ax.set_xlabel("Observed cycle index"); ax.set_ylabel("Cosine similarity"); ax.legend(frameon=False, ncol=3); ax.grid(alpha=.25)
    save(fig, "08_abs_second_cosine_by_cycle.png")
    # 9. Gate mean and standard deviation by cycle.
    gate = rows(ROOT / "results" / "n2r_gate" / "gate_by_cycle.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.2)); grouped = {}
    for r in gate: grouped.setdefault(int(r["cycle_index"]), []).append((float(r["gate_mean"]), float(r["gate_std"])))
    xx = sorted(grouped); mean = np.array([np.mean([v[0] for v in grouped[k]]) for k in xx]); std = np.array([np.mean([v[1] for v in grouped[k]]) for k in xx])
    ax.plot(xx, mean, color=COLORS["N2R-R3_GCONV_AMF"], label="R3 gate mean"); ax.fill_between(xx, mean - std, mean + std, color=COLORS["N2R-R3_GCONV_AMF"], alpha=.18, label="cycle SD")
    ax.set_xlabel("Observed cycle index"); ax.set_ylabel("Gate value"); ax.set_ylim(0, 1); ax.legend(frameon=False); ax.grid(alpha=.25)
    save(fig, "09_r3_gate_mean_std_by_cycle.png")
    # 10. Gate versus raw deformation.
    gate_fold = rows(ROOT / "results" / "n2r_gate" / "gate_by_cycle.csv")
    fig, ax = plt.subplots(figsize=(5.8, 4.3))
    for fold in FOLDS:
        sub = [r for r in gate_fold if r["fold"] == fold]
        ax.scatter([float(r["raw_deformation_magnitude_mean"]) for r in sub], [float(r["gate_mean"]) for r in sub], s=8, alpha=.35, label=fold)
    ax.set_xlabel("Raw deformation magnitude"); ax.set_ylabel("Gate mean"); ax.legend(frameon=False, fontsize=8); ax.grid(alpha=.25)
    save(fig, "10_gate_vs_raw_deformation.png")
    # 11. Parameter efficiency.
    eff = rows(dev / "parameter_efficiency.csv")
    fig, ax = plt.subplots(figsize=(5.7, 4.3))
    for r in eff:
        ax.scatter(float(r["active_parameters"]) / 1e6, float(r["mean_mape"]), color=COLORS[r["variant"]], s=55)
        ax.text(float(r["active_parameters"]) / 1e6, float(r["mean_mape"]) + .008, SHORT[r["variant"]], ha="center", fontsize=9)
    ax.set_xlabel("Active parameters (million)"); ax.set_ylabel("Mean validation MAPE (%)"); ax.grid(alpha=.25)
    save(fig, "11_parameter_efficiency.png")
    manifest = {"status": "PASS", "figure_count": 11, "files": sorted(p.name for p in (ROOT / "results" / "n2r_plots").glob("*.png"))}
    (ROOT / "results" / "n2r_plots" / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

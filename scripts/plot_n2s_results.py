"""Create the preregistered N2S figures without embedded titles."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
VARIANTS = ("N2S-S0_BASE", "N2S-S1_ABS_RESID", "N2S-S2_DELTA_RESID", "N2S-S3_STATIC_DELTA", "N2S-S4_DYNAMIC_DELTA")
SHORT = {"N2S-S0_BASE": "S0", "N2S-S1_ABS_RESID": "S1", "N2S-S2_DELTA_RESID": "S2", "N2S-S3_STATIC_DELTA": "S3", "N2S-S4_DYNAMIC_DELTA": "S4"}
COLORS = {"N2S-S0_BASE": "#333333", "N2S-S1_ABS_RESID": "#0072B2", "N2S-S2_DELTA_RESID": "#009E73", "N2S-S3_STATIC_DELTA": "#CC79A7", "N2S-S4_DYNAMIC_DELTA": "#D55E00"}


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save(fig, name: str) -> None:
    out = ROOT / "results/n2s_plots"; out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(out / name, dpi=180, bbox_inches="tight"); plt.close(fig)


def paired(summary: list[dict], left: str, right: str, name: str) -> None:
    lookup = {(r["variant"], r["fold"]): float(r["dataset_macro_mape_percent"]) for r in summary}; x = [lookup[(left, f)] for f in FOLDS]; y = [lookup[(right, f)] for f in FOLDS]
    fig, ax = plt.subplots(figsize=(5.3, 4.2))
    for i, fold in enumerate(FOLDS): ax.plot([0, 1], [x[i], y[i]], marker="o", color="#777777", linewidth=1); ax.text(1.02, y[i], fold, fontsize=8, va="center")
    ax.set_xticks([0, 1], [SHORT[left], SHORT[right]]); ax.set_ylabel("Validation MAPE (%)"); ax.grid(axis="y", alpha=.25); save(fig, name)


def main() -> int:
    root = ROOT / "results/n2s_dev"; summary = rows(root / "summary.csv"); effects = rows(root / "incremental_effects.csv")
    # 1 fold-wise MAPE.
    fig, ax = plt.subplots(figsize=(8.0, 4.4)); x = np.arange(len(FOLDS)); width = .15
    for j, variant in enumerate(VARIANTS):
        vals = [float(next(r["dataset_macro_mape_percent"] for r in summary if r["variant"] == variant and r["fold"] == f)) for f in FOLDS]; ax.bar(x + (j - 2) * width, vals, width, label=SHORT[variant], color=COLORS[variant])
    ax.set_xticks(x, FOLDS); ax.set_ylabel("Validation MAPE (%)"); ax.legend(frameon=False, ncol=5); ax.grid(axis="y", alpha=.25); save(fig, "01_foldwise_mape.png")
    # 2 waterfall.
    fig, ax = plt.subplots(figsize=(7.3, 4.2)); labels = ["S0→S1", "S1→S2", "S0→S2", "S2→S3", "S3→S4", "S2→S4", "S0→S4"]; vals = [float(r["mean_gain_pp"]) for r in effects]; ax.axhline(0, color="#222", linewidth=.8); ax.bar(labels, vals, color=["#777", "#009E73", "#009E73", "#CC79A7", "#D55E00", "#D55E00", "#333"]); ax.set_ylabel("MAPE gain (percentage points)"); ax.grid(axis="y", alpha=.25); save(fig, "02_incremental_gain_waterfall.png")
    paired(summary, "N2S-S1_ABS_RESID", "N2S-S2_DELTA_RESID", "03_paired_s1_s2_deformation.png")
    paired(summary, "N2S-S3_STATIC_DELTA", "N2S-S4_DYNAMIC_DELTA", "04_paired_s3_s4_dynamic.png")
    paired(summary, "N2S-S0_BASE", "N2S-S2_DELTA_RESID", "05_paired_s0_s2_best_nonbaseline.png")
    # 6 per horizon.
    hrows = rows(root / "per_horizon.csv"); fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for variant in VARIANTS:
        grouped = {}
        for r in hrows:
            if r["variant"] == variant: grouped.setdefault(int(r["cycle_index"]), []).append(float(r["mape_percent"]))
        xx = sorted(grouped); ax.plot(xx, [np.mean(grouped[k]) for k in xx], label=SHORT[variant], color=COLORS[variant], linewidth=1.4)
    ax.set_xlabel("Future cycle index"); ax.set_ylabel("MAPE (%)"); ax.legend(frameon=False, ncol=5); ax.grid(alpha=.25); save(fig, "06_per_horizon_mape.png")
    # 7 representative trajectories.
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.0), sharey=True)
    for ax, fold in zip(axes.flat, FOLDS):
        z0 = np.load(ROOT / "results/n1a_input_attribution/N1A-V4_SOH_RAW" / fold / "seed2024" / "latent_representation.npz", allow_pickle=True); target = z0["val_target"][0]; mask = z0["val_target_mask"][0]; xx = np.arange(len(target))[mask] + 100; ax.plot(xx, target[mask], color="#000", linewidth=1.2, label="target")
        ax.plot(xx, z0["val_prediction"][0][mask], color=COLORS["N2S-S0_BASE"], linewidth=1.0, label="S0")
        for variant in ("N2S-S2_DELTA_RESID", "N2S-S4_DYNAMIC_DELTA"):
            z = np.load(ROOT / "results/n2s_dev" / variant / fold / "seed2024" / "validation_representation.npz", allow_pickle=True); ax.plot(xx, z["prediction"][0][mask], color=COLORS[variant], linewidth=1.0, label=SHORT[variant])
        ax.text(.02, .95, fold, transform=ax.transAxes, va="top", fontsize=9); ax.set_xlabel("Cycle"); ax.set_ylabel("Encoded SOH"); ax.grid(alpha=.2)
    axes[0, 0].legend(frameon=False, fontsize=8); save(fig, "07_representative_trajectories.png")
    # 8 residual/base norm ratio.
    rr = rows(ROOT / "results/n2s_residual/residual_by_cycle.csv"); fig, ax = plt.subplots(figsize=(7.6, 4.3))
    for variant in VARIANTS[1:]:
        sub = [r for r in rr if r["variant"] == variant]; grouped = {}
        for r in sub: grouped.setdefault(int(r["cycle_index"]), []).append(float(r["residual_base_ratio_mean"]))
        xx = sorted(grouped); ax.plot(xx, [np.mean(grouped[k]) for k in xx], color=COLORS[variant], label=SHORT[variant])
    ax.set_xlabel("Observed cycle index"); ax.set_ylabel("Residual / base norm"); ax.legend(frameon=False, ncol=4); ax.grid(alpha=.25); save(fig, "08_residual_base_norm_ratio.png")
    # 9 dynamic gate mean/std.
    gr = rows(ROOT / "results/n2s_gate/dynamic_gate_by_cycle.csv"); fig, ax = plt.subplots(figsize=(7.6, 4.3)); grouped = {}
    for r in gr: grouped.setdefault(int(r["cycle_index"]), []).append((float(r["gate_mean"]), float(r["gate_std"])))
    xx = sorted(grouped); mean = np.array([np.mean([v[0] for v in grouped[k]]) for k in xx]); std = np.array([np.mean([v[1] for v in grouped[k]]) for k in xx]); ax.plot(xx, mean, color=COLORS["N2S-S4_DYNAMIC_DELTA"], label="S4 gate mean"); ax.fill_between(xx, mean - std, mean + std, color=COLORS["N2S-S4_DYNAMIC_DELTA"], alpha=.18, label="cycle SD"); ax.set_xlabel("Observed cycle index"); ax.set_ylabel("Gate value"); ax.set_ylim(0, 1); ax.legend(frameon=False); ax.grid(alpha=.25); save(fig, "09_s4_gate_mean_std_by_cycle.png")
    # 10 within/between battery variation.
    gb = rows(ROOT / "results/n2s_gate/dynamic_gate_by_battery.csv"); fig, ax = plt.subplots(figsize=(6.0, 4.2)); within = [float(r["within_battery_temporal_gate_std"]) for r in gb]; means = [float(r["gate_mean"]) for r in gb]; ax.boxplot([within, means], labels=["within-battery\n temporal SD", "between-battery\n mean spread"], showfliers=False); ax.set_ylabel("Gate variation"); ax.grid(axis="y", alpha=.25); save(fig, "10_gate_variation_within_between.png")
    # 11 gate vs deformation.
    fig, ax = plt.subplots(figsize=(6.0, 4.3));
    for fold in FOLDS:
        sub = [r for r in gr if r["fold"] == fold]; ax.scatter([float(r["raw_deformation_magnitude_mean"]) for r in sub], [float(r["gate_mean"]) for r in sub], s=8, alpha=.35, label=fold)
    ax.set_xlabel("Raw deformation magnitude"); ax.set_ylabel("Gate mean"); ax.legend(frameon=False, fontsize=8); ax.grid(alpha=.25); save(fig, "11_gate_vs_deformation.png")
    # 12 parameter efficiency.
    eff = rows(root / "parameter_efficiency.csv"); fig, ax = plt.subplots(figsize=(6.0, 4.3))
    for r in eff:
        ax.scatter(float(r["active_parameters"]) / 1e6, float(r["mean_mape"]), color=COLORS[r["variant"]], s=55); ax.text(float(r["active_parameters"]) / 1e6, float(r["mean_mape"]) + .0015, SHORT[r["variant"]], ha="center", fontsize=9)
    ax.set_xlabel("Active parameters (million)"); ax.set_ylabel("Mean validation MAPE (%)"); ax.grid(alpha=.25); save(fig, "12_parameter_efficiency.png")
    manifest = {"status": "PASS", "figure_count": 12, "files": sorted(p.name for p in (ROOT / "results/n2s_plots").glob("*.png"))}; (ROOT / "results/n2s_plots/manifest.json").write_text(__import__("json").dumps(manifest, indent=2), encoding="utf-8"); print(manifest); return 0


if __name__ == "__main__":
    raise SystemExit(main())

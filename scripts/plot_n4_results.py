from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/n4_plots"
OUT.mkdir(parents=True, exist_ok=True)
VARIANTS = ["N4-R0_MEAN", "N4-R1_GLOBAL_CTRL", "N4-R2_RECENT_SUMMARY", "N4-R3_RECENT_GLOBAL_CONTRAST"]
LABELS = {"N4-R0_MEAN": "R0", "N4-R1_GLOBAL_CTRL": "R1", "N4-R2_RECENT_SUMMARY": "R2", "N4-R3_RECENT_GLOBAL_CONTRAST": "R3"}
COLORS = {"N4-R0_MEAN": "#6b7280", "N4-R1_GLOBAL_CTRL": "#4c78a8", "N4-R2_RECENT_SUMMARY": "#59a14f", "N4-R3_RECENT_GLOBAL_CONTRAST": "#f28e2b"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


summary = read_csv(ROOT / "results/n4_dev/summary.csv")
effects = read_csv(ROOT / "results/n4_dev/incremental_effects.csv")
per_horizon = read_csv(ROOT / "results/n4_dev/per_horizon.csv")
representation = read_csv(ROOT / "results/n4_readout/representation_statistics.csv")
residual = read_csv(ROOT / "results/n4_readout/residual_statistics.csv")
components = read_csv(ROOT / "results/n4_component_attribution/summary.csv")


def finish(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


# 1. Fold-wise MAPE.
folds = ["HUST", "ISU_ILCC", "RWTH", "MATR"]
fig, ax = plt.subplots(figsize=(7.2, 3.8))
x = np.arange(len(folds)); width = 0.19
for index, variant in enumerate(VARIANTS):
    values = [float(next(row["dataset_macro_mape_percent"] for row in summary if row["variant"] == variant and row["fold"] == fold)) for fold in folds]
    ax.bar(x + (index - 1.5) * width, values, width, label=LABELS[variant], color=COLORS[variant])
ax.set_xticks(x, folds); ax.set_ylabel("Validation MAPE (%)"); ax.legend(ncol=4, frameon=False)
finish(fig, "01_fold_mape")

# 2. Incremental gain waterfall.
fig, ax = plt.subplots(figsize=(7.2, 3.8))
names = [row["contrast"] for row in effects]; values = [float(row["mean_gain_pp"]) for row in effects]
ax.bar(np.arange(len(names)), values, color=["#59a14f" if value > 0 else "#e15759" for value in values])
ax.axhline(0, color="black", linewidth=0.7); ax.set_xticks(np.arange(len(names)), names, rotation=35, ha="right"); ax.set_ylabel("Gain (percentage points)")
finish(fig, "02_incremental_waterfall")


def paired(left: str, right: str, name: str) -> None:
    left_values = [float(next(row["dataset_macro_mape_percent"] for row in summary if row["variant"] == left and row["fold"] == fold)) for fold in folds]
    right_values = [float(next(row["dataset_macro_mape_percent"] for row in summary if row["variant"] == right and row["fold"] == fold)) for fold in folds]
    fig, ax = plt.subplots(figsize=(4.7, 4.1)); ax.scatter(left_values, right_values, s=45, color="#4c78a8")
    low = min(left_values + right_values); high = max(left_values + right_values); ax.plot([low, high], [low, high], "--", color="#9ca3af", linewidth=0.9)
    for fold, x0, y0 in zip(folds, left_values, right_values): ax.annotate(fold, (x0, y0), xytext=(3, 3), textcoords="offset points", fontsize=8)
    ax.set_xlabel(f"{LABELS[left]} MAPE (%)"); ax.set_ylabel(f"{LABELS[right]} MAPE (%)"); finish(fig, name)


paired("N4-R1_GLOBAL_CTRL", "N4-R2_RECENT_SUMMARY", "03_paired_r1_r2")
paired("N4-R2_RECENT_SUMMARY", "N4-R3_RECENT_GLOBAL_CONTRAST", "04_paired_r2_r3")
paired("N4-R0_MEAN", "N4-R2_RECENT_SUMMARY", "05_paired_r0_selected")

# 6. Per-horizon MAPE.
fig, ax = plt.subplots(figsize=(7.2, 3.8))
for variant in VARIANTS:
    rows = [row for row in per_horizon if row["variant"] == variant]
    grouped = {}
    for row in rows: grouped.setdefault(int(row["cycle_index"]), []).append(float(row["mape_percent"]))
    cycles = np.array(sorted(grouped)); means = np.array([np.mean(grouped[int(cycle)]) for cycle in cycles])
    take = np.linspace(0, len(cycles) - 1, min(300, len(cycles))).astype(int)
    ax.plot(cycles[take], means[take], label=LABELS[variant], color=COLORS[variant], linewidth=1.0)
ax.set_xlabel("Future cycle"); ax.set_ylabel("MAPE (%)"); ax.legend(frameon=False, ncol=4)
finish(fig, "06_per_horizon_mape")

# 7. Representative trajectory predictions.
fig, ax = plt.subplots(figsize=(7.2, 3.8))
for variant in ("N4-R0_MEAN", "N4-R2_RECENT_SUMMARY"):
    rows = read_csv(ROOT / "results/n4_dev" / variant / "HUST" / "seed2024" / "trajectory_example.csv")
    battery = rows[0]["battery_id"]; rows = [row for row in rows if row["battery_id"] == battery]
    valid = np.array([row["valid"].lower() == "true" for row in rows]); cycle = np.array([int(row["cycle_index"]) for row in rows])
    pred = np.array([float(row["prediction_real"]) for row in rows]); ax.plot(cycle[valid], pred[valid], label=LABELS[variant], color=COLORS[variant], linewidth=1.0)
if rows:
    target = np.array([float(row["target_real"]) for row in rows]); ax.plot(cycle[valid], target[valid], label="target", color="black", linewidth=1.0)
ax.set_xlabel("Cycle"); ax.set_ylabel("SOH"); ax.legend(frameon=False, ncol=3); finish(fig, "07_representative_trajectory")

# 8. Residual/base norm ratio.
fig, ax = plt.subplots(figsize=(7.2, 3.8))
for variant in VARIANTS[1:]:
    values = [float(row["residual_ratio"]) * 100 for row in residual if row["variant"] == variant]
    ax.boxplot(values, positions=[VARIANTS[1:].index(variant)], widths=0.55, patch_artist=True, boxprops={"facecolor": COLORS[variant]})
ax.set_xticks(range(3), ["R1", "R2", "R3"]); ax.set_ylabel("Residual / global norm (%)"); finish(fig, "08_residual_norm_ratio")

# 9. Recent/global contrast norm.
fig, ax = plt.subplots(figsize=(7.2, 3.8))
for variant in VARIANTS:
    rows = [row for row in representation if row["variant"] == variant and row["summary"] in ("d_50", "d_25", "d_k")]
    means = [float(next(row["mean_norm"] for row in rows if row["summary"] == key)) for key in ("d_50", "d_25", "d_k")]
    ax.plot(["d50", "d25", "dK"], means, marker="o", label=LABELS[variant], color=COLORS[variant])
ax.set_ylabel("Mean contrast norm"); ax.legend(frameon=False, ncol=4); finish(fig, "09_recent_global_contrast_norm")

# 10. R3 component masking.
fig, ax = plt.subplots(figsize=(7.2, 3.8))
components_names = ["ZERO_D50", "ZERO_D25", "ZERO_DK", "ZERO_ALL_CONTRAST"]
for index, component in enumerate(components_names):
    values = [float(row["delta_mape_pp"]) for row in components if row["component"] == component]
    ax.bar(np.arange(len(values)) + index * 0.18, values, 0.18, label=component.replace("ZERO_", ""))
ax.axhline(0, color="black", linewidth=0.7); ax.set_xticks(np.arange(4) + 0.27, folds); ax.set_ylabel("Masked - full R3 MAPE (pp)"); ax.legend(frameon=False, ncol=4)
finish(fig, "10_r3_component_masking")

# 11. Parameter efficiency.
eff = read_csv(ROOT / "results/n4_dev/parameter_efficiency.csv")
fig, ax1 = plt.subplots(figsize=(7.2, 3.8)); x = np.arange(len(eff)); means = [float(row["mean_mape_percent"]) for row in eff]
ax1.bar(x - 0.18, means, 0.36, color=[COLORS[row["variant"]] for row in eff], label="MAPE")
ax1.set_ylabel("Mean MAPE (%)"); ax1.set_xticks(x, [LABELS[row["variant"]] for row in eff])
ax2 = ax1.twinx(); params = [int(float(row["active_forward_path_parameters"])) for row in eff]; ax2.plot(x, params, "o-", color="#111827", label="active params"); ax2.set_ylabel("Active parameters")
finish(fig, "11_parameter_efficiency")

print(f"generated {len(list(OUT.glob('*.png')))} PNG and {len(list(OUT.glob('*.svg')))} SVG figures in {OUT}")

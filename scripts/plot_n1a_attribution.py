"""Create the six required N1A attribution figures from locked CSV artifacts."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/n1a_figures"
OUT.mkdir(parents=True, exist_ok=True)
VARIANTS = ["N1A-V0_FULL", "N1A-V1_SOH_ONLY", "N1A-V2_RAW_ONLY", "N1A-V3_SOH_CF", "N1A-V4_SOH_RAW"]
LABELS = {"N1A-V0_FULL": "V0 FULL", "N1A-V1_SOH_ONLY": "V1 SOH", "N1A-V2_RAW_ONLY": "V2 RAW", "N1A-V3_SOH_CF": "V3 SOH+CF", "N1A-V4_SOH_RAW": "V4 SOH+RAW"}
FOLDS = ["HUST", "ISU_ILCC", "RWTH", "MATR"]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


summary = read_csv(ROOT / "results/n1a_input_attribution/summary.csv")
by_variant_fold = {(r["variant"], r["fold"]): float(r["dataset_macro_mape_percent"]) for r in summary}

# 1. Variant MAPE by fold.
fig, ax = plt.subplots(figsize=(9, 4.8))
x = np.arange(len(FOLDS))
width = 0.15
for i, variant in enumerate(VARIANTS):
    ax.bar(x + (i - 2) * width, [by_variant_fold[(variant, fold)] for fold in FOLDS], width, label=LABELS[variant])
ax.set_xticks(x, FOLDS)
ax.set_ylabel("Dataset-macro MAPE (%)")
ax.legend(ncol=3, frameon=False)
save(fig, "01_variant_mape_by_fold.png")

# 2. Conditional gains.
contrasts = read_csv(ROOT / "results/n1a_input_attribution/contrasts.csv")
plot_contrasts = [r for r in contrasts if r["contrast"] != "V0_vs_best_V3_V4"]
fig, ax = plt.subplots(figsize=(8, 4.5))
vals = [float(r["mean_gain_pp"]) for r in plot_contrasts]
labels = [r["contrast"] for r in plot_contrasts]
ax.bar(np.arange(len(vals)), vals, color=["#2a9d8f" if v >= 0 else "#e76f51" for v in vals])
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xticks(np.arange(len(vals)), labels, rotation=20, ha="right")
ax.set_ylabel("Conditional gain (percentage points)")
save(fig, "02_conditional_gains.png")

# 3. Per-horizon MAPE, weighted by valid battery count across folds.
fig, ax = plt.subplots(figsize=(9, 4.8))
for variant in VARIANTS:
    aggregate: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for fold in FOLDS:
        rows = read_csv(ROOT / "results/n1a_input_attribution" / variant / fold / "seed2024" / "horizon_error.csv")
        for row in rows:
            aggregate[int(row["cycle_index"])].append((float(row["mape_percent"]), int(row["valid_battery_count"])))
    positions = sorted(aggregate)
    values = [sum(v * n for v, n in aggregate[p]) / max(sum(n for _, n in aggregate[p]), 1) for p in positions]
    keep = np.asarray(positions) % 100 == 0
    ax.plot(np.asarray(positions)[keep], np.asarray(values)[keep], label=LABELS[variant], linewidth=1.4)
ax.set_xlabel("Future cycle index")
ax.set_ylabel("MAPE (%)")
ax.legend(ncol=3, frameon=False)
save(fig, "03_per_horizon_mape.png")

# 4. Representative trajectories from HUST median-error battery.
fig, ax = plt.subplots(figsize=(9, 4.8))
for variant in VARIANTS:
    rows = read_csv(ROOT / "results/n1a_input_attribution" / variant / "HUST" / "seed2024" / "trajectory_example.csv")
    cycles = np.asarray([int(r["cycle_index"]) for r in rows])
    target = np.asarray([float(r["target_real"]) for r in rows])
    prediction = np.asarray([float(r["prediction_real"]) for r in rows])
    ax.plot(cycles, prediction, linewidth=1.0, label=LABELS[variant])
ax.plot(cycles, target, color="black", linewidth=1.8, label="Observed target")
ax.axvline(100, color="#777777", linestyle="--", linewidth=0.8)
ax.set_xlabel("Cycle index")
ax.set_ylabel("SOH")
ax.legend(ncol=3, frameon=False)
save(fig, "04_representative_trajectories.png")

# 5. Inference-time occlusion sensitivity relative to O0.
occlusion = read_csv(ROOT / "results/n1a_occlusion/summary.csv")
baseline = {r["fold"]: float(r["dataset_macro_mape_percent"]) for r in occlusion if r["occlusion"] == "O0_FULL"}
oc_names = ["O1_REMOVE_RAW", "O2_REMOVE_Q", "O3_REMOVE_CF", "O4_REMOVE_RAW_CF", "O5_REMOVE_Q_CF"]
oc_vals = []
for name in oc_names:
    deltas = [float(r["dataset_macro_mape_percent"]) - baseline[r["fold"]] for r in occlusion if r["occlusion"] == name]
    oc_vals.append(float(np.mean(deltas)))
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(np.arange(len(oc_names)), oc_vals, color="#457b9d")
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xticks(np.arange(len(oc_names)), ["remove RAW", "remove Q", "remove CF", "remove RAW+CF", "remove Q+CF"], rotation=18, ha="right")
ax.set_ylabel("MAPE increase over O0 (percentage points)")
save(fig, "05_occlusion_sensitivity.png")

# 6. Latent probe R2 heatmap.
probe = read_csv(ROOT / "results/n1a_latent_probes/probe_summary.csv")
probe_variants = ["N1A-V0_FULL", "N1A-V1_SOH_ONLY", "N1A-V4_SOH_RAW"]
targets = ["q_K", "early_q_slope", "eol_index", "future_trajectory_pca"]
matrix = np.zeros((len(probe_variants), len(targets)))
for i, variant in enumerate(probe_variants):
    for j, target in enumerate(targets):
        vals = [float(r["r2"]) for r in probe if r["variant"] == variant and r["target"] == target and r["component"] in {"scalar", "PC1"}]
        matrix[i, j] = float(np.nanmean(vals)) if vals else np.nan
fig, ax = plt.subplots(figsize=(8, 3.8))
im = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=-1, vmax=1)
ax.set_xticks(np.arange(len(targets)), targets, rotation=20, ha="right")
ax.set_yticks(np.arange(len(probe_variants)), ["V0 FULL", "V1 SOH", "V4 SOH+RAW"])
for i in range(len(probe_variants)):
    for j in range(len(targets)):
        ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", color="white" if matrix[i, j] < 0.55 else "black", fontsize=8)
fig.colorbar(im, ax=ax, label="Validation R²")
save(fig, "06_latent_probe_r2.png")

print(json.dumps({"status": "COMPLETE", "output_root": str(OUT), "figures": sorted(p.name for p in OUT.glob("*.png"))}, ensure_ascii=False, indent=2))


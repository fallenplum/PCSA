"""Plot the N7R optimization-matched MCRM confirmation."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/n7r/plots"
OUT.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


summary = read_csv(ROOT / "results/n7r/comparison_summary.csv")
per_fold = read_csv(ROOT / "results/n7r/per_fold.csv")
labels = ["A0\nrandom FT", "A1\nMCRM FT", "B0\nrandom restart", "B1\nMCRM restart"]
stage_order = ["A0_RANDOM_SUPERVISED", "A1_MCRM_SUPERVISED", "B0_RANDOM_RESTART", "restart_ft"]
values = [float(next(row["mean_dataset_macro_mape_percent"] for row in summary if row["stage"] == stage)) for stage in stage_order]

fig, ax = plt.subplots(figsize=(7.0, 4.0), dpi=180)
bars = ax.bar(labels, values, color=["#9ca3af", "#f59e0b", "#4b5563", "#2563eb"])
ax.set_ylabel("Mean dataset-macro MAPE (%)")
ax.set_title("N7R: optimization-matched MCRM confirmation")
for bar, value in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.4f}", ha="center", va="bottom", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "01_stage_comparison.png", bbox_inches="tight")
plt.close(fig)

folds = ["HUST", "ISU_ILCC", "RWTH", "MATR"]
fig, ax = plt.subplots(figsize=(7.0, 4.0), dpi=180)
x = np.arange(len(folds))
for stage, label, color in zip(("B0_RANDOM_RESTART", "restart_ft"), ("B0 random restart", "B1 MCRM restart"), ("#4b5563", "#2563eb")):
    vals = [float(next(row["dataset_macro_mape_percent"] for row in per_fold if row["stage"] == stage and row["fold"] == fold)) for fold in folds]
    ax.plot(x, vals, marker="o", linewidth=1.8, label=label, color=color)
ax.set_xticks(x, folds)
ax.set_ylabel("Dataset-macro MAPE (%)")
ax.set_title("B0 versus B1 by development fold")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "02_b0_b1_foldwise.png", bbox_inches="tight")
plt.close(fig)

print(f"generated {len(list(OUT.glob('*.png')))} PNG figures")

"""Plot the completed N6 R/S ablation summary without retraining."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/n6_ablation/plots"

summary = pd.read_csv(ROOT / "results/n6_ablation/comparison_summary.csv")
OUT.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
colors = ["#4c78a8" if track == "R" else "#f58518" for track in summary["track"]]
ax.bar(summary["cell"], summary["mean_dataset_macro_mape_percent"], color=colors)
ax.set_ylabel("Mean dataset-macro MAPE (%)")
ax.tick_params(axis="x", rotation=35)
fig.tight_layout()
fig.savefig(OUT / "01_six_cell_mean_mape.png", bbox_inches="tight")
plt.close(fig)

r0 = float(summary.loc[summary["cell"] == "R0_DIRECT", "mean_dataset_macro_mape_percent"].iloc[0])
summary["relative_to_R0_percent"] = (1.0 - summary["mean_dataset_macro_mape_percent"] / r0) * 100.0
fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
ax.bar(summary["cell"], summary["relative_to_R0_percent"], color=colors)
ax.axhline(0.0, color="black", linewidth=0.8)
ax.set_ylabel("Relative MAPE reduction vs R0 (%)")
ax.tick_params(axis="x", rotation=35)
fig.tight_layout()
fig.savefig(OUT / "02_relative_to_r0.png", bbox_inches="tight")
plt.close(fig)

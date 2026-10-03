"""Plot N7 P0 versus pretrained direct-forecasting results."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
summary = pd.read_csv(ROOT / "results/n7/comparison_summary.csv")
out = ROOT / "results/n7/plots"
out.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(6, 3.6), dpi=150)
labels = [f"{r.objective}\n{r.init}" for r in summary.itertuples()]
colors = ["#4c78a8" if r.init == "P0_RANDOM" else "#f58518" for r in summary.itertuples()]
ax.bar(labels, summary["mean_dataset_macro_mape_percent"], color=colors)
ax.set_ylabel("Mean dataset-macro MAPE (%)")
fig.tight_layout()
fig.savefig(out / "01_p0_vs_pretrained.png", bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(5, 3.6), dpi=150)
for objective in ("MCRM", "TFBP"):
    p0 = float(summary.query("objective == @objective and init == 'P0_RANDOM'")["mean_dataset_macro_mape_percent"].iloc[0])
    pre = float(summary.query("objective == @objective and init == 'PRETRAINED'")["mean_dataset_macro_mape_percent"].iloc[0])
    ax.bar(objective, (1.0 - pre / p0) * 100.0)
ax.axhline(0.0, color="black", linewidth=0.8)
ax.set_ylabel("Relative MAPE reduction vs P0 (%)")
fig.tight_layout()
fig.savefig(out / "02_objective_relative_reduction.png", bbox_inches="tight")
plt.close(fig)

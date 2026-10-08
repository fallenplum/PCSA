"""Standalone development-evidence figures; dots are folds, not CIs."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report/figures/m4_local_selective_mixing"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gates = json.loads((ROOT / "results/m4_local_selective_mixing/MECHANISM_GATES.json").read_text())
    primary = ["LOCAL", "BC_INPUT_PRODUCT", "BC_PRODUCT_VS_ADD", "DELTA_DYNAMIC", "DELTA_SELECTIVE_VS_SIGMOID"]
    factorial = ["MAIN_LOCAL", "MAIN_BC", "MAIN_DELTA", "INTERACTION_LOCAL_BC", "INTERACTION_LOCAL_DELTA", "INTERACTION_BC_DELTA", "INTERACTION_THREE"]
    labels = {"LOCAL": "Local k4 vs k1 + token MLP", "BC_INPUT_PRODUCT": "B*C vs static + token MLP",
              "BC_PRODUCT_VS_ADD": "B*C vs ordinary B/C transform", "DELTA_DYNAMIC": "Dynamic delta vs fixed + token MLP",
              "DELTA_SELECTIVE_VS_SIGMOID": "Softplus delta vs sigmoid gate",
              "MAIN_LOCAL": "Local main effect", "MAIN_BC": "B/C main effect", "MAIN_DELTA": "Delta main effect",
              "INTERACTION_LOCAL_BC": "Local x B/C", "INTERACTION_LOCAL_DELTA": "Local x Delta",
              "INTERACTION_BC_DELTA": "B/C x Delta", "INTERACTION_THREE": "Local x B/C x Delta"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(13.3, 5.6), layout="constrained")
    chart_rows = []
    for ax, names, title in zip(axes, (primary, factorial), ("Complete-model matched comparisons", "Factorial averages and interactions")):
        for y, name in enumerate(names):
            g = gates[name]
            for f, gain in g["fold_mean_gain_pp"].items():
                ax.plot(gain, y, "o", color="#8999A5", markersize=5, alpha=.8)
                chart_rows.append({"contrast": name, "fold": f, "fold_mean_gain_pp": gain, "overall_mean_gain_pp": g["mean_gain_pp"], "status": g["status"]})
            ax.plot(g["mean_gain_pp"], y, "D", color="#007A70" if g["status"] == "PASS" else "#AE4D3D", markersize=7)
        ax.axvline(0, color="#303A44", lw=1)
        ax.axvline(.03, color="#60788B", lw=1, ls="--")
        ax.set_yticks(range(len(names)), [labels[n] for n in names])
        ax.invert_yaxis()
        ax.set_xlabel("Error reduction / cooperative effect (percentage points)")
        ax.set_title(title)
        ax.grid(axis="x", alpha=.2)
    fig.suptitle("M4: development evidence; four fold means and overall mean\nGreen diamonds pass every frozen gate; dots are descriptive, not confidence intervals", fontsize=12)
    save(fig, "M4_PAIRED_COMPONENT_AND_INTERACTION_EFFECTS")
    with (OUT / "M4_EFFECT_FIGURE_SOURCE.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(chart_rows[0]))
        writer.writeheader()
        writer.writerows(chart_rows)
    fig, ax = plt.subplots(figsize=(9.8, 4.6), layout="constrained")
    names = primary + ["MAIN_LOCAL", "MAIN_BC", "MAIN_DELTA"]
    fractions = [gates[n]["unique_battery_improved_fraction"] * 100 for n in names]
    ax.barh(range(len(names)), fractions, color=["#007A70" if gates[n]["status"] == "PASS" else "#8999A5" for n in names])
    ax.axvline(50, ls="--", color="#AE4D3D")
    for y, v in enumerate(fractions):
        ax.text(v + 1, y, f"{v:.1f}%", va="center")
    ax.set_yticks(range(len(names)), [labels[n] for n in names])
    ax.invert_yaxis()
    ax.set_xlim(0, 110)
    ax.set_xlabel("Unique physical batteries with gain > 0 (%)")
    ax.set_title("Battery coverage: average seeds, then repeated containing folds\n56 physical batteries; 191 fold appearances are not independent batteries")
    save(fig, "M4_UNIQUE_BATTERY_COVERAGE")
    with (ROOT / "results/m4_local_selective_mixing/MODEL_SUMMARY.csv").open(encoding="utf-8") as f:
        models = list(csv.DictReader(f))
    by_name = {r["variant"]: float(r["dataset_macro_mape_percent"]) for r in models}
    fig, ax = plt.subplots(figsize=(7.3, 3.4), layout="constrained")
    columns = [(b, d) for b in (0, 1) for d in (0, 1)]
    image = np.array([[by_name[f"L{l}_B{b}_D{d}"] for b, d in columns] for l in (0, 1)])
    im = ax.imshow(image, cmap="viridis_r", aspect="auto")
    for (i, j), value in np.ndenumerate(image):
        ax.text(j, i, f"{value:.4f}%", ha="center", va="center", color="white" if value > np.median(image) else "black")
    ax.set_yticks([0, 1], ["L0: token only", "L1: local k4"])
    ax.set_xticks(range(4), [f"B{b} D{d}" for b, d in columns])
    ax.set_title("Retrained factorial: four-fold / three-seed macro MAPE\nB0 and D0 include active token capacity compensation")
    fig.colorbar(im, ax=ax, label="MAPE (%)", shrink=.85)
    save(fig, "M4_FACTORIAL_MAPE")
    print("M4_FIGURES_CREATED", flush=True)


def save(fig, name):
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"{name}.{suffix}", dpi=220, metadata={"Creator": "PCSA M4 frozen evidence"})
    plt.close(fig)


if __name__ == "__main__":
    main()

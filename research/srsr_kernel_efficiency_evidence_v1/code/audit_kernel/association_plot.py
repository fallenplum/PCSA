"""Plot aggregate source/seed kernel-gain correlations using Python only.

Inputs are domain/fold/seed summary statistics. No individual battery identifier
or prediction appears in these figures or the accompanying source-data table.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np


DOMAINS = ("CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR")
SEEDS = (31415, 2024, 1234)


def plot_relationship(summary, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 8,
        "axes.linewidth": 0.6, "savefig.facecolor": "white", "figure.facecolor": "white",
    })
    matrix = np.full((len(DOMAINS), len(SEEDS)), np.nan)
    support = np.zeros_like(matrix, dtype=int)
    source_table = []
    rows = [row for row in summary["seed_rows"] if row["role"] == "source"]
    for index, domain in enumerate(DOMAINS):
        for column, seed in enumerate(SEEDS):
            selected = [row for row in rows if row["domain"] == domain and int(row["seed"]) == seed]
            values = [row["rho"] for row in selected if row["rho"] is not None]
            support[index, column] = len(values)
            if values:
                matrix[index, column] = float(np.mean(values))
            source_table.append({
                "domain": domain, "seed": seed,
                "mean_within_fold_spearman_rho": float(np.mean(values)) if values else None,
                "supported_fold_contexts": len(values),
                "available_fold_contexts": len(selected),
                "minimum_batteries_in_each_supported_context": 5,
            })
    cmap = plt.colormaps["RdBu_r"].copy()
    cmap.set_bad("#eeeeee")
    figure, axis = plt.subplots(figsize=(6.4, 6.4))
    figure.subplots_adjust(left=0.2, right=0.82, top=0.82, bottom=0.22)
    image = axis.imshow(np.ma.masked_invalid(matrix), cmap=cmap,
                        norm=TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0), aspect="auto", interpolation="none")
    axis.set_xticks(np.arange(len(SEEDS)), [str(seed) for seed in SEEDS])
    axis.set_yticks(np.arange(len(DOMAINS)), [domain.replace("_", " ") for domain in DOMAINS])
    axis.xaxis.tick_top()
    axis.tick_params(axis="both", length=0, labelsize=8, pad=7)
    for spine in axis.spines.values():
        spine.set_visible(False)
    for row in range(len(DOMAINS)):
        for column in range(len(SEEDS)):
            value = matrix[row, column]
            if np.isfinite(value):
                label = f"{value:+.2f}  (k={support[row, column]})"
                color = "white" if abs(value) > 0.65 else "#222222"
            else:
                label, color = "insufficient", "#777777"
            axis.text(column, row, label, ha="center", va="center", color=color, fontsize=7.5)
    axis.set_xticks(np.arange(-0.5, len(SEEDS), 1), minor=True)
    axis.set_yticks(np.arange(-0.5, len(DOMAINS), 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=1.4)
    axis.tick_params(which="minor", bottom=False, left=False)
    bar = figure.add_axes([0.86, 0.3, 0.022, 0.45])
    figure.colorbar(image, cax=bar, label="Mean Spearman ρ", ticks=[-1, -0.5, 0, 0.5, 1])
    figure.suptitle("Source-specific kernel–gain relationships", fontsize=12, y=0.965)
    figure.text(0.2, 0.89, "Mean within-fold Spearman ρ by observed source and fitted seed", fontsize=8)
    intervals = summary["conditional_intervals"]["source"]
    rho = intervals["conditional_fixed_rank_mean_rho"]
    lower, upper = rho["interval_95"]
    figure.text(0.2, 0.16,
        f"Seed-averaged context mean ρ = {rho['estimate']:+.3f}; conditional 95% interval [{lower:+.3f}, {upper:+.3f}].\n"
        "Predictor: PM16 kernel sensitivity to joint I/Q scaling. Outcome: PM16 − SR-111 MAPE.\n"
        "k counts fold contexts with ≥5 observed batteries. Repeated source contexts share batteries.\n"
        "Intervals use 10,000 unique-battery resamples and fixed empirical within-context ranks.",
        fontsize=6.7, va="top", linespacing=1.5)
    files = []
    for extension in ("svg", "png"):
        filename = output / f"kernel_gain_by_source_seed.{extension}"
        figure.savefig(filename, dpi=300, bbox_inches="tight", pad_inches=0.07)
        files.append(filename.name)
    plt.close(figure)
    table = output / "kernel_gain_by_source_seed.csv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(source_table[0]))
        writer.writeheader()
        writer.writerows(source_table)
    files.append(table.name)
    return {"status": "EXPORTED", "backend": "Python/matplotlib", "files": files,
            "aggregation": "equal mean of supported within-fold Spearman coefficients for each observed source/seed",
            "individual_identifiers_exported": False, "minimum_context_batteries": 5}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary = json.loads(args.input.read_text(encoding="utf-8-sig"))
    print(json.dumps(plot_relationship(summary, args.output), indent=2))

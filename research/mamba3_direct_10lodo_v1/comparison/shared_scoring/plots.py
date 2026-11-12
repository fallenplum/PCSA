"""Python/Matplotlib rendering from independently scored aggregate tables."""

from __future__ import annotations

import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from scoring import DOMAINS, SEEDS, WINDOWS


PALETTE = ("#416788", "#77A0A9", "#9D8CA1", "#B0A06F", "#829B7C")
SR_COLOR = "#B85C38"


def style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save_public(fig, stem):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("svg", "pdf", "png"):
        fig.savefig(stem.with_suffix("." + suffix), dpi=300, bbox_inches="tight")
    plt.close(fig)


def model_colors(models):
    baseline = [model for model in models if model != "SR-111"]
    colors = {
        model: PALETTE[index % len(PALETTE)] for index, model in enumerate(baseline)
    }
    colors["SR-111"] = SR_COLOR
    return colors


def ranking_figure(summary, output):
    rows = list(summary["ranking"])
    sr = next(
        row
        for row in summary["overall"]
        if row["model"] == "SR-111" and row["window"] == "full"
    )
    rows = sorted(
        rows + [dict(sr, selected_for_figures=True)],
        key=lambda r: (r["MAPE"], r["model"]),
    )
    fig, ax = plt.subplots(figsize=(183 / 25.4, max(2.6, len(rows) * 0.3)))
    y = np.arange(len(rows))
    colors = [
        SR_COLOR
        if r["model"] == "SR-111"
        else "#728C9E"
        if r["selected_for_figures"]
        else "#CDD4D8"
        for r in rows
    ]
    ax.barh(y, [r["MAPE"] for r in rows], color=colors, height=0.64)
    ax.set_yticks(y, [r["model"] for r in rows])
    ax.invert_yaxis()
    maximum = max(r["MAPE"] for r in rows)
    for index, row in enumerate(rows):
        ax.text(
            row["MAPE"] + maximum * 0.012,
            index,
            f"{row['MAPE']:.3f}",
            va="center",
            fontsize=7,
        )
    ax.set_xlim(0, maximum * 1.15)
    ax.set_xlabel("Domain-equal native MAPE (%)")
    ax.set_title(
        summary.get(
            "figure_caption",
            "Complete candidates · 576 cells · 10 LODO tasks · 3 seeds",
        )
    )
    fig.text(
        0.5,
        -0.012,
        "Risk is averaged across seeds within each cell, cells within each domain, then ten domains.",
        ha="center",
        fontsize=6,
    )
    save_public(fig, Path(output) / "all_valid_candidate_ranking")


def domain_risk_figure(summary, output):
    models = summary["figure_models"]
    rows = {
        (row["model"], row["domain"]): row
        for row in summary["domain_metrics"]
        if row["window"] == "full"
    }
    values = np.array(
        [[rows[(model, domain)]["MAPE"] for model in models] for domain in DOMAINS]
    )
    fig, ax = plt.subplots(figsize=(183 / 25.4, 4.4))
    im = ax.imshow(values, cmap="Blues", aspect="auto", vmin=0)
    ax.set_xticks(np.arange(len(models)), models, rotation=28, ha="right")
    labels = [
        f"{domain} (n={rows[(models[0], domain)]['cells']})" for domain in DOMAINS
    ]
    ax.set_yticks(np.arange(10), labels)
    for r in range(10):
        for c in range(len(models)):
            ax.text(
                c,
                r,
                f"{values[r, c]:.2f}",
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if values[r, c] > values.max() * 0.6 else "#20333F",
            )
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.025, label="Native MAPE (%)")
    ax.set_title("Source-specific target risk · three-seed cell-risk average")
    save_public(fig, Path(output) / "domain_risk")


def window_figure(summary, output):
    models = summary["figure_models"]
    windows = tuple(WINDOWS)
    lookup = {(row["model"], row["window"]): row for row in summary["overall"]}
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 2.9), layout="constrained")
    for ax, metric, title in zip(
        axes, ("MAPE", "MAE"), ("Native MAPE (%)", "Native MAE (SOH)")
    ):
        matrix = np.array(
            [
                [lookup[(model, window)][metric] for model in models]
                for window in windows
            ]
        )
        im = ax.imshow(matrix, cmap="Blues", aspect="auto", vmin=0)
        ax.set_xticks(
            np.arange(len(models)), models, rotation=45, ha="right", fontsize=6
        )
        labels = [
            f"{window}: {WINDOWS[window][0]}–{WINDOWS[window][1]}\n{lookup[(models[0], window)]['domains']} domains, {lookup[(models[0], window)]['cells']} cells"
            for window in windows
        ]
        ax.set_yticks(np.arange(6), labels, fontsize=6)
        ax.set_title(title)
        for r in range(6):
            for c in range(len(models)):
                text = (
                    f"{matrix[r, c]:.2f}" if metric == "MAPE" else f"{matrix[r, c]:.3f}"
                )
                ax.text(
                    c,
                    r,
                    text,
                    ha="center",
                    va="center",
                    fontsize=5.7,
                    color="white" if matrix[r, c] > matrix.max() * 0.6 else "#20333F",
                )
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    save_public(fig, Path(output) / "horizon_window_risk")


def source_range_figure(summary, output):
    models = summary["figure_models"]
    colors = model_colors(models)
    lookup = {
        (r["model"], r["domain"], r["window"]): r for r in summary["domain_metrics"]
    }
    regions = ("inside_source_query_range", "outside_source_query_range")
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 3), layout="constrained")
    for ax, region, title in zip(
        axes,
        regions,
        ("Inside source-train query range", "Beyond source-train query range"),
    ):
        available = [d for d in DOMAINS if (models[0], d, region) in lookup]
        if not available:
            ax.text(
                0.5,
                0.5,
                "No supported target labels",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_axis_off()
            continue
        for index, model in enumerate(models):
            x = np.arange(len(available)) + (index - (len(models) - 1) / 2) * 0.08
            ax.scatter(
                x,
                [lookup[(model, domain, region)]["MAE"] for domain in available],
                s=16,
                color=colors[model],
                marker="D" if model == "SR-111" else "o",
                label=model,
            )
        ax.set_xticks(
            np.arange(len(available)),
            [f"{d}\nn={lookup[(models[0], d, region)]['cells']}" for d in available],
            rotation=45,
            ha="right",
            fontsize=6,
        )
        ax.set_ylabel("Native MAE (SOH)")
        ax.set_title(title)
        ax.set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=6)
    save_public(fig, Path(output) / "source_query_range_diagnostic")


def anchor_figure(summary, output):
    rows = [
        r
        for r in summary.get("anchor_components", [])
        if r["window"] == "full" and r["model"] in summary["figure_models"]
    ]
    if not rows:
        return
    models = summary["figure_models"]
    colors = model_colors(models)
    anchor_counts = {
        row["domain"]: row["cells"] for row in rows if row["model"] == "SR-111"
    }
    fig, axes = plt.subplots(1, 3, figsize=(183 / 25.4, 2.8), layout="constrained")
    fields = ("anchor_abs_error", "delta_MAE", "anchor_delta_cross_term")
    titles = (
        "Anchor absolute error",
        "Future-change MAE",
        "Anchor/change MSE cross term",
    )
    for ax, field, title in zip(axes, fields, titles):
        for index, model in enumerate(models):
            ordered = [r for r in rows if r["model"] == model]
            lookup = {r["domain"]: r for r in ordered}
            y = [lookup[d][field] if d in lookup else np.nan for d in DOMAINS]
            x = np.arange(10) + (index - (len(models) - 1) / 2) * 0.08
            ax.scatter(
                x,
                y,
                s=13,
                color=colors[model],
                marker="D" if model == "SR-111" else "o",
                label=model,
            )
        ax.axhline(0, color="#999999", lw=0.5)
        ax.set_xticks(
            np.arange(10),
            [f"{domain}\nn={anchor_counts.get(domain, 0)}" for domain in DOMAINS],
            rotation=75,
            ha="right",
            fontsize=5.5,
        )
        ax.set_title(title)
        ax.set_ylabel("Native SOH²" if field.endswith("cross_term") else "Native SOH")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=6)
    fig.suptitle(
        f"Certified-anchor subset · n={sum(anchor_counts.values())} cells", fontsize=8
    )
    save_public(fig, Path(output) / "anchor_and_change_components")


def paired_near_far_figure(summary, output):
    rows = summary.get("same_cell_near_far", [])
    if not rows:
        return
    models = summary["figure_models"]
    colors = model_colors(models)
    xmax = max(row["near_MAE"] for row in rows) * 1.18
    ymax = max(row["far_MAE"] for row in rows) * 1.18
    paired_domains = [
        domain for domain in DOMAINS if any(row["domain"] == domain for row in rows)
    ]
    domain_markers = dict(
        zip(paired_domains, ("o", "s", "^", "D", "P", "X", "v", "<", ">", "*"))
    )
    fig, axes = plt.subplots(2, 3, figsize=(183 / 25.4, 4.2), layout="constrained")
    for ax, model in zip(axes.flat, models):
        for row in rows:
            if row["model"] != model:
                continue
            ax.scatter(
                row["near_MAE"],
                row["far_MAE"],
                s=23,
                color=colors[model],
                marker=domain_markers[row["domain"]],
                label=f"{row['domain']} (n={row['cells']})",
            )
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, ymax)
        ax.set_title(model)
        ax.set_xlabel("Near MAE · records 101–200")
        ax.set_ylabel("Far MAE · records 1001–5000")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=6)
    save_public(fig, Path(output) / "same_cell_near_far")


def public_figures(summary, output):
    style()
    ranking_figure(summary, output)
    domain_risk_figure(summary, output)
    window_figure(summary, output)
    source_range_figure(summary, output)
    anchor_figure(summary, output)
    paired_near_far_figure(summary, output)


def draw_trajectory(ax, cell_data, models, domain, number):
    colors = model_colors(models)
    truth = cell_data[models[0]]["target"]
    mask = cell_data[models[0]]["mask"]
    coordinates = np.arange(1, len(truth) + 1)
    prediction_range = (coordinates >= 101) & (coordinates <= coordinates[mask].max())
    # NaNs explicitly break label holes and keep unsupported endpoints blank.
    ax.plot(
        coordinates,
        np.where(mask, truth, np.nan),
        color="#202020",
        lw=1.1,
        label="Observed SOH",
    )
    for model in models:
        seeds = cell_data[model]["prediction_by_seed"]
        require_shape = (len(SEEDS), len(truth))
        if seeds.shape != require_shape:
            raise ValueError("TRAJECTORY_REQUIRES_THREE_PAIRED_SEEDS")
        mean = np.mean(seeds, axis=0)
        low, high = np.min(seeds, axis=0), np.max(seeds, axis=0)
        ax.plot(
            coordinates,
            np.where(prediction_range, mean, np.nan),
            lw=0.85,
            color=colors[model],
            label=model,
        )
        ax.fill_between(
            coordinates,
            low,
            high,
            where=prediction_range,
            color=colors[model],
            alpha=0.12,
            linewidth=0,
        )
    valid_coordinates = coordinates[mask]
    ax.set_xlim(100, max(201, int(valid_coordinates.max())))
    ax.set_title(f"{domain} · cell {number:03d}")
    ax.set_xlabel("Provided-record coordinate")
    ax.set_ylabel("Native SOH")
    ax.tick_params(labelsize=6)


def private_trajectory_atlas(data_by_cell, models, examples, output, all_png=True):
    style()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    selected = {(r["domain"], r["id"]) for r in examples}
    pages = [
        ("examples29", [key for key in data_by_cell if key in selected]),
        ("all576", list(data_by_cell)),
    ]
    for label, keys in pages:
        with PdfPages(output / f"{label}_trajectory_atlas.pdf") as pdf:
            for start in range(0, len(keys), 6):
                fig, axes = plt.subplots(
                    3, 2, figsize=(8.27, 10.4), layout="constrained"
                )
                for offset, ax in enumerate(axes.flat):
                    if start + offset >= len(keys):
                        ax.set_axis_off()
                        continue
                    key = keys[start + offset]
                    draw_trajectory(
                        ax, data_by_cell[key], models, key[0], start + offset + 1
                    )
                handles, labels = axes.flat[0].get_legend_handles_labels()
                fig.legend(
                    handles, labels, ncols=3, loc="outside lower center", fontsize=6
                )
                fig.suptitle(
                    "Three-seed mean and min–max range · observed label gaps retained",
                    fontsize=9,
                )
                pdf.savefig(fig)
                plt.close(fig)
    if all_png:
        image_root = output / "individual_png"
        image_root.mkdir(exist_ok=True)
        for index, (key, cell) in enumerate(data_by_cell.items(), 1):
            fig, ax = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
            draw_trajectory(ax, cell, models, key[0], index)
            handles, labels = ax.get_legend_handles_labels()
            fig.legend(handles, labels, ncols=3, loc="outside lower center", fontsize=6)
            opaque = hashlib.sha256(f"20261111|{key[0]}|{key[1]}".encode()).hexdigest()[
                :20
            ]
            fig.savefig(image_root / f"{key[0]}_{opaque}.png", dpi=160)
            plt.close(fig)

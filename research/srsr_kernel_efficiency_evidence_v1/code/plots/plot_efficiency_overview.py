"""Render measured wrapper costs with explicit weight-identity coverage."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter
import numpy as np


LABELS = {
    "SR-111": "SR-111",
    "Vanilla-Mamba2-Flow": "Mamba2–Flow",
    "NORM": "NORM",
    "FUSE": "FUSE",
    "BatteryMFormer-VIQ": "BatteryMFormer",
    "IC2ML-VIQ": "IC2ML",
    "CPTransformer-VIQ": "CPTransformer",
    "PatchTST-VIQ": "PatchTST",
    "iTransformer-VIQ": "iTransformer",
    "CPMLP-VIQ": "CPMLP",
    "TimeMixerPP-VIQ": "TimeMixer++",
}


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path,
                        default=Path(__file__).resolve().parents[1] / "public/EFFICIENCY_SUMMARY.json")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "public/figures")
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    if summary["status"] != "ALL_REGISTERED_MEASUREMENTS_COMPLETE":
        raise ValueError("INCOMPLETE_EFFICIENCY_SUMMARY")
    rows = [row for row in summary["rows"] if not row.get("prediction_only_export", False)]
    if [row["model"] for row in rows] != list(LABELS):
        raise ValueError("UNEXPECTED_MODEL_ORDER_OR_COVERAGE")
    if len(rows) != 11:
        raise ValueError("ELEVEN_MODEL_COVERAGE_REQUIRED")
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.output / "efficiency_complete_wrapper_overview"
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 6.5, "axes.titlesize": 7.2, "axes.labelsize": 6.5,
        "xtick.labelsize": 6.2, "ytick.labelsize": 6.5,
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.linewidth": 0.6, "svg.fonttype": "none", "pdf.fonttype": 42,
        "legend.frameon": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(183 / 25.4, 155 / 25.4))
    fig.subplots_adjust(left=0.18, right=0.985, top=0.855, bottom=0.17,
                        hspace=0.45, wspace=0.60)
    teal = "#176f76"
    slate = "#596c7b"
    gray = "#8e959c"
    y_values = np.arange(len(rows))
    display_labels = [LABELS[row["model"]] + (" †" if row["weights_status"].startswith("ARCHITECTURE_ONLY") else "")
                      for row in rows]
    panels = [
        ("a", "Registered model size", "Parameters (millions, log scale)",
         "total_parameters", None, 1e-6, [0.06, 140], [0.1, 1, 10, 100]),
        ("b", "Network forward · batch 1", "Latency (ms, log scale)",
         "batch1_median_ms", "batch1_p95_ms", 1.0, [2, 450], [3, 10, 30, 100, 300]),
        ("c", "Physical VIQ → dense5000 · batch 1", "End-to-end latency (ms, log scale)",
         "end_to_end_batch1_median_ms", "end_to_end_batch1_p95_ms", 1.0,
         [7, 450], [10, 30, 100, 300]),
        ("d", "Synchronized throughput · batch 32", "Throughput (cells/s, log scale)",
         "batch32_throughput_cells_s", None, 1.0, [2, 7000], [3, 10, 100, 1000]),
    ]
    for axis, (letter, title, xlabel, key, interval, scale, limits, ticks) in zip(axes.flat, panels):
        axis.set_xscale("log")
        axis.set_xlim(*limits)
        axis.set_xticks(ticks)
        axis.xaxis.set_major_formatter(ScalarFormatter())
        axis.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.tick_params(axis="both", length=2.5, width=0.6)
        axis.tick_params(axis="x", which="minor", bottom=False)
        axis.grid(axis="x", which="major", color="#e6e9ec", lw=0.55, zorder=0)
        axis.axhspan(-0.42, 0.42, color="#eaf4f3", zorder=0)
        axis.set_ylim(len(rows) - 0.35, -0.8)
        axis.set_yticks(y_values)
        axis.set_yticklabels(display_labels)
        axis.set_xlabel(xlabel, labelpad=4)
        axis.set_title(title, loc="left", pad=9)
        axis.text(-0.21, 1.057, letter, transform=axis.transAxes,
                  fontsize=9, fontweight="bold", ha="left", va="center")
        for i, row in enumerate(rows):
            architecture_only = row["weights_status"].startswith("ARCHITECTURE_ONLY")
            sr = row["model"] == "SR-111"
            color = teal if sr else gray if architecture_only else slate
            marker = "D" if sr else "o"
            face = "white" if architecture_only else color
            value = float(row[key]) * scale
            if not np.isfinite(value) or value <= 0:
                raise ValueError("FINITE_POSITIVE_COST_REQUIRED")
            if interval is not None:
                high = float(row[interval]) * scale
                if high < value:
                    raise ValueError("P95_BELOW_MEDIAN")
                axis.plot([value, high], [i, i], color=color, linewidth=1.1,
                          solid_capstyle="round", zorder=2)
                axis.plot([high, high], [i - 0.10, i + 0.10], color=color,
                          linewidth=0.8, zorder=2)
            axis.plot(value, i, marker=marker, markersize=4.3 if sr else 4.0,
                      markerfacecolor=face, markeredgecolor=color,
                      markeredgewidth=0.95, zorder=3, linestyle="none")
        axis.get_yticklabels()[0].set_color(teal)
        axis.get_yticklabels()[0].set_fontweight("bold")
    fig.suptitle("Registered size and measured inference cost", x=0.50, y=0.984,
                 fontsize=10, fontweight="bold")
    fig.text(0.5, 0.945, "RTX 4060 Laptop · shared desktop · FP32 networks · complete inference wrappers",
             ha="center", va="center", fontsize=6.8, color="#47535b")
    legend_handles = [
        Line2D([], [], color=slate, marker="o", linestyle="none", markersize=4,
               label="Source-selected weights"),
        Line2D([], [], color=gray, marker="o", markerfacecolor="white", linestyle="none",
               markersize=4, label="† Architecture-only weights"),
        Line2D([], [], color=slate, marker="o", markersize=3.5, linewidth=1,
               label="Latency marker to cap: median to p95"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 0.087),
               ncol=3, fontsize=6.0, columnspacing=1.3, handlelength=1.8)
    fig.text(0.5, 0.060, "Each latency condition uses 90 timed calls after warm-up. Parameter totals include registered auxiliary modules.",
             ha="center", fontsize=6.0, color="#47535b")
    fig.text(0.5, 0.037, "The timing order and shared desktop load can affect measured ranks. Registered size differs from forward-active parameter count.",
             ha="center", fontsize=6.0, color="#47535b")
    fig.text(0.5, 0.014, "Panels b and c are independently timed scopes. End-to-end outputs contain 5000 native-SOH points.",
             ha="center", fontsize=6.0, color="#47535b")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    out_of_bounds = []
    for text in fig.findobj(match=matplotlib.text.Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        box = text.get_window_extent(renderer=renderer)
        if box.x0 < -2 or box.y0 < -2 or box.x1 > fig.bbox.width + 2 or box.y1 > fig.bbox.height + 2:
            out_of_bounds.append(text.get_text())
    for extension in ("svg", "pdf"):
        fig.savefig(stem.with_suffix("." + extension))
    fig.savefig(stem.with_suffix(".png"), dpi=400)
    plt.close(fig)
    with stem.with_name(stem.name + "_source_data.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    svg = stem.with_suffix(".svg").read_text(encoding="utf-8")
    qa = {
        "status": "PASS" if not out_of_bounds else "REVIEW_REQUIRED",
        "backend": "Python_matplotlib",
        "source_summary_sha256": file_sha(args.summary),
        "source_summary_model_count": len(summary["rows"]),
        "excluded_prediction_only_exports": [row["model"] for row in summary["rows"]
                                              if row.get("prediction_only_export", False)],
        "width_mm": 183,
        "height_mm": 155,
        "png_dpi": 400,
        "editable_svg_text": "<text" in svg,
        "panel_count": 4,
        "model_count": len(rows),
        "architecture_only_models": [row["model"] for row in rows if row["weights_status"].startswith("ARCHITECTURE_ONLY")],
        "out_of_canvas_text": out_of_bounds,
        "statistics": "90_technical_calls_per_latency_condition; marker=median,cap=p95; throughput=total_cells/total_synchronized_wall_time",
        "plot_contract": {
            "archetype": "quantitative_grid",
            "conclusion": "Registered size and observed runtime give different model rankings; SR111 is compact and carries dual-view inference overhead.",
            "accuracy_cost_comparison": False,
            "precision": "FP32_networks; NumPy_reference_and_dense_interpolation_include_FP64",
            "scope": "complete_wrappers; registered_parameters_do_not_equal_forward_active_parameters",
            "device": "shared_desktop_RTX4060Laptop",
        },
    }
    stem.with_name(stem.name + "_QA.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    print(json.dumps(qa, indent=2))
    print("FIGURE_WRITTEN", stem)


if __name__ == "__main__":
    main()

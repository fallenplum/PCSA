"""Post-scoring display-only figures, separate from the frozen study code.

Inputs are the already sealed public FINAL_SUMMARY and PLOTDATA_AGGREGATE JSON.
This module renders six diagnostic PNGs and performs no model/label operations.
The canonical reporting module and its P2 supplement identity remain unchanged.
"""

import argparse
import hashlib
import json
from pathlib import Path

from .reporting import (
    _save_figure, _selection, _number, _slug, _curve_arrays, _plotting,
    SEED_MARKERS, PUBLIC_CURVE_AGGREGATIONS,
)

DOMAIN_COLOR_INDEX = {
    "CALCE": 0, "HUST": 1, "ISU_ILCC": 2, "MATR": 3, "MICH": 4,
    "RWTH": 5, "SNL": 6, "Stanford_2": 7, "Tongji": 8, "UL_PUR": 9,
}


def _point_panel(ax, rows, value_key, labels, *, zero=False):
    """Plot every supplied domain/seed row, without performance-based filtering."""
    from matplotlib import colormaps
    domains = sorted({str(row.get("domain", "all")) for row in rows})
    seeds = sorted({str(row.get("seed", "pooled")) for row in rows})
    real_domains = [domain for domain in domains if domain != "DOMAIN_MACRO"]
    other_domains = [domain for domain in real_domains if domain not in DOMAIN_COLOR_INDEX]
    color_map = colormaps["tab20"]
    seen = set()
    for row in rows:
        value = _number(row.get(value_key))
        if value is None:
            continue
        label = labels(row)
        domain, seed = str(row.get("domain", "all")), str(row.get("seed", "pooled"))
        domain_index, seed_index = domains.index(domain), seeds.index(seed)
        aggregate = domain == "DOMAIN_MACRO"
        if aggregate:
            color = "black"
        else:
            color_index = DOMAIN_COLOR_INDEX[domain] if domain in DOMAIN_COLOR_INDEX else 10 + other_domains.index(domain)
            color = color_map(color_index % 20)
        spread = (domain_index - (len(domains) - 1) / 2.) * .035
        spread += (seed_index - (len(seeds) - 1) / 2.) * .012
        first = domain not in seen
        legend_label = "DOMAIN_MACRO (equal-domain aggregate)" if aggregate else domain
        ax.scatter(label + spread, value, s=55 if aggregate else 35, alpha=.85, color=color,
                   marker=SEED_MARKERS[seed_index % len(SEED_MARKERS)], label=legend_label if first else None)
        seen.add(domain)
        low, high = _number(row.get("ci_low")), _number(row.get("ci_high"))
        if low is not None and high is not None:
            ax.plot([label + spread, label + spread], [low, high], color=color, alpha=.6)
    if zero:
        ax.axhline(0., color=".4", linewidth=.9)
    ax.grid(axis="y", alpha=.2)
    return seeds


def _p1_display_split(summary):
    split = str(summary.get("plot_selection", {}).get("P1_split", "inner"))
    return "test confirmation" if split == "test" else f"{split} development evaluation"


def _seed_marker_caption(seeds):
    markers = [f"{SEED_MARKERS[index % len(SEED_MARKERS)]}={seed}" for index, seed in enumerate(seeds)]
    return "Seed markers: " + ", ".join(markers) + ".\nseed_mean averages fitted-seed risks within each battery."


def _plot_p1_risks(plt, summary, rows, directory):
    rows, metric = _selection(summary, rows)
    rows = [row for row in rows if _number(row.get("value")) is not None]
    if not rows:
        return []
    arms = sorted({str(row["arm"]) for row in rows})
    fig, ax = plt.subplots(figsize=(max(8, len(arms) * .8), 5.6))
    seeds = _point_panel(ax, rows, "value", lambda row: arms.index(str(row["arm"])))
    ax.set_xticks(range(len(arms)), arms, rotation=30, ha="right")
    ax.set_ylabel(metric)
    ax.set_title(f"P1 {_p1_display_split(summary)} risks by domain and fitted seed")
    ax.legend(title="Source domain / aggregate", bbox_to_anchor=(1.02, 1.), loc="upper left", fontsize=8)
    ax.text(0., -.28, _seed_marker_caption(seeds), transform=ax.transAxes, fontsize=8)
    return [_save_figure(plt, fig, directory / "P1_development_domain_seed.png")]


def _plot_p1_comparisons(plt, summary, rows, directory):
    rows, metric = _selection(summary, rows)
    rows = [row for row in rows if _number(row.get("gain")) is not None]
    if not rows:
        return []
    names = sorted({f"{row['candidate']} vs {row['control']}" for row in rows})
    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.1), 5.6))
    seeds = _point_panel(ax, rows, "gain", lambda row: names.index(f"{row['candidate']} vs {row['control']}"), zero=True)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_ylabel(f"Control minus candidate ({metric})")
    ax.set_title(f"P1 {_p1_display_split(summary)} paired-cohort comparisons")
    ax.legend(title="Source domain / aggregate", bbox_to_anchor=(1.02, 1.), loc="upper left", fontsize=8)
    ax.text(0., -.28, _seed_marker_caption(seeds), transform=ax.transAxes, fontsize=8)
    return [_save_figure(plt, fig, directory / "P1_paired_comparisons.png")]


def _plot_near_far(plt, summary, rows, directory):
    selection = summary.get("plot_selection", {})
    windows = (selection.get("near_window", "near"), selection.get("far_window", "tail"))
    rows, metric = _selection(summary, rows, windows)
    rows = [row for row in rows if _number(row.get("value")) is not None]
    if not rows:
        return []
    arms = sorted({str(row["arm"]) for row in rows})
    fig, axes = plt.subplots(1, 2, figsize=(max(12, len(arms) * 1.5), 5.), squeeze=False)
    for ax, window in zip(axes[0], windows):
        selected = [row for row in rows if row.get("window") == window]
        _point_panel(ax, selected, "value", lambda row: arms.index(str(row["arm"])))
        ax.set_xticks(range(len(arms)), arms, rotation=35, ha="right")
        ax.set_title(f"Window {window}")
        ax.set_ylabel(metric)
        if not selected:
            ax.text(.5, .5, "PENDING INPUT", ha="center", transform=ax.transAxes)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, title="Source domain / aggregate", bbox_to_anchor=(1.01, 1.), loc="upper left", fontsize=8)
    seeds = sorted({str(row.get("seed", "pooled")) for row in rows})
    axes[0, 0].text(0., -.28, _seed_marker_caption(seeds), transform=axes[0, 0].transAxes, fontsize=8)
    fig.suptitle(f"P1 {_p1_display_split(summary)} near/far risks on each supplied scoring support")
    return [_save_figure(plt, fig, directory / "P1_near_far.png")]


def _plot_dynamics(plt, rows, directory):
    selected = [row for row in rows if row.get("aggregation") in PUBLIC_CURVE_AGGREGATIONS]
    quantities = sorted({(str(row.get("quantity", "state")), str(row.get("unit", "")), str(row.get("domain", "all"))) for row in selected})
    for row in selected:
        _curve_arrays(row)
    outputs = []
    for index, (quantity, unit, domain) in enumerate(quantities):
        curves = [row for row in selected if str(row.get("quantity", "state")) == quantity
                  and str(row.get("unit", "")) == unit and str(row.get("domain", "all")) == domain]
        fig, ax = plt.subplots(figsize=(9., 5.))
        for row in curves:
            tau, values = _curve_arrays(row)
            label = " / ".join(str(row.get(k, "")) for k in ("arm", "domain", "seed"))
            ax.plot(tau, values, linewidth=1.2, alpha=.8, label=label)
        split_labels = sorted({str(row.get("split", "unspecified")) for row in curves})
        split_text = "/".join(split_labels).replace("source_validation", "source-validation")
        counts = sorted({str(row["cells"]) for row in curves if row.get("cells") is not None})
        count_text = "/".join(counts) if counts else "reported"
        ax.set_xlabel("Effective retained-record coordinate tau (record offset / 1000)")
        ax.set_ylabel(f"{quantity} ({unit})")
        ax.set_title(f"P3 {split_text} dynamics\n{domain} (outer-fold context label)")
        ax.text(0., -.18, f"Aggregate of {count_text} {split_text} cells in the named context; fixed known query grid.",
                transform=ax.transAxes, fontsize=8)
        ax.legend(bbox_to_anchor=(1.02, 1.), loc="upper left", fontsize=7)
        ax.grid(alpha=.2)
        outputs.append(_save_figure(plt, fig, directory / f"P3_dynamics_{index + 1:02d}_{_slug(quantity)}_{_slug(domain)}.png"))
    return outputs


def render(summary, plotdata, figdir):
    """Render the fixed selected rows with display changes only."""
    if summary.get("target_evaluation_authorized") is not True:
        raise ValueError("SEALED_TARGET_EVALUATION_AUTHORIZATION_REQUIRED")
    figdir = Path(figdir)
    plt = _plotting()
    figures = []
    figures.extend(_plot_p1_risks(plt, summary, summary.get("risks", []), figdir))
    figures.extend(_plot_p1_comparisons(plt, summary, summary.get("comparisons", []), figdir))
    figures.extend(_plot_near_far(plt, summary, summary.get("risks", []), figdir))
    figures.extend(_plot_dynamics(plt, plotdata.get("dynamics", []), figdir))
    return dict(
        status="DISPLAY_ONLY_RENDERED" if len(figures) == 6 else "PARTIAL_DISPLAY_INPUT",
        figures=[dict(name=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in figures],
        display_implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        canonical_reporting_sha256=hashlib.sha256(Path(__file__).with_name("reporting.py").read_bytes()).hexdigest(),
        new_training_updates=0, new_predictions=0, new_statistical_tests=0,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-json", required=True, type=Path)
    parser.add_argument("--plotdata-json", required=True, type=Path)
    parser.add_argument("--figdir", required=True, type=Path)
    args = parser.parse_args(argv)
    summary = json.loads(args.summary_json.read_text(encoding="utf-8-sig"))
    plotdata = json.loads(args.plotdata_json.read_text(encoding="utf-8-sig"))
    result = render(summary, plotdata, args.figdir)
    print(json.dumps(result, ensure_ascii=False))
    return int(result["status"] != "DISPLAY_ONLY_RENDERED")


if __name__ == "__main__":
    raise SystemExit(main())

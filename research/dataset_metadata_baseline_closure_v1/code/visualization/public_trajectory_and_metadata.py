"""Available-cell domain trajectories and metadata/risk descriptive alignment."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import plots
from scoring import (
    DOMAINS,
    SEEDS,
    authenticated_path,
    file_sha,
    load_native,
    read_json,
    require,
    write_csv,
    write_json,
)


MINIMUM_PUBLIC_CELLS = 2


def finite_or_none(values, supported):
    return [float(value) if keep else None for value, keep in zip(values, supported)]


def aggregate_trajectories(manifest_path, replay_path, summary_path):
    manifest = read_json(manifest_path)
    replay = read_json(replay_path)
    summary = read_json(summary_path)
    require(
        replay["status"] == "PASS"
        and replay["input_manifest_sha256"] == file_sha(manifest_path),
        "COMPLETE_EXISTING_ARRAY_REPLAY_NOT_BOUND",
    )
    cohort = read_json(
        authenticated_path(manifest["cohort_manifest"], manifest_path.parent)
    )["cells"]
    expected = {
        domain: sorted(name for name, row in cohort.items() if row["domain"] == domain)
        for domain in DOMAINS
    }
    replay_units = {(r["model"], r["fold"], r["seed"]): r for r in replay["arrays"]}
    models = summary["figure_models"]
    means, counts, truth = {}, {}, {}
    used = []
    for model in manifest["models"]:
        if model["name"] not in models:
            continue
        for unit in model["units"]:
            name, fold, seed = model["name"], unit["fold"], int(unit["seed"])
            prior = replay_units[(name, fold, seed)]
            require(
                prior["archive_sha256"] == unit["archive"]["sha256"],
                "SELECTED_TARGET_ARCHIVE_BINDING_CHANGED",
            )
            path = authenticated_path(unit["archive"], manifest_path.parent)
            data = load_native(dict(unit, archive_path=str(path)), expected[fold])
            require(
                data["support_signature"] == prior["support_signature"],
                "COMMON_LABEL_MASK_SCALER_SUPPORT_CHANGED",
            )
            n = data["mask"].sum(axis=0)
            total = np.where(data["mask"], data["prediction"], 0).sum(axis=0)
            means[(name, fold, seed)] = np.divide(
                total, n, out=np.zeros_like(total), where=n > 0
            )
            if fold in counts:
                np.testing.assert_array_equal(counts[fold], n)
            else:
                counts[fold] = n
                total_y = np.where(data["mask"], data["target"], 0).sum(axis=0)
                truth[fold] = np.divide(
                    total_y, n, out=np.zeros_like(total_y), where=n > 0
                )
            used.append(
                dict(
                    model=name,
                    fold=fold,
                    seed=seed,
                    archive_sha256=prior["archive_sha256"],
                )
            )
    require(len(used) == len(models) * 30, "SELECTED_TRAJECTORY_MATRIX_INCOMPLETE")
    domains = []
    rows = []
    for domain in DOMAINS:
        n = counts[domain]
        endpoint = int(np.flatnonzero(n > 0)[-1]) + 1
        index = np.arange(100, endpoint)
        publish = n[index] >= MINIMUM_PUBLIC_CELLS
        item = dict(
            domain=domain,
            records=(index + 1).tolist(),
            n_cells=n[index].astype(int).tolist(),
            observed_mean=finite_or_none(truth[domain][index], publish),
            models={},
        )
        for model in models:
            seed_means = np.stack(
                [means[(model, domain, seed)][index] for seed in SEEDS]
            )
            average, lower, upper = (
                seed_means.mean(axis=0),
                seed_means.min(axis=0),
                seed_means.max(axis=0),
            )
            item["models"][model] = dict(
                mean=finite_or_none(average, publish),
                seed_min=finite_or_none(lower, publish),
                seed_max=finite_or_none(upper, publish),
            )
            for j, record in enumerate(index + 1):
                rows.append(
                    dict(
                        domain=domain,
                        record=int(record),
                        n_cells=int(n[record - 1]),
                        model=model,
                        mean_published=bool(publish[j]),
                        observed_mean=float(truth[domain][record - 1])
                        if publish[j]
                        else None,
                        prediction_mean=float(average[j]) if publish[j] else None,
                        seed_spread_min=float(lower[j]) if publish[j] else None,
                        seed_spread_max=float(upper[j]) if publish[j] else None,
                    )
                )
        domains.append(item)
    return dict(
        status="EXISTING_VALIDATED_DOMAIN_TRAJECTORIES",
        models=models,
        seeds=list(SEEDS),
        minimum_public_cells=MINIMUM_PUBLIC_CELLS,
        domain_arrays=domains,
        statistic="available-cell native mean at each record; identical support across methods and seeds",
        seed_spread="minimum to maximum of three seed-specific available-cell mean predictions",
        support_changes="n(h) varies with legal-label availability; composition may change even at equal n",
        privacy_rule="Full n(h) retained. Means and seed spread published where at least two cells support the record.",
        source_array_replay_sha256=file_sha(replay_path),
        input_manifest_sha256=file_sha(manifest_path),
        selected_arrays=used,
    ), rows


def domain_panel(ax, support_ax, domain, models, show_ylabel=True):
    x = np.asarray(domain["records"])
    colors = plots.model_colors(models)
    observed = np.asarray(domain["observed_mean"], dtype=float)
    ax.plot(x, observed, color="#202020", lw=0.9, label="Observed mean")
    for model in models:
        row = domain["models"][model]
        prediction = np.asarray(row["mean"], dtype=float)
        low = np.asarray(row["seed_min"], dtype=float)
        high = np.asarray(row["seed_max"], dtype=float)
        ax.plot(x, prediction, color=colors[model], lw=0.75, label=model)
        ax.fill_between(x, low, high, color=colors[model], alpha=0.1, linewidth=0)
    ax.set_title(domain["domain"])
    if show_ylabel:
        ax.set_ylabel("Native SOH")
    ax.tick_params(labelbottom=False, labelsize=6)
    support_ax.step(x, domain["n_cells"], where="mid", lw=0.65, color="#5F6B73")
    support_ax.axhline(MINIMUM_PUBLIC_CELLS, color="#B4BBC0", lw=0.5, ls="--")
    support_ax.set_ylim(bottom=0)
    support_ax.set_ylabel("n(h)", fontsize=6)
    support_ax.set_xlabel("Provided-record coordinate", fontsize=6)
    support_ax.tick_params(labelsize=5.5)
    ax.set_xlim(100, x[-1])
    support_ax.set_xlim(100, x[-1])


def draw_domain_trajectories(payload, output):
    plots.style()
    output = Path(output)
    models = payload["models"]
    fig = plt.figure(figsize=(183 / 25.4, 245 / 25.4), layout="constrained")
    grid = fig.add_gridspec(5, 2, hspace=0.09, wspace=0.08)
    first_ax = None
    for index, domain in enumerate(payload["domain_arrays"]):
        sub = grid[index // 2, index % 2].subgridspec(
            2, 1, height_ratios=[3.5, 1], hspace=0.03
        )
        ax = fig.add_subplot(sub[0])
        support = fig.add_subplot(sub[1], sharex=ax)
        domain_panel(ax, support, domain, models)
        if first_ax is None:
            first_ax = ax
    handles, labels = first_ax.get_legend_handles_labels()
    fig.legend(handles, labels, ncols=3, loc="outside lower center", fontsize=6)
    fig.suptitle("Available-cell means (n≥2) · shaded seed min–max spread", fontsize=8)
    plots.save_public(fig, output / "ten_domain_mean_trajectories")
    for domain in payload["domain_arrays"]:
        fig = plt.figure(figsize=(183 / 25.4, 90 / 25.4), layout="constrained")
        grid = fig.add_gridspec(2, 1, height_ratios=[4, 1], hspace=0.04)
        ax = fig.add_subplot(grid[0])
        support = fig.add_subplot(grid[1], sharex=ax)
        domain_panel(ax, support, domain, models)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, ncols=3, loc="outside lower center", fontsize=6)
        fig.suptitle(
            "Available-cell mean (n≥2) · shaded seed min–max spread", fontsize=8
        )
        plots.save_public(fig, output / ("domain_mean_trajectory_" + domain["domain"]))


def metadata_risk_table(metadata_path, summary_path, output):
    metadata = read_json(metadata_path)
    summary = read_json(summary_path)
    selected = summary["figure_models"]
    risk = {
        (r["model"], r["domain"]): r
        for r in summary["domain_metrics"]
        if r["window"] == "full"
    }
    fields = (
        "temperature_setpoint_C",
        "chemistry",
        "nominal_capacity_Ah",
        "manufacturer",
        "form_factor",
        "charge_protocol",
        "discharge_protocol",
        "soc_window",
    )
    rows = []
    detailed = []
    for domain in metadata["domains"]:
        name = domain["domain"]
        row = dict(
            domain=name, n_cells=domain["n_cells"], source_identity=domain["identity"]
        )
        for field in fields:
            field_data = domain["metadata"][field]
            row[field + "_distribution"] = json.dumps(
                field_data["distribution"], ensure_ascii=False
            )
            row[field + "_missing"] = field_data["missing"]
        for model in selected:
            for metric in ("MAPE", "MAE", "RMSE"):
                row[model + "_" + metric] = risk[(model, name)][metric]
        rows.append(row)
        detailed.append(
            dict(
                domain=name,
                n_cells=domain["n_cells"],
                metadata={f: domain["metadata"][f] for f in fields},
                risks=[risk[(model, name)] for model in selected],
            )
        )
    output = Path(output)
    write_csv(output / "DOMAIN_METADATA_RISK_OVERVIEW.csv", rows)
    write_json(
        output / "DOMAIN_METADATA_RISK_OVERVIEW.json",
        dict(
            status="DESCRIPTIVE_ALIGNMENT_ONLY",
            domains=detailed,
            metadata_summary_sha256=file_sha(metadata_path),
            risk_summary_sha256=file_sha(summary_path),
            interpretation="Between-domain metadata and risks co-vary. No within-domain causal or physical-state identification claim.",
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    payload, rows = aggregate_trajectories(args.manifest, args.replay, args.summary)
    write_json(args.output / "DOMAIN_MEAN_TRAJECTORY_DATA.json", payload)
    write_csv(args.output / "DOMAIN_MEAN_TRAJECTORY_SOURCE_DATA.csv", rows)
    draw_domain_trajectories(payload, args.output / "figures")
    metadata_risk_table(args.metadata, args.summary, args.output)
    print(payload["status"], len(payload["selected_arrays"]), len(rows))


if __name__ == "__main__":
    main()

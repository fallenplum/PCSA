"""Render explicitly historical draft panels from completed aggregate tables.

This does not authenticate target NPZ arrays or replace the final manifest run.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

import plots
from scoring import (
    DOMAINS,
    DOMAIN_COUNTS,
    SEEDS,
    METRICS,
    file_sha,
    overall,
    select_baselines,
    write_csv,
    write_json,
)


BASELINE_NAMES = frozenset(
    (
        "BatteryMFormer-VIQ",
        "IC2ML-VIQ",
        "Vanilla-Mamba2-Flow",
        "Mamba3-Flow",
        "MambaSL-VIQ",
        "S-Mamba-VIQ",
        "iTransformer-VIQ",
        "CPMLP-VIQ",
        "PatchTST-VIQ",
        "TimeMixerPP-VIQ",
        "RUL-Mamba-VIQ",
        "CPTransformer-VIQ",
    )
)


def load_unit_tables(paths):
    units = {}
    input_rows = []
    for path in paths:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError("EXISTING_UNIT_AGGREGATES_LIST_REQUIRED")
        input_rows.append(dict(name=path.name, sha256=file_sha(path)))
        for row in rows:
            name = row["arm"]
            if name not in BASELINE_NAMES and name != "SR-111":
                continue
            if int(row["seed"]) not in SEEDS:
                continue
            key = (name, row["fold"], int(row["seed"]))
            if key in units and units[key] != row:
                raise ValueError("CONFLICTING_DUPLICATE_HISTORICAL_AGGREGATE")
            units[key] = row
    return units, input_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--units", type=Path, action="append", required=True)
    parser.add_argument("--repair-domain-seed-csv", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    units, inputs = load_unit_tables(args.units)
    domain_seeds = []
    for (model, domain, seed), unit in units.items():
        for window, metrics in unit["windows"].items():
            if metrics.get("cells", 0) <= 0:
                continue
            domain_seeds.append(
                dict(
                    model=model,
                    domain=domain,
                    seed=seed,
                    window=window,
                    cells=int(metrics["cells"]),
                    points=int(metrics.get("points", 0)),
                    **{metric: float(metrics[metric]) for metric in METRICS},
                )
            )
    if args.repair_domain_seed_csv:
        inputs.append(
            dict(
                name=args.repair_domain_seed_csv.name,
                sha256=file_sha(args.repair_domain_seed_csv),
            )
        )
        with args.repair_domain_seed_csv.open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            repair = list(csv.DictReader(stream))
        for row in repair:
            model = row["model"]
            if model not in BASELINE_NAMES or model == "SambaMixer-VIQ":
                continue
            # Historical tables may use domain or fold as the explicit grouping.
            domain = row.get("domain", row.get("fold"))
            if not row.get("cells") or int(row["cells"]) == 0:
                continue
            key = (model, domain, int(row["seed"]), row["window"])
            domain_seeds = [
                r
                for r in domain_seeds
                if (r["model"], r["domain"], r["seed"], r["window"]) != key
            ]
            domain_seeds.append(
                dict(
                    model=model,
                    domain=domain,
                    seed=int(row["seed"]),
                    window=row["window"],
                    cells=int(row["cells"]),
                    points=int(row.get("points", 0)),
                    **{metric: float(row[metric]) for metric in METRICS},
                )
            )
    groups = defaultdict(list)
    for row in domain_seeds:
        groups[(row["model"], row["domain"], row["window"])].append(row)
    domains = []
    for (model, domain, window), group in groups.items():
        if len(group) != 3 or {r["seed"] for r in group} != set(SEEDS):
            continue
        if (
            len({r["cells"] for r in group}) != 1
            or len({r["points"] for r in group}) != 1
        ):
            raise ValueError("HISTORICAL_SEED_SUPPORT_CHANGED")
        domains.append(
            dict(
                model=model,
                domain=domain,
                window=window,
                cells=group[0]["cells"],
                points=group[0]["points"],
                **{
                    metric: float(np.mean([r[metric] for r in group]))
                    for metric in METRICS
                },
            )
        )
    complete = []
    for model in sorted({row["model"] for row in domains}):
        full = {
            row["domain"]: row
            for row in domains
            if row["model"] == model and row["window"] == "full"
        }
        if set(full) == set(DOMAINS) and all(
            full[d]["cells"] == DOMAIN_COUNTS[d] for d in DOMAINS
        ):
            complete.append(model)
    domains = [r for r in domains if r["model"] in complete]
    risks = overall(domains)
    models = [
        dict(name=model, role="main" if model == "SR-111" else "baseline")
        for model in complete
    ]
    selected, ranking = select_baselines(risks, models)
    summary = dict(
        status="HISTORICAL_AGGREGATE_DRAFT_NOT_UNIFIED_ARRAY_ACCEPTANCE",
        figure_caption="Historical completed aggregates · final expanded candidate pool pending",
        figure_models=["SR-111"] + selected,
        ranking=ranking,
        overall=risks,
        domain_metrics=domains,
        domain_seed_metrics=domain_seeds,
        source_inputs=inputs,
        anchor_components=[],
        figures_do_not_replay_target_arrays=True,
        individual_cells_plotted=False,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "DRAFT_PUBLIC_SUMMARY.json", summary)
    write_csv(args.output / "DRAFT_ALL_CANDIDATE_RANKING.csv", ranking)
    plots.style()
    plots.ranking_figure(summary, args.output)
    plots.domain_risk_figure(summary, args.output)
    plots.window_figure(summary, args.output)
    print(summary["status"], summary["figure_models"])


if __name__ == "__main__":
    main()

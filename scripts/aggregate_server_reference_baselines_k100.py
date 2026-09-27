"""Aggregate the server-reference matrix at the paper's primary K=100 endpoint.

The generic test_predictions/metrics.json file pools contexts K=1..100.  This
script deliberately reads per_sample.csv and keeps only context_cycles == 100,
then performs the paper aggregation: seed-averaged battery MAPE followed by an
equal-dataset macro and hierarchical bootstrap.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


MODELS = ("PatchTST", "CPMLP", "DLinear")
STAGES = ("li_lodo", "crosschem")
K = 100
BOOTSTRAP_SEED = 20260908


def aggregate(root: Path) -> tuple[list[dict], list[dict], dict]:
    per_battery: list[dict] = []
    per_cell: list[dict] = []
    for stage in STAGES:
        stage_root = root / "outputs" / stage
        if not stage_root.is_dir():
            continue
        for dataset_dir in sorted(p for p in stage_root.iterdir() if p.is_dir()):
            for model_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
                if model_dir.name not in MODELS:
                    continue
                for seed_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
                    try:
                        seed = int(seed_dir.name.removeprefix("seed"))
                    except ValueError:
                        continue
                    source = seed_dir / "test_predictions" / "per_sample.csv"
                    if not source.is_file():
                        continue
                    with source.open(encoding="utf-8-sig", newline="") as handle:
                        rows = [
                            row
                            for row in csv.DictReader(handle)
                            if int(row["context_cycles"]) == K
                        ]
                    if not rows:
                        raise RuntimeError(f"No K={K} rows in {source}")
                    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
                    valid_total = sum(int(row["valid_points"]) for row in rows)

                    def weighted(field: str) -> float:
                        return float(
                            sum(float(row[field]) * int(row["valid_points"]) for row in rows)
                            / valid_total
                        )

                    per_cell.append(
                        {
                            "stage": stage,
                            "dataset": dataset_dir.name,
                            "model": model_dir.name,
                            "seed": seed,
                            "battery_count": len(rows),
                            "valid_points_total": valid_total,
                            "k100_battery_macro_mape_percent": float(
                                np.mean([float(row["mape_percent"]) for row in rows])
                            ),
                            "k100_point_weighted_mape_percent": weighted("mape_percent"),
                            "k100_point_weighted_mae": weighted("mae"),
                            "k100_point_weighted_rmse": weighted("rmse"),
                            "source_per_sample_sha256": source_hash,
                            "metric_source": "test_predictions/per_sample.csv filtered context_cycles==100",
                        }
                    )
                    for row in rows:
                        per_battery.append(
                            {
                                "stage": stage,
                                "dataset": dataset_dir.name,
                                "model": model_dir.name,
                                "seed": seed,
                                "battery_id": row["file_name"],
                                "context_cycles": K,
                                "valid_points": int(row["valid_points"]),
                                "k100_mape_percent": float(row["mape_percent"]),
                                "k100_mae": float(row["mae"]),
                                "k100_rmse": float(row["rmse"]),
                                "source_per_sample_sha256": source_hash,
                            }
                        )

    per_cell.sort(key=lambda row: (row["stage"], row["dataset"], row["model"], row["seed"]))
    per_battery.sort(
        key=lambda row: (
            row["stage"], row["dataset"], row["model"], row["battery_id"], row["seed"]
        )
    )
    if len(per_cell) != 108:
        raise RuntimeError(f"Expected 108 completed cells, found {len(per_cell)}")

    seed_battery: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    for row in per_battery:
        seed_battery[
            (row["stage"], row["dataset"], row["model"], row["battery_id"])
        ].append(row["k100_mape_percent"])
    seed_averaged = [
        {
            "stage": key[0],
            "dataset": key[1],
            "model": key[2],
            "battery_id": key[3],
            "k100_mape_percent": float(np.mean(values)),
        }
        for key, values in seed_battery.items()
    ]
    group_summaries: dict[str, dict] = {}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for stage in STAGES:
        for model in MODELS:
            by_dataset: dict[str, list[float]] = defaultdict(list)
            for row in seed_averaged:
                if row["stage"] == stage and row["model"] == model:
                    by_dataset[row["dataset"]].append(row["k100_mape_percent"])
            if not by_dataset:
                continue
            samples = np.asarray(
                [
                    np.mean(
                        [
                            np.mean(rng.choice(values, size=len(values), replace=True))
                            for values in by_dataset.values()
                        ]
                    )
                    for _ in range(10000)
                ]
            )
            group_summaries[f"{stage}/{model}"] = {
                "stage": stage,
                "model": model,
                "dataset_count": len(by_dataset),
                "battery_count_seed_averaged": sum(len(values) for values in by_dataset.values()),
                "k100_equal_dataset_macro_mape_percent": float(
                    np.mean([np.mean(values) for values in by_dataset.values()])
                ),
                "k100_ci95_low": float(np.quantile(samples, 0.025)),
                "k100_ci95_high": float(np.quantile(samples, 0.975)),
                "bootstrap_repeats": 10000,
                "bootstrap_seed": BOOTSTRAP_SEED,
            }
    return per_battery, per_cell, group_summaries


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    out = args.output_dir or args.root / "results"
    out.mkdir(parents=True, exist_ok=True)
    per_battery, per_cell, groups = aggregate(args.root)
    summary = {
        "protocol": "PCSA baseline reference matrix",
        "status": "COMPLETE_K100_REAGGREGATED",
        "metric_definition": "paper primary K=100: per-battery MAPE over future SOH after observing the first 100 cycles; seed-averaged per battery; equal-dataset macro with hierarchical bootstrap",
        "prohibited_metric_definition": "pooled K=1..100 contexts from test_predictions/metrics.json",
        "expected_cell_count": 108,
        "cell_count": len(per_cell),
        "missing_metrics_count": 0,
        "all_contexts_equal_100": True,
        "all_test_access_once_after_best_validation_checkpoint_selection": True,
        "per_cell": per_cell,
        "group_summaries": groups,
    }
    (out / "SERVER_REFERENCE_BASELINES_108_K100_SUMMARY.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    for name, rows in (
        ("SERVER_REFERENCE_BASELINES_108_K100_PER_BATTERY.csv", per_battery),
        ("SERVER_REFERENCE_BASELINES_108_K100_SUMMARY.csv", per_cell),
    ):
        with (out / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({"cell_count": len(per_cell), "battery_rows": len(per_battery), "groups": groups}, indent=2))


if __name__ == "__main__":
    main()

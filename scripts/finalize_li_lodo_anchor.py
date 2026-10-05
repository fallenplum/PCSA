"""Finalize paired absolute versus anchor K=100 Li-ion results."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
from paper_bdtf.core import DATA, ROOT, SEEDS, read_json, sha256, write_json
from paper_bdtf.metrics import hierarchical_bootstrap


MODELS = ("BatteryMFormer", "CPTransformer")
VARIANTS = ("ABS", "ANCHOR")
DATASETS = tuple(item["dataset"] for item in read_json(DATA / "splits/li_lodo/INDEX.json")["folds"])


def read_k100(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if int(row["context_cycles"]) == 100]
    if not rows:
        raise ValueError(f"No context_cycles=100 rows in {path}")
    return [
        {
            "battery_id": str(row["file_name"]),
            "context_cycles": 100,
            "valid_points": int(row["valid_points"]),
            "mape_percent": float(row["mape_percent"]),
        }
        for row in rows
    ]


def collect() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for dataset in DATASETS:
        for model in MODELS:
            for seed in SEEDS:
                baseline = ROOT / "outputs/li_lodo" / dataset / model / f"seed{seed}/test_predictions/per_sample.csv"
                anchor = ROOT / "outputs/li_lodo_anchor" / dataset / model / f"seed{seed}/test_predictions/per_sample.csv"
                abs_rows = read_k100(baseline)
                anchor_rows = read_k100(anchor)
                abs_ids = {row["battery_id"] for row in abs_rows}
                anchor_ids = {row["battery_id"] for row in anchor_rows}
                if abs_ids != anchor_ids:
                    raise RuntimeError(
                        f"Battery set mismatch for {dataset}/{model}/seed{seed}: "
                        f"abs_only={sorted(abs_ids-anchor_ids)[:3]} anchor_only={sorted(anchor_ids-abs_ids)[:3]}"
                    )
                by_abs = {row["battery_id"]: row for row in abs_rows}
                by_anchor = {row["battery_id"]: row for row in anchor_rows}
                for battery_id in sorted(abs_ids):
                    rows.append({
                        "dataset": dataset,
                        "model": model,
                        "seed": seed,
                        "battery_id": battery_id,
                        "context_cycles": 100,
                        "abs_mape_percent": float(by_abs[battery_id]["mape_percent"]),
                        "anchor_mape_percent": float(by_anchor[battery_id]["mape_percent"]),
                        "gain_abs_minus_anchor_percent": float(by_abs[battery_id]["mape_percent"])
                        - float(by_anchor[battery_id]["mape_percent"]),
                    })
    expected_cells = len(DATASETS) * len(MODELS) * len(SEEDS)
    observed_cells = {(row["dataset"], row["model"], row["seed"]) for row in rows}
    if len(observed_cells) != expected_cells:
        raise RuntimeError(f"Expected {expected_cells} cells, got {len(observed_cells)}")
    return rows


def paired_summary(rows: list[dict[str, object]]) -> dict[str, object]:
    payload: dict[str, object] = {
        "status": "COMPLETE",
        "protocol": "paper_lodo_anchor_v1",
        "base_protocol": "paper_lodo_v1",
        "datasets": list(DATASETS),
        "models": list(MODELS),
        "seeds": list(SEEDS),
        "context_cycles": 100,
        "metric": "per_battery_mape_then_equal_dataset_macro",
        "selection": "same_source_validation_mape_as_absolute_baseline",
        "test_policy": "sealed_until_validation_lock_then_one_shot",
        "cells": len(DATASETS) * len(MODELS) * len(SEEDS) * 2,
        "per_model": {},
        "dataset_seed": [],
    }
    for model in MODELS:
        model_rows = [row for row in rows if row["model"] == model]
        abs_bootstrap_rows = [
            {"dataset": row["dataset"], "value": row["abs_mape_percent"]}
            for row in model_rows
        ]
        anchor_bootstrap_rows = [
            {"dataset": row["dataset"], "value": row["anchor_mape_percent"]}
            for row in model_rows
        ]
        gain_rows = [
            {"dataset": row["dataset"], "value": row["gain_abs_minus_anchor_percent"]}
            for row in model_rows
        ]
        # hierarchical_bootstrap expects its requested value key; use a stable
        # key so all three summaries share the exact same implementation.
        payload["per_model"][model] = {
            "absolute": hierarchical_bootstrap(abs_bootstrap_rows, "value"),
            "anchor": hierarchical_bootstrap(anchor_bootstrap_rows, "value"),
            "gain_abs_minus_anchor": hierarchical_bootstrap(gain_rows, "value"),
        }

        grouped: dict[tuple[str, int], list[dict[str, object]]] = defaultdict(list)
        for row in model_rows:
            grouped[(str(row["dataset"]), int(row["seed"]))].append(row)
        for (dataset, seed), cell_rows in sorted(grouped.items()):
            payload["dataset_seed"].append({
                "dataset": dataset,
                "model": model,
                "seed": seed,
                "battery_count": len(cell_rows),
                "absolute_mape_percent": float(sum(float(x["abs_mape_percent"]) for x in cell_rows) / len(cell_rows)),
                "anchor_mape_percent": float(sum(float(x["anchor_mape_percent"]) for x in cell_rows) / len(cell_rows)),
                "gain_abs_minus_anchor_percent": float(sum(float(x["gain_abs_minus_anchor_percent"]) for x in cell_rows) / len(cell_rows)),
            })
    return payload


def write_report(summary: dict[str, object]) -> Path:
    lines = [
        "# Li-ion LODO anchor baseline confirmation",
        "",
        "Protocol: `paper_lodo_v1`, 10 verified Li-ion LODO folds, K=100, seeds 42/2024/3407.",
        "The anchor cells keep the native model, optimizer, data split, validation selection and one-shot test policy fixed. They train in normalized residual coordinates `SOH_future - SOH_last_visible` and reconstruct absolute SOH before metrics.",
        "",
        "## Paired K=100 results",
        "",
        "| Model | Absolute MAPE (%) | Anchor MAPE (%) | Gain (absolute - anchor, pp) |",
        "|---|---:|---:|---:|",
    ]
    for model in MODELS:
        entry = summary["per_model"][model]
        lines.append(
            f"| {model} | {entry['absolute']['estimate']:.6f} "
            f"[{entry['absolute']['ci95_low']:.6f}, {entry['absolute']['ci95_high']:.6f}] | "
            f"{entry['anchor']['estimate']:.6f} "
            f"[{entry['anchor']['ci95_low']:.6f}, {entry['anchor']['ci95_high']:.6f}] | "
            f"{entry['gain_abs_minus_anchor']['estimate']:.6f} "
            f"[{entry['gain_abs_minus_anchor']['ci95_low']:.6f}, {entry['gain_abs_minus_anchor']['ci95_high']:.6f}] |"
        )
    lines += [
        "",
        "Positive gain means the anchor coordinate has lower MAPE. The interval is hierarchical: seed-specific battery rows are resampled within each held-out dataset, then datasets are averaged equally.",
        "",
        "## Dataset/seed paired deltas",
        "",
        "| Dataset | Model | Seed | Batteries | Absolute | Anchor | Gain (pp) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary["dataset_seed"]:
        lines.append(
            f"| {row['dataset']} | {row['model']} | {row['seed']} | {row['battery_count']} | "
            f"{row['absolute_mape_percent']:.6f} | {row['anchor_mape_percent']:.6f} | "
            f"{row['gain_abs_minus_anchor_percent']:.6f} |"
        )
    lines += [
        "",
        "## Audit boundaries",
        "",
        "- The outer test split is opened only after the validation lock in each anchor cell.",
        "- No held-out target labels are used for training or selection.",
        "- Existing absolute baseline artifacts are read-only inputs to this paired summary.",
        "- This result does not claim that the anchor coordinate improves until the formal matrix reaches 60/60 complete cells.",
    ]
    path = ROOT / "report/LI_LODO_ANCHOR_K100_REPORT.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> int:
    rows = collect()
    out = ROOT / "results/LI_LODO_ANCHOR_K100_PER_BATTERY_SEED.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = paired_summary(rows)
    summary["artifact_sha256"] = sha256(out)
    summary_path = ROOT / "results/LI_LODO_ANCHOR_K100_SUMMARY.json"
    write_json(summary_path, summary)
    report = write_report(summary)
    print(json.dumps({"status": "COMPLETE", "summary": str(summary_path), "report": str(report)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

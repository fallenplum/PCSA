"""Recompute the sealed Minimal-REL-TRUE metric with paper aggregation.

This is an inference-only repair.  It reuses the already selected checkpoints
and frozen No-LoRA Moirai feature caches; it does not fit or select a model.
The primary metric is computed as:

    per-battery K=100 MAPE -> seed average per battery
    -> mean within each held-out dataset -> equal mean over 10 datasets.

The output tree intentionally contains audit files and metric records, but no
model checkpoints or feature caches.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_minimal_rel_true_no_lora_outer import (  # noqa: E402
    MinimalK100Dataset,
    evaluate_k100_per_battery,
)
from run_pcsa_minimal_model_r4 import (  # noqa: E402
    MinimalAnchoredTrajectoryModel,
    configure_deterministic_strict,
    set_seed,
)


FOLDS = [
    "CALCE",
    "HUST",
    "ISU_ILCC",
    "MATR",
    "MICH",
    "RWTH",
    "SNL",
    "Stanford_2",
    "Tongji",
    "UL_PUR",
]
SEEDS = [42, 2024, 3407]
AUDIT_FILES = [
    "FORMAL_DONE.json",
    "VALIDATION_LOCK.json",
    "run_manifest.json",
    "runner_status.json",
    "summary.json",
    "training_history.csv",
    "training_fingerprint.json",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-root",
        default=str(ROOT / "results" / "pcsa_minimal_rel_true_no_lora_formal"),
    )
    parser.add_argument(
        "--output-root",
        default=str(ROOT / "results" / "pcsa_minimal_rel_true_no_lora_formal_corrected"),
    )
    parser.add_argument(
        "--feature-root",
        default=r"D:\develop\patchtst\battery_ai\battery-tsfm-bdtf-paper\artifacts\no_lora\seed42",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--amp", choices=("on", "off"), default="on")
    return parser.parse_args()


def load_and_evaluate_cell(
    feature_path: Path,
    model_root: Path,
    output_root: Path,
    seed: int,
    batch_size: int,
    amp: str,
) -> dict[str, object]:
    output_root.mkdir(parents=True, exist_ok=True)
    lock = model_root / "VALIDATION_LOCK.json"
    best_model = model_root / "best_model.pt"
    if not lock.is_file() or not best_model.is_file():
        raise FileNotFoundError(f"Missing sealed cell evidence under {model_root}")

    set_seed(seed)
    data = np.load(feature_path, allow_pickle=False)
    feature_key = (
        "backbone_cycle_features"
        if "backbone_cycle_features" in data.files
        else "moirai_cycle_features"
    )
    split = data["split"]
    test_indices = np.flatnonzero(split == "test")
    moirai_features = data[feature_key]
    cycle_mask = data["cycle_attn_mask"].astype(bool)
    trajectory = data["soh_trajectory"].astype(np.float32)
    trajectory_mask = data["trajectory_mask"].astype(bool)
    soh_input = data["soh_input"].astype(np.float32)
    dataset = MinimalK100Dataset(
        test_indices,
        moirai_features,
        cycle_mask,
        trajectory,
        trajectory_mask,
        soh_input,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MinimalAnchoredTrajectoryModel(
        moirai_dim=moirai_features.shape[-1],
        hidden_dim=128,
        horizon=5000,
        anchor_count=128,
        temporal_layers=2,
        n_heads=4,
        dropout=0.2,
    ).to(device)
    model.use_trajectory_baseline = True
    state = torch.load(best_model, map_location=device, weights_only=True)
    model.load_state_dict(state)
    metrics, battery_metrics = evaluate_k100_per_battery(
        model,
        loader,
        device,
        amp_enabled=device.type == "cuda" and amp == "on",
        file_names=data["file_name"],
        dataset_ids=data["canonical_dataset_id"],
    )
    payload: dict[str, object] = {
        "status": "complete",
        "protocol": "PCSA_MINIMAL_REL_TRUE_NO_LORA_FORMAL_V1",
        "seed": seed,
        "feature_path": str(feature_path.resolve()),
        "feature_sha256": sha256(feature_path),
        "best_model_sha256": sha256(best_model),
        "test_batteries": int(len(test_indices)),
        "test_prefix_samples": int(len(dataset)),
        "context_cycles": 100,
        "metric_definition": (
            "per-battery MAPE over future SOH trajectory slice [100:eol), "
            "then seed-average per battery, dataset mean, and equal-weight 10-dataset macro"
        ),
        "test_metrics": metrics,
        "battery_metrics": battery_metrics,
        "test_status": "metric_recomputed_posthoc_from_existing_sealed_checkpoint",
        "outer_test": "recomputed_from_existing_sealed_checkpoint_after_validation_lock",
        "metric_recomputed_at": now_utc(),
        "metric_recomputation": "inference_only_from_existing_sealed_checkpoint",
    }
    (output_root / "outer_test_metrics.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    for name in AUDIT_FILES:
        source = model_root / name
        if source.is_file():
            shutil.copy2(source, output_root / name)
    summary_path = output_root / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {}
    summary.update(
        {
            "test_status": "metric_recomputed_posthoc_from_existing_sealed_checkpoint",
            "outer_test": "recomputed_from_existing_sealed_checkpoint_after_validation_lock",
            "metric_definition": payload["metric_definition"],
            "test_metrics": metrics,
        }
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    del model
    del data
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return payload


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(
    payloads: list[tuple[str, int, dict[str, object]]],
    output_root: Path,
) -> dict[str, object]:
    raw_rows: list[dict[str, object]] = []
    for fold, seed, payload in payloads:
        for row in payload["battery_metrics"]:  # type: ignore[index]
            raw_rows.append(
                {
                    "dataset": fold,
                    "seed": seed,
                    "battery_index": row["battery_index"],
                    "file_name": row["file_name"],
                    "future_points": row["future_points"],
                    "k100_mape_percent": row["k100_mape_percent"],
                }
            )

    per_battery: dict[tuple[str, str], list[float]] = defaultdict(list)
    per_dataset_seed: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in raw_rows:
        key = (str(row["dataset"]), str(row["file_name"]))
        per_battery[key].append(float(row["k100_mape_percent"]))
        per_dataset_seed[(str(row["dataset"]), int(row["seed"]))].append(
            float(row["k100_mape_percent"])
        )

    averaged_rows: list[dict[str, object]] = []
    for (dataset, file_name), values in sorted(per_battery.items()):
        if len(values) != len(SEEDS):
            raise ValueError(f"Expected {len(SEEDS)} seeds for {dataset}/{file_name}, got {len(values)}")
        averaged_rows.append(
            {
                "dataset": dataset,
                "file_name": file_name,
                "seed_count": len(values),
                "seed_averaged_k100_mape_percent": float(np.mean(values)),
            }
        )

    dataset_values: dict[str, list[float]] = defaultdict(list)
    for row in averaged_rows:
        dataset_values[str(row["dataset"])].append(
            float(row["seed_averaged_k100_mape_percent"])
        )
    dataset_rows = [
        {
            "dataset": dataset,
            "battery_count": len(values),
            "dataset_mean_k100_mape_percent": float(np.mean(values)),
        }
        for dataset, values in sorted(dataset_values.items())
    ]
    if [row["dataset"] for row in dataset_rows] != FOLDS:
        raise ValueError("Dataset set/order does not match the locked 10-fold protocol")
    macro = float(np.mean([row["dataset_mean_k100_mape_percent"] for row in dataset_rows]))

    dataset_seed_rows = [
        {
            "dataset": dataset,
            "seed": seed,
            "battery_count": len(values),
            "dataset_mean_k100_mape_percent": float(np.mean(values)),
        }
        for (dataset, seed), values in sorted(per_dataset_seed.items())
    ]
    seed_macro: list[dict[str, object]] = []
    for seed in SEEDS:
        values = [
            float(row["dataset_mean_k100_mape_percent"])
            for row in dataset_seed_rows
            if int(row["seed"]) == seed
        ]
        if len(values) != len(FOLDS):
            raise ValueError(f"Missing fold for seed {seed}")
        seed_macro.append(
            {
                "seed": seed,
                "dataset_count": len(values),
                "dataset_macro_k100_mape_percent": float(np.mean(values)),
            }
        )

    write_csv(
        output_root / "per_battery_k100.csv",
        raw_rows,
        ["dataset", "seed", "battery_index", "file_name", "future_points", "k100_mape_percent"],
    )
    write_csv(
        output_root / "per_battery_seed_averaged_k100.csv",
        averaged_rows,
        ["dataset", "file_name", "seed_count", "seed_averaged_k100_mape_percent"],
    )
    write_csv(
        output_root / "per_dataset_seed_k100.csv",
        dataset_seed_rows,
        ["dataset", "seed", "battery_count", "dataset_mean_k100_mape_percent"],
    )
    write_csv(
        output_root / "per_dataset_k100.csv",
        dataset_rows,
        ["dataset", "battery_count", "dataset_mean_k100_mape_percent"],
    )
    per_cell_rows = []
    for fold, seed, payload in payloads:
        metrics = payload["test_metrics"]  # type: ignore[index]
        per_cell_rows.append(
            {
                "dataset": fold,
                "seed": seed,
                "battery_count": payload["test_batteries"],
                "k100_per_battery_macro_mape_percent": metrics["k100_per_battery_macro_mape_percent"],
                "k100_point_weighted_mape_percent": metrics["k100_point_weighted_mape_percent"],
                "k100_future_points": metrics["k100_future_points"],
            }
        )
    write_csv(
        output_root / "per_cell.csv",
        per_cell_rows,
        [
            "dataset",
            "seed",
            "battery_count",
            "k100_per_battery_macro_mape_percent",
            "k100_point_weighted_mape_percent",
            "k100_future_points",
        ],
    )

    summary: dict[str, object] = {
        "protocol": "PCSA_MINIMAL_REL_TRUE_NO_LORA_FORMAL_V1",
        "status": "COMPLETE",
        "outer_test": "originally_evaluated_after_validation_lock; metric_recomputed_posthoc_from_existing_sealed_checkpoint",
        "fit_count": len(payloads),
        "fold_count": len(FOLDS),
        "seed_count": len(SEEDS),
        "feature_source": "original_frozen_moirai_no_lora",
        "feature_cache_seed": 42,
        "metric_definition": (
            "per-battery K=100 MAPE over trajectory slice [100:eol); "
            "seed-average per battery; dataset mean; equal-weight 10-dataset macro"
        ),
        "metrics": {
            "dataset_macro_k100_mape_percent": macro,
            "dataset_macro_seed_std_pp": float(
                statistics.pstdev(
                    [float(row["dataset_macro_k100_mape_percent"]) for row in seed_macro]
                )
            ),
            "cell_macro_per_battery_k100_mape_percent": float(
                np.mean(
                    [
                        float(row["k100_per_battery_macro_mape_percent"])
                        for row in per_cell_rows
                    ]
                )
            ),
            "cell_macro_point_weighted_k100_diagnostic_percent": float(
                np.mean(
                    [float(row["k100_point_weighted_mape_percent"]) for row in per_cell_rows]
                )
            ),
        },
        "fold_summary": dataset_rows,
        "seed_summary": seed_macro,
        "rows": {
            "per_battery_seed_rows": len(raw_rows),
            "seed_averaged_battery_rows": len(averaged_rows),
            "dataset_rows": len(dataset_rows),
        },
        "metric_recomputed_at": now_utc(),
        "metric_recomputation": "inference_only_from_existing_sealed_checkpoints",
    }
    (output_root / "FORMAL_SUMMARY.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def write_report(summary: dict[str, object], output_root: Path) -> None:
    metrics = summary["metrics"]  # type: ignore[index]
    lines = [
        "# PCSA_MINIMAL_REL_TRUE_NO_LORA_FORMAL_V1",
        "",
        "- status: **COMPLETE**",
        "- fits: 30 (10 folds × 3 downstream seeds)",
        "- original outer test checkpoint selection: completed after each validation lock",
        "- metric repair: post-hoc inference from the same sealed checkpoints; no retraining or reselection",
        "- feature source: original frozen Moirai, Battery-adapter/LoRA OFF",
        "- repair: inference-only metric recomputation; no model retraining or checkpoint reselection",
        "",
        "## Locked primary metric",
        "",
        "Per held-out battery, compute MAPE on the future SOH trajectory slice `[100:eol)` after the first 100 observed cycles. Average the three downstream seeds for each battery, average batteries within each held-out dataset, then give the 10 datasets equal weight.",
        "",
        "## Corrected result",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Dataset-macro K=100 per-battery MAPE (%) | {float(metrics['dataset_macro_k100_mape_percent']):.6f} |",
        f"| Seed std of dataset-macro MAPE (pp) | {float(metrics['dataset_macro_seed_std_pp']):.6f} |",
        f"| Cell macro per-battery K=100 MAPE (%) | {float(metrics['cell_macro_per_battery_k100_mape_percent']):.6f} |",
        f"| Cell macro point-weighted K=100 diagnostic (%) | {float(metrics['cell_macro_point_weighted_k100_diagnostic_percent']):.6f} |",
        "",
        "The point-weighted cell value is retained only as a diagnostic. It is not the paper comparison metric and must not be compared with CPMPL's battery-macro result.",
        "",
        "## Dataset means",
        "",
        "| Dataset | Held-out batteries | Seed-averaged K=100 MAPE (%) |",
        "|---|---:|---:|",
    ]
    for row in summary["fold_summary"]:  # type: ignore[index]
        lines.append(
            f"| {row['dataset']} | {int(row['battery_count'])} | {float(row['dataset_mean_k100_mape_percent']):.6f} |"
        )
    lines.extend(
        [
            "",
            "## Seed means",
            "",
            "| Seed | Dataset-macro K=100 MAPE (%) |",
            "|---:|---:|",
        ]
    )
    for row in summary["seed_summary"]:  # type: ignore[index]
        lines.append(
            f"| {int(row['seed'])} | {float(row['dataset_macro_k100_mape_percent']):.6f} |"
        )
    lines.extend(
        [
            "",
            "All corrected per-cell files retain the original feature and checkpoint hashes. The raw feature caches, checkpoints, and training logs are external to this audit bundle.",
            "",
        ]
    )
    (output_root / "FORMAL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    source_root = Path(args.source_root).resolve()
    output_root = Path(args.output_root).resolve()
    feature_root = Path(args.feature_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    configure_deterministic_strict()

    payloads: list[tuple[str, int, dict[str, object]]] = []
    for fold in FOLDS:
        for seed in SEEDS:
            print(f"[recompute] {fold} seed={seed}", flush=True)
            payload = load_and_evaluate_cell(
                feature_root / fold / "features" / "moirai_features.npz",
                source_root / fold / f"seed{seed}",
                output_root / fold / f"seed{seed}",
                seed,
                args.batch_size,
                args.amp,
            )
            payloads.append((fold, seed, payload))
    summary = aggregate(payloads, output_root)
    write_report(summary, output_root)
    protocol_source = source_root / "PROTOCOL.json"
    protocol = json.loads(protocol_source.read_text(encoding="utf-8"))
    protocol["metric_definition"] = (
        "per-battery K=100 MAPE over trajectory slice [100:eol); "
        "seed-average per battery; dataset mean; equal-weight 10-dataset macro"
    )
    protocol["metric_aggregation"] = {
        "battery_level": "mean absolute percentage error over each battery's future SOH points",
        "seed_level": "mean across seeds for the same battery",
        "dataset_level": "mean across held-out batteries",
        "macro_level": "equal mean over the 10 held-out datasets",
    }
    protocol["source_hashes"]["evaluator.py"] = sha256(
        ROOT / "scripts" / "evaluate_minimal_rel_true_no_lora_outer.py"
    )
    protocol["metric_recomputed_at"] = now_utc()
    (output_root / "PROTOCOL.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    status = {
        "protocol": "PCSA_MINIMAL_REL_TRUE_NO_LORA_FORMAL_V1",
        "status": "COMPLETE",
        "total": len(payloads),
        "completed": len(payloads),
        "pending": 0,
        "active": [],
        "workers": 1,
        "outer_test": "evaluated_once_after_validation_lock",
        "metric_definition": protocol["metric_definition"],
        "metric_recomputed_at": summary["metric_recomputed_at"],
    }
    (output_root / "STATUS.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    manifest = {
        "status": "COMPLETE",
        "protocol": "PCSA_MINIMAL_REL_TRUE_NO_LORA_FORMAL_V1",
        "metric_recomputation": "inference_only_from_existing_sealed_checkpoints",
        "source_root": str(source_root),
        "output_root": str(output_root),
        "feature_root": str(feature_root),
        "cells": len(payloads),
        "checkpoints_reused": True,
        "retrained": False,
        "metric_definition": protocol["metric_definition"],
        "created_at": now_utc(),
    }
    (output_root / "METRIC_RECOMPUTE_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary["metrics"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

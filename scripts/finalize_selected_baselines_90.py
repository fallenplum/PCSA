"""Aggregate the first 90 completed local baseline cells at the formal K=100 endpoint.

Scope is deliberately fixed to the local Li-LODO matrix:
10 datasets x 3 selected models x 3 seeds = 90 cells.
Cross-chemistry cells are outside this artifact and remain pending.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from paper_bdtf.core import DATA, OUTPUTS, ROOT, SEEDS, read_json, sha256, write_json
from paper_bdtf.metrics import hierarchical_bootstrap


MODELS = ("BatteryMFormer", "CPTransformer", "iTransformer")
STAGE = "li_lodo"
CONTEXT = 100
BOOTSTRAP_REPEATS = 10000
BOOTSTRAP_SEED = 20260908


def datasets() -> list[str]:
    return [str(row["dataset"]) for row in read_json(DATA / "splits/li_lodo/INDEX.json")["folds"]]


def cell_dir(dataset: str, model: str, seed: int) -> Path:
    return OUTPUTS / STAGE / dataset / model / f"seed{seed}"


def validate_cell(dataset: str, model: str, seed: int) -> tuple[dict, Path]:
    root = cell_dir(dataset, model, seed)
    marker_path = root / "DONE.json"
    if not marker_path.is_file():
        raise RuntimeError(f"missing DONE.json: {root}")
    marker = read_json(marker_path)
    required = {
        "status": "complete",
        "dataset": dataset,
        "model": model,
        "seed": seed,
        "formal_table_eligible": True,
    }
    for key, expected in required.items():
        if marker.get(key) != expected:
            raise RuntimeError(f"invalid {key} for {root}: {marker.get(key)!r} != {expected!r}")
    # DONE.json stores primary_artifact relative to the repository root.
    data_path = ROOT / marker["primary_artifact"]
    if not data_path.is_file() or marker.get("primary_artifact_sha256") != sha256(data_path):
        raise RuntimeError(f"primary artifact hash mismatch: {root}")
    split_path = DATA / "splits" / STAGE / f"{dataset}.json"
    config_path = ROOT / "configs/baselines.json"
    if marker.get("split_sha256") != sha256(split_path):
        raise RuntimeError(f"split hash mismatch: {root}")
    if marker.get("config_sha256") != sha256(config_path):
        raise RuntimeError(f"config hash mismatch: {root}")
    if marker.get("data_sha256") is None:
        raise RuntimeError(f"missing data provenance: {root}")
    return marker, data_path


def read_cell_rows(dataset: str, model: str, seed: int, path: Path) -> list[dict[str, object]]:
    # ``per_cell.csv`` is a pooled summary over all 1..100 prefix contexts;
    # its ``contexts=100`` field is a count, not the K=100 endpoint. The
    # formal endpoint is the single ``context_cycles=100`` row in per_sample.csv.
    endpoint = path.parent / "per_sample.csv"
    if not endpoint.is_file():
        raise RuntimeError(f"missing per-sample artifact for K=100: {endpoint}")
    rows = []
    with endpoint.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if int(row["context_cycles"]) != CONTEXT:
                continue
            rows.append({
                "stage": STAGE,
                "dataset": dataset,
                "model": model,
                "seed": seed,
                "battery_id": row["file_name"],
                "context_cycles": int(row["context_cycles"]),
                "valid_points": int(row["valid_points"]),
                "mape_percent": float(row["mape_percent"]),
                "mae": float(row["mae"]),
                "rmse": float(row["rmse"]),
            })
    if not rows:
        raise RuntimeError(f"missing K=100 endpoint rows: {endpoint}")
    if len({str(row["battery_id"]) for row in rows}) != len(rows):
        raise RuntimeError(f"duplicate K=100 endpoint rows: {endpoint}")
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise RuntimeError(f"empty output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_rows(rows: list[dict[str, object]], keys: tuple[str, ...]) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    output = []
    for key, group in sorted(grouped.items(), key=lambda item: tuple(str(x) for x in item[0])):
        item = {field: value for field, value in zip(keys, key)}
        item.update({
            "battery_count": len(group),
            "mape_percent": float(np.mean([float(x["mape_percent"]) for x in group])),
            "mae": float(np.mean([float(x["mae"]) for x in group])),
            "rmse": float(np.mean([float(x["rmse"]) for x in group])),
        })
        output.append(item)
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.repo_root.resolve()
    if root != ROOT.resolve():
        raise SystemExit(f"run from the locked repository root: {ROOT}")

    ds = datasets()
    expected = len(ds) * len(MODELS) * len(SEEDS)
    rows: list[dict[str, object]] = []
    cell_records = []
    for dataset in ds:
        for model in MODELS:
            for seed in SEEDS:
                marker, artifact = validate_cell(dataset, model, int(seed))
                cell_rows = read_cell_rows(dataset, model, int(seed), artifact)
                rows.extend(cell_rows)
                cell_records.append({
                    "stage": STAGE,
                    "dataset": dataset,
                    "model": model,
                    "seed": int(seed),
                    "battery_count": len(cell_rows),
                    "primary_artifact": str(artifact.relative_to(ROOT)).replace("\\", "/"),
                    "primary_artifact_sha256": marker["primary_artifact_sha256"],
                    "data_sha256": marker["data_sha256"],
                    "split_sha256": marker["split_sha256"],
                    "config_sha256": marker["config_sha256"],
                })

    if len(cell_records) != expected:
        raise RuntimeError(f"expected {expected} cells, found {len(cell_records)}")

    out = ROOT / "results"
    per_seed = mean_rows(rows, ("stage", "dataset", "model", "seed"))
    seed_averaged = []
    grouped_seed: dict[tuple[str, str, str, str, int], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped_seed[(str(row["stage"]), str(row["dataset"]), str(row["model"]), str(row["battery_id"]), int(row["context_cycles"]))].append(row)
    for key, group in sorted(grouped_seed.items()):
        stage, dataset, model, battery, context = key
        seed_averaged.append({
            "stage": stage, "dataset": dataset, "model": model, "battery_id": battery,
            "context_cycles": context, "seed_count": len(group),
            "mape_percent": float(np.mean([float(x["mape_percent"]) for x in group])),
            "mae": float(np.mean([float(x["mae"]) for x in group])),
            "rmse": float(np.mean([float(x["rmse"]) for x in group])),
        })
    dataset_macro = mean_rows(seed_averaged, ("stage", "dataset", "model", "context_cycles"))
    model_values = defaultdict(list)
    for row in dataset_macro:
        model_values[str(row["model"])].append(float(row["mape_percent"]))
    model_summary = [{
        "stage": STAGE, "model": model, "context_cycles": CONTEXT,
        "dataset_count": len(values), "mape_percent": float(np.mean(values)),
        "aggregation": "seed-average battery MAPE then equal-dataset macro",
    } for model, values in sorted(model_values.items())]
    bootstrap = {}
    for model in MODELS:
        model_rows = [row for row in seed_averaged if row["model"] == model]
        # Match the paper helper's hierarchical dataset bootstrap, with a fixed
        # explicit seed recorded in the result manifest.
        bootstrap[model] = hierarchical_bootstrap(model_rows, "mape_percent", repeats=BOOTSTRAP_REPEATS, seed=BOOTSTRAP_SEED)

    write_csv(out / "SELECTED_BASELINES_LOCAL_90_PER_BATTERY_PER_SEED.csv", rows)
    write_csv(out / "SELECTED_BASELINES_LOCAL_90_SEED_AVERAGED_PER_BATTERY.csv", seed_averaged)
    write_csv(out / "SELECTED_BASELINES_LOCAL_90_PER_SEED.csv", per_seed)
    write_csv(out / "SELECTED_BASELINES_LOCAL_90_DATASET_MACRO.csv", dataset_macro)
    write_csv(out / "SELECTED_BASELINES_LOCAL_90_MODEL_SUMMARY.csv", model_summary)
    write_csv(out / "SELECTED_BASELINES_LOCAL_90_CELL_MANIFEST.csv", cell_records)

    payload = {
        "status": "COMPLETE",
        "scope": "first_90_local_formal_baseline_cells",
        "stage": STAGE,
        "context_cycles": CONTEXT,
        "datasets": ds,
        "models": list(MODELS),
        "seeds": [int(x) for x in SEEDS],
        "expected_cells": expected,
        "completed_cells": len(cell_records),
        "pending_cells_in_scope": 0,
        "excluded_scope": {"crosschem_completed_at_observation": 3, "crosschem_total": 18, "reason": "not part of the first 90 Li-LODO cells"},
        "metric_definition": "formal K=100 endpoint from per_sample.csv; seed-average per battery; equal-dataset macro",
        "test_access": "aggregation only; no test predictions reopened or recomputed",
        "protocol_correction": "per_cell.csv contexts=100 is an all-context count; this revision reads context_cycles=100 from per_sample.csv",
        "model_summary": model_summary,
        "hierarchical_bootstrap": {"repeats": BOOTSTRAP_REPEATS, "seed": BOOTSTRAP_SEED, "estimates": bootstrap},
        "provenance": {
            "config_sha256": sha256(ROOT / "configs/baselines.json"),
            "protocol_sha256": sha256(ROOT / "configs/protocol/li_lodo_k100.yaml"),
            "split_sha256": {dataset: sha256(DATA / "splits/li_lodo" / f"{dataset}.json") for dataset in ds},
            "cell_manifest": "results/SELECTED_BASELINES_LOCAL_90_CELL_MANIFEST.csv",
        },
        "outputs": [
            "results/SELECTED_BASELINES_LOCAL_90_PER_BATTERY_PER_SEED.csv",
            "results/SELECTED_BASELINES_LOCAL_90_SEED_AVERAGED_PER_BATTERY.csv",
            "results/SELECTED_BASELINES_LOCAL_90_PER_SEED.csv",
            "results/SELECTED_BASELINES_LOCAL_90_DATASET_MACRO.csv",
            "results/SELECTED_BASELINES_LOCAL_90_MODEL_SUMMARY.csv",
            "results/SELECTED_BASELINES_LOCAL_90_CELL_MANIFEST.csv",
            "results/SELECTED_BASELINES_LOCAL_90_SUMMARY.json",
            "reports/SELECTED_BASELINES_LOCAL_90_REPORT.md",
        ],
    }
    write_json(out / "SELECTED_BASELINES_LOCAL_90_SUMMARY.json", payload)
    lines = [
        "# Selected local baselines: first 90 cells",
        "",
        "## Scope",
        "",
        f"- Stage: `{STAGE}`; context: `K={CONTEXT}`; cells: **{len(cell_records)}/{expected}**.",
        f"- Datasets: {', '.join(ds)}.",
        f"- Models: {', '.join(MODELS)}; seeds: {', '.join(str(x) for x in SEEDS)}.",
        "- Cross-chemistry cells are excluded from this first-90 summary; the observed 3 completed cross-chemistry cells remain pending in the 108-cell matrix.",
        "",
        "## Model summary",
        "",
        "| Model | K=100 MAPE (%) | 95% bootstrap CI | Datasets |",
        "|---|---:|---:|---:|",
    ]
    for row in model_summary:
        ci = bootstrap[row["model"]]
        lines.append(f"| {row['model']} | {row['mape_percent']:.6f} | [{ci['ci95_low']:.6f}, {ci['ci95_high']:.6f}] | {row['dataset_count']} |")
    lines += [
        "",
        "## Aggregation",
        "",
        "每个电池先在 3 个 seed 上取均值，再对每个数据集取电池宏平均，最后对 10 个数据集等权取宏平均。置信区间使用固定 seed 的 10,000 次层次 bootstrap。",
        "",
        "所有 90 个 cell 的 DONE.json、主预测文件、数据哈希、切分哈希、配置哈希和 formal_table_eligible 均已核验；K=100 指标读取 per_sample.csv 的 context_cycles=100 单行，未使用 per_cell.csv 的 all-context 汇总。",
        "",
        "## Boundary",
        "",
        "该汇总只回答前 90 个 Li-LODO baseline cells；不代表完整 108-cell matrix 已完成。",
    ]
    report = ROOT / "reports/SELECTED_BASELINES_LOCAL_90_REPORT.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": payload["status"], "cells": len(cell_records), "model_summary": model_summary, "summary": str((out / "SELECTED_BASELINES_LOCAL_90_SUMMARY.json").relative_to(ROOT)), "report": str(report.relative_to(ROOT))}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

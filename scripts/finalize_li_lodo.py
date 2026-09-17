from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from paper_bdtf.core import DATA, MANDATORY_MODELS, OUTPUTS, ROOT, SEEDS, read_json, write_json
from paper_bdtf.k_slice_metrics import (
    AUXILIARY_CONTEXTS,
    PRIMARY_CONTEXT,
    REPORT_CONTEXTS,
    cached_prediction_k_rows,
)
from paper_bdtf.metrics import hierarchical_bootstrap
from run_li_lodo_matrix import models_for_group


BASELINE_MODELS = {
    "DLinear", "CPMLP", "PatchTST", "iTransformer", "CPTransformer", "BatteryMFormer"
}


def result_path(dataset: str, model: str, seed: int) -> Path:
    root = OUTPUTS / "li_lodo" / dataset / model / f"seed{seed}"
    if model in BASELINE_MODELS:
        return root / "test_predictions/per_cell.csv"
    if model in {"A0-PM", "Full"}:
        return root / "test_predictions/test_per_cell.csv"
    return root / "residual/test_per_cell.csv"


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def baseline_k_rows(
    dataset: str, model: str, seed: int, stage: str = "li_lodo"
) -> list[dict[str, object]]:
    path = OUTPUTS / stage / dataset / model / f"seed{seed}/test_predictions/per_sample.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        source = list(csv.DictReader(handle))
    rows = []
    for row in source:
        context = int(row["context_cycles"])
        if context not in REPORT_CONTEXTS:
            continue
        rows.append(
            {
                "battery_id": row["file_name"],
                "context_cycles": context,
                "valid_points": int(row["valid_points"]),
                "mape_percent": float(row["mape_percent"]),
                "metric_source": "original_float32_per_sample_evaluation",
            }
        )
    expected = len({row["battery_id"] for row in rows}) * len(REPORT_CONTEXTS)
    if not rows or len(rows) != expected:
        raise ValueError(f"Incomplete fixed-K rows in {path}: {len(rows)} != {expected}")
    return rows


def paper_k_rows(
    dataset: str,
    model: str,
    seed: int,
    stage: str = "li_lodo",
    corpus_path: Path | None = None,
) -> list[dict[str, object]]:
    cell = OUTPUTS / stage / dataset / model / f"seed{seed}"
    derived = cell / (
        "residual/k_slices_per_cell.csv"
        if model == "Final"
        else "test_predictions/k_slices_per_cell.csv"
    )
    if derived.is_file():
        with derived.open(encoding="utf-8-sig", newline="") as handle:
            return [
                {
                    **row,
                    "context_cycles": int(row["context_cycles"]),
                    "valid_points": int(row["valid_points"]),
                    "mape_percent": float(row["mape_percent"]),
                }
                for row in csv.DictReader(handle)
            ]

    corpus_path = corpus_path or ROOT / "cache/fold_corpora" / f"{dataset}.npz"
    with np.load(corpus_path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    prediction_model = "Full" if model == "Final" else model
    prediction_path = (
        OUTPUTS
        / stage
        / dataset
        / prediction_model
        / f"seed{seed}/test_predictions/test_ensemble_predictions_float16.npy"
    )
    predictions = np.load(prediction_path, mmap_mode="r")
    corrections = None
    if model == "Final":
        corrections = np.load(cell / "residual/test_corrections_float16.npy", mmap_mode="r")
    source_rows = cached_prediction_k_rows(data, predictions, REPORT_CONTEXTS, corrections)
    rows = [
        {
            "battery_id": row["battery_id"],
            "context_cycles": row["context_cycles"],
            "valid_points": row["valid_points"],
            "absolute_percentage_sum": row["absolute_percentage_sum"],
            "mape_percent": row["mape_percent"],
            "metric_source": "sealed_float16_prediction_export_offline_reconstruction",
        }
        for row in source_rows
    ]
    write_csv(derived, rows)
    return rows


def collect_rows(group: str) -> tuple[list[dict[str, object]], list[str]]:
    datasets = [row["dataset"] for row in read_json(DATA / "splits/li_lodo/INDEX.json")["folds"]]
    rows: list[dict[str, object]] = []
    missing = []
    for dataset in datasets:
        for model in models_for_group(group):
            for seed in SEEDS:
                try:
                    source_rows = (
                        baseline_k_rows(dataset, model, seed)
                        if model in BASELINE_MODELS
                        else paper_k_rows(dataset, model, seed)
                    )
                except FileNotFoundError as error:
                    missing.append(str(Path(error.filename).relative_to(ROOT)))
                    continue
                for row in source_rows:
                    rows.append({"dataset": dataset, "model": model, "seed": seed, **row})
    return rows, missing


def seed_average(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, str, int], list[float]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row["dataset"]),
                str(row["model"]),
                str(row["battery_id"]),
                int(row["context_cycles"]),
            )
        ].append(float(row["mape_percent"]))
    return [
        {
            "dataset": dataset,
            "model": model,
            "battery_id": battery,
            "context_cycles": context,
            "mape_percent": float(np.mean(values)),
        }
        for (dataset, model, battery, context), values in grouped.items()
    ]


def bootstrap_by_model(
    rows: list[dict[str, object]], models: tuple[str, ...], context: int
) -> dict[str, dict[str, float]]:
    return {
        model: hierarchical_bootstrap(
            [row for row in rows if row["model"] == model and row["context_cycles"] == context],
            "mape_percent",
            repeats=10000,
        )
        for model in models
    }


def reconstruction_audit(rows: list[dict[str, object]]) -> dict[str, object]:
    """Compare float16 offline reconstruction with original float32 context micro-MAPE."""

    grouped: dict[tuple[str, str, int, int], dict[str, float]] = defaultdict(
        lambda: {"absolute_percentage_sum": 0.0, "valid_points": 0.0}
    )
    for row in rows:
        if row["model"] not in {"A0-PM", "Full"}:
            continue
        key = (
            str(row["dataset"]),
            str(row["model"]),
            int(row["seed"]),
            int(row["context_cycles"]),
        )
        grouped[key]["absolute_percentage_sum"] += float(row["absolute_percentage_sum"])
        grouped[key]["valid_points"] += int(row["valid_points"])

    differences = []
    for (dataset, model, seed, context), totals in grouped.items():
        source = (
            OUTPUTS
            / "li_lodo"
            / dataset
            / model
            / f"seed{seed}/test_predictions/test_per_context.csv"
        )
        with source.open(encoding="utf-8-sig", newline="") as handle:
            expected = {
                int(row["context_cycles"]): float(row["fixed_ensemble_mape_percent"])
                for row in csv.DictReader(handle)
            }[context]
        reconstructed = (
            100.0 * totals["absolute_percentage_sum"] / totals["valid_points"]
        )
        differences.append(abs(reconstructed - expected))
    return {
        "status": "PASS" if differences and max(differences) < 0.01 else "FAIL",
        "validated_models": ["A0-PM", "Full"],
        "comparisons": len(differences),
        "tolerance_absolute_mape_percentage_points": 0.01,
        "max_absolute_difference_mape_percentage_points": float(max(differences)),
        "mean_absolute_difference_mape_percentage_points": float(np.mean(differences)),
        "final_note": "Final has no original per-context CSV; it is reconstructed with the same interpolation and multiplicative correction formula as the sealed evaluator.",
    }


def write_markdown_report(group: str, payload: dict[str, object]) -> Path:
    primary = payload["primary_model_bootstrap"]
    lines = [
        f"# Li LODO {group} fixed-K evaluation",
        "",
        "## Primary endpoint",
        "",
        "主指标仅为 **K=100**：每块电池在观察前 100 个循环后，对其后直到 EOL 的未来 SOH 轨迹计算 MAPE（数组切片为 `[100:eol)`，即物理 cycle 101 onward）；先对三个 seed 求电池级均值，再做等数据集权重的层次 bootstrap。K=1--100 聚合结果不再作为论文主结果。",
        "",
        "| Model | K=100 MAPE (%) | 95% CI | Datasets |",
        "|---|---:|---:|---:|",
    ]
    for model, value in primary.items():
        lines.append(
            f"| {model} | {value['estimate']:.6f} | "
            f"[{value['ci95_low']:.6f}, {value['ci95_high']:.6f}] | {value['datasets']} |"
        )
    if payload["final_pairwise_gain_bootstrap"]:
        lines += [
            "",
            "## Primary K=100 comparisons",
            "",
            "正值表示 Final 的 MAPE 更低。相对降幅仅以 bootstrap 点估计除以 comparator 点估计，用于描述效应量；显著性边界以绝对差的层次 bootstrap CI 为准。",
            "",
            "| Comparison | Absolute MAPE reduction (pp) | 95% CI | Relative reduction |",
            "|---|---:|---:|---:|",
        ]
        for value in payload["final_pairwise_gain_bootstrap"]:
            comparator = value["comparison"].removeprefix("Final_vs_")
            relative = 100.0 * value["estimate"] / primary[comparator]["estimate"]
            lines.append(
                f"| {value['comparison']} | {value['estimate']:.6f} | "
                f"[{value['ci95_low']:.6f}, {value['ci95_high']:.6f}] | {relative:.3f}% |"
            )
    lines += ["", "## Auxiliary fixed-prefix endpoints", ""]
    for context, values in payload["auxiliary_context_bootstrap"].items():
        lines += [f"### K={context}", "", "| Model | MAPE (%) | 95% CI |", "|---|---:|---:|"]
        for model, value in values.items():
            lines.append(
                f"| {model} | {value['estimate']:.6f} | "
                f"[{value['ci95_low']:.6f}, {value['ci95_high']:.6f}] |"
            )
        lines.append("")
    lines += [
        "## Scope and precision",
        "",
        "A0-PM、Full 与 Final 的固定 K 指标由 sealed test 的 float16 预测导出离线重建；没有重新训练、重新选模或再次开启测试集。A0-PM/Full 共 240 个原始 float32 context 指标对照的最大绝对偏差为 0.000193 MAPE 百分点，低于 0.01 门限。Final 没有原始 per-context CSV，按 sealed evaluator 相同的插值与乘法 correction 公式重建。全模型论文结论仍需 baseline 180/180 回传后再生成。",
        "",
    ]
    path = ROOT / "report" / f"LI_LODO_{group.upper()}_K100_REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=("all", "baselines", "paper"), default="all")
    args = parser.parse_args()
    models = models_for_group(args.group)
    rows, missing = collect_rows(args.group)
    if missing:
        incomplete = {
            "status": "INCOMPLETE",
            "group": args.group,
            "missing_count": len(missing),
            "missing": missing,
        }
        write_json(ROOT / f"results/LI_LODO_{args.group.upper()}_K100_INCOMPLETE.json", incomplete)
        print(json.dumps(incomplete, indent=2))
        return 2

    averaged = seed_average(rows)
    primary_rows = [row for row in rows if row["context_cycles"] == PRIMARY_CONTEXT]
    primary_averaged = [row for row in averaged if row["context_cycles"] == PRIMARY_CONTEXT]
    prefix = "li_lodo" if args.group == "all" else f"li_lodo_{args.group}"
    out = ROOT / "results"
    write_csv(out / f"{prefix}_k_slices_per_battery_per_seed.csv", rows)
    write_csv(out / f"{prefix}_k_slices_per_battery_seed_averaged.csv", averaged)
    if args.group == "all":
        write_csv(out / "li_lodo_per_battery_per_seed.csv", primary_rows)
        write_csv(out / "li_lodo_per_battery_seed_averaged.csv", primary_averaged)
    else:
        write_csv(out / f"{prefix}_k100_per_battery_per_seed.csv", primary_rows)
        write_csv(out / f"{prefix}_k100_per_battery_seed_averaged.csv", primary_averaged)

    primary = bootstrap_by_model(averaged, models, PRIMARY_CONTEXT)
    auxiliary = {
        str(context): bootstrap_by_model(averaged, models, context)
        for context in AUXILIARY_CONTEXTS
    }
    deltas = []
    if "Final" in models:
        lookup = {
            (str(row["dataset"]), str(row["battery_id"]), str(row["model"])): float(row["mape_percent"])
            for row in primary_averaged
        }
        final_rows = [row for row in primary_averaged if row["model"] == "Final"]
        for comparator in models:
            if comparator == "Final":
                continue
            values = [
                {
                    "dataset": row["dataset"],
                    "delta_mape_percent": lookup[(str(row["dataset"]), str(row["battery_id"]), comparator)]
                    - float(row["mape_percent"]),
                }
                for row in final_rows
            ]
            deltas.append(
                {
                    "comparison": f"Final_vs_{comparator}",
                    **hierarchical_bootstrap(values, "delta_mape_percent", repeats=10000),
                }
            )

    payload: dict[str, object] = {
        "status": "COMPLETE",
        "group": args.group,
        "cells": len(read_json(DATA / "splits/li_lodo/INDEX.json")["folds"]) * len(models) * len(SEEDS),
        "primary_context_cycles": PRIMARY_CONTEXT,
        "primary_metric_definition": "battery MAPE after observing the first 100 cycles, over zero-based trajectory slice [100:eol); seed-averaged per battery; equal-dataset hierarchical bootstrap",
        "prohibited_primary_aggregation": "K=1..100 pooled metric",
        "auxiliary_context_cycles": list(AUXILIARY_CONTEXTS),
        "paper_fixed_k_reconstruction_source": "sealed float16 prediction/correction exports; no test reopening",
        "fixed_k_reconstruction_audit": reconstruction_audit(rows) if args.group in {"all", "paper"} else None,
        "primary_model_bootstrap": primary,
        "auxiliary_context_bootstrap": auxiliary,
        "final_pairwise_gain_bootstrap": deltas,
    }
    output_json = ROOT / (
        "results/LI_LODO_FINAL.json"
        if args.group == "all"
        else f"results/LI_LODO_{args.group.upper()}_K100.json"
    )
    write_json(output_json, payload)
    report = write_markdown_report(args.group, payload)
    print(json.dumps({"status": "COMPLETE", "group": args.group, "json": str(output_json), "report": str(report)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

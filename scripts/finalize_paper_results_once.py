"""Finalize existing PCSA result cells without launching any training.

This script consumes only validated DONE markers and sealed test tables.  It
creates citable multi-seed summaries, a paired hierarchical bootstrap for the
Full versus Moirai-NoLoRA-PCSA comparison, and a coverage manifest for the
incomplete legacy baseline matrix.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

import _bootstrap  # noqa: F401
from paper_bdtf.core import DATA, ROOT, SEEDS, read_json, sha256


LI_DATASETS = tuple(row["dataset"] for row in read_json(DATA / "splits/li_lodo/INDEX.json")["folds"])
TARGETS = ("Na-ion", "Zn-ion")
NO_LORA = "Moirai-NoLoRA-PCSA"
PAIR_MODELS = ("Full", NO_LORA)
CORE_MODELS = ("A0-PM", "Full", NO_LORA)
BASELINE_MODELS = (
    "DLinear",
    "CPMLP",
    "PatchTST",
    "iTransformer",
    "CPTransformer",
    "BatteryMFormer",
)
ALL_MODELS = CORE_MODELS + BASELINE_MODELS
PRIMARY_CONTEXT = 100
BOOTSTRAP_REPEATS = 10_000
BOOTSTRAP_SEED = 20260924


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def cell_root(stage: str, entity: str, model: str, seed: int) -> Path:
    return ROOT / "outputs" / stage / entity / model / f"seed{seed}"


def valid_done(stage: str, entity: str, model: str, seed: int) -> tuple[bool, str]:
    root = cell_root(stage, entity, model, seed)
    marker = root / "DONE.json"
    if not marker.is_file():
        return False, "missing_DONE"
    value = read_json(marker)
    if value.get("status") != "complete":
        return False, "DONE_not_complete"
    if value.get("formal_table_eligible") is not True:
        return False, "not_formal_table_eligible"
    artifact = ROOT / str(value.get("primary_artifact", "__missing__"))
    if not artifact.is_file():
        return False, "missing_primary_artifact"
    return True, "PASS"


def _finite(value: str, path: Path, row_number: int) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Nonfinite metric at {path}:{row_number}")
    return number


def metric_rows(stage: str, entity: str, model: str, seed: int) -> tuple[list[dict[str, Any]], str]:
    """Read the already sealed K=100-compatible table for one cell.

    The PCSA Full/No-LoRA heads report battery-macro trajectory MAPE over the
    100-prefix evaluation. Legacy baselines report per-sample fixed-prefix
    rows, so context 100 is selected explicitly and retained as a separate
    metric definition in the output.
    """

    ok, reason = valid_done(stage, entity, model, seed)
    if not ok:
        raise FileNotFoundError(f"{cell_root(stage, entity, model, seed)} ({reason})")
    root = cell_root(stage, entity, model, seed)
    if model in CORE_MODELS:
        path = root / "test_predictions/test_per_cell.csv"
        metric_key = "model_mape_percent"
        id_key = "file_name"
        definition = "battery_macro_mape_over_all_future_points_for_100_prefixes"
    else:
        path = root / "test_predictions/per_sample.csv"
        metric_key = "mape_percent"
        id_key = "file_name"
        definition = "battery_macro_mape_at_fixed_context_K100"
    if not path.is_file():
        raise FileNotFoundError(path)
    source = read_csv(path)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, row in enumerate(source, start=2):
        if model not in CORE_MODELS and int(row["context_cycles"]) != PRIMARY_CONTEXT:
            continue
        battery_id = str(row[id_key])
        if battery_id in seen:
            raise ValueError(f"Duplicate battery {battery_id} in {path}")
        seen.add(battery_id)
        rows.append({
            "stage": stage,
            "entity": entity,
            "model": model,
            "seed": int(seed),
            "battery_id": battery_id,
            "mape_percent": _finite(row[metric_key], path, index),
            "valid_points": int(float(row.get("valid_points", "0"))),
            "metric_definition": definition,
            "source_path": str(path.relative_to(ROOT)).replace("\\", "/"),
        })
    if not rows:
        raise ValueError(f"No K=100 rows in {path}")
    return rows, definition


def collect_records() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    coverage: list[dict[str, Any]] = []
    for stage, entities, expected_entities in (
        ("li_lodo", LI_DATASETS, len(LI_DATASETS)),
        ("crosschem", TARGETS, len(TARGETS)),
    ):
        for model in ALL_MODELS:
            present_cells = 0
            expected_cells = expected_entities * len(SEEDS)
            reasons: list[str] = []
            for entity in entities:
                for seed in SEEDS:
                    try:
                        rows, _ = metric_rows(stage, entity, model, seed)
                    except (FileNotFoundError, ValueError) as error:
                        reasons.append(str(error))
                        continue
                    present_cells += 1
                    records.extend(rows)
            coverage.append({
                "stage": stage,
                "model": model,
                "expected_cells": expected_cells,
                "complete_cells": present_cells,
                "missing_cells": expected_cells - present_cells,
                "status": "COMPLETE" if present_cells == expected_cells else "PARTIAL",
                "missing_examples": " | ".join(reasons[:5]),
            })
    return records, coverage


def entity_seed_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[(row["stage"], row["entity"], row["model"], int(row["seed"]))].append(row)
    result: list[dict[str, Any]] = []
    for (stage, entity, model, seed), rows in sorted(grouped.items()):
        values = np.asarray([float(row["mape_percent"]) for row in rows], dtype=float)
        result.append({
            "stage": stage,
            "entity": entity,
            "model": model,
            "seed": seed,
            "battery_count": int(len(values)),
            "mape_percent": float(values.mean()),
            "metric_definition": rows[0]["metric_definition"],
            "source_path": rows[0]["source_path"],
        })
    return result


def percentile_bootstrap(values: Iterable[float], seed: int) -> tuple[float, float]:
    array = np.asarray(list(values), dtype=float)
    if len(array) < 2:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    samples = rng.choice(array, size=(BOOTSTRAP_REPEATS, len(array)), replace=True).mean(axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def model_summary(rows: list[dict[str, Any]], raw_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["stage"], row["model"], int(row["seed"]))].append(row)
    seed_rows: list[dict[str, Any]] = []
    for (stage, model, seed), subset in sorted(grouped.items()):
        entity_means: dict[str, list[float]] = defaultdict(list)
        for row in subset:
            entity_means[str(row["entity"])].append(float(row["mape_percent"]))
        entity_values = np.asarray([np.mean(values) for values in entity_means.values()], dtype=float)
        low, high = percentile_bootstrap(entity_values, BOOTSTRAP_SEED + seed)
        raw_battery_count = sum(
            1
            for row in raw_records
            if row["stage"] == stage and row["model"] == model and int(row["seed"]) == seed
        )
        seed_rows.append({
            "stage": stage,
            "model": model,
            "seed": seed,
            "entity_count": len(entity_values),
            "battery_count": raw_battery_count,
            "entity_equal_macro_mape_percent": float(entity_values.mean()),
            "entity_equal_macro_bootstrap95_low": low,
            "entity_equal_macro_bootstrap95_high": high,
            "metric_definition": subset[0]["metric_definition"],
        })
    return seed_rows


def overall_summary(seed_rows: list[dict[str, Any]], coverage: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in seed_rows:
        grouped[(row["stage"], row["model"])].append(row)
    coverage_map = {(row["stage"], row["model"]): row for row in coverage}
    output: list[dict[str, Any]] = []
    for (stage, model), rows in sorted(grouped.items()):
        values = np.asarray([float(row["entity_equal_macro_mape_percent"]) for row in rows], dtype=float)
        low, high = percentile_bootstrap(values, BOOTSTRAP_SEED + sum(map(ord, model)))
        cov = coverage_map[(stage, model)]
        output.append({
            "stage": stage,
            "model": model,
            "observed_seed_count": len(rows),
            "mean_over_seeds_mape_percent": float(values.mean()),
            "sample_sd_over_seeds_mape_percent": float(np.std(values, ddof=1)) if len(values) > 1 else math.nan,
            "seed_bootstrap95_low": low,
            "seed_bootstrap95_high": high,
            "entity_count_min": min(int(row["entity_count"]) for row in rows),
            "entity_count_max": max(int(row["entity_count"]) for row in rows),
            "complete_cells": cov["complete_cells"],
            "expected_cells": cov["expected_cells"],
            "coverage_status": cov["status"],
            "metric_definition": rows[0]["metric_definition"],
        })
    return output


def paired_bootstrap(
    records: list[dict[str, Any]], stage: str, entity_filter: str | None = None
) -> dict[str, Any]:
    full = {
        (row["entity"], int(row["seed"]), row["battery_id"]): float(row["mape_percent"])
        for row in records
        if row["stage"] == stage and row["model"] == "Full" and (entity_filter is None or row["entity"] == entity_filter)
    }
    no_lora = {
        (row["entity"], int(row["seed"]), row["battery_id"]): float(row["mape_percent"])
        for row in records
        if row["stage"] == stage and row["model"] == NO_LORA and (entity_filter is None or row["entity"] == entity_filter)
    }
    keys = sorted(set(full) & set(no_lora))
    if not keys or set(full) != set(no_lora):
        raise ValueError(f"Unmatched Full/No-LoRA cells for {stage}/{entity_filter}")
    grouped: dict[tuple[int, str], list[float]] = defaultdict(list)
    for entity, seed, battery in keys:
        grouped[(seed, entity)].append(no_lora[(entity, seed, battery)] - full[(entity, seed, battery)])
    seeds = sorted({seed for seed, _ in grouped})
    entities_by_seed = {seed: sorted({entity for s, entity in grouped if s == seed}) for seed in seeds}
    estimate = float(np.mean([np.mean(values) for values in grouped.values()]))
    rng = np.random.default_rng(BOOTSTRAP_SEED + (0 if entity_filter is None else sum(map(ord, entity_filter))))
    samples = np.empty(BOOTSTRAP_REPEATS, dtype=float)
    for index in range(BOOTSTRAP_REPEATS):
        selected_seeds = rng.choice(seeds, size=len(seeds), replace=True)
        seed_means: list[float] = []
        for seed in selected_seeds:
            entities = entities_by_seed[int(seed)]
            selected_entities = rng.choice(entities, size=len(entities), replace=True)
            entity_means: list[float] = []
            for entity in selected_entities:
                values = np.asarray(grouped[(int(seed), str(entity))], dtype=float)
                entity_means.append(float(rng.choice(values, size=len(values), replace=True).mean()))
            seed_means.append(float(np.mean(entity_means)))
        samples[index] = float(np.mean(seed_means))
    return {
        "stage": stage,
        "entity": entity_filter or "all_Li_LODO_datasets",
        "comparison": "Moirai-NoLoRA-PCSA_minus_Full",
        "estimate_delta_no_lora_minus_full_pp": estimate,
        "ci95_low_pp": float(np.quantile(samples, 0.025)),
        "ci95_high_pp": float(np.quantile(samples, 0.975)),
        "probability_delta_gt_zero": float(np.mean(samples > 0.0)),
        "seed_count": len(seeds),
        "entity_count": len({entity for entity, _, _ in keys}),
        "paired_battery_count": len(keys),
        "repeats": BOOTSTRAP_REPEATS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "method": "paired resampling of seed, entity, and battery while preserving Full/No-LoRA pairing; equal weight per entity within seed and per seed",
        "metric_definition": "battery_macro_mape_over_all_future_points_for_100_prefixes",
    }


def comparison_table(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, int], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in records:
        if row["model"] not in PAIR_MODELS:
            continue
        grouped[(row["stage"], row["entity"], int(row["seed"]))][row["model"]].append(float(row["mape_percent"]))
    table: list[dict[str, Any]] = []
    for (stage, entity, seed), values in sorted(grouped.items()):
        if set(values) != set(PAIR_MODELS):
            continue
        full, no_lora = np.mean(values["Full"]), np.mean(values[NO_LORA])
        table.append({
            "stage": stage,
            "entity": entity,
            "seed": seed,
            "battery_count": len(values["Full"]),
            "full_mape_percent": float(full),
            "no_lora_mape_percent": float(no_lora),
            "delta_no_lora_minus_full_pp": float(no_lora - full),
            "full_better": bool(full < no_lora),
            "metric_definition": "battery_macro_mape_over_all_future_points_for_100_prefixes",
        })
    return table


def report(
    records: list[dict[str, Any]],
    coverage: list[dict[str, Any]],
    seed_rows: list[dict[str, Any]],
    bootstrap_rows: list[dict[str, Any]],
    comparison_rows: list[dict[str, Any]],
) -> None:
    lines = [
        "# PCSA 论文汇总表（finalize；不重新训练）",
        "",
        f"生成时间：{utc_now()}",
        "",
        "本文件只读取已有 `DONE.json`、封存测试表和 No-LoRA 配对结果；本次 finalize 启动训练单元数为 0。Full 与 Moirai-NoLoRA-PCSA 的主对照使用同一批电池、同一 seed 和同一 PCSA head 协议。",
        "",
        "## 1. Li LODO：Full 与 No-LoRA 三种子",
        "",
        "指标为每个电池在 100-prefix 评估中的未来轨迹 MAPE，先对电池求均值，再对 10 个 held-out 数据集等权。正的 Δ 表示 No-LoRA 误差更高。",
        "",
        "| Seed | Full (%) | No-LoRA (%) | Δ (pp) | Full 较优数据集数 |",
        "|---:|---:|---:|---:|---:|",
    ]
    li_rows = [row for row in comparison_rows if row["stage"] == "li_lodo"]
    for seed in SEEDS:
        rows = [row for row in li_rows if row["seed"] == seed]
        if len(rows) != len(LI_DATASETS):
            continue
        full = float(np.mean([row["full_mape_percent"] for row in rows]))
        no_lora = float(np.mean([row["no_lora_mape_percent"] for row in rows]))
        lines.append(f"| {seed} | {full:.6f} | {no_lora:.6f} | {no_lora-full:.6f} | {sum(row['full_better'] for row in rows)} |")
    lines += ["", "## 2. Li LODO paired bootstrap", "", "| Scope | Δ No-LoRA−Full (pp) | 95% CI (pp) | P(Δ>0) | Paired batteries |", "|---|---:|---:|---:|---:|"]
    for row in bootstrap_rows:
        if row["stage"] == "li_lodo":
            lines.append(f"| Li LODO 10 datasets | {row['estimate_delta_no_lora_minus_full_pp']:.6f} | [{row['ci95_low_pp']:.6f}, {row['ci95_high_pp']:.6f}] | {row['probability_delta_gt_zero']:.4f} | {row['paired_battery_count']} |")
    lines += ["", "## 3. Li-only zero-shot cross-chemistry", "", "| Target | Seed | Full (%) | No-LoRA (%) | Δ (pp) | Batteries |", "|---|---:|---:|---:|---:|---:|"]
    for row in [r for r in comparison_rows if r["stage"] == "crosschem"]:
        lines.append(f"| {row['entity']} | {row['seed']} | {row['full_mape_percent']:.6f} | {row['no_lora_mape_percent']:.6f} | {row['delta_no_lora_minus_full_pp']:.6f} | {row['battery_count']} |")
    lines += ["", "### Cross-chemistry paired bootstrap", "", "| Target | Δ No-LoRA−Full (pp) | 95% CI (pp) | P(Δ>0) | Paired batteries |", "|---|---:|---:|---:|---:|"]
    for row in bootstrap_rows:
        if row["stage"] == "crosschem":
            lines.append(f"| {row['entity']} | {row['estimate_delta_no_lora_minus_full_pp']:.6f} | [{row['ci95_low_pp']:.6f}, {row['ci95_high_pp']:.6f}] | {row['probability_delta_gt_zero']:.4f} | {row['paired_battery_count']} |")
    lines += ["", "## 4. 传统 baseline 覆盖范围", "", "这些计数只描述当前已有完整 cell，不把缺失 cell 当作结果。传统 baseline 的指标定义为固定 K=100；它们不与上面的 100-prefix trajectory MAPE 混写。", "", "| Stage | Model | Complete cells | Expected cells | Status |", "|---|---|---:|---:|---|"]
    for row in coverage:
        if row["model"] in BASELINE_MODELS:
            lines.append(f"| {row['stage']} | {row['model']} | {row['complete_cells']} | {row['expected_cells']} | {row['status']} |")
    lines += ["", "## 5. 结果边界", "", "- `results/final_multiseed_per_entity_seed.csv`：可追溯的 entity-seed 汇总。", "- `results/final_multiseed_model_summary.csv`：逐 seed 描述性汇总。", "- `results/final_multiseed_overall.csv`：跨 seed 均值、样本标准差和 seed bootstrap 描述。", "- `results/paired_bootstrap.csv`：Full 与 No-LoRA 的配对分层 bootstrap。", "- `results/lora_vs_nolora_comparison.csv`：逐 entity、逐 seed 的 LoRA/No-LoRA 对照表。", "- 传统 baseline 矩阵尚未完整，因此不提交其未完成模型的论文主结论。", "- 三个随机种子用于描述跨 seed 稳定性；bootstrap 区间描述当前配对样本，不替代独立重复实验的显著性检验。", ""]
    (ROOT / "reports/FINAL_PAPER_TABLES.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    records, coverage = collect_records()
    per_entity_seed = entity_seed_rows(records)
    seed_rows = model_summary(per_entity_seed, records)
    overall_rows = overall_summary(seed_rows, coverage)
    comparison_rows = comparison_table(records)
    if len([row for row in comparison_rows if row["stage"] == "li_lodo"]) != len(LI_DATASETS) * len(SEEDS):
        raise RuntimeError("Full/No-LoRA Li LODO pairing is incomplete")
    if len([row for row in comparison_rows if row["stage"] == "crosschem"]) != len(TARGETS) * len(SEEDS):
        raise RuntimeError("Full/No-LoRA cross-chemistry pairing is incomplete")
    bootstrap_rows = [paired_bootstrap(records, "li_lodo")]
    bootstrap_rows.extend(paired_bootstrap(records, "crosschem", target) for target in TARGETS)

    write_csv(ROOT / "results/final_per_cell_records.csv", records)
    write_csv(ROOT / "results/final_multiseed_per_entity_seed.csv", per_entity_seed)
    write_csv(ROOT / "results/final_multiseed_model_summary.csv", seed_rows)
    write_csv(ROOT / "results/final_multiseed_overall.csv", overall_rows)
    write_csv(ROOT / "results/lora_vs_nolora_comparison.csv", comparison_rows)
    write_csv(ROOT / "results/paired_bootstrap.csv", bootstrap_rows)
    write_csv(ROOT / "results/final_matrix_coverage.csv", coverage)
    payload = {
        "status": "COMPLETE",
        "finalization_only": True,
        "training_cells_started": 0,
        "generated_at": utc_now(),
        "metric_scope": {
            "Full_vs_NoLoRA": "battery_macro_mape_over_all_future_points_for_100_prefixes",
            "legacy_baselines": "battery_macro_mape_at_fixed_context_K100",
        },
        "full_no_lora_pair_cells": {
            "li_lodo": len(LI_DATASETS) * len(SEEDS),
            "crosschemistry": len(TARGETS) * len(SEEDS),
        },
        "record_count": len(records),
        "coverage": coverage,
        "outputs": [
            "results/final_per_cell_records.csv",
            "results/final_multiseed_per_entity_seed.csv",
            "results/final_multiseed_model_summary.csv",
            "results/final_multiseed_overall.csv",
            "results/lora_vs_nolora_comparison.csv",
            "results/paired_bootstrap.csv",
            "results/final_matrix_coverage.csv",
            "reports/FINAL_PAPER_TABLES.md",
        ],
        "bootstrap": {
            "repeats": BOOTSTRAP_REPEATS,
            "seed": BOOTSTRAP_SEED,
            "method": "paired resampling of seed, entity, and battery; equal weight per entity within seed and per seed",
        },
        "source_locks": {
            "li_lodo_index_sha256": sha256(DATA / "splits/li_lodo/INDEX.json"),
            "paper_models_sha256": sha256(ROOT / "configs/paper_models.json"),
        },
    }
    write_json(ROOT / "results/FINAL_PAPER_SUMMARY.json", payload)
    report(records, coverage, seed_rows, bootstrap_rows, comparison_rows)
    print(json.dumps({
        "status": "COMPLETE",
        "training_cells_started": 0,
        "records": len(records),
        "pair_cells": len(comparison_rows),
        "bootstrap_rows": len(bootstrap_rows),
        "summary": "results/FINAL_PAPER_SUMMARY.json",
        "report": "reports/FINAL_PAPER_TABLES.md",
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

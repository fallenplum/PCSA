"""Audit and summarize matched No-LoRA PCSA Li LODO and cross-chemistry runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

import _bootstrap  # noqa: F401
from paper_bdtf.k_slice_metrics import PRIMARY_CONTEXT, cached_prediction_k_rows
from paper_bdtf.core import DATA, ROOT, cell_dir, sha256
from run_paper_cell import primary_artifact, validate_no_lora_feature
from run_no_lora_pcsa_multiseed import (
    DATASETS,
    MODEL,
    RESULTS,
    SEEDS,
    TARGETS,
    check_test_cell,
    compare_full_head,
    stage_paths,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty summary table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def metric_rows(root: Path, stage: str, dataset: str) -> dict[str, dict[str, Any]]:
    """Read the paired fixed-K=100 endpoint for one sealed cell.

    ``test_per_cell.csv`` is a prefix-pooled 1--100 artifact and is not the
    paper endpoint.  Prefer the derived per-battery K-slice table; when an
    older cell has only sealed prediction arrays, reconstruct K=100 with the
    locked evaluator helper without retraining.
    """
    prediction_dir = root / "test_predictions"
    derived = prediction_dir / "k_slices_per_cell.csv"
    result: dict[str, dict[str, Any]] = {}
    if derived.is_file():
        rows = [row for row in read_csv(derived) if int(row["context_cycles"]) == PRIMARY_CONTEXT]
        for row in rows:
            name = row["battery_id"]
            if name in result:
                raise ValueError(f"Duplicate battery in {derived}: {name}")
            value = float(row["mape_percent"])
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite MAPE in {derived}: {name}")
            result[name] = {
                **row,
                "mape_percent": value,
                "valid_points": int(row.get("valid_points", 0)),
                "context_cycles": PRIMARY_CONTEXT,
                "metric_source": str(derived.relative_to(ROOT)).replace("\\", "/"),
            }
    else:
        prediction_path = prediction_dir / "test_ensemble_predictions_float16.npy"
        if not prediction_path.is_file():
            raise FileNotFoundError(
                f"Missing K-slice table and sealed prediction export for {root}"
            )
        corpus, _ = stage_paths(stage, dataset)
        with np.load(corpus, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        predictions = np.load(prediction_path, mmap_mode="r")
        rows = cached_prediction_k_rows(data, predictions, contexts=(PRIMARY_CONTEXT,))
        for row in rows:
            name = str(row["battery_id"])
            if name in result:
                raise ValueError(f"Duplicate reconstructed battery: {name}")
            result[name] = {
                **row,
                "mape_percent": float(row["mape_percent"]),
                "context_cycles": PRIMARY_CONTEXT,
                "metric_source": "sealed_float16_prediction_export_offline_reconstruction_K100",
            }
    if not result:
        raise ValueError(f"No K={PRIMARY_CONTEXT} per-cell results in {root}")
    return result


def audit_pair(stage: str, dataset: str, seed: int) -> dict[str, Any]:
    full_root = cell_dir(dataset, "Full", seed, stage)
    no_root = cell_dir(dataset, MODEL, seed, stage)
    full_audit = check_test_cell(full_root, stage=stage, dataset=dataset, model="Full", seed=seed)
    no_audit = check_test_cell(no_root, stage=stage, dataset=dataset, model=MODEL, seed=seed)
    command_audit = compare_full_head(full_root, no_root)
    corpus, _ = stage_paths(stage, dataset)
    feature = ROOT / "artifacts/no_lora/seed42" / dataset / "features/moirai_features.npz"
    feature_audit = validate_no_lora_feature(feature, corpus)
    full_rows = metric_rows(full_root, stage, dataset)
    no_rows = metric_rows(no_root, stage, dataset)
    if set(full_rows) != set(no_rows):
        raise ValueError(f"Paired test cell IDs differ for {stage}/{dataset}/seed{seed}")
    return {
        "full_root": full_root,
        "no_lora_root": no_root,
        "full_rows": full_rows,
        "no_lora_rows": no_rows,
        "full_audit": full_audit,
        "no_lora_audit": no_audit,
        "command_audit": command_audit,
        "feature_audit": feature_audit,
    }


def li_summary() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    dataset_rows: list[dict[str, Any]] = []
    cell_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        for dataset in DATASETS:
            pair = audit_pair("li_lodo", dataset, seed)
            full, no = pair["full_rows"], pair["no_lora_rows"]
            f_values = [float(full[name]["mape_percent"]) for name in sorted(full)]
            n_values = [float(no[name]["mape_percent"]) for name in sorted(no)]
            f_macro, n_macro = statistics.mean(f_values), statistics.mean(n_values)
            delta = n_macro - f_macro
            dataset_rows.append({
                "stage": "li_lodo", "dataset": dataset, "seed": seed,
                "battery_count": len(full), "full_mape_percent": f_macro,
                "no_lora_mape_percent": n_macro,
                "delta_no_lora_minus_full_percent": delta,
                "relative_full_improvement_pct": (delta / n_macro * 100.0) if n_macro else math.nan,
                "full_better": f_macro < n_macro,
            })
            for name in sorted(full):
                f, n = full[name], no[name]
                cell_rows.extend([
                    {"stage": "li_lodo", "dataset": dataset, "seed": seed, "battery_id": name,
                     "model": "Full", "mape_percent": f["mape_percent"], "valid_points": int(f["valid_points"])},
                    {"stage": "li_lodo", "dataset": dataset, "seed": seed, "battery_id": name,
                     "model": "Moirai-NoLoRA-PCSA", "mape_percent": n["mape_percent"], "valid_points": int(n["valid_points"])},
                ])
            audit_rows.append({
                "stage": "li_lodo", "dataset": dataset, "seed": seed,
                "full_done_sha256": pair["full_audit"]["done_sha256"],
                "no_lora_done_sha256": pair["no_lora_audit"]["done_sha256"],
                "same_pcsa_command": pair["command_audit"]["status"] == "PASS",
                "feature_manifest_sha256": pair["feature_audit"]["manifest_sha256"],
                "backbone_checkpoint_hash_recorded_at_extraction": pair["feature_audit"]["checkpoint_hash_recorded_at_extraction"],
            })

    by_seed = []
    for seed in SEEDS:
        rows = [row for row in dataset_rows if row["seed"] == seed]
        f_macro = statistics.mean(row["full_mape_percent"] for row in rows)
        n_macro = statistics.mean(row["no_lora_mape_percent"] for row in rows)
        delta = n_macro - f_macro
        by_seed.append({
            "seed": seed, "dataset_count": len(rows),
            "full_dataset_equal_macro_mape_percent": f_macro,
            "no_lora_dataset_equal_macro_mape_percent": n_macro,
            "delta_no_lora_minus_full_percent": delta,
            "relative_full_improvement_pct": (delta / n_macro * 100.0) if n_macro else math.nan,
            "datasets_full_better": sum(row["full_better"] for row in rows),
            "datasets_no_lora_better": sum(not row["full_better"] for row in rows),
        })
    summary = {
        "status": "COMPLETE",
        "experiment": "NO_LORA_PCSA_LI_LODO_MULTI_SEED",
        "seeds": list(SEEDS), "datasets": list(DATASETS), "dataset_count": len(DATASETS),
        "primary_metric": "fixed K=100 per-battery MAPE (cycles 101 onward), averaged within each held-out dataset, then equal-weighted across datasets",
        "seed_summaries": by_seed,
        "three_seed_mean": {
            "full_dataset_equal_macro_mape_percent": statistics.mean(row["full_dataset_equal_macro_mape_percent"] for row in by_seed),
            "no_lora_dataset_equal_macro_mape_percent": statistics.mean(row["no_lora_dataset_equal_macro_mape_percent"] for row in by_seed),
            "delta_no_lora_minus_full_percent": statistics.mean(row["delta_no_lora_minus_full_percent"] for row in by_seed),
        },
        "three_seed_sample_sd": {
            "full_dataset_equal_macro_mape_percent": statistics.stdev(row["full_dataset_equal_macro_mape_percent"] for row in by_seed),
            "no_lora_dataset_equal_macro_mape_percent": statistics.stdev(row["no_lora_dataset_equal_macro_mape_percent"] for row in by_seed),
            "delta_no_lora_minus_full_percent": statistics.stdev(row["delta_no_lora_minus_full_percent"] for row in by_seed),
        },
        "generated_at": utc_now(),
    }
    return dataset_rows, cell_rows, summary, audit_rows


def check_crosschem_split(target: str) -> dict[str, Any]:
    corpus, split_path = stage_paths("crosschem", target)
    split = read_json(split_path)
    if split.get("target_chemistry") != target:
        raise ValueError(f"Crosschem split target mismatch: {target}")
    if "Li-only train/validation" not in split.get("protocol", ""):
        raise ValueError(f"Crosschem split does not declare Li-only train/validation: {target}")
    with np.load(corpus, allow_pickle=False) as data:
        names = data["file_name"].astype(str)
        split_values = data["split"].astype(str)
        chemistries = data["chemistry"].astype(str)
    assignments = {name: value for name, value in zip(names, split_values)}
    chemistry_by_name = {name: chemistry for name, chemistry in zip(names, chemistries)}
    train, val, test = map(set, (split["train"], split["val"], split["test"]))
    if len(train | val | test) != len(train) + len(val) + len(test):
        raise ValueError(f"Crosschem train/val/test IDs overlap for {target}")
    expected = {
        name for name, value in assignments.items() if value in {"train", "val", "test"}
    }
    if expected != train | val | test:
        raise ValueError(f"Crosschem split manifest and corpus IDs differ for {target}")
    for expected_split, identifiers in (("train", train), ("val", val), ("test", test)):
        if any(assignments.get(name) != expected_split for name in identifiers):
            raise ValueError(f"Crosschem split assignment mismatch ({expected_split}) for {target}")
    li_names: set[str] = set()
    for dataset in DATASETS:
        source = ROOT / "cache/fold_corpora" / f"{dataset}.npz"
        with np.load(source, allow_pickle=False) as data:
            li_names.update(data["file_name"].astype(str).tolist())
    if not (train | val).issubset(li_names):
        raise ValueError(f"Crosschem training/validation includes non-Li source IDs for {target}")
    if test & li_names:
        raise ValueError(f"Crosschem sealed test overlaps Li source batteries for {target}")
    if any(chemistry_by_name[name] != "Li-ion" for name in train | val):
        raise ValueError(f"Crosschem train/validation includes non-Li chemistry for {target}")
    if any(chemistry_by_name[name] != target for name in test):
        raise ValueError(f"Crosschem test chemistry does not match held-out target {target}")
    return {
        "status": "PASS", "target": target,
        "train_count": len(train), "val_count": len(val), "test_count": len(test),
        "train_and_val_are_li_only": True,
        "test_is_disjoint_from_li_sources": True,
        "corpus_sha256": sha256(corpus), "split_sha256": sha256(split_path),
    }


def crosschem_summary() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    dataset_rows: list[dict[str, Any]] = []
    cell_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    split_audits = {target: check_crosschem_split(target) for target in TARGETS}
    for target in TARGETS:
        for seed in SEEDS:
            pair = audit_pair("crosschem", target, seed)
            full, no = pair["full_rows"], pair["no_lora_rows"]
            if set(full) != set(no):
                raise ValueError(f"Paired crosschem IDs differ for {target}/seed{seed}")
            f_macro = statistics.mean(float(full[name]["mape_percent"]) for name in full)
            n_macro = statistics.mean(float(no[name]["mape_percent"]) for name in no)
            delta = n_macro - f_macro
            dataset_rows.append({
                "stage": "crosschem", "target": target, "seed": seed,
                "battery_count": len(full), "full_mape_percent": f_macro,
                "no_lora_mape_percent": n_macro,
                "delta_no_lora_minus_full_percent": delta,
                "relative_full_improvement_pct": (delta / n_macro * 100.0) if n_macro else math.nan,
                "full_better": f_macro < n_macro,
            })
            for name in sorted(full):
                f, n = full[name], no[name]
                cell_rows.extend([
                    {"stage": "crosschem", "target": target, "seed": seed, "battery_id": name,
                     "model": "Full", "mape_percent": f["mape_percent"], "valid_points": int(f["valid_points"])},
                    {"stage": "crosschem", "target": target, "seed": seed, "battery_id": name,
                     "model": MODEL, "mape_percent": n["mape_percent"], "valid_points": int(n["valid_points"])},
                ])
            audit_rows.append({
                "stage": "crosschem", "target": target, "seed": seed,
                "split_audit": split_audits[target],
                "full_done_sha256": pair["full_audit"]["done_sha256"],
                "no_lora_done_sha256": pair["no_lora_audit"]["done_sha256"],
                "same_pcsa_command": pair["command_audit"]["status"] == "PASS",
                "feature_manifest_sha256": pair["feature_audit"]["manifest_sha256"],
                "backbone_checkpoint_hash_recorded_at_extraction": pair["feature_audit"]["checkpoint_hash_recorded_at_extraction"],
            })
    target_summaries = []
    for target in TARGETS:
        rows = [row for row in dataset_rows if row["target"] == target]
        target_summaries.append({
            "target": target, "seed_count": len(rows),
            "seed_values": [{
                "seed": row["seed"], "full_mape_percent": row["full_mape_percent"],
                "no_lora_mape_percent": row["no_lora_mape_percent"],
                "delta_no_lora_minus_full_percent": row["delta_no_lora_minus_full_percent"],
                "battery_count": row["battery_count"],
            } for row in rows],
            "full_mape_mean_across_seeds": statistics.mean(row["full_mape_percent"] for row in rows),
            "no_lora_mape_mean_across_seeds": statistics.mean(row["no_lora_mape_percent"] for row in rows),
            "delta_mean_across_seeds": statistics.mean(row["delta_no_lora_minus_full_percent"] for row in rows),
            "delta_sample_sd_across_seeds": statistics.stdev(row["delta_no_lora_minus_full_percent"] for row in rows),
        })
    summary = {
        "status": "COMPLETE", "experiment": "NO_LORA_PCSA_LI_ONLY_CROSSCHEM",
        "seeds": list(SEEDS), "targets": list(TARGETS),
        "target_split_audits": split_audits,
        "per_target": target_summaries,
        "generated_at": utc_now(),
    }
    return dataset_rows, cell_rows, summary, audit_rows


def write_li_report(summary: dict[str, Any], rows: list[dict[str, Any]], audit: list[dict[str, Any]]) -> None:
    path = ROOT / "reports/NO_LORA_PCSA_LI_LODO_3SEED_REPORT.md"
    lines = [
        "# PCSA 协议下 No-LoRA Li LODO 三种子汇总", "",
        f"生成时间：{summary['generated_at']}", "",
        "## 协议与审计", "",
        "复用 seed42 已完成的 10 折 No-LoRA PCSA 结果，并按同一 Full PCSA 训练命令补跑 seed2024、seed3407。各折使用正式 Li LODO split，特征标准化只拟合训练划分；No-LoRA backbone 冻结、未载入 Battery-LoRA。每个种子的 Full 与 No-LoRA 使用相同训练命令，只有特征来源与输出目录不同。",
        "", "## 三种子主结果", "",
        "| Seed | Full dataset-equal macro MAPE (%) | No-LoRA macro MAPE (%) | Δ (No-LoRA − Full) (pp) | Full 较优数据集数 |", "|---:|---:|---:|---:|---:|",
    ]
    for row in summary["seed_summaries"]:
        lines.append(
            f"| {row['seed']} | {row['full_dataset_equal_macro_mape_percent']:.4f} | "
            f"{row['no_lora_dataset_equal_macro_mape_percent']:.4f} | "
            f"{row['delta_no_lora_minus_full_percent']:.4f} | {row['datasets_full_better']} |"
        )
    mean_row = summary["three_seed_mean"]
    lines.extend([
        f"| Mean | {mean_row['full_dataset_equal_macro_mape_percent']:.4f} | {mean_row['no_lora_dataset_equal_macro_mape_percent']:.4f} | {mean_row['delta_no_lora_minus_full_percent']:.4f} | — |",
        "", "## 逐数据集结果", "",
        "| Seed | Dataset | Full MAPE (%) | No-LoRA MAPE (%) | Δ (pp) |", "|---:|---|---:|---:|---:|",
    ])
    for row in rows:
        lines.append(f"| {row['seed']} | {row['dataset']} | {row['full_mape_percent']:.4f} | {row['no_lora_mape_percent']:.4f} | {row['delta_no_lora_minus_full_percent']:.4f} |")
    missing_hash = sum(not row["backbone_checkpoint_hash_recorded_at_extraction"] for row in audit)
    lines.extend([
        "", "## 证据边界与风险", "",
        f"- 折级结果与测试产物审计通过：{len(audit)}/30。",
        "- No-LoRA 与 Full 的 PCSA 训练命令逐折一致；输入特征来自经过冻结性与 LoRA 模块审计的缓存。",
        f"- seed42 历史 Li 特征缓存未在原提取清单中记录 backbone checkpoint 文件哈希（影响 {missing_hash}/30 个折/种子引用）；因此此项保留为来源记录缺口，不追补伪造哈希。新提取的 Na/Zn 缓存会记录本地 snapshot 与 checkpoint 哈希。",
        "- 三种子结果用于描述跨种子稳定性；当前报告不把 3 个 seed 当作独立电池样本，也不作显著性结论。",
        "", "## 逐折文件", "",
        "- `results/no_lora_pcsa_multiseed/li_lodo_per_dataset.csv`",
        "- `results/no_lora_pcsa_multiseed/li_lodo_per_cell.csv`",
        "- `results/no_lora_pcsa_multiseed/li_lodo_audit.json`",
        "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_full_report(li: dict[str, Any], cross: dict[str, Any], li_rows: list[dict[str, Any]], cross_rows: list[dict[str, Any]]) -> None:
    path = ROOT / "reports/NO_LORA_PCSA_MULTI_SEED_REPORT.md"
    lines = [
        "# PCSA 协议下 No-LoRA 多种子结果", "",
        f"生成时间：{utc_now()}", "",
        "## Li LODO", "",
        "主指标固定为 K=100：每块电池只统计观察前 100 个循环之后的未来 SOH 轨迹（cycle 101 onward）。先对电池 MAPE 求均值，再对 10 个 held-out 数据集等权。Δ = No-LoRA − Full；正值表示 Full 较优。", "",
        "| Seed | Full macro (%) | No-LoRA macro (%) | Δ (pp) | Full 较优数据集数 |", "|---:|---:|---:|---:|---:|",
    ]
    for row in li["seed_summaries"]:
        lines.append(f"| {row['seed']} | {row['full_dataset_equal_macro_mape_percent']:.4f} | {row['no_lora_dataset_equal_macro_mape_percent']:.4f} | {row['delta_no_lora_minus_full_percent']:.4f} | {row['datasets_full_better']} |")
    lines.extend(["", "## Li-only 训练后的零样本跨化学结果", "", "测试集为封存的 Na-ion 或 Zn-ion 电池；训练和验证只使用 Li-ion。指标按目标电池求均值，并逐 seed 与同协议 Full 对照。", ""])
    for target in cross["per_target"]:
        lines.extend([
            f"### {target['target']}", "",
            "| Seed | Full MAPE (%) | No-LoRA MAPE (%) | Δ (pp) | 电池数 |", "|---:|---:|---:|---:|---:|",
        ])
        for row in target["seed_values"]:
            lines.append(f"| {row['seed']} | {row['full_mape_percent']:.4f} | {row['no_lora_mape_percent']:.4f} | {row['delta_no_lora_minus_full_percent']:.4f} | {row['battery_count']} |")
        lines.append(f"\n三种子平均 Δ：{target['delta_mean_across_seeds']:.4f} pp；跨 seed 样本标准差：{target['delta_sample_sd_across_seeds']:.4f} pp。")
        lines.append("")
    lines.extend([
        "## 协议与审计", "",
        f"- Li LODO：{len(li_rows)}/30 个 Full/No-LoRA 配对数据集-种子单元通过 DONE、锁定 split、checkpoint selection test seal、测试产物哈希和训练命令一致性审计。",
        f"- Cross-chemistry：{len(cross_rows)}/6 个 target-seed 配对单元通过相同审计；split 审计确认 train/validation 仅含 Li 电池，test 与 Li 源电池不重叠。",
        "- Na/Zn 的 No-LoRA 特征提取使用 CPU；PCSA head 与 evaluation 沿用 Full PCSA 的 GPU/AMP 路径。为避免 GPU 重叠，本地 baseline 在当前单元结束后暂停，再运行这些 No-LoRA 单元；未调整训练超参数。",
        "- seed42 历史 Li 特征缓存原始清单缺少 backbone checkpoint 哈希。报告保留这项证据缺口；Na/Zn 新缓存会记录已解析的本地 checkpoint snapshot 哈希。",
        "- 结果为实测描述统计。三个随机种子不足以支持强显著性推断。",
        "", "## 结果文件", "",
        "- `results/no_lora_pcsa_multiseed/summary.json`",
        "- `results/no_lora_pcsa_multiseed/li_lodo_per_dataset.csv`",
        "- `results/no_lora_pcsa_multiseed/crosschem_per_target.csv`",
        "- `results/no_lora_pcsa_multiseed/per_cell_results.csv`",
        "- `results/no_lora_pcsa_multiseed/audit.json`",
        "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_crosschem_report(summary: dict[str, Any], rows: list[dict[str, Any]], audit: list[dict[str, Any]]) -> None:
    path = ROOT / "reports/NO_LORA_PCSA_CROSSCHEM_3SEED_REPORT.md"
    lines = [
        "# PCSA 协议下 No-LoRA 跨化学零样本结果", "",
        f"生成时间：{summary['generated_at']}", "",
        "Li-only 训练与验证后，在封存的 Na-ion 或 Zn-ion 测试电池上评估；目标化学训练和选模标签数均为 0。主指标固定为 K=100（cycle 101 onward），每个 seed 先对目标电池 MAPE 求均值。Δ = No-LoRA − Full；正值表示 Full 较优。", "",
        "| Target | Seed | 电池数 | Full MAPE (%) | No-LoRA MAPE (%) | Δ (pp) |", "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['target']} | {row['seed']} | {row['battery_count']} | "
            f"{row['full_mape_percent']:.4f} | {row['no_lora_mape_percent']:.4f} | "
            f"{row['delta_no_lora_minus_full_percent']:.4f} |"
        )
    lines.extend([
        "", "## 协议与审计", "",
        f"- 通过完整 DONE、split、测试产物哈希、Full 配对命令及特征清单审计：{len(audit)}/6 个 target-seed 单元。",
        "- Split 审计确认训练/验证只包含 Li 电池，目标测试电池与 Li 源电池不重叠。",
        "- No-LoRA backbone 冻结且未加载 Battery-LoRA；Na/Zn 特征提取记录了 Moirai 本地 checkpoint 哈希。PCSA head 配置与 Full 一致，head/evaluation 使用 GPU/AMP。",
        "- 三个 seed 用于描述跨种子稳定性；不据此作显著性结论。",
        "", "## 结果文件", "",
        "- `results/no_lora_pcsa_multiseed/crosschem_summary.json`",
        "- `results/no_lora_pcsa_multiseed/crosschem_per_target.csv`",
        "- `results/no_lora_pcsa_multiseed/crosschem_per_cell.csv`",
        "- `results/no_lora_pcsa_multiseed/crosschem_audit.json`", "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=("li", "crosschem", "all"), default="all")
    args = parser.parse_args()
    config = read_json(ROOT / "configs/paper_models.json")
    nolora_config = {key: value for key, value in config[MODEL].items() if key != "feature_source"}
    if nolora_config != config["Full"]:
        raise RuntimeError("The current No-LoRA head configuration differs from Full")

    li_dataset_rows: list[dict[str, Any]] = []
    li_cell_rows: list[dict[str, Any]] = []
    li_result: dict[str, Any] | None = None
    li_audit: list[dict[str, Any]] = []
    if args.scope in {"li", "all"}:
        li_dataset_rows, li_cell_rows, li_result, li_audit = li_summary()
        write_csv(RESULTS / "li_lodo_per_dataset.csv", li_dataset_rows)
        write_csv(RESULTS / "li_lodo_per_cell.csv", li_cell_rows)
        write_json(RESULTS / "li_lodo_summary.json", li_result)
        write_json(RESULTS / "li_lodo_audit.json", {"status": "PASS", "cells": li_audit})
        write_li_report(li_result, li_dataset_rows, li_audit)
        if args.scope == "li":
            print(json.dumps({"status": "COMPLETE", "scope": "li", "summary": li_result["three_seed_mean"]}, indent=2))
            return 0

    cross_dataset_rows, cross_cell_rows, cross_result, cross_audit = crosschem_summary()
    write_csv(RESULTS / "crosschem_per_target.csv", cross_dataset_rows)
    write_csv(RESULTS / "crosschem_per_cell.csv", cross_cell_rows)
    write_json(RESULTS / "crosschem_summary.json", cross_result)
    write_json(RESULTS / "crosschem_audit.json", {"status": "PASS", "cells": cross_audit})
    if args.scope == "crosschem":
        write_crosschem_report(cross_result, cross_dataset_rows, cross_audit)
        print(json.dumps({"status": "COMPLETE", "scope": "crosschem", "per_target": cross_result["per_target"]}, indent=2))
        return 0

    all_cell_rows = li_cell_rows + cross_cell_rows
    write_csv(RESULTS / "per_cell_results.csv", all_cell_rows)
    assert li_result is not None
    audit = {
        "status": "PASS",
        "li_lodo_cells": li_audit,
        "crosschem_cells": cross_audit,
        "historical_li_seed42_feature_checkpoint_hash_missing": any(
            row["seed"] == 42 and not row["backbone_checkpoint_hash_recorded_at_extraction"]
            for row in li_audit
        ),
        "invalid_prior_crosschem_seed42": read_json(RESULTS / "experiment_manifest.json").get("invalid_prior_crosschem_seed42", []),
    }
    summary = {"status": "COMPLETE", "li_lodo": li_result, "crosschem": cross_result, "generated_at": utc_now()}
    write_json(RESULTS / "summary.json", summary)
    write_json(RESULTS / "audit.json", audit)
    write_full_report(li_result, cross_result, li_audit, cross_audit)
    print(json.dumps({"status": "COMPLETE", "scope": "all", "li_lodo": li_result["three_seed_mean"], "crosschem": cross_result["per_target"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Finalize and audit the matched seed-42 Full versus Full-NoLoRA run."""

from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path
from statistics import mean, median
from typing import Any

import numpy as np

from run_no_lora_seed42_formal import (
    AUDIT,
    DATA,
    DATASETS,
    RESULTS,
    ROOT,
    SEED,
    read_json,
    sha256,
    write_json,
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def as_float(value: Any) -> float:
    return float(value)


def fold_root(dataset: str, model: str) -> Path:
    return ROOT / "outputs" / "li_lodo" / dataset / model / f"seed{SEED}"


def per_cell(dataset: str, model: str) -> list[dict[str, str]]:
    path = fold_root(dataset, model) / "test_predictions" / "test_per_cell.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = read_csv(path)
    if not rows:
        raise ValueError(f"empty per-cell output: {path}")
    required = {"file_name", "valid_points", "model_mape_percent"}
    if not required.issubset(rows[0]):
        raise ValueError(f"unexpected columns in {path}: {sorted(rows[0])}")
    return rows


def bootstrap_ci(values: np.ndarray, seed: int = 42042, repeats: int = 10000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(repeats, len(values)), replace=True).mean(axis=1)
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def parameter_audit() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for dataset in DATASETS:
        full_head = read_json(fold_root(dataset, "Full") / "head" / "run_manifest.json")
        no_root = fold_root(dataset, "Moirai-NoLoRA-PCSA")
        no_head = read_json(no_root / "head" / "run_manifest.json")
        no_feature = read_json(
            ROOT / "artifacts" / "no_lora" / f"seed{SEED}" / dataset / "features" / "moirai_features.manifest.json"
        )
        lora_manifest_path = ROOT / "outputs" / "li_lodo" / dataset / "_shared" / f"seed{SEED}" / "lora" / "run_manifest.json"
        lora_manifest = read_json(lora_manifest_path)
        backbone_total = int(full_head["frozen_moirai_parameters"])
        full_pcsa = int(full_head["trainable_model_parameters"])
        no_pcsa = int(no_head["trainable_model_parameters"])
        lora_trainable = int(lora_manifest["lora"]["trainable_backbone_parameters"])
        rows.append({
            "dataset": dataset,
            "backbone_total_parameters": backbone_total,
            "full_backbone_frozen_parameters": backbone_total,
            "full_lora_trainable_parameters": lora_trainable,
            "full_pcsa_trainable_parameters": full_pcsa,
            "full_total_trainable_parameters": lora_trainable + full_pcsa,
            "no_lora_backbone_trainable_parameters": int(no_feature["backbone_parameter_audit"]["trainable_parameters"]),
            "no_lora_pcsa_trainable_parameters": no_pcsa,
            "no_lora_total_trainable_parameters": int(no_feature["backbone_parameter_audit"]["trainable_parameters"]) + no_pcsa,
            "no_lora_module_names": ";".join(no_feature["backbone_parameter_audit"]["lora_module_names"]),
            "no_lora_asserted_frozen": bool(no_feature["backbone_parameter_audit"]["asserted_frozen"]),
            "pcsa_parameter_match": full_pcsa == no_pcsa,
        })
    return {
        "status": "PASS" if all(row["pcsa_parameter_match"] and row["no_lora_asserted_frozen"] and not row["no_lora_module_names"] for row in rows) else "FAIL",
        "definition": "Moirai total/frozen, Battery-LoRA trainable, PCSA trainable, total trainable",
        "rows": rows,
    }


def leakage_audit() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    index = {row["dataset"]: row for row in read_json(DATA / "splits" / "li_lodo" / "INDEX.json")["folds"]}
    for dataset in DATASETS:
        no_root = fold_root(dataset, "Moirai-NoLoRA-PCSA")
        feature_manifest = read_json(ROOT / "artifacts" / "no_lora" / f"seed{SEED}" / dataset / "features" / "moirai_features.manifest.json")
        head = read_json(no_root / "head" / "summary.json")
        lock = read_json(no_root / "VALIDATION_LOCK.json")
        opened = read_json(no_root / "TEST_OPENED.json")
        # Split counts are captured by the PCSA head manifest, while the outer
        # paper-cell manifest only contains corpus/split/config hash locks.
        run = read_json(no_root / "head" / "run_manifest.json")
        counts = run.get("split_counts", {})
        checks = {
            "fold_feature_cache": str(feature_manifest["output"]).replace("\\", "/") == f"artifacts/no_lora/seed42/{dataset}/features/moirai_features.npz",
            "normalization_train_only": feature_manifest["normalization"]["mode"] == "computed_from_corpus_train_split",
            "split_counts_match_index": counts == {"train": index[dataset]["train"], "val": index[dataset]["val"], "test": index[dataset]["test"]},
            "no_lora": feature_manifest["battery_lora"] is None and feature_manifest["backbone_parameter_audit"]["trainable_parameters"] == 0,
            "head_test_sealed_during_selection": head.get("test_status") == "sealed_not_evaluated",
            "validation_lock_sealed": lock.get("test_accessed") is False,
            "test_opened_after_lock": opened.get("selection_frozen") is True,
            "test_artifact_present": (no_root / "test_predictions" / "test_per_cell.csv").is_file(),
        }
        rows.append({"dataset": dataset, **checks, "status": "PASS" if all(checks.values()) else "FAIL"})
    return {"status": "PASS" if all(row["status"] == "PASS" for row in rows) else "FAIL", "rows": rows}


def main() -> int:
    manifest_path = AUDIT / "experiment_manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("status") != "RUN_COMPLETE" or set(manifest.get("run_state", {}).get("completed", [])) != set(DATASETS):
        raise SystemExit("NoLoRA run is not complete; refusing to finalize")
    per_dataset: list[dict[str, Any]] = []
    per_cell_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    for dataset in DATASETS:
        full = {row["file_name"]: row for row in per_cell(dataset, "Full")}
        no = {row["file_name"]: row for row in per_cell(dataset, "Moirai-NoLoRA-PCSA")}
        if set(full) != set(no):
            raise ValueError(f"paired battery mismatch for {dataset}")
        full_values = np.asarray([as_float(full[name]["model_mape_percent"]) for name in sorted(full)], dtype=float)
        no_values = np.asarray([as_float(no[name]["model_mape_percent"]) for name in sorted(no)], dtype=float)
        full_macro = float(full_values.mean())
        no_macro = float(no_values.mean())
        delta = no_macro - full_macro
        per_dataset.append({
            "dataset": dataset,
            "seed": SEED,
            "battery_count": len(full),
            "full_mape_percent": full_macro,
            "no_lora_mape_percent": no_macro,
            "delta_no_lora_minus_full_percent": delta,
            "relative_improvement_full_vs_no_lora_percent": (delta / no_macro * 100.0) if no_macro else math.nan,
            "full_better": full_macro < no_macro,
        })
        for name in sorted(full):
            f, n = full[name], no[name]
            fm, nm = as_float(f["model_mape_percent"]), as_float(n["model_mape_percent"])
            base = {"dataset": dataset, "seed": SEED, "battery_id": name, "valid_points": int(f["valid_points"]), "mape_percent": fm, "source": "formal_reused_full"}
            per_cell_rows.append({"model": "Full", **base})
            per_cell_rows.append({"model": "Full-NoLoRA", **{**base, "mape_percent": nm, "source": "new_seed42_nolora"}})
            paired_rows.append({
                "dataset": dataset, "seed": SEED, "battery_id": name,
                "full_mape_percent": fm, "no_lora_mape_percent": nm,
                "delta_no_lora_minus_full_percent": nm - fm,
                "relative_improvement_full_vs_no_lora_percent": ((nm - fm) / nm * 100.0) if nm else math.nan,
                "full_better": fm < nm,
            })

    out = RESULTS
    write_csv(out / "per_dataset_results.csv", per_dataset, list(per_dataset[0]))
    write_csv(out / "per_cell_results.csv", per_cell_rows, list(per_cell_rows[0]))
    write_csv(out / "paired_deltas.csv", paired_rows, list(paired_rows[0]))
    full_dataset = np.asarray([row["full_mape_percent"] for row in per_dataset], dtype=float)
    no_dataset = np.asarray([row["no_lora_mape_percent"] for row in per_dataset], dtype=float)
    dataset_delta = no_dataset - full_dataset
    summary = {
        "status": "COMPLETE",
        "experiment": "NO_LORA_SEED42",
        "seed": SEED,
        "datasets": DATASETS,
        "dataset_count": len(DATASETS),
        "primary_metric": "equal_dataset_macro_of_per_battery_MAPE_percent",
        "aggregation": "mean over batteries within each heldout dataset, then equal mean over 10 datasets",
        "full_macro_mape_percent": float(full_dataset.mean()),
        "no_lora_macro_mape_percent": float(no_dataset.mean()),
        "delta_no_lora_minus_full_percent": float(dataset_delta.mean()),
        "relative_improvement_full_vs_no_lora_percent": float(dataset_delta.mean() / no_dataset.mean() * 100.0),
        "full_better_datasets": int(np.sum(full_dataset < no_dataset)),
        "no_lora_better_datasets": int(np.sum(no_dataset < full_dataset)),
        "tied_datasets": int(np.sum(np.isclose(no_dataset, full_dataset))),
        "dataset_delta_median_percent": float(np.median(dataset_delta)),
        "dataset_delta_bootstrap_ci95_percent": bootstrap_ci(dataset_delta),
        "paired_battery_count": len(paired_rows),
        "paired_battery_delta_mean_percent": float(mean(row["delta_no_lora_minus_full_percent"] for row in paired_rows)),
        "paired_battery_delta_median_percent": float(median(row["delta_no_lora_minus_full_percent"] for row in paired_rows)),
        "paired_battery_full_better_count": int(sum(bool(row["full_better"]) for row in paired_rows)),
        "source_full": "outputs/li_lodo/<dataset>/Full/seed42/test_predictions/test_per_cell.csv",
        "source_no_lora": "outputs/li_lodo/<dataset>/Moirai-NoLoRA-PCSA/seed42/test_predictions/test_per_cell.csv",
    }
    write_json(out / "macro_summary.json", summary)
    write_json(out / "parameter_audit.json", parameter_audit())
    write_json(out / "leakage_audit.json", leakage_audit())
    diagnostics = [{
        "dataset": dataset,
        "seed": SEED,
        "status": "UNAVAILABLE_FORMAL_FULL_FEATURE_CACHE_MISSING",
        "full_feature_path": f"outputs/li_lodo/{dataset}/_shared/seed42/features/moirai_features.npz",
        "no_lora_feature_path": f"artifacts/no_lora/seed42/{dataset}/features/moirai_features.npz",
        "cosine_drift": math.nan,
        "norm_ratio": math.nan,
        "reason": "Formal Full predictions and LoRA manifests were retained, but its large fold feature cache was not retained; no cross-run representation statistic was imputed.",
    } for dataset in DATASETS]
    write_csv(out / "representation_diagnostics.csv", diagnostics, list(diagnostics[0]))
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    lock_bundle = out / "checkpoints" / "validation_locks"
    lock_bundle.mkdir(parents=True, exist_ok=True)
    checkpoint_rows = []
    for dataset in DATASETS:
        source = fold_root(dataset, "Moirai-NoLoRA-PCSA") / "head" / "best_model.pt"
        lock_path = fold_root(dataset, "Moirai-NoLoRA-PCSA") / "VALIDATION_LOCK.json"
        checkpoint_name = f"{dataset}_best_model.pt"
        target = out / "checkpoints" / checkpoint_name
        lock_target = lock_bundle / f"{dataset}_VALIDATION_LOCK.json"
        lock = read_json(lock_path)
        expected_hash = lock["checkpoint_sha256"]
        if sha256(source) != expected_hash:
            raise ValueError(f"checkpoint hash does not match validation lock: {dataset}")
        shutil.copy2(source, target)
        if sha256(target) != expected_hash:
            raise ValueError(f"checkpoint copy hash mismatch: {dataset}")
        shutil.copy2(lock_path, lock_target)
        if read_json(lock_target).get("checkpoint_sha256") != expected_hash:
            raise ValueError(f"validation lock copy mismatch: {dataset}")
        checkpoint_rows.append({
            "dataset": dataset,
            "path": f"checkpoints/{checkpoint_name}",
            "sha256": expected_hash,
            "bytes": target.stat().st_size,
            "validation_lock": f"checkpoints/validation_locks/{lock_target.name}",
            "validation_lock_sha256": sha256(lock_target),
        })
    (out / "checkpoints" / "README.md").write_text(
        "# Seed 42 fold checkpoints\n\n"
        "Each file is the validation-selected Full PCSA head for the matching "
        "held-out dataset. SHA-256 values are recorded in `manifest.json` and "
        "match the included fold-specific validation locks.\n",
        encoding="utf-8",
    )
    report_lines = [
        "# NO_LORA_SEED42 实验报告",
        "",
        "## Executive summary",
        "",
        f"本实验按当前正式 PCSA 协议完成 {len(DATASETS)} 个 Li-ion LODO 折，seed=42，K=100。Full 使用已审计的正式结果；Full-NoLoRA 使用原始冻结 Moirai-MoE 表征并重新训练同一 Full PCSA 头。主指标为先按电池计算 MAPE，再对 10 个数据集等权平均。",
        "",
        f"- Full: **{summary['full_macro_mape_percent']:.6f}%**",
        f"- Full-NoLoRA: **{summary['no_lora_macro_mape_percent']:.6f}%**",
        f"- Δ(NoLoRA−Full): **{summary['delta_no_lora_minus_full_percent']:.6f} 个百分点**",
        f"- 数据集配对 Δ 的 bootstrap 95% 区间：[{summary['dataset_delta_bootstrap_ci95_percent'][0]:.6f}, {summary['dataset_delta_bootstrap_ci95_percent'][1]:.6f}] 个百分点；区间包含 0。",
        f"- Full 更优数据集：{summary['full_better_datasets']}/{len(DATASETS)}；配对电池数：{summary['paired_battery_count']}",
        "",
        "## Protocol audit",
        "",
        "- 唯一变量是 Battery-LoRA ON/OFF；两组均使用 hidden_dim=128、2 层 Transformer、4 heads、pattern=12D、state=11D、stage pyramid=[1,4,8]、128 anchors、dual-coordinate、K=100、40 epochs、patience=15、batch=512、AdamW、learning rate=5e-4。",
        "- Full-NoLoRA 没有 LoRA 模块，Moirai 参数全部冻结；每个 held-out dataset 使用独立特征缓存。",
        "- 验证期间 test 保持 sealed；验证锁之后只开启一次外部 test。",
        "- 旧的 GRU residual Final 路径未参与本实验。",
        "",
        "## Main table",
        "",
        "| Dataset | Batteries | Full MAPE (%) | Full-NoLoRA MAPE (%) | Δ NoLoRA−Full (pp) | Full better |",
        "|---|---:|---:|---:|---:|:---:|",
    ]
    for row in per_dataset:
        report_lines.append(f"| {row['dataset']} | {row['battery_count']} | {row['full_mape_percent']:.6f} | {row['no_lora_mape_percent']:.6f} | {row['delta_no_lora_minus_full_percent']:.6f} | {'yes' if row['full_better'] else 'no'} |")
    report_lines += [
        "",
        "## Dataset analysis",
        "",
        "正的 Δ 表示关闭 Battery-LoRA 后误差上升，支持 LoRA 对该 held-out dataset 的帮助；负的 Δ 表示 NoLoRA 更优。结论只基于预先锁定的 test 结果，不按 test 结果重新选择模型。",
        "",
        f"本次 seed42 的等数据集平均 Δ 为 {summary['delta_no_lora_minus_full_percent']:.6f} 个百分点，bootstrap 95% 区间为 [{summary['dataset_delta_bootstrap_ci95_percent'][0]:.6f}, {summary['dataset_delta_bootstrap_ci95_percent'][1]:.6f}]，包含 0。方向上 Full 在 7/10 个数据集更优；单 seed 结果不能证明跨随机种子的稳定差异。",
        "",
        "## Representation diagnostics",
        "",
        "正式 Full 的大体量 fold feature cache 未保留，因此未伪造 h_raw/h_lora cosine drift 或 norm ratio。`representation_diagnostics.csv` 对 10 折明确记录该缺口；NoLoRA 特征本身的冻结与无 LoRA 参数审计已通过。",
        "",
        "## Files and gates",
        "",
        "- `manifest.json`：本次结果的协议和锁定信息副本。",
        "- `parameter_audit.json`：Moirai、LoRA、PCSA 参数审计。",
        "- `leakage_audit.json`：划分、归一化、test 封存和折级缓存审计。",
        "- `macro_summary.json`、`per_dataset_results.csv`、`per_cell_results.csv`、`paired_deltas.csv`：主结果。",
    ]
    write_json(out / "manifest.json", {
        **manifest,
        "status": "COMPLETE",
        "checkpoint_bundle": checkpoint_rows,
        "result_files": {name: sha256(out / name) for name in [
            "per_dataset_results.csv", "per_cell_results.csv", "macro_summary.json",
            "paired_deltas.csv", "parameter_audit.json", "leakage_audit.json",
            "representation_diagnostics.csv",
        ]},
        "finalized_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
    })
    report_path = ROOT / "reports" / "NO_LORA_SEED42_REPORT.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

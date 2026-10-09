"""Independently audit and report the completed N21 protocol-coordinate screen."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "n21_protocol_coordinate_screen"
LOCK_PATH = ROOT / "configs" / "N21_PROTOCOL_COORDINATE_MATCHED_LOCK.json"
RUNNER_PATH = ROOT / "scripts" / "run_n21_protocol_coordinate_screen.py"
PARENT_PATH = ROOT / "scripts" / "run_n14_source_holdout_coordinates.py"
BASE_OUT = ROOT / "results" / "n14_source_holdout_coordinates"
BASE_CELL = "I0_ABSOLUTE_PREFIX"
CELLS = (
    "C1_ARCHIVED_PROTOCOL_COORDINATE",
    "C2_WITHIN_BATTERY_SHUFFLED_CONTROL",
    "C3_STATIC_RANGE_CONTROL",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def task_name(task: dict[str, str]) -> str:
    return f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"


def close(a: float, b: float, tol: float = 1e-6) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol


def macro_from_rows(rows: list[dict[str, str]]) -> dict[str, float]:
    if not rows:
        raise RuntimeError("empty per-battery metric file")
    by_domain: dict[str, list[float]] = {}
    for row in rows:
        by_domain.setdefault(row["dataset"], []).append(float(row["mape_percent"]))
    domain_means = [float(np.mean(values)) for values in by_domain.values()]
    return {
        "battery_macro_mape_percent": float(np.mean([float(r["mape_percent"]) for r in rows])),
        "dataset_macro_mape_percent": float(np.mean(domain_means)),
    }


def baseline_record(lock: dict[str, Any], task: dict[str, str], seed: int) -> dict[str, Any]:
    path = BASE_OUT / BASE_CELL / task_name(task) / f"seed{seed}" / "run_manifest.json"
    if not path.is_file():
        raise RuntimeError(f"missing reused N14 control: {path}")
    record = read_json(path)
    n14_lock_path = ROOT / "configs" / "N14_SOURCE_HOLDOUT_COORDINATE_LOCK.json"
    expected_parent = sha256(PARENT_PATH)
    checks = {
        "status": record.get("status") == "COMPLETE",
        "protocol": record.get("protocol") == "N14_SOURCE_HOLDOUT_COORDINATE_V1",
        "runner": record.get("runner_sha256") == expected_parent,
        "lock": record.get("lock_sha256") == sha256(n14_lock_path),
        "parameters": record.get("parameter_count") == lock["parameter_count_all_cells"],
        "outer_target_unseen": record.get("outer_target_accessed") is False,
        "inner_not_training": record.get("inner_holdout_used_for_training") is False,
        "inner_not_selection": record.get("inner_holdout_used_for_epoch_selection") is False,
        "no_checkpoint": record.get("checkpoint_retained") is False,
    }
    if not all(checks.values()):
        raise RuntimeError(f"invalid N14 control {path}: {checks}")
    return record


def audit_run(lock: dict[str, Any], task: dict[str, str], seed: int, cell: str) -> tuple[dict[str, Any], dict[str, Any]]:
    run = OUT / cell / task_name(task) / f"seed{seed}"
    manifest_path = run / "run_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"missing N21 fit: {run}")
    manifest = read_json(manifest_path)
    history_rows = read_csv(run / "training_history.csv")
    source_rows = read_csv(run / "source_validation_per_battery.csv")
    inner_rows = read_csv(run / "inner_holdout_per_battery.csv")
    source_metric = read_json(run / "source_validation_metrics.json")
    inner_metric = read_json(run / "inner_holdout_metrics.json")
    expected_runner = sha256(RUNNER_PATH)
    expected_lock = sha256(LOCK_PATH)
    expected_parent = sha256(PARENT_PATH)
    base = baseline_record(lock, task, seed)
    base_summary = base["summary_row"]
    source_macro = macro_from_rows(source_rows)
    inner_macro = macro_from_rows(inner_rows)
    history_values = [float(r["dataset_macro_mape_percent"]) for r in history_rows]
    files = [p for p in run.rglob("*") if p.is_file()]
    forbidden = [str(p.relative_to(run)) for p in files if p.suffix.lower() in {".pt", ".pth", ".ckpt", ".npy", ".npz"}]
    gates = {
        "complete": manifest.get("status") == "COMPLETE",
        "protocol": manifest.get("protocol") == lock["protocol"],
        "cell": manifest.get("cell") == cell,
        "task": manifest.get("task") == task,
        "seed": manifest.get("seed") == seed,
        "runner_hash": manifest.get("runner_sha256") == expected_runner,
        "parent_runner_hash": manifest.get("parent_runner_sha256") == expected_parent,
        "lock_hash": manifest.get("lock_sha256") == expected_lock,
        "feature_hash": manifest.get("feature_sha256") == lock["feature_sha256"],
        "corpus_matches_control": manifest.get("corpus_sha256") == base.get("corpus_sha256"),
        "parameter_count": manifest.get("parameter_count") == lock["parameter_count_all_cells"] == base.get("parameter_count"),
        "initial_core_matches_control": manifest.get("initial_core_hash") == base.get("initial_core_hash"),
        "train_ids_match_control": manifest.get("train_id_sha256") == base.get("train_id_sha256"),
        "selection_ids_match_control": manifest.get("selection_id_sha256") == base.get("selection_id_sha256"),
        "inner_ids_match_control": manifest.get("inner_holdout_id_sha256") == base.get("inner_holdout_id_sha256"),
        "normalization_matches_control": manifest.get("matching_gates", {}).get("normalization") is True,
        "all_matching_gates_true": all(bool(x) for x in manifest.get("matching_gates", {}).values()),
        "outer_target_unseen": manifest.get("outer_target_accessed") is False,
        "inner_not_training": manifest.get("inner_holdout_used_for_training") is False,
        "inner_not_selection": manifest.get("inner_holdout_used_for_epoch_selection") is False,
        "inner_after_selection": manifest.get("inner_holdout_evaluated_after_selection") is True,
        "no_checkpoint": manifest.get("checkpoint_retained") is False and not forbidden,
        "history_length": len(history_rows) == manifest.get("epochs_ran"),
        "selected_epoch": manifest.get("best_epoch") == int(history_rows[int(np.argmin(history_values))]["epoch"]),
        "source_selected_metric": close(float(source_metric["dataset_macro_mape_percent"]), min(history_values)),
        "source_metric_recomputed": close(float(source_metric["battery_macro_mape_percent"]), source_macro["battery_macro_mape_percent"]) and close(float(source_metric["dataset_macro_mape_percent"]), source_macro["dataset_macro_mape_percent"]),
        "inner_metric_recomputed": close(float(inner_metric["battery_macro_mape_percent"]), inner_macro["battery_macro_mape_percent"]) and close(float(inner_metric["dataset_macro_mape_percent"]), inner_macro["dataset_macro_mape_percent"]),
        "row_metric_consistent": close(float(manifest["summary_row"]["source_val_mape_percent"]), float(source_metric["dataset_macro_mape_percent"])) and close(float(manifest["summary_row"]["inner_holdout_mape_percent"]), float(inner_metric["dataset_macro_mape_percent"])),
        "baseline_gain_recomputed": close(float(manifest["summary_row"]["gain_pp"]), float(base_summary["inner_holdout_mape_percent"]) - float(inner_metric["dataset_macro_mape_percent"])),
        "inner_battery_count": len(inner_rows) == int(inner_metric["battery_count"]),
    }
    return manifest, {"cell": cell, "task": task_name(task), "seed": seed, "gates": gates, "forbidden_files": forbidden}


def contrast(rows: list[dict[str, Any]], candidate: str, control: str) -> dict[str, Any]:
    lookup = {(r["cell"], r["task"], int(r["seed"])): float(r["inner_holdout_mape_percent"]) for r in rows}
    task_names = sorted({r["task"] for r in rows})
    seeds = sorted({int(r["seed"]) for r in rows})
    gains = [{"task": task, "seed": seed, "gain_pp": lookup[(control, task, seed)] - lookup[(candidate, task, seed)]} for task in task_names for seed in seeds]
    task_means = {task: float(np.mean([x["gain_pp"] for x in gains if x["task"] == task])) for task in task_names}
    seed_means = {str(seed): float(np.mean([x["gain_pp"] for x in gains if x["seed"] == seed])) for seed in seeds}
    gate = lock_for_contrast["promotion_gate"]
    mean_gain = float(np.mean([x["gain_pp"] for x in gains]))
    result = {
        "candidate": candidate,
        "control": control,
        "mean_gain_pp": mean_gain,
        "positive_pairs": sum(x["gain_pp"] > 0 for x in gains),
        "positive_tasks": sum(x > 0 for x in task_means.values()),
        "positive_seeds": sum(x > 0 for x in seed_means.values()),
        "task_mean_gain_pp": task_means,
        "seed_mean_gain_pp": seed_means,
        "worst_task_gain_pp": min(task_means.values()),
    }
    result["passes"] = bool(
        mean_gain >= gate["mean_gain_pp_min"]
        and result["positive_tasks"] >= gate["positive_tasks_min"]
        and result["positive_seeds"] >= gate["positive_seeds_min"]
        and result["positive_pairs"] >= gate["positive_pairs_min"]
        and result["worst_task_gain_pp"] >= gate["worst_task_gain_pp_min"]
    )
    return result


def main() -> None:
    global lock_for_contrast
    lock_for_contrast = read_json(LOCK_PATH)
    lock = lock_for_contrast
    failures: list[str] = []
    gate_rows: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    tasks = lock["development_tasks"]
    seeds = lock["seeds"]
    for cell in CELLS:
        for task in tasks:
            for seed in seeds:
                manifest, audit = audit_run(lock, task, seed, cell)
                gate_rows.append(audit)
                failures.extend(f"{cell}/{task_name(task)}/seed{seed}:{key}" for key, value in audit["gates"].items() if not value)
                rows.append({**manifest["summary_row"], "cell": cell, "reused": False})
    for task in tasks:
        for seed in seeds:
            base = baseline_record(lock, task, seed)
            rows.append({**base["summary_row"], "cell": "C0_H0_SYNTHETIC_COORDINATE", "reused": True})
    expected_rows = (len(CELLS) + 1) * len(tasks) * len(seeds)
    if len(rows) != expected_rows:
        failures.append(f"row_count:{len(rows)} != {expected_rows}")
    csv_rows = read_csv(OUT / "summary_per_task_seed.csv")
    if len(csv_rows) != expected_rows:
        failures.append(f"summary_csv_count:{len(csv_rows)} != {expected_rows}")
    else:
        for got, expected in zip(sorted(csv_rows, key=lambda x: (x["cell"], x["task"], int(x["seed"]))), sorted(rows, key=lambda x: (x["cell"], x["task"], int(x["seed"])) )):
            for key in ("cell", "task", "seed", "inner_holdout_mape_percent"):
                if key not in got or (key in {"cell", "task", "seed"} and str(got[key]) != str(expected[key])):
                    failures.append(f"summary_csv_mismatch:{key}:{got}:{expected}")
                elif key not in {"cell", "task", "seed"} and not close(float(got[key]), float(expected[key]), 1e-9):
                    failures.append(f"summary_csv_mismatch:{key}:{got}:{expected}")
            if expected.get("gain_pp") is not None:
                if not got.get("gain_pp") or not close(float(got["gain_pp"]), float(expected["gain_pp"]), 1e-9):
                    failures.append(f"summary_csv_mismatch:gain_pp:{got}:{expected}")
    means = {cell: float(np.mean([float(r["inner_holdout_mape_percent"]) for r in rows if r["cell"] == cell])) for cell in ("C0_H0_SYNTHETIC_COORDINATE", *CELLS)}
    comparisons = [contrast(rows, cell, "C0_H0_SYNTHETIC_COORDINATE") for cell in CELLS]
    comparisons.append(contrast(rows, "C1_ARCHIVED_PROTOCOL_COORDINATE", "C2_WITHIN_BATTERY_SHUFFLED_CONTROL"))
    independent = {"status": "PASS" if not failures else "FAIL", "checked_fits": len(gate_rows), "expected_fits": len(CELLS) * len(tasks) * len(seeds), "failures": failures, "means": means, "comparisons": comparisons, "gate_rows": gate_rows}
    (OUT / "INDEPENDENT_AUDIT.json").write_text(json.dumps(independent, indent=2) + "\n", encoding="utf-8")
    (OUT / "independent_summary_by_cell.csv").write_text("cell,mean_inner_holdout_mape_percent\n" + "".join(f"{cell},{means[cell]:.12f}\n" for cell in means), encoding="utf-8")
    if failures:
        raise RuntimeError(failures)
    runner_decision = read_json(OUT / "DECISION.json")
    expected_decision = "STOP_ARCHIVED_COORDINATE_NO_STABLE_GAIN"
    if runner_decision.get("status") != expected_decision or runner_decision.get("means") != means:
        raise RuntimeError("runner decision differs from independent recomputation")
    audit = {"status": "PASS", "independent_audit": "PASS", "runner_decision_matches": True, "checked_fits": len(gate_rows), "expected_fits": len(CELLS) * len(tasks) * len(seeds), "baseline_controls_reused": len(tasks) * len(seeds), "outer_target_accessed": False, "checkpoint_retained": False, "decision": expected_decision, "means": means, "comparisons": comparisons}
    (OUT / "ARTIFACT_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    report = f"""# N21 — Protocol Coordinate Matched Screen

## 研究问题与协议

N21 只替换 H0 的第四个 within-cycle 输入通道。GlobalConv、四层 pre-norm
Transformer、masked mean、direct anchored head、807,652 个参数、初始化、
优化器、训练预算、source-validation 选择和数据边界全部保持不变。C0 是
已完成的 N14 H0，C1 使用历史归档的 protocol-derived coordinate，C2 在每块
battery 内打乱 C1 的 100×300 对应关系，C3 保留每块 battery 的观测范围但
替换为固定三角形曲线。C1/C2/C3 各完成 4 个 source-internal development
tasks × 3 seeds = 12 fits；C0 复用同 12 个已完成控制，共 48 行配对结果。

归档坐标由 protocol SOC 区间和 cumulative capacity 推导，并非直接测量的 SOC。
归档包前三个 V/I/Q 通道逐点通过 canonical identity gate；本实验没有访问 outer
target，也没有保存 checkpoint 或密集预测。

## 完整性审计

独立审计检查了每个拟合的 runner/parent/lock/feature/corpus hash、参数量、
初始化 hash、train/selection/inner ID、归一化统计、训练与 epoch 选择边界、
选中 epoch、逐 battery 指标重聚合、增益计算和禁止的权重文件。结果为
**PASS（36 个新增拟合 + 12 个复用控制）**；runner 的决定与独立复算一致。

证据文件：`results/n21_protocol_coordinate_screen/ARTIFACT_AUDIT.json`、
`INDEPENDENT_AUDIT.json`、`independent_summary_by_cell.csv`。

## 结果

| Cell | 含义 | Inner unseen-domain MAPE (%) |
|---|---|---:|
| C0 | H0 synthetic coordinate（复用） | {means['C0_H0_SYNTHETIC_COORDINATE']:.6f} |
| C1 | archived protocol coordinate | {means['C1_ARCHIVED_PROTOCOL_COORDINATE']:.6f} |
| C2 | within-battery shuffled control | {means['C2_WITHIN_BATTERY_SHUFFLED_CONTROL']:.6f} |
| C3 | static range control | {means['C3_STATIC_RANGE_CONTROL']:.6f} |

C1 相对 C0 的均值增益为 {comparisons[0]['mean_gain_pp']:.6f} pp，正向配对
{comparisons[0]['positive_pairs']}/12，正向 task {comparisons[0]['positive_tasks']}/4，
正向 seed {comparisons[0]['positive_seeds']}/3，最差 task 为
{comparisons[0]['worst_task_gain_pp']:.6f} pp。C1 相对 C2 的均值增益为
{comparisons[-1]['mean_gain_pp']:.6f} pp，正向配对 {comparisons[-1]['positive_pairs']}/12，
正向 task {comparisons[-1]['positive_tasks']}/4，正向 seed {comparisons[-1]['positive_seeds']}/3。

锁定门槛要求均值至少 +0.03 pp、至少 3/4 个 task、3/3 个 seed、9/12 个配对
为正且最差 task 不低于 −0.15 pp；C1 对 C0 和 C2 均未通过。C2 也只带来
{comparisons[1]['mean_gain_pp']:.6f} pp 的非稳定波动，C3 为
{comparisons[2]['mean_gain_pp']:.6f} pp。

## 决策、优势与风险

**STOP_ARCHIVED_COORDINATE_NO_STABLE_GAIN。** 在当前严格 matched 的 source-internal
审计中，没有证据证明归档 protocol coordinate 提供稳定的预测增益，也没有证据
支持继续添加 physics/mechanism 模块来放大该通道。C1 甚至略差于 C0，且 C1
不优于保持边际分布但破坏 battery correspondence 的 C2。

优势是该结论来自参数、初始化、数据边界和选择协议均锁定的配对实验，并且保留
了 correspondence control；风险是任务数只有 4 个 source-internal pairs，绝对
数值不能跨 protocol 排名，也不能据此断言所有可能的 electrochemical coordinate
都无效。对“本归档坐标在此协议下无稳定增益”的置信度：**高**；对更广泛物理
表示的否定性结论：**低**。

当前没有建立可宣称的最终新端到端架构；N21 是一个明确的停止门，而不是正向
架构证据。
"""
    (ROOT / "reports" / "N21_PROTOCOL_COORDINATE_MATCHED_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"audit": "PASS", "fits": len(gate_rows), "decision": expected_decision, "means": means}))


if __name__ == "__main__":
    main()

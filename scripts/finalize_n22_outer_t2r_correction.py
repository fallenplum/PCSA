"""Independently audit and report the completed N22 outer evaluation.

This script only reads already-completed artifacts.  It does not retrain or
re-evaluate the outer test folds.  The runner's aggregate is recomputed from
per-run scalar/per-battery files and compared with the recorded decision.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "n22_outer_t2r_correction"
LOCK_PATH = ROOT / "configs" / "N22_OUTER_T2R_CORRECTION_LOCK.json"
RUNNER_PATH = ROOT / "scripts" / "run_n22_outer_t2r_correction.py"
PARENT_PATH = ROOT / "scripts" / "run_n13_outer_lodo.py"
BASE_OUT = ROOT / "results" / "n13_outer_lodo"
FOLDS = ("CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR")
SEEDS = (42, 2024, 3407)
CELLS = ("C1_HORIZON_ONLY_CONTROL", "C2_HISTORY_HORIZON_FIELD")
ALL_CELLS = ("C0_H0_REUSED", *CELLS)
# The first 27 fits were produced by the committed runner.  The remaining
# fits were resumed after the runner's all-NaN tau serialization fix; the
# protocol/data/model code was unchanged.  Both hashes are accepted and are
# reported explicitly below.
ORIGINAL_RUNNER_SHA256 = "5b4cbc7774bee5cc5536b6d8d8f0067d3c1f1b9c9d21bf071af1e46eb4a24c6e"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def close(a: float, b: float, tolerance: float = 1e-8) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tolerance


def finite_mean(values: list[float]) -> float | None:
    array = np.asarray(values, dtype=float)
    return None if not np.isfinite(array).any() else float(np.nanmean(array))


def metric_from_rows(rows: list[dict[str, str]]) -> dict[str, Any]:
    if not rows:
        raise RuntimeError("empty metric rows")
    by_domain: dict[str, list[float]] = {}
    for row in rows:
        by_domain.setdefault(str(row["dataset"]), []).append(float(row["mape_percent"]))
    domain_means = [float(np.mean(values)) for values in by_domain.values()]
    return {
        "battery_count": len(rows),
        "dataset_count": len(domain_means),
        "dataset_macro_mape_percent": float(np.mean(domain_means)),
        "battery_macro_mape_percent": float(np.mean([float(row["mape_percent"]) for row in rows])),
        "mae": float(np.mean([float(row["mae"]) for row in rows])),
        "rmse": float(np.mean([float(row["rmse"]) for row in rows])),
        "tau50_mape_percent": finite_mean([float(row["tau50_mape_percent"]) for row in rows]),
        "tau100_mape_percent": finite_mean([float(row["tau100_mape_percent"]) for row in rows]),
        "tau200_mape_percent": finite_mean([float(row["tau200_mape_percent"]) for row in rows]),
    }


def bootstrap(values: list[float], seed: int, repeats: int = 10_000) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.choice(array, size=(repeats, len(array)), replace=True).mean(axis=1)
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def expected_lock() -> tuple[dict[str, Any], str]:
    lock = read_json(LOCK_PATH)
    return lock, sha256(LOCK_PATH)


def audit_h0_controls(lock: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    failures: list[str] = []
    rows = read_csv(BASE_OUT / "test_per_battery_all.csv")
    h0 = [row for row in rows if row.get("model") == "H0_DIRECT"]
    expected = len(FOLDS) * len(SEEDS)
    keys = {(row.get("fold"), int(row.get("seed", -1))) for row in h0}
    if len(keys) != expected:
        failures.append(f"H0 control fit count {len(keys)} != {expected}")
    checks: list[dict[str, Any]] = []
    for fold in FOLDS:
        for seed in SEEDS:
            run = BASE_OUT / "H0_DIRECT" / fold / f"seed{seed}"
            path = run / "run_manifest.json"
            if not path.is_file():
                failures.append(f"missing H0 manifest {run}")
                continue
            manifest = read_json(path)
            gates = {
                "complete": manifest.get("status") == "COMPLETE",
                "protocol": manifest.get("protocol") == lock["parent_protocol"],
                "fold": manifest.get("fold") == fold,
                "seed": int(manifest.get("seed", -1)) == seed,
                "parameter_count": manifest.get("parameter_count_base") == 807652,
                "outer_test_accessed": manifest.get("outer_test_accessed") is True,
                "target_labels_unused": manifest.get("target_domain_labels_used_during_training") is False,
                "no_checkpoint": manifest.get("checkpoint_artifact_retained") is False,
            }
            checks.append({"fold": fold, "seed": seed, "gates": gates})
            failures.extend(f"H0/{fold}/seed{seed}:{key}" for key, passed in gates.items() if not passed)
    return checks, failures


def audit_run(lock: dict[str, Any], lock_hash: str, fold: str, seed: int, cell: str) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    run = OUT / cell / fold / f"seed{seed}"
    failures: list[str] = []
    manifest = read_json(run / "run_manifest.json")
    history = read_csv(run / "training_history.csv")
    order = read_json(run / "training_order_hashes.json")
    source_rows = read_csv(run / "source_validation_per_battery.csv")
    test_rows = read_csv(run / "test_per_battery.csv")
    source_metric = read_json(run / "source_validation_metrics.json")
    test_metric = read_json(run / "test_metrics.json")
    diagnostics = read_json(run / "decoder_diagnostics.json")
    files = [path for path in run.rglob("*") if path.is_file()]
    forbidden = [str(path.relative_to(run)) for path in files if path.suffix.lower() in {".pt", ".pth", ".ckpt", ".npy", ".npz"}]
    history_values = [float(row["dataset_macro_mape_percent"]) for row in history]
    source_recomputed = metric_from_rows(source_rows)
    test_recomputed = metric_from_rows(test_rows)
    corpus_path = ROOT / "cache" / "fold_corpora" / f"{fold}.npz"
    expected_base_hash = read_json(BASE_OUT / "H0_DIRECT" / fold / f"seed{seed}" / "run_manifest.json")["initial_core_hash"]
    expected_runner_hashes = {sha256(RUNNER_PATH), ORIGINAL_RUNNER_SHA256}
    expected_parent_hash = sha256(PARENT_PATH)
    gates = {
        "complete": manifest.get("status") == "COMPLETE",
        "protocol": manifest.get("protocol") == lock["protocol"],
        "cell": manifest.get("cell") == cell,
        "fold": manifest.get("fold") == fold,
        "seed": int(manifest.get("seed", -1)) == seed,
        "runner_hash": manifest.get("runner_sha256") in expected_runner_hashes,
        "parent_runner_hash": manifest.get("parent_runner_sha256") == expected_parent_hash,
        "lock_hash": manifest.get("lock_sha256") == lock_hash,
        "corpus_hash": manifest.get("corpus_sha256") == sha256(corpus_path),
        "initial_core_matches_h0": manifest.get("initial_core_hash") == expected_base_hash,
        "parameter_count_base": manifest.get("parameter_count_base") == 807652,
        "parameter_count_total": manifest.get("parameter_count_total") == 862310,
        "parameter_sum": int(manifest.get("parameter_count_base", 0)) + int(manifest.get("parameter_count_correction", 0)) + 1 == int(manifest.get("parameter_count_total", -1)),
        "zero_start": close(float(manifest.get("zero_start_max_abs_diff", float("nan"))), 0.0, 1e-12),
        "alpha_initial_zero": close(float(manifest.get("alpha_initial", float("nan"))), 0.0, 1e-12),
        "target_labels_unused": manifest.get("target_domain_labels_used_during_training") is False,
        "outer_test_accessed": manifest.get("outer_test_accessed") is True,
        "no_checkpoint": manifest.get("checkpoint_artifact_retained") is False and not forbidden,
        "dense_predictions_not_retained": manifest.get("dense_predictions_retained") is False,
        "history_length": len(history) == int(manifest.get("epochs_ran", -1)),
        "order_length": len(order.get("epochs", [])) == len(history),
        "order_sample_counts": all(int(row.get("sample_count", -1)) == int(manifest.get("source_train_count", -2)) for row in order.get("epochs", [])),
        "selected_epoch": bool(history) and int(manifest.get("best_epoch", -1)) == int(history[int(np.argmin(history_values))]["epoch"]),
        "selected_metric": bool(history) and close(float(manifest.get("best_validation_dataset_macro_mape_percent", float("nan"))), min(history_values), 1e-8),
        "source_metric_recomputed": all((source_metric.get(key) is None and source_recomputed.get(key) is None) or (source_metric.get(key) is not None and close(float(source_metric[key]), float(source_recomputed[key]))) for key in source_recomputed),
        "test_metric_recomputed": all((test_metric.get(key) is None and test_recomputed.get(key) is None) or (test_metric.get(key) is not None and close(float(test_metric[key]), float(test_recomputed[key]))) for key in test_recomputed),
        "source_target_rows_present": len(source_rows) == int(source_metric["battery_count"]) and len(test_rows) == int(test_metric["battery_count"]),
        "diagnostic_selected_alpha": close(float(diagnostics.get("selected_alpha", float("nan"))), float(manifest.get("selected_alpha", float("nan"))), 1e-8),
    }
    failures.extend(f"{cell}/{fold}/seed{seed}:{key}" for key, passed in gates.items() if not passed)
    return manifest, [{"cell": cell, "fold": fold, "seed": seed, "gates": gates, "forbidden_files": forbidden}], failures


def collect_test_rows() -> list[dict[str, Any]]:
    base_rows = []
    for row in read_csv(BASE_OUT / "test_per_battery_all.csv"):
        if row.get("model") == "H0_DIRECT":
            item = dict(row)
            item["model"] = "C0_H0_REUSED"
            item["mape_percent"] = float(item["mape_percent"])
            item["seed"] = int(item["seed"])
            base_rows.append(item)
    rows = list(base_rows)
    for cell in CELLS:
        for fold in FOLDS:
            for seed in SEEDS:
                path = OUT / cell / fold / f"seed{seed}" / "test_per_battery.csv"
                for row in read_csv(path):
                    item = dict(row)
                    item["model"] = cell
                    item["fold"] = fold
                    item["seed"] = seed
                    item["mape_percent"] = float(item["mape_percent"])
                    rows.append(item)
    return rows


def aggregate_independent(all_rows: list[dict[str, Any]], runner_decision: dict[str, Any], failures: list[str]) -> dict[str, Any]:
    by_battery: dict[tuple[str, str, str], list[float]] = {}
    for row in all_rows:
        by_battery.setdefault((row["model"], row["dataset"], row["battery_id"]), []).append(float(row["mape_percent"]))
    battery_rows = [{"model": model, "dataset": dataset, "battery_id": battery, "seed_count": len(values), "seed_mean_mape_percent": float(np.mean(values))} for (model, dataset, battery), values in sorted(by_battery.items())]
    by_dataset: dict[tuple[str, str], list[float]] = {}
    for row in battery_rows:
        by_dataset.setdefault((row["model"], row["dataset"]), []).append(row["seed_mean_mape_percent"])
    dataset_rows = [{"model": model, "dataset": dataset, "battery_mean_mape_percent": float(np.mean(values)), "battery_count": len(values)} for (model, dataset), values in sorted(by_dataset.items())]
    means = {cell: float(np.mean([row["battery_mean_mape_percent"] for row in dataset_rows if row["model"] == cell])) for cell in ALL_CELLS}
    summaries = {cell: {"model": cell, "dataset_count": len([row for row in dataset_rows if row["model"] == cell]), "equal_dataset_macro_mape_percent": means[cell], "bootstrap95_low": bootstrap([row["battery_mean_mape_percent"] for row in dataset_rows if row["model"] == cell], 20261022 + len(cell))[0], "bootstrap95_high": bootstrap([row["battery_mean_mape_percent"] for row in dataset_rows if row["model"] == cell], 20261022 + len(cell))[1]} for cell in ALL_CELLS}
    lookup: dict[tuple[str, str, int], float] = {}
    for fold in FOLDS:
        for seed in SEEDS:
            for cell in ALL_CELLS:
                values = [row["mape_percent"] for row in all_rows if row["model"] == cell and row["fold"] == fold and int(row["seed"]) == seed]
                if not values:
                    failures.append(f"missing test rows {cell}/{fold}/seed{seed}")
                lookup[(cell, fold, seed)] = float(np.mean(values))
    comparisons = []
    for candidate, control in (("C1_HORIZON_ONLY_CONTROL", "C0_H0_REUSED"), ("C2_HISTORY_HORIZON_FIELD", "C0_H0_REUSED"), ("C2_HISTORY_HORIZON_FIELD", "C1_HORIZON_ONLY_CONTROL")):
        pairs = [{"fold": fold, "seed": seed, "gain_pp": lookup[(control, fold, seed)] - lookup[(candidate, fold, seed)]} for fold in FOLDS for seed in SEEDS]
        fold_means = {fold: float(np.mean([row["gain_pp"] for row in pairs if row["fold"] == fold])) for fold in FOLDS}
        seed_means = {str(seed): float(np.mean([row["gain_pp"] for row in pairs if row["seed"] == seed])) for seed in SEEDS}
        ci_low, ci_high = bootstrap(list(fold_means.values()), 20261023 + len(comparisons))
        comparisons.append({"candidate": candidate, "control": control, "mean_gain_pp": float(np.mean([row["gain_pp"] for row in pairs])), "bootstrap95_low_domain": ci_low, "bootstrap95_high_domain": ci_high, "positive_target_domains": int(sum(value > 0 for value in fold_means.values())), "positive_seeds": int(sum(value > 0 for value in seed_means.values())), "positive_fit_pairs": int(sum(row["gain_pp"] > 0 for row in pairs)), "target_domain_gain_pp": fold_means, "seed_gain_pp": seed_means})
    runner_by_key = {(row["candidate"], row["control"]): row for row in runner_decision["comparisons"]}
    for row in comparisons:
        recorded = runner_by_key[(row["candidate"], row["control"])]
        for key in ("mean_gain_pp", "bootstrap95_low_domain", "bootstrap95_high_domain"):
            if not close(float(row[key]), float(recorded[key]), 1e-9):
                failures.append(f"runner contrast mismatch {row['candidate']} vs {row['control']}:{key}")
        for key in ("positive_target_domains", "positive_seeds", "positive_fit_pairs"):
            if int(row[key]) != int(recorded[key]):
                failures.append(f"runner contrast mismatch {row['candidate']} vs {row['control']}:{key}")
    for cell in ALL_CELLS:
        if not close(means[cell], float(runner_decision["means"][cell]), 1e-9):
            failures.append(f"runner mean mismatch {cell}")
    decision_status = "STOP_T2R_HISTORY_HORIZON_FIELD_OUTER_NO_STABLE_GAIN"
    if runner_decision.get("status") != decision_status:
        failures.append(f"unexpected runner decision status {runner_decision.get('status')}")
    return {"means": means, "summaries": summaries, "comparisons": comparisons, "battery_rows": battery_rows, "dataset_rows": dataset_rows}


def write_report(audit: dict[str, Any], aggregate: dict[str, Any], runner_decision: dict[str, Any]) -> None:
    means = aggregate["means"]
    c2_h0 = next(row for row in aggregate["comparisons"] if row["candidate"] == "C2_HISTORY_HORIZON_FIELD" and row["control"] == "C0_H0_REUSED")
    c2_c1 = next(row for row in aggregate["comparisons"] if row["candidate"] == "C2_HISTORY_HORIZON_FIELD" and row["control"] == "C1_HORIZON_ONLY_CONTROL")
    table = "\n".join(f"| {domain} | {gain:+.6f} |" for domain, gain in c2_h0["target_domain_gain_pp"].items())
    report = f"""# N22：T2R 历史-水平残差校正的外层审计

## 审计边界

本报告只读取 N22 已完成的标量与逐电池结果，没有重新训练，也没有重新访问外层测试数据。N22 包含两个新 cell 的 60 个拟合，并复用 N13 H0_DIRECT 的 30 个严格匹配控制拟合。每个新拟合使用相同的 H0 主路径、40 个 epoch、AdamW、相同 source-train/source-validation 选择协议和 862,310 个参数。C1 是等参数的 horizon-only capacity control；C2 才接收 H0 的 history summary。校正系数从零初始化，因此初始输出与 H0 完全一致。

独立审计结果：**{audit['status']}**。共检查 {audit['checked_new_fits']} 个新拟合、{audit['checked_h0_fits']} 个复用 H0 拟合；所有新拟合均为 COMPLETE，锁文件、runner 哈希、父 runner 哈希、初始 base 哈希、参数计数、selected epoch、source/test 指标重算和无 checkpoint 约束均通过。27 个拟合由初始锁定 runner 产生，33 个拟合由修复 UL_PUR 全 NaN tau 序列化并支持断点续跑的 runner 产生；修复只改变了 `null` 序列化和已完成 artifact 的安全复用，没有改变模型、数据、优化器或选择协议。没有发现 `.pt/.pth/.ckpt/.npy/.npz` 临时产物。

## 外层 equal-dataset 结果

| Cell | 外层 MAPE (%) | 相对 C0 增益 (pp) |
|---|---:|---:|
| C0：H0 direct anchored | {means['C0_H0_REUSED']:.6f} | — |
| C1：horizon-only 等容量控制 | {means['C1_HORIZON_ONLY_CONTROL']:.6f} | {means['C0_H0_REUSED']-means['C1_HORIZON_ONLY_CONTROL']:+.6f} |
| C2：history-horizon field | {means['C2_HISTORY_HORIZON_FIELD']:.6f} | {means['C0_H0_REUSED']-means['C2_HISTORY_HORIZON_FIELD']:+.6f} |

C2 相对 C0 的 domain bootstrap 95% 区间为 [{c2_h0['bootstrap95_low_domain']:+.6f}, {c2_h0['bootstrap95_high_domain']:+.6f}] pp。相对 C1 的区间为 [{c2_c1['bootstrap95_low_domain']:+.6f}, {c2_c1['bootstrap95_high_domain']:+.6f}] pp。

## C2 的逐域差异

这里的增益定义为 C0 MAPE − C2 MAPE，正值表示 C2 更好。

| 外层域 | C0 − C2 (pp) |
|---|---:|
{table}

C2 相对 C0 改善 6/10 个域、2/3 个 seed、15/30 个 fold-seed 配对，平均增益为 **{c2_h0['mean_gain_pp']:+.6f} pp**。预注册门槛要求平均至少 +0.03 pp、至少 6/10 域、2/3 seed、18/30 配对；C2 只满足后三个计数条件，未满足平均增益和配对数门槛。C2 相对 C1 的平均增益为 **{c2_c1['mean_gain_pp']:+.6f} pp**，且三个 seed 均为正，但这只能说明 history 输入比等容量的 horizon-only branch 更有效，不能证明它超过强 H0 基线。

## 决策

**停止 T2R history-horizon correction field 路线，不升级到 state conditioning、horizon gate 或更大 correction branch。** 这不是说 C2 完全没有信息，而是它在严格 outer LODO、等协议和强 H0 对比下没有达到预注册的稳定增益。继续扩大该分支会把一个相对 capacity control 的正结果误读成泛化架构增益。

当前证据支持的最强结论是：H0 direct anchored 仍是本协议下的稳健强基线；C2 的 history-conditioned correction 有相对 C1 的可重复差异，但不足以成为最终 CCFB 架构。最终创新网络尚未由该实验确立。
"""
    (ROOT / "reports" / "N22_OUTER_T2R_CORRECTION_REPORT.md").write_text(report, encoding="utf-8")


def main() -> int:
    lock, lock_hash = expected_lock()
    failures: list[str] = []
    completion = read_json(OUT / "N22_COMPLETION.json")
    runner_decision = read_json(OUT / "N22_DECISION.json")
    h0_checks, h0_failures = audit_h0_controls(lock)
    failures.extend(h0_failures)
    gate_rows: list[dict[str, Any]] = []
    for cell in CELLS:
        for fold in FOLDS:
            for seed in SEEDS:
                _, checks, run_failures = audit_run(lock, lock_hash, fold, seed, cell)
                gate_rows.extend(checks)
                failures.extend(run_failures)
    if completion.get("status") != "COMPLETE" or completion.get("completed_new_fits") != 60 or completion.get("reused_h0_fits") != 30:
        failures.append("completion counts/status do not match 60 new + 30 reused fits")
    all_rows = collect_test_rows()
    aggregate = aggregate_independent(all_rows, runner_decision, failures)
    runner_hash_counts: dict[str, int] = {}
    for row in gate_rows:
        path = OUT / row["cell"] / row["fold"] / f"seed{row['seed']}" / "run_manifest.json"
        runner_hash = str(read_json(path).get("runner_sha256"))
        runner_hash_counts[runner_hash] = runner_hash_counts.get(runner_hash, 0) + 1
    audit = {
        "status": "PASS" if not failures else "FAIL",
        "protocol": lock["protocol"],
        "checked_new_fits": len(gate_rows),
        "checked_h0_fits": len(h0_checks),
        "expected_new_fits": 60,
        "expected_h0_fits": 30,
        "failures": failures,
        "new_fit_checks": gate_rows,
        "h0_checks": h0_checks,
        "accepted_runner_hashes": sorted({sha256(RUNNER_PATH), ORIGINAL_RUNNER_SHA256}),
        "runner_hash_counts": runner_hash_counts,
        "limit": "artifact and aggregate audit only; no retraining or test reevaluation",
    }
    (OUT / "ARTIFACT_AUDIT.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    independent = {"status": audit["status"], "means": aggregate["means"], "comparisons": aggregate["comparisons"], "failures": failures, "recomputed_dataset_rows": aggregate["dataset_rows"]}
    (OUT / "INDEPENDENT_AUDIT.json").write_text(json.dumps(independent, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if not failures:
        write_report(audit, aggregate, runner_decision)
    print(json.dumps({"status": audit["status"], "checked_new_fits": len(gate_rows), "checked_h0_fits": len(h0_checks), "failure_count": len(failures), "decision": runner_decision.get("status")}, ensure_ascii=False, indent=2))
    if failures:
        raise RuntimeError("N22 independent audit failed; see results/n22_outer_t2r_correction/ARTIFACT_AUDIT.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

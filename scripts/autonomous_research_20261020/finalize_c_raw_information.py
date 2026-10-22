"""Completed-source-only C information aggregation and preregistered gates.

No predictor, optimizer, original RAW/corpus, inner or outer is opened. Saved
validation packs supply labels. Metric/interpolation replay uses the existing
independent NumPy implementation, not the production scorer. Battery rows and
identities stay private; all public tables are task/domain/seed aggregates.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import finalize_autonomous_capacity_baselines as independent  # no top-level IO/model imports

NAME = "c_raw_information_v1"
TASKS = ("outer_HUST__inner_ISU_ILCC", "outer_ISU_ILCC__inner_MATR",
         "outer_RWTH__inner_Stanford_2", "outer_MATR__inner_Tongji")
GROUPS, SEEDS = ("H", "HM", "HMR", "HMRD"), (42, 3407)
COMPARISONS = (("H", "HM"), ("HM", "HMR"), ("HMR", "HMRD"), ("H", "HMRD"))
GATE = {"relative_mae_gain_vs_H_and_HMR": .03, "minimum_favorable_tasks": 3,
        "max_relative_task_near_tau_deterioration": .05,
        "minimum_seed_mean_battery_improvement_fraction": .55,
        "both_seed_overall_direction_positive": True, "beats_original_H_Ridge": True}
REQUIRED = {"CLAIM.json", "DONE.json", "history.json", "ledger.json", "orders.json",
            "gradient.json", "selected.pt", "last.pt", "replay.json",
            "validation_predictions_labels_masks.npz", "validation_metrics.json"}
WINDOWS, METRICS = independent.WINDOWS, independent.METRICS
sha, read, jwrite = independent.sha, independent.read, independent.jwrite


def need(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def registered_units():
    return [{"unit_id": f"{task}__{group}__seed{seed}", "task": task, "group": group, "seed": seed}
            for task in TASKS for seed in SEEDS for group in GROUPS]


def _mean(values):
    values = list(values)
    need(bool(values) and all(x is not None and math.isfinite(float(x)) for x in values), "INVALID_MEAN_SUPPORT")
    return math.fsum(float(x) for x in values) / len(values)


def relative_gain(control, candidate):
    """Zero-control policy: zero/zero gain=0; positive error from zero is None."""
    if control is None or candidate is None:
        return None
    need(math.isfinite(control) and math.isfinite(candidate) and control >= 0 and candidate >= 0,
         "INVALID_NONNEGATIVE_RISK")
    return (control - candidate) / control if control > 0 else (0. if candidate == 0 else None)


def within_harm(control, candidate, limit=.05):
    return (control is not None and candidate is not None and math.isfinite(control)
            and math.isfinite(candidate) and control >= 0 and candidate >= 0
            and candidate <= control * (1. + limit))


def _risk(cells, horizon, metric):
    present = [r for r in cells if r["horizon"] == horizon and r["support"] > 0]
    domains = sorted({r["domain"] for r in present})
    if not domains:
        return None
    return _mean(_mean(r[metric] for r in present if r["domain"] == domain) for domain in domains)


def validate_records(records):
    expected = {(u["task"], u["group"], u["seed"]) for u in registered_units()}
    need(len(records) == 32 and {(r["task"], r["group"], r["seed"]) for r in records} == expected,
         "EXACT_32_RECOMPUTED_RECORDS_REQUIRED")
    for task in TASKS:
        reference = None
        for record in (r for r in records if r["task"] == task):
            index = {}
            names = defaultdict(set)
            for row in record["cells"]:
                key = row["domain"], row["battery_id"], row["horizon"]
                need(key not in index and row["horizon"] in WINDOWS, "DUPLICATE_OR_UNKNOWN_CELL_WINDOW")
                need(isinstance(row["support"], int) and row["support"] >= 0, "INVALID_CELL_SUPPORT")
                index[key] = row["support"]
                names[row["battery_id"]].add(row["domain"])
                if row["support"]:
                    for metric in METRICS:
                        value = row[metric]
                        need(value is not None and math.isfinite(float(value)), "NONFINITE_SUPPORTED_CELL_RISK")
                        if metric not in ("bias", "cross_term"):
                            need(value >= 0, "NEGATIVE_SUPPORTED_CELL_RISK")
            need(all(len(v) == 1 for v in names.values()), "BATTERY_HAS_MULTIPLE_DOMAINS_WITHIN_TASK")
            need(len(index) == len(names) * len(WINDOWS), "INCOMPLETE_CELL_WINDOW_TABLE")
            need(bool(names), "EMPTY_VALIDATION_COHORT")
            if reference is None:
                reference = index
            else:
                need(index == reference, "SEED_OR_INFORMATION_COHORT_DOMAIN_SUPPORT_CHANGED")


def _seed_mean_fraction(records, task, control, candidate, horizon="full"):
    # Mean risks per same battery over both seeds BEFORE strict comparisons.
    risks = {}
    for group in (control, candidate):
        index = defaultdict(list)
        for record in records:
            if record["task"] == task and record["group"] == group:
                for row in record["cells"]:
                    if row["horizon"] == horizon and row["support"]:
                        index[(row["domain"], row["battery_id"])].append(row["mae"])
        need(all(len(v) == 2 for v in index.values()), "PAIRED_BATTERY_REQUIRES_TWO_SEEDS")
        risks[group] = {key: _mean(values) for key, values in index.items()}
    before, after = risks[control], risks[candidate]
    need(before.keys() == after.keys(), "PAIRED_SUPPORTED_COHORT_DIFFERS")
    domains = sorted({key[0] for key in before})
    if not domains:
        return {"fraction_domain_equal": None, "fraction_raw": None, "supported_batteries": 0,
                "supported_domains": 0, "improved_batteries": 0}
    improved = {key: after[key] < before[key] for key in before}
    return {"fraction_domain_equal": _mean(_mean(improved[key] for key in improved if key[0] == d) for d in domains),
            "fraction_raw": _mean(improved.values()), "supported_batteries": len(before),
            "supported_domains": len(domains), "improved_batteries": sum(improved.values())}


def _overall(records, group, horizon, metric, *, task=None, seed=None):
    selected = [r for r in records if r["group"] == group and (task is None or r["task"] == task)
                and (seed is None or r["seed"] == seed)]
    values = [_risk(r["cells"], horizon, metric) for r in selected]
    valid = [v for v in values if v is not None]
    return (_mean(valid) if valid else None), len(valid), len(selected)


def analyze(records, reused_ridge):
    """Pure aggregation/gates, 32 independently recomputed records; no I/O."""
    validate_records(records)
    need(set(reused_ridge) == set(TASKS), "FIXED_RIDGE_FOUR_TASKS_REQUIRED")
    ridge_mae = {task: reused_ridge[task]["source_validation"]["full"]["mae"] for task in TASKS}
    need(all(v is not None and math.isfinite(v) and v >= 0 for v in ridge_mae.values()), "INVALID_FIXED_RIDGE_RISK")
    for task in TASKS:
        reference = reused_ridge[task]["source_validation"]["full"]
        for record in (r for r in records if r["task"] == task and r["group"] == "H"):
            current = record["summary"]["full"]
            need(all(current[key] == reference[key] for key in ("batteries", "points", "domains", "unsupported_batteries")),
                 "FIXED_RIDGE_FULL_SUPPORT_DIFFERS_FROM_NEW_H")
            need({d: (v["batteries"], v["points"]) for d, v in current["by_domain"].items()} ==
                 {d: (v["batteries"], v["points"]) for d, v in reference["by_domain"].items()},
                 "FIXED_RIDGE_DOMAIN_SUPPORT_DIFFERS_FROM_NEW_H")
    models = {}
    for group in GROUPS:
        models[group] = {}
        for horizon in WINDOWS:
            value, supported, expected = _overall(records, group, horizon, "mae")
            models[group][horizon] = {"task_seed_support": supported, "task_seed_count": expected,
                "complete_task_seed_support": supported == expected,
                **{metric: _overall(records, group, horizon, metric)[0] for metric in METRICS}}
    comparisons = {}
    for control, candidate in COMPARISONS:
        key = f"{candidate}_vs_{control}"
        overall = {}
        for horizon in WINDOWS:
            a, b = models[control][horizon], models[candidate][horizon]
            overall[horizon] = {"control_mae": a["mae"], "candidate_mae": b["mae"],
                "complete_task_seed_support": a["complete_task_seed_support"] and b["complete_task_seed_support"],
                "relative_mae_gain": relative_gain(a["mae"], b["mae"]),
                **{f"gain_{metric}": a[metric] - b[metric] if a[metric] is not None and b[metric] is not None else None
                   for metric in METRICS}}
        by_task = {}
        for task in TASKS:
            a = _overall(records, control, "full", "mae", task=task)[0]
            b = _overall(records, candidate, "full", "mae", task=task)[0]
            by_task[task] = {"control_mae": a, "candidate_mae": b, "mae_gain": a - b if a is not None and b is not None else None,
                             "relative_mae_gain": relative_gain(a, b),
                             "paired_seed_mean": _seed_mean_fraction(records, task, control, candidate)}
        fractions = [value["paired_seed_mean"]["fraction_domain_equal"] for value in by_task.values()]
        by_seed = {}
        for seed in SEEDS:
            a, support_a, expected = _overall(records, control, "full", "mae", seed=seed)
            b, support_b, _ = _overall(records, candidate, "full", "mae", seed=seed)
            by_seed[str(seed)] = {"control_mae": a, "candidate_mae": b,
                "complete_task_support": support_a == support_b == expected,
                "mae_gain": a - b if a is not None and b is not None else None}
        comparisons[key] = {"control": control, "candidate": candidate, "overall": overall,
            "by_task": by_task, "by_seed": by_seed,
            "battery_improvement_fraction_domain_task_equal": _mean(fractions) if all(v is not None for v in fractions) else None,
            "fraction_unit": "same_battery_seed_mean_MAE_then_domain_then_task; ties_not_improved"}
    checks = {}
    for control in ("H", "HMR"):
        comparison = comparisons[f"HMRD_vs_{control}"]
        full = comparison["overall"]["full"]
        gain = full["relative_mae_gain"]
        checks[f"relative_full_MAE_gain_at_least_3pct_vs_{control}"] = full["complete_task_seed_support"] and gain is not None and gain >= .03
        checks[f"both_seed_overall_MAE_positive_vs_{control}"] = all(v["complete_task_support"] and v["mae_gain"] is not None and v["mae_gain"] > 0 for v in comparison["by_seed"].values())
        checks[f"at_least_3_of_4_tasks_MAE_positive_vs_{control}"] = sum(v["mae_gain"] is not None and v["mae_gain"] > 0 for v in comparison["by_task"].values()) >= 3
        checks[f"worst_task_at_most_5pct_harm_vs_{control}"] = all(within_harm(v["control_mae"], v["candidate_mae"]) for v in comparison["by_task"].values())
        fraction = comparison["battery_improvement_fraction_domain_task_equal"]
        checks[f"seed_mean_battery_fraction_at_least_055_vs_{control}"] = fraction is not None and fraction >= .55
        for horizon in ("tau50", "tau100", "near_100_150"):
            value = comparison["overall"][horizon]
            checks[f"{horizon}_MAE_at_most_5pct_harm_vs_{control}"] = value["complete_task_seed_support"] and within_harm(value["control_mae"], value["candidate_mae"])
    fixed_mae = _mean(ridge_mae.values())
    dynamic = models["HMRD"]["full"]
    checks["overall_MAE_strictly_beats_locked_H_Ridge"] = dynamic["complete_task_seed_support"] and dynamic["mae"] is not None and dynamic["mae"] < fixed_mae
    return {"models": models, "comparisons": comparisons,
            "gate": {"status": "PASS_QUALIFICATION_ONLY" if all(checks.values()) else "STOP_DYNAMIC_RAW_ADVANCEMENT",
                     "checks": checks, "all_checks_pass": all(checks.values()),
                     "locked_H_Ridge_overall_mae": fixed_mae, "locked_H_Ridge_task_mae": ridge_mae,
                     "interpretation": "source_validation_qualification_only; no_architecture_novelty_or_generalization_claim"}}


def _safe(base, name):
    name = Path(name)
    need(not name.is_absolute() and ".." not in name.parts, "UNSAFE_BOUND_PATH")
    value = (base / name).resolve()
    need(value.is_relative_to(base.resolve()) and value.is_file(), "MISSING_OR_ESCAPED_BOUND_FILE")
    return value


def verify_contract(root):
    public = root / "results/autonomous_research_20261020" / NAME
    report = root / "report/autonomous_research_20261020" / NAME
    lock_path = public / "EXECUTION_LOCK.json"
    lock, lock_sha = read(lock_path), sha(lock_path)
    need(lock["status"] == "FROZEN_SOURCE_C_RAW_INFORMATION" and lock["scope"] == "PROVIDED_C_PREFIX_SOURCE_ONLY", "WRONG_C_INFORMATION_SCOPE")
    need(lock["units"] == registered_units() and lock["tasks"] == list(TASKS)
         and lock["groups"] == list(GROUPS) and lock["seeds"] == list(SEEDS) and lock["formal_fits"] == 32, "FORMAL_MATRIX_CHANGED")
    need(lock["gate"] == GATE, "PREREGISTERED_GATE_CHANGED")
    need(lock["debug_optimizer_updates"] == lock["synthetic_optimizer_updates"] == lock["inner_evaluations_allowed"] == lock["outer_evaluations_allowed"] == 0,
         "UNREGISTERED_UPDATES_OR_ROLES")
    bound = {}
    for name, expected in lock["code_sha256"].items():
        need(sha(_safe(root, name)) == expected, "FROZEN_INFORMATION_CODE_CHANGED")
        bound[name] = expected
    for name, expected in (("PROTOCOL.md", lock["protocol_sha256"]), ("ENGINEERING_ACCEPTANCE.json", lock["acceptance_sha256"])):
        need(sha(report / name) == expected, "PROTOCOL_OR_ACCEPTANCE_CHANGED")
        bound[f"report/{name}"] = expected
    parent = root / "configs/AUTONOMOUS_CAPACITY_BASELINES_LOCK.json"
    need(sha(parent) == lock["parent_lock_sha256"], "PARENT_C_LOCK_CHANGED")
    parent_value = read(parent)
    for name, expected in parent_value["source_code_sha256"].items():
        need(sha(_safe(root, name)) == expected, "PARENT_IMPLEMENTATION_CHANGED")
    need(sha(_safe(root, parent_value["source_input_manifest"]["path"])) == lock["original_source_manifest_sha256"], "ORIGINAL_C_MANIFEST_CHANGED")
    original_public = root / "results/autonomous_research_20261020/baselines"
    need(sha(original_public / "RIDGE_SELECTION.json") == lock["original_ridge_selection_sha256"], "FIXED_RIDGE_SELECTION_CHANGED")
    need(set(lock["reused_ridge"]) == set(TASKS), "MISSING_FIXED_RIDGE_TASK")
    for task, value in lock["reused_ridge"].items():
        receipt_path = original_public / value["unit_id"] / "source_receipt.json"
        need(sha(receipt_path) == value["receipt_sha256"], "FIXED_RIDGE_RECEIPT_CHANGED")
        receipt = read(receipt_path)
        need(receipt["status"] == "COMPLETE" and receipt["task"] == task and receipt["lock_sha256"] == lock["parent_lock_sha256"], "FIXED_RIDGE_IDENTITY_CHANGED")
        independent.assert_same(receipt["source_validation"], value["source_validation"])
    upstream = root.parent / "_hcld_observation_dynamics_worktree"
    paths = {"execution_lock": upstream / "configs/HCLD_EXECUTION_LOCK.json",
             "private_original_data_contract": upstream / "report/hcld_v1/DATA_CONTRACT.json",
             "public_data_contract": upstream / "report/hcld_v1/DATA_CONTRACT.PUBLIC.json",
             "prefix_acceptance": upstream / "report/hcld_v1/P0_PREFIX_CHECKS.json",
             "point_provenance": upstream / "dataset/hcld_causal_v1/PROVENANCE_MANIFEST.json",
             "source_transform": upstream / "scripts/hcld_data.py", "source_preparation": upstream / "scripts/prepare_hcld.py"}
    for name, expected in lock["upstream_binding_sha256"].items():
        need(name in paths and sha(paths[name]) == expected, "UPSTREAM_C_PROVENANCE_CHANGED")
        bound[f"upstream/{name}"] = expected
    return lock, lock_sha, bound


def completion_gate(public, private, lock, lock_sha):
    """All 32 COMPLETE/DONE identities and all artifact hashes BEFORE packs."""
    completion_path = public / "SOURCE_COMPLETION.json"
    completion = read(completion_path)
    need(completion["status"] == "COMPLETE" and completion["lock_sha256"] == lock_sha,
         "ALL_32_SOURCE_COMPLETION_REQUIRED")
    need(completion["counts"] == {"complete": 32, "failed": 0, "partial": 0, "not_started": 0}, "INCOMPLETE_OR_FAILED_SOURCE_MATRIX")
    need(completion["formal_fit_attempts"] == 32 and completion["automatic_retries"] == 0, "EXTRA_FORMAL_ATTEMPTS")
    need(set(completion["source_receipt_sha256"]) == {u["unit_id"] for u in lock["units"]}, "COMPLETION_RECEIPT_SET_CHANGED")
    receipts, hashes = {}, {"SOURCE_COMPLETION.json": sha(completion_path)}
    for unit in lock["units"]:
        uid = unit["unit_id"]
        path = public / uid / "source_receipt.json"
        need(sha(path) == completion["source_receipt_sha256"][uid], "SOURCE_RECEIPT_HASH_CHANGED")
        rc = read(path)
        need(rc["status"] == "COMPLETE" and rc["unit"] == unit and rc["lock_sha256"] == lock_sha, "PARTIAL_OR_STALE_SOURCE_UNIT")
        need(rc["inner_evaluations"] == rc["outer_evaluations"] == 0, "FORBIDDEN_EVALUATION")
        directory = private / "runs" / uid
        artifacts = rc["private_artifact_sha256"]
        need(REQUIRED.issubset(artifacts), "MISSING_REQUIRED_TRAINING_ARTIFACTS")
        for name, expected in artifacts.items():
            need(Path(name).name == name and sha(_safe(directory, name)) == expected, "PRIVATE_ARTIFACT_CHANGED")
            hashes[f"private/{uid}/{name}"] = expected
        done = read(directory / "DONE.json")
        need(done["status"] == "COMPLETE" and done["unit"] == unit and done["lock_sha256"] == lock_sha, "UNIT_DONE_CHANGED")
        independent.assert_same(done["attempt"], rc["attempt"])
        need(rc["attempt"]["unit_attempts"] == rc["attempt"]["formal_fit_attempts"] == rc["attempt"]["completed_formal_fits"] == 1,
             "UNIT_ATTEMPT_COUNT_CHANGED")
        need(all(rc["attempt"][key] == 0 for key in ("debug_optimizer_updates", "synthetic_optimizer_updates", "automatic_retries")), "EXTRA_OPTIMIZATION_OR_RETRY")
        execution_path = public / uid / "execution_receipt.json"
        need(sha(execution_path) == rc["execution_receipt_sha256"], "EXECUTION_RECEIPT_CHANGED")
        execution = read(execution_path)
        need(execution["status"] == "COMPLETE" and execution["unit"] == unit and execution["lock_sha256"] == lock_sha, "EXECUTION_IDENTITY_CHANGED")
        independent.assert_same(execution["attempt"], rc["attempt"])
        hashes[f"public/{uid}/source_receipt.json"] = sha(path)
        hashes[f"public/{uid}/execution_receipt.json"] = sha(execution_path)
        receipts[uid] = rc
    return receipts, hashes, completion


def _tables(records, result):
    summary, task_seed, domain_rows = [], [], []
    for group, horizons in result["models"].items():
        for horizon, values in horizons.items():
            summary.append({"group": group, "horizon": horizon, **values})
    for record in records:
        for horizon, value in record["summary"].items():
            task_seed.append({"task": record["task"], "seed": record["seed"], "group": record["group"], "horizon": horizon,
                              **{k: v for k, v in value.items() if k != "by_domain"}})
            for domain, numbers in value["by_domain"].items():
                domain_rows.append({"task": record["task"], "seed": record["seed"], "group": record["group"],
                                    "horizon": horizon, "domain": domain, **numbers})
    return summary, task_seed, domain_rows


def render_report(result, accounting):
    gate = result["gate"]
    lines = ["# C-v1 RAW条件增量：统一source资格结果", "",
             f"**{gate['status']}**。完成32次正式source训练，失败0、未启动0；本次汇总新增拟合/模型调用/优化更新均0。",
             f"已登记正式优化更新{accounting['optimizer_updates']}次；本阶段新增inner/outer评估及数组读取0。全部32完成及制品哈希核验后统一比较。",
             "本次立项读过旧HCLD已暴露inner聚合报告；历史开发暴露不消除。", "",
             "目标是提供记录容量代理，不是统一标准RPT SOH或不可逆健康真值。所有source-validation均有历史开发及选模暴露。", "",
             "|信息组|全程MAE（容量比例）|RMSE（容量比例）|MAPE（%）|", "|---|---:|---:|---:|"]
    for group in GROUPS:
        v = result["models"][group]["full"]
        lines.append(f"|{group}|{v['mae']:.9f}|{v['rmse']:.9f}|{v['mape']:.6f}|")
    lines += ["", "四项事前比较均保留，收益为control−candidate；种子先在同电池风险内平均，域及任务等权，不将重复任务/种子冒充独立电池。", ""]
    for key, value in result["comparisons"].items():
        gain = value["overall"]["full"]["gain_mae"]
        relative = value["overall"]["full"]["relative_mae_gain"]
        fraction = value["battery_improvement_fraction_domain_task_equal"]
        lines.append(f"- {key}：MAE收益{gain:.9f}；相对收益{relative if relative is not None else '无定义'}；同电池种子平均后等域/任务改善比例{fraction}。")
    failed = [key for key, passed in gate["checks"].items() if not passed]
    lines += ["", "未通过项目：" + ("、".join(failed) if failed else "无；仅通过本次资源资格门槛。"), "",
              f"固定旧H-Ridge的等任务MAE为{gate['locked_H_Ridge_overall_mae']:.9f}，仅按执行前选中身份复用，新增Ridge拟合0。", "",
              "支持及反例见完整task/seed/domain/window表；τ为记录偏移99+τ。近端为[100,150)。窗口分解沿用全程bias并保留交叉项，不能把窗口残余都叫独立形状误差。", "",
              "优势：同C监督、强H及静态参考控制、统一MAE选模和预算、完整制品及独立保存预测公式复算。", "",
              "局限：M不是完整缺失模式；RAW可编码协议/域线索；派生归一化、常数列筛除、宽度和优化条件仍不同。未排除纯参数化或优化解释，不证明LLI/LAM、物理因果、跨体系泛化或架构新颖性。", "",
              "负结果只限制当前摘要、函数类和预算，不证明完整RAW无信息。即便资格阳性，也仅列为后续候选，不能据此声称先进状态模型必要或CCF B/A达标。旧observer/HCLD STOP不改，不自动追加实验。", "",
              "复算标签来自既有保存source-validation pack，不是独立原标签生成；checkpoint只核不透明哈希及既有恢复回执，本次无新模型重放。最终发布由root另行完成。", ""]
    return "\n".join(lines)


def finalize(root=ROOT):
    root = Path(root).resolve()
    public, private, report = (root / name / NAME for name in (
        "results/autonomous_research_20261020", ".cache/autonomous_research_20261020", "report/autonomous_research_20261020"))
    lock, lock_sha, source_hashes = verify_contract(root)
    receipts, hashes, completion = completion_gate(public, private, lock, lock_sha)
    # The following explicit scaler/data checks are opaque; no scaler values or
    # derived training features/targets are decoded by this finalizer.
    manifests = {x["task"]: x for x in lock["input_manifest"]}
    need(set(manifests) == set(TASKS), "FOUR_INPUT_MANIFESTS_REQUIRED")
    for task, value in manifests.items():
        directory = private / "data" / task
        for name, key in (("derived_scaler.npz", "derived_scaler_sha256"), ("original_C_scaler.json", "original_C_scaler_sha256")):
            need(sha(directory / name) == value[key], "DERIVED_OR_ORIGINAL_SCALER_COPY_CHANGED")
            hashes[f"private/data/{task}/{name}"] = value[key]
        for role in ("train", "val"):
            need(sha(directory / f"{role}.npz") == value["roles"][role]["sha256"], "DERIVED_SOURCE_MATRIX_CHANGED")
            hashes[f"private/data/{task}/{role}.npz"] = value["roles"][role]["sha256"]
    destination = private / "finalization"
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "CLAIM.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump({"lock_sha256": lock_sha, "scope": "completed_32_saved_prediction_recomputation"}, stream)
        stream.write("\n")
    try:
        records, cohort_ids, histories, ledgers, heads = [], {}, {}, [], {}
        identity_error = interpolation_error = 0.
        for unit in lock["units"]:
            uid, task = unit["unit_id"], unit["task"]
            directory, receipt = private / "runs" / uid, receipts[uid]
            with np.load(directory / "validation_predictions_labels_masks.npz", allow_pickle=False) as saved:
                values = {key: saved[key].copy() for key in saved.files}
            interpolation_error = max(interpolation_error, independent.verify_prediction_archive(values, lock["query_positions"], manifests[task]["roles"]["val"]["count"]))
            cohort = independent.cohort_hash(values)
            need(task not in cohort_ids or cohort_ids[task] == cohort, "GROUP_OR_SEED_LABEL_ID_ANCHOR_OR_SUPPORT_CHANGED")
            cohort_ids[task] = cohort
            summary, cells, valid, discrepancy = independent.independent_metrics(values)
            identity_error = max(identity_error, discrepancy)
            stored = read(directory / "validation_metrics.json")
            independent.assert_same(summary, stored["summary"])
            independent.assert_same(cells, stored["cells"])
            independent.assert_same(summary, receipt["source_validation"])
            history = read(directory / "history.json")
            independent.assert_same(history["attempt"], receipt["attempt"])
            private_ledger = read(directory / "ledger.json")
            need(private_ledger["phase"] == "COMPLETE", "PRIVATE_EXECUTION_NOT_COMPLETE")
            independent.assert_same({key: private_ledger[key] for key in receipt["attempt"]}, receipt["attempt"])
            ledger = independent.check_neural_ledger(receipt, history["epochs"], receipt["attempt"], manifests[task]["roles"]["train"]["count"])
            ledgers.append(ledger)
            histories[(task, unit["seed"], unit["group"])] = history["epochs"]
            orders = read(directory / "orders.json")
            need(len(orders) == len(history["epochs"]), "ORDER_EPOCH_COUNT_CHANGED")
            need([x["epoch"] for x in orders] == list(range(1, len(orders) + 1)), "ORDER_SEQUENCE_CHANGED")
            need(all(a["shuffle_order_sha256"] == b["shuffle_order_sha256"] for a, b in zip(orders, history["epochs"])), "HISTORY_ORDER_HASH_CHANGED")
            initial = lock["initialization"][task][unit["group"]][str(unit["seed"])]
            need(receipt["initial_state_sha256"] == initial["state_sha256"] and receipt["trainable_parameters"] == initial["parameters"]
                 and receipt["input_dim"] == initial["input_dim"] and receipt["common_head_initial_sha256"] == initial["head_sha256"], "INITIALIZATION_OR_PARAMETERS_CHANGED")
            heads.setdefault((task, unit["seed"]), set()).add(receipt["common_head_initial_sha256"])
            replay = read(directory / "replay.json")
            need(replay["status"] == "PASS" and replay["query_exact"] and replay["dense_exact"] and replay["mask_exact"]
                 and replay["max_query_absolute_difference"] == replay["max_dense_absolute_difference"] == 0., "EXISTING_RESTORE_NOT_PASS")
            need(replay["selected_state_sha256"] == receipt["selected_state_sha256"], "RESTORE_STATE_IDENTITY_CHANGED")
            records.append({**unit, "summary": summary, "cells": cells})
            del values, valid
        common_epochs = 0
        for task in TASKS:
            for seed in SEEDS:
                group = [histories[(task, seed, name)] for name in GROUPS]
                shared = min(map(len, group))
                for epoch in range(shared):
                    need(len({h[epoch]["shuffle_order_sha256"] for h in group}) == 1
                         and len({h[epoch]["train_query_labels"] for h in group}) == 1, "FOUR_GROUP_COMMON_ORDER_OR_QUERY_SUPPORT_CHANGED")
                need(len(heads[(task, seed)]) == 1, "COMMON_HEAD_INITIALIZATION_DIFFERS")
                common_epochs += shared
        result = analyze(records, lock["reused_ridge"])
        accounting = {"formal_fits_complete": 32, "formal_fit_attempts": 32, "failed_formal_fits": 0,
                      "not_started_formal_fits": 0, "automatic_retries": 0,
                      "optimizer_updates": sum(x["optimizer_updates"] for x in ledgers),
                      "formal_epochs": sum(x["completed_epochs"] for x in ledgers),
                      "new_finalizer_fits": 0, "new_finalizer_forwards": 0, "new_finalizer_optimizer_updates": 0,
                      "reused_Ridge_task_references": 4, "new_Ridge_fits": 0, "inner_evaluations": 0, "outer_evaluations": 0}
        need(accounting["optimizer_updates"] == completion["optimizer_updates"], "COMPLETION_UPDATE_TOTAL_CHANGED")
        result.update(status="COMPLETE_SOURCE_INFORMATION_QUALIFICATION", lock_sha256=lock_sha, accounting=accounting,
                      scientific_scope="historically_exposed_source_validation; operational_capacity_proxy; no_new_model_contribution")
        jwrite(destination / "RECOMPUTED_CELLS.json", [{**{k: r[k] for k in ("unit_id", "task", "group", "seed")}, "cells": r["cells"]} for r in records])
        private_details_sha = sha(destination / "RECOMPUTED_CELLS.json")
        summary, task_seed, domain_rows = _tables(records, result)
        for name, rows in (("SUMMARY.csv", summary), ("BY_TASK_SEED.csv", task_seed), ("BY_DOMAIN.csv", domain_rows)):
            independent.csvwrite(public / name, rows)
        jwrite(public / "RESULTS.json", result)
        jwrite(public / "COMPARISONS.json", result["comparisons"])
        jwrite(public / "GATE_DECISION.json", {"lock_sha256": lock_sha, **result["gate"]})
        report.mkdir(parents=True, exist_ok=True)
        (report / "RESULTS_REPORT.md").write_bytes(render_report(result, accounting).encode("utf-8"))
        evidence = {"status": "PASS", "completed_units_verified": 32, "prediction_pack_decodes": 32,
                    "registered_saved_metrics_comparisons_pass": True, "exact_task_cohort_support_checks": 4,
                    "cell_window_rows_compared": sum(len(record["cells"]) for record in records),
                    "same_seed_common_head_checks": 8, "common_shuffle_epochs": common_epochs,
                    "maximum_MSE_identity_difference": identity_error, "maximum_dense_interpolation_difference": interpolation_error,
                    "metric_absolute_tolerance": 1e-11, "metric_relative_tolerance": 2e-10,
                    "derived_and_original_scaler_opaque_hash_checks": 8,
                    "checkpoint_deserializations": 0, "new_model_replays": 0, "new_fits": 0, "new_forwards": 0,
                    "inner_outer_array_decodes": 0, "raw_or_original_corpus_array_decodes": 0,
                    "label_source": "saved_source_validation_prediction_pack; not_independent_label_regeneration",
                    "locked_code_bindings": source_hashes, "lock_sha256": lock_sha,
                    "finalizer_sha256": sha(Path(__file__)), "independent_helper_sha256": sha(Path(independent.__file__)),
                    "private_recomputed_cells_sha256": private_details_sha,
                    "verified_input_set_sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()}
        jwrite(destination / "VERIFIED_INPUT_HASHES.json", hashes)
        jwrite(public / "INDEPENDENT_RECOMPUTATION.json", evidence)
        outputs = {p.name: sha(p) for p in public.iterdir() if p.is_file() and p.name in {
            "RESULTS.json", "COMPARISONS.json", "GATE_DECISION.json", "SUMMARY.csv", "BY_TASK_SEED.csv", "BY_DOMAIN.csv", "INDEPENDENT_RECOMPUTATION.json"}}
        outputs["report/RESULTS_REPORT.md"] = sha(report / "RESULTS_REPORT.md")
        done = {"status": "COMPLETE", "lock_sha256": lock_sha, "gate_status": result["gate"]["status"],
                "output_sha256": outputs, "new_fits": 0, "new_forwards": 0, "remote_publication_verified": False}
        jwrite(destination / "DONE.json", done)
        jwrite(public / "FINALIZATION_DONE.json", done)
        return done
    except BaseException as error:
        jwrite(destination / "FAILURE.json", {"status": "FAILED", "error_type": type(error).__name__,
                                             "reason": str(error), "lock_sha256": lock_sha, "new_fits": 0})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("finalize",))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(finalize(args.root), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

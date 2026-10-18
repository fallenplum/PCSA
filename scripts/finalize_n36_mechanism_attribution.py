"""Read-only prediction recomputation after the complete frozen 32-unit matrix.

No training, checkpoint selection, model forward, cohort change, confidence
interval, or additional seed is performed here. Dense arrays and battery IDs
remain private. Public outputs contain paired aggregate statistics only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("R0", "R1", "R2", "R3")
SEEDS = (42, 3407)
COMPARISONS = (("R1", "R0"), ("R3", "R1"), ("R3", "R2"), ("R2", "R1"))
TAUS = (50, 100, 200, 400)
WINDOWS = ((100, 150), (100, 200), (100, 300), (100, 500), (500, 5000))
PAIRED_METRICS = ("mape_percent", "mae", "rmse") + tuple(f"tau{t}_mape_percent" for t in TAUS) + tuple(
    f"window_{a}_{b}_mape_percent" for a, b in WINDOWS)
MAPE_ATOL_PP = 1e-4
SOH_ATOL = 1e-6


def finite_mean(values):
    values = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(values)) if values else float("nan")


def independent_rows(prediction, target, mask, battery_id, dataset):
    """Independent float64 implementation of the frozen original metrics."""
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    mask = np.asarray(mask)
    if prediction.shape != target.shape or mask.shape != target.shape or target.ndim != 2:
        raise RuntimeError("PREDICTION_TARGET_MASK_SHAPE_MISMATCH")
    if prediction.shape[0] != len(battery_id) or len(dataset) != len(battery_id):
        raise RuntimeError("PREDICTION_METADATA_LENGTH_MISMATCH")
    if not np.all((mask == 0) | (mask == 1)):
        raise RuntimeError("NON_BINARY_SAVED_SCORING_MASK")
    if np.any(mask[:, :100]):
        raise RuntimeError("HISTORY_ENTERED_FUTURE_SCORE")
    if not np.isfinite(prediction).all():
        raise RuntimeError("NONFINITE_SAVED_PREDICTION")
    real_target = target * 0.2 + 0.8
    if not np.isfinite(real_target[mask.astype(bool)]).all():
        raise RuntimeError("NONFINITE_SUPPORTED_TARGET")
    valid = mask.astype(bool) & (real_target > 0.01)
    error = (prediction - target) * 0.2
    rows = []
    for index, (bid, domain) in enumerate(zip(battery_id, dataset)):
        selected = valid[index]
        if not selected.any():
            continue
        abs_error = np.abs(error[index, selected])
        row = {"battery_id": str(bid), "dataset": str(domain),
               "valid_points": int(selected.sum()),
               "mape_percent": float(np.mean(abs_error / np.maximum(real_target[index, selected], 0.01)) * 100),
               "mae": float(abs_error.mean()),
               "rmse": float(np.sqrt(np.mean(error[index, selected] ** 2))),
               "bias_encoded": float(np.mean(prediction[index, selected] - target[index, selected]))}
        for tau in TAUS:
            position = 99 + tau
            supported = position < target.shape[1] and bool(valid[index, position])
            row[f"tau{tau}_mape_percent"] = float(abs(error[index, position]) / max(real_target[index, position], 0.01) * 100) if supported else float("nan")
            row[f"tau{tau}_valid"] = int(supported)
        for left, right in WINDOWS:
            supported = valid[index, left:right]
            key = f"window_{left}_{right}"
            row[f"{key}_valid_points"] = int(supported.sum())
            row[f"{key}_mape_percent"] = float(np.mean(np.abs(error[index, left:right][supported]) /
                                                          np.maximum(real_target[index, left:right][supported], 0.01)) * 100) if supported.any() else float("nan")
        rows.append(row)
    if not rows:
        raise RuntimeError("NO_SUPPORTED_FUTURE_BATTERIES")
    return rows


def independent_summary(rows):
    if not rows:
        raise RuntimeError("EMPTY_METRIC_ROWS")
    domains = sorted({r["dataset"] for r in rows})
    result = {"battery_count": len(rows), "dataset_count": len(domains),
              "dataset_macro_mape_percent": finite_mean(finite_mean(r["mape_percent"] for r in rows if r["dataset"] == d) for d in domains),
              "battery_macro_mape_percent": finite_mean(r["mape_percent"] for r in rows),
              "mae": finite_mean(r["mae"] for r in rows), "rmse": finite_mean(r["rmse"] for r in rows),
              "signed_bias_encoded": finite_mean(r["bias_encoded"] for r in rows)}
    for tau in TAUS:
        key = f"tau{tau}_mape_percent"
        values = [r[key] for r in rows if math.isfinite(r[key])]
        result[key] = finite_mean(values)
        result[f"tau{tau}_valid_battery_count"] = len(values)
    for left, right in WINDOWS:
        key = f"window_{left}_{right}"
        values = [r[f"{key}_mape_percent"] for r in rows if math.isfinite(r[f"{key}_mape_percent"])]
        result[f"{key}_mape_percent"] = finite_mean(values)
        result[f"{key}_valid_battery_count"] = len(values)
        result[f"{key}_valid_points"] = int(sum(r[f"{key}_valid_points"] for r in rows))
    return result


def assert_summary(actual, recorded):
    """Check every original summary field, including support and NaN absence."""
    maxima = {"mape_max_absolute_difference_pp": 0.0, "soh_metric_max_absolute_difference": 0.0}
    for name, value in actual.items():
        if name not in recorded:
            raise RuntimeError(f"RECEIPT_METRIC_MISSING:{name}")
        given = recorded[name]
        if isinstance(value, int):
            if given != value:
                raise RuntimeError(f"RECEIPT_SUPPORT_MISMATCH:{name}")
            continue
        if not math.isfinite(float(value)):
            if given is not None and math.isfinite(float(given)):
                raise RuntimeError(f"RECEIPT_MISSING_SUPPORT_MISMATCH:{name}")
            continue
        if given is None or not math.isfinite(float(given)):
            raise RuntimeError(f"NONFINITE_RECORDED_METRIC:{name}")
        difference = abs(float(given) - float(value))
        mape = "mape_percent" in name
        tolerance = MAPE_ATOL_PP if mape else SOH_ATOL
        maxima["mape_max_absolute_difference_pp" if mape else "soh_metric_max_absolute_difference"] = max(
            maxima["mape_max_absolute_difference_pp" if mape else "soh_metric_max_absolute_difference"], difference)
        if difference > tolerance:
            raise RuntimeError(f"INDEPENDENT_METRIC_RECOMPUTATION_FAILED:{name}")
    return maxima


def cohort_hash(target, mask, battery_id, dataset):
    keys = [(str(d), str(b)) for d, b in zip(dataset, battery_id)]
    if len(set(keys)) != len(keys):
        raise RuntimeError("DUPLICATE_SAVED_DOMAIN_BATTERY_KEY")
    order = sorted(range(len(keys)), key=keys.__getitem__)
    digest = hashlib.sha256()
    digest.update(json.dumps([keys[i] for i in order], ensure_ascii=False, separators=(",", ":")).encode())
    for array in (np.asarray(target)[order], np.asarray(mask, dtype=bool)[order]):
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def csvwrite(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in r.items()} for r in rows)


def verify_training_orders(api, units, source_receipts):
    groups = {}
    for unit, receipt in zip(units, source_receipts):
        path = api.private_run(unit) / "training_order_hashes.csv"
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != receipt["epochs_ran"] or not rows:
            raise RuntimeError("TRAINING_ORDER_EPOCH_COUNT_MISMATCH")
        if [int(r["epoch"]) for r in rows] != list(range(1, len(rows) + 1)):
            raise RuntimeError("TRAINING_ORDER_EPOCH_SEQUENCE_INVALID")
        if any(int(r["sample_count"]) != receipt["train_count"] for r in rows):
            raise RuntimeError("TRAINING_ORDER_SAMPLE_COUNT_MISMATCH")
        key = (api.taskname(unit["task"]), int(unit["seed"]))
        groups.setdefault(key, {})[unit["arm"]] = rows
    evidence = []
    for (task, seed), arms in sorted(groups.items()):
        if set(arms) != set(ARMS):
            raise RuntimeError("MISSING_ARM_IN_TRAINING_ORDER_CHECK")
        common = min(len(v) for v in arms.values())
        prefix = [[r["source_order_sha256"] for r in arms[arm][:common]] for arm in ARMS]
        if any(v != prefix[0] for v in prefix[1:]):
            raise RuntimeError("CROSS_ARM_TRAINING_ORDER_PREFIX_MISMATCH")
        evidence.append({"task": task, "seed": seed, "common_epochs_checked": common,
                         "epochs_by_arm": {a: len(v) for a, v in arms.items()},
                         "prefix_sha256": hashlib.sha256("\n".join(prefix[0]).encode()).hexdigest(),
                         "passed": True})
    return evidence


def gain_stats(values):
    values = [float(v) for v in values if math.isfinite(float(v))]
    return {"paired_battery_count": len(values), "improved_batteries": sum(v > 0 for v in values),
            "worsened_batteries": sum(v < 0 for v in values), "tied_batteries": sum(v == 0 for v in values),
            "improved_fraction": float(np.mean(np.asarray(values) > 0)) if values else None,
            "mean_gain": finite_mean(values), "median_gain": float(np.median(values)) if values else float("nan")}


def paired_battery_summaries(inner_rows):
    """Two seeds are repeated measurements; cross-seed pairing is by battery."""
    public, private = [], []
    domains = sorted({r["dataset"] for rows in inner_rows.values() for r in rows})
    for candidate, control in COMPARISONS:
        differences = {}
        for seed in SEEDS:
            crows = {(r["dataset"], r["battery_id"]): r for r in inner_rows[(candidate, seed)]}
            brows = {(r["dataset"], r["battery_id"]): r for r in inner_rows[(control, seed)]}
            if crows.keys() != brows.keys():
                raise RuntimeError("UNPAIRED_BATTERY_METRIC_SUPPORT")
            differences[seed] = {key: {metric: brows[key][metric] - crows[key][metric] for metric in PAIRED_METRICS}
                                 for key in brows}
            for (domain, bid), metrics in differences[seed].items():
                private.append({"candidate": candidate, "control": control, "seed": seed,
                                "dataset": domain, "battery_id": bid, **{f"gain_{k}": v for k, v in metrics.items()}})
        if differences[42].keys() != differences[3407].keys():
            raise RuntimeError("CROSS_SEED_BATTERY_SET_CHANGED")
        for seed_label, values in [(str(s), differences[s]) for s in SEEDS] + [
                ("mean_two_seeds_same_battery", {key: {m: (differences[42][key][m] + differences[3407][key][m]) / 2
                                                        for m in PAIRED_METRICS} for key in differences[42]})]:
            for domain in domains + ["ALL_FOUR_INNER_DOMAINS"]:
                selected = {k: v for k, v in values.items() if domain == "ALL_FOUR_INNER_DOMAINS" or k[0] == domain}
                for metric in PAIRED_METRICS:
                    public.append({"candidate": candidate, "control": control, "seed_pairing": seed_label,
                                   "domain": domain, "metric": metric,
                                   "unit": "percentage_points" if "mape" in metric else "real_SOH",
                                   **gain_stats(v[metric] for v in selected.values())})
    return public, private


def comparison_summary(domain_rows):
    comparisons = []
    for candidate, control in COMPARISONS:
        selected = [r for r in domain_rows if r["phase"] == "inner" and r["candidate"] == candidate and r["control"] == control]
        if len(selected) != 8:
            raise RuntimeError("PRIMARY_COMPARISON_REQUIRES_EIGHT_DOMAIN_SEED_PAIRS")
        domain_gains = {d: finite_mean(r["gain_mape_percent"] for r in selected if r["evaluated_domain"] == d)
                        for d in sorted({r["evaluated_domain"] for r in selected})}
        seed_gains = {str(s): finite_mean(r["gain_mape_percent"] for r in selected if r["seed"] == s) for s in SEEDS}
        positives = {d: max(v, 0.0) for d, v in domain_gains.items()}
        positive_mass = sum(positives.values())
        largest = max(positives, key=positives.get)
        metrics = {}
        for metric in PAIRED_METRICS:
            support_key = metric.replace("_mape_percent", "_valid_battery_count")
            metrics[metric] = {"mean_gain": finite_mean(r[f"gain_{metric}"] for r in selected),
                               "supported_domain_seed_pairs": sum(math.isfinite(r[f"gain_{metric}"]) for r in selected),
                               "paired_battery_seed_observations": sum(r.get(support_key, r["battery_count"])
                                                                         for r in selected if math.isfinite(r[f"gain_{metric}"]))}
        tau_conflicts = [t for t in TAUS if metrics["mape_percent"]["mean_gain"] > 0 and
                         math.isfinite(metrics[f"tau{t}_mape_percent"]["mean_gain"]) and metrics[f"tau{t}_mape_percent"]["mean_gain"] < 0]
        counterexamples = [{"domain": r["evaluated_domain"], "seed": r["seed"], "gain_pp": r["gain_mape_percent"]}
                           for r in selected if r["gain_mape_percent"] < 0]
        seed_metric = {str(s): {m: finite_mean(r[f"gain_{m}"] for r in selected if r["seed"] == s) for m in PAIRED_METRICS}
                       for s in SEEDS}
        supported_pattern = all(v > 0 for v in seed_gains.values()) and sum(v > 0 for v in domain_gains.values()) >= 3
        comparisons.append({"candidate": candidate, "control": control, "gain_definition": "control_minus_candidate",
                            "metrics": metrics, "domain_mean_gain_pp": domain_gains, "seed_mean_gain_pp": seed_gains,
                            "seed_metric_gains": seed_metric, "positive_domain_count": sum(v > 0 for v in domain_gains.values()),
                            "positive_domain_seed_pairs": sum(r["gain_mape_percent"] > 0 for r in selected),
                            "negative_domain_seed_pairs": counterexamples,
                            "largest_positive_contributor_domain": largest if positive_mass else None,
                            "largest_share_of_positive_domain_gain": positives[largest] / positive_mass if positive_mass else None,
                            "tau_conflicts_with_positive_primary": tau_conflicts,
                            "evidence_strength": "中：两种子与多数开发域方向一致；仅限既有加工数据" if supported_pattern else "低：种子或域间方向不一致，或未获收益",
                            "same_battery_pairing_required": True})
    return {"scope": "RETROSPECTIVE_EXISTING_L_ONLY", "primary": "equal_four_inner_domains_then_equal_two_seeds",
            "tau": "record offset, array index 99+tau", "confidence_intervals": "NOT_COMPUTED",
            "comparisons": comparisons}


def fmt(value):
    return "无支持" if value is None or not math.isfinite(float(value)) else f"{float(value):.6f}"


def read_correspondence(api, lock_sha):
    """Bind the optional frozen diagnostic aggregate, without new inference."""
    path = api.PUBLIC / "CORRESPONDENCE_DIAGNOSTIC.json"
    if not path.is_file():
        return {"status": "NOT_PRESENT_NOT_A_NEGATIVE_RESULT", "results": []}
    result = json.loads(path.read_text(encoding="utf-8"))
    if (result.get("status") != "COMPLETE" or result.get("scope") != "RETROSPECTIVE_EXISTING_L_ONLY" or
            result.get("lock_sha256") != lock_sha or result.get("optimizer_updates") != 0):
        raise RuntimeError("CORRESPONDENCE_DIAGNOSTIC_IDENTITY_MISMATCH")
    entries = result.get("results", [])
    for task in api.TASKS:
        rows = [r for r in entries if r.get("task") == task]
        if len(rows) == 1 and rows[0].get("status") == "NO_COMPATIBLE_DONOR":
            if rows[0]["diagnosable_count"] != 0:
                raise RuntimeError("NO_DONOR_STATUS_WITH_DIAGNOSABLE_ROWS")
        elif len(rows) != 2 or {r.get("seed") for r in rows} != set(SEEDS) or any(r.get("status") != "COMPLETE" for r in rows):
            raise RuntimeError("INCOMPLETE_REGISTERED_DIAGNOSTIC_TASK_SEEDS")
        for row in rows:
            n, success, failure = row["cohort_count"], row["diagnosable_count"], row["undiagnosable_count"]
            if n <= 0 or min(success, failure) < 0 or success + failure != n or abs(row["success_fraction"] - success / n) > 1e-12:
                raise RuntimeError("INVALID_DIAGNOSTIC_COVERAGE_ACCOUNTING")
            if row.get("status") == "COMPLETE":
                original, mismatched = row["original_same_subset"], row["mismatched_same_subset"]
                if original["battery_count"] != mismatched["battery_count"]:
                    raise RuntimeError("UNPAIRED_DIAGNOSTIC_SCORING_SUPPORT")
                delta = mismatched["dataset_macro_mape_percent"] - original["dataset_macro_mape_percent"]
                if abs(delta - row["mismatch_minus_original_mape_pp"]) > 1e-9:
                    raise RuntimeError("DIAGNOSTIC_RECORDED_DELTA_MISMATCH")
    if any(r.get("task") not in api.TASKS for r in entries):
        raise RuntimeError("UNREGISTERED_DIAGNOSTIC_TASK")
    return {**result, "aggregate_sha256": api.sha(path),
            "finalizer_verification_scope": "aggregate identity, coverage, paired counts and arithmetic; main prediction recomputation is separate"}


def report_text(arm_rows, comparisons, improvement_rows, counts, lock_sha, diagnostic=None):
    lines = ["# N36 既有加工数据上的匹配归因", "", "**本报告只解释冻结旧 L 加工数据上的回顾性预测差异。**",
             "上游前缀血缘限制仍存在；四臂共享风险不意味着风险必然抵消。本轮不能替代严格前缀合同下的第二步验证，也不支持电化学因果或独立泛化结论。", "",
             "## 实际执行与验收", "", f"正式训练完成 {counts['formal_complete']}、失败 {counts['formal_failed']}、未启动 {counts['formal_not_started']}；调试优化更新 {counts['debug_optimizer_updates']}。",
             "32 个 source-validation checkpoint 均先选定，再统一完成 32 次 inner 评估；无新增训练、outer 或第三种子。保存预测经独立 NumPy 复算、四臂及两种子队列/标签/mask一致性和共同 epoch 数据顺序验收。",
             f"执行锁 SHA256：`{lock_sha}`。历史 seed2024 未并入本轮统计。", "",
             "## 主结果", "", "MAPE 为百分数；MAE/RMSE 为真实 SOH 数值单位。先逐电池平均有效未来记录，再四个 inner 域和两种子等权；RMSE 先逐电池开根再平均。", "",
             "| 组别 | 全轨迹 MAPE (%) | MAE | RMSE |", "|---|---:|---:|---:|"]
    for row in arm_rows:
        if row["phase"] == "inner":
            lines.append(f"| {row['arm']} | {fmt(row['mape_percent'])} | {fmt(row['mae'])} | {fmt(row['rmse'])} |")
    meanings = {("R1", "R0"): "编码器参数化替换，不能称纯容量效应", ("R3", "R1"): "真实差分在 A2 架构中的数值输入增量",
                ("R3", "R2"): "自身差分相对绝对 RAW，仍含尺度与优化条件差异", ("R2", "R1"): "标准化绝对 RAW 数值信息增量"}
    lines.extend(["", "## 四项预先指定比较", "", "收益统一为对照减候选；正数表示候选误差更低。以下均保留反例，不进行置信区间或显著性筛选。"])
    for comp in comparisons["comparisons"]:
        candidate, control = comp["candidate"], comp["control"]
        improve = next(r for r in improvement_rows if r["candidate"] == candidate and r["control"] == control and
                       r["seed_pairing"] == "mean_two_seeds_same_battery" and r["domain"] == "ALL_FOUR_INNER_DOMAINS" and r["metric"] == "mape_percent")
        lines.extend(["", f"### {candidate} 对 {control}：{meanings[(candidate, control)]}", "",
                      f"全轨迹 MAPE 收益 **{fmt(comp['metrics']['mape_percent']['mean_gain'])} pp**；MAE 收益 {fmt(comp['metrics']['mae']['mean_gain'])}，RMSE 收益 {fmt(comp['metrics']['rmse']['mean_gain'])}。",
                      f"两个种子的等域收益：42={fmt(comp['seed_mean_gain_pp']['42'])} pp，3407={fmt(comp['seed_mean_gain_pp']['3407'])} pp；四域中 {comp['positive_domain_count']} 域平均改善，8 个域×种子配对中 {comp['positive_domain_seed_pairs']} 个改善。",
                      "各域两种子平均收益：" + "；".join(f"{d}={fmt(v)} pp" for d, v in comp["domain_mean_gain_pp"].items()) + "。",
                      f"先按同电池平均两种子配对差后，改善 {improve['improved_batteries']}/{improve['paired_battery_count']}，比例 {fmt(improve['improved_fraction'])}；未把重复种子当作独立电池。"])
        negative = comp["negative_domain_seed_pairs"]
        lines.append("反例：" + ("；".join(f"{r['domain']}/seed{r['seed']}={fmt(r['gain_pp'])} pp" for r in negative) if negative else "未发现全轨迹 MAPE 为负的域×种子配对；这不保证每个电池或距离改善") + "。")
        if comp["largest_share_of_positive_domain_gain"] is not None:
            lines.append(f"最大正向贡献域 {comp['largest_positive_contributor_domain']} 占所有正向域收益之和的 {comp['largest_share_of_positive_domain_gain'] * 100:.2f}%；该占比不把其他域退步隐藏在净均值里。")
        lines.append("固定记录偏移收益：" + "；".join(f"τ{t}={fmt(comp['metrics'][f'tau{t}_mape_percent']['mean_gain'])} pp（支持{comp['metrics'][f'tau{t}_mape_percent']['supported_domain_seed_pairs']}/8域种子对、{comp['metrics'][f'tau{t}_mape_percent']['paired_battery_seed_observations']}电池种子观测）" for t in TAUS) + "。")
        lines.append("总体改善但固定距离恶化：" + ("、".join(f"τ{t}" for t in comp["tau_conflicts_with_positive_primary"]) or "未观察到；无支持距离不计为改善") + "。")
        lines.append("证据强度：" + comp["evidence_strength"] + "。")
    by_pair = {(c["candidate"], c["control"]): c for c in comparisons["comparisons"]}
    required = [by_pair[("R3", "R1")], by_pair[("R3", "R2")]]
    consistent = all(all(v > 0 for v in c["seed_mean_gain_pp"].values()) and c["positive_domain_count"] >= 3 for c in required)
    consistently_bad = {f"{c['candidate']}/{c['control']}:{m}": all(c["seed_metric_gains"][str(s)][m] < 0 for s in SEEDS)
                        for c in required for m in ("mae", "window_100_150_mape_percent")}
    retained = consistent and not any(consistently_bad.values())
    lines.extend(["", "## 冻结 R3 的对应关系诊断", ""])
    if not diagnostic or diagnostic.get("status") != "COMPLETE":
        lines.append("当前未提供完成的对应关系诊断聚合文件，记为未完成，不记为零变化或 RAW 无信息。")
    else:
        seen = set()
        for row in diagnostic["results"]:
            label = f"outer_{row['task']['outer_fold']}/inner_{row['task']['inner_holdout']}"
            if label not in seen:
                lines.append(f"{label}：可诊断 {row['diagnosable_count']}/{row['cohort_count']}，成功比例 {row['success_fraction'] * 100:.2f}%；无兼容 donor {row['undiagnosable_count']}。")
                if row.get("status") == "COMPLETE":
                    lines.append(f"匹配距离均值 {fmt(row['distance_mean'])}、最大值 {fmt(row['distance_max'])}；donor减受体的前缀 anchor/OLS斜率/有效槽数平均绝对变化分别为 " +
                                 "、".join(fmt(v) for v in row["prefix_feature_change_mean_absolute"]) + "。")
                seen.add(label)
            if row.get("status") == "COMPLETE":
                original, mismatched = row["original_same_subset"], row["mismatched_same_subset"]
                lines.append(f"seed{row['seed']} 同诊断子集：原始 MAPE {fmt(original['dataset_macro_mape_percent'])}%、错配 {fmt(mismatched['dataset_macro_mape_percent'])}%，错配减原始 {fmt(row['mismatch_minus_original_mape_pp'])} pp；" +
                             f"MAE变化 {fmt(mismatched['mae'] - original['mae'])}、RMSE变化 {fmt(mismatched['rmse'] - original['rmse'])}，评分电池 {original['battery_count']}。")
                tau_lines = []
                for tau in TAUS:
                    before, after = original.get(f"tau{tau}_mape_percent"), mismatched.get(f"tau{tau}_mape_percent")
                    change = float(after) - float(before) if before is not None and after is not None else None
                    tau_lines.append(f"τ{tau}={fmt(change)} pp（支持{original[f'tau{tau}_valid_battery_count']}电池）")
                lines.append("该子集固定记录偏移的错配减原始：" + "；".join(tau_lines) + "。")
        lines.append("诊断聚合来自预登记冻结推理，非新增训练；主指标队列未变。覆盖率、距离和前缀分布变化限制其检验能力。错配敏感只能支持个体对应关系的预测价值；不敏感也不能直接断言 RAW 无信息。")
    lines.extend(["", "## 已排除与尚未排除的解释", "",
                  "R1/R2/R3 的结构、参数和初值完全一致，故其间的数值输入比较已控制编码器参数化；R1 对 R0 检验参数化替换，不是纯容量比较。零输入仍有可学习常数支路，未将其描述为没有参数。",
                  "尚未排除旧加工数据的未来依赖、绝对/差分的尺度与优化差异、开发域反复暴露以及两种子的有限优化变异。总体增益不等于每个电池改善。错配诊断只能支持个体对应关系的预测价值，不能替代重训消融或证明物理因果。", "",
                  "## 是否值得第二步与网络设计", ""])
    if retained:
        lines.append("自身差分相对零槽和绝对 RAW 在两种子、至少三个域方向有利，且 MAE 与原有近端窗口 [100,150) 未在两种子中一致恶化：可保留为进入严格前缀数据合同验证的机制候选。此资格仅限第一步证据，不等于真实预测已验证。")
    else:
        lines.append("自身差分尚未同时满足两种子、多数域以及 MAE/近端方向的预登记解释条件，不能作为稳定自相对机制晋级。保留域、种子和距离的正负结果；不能据此断言 RAW 不含信息。")
    if by_pair[("R1", "R0")]["metrics"]["mape_percent"]["mean_gain"] > 0 and by_pair[("R3", "R1")]["metrics"]["mape_percent"]["mean_gain"] <= 0:
        lines.append("R1 优于 R0 而 R3 未优于 R1：本轮优先解释为编码器参数化收益。")
    elif by_pair[("R3", "R1")]["metrics"]["mape_percent"]["mean_gain"] > 0 and by_pair[("R3", "R2")]["metrics"]["mape_percent"]["mean_gain"] <= 0:
        lines.append("R3 优于 R1 而未优于 R2：本轮仅支持 RAW 可能有数值增量，不能支持自身差分优于绝对表示。")
    lines.extend(["现在没有依据直接启动更高级网络。第二步如另行授权，应先在严格前缀可用的数据合同下重建同信息的四臂匹配基线，并检验本轮暴露的域集中、逐电池及近端/远端冲突；不能以更大 adapter 代替证据。", "",
                  "## 优势、风险与可写边界", "",
                  "优势：完整固定 32 次预算、独立源验证选权重、先训练后 inner 屏障、同初值输入对照、完整私有预测及独立复算。",
                  "风险：加工数据因果血缘未解决，四个开发域已反复暴露，两种子不构成独立泛化；缺失长距离只按真实支持报告。",
                  "可以写：限定于冻结旧 L 数据的编码器/绝对 RAW/自身差分匹配归因及其反例。不能写：新颖机制已验证、电化学因果、部署预测有效、共享风险自动抵消或独立外部泛化。实现与工件复核置信度高；跨数据合同机制迁移置信度低。", "",
                  "本轮报告不新增训练，也不自动启动第二步、outer、HCLD、Na/Zn、额外种子或下一轮结构。"])
    return "\n".join(lines) + "\n"


def finalize(lock_path=None):
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    import run_n36_mechanism_attribution as api
    lock, lock_sha = api.verify_lock(lock_path or api.LOCK)
    own_path = Path(__file__).resolve().relative_to(ROOT).as_posix()
    if lock.get("source_code_sha256", {}).get(own_path) != api.sha(Path(__file__)):
        raise RuntimeError("FINALIZER_NOT_FROZEN_BEFORE_TRAINING")
    if lock.get("debug_optimizer_updates") != 0:
        raise RuntimeError("DEBUG_ACCOUNTING_MUST_BE_EXPLICIT_ZERO_FOR_THIS_FROZEN_RUN")
    source = api.source_barrier(lock, lock_sha)
    inner = [api.checked_receipt(u, lock_sha, "inner") for u in lock["units"]]
    # All COMPLETE receipts and their private artifact hashes are verified
    # before the first prediction array is read for final interpretation.
    orders = verify_training_orders(api, lock["units"], source)
    cohort, per_unit, recomputation, domain_rows, inner_batteries = {}, {}, [], [], {}
    for unit, source_receipt, inner_receipt in zip(lock["units"], source, inner):
        for phase, folder, receipt, summary_key in (("source_validation", "source_validation", source_receipt, "source_validation"),
                                                    ("inner", "inner", inner_receipt, "inner")):
            path = api.private_run(unit) / folder / "predictions_labels_masks.npz"
            with np.load(path, allow_pickle=False) as pack:
                keys = ("prediction", "target", "mask", "battery_id", "dataset")
                if not set(keys).issubset(pack.files):
                    raise RuntimeError("MISSING_REQUIRED_PREDICTION_ARRAY")
                prediction, target, mask, ids, domains = (pack[k] for k in keys)
                fingerprint = cohort_hash(target, mask, ids, domains)
                group = (phase, api.taskname(unit["task"]))
                if group in cohort and cohort[group] != fingerprint:
                    raise RuntimeError("FOUR_ARM_OR_TWO_SEED_TARGET_MASK_COHORT_MISMATCH")
                cohort[group] = fingerprint
                rows = independent_rows(prediction, target, mask, ids, domains)
                stored_count = len(ids)
            overall = independent_summary(rows)
            discrepancy = assert_summary(overall, receipt[summary_key]["overall"])
            by_domain = receipt[summary_key]["by_domain"]
            if set(by_domain) != {r["dataset"] for r in rows}:
                raise RuntimeError("RECEIPT_DOMAIN_SUPPORT_CHANGED")
            for domain in sorted(by_domain):
                summary = independent_summary([r for r in rows if r["dataset"] == domain])
                difference = assert_summary(summary, by_domain[domain])
                discrepancy = {k: max(discrepancy[k], difference[k]) for k in discrepancy}
                domain_rows.append({"phase": phase, "arm": unit["arm"], "seed": int(unit["seed"]),
                                    "task": api.taskname(unit["task"]), **unit["task"], "evaluated_domain": domain,
                                    "mape_percent": summary["dataset_macro_mape_percent"], **summary})
            per_unit[(phase, unit["arm"], api.taskname(unit["task"]), int(unit["seed"]))] = rows
            if phase == "inner":
                if set(by_domain) != {unit["task"]["inner_holdout"]}:
                    raise RuntimeError("UNEXPECTED_INNER_DOMAIN")
                inner_batteries.setdefault((unit["arm"], int(unit["seed"])), []).extend(rows)
            recomputation.append({"unit_id": unit["unit_id"], "phase": phase, "prediction_artifact_sha256": api.sha(path),
                                  "cohort_target_mask_sha256": fingerprint, "saved_batteries": stored_count,
                                  "scored_batteries": len(rows), "zero_future_support_batteries": stored_count - len(rows),
                                  "valid_future_points": sum(r["valid_points"] for r in rows), "passed": True, **discrepancy})
    comparison_domain_rows = []
    for candidate, control in COMPARISONS:
        for row in [r for r in domain_rows if r["arm"] == candidate]:
            baseline = next(r for r in domain_rows if r["phase"] == row["phase"] and r["arm"] == control and
                            r["task"] == row["task"] and r["seed"] == row["seed"] and r["evaluated_domain"] == row["evaluated_domain"])
            out = {k: row[k] for k in ("phase", "seed", "task", "outer_fold", "inner_holdout", "evaluated_domain")}
            out.update(candidate=candidate, control=control, battery_count=row["battery_count"])
            if row["battery_count"] != baseline["battery_count"]:
                raise RuntimeError("DOMAIN_BATTERY_SUPPORT_MISMATCH")
            for metric in PAIRED_METRICS:
                out[f"candidate_{metric}"] = row[metric]
                out[f"control_{metric}"] = baseline[metric]
                out[f"gain_{metric}"] = baseline[metric] - row[metric]
                support_key = metric.replace("_mape_percent", "_valid_battery_count")
                if metric.endswith("_mape_percent") and metric != "mape_percent" and support_key in row:
                    if row[support_key] != baseline[support_key]:
                        raise RuntimeError("PAIRED_HORIZON_SUPPORT_MISMATCH")
                    out[support_key] = row[support_key]
            comparison_domain_rows.append(out)
    arm_overall = []
    for phase in ("source_validation", "inner"):
        for arm in ARMS:
            selected = [r for r in domain_rows if r["phase"] == phase and r["arm"] == arm]
            if phase == "inner" and len(selected) != 8:
                raise RuntimeError("PRIMARY_ARM_REQUIRES_EIGHT_DOMAIN_SEED_PAIRS")
            # Source validation first averages its domains within each frozen
            # task, then the four tasks and two seeds; it is supplementary.
            grouped = {}
            for r in selected:
                grouped.setdefault((r["task"], r["seed"]), []).append(r)
            means = {m: finite_mean(finite_mean(r[m] for r in group) for group in grouped.values()) for m in PAIRED_METRICS}
            support = {}
            for metric in PAIRED_METRICS:
                if "_mape_percent" not in metric:
                    continue
                key = metric.replace("_mape_percent", "_valid_battery_count")
                support[metric.replace("_mape_percent", "_supported_domain_seed_pairs")] = sum(math.isfinite(r[metric]) for r in selected)
                support[metric.replace("_mape_percent", "_battery_seed_observations")] = sum(r[key] for r in selected)
            arm_overall.append({"phase": phase, "arm": arm,
                                "aggregation": "equal_four_inner_domains_and_two_seeds" if phase == "inner" else "equal_source_domains_within_task_then_equal_task_seed",
                                "task_seed_pairs": len(grouped), "domain_seed_pairs": len(selected),
                                "battery_seed_observations": sum(r["battery_count"] for r in selected), **means, **support})
    comparisons = comparison_summary(comparison_domain_rows)
    improvement, private_pairs = paired_battery_summaries(inner_batteries)
    diagnostic = read_correspondence(api, lock_sha)
    counts = {"formal_complete": len(source), "formal_failed": 0, "formal_not_started": 0,
              "inner_assessments_complete": len(inner), "debug_optimizer_updates": lock["debug_optimizer_updates"],
              "formal_optimizer_updates": sum(int(r["optimizer_updates"]) for r in source), "outer_assessments": 0}
    if counts["formal_complete"] != 32 or counts["inner_assessments_complete"] != 32:
        raise RuntimeError("COMPLETE_32_BY_2_RECEIPT_BARRIER_FAILED")
    public = api.PUBLIC
    csvwrite(public / "ARM_DOMAIN_SEED_METRICS.csv", domain_rows)
    csvwrite(public / "ARM_OVERALL_METRICS.csv", arm_overall)
    csvwrite(public / "FOUR_COMPARISONS_DOMAIN_SEED.csv", comparison_domain_rows)
    csvwrite(public / "PER_BATTERY_IMPROVEMENT_SUMMARY.csv", improvement)
    csvwrite(api.PRIVATE / "finalization/PER_BATTERY_PAIRED_METRICS.csv", private_pairs)
    api.jwrite(public / "FOUR_COMPARISONS_OVERALL.json", comparisons)
    report = api.ROOT / "report/n36_mechanism_attribution/RETROSPECTIVE_REPORT.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(report_text(arm_overall, comparisons, improvement, counts, lock_sha, diagnostic), encoding="utf-8", newline="\n")
    evidence = {"status": "PASS_COMPLETE_32_RETROSPECTIVE", "scope": "RETROSPECTIVE_EXISTING_L_ONLY",
                "lock_sha256": lock_sha, "counts": counts, "independent_backend": "NumPy_float64",
                "mape_tolerance_pp": MAPE_ATOL_PP, "real_soh_metric_tolerance": SOH_ATOL,
                "future_score_mask": "saved_mask AND decoded_target>0.01; prefix indices0:100 excluded",
                "primary": "per_battery_full_future_MAPE_then_equal_four_inner_domains_then_equal_two_seeds",
                "rmse": "square_root_within_battery_then_average; not pooled_point_RMSE",
                "training_order_prefix_checks": orders, "unit_recomputations": recomputation,
                "cross_seed_battery_pairing": "average_seed42_and_seed3407_gain_within_same_domain_battery_before_fraction",
                "confidence_intervals": "NOT_COMPUTED", "new_training_or_inference": False,
                "private_ids_or_labels_published": False, "strict_prefix_deployment_validity_established": False,
                "shared_risk_cancels": "NOT_ASSUMED",
                "correspondence_diagnostic": {"status": diagnostic["status"],
                    "aggregate_sha256": diagnostic.get("aggregate_sha256"),
                    "verification_scope": diagnostic.get("finalizer_verification_scope", "not present")},
                "public_artifact_sha256": {p.name: api.sha(p) for p in (
                    public / "ARM_DOMAIN_SEED_METRICS.csv", public / "ARM_OVERALL_METRICS.csv",
                    public / "FOUR_COMPARISONS_DOMAIN_SEED.csv", public / "PER_BATTERY_IMPROVEMENT_SUMMARY.csv",
                    public / "FOUR_COMPARISONS_OVERALL.json", report)}}
    api.jwrite(public / "RECOMPUTATION.json", evidence)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path)
    args = parser.parse_args()
    result = finalize(args.lock)
    print(json.dumps({"status": result["status"], "counts": result["counts"]}), flush=True)


if __name__ == "__main__":
    main()

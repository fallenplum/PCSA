"""Independently recompute saved A/R1/R2/R3 predictions, without model forward."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from finalize_n36_mechanism_attribution import (  # noqa: E402
    TAUS, WINDOWS, independent_rows, independent_summary, assert_summary,
    cohort_hash, finite_mean, csvwrite, gain_stats, fmt,
)

ARMS = ("A", "R1", "R2", "R3")
SEEDS = (42, 3407)
COMPARISONS = (("R3", "R1"), ("R3", "R2"), ("R2", "R1"), ("R1", "A"), ("R2", "A"), ("R3", "A"))
SHAPE_METRICS = ("signed_bias_real_soh", "abs_bias_real_soh", "level_mse", "shape_mse", "mse")
BASE_METRICS = ("mape_percent", "mae", "rmse") + SHAPE_METRICS
SLICE_NAMES = tuple(f"tau{t}" for t in TAUS) + tuple(f"window_{a}_{b}" for a, b in WINDOWS)
SLICE_METRICS = ("mape_percent", "mae", "rmse", "local_mean_error", "shape_mse", "cross_mse", "mse")
PAIRED_METRICS = BASE_METRICS + tuple(f"{name}_{m}" for name in SLICE_NAMES for m in SLICE_METRICS)


def enrich_rows(prediction, target, mask, ids, domains):
    rows = independent_rows(prediction, target, mask, ids, domains)
    predictions, targets, masks = np.asarray(prediction, dtype=np.float64), np.asarray(target, dtype=np.float64), np.asarray(mask, dtype=bool)
    by_key = {(r["dataset"], r["battery_id"]): r for r in rows}
    real = .8 + .2 * targets
    valid = masks & (real > .01)
    error = .2 * (predictions - targets)
    for i, (bid, domain) in enumerate(zip(ids, domains)):
        if not valid[i].any():
            continue
        row = by_key[(str(domain), str(bid))]
        supported_error = error[i, valid[i]]
        bias = float(supported_error.mean())
        residual = error[i] - bias
        level = bias ** 2
        shape = float(np.mean(residual[valid[i]] ** 2))
        mse = float(np.mean(supported_error ** 2))
        row.update(signed_bias_real_soh=bias, abs_bias_real_soh=abs(bias), level_mse=level,
                   shape_mse=shape, mse=mse, mse_identity_absolute_error=abs(mse - level - shape))
        if row["mse_identity_absolute_error"] > 1e-12:
            raise RuntimeError("FULL_MSE_DECOMPOSITION_FAILED")
        slices = [(f"tau{t}", 99 + t, 100 + t) for t in TAUS] + [(f"window_{a}_{b}", a, b) for a, b in WINDOWS]
        for name, left, right in slices:
            use = valid[i, left:right]
            row[f"{name}_valid_points"] = int(use.sum())
            if not use.any():
                row.update({f"{name}_{metric}": float("nan") for metric in SLICE_METRICS})
                continue
            e = error[i, left:right][use]
            r = residual[left:right][use]
            y = real[i, left:right][use]
            slice_mse, slice_shape = float(np.mean(e ** 2)), float(np.mean(r ** 2))
            cross = float(2 * bias * np.mean(r))
            row.update({f"{name}_mape_percent": float(np.mean(np.abs(e) / y) * 100),
                        f"{name}_mae": float(np.abs(e).mean()), f"{name}_rmse": math.sqrt(slice_mse),
                        f"{name}_local_mean_error": float(e.mean()), f"{name}_shape_mse": slice_shape,
                        f"{name}_cross_mse": cross, f"{name}_mse": slice_mse})
            if abs(slice_mse - level - slice_shape - cross) > 1e-12:
                raise RuntimeError("WINDOW_MSE_WITH_CROSS_TERM_DECOMPOSITION_FAILED")
    return rows


def summarize(rows):
    base = independent_summary(rows)
    result = {"mape_percent": base["dataset_macro_mape_percent"], **base}
    for metric in SHAPE_METRICS:
        result[metric] = finite_mean(r[metric] for r in rows)
    result["rms_bias_real_soh"] = math.sqrt(max(0., result["level_mse"]))
    result["max_mse_identity_absolute_error"] = max(r["mse_identity_absolute_error"] for r in rows)
    for name in SLICE_NAMES:
        for metric in SLICE_METRICS:
            result[f"{name}_{metric}"] = finite_mean(r[f"{name}_{metric}"] for r in rows)
        result[f"{name}_valid_battery_count"] = sum(r[f"{name}_valid_points"] > 0 for r in rows)
        result[f"{name}_valid_points"] = int(sum(r[f"{name}_valid_points"] for r in rows))
    return result


def paired_battery_summaries(inner_rows):
    public, private = [], []
    domains = sorted({r["dataset"] for rows in inner_rows.values() for r in rows})
    for candidate, control in COMPARISONS:
        differences = {}
        for seed in SEEDS:
            cand = {(r["dataset"], r["battery_id"]): r for r in inner_rows[(candidate, seed)]}
            base = {(r["dataset"], r["battery_id"]): r for r in inner_rows[(control, seed)]}
            if cand.keys() != base.keys():
                raise RuntimeError("UNPAIRED_READOUT_BATTERY_SUPPORT")
            differences[seed] = {key: {m: base[key][m] - cand[key][m] for m in PAIRED_METRICS} for key in base}
            for (domain, bid), metrics in differences[seed].items():
                private.append({"candidate": candidate, "control": control, "seed": seed, "dataset": domain,
                                "battery_id": bid, **{f"gain_{m}": v for m, v in metrics.items()}})
        if differences[42].keys() != differences[3407].keys():
            raise RuntimeError("CROSS_SEED_READOUT_BATTERY_SET_CHANGED")
        averaged = {key: {m: (differences[42][key][m] + differences[3407][key][m]) / 2 for m in PAIRED_METRICS}
                    for key in differences[42]}
        for label, values in [(str(s), differences[s]) for s in SEEDS] + [("mean_two_seeds_same_battery", averaged)]:
            for domain in domains + ["ALL_FOUR_INNER_DOMAINS"]:
                selected = [v for (d, _), v in values.items() if domain == "ALL_FOUR_INNER_DOMAINS" or d == domain]
                for metric in PAIRED_METRICS:
                    public.append({"candidate": candidate, "control": control, "seed_pairing": label, "domain": domain,
                                   "metric": metric, "positive_gain_means_lower_error": not any(s in metric for s in ("signed_bias", "local_mean_error", "cross_mse")),
                                   **gain_stats(v[metric] for v in selected)})
    return public, private


def verify_training_orders(api, units, receipts):
    groups, evidence = {}, []
    for unit, receipt in zip(units, receipts):
        with (api.private_run(unit) / "training_order_hashes.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != receipt["epochs_ran"] or not rows:
            raise RuntimeError("READOUT_TRAINING_ORDER_COUNT_CHANGED")
        if [int(r["epoch"]) for r in rows] != list(range(1, len(rows) + 1)):
            raise RuntimeError("READOUT_TRAINING_ORDER_EPOCH_SEQUENCE_CHANGED")
        if any(int(r["sample_count"]) != receipt["train_count"] for r in rows):
            raise RuntimeError("READOUT_TRAINING_ORDER_SAMPLE_SUPPORT_CHANGED")
        groups.setdefault((api.taskname(unit["task"]), unit["seed"]), {})[unit["arm"]] = rows
    for (task, seed), arms in sorted(groups.items()):
        if set(arms) != {"R1", "R2", "R3"}:
            raise RuntimeError("THREE_READOUT_ORDER_SUPPORT_CHANGED")
        common = min(map(len, arms.values()))
        hashes = [[r["source_order_sha256"] for r in arms[a][:common]] for a in ("R1", "R2", "R3")]
        if any(h != hashes[0] for h in hashes[1:]):
            raise RuntimeError("CROSS_READOUT_TRAINING_ORDER_MISMATCH")
        evidence.append({"task": task, "seed": seed, "common_epochs_checked": common,
                         "epochs_by_arm": {a: len(v) for a, v in arms.items()}, "passed": True})
    if len(evidence) != 8:
        raise RuntimeError("EXPECTED_EIGHT_FROZEN_A_ORDER_GROUPS")
    return evidence


def execution_accounting(api, lock, lock_sha, receipts):
    totals = {"actual_optimizer_step_attempts": 0, "effective_optimizer_step_attempts": 0,
              "actual_successful_optimizer_updates": 0, "effective_successful_optimizer_updates": 0,
              "actual_amp_skipped_steps": 0, "effective_amp_skipped_steps": 0,
              "discarded_or_replayed_step_attempts": 0, "attempt_count": 0, "failed_attempt_count": 0}
    for unit, receipt in zip(lock["units"], receipts):
        ledger = json.loads((api.private_run(unit) / "attempt_ledger.json").read_text(encoding="utf-8"))
        if ledger.get("lock_sha256") != lock_sha:
            raise RuntimeError("READOUT_ATTEMPT_LOCK_CHANGED")
        attempts = ledger.get("attempts", [])
        if len(attempts) != 1 or attempts[0].get("status") != "COMPLETE":
            raise RuntimeError("ONE_COMPLETED_ATTEMPT_PER_READOUT_REQUIRED")
        attempt = attempts[0]
        actual, success, skips = (attempt[name] for name in ("optimizer_step_attempts", "successful_optimizer_updates", "amp_skipped_steps"))
        if any(not isinstance(v, int) or v < 0 for v in (actual, success, skips)) or actual != success + skips:
            raise RuntimeError("READOUT_STEP_SUCCESS_SKIP_IDENTITY_FAILED")
        required = {"optimizer_step_attempts_total": actual, "effective_optimizer_step_attempts": actual,
                    "successful_optimizer_updates_total": success, "optimizer_updates": success,
                    "amp_skipped_steps_total": skips, "amp_skipped_steps_effective": skips,
                    "discarded_or_replayed_step_attempts": 0, "attempt_count": 1,
                    "backbone_optimizer_updates": 0, "backbone_forward_during_training": 0}
        if any(receipt.get(name) != value for name, value in required.items()):
            raise RuntimeError("READOUT_EXECUTION_ACCOUNTING_MISMATCH")
        for key, value in (("actual_optimizer_step_attempts", actual), ("effective_optimizer_step_attempts", actual),
                           ("actual_successful_optimizer_updates", success), ("effective_successful_optimizer_updates", success),
                           ("actual_amp_skipped_steps", skips), ("effective_amp_skipped_steps", skips), ("attempt_count", 1)):
            totals[key] += value
    return {"formal_complete": len(receipts), "formal_failed": 0, "formal_not_started": 0,
            "A_checkpoints_reused": 8, "A_new_training_units": 0, "backbone_optimizer_updates": 0,
            "debug_optimizer_updates": lock["debug_optimizer_updates"],
            "synthetic_optimizer_updates": lock["synthetic_optimizer_updates"], "outer_assessments": 0, **totals}


def comparison_summary(domain_rows):
    comparisons = []
    for candidate, control in COMPARISONS:
        selected = [r for r in domain_rows if r["phase"] == "inner" and r["candidate"] == candidate and r["control"] == control]
        if len(selected) != 8:
            raise RuntimeError("PRIMARY_READOUT_COMPARISON_REQUIRES_EIGHT_DOMAIN_SEED_PAIRS")
        domains = sorted({r["evaluated_domain"] for r in selected})
        if len(domains) != 4:
            raise RuntimeError("PRIMARY_READOUT_COMPARISON_REQUIRES_FOUR_DOMAINS")
        metrics = {m: {"mean_gain": finite_mean(r[f"gain_{m}"] for r in selected),
                       "supported_domain_seed_pairs": sum(math.isfinite(r[f"gain_{m}"]) for r in selected)} for m in PAIRED_METRICS}
        comparisons.append({"candidate": candidate, "control": control, "gain_definition": "control_minus_candidate",
                            "key_structure_comparison": (candidate, control) == ("R3", "R2"), "metrics": metrics,
                            "seed_mean_gain_pp": {str(s): finite_mean(r["gain_mape_percent"] for r in selected if r["seed"] == s) for s in SEEDS},
                            "domain_mean_gain_pp": {d: finite_mean(r["gain_mape_percent"] for r in selected if r["evaluated_domain"] == d) for d in domains},
                            "domain_component_gains": {d: {m: finite_mean(r[f"gain_{m}"] for r in selected if r["evaluated_domain"] == d) for m in SHAPE_METRICS} for d in domains},
                            "negative_domain_seed_pairs": [{"domain": r["evaluated_domain"], "seed": r["seed"], "gain_pp": r["gain_mape_percent"]} for r in selected if r["gain_mape_percent"] < 0],
                            "automatic_additional_training": False})
    return {"primary": "equal_four_inner_domains_then_equal_two_seeds", "comparisons": comparisons,
            "confidence_intervals": "NOT_COMPUTED", "strict_prefix_validity": False,
            "frozen_success_cause": "NOT_IDENTIFIED_BY_COMPARISON_WITH_PREVIOUS_JOINTLY_TRAINED_D"}


def report_text(arms, comparisons, fractions, counts, lock_sha):
    lines = ["# 冻结差分主干上的参考读出：匹配实验结果", "", "**本轮检验参考读出的结构假设，不预设有效、新颖或冻结本身必然有益。** 仍使用既有加工 L；严格前缀可用性尚未建立，共同数据风险不假定抵消。", "",
             "## 执行与比较边界", "", f"正式读出训练完成 {counts['formal_complete']}、失败 {counts['formal_failed']}、未启动 {counts['formal_not_started']}；inner 评估完成 {counts['inner_assessments_complete']}。原 A 复用 8 个核验 checkpoint，新增 A 训练 0，原主干优化更新 0；无 outer、无联合微调。",
             f"真实数据调试更新 {counts['debug_optimizer_updates']}；合成输入更新 {counts['synthetic_optimizer_updates']}。实际优化器尝试 {counts['actual_optimizer_step_attempts']}，成功更新 {counts['actual_successful_optimizer_updates']}，AMP 跳过 {counts['actual_amp_skipped_steps']}；失败尝试 {counts['failed_attempt_count']}，丢弃/重放尝试 {counts['discarded_or_replayed_step_attempts']}。",
             "三个头均为 12,033 个实际参与计算的新增参数；相同冻结 A、标签、监督 mask、scaler、损失、优化器和 source-validation 选模规则。R1 无 RAW 参考；R2 普通池化参考读出；R3 两头 cross-attention 局部参考读出。R1 为匹配参数使用有效 query 变换，不能把它描述为仅删除 R3 的参考输入。",
             "全部 24 次 source 选择完成并推送屏障后，才生成、登记及读取 inner 特征并统一评分。A 在头训练期间不构建、不前向；已缓存的冻结历史状态和原查询预测作为共同输入。原预测已含锚定，修正只相加一次，不新增 anchor。",
             f"执行锁 SHA256：`{lock_sha}`。", "", "## 主指标", "", "MAPE 为百分数，MAE/RMSE 为真实 SOH 单位。先按电池平均有效未来记录，再四个 inner 域及两种子等权；RMSE 先在每电池内开根。source-validation 已参与新头及原 A 的 checkpoint 选择，是描述性补充，不是 OOF 或独立验证。", "",
             "| 组别 | 等域 MAPE (%) | MAE | RMSE |", "|---|---:|---:|---:|"]
    for row in arms:
        if row["phase"] == "inner":
            lines.append(f"| {row['arm']} | {fmt(row['mape_percent'])} | {fmt(row['mae'])} | {fmt(row['rmse'])} |")
    for comparison in comparisons["comparisons"]:
        cand, ctrl = comparison["candidate"], comparison["control"]
        paired = next(r for r in fractions if r["candidate"] == cand and r["control"] == ctrl and r["domain"] == "ALL_FOUR_INNER_DOMAINS" and r["seed_pairing"] == "mean_two_seeds_same_battery" and r["metric"] == "mape_percent")
        lines.extend(["", f"### {cand} 对 {ctrl}", "", f"收益定义为对照减候选：MAPE **{fmt(comparison['metrics']['mape_percent']['mean_gain'])} pp**；MAE {fmt(comparison['metrics']['mae']['mean_gain'])}；RMSE {fmt(comparison['metrics']['rmse']['mean_gain'])}。",
                      "两种子等域收益：" + "；".join(f"{s}={fmt(v)} pp" for s, v in comparison["seed_mean_gain_pp"].items()) + "。",
                      "各域两种子平均：" + "；".join(f"{d}={fmt(v)} pp" for d, v in comparison["domain_mean_gain_pp"].items()) + "。",
                      f"同一电池先平均两个种子的增益后，MAPE 改善 {paired['improved_batteries']}/{paired['paired_battery_count']}；重复种子不作为独立电池。",
                      "反例：" + ("；".join(f"{r['domain']}/seed{r['seed']}={fmt(r['gain_pp'])} pp" for r in comparison["negative_domain_seed_pairs"]) or "未见域×种子总体恶化；不代表每电池、每时距均改善") + "。",
                      "固定记录偏移收益：" + "；".join(f"τ{t}={fmt(comparison['metrics'][f'tau{t}_mape_percent']['mean_gain'])} pp（支持{comparison['metrics'][f'tau{t}_mape_percent']['supported_domain_seed_pairs']}/8域种子对）" for t in TAUS) + "。"])
    lines.extend(["", "## 水平、残余与近远端", "", "对每电池、每种子，以相同全未来有效支持定义 e=0.2×(编码预测−编码标签)、b=mean(e)、r=e−b，MSE=b²+mean(r²)。先计算每种子平方项再平均。水平项不是已识别的预测起点截距，残余项也不是电化学形状因果。", "",
                  "| 比较 | 域 | 水平 MSE 收益 | 残余 MSE 收益 | 总 MSE 收益 |", "|---|---|---:|---:|---:|"])
    for comparison in comparisons["comparisons"]:
        for domain, values in comparison["domain_component_gains"].items():
            lines.append(f"| {comparison['candidate']}/{comparison['control']} | {domain} | {values['level_mse']:.9g} | {values['shape_mse']:.9g} | {values['mse']:.9g} |")
    lines.extend(["", "近端窗口固定为记录索引 [100,150)、[100,200)、[100,300)、[100,500)，长期窗口 [500,5000)；τ50/100/200/400 对应索引 99+τ，均不称为已核实物理循环距离。每项保留其有效电池及记录支持。不同窗口的支持队列可能不同，不能把均值直接连成同一批电池的变化曲线。", "",
                  "窗口及单点残余复用全未来 b，不在窗口内另行拟合均值；窗口 MSE=b²+mean_window(r²)+2b·mean_window(r)。交叉项完整保留，不能用全轨迹正交恒等式遗漏窗口交叉项。完整 MAPE、MAE、RMSE、局部有符号偏差及分量见域种子表。", "",
                  "## 结论与停止", "", "R3/R2 是同信息、等新增参数下条件局部读取与普通池化读出的主要结构比较；R3/R1 和 R2/R1 同时涉及参考输入及有效变换形式，不能单独证明参考在给定 SOH 后的信息量或域差异来源。与 A 的比较仅检验冻结 A 上新读出的预测增量。", "",
                  "优势：固定已验证 A 及其原预测，精确匹配新增参数，独立复算保存预测，保留全部指定域、种子、支持及逐电池反例。风险：头仍可使最终预测变差；参考可能携带域线索；重复开发域与两种子不构成独立泛化证明；旧 L 上游信息边界未因此修复。不能通过本轮与旧联合调制 D 的跨轮比较证明冻结是成功或失败的原因。", "",
                  "实现与本轮配对指标复算的置信度高；跨协议部署及机制因果解释的置信度低。保留所有正负结果，不按局部指标宣布新颖性或普遍有效。完成即停止，不自动联合微调、加种子、改损失/标签/scaler、运行 outer 或启动严格前缀第二步。"])
    return "\n".join(lines) + "\n"


def _baseline_receipt(api, unit, phase, lock_sha):
    baseline = {**unit, "arm": "A"}
    kind = "source" if phase == "source_validation" else "inner"
    path = api.public_run(baseline) / f"{kind}_receipt.json"
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt.get("status") != "COMPLETE" or receipt.get("lock_sha256") != lock_sha or receipt.get("new_formal_training_units") != 0:
        raise RuntimeError("REUSED_A_RECEIPT_MUST_BE_COMPLETE_ZERO_NEW_TRAINING")
    for name, digest in receipt["private_artifact_sha256"].items():
        if api.sha(api.private_run(baseline) / name) != digest:
            raise RuntimeError("REUSED_A_PREDICTION_CHANGED")
    return baseline, receipt


def finalize(lock_path=None):
    import run_n36_frozen_reference_readout as api
    lock, lock_sha = api.verify_lock(lock_path or api.LOCK)
    if lock["source_code_sha256"].get(Path(__file__).relative_to(ROOT).as_posix()) != api.sha(Path(__file__)):
        raise RuntimeError("FINALIZER_NOT_FROZEN_BEFORE_FORMAL_TRAINING")
    api.checked_published_barrier(lock, lock_sha)
    source = [api.checked_receipt(u, lock_sha) for u in lock["units"]]
    inner = [api.checked_receipt(u, lock_sha, "inner") for u in lock["units"]]
    orders = verify_training_orders(api, lock["units"], source)
    counts = execution_accounting(api, lock, lock_sha, source)
    counts["inner_assessments_complete"] = len(inner)
    if len(source) != 24 or len(inner) != 24:
        raise RuntimeError("ALL_24_SOURCE_AND_INNER_REQUIRED")
    cohort, domain_rows, inner_rows, private_rows, recomputation = {}, [], {}, [], []
    baseline_done = set()
    items = []
    for unit, src, inn in zip(lock["units"], source, inner):
        items.extend((unit, phase, receipt) for phase, receipt in (("source_validation", src), ("inner", inn)))
        key = api.taskname(unit["task"]), unit["seed"]
        if key not in baseline_done:
            baseline_done.add(key)
            for phase in ("source_validation", "inner"):
                baseline, receipt = _baseline_receipt(api, unit, phase, lock_sha)
                items.append((baseline, phase, receipt))
    for unit, phase, receipt in items:
        path = api.private_run(unit) / phase / "predictions_labels_masks.npz"
        with np.load(path, allow_pickle=False) as pack:
            prediction, target, mask, ids, domains = (pack[k] for k in ("prediction", "target", "mask", "battery_id", "dataset"))
            fingerprint = cohort_hash(target, mask, ids, domains)
            group = phase, api.taskname(unit["task"])
            if group in cohort and cohort[group] != fingerprint:
                raise RuntimeError("A_THREE_READOUT_OR_TWO_SEED_COHORT_CHANGED")
            cohort[group] = fingerprint
            rows = enrich_rows(prediction, target, mask, ids, domains)
        discrepancy = assert_summary(independent_summary(rows), receipt[phase]["overall"])
        expected = receipt[phase]["by_domain"]
        if set(expected) != {r["dataset"] for r in rows}:
            raise RuntimeError("READOUT_RECEIPT_DOMAIN_SUPPORT_CHANGED")
        for domain in sorted(expected):
            selected = [r for r in rows if r["dataset"] == domain]
            assert_summary(independent_summary(selected), expected[domain])
            domain_rows.append({"phase": phase, "arm": unit["arm"], "seed": int(unit["seed"]),
                                "task": api.taskname(unit["task"]), **unit["task"], "evaluated_domain": domain, **summarize(selected)})
        if phase == "inner":
            if set(expected) != {unit["task"]["inner_holdout"]}:
                raise RuntimeError("INNER_DOMAIN_IDENTITY_CHANGED")
            inner_rows.setdefault((unit["arm"], int(unit["seed"])), []).extend(rows)
        private_rows.extend({"phase": phase, "arm": unit["arm"], "seed": unit["seed"], "task": api.taskname(unit["task"]), **r} for r in rows)
        recomputation.append({"arm": unit["arm"], "phase": phase, "task": api.taskname(unit["task"]), "seed": unit["seed"],
                              "prediction_sha256": api.sha(path), "cohort_sha256": fingerprint, "passed": True, **discrepancy})
    if len(baseline_done) != 8 or len(items) != 64:
        raise RuntimeError("EXPECTED_48_HEAD_PLUS_16_REUSED_A_PREDICTION_PACKS")
    arm_rows = []
    for phase in ("source_validation", "inner"):
        for arm in ARMS:
            selected = [r for r in domain_rows if r["phase"] == phase and r["arm"] == arm]
            groups = {(r["task"], r["seed"]) for r in selected}
            if len(groups) != 8:
                raise RuntimeError("ARM_AGGREGATE_REQUIRES_EIGHT_TASK_SEED_GROUPS")
            # Source tasks can contain unequal numbers of domains: first average
            # domains inside each task/seed, then average the eight task/seeds.
            values = {m: finite_mean(finite_mean(r[m] for r in selected if (r["task"], r["seed"]) == group) for group in groups) for m in PAIRED_METRICS}
            arm_rows.append({"phase": phase, "arm": arm, "task_seed_groups": 8,
                             "battery_seed_observations": sum(r["battery_count"] for r in selected), **values})
    comparison_rows = []
    lookup = {(r["phase"], r["task"], r["seed"], r["evaluated_domain"], r["arm"]): r for r in domain_rows}
    for candidate, control in COMPARISONS:
        for key, cand in lookup.items():
            if key[-1] != candidate:
                continue
            base = lookup[(*key[:-1], control)]
            support = ["battery_count"] + [f"{name}_valid_battery_count" for name in SLICE_NAMES] + [f"{name}_valid_points" for name in SLICE_NAMES]
            if any(cand[name] != base[name] for name in support):
                raise RuntimeError("READOUT_COMPARISON_SCORING_SUPPORT_CHANGED")
            comparison_rows.append({"phase": key[0], "task": key[1], "seed": key[2], "evaluated_domain": key[3],
                                    "candidate": candidate, "control": control, **{name: cand[name] for name in support},
                                    **{f"gain_{m}": base[m] - cand[m] for m in PAIRED_METRICS}})
    fractions, private_pairs = paired_battery_summaries(inner_rows)
    comparisons = comparison_summary(comparison_rows)
    csvwrite(api.PUBLIC / "ARM_DOMAIN_SEED_METRICS.csv", domain_rows)
    csvwrite(api.PUBLIC / "ARM_OVERALL_METRICS.csv", arm_rows)
    csvwrite(api.PUBLIC / "PAIRED_DOMAIN_SEED_COMPARISONS.csv", comparison_rows)
    csvwrite(api.PUBLIC / "PAIRED_BATTERY_IMPROVEMENT.csv", fractions)
    csvwrite(api.PRIVATE / "ALL_BATTERY_METRICS.csv", private_rows)
    csvwrite(api.PRIVATE / "PAIRED_BATTERY_GAINS.csv", private_pairs)
    api.jwrite(api.PUBLIC / "COMPARISONS.json", comparisons)
    api.jwrite(api.PUBLIC / "EXECUTION_ACCOUNTING.json", counts)
    api.jwrite(api.PUBLIC / "RECOMPUTATION.json", {"status": "COMPLETE", "independent_saved_prediction_packs": 64,
               "new_optimizer_updates": 0, "new_model_forward_calls": 0, "outer_assessments": 0,
               "lock_sha256": lock_sha, "all_passed": True, "checks": recomputation,
               "training_order_checks": orders, "max_full_mse_identity_error": max(r["max_mse_identity_absolute_error"] for r in domain_rows)})
    report = ROOT / "report/n36_frozen_reference_readout/RESULTS_REPORT.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_bytes(report_text(arm_rows, comparisons, fractions, counts, lock_sha).encode("utf-8"))
    print(json.dumps({"status": "COMPLETE", "formal_completed": 24, "A_new_training_units": 0,
                      "new_training_by_finalizer": 0, "inner_complete": 24, "outer": 0}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path)
    finalize(parser.parse_args().lock)

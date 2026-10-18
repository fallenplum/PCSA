"""Independent saved-prediction analysis of the frozen A/B/C/D experiment.

No model forward, training, calibration, checkpoint selection or outer access.
Per-battery identifiers, labels and errors remain in the ignored private cache.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from finalize_n36_mechanism_attribution import (  # noqa: E402
    TAUS, WINDOWS, MAPE_ATOL_PP, SOH_ATOL, independent_rows,
    independent_summary, assert_summary, cohort_hash, finite_mean, csvwrite,
    gain_stats, fmt,
)

ARMS = ("A", "B", "C", "D")
SEEDS = (42, 3407)
COMPARISONS = (("D", "A"), ("D", "B"), ("D", "C"), ("C", "A"), ("B", "A"))
ERROR_METRICS = ("mape_percent", "mae", "rmse") + tuple(f"tau{t}_mape_percent" for t in TAUS) + tuple(
    f"window_{a}_{b}_mape_percent" for a, b in WINDOWS)
SHAPE_METRICS = ("signed_bias_real_soh", "abs_bias_real_soh", "level_mse", "shape_mse", "mse")
PAIRED_METRICS = ERROR_METRICS + SHAPE_METRICS


def level_shape_rows(prediction, target, mask, ids, domains):
    """Full-trajectory per-battery orthogonal MSE split in real SOH units."""
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    valid = np.asarray(mask, dtype=bool) & (0.8 + 0.2 * target > 0.01)
    error = 0.2 * (prediction - target)
    rows = []
    for i, (bid, domain) in enumerate(zip(ids, domains)):
        e = error[i, valid[i]]
        if not len(e):
            continue
        if not np.isfinite(e).all():
            raise RuntimeError("NONFINITE_LEVEL_SHAPE_ERROR")
        bias = float(e.mean())
        residual = e - bias
        level, shape, mse = bias ** 2, float(np.mean(residual ** 2)), float(np.mean(e ** 2))
        gap = abs(mse - level - shape)
        if gap > 1e-12 * max(1.0, mse):
            raise RuntimeError("LEVEL_SHAPE_IDENTITY_FAILED")
        rows.append({"dataset": str(domain), "battery_id": str(bid), "valid_points": len(e),
                     "signed_bias_real_soh": bias, "abs_bias_real_soh": abs(bias),
                     "level_mse": level, "shape_mse": shape, "mse": mse,
                     "mse_identity_absolute_error": gap})
    return rows


def enrich_rows(prediction, target, mask, ids, domains):
    rows = independent_rows(prediction, target, mask, ids, domains)
    components = {(r["dataset"], r["battery_id"]): r for r in level_shape_rows(prediction, target, mask, ids, domains)}
    if set(components) != {(r["dataset"], r["battery_id"]) for r in rows}:
        raise RuntimeError("LEVEL_SHAPE_METRIC_COHORT_MISMATCH")
    for row in rows:
        row.update(components[(row["dataset"], row["battery_id"])])
    return rows


def component_summary(rows):
    result = {m: finite_mean(r[m] for r in rows) for m in SHAPE_METRICS}
    result["rms_bias_real_soh"] = math.sqrt(max(0.0, result["level_mse"]))
    result["abs_mean_signed_bias_real_soh"] = abs(result["signed_bias_real_soh"])
    result["max_mse_identity_absolute_error"] = max(r["mse_identity_absolute_error"] for r in rows)
    return result


def verify_training_orders(api, units, receipts):
    groups = {}
    for unit, receipt in zip(units, receipts):
        with (api.private_run(unit) / "training_order_hashes.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows or len(rows) != receipt["epochs_ran"]:
            raise RuntimeError("TRAINING_ORDER_EPOCH_COUNT_MISMATCH")
        if [int(r["epoch"]) for r in rows] != list(range(1, len(rows) + 1)):
            raise RuntimeError("TRAINING_ORDER_EPOCH_SEQUENCE_INVALID")
        if any(int(r["sample_count"]) != receipt["train_count"] for r in rows):
            raise RuntimeError("TRAINING_ORDER_SAMPLE_COUNT_MISMATCH")
        key = (api.taskname(unit["task"]), int(unit["seed"]))
        if unit["arm"] in groups.setdefault(key, {}):
            raise RuntimeError("DUPLICATE_ARM_IN_ORDER_CHECK")
        groups[key][unit["arm"]] = rows
    evidence = []
    for (task, seed), arms in sorted(groups.items()):
        if set(arms) != set(ARMS):
            raise RuntimeError("MISSING_ARM_IN_TRAINING_ORDER_CHECK")
        common = min(map(len, arms.values()))
        hashes = [[r["source_order_sha256"] for r in arms[arm][:common]] for arm in ARMS]
        if any(h != hashes[0] for h in hashes[1:]):
            raise RuntimeError("CROSS_ARM_TRAINING_ORDER_PREFIX_MISMATCH")
        evidence.append({"task": task, "seed": seed, "common_epochs_checked": common,
                         "epochs_by_arm": {a: len(v) for a, v in arms.items()},
                         "prefix_sha256": hashlib.sha256("\n".join(hashes[0]).encode()).hexdigest(), "passed": True})
    if len(evidence) != 8:
        raise RuntimeError("EXPECTED_EIGHT_TASK_SEED_ORDER_GROUPS")
    return evidence


def execution_accounting(api, lock, lock_sha, source):
    totals = {"actual_optimizer_step_attempts": 0, "effective_optimizer_step_attempts": 0,
              "actual_successful_optimizer_updates": 0, "effective_successful_optimizer_updates": 0,
              "actual_amp_skipped_steps": 0, "effective_amp_skipped_steps": 0,
              "discarded_or_replayed_step_attempts": 0, "attempt_count": 0, "failed_attempt_count": 0}
    for unit, receipt in zip(lock["units"], source):
        path = api.private_run(unit) / "attempt_ledger.json"
        ledger = json.loads(path.read_text(encoding="utf-8"))
        if ledger.get("lock_sha256") != lock_sha:
            raise RuntimeError("ATTEMPT_LEDGER_LOCK_MISMATCH")
        attempts = ledger.get("attempts", [])
        if not attempts or [a["attempt"] for a in attempts] != list(range(1, len(attempts) + 1)):
            raise RuntimeError("INVALID_ATTEMPT_SEQUENCE")
        if attempts[-1].get("status") != "COMPLETE":
            raise RuntimeError("FINAL_ATTEMPT_NOT_COMPLETE")
        for attempt in attempts:
            for name in ("optimizer_step_attempts", "successful_optimizer_updates", "amp_skipped_steps"):
                if not isinstance(attempt[name], int) or attempt[name] < 0:
                    raise RuntimeError("INVALID_ATTEMPT_UPDATE_COUNT")
            if attempt["optimizer_step_attempts"] != attempt["successful_optimizer_updates"] + attempt["amp_skipped_steps"]:
                raise RuntimeError("ATTEMPT_SUCCESS_SKIP_IDENTITY_FAILED")
        actual = sum(a["optimizer_step_attempts"] for a in attempts)
        success = sum(a["successful_optimizer_updates"] for a in attempts)
        skips = sum(a["amp_skipped_steps"] for a in attempts)
        effective, effective_success = receipt["effective_optimizer_step_attempts"], receipt["optimizer_updates"]
        effective_skips = receipt["amp_skipped_steps_effective"]
        if effective != effective_success + effective_skips or actual < effective or success < effective_success:
            raise RuntimeError("EFFECTIVE_UPDATE_ACCOUNTING_FAILED")
        expected = {"optimizer_step_attempts_total": actual, "successful_optimizer_updates_total": success,
                    "amp_skipped_steps_total": skips, "discarded_or_replayed_step_attempts": actual - effective,
                    "attempt_count": len(attempts)}
        if any(receipt.get(k) != v for k, v in expected.items()):
            raise RuntimeError("RECEIPT_ATTEMPT_ACCOUNTING_MISMATCH")
        values = {"actual_optimizer_step_attempts": actual, "effective_optimizer_step_attempts": effective,
                  "actual_successful_optimizer_updates": success, "effective_successful_optimizer_updates": effective_success,
                  "actual_amp_skipped_steps": skips, "effective_amp_skipped_steps": effective_skips,
                  "discarded_or_replayed_step_attempts": actual - effective, "attempt_count": len(attempts),
                  "failed_attempt_count": sum(a.get("status") == "FAILED" for a in attempts)}
        for k, v in values.items():
            totals[k] += v
        gradient = receipt.get("conditional_gradient_path", {})
        if gradient.get("passed") is not True:
            raise RuntimeError("CONDITIONAL_GRADIENT_PATH_NOT_VERIFIED")
    debug, synthetic = lock.get("debug_optimizer_updates"), lock.get("synthetic_optimizer_updates")
    if any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in (debug, synthetic)):
        raise RuntimeError("EXPLICIT_DEBUG_AND_SYNTHETIC_ACCOUNTING_REQUIRED")
    return {"formal_complete": len(source), "formal_failed": 0, "formal_not_started": 0,
            "debug_optimizer_updates": debug, "synthetic_optimizer_updates": synthetic,
            "synthetic_updates_use_real_data": False, "outer_assessments": 0, **totals}


def paired_battery_summaries(inner_rows):
    public, private = [], []
    domains = sorted({r["dataset"] for rows in inner_rows.values() for r in rows})
    for candidate, control in COMPARISONS:
        differences = {}
        for seed in SEEDS:
            cand = {(r["dataset"], r["battery_id"]): r for r in inner_rows[(candidate, seed)]}
            base = {(r["dataset"], r["battery_id"]): r for r in inner_rows[(control, seed)]}
            if cand.keys() != base.keys():
                raise RuntimeError("UNPAIRED_BATTERY_METRIC_SUPPORT")
            differences[seed] = {key: {m: base[key][m] - cand[key][m] for m in PAIRED_METRICS} for key in base}
            for (domain, bid), metrics in differences[seed].items():
                private.append({"candidate": candidate, "control": control, "seed": seed,
                                "dataset": domain, "battery_id": bid, **{f"gain_{m}": v for m, v in metrics.items()}})
        if differences[42].keys() != differences[3407].keys():
            raise RuntimeError("CROSS_SEED_BATTERY_SET_CHANGED")
        averaged = {k: {m: (differences[42][k][m] + differences[3407][k][m]) / 2 for m in PAIRED_METRICS}
                    for k in differences[42]}
        for label, values in [(str(s), differences[s]) for s in SEEDS] + [("mean_two_seeds_same_battery", averaged)]:
            for domain in domains + ["ALL_FOUR_INNER_DOMAINS"]:
                selected = [v for k, v in values.items() if domain == "ALL_FOUR_INNER_DOMAINS" or k[0] == domain]
                for metric in PAIRED_METRICS:
                    unit = "percentage_points" if "mape" in metric else "real_SOH_squared" if metric.endswith("mse") else "real_SOH"
                    public.append({"candidate": candidate, "control": control, "seed_pairing": label,
                                   "domain": domain, "metric": metric, "unit": unit,
                                   "positive_gain_means_lower_error": metric != "signed_bias_real_soh",
                                   **gain_stats(v[metric] for v in selected)})
    return public, private


def comparison_summary(domain_rows):
    comparisons = []
    for candidate, control in COMPARISONS:
        rows = [r for r in domain_rows if r["phase"] == "inner" and r["candidate"] == candidate and r["control"] == control]
        if len(rows) != 8:
            raise RuntimeError("PRIMARY_COMPARISON_REQUIRES_EIGHT_DOMAIN_SEED_PAIRS")
        domains = sorted({r["evaluated_domain"] for r in rows})
        if len(domains) != 4 or any(sum(r["evaluated_domain"] == d for r in rows) != 2 for d in domains):
            raise RuntimeError("PRIMARY_COMPARISON_DOMAIN_SUPPORT_CHANGED")
        metric_results = {}
        for metric in PAIRED_METRICS:
            support_key = metric.replace("_mape_percent", "_valid_battery_count")
            metric_results[metric] = {"mean_gain": finite_mean(r[f"gain_{metric}"] for r in rows),
                                     "supported_domain_seed_pairs": sum(math.isfinite(r[f"gain_{metric}"]) for r in rows),
                                     "paired_battery_seed_observations": sum(r.get(support_key, r["battery_count"]) for r in rows if math.isfinite(r[f"gain_{metric}"]))}
        seed_gains = {str(s): finite_mean(r["gain_mape_percent"] for r in rows if r["seed"] == s) for s in SEEDS}
        domain_gains = {d: finite_mean(r["gain_mape_percent"] for r in rows if r["evaluated_domain"] == d) for d in domains}
        comparisons.append({"candidate": candidate, "control": control, "gain_definition": "control_minus_candidate",
                            "key_structure_comparison": (candidate, control) == ("D", "C"), "metrics": metric_results,
                            "domain_mean_gain_pp": domain_gains, "seed_mean_gain_pp": seed_gains,
                            "seed_metric_gains": {str(s): {m: finite_mean(r[f"gain_{m}"] for r in rows if r["seed"] == s) for m in PAIRED_METRICS} for s in SEEDS},
                            "domain_component_gains": {d: {m: finite_mean(r[f"gain_{m}"] for r in rows if r["evaluated_domain"] == d) for m in SHAPE_METRICS} for d in domains},
                            "positive_domain_count": sum(v > 0 for v in domain_gains.values()),
                            "positive_domain_seed_pairs": sum(r["gain_mape_percent"] > 0 for r in rows),
                            "negative_domain_seed_pairs": [{"domain": r["evaluated_domain"], "seed": r["seed"], "gain_pp": r["gain_mape_percent"]} for r in rows if r["gain_mape_percent"] < 0],
                            "tau_conflicts_with_positive_primary": [t for t in TAUS if metric_results["mape_percent"]["mean_gain"] > 0 and metric_results[f"tau{t}_mape_percent"]["mean_gain"] < 0],
                            "evidence_strength": "中：两种子与多数开发域方向一致，仍是反复使用的开发数据" if all(v > 0 for v in seed_gains.values()) and sum(v > 0 for v in domain_gains.values()) >= 3 else "低：未出现两种子及多数开发域一致改善",
                            "automatic_promotion_or_additional_training": False})
    return {"primary": "equal_four_inner_domains_then_equal_two_seeds", "tau": "record offset, array index99+tau",
            "confidence_intervals": "NOT_COMPUTED", "comparisons": comparisons, "strict_prefix_validity": False}


def report_text(arm_rows, comparisons, improvement, counts, lock_sha):
    lines = ["# 早期参考条件化差分调制：冻结匹配实验结果", "", "**本轮检验结构假设，不预设有效或新颖。** 数据仍为既有加工 L；前缀上游血缘风险没有被本轮共享输入或模型对照消除。", "",
             "## 执行与验收", "", f"正式训练完成 {counts['formal_complete']}、失败 {counts['formal_failed']}、未启动 {counts['formal_not_started']}；inner 评估完成 {counts['inner_assessments_complete']}。",
             f"真实数据调试优化更新 {counts['debug_optimizer_updates']}；人工合成输入更新 {counts['synthetic_optimizer_updates']}，两者单列。实际优化器尝试 {counts['actual_optimizer_step_attempts']}，有效轨迹尝试 {counts['effective_optimizer_step_attempts']}；实际成功更新 {counts['actual_successful_optimizer_updates']}，有效成功更新 {counts['effective_successful_optimizer_updates']}。",
             f"AMP 跳过：实际 {counts['actual_amp_skipped_steps']}、有效轨迹 {counts['effective_amp_skipped_steps']}；失败执行尝试 {counts['failed_attempt_count']}，丢弃或重放尝试 {counts['discarded_or_replayed_step_attempts']}。失败尝试与最终未完成的训练单元不混为同一数量。",
             "全部 32 个 source checkpoint 选定后才统一进行 inner；四臂、两种子的电池/标签/mask 相同，共同 epoch 训练顺序相同，所声明条件模块的梯度路径已由训练收据验证。独立 NumPy float64 复算保存预测；无新增训练、推理、校准或 outer。",
             f"执行锁 SHA256：`{lock_sha}`。", "", "## 主指标与五项比较", "", "MAPE 单位为百分数；MAE、RMSE 为真实 SOH。先对每电池有效未来记录评分，再四域、两种子等权。RMSE 为电池内开根再平均，不是所有点混合的 RMSE。source-validation 仅为已参与选权重的补充描述，不是 OOF 确认。", "",
             "| 臂 | 全轨迹 MAPE (%) | MAE | RMSE |", "|---|---:|---:|---:|"]
    for row in arm_rows:
        if row["phase"] == "inner":
            lines.append(f"| {row['arm']} | {fmt(row['mape_percent'])} | {fmt(row['mae'])} | {fmt(row['rmse'])} |")
    meaning = {("D", "A"): "完整调制相对原差分模型", ("D", "B"): "早期参考在 SOH 条件调制后的增量", ("D", "C"): "关键结构比较：同输入、参数、初值的乘法与加法", ("C", "A"): "加性参考控制相对原差分模型", ("B", "A"): "SOH 条件化与额外参数的合并效应"}
    for comp in comparisons["comparisons"]:
        cand, ctrl = comp["candidate"], comp["control"]
        paired = next(r for r in improvement if r["candidate"] == cand and r["control"] == ctrl and r["domain"] == "ALL_FOUR_INNER_DOMAINS" and r["seed_pairing"] == "mean_two_seeds_same_battery" and r["metric"] == "mape_percent")
        lines.extend(["", f"### {cand} 对 {ctrl}：{meaning[(cand, ctrl)]}", "",
                      f"收益为对照减候选：MAPE **{fmt(comp['metrics']['mape_percent']['mean_gain'])} pp**；MAE {fmt(comp['metrics']['mae']['mean_gain'])}；RMSE {fmt(comp['metrics']['rmse']['mean_gain'])}。",
                      "种子等域收益：" + "；".join(f"{s}={fmt(v)} pp" for s, v in comp["seed_mean_gain_pp"].items()) + f"。四域中 {comp['positive_domain_count']} 域改善，8 个域×种子对中 {comp['positive_domain_seed_pairs']} 个改善。",
                      "各域两种子平均：" + "；".join(f"{d}={fmt(v)} pp" for d, v in comp["domain_mean_gain_pp"].items()) + "。",
                      f"同一电池先平均两种子增益，改善 {paired['improved_batteries']}/{paired['paired_battery_count']}（{fmt(paired['improved_fraction'])}）；重复种子没有充当独立电池。",
                      "反例：" + ("；".join(f"{r['domain']}/seed{r['seed']}={fmt(r['gain_pp'])} pp" for r in comp["negative_domain_seed_pairs"]) or "未出现域×种子整体 MAPE 恶化，但不能推断每电池、每时距改善") + "。",
                      "固定记录偏移：" + "；".join(f"τ{t}={fmt(comp['metrics'][f'tau{t}_mape_percent']['mean_gain'])} pp（支持 {comp['metrics'][f'tau{t}_mape_percent']['supported_domain_seed_pairs']}/8 对、{comp['metrics'][f'tau{t}_mape_percent']['paired_battery_seed_observations']} 电池种子观测）" for t in TAUS) + "。",
                      "总体正向但固定距离反向：" + ("、".join(f"τ{t}" for t in comp["tau_conflicts_with_positive_primary"]) or "未观察到；无支持不计改善") + "。",
                      "证据强度：" + comp["evidence_strength"] + "。"])
    by_pair = {(c["candidate"], c["control"]): c for c in comparisons["comparisons"]}
    gains = {ctrl: by_pair[("D", ctrl)]["metrics"]["mape_percent"]["mean_gain"] for ctrl in ("A", "B", "C")}
    lines.extend(["", "## 水平偏差与残余误差", "", "对每电池、每种子、同一全未来评分支持，定义真实 SOH 误差 e，b=mean(e)，r=e−b；MSE=b²+mean(r²)。水平项=b²，残余项=mean(r²)。先按种子计算平方项，再平均，避免种子间正负偏差抵消。该分解不证明电化学形状机制；b 可能包含斜率和未来长度影响，不只是预测起点截距。", "",
                  "以下为两种子平均的收益（对照减 D），单位 SOH²。正水平/残余收益分别代表该项降低；负值保留，不截为零。MSE 份额不作为 MAPE 收益份额。", "",
                  "| 域 | 比较 | 水平项收益 | 残余项收益 | 总 MSE 收益 |", "|---|---|---:|---:|---:|"])
    for ctrl in ("A", "B", "C"):
        comp = by_pair[("D", ctrl)]
        for domain, components in comp["domain_component_gains"].items():
            lines.append(f"| {domain} | D/{ctrl} | {components['level_mse']:.9g} | {components['shape_mse']:.9g} | {components['mse']:.9g} |")
    lines.append("")
    for ctrl in ("A", "B", "C"):
        comp = by_pair[("D", ctrl)]
        for domain, components in comp["domain_component_gains"].items():
            if domain not in {"MATR", "Stanford_2"}:
                continue
            level, shape, total = (components[m] for m in ("level_mse", "shape_mse", "mse"))
            if level > 0 and shape > 0:
                text = "水平项与残余项均改善"
            elif level < 0 and shape > 0:
                text = "残余项改善、水平项恶化；" + ("残余改善更大，净 MSE 改善" if total > 0 else "水平恶化更大，净 MSE 恶化" if total < 0 else "两项恰好抵消")
            elif level > 0 and shape < 0:
                text = "水平项改善、残余项恶化；" + ("水平改善更大，净 MSE 改善" if total > 0 else "残余恶化更大，净 MSE 恶化" if total < 0 else "两项恰好抵消")
            elif level < 0 and shape < 0:
                text = "水平项与残余项均恶化"
            else:
                text = "至少一项为零，按上表保留各分量"
            lines.append(f"{domain} 的 D/{ctrl}：{text}。这是两种子平均的 MSE 归因，种子方向和 MAPE 不能由这句话替代。")
    lines.extend(["", "完整逐域、逐种子 signed bias、mean absolute bias、RMS bias 以及残余分解见 `ARM_DOMAIN_SEED_METRICS.csv`；平均 signed bias 接近零不代表逐电池无偏。MATR 与 Stanford 的描述必须以本轮分量为准，不能照搬旧 R2/R3 的方向。", "",
                  "## 本轮可以解释到哪里", "",
                  f"D 相对 A/B/C 的总体 MAPE 净收益依次为 {fmt(gains['A'])}、{fmt(gains['B'])}、{fmt(gains['C'])} pp。只有 D/C 的比较直接检验在相同输入、注册参数和初始化下用乘法替换加法；D/A 单独不能区分额外容量、条件信息和交互。B 与 D 注册参数相同，但参考输入权重不活跃，有效容量不保证相同。"])
    if all(v > 0 for v in gains.values()):
        lines.append("本轮总体指标支持保留乘性结构作为候选，但需结合上述域、种子、近远端和逐电池反例；总体正收益本身不构成稳定泛化、部署有效或新颖性证明。")
    elif gains["A"] > 0 and gains["C"] <= 0:
        lines.append("D 虽超过原差分 A，却未超过同输入加性 C；不能将收益归因于乘性交互的独立必要性。")
    elif gains["A"] > 0 and gains["B"] <= 0:
        lines.append("D 虽超过原差分 A，却未超过 SOH 条件 B；早期参考条件没有获得独立总体增量支持。")
    else:
        lines.append("D 未超过原差分 A，或关键对照没有形成一致增量；保留负结果，不用局部域或某一时距替代主指标。")
    lines.extend(["", "## 优势、风险与停止边界", "", "优势：只改变条件交互模块，保留原差分、physical、history、head、anchor、损失和训练合同；C/D 匹配输入、参数与初值；保留所有指定域、种子及逐电池支持，独立复算完整预测。",
                  "风险：既有加工 L 的严格前缀可用性未建立，共享风险不假定抵消；重复开发域和两个训练种子不是独立外部泛化证据。乘法/加法会改变优化条件；零输出初始化使部分上游梯度首步为零，后续非零梯度仅证明路径活跃，不证明机制必要。TCN 可学习常数使参考条件可能利用常数特征，不能声称完全排除了参考的直接预测作用。",
                  "可写：本轮合同下 A/B/C/D 的匹配预测差异、水平/残余分解及反例。不可写：模型新颖性已证、绝对信息丢失的因果解释成立、真实部署有效、严格前缀第二步或 outer 已完成。实现与工件复算置信度高；跨合同机制或因果解释置信度低。",
                  "本轮完成后停止；不自动增加种子、替换数据、训练更多模块、运行 outer 或启动严格前缀第二步。后续仅可据本轮确实观察到的局限提出针对性假设，不以更复杂网络代替证据。"])
    return "\n".join(lines) + "\n"


def finalize(lock_path=None):
    import run_n36_reference_modulation as api
    lock, lock_sha = api.verify_lock(lock_path or api.LOCK)
    own = Path(__file__).resolve().relative_to(ROOT).as_posix()
    if lock.get("source_code_sha256", {}).get(own) != api.sha(Path(__file__)):
        raise RuntimeError("FINALIZER_NOT_FROZEN_BEFORE_TRAINING")
    source = api.source_barrier(lock, lock_sha)
    inner = [api.checked_receipt(u, lock_sha, "inner") for u in lock["units"]]
    if len(source) != 32 or len(inner) != 32 or len(lock["units"]) != 32:
        raise RuntimeError("COMPLETE_32_SOURCE_AND_INNER_RECEIPT_BARRIER_REQUIRED")
    # All receipt/artifact checks complete before any private prediction read.
    orders = verify_training_orders(api, lock["units"], source)
    counts = execution_accounting(api, lock, lock_sha, source)
    counts["inner_assessments_complete"] = len(inner)
    cohort, recomputation, domain_rows, inner_rows, private_rows = {}, [], [], {}, []
    for unit, src, inn in zip(lock["units"], source, inner):
        for phase, receipt in (("source_validation", src), ("inner", inn)):
            path = api.private_run(unit) / phase / "predictions_labels_masks.npz"
            with np.load(path, allow_pickle=False) as pack:
                names = ("prediction", "target", "mask", "battery_id", "dataset")
                if not set(names).issubset(pack.files):
                    raise RuntimeError("MISSING_REQUIRED_PREDICTION_ARRAY")
                prediction, target, mask, ids, domains = (pack[n] for n in names)
                fingerprint = cohort_hash(target, mask, ids, domains)
                group = (phase, api.taskname(unit["task"]))
                if group in cohort and cohort[group] != fingerprint:
                    raise RuntimeError("FOUR_ARM_OR_TWO_SEED_TARGET_MASK_COHORT_MISMATCH")
                cohort[group] = fingerprint
                rows = enrich_rows(prediction, target, mask, ids, domains)
                stored_count = len(ids)
            overall = independent_summary(rows)
            discrepancy = assert_summary(overall, receipt[phase]["overall"])
            expected = receipt[phase]["by_domain"]
            if set(expected) != {r["dataset"] for r in rows}:
                raise RuntimeError("RECEIPT_DOMAIN_SUPPORT_CHANGED")
            for domain in sorted(expected):
                selected = [r for r in rows if r["dataset"] == domain]
                summary = independent_summary(selected)
                difference = assert_summary(summary, expected[domain])
                discrepancy = {k: max(discrepancy[k], difference[k]) for k in discrepancy}
                domain_rows.append({"phase": phase, "arm": unit["arm"], "seed": int(unit["seed"]),
                                    "task": api.taskname(unit["task"]), **unit["task"], "evaluated_domain": domain,
                                    "mape_percent": summary["dataset_macro_mape_percent"], **summary, **component_summary(selected)})
            if phase == "inner":
                if set(expected) != {unit["task"]["inner_holdout"]}:
                    raise RuntimeError("UNEXPECTED_INNER_DOMAIN")
                inner_rows.setdefault((unit["arm"], int(unit["seed"])), []).extend(rows)
            private_rows.extend({"phase": phase, "arm": unit["arm"], "seed": int(unit["seed"]),
                                 "task": api.taskname(unit["task"]), **r} for r in rows)
            recomputation.append({"unit_id": unit["unit_id"], "phase": phase, "prediction_artifact_sha256": api.sha(path),
                                  "cohort_target_mask_sha256": fingerprint, "saved_batteries": stored_count,
                                  "scored_batteries": len(rows), "zero_future_support_batteries": stored_count - len(rows),
                                  "valid_future_points": sum(r["valid_points"] for r in rows), "passed": True,
                                  "max_mse_identity_absolute_error": max(r["mse_identity_absolute_error"] for r in rows), **discrepancy})
    comparison_rows = []
    lookup = {(r["phase"], r["arm"], r["task"], r["seed"], r["evaluated_domain"]): r for r in domain_rows}
    for candidate, control in COMPARISONS:
        for row in [r for r in domain_rows if r["arm"] == candidate]:
            base = lookup[(row["phase"], control, row["task"], row["seed"], row["evaluated_domain"])]
            if row["battery_count"] != base["battery_count"]:
                raise RuntimeError("DOMAIN_BATTERY_SUPPORT_MISMATCH")
            out = {k: row[k] for k in ("phase", "seed", "task", "outer_fold", "inner_holdout", "evaluated_domain", "battery_count")}
            out.update(candidate=candidate, control=control)
            for m in PAIRED_METRICS:
                out.update({f"candidate_{m}": row[m], f"control_{m}": base[m], f"gain_{m}": base[m] - row[m]})
                support = m.replace("_mape_percent", "_valid_battery_count")
                if m.endswith("_mape_percent") and m != "mape_percent" and support in row:
                    if row[support] != base[support]:
                        raise RuntimeError("PAIRED_HORIZON_SUPPORT_MISMATCH")
                    out[support] = row[support]
            out["mse_gain_identity_absolute_error"] = abs(out["gain_mse"] - out["gain_level_mse"] - out["gain_shape_mse"])
            if out["mse_gain_identity_absolute_error"] > 1e-12 * max(1.0, abs(out["gain_mse"])):
                raise RuntimeError("PAIRED_MSE_GAIN_IDENTITY_FAILED")
            comparison_rows.append(out)
    arm_overall = []
    for phase in ("source_validation", "inner"):
        for arm in ARMS:
            selected = [r for r in domain_rows if r["phase"] == phase and r["arm"] == arm]
            groups = {}
            for row in selected:
                groups.setdefault((row["task"], row["seed"]), []).append(row)
            if len(groups) != 8 or (phase == "inner" and len(selected) != 8):
                raise RuntimeError("PRIMARY_ARM_REQUIRES_EIGHT_TASK_SEED_PAIRS")
            means = {m: finite_mean(finite_mean(r[m] for r in rows) for rows in groups.values()) for m in PAIRED_METRICS}
            supports = {}
            for m in ERROR_METRICS:
                if m == "mape_percent" or not m.endswith("_mape_percent"):
                    continue
                key = m.replace("_mape_percent", "_valid_battery_count")
                supports[m.replace("_mape_percent", "_supported_domain_seed_pairs")] = sum(math.isfinite(r[m]) for r in selected)
                supports[m.replace("_mape_percent", "_battery_seed_observations")] = sum(r[key] for r in selected)
            arm_overall.append({"phase": phase, "arm": arm, "task_seed_pairs": len(groups), "domain_seed_pairs": len(selected),
                                "aggregation": "equal_four_inner_domains_two_seeds" if phase == "inner" else "equal_source_domains_within_task_then_equal_task_seed",
                                "battery_seed_observations": sum(r["battery_count"] for r in selected),
                                "rms_bias_real_soh": math.sqrt(max(0.0, means["level_mse"])), **means, **supports})
    comparisons = comparison_summary(comparison_rows)
    improvement, private_pairs = paired_battery_summaries(inner_rows)
    public = api.PUBLIC
    csvwrite(public / "ARM_DOMAIN_SEED_METRICS.csv", domain_rows)
    csvwrite(public / "ARM_OVERALL_METRICS.csv", arm_overall)
    csvwrite(public / "FIVE_COMPARISONS_DOMAIN_SEED.csv", comparison_rows)
    csvwrite(public / "PER_BATTERY_IMPROVEMENT_SUMMARY.csv", improvement)
    csvwrite(api.PRIVATE / "finalization/PER_BATTERY_METRICS_AND_LEVEL_SHAPE.csv", private_rows)
    csvwrite(api.PRIVATE / "finalization/PER_BATTERY_PAIRED_METRICS.csv", private_pairs)
    api.jwrite(public / "FIVE_COMPARISONS_OVERALL.json", comparisons)
    report = api.ROOT / "report/n36_reference_modulation/RESULTS_REPORT.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(report_text(arm_overall, comparisons, improvement, counts, lock_sha), encoding="utf-8", newline="\n")
    evidence = {"status": "PASS_COMPLETE_32_REFERENCE_MODULATION", "scope": lock["scope"], "lock_sha256": lock_sha,
                "counts": counts, "independent_backend": "NumPy_float64", "mape_tolerance_pp": MAPE_ATOL_PP,
                "real_soh_metric_tolerance": SOH_ATOL, "future_mask": "saved mask AND decoded_target>0.01; records0:100 excluded",
                "training_order_prefix_checks": orders, "unit_recomputations": recomputation,
                "level_shape_definition": "per battery per seed full-future MSE=bias**2+mean((error-bias)**2); real SOH units",
                "mse_components_are_not_mape_gain_shares": True,
                "cross_seed_pairing": "average gains within same domain and battery before improvement fraction",
                "confidence_intervals": "NOT_COMPUTED", "new_training_or_inference": False, "outer_evaluated": False,
                "private_ids_or_labels_published": False, "strict_prefix_deployment_validity_established": False,
                "shared_preprocessing_risk_cancels": "NOT_ASSUMED", "automatic_promotion_or_extra_training": False,
                "public_artifact_sha256": {p.name: api.sha(p) for p in (public / "ARM_DOMAIN_SEED_METRICS.csv",
                    public / "ARM_OVERALL_METRICS.csv", public / "FIVE_COMPARISONS_DOMAIN_SEED.csv",
                    public / "PER_BATTERY_IMPROVEMENT_SUMMARY.csv", public / "FIVE_COMPARISONS_OVERALL.json", report)}}
    api.jwrite(public / "RECOMPUTATION.json", evidence)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path)
    result = finalize(parser.parse_args().lock)
    print(json.dumps({"status": result["status"], "counts": result["counts"]}), flush=True)


if __name__ == "__main__":
    main()

"""Pure, preregistered A/B/C research exits; never selects an inner winner.

Thresholds belong to this finite-budget research round. They are neither
statistical theorems nor the historical P1 MAPE gates. Missing configurations,
budget limitations, and source identifiability restrict specific conclusions.
"""
from __future__ import annotations

from decimal import Decimal
import math

from .readout import MODELS, SEEDS, TASKS, mean


THRESHOLDS = {"A_D_vs_N_full_relative_gain_min": .02, "A_near_relative_worsening_max": .05,
              "B_H_vs_G_full_relative_gain_min": .01, "B_H_vs_N_near_relative_worsening_max": .02,
              "both_seed_directions_strictly_improved": True, "improved_domains_min": 3,
              "expected_domains": 4, "max_epochs": 80, "budget_limited_best_epoch_min": 76}


def decimal(value):
    return Decimal(str(value))


def relative_gain(candidate, reference):
    if candidate is None or reference is None or reference <= 0:
        return None
    return float((decimal(reference) - decimal(candidate)) / decimal(reference))


def better(candidate, reference):
    return candidate is not None and reference is not None and decimal(candidate) < decimal(reference)


def within(candidate, reference, maximum):
    if candidate is None or reference is None:
        return False
    return decimal(candidate) <= decimal(reference) * (Decimal(1) + decimal(maximum))


def training_ledger(receipts):
    """Preserve the full 24-unit identity, actual epochs and budget evidence."""
    expected = {(task, arm, seed) for task in TASKS for arm in ("N", "A", "D") for seed in SEEDS}
    indexed = {}
    for receipt in receipts:
        key = receipt.get("task"), receipt.get("arm"), receipt.get("seed")
        if key not in expected or key in indexed:
            raise ValueError("DUPLICATE_OR_UNREGISTERED_TRAINING_RECEIPT")
        epochs = receipt.get("epochs_ran", receipt.get("completed_epochs", receipt.get("epochs_completed", receipt.get("epochs"))))
        best = receipt.get("best_epoch")
        if epochs is not None and (type(epochs) is not int or not 0 <= epochs <= 80):
            raise ValueError("ACTUAL_EPOCHS_MUST_BE_INTEGER_WITHIN_FROZEN_80_BUDGET")
        if best is not None and (type(best) is not int or epochs is None or not 1 <= best <= epochs):
            raise ValueError("BEST_EPOCH_MUST_BE_WITHIN_COMPLETED_EPOCHS")
        computed_budget_limited = bool(epochs == 80 and best is not None and best >= 76)
        if "budget_limited" in receipt and (type(receipt["budget_limited"]) is not bool or
                                           receipt["budget_limited"] != computed_budget_limited):
            raise ValueError("RECEIPT_BUDGET_LIMITED_FLAG_INCONSISTENT_WITH_ACTUAL_EPOCHS")
        complete = receipt.get("status") == "COMPLETE" and epochs is not None and best is not None
        indexed[key] = dict(task=key[0], arm=key[1], seed=key[2], status=receipt.get("status", "UNKNOWN"),
            complete=complete, epochs_ran=epochs, best_epoch=best,
            hit_epoch_budget=epochs == 80, budget_limited=computed_budget_limited,
            source_native_mae=receipt.get("source_native_mae", receipt.get("best_source_mae",
                receipt.get("source_validation", {}).get("full", {}).get("mae"))),
            seconds=receipt.get("seconds"), effective_successful_updates=receipt.get("effective_successful_updates"),
            effective_step_attempts=receipt.get("effective_step_attempts"),
            effective_amp_skips=receipt.get("effective_amp_skips"),
            skipped_empty_batches=receipt.get("skipped_empty_batches"), fit_process_attempts=receipt.get("fit_process_attempts"),
            selected_checkpoint_sha256=receipt.get("selected_checkpoint_sha256"))
    return [indexed.get(key, dict(task=key[0], arm=key[1], seed=key[2], status="MISSING", complete=False,
             epochs_ran=None, best_epoch=None, hit_epoch_budget=False, budget_limited=False,
             source_native_mae=None, seconds=None, effective_successful_updates=None,
             effective_step_attempts=None, effective_amp_skips=None, skipped_empty_batches=None,
             fit_process_attempts=None, selected_checkpoint_sha256=None)) for key in sorted(expected)]


def _control_contexts(selections):
    if isinstance(selections, dict):
        if isinstance(selections.get("contexts"), dict):
            return selections["contexts"]
        return {task: selections[task] for task in TASKS if task in selections}
    return {record["task"]: record for record in selections}


def _H_info(selection):
    result = selection.get("H", selection.get("methods", {}).get("H", {}))
    degenerate = result.get("degenerate", result.get("degenerated", result.get("fallback_to_G")))
    near, far = result.get("lambda_near"), result.get("lambda_far")
    if near is None:
        near = result.get("selected", {}).get("lambda_near")
    if far is None:
        far = result.get("selected", {}).get("lambda_far")
    return dict(degenerate=degenerate, reason=result.get("reason", result.get("degeneration_reason")),
                lambda_near=near, lambda_far=far, nonconstant=near is not None and far is not None and near != far)


def decide(overall, domain_rows, *, neural_receipts, control_selections, common_support_valid):
    """Return effect sizes, all gate conditions, limitations, and a concrete exit.

    'B' records the practical preregistered threshold. Its interpretation is
    further qualified by ordinary calibration, fixed-three-domain far direction,
    source identifiability, and genuinely nonconstant selected weights.
    """
    ledger = training_ledger(neural_receipts)
    complete = all(row["complete"] for row in ledger)
    relevant_budget = [dict(task=row["task"], arm=row["arm"], seed=row["seed"])
                       for row in ledger if row["arm"] in ("N", "D") and row["budget_limited"]]
    any_budget = [dict(task=row["task"], arm=row["arm"], seed=row["seed"])
                  for row in ledger if row["budget_limited"]]
    values = {}
    for row in overall:
        if row["phase"] != "inner":
            continue
        key = row["population"], row["sensitivity"], row["model"], row["window"], row["seed"]
        if key in values:
            raise ValueError("DUPLICATE_INNER_AGGREGATE")
        value = row["mae"]
        if value is not None and (not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0):
            raise ValueError("FINITE_NONNEGATIVE_NATIVE_MAE_REQUIRED")
        values[key] = value

    def risk(model, window="full", seed="mean", population="all", sensitivity="four_domains"):
        return values.get((population, sensitivity, model, window, seed))

    def domain_effects(candidate, reference):
        result = {}
        for task in TASKS:
            domain = task.split("__inner_", 1)[1]
            model_values = {}
            for model in (candidate, reference):
                rows = [row for row in domain_rows if row["phase"] == "inner" and row["population"] == "all"
                        and row["window"] == "full" and row["task"] == task and row["domain"] == domain
                        and row["model"] == model]
                model_values[model] = mean(row["mae"] for row in rows) if {row["seed"] for row in rows} == set(SEEDS) else None
            result[domain] = dict(candidate=model_values[candidate], reference=model_values[reference],
                                  improved=better(model_values[candidate], model_values[reference]))
        return result

    a_domains, b_domains = domain_effects("D", "N"), domain_effects("H", "G")
    a_gain = relative_gain(risk("D"), risk("N"))
    b_gain = relative_gain(risk("H"), risk("G"))
    a_conditions = dict(full_gain_at_least_2pct=a_gain is not None and decimal(a_gain) >= decimal(.02),
        both_seed_directions_improve=all(better(risk("D", seed=seed), risk("N", seed=seed)) for seed in SEEDS),
        at_least_3_of_4_domains_improve=sum(row["improved"] for row in a_domains.values()) >= 3,
        near_worsening_at_most_5pct=within(risk("D", "near"), risk("N", "near"), .05))
    b_conditions = dict(full_gain_at_least_1pct=b_gain is not None and decimal(b_gain) >= decimal(.01),
        both_seed_directions_improve=all(better(risk("H", seed=seed), risk("G", seed=seed)) for seed in SEEDS),
        at_least_3_of_4_domains_improve=sum(row["improved"] for row in b_domains.values()) >= 3,
        near_vs_N_worsening_at_most_2pct=within(risk("H", "near"), risk("N", "near"), .02))
    expected_keys = {(population, sensitivity, model, window, seed)
                     for population in ("all", "B_joint") for sensitivity in ("four_domains", "exclude_Tongji")
                     for model in MODELS for window in ("full", "near", "mid", "far")
                     for seed in ((*SEEDS, "mean") if not model.startswith("Ridge-") else (None, "mean"))}
    table_complete = expected_keys <= set(values)
    full_rows = [row for row in domain_rows if row["phase"] == "inner" and row["population"] == "all"
                 and row["window"] == "full"]
    positive_full = bool(full_rows) and all(row.get("batteries", 0) > 0 and row.get("points", 0) > 0 for row in full_rows)
    public_valid = common_support_valid is True and table_complete and positive_full
    h_contexts = _control_contexts(control_selections)
    h_info = {task: _H_info(h_contexts.get(task, {})) for task in TASKS}
    h_identified = all(info["degenerate"] is False for info in h_info.values())
    h_nonconstant = any(info["nonconstant"] for info in h_info.values())
    lower_CN, lower_CD = better(risk("H"), risk("C_N")), better(risk("H"), risk("C_D"))
    far_drop = better(risk("H", "far", population="B_joint", sensitivity="exclude_Tongji"),
                      risk("N", "far", population="B_joint", sensitivity="exclude_Tongji"))
    b_further = dict(B_joint_far_improves_vs_N_excluding_Tongji=far_drop,
        full_error_below_C_N=lower_CN, full_error_below_C_D=lower_CD,
        all_context_source_parameters_identified=h_identified, any_selected_H_weight_nonconstant=h_nonconstant)
    a_threshold, b_threshold = all(a_conditions.values()), all(b_conditions.values())
    complete_eligible = complete and public_valid
    a_eligible = complete_eligible and not relevant_budget
    b_eligible = a_eligible and h_identified
    calibration_sufficient = (not lower_CN or not lower_CD) and risk("H") is not None
    b_extra = b_threshold and all(b_further.values())
    if not complete_eligible:
        primary, scope = "UNRESOLVED_INCOMPLETE", "缺少匹配配置或公共评分支持，相关出口未决；保留已完成单元。"
    elif b_threshold and b_eligible:
        primary = "B"
        scope = "达到跨度利用实用门槛。" + ("普通校准足够；不把该收益包装成额外跨度机制。" if calibration_sufficient else
                 "跨跨度额外预测价值仍存在。" if b_extra else "进一步保护条件尚未全部满足，机制研究范围仍受限。")
    elif a_threshold and a_eligible:
        primary, scope = "A", "D 达到受控表示的稳定全程增量门槛。"
    elif relevant_budget:
        primary, scope = "UNRESOLVED_BUDGET_LIMITED", "N/D 相关配置在 80 轮上限且最佳位于最后五轮，相应问题预算内未决；不自动追加训练。"
    elif not h_identified:
        primary, scope = "UNRESOLVED_H_SOURCE_SUPPORT", "H 在部分 source context 退化或记录不完整，跨度利用问题未决；不能解释为 D 无信息。"
    elif calibration_sufficient and not a_threshold:
        primary, scope = "C", "当前 D 无稳定全程增量，H 未超出普通校准；结束当前 fixed-first5 D 支线。"
    elif not a_threshold and not better(risk("H"), risk("G")):
        primary, scope = "C", "当前 D 无稳定全程增量，H 不优于常数融合；结束当前 fixed-first5 D 支线。"
    else:
        primary, scope = "SUBTHRESHOLD_EFFECT", "H 存在部分增量但未达到预定实用门槛；完整保留效应量，不追加 seed、改节点或删数据争取通过。"
    raw_D_penalty = risk("D") - risk("N") if risk("D") is not None and risk("N") is not None else None
    calibrated_D_penalty = risk("C_D") - risk("C_N") if risk("C_D") is not None and risk("C_N") is not None else None
    calibration_effects = dict(C_N_vs_N_relative_gain=relative_gain(risk("C_N"), risk("N")),
        C_D_vs_D_relative_gain=relative_gain(risk("C_D"), risk("D")),
        C_D_vs_C_N_relative_gain=relative_gain(risk("C_D"), risk("C_N")),
        raw_D_minus_N_native_MAE=raw_D_penalty, calibrated_C_D_minus_C_N_native_MAE=calibrated_D_penalty,
        fraction_of_D_penalty_removed_by_symmetric_calibration=(raw_D_penalty - calibrated_D_penalty) / raw_D_penalty
            if raw_D_penalty is not None and raw_D_penalty > 0 and calibrated_D_penalty is not None else None)
    q1 = ("Q1：通过对称 source-only 偏移校准比较 C_N−N、C_D−D、C_D−C_N；" +
          ("D 原始全程误差代价及校准后剩余代价的数值见 calibration_effects。" if raw_D_penalty is not None and raw_D_penalty > 0 else
           "本轮 D 没有正的平均全程误差代价，不能沿用旧模型的代价前提。") +
          ("普通校准已达到或优于 H 的完整误差。" if calibration_sufficient else
           "H 的完整误差同时低于 C_N 和 C_D。"))
    if not complete_eligible:
        q1 += "匹配矩阵或公共支持未完整，以上方向仅是已完成开发结果，不能作完整出口判断。"
    if relevant_budget:
        q1 += "N/D 相关训练明显受预算限制，当前信息表达的充分性仍未决。"
    q2 = "Q2：" + scope
    return dict(status="COMPLETE" if complete_eligible else "PARTIAL", primary_exit=primary,
        interpretation=scope, thresholds=THRESHOLDS, A=dict(threshold_met=a_threshold, eligible=a_eligible,
        conditions=a_conditions, full_relative_gain=a_gain, domain_effects=a_domains),
        B=dict(threshold_met=b_threshold, eligible=b_eligible, conditions=b_conditions,
        full_relative_gain=b_gain, domain_effects=b_domains, further_checks=b_further,
        extra_span_value_supported=b_extra and b_eligible),
        both_A_and_B_thresholds_met=a_threshold and b_threshold,
        ordinary_calibration_sufficient=calibration_sufficient, calibration_effects=calibration_effects,
        training_ledger=ledger, complete_24_neural_configs=complete, common_scoring_support_valid=public_valid,
        all_budget_limited_units=any_budget, N_D_budget_limited_units=relevant_budget,
        H_source_identifiability=h_info, Q1=q1, Q2=q2,
        next_branch=("prefix_dynamic_information_with_near_cost_control" if b_extra and b_eligible else
                     "retain_D_as_effective_representation" if primary == "A" else
                     "retain_N_and_simple_controls_close_fixed_first5_D" if primary == "C" else
                     "retain_effect_sizes_and_specific_unresolved_scope"),
        old_P1_NO_GO_unchanged=True, physical_causality_proven=False, algorithmic_novelty_proven=False,
        outer_scored=False, extra_seeds_authorized=False)

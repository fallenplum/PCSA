"""Post-lock historical AdamW SR111 reference under the current F0 scorer.

This is a secondary reference with different optimizer, objective aggregation
and budget. It does not become a sixth main training arm. No fitting, checkpoint
selection or historical CSV reuse occurs. All 15 main targets must be complete.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import math
from pathlib import Path, PurePosixPath
import sys

sys.dont_write_bytecode = True
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
GUARD_SHA = "53df1be414980032ca02a214540901bfeec2331c259e21936467dddf772f9b77"
GUARD_PATH = HERE / "analyze_local_only.py"
if hashlib.sha256(GUARD_PATH.read_bytes()).hexdigest() != GUARD_SHA:
    raise ValueError("CERTIFIED_POST_LOCK_MAIN_COMPLETION_GUARD_CHANGED")
_spec = importlib.util.spec_from_file_location("fixed_f0_completion_guard_for_historical_reference", GUARD_PATH)
guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)
OLD_STAGE = "viq_only_10lodo_representation_head_mechanism_v1"
LABEL = "HISTORICAL_CENTRAL_ADAMW_SR111"
SCOPE = "historicalsecondary_optimizer_objective_budget_different"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def authenticated_path(c, row, name):
    value = row[name + "_path"]
    relative = PurePosixPath(value)
    require(not relative.is_absolute() and "\\" not in value and ":" not in value,
            "AUTHENTICATED_ROOT_RELATIVE_HISTORICAL_PATH_REQUIRED")
    # The prior certified authority permits relative links into older runs.
    # SHA authentication applies to the resolved artifact, without rewriting it.
    path = c.ROOT / Path(*relative.parts)
    require(path.is_file() and c.sha(path) == row[name + "_sha256"], "HISTORICAL_ARTIFACT_SHA_CHANGED_" + name)
    return path


def load_bindings(c):
    path = c.ROOT / ".cache" / OLD_STAGE / "SOURCE_BINDINGS.json"
    registry = c.read(path)
    require(registry["status"] == "ALL120_PREVIOUS_SOURCE_IDENTITIES_AUTHENTICATED"
            and len(registry["units"]) == 120
            and registry.get("old_target_labels_used_for_new_selection", False) is False,
            "PREVIOUS_AUTHENTICATED_SOURCE_BINDINGS_REQUIRED")
    selected = [row for row in registry["units"]
                if row["encoder"] == "FLOW" and row["fold"] in c.FOLDS and int(row["seed"]) == c.SEED]
    require(len(selected) == 3 and {row["fold"] for row in selected} == set(c.FOLDS),
            "EXACT_THREE_FROZEN_FLOW_SEED2024_BINDINGS_REQUIRED")
    return sorted(selected, key=lambda row: c.FOLDS.index(row["fold"])), c.sha(path)


def restore_tolerance(row):
    values = row["restore_tolerance"]
    atol, rtol = float(values["atol"]), float(values["rtol"])
    require(math.isfinite(atol) and math.isfinite(rtol) and 0 <= atol <= 2e-6 and 0 <= rtol <= 1e-5,
            "REGISTERED_HISTORICAL_RESTORE_TOLERANCE_REQUIRED")
    return dict(atol=atol, rtol=rtol)


def compare_source_archive(path, queries, anchors, pack, row, evaluation):
    """Inspect keys first and fail on missing encoded target/support identity."""
    tolerance = restore_tolerance(row)
    with np.load(path, allow_pickle=False) as archive:
        members = list(archive.files)
        required = {"target_encoded", "score_mask", "ids", "domains"}
        require(required.issubset(members), "HISTORICAL_ENCODED_TARGET_MASK_AND_IDENTITIES_REQUIRED")
        query_keys = [name for name in ("queries", "query_predictions") if name in members]
        require(bool(query_keys), "HISTORICAL_ENCODED_128_QUERY_FIELD_REQUIRED")
        previous = archive[query_keys[0]]
        require(previous.shape == np.asarray(queries).shape and previous.shape[1] == 128
                and np.isfinite(previous).all(), "HISTORICAL_QUERY_GEOMETRY_OR_UNITS_CHANGED")
        for name in query_keys[1:]:
            require(np.array_equal(previous, archive[name]), "AMBIGUOUS_HISTORICAL_QUERY_ALIASES")
        np.testing.assert_allclose(queries, previous, **tolerance)
        for key in required:
            require(np.array_equal(archive[key], pack[key], equal_nan=archive[key].dtype.kind in "fc"),
                    "HISTORICAL_SOURCE_LABEL_SUPPORT_OR_IDENTITY_CHANGED_" + key)
        if "query_records" in members:
            require(np.array_equal(archive["query_records"], evaluation.c.QUERY), "HISTORICAL_QUERY_COORDINATES_CHANGED")
        if "prediction" in members:
            np.testing.assert_allclose(evaluation.interpolate_queries(queries), archive["prediction"], **tolerance)
        anchor_keys = [name for name in ("learned_anchor", "anchor", "anchors") if name in members]
        if anchor_keys:
            reference_anchor = archive[anchor_keys[0]].reshape(-1)
            require(reference_anchor.shape == np.asarray(anchors).reshape(-1).shape
                    and np.isfinite(reference_anchor).all(), "HISTORICAL_ANCHOR_GEOMETRY_CHANGED")
            for name in anchor_keys[1:]:
                require(np.array_equal(reference_anchor, archive[name].reshape(-1)), "AMBIGUOUS_HISTORICAL_ANCHOR_ALIASES")
            np.testing.assert_allclose(np.asarray(anchors).reshape(-1), reference_anchor, **tolerance)
        return dict(status="SOURCE_RESTORED_WITHIN_REGISTERED_TOLERANCE", tolerance=tolerance,
            query_field=query_keys[0], archive_members=members, anchor_field=anchor_keys[0] if anchor_keys else None,
            query_grid_present="query_records" in members,
            maximum_query_absolute_difference=float(np.max(np.abs(np.asarray(queries) - previous), initial=0)),
            exact_query_values_equal=bool(np.array_equal(queries, previous)),
            target_encoded_and_score_mask_exact=True, historical_native_units_inferred=False)


def historical_cost(fit, binding):
    keys = ("successful_updates", "optimizer_updates", "attempts", "amp_skips", "sample_presentations",
            "successful_sample_presentations", "auxiliary_input_presentations", "training_seconds", "validation_seconds",
            "main_future_label_presentations", "main_anchor_label_presentations",
            "auxiliary_future_label_presentations", "auxiliary_anchor_label_presentations", "peak_gpu_allocated_bytes")
    result = {key: fit.get(key) for key in keys}
    for value in result.values():
        require(value is None or isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value) and value >= 0, "FINITE_NONNEGATIVE_RECORDED_HISTORICAL_COST_REQUIRED")
    result.update(selected_update=binding["selected_update"], selected_update_is_not_total_updates=True,
                  missing_cost_fields=[key for key in keys if fit.get(key) is None],
                  cost_basis="explicit_authenticated_source_fit_receipt_fields_only")
    return result


def _comparison_rows(c, main, scores, fold, role):
    main_key = "source_fold_windows" if role == "source_validation" else "target_fold_windows"
    rows = []
    for window, values in scores.items():
        row = dict(fold=fold, role=role, window=window, seed=c.SEED, reference=LABEL, comparison_scope=SCOPE,
                   cells=values["cells"], points=values["points"], supported_domains=values["source_count"],
                   **{metric: values[metric] for metric in ("MAPE", "MAE", "RMSE")})
        for arm in c.ARMS:
            matched = [entry for entry in main[main_key] if entry["fold"] == fold and entry["arm"] == arm and entry["window"] == window]
            require(len(matched) == 1, "EXACT_MAIN_COMPARATOR_REQUIRED")
            matched = matched[0]
            require(matched["cells"] == values["cells"] and matched["points"] == values["points"],
                    "HISTORICAL_AND_MAIN_SCORING_SUPPORT_DIFFER")
            for metric in ("MAPE", "MAE", "RMSE"):
                row["main_" + arm + "_" + metric] = matched[metric]
                row["main_" + arm + "_minus_historical_" + metric] = matched[metric] - values[metric] if values[metric] is not None else None
        rows.append(row)
    return rows


def write_report(c, summary):
    lines = ["# 历史集中AdamW SR-111次要参照", "", "## 身份与范围", "",
        "本分析在F0全部15个主评价单元完成后，复用原FLOW、seed 2024的三个source-selected SR-111。权重经SOURCE_BINDINGS认证，source预测与旧归档按原登记容差核对，标签、mask和身份精确一致。新增训练、选模和超参数调整均为0。", "",
        "原集中AdamW训练与本轮matched-SGD及联邦训练的优化器、目标聚合方式和预算存在差异，因此该结果作为历史次要参照单列。F0五个主训练臂及原主报告保持原身份。", "",
        "## 当前统一评分下的目标域风险", "",
        "| 目标域 | 参照 | MAPE % | native MAE | native RMSE | 评分电池 | 合法点数 |", "|---|---|---:|---:|---:|---:|---:|"]
    for row in summary["rows"]:
        if row["role"] == "target" and row["window"] == "full":
            lines.append(f"| {row['fold']} | 历史AdamW SR-111 | {row['MAPE']:.6f} | {row['MAE']:.8f} | {row['RMSE']:.8f} | {row['cells']} | {row['points']} |")
            for arm in c.ARMS:
                lines.append(f"| {row['fold']} | F0 {arm} | {row['main_' + arm + '_MAPE']:.6f} | {row['main_' + arm + '_MAE']:.8f} | {row['main_' + arm + '_RMSE']:.8f} | {row['cells']} | {row['points']} |")
    lines.extend(["", "RMSE统一为逐电池开方后再域内平均。该数值来自当前scorer重算；历史CSV的聚合方式可能不同。正的main减historical差值表示历史参照误差更低。六窗口和source-validation的完整比较保存在聚合表。", "",
        "## 历史训练成本", "", "| 域 | selected update | 原记录总成功更新 | 原记录训练秒数 |", "|---|---:|---:|---:|"])
    for row in summary["certifications"]:
        cost = row["historical_cost"]
        updates = "NA" if cost["successful_updates"] is None else str(cost["successful_updates"])
        seconds = "NA" if cost["training_seconds"] is None else str(cost["training_seconds"])
        lines.append(f"| {row['fold']} | {cost['selected_update']} | {updates} | {seconds} |")
    lines.extend(["", "selected update仅表示选中位置。缺失的总更新、标签访问或耗时记录保留NA，预算比较需要原始完整receipt支持。", "",
        "## 解释边界", "",
        "优势在于相同模型信息、数据划分和合法评分支持下统一复算，可以检验对matched-SGD集中控制的结论是否受其训练方案限制。风险是历史参照与本轮主实验的训练过程未做单变量匹配，性能差异同时包含优化器、目标归一化、预算和选模轨迹等因素。", "",
        "该结果属于三个历史暴露来源和一个种子的描述性参照。它可限制对集中学习与联邦学习的结论，不能单独证明某一个优化因素的因果效应。工程恢复与评分核验的置信度为高，训练机制归因的置信度为低。", ""])
    (c.REPORT / "HISTORICAL_CENTRAL_REFERENCE_ZH.md").write_text("\n".join(lines), encoding="utf-8")


def analyze(c, evaluation, train, device="cuda"):
    c.math_flags()
    guard.verify_completed_main(c, evaluation)
    main = c.read(c.PUBLIC / "FINAL_RESULTS.json")
    bindings, bindings_sha = load_bindings(c)
    code_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    spec = dict(analysis="historical_central_adamw_secondary_v1", registered_after_scientific_lock=True,
        analysis_code_sha256=code_sha, completion_guard_sha256=GUARD_SHA, scientific_lock_sha256=guard.LOCK_SHA,
        source_bindings_sha256=bindings_sha, reference=LABEL, comparison_scope=SCOPE,
        folds=list(c.FOLDS), seeds=[c.SEED], new_training=0, optimizer_updates=0, new_selection=False,
        primary_training_arm=False, source_query_aliases=["queries", "query_predictions"],
        required_source_fields=["target_encoded", "score_mask", "ids", "domains"],
        score_units="historical_FP32_native_inverse_then_FP64_per_cell_errors",
        RMSE="mean_of_cell_RMSE_then_domain_equal", missing_recorded_cost="NA")
    evaluation._public_write(c.PUBLIC / "HISTORICAL_CENTRAL_POST_LOCK_ANALYSIS_SPEC.json", spec)
    model, _ = c.build(device)
    require(sum(value.numel() for value in model.parameters()) == 100525, "ORIGINAL_SR111_100525_PARAMETERS_REQUIRED")
    rows, certifications, artifacts = [], [], {}
    # Restore and validate all three source predictions before evaluating target.
    ready = []
    for binding in bindings:
        fold = binding["fold"]
        selected_path = authenticated_path(c, binding, "selected_checkpoint")
        source_path = authenticated_path(c, binding, "source_archive")
        fit_path = authenticated_path(c, binding, "source_fit_receipt")
        fit = c.read(fit_path)
        require(fit.get("status") == "COMPLETE" and fit.get("target_used_for_selection", False) is False
                and fit.get("selected_checkpoint_sha256", fit.get("checkpoint_sha256")) == binding["selected_checkpoint_sha256"],
                "HISTORICAL_COMPLETE_SOURCE_SELECTED_FIT_REQUIRED")
        if isinstance(fit.get("unit"), dict):
            require(fit["unit"]["fold"] == fold and int(fit["unit"]["seed"]) == c.SEED, "HISTORICAL_FIT_COORDINATES_CHANGED")
        selected = torch.load(selected_path, map_location="cpu", weights_only=False)
        require(isinstance(selected, dict) and isinstance(selected.get("model"), dict), "ORIGINAL_SELECTED_MODEL_STATE_REQUIRED")
        if isinstance(selected.get("unit"), dict):
            require(selected["unit"]["fold"] == fold and int(selected["unit"]["seed"]) == c.SEED, "HISTORICAL_CHECKPOINT_COORDINATES_CHANGED")
        if "state" in selected and "update" in selected["state"]:
            require(selected["state"]["update"] == binding["selected_update"], "HISTORICAL_SELECTED_UPDATE_CHANGED")
        if "selected_update" in fit:
            require(fit["selected_update"] == binding["selected_update"], "HISTORICAL_FIT_SELECTED_UPDATE_CHANGED")
        model.load_state_dict(selected["model"], strict=True)
        source = c.load_role(fold, "val")
        query, anchor = train.query_predictions(model, source, device)
        anchor = anchor.reshape(-1)
        restore = compare_source_archive(source_path, query, anchor, source, binding, evaluation)
        scores, cells, difference = evaluation.checked_scores(query, source)
        directory = c.PRIVATE / "post_lock_analysis" / "historical_central_adamw_secondary_v1" / fold
        archive = evaluation._archive(directory, "source", query, anchor, source)
        detail = directory / "source_scores.json"
        c.write(detail, dict(metrics=scores, cells=cells, restore=restore, array_replay_max_abs_difference=difference))
        artifacts[fold + "/source"] = dict(prediction_archive_sha256=c.sha(archive), scores_sha256=c.sha(detail))
        rows.extend(_comparison_rows(c, main, scores, fold, "source_validation"))
        certifications.append(dict(fold=fold, encoder="FLOW", seed=c.SEED,
            selected_checkpoint_sha256=binding["selected_checkpoint_sha256"],
            old_source_archive_sha256=binding["source_archive_sha256"],
            source_fit_receipt_sha256=binding["source_fit_receipt_sha256"],
            restore=restore, historical_cost=historical_cost(fit, binding)))
        ready.append((binding, selected_path))
    for binding, selected_path in ready:
        fold = binding["fold"]
        require(c.sha(selected_path) == binding["selected_checkpoint_sha256"], "HISTORICAL_CHECKPOINT_CHANGED_AFTER_SOURCE_REPLAY")
        selected = torch.load(selected_path, map_location="cpu", weights_only=False)
        model.load_state_dict(selected["model"], strict=True)
        target = c.load_role(fold, "test")
        query, anchor = train.query_predictions(model, target, device)
        scores, cells, difference = evaluation.checked_scores(query, target)
        directory = c.PRIVATE / "post_lock_analysis" / "historical_central_adamw_secondary_v1" / fold
        archive = evaluation._archive(directory, "target", query, anchor.reshape(-1), target)
        detail = directory / "target_scores.json"
        c.write(detail, dict(metrics=scores, cells=cells, array_replay_max_abs_difference=difference))
        artifacts[fold + "/target"] = dict(prediction_archive_sha256=c.sha(archive), scores_sha256=c.sha(detail))
        rows.extend(_comparison_rows(c, main, scores, fold, "target"))
    summary = dict(status="COMPLETE_THREE_HISTORICAL_CENTRAL_REFERENCES", reference=LABEL, comparison_scope=SCOPE,
        scientific_lock_sha256=guard.LOCK_SHA, analysis_code_sha256=code_sha, completion_guard_sha256=GUARD_SHA,
        analysis_spec_sha256=c.sha(c.PUBLIC / "HISTORICAL_CENTRAL_POST_LOCK_ANALYSIS_SPEC.json"),
        main_final_results_sha256=c.sha(c.PUBLIC / "FINAL_RESULTS.json"), source_bindings_sha256=bindings_sha,
        rows=rows, certifications=certifications, private_artifact_hashes=artifacts,
        new_training=0, optimizer_updates=0, new_selection=False, primary_training_arm=False,
        target_used_for_selection=False, previous_source_files_modified=False)
    evaluation._public_write(c.PUBLIC / "HISTORICAL_CENTRAL_REFERENCE.json", summary)
    evaluation._csv(c.PUBLIC / "HISTORICAL_CENTRAL_COMPARISON.csv", rows)
    write_report(c, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root))
    package = "scripts.srsr_fdg_f0_v1"
    c = importlib.import_module(package + ".common")
    evaluation = importlib.import_module(package + ".evaluate")
    train = importlib.import_module(package + ".train")
    require(c.ROOT.resolve() == root, "REQUESTED_SERVER_PROJECT_ROOT_CHANGED")
    analyze(c, evaluation, train, args.device)


if __name__ == "__main__":
    main()

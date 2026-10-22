"""Explicit one-shot scoring after the NEW published 192+64 source barrier.

No execution occurs on import. This module is deliberately separate from the
trainer/common data API. It reads saved predictions and frozen target packs
only when finalize() is explicitly called after all new source fits finish.
It never loads weights, invokes a model, fits statistics, or trains anything.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.autonomous_research_20261020 import h_aux_route_common as c
from scripts.autonomous_research_20261020 import h_aux_route_analysis as analysis
from scripts.autonomous_research_20261020 import finalize_reference_transfer as frozen_scoring

need = c.need
STAGE_CODE = (
    "scripts/autonomous_research_20261020/h_aux_route_analysis.py",
    "scripts/autonomous_research_20261020/finalize_h_aux_route_audit.py",
    "scripts/autonomous_research_20261020/reference_transfer_analysis.py",
    "scripts/autonomous_research_20261020/finalize_reference_transfer.py",
    "scripts/run_autonomous_capacity_baselines.py",
)
LABELS = ("common", "selected")
PACK_FIELDS = {"ids", "domains", "anchor_encoded", "query_positions"} | {
    f"{label}_{name}" for label in LABELS
    for name in ("base", "fused", "residual", "base_dense", "fused_dense")}


def verify_scoring_code(lock):
    """The reused scorer, fsum checker and pure audit are frozen dependencies."""
    for name in STAGE_CODE:
        expected = lock.get("code_sha256", {}).get(name)
        need(isinstance(expected, str) and len(expected) == 64 and c.sha(ROOT / name) == expected,
             "FROZEN_SCORING_DEPENDENCY_MISSING_OR_CHANGED")


def _publication(barrier_sha):
    item = c.read(c.PRIVATE / "SOURCE_COMPLETION_PUBLICATION.json")
    need(item.get("sha256") == barrier_sha and isinstance(item.get("remote_head"), str) and
         len(item["remote_head"]) == 40, "NEW_SOURCE_BARRIER_PUBLICATION_REQUIRED")


def verify_barrier(lock, lock_sha):
    """No arrays: validate every new receipt/artifact and all 64 bound reuses."""
    from scripts.autonomous_research_20261020 import run_h_aux_route_audit as runner
    current, current_sha = c.verify_lock()
    need(current == lock and current_sha == lock_sha, "CURRENT_NEW_ROUTE_LOCK_REQUIRED")
    verify_scoring_code(lock)
    path = c.PUBLIC / "SOURCE_COMPLETION.json"
    barrier = c.read(path)
    barrier_sha = c.sha(path)
    _publication(barrier_sha)
    need(barrier.get("schema") == "H_AUX_ROUTE_PREDICTION_BARRIER_V1" and
         barrier.get("status") == "COMPLETE_192_NEW_64_REUSED_UNSCORED" and
         barrier.get("lock_sha256") == lock_sha and barrier.get("completed_new_fits") == 192 and
         barrier.get("reused_H_STRONG_fits") == 64, "NEW_192_PLUS_64_BARRIER_REQUIRED")
    need(all(barrier.get(k) == 0 for k in ("held_label_decodes", "held_scores_computed",
                                          "inner_evaluations", "outer_evaluations")),
         "NEW_SOURCE_BARRIER_MUST_BE_UNSCORED")
    units = lock.get("units")
    need(isinstance(units, list) and len(units) == 192 and
         [r.get("unit") for r in barrier.get("units", [])] == units,
         "NEW_BARRIER_UNIT_SEQUENCE_OR_COUNT_CHANGED")
    bound = lock["old_binding"]["H_STRONG_reuse"]
    need(len(bound) == 64 and barrier.get("reused_receipt_sha256") ==
         {key: value["source_receipt_sha256"] for key, value in bound.items()},
         "NEW_BARRIER_64_REUSE_BINDING_CHANGED")
    need(c.collect_old_binding(verify_artifacts=True) == lock["old_binding"],
         "OLD_H_STRONG_REUSE_NOT_COMPLETE_OR_CHANGED")
    receipts = {}
    for unit, item in zip(units, barrier["units"]):
        receipt = runner.checked_receipt(unit, lock_sha)
        artifacts = receipt["private_artifact_sha256"]
        need(item.get("source_receipt_sha256") == c.sha(c.receipt_path(unit)) and
             item.get("held_prediction_sha256") == artifacts["held_predictions.npz"] and
             item.get("common_checkpoint_sha256") == artifacts["common.pt"] and
             item.get("own_selected_checkpoint_sha256") == artifacts["selected.pt"],
             "NEW_BARRIER_RECEIPT_OR_SAVED_PREDICTION_CHANGED")
        old_bound = bound[c.old_unit(unit)["unit_id"]]
        need(receipt.get("T") == old_bound["T"] and receipt.get("tH") == old_bound["tH"] and
             receipt.get("old_H_STRONG_source_receipt_sha256") == old_bound["source_receipt_sha256"],
             "MATCHED_OLD_T_tH_OR_BASELINE_RECEIPT_CHANGED")
        initial = lock["initialization"][str(unit["seed"])]
        need(receipt.get("initial_state_sha256") == initial["state_sha256"] and
             receipt.get("base_initial_state_sha256") == initial["base_state_sha256"] and
             receipt.get("parameters") == initial["parameters"], "NEW_ROUTE_INITIALIZATION_OR_PARAMETERS_CHANGED")
        attempt = receipt["attempt"]
        need(all(attempt.get(k) == 0 for k in ("debug_optimizer_updates", "synthetic_optimizer_updates",
                                              "automatic_fit_retries", "held_label_decodes", "held_scores_computed")),
             "UNREGISTERED_FORMAL_DEBUG_RETRY_OR_EARLY_HELD_SCORE")
        need(all(receipt.get(k) == 0 for k in ("held_label_decodes", "held_scores_computed",
                                              "inner_evaluations", "outer_evaluations")),
             "FORMAL_RECEIPT_ROLE_BOUNDARY_CHANGED")
        history = c.read(c.private_run(unit) / "history.json")["epochs"]
        need([r["epoch"] for r in history] == list(range(1, old_bound["T"] + 1)),
             "FIXED_T_HISTORY_NOT_COMPLETE")
        scores = [r["source_validation"]["fused"]["full"]["mae"] for r in history]
        need(all(isinstance(v, (int, float)) and not isinstance(v, bool) and
                 math.isfinite(v) and v >= 0 for v in scores), "INVALID_SOURCE_SELECTION_HISTORY")
        selected_epoch = min(range(len(scores)), key=scores.__getitem__) + 1
        need(receipt["selected_epoch"] == selected_epoch and
             receipt["own_selected_source_validation"] == history[selected_epoch - 1]["source_validation"] and
             receipt["common_source_validation"] == history[old_bound["tH"] - 1]["source_validation"],
             "OWN_FUSED_SELECTION_OR_COMMON_SNAPSHOT_METADATA_CHANGED")
        orders = c.read(c.private_run(unit) / "orders.json")
        old_orders = c.read(c.legacy.private_run(c.old_unit(unit)) / "orders.json")
        need(orders == old_orders, "ALL_EPOCH_SHUFFLE_ORDERS_DIFFER_FROM_MATCHED_H_STRONG")
        receipts[unit["unit_id"]] = receipt
    attempts = [r["attempt"] for r in receipts.values()]
    need(sum(a["formal_fit_attempts"] for a in attempts) ==
         sum(a["completed_formal_fits"] for a in attempts) == 192,
         "EXACT_192_ONCE_ONLY_NEW_FITS_REQUIRED")
    need(lock.get("synthetic_optimizer_step_calls_spent") == 8 and
         lock.get("real_source_debug_steps") == 0, "FROZEN_EIGHT_STEP_ENGINEERING_BUDGET_REQUIRED")
    accounting = {
        "new_neural_fits": 192, "reused_H_STRONG_fits": 64, "new_baseline_fits": 0,
        "completed_new_units": 192, "failed_units_at_completion": 0, "partial_units": 0,
        "unstarted_units": 0, "automatic_fit_retries": 0,
        "formal_epochs": sum(a["completed_epochs"] for a in attempts),
        "paired_batch_updates": sum(a["paired_batch_updates"] for a in attempts),
        "base_optimizer_steps": sum(a["base_optimizer_steps"] for a in attempts),
        "auxiliary_optimizer_steps": sum(a["auxiliary_optimizer_steps"] for a in attempts),
        "actual_formal_optimizer_step_calls": sum(a["optimizer_steps"] for a in attempts),
        "synthetic_optimizer_step_calls_before_lock": 8, "real_source_debug_optimizer_steps": 0,
        "scoring_new_fits": 0, "scoring_new_model_forwards": 0,
        "private_artifact_hashes_verified": sum(len(r["private_artifact_sha256"]) for r in receipts.values()),
        "old_endpoint_equality_scope": "isolated_initial_common_tH_and_last_T_not_every_historical_step",
    }
    return barrier, barrier_sha, accounting, receipts


def load_held_labels_after_new_barrier(lock, lock_sha, fold_id, counts, barrier_sha):
    """Scorer-only API: NEW guard first, then the old manifest-checked reader.

    The existing old barrier alone can never satisfy this API. It is not
    exported through h_aux_route_common or imported by the trainer.
    """
    need(c.sha(c.LOCK) == lock_sha and c.sha(c.PUBLIC / "SOURCE_COMPLETION.json") == barrier_sha,
         "NEW_LOCK_OR_SOURCE_BARRIER_CHANGED_BEFORE_TARGET_DECODE")
    _publication(barrier_sha)
    barrier = c.read(c.PUBLIC / "SOURCE_COMPLETION.json")
    need(barrier.get("schema") == "H_AUX_ROUTE_PREDICTION_BARRIER_V1" and
         barrier.get("status") == "COMPLETE_192_NEW_64_REUSED_UNSCORED" and
         barrier.get("lock_sha256") == lock_sha and barrier.get("completed_new_fits") == 192 and
         barrier.get("reused_H_STRONG_fits") == 64 and len(barrier.get("units", [])) == 192,
         "NEW_ALL_SOURCE_COMPLETION_REQUIRED_BEFORE_TARGET_DECODE")
    original = c.legacy.read(c.legacy.LOCK)
    need(c.legacy.sha(c.legacy.LOCK) == lock["old_binding"]["old_lock_sha256"] and
         original.get("private_label_read_manifest_sha256") ==
         lock["old_binding"]["old_source_label_manifest_sha256"], "OLD_SOURCE_TARGET_LINEAGE_CHANGED")
    return c.legacy.load_held_labels_after_barrier(original, fold_id, counts)


def read_saved_pack(path, expected_sha):
    need(c.sha(path) == expected_sha, "SAVED_PREDICTION_HASH_CHANGED_BEFORE_DECODE")
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


def verify_saved_prediction(pack, inputs):
    need(set(pack) == PACK_FIELDS, "ROUTE_PREDICTION_SCHEMA_CHANGED_OR_TARGET_INCLUDED")
    n = len(inputs["ids"])
    for name in ("ids", "domains"):
        need(pack[name].shape == (n,) and pack[name].dtype.kind in "US" and
             np.array_equal(pack[name], inputs[name]), "ROUTE_HELD_PREDICTION_ORDER_CHANGED")
    for name, shape in (("anchor_encoded", (n,)), ("query_positions", (128,))):
        need(pack[name].shape == shape and pack[name].dtype == np.float32 and np.isfinite(pack[name]).all(),
             "ROUTE_PREDICTION_COORDINATE_SCHEMA_CHANGED")
    need(np.array_equal(pack["anchor_encoded"], inputs["z100"]) and
         np.array_equal(pack["query_positions"], c.old.query_positions().numpy()),
         "ROUTE_ANCHOR_OR_QUERY_GRID_CHANGED")
    for label in LABELS:
        for view in ("base", "fused", "residual", "base_dense", "fused_dense"):
            value = pack[f"{label}_{view}"]
            shape = (n, 5000 if view.endswith("_dense") else 128)
            need(value.shape == shape and value.dtype == np.float32 and np.isfinite(value).all(),
                 "ROUTE_SAVED_VIEW_SHAPE_DTYPE_OR_FINITE_CHANGED")
        need(np.array_equal(pack[f"{label}_fused"], pack[f"{label}_base"] + pack[f"{label}_residual"]),
             "ROUTE_QUERY_BASE_PLUS_RESIDUAL_IDENTITY_CHANGED")
        for view in ("base", "fused"):
            need(np.array_equal(pack[f"{label}_{view}_dense"], c.old.dense_from_queries(
                pack[f"{label}_{view}"], inputs["soh_encoded"])), "ROUTE_DENSE_QUERY_HISTORY_IDENTITY_CHANGED")


def load_background_records(lock):
    """Called only after the new barrier; user-controlled paths are forbidden."""
    binding = lock.get("old_scoring_binding", {})
    need(set(binding) == {"old_finalization_done_sha256", "old_held_cell_records_sha256"},
         "FROZEN_OLD_SCORING_IDENTITY_REQUIRED")
    done_path, records_path = c.legacy.PUBLIC / "FINALIZATION_DONE.json", c.legacy.PRIVATE / "HELD_CELL_RECORDS.json"
    need(c.sha(done_path) == binding["old_finalization_done_sha256"] and
         c.sha(records_path) == binding["old_held_cell_records_sha256"], "OLD_SCORED_BACKGROUND_CHANGED")
    done = c.read(done_path)
    need(done.get("status") == "COMPLETE" and done.get("lock_sha256") == c.OLD_LOCK_SHA256,
         "OLD_SCORING_NOT_COMPLETE_OR_WRONG_LOCK")
    records = c.read(records_path)
    need(isinstance(records, list) and len(records) == 288, "OLD_PRIVATE_RECORD_COUNT_CHANGED")
    chosen, strong = [], {}
    for record in records:
        group = record.get("group")
        if group in ("H", "RIDGE"):
            chosen.append(record)
        elif group == "H_STRONG":
            key = (record.get("fold_id"), record.get("seed"))
            need(key not in strong, "DUPLICATE_OLD_H_STRONG_RECORD")
            strong[key] = record
    need(len(chosen) == 96 and len(strong) == 64, "OLD_H_RIDGE_BACKGROUND_MATRIX_CHANGED")
    return chosen, strong


def _metric_record(fold, group, seed, prediction, labels, counts, **extra):
    summary, cells, valid = c.old.score_predictions(prediction, labels)
    audit = frozen_scoring.independently_check_rows(prediction, labels, cells)
    expected_valid = labels["mask"].copy() & (labels["target"].astype(np.float64) * .2 + .8 > .01)
    expected_valid[:, :100] = False
    need(np.array_equal(valid, expected_valid), "SCORER_POINTWISE_SUPPORT_CHANGED")
    counts["scored_prediction_records"] += 1
    counts["independent_metric_checks"] += audit["checks"]
    counts["maximum_independent_absolute_difference"] = max(
        counts["maximum_independent_absolute_difference"], audit["max_absolute_difference"])
    return {"fold_id": fold["fold_id"], "task": fold["task"], "held_domain": fold["held_domain"],
            "group": group, "seed": seed, "summary": summary, "cells": cells, **extra}


def _assert_same_old_strong(new, old):
    need(all(new[k] == old[k] for k in ("fold_id", "task", "held_domain", "group", "seed")),
         "OLD_H_STRONG_RECORD_METADATA_CHANGED")
    def index(rows):
        output = {(r["battery_id"], r["horizon"]): r for r in rows}
        need(len(output) == len(rows), "DUPLICATE_OLD_STRONG_CELL_WINDOW")
        return output
    a, b = index(new["cells"]), index(old["cells"])
    need(set(a) == set(b) and all(a[k].get(m) == b[k].get(m)
         for k in a for m in ("domain", "support", *analysis.METRICS)),
         "OLD_H_STRONG_RESCORING_DIFFERS_FROM_FROZEN_OLD_RECORDS")


def _write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n", extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def write_tables(result):
    metrics = list(analysis.METRICS)
    support = ["supported_battery_occurrences", "distinct_supported_batteries", "points_without_seed_duplication",
               "folds_expected", "folds_supported", "complete_fold_seed_support"]
    fields = ["scope", "key", "seed", "group", "horizon", *metrics, *support]
    rows = []
    def append(scope, key, seed, groups):
        for group, windows in groups.items():
            for horizon, item in windows.items():
                rows.append(dict(scope=scope, key=key, seed=seed, group=group, horizon=horizon,
                                 **{k: item[k] for k in (*metrics, *support)}))
    append("overall", "ALL", "MEAN", result["overall"])
    for scope in ("task", "domain"):
        for key, groups in result[f"by_{scope}"].items():
            append(scope, key, "MEAN", groups)
    for group, seeds in result["by_seed"].items():
        for seed, windows in seeds.items():
            append("seed", "ALL", seed, {group: windows})
    for task, groups in result["by_task_seed"].items():
        for group, seeds in groups.items():
            for seed, windows in seeds.items():
                append("task_seed", task, seed, {group: windows})
    _write_csv(c.PUBLIC / "SUMMARY.csv", fields, rows)
    for scope in ("task", "domain", "task_seed"):
        _write_csv(c.PUBLIC / ("BY_" + scope.upper() + ".csv"), fields, [r for r in rows if r["scope"] == scope])
    comparison_fields = ["comparison", "scope", "key", "horizon", "control", "candidate", "control_mae",
                         "candidate_mae", "relative_mae_gain", "complete_fold_seed_support",
                         "seed_mean_cell_improvement_fraction", *["gain_" + m for m in metrics]]
    comparisons = []
    for name, item in result["comparisons"].items():
        scopes = [("overall", "ALL", item["overall"])]
        scopes += [(scope, key, windows) for scope in ("task", "domain", "seed")
                   for key, windows in item[f"by_{scope}"].items()]
        for scope, key, windows in scopes:
            for h, row in windows.items():
                comparisons.append({"comparison": name, "scope": scope, "key": key, "horizon": h,
                    "control": item["control"], "candidate": item["candidate"],
                    **{k: row[k] for k in ("control_mae", "candidate_mae", "relative_mae_gain", "complete_fold_seed_support")},
                    "seed_mean_cell_improvement_fraction": row.get("paired_seed_mean", {}).get("fraction_task_fold_equal"),
                    **{"gain_" + m: row["gain_" + m] for m in metrics}})
    _write_csv(c.PUBLIC / "COMPARISONS.csv", comparison_fields, comparisons)
    contrast_fields = ["scope", "key", "horizon", "contrast", "left", "right", "complete_fold_seed_support", *metrics]
    contrasts = []
    source = result["common_functional_contrasts"]
    scopes = [("overall", "ALL", source["overall"])] + [
        (scope, key, windows) for scope in ("task", "domain", "seed") for key, windows in source[f"by_{scope}"].items()]
    for scope, key, windows in scopes:
        for h, item in windows.items():
            for name in ("d_J", "s_J", "total"):
                row = item[name]
                contrasts.append(dict(scope=scope, key=key, horizon=h, contrast=name,
                                      **{k: row[k] for k in ("left", "right", "complete_fold_seed_support", *metrics)}))
    _write_csv(c.PUBLIC / "FUNCTIONAL_CONTRASTS.csv", contrast_fields, contrasts)


def render_report(result, accounting, audit):
    fmt = lambda value: "NA" if value is None else f"{value:.9f}"
    text = ["# H主预测器与辅助残差：source内部功能路由结果", "",
            f"**{result['gate']['decision']}**。192次新神经fit与64次旧H_STRONG复用均完成；新增真实基线拟合0。",
            f"正式{accounting['formal_epochs']}epoch，配对更新{accounting['paired_batch_updates']}次，两个优化器实际step合计{accounting['actual_formal_optimizer_step_calls']}次。",
            "合成资格在锁前消耗8次实际optimizer.step；本轮评分不新增任何fit、forward、权重反序列化或optimizer调用。", "",
            "四视图分别为共同tH的H-only/融合(C_BASE/C_FUSED)，以及各臂自身fused源验证选中checkpoint的H-only/融合(S_BASE/S_FUSED)。晋级只用S_FUSED，不混用epoch、读出、候选或种子。", "",
            "|部署组|full MAE|full RMSE|MAPE(%)|near[100,150) MAE|", "|---|---:|---:|---:|---:|"]
    for group in ("H", "H_STRONG", "RIDGE", *[f"{arm}__S_FUSED" for arm in analysis.ARMS]):
        full, near = result["overall"][group]["full"], result["overall"][group]["near_100_150"]
        text.append(f"|{group}|{fmt(full['mae'])}|{fmt(full['rmse'])}|{fmt(full['mape'])}|{fmt(near['mae'])}|")
    text += ["", "|候选|全部性能门|同时优于两对照的域/10|未通过条件|", "|---|---|---:|---|"]
    for arm, item in result["gate"]["candidates"].items():
        failed = ", ".join(k for k, v in item["checks"].items() if not v) or "无"
        text.append(f"|{arm}|{item['all_checks_pass']}|{item['favorable_distinct_domains']}|{failed}|")
    contrast = result["common_functional_contrasts"]["overall"]["full"]
    text += ["", f"共同epoch全程MAE功能差：d_J={fmt(contrast['d_J']['mae'])}，s_J={fmt(contrast['s_J']['mae'])}；它们是标量风险差，不是物理损伤或因果贡献分解。", "",
             "I_MR对I_H仅检验合并M/R输入相对额外H重处理；未分离M和R贡献。J_MR对I_MR改变base的LH/LF目标系数，aux条件hidden在两者都detach；缺少J_H，不能称MR特异反馈。H-only变差也可能来自分工或校准变化，不证明信息消失。", "",
             "32fold仅含10个独特source来源域，四任务交叠，旧训练/开发暴露完整保留；本轮无inner/outer评估。C是运行容量代理，非统一RPT健康或不可逆退化；未知体系、温度、未来操作与观测协议解释仍不能排除。共享风险不意味着自动抵消。", "",
             "全部域、任务、种子、窗口、τ记录偏移及支持保存在RESULTS与CSV；τ单点不能代替near窗口，平均bias不等于逐电池水平误差。旧H/Ridge只读既有记录作背景；Ridge没有复制seed，也无新旧模型forward。", "",
             f"评分{audit['scored_prediction_records']}个保存预测视图，math.fsum独立复算{audit['independent_metric_checks']}项，最大绝对差{audit['maximum_independent_absolute_difference']:.4g}。新stage先通过独立192+64发布屏障，再调用旧目标清单的受限loader；旧barrier不能绕过新屏障。", "",
             "优势是合法H-only读出、独立优化器、共同epoch功能比较与强H部署门。风险是观测代理、活跃输入/尺度/优化差异、小域及重复开发暴露；保护H本身不构成创新，只胜旧HM也不构成晋级。执行/复算结论以回执为依据；预测功能之外的物理和论文创新主张未获证明。", "",
             "本轮结束后停止，不自动增臂、增seed、联合微调、设计更大adapter或启动outer。旧STOP_STATIC_REFERENCE_TRANSFER保持；新结果不能归因旧416次失败，也不能把阴性推广为全部VIQ无信息。", ""]
    return "\n".join(text)


def finalize():
    lock, lock_sha = c.verify_lock()
    need(not (c.PRIVATE / "FINALIZATION_CLAIM.json").exists() and
         not (c.PUBLIC / "RESULTS.json").exists() and not (c.PUBLIC / "FINALIZATION_DONE.json").exists(),
         "ONE_SHOT_FINALIZATION_NO_RETRY_OR_OVERWRITE")
    barrier, barrier_sha, accounting, receipts = verify_barrier(lock, lock_sha)
    manifest = c.legacy.read(c.legacy.input_paths()["read_manifest"])
    need(len(manifest["folds"]) == 32, "REGISTERED_32_FOLD_MANIFEST_REQUIRED")
    c.PRIVATE.mkdir(parents=True, exist_ok=True)
    c.PUBLIC.mkdir(parents=True, exist_ok=True)
    c.REPORT.mkdir(parents=True, exist_ok=True)
    with (c.PRIVATE / "FINALIZATION_CLAIM.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump({"stage": c.NAME, "lock_sha256": lock_sha, "new_source_completion_sha256": barrier_sha,
                   "one_shot": True, "model_fits_allowed": 0, "model_forwards_allowed": 0}, stream, indent=2)
        stream.write("\n")
    counts = {"target_file_open_attempts": 0, "source_target_arrays_decoded": {"target": 0, "mask": 0},
              "prediction_pack_decodes": 0, "scored_prediction_records": 0, "route_scored_views": 0,
              "rescored_old_H_STRONG_views": 0, "background_records_reused": 0,
              "independent_metric_checks": 0, "maximum_independent_absolute_difference": 0.,
              "model_fits": 0, "model_forwards": 0, "weight_deserializations": 0,
              "optimizer_step_calls": 0, "input_statistic_fits": 0, "inner_outer_evaluations": 0}
    records = []
    def ledger(status):
        c.jwrite(c.PRIVATE / "FINALIZATION_LEDGER.json", {"status": status, "stage": c.NAME,
                 "lock_sha256": lock_sha, "barrier_sha256": barrier_sha, "consumption": counts})
    try:
        ledger("RUNNING")
        background, old_strong_records = load_background_records(lock)
        for fold in manifest["folds"]:
            fid = fold["fold_id"]
            labels = load_held_labels_after_new_barrier(lock, lock_sha, fid, counts, barrier_sha)
            directory = c.PRIVATE / "scored" / fid
            c.save_npz(directory / "held_labels.npz", **labels)
            fold_units = [u for u in lock["units"] if u["fold_id"] == fid]
            need(len(fold_units) == 6, "EXACT_SIX_NEW_ROUTE_UNITS_PER_FOLD")
            old_saved = {}
            for seed in analysis.SEEDS:
                unit = next(u for u in fold_units if u["seed"] == seed and u["arm"] == "I_H")
                inputs = c.load_held_inputs(lock, unit)
                need(np.array_equal(inputs["ids"], labels["ids"]) and
                     np.array_equal(inputs["domains"], labels["domains"]), "BASELINE_HELD_LABEL_ORDER_CHANGED")
                bound = lock["old_binding"]["H_STRONG_reuse"][c.old_unit(unit)["unit_id"]]
                pack = read_saved_pack(c.legacy.private_run(c.old_unit(unit)) / "held_predictions.npz",
                                       bound["artifacts_sha256"]["held_predictions.npz"])
                counts["prediction_pack_decodes"] += 1
                frozen_scoring.verify_saved_prediction(pack, inputs)
                record = _metric_record(fold, "H_STRONG", seed, pack["prediction"], labels, counts,
                                        provenance="old_selected_checkpoint_prediction_rescored_no_forward")
                _assert_same_old_strong(record, old_strong_records[fid, seed])
                records.append(record)
                c.jwrite(directory / f"H_STRONG_seed{seed}_metrics.json", record)
                old_saved[seed] = pack
                counts["rescored_old_H_STRONG_views"] += 1
                ledger("RUNNING")
            for unit in fold_units:
                inputs = c.load_held_inputs(lock, unit)
                need(np.array_equal(inputs["ids"], labels["ids"]) and
                     np.array_equal(inputs["domains"], labels["domains"]), "ROUTE_HELD_LABEL_ORDER_CHANGED")
                receipt = receipts[unit["unit_id"]]
                pack = read_saved_pack(c.private_run(unit) / "held_predictions.npz",
                                       receipt["private_artifact_sha256"]["held_predictions.npz"])
                counts["prediction_pack_decodes"] += 1
                verify_saved_prediction(pack, inputs)
                if unit["route"] == "ISOLATED":
                    need(np.array_equal(pack["common_base"], old_saved[unit["seed"]]["queries"]) and
                         np.array_equal(pack["common_base_dense"], old_saved[unit["seed"]]["prediction"]),
                         "ISOLATED_COMMON_BASE_PREDICTION_NOT_MATCHED_H_STRONG")
                for label, prefix in (("common", "C"), ("selected", "S")):
                    for view in ("base", "fused"):
                        name = f"{prefix}_{view.upper()}"
                        record = _metric_record(fold, f"{unit['arm']}__{name}", unit["seed"],
                            pack[f"{label}_{view}_dense"], labels, counts,
                            arm=unit["arm"], view=name,
                            epoch=receipt["tH"] if label == "common" else receipt["selected_epoch"],
                            provenance="new_saved_prediction_no_forward")
                        c.jwrite(directory / f"{unit['unit_id']}__{name}_metrics.json", record)
                        records.append(record)
                        counts["route_scored_views"] += 1
                ledger("RUNNING")
        records.extend(background)
        counts["background_records_reused"] = len(background)
        need(counts["scored_prediction_records"] == 832 and counts["route_scored_views"] == 768 and
             counts["rescored_old_H_STRONG_views"] == 64 and counts["prediction_pack_decodes"] == 256 and
             counts["background_records_reused"] == 96 and len(records) == 928,
             "EXACT_ROUTE_SCORING_ACCOUNTING_REQUIRED")
        # Recheck opaque bindings after decoding/scoring before publishing.
        need(c.sha(c.LOCK) == lock_sha and c.sha(c.PUBLIC / "SOURCE_COMPLETION.json") == barrier_sha,
             "FINALIZATION_INPUT_IDENTITIES_CHANGED")
        _publication(barrier_sha)
        need(c.sha(c.legacy.PRIVATE / "HELD_CELL_RECORDS.json") ==
             lock["old_scoring_binding"]["old_held_cell_records_sha256"], "BACKGROUND_CHANGED_DURING_SCORING")
        result = analysis.analyze(records, manifest["folds"])
        c.jwrite(c.PRIVATE / "HELD_CELL_RECORDS.json", records)
        result.update(accounting=accounting, lock_sha256=lock_sha, source_completion_sha256=barrier_sha,
                      old_scoring_binding=lock["old_scoring_binding"], historical_development_exposure_retained=True,
                      inner_evaluations=0, outer_evaluations=0,
                      pointwise_support_scope="one old-manifest held target/mask per fold reused across 26 new/rescored views; old H/RIDGE background bound to old DONE/records")
        c.jwrite(c.PUBLIC / "RESULTS.json", result)
        c.jwrite(c.PUBLIC / "GATE_DECISION.json", result["gate"])
        c.jwrite(c.PUBLIC / "INDEPENDENT_RECOMPUTATION.json", {"status": "PASS", **counts,
                 "scope": "math.fsum_saved_predictions_no_forward; no_independent_label_regeneration; residual_not_scored_as_capacity"})
        write_tables(result)
        report_path = c.REPORT / "RESULTS_REPORT.md"
        with report_path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(render_report(result, accounting, counts))
        names = ("RESULTS.json", "GATE_DECISION.json", "INDEPENDENT_RECOMPUTATION.json", "SUMMARY.csv",
                 "BY_TASK.csv", "BY_DOMAIN.csv", "BY_TASK_SEED.csv", "COMPARISONS.csv", "FUNCTIONAL_CONTRASTS.csv")
        hashes = {name: c.sha(c.PUBLIC / name) for name in names}
        hashes["report/RESULTS_REPORT.md"] = c.sha(report_path)
        ledger("COMPLETE")
        c.jwrite(c.PUBLIC / "FINALIZATION_DONE.json", {
            "status": "COMPLETE", "stage": c.NAME, "lock_sha256": lock_sha,
            "source_completion_sha256": barrier_sha, "decision": result["gate"]["decision"],
            "output_sha256": hashes, "accounting": accounting, "scoring_consumption": counts,
            "private_cell_records_sha256": c.sha(c.PRIVATE / "HELD_CELL_RECORDS.json")})
        return result
    except BaseException as error:
        ledger("FAILED")
        c.jwrite(c.PRIVATE / "FINALIZATION_FAILURE.json", {
            "status": "FAILED", "error_class": type(error).__name__, "message": str(error),
            "lock_sha256": lock_sha, "barrier_sha256": barrier_sha, "consumption": counts})
        c.jwrite(c.PUBLIC / "FINALIZATION_FAILURE.json", {"status": "STOP_SCORING_NO_RETRY",
                 "lock_sha256": lock_sha, "error_class": type(error).__name__,
                 "private_failure_sha256": c.sha(c.PRIVATE / "FINALIZATION_FAILURE.json"), "consumption": counts})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("finalize",))
    parser.parse_args()
    result = finalize()
    print(json.dumps({"status": "COMPLETE", "decision": result["gate"]["decision"]}), flush=True)


if __name__ == "__main__":
    main()

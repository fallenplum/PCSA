"""Explicit one-shot source-held scoring behind this phase's new barrier.

Import is inert. No weight deserialization, model forward, optimizer or fitting API is
used. Actual labels are available only after the new formal common guard; the
old 416/192 barriers never independently authorize this finalizer.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))
    __package__ = "scripts.autonomous_research_20261020"
from . import native_curve_probe_analysis as analysis


PHASE_SEEDS = {"P0": 42, "P1": 3407}
PACK_FIELDS = frozenset({"queries", "base_queries", "residual_queries", "prediction",
                         "base_prediction", "ids", "domains", "anchor_encoded",
                         "soh_encoded", "query_positions"})
BACKGROUND_FIELDS = frozenset({"queries", "prediction", "ids", "domains",
                               "anchor_encoded", "query_positions"})
INDEPENDENT_TOLERANCE = {"relative": 1e-12, "absolute": 1e-12,
    "source": "scripts/autonomous_research_20261020/finalize_reference_transfer.py:independently_check_rows"}


def need(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def _common():
    from . import native_curve_probe_common
    return native_curve_probe_common


def _scorers():
    # These imports define helpers only. No program entrypoint is executed.
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    from scripts import run_autonomous_capacity_baselines as old
    from . import finalize_reference_transfer as independent
    return old, independent


def _sha_value(value, length=64):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{%d}" % length, value) is not None


def validate_phase_barrier(barrier, *, phase, lock_sha, barrier_sha, publication, units,
                           source_status="COMPLETE_96_NATIVE_CURVE_SOURCE_UNSCORED"):
    """Pure structural guard; caller separately verifies all actual receipts."""
    need(phase in PHASE_SEEDS and _sha_value(lock_sha) and _sha_value(barrier_sha),
         "REGISTERED_NEW_PHASE_AND_LOCK_REQUIRED")
    need(barrier.get("status") == source_status and
         barrier.get("phase") == phase and barrier.get("seed") == PHASE_SEEDS[phase] and
         barrier.get("lock_sha256") == lock_sha, "NEW_PHASE_SOURCE_BARRIER_REQUIRED")
    need(barrier.get("completed_new_fits") == barrier.get("completed_units") ==
         barrier.get("completed_formal_fits") == 96 and
         barrier.get("failed_units") == 0 and len(units) == 96 and
         [row.get("unit") for row in barrier.get("units", [])] == list(units),
         "EXACT_COMPLETE_96_PHASE_MATRIX_REQUIRED")
    need(all(barrier.get(key) == 0 for key in
             ("held_label_decodes", "held_scores_computed", "inner_evaluations", "outer_evaluations")),
         "NEW_PHASE_BARRIER_MUST_BE_UNSCORED")
    need(publication.get("sha256") == barrier_sha and
         _sha_value(publication.get("remote_head"), 40), "NEW_PHASE_BARRIER_PUBLICATION_REQUIRED")
    for row in barrier["units"]:
        need(all(_sha_value(row.get(key)) for key in
                 ("source_receipt_sha256", "held_prediction_sha256", "selected_checkpoint_sha256")),
             "NEW_PHASE_SOURCE_ARTIFACT_BINDING_REQUIRED")
    need(all(isinstance(barrier.get(key), int) and not isinstance(barrier[key], bool) and barrier[key] > 0
             for key in ("formal_epochs", "optimizer_steps")), "ACTUAL_FORMAL_EPOCH_STEP_ACCOUNTING_REQUIRED")


def _array_digest(value):
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def verify_source_accounting(barrier, receipts):
    """Independently total only bound JSON counters, before any label decode."""
    need(len(receipts) == 96 and all(isinstance(row.get("attempt"), dict) and row["attempt"]
                                   for row in receipts), "EXACT_SOURCE_ATTEMPT_COUNTERS_REQUIRED")
    names = set(receipts[0]["attempt"])
    need(all(set(row["attempt"]) == names and all(type(value) is int and value >= 0
              for value in row["attempt"].values()) for row in receipts),
         "SOURCE_ATTEMPT_COUNTER_SCHEMAS_OR_TYPES_CHANGED")
    totals = {name: sum(row["attempt"][name] for row in receipts) for name in sorted(names)}
    need(totals == barrier.get("accounting") and
         totals.get("formal_fit_attempts") == totals.get("completed_formal_fits") == 96 and
         totals.get("completed_epochs") == barrier.get("formal_epochs") and
         totals.get("optimizer_steps") == barrier.get("optimizer_steps") == barrier.get("optimizer_updates"),
         "ACTUAL_SOURCE_COUNTER_TOTALS_DIFFER_FROM_BARRIER")
    return totals


def verify_label_values(labels, prefix):
    """Same source-held order and exact real-unit scoring support, no slicing."""
    need(prefix.get("role") == "source-held-inputs" and not {"target", "mask"}.intersection(prefix),
         "SOURCE_HELD_INPUT_ONLY_ROLE_REQUIRED")
    need(set(labels) == {"target", "mask", "ids", "domains"}, "EXACT_SOURCE_HELD_LABEL_SCHEMA_REQUIRED")
    n = len(prefix["ids"])
    need(labels["target"].shape == (n, 5000) and labels["target"].dtype == np.float32 and
         labels["mask"].shape == (n, 5000) and labels["mask"].dtype == np.bool_,
         "SOURCE_HELD_TARGET_MASK_SCHEMA_CHANGED")
    for key in ("ids", "domains"):
        need(labels[key].shape == (n,) and labels[key].dtype.kind in "US" and
             np.array_equal(labels[key], prefix[key]), "SOURCE_HELD_COHORT_OR_ORDER_CHANGED")
    need(np.isfinite(labels["target"][labels["mask"]]).all(), "NONFINITE_VALID_SOURCE_HELD_TARGET")
    valid = labels["mask"].copy() & (labels["target"].astype(np.float64) * .2 + .8 > .01)
    valid[:, :100] = False
    return {"target_sha256": _array_digest(labels["target"]),
            "original_mask_sha256": _array_digest(labels["mask"]),
            "scoring_support_sha256": _array_digest(valid),
            "ordered_ids_sha256": _array_digest(labels["ids"]),
            "supported_points": int(valid.sum())}


def verify_saved_prediction(pack, prefix, *, background=False, old=None):
    """Check saved native query/dense identity without constructing a model."""
    if old is None:
        old, _ = _scorers()
    need(set(pack) == (BACKGROUND_FIELDS if background else PACK_FIELDS),
         "EXACT_TARGET_FREE_PREDICTION_SCHEMA_REQUIRED")
    n = len(prefix["ids"])
    for key in ("ids", "domains"):
        need(pack[key].shape == (n,) and pack[key].dtype.kind in "US" and
             np.array_equal(pack[key], prefix[key]), "PREDICTION_COHORT_OR_ORDER_CHANGED")
    shapes = {"queries": (n, 128), "prediction": (n, 5000), "anchor_encoded": (n,),
              "query_positions": (128,)}
    if not background:
        shapes.update(base_queries=(n, 128), residual_queries=(n, 128),
                      base_prediction=(n, 5000), soh_encoded=(n, 100))
    for key, shape in shapes.items():
        need(pack[key].shape == shape and pack[key].dtype == np.float32 and
             np.isfinite(pack[key]).all(), "SAVED_PREDICTION_SHAPE_DTYPE_OR_FINITE_CHANGED")
    need(np.array_equal(pack["anchor_encoded"], prefix["z100"]) and
         np.array_equal(pack["query_positions"], old.query_positions().numpy()),
         "SAVED_ANCHOR_OR_NATIVE_QUERY_GRID_CHANGED")
    need(np.array_equal(pack["prediction"], old.dense_from_queries(pack["queries"], prefix["soh_encoded"])),
         "FUSED_DENSE_QUERY_HISTORY_IDENTITY_CHANGED")
    if not background:
        need(np.array_equal(pack["soh_encoded"], prefix["soh_encoded"]) and
             np.array_equal(pack["queries"], pack["base_queries"] + pack["residual_queries"]),
             "SAVED_PREFIX_OR_QUERY_ADDITIVE_IDENTITY_CHANGED")
        need(np.array_equal(pack["base_prediction"],
                            old.dense_from_queries(pack["base_queries"], prefix["soh_encoded"])),
             "BASE_DENSE_QUERY_HISTORY_IDENTITY_CHANGED")


def metric_record(fold, group, seed, prediction, labels, counts, *, old=None, independent=None):
    """Original nine scores plus independent fsum recomputation on same arrays."""
    if old is None or independent is None:
        old, independent = _scorers()
    summary, cells, valid = old.score_predictions(prediction, labels)
    expected = labels["mask"].copy() & (labels["target"].astype(np.float64) * .2 + .8 > .01)
    expected[:, :100] = False
    need(np.array_equal(valid, expected), "POINTWISE_SCORING_SUPPORT_CHANGED")
    check = independent.independently_check_rows(prediction, labels, cells)
    counts["scored_prediction_records"] += 1
    counts["independent_metric_checks"] += check["checks"]
    counts["maximum_independent_absolute_difference"] = max(
        counts["maximum_independent_absolute_difference"], check["max_absolute_difference"])
    return {"fold_id": fold["fold_id"], "task": fold["task"], "held_domain": fold["held_domain"],
            "group": group, "seed": seed, "summary": summary, "cells": cells}


def combine_phase_records(previous, current):
    """Keep the nonseeded frozen Ridge once; its exact saved risks must agree."""
    previous, current = list(previous), list(current)
    need(all(r.get("seed") in (None, 42) for r in previous) and
         all(r.get("seed") in (None, 3407) for r in current), "PHASE_RECORD_SEED_SCOPE_CHANGED")
    old_ridge = {r["fold_id"]: r for r in previous if r["group"] == "RIDGE"}
    new_ridge = {r["fold_id"]: r for r in current if r["group"] == "RIDGE"}
    need(len(old_ridge) == len(new_ridge) == 32 and set(old_ridge) == set(new_ridge),
         "RIDGE_BACKGROUND_MATRIX_CHANGED_BETWEEN_PHASES")
    need(all(old_ridge[fid] == new_ridge[fid] for fid in old_ridge),
         "RIDGE_COHORT_TARGET_SUPPORT_OR_RISK_CHANGED_BETWEEN_PHASES")
    return previous + [r for r in current if r["group"] != "RIDGE"]


def phase_decision(phase, result):
    need(phase in PHASE_SEEDS and result.get("seeds") ==
         ([42] if phase == "P0" else [42, 3407]), "REGISTERED_PHASE_METRIC_SCOPE_REQUIRED")
    checks = result["gate"].get("checks")
    need(isinstance(checks, dict) and checks and all(isinstance(v, bool) for v in checks.values()) and
         result["gate"]["status"] == ("PASS" if all(checks.values()) else "FAIL"),
         "METRIC_GATE_STATUS_AND_CHECKS_DISAGREE")
    passed = result["gate"]["status"] == "PASS"
    if phase == "P0":
        return "PASS_NATIVE_CURVE_INFORMATION_QUALIFICATION_SEED42" if passed else "STOP_NATIVE_CURVE_INFORMATION_P0"
    need("each_registered_seed_passes" in result["gate"]["checks"], "SEPARATE_SEED_GATES_REQUIRED")
    return "PASS_NATIVE_CURVE_INFORMATION_QUALIFICATION_TWO_SEEDS" if passed else "STOP_NATIVE_CURVE_INFORMATION_P1"


def _read_pack(c, path, expected_sha, counts=None):
    need(c.sha(path) == expected_sha, "SAVED_PREDICTION_HASH_CHANGED_BEFORE_DECODE")
    if counts is not None:
        counts["saved_prediction_pack_open_attempts"] += 1
    with np.load(path, allow_pickle=False) as archive:
        pack = {}
        for key in archive.files:
            pack[key] = archive[key].copy()
            if counts is not None:
                counts["saved_prediction_arrays_decoded"] += 1
        return pack


def _exclusive_claim(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation is the transaction boundary. A failure leaves the
    # claim in place: there is no automatic replay or second label read.
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n", extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def write_tables(directory, result):
    metrics = list(analysis.METRICS)
    support = ["supported_folds", "unique_battery_count", "task_fold_battery_appearances",
               "point_occurrences_across_task_folds", "seeds_not_duplicated"]
    fields = ["scope", "key", "seed", "group", "horizon", *metrics, *support]
    rows = []
    def add(item, seed):
        for window, groups in item["windows"].items():
            for group, values in groups.items():
                rows.append(dict(scope="overall", key="ALL", seed=seed, group=group,
                                 horizon=window, **values, **item["support"][window]))
        for scope in ("domain", "task"):
            for key, windows in item[scope + "s_windows"].items():
                for window, value in windows.items():
                    for group, risks in value["metrics"].items():
                        rows.append(dict(scope=scope, key=key, seed=seed, group=group,
                                         horizon=window, **risks, **value["support"]))
    add(result, "MEAN" if len(result["seeds"]) == 2 else str(result["seeds"][0]))
    for seed, value in result.get("per_seed", {}).items():
        add(value, seed)
    _write_csv(directory / "SUMMARY.csv", fields, rows)
    pair_rows = []
    for seed, item in [("MEAN" if len(result["seeds"]) == 2 else str(result["seeds"][0]), result),
                       *result.get("per_seed", {}).items()]:
        pair_rows.extend(dict(seed=seed, control=control, **values)
                         for control, values in item["battery_pairs"].items())
    _write_csv(directory / "BATTERY_PAIR_AGGREGATES.csv",
        ["seed", "control", "macro_fraction", "improved_task_fold_appearances",
         "supported_task_fold_appearances", "raw_appearance_fraction",
         "seed_risks_averaged_before_indicator"], pair_rows)


def render_report(phase, result, accounting, counts):
    fmt = lambda value: "NA" if value is None else f"{value:.9f}"
    lines = ["# 原生曲线信息基线：source 内部资格结果", "",
             f"**{phase_decision(phase, result)}**。本阶段只有 F 为预注册主候选；C/Z 不替代其触发后继预算。",
             f"当前 phase 新拟合 {accounting['completed_new_fits']} 次；本次评分新增训练、模型 forward、权重反序列化及统计拟合均为 0；只核对预绑定 checkpoint 的 byte SHA。",
             f"当前 phase 正式训练 {accounting['formal_epochs']} epoch、实际 optimizer.step {accounting['optimizer_steps']} 次；锁前独立合成资格 8 次、真实 source 调试 0 次。",
             "这是已反复暴露的 source 内部域留出开发资格，不是独立 outer 泛化、物理机制辨识或论文录用证据。", "",
             "|组|full MAE|full RMSE|MAPE%|near MAE|", "|---|---:|---:|---:|---:|"]
    for group in analysis.GROUPS:
        full, near = result["full"][group], result["near"][group]
        lines.append(f"|{group}|{fmt(full['mae'])}|{fmt(full['rmse'])}|{fmt(full['mape'])}|{fmt(near['mae'])}|")
    lines += ["", "逐域、逐任务、各种子与所有固定窗口九指标及支持见 SUMMARY.csv/RESULTS.json；逐电池记录、完整预测及标签/mask 仅保留私有。",
              "宏改善率采用任务/fold 等权，同电池先平均 seed 风险再计算严格改善指示；raw 比例来自相关 task-fold 出现次数，不能称多数独立电池。",
              "窗口 level/residual/cross 分量使用本电池 full 有效支持的有符号均值；近端分解不能忽略 cross，也不对应 LLI/LAM。宏 RMSE 为逐电池 RMSE 的宏均值。",
              "τ 是记录偏移，C 是运行容量比例代理，均不自动等同物理循环间隔、标准 RPT SOH 或不可逆退化状态。", "",
              f"独立逐点公式复算 {counts['independent_metric_checks']} 项，最大绝对差 {counts['maximum_independent_absolute_difference']:.12g}；固定容差 rel_tol=abs_tol=1e-12 继承原独立 scorer，没有按结果调阈值。",
              "**Ridge near 未纳入 F 晋级门**；即使数值资格全部通过，也不代表超过所有强直接函数基线或已成为最终论文模型。F/C 的差异仍包含尺度与优化条件，Z 的总参数相等也不意味着有效容量相等。",
              "若 P0 失败则停止当前 F 方向、不追加 seed；若 P1 失败不以双 seed 均值救援。保留负结果及全部旧 STOP，outer 封存。", ""]
    return "\n".join(lines)


def verify_background_binding(c, lock, phase):
    """Hash only the predeclared old background, never refit or select it."""
    from . import reference_transfer_common as legacy
    binding = lock.get("background_binding", {})
    need(c.sha(legacy.LOCK) == binding.get("old_lock_sha256"), "OLD_BACKGROUND_LOCK_CHANGED")
    original = c.read(legacy.LOCK)
    manifest = legacy.PRIVATE / "SOURCE_LABEL_READ_MANIFEST.json"
    need(original.get("private_label_read_manifest_sha256") == binding.get("old_label_manifest_sha256")
         and c.sha(manifest) == binding.get("old_label_manifest_sha256"),
         "OLD_BACKGROUND_SOURCE_LABEL_MANIFEST_CHANGED")
    seed = PHASE_SEEDS[phase]
    rows = [row for row in binding.get("records", []) if row.get("seed") in (None, seed)]
    expected = {(fold["fold_id"], group, None if group == "RIDGE" else seed)
                for fold in lock["folds"] for group in ("H", "H_STRONG", "RIDGE")}
    parsed = {}
    for row in rows:
        key = row.get("fold_id"), row.get("group"), row.get("seed")
        need(key in expected and key not in parsed, "UNREGISTERED_OR_DUPLICATE_OLD_BACKGROUND")
        unit = row["unit"]
        fold = next(f for f in lock["folds"] if f["fold_id"] == row["fold_id"])
        need(all(row.get(name) == fold[name] and unit.get(name) == fold[name]
                 for name in ("fold_id", "task", "held_domain")), "OLD_BACKGROUND_FOLD_CHANGED")
        directory = legacy.private_run(unit)
        expected_paths = {"source_receipt": legacy.receipt_path(unit),
            "held_prediction": directory / "held_predictions.npz",
            "selected_checkpoint": directory / ("selected_ridge.npz" if row["group"] == "RIDGE" else "selected.pt")}
        if row["group"] == "RIDGE":
            need(row["seed"] is None and unit.get("kind") == "RIDGE_GRID", "NONSEEDED_RIDGE_BACKGROUND_REQUIRED")
            expected_paths["Ridge_selection"] = directory / "grid_selection.json"
        else:
            need(unit.get("kind") == "MLP" and unit.get("group") == row["group"] and
                 unit.get("seed") == seed, "BACKGROUND_NEURAL_GROUP_OR_SEED_CHANGED")
        for name, path in expected_paths.items():
            entry = row.get(name)
            actual = c.inputs._resolve(entry)
            need(actual == path.resolve() and c.sha(actual) == entry["sha256"],
                 "PRELOCKED_BACKGROUND_PATH_OR_ARTIFACT_CHANGED")
        receipt = c.read(expected_paths["source_receipt"])
        need(receipt.get("status") == "COMPLETE" and receipt.get("lock_sha256") == binding["old_lock_sha256"]
             and receipt.get("unit") == unit and
             receipt.get("private_artifact_sha256", {}).get("held_predictions.npz") == row["held_prediction"]["sha256"],
             "OLD_BACKGROUND_SOURCE_RECEIPT_CHANGED")
        selected_name = expected_paths["selected_checkpoint"].name
        need(receipt["private_artifact_sha256"].get(selected_name) == row["selected_checkpoint"]["sha256"],
             "OLD_BACKGROUND_SELECTED_ARTIFACT_CHANGED")
        if row["group"] == "RIDGE":
            selection = c.read(expected_paths["Ridge_selection"])
            need(receipt.get("selected_alpha") == selection.get("selected_alpha") == row.get("selected_alpha")
                 and receipt["private_artifact_sha256"].get("grid_selection.json") == row["Ridge_selection"]["sha256"],
                 "PRESELECTED_RIDGE_ALPHA_OR_SELECTION_CHANGED")
        parsed[key] = row
    need(set(parsed) == expected and len(rows) == 96, "EXACT_96_PHASE_BACKGROUND_PREDICTIONS_REQUIRED")
    return legacy, original, parsed


def _guard(c, phase):
    need(phase in PHASE_SEEDS, "REGISTERED_PHASE_REQUIRED")
    lock, lock_sha = c.verify_lock()
    c.assert_phase_authorized(lock, phase)
    barrier, barrier_sha = c.verify_source_barrier(lock, phase)
    paths = c.phase_paths(phase)
    phase_units = c.units(seeds=(PHASE_SEEDS[phase],), folds=lock["folds"])
    validate_phase_barrier(barrier, phase=phase, lock_sha=lock_sha, barrier_sha=barrier_sha,
        publication=c.read(paths["barrier_publication"]), units=phase_units,
        source_status=c.SOURCE_STATUS)
    receipts = []
    for item in barrier["units"]:
        path = c.receipt_path(item["unit"])
        need(c.sha(path) == item["source_receipt_sha256"], "SOURCE_COUNTER_RECEIPT_CHANGED")
        receipts.append(c.read(path))
    verify_source_accounting(barrier, receipts)
    return lock, lock_sha, barrier, barrier_sha, paths, phase_units


def _load_held_labels_after_new_barrier(c, lock, lock_sha, phase, barrier_sha, legacy, original, fid, counts):
    """Scorer-only reader: the new stage/phase authority always comes first."""
    paths = c.phase_paths(phase)
    need(c.sha(c.LOCK) == lock_sha and c.sha(paths["barrier"]) == barrier_sha,
         "NEW_LOCK_OR_PHASE_BARRIER_CHANGED_BEFORE_TARGET_DECODE")
    publication = c.read(paths["barrier_publication"])
    need(publication.get("sha256") == barrier_sha and _sha_value(publication.get("remote_head"), 40),
         "NEW_PHASE_BARRIER_PUBLICATION_REQUIRED_BEFORE_TARGET_DECODE")
    need(c.sha(legacy.LOCK) == lock["background_binding"]["old_lock_sha256"] and
         original.get("private_label_read_manifest_sha256") ==
             lock["background_binding"]["old_label_manifest_sha256"], "SOURCE_TARGET_LINEAGE_CHANGED")
    return legacy.load_held_labels_after_barrier(original, fid, counts)


def _previous_phase_records(c, lock_sha):
    paths = c.phase_paths("P0")
    done = c.read(paths["finalization_done"])
    gate = c.read(paths["gate"])
    records_path = paths["private"] / "HELD_CELL_RECORDS.json"
    need(done.get("status") == "COMPLETE" and done.get("phase") == "P0" and
         done.get("lock_sha256") == lock_sha and
         c.sha(paths["finalization_done"]) == gate.get("finalization_done_sha256") and
         c.sha(records_path) == done.get("private_cell_records_sha256") ==
             gate.get("private_cell_records_sha256"), "PRIOR_PHASE_PRIVATE_SCORING_CHAIN_CHANGED")
    records = c.read(records_path)
    need(isinstance(records, list) and len(records) == 192, "EXACT_P0_RECORDS_REQUIRED")
    return records


def finalize(phase):
    """Actual entrypoint; engineering tests never call it with real authority."""
    c = _common()
    lock, lock_sha, barrier, barrier_sha, paths, phase_units = _guard(c, phase)
    folds = c.registered_folds(lock)
    claim = paths["private"] / "FINALIZATION_CLAIM.json"
    for output in (paths["gate"], paths["finalization_done"], paths["finalization_execution"],
                   paths["gate_publication"], paths["public"] / "RESULTS.json",
                   paths["public"] / "SUMMARY.csv", paths["public"] / "BATTERY_PAIR_AGGREGATES.csv",
                   paths["private"] / "HELD_CELL_RECORDS.json", paths["private"] / "SCORING_AUDIT.json",
                   paths["private"] / "FINALIZATION_LEDGER.json", paths["private"] / "FINALIZATION_FAILURE.json",
                   paths["private"] / "labels", paths["report"] / "RESULTS_REPORT.md"):
        need(not output.exists(), "FINALIZATION_OUTPUT_ALREADY_EXISTS_NO_REPLAY")
    _exclusive_claim(claim, {"status": "CLAIMED", "phase": phase, "lock_sha256": lock_sha,
                             "source_barrier_sha256": barrier_sha, "automatic_retry": False})
    counts = {"target_file_open_attempts": 0, "source_target_arrays_decoded": {"target": 0, "mask": 0},
              "saved_prediction_pack_open_attempts": 0, "saved_prediction_arrays_decoded": 0,
              "scored_prediction_records": 0, "independent_metric_checks": 0,
              "maximum_independent_absolute_difference": 0., "model_forwards": 0,
              "weight_deserializations": 0, "statistic_fits": 0, "new_fits": 0,
              "optimizer_steps": 0, "inner_evaluations": 0, "outer_evaluations": 0}
    try:
        legacy, original, backgrounds = verify_background_binding(c, lock, phase)
        # All new checked receipts/actual execution/selected artifacts were
        # verified by common.verify_source_barrier before this transaction.
        by_unit = {item["unit"]["unit_id"]: item for item in barrier["units"]}
        records, signatures, label_artifacts = [], {}, {}
        seed = PHASE_SEEDS[phase]
        old, independent = _scorers()
        for fold in folds:
            fid = fold["fold_id"]
            baseline = backgrounds[fid, "H_STRONG", seed]
            prefix = legacy.load_inputs(original, baseline["unit"], "held")
            need(prefix.get("role") == "source-held-inputs" and not {"target", "mask"}.intersection(prefix),
                 "HELD_PREFIX_READER_EXPOSED_TARGETS")
            packs = {}
            for group in ("H", "H_STRONG", "RIDGE"):
                entry = backgrounds[fid, group, None if group == "RIDGE" else seed]["held_prediction"]
                pack = _read_pack(c, c.inputs._resolve(entry), entry["sha256"], counts)
                verify_saved_prediction(pack, prefix, background=True, old=old)
                packs[group] = pack
            for unit in (u for u in phase_units if u["fold_id"] == fid):
                item = by_unit[unit["unit_id"]]
                pack = _read_pack(c, c.private_run(unit) / "held_predictions.npz", item["held_prediction_sha256"], counts)
                verify_saved_prediction(pack, prefix, old=old)
                need(np.array_equal(pack["base_queries"], packs["H_STRONG"]["queries"]) and
                     np.array_equal(pack["base_prediction"], packs["H_STRONG"]["prediction"]),
                     "FROZEN_H_BASE_DIFFERS_FROM_LOCKED_SELECTED_H_BACKGROUND")
                packs[unit["mode"]] = pack
            need(set(packs) == set(analysis.GROUPS), "COMPLETE_MATCHED_PHASE_PREDICTIONS_REQUIRED")
            labels = _load_held_labels_after_new_barrier(c, lock, lock_sha, phase, barrier_sha,
                                                        legacy, original, fid, counts)
            signatures[fid] = verify_label_values(labels, prefix)
            label_path = paths["private"] / "labels" / (fid + ".npz")
            c.save_npz(label_path, **labels)
            label_artifacts[fid] = c.sha(label_path)
            for group in analysis.GROUPS:
                record = metric_record(fold, group, None if group == "RIDGE" else seed,
                                       packs[group]["prediction"], labels, counts,
                                       old=old, independent=independent)
                record["evaluation_identity"] = signatures[fid]
                records.append(record)
            c.jwrite(paths["private"] / "FINALIZATION_LEDGER.json", {
                "status": "SCORING", "phase": phase, "lock_sha256": lock_sha,
                "source_barrier_sha256": barrier_sha, "completed_fold_count": len(signatures),
                "counts": counts, "automatic_retry": False})
        need(len(records) == 192 and len(signatures) == 32, "EXACT_PHASE_SCORING_MATRIX_REQUIRED")
        current_records = records
        if phase == "P1":
            records = combine_phase_records(_previous_phase_records(c, lock_sha), records)
        result = analysis.summarize(records, folds, seeds=(42,) if phase == "P0" else (42, 3407))
        accounting = {"completed_new_fits": 96, "completed_source_units": 96,
                      "formal_epochs": barrier["formal_epochs"], "optimizer_steps": barrier["optimizer_steps"],
                      "source_attempt_totals": barrier["accounting"],
                      "new_fits_during_scoring": 0, "new_ridge_fits": 0,
                      "scored_current_phase_records": len(current_records),
                      "combined_metric_records": len(records), "failed_units": 0,
                      "partial_units": 0, "unstarted_units": 0, "automatic_fit_retries": 0,
                      "synthetic_optimizer_steps_before_formal_lock": 8,
                      "real_source_debug_optimizer_steps": 0}
        c.jwrite(paths["private"] / "HELD_CELL_RECORDS.json", current_records)
        c.jwrite(paths["private"] / "SCORING_AUDIT.json", {"status": "PASS", "phase": phase,
            "lock_sha256": lock_sha, "source_barrier_sha256": barrier_sha,
            "pointwise_target_mask_identity": signatures, "counts": counts,
            "saved_label_artifact_sha256": label_artifacts,
            "independent_tolerance": INDEPENDENT_TOLERANCE})
        c.jwrite(paths["public"] / "RESULTS.json", result)
        write_tables(paths["public"], result)
        paths["report"].mkdir(parents=True, exist_ok=True)
        with (paths["report"] / "RESULTS_REPORT.md").open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(render_report(phase, result, accounting, counts))
        c.jwrite(paths["private"] / "FINALIZATION_LEDGER.json", {
            "status": "COMPLETE", "phase": phase, "lock_sha256": lock_sha,
            "source_barrier_sha256": barrier_sha, "completed_fold_count": 32,
            "counts": counts, "automatic_retry": False})
        done = {"status": "COMPLETE", "phase": phase, "lock_sha256": lock_sha,
                "source_barrier_sha256": barrier_sha,
                "results_sha256": c.sha(paths["public"] / "RESULTS.json"),
                "private_cell_records_sha256": c.sha(paths["private"] / "HELD_CELL_RECORDS.json"),
                "audit_sha256": c.sha(paths["private"] / "SCORING_AUDIT.json"),
                "ledger_sha256": c.sha(paths["private"] / "FINALIZATION_LEDGER.json"),
                "public_artifact_sha256": {name: c.sha(paths["public"] / name) for name in
                    ("RESULTS.json", "SUMMARY.csv", "BATTERY_PAIR_AGGREGATES.csv")},
                "results_report_sha256": c.sha(paths["report"] / "RESULTS_REPORT.md"),
                "accounting": accounting, "counts": counts}
        c.jwrite(paths["finalization_done"], done)
        gate = {"schema": "NATIVE_CURVE_FORMAL_GATE_DECISION_V1", "status": phase_decision(phase, result),
                "phase": phase, "seed": seed, "candidate": "F", "lock_sha256": lock_sha,
                "source_barrier_sha256": barrier_sha, "execution_validation": "PASS",
                "metric_gate": result["gate"], "finalization_done_sha256": c.sha(paths["finalization_done"]),
                "private_cell_records_sha256": done["private_cell_records_sha256"], "accounting": accounting,
                "outer_evaluations": 0, "inner_evaluations": 0,
                "scope": "development_information_qualification_not_final_paper_or_physical_identification"}
        c.jwrite(paths["gate"], gate)
        return gate
    except BaseException as error:
        c.jwrite(paths["private"] / "FINALIZATION_LEDGER.json", {"status": "FAILED", "phase": phase,
            "lock_sha256": lock_sha, "source_barrier_sha256": barrier_sha,
            "counts": counts, "automatic_retry": False})
        c.jwrite(paths["private"] / "FINALIZATION_FAILURE.json", {"status": "FAILED", "phase": phase,
            "lock_sha256": lock_sha, "source_barrier_sha256": barrier_sha,
            "error_type": type(error).__name__, "message": str(error), "counts": counts,
            "automatic_retry": False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=tuple(PHASE_SEEDS), required=True)
    args = parser.parse_args()
    gate = finalize(args.phase)
    print(json.dumps({"status": gate["status"], "phase": gate["phase"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

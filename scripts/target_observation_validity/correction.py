"""Versioned zero-placeholder priority repair with authenticated V1 reuse.

No old artifact is overwritten. Only cells selected by a frozen V1 reason are
deserialised again; model outputs and checkpoint files are never opened.
"""
from __future__ import annotations

from collections import Counter
import copy
from pathlib import Path

import numpy as np

from . import common as c
from .observation_v2 import REPAIR_CONFIG, REPAIR_REASON, REPAIRED_REASON, classify_record_v1_1
from .scanner import (_authenticated, _classify_cell, _cycle, _now, _read_pickle,
                      _stat, endpoint_summary)
from scripts.causal_delta_bridge.legacy_c_primitives import RoleRegistry

BASE_CENSUS_SHA = "6ce6391ca2e6840502d336b028ba2277b5f4971cf7a42106d1ec3df92b95ede4"
BASE_POSTSCAN_SHA = "470a3d9517191fbfbf2fe761f3cf35019431ae72bdc412c3f1bf73c11329d2f4"
VERSION = "OBSERVATION_SUPPORT_V1_1_PRIORITY_REPAIR"


def _paths():
    root = c.PRIVATE / "priority_v1_1"
    return {"root": root, "base": c.PRIVATE / "CENSUS_INDEX.json",
            "index": root / "CENSUS_INDEX.json", "receipt": root / "REPAIR_RECEIPT.json",
            "lock": root / "REPAIR_EXECUTION_LOCK.json", "scope": root / "REPAIR_SCOPE.json",
            "rules": c.REPORT / "OBSERVATION_RULES_V1_1.json",
            "markdown": c.REPORT / "OBSERVATION_RULES_V1_1.md"}


def _code_sha():
    paths = [Path(__file__), Path(__file__).with_name("observation_v2.py")]
    return {str(path.relative_to(c.ROOT)).replace("\\", "/"): c.sha(path) for path in paths}


def _frozen_json(path, value):
    if path.exists():
        c.require(c.read(path) == value, "PRIORITY_REPAIR_FROZEN_METADATA_CHANGED")
    else:
        c.write(path, value, exclusive=True)


def _base_and_scope():
    p = _paths()
    c.require(c.sha(p["base"]) == BASE_CENSUS_SHA, "PRIORITY_REPAIR_BASE_CENSUS_CHANGED")
    c.require(c.sha(c.PRIVATE / "POSTSCAN_RECEIPT.json") == BASE_POSTSCAN_SHA,
              "PRIORITY_REPAIR_BASE_POSTSCAN_CHANGED")
    base = c.read(p["base"])
    c.require(base["status"] == "COMPLETE" and len(base["cells"]) == 576 and not base["failed"],
              "PRIORITY_REPAIR_COMPLETE_BASE_REQUIRED")
    c.verify_rule_lock()
    v1_lock = c.read(c.PRIVATE / "SCAN_EXECUTION_LOCK.json")
    c.require(c.sha(c.PRIVATE / "SCAN_EXECUTION_LOCK.json") == base["scan_execution_lock_sha256"],
              "PRIORITY_REPAIR_V1_SCAN_LOCK_CHANGED")
    for relative, digest in v1_lock["code_sha256"].items():
        c.require(c.sha(c.ROOT / relative) == digest, "PRIORITY_REPAIR_FROZEN_V1_CODE_CHANGED")
    cells = {}
    for bid, item in base["cells"].items():
        summary = c.read(_authenticated(c.PRIVATE, item["summary"]))
        count = summary["reason_counts_all_provided"].get(REPAIR_REASON, 0)
        if count:
            cells[bid] = {"key": item["key"], "v1_reason_records": int(count),
                          "domain": summary["domain"], "v1_summary_sha256": item["summary"]["sha256"],
                          "v1_capacity_sha256": item["capacity_npz"]["sha256"]}
    c.require(len(cells) == 1 and sum(x["v1_reason_records"] for x in cells.values()) == 37,
              "PRIORITY_REPAIR_PREREGISTERED_REASON_SCOPE_CHANGED")
    return base, {"base_census_index_sha256": BASE_CENSUS_SHA,
                  "selection_reason": REPAIR_REASON, "cells": cells,
                  "selected_cells": 1, "v1_reason_records": 37}


def _freeze(base, scope):
    p = _paths(); p["root"].mkdir(parents=True, exist_ok=True)
    _frozen_json(p["scope"], scope)
    markdown = (
        "# 目标观测支持规则 V1.1：全零占位的判定优先级修复\n\n"
        "这是规则实现修复，不依据预测、误差或新排名制定。V1 的代码、锁、"
        "支持数组、报告和评分结果全部保留。新增训练和优化更新均为0。\n\n"
        "先执行冻结V1。仅当其原因是 `phase_or_time_measurement_incomplete`，且"
        " I/Qc/Qd 三数组均存在、非空、一维、等长、全部有限且严格等于0，"
        "同时冻结的独立容量来源登记为空，才将 uncertain 改为 invalid。"
        "不完整V/time不为明确的全零占位提供容量观测身份。其他结果保持不变。\n\n"
        "修复范围由V1原因摘要预先确定：1块电池、37条候选记录，均属ISU_ILCC。"
        "不是按已知电池身份、标签数值或模型表现挑选；不是37条必然被修改。\n\n"
        "仅重新读取该原因涉及的原文件一次，在同一内存中先完整复算V1，"
        "逐位核对所有原数组，再运行V1.1。仅允许 capacity_state 从3变2；"
        "其他数组逐位不变。575块复用经哈希认证的V1工件。同步重算受影响"
        "摘要和终点计数，不生成新标签、不恢复旧截止后的轨迹、不认证80%EOL。\n"
    )
    if p["markdown"].exists():
        c.require(p["markdown"].read_text(encoding="utf-8") == markdown,
                  "PRIORITY_REPAIR_MARKDOWN_CHANGED")
    else:
        p["markdown"].parent.mkdir(parents=True, exist_ok=True)
        with p["markdown"].open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(markdown)
    rules = {"version": VERSION, "base_rules_sha256": base["rules_sha256"],
             "base_census_index_sha256": BASE_CENSUS_SHA, "base_postscan_receipt_sha256": BASE_POSTSCAN_SHA,
             "repair_config": REPAIR_CONFIG, "classification_code_sha256": _code_sha(),
             "rules_markdown_sha256": c.sha(p["markdown"]),
             "scope": {"selected_cells": 1, "v1_reason_records": 37, "domain": "ISU_ILCC"},
             "predictions_or_new_rankings_used": False, "new_neural_fits": 0,
             "optimizer_updates": 0, "outer_scoring": False, "new_labels": 0}
    _frozen_json(p["rules"], rules)
    identity = {"version": VERSION, "base_census_index_sha256": BASE_CENSUS_SHA,
                "base_postscan_receipt_sha256": BASE_POSTSCAN_SHA,
                "base_v1_scan_lock_sha256": base["scan_execution_lock_sha256"],
                "rules_sha256": c.sha(p["rules"]), "scope_sha256": c.sha(p["scope"]),
                "code_sha256": _code_sha(), "permitted_state_change": "3_to_2_only",
                "all_other_array_bytes_unchanged": True, "raw_files_to_deserialise": 1,
                "model_outputs_opened": False, "new_neural_fits": 0, "optimizer_updates": 0}
    if p["lock"].exists():
        old = c.read(p["lock"])
        c.require({k: v for k, v in old.items() if k != "frozen_at_utc"} == identity,
                  "PRIORITY_REPAIR_EXECUTION_LOCK_CHANGED")
    else:
        c.write(p["lock"], {**identity, "frozen_at_utc": _now()}, exclusive=True)
    return c.sha(p["lock"])


def _array_equal_bits(left, right):
    return (left.dtype == right.dtype and left.shape == right.shape
            and np.ascontiguousarray(left).tobytes() == np.ascontiguousarray(right).tobytes())


def _apply_in_memory(raw, processed, legacy, old_receipt, old_arrays, old_summary, config):
    replay, replay_summary = _classify_cell(raw, processed, legacy, old_receipt, config=config)
    c.require(set(replay) == set(old_arrays), "PRIORITY_REPAIR_V1_ARRAY_KEYS_CHANGED")
    for key in replay:
        c.require(_array_equal_bits(replay[key], old_arrays[key]), "PRIORITY_REPAIR_V1_REPLAY_NOT_BITWISE:"+key)
    c.require(replay_summary["reason_counts_all_provided"] == old_summary["reason_counts_all_provided"],
              "PRIORITY_REPAIR_V1_REASON_REPLAY_CHANGED")
    c.require(replay_summary["record_state_counts_all_provided"] == old_summary["record_state_counts_all_provided"],
              "PRIORITY_REPAIR_V1_STATE_COUNTS_CHANGED")
    arrays = {key: value.copy() for key, value in replay.items()}
    observations, reasons, changes = [], Counter(), []
    nominal = old_summary["static_denominator"]["nominal_Ah"]
    dod = old_summary["static_denominator"]["DoD"]
    for record in raw["cycle_data"]:
        cycle = _cycle(record.get("cycle_number"))
        result = classify_record_v1_1(record, nominal, dod, config=config)
        reasons[result["reason"]] += 1
        observations.append({"cycle": cycle, **result})
        if result["reason"] == REPAIRED_REASON:
            changes.append({"cycle": cycle, "old_state": 3, "new_state": 2,
                            "old_reason": REPAIR_REASON, "new_reason": REPAIRED_REASON})
            if cycle <= 5000:
                c.require(replay["capacity_state"][cycle-1] == 3, "PRIORITY_REPAIR_NOT_UNCERTAIN_BASE")
                arrays["capacity_state"][cycle-1] = 2
    changed = arrays["capacity_state"] != replay["capacity_state"]
    c.require(np.all(replay["capacity_state"][changed] == 3) and
              np.all(arrays["capacity_state"][changed] == 2), "PRIORITY_REPAIR_FORBIDDEN_STATE_CHANGE")
    for key in arrays:
        if key != "capacity_state":
            c.require(_array_equal_bits(replay[key], arrays[key]), "PRIORITY_REPAIR_OTHER_ARRAY_CHANGED:"+key)
    c.require(np.array_equal(replay["capacity_state"] == 1, arrays["capacity_state"] == 1),
              "PRIORITY_REPAIR_SUPPORTED_MASK_CHANGED")
    endpoint, post = endpoint_summary(observations,
        legacy_last_cycle=old_receipt["target"]["legacy_last_supplied_cycle"],
        legacy_last_value=old_receipt["target"]["legacy_last_soh"],
        legacy_target_present=arrays["legacy_target_present"])
    summary = copy.deepcopy(old_summary)
    summary.update(record_state_counts_all_provided=dict(Counter(r["capacity_observation_state"] for r in observations)),
                   reason_counts_all_provided=dict(reasons), endpoint=endpoint, post_terminal=post,
                   legacy_score_state_counts={name: int(np.sum(legacy["target_mask"] &
                       (arrays["capacity_state"] == code))) for name, code in c.STATE.items()})
    return arrays, summary, changes, int(changed.sum())


def verify_priority_repair():
    """Fail closed on changed V1/V1.1 code, identity or referenced artifacts."""
    p = _paths(); base, scope = _base_and_scope()
    receipt = c.read(p["receipt"])
    c.require(receipt["status"] == "PASS", "PRIORITY_REPAIR_NOT_PASS")
    lock, rules = c.read(p["lock"]), c.read(p["rules"])
    c.require(lock["code_sha256"] == rules["classification_code_sha256"] == _code_sha(),
              "PRIORITY_REPAIR_CODE_SHA_CHANGED")
    c.require(c.sha(p["markdown"]) == rules["rules_markdown_sha256"], "PRIORITY_REPAIR_MD_CHANGED")
    c.require(c.sha(p["rules"]) == lock["rules_sha256"] == receipt["rules_sha256"], "PRIORITY_REPAIR_RULES_CHANGED")
    c.require(c.sha(p["scope"]) == lock["scope_sha256"] and c.read(p["scope"]) == scope,
              "PRIORITY_REPAIR_SCOPE_CHANGED")
    c.require(c.sha(p["lock"]) == receipt["repair_execution_lock_sha256"], "PRIORITY_REPAIR_LOCK_CHANGED")
    c.require(c.sha(p["index"]) == receipt["census_index_sha256"], "PRIORITY_REPAIR_INDEX_CHANGED")
    index = c.read(p["index"])
    c.require(index["status"] == "COMPLETE" and len(index["cells"]) == 576
              and set(index["cells"]) == set(base["cells"]), "PRIORITY_REPAIR_INDEX_COHORT_CHANGED")
    c.require(index["base_census_index_sha256"] == receipt["base_census_index_sha256"] == BASE_CENSUS_SHA,
              "PRIORITY_REPAIR_BASE_INDEX_BINDING_CHANGED")
    c.require(index["rules_sha256"] == receipt["rules_sha256"] and
              index["scan_execution_lock_sha256"] == receipt["repair_execution_lock_sha256"],
              "PRIORITY_REPAIR_ACTIVE_INDEX_LOCK_CHANGED")
    for bid, item in index["cells"].items():
        original = base["cells"][bid]
        _authenticated(c.PRIVATE, original["capacity_npz"])
        _authenticated(c.PRIVATE, original["summary"])
        _authenticated(c.PRIVATE, item["capacity_npz"])
        _authenticated(c.PRIVATE, item["summary"])
        if bid not in scope["cells"]:
            c.require(item == original, "PRIORITY_REPAIR_UNSELECTED_CELL_CHANGED")
    for relative, digest in receipt["private_artifact_sha256"].items():
        c.require(c.sha(c.PRIVATE / relative) == digest, "PRIORITY_REPAIR_RECEIPT_ARTIFACT_CHANGED")
    return receipt


def active_census_path():
    """Use V1.1 only after its PASS receipt and all hashes verify successfully."""
    p = _paths()
    if not p["receipt"].exists() or c.read(p["receipt"]).get("status") != "PASS":
        return p["base"]
    verify_priority_repair()
    return p["index"]


def run_priority_repair():
    """Freeze, authenticate and execute the single registered priority repair."""
    p = _paths()
    if p["receipt"].exists():
        return verify_priority_repair()
    base, scope = _base_and_scope()
    lock_sha = _freeze(base, scope)
    c.write(p["root"] / "REPAIR_STARTED.json", {"utc": _now(), "repair_execution_lock_sha256": lock_sha,
        "raw_files_to_deserialise": 1, "new_neural_fits": 0, "optimizer_updates": 0}, exclusive=True)
    old_manifest = c.read(c.OLD_PRIVATE / "P0_DATA_MANIFEST.json")
    audit = c.read(c.OLD_PRIVATE / "P0_TARGET_ALIGNMENT_AUDIT.json")
    alignment = {r["battery_id"]: r for r in audit["records"]}
    registry = RoleRegistry.from_file(c.C_DATA.parents[1] / "configs/N46_E02_EXECUTION_LOCK.json")
    index = copy.deepcopy(base)
    index.update(version=VERSION, status="RUNNING", base_census_index_sha256=BASE_CENSUS_SHA,
                 rules_sha256=c.sha(p["rules"]), scan_execution_lock_sha256=lock_sha)
    changed_records, dense_changes = [], 0
    artifacts = {}
    for bid in scope["cells"]:
        item = base["cells"][bid]; cell = old_manifest["cells"][bid]
        old_summary = c.read(_authenticated(c.PRIVATE, item["summary"]))
        old_arrays = c.load_npz(_authenticated(c.PRIVATE, item["capacity_npz"]))
        old_receipt = c.read(_authenticated(c.OLD_PRIVATE, cell["receipt"]))
        role = old_receipt["source_role"]
        registry.assert_access(role["task"], role["role"], bid, purpose="source_future")
        c.require(_stat(old_receipt["raw_path_private"]) == old_summary["source_identity"]["raw_stat"],
                  "PRIORITY_REPAIR_RAW_STAT_CHANGED")
        raw, io = _read_pickle(old_receipt["raw_path_private"], old_summary["source_identity"]["raw_sha256"])
        row = alignment[bid]
        processed, _ = _read_pickle(c.ROOT.parent / row["processed_relative_path"], row["processed_file_sha256"])
        legacy = c.load_npz(_authenticated(c.OLD_PRIVATE, cell["target"]))
        arrays, summary, changes, dense = _apply_in_memory(raw, processed, legacy, old_receipt,
            old_arrays, old_summary, c.read(c.REPORT / "OBSERVATION_RULES_V1.json")["classification_config"])
        changed_records.extend({"cell_key": item["key"], **change} for change in changes)
        dense_changes += dense
        directory = p["root"] / "cells" / item["key"]
        capacity, summary_file = directory / "capacity.npz", directory / "summary.json"
        c.save_npz(capacity, **arrays)
        summary.update(scan_execution_lock_sha256=lock_sha, rules_sha256=c.sha(p["rules"]),
                       capacity_npz_sha256=c.sha(capacity), version=VERSION,
                       priority_repair={"base_summary_sha256": item["summary"]["sha256"],
                                        "base_capacity_sha256": item["capacity_npz"]["sha256"],
                                        "raw_io_for_single_repair_read": io,
                                        "changed_records_all_provided": len(changes),
                                        "changed_dense_states": dense,
                                        "other_arrays_bitwise_unchanged": True})
        c.write(summary_file, summary)
        index["cells"][bid] = {"key": item["key"],
            "capacity_npz": {"path": str(capacity.relative_to(c.PRIVATE)).replace("\\", "/"), "sha256": c.sha(capacity)},
            "summary": {"path": str(summary_file.relative_to(c.PRIVATE)).replace("\\", "/"), "sha256": c.sha(summary_file)}}
        for path in (capacity, summary_file):
            artifacts[str(path.relative_to(c.PRIVATE)).replace("\\", "/")] = c.sha(path)
    delta_file = p["root"] / "STATE_CHANGE_LEDGER.json"
    c.write(delta_file, {"version": VERSION, "changes": changed_records, "model_scores_used": False})
    artifacts[str(delta_file.relative_to(c.PRIVATE)).replace("\\", "/")] = c.sha(delta_file)
    index.update(status="COMPLETE", completed_at_utc=_now())
    c.write(p["index"], index)
    receipt = {"status": "PASS", "version": VERSION, "cells": 576, "reused_v1_cells": 575,
               "reason_selected_cells": 1, "reason_selected_records": 37,
               "raw_files_deserialised_again": 1, "changed_records_all_provided": len(changed_records),
               "changed_dense_states": dense_changes, "permitted_changes_only_3_to_2": True,
               "all_other_arrays_bitwise_unchanged": True, "supported_masks_bitwise_unchanged": True,
               "base_census_index_sha256": BASE_CENSUS_SHA, "base_postscan_receipt_sha256": BASE_POSTSCAN_SHA,
               "rules_sha256": c.sha(p["rules"]), "repair_execution_lock_sha256": lock_sha,
               "census_index_sha256": c.sha(p["index"]), "private_artifact_sha256": artifacts,
               "new_neural_fits": 0, "optimizer_updates": 0, "new_target_labels_created": 0,
               "model_predictions_or_scores_used": False, "outer_scoring": False, "completed_at_utc": _now()}
    c.write(p["receipt"], receipt, exclusive=True)
    verify_priority_repair()
    print("priority_v1_1_repair_PASS cells=576 reused=575 new_raw_reads=1 new_training=0", flush=True)
    return receipt

"""Materialise the requested private per-point table from immutable summaries."""
from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from . import common as c
from .contracts import verify_effective_contract

ORIGIN_NAMES = {0: "absent", 1: "record_local_current_product_consistency_only",
                2: "cleaned_from_supported", 3: "copied_without_capacity",
                4: "interpolated", 5: "explicitly_synthetic", 6: "unknown"}
SEMANTIC_NAMES = {0: "unclear", 1: "reference_capacity", 2: "operational_capacity_proxy"}

def materialise_census(census_index_path=None):
    c.verify_rule_lock()
    census_index_path = Path(census_index_path or c.PRIVATE / "CENSUS_INDEX.json")
    source = c.read(census_index_path)
    c.require(source["status"] == "COMPLETE" and len(source["cells"]) == 576, "COMPLETE_CENSUS_REQUIRED")
    effective = verify_effective_contract(source)
    old = c.read(c.OLD_PRIVATE / "P0_DATA_MANIFEST.json")
    c.require(set(source["cells"]) == set(old["cells"]), "CENSUS_IDENTITY_CHANGED")
    roles = defaultdict(dict)
    for at, task in enumerate(c.TASKS):
        manifest = c.task_manifest(task)
        for role, ids in manifest["eligible_ids"].items():
            for bid in ids:
                c.require(at not in roles[bid], "DUPLICATE_ROLE_WITHIN_CONTEXT")
                roles[bid][at] = role
    q = np.zeros(5000, bool); q[c.query_indices()] = True
    private = {"status": "COMPLETE", "rules_sha256": source["rules_sha256"],
               "source_census_sha256": c.sha(census_index_path),
               "implementation_correction_sha256": effective["implementation_correction_sha256"],
               "task_axis": list(c.TASKS), "cells": {}, "new_target_labels_created": 0,
               "state_codes": c.STATE, "origin_codes": ORIGIN_NAMES,
               "semantics_codes": SEMANTIC_NAMES,
               "coordinate_definition": "canonical_cycle_equals_1_based_provided_product_cycle",
               "membership_definition": "old_frozen_supervised_or_scoring_points_in_registered_legal_role",
               "origin_boundary": "record_local_means_current_FP32_consistency_not_verified_historical_generation"}
    by_domain = {}
    endpoint_strata = {}
    for bid, entry in source["cells"].items():
        path = c.PRIVATE / entry["capacity_npz"]["path"]
        c.require(c.sha(path) == entry["capacity_npz"]["sha256"], "CENSUS_ARRAY_CHANGED")
        a = c.load_npz(path)
        summary_path = c.PRIVATE / entry["summary"]["path"]
        c.require(c.sha(summary_path) == entry["summary"]["sha256"], "CENSUS_SUMMARY_CHANGED")
        summary = c.read(summary_path)
        target_file = old["cells"][bid]["target"]
        p = c.OLD_PRIVATE / target_file["path"]
        c.require(c.sha(p) == target_file["sha256"], "OLD_TARGET_CHANGED")
        t = c.load_npz(p, ("target_encoded", "target_mask"))
        l = t["target_mask"]
        train = np.zeros((4, 5000), bool)
        val = np.zeros_like(train); inner = np.zeros_like(train)
        for at, role in roles[bid].items():
            if role == "train": train[at] = l & q
            elif role == "val": val[at] = l
            elif role == "inner": inner[at] = l
            else: raise RuntimeError("NON_AUTHORISED_ROLE_IN_CENSUS")
        arrays = {**a, "canonical_cycle": np.arange(1, 5001, dtype=np.int16),
                  "legacy_bridge_mask": l, "legacy_target_encoded": t["target_encoded"],
                  "source_query_membership_by_context": train,
                  "source_validation_membership_by_context": val,
                  "inner_scoring_membership_by_context": inner}
        output = c.PRIVATE / "point_table" / (entry["key"] + ".npz")
        c.save_npz(output, **arrays)
        private["cells"][bid] = {"key": entry["key"], "path": output.relative_to(c.PRIVATE).as_posix(),
                                 "sha256": c.sha(output), "roles": roles[bid]}
        domain = old["cells"][bid]["domain"]
        if domain not in by_domain:
            by_domain[domain] = {"batteries": 0, "legacy_score_points": 0, "states": Counter(),
                                 "origin_on_legacy_score": Counter(), "semantics_on_legacy_score": Counter(),
                                 "supported_origin": Counter(), "state_batteries": Counter(),
                                 "provided_record_states": Counter(), "endpoint_status_counts": Counter()}
        r = by_domain[domain]; r["batteries"] += 1; r["legacy_score_points"] += int(l.sum())
        r["provided_record_states"].update(summary["record_state_counts_all_provided"])
        endpoint_status = summary["endpoint"]["status"]
        r["endpoint_status_counts"][endpoint_status] += 1
        ep = endpoint_strata.setdefault(endpoint_status, {"batteries": 0, "post_stop_supported_candidates": 0,
                                                          "post_stop_fixed_query_candidates": 0,
                                                          "batteries_with_post_stop_supported": 0})
        ep["batteries"] += 1
        dense_candidates = summary["post_terminal"]["recoverable_dense_candidate_count"]
        ep["post_stop_supported_candidates"] += dense_candidates
        ep["post_stop_fixed_query_candidates"] += summary["post_terminal"]["recoverable_query_candidate_count"]
        ep["batteries_with_post_stop_supported"] += int(dense_candidates > 0)
        for name, code in c.STATE.items():
            mask = l & (a["capacity_state"] == code)
            r["states"][name] += int(mask.sum())
            r["state_batteries"][name] += int(mask.any())
        r["origin_on_legacy_score"].update(ORIGIN_NAMES[int(x)] for x in a["target_value_origin"][l])
        r["semantics_on_legacy_score"].update(SEMANTIC_NAMES[int(x)] for x in a["measurement_semantics"][l])
        v = l & (a["capacity_state"] == 1)
        r["supported_origin"].update(ORIGIN_NAMES[int(x)] for x in a["target_value_origin"][v])
    for row in by_domain.values():
        for key in ("states", "origin_on_legacy_score", "semantics_on_legacy_score", "supported_origin", "state_batteries",
                    "provided_record_states", "endpoint_status_counts"):
            row[key] = dict(row[key])
    c.write(c.PRIVATE / "TARGET_SUPPORT_CENSUS.json", private)
    public = {"status": "COMPLETE", "cells": 576, "by_domain": by_domain, "endpoint_status_strata": endpoint_strata,
              "rules_sha256": source["rules_sha256"],
              "implementation_correction_sha256": effective["implementation_correction_sha256"],
              "private_point_table_index_sha256": c.sha(c.PRIVATE / "TARGET_SUPPORT_CENSUS.json"),
              "new_target_labels_created": 0, "new_neural_fits": 0, "optimizer_updates": 0,
              "record_local_is_current_consistency_not_historical_processing_certification": True,
              "unknown_origin_does_not_exclude_supported_capacity_from_V": True}
    c.write(c.PUBLIC / "TARGET_SUPPORT_CENSUS.json", public)
    lines = ["# 全队列目标观测支持汇总", "", "576块登记电池统一规则；初次扫描每cell读取一次，context复用。占位判定优先级修复额外按reason筛选1cell重读，保留V1，其他575cell认证复用。表中每点只计一次，不把重复任务/seed当成独立观测。", "",
             "|域|电池|旧评分点|supported|invalid|uncertain|V内origin unknown|", "|---|---:|---:|---:|---:|---:|---:|"]
    for domain, row in sorted(by_domain.items()):
        s = row["states"]
        lines.append(f"|{domain}|{row['batteries']}|{row['legacy_score_points']}|{s.get('supported',0)}|{s.get('invalid',0)}|{s.get('uncertain',0)}|{row['supported_origin'].get('unknown',0)}|")
    lines += ["", "本地逐点NPZ包含canonical_cycle、coordinate_present、三态、value origin、测量语义、原target值及编码、原mask和三个[context,cycle]监督/评分成员矩阵。真实身份、逐点值与路径均保留私密忽略目录。", "",
              "终点后候选按endpoint_status_strata分层，包含原来可能合理按阈值停止后的观测，不能把候选总数等同错误截断损失。没有恢复新标签，也没有认证完整80% EOL。", "",
              "record_local分类仅指当前产品FP32数值一致，不证明历史生成脚本。未知值加工来源不使已有容量支持点进入U；参考容量认证不从operational proxy推导。原processed数值没有补齐、改写或与anchor对齐。", ""]
    (c.REPORT / "TARGET_SUPPORT_CENSUS.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return public

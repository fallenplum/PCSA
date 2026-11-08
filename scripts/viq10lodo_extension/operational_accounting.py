"""Independent JSON-only operational accounting for the completed 180-unit study.

No dataset loader, NumPy archive reader, model or metric scorer is imported.
Frozen scientific report generators remain untouched.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import tarfile

from . import common as e

ENGINEERING_SHA256 = "2e8b2e98b4e845bfe43265c44d66b9d2aaf7f97cf76dbc2c8c59d5f3ed7dd045"
REPAIR_ARCHIVE_SHA256 = "ca72cff12d0de65d82d382bcafb145aab1d002596590e8a8aa906f9d488c0b57"
REPAIR_ARCHIVE_PREFIX = ".cache/viq_only_10lodo_v1/extensions/four_baselines_v1/evaluation_replay_repair_v1"
UNKNOWN = "UNKNOWN_IF_FAILURE_PRECEDED_INTENT"
ARMS = (*e.base.ARMS, *e.ARMS)
INFERENCE_KEYS = ("wall_seconds", "cuda_event_seconds", "cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes")
APPENDIX_LINK = "[工程执行与修复成本附录](EXECUTION_REPAIR_APPENDIX.md)"


def require(condition, code):
    if not condition:
        raise RuntimeError(code)


def _sha(content):
    return hashlib.sha256(content).hexdigest()


def _json(path):
    require(path.suffix == ".json" and path.is_file() and not path.is_symlink(), "JSON_METADATA_FILE_REQUIRED")
    content = path.read_bytes()
    return dict(name=path.name, data=json.loads(content), sha256=_sha(content), bytes=len(content))


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _total(values):
    known = [float(value) for value in values if _finite(value)]
    return dict(total=sum(known) if known else None, measured_count=len(known), unknown_count=len(values)-len(known))


def _cost(rows, field):
    blocks = [row.get(field, {}) for row in rows]
    result = {key: _total([block.get(key) for block in blocks]) for key in INFERENCE_KEYS[:2]}
    for key in INFERENCE_KEYS[2:]:
        values = [block.get(key) for block in blocks if _finite(block.get(key))]
        result[key] = dict(maximum=max(values) if values else None, measured_count=len(values), unknown_count=len(blocks)-len(values))
    result["microbatch_counts"] = dict(sorted(Counter(str(block.get("microbatch", "UNKNOWN")) for block in blocks).items()))
    result["forward_microbatches"] = _total([block.get("forward_microbatches") for block in blocks])
    result["cell_presentations"] = _total([block.get("cells") for block in blocks])
    result["wall_scope"] = "input_transfer_and_full_forward_with_shared_GPU_contention"
    result["cuda_event_scope"] = "reported_CUDA_event_interval_not_exclusive_kernel_compute"
    result["allocator_scope"] = "this_process_model_and_live_tensors_other_GPU_processes_excluded"
    return result


def _name(row):
    unit = row.get("unit")
    return unit.get("name") if isinstance(unit, dict) else unit if isinstance(unit, str) else row.get("name")


def _unique_events(documents, suffix):
    found = {}
    for document in documents:
        if not document["name"].endswith(suffix) or not isinstance(document["data"], list):
            continue
        for row in document["data"]:
            if isinstance(row, dict):
                found[_sha(json.dumps(row, sort_keys=True).encode())] = row
    return sorted(found.values(), key=lambda row: float(row.get("unix", 0)))


def _old_failures(documents, units):
    failures, runtime, preserved, log_hashes = {}, {}, {}, {}
    for document in documents:
        value = document["data"]
        if not isinstance(value, dict):
            continue
        name = _name(value)
        if document["name"].endswith("public_failure.json") and value.get("status") == "FAILED_RETAINED" and name in units:
            require(value["unit"] == units[name], "FAILURE_SNAPSHOT_UNIT_IDENTITY_CHANGED")
            failures[name] = value
            preserved[document["sha256"]] = "retained_public_failure_json"
        if document["name"].endswith("private_runtime.json") and name in units:
            runtime[name] = value
            preserved[document["sha256"]] = "retained_private_runtime_json"
        if document["name"].endswith("public_runtime.json") and name in units:
            preserved[document["sha256"]] = "retained_public_runtime_json"
        if document["name"].endswith("PRIOR_ATTEMPT.json") and name in units:
            files = value.get("files", {})
            log = files.get("original_evaluate.log")
            if isinstance(log, dict) and isinstance(log.get("sha256"), str):
                log_hashes[name] = log["sha256"]
    events = _unique_events(documents, "WORKER_EVENTS_evaluate.json")
    starts, durations = {}, {}
    expected_failures = {_name(row) for row in events if row.get("returncode") is not None
                         and row["returncode"] != 0 and _name(row) in units}
    require(set(failures) == set(runtime) == set(log_hashes) == expected_failures,
            "ORIGINAL_FAILURE_EVIDENCE_COVERAGE_CHANGED")
    for row in events:
        name = _name(row)
        if name not in failures:
            continue
        if row.get("event") == "START":
            starts[name] = row.get("unix")
        elif row.get("returncode") is not None and row["returncode"] != 0:
            start = starts.get(name)
            elapsed = row.get("unix", 0) - start if _finite(start) else None
            if _finite(elapsed):
                durations[name] = elapsed
    return dict(
        failed_unit_count=len(failures), model_counts=dict(Counter(value["unit"]["arm"] for value in failures.values())),
        controller_observed_wall_seconds=_total([durations.get(name) for name in failures]),
        wall_scope="controller_START_to_FINISH_including_poll_latency",
        original_private_runtime_count=len(runtime),
        original_private_runtime_without_end_count=sum("end_unix" not in value for value in runtime.values()),
        retained_old_log_count=len(log_hashes),
        retained_failure_runtime_sha256=[dict(kind=kind, sha256=digest) for digest, kind in sorted(preserved.items())],
        retained_old_log_sha256=sorted(set(log_hashes.values())),
        uncommitted_physical_forward_label_visits=UNKNOWN,
    )


def _repair(documents, registered):
    events = _unique_events(documents, "EVENTS.json")
    starts, finished = {}, {}
    for row in events:
        if row.get("status") not in ("EVALUATION_ATTEMPT_STARTED", "EVALUATION_ATTEMPT_FINISHED"):
            continue
        name = _name(row)
        require(name in registered and row.get("unit") == registered[name]["unit"]
                and row.get("origin") == registered[name]["origin"], "REPAIR_EVENT_REGISTERED_UNIT_REQUIRED")
        key = (row.get("origin"), name, row.get("started_unix"))
        (starts if row["status"] == "EVALUATION_ATTEMPT_STARTED" else finished)[key] = row
    require(set(starts) == set(finished), "REPAIR_ATTEMPT_EVENTS_INCOMPLETE")
    successful = [row for row in finished.values() if row.get("returncode") == 0 and row.get("complete_receipt_verified") is True]
    failed = [row for row in finished.values() if row.get("returncode") != 0 or row.get("complete_receipt_verified") is not True]
    return dict(attempts_started=len(starts), successful_attempts=len(successful), failed_attempts=len(failed),
        unfinished_attempts=len(set(starts)-set(finished)),
        successful_attempts_by_origin=dict(Counter(row.get("origin") for row in successful)),
        controller_observed_wall_seconds=_total([row.get("wall_seconds") for row in finished.values()]),
        wall_scope="controller_observed_duration_including_poll_latency",
        source_microbatch_counts=dict(Counter(str(row.get("intended_source_microbatch", "UNKNOWN")) for row in starts.values())),
        target_microbatch_counts=dict(Counter(str(row.get("target_microbatch", "UNKNOWN")) for row in starts.values())),
        repair_lock_sha256=sorted({row["repair_lock_sha256"] for row in starts.values() if "repair_lock_sha256" in row}),
        new_training_fits=0, optimizer_updates=0, target_selection_updates=0)


def _migrations(documents, fits):
    events = _unique_events(documents, "EVENTS.json")
    failures = [row for row in events if row.get("status") == "MIGRATION_FAILED_CLOSED"]
    starts = {(_name(row), row.get("pid")):row for row in events if row.get("status") == "REPLACEMENT_SOURCE_WORKER_STARTED"}
    open_pauses, pauses = {}, []
    for row in events:
        name = _name(row)
        if row.get("status") == "VALIDATED_PAUSED_BOUNDARY":
            open_pauses[name] = row
        if row.get("status") in ("REPLACEMENT_SOURCE_WORKER_STARTED", "ORIGINAL_WORKER_RESUMED_AFTER_ABORT", "NO_MIGRATION_COMPLETE_BOUNDARY_NORMAL_WORKER_CONTINUES") and name in open_pauses:
            begin = open_pauses.pop(name)
            interval = float(row["unix"]) - float(begin["unix"])
            require(interval >= 0, "MIGRATION_EVENT_TIME_ORDER_INVALID")
            boundary = begin.get("boundary", {})
            timestamp = boundary.get("last_stamp", {}).get("mtime_ns")
            upper = float(row["unix"]) - timestamp/1e9 if _finite(timestamp) else None
            pauses.append(dict(observed_interval_seconds=interval,
                scope="validated_paused_boundary_event_to_replacement_launch_or_original_continue_event",
                exact_SIGSTOP_to_first_forward_seconds="UNKNOWN",
                pause_to_process_launch_lower_bound_seconds=interval,
                checkpoint_write_to_process_launch_seconds=upper,
                source_boundary_epoch=boundary.get("epoch"), source_boundary_update=boundary.get("update")))
    failed_runs = []
    for document in documents:
        if not document["name"].endswith("EVENTS.json") or not isinstance(document["data"], list):
            continue
        rows = document["data"]
        label = "migration_v1" if "_gpu_move_v1/" in document["name"] else "migration_v2" if "_gpu_move_v2/" in document["name"] else "other_engineering_run"
        first = next((row.get("unix") for row in rows if row.get("status") == "PREFLIGHT_VERIFIED"), None)
        for row in rows:
            if row.get("status") == "MIGRATION_FAILED_CLOSED":
                elapsed = row.get("unix", 0)-first if _finite(first) else None
                entry = dict(attempt=label, exception_type=row.get("error_type", "UNKNOWN"),
                    preflight_to_failure_seconds=elapsed if _finite(elapsed) else None,
                    wall_scope="engineering_event_interval_including_checkpoint_wait_and_audit")
                if entry not in failed_runs:
                    failed_runs.append(entry)
    by_name = {row["unit"]["name"]: row for row in fits}
    resumes = []
    for (name, _), row in starts.items():
        require(name in by_name, "MIGRATED_UNIT_MUST_REMAIN_REGISTERED_SOURCE_FIT")
        fit = by_name[name]
        resumes.append(dict(arm=fit["unit"]["arm"], fold=fit["unit"]["fold"], seed=fit["unit"]["seed"],
            selected_update=fit.get("selected_update"), successful_updates=fit.get("successful_updates"),
            physical_gpu_after=row.get("gpu", {}).get("index"),
            formal_new_unit_added=False, logical_execution_identity_continued=True))
    return dict(engineering_failed_migration_attempts=len(failures),
        failed_attempt_error_types=dict(Counter(row.get("error_type", "UNKNOWN") for row in failures)),
        failed_attempt_detail_scope="recorded_JSON_exception_type_only",
        failed_migration_attempts=failed_runs, source_checkpoint_resume_count=len(starts), resumed_fits=resumes,
        pause_intervals=pauses, unclosed_confirmed_pauses=len(open_pauses),
        unwritten_intent_physical_forward_label_visits=UNKNOWN,
        fit_recovery_events_total=sum(len(row.get("recovery_events") or []) for row in fits))


def build_accounting(evaluations, fits, repair_documents, migration_documents, seal_before, seal_after, engineering_evidence, repair_evidence=None):
    require(len(evaluations) == 180 and len({row["unit"]["name"] for row in evaluations}) == 180,
            "ALL_180_COMPLETE_EVALUATION_RECEIPTS_REQUIRED")
    require(all(row["status"] == "COMPLETE" and row.get("new_optimizer_updates") == 0
                and row.get("target_used_for_selection") is False for row in evaluations), "EVALUATION_IDENTITY_OR_SELECTION_CHANGED")
    require(len(fits) == 164 and len({row["unit"]["name"] for row in fits}) == 164
            and all(row["status"] == "COMPLETE" for row in fits), "ALL_164_SOURCE_FIT_RECEIPTS_REQUIRED")
    require(set(seal_before) == set(seal_after) == {"base", "extension"} and seal_before == seal_after,
            "SOURCE_SELECTION_SEAL_BYTES_CHANGED")
    require(Counter(row["unit"]["arm"] for row in evaluations) == Counter({arm:20 for arm in ARMS}), "NINE_MODEL_EVALUATION_COVERAGE_REQUIRED")
    by_model = {}
    for arm in ARMS:
        rows = [row for row in evaluations if row["unit"]["arm"] == arm]
        training = [row for row in fits if row["unit"]["arm"] == arm]
        by_model[arm] = dict(successful_evaluations=len(rows), new_source_fits=len(training),
            evaluator_observed_seconds=_total([row.get("seconds") for row in rows]),
            source_inference_cost=_cost(rows, "source_inference_cost"), target_inference_cost=_cost(rows, "target_inference_cost"),
            successful_training_updates=_total([row.get("successful_updates", row.get("optimizer_updates")) for row in training]),
            source_training_seconds=_total([row.get("training_seconds") for row in training]),
            source_validation_seconds=_total([row.get("validation_seconds") for row in training]))
    base_units = {row["unit"]["name"]:row["unit"] for row in evaluations if row["origin"] == "base"}
    repair = _repair(repair_documents, {row["unit"]["name"]:row for row in evaluations})
    require(repair["unfinished_attempts"] == 0, "REPAIR_ATTEMPT_EVENTS_INCOMPLETE")
    result = dict(status="COMPLETE_OPERATIONAL_ACCOUNTING_180_EVALUATIONS", schema_version="operational_accounting_v1",
        successful_evaluations=180, new_source_fit_receipts=164, certified_reused_source_units=16,
        evaluator_observed_seconds=_total([row.get("seconds") for row in evaluations]),
        evaluator_seconds_scope="eval_one_measured_wall_including_restore_scoring_and_archive_IO",
        source_inference_cost=_cost(evaluations,"source_inference_cost"), target_inference_cost=_cost(evaluations,"target_inference_cost"),
        by_model=by_model, original_evaluation_failures=_old_failures(repair_documents,base_units),
        pure_evaluation_repair=repair, source_checkpoint_migration=_migrations(migration_documents,fits),
        source_selection_seal_identity=dict(before_sha256=seal_before,after_sha256=seal_after,unchanged=True,
            scope="before_and_after_evaluation_replay_repair"),
        engineering_evidence=engineering_evidence,
        repair_evidence=repair_evidence or dict(provenance="in_memory_JSON_documents",json_document_count=len(repair_documents)),
        evidence_sha256=dict(evaluation_receipts=sorted(row["metadata_sha256"] for row in evaluations),
            source_fit_receipts=sorted(row["metadata_sha256"] for row in fits),
            private_repair_JSON=sorted({row["sha256"] for row in repair_documents}),
            private_engineering_JSON=sorted({row["sha256"] for row in migration_documents})),
        frozen_scientific_report_code_modified=False, metric_recalculation_performed=False,
        dataset_or_label_arrays_read=False, unknown_additional_physical_accesses=UNKNOWN,
        reused_training_cost_scope="prior_16_training_costs_remain_in_the_frozen_main_report", appendix_link=APPENDIX_LINK)
    return result


def _read_tree(directory):
    require(directory.is_dir(), "PRIVATE_JSON_EVIDENCE_DIRECTORY_REQUIRED")
    documents = []
    for path in sorted(directory.rglob("*.json")):
        row = _json(path)
        row["name"] = path.relative_to(directory).as_posix()
        documents.append(row)
    return documents


def _repair_metadata():
    """Prefer the complete authenticated bundle over any partial extracted tree."""
    archive = e.PRIVATE / "transport" / "evaluation_replay_repair_final.tar.gz"
    if not archive.is_file():
        documents = _read_tree(e.PRIVATE / "evaluation_replay_repair_v1")
        return documents, dict(provenance="expanded_private_JSON_files", bundle_hash_verified=None,
                               json_document_count=len(documents))
    require(not archive.is_symlink() and e.sha(archive) == REPAIR_ARCHIVE_SHA256,
            "REPAIR_ARCHIVE_SHA256_MISMATCH")
    documents, seen = [], set()
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            name = PurePosixPath(member.name)
            require(not name.is_absolute() and "\\" not in member.name and ":" not in member.name
                    and all(part not in ("", ".", "..") for part in member.name.split("/"))
                    and member.name.startswith(REPAIR_ARCHIVE_PREFIX + "/"),
                    "REPAIR_ARCHIVE_MEMBER_PATH_INVALID")
            require(member.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and member.sparse is None
                    and member.size >= 0, "REPAIR_ARCHIVE_NONREGULAR_MEMBER_REJECTED")
            require(member.name.casefold() not in seen, "REPAIR_ARCHIVE_DUPLICATE_MEMBER_REJECTED")
            seen.add(member.name.casefold())
            if not member.name.endswith(".json"):
                continue
            content = source.extractfile(member).read()
            require(len(content) == member.size, "REPAIR_ARCHIVE_JSON_TRUNCATED")
            documents.append(dict(name=member.name[len(REPAIR_ARCHIVE_PREFIX)+1:],
                data=json.loads(content), sha256=_sha(content), bytes=len(content)))
    return documents, dict(bundle_sha256=REPAIR_ARCHIVE_SHA256, bundle_hash_verified=True,
                           json_document_count=len(documents))


def _engineering():
    archive = e.PRIVATE / "transport" / "engineering_migrations_final.tar.gz"
    if archive.is_file():
        require(e.sha(archive) == ENGINEERING_SHA256, "ENGINEERING_ARCHIVE_SHA256_MISMATCH")
        documents = []
        with tarfile.open(archive, "r:gz") as source:
            for member in source:
                name = PurePosixPath(member.name)
                require(not name.is_absolute() and ".." not in name.parts, "ENGINEERING_ARCHIVE_MEMBER_PATH_INVALID")
                if not member.isfile() or not member.name.endswith(".json"):
                    continue
                content = source.extractfile(member).read()
                documents.append(dict(name=member.name, data=json.loads(content), sha256=_sha(content), bytes=len(content)))
        return documents, dict(bundle_sha256=ENGINEERING_SHA256,bundle_hash_verified=True,json_document_count=len(documents))
    documents = _read_tree(e.PRIVATE / "engineering_migrations")
    return documents, dict(expected_transport_bundle_sha256=ENGINEERING_SHA256,
        bundle_hash_verified=None, provenance="expanded_private_JSON_files",json_document_count=len(documents))


def collect_metadata():
    evaluations, fits = [], []
    after = {}
    for origin, common in (("base",e.base),("extension",e)):
        lock_sha = common.sha(common.REPORT/"EXPERIMENT_LOCK.json")
        after[origin] = common.sha(common.PUBLIC/"SOURCE_SELECTIONS_SEALED.json")
        for unit in common.units():
            document = _json(common.PUBLIC/"evaluation_receipts"/(unit["name"]+".json"))
            row = document["data"]
            require(row["unit"] == unit and row["lock_sha256"] == lock_sha
                    and row["source_selection_seal_sha256"] == after[origin], "EVALUATION_RECEIPT_IDENTITY_CHANGED")
            evaluations.append(dict(row, origin=origin, metadata_sha256=document["sha256"]))
            if unit["action"] == "new_train":
                document = _json(common.PUBLIC/"fits"/(unit["name"]+".json"))
                fit = document["data"]
                require(fit["unit"] == unit and fit["lock_sha256"] == lock_sha, "SOURCE_FIT_RECEIPT_IDENTITY_CHANGED")
                fits.append(dict(fit,origin=origin,metadata_sha256=document["sha256"]))
    repair_documents, repair_evidence = _repair_metadata()
    contexts = [row["data"] for row in repair_documents if row["name"] == "FROZEN_CONTEXT.json"]
    require(len(contexts) == 1, "ONE_COMPLETE_REPAIR_FROZEN_CONTEXT_REQUIRED")
    context = contexts[0]
    before = {origin:context["origins"][origin]["source_selection_seal_sha256"] for origin in ("base","extension")}
    migration_documents, evidence = _engineering()
    return evaluations,fits,repair_documents,migration_documents,before,after,evidence,repair_evidence


def _display(value):
    return "UNKNOWN" if value is None else f"{value:.3f}"


def render_appendix(summary):
    failure=summary["original_evaluation_failures"];repair=summary["pure_evaluation_repair"];migration=summary["source_checkpoint_migration"]
    lines=["# 工程执行与修复成本附录","","## 完成范围","",
        f"共{summary['successful_evaluations']}项成功评价、{summary['new_source_fit_receipts']}份新增source训练回执和16项认证复用。"
        "本附录依据JSON回执与私有工程记录统计，主指标沿用冻结报告。","","## 推理与评价成本","",
        "evaluator耗时为eval_one实测wall，包含恢复、评分与归档IO。source和target推理wall包含输入搬运、完整forward和共享GPU争用。"
        "CUDA event区间与进程显存峰值分别列示，其口径覆盖各自事件区间和进程存活张量。","",
        "| 模型 | 成功评价 | evaluator秒 | source推理秒 | target推理秒 | source峰值分配GiB | target峰值分配GiB |",
        "| --- | --- | --- | --- | --- | --- | --- |"]
    for arm,row in summary["by_model"].items():
        source=row["source_inference_cost"];heldout=row["target_inference_cost"]
        source_peak=source["cuda_peak_allocated_bytes"]["maximum"];heldout_peak=heldout["cuda_peak_allocated_bytes"]["maximum"]
        lines.append("| "+" | ".join([arm,str(row["successful_evaluations"]),_display(row["evaluator_observed_seconds"]["total"]),
            _display(source["wall_seconds"]["total"]),_display(heldout["wall_seconds"]["total"]),
            _display(source_peak/2**30 if source_peak is not None else None),
            _display(heldout_peak/2**30 if heldout_peak is not None else None)])+" |")
    observed=failure["controller_observed_wall_seconds"]
    lines += ["","## 旧失败与纯评价修复","",
        f"旧评价保留{failure['failed_unit_count']}个失败单元。旧controller START至FINISH的可观测耗时覆盖{observed['measured_count']}项，"
        f"合计{_display(observed['total'])}秒，另有{observed['unknown_count']}项耗时未知。"
        "该口径含controller轮询延迟，缺失耗时保留UNKNOWN。",
        f"纯评价修复实际启动{repair['attempts_started']}次，成功{repair['successful_attempts']}次，失败{repair['failed_attempts']}次。"
        "controller observed wall与evaluator实测wall分开记录。source选择封存的前后字节SHA一致。",
        f"原失败日志已保留{failure['retained_old_log_count']}份SHA摘要，旧private runtime中{failure['original_private_runtime_without_end_count']}份缺少结束时间。",
        "","## 断点恢复与迁移","",
        f"工程记录包含{migration['engineering_failed_migration_attempts']}次迁移尝试失败和{migration['source_checkpoint_resume_count']}次source断点恢复。"
        "恢复沿用同一正式单元与既定source选择预算。工程尝试事件间隔可与source训练重叠，单独保留其口径。"]
    for attempt in migration["failed_migration_attempts"]:
        lines.append(f"{attempt['attempt']}的JSON记录异常类型为{attempt['exception_type']}，preflight至失败事件间隔为{_display(attempt['preflight_to_failure_seconds'])}秒。")
    for interval in migration["pause_intervals"]:
        lines.append(f"已确认暂停事件至恢复进程启动或原进程CONT的事件间隔为{_display(interval['observed_interval_seconds'])}秒。"
            "该时间是事件口径，精确SIGSTOP至首个forward时长保留UNKNOWN。")
    lines += ["","## 证据与解释边界","",
        "公私有失败、runtime、日志及工程JSON的SHA摘要保存在OPERATIONAL_ACCOUNTING.json。私有路径、完整日志正文与个体记录保留在私有证据中。"
        "未写入durable INTENT前的额外物理forward和标签访问保留UNKNOWN_IF_FAILURE_PRECEDED_INTENT。",
        "优势是成功评价与失败工程成本分账、口径和缺失值可追溯。风险是轮询延迟、部分旧runtime缺少结束标记以及暂停事件的观测边界。",""]
    return "\n".join(lines)


def append_link_to_main_report():
    path=e.REPORT/"FINAL_REPORT.md"
    require(path.is_file(), "COMPLETED_MAIN_REPORT_REQUIRED_BEFORE_APPENDIX_LINK")
    content=path.read_text(encoding="utf-8")
    if APPENDIX_LINK not in content:
        path.write_text(content.rstrip()+"\n\n## 工程执行附录\n\n"+APPENDIX_LINK+"\n",encoding="utf-8",newline="\n")


def generate(*, link_main_report=False):
    summary=build_accounting(*collect_metadata())
    from scripts.viq10lodo import publication
    content=json.dumps(summary,ensure_ascii=False,indent=2)+"\n"
    require(not publication.scan_text("results/"+e.STAGE+"/OPERATIONAL_ACCOUNTING.json",content), "OPERATIONAL_ACCOUNTING_PRIVACY_SCAN_FAILED")
    appendix=render_appendix(summary)
    require(not publication.scan_text("report/"+e.STAGE+"/EXECUTION_REPAIR_APPENDIX.md",appendix), "OPERATIONAL_APPENDIX_PRIVACY_SCAN_FAILED")
    e.write(e.PUBLIC/"OPERATIONAL_ACCOUNTING.json",summary)
    path=e.REPORT/"EXECUTION_REPAIR_APPENDIX.md";path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(appendix,encoding="utf-8",newline="\n")
    if link_main_report:
        append_link_to_main_report()
    return summary


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--generate",action="store_true")
    parser.add_argument("--link-main-report",action="store_true")
    arguments=parser.parse_args()
    require(arguments.generate,"EXPLICIT_GENERATE_REQUIRED_AFTER_ALL_180_EVALUATIONS_COMPLETE")
    result=generate(link_main_report=arguments.link_main_report)
    print(json.dumps(dict(status=result["status"],successful_evaluations=result["successful_evaluations"],
        repair_attempts=result["pure_evaluation_repair"]["attempts_started"])))

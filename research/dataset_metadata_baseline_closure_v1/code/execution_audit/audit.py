"""Read-only JSON execution accounting for90 V1 and30 TimeV2 source fits.

No model package, tensor checkpoint, scientific array or network tool is used.
Completed fit receipts supply their original cost counters. Partial jobs use
small JSON step/recovery ledgers, with missing information kept explicit.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics

import archive_coverage


V1 = "viq_only_10lodo_source_adaptation_v1"
TIME = "viq_only_10lodo_time_batched_v2"
OLD = "viq_only_10lodo_baseline_validity_repair_v1"
SAMBA = "dataset_metadata_baseline_closure_v1_samba_fp64"
ACTIVE_V1_ARMS = ("CPMLP-VIQ", "S-Mamba-VIQ", "PatchTST-VIQ")
DEBUG_ARMS = ACTIVE_V1_ARMS + ("TimeMixerPP-VIQ",)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class Reader:
    def __init__(self):
        self.files = {}

    def read(self, path, optional=False, track=True):
        path = Path(path)
        require(path.suffix == ".json", "ONLY_JSON_INPUTS_ARE_ALLOWED")
        if optional and not path.is_file():
            return None
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if track:
            self.files[str(path.resolve())] = dict(sha256=digest, bytes=len(payload))
        return json.loads(payload.decode("utf-8-sig")), digest


def optional_value(reader, path):
    loaded = reader.read(path, optional=True)
    return loaded[0] if loaded else None


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".building")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def coordinates(value, expected):
    return all(value.get(key) == expected[key] for key in ("name", "arm", "fold", "seed"))


def registered(reader, project):
    registrations, locks = [], {}
    for stage in (V1, TIME):
        lock_path = project / "report" / stage / "EXPERIMENT_LOCK.json"
        lock, digest = reader.read(lock_path)
        locks[stage] = digest
        selected = [unit for unit in lock["units"] if stage == TIME or unit["arm"] in ACTIVE_V1_ARMS]
        require(len(selected) == (90 if stage == V1 else 30), "EXACT90_V1_AND30_TIME_V2_REGISTRATION_REQUIRED")
        require(stage != TIME or all(unit["arm"] == "TimeMixerPP-VIQ" for unit in selected), "TIME_V2_ARM_REQUIRED")
        registrations.extend(dict(stage=stage, unit=unit) for unit in selected)
    require(len({row["unit"]["name"] for row in registrations}) == 120, "UNIQUE120_UNIT_NAMES_REQUIRED")
    return registrations, locks


def partial_ledger(reader, root, name):
    if not root.is_dir():
        return dict(available=False, complete=None, pending=None, recomputed=None, ledger_sha256=None)
    complete, pending, recomputed, sequence = 0, 0, 0, []
    digest = hashlib.sha256()
    for path in sorted((root / "steps").glob("update_*.json")):
        row, identity = reader.read(path, track=False)
        require(row["unit_name"] == name and row["status"] in ("COMPLETE", "OPTIMIZER_PENDING"),
                "STEP_LEDGER_IDENTITY_CHANGED")
        sequence.append(int(row["update"]))
        digest.update((path.name + "/" + identity).encode())
        if row["status"] == "COMPLETE":
            require(row.get("physical_optimizer_step_success") is True, "COMPLETE_LEDGER_NEEDS_SUCCESS_FLAG")
            complete += 1
            recomputed += int(row.get("recomputed_from_checkpoint", False))
        else:
            pending += 1
    require(sequence == list(range(1, len(sequence) + 1)) and pending <= 1, "STEP_LEDGER_SEQUENCE_CHANGED")
    return dict(available=True, complete=complete, pending=pending, recomputed=recomputed,
                ledger_sha256=digest.hexdigest(), maximum_update=max(sequence, default=0))


def recovery_summary(reader, root):
    rows = optional_value(reader, root / "RECOVERY_ACCOUNTING.json")
    if rows is None:
        return dict(available=root.is_dir(), events=0 if root.is_dir() else None,
                    discarded_complete=0 if root.is_dir() else None, uncertain=0 if root.is_dir() else None)
    require(isinstance(rows, list) and all(row["status"] == "COMPLETE" for row in rows),
            "COMPLETE_RECOVERY_ACCOUNTING_REQUIRED")
    return dict(available=True, events=len(rows), discarded_complete=sum(row["discarded_completed_steps"] for row in rows),
        discarded_recomputed=sum(row.get("discarded_recomputed_steps", 0) for row in rows),
        uncertain=sum(row["uncertain_optimizer_steps"] for row in rows))


def history_summary(reader, root):
    rows = optional_value(reader, root / "history.json")
    if rows is None:
        return dict(available=False, validations=None, provisional_selected_update=None)
    require(isinstance(rows, list), "HISTORY_LIST_REQUIRED")
    return dict(available=True, validations=len(rows),
                provisional_selected_update=rows[-1]["best_update"] if rows else None,
                last_validation_update=rows[-1]["update"] if rows else None)


def source_score_pair(reader, args, unit, fit):
    if fit is None:
        return dict(status="NEW_FIT_NOT_COMPLETE")
    old_path = args.historical_project / "results" / OLD / "fits" / (unit["name"] + ".json")
    loaded = reader.read(old_path, optional=True)
    if loaded is None:
        return dict(status="HISTORICAL_SOURCE_RECEIPT_MISSING")
    old, old_sha = loaded
    require(coordinates(old["unit"], unit), "HISTORICAL_SOURCE_COORDINATES_CHANGED")
    expected_original = fit.get("build", {}).get("original_fit_receipt_sha256")
    if old["status"] == "AUTHENTICATED_REUSE":
        authentication_path = args.historical_project / "results" / OLD / "SOURCE_REUSE_AUTHENTICATION.json"
        authentication = optional_value(reader, authentication_path)
        if authentication is None:
            return dict(status="HISTORICAL_REUSE_AUTHENTICATION_MISSING")
        entry = authentication["entries"][unit["name"]]
        require(entry["status"] == "PASS" and entry["historical_selected_source_restore_certified"] is True
                and entry["original_fit_receipt_sha256"] == expected_original,
                "HISTORICAL_REUSE_SOURCE_BINDING_CHANGED")
    else:
        require(old["status"] == "COMPLETE" and old_sha == expected_original,
                "HISTORICAL_ORIGINAL_SOURCE_FIT_CHANGED")
    previous, current = old["source_validation"]["full"], fit["source_validation"]["full"]
    old_support = {key: previous[key] for key in ("cells", "points")}
    new_support = {key: current[key] for key in ("cells", "points")}
    old_domain_points = {name: row["points"] for name, row in previous["sources"].items()}
    new_domain_points = {name: row["points"] for name, row in current["sources"].items()}
    if old_support != new_support or old_domain_points != new_domain_points:
        return dict(status="SOURCE_SCORING_SUPPORT_DIFFERENT", old_support=old_support, new_support=new_support)
    return dict(status="PAIRED_COMPLETE_SOURCE_ONLY", historical_kind=old["status"],
        historical_source_receipt_sha256=old_sha, original_source_fit_sha256=expected_original,
        historical_selected_update=old["selected_update"], new_selected_update=fit["selected_update"],
        historical_native_point_MAPE=previous["point_MAPE"], new_native_point_MAPE=current["point_MAPE"],
        native_point_MAPE_improvement=previous["point_MAPE"] - current["point_MAPE"],
        historical_native_source_domain_equal_MAPE=previous["MAPE"], new_native_source_domain_equal_MAPE=current["MAPE"],
        native_source_domain_equal_MAPE_improvement=previous["MAPE"] - current["MAPE"],
        cells=previous["cells"], points=previous["points"], target_used=False)


def audit_unit(reader, args, registration, lock_sha):
    stage, unit = registration["stage"], registration["unit"]
    private = args.v1_private if stage == V1 else args.time_private
    root = private / "fits" / unit["name"]
    fit_path = args.project / "results" / stage / "fits" / (unit["name"] + ".json")
    loaded = reader.read(fit_path, optional=True)
    fit = loaded[0] if loaded else None
    row = dict(stage=stage, unit=unit, observed_utc=datetime.now(timezone.utc).isoformat(),
               private_unit_root=str(root), fit_receipt_sha256=loaded[1] if loaded else None)
    recovery = recovery_summary(reader, root)
    history = history_summary(reader, root)
    exceptions = []
    for path in sorted((root / "incidents").glob("*.json")):
        incident, digest = reader.read(path)
        exceptions.append(dict(receipt_sha256=digest, type=incident.get("type"),
                               partial_forward_before_intent=incident.get("partial_forward_label_visits_before_intent")))
    row.update(history=history, recovery_accounting=recovery, unit_exception_receipts=exceptions)
    if fit is not None:
        require(fit["status"] == "COMPLETE" and fit.get("new_fit") is True and coordinates(fit["unit"], unit)
                and fit["lock_sha256"] == lock_sha and fit.get("source_only") is True
                and fit.get("target_scored") is False, "COMPLETE_SOURCE_FIT_IDENTITY_CHANGED")
        physical = fit["physical_work"]
        require(physical["known_physical_successful_optimizer_steps"] - physical["discarded_successful_optimizer_steps"]
                == fit["successful_updates"], "FIT_LOGICAL_AND_PHYSICAL_ACCOUNTING_DISAGREE")
        row.update(status="COMPLETE", updates_basis="certified_completed_fit_receipt", logical_successful_updates=fit["successful_updates"],
            selected_update=fit["selected_update"], stop_reason=fit["stop_reason"],
            selected_checkpoint_sha256=fit["selected_checkpoint_sha256"],
            validation_archive_sha256=fit["validation_archive_sha256"],
            known_physical_successful_updates=physical["known_physical_successful_optimizer_steps"],
            discarded_successful_updates=physical["discarded_successful_optimizer_steps"],
            recomputed_successful_updates=physical["recomputed_successful_optimizer_steps"],
            uncertain_optimizer_steps=physical["uncertain_physical_optimizer_steps"], recovery_events=physical["recovery_events"],
            training_forward_backward_recorded_seconds=fit["training_seconds"],
            validation_scoring_and_compact_save_recorded_seconds=fit["validation_seconds"],
            final_successful_training_loop_invocation_seconds=fit["seconds_this_invocation"],
            peak_gpu_allocated_bytes=fit["peak_gpu_allocated_bytes"], peak_gpu_reserved_bytes=fit["peak_gpu_reserved_bytes"])
    else:
        ledger = partial_ledger(reader, root, unit["name"])
        known = ledger["complete"]
        row.update(status="PARTIAL_JSON_LEDGER" if root.is_dir() else "NO_COMPLETED_FIT_OR_LOCAL_LEDGER", updates_basis="JSON_ledger_only",
            logical_successful_updates=known, selected_update=history["provisional_selected_update"], stop_reason=None,
            known_physical_successful_updates=known + recovery["discarded_complete"] if known is not None and recovery["discarded_complete"] is not None else None,
            discarded_successful_updates=recovery["discarded_complete"],
            recomputed_successful_updates=ledger["recomputed"],
            uncertain_optimizer_steps=ledger["pending"] + recovery["uncertain"] if ledger["pending"] is not None and recovery["uncertain"] is not None else None,
            recovery_events=recovery["events"], partial_ledger=ledger,
            training_forward_backward_recorded_seconds=None, validation_scoring_and_compact_save_recorded_seconds=None,
            final_successful_training_loop_invocation_seconds=None)
    row["source_score_pair"] = source_score_pair(reader, args, unit, fit)
    row["evaluation_receipts"] = {}
    for phase, folder, status in (("source", "source_replay_receipts", "COMPLETE_SOURCE_ONLY"),
                                   ("target", "evaluation_receipts", "COMPLETE")):
        evaluated = reader.read(args.project / "results" / stage / folder / (unit["name"] + ".json"), optional=True)
        if evaluated:
            receipt, digest = evaluated
            require(coordinates(receipt["unit"], unit) and receipt["status"] == status
                    and receipt["lock_sha256"] == lock_sha and receipt["new_optimizer_updates"] == 0
                    and receipt["target_scored"] is (phase == "target"), "ADAPTED_EVALUATION_METADATA_CHANGED")
            row["evaluation_receipts"][phase] = dict(complete=True, receipt_sha256=digest,
                                                     recorded_seconds=receipt.get("seconds"))
        else:
            row["evaluation_receipts"][phase] = dict(complete=False)
    return row


def debug_audit(reader, args):
    def counts(public, sentinel):
        if public:
            require(public["status"] in ("PASS", "PASS_SOURCE_ONLY_DISCARDED_UPDATE")
                    and public["formal_optimizer_updates"] == 0 and public["debug_weights_discarded"] is True
                    and public["target_labels_read"] is False and public["debug_optimizer_updates"] == 1,
                    "REGISTERED_SOURCE_DEBUG_RECEIPT_CHANGED")
            return 1, 0
        if sentinel:
            known = sentinel.get("optimizer_updates", 0)
            uncertain = int(bool(sentinel.get("optimizer_step_invoked") and not known))
            return known, uncertain
        return None, None

    rows = []
    for arm in DEBUG_ARMS:
        path = args.project / "results" / V1 / "acceptance" / (arm + ".json")
        public = optional_value(reader, path)
        sentinel = optional_value(reader, args.v1_private / "debug_acceptance" / (arm + ".json"))
        known, uncertain = counts(public, sentinel)
        rows.append(dict(stage=V1, arm=arm, status=public["status"] if public else "PUBLIC_DEBUG_RECEIPT_MISSING",
            successful_discarded_updates=known,
            uncertain_updates_upper_bound=uncertain,
            complete_debug_invocation_seconds=public.get("seconds") if public else None,
            cold_update_seconds=None))
    probe = optional_value(reader, args.project / "results" / TIME / "SOURCE_PROBE.json")
    sentinel = optional_value(reader, args.time_private / "probe/ATTEMPT.json")
    known, uncertain = counts(probe, sentinel)
    rows.append(dict(stage=TIME, arm="TimeMixerPP-VIQ", status=probe["status"] if probe else "SOURCE_PROBE_RECEIPT_MISSING",
        successful_discarded_updates=known, uncertain_updates_upper_bound=uncertain,
        complete_debug_invocation_seconds=None, cold_update_seconds=probe.get("update_seconds") if probe else None))
    return rows


def interrupted_audit(reader, args):
    proof = optional_value(reader, args.time_archive_proof) if args.time_archive_proof else None
    interruption = optional_value(reader, args.time_interruption) if args.time_interruption else None
    rows = []
    if proof:
        require(proof["status"] == "ALL_FOUR_INTERRUPTED_TIME_V1_ATTEMPTS_ARCHIVED", "FINAL_INTERRUPTED_ARCHIVE_PROOF_REQUIRED")
        require(len(proof["final_attempt_accounting"]) == 4, "EXACT_FOUR_INTERRUPTED_TIME_V1_UNITS_REQUIRED")
        for name, accounting in proof["final_attempt_accounting"].items():
            rows.append(dict(unit_name=name, **accounting, accounting_basis="post_stop_E_archive_verification"))
        require(sum(row["completed_step_records"] for row in rows) == proof["final_complete_steps"]
                and sum(row["pending_step_records"] for row in rows) == proof["final_pending_steps"],
                "INTERRUPTED_FINAL_COUNTS_DISAGREE")
        checkpoints = proof.get("acknowledgement", {}).get("checkpoint_files", {})
        archive = dict(proof_available=True, separately_preserved_checkpoint_files=len(checkpoints),
            separately_preserved_checkpoint_bytes=sum(row["bytes"] for row in checkpoints.values()),
            retired_duplicate_checkpoint_cache=proof["retired_checkpoint_cache"])
        if args.time_archive_root:
            root = args.time_archive_root / proof["acknowledgement"]["manifest_sha256"]
            archive["checkpoint_current_stat_records"] = {
                name: archive_coverage.stat_record(archive_coverage.contained(root, name), details)
                for name, details in checkpoints.items()}
            archive["checkpoint_current_size_matches"] = sum(row["size_matches"] for row in archive["checkpoint_current_stat_records"].values())
            archive["checkpoint_content_rehashed"] = False
    elif interruption:
        for job in interruption["jobs"]:
            name = job["name"]
            ledger = partial_ledger(reader, args.v1_private / "fits" / name, name)
            rows.append(dict(unit_name=name, completed_step_records=ledger["complete"], pending_step_records=ledger["pending"],
                original_pre_stop_complete=job["completed_step_records"], original_pre_stop_pending=job["pending_step_records"],
                accounting_basis="current_JSON_ledger" if ledger["available"] else "post_stop_final_evidence_missing"))
        archive = dict(proof_available=False)
    else:
        return dict(status="INTERRUPTION_AND_ARCHIVE_EVIDENCE_MISSING", rows=[], completed_steps=None, pending_steps=None)
    complete = [row["completed_step_records"] for row in rows]
    pending = [row["pending_step_records"] for row in rows]
    return dict(status="FINAL_ARCHIVE_COUNTS_AVAILABLE" if proof else "CURRENT_LEDGER_OR_MISSING", rows=rows, **archive,
        completed_steps=sum(complete) if all(value is not None for value in complete) else None,
        pending_steps=sum(pending) if all(value is not None for value in pending) else None,
        training_seconds=None, in_flight_forward_work_at_interruption="not logged before optimizer intent; duration unknown")


def samba_audit(reader, args):
    public = args.project / "results" / SAMBA
    result = dict(registered_reused_models=30, new_training_jobs=0, new_optimizer_updates=0,
                  original_FP32_failed_target_invocations=None, original_guarded_repair_engineering_attempts=None)
    if args.original_samba_failure_proof:
        proof, digest = reader.read(args.original_samba_failure_proof)
        require(proof["status"] == "ORIGINAL_FP32_TARGET_FORWARD_FAILURE_REPRODUCED"
                and proof["original_target_forward_failed_invocations"] == len(proof["failed_invocations"]),
                "ORIGINAL_SAMBA_FAILURE_PROOF_REQUIRED")
        result.update(original_FP32_failed_target_invocations=proof["original_target_forward_failed_invocations"],
                      original_failure_proof_sha256=digest)
    if args.guarded_samba_failure_proof:
        proof, digest = reader.read(args.guarded_samba_failure_proof)
        require(proof["status"] == "REJECTED_BY_GPU_ENGINEERING_ACCEPTANCE", "GUARDED_SAMBA_FAILURE_PROOF_REQUIRED")
        result.update(original_guarded_repair_engineering_attempts=proof["approved_repair_engineering_attempts"],
            superseded_tracer_attempts=proof.get("superseded_tracer_attempts"), guarded_failure_proof_sha256=digest)
    differences = []
    for phase, status in (("source", "SOURCE_COMPLETE"), ("target", "TARGET_COMPLETE")):
        count, seconds = 0, 0.0
        for path in (public / (phase + "_receipts")).glob("*.json"):
            receipt, _ = reader.read(path)
            require(receipt["status"] == status and receipt["phase"] == phase
                    and receipt["new_optimizer_updates"] == 0, "SAMBA_COMPLETED_PHASE_RECEIPT_CHANGED")
            count += 1
            seconds += receipt["seconds"]
            if phase == "source" and receipt.get("source_FP32_difference") is not None:
                difference = receipt["source_FP32_difference"]
                require(difference["used_for_numerical_or_checkpoint_selection"] is False,
                        "SOURCE_FP64_DIFFERENCE_CANNOT_CHOOSE_PRECISION_OR_CHECKPOINT")
                differences.append(difference)
        result[phase + "_complete"] = count
        result[phase + "_recorded_unit_seconds_sum"] = seconds
    changes = [row["source_native_point_MAPE_change"] for row in differences]
    result["source_FP64_vs_original_FP32"] = dict(
        receipt_coverage=len(differences), missing_source_receipt_comparisons=result["source_complete"] - len(differences),
        native_point_MAPE_change_pp=dict(minimum=min(changes), maximum=max(changes), mean=statistics.mean(changes)) if changes else None,
        maximum_absolute_decoded_native={label: max(row["prediction_difference"][key]["maximum_absolute_decoded_native"] for row in differences)
            for key, label in (("queries", "query_output"), ("learned_anchor", "anchor_output"), ("prediction", "dense_output"))} if differences else None,
        maximum_absolute_encoded={label: max(row["prediction_difference"][key]["maximum_absolute_encoded"] for row in differences)
            for key, label in (("queries", "query_output"), ("learned_anchor", "anchor_output"), ("prediction", "dense_output"))} if differences else None,
        used_for_numerical_or_checkpoint_selection=False, target_comparison_used=False,
        bitwise_equality_claimed=False)
    failures = [reader.read(path)[0] for path in (public / "failures").glob("*.json")]
    result["new_uniform_FP64_numerical_failure_receipts"] = len(failures)
    result["new_uniform_FP64_failures_by_phase"] = dict(Counter(row["phase"] for row in failures))
    return result


def aggregate(rows):
    result = dict(registered_units=len(rows), completed_fits=sum(row["status"] == "COMPLETE" for row in rows),
                  status_counts=dict(Counter(row["status"] for row in rows)),
                  completed_stop_reasons=dict(Counter(row["stop_reason"] for row in rows if row["status"] == "COMPLETE")))
    for key in ("logical_successful_updates", "known_physical_successful_updates", "discarded_successful_updates",
                "recomputed_successful_updates", "uncertain_optimizer_steps", "recovery_events",
                "training_forward_backward_recorded_seconds", "validation_scoring_and_compact_save_recorded_seconds",
                "final_successful_training_loop_invocation_seconds"):
        known = [row[key] for row in rows if row.get(key) is not None]
        result[key] = dict(known_sum=sum(known), coverage_units=len(known), unknown_units=len(rows) - len(known))
    selected = [row["selected_update"] for row in rows if row["status"] == "COMPLETE"]
    result["completed_selected_update"] = dict(minimum=min(selected), median=statistics.median(selected), maximum=max(selected)) if selected else None
    paired = [row["source_score_pair"] for row in rows if row["source_score_pair"]["status"] == "PAIRED_COMPLETE_SOURCE_ONLY"]
    result["source_score_pairs"] = dict(complete_pairs=len(paired), missing_pairs=len(rows) - len(paired),
        status_counts=dict(Counter(row["source_score_pair"]["status"] for row in rows)),
        historical_native_point_MAPE_mean=statistics.mean(row["historical_native_point_MAPE"] for row in paired) if paired else None,
        new_native_point_MAPE_mean=statistics.mean(row["new_native_point_MAPE"] for row in paired) if paired else None,
        mean_native_point_MAPE_improvement=statistics.mean(row["native_point_MAPE_improvement"] for row in paired) if paired else None,
        improved_pairs=sum(row["native_point_MAPE_improvement"] > 0 for row in paired))
    result["unit_exception_receipts"] = sum(len(row["unit_exception_receipts"]) for row in rows)
    for phase in ("source", "target"):
        evaluated = [row["evaluation_receipts"][phase] for row in rows]
        result[phase + "_evaluations_complete"] = sum(row["complete"] for row in evaluated)
        result[phase + "_evaluation_recorded_seconds_sum"] = sum(row.get("recorded_seconds") or 0 for row in evaluated)
    return result


def controller_audit(reader, private):
    directory = private / "runtime" / "incidents"
    rows = [reader.read(path)[0] for path in sorted(directory.glob("*.json"))]
    return dict(metadata_directory_available=(private / "runtime").is_dir(),
        worker_exit_incident_receipts=len(rows), lock_conflict_receipts=sum(row.get("lock_conflict") is True for row in rows),
        non_lock_worker_exit_incident_receipts=sum(row.get("lock_conflict") is not True for row in rows),
        count_is_distinct_from_unit_exception_receipts=True,
        unique_failed_optimizer_updates="not derivable from worker exits; unit exceptions may describe the same invocation")


def run(args):
    reader = Reader()
    registrations, locks = registered(reader, args.project)
    rows = [audit_unit(reader, args, row, locks[row["stage"]]) for row in registrations]
    debug, interrupted, samba = debug_audit(reader, args), interrupted_audit(reader, args), samba_audit(reader, args)
    archive_public, archive_private = archive_coverage.audit(reader, args, registrations, rows)
    grouped = defaultdict(list)
    arm_seeds = defaultdict(list)
    for row in rows:
        grouped[row["unit"]["arm"]].append(row)
        arm_seeds[row["unit"]["arm"] + "/" + str(row["unit"]["seed"])].append(row)
    public = dict(status="READ_ONLY_JSON_EXECUTION_ACCOUNTING_SNAPSHOT", generated_utc=datetime.now(timezone.utc).isoformat(),
        audit_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        archive_coverage_code_sha256=hashlib.sha256(Path(archive_coverage.__file__).read_bytes()).hexdigest(),
        registration_lock_sha256=locks, current_source_training=aggregate(rows),
        by_arm={arm: aggregate(group) for arm, group in grouped.items()}, source_debug=debug,
        by_arm_seed={key: aggregate(group) for key, group in arm_seeds.items()},
        source_debug_summary=dict(registered_discarded_debug_units=5,
            known_successful_discarded_updates=sum(row["successful_discarded_updates"] or 0 for row in debug),
            unknown_update_units=sum(row["successful_discarded_updates"] is None for row in debug),
            complete_V1_debug_invocation_seconds_sum=sum(row["complete_debug_invocation_seconds"] or 0 for row in debug),
            TimeV2_cold_update_seconds=debug[-1]["cold_update_seconds"]),
        interrupted_TimeV1={key: value for key, value in interrupted.items() if key not in ("rows", "checkpoint_current_stat_records")}, samba=samba,
        archive_coverage=archive_public,
        scheduler_incidents={V1: controller_audit(reader, args.v1_private), TIME: controller_audit(reader, args.time_private)},
        limitations=["Per-job recorded durations are summed and cannot be interpreted as parallel wall time.",
            "training_seconds times forward/backward and clipping through the pre-step GPU synchronization; it excludes optimizer.step and checkpoint writes.",
            "validation_seconds includes scoring and compact validation archive save; it excludes the subsequent full checkpoint save.",
            "seconds_this_invocation covers only the final successful training-loop invocation and excludes its data/model/optimizer setup.",
            "Samba phase seconds cover the complete replay worker including loading, conversion, prediction, scoring, checks and archive writing; they are not isolated inference latency.",
            "Rolled-back and failed compute times are not persisted in JSON, so full physical compute time and full elapsed wall time are unknown.",
            "Pending optimizer intents permit an unconfirmed step; work before the intent may consume time without adding a successful update.",
            "Incomplete jobs have no source score pair. Completed-only source comparisons are provisional until all120 finish and never cancel remaining training.",
            "Original FP32 numerical failures, guarded acceptance attempts and superseded tracer attempts are separate categories.",
            "Archive coverage checks prior hash-verification receipts, JSON manifest digests and current file sizes. Checkpoint and prediction contents are not rehashed or deserialized."],
        input_file_count=len(reader.files), private_input_manifest_sha256=canonical(reader.files),
        target_labels_read=False, tensor_checkpoints_opened=False, scientific_arrays_opened=False,
        training_jobs_launched=0, optimizer_updates_performed_by_audit=0, per_battery_values_published=False)
    private = dict(status=public["status"], units=rows, source_debug=debug, interrupted_TimeV1=interrupted,
                   archive_coverage_units=archive_private,
                   input_manifest=reader.files, public_result_sha256=canonical(public))
    write_json(args.public_output / "EXECUTION_COST_SUMMARY.json", public)
    write_json(args.private_output / "EXECUTION_COST_PRIVATE_DETAILS.json", private)
    fieldnames = ["stage", "arm", "fold", "seed", "status", "logical_successful_updates", "selected_update", "stop_reason",
                  "known_physical_successful_updates", "discarded_successful_updates", "recomputed_successful_updates",
                  "uncertain_optimizer_steps", "recovery_events", "historical_source_point_MAPE", "new_source_point_MAPE", "source_improvement"]
    args.private_output.mkdir(parents=True, exist_ok=True)
    with (args.private_output / "EXECUTION_COST_PRIVATE_UNITS.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            pair = row["source_score_pair"]
            writer.writerow(dict(stage=row["stage"], **{key: row["unit"][key] for key in ("arm", "fold", "seed")},
                **{key: row.get(key) for key in fieldnames[4:13]},
                historical_source_point_MAPE=pair.get("historical_native_point_MAPE"),
                new_source_point_MAPE=pair.get("new_native_point_MAPE"), source_improvement=pair.get("native_point_MAPE_improvement")))
    return public


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--v1-private", type=Path)
    parser.add_argument("--time-private", type=Path)
    parser.add_argument("--historical-project", type=Path)
    parser.add_argument("--time-interruption", type=Path)
    parser.add_argument("--time-archive-proof", type=Path)
    parser.add_argument("--original-samba-failure-proof", type=Path)
    parser.add_argument("--guarded-samba-failure-proof", type=Path)
    parser.add_argument("--archive-root", type=Path)
    parser.add_argument("--time-archive-root", type=Path)
    parser.add_argument("--public-output", type=Path, required=True)
    parser.add_argument("--private-output", type=Path, required=True)
    args = parser.parse_args()
    args.project = args.project.resolve()
    args.v1_private = args.v1_private or args.project / ".cache" / V1
    args.time_private = args.time_private or args.project / ".cache" / TIME
    args.historical_project = args.historical_project or args.project
    require(args.public_output.resolve() != args.private_output.resolve(), "PUBLIC_AND_PRIVATE_OUTPUT_DIRECTORIES_MUST_DIFFER")
    result = run(args)
    print("EXECUTION_AUDIT", result["status"], result["current_source_training"]["completed_fits"], flush=True)


if __name__ == "__main__":
    main()

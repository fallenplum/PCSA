"""Small synthetic JSON accounting tests, without tensors or real datasets."""
import json
from pathlib import Path
from types import SimpleNamespace
import uuid

import audit


FOLDS = ("CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR")
SEEDS = (31415, 2024, 1234)


def unit(arm, fold="CALCE", seed=31415):
    return dict(name=arm.replace("-", "_") + "__outer_" + fold + "__seed_" + str(seed), arm=arm, fold=fold, seed=seed)


def score(value, points=3):
    return dict(full=dict(cells=2, points=points, point_MAPE=value, MAPE=value + 0.5,
                          sources={"SYNTHETIC": dict(points=points)}))


def run():
    root = Path(__file__).resolve().parent / "synthetic" / uuid.uuid4().hex
    root.mkdir(parents=True)
    project = root / "project"
    args = SimpleNamespace(project=project, historical_project=project,
        v1_private=root / "v1", time_private=root / "time", public_output=root / "public", private_output=root / "private",
        time_interruption=None, time_archive_proof=root / "interrupted.json",
        archive_root=None, time_archive_root=None,
        original_samba_failure_proof=root / "original_failure.json", guarded_samba_failure_proof=root / "guarded_failure.json")
    v1_units = [unit(arm, fold, seed) for arm in audit.DEBUG_ARMS for fold in FOLDS for seed in SEEDS]
    time_units = [row for row in v1_units if row["arm"] == "TimeMixerPP-VIQ"]
    for stage, rows in ((audit.V1, v1_units), (audit.TIME, time_units)):
        audit.write_json(project / "report" / stage / "EXPERIMENT_LOCK.json", dict(units=rows))
    reader = audit.Reader()
    registrations, locks = audit.registered(reader, project)
    assert len(registrations) == 120 and sum(row["stage"] == audit.V1 for row in registrations) == 90
    completed = unit("CPMLP-VIQ")
    old_path = project / "results" / audit.OLD / "fits" / (completed["name"] + ".json")
    old = dict(status="COMPLETE", unit=completed, selected_update=100, source_validation=score(10))
    audit.write_json(old_path, old)
    old_sha = reader.read(old_path)[1]
    fit = dict(status="COMPLETE", new_fit=True, unit=completed, source_only=True, target_scored=False,
        lock_sha256=locks[audit.V1], successful_updates=4000, selected_update=3500, stop_reason="SUCCESSFUL_UPDATE_CAP",
        physical_work=dict(known_physical_successful_optimizer_steps=4010, discarded_successful_optimizer_steps=10,
            recomputed_successful_optimizer_steps=10, uncertain_physical_optimizer_steps=1, recovery_events=2),
        training_seconds=10.0, validation_seconds=2.0, seconds_this_invocation=16.0,
        peak_gpu_allocated_bytes=100, peak_gpu_reserved_bytes=200,
        selected_checkpoint_sha256="a" * 64,
        validation_archive_sha256="c" * 64,
        build=dict(original_fit_receipt_sha256=old_sha), source_validation=score(4))
    audit.write_json(project / "results" / audit.V1 / "fits" / (completed["name"] + ".json"), fit)
    fit_root = args.v1_private / "fits" / completed["name"]
    audit.write_json(fit_root / "history.json", [dict(update=update, best_update=min(update, 3500)) for update in range(100, 4001, 100)])
    audit.write_json(fit_root / "RECOVERY_ACCOUNTING.json", [dict(status="COMPLETE", discarded_completed_steps=5,
        discarded_recomputed_steps=0, uncertain_optimizer_steps=value) for value in (1, 0)])
    audit.write_json(project / "results" / audit.V1 / "source_replay_receipts" / (completed["name"] + ".json"),
        dict(unit=completed, status="COMPLETE_SOURCE_ONLY", lock_sha256=locks[audit.V1], new_optimizer_updates=0,
             target_scored=False, seconds=1.5))
    partial = unit("TimeMixerPP-VIQ", "RWTH", 2024)
    partial_root = args.time_private / "fits" / partial["name"]
    for update in range(1, 4):
        audit.write_json(partial_root / "steps" / ("update_" + str(update).zfill(7) + ".json"),
            dict(unit_name=partial["name"], update=update, status="COMPLETE" if update < 3 else "OPTIMIZER_PENDING",
                 physical_optimizer_step_success=update < 3, recomputed_from_checkpoint=update == 1))
    audit.write_json(partial_root / "RECOVERY_ACCOUNTING.json", [dict(status="COMPLETE", discarded_completed_steps=3,
        discarded_recomputed_steps=0, uncertain_optimizer_steps=1)])
    for arm in audit.DEBUG_ARMS:
        audit.write_json(project / "results" / audit.V1 / "acceptance" / (arm + ".json"),
            dict(status="PASS", debug_optimizer_updates=1, formal_optimizer_updates=0,
                 debug_weights_discarded=True, target_labels_read=False, seconds=1.0))
    audit.write_json(project / "results" / audit.TIME / "SOURCE_PROBE.json",
        dict(status="PASS_SOURCE_ONLY_DISCARDED_UPDATE", debug_optimizer_updates=1, formal_optimizer_updates=0,
             debug_weights_discarded=True, target_labels_read=False, update_seconds=2.5))
    accounting = {"Synthetic_Time_" + str(index): dict(completed_step_records=count, pending_step_records=0)
                  for index, count in enumerate((181, 82, 124, 59))}
    audit.write_json(args.time_archive_proof, dict(status="ALL_FOUR_INTERRUPTED_TIME_V1_ATTEMPTS_ARCHIVED",
        final_attempt_accounting=accounting, final_complete_steps=446, final_pending_steps=0,
        acknowledgement=dict(checkpoint_files={str(index): dict(bytes=1024) for index in range(6)}), retired_checkpoint_cache=True))
    audit.write_json(args.original_samba_failure_proof, dict(status="ORIGINAL_FP32_TARGET_FORWARD_FAILURE_REPRODUCED",
        original_target_forward_failed_invocations=2, failed_invocations=[{}, {}]))
    audit.write_json(args.guarded_samba_failure_proof, dict(status="REJECTED_BY_GPU_ENGINEERING_ACCEPTANCE",
        approved_repair_engineering_attempts=1, superseded_tracer_attempts=1))
    for index in range(2):
        audit.write_json(project / "results" / audit.SAMBA / "source_receipts" / (str(index) + ".json"),
            dict(status="SOURCE_COMPLETE", phase="source", new_optimizer_updates=0, seconds=3.0,
                source_FP32_difference=dict(source_native_point_MAPE_change=(-2e-7, 3e-7)[index],
                    used_for_numerical_or_checkpoint_selection=False,
                    prediction_difference={key: dict(maximum_absolute_decoded_native=1e-7, maximum_absolute_encoded=5e-7)
                        for key in ("queries", "learned_anchor", "prediction")})))
    result = audit.run(args)
    private = json.loads((args.private_output / "EXECUTION_COST_PRIVATE_DETAILS.json").read_text())
    tests = []
    assert result["current_source_training"]["completed_fits"] == 1
    assert result["current_source_training"]["registered_units"] == 120
    tests.append("exact90_V1_plus30_TimeV2_registration_and_partial_snapshot")
    complete_row = next(row for row in private["units"] if row["unit"]["name"] == completed["name"])
    assert complete_row["known_physical_successful_updates"] == 4010 and complete_row["logical_successful_updates"] == 4000
    assert complete_row["selected_update"] == 3500 and complete_row["recovery_events"] == 2
    assert complete_row["source_score_pair"]["native_point_MAPE_improvement"] == 6
    tests.append("completed_receipt_counters_and_same_support_source_pair")
    partial_row = next(row for row in private["units"] if row["unit"]["name"] == partial["name"])
    assert partial_row["logical_successful_updates"] == 2 and partial_row["known_physical_successful_updates"] == 5
    assert partial_row["uncertain_optimizer_steps"] == 2 and partial_row["training_forward_backward_recorded_seconds"] is None
    assert partial_row["source_score_pair"]["status"] == "NEW_FIT_NOT_COMPLETE"
    tests.append("pending_and_rolled_back_steps_are_not_silently_successful_or_timed")
    assert result["source_debug_summary"]["known_successful_discarded_updates"] == 5
    assert result["source_debug_summary"]["complete_V1_debug_invocation_seconds_sum"] == 4
    assert result["source_debug_summary"]["TimeV2_cold_update_seconds"] == 2.5
    tests.append("four_V1_debug_and_one_Time_probe_count_once_with_separate_time_scopes")
    assert result["interrupted_TimeV1"]["completed_steps"] == 446 and result["interrupted_TimeV1"]["pending_steps"] == 0
    assert result["interrupted_TimeV1"]["separately_preserved_checkpoint_files"] == 6
    assert result["interrupted_TimeV1"]["training_seconds"] is None
    tests.append("four_interrupted_attempts_use_final_archive_counts_and_keep_missing_time_unknown")
    assert result["samba"]["original_FP32_failed_target_invocations"] == 2
    assert result["samba"]["original_guarded_repair_engineering_attempts"] == 1
    assert result["samba"]["superseded_tracer_attempts"] == 1
    assert result["samba"]["source_complete"] == 2 and result["samba"]["target_complete"] == 0
    assert result["samba"]["source_FP64_vs_original_FP32"]["receipt_coverage"] == 2
    assert result["samba"]["source_FP64_vs_original_FP32"]["native_point_MAPE_change_pp"]["minimum"] == -2e-7
    assert result["samba"]["source_FP64_vs_original_FP32"]["maximum_absolute_decoded_native"]["query_output"] == 1e-7
    tests.append("original_failures_guarded_attempt_and_tracer_are_distinct_from_phase_counts")
    old["source_validation"] = score(10, points=4)
    audit.write_json(old_path, old)
    mismatch_fit = dict(fit, build=dict(original_fit_receipt_sha256=audit.Reader().read(old_path)[1]))
    pair = audit.source_score_pair(audit.Reader(), args, completed, mismatch_fit)
    assert pair["status"] == "SOURCE_SCORING_SUPPORT_DIFFERENT"
    tests.append("source_score_pair_rejects_different_scoring_support")
    args.archive_root = root / "archive"
    original_fit_path = project / "results" / audit.V1 / "fits" / (completed["name"] + ".json")
    fit_sha = audit.Reader().read(original_fit_path)[1]
    files = {}
    for filename in ("selected.pt", "last.pt"):
        path = args.archive_root / "fits" / completed["name"] / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic-opaque-checkpoint")
        files[filename] = dict(sha256="a" * 64, bytes=path.stat().st_size)
    source_path = args.archive_root / "evaluations" / completed["name"] / "source.npz"
    source_path.parent.mkdir(parents=True)
    source_path.write_bytes(b"synthetic-opaque-array")
    evaluation_sha = "b" * 64
    replay_path = project / "results" / audit.V1 / "source_replay_receipts" / (completed["name"] + ".json")
    replay, _ = audit.Reader().read(replay_path)
    replay["outputs"] = dict(source=dict(archive_sha256=evaluation_sha))
    audit.write_json(replay_path, replay)
    validation_path = args.archive_root / "fits" / completed["name"] / "source_validation.npz"
    validation_path.write_bytes(b"synthetic-opaque-validation")
    manifest_path = args.archive_root / "transport" / (completed["name"] + ".manifest.json")
    audit.write_json(manifest_path, dict(files={
        "fit_receipts/" + completed["name"] + ".json": dict(sha256=fit_sha, bytes=original_fit_path.stat().st_size),
        "fits/" + completed["name"] + "/source_validation.npz": dict(sha256="c" * 64, bytes=validation_path.stat().st_size)}))
    manifest, _ = audit.Reader().read(manifest_path)
    manifest_sha = __import__("hashlib").sha256((json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode()).hexdigest()
    acknowledgement = dict(status="LOCAL_E_FILES_SHA_VERIFIED_FSYNCED", unit=completed, execution_stage=audit.V1,
        fit_receipt_sha256=fit_sha, files=files,
        source_bundle=dict(source_files_sha_verified=True, fsynced=True, manifest_sha256=manifest_sha))
    audit.write_json(args.archive_root / "ARCHIVE_STATE.json", dict(units={completed["name"]: dict(
        execution_stage=audit.V1, source_bundle_verified=True, acknowledgement=acknowledgement, retired=True,
        retirement=dict(status="FULL_CHECKPOINTS_RETIRED_AFTER_E_VERIFICATION", fit_receipt_sha256=fit_sha, full_checkpoints=files),
        evaluation_outputs=dict(source=dict(sha256=evaluation_sha, bytes=source_path.stat().st_size, fsynced=True)))}))
    archive_result, archive_rows = audit.archive_coverage.audit(audit.Reader(), args, registrations, private["units"])
    assert archive_result["archive_state_entries"] == 1 and archive_result["selected_checkpoint"]["current_size_matches"] == 1
    assert archive_result["selected_checkpoint"]["certified_retirement_identity_matches"] == 1
    assert archive_result["source_evaluation_archive"]["receipt_sha_identity_matches"] == 1
    assert archive_result["manifest_current_sha_matches_certified_units"] == 1
    assert archive_result["target_evaluation_archive"]["registered"] == 0
    assert archive_result["status"] == "PARTIAL_METADATA_AND_SIZE_COVERAGE"
    assert not archive_result["checkpoint_and_prediction_content_rehashed"]
    tests.append("archive_JSON_certified_SHA_lineage_and_size_only_without_checkpoint_or_NPZ_reads")
    source_path.write_bytes(b"changed-short")
    archive_result, _ = audit.archive_coverage.audit(audit.Reader(), args, registrations, private["units"])
    assert archive_result["source_evaluation_archive"]["current_size_matches"] == 0
    assert archive_result["source_evaluation_archive"]["receipt_sha_identity_matches"] == 1
    tests.append("archive_size_mismatch_stays_distinct_from_historical_hash_certificate")
    try:
        audit.archive_coverage.contained(args.archive_root, "../forbidden.pt")
    except ValueError:
        pass
    else:
        raise AssertionError("ARCHIVE_ROOT_TRAVERSAL_ACCEPTED")
    tests.append("archive_stat_paths_are_confined_to_explicit_root")
    try:
        audit.Reader().read(root / "forbidden.pt")
    except ValueError as error:
        assert "ONLY_JSON" in str(error)
    else:
        raise AssertionError("TENSOR_EXTENSION_ACCEPTED")
    assert not result["target_labels_read"] and not result["scientific_arrays_opened"] and not result["tensor_checkpoints_opened"]
    tests.append("non_JSON_checkpoint_access_is_rejected_and_no_training_tool_is_used")
    return dict(status="PASS", checks=tests, cases=len(tests), audit_code_sha256=__import__("hashlib").sha256(Path(audit.__file__).read_bytes()).hexdigest(),
                archive_coverage_code_sha256=__import__("hashlib").sha256(Path(audit.archive_coverage.__file__).read_bytes()).hexdigest(),
                real_source_or_target_arrays_read=0, tensor_checkpoint_reads=0, model_forwards=0, optimizer_updates=0, ssh_calls=0)


if __name__ == "__main__":
    result = run()
    (Path(__file__).parent / "SYNTHETIC_ACCEPTANCE.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))

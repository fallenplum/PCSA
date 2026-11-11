"""Independent failure delivery for the registered 210-baseline matrix.

The original complete-success gate remains authoritative for its own report.
This entry requires all source identities, exactly 209 certified target receipts,
and independently bound evidence for the one unresolved target-forward failure.
Only then may it open the 239 successful target archives, including 30 SR records.
Run ``self-test`` for synthetic acceptance without opening workspace target data.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.util
import math
from pathlib import Path
import tempfile
from types import FunctionType
from unittest.mock import patch

import numpy as np


CORE_PATH = Path(__file__).with_name("build_final_report.py")
SPEC = importlib.util.spec_from_file_location("registered_complete_report_core", CORE_PATH)
core = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(core)

FAILED_ARM = "SambaMixer-VIQ"
FAILED_UNIT = core.unit_metadata(FAILED_ARM, "SNL", 1234)
COMPLETE_ARMS = tuple(arm for arm in core.ARMS if arm != FAILED_ARM)
COMPLETE_MODELS = ("SR-111",) + COMPLETE_ARMS
FAILURE_STATUS = "PARTIAL_TARGET_NUMERICAL_FAILURE_REPORT_COMPLETE"
MATRIX_STATUS = "INCOMPLETE_REGISTERED_TARGET_MATRIX_WITH_NUMERICAL_FAILURE"


def same_unit(actual, expected):
    return isinstance(actual, dict) and all(actual.get(key) == expected[key] for key in ("name", "arm", "fold", "seed"))


def complete_statistic(name, *arguments):
    """Use the existing statistic bytecode with an explicit six-arm scope.

    The original module and its complete-success gate retain their original
    globals. Only the new callable's model iteration set is scoped here.
    """
    original = getattr(core, name)
    namespace = dict(original.__globals__, ARMS=COMPLETE_ARMS, MODELS=COMPLETE_MODELS)
    function = FunctionType(original.__code__, namespace, original.__name__, original.__defaults__)
    return function(*arguments)


def checked_artifact(project, entry):
    relative = Path(entry["path"])
    core.require(not relative.is_absolute() and ".." not in relative.parts,
                 "FAILURE_EVIDENCE_PROJECT_RELATIVE_PATH_REQUIRED")
    core.require(relative.suffix.lower() in (".json", ".log", ".txt"),
                 "FAILURE_EVIDENCE_METADATA_OR_LOG_ONLY")
    path = (project / relative).resolve()
    core.require(path.is_relative_to(project.resolve()) and path.is_file(),
                 "FAILURE_EVIDENCE_ARTIFACT_MISSING")
    core.require(core.file_sha(path) == entry["sha256"], "FAILURE_EVIDENCE_ARTIFACT_SHA_CHANGED")
    return path


def validate_failure_evidence(evidence, expected, project):
    core.require(evidence.get("status") == "TARGET_FORWARD_FAILED_NO_SAFE_REPAIR"
                 and same_unit(evidence.get("unit"), FAILED_UNIT), "EXPLICIT_UNRESOLVED_FAILED_UNIT_REQUIRED")
    core.require(evidence.get("bindings") == expected, "FAILURE_EVIDENCE_IDENTITY_BINDINGS_CHANGED")
    core.require(evidence.get("new_optimizer_updates") == 0
                 and evidence.get("target_used_for_selection") is False
                 and evidence.get("checkpoint_reselected") is False
                 and evidence.get("predictions_filled_or_clipped") is False
                 and evidence.get("cohort_changed") is False, "FAILURE_DELIVERY_PROTOCOL_CHANGED")
    artifacts = evidence["evidence_artifacts"]
    core.require(all(role in artifacts for role in ("operator_diagnostic", "backend_environment",
                     "approved_repair_certificate", "repair_authorization", "repair_acceptance_receipt")),
                 "FAILURE_DIAGNOSTIC_AND_ENVIRONMENT_EVIDENCE_REQUIRED")
    for entry in artifacts.values():
        checked_artifact(project, entry)
    attempts = evidence["attempts"]
    core.require(len(attempts) == 2 and len({row["attempt_id"] for row in attempts}) == len(attempts),
                 "EXACT_TWO_ORIGINAL_TARGET_FAILURE_ATTEMPTS_REQUIRED")
    for attempt in attempts:
        command = attempt["command"]
        core.require(type(attempt.get("exit_code")) is int and attempt["exit_code"] != 0
                     and attempt.get("error") == "NONFINITE_PREDICTION"
                     and attempt.get("new_optimizer_updates") == 0
                     and attempt.get("log_artifact") in artifacts
                     and attempt.get("pid") is not None and "start_ticks" in attempt
                     and (attempt.get("gpu_uuid") is not None or attempt.get("gpu") is not None),
                     "FAILED_ATTEMPT_PROCESS_OR_LOG_NOT_BOUND")
        core.require(isinstance(command, list)
                     and "scripts.viq10lodo_baseline_repair.evaluate" in command
                     and "--source-only" not in command and "--seal-source" not in command,
                     "ORIGINAL_TARGET_EVALUATOR_COMMAND_REQUIRED")
        for flag, wanted in (("--arm", FAILED_ARM), ("--fold", "SNL"), ("--seed", "1234")):
            core.require(command.count(flag) == 1 and command.index(flag) + 1 < len(command)
                         and command[command.index(flag) + 1] == wanted,
                         "FAILED_ATTEMPT_UNIT_ARGUMENTS_CHANGED")
    diagnosis = evidence["diagnosis"]
    core.require(diagnosis.get("status") == "NO_SAFE_REPAIR_WITHIN_LOCKED_PROTOCOL"
                 and bool(diagnosis.get("first_nonfinite_module"))
                 and type(diagnosis.get("model_input_finite")) is bool
                 and type(diagnosis.get("selected_parameters_finite")) is bool
                 and diagnosis.get("new_optimizer_updates") == 0
                 and diagnosis.get("target_labels_used_for_decision") is False
                 and diagnosis.get("selected_checkpoint_changed") is False,
                 "FINITE_OPERATOR_DIAGNOSTIC_CONCLUSION_REQUIRED")
    repair = evidence["repair_acceptance"]
    core.require(repair.get("status") == "FAILED_NONFINITE_INPUT_AFTER_APPROVED_LAYERNORM_REPAIR"
                 and repair.get("engineering_attempts") == 1
                 and repair.get("error") == "RUL_LAYERNORM_NONFINITE_INPUT_REJECTED"
                 and repair.get("new_optimizer_updates") == 0 and repair.get("target_labels_read") is False
                 and repair.get("formal_predictions_written") is False,
                 "APPROVED_REPAIR_ENGINEERING_FAILURE_EVIDENCE_REQUIRED")
    certificate = core.read_json(checked_artifact(project, artifacts["approved_repair_certificate"]))
    authorization = core.read_json(checked_artifact(project, artifacts["repair_authorization"]))
    acceptance = core.read_json(checked_artifact(project, artifacts["repair_acceptance_receipt"]))
    core.require(certificate.get("status") == "APPROVED" and certificate.get("arm") == FAILED_ARM
                 and certificate.get("user_authorized") is True
                 and certificate.get("scope") == "inference_only_all_registered_LayerNorm"
                 and certificate.get("optimizer_updates") == 0
                 and authorization.get("status") == "APPROVED_BY_USER"
                 and authorization.get("training_jobs_added") == 0
                 and authorization.get("weights_or_checkpoint_selection_changed") is False,
                 "REPAIR_AUTHORIZATION_OR_CERTIFICATE_SCOPE_CHANGED")
    core.require(acceptance.get("status") == "FAILED"
                 and acceptance.get("error") == repair["error"]
                 and acceptance.get("optimizer_updates") == acceptance.get("backward_calls") == 0
                 and acceptance.get("new_training_jobs") == 0
                 and acceptance.get("target_labels_read") is False
                 and acceptance.get("target_future_masks_read") is False
                 and acceptance.get("official_prediction_outputs_written") is False,
                 "REPAIR_ACCEPTANCE_RECEIPT_FAILURE_OR_ZERO_UPDATE_SCOPE_CHANGED")
    affected = evidence.get("affected_scope", {})
    core.require(affected.get("failed_evaluation_units") == 1
                 and (affected.get("affected_batteries") is None
                      or type(affected.get("affected_batteries")) is int
                      and affected["affected_batteries"] > 0), "FAILED_UNIT_AND_BATTERY_SCOPE_REQUIRED")
    return {"failed_unit": FAILED_UNIT, "failed_target_attempts": len(attempts),
            "first_nonfinite_module": diagnosis["first_nonfinite_module"],
            "decision_reason": diagnosis.get("decision_reason", "按已登记锁定协议保留本次目标前向失败"),
            "approved_local_repair_engineering_failures": repair["engineering_attempts"],
            "approved_local_repair_error": repair["error"],
            "missing_original_attempt_start_time_count": sum(row["start_ticks"] is None for row in attempts),
            "affected_scope": {key: affected[key] for key in ("failed_evaluation_units", "affected_batteries")},
            "new_optimizer_updates": 0,
            "artifact_sha256": {role: entry["sha256"] for role, entry in artifacts.items()}}


def verify_failure_gate(project, failure_path):
    """Authenticate metadata before resolving or opening any target archive."""
    public = project / "results" / core.STAGE
    names = {core.unit_name(arm, fold, seed)
             for arm in core.ARMS for fold in core.FOLDS for seed in core.SEEDS}
    failed_name = FAILED_UNIT["name"]
    core.require(not (public / "EVALUATION_MATRIX_COMPLETE.json").exists(),
                 "COMPLETE_MATRIX_EXISTS_USE_ORIGINAL_SUCCESS_BUILDER")
    try:
        core.verify_baseline_gate(project)
    except ValueError as error:
        rejection = str(error)
        core.require(rejection.startswith("FINAL_GATE_INCOMPLETE_"), "ORIGINAL_SUCCESS_GATE_REJECTION_CHANGED")
    else:
        raise ValueError("ORIGINAL_SUCCESS_GATE_MUST_REMAIN_UNSATISFIED")
    fit_paths = {name: public / "fits" / (name + ".json") for name in names}
    replay_paths = {name: public / "source_replay_receipts" / (name + ".json") for name in names}
    evaluation_paths = {name: public / "evaluation_receipts" / (name + ".json") for name in names}
    core.require(all(path.is_file() for path in fit_paths.values())
                 and all(path.is_file() for path in replay_paths.values()), "ALL210_SOURCE_FITS_AND_REPLAYS_REQUIRED")
    missing = {name for name, path in evaluation_paths.items() if not path.is_file()}
    core.require(missing == {failed_name}, "EXACTLY_REGISTERED_SAMBA_SNL1234_TARGET_RECEIPT_MISSING")
    seal_path = public / "ALL_SOURCE_SELECTIONS_SEALED.json"
    seal, seal_sha = core.read_json(seal_path), core.file_sha(seal_path)
    core.require(seal.get("status") == "ALL_210_SOURCE_SELECTED"
                 and seal.get("target_scored") is False and set(seal["units"]) == names,
                 "COMPLETE_SOURCE_SEAL_REQUIRED")
    records, debug_updates, counts, evaluator_shas = {}, {}, Counter(), set()
    for arm in core.ARMS:
        lock_path = project / "report" / core.STAGE / "arm_locks" / (arm + ".json")
        lock, lock_sha = core.read_json(lock_path), core.file_sha(lock_path)
        acceptance = core.read_json(public / "acceptance" / (arm + ".json"))
        core.require(lock.get("status") == "SOURCE_TRAIN_LOCK" and lock.get("arm") == arm,
                     "ARM_LOCK_IDENTITY_CHANGED")
        core.require(acceptance.get("status") == "PASS" and acceptance.get("lock_sha256") == lock_sha
                     and type(acceptance.get("debug_optimizer_updates")) is int
                     and acceptance["debug_optimizer_updates"] >= 0
                     and acceptance.get("formal_optimizer_updates") == 0
                     and acceptance.get("debug_weights_discarded") is True, "SOURCE_ACCEPTANCE_CHANGED")
        debug_updates[arm] = acceptance["debug_optimizer_updates"]
        for fold in core.FOLDS:
            for seed in core.SEEDS:
                unit = core.unit_metadata(arm, fold, seed)
                name = unit["name"]
                fit, replay = core.read_json(fit_paths[name]), core.read_json(replay_paths[name])
                reused = arm in core.HISTORICAL and seed == 2024
                core.require(fit.get("status") == ("AUTHENTICATED_REUSE" if reused else "COMPLETE")
                             and same_unit(fit.get("unit"), unit) and same_unit(replay.get("unit"), unit),
                             "REGISTERED_SOURCE_UNIT_OR_EXECUTION_KIND_CHANGED")
                core.require(fit.get("target_scored") is False and fit["selected_update"] > 0
                             and fit["lock_sha256"] == lock_sha and fit["configuration"] == lock["configuration"],
                             "SOURCE_FIT_SELECTION_OR_LOCK_CHANGED")
                core.require(seal["units"][name]["receipt_sha256"] == core.file_sha(fit_paths[name])
                             and seal["units"][name]["source_replay_receipt_sha256"] == core.file_sha(replay_paths[name]),
                             "SEALED_SOURCE_RECEIPTS_CHANGED")
                core.require(replay.get("status") == "COMPLETE_SOURCE_ONLY"
                             and replay.get("target_scored") is False and replay.get("target_used_for_selection") is False
                             and replay.get("new_optimizer_updates") == 0 and replay.get("independent_checks", 0) > 0
                             and replay.get("fit_receipt_sha256") == core.file_sha(fit_paths[name])
                             and replay.get("lock_sha256") == lock_sha
                             and replay.get("selected_checkpoint_sha256") == fit["selected_checkpoint_sha256"]
                             and replay["outputs"]["source"]["archive_sha256"] == seal["units"][name]["source_archive_sha256"]
                             and math.isfinite(replay["maximum_scoring_difference"]), "SOURCE_REPLAY_CHAIN_CHANGED")
                evaluator_shas.add(replay["evaluator_sha256"])
                record = {"unit": unit, "fit": fit, "source_replay": replay,
                          "evaluation": None, "evaluation_sha256": None}
                if name != failed_name:
                    evaluation = core.read_json(evaluation_paths[name])
                    core.require(evaluation.get("status") == "COMPLETE" and same_unit(evaluation.get("unit"), unit)
                                 and evaluation.get("target_scored") is True
                                 and evaluation.get("target_used_for_selection") is False
                                 and evaluation.get("new_optimizer_updates") == 0
                                 and set(evaluation.get("outputs", {})) == {"source", "target"}
                                 and evaluation.get("independent_checks", 0) > 0, "SUCCESSFUL_TARGET_RECEIPT_NOT_CERTIFIED")
                    core.require(evaluation["source_selection_seal_sha256"] == seal_sha
                                 and evaluation["fit_receipt_sha256"] == core.file_sha(fit_paths[name])
                                 and evaluation["selected_checkpoint_sha256"] == fit["selected_checkpoint_sha256"]
                                 and evaluation["lock_sha256"] == lock_sha
                                 and evaluation["evaluator_sha256"] == replay["evaluator_sha256"]
                                 and evaluation["outputs"]["source"]["archive_sha256"] == replay["outputs"]["source"]["archive_sha256"]
                                 and math.isfinite(evaluation["maximum_scoring_difference"]), "SUCCESSFUL_TARGET_CHAIN_CHANGED")
                    if not reused:
                        core.require(evaluation.get("maximum_restored_all_prediction_encoded_difference", math.inf) <= 1e-10,
                                     "FRESH_SELECTED_SOURCE_RESTORE_REQUIRED")
                    record.update(evaluation=evaluation, evaluation_sha256=core.file_sha(evaluation_paths[name]))
                records[name] = record
                counts["reuse" if reused else "new"] += 1
    core.require(dict(counts) == {"new": 170, "reuse": 40} and len(evaluator_shas) == 1,
                 "SOURCE_MATRIX_EXECUTION_OR_EVALUATOR_IDENTITY_CHANGED")
    failed = records[failed_name]
    bindings = {"arm_lock_sha256": failed["fit"]["lock_sha256"],
        "fit_receipt_sha256": core.file_sha(fit_paths[failed_name]),
        "selected_checkpoint_sha256": failed["fit"]["selected_checkpoint_sha256"],
        "source_replay_receipt_sha256": core.file_sha(replay_paths[failed_name]),
        "source_selection_seal_sha256": seal_sha, "evaluator_sha256": next(iter(evaluator_shas))}
    evidence = core.read_json(failure_path)
    failure = validate_failure_evidence(evidence, bindings, project)
    return records, {"status": "FAILURE_DELIVERY_METADATA_AUTHENTICATED", "source_fits": 210,
        "source_replays": 210, "complete_target_evaluations": 209, "failed_target_units": 1,
        "source_seal_sha256": seal_sha, "failure_evidence_sha256": core.file_sha(failure_path),
        "original_success_gate_rejection": rejection, "original_success_gate_satisfied": False,
        "arrays_opened_by_gate": 0, "source_acceptance_debug_updates_by_arm": debug_updates,
        "source_acceptance_debug_updates": sum(debug_updates.values()), "failure": failure}


def independent_archives(project, records, overrides, reuse_bindings):
    per_cell, per_unit, replay, signatures = [], [], [], {}
    for name, record in sorted(records.items()):
        unit = record["unit"]
        path = core.archive_path(project, record, overrides, reuse_bindings)
        wanted_sha = record["evaluation"]["outputs"]["target"]["archive_sha256"]
        core.require(core.file_sha(path) == wanted_sha, "CERTIFIED_SUCCESSFUL_TARGET_SHA_CHANGED_" + name)
        with np.load(path, allow_pickle=False) as values:
            fields = ("prediction", "queries", "target_encoded", "score_mask", "ids", "domains", "query_records", "scaler_sha256")
            archive = {key: values[key] for key in fields}
        cells, scores, signature = core.native_score(archive, unit["fold"])
        if unit["fold"] in signatures:
            core.require(signatures[unit["fold"]] == signature, "SAME_FROZEN_COHORT_LABELS_SCALER_OR_SUPPORT_REQUIRED")
        signatures[unit["fold"]] = signature
        certified, difference = record["evaluation"]["outputs"]["target"]["scoring"], 0.0
        for window, block in scores.items():
            core.require(block["cells"] == certified[window]["cells"]
                         and block["points"] == certified[window]["points"], "CERTIFIED_TARGET_SUPPORT_CHANGED")
            for metric in core.METRICS + ("point_MAPE",):
                actual, expected = block[metric], certified[window][metric]
                core.require((actual is None) == (expected is None), "CERTIFIED_METRIC_MISSINGNESS_CHANGED")
                if actual is not None:
                    change = abs(actual - expected)
                    difference = max(difference, change)
                    core.require(change <= 1e-8 + 1e-10 * abs(expected), "NATIVE_INDEPENDENT_REPLAY_FAILED")
            per_unit.append(dict(model=unit["arm"], domain=unit["fold"], seed=unit["seed"], window=window, **block))
        per_cell.extend(dict(model=unit["arm"], seed=unit["seed"], **row) for row in cells)
        replay.append({"unit": name, "target_archive_sha256": wanted_sha,
            "evaluation_receipt_sha256": record["evaluation_sha256"],
            "maximum_native_metric_replay_difference": difference, "target_cells": scores["full"]["cells"]})
    return per_cell, per_unit, replay


def complete_tables(per_cell, per_unit):
    complete_cells = [row for row in per_cell if row["model"] in COMPLETE_MODELS]
    complete_units = [row for row in per_unit if row["model"] in COMPLETE_MODELS]
    for model in COMPLETE_MODELS:
        for seed in core.SEEDS:
            core.require(sum(row["model"] == model and row["seed"] == seed and row["window"] == "full"
                             for row in complete_cells) == 576, "COMPLETE_MODELS_MUST_RETAIN_576_BATTERIES_PER_SEED")
    averaged = core.average_seed_cells(complete_cells)
    windows = complete_statistic("aggregate_windows", averaged)
    for row in windows:
        if row["weighting"] == "point_pooled":
            raw = [item for item in complete_cells if item["model"] == row["model"] and item["window"] == row["window"]]
            total = sum(item["points"] for item in raw)
            row["RMSE"] = float(np.sqrt(sum(item["RMSE"] ** 2 * item["points"] for item in raw) / total)) if total else None
    comparisons, domains = complete_statistic("paired_comparisons", averaged)
    near_far = complete_statistic("near_far_comparisons", averaged)
    domain_pairs = complete_statistic("domain_seed_window_pairs", complete_cells)
    seed_rows = []
    for model in COMPLETE_MODELS:
        for seed in core.SEEDS:
            rows = [row for row in complete_units if row["model"] == model and row["seed"] == seed and row["window"] == "full"]
            core.require(len(rows) == 10, "COMPLETE_TEN_DOMAIN_SEED_SUPPORT_REQUIRED")
            seed_rows.append(dict(model=model, seed=seed,
                **{metric: float(np.mean([row[metric] for row in rows])) for metric in core.METRICS}))
    lookup = {(row["model"], row["seed"]): row for row in seed_rows}
    units = {(row["model"], row["domain"], row["seed"]): row for row in complete_units if row["window"] == "full"}
    seed_comparisons = [{"baseline": arm, "seed": seed, "metric": metric,
        "domain_equal_gain": lookup[(arm, seed)][metric] - lookup[("SR-111", seed)][metric],
        "improved_domains": sum(units[(arm, fold, seed)][metric] > units[("SR-111", fold, seed)][metric] + core.TIE_TOLERANCE
                                for fold in core.FOLDS), "supported_domains": 10}
        for arm in COMPLETE_ARMS for seed in core.SEEDS for metric in core.METRICS]
    return {"overall": [row for row in windows if row["window"] == "full"], "window_metrics": windows,
        "comparisons": comparisons, "domains": domains, "near_far": near_far,
        "domain_seed_pairs": domain_pairs, "seed_summary": seed_rows, "seed_comparisons": seed_comparisons,
        "complete_units": complete_units}


def failure_cost(project, baseline, gate):
    public = project / "results" / core.STAGE
    incident_path = public / "ENGINEERING_INCIDENT_SUMMARY.json"
    diagnostic_path = public / "numerical_compat" / "RUL_LAYERNORM_COMPAT_ACCEPTANCE.json"
    cost = core.classified_execution_cost(core.read_json(incident_path), core.read_json(diagnostic_path), baseline)
    cost["engineering_incident_summary_sha256"] = core.file_sha(incident_path)
    cost["RUL_numerical_diagnostic_acceptance_sha256"] = core.file_sha(diagnostic_path)
    cost.update(new_training_completed=170, new_training_failed_or_missing_final_units=0,
        authenticated_reused_units=40, source_replays_completed=210, baseline_target_evaluations_completed=209,
        baseline_target_evaluation_units_failed=1, SR111_reused_evaluations=30,
        complete_comparison_target_arrays=210, incomplete_Samba_successful_target_arrays=29,
        target_forward_failed_invocations=gate["failure"]["failed_target_attempts"],
        approved_local_repair_engineering_failures=gate["failure"]["approved_local_repair_engineering_failures"],
        approved_local_repair_new_optimizer_updates=0,
        failure_report_new_optimizer_updates=0, source_acceptance_debug_updates=gate["source_acceptance_debug_updates"],
        source_acceptance_debug_updates_by_arm=gate["source_acceptance_debug_updates_by_arm"],
        new_successful_updates=sum(row["fit"]["successful_updates"] for row in baseline.values() if row["fit"]["status"] == "COMPLETE"),
        historical_reuse_successful_updates=sum(row["fit"]["successful_updates"] for row in baseline.values() if row["fit"]["status"] == "AUTHENTICATED_REUSE"),
        reused_source_candidates_independently_replayed=sum(row["source_replay"]["validation_snapshots_replayed"]
            for row in baseline.values() if row["fit"]["status"] == "AUTHENTICATED_REUSE"))
    return cost


def build(project, sr_manifest, failure_evidence, output, array_bindings=None):
    core_sha = core.file_sha(CORE_PATH)
    baseline, gate = verify_failure_gate(project, failure_evidence)
    # This independent failure gate is the only authorization to resolve arrays.
    reference = core.load_reference_records(project, sr_manifest)
    successful = {name: row for name, row in baseline.items() if row["evaluation"] is not None}
    records = {**successful, **reference}
    core.require(len(records) == 239, "EXACT239_SUCCESSFUL_TARGET_ARCHIVES_REQUIRED")
    overrides = core.read_json(array_bindings) if array_bindings else {}
    overrides = overrides.get("units", overrides)
    reuse_path = project / ".cache" / core.STAGE / "REUSE_BINDINGS.json"
    reuse = core.read_json(reuse_path) if reuse_path.is_file() else {}
    per_cell, per_unit, replay = independent_archives(project, records, overrides, reuse)
    tables = complete_tables(per_cell, per_unit)
    samba = [row for row in per_unit if row["model"] == FAILED_ARM]
    core.require(sum(row["window"] == "full" for row in samba) == 29, "SAMBA_SUCCESSFUL_UNIT_COVERAGE_CHANGED")
    coverage = [{"model": FAILED_ARM, "domain": fold, "seed": seed,
        "status": "FAILED_NONFINITE_TARGET_FORWARD" if (fold, seed) == ("SNL", 1234) else "COMPLETE",
        "included_in_complete_ranking": False}
        for fold in core.FOLDS for seed in core.SEEDS]
    cost = failure_cost(project, baseline, gate)
    limitations = {"provided_record_coordinates": True, "certified_physical_cycles": False,
        "seed_selection_limitation": "31415/2024/1234 were historically selected after ten-seed results",
        "target_development_exposure": True, "upstream_static_capacity_phase_mask": True,
        "official_budgets_are_not_equal_compute": True, "RUL_primary_loss": "user_confirmed_MSE",
        "RUL_numerical_precision": "FP32 parameters and optimizer; approved conditional FP64 LayerNorm recomputation",
        "failed_arm_complete_risk": None, "failure_report_does_not_complete_registered_210_target_matrix": True}
    summary = {"status": FAILURE_STATUS, "registered_matrix_status": MATRIX_STATUS,
        "registered_target_matrix_complete": False, "generated_utc": datetime.now(timezone.utc).isoformat(),
        "gate": gate, "cost": cost, "complete_models": list(COMPLETE_MODELS),
        "registered_baseline_models": list(core.ARMS), "seeds": list(core.SEEDS), "folds": list(core.FOLDS),
        **{key: tables[key] for key in ("overall", "window_metrics", "comparisons", "seed_summary", "seed_comparisons")},
        "SambaMixer": {"successful_units": 29, "registered_units": 30, "failed_unit": FAILED_UNIT,
                       "complete_10LODO_three_seed_MAPE": None, "complete_10LODO_three_seed_MAE": None,
                       "complete_10LODO_three_seed_RMSE": None},
        "aggregation": "mean same-battery fitted-seed risks, then batteries per domain, then ten equal domains",
        "limitations": limitations, "complete_builder_sha256": core_sha,
        "failure_builder_sha256": core.file_sha(Path(__file__))}
    # Publication follows successful replay of every included finite archive.
    refreshed, refreshed_gate = verify_failure_gate(project, failure_evidence)
    core.require(refreshed_gate == gate and core.file_sha(CORE_PATH) == core_sha
                 and {name: row["evaluation_sha256"] for name, row in refreshed.items()}
                 == {name: row["evaluation_sha256"] for name, row in baseline.items()},
                 "FAILURE_DELIVERY_METADATA_CHANGED_DURING_ARRAY_REPLAY")
    refreshed_reference = core.load_reference_records(project, sr_manifest)
    core.require({name: row["evaluation_sha256"] for name, row in refreshed_reference.items()}
                 == {name: row["evaluation_sha256"] for name, row in reference.items()},
                 "SR_REFERENCE_RECEIPTS_CHANGED_DURING_ARRAY_REPLAY")
    output.mkdir(parents=True, exist_ok=True)
    csv_tables = {"COMPLETE_MODELS_OVERALL_METRICS.csv": tables["overall"],
        "COMPLETE_MODELS_DOMAIN_SEED_WINDOW_METRICS.csv": tables["complete_units"],
        "COMPLETE_MODELS_WINDOW_METRICS.csv": tables["window_metrics"],
        "COMPLETE_MODELS_SEED_SUMMARY.csv": tables["seed_summary"],
        "COMPLETE_MODELS_SEED_PAIRED_COMPARISONS.csv": tables["seed_comparisons"],
        "COMPLETE_MODELS_SR111_PAIRED_COMPARISONS.csv": tables["comparisons"],
        "COMPLETE_MODELS_DOMAIN_PAIRED_COMPARISONS.csv": tables["domains"],
        "COMPLETE_MODELS_SAME_CELL_NEAR_FAR.csv": tables["near_far"],
        "COMPLETE_MODELS_DOMAIN_SEED_WINDOW_PAIRS.csv": tables["domain_seed_pairs"],
        "SAMBA29_DOMAIN_SEED_WINDOW_METRICS.csv": samba, "SAMBA_TARGET_COVERAGE.csv": coverage}
    for name, rows in csv_tables.items():
        core.write_csv(output / name, rows)
    core.save_json(output / "FAILURE_COMPARISON_SUMMARY.json", summary)
    core.save_json(output / "SUCCESSFUL_ARRAY_REPLAY_AUTHENTICATION.json", {"status": "PASS_FOR239_SUCCESSFUL_ARCHIVES",
        "arrays": replay, "failed_unit_has_no_accepted_target_archive": True,
        "all_included_models_same_labels_mask_scaler": True, "per_battery_values_published": False})
    core.save_json(output / "FAILURE_EVIDENCE_SUMMARY.json", {
        "status": "ORIGINAL_TARGET_FAILURE_AND_APPROVED_LOCAL_REPAIR_FAILURE_AUTHENTICATED",
        "failure_evidence_sha256": gate["failure_evidence_sha256"],
        "source_selection_seal_sha256": gate["source_seal_sha256"],
        "evaluator_sha256": next(iter(baseline.values()))["source_replay"]["evaluator_sha256"],
        "failure": gate["failure"]})
    core.save_json(output / "STATISTICAL_PROTOCOL.json", {
        "windows": {key: list(value) for key, value in core.WINDOWS.items()},
        "overlapping_windows": ["far800 and far1000 overlap"],
        "aggregation": summary["aggregation"],
        "native_decode": "FP32(0.8)+FP32(0.2)*FP32(encoded), followed by FP64 scoring accumulation",
        "RMSE_definition": "domain_equal and battery_equal average battery RMSE. point_pooled roots point-weighted seed-level MSE",
        "same_battery_near_far": "intersection of near and tail support within each domain",
        "improvement_fraction": "baseline risk minus SR111 risk >1e-12 after averaging same-battery three-seed risks",
        "uncertainty": "three historically selected seeds and exposed domains support descriptive comparisons",
        "complete_comparison_models": list(COMPLETE_MODELS),
        "Samba_complete_aggregate": None, "registered_target_matrix_complete": False})
    (output / "FAILURE_REPORT_ZH.md").write_text(render_report(summary, tables), encoding="utf-8")
    artifact_names = list(csv_tables) + ["FAILURE_COMPARISON_SUMMARY.json",
        "SUCCESSFUL_ARRAY_REPLAY_AUTHENTICATION.json", "FAILURE_EVIDENCE_SUMMARY.json",
        "STATISTICAL_PROTOCOL.json", "FAILURE_REPORT_ZH.md"]
    core.save_json(output / "FAILURE_DELIVERY_MANIFEST.json", {"schema_version": 1, "status": FAILURE_STATUS,
        "registered_matrix_status": MATRIX_STATUS, "registered_target_matrix_complete": False,
        "source_fits_complete": 210, "source_replays_complete": 210,
        "source_fit_count": 210, "source_replay_count": 210,
        "registered_baseline_target_units": 210, "complete_baseline_target_units": 209,
        "failed_baseline_target_units": 1, "complete_comparison_arrays": 210,
        "separate_incomplete_Samba_arrays": 29, "successful_target_arrays_independently_verified": 239,
        "successful_target_arrays": 239,
        "all_included_arrays_verified": True, "original_success_gate_satisfied": False,
        "missing_target_units": [FAILED_UNIT["name"]], "complete_comparison_models": list(COMPLETE_MODELS),
        "separate_incomplete_model": FAILED_ARM, "seeds": list(core.SEEDS), "folds": list(core.FOLDS),
        "source_selection_seal_sha256": gate["source_seal_sha256"],
        "failure_evidence_sha256": gate["failure_evidence_sha256"],
        "evaluator_sha256": next(iter(baseline.values()))["source_replay"]["evaluator_sha256"],
        "source_fit_receipt_sha256": {name: core.file_sha(project / "results" / core.STAGE / "fits" / (name + ".json"))
                                      for name in baseline},
        "source_replay_receipt_sha256": {name: core.file_sha(project / "results" / core.STAGE / "source_replay_receipts" / (name + ".json"))
                                         for name in baseline},
        "target_evaluation_receipt_sha256": {name: row["evaluation_sha256"] for name, row in successful.items()},
        "SR_reference_evaluation_receipt_sha256": {name: row["evaluation_sha256"] for name, row in reference.items()},
        "failure_artifact_sha256": gate["failure"]["artifact_sha256"],
        "public_files": {name: core.file_sha(output / name) for name in artifact_names},
        "complete_builder_sha256": summary["complete_builder_sha256"],
        "failure_builder_sha256": summary["failure_builder_sha256"]})
    return summary


def render_report(summary, tables):
    cost, gate = summary["cost"], summary["gate"]
    rows = [row for row in summary["overall"] if row["weighting"] == "domain_equal"]
    comparisons = [row for row in summary["comparisons"] if row["window"] == "full" and row["metric"] == "MAPE"]
    lines = ["# VIQ-only 10LODO基线修复实验失败交付报告", "",
        "**本轮注册矩阵有1个单元无法形成合法预测。已完成209个baseline目标评价，210个baseline完整评分的任务条件尚未达到。**", "",
        "170个新增正式训练和40个认证复用均完成，210个source复算通过并封存。SambaMixer-VIQ在SNL、seed1234的目标前向产生非有限输出，保留原选中权重及全部冻结样本。失败单元的完整指标缺失。", "",
        "## 失效范围与证据", "",
        "独立失败证据绑定原执行锁、fit、selected checkpoint、source replay、source seal、evaluator、环境与算子诊断。原成功报告门槛仍返回不完整矩阵，报告状态保留为失败交付。原始FP32失败首先定位于backbone.layers.6.token_mixer.norm。同公式LayerNorm修复后的首个非有限模块输出来自"
        + gate["failure"]["first_nonfinite_module"] + "。原目标前向失败共记录" + str(cost["target_forward_failed_invocations"]) + "次。", "",
        "工程处理结论为" + gate["failure"]["decision_reason"].rstrip("。 \t\r\n") + "。", "",
        "用户批准的同公式LayerNorm局部推理兼容另执行"
        + str(cost["approved_local_repair_engineering_failures"])
        + "次GPU工程验收。局部回退生效后，后续LayerNorm仍收到非有限输入，触发"
        + gate["failure"]["approved_local_repair_error"]
        + "并终止。该工程验收的新增训练、backward与optimizer更新均为0，未来标签及未来支持读取为0，正式预测写入为0。此局部修复未能形成全模型合法预测，原209份成功数组与原source seal沿原评价身份保留。", "",
        "原失败调用中，未记录PID启动时刻的调用数为"
        + str(gate["failure"]["missing_original_attempt_start_time_count"])
        + "。已有PID、GPU位置、日志与incident哈希保留，历史缺失的进程时刻按缺失披露。", "",
        "失败评价单元为1个。受影响电池数量以诊断登记范围为准，首个坏microbatch后终止的前向本身不足以确定整个SNL队列的受影响数量。原始失败日志和对应关系保存在私有工件中。", "",
        "## 完整六类baseline与SR-111", "",
        "下表包含六类baseline各30个评价及SR-111的30个既有评价，共210份成功数组。SambaMixer的29份成功数组独立列于覆盖表和逐域逐种子表，其完整10LODO三种子聚合值缺失。", "",
        "| 模型 | 十域等权MAPE % | native MAE | 平均电池RMSE |", "|---|---:|---:|---:|"]
    lines.extend("| " + row["model"] + " | " + f'{row["MAPE"]:.6f} | {row["MAE"]:.6f} | {row["RMSE"]:.6f} |' for row in rows)
    lines += ["", "同电池三个已拟合种子的风险先平均，随后计算域内电池均值及十域等权风险。全电池等权和point-pooled口径另表保留。每个完整模型与每个种子均保留冻结576块电池。", "",
        "## 收益、来源反例与近远端代价", "",
        "| 对照 | 对照减SR-111 MAPE百分点 | 改善电池比例 |", "|---|---:|---:|"]
    lines.extend("| " + row["baseline"] + " | " + f'{row["domain_equal_gain"]:+.6f} | {row["improved_fraction"]:.2%} |' for row in comparisons)
    for arm in COMPLETE_ARMS:
        adverse = [row["domain"] for row in tables["domains"] if row["baseline"] == arm and row["window"] == "full"
                   and row["metric"] == "MAPE" and row["gain"] < -core.TIE_TOLERANCE]
        lines += ["", "相对" + arm + "，SR-111的全轨迹MAPE恶化来源为" + ("、".join(adverse) if adverse else "零个") + "。"]
    lines += ["", "| 对照 | near与tail共同电池 | near MAE增益 | tail MAE增益 | 近优远劣 | 近劣远优 |",
              "|---|---:|---:|---:|---:|---:|"]
    for row in tables["near_far"]:
        if row["domain"] == "ALL_BATTERIES" and row["metric"] == "MAE":
            number = lambda value: "缺支持" if value is None else f"{value:+.6f}"
            lines.append("| " + row["baseline"] + " | " + str(row["paired_batteries"]) + " | " + number(row["near_gain_same_cells"])
                + " | " + number(row["far_gain_same_cells"]) + " | " + str(row["near_improved_far_worsened"])
                + " | " + str(row["near_worsened_far_improved"]) + " |")
    lines += ["", "六窗口沿用记录101–5000、101–200、201–500、501–800、501–1000、1001–5000。两个501起始窗口重叠。近远端对比使用各域同电池支持交集，逐域逐种子支持数与恶化结果随表保留。", "",
        "## 执行成本与失败调用", "",
        "新增正式成功更新为" + str(cost["new_successful_updates"]) + "，复用模型历史成功更新为" + str(cost["historical_reuse_successful_updates"])
        + "。40个复用单元重算source候选共" + str(cost["reused_source_candidates_independently_replayed"]) + "个。source验收弃用调试更新共"
        + str(cost["source_acceptance_debug_updates"]) + "次。", "",
        "工程事件保留" + str(cost["recorded_nonfinite_loss_invocation_failures"]) + "次非有限训练损失失败、"
        + str(cost["recorded_duplicate_lock_entry_invocation_failures"]) + "次fit之前的单元锁冲突启动，以及"
        + str(cost["target_forward_failed_invocations"]) + "次目标前向失败。锁冲突的模型初始化和新增逻辑更新均为0。", "",
        "批准局部修复后的工程验收失败为" + str(cost["approved_local_repair_engineering_failures"])
        + "次，独立于上述原目标评价调用计账。正式评价继续引用原算法身份下的209份成功目标数组。", "",
        "正式恢复物化历史更新" + str(cost["formal_recovery_materialized_updates"]) + "次，恢复记录中的新增逻辑更新为"
        + str(cost["formal_recovery_new_logical_updates"]) + "。历史物化计算独立列账，successful_updates沿逻辑账本计数。RUL数值诊断执行"
        + str(cost["RUL_numerical_diagnostic_backward_calls"]) + "次backward，新增optimizer step为0，并物化"
        + str(cost["RUL_numerical_diagnostic_previously_committed_updates_materialized"]) + "次历史已记录更新。", "",
        "## 协议披露与证据边界", "",
        "旧补充实验80个native单元受到双重SOH缩放影响，涉及S-Mamba30、SambaMixer30、iTransformer10和CPMLP10。旧S-Mamba与SambaMixer还替换了官方核心，旧排名继续暂停引用。此次修复保留40个通过source审计的复用单元。", "",
        "RUL-Mamba采用用户确认的masked MSE。经用户授权，base.dec.0.grn.norm仅在原LayerNorm输出非有限且输入与参数有限时，以原公式FP64复算并转回FP32。参数和优化器保持FP32，数值兼容证书单独登记。SambaMixer保留官方Sigmoid输出头，其0至1输出范围与合法SOH中大于1的值共同构成任务适配限制。", "",
        "本轮优势为统一VIQ-only信息、冻结576电池、固定LODO和合法标签支持，并逐份核验成功数组及同电池配对。", "",
        "局限包括三个种子31415、2024、1234来自历史十种子结果后的择优选择，十域已有研发曝光，输入为前100条provided records且尚未认证物理循环，上游phase mask沿用静态容量阈值。官方预算按模型固定，算力投入存在差异。", "",
        "已成功数组的身份与评分复算一致性置信度高，依据为回执链、SHA和逐窗口复算。SambaMixer完整风险缺少一个注册单元，因此其完整排名缺失。未知来源泛化证据置信度低，依据为历史曝光与缺少独立确认。", "",
        "## 研究结论", "",
        "完整六类baseline的比较可用于讨论限定协议下的预测收益、恶化来源及近远端代价。SambaMixer保留29个成功单元和1个数值失败单元，完整注册矩阵作为失败交付归档。", "",
        "## 拓展思考", "", "模型在给定合法输入上的数值可用性同样属于部署证据，单独记录失败覆盖率有助于限定性能结论的适用范围。", "",
        "## 你可能想知道", "", "主表每个模型均使用完整十域、三个既定种子及同一冻结电池队列。SambaMixer的部分结果另表保存，逐电池身份和预测留在私有工件中。", ""]
    return "\n".join(lines)


def self_test():
    original_arms, original_models = core.ARMS, core.MODELS
    checks = []
    original_tests = core.self_test()
    core.require(original_tests["status"] == "PASS" and original_tests["real_target_arrays_opened"] == 0,
                 "ORIGINAL_PURE_STATISTIC_ACCEPTANCE_FAILED")
    with tempfile.TemporaryDirectory(prefix="synthetic_failure_report_", dir=Path(__file__).parent) as temporary:
        project = Path(temporary)
        with patch.object(np, "load", side_effect=AssertionError("NO_REAL_TARGET_ARRAY_ALLOWED")):
            try:
                verify_failure_gate(project, project / "not-yet-present.json")
            except ValueError as error:
                core.require(str(error) == "ALL210_SOURCE_FITS_AND_REPLAYS_REQUIRED", "SOURCE_GATE_ORDER_CHANGED")
            else:
                raise AssertionError("INCOMPLETE_SOURCE_GATE_ACCEPTED")
        checks.append("failure_gate_precedes_np_load_and_output")
        artifacts = {}
        artifact_payloads = {role: {"synthetic": True} for role in
                             ("operator_diagnostic", "backend_environment", "first_log", "second_log")}
        artifact_payloads.update(approved_repair_certificate={"status": "APPROVED", "arm": FAILED_ARM,
            "user_authorized": True, "scope": "inference_only_all_registered_LayerNorm", "optimizer_updates": 0},
            repair_authorization={"status": "APPROVED_BY_USER", "training_jobs_added": 0,
                                  "weights_or_checkpoint_selection_changed": False},
            repair_acceptance_receipt={"status": "FAILED", "error": "RUL_LAYERNORM_NONFINITE_INPUT_REJECTED",
                "optimizer_updates": 0, "backward_calls": 0, "new_training_jobs": 0,
                "target_labels_read": False, "target_future_masks_read": False,
                "official_prediction_outputs_written": False})
        for role, payload in artifact_payloads.items():
            path = project / (role + ".json")
            core.save_json(path, payload)
            artifacts[role] = {"path": path.name, "sha256": core.file_sha(path)}
        expected = {"synthetic": "identity"}
        evidence = {"status": "TARGET_FORWARD_FAILED_NO_SAFE_REPAIR", "unit": FAILED_UNIT,
            "bindings": expected, "new_optimizer_updates": 0, "target_used_for_selection": False,
            "checkpoint_reselected": False, "predictions_filled_or_clipped": False, "cohort_changed": False,
            "evidence_artifacts": artifacts, "attempts": [{"attempt_id": str(index), "exit_code": 1,
                "error": "NONFINITE_PREDICTION", "new_optimizer_updates": 0,
                "log_artifact": role, "pid": index, "start_ticks": None if index == 1 else "100",
                "gpu_uuid": None if index == 1 else "synthetic-gpu", "gpu": index - 1,
                "command": ["python", "-m", "scripts.viq10lodo_baseline_repair.evaluate", "--arm", FAILED_ARM,
                            "--fold", "SNL", "--seed", "1234", "--device", "cuda"]}
                for index, role in enumerate(("first_log", "second_log"), 1)],
            "diagnosis": {"status": "NO_SAFE_REPAIR_WITHIN_LOCKED_PROTOCOL", "first_nonfinite_module": "synthetic.norm",
                "model_input_finite": True, "selected_parameters_finite": True, "new_optimizer_updates": 0,
                "target_labels_used_for_decision": False, "selected_checkpoint_changed": False},
            "repair_acceptance": {"status": "FAILED_NONFINITE_INPUT_AFTER_APPROVED_LAYERNORM_REPAIR",
                "engineering_attempts": 1, "error": "RUL_LAYERNORM_NONFINITE_INPUT_REJECTED",
                "new_optimizer_updates": 0, "target_labels_read": False, "formal_predictions_written": False},
            "affected_scope": {"failed_evaluation_units": 1, "affected_batteries": None}}
        verified_evidence = validate_failure_evidence(evidence, expected, project)
        core.require(verified_evidence["failed_target_attempts"] == 2
                     and verified_evidence["approved_local_repair_engineering_failures"] == 1
                     and verified_evidence["missing_original_attempt_start_time_count"] == 1,
                     "SYNTHETIC_FAILURE_EVIDENCE_NOT_ACCEPTED")
        checks.append("explicit_failed_unit_attempts_diagnostic_and_artifact_SHA")
        changed = dict(evidence, unit=core.unit_metadata(FAILED_ARM, "HUST", 1234))
        try:
            validate_failure_evidence(changed, expected, project)
        except ValueError:
            pass
        else:
            raise AssertionError("DIFFERENT_FAILED_UNIT_ACCEPTED")
        checks.append("failed_unit_cannot_move_with_results")
        changed = dict(evidence, new_optimizer_updates=1)
        try:
            validate_failure_evidence(changed, expected, project)
        except ValueError:
            pass
        else:
            raise AssertionError("TARGET_TRIGGERED_UPDATE_ACCEPTED")
        checks.append("new_training_rejected")
        public = project / "results" / core.STAGE
        sealed, fixture = {}, {}
        for arm in core.ARMS:
            lock_path = project / "report" / core.STAGE / "arm_locks" / (arm + ".json")
            core.save_json(lock_path, {"status": "SOURCE_TRAIN_LOCK", "arm": arm, "configuration": {}})
            lock_sha = core.file_sha(lock_path)
            core.save_json(public / "acceptance" / (arm + ".json"), {"status": "PASS", "lock_sha256": lock_sha,
                "debug_optimizer_updates": 1, "formal_optimizer_updates": 0, "debug_weights_discarded": True})
            for fold in core.FOLDS:
                for seed in core.SEEDS:
                    unit = core.unit_metadata(arm, fold, seed)
                    name = unit["name"]
                    reused = arm in core.HISTORICAL and seed == 2024
                    registered_unit = dict(unit, action="reuse" if reused else "new_train", reuse=reused)
                    fit = {"status": "AUTHENTICATED_REUSE" if reused else "COMPLETE", "unit": registered_unit,
                        "target_scored": False, "selected_update": 1, "lock_sha256": lock_sha,
                        "configuration": {}, "selected_checkpoint_sha256": "a" * 64}
                    fit_path = public / "fits" / (name + ".json")
                    core.save_json(fit_path, fit)
                    replay = {"status": "COMPLETE_SOURCE_ONLY", "unit": registered_unit, "target_scored": False,
                        "target_used_for_selection": False, "new_optimizer_updates": 0, "independent_checks": 1,
                        "fit_receipt_sha256": core.file_sha(fit_path), "lock_sha256": lock_sha,
                        "selected_checkpoint_sha256": "a" * 64, "outputs": {"source": {"archive_sha256": "c" * 64}},
                        "maximum_scoring_difference": 0.0, "evaluator_sha256": "b" * 64}
                    replay_path = public / "source_replay_receipts" / (name + ".json")
                    core.save_json(replay_path, replay)
                    sealed[name] = {"receipt_sha256": core.file_sha(fit_path),
                        "source_replay_receipt_sha256": core.file_sha(replay_path), "source_archive_sha256": "c" * 64}
                    fixture[name] = (fit, replay)
        seal_path = public / "ALL_SOURCE_SELECTIONS_SEALED.json"
        core.save_json(seal_path, {"status": "ALL_210_SOURCE_SELECTED", "target_scored": False, "units": sealed})
        seal_sha = core.file_sha(seal_path)
        for name, (fit, replay) in fixture.items():
            if name == FAILED_UNIT["name"]:
                continue
            evaluation = dict(replay, status="COMPLETE", target_scored=True,
                source_selection_seal_sha256=seal_sha, maximum_restored_all_prediction_encoded_difference=0.0,
                outputs={"source": {"archive_sha256": "c" * 64}, "target": {"archive_sha256": "d" * 64}})
            core.save_json(public / "evaluation_receipts" / (name + ".json"), evaluation)
        failed_fit, _ = fixture[FAILED_UNIT["name"]]
        bound_evidence = dict(evidence, bindings={"arm_lock_sha256": failed_fit["lock_sha256"],
            "fit_receipt_sha256": sealed[FAILED_UNIT["name"]]["receipt_sha256"],
            "selected_checkpoint_sha256": "a" * 64,
            "source_replay_receipt_sha256": sealed[FAILED_UNIT["name"]]["source_replay_receipt_sha256"],
            "source_selection_seal_sha256": seal_sha, "evaluator_sha256": "b" * 64})
        failure_path = project / "synthetic_failure_evidence.json"
        core.save_json(failure_path, bound_evidence)
        with patch.object(np, "load", side_effect=AssertionError("NO_REAL_TARGET_ARRAY_ALLOWED")):
            authenticated, gate = verify_failure_gate(project, failure_path)
        core.require(len(authenticated) == 210 and gate["complete_target_evaluations"] == 209
                     and gate["arrays_opened_by_gate"] == 0 and gate["source_acceptance_debug_updates"] == 7,
                     "SYNTHETIC209_FAILURE_GATE_COUNT_CHANGED")
        checks.append("all210_source_chains_and_exact209_targets_metadata_acceptance")
        missing_path = public / "evaluation_receipts" / (core.unit_name(COMPLETE_ARMS[0], "HUST", 31415) + ".json")
        saved_bytes = missing_path.read_bytes()
        missing_path.unlink()
        try:
            verify_failure_gate(project, failure_path)
        except ValueError as error:
            core.require(str(error) == "EXACTLY_REGISTERED_SAMBA_SNL1234_TARGET_RECEIPT_MISSING",
                         "MULTIPLE_MISSING_TARGET_GATE_ORDER_CHANGED")
        else:
            raise AssertionError("SECOND_MISSING_TARGET_ACCEPTED")
        missing_path.write_bytes(saved_bytes)
        checks.append("any_second_missing_target_rejected")
        try:
            core.verify_baseline_gate(project)
        except ValueError as error:
            core.require(str(error).startswith("FINAL_GATE_INCOMPLETE_"), "ORIGINAL_GATE_NO_LONGER_FAILS")
        else:
            raise AssertionError("ORIGINAL_GATE_ACCEPTED_INCOMPLETE_MATRIX")
        checks.append("original_complete_success_gate_retains210_requirement")
    synthetic = [dict(model=model, domain=domain, id=domain, window=window, points=1,
                      MAPE=float(index + 1), MAE=float(index + 1), RMSE=float(index + 1))
                 for index, model in enumerate(COMPLETE_MODELS) for domain in core.FOLDS for window in core.WINDOWS]
    windows = complete_statistic("aggregate_windows", synthetic)
    comparisons, domains = complete_statistic("paired_comparisons", synthetic)
    tradeoffs = complete_statistic("near_far_comparisons", synthetic)
    core.require({row["model"] for row in windows} == set(COMPLETE_MODELS)
                 and {row["baseline"] for row in comparisons} == set(COMPLETE_ARMS)
                 and {row["baseline"] for row in tradeoffs} == set(COMPLETE_ARMS), "PARTIAL_SAMBA_ENTERED_COMPLETE_COMPARISON")
    core.require(core.ARMS == original_arms and core.MODELS == original_models, "ORIGINAL_MODULE_GLOBALS_CHANGED")
    checks += ["six_complete_baselines_plus_SR_only", "original_pure_statistics_reused_without_global_mutation"]
    cost_keys = ("target_forward_failed_invocations", "approved_local_repair_engineering_failures",
        "new_successful_updates", "historical_reuse_successful_updates",
        "reused_source_candidates_independently_replayed", "source_acceptance_debug_updates",
        "recorded_nonfinite_loss_invocation_failures", "recorded_duplicate_lock_entry_invocation_failures",
        "formal_recovery_materialized_updates", "formal_recovery_new_logical_updates",
        "RUL_numerical_diagnostic_backward_calls", "RUL_numerical_diagnostic_previously_committed_updates_materialized")
    fake_cost = dict.fromkeys(cost_keys, 0)
    fake_cost.update(target_forward_failed_invocations=2, approved_local_repair_engineering_failures=1)
    fake = {"cost": fake_cost, "gate": {"failure": {
        "first_nonfinite_module": "synthetic.norm", "decision_reason": "合成冻结协议失败交付。",
        "approved_local_repair_error": "RUL_LAYERNORM_NONFINITE_INPUT_REJECTED",
        "missing_original_attempt_start_time_count": 1}},
        "overall": [row for row in windows if row["window"] == "full"], "comparisons": comparisons}
    report = render_report(fake, {"domains": domains, "near_far": tradeoffs})
    core.require("有1个单元无法形成合法预测" in report and "已完成209个baseline目标评价" in report
                 and "完整10LODO三种子聚合值缺失" in report
                 and "另执行1次GPU工程验收" in report
                 and "原始FP32失败首先定位于backbone.layers.6.token_mixer.norm" in report
                 and "同公式LayerNorm修复后的首个非有限模块输出来自synthetic.norm" in report
                 and "。。" not in report
                 and "历史十种子" in report and "静态容量阈值" in report and "provided records" in report,
                 "FAILURE_REPORT_COUNTS_OR_LIMITATIONS_CHANGED")
    checks.append("failure_report_incomplete_matrix_counts_and_research_limitations")
    return {"status": "PASS", "checks": checks, "real_target_arrays_opened": 0,
            "training_jobs_launched": 0, "new_optimizer_updates": 0,
            "original_pure_statistic_checks": original_tests["synthetic_checks"],
            "original_complete_builder_sha256": core.file_sha(CORE_PATH)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("self-test")
    build_parser = commands.add_parser("build")
    build_parser.add_argument("--project", type=Path, required=True)
    build_parser.add_argument("--sr-manifest", type=Path, required=True)
    build_parser.add_argument("--failure-evidence", type=Path, required=True)
    build_parser.add_argument("--output", type=Path, required=True)
    build_parser.add_argument("--array-bindings", type=Path)
    args = parser.parse_args()
    if args.command == "self-test":
        result = self_test()
    else:
        summary = build(args.project.resolve(), args.sr_manifest, args.failure_evidence,
                        args.output, args.array_bindings)
        result = {"status": summary["status"], "gate": summary["gate"]}
    print(core.json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

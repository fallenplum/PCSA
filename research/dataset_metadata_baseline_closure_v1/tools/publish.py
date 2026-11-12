"""Build a reviewable public payload and update only its own manifested files.

This module invokes no git, SSH, training or array loader. Private arrays,
checkpoints and individual-cell products are excluded by explicit allowlists.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
TASK = HERE.parent
PUBLIC_NAME = "dataset_metadata_baseline_closure_v1"
SOURCE_STAGE = "viq_only_10lodo_source_adaptation_v1"
TIME_STAGE = "viq_only_10lodo_time_batched_v2"
MERGED_STAGE = "viq_only_10lodo_merged_source_adaptation_v2"
SAMBA_STAGE = "dataset_metadata_baseline_closure_v1_samba_fp64"
STAGES = (SOURCE_STAGE, TIME_STAGE, MERGED_STAGE, SAMBA_STAGE)
FOLDS = ("CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR")
SEEDS = (31415, 2024, 1234)
SOURCE_ARMS = ("CPMLP-VIQ", "S-Mamba-VIQ", "TimeMixerPP-VIQ", "PatchTST-VIQ")
SOURCE_FILES = ("__init__.py", "common.py", "model.py", "prepare.py", "train.py", "run_unit.py", "acceptance.py", "evaluate.py")
TIME_FILES = ("__init__.py", "common.py", "model.py", "engine.py", "prepare.py", "probe.py", "run_unit.py", "evaluate.py")
MERGED_FILES = ("__init__.py", "common.py", "prepare.py", "evaluate.py")
EXECUTION_FILES = ("source_target_batch.py", "server_controller.py")
SAMBA_FILES = ("reference_fp64.py", "accept_reference_fp64.py", "runtime.py", "run_unit.py", "seal_source.py", "merged_target_launcher.py",
               "NUMERICAL_RULE_V1.json", "SYNTHETIC_OPERATOR_ACCEPTANCE.json", "SYNTHETIC_FULL_MODEL_ACCEPTANCE.json", "README_ZH.md")
METADATA_FILES = ("build_metadata_audit.py", "verify_metadata_audit.py", "COHORT_AUTHENTICATION.json",
                  "DOMAIN_METADATA_SUMMARY.json", "DOMAIN_METADATA_SUMMARY.csv", "FIELD_SOURCE_MISSINGNESS.csv",
                  "SOURCE_EVIDENCE.json", "AUDIT_QA.json", "METADATA_AUDIT_ZH.md")
AUDIT_FILES = ("SOURCE_ADAPTATION_AUDIT.md", "SOURCE_AGGREGATE.csv", "SOURCE_EPOCH_CURVES.csv",
               "SOURCE_QUERY_SUPPORT.json", "SOURCE_VALIDATION_SUPPORT.json", "BASELINE_ARTIFACT_INVENTORY.md",
               "head_range_source_only.py", "test_head_range_source_only.py", "build_head_range_report.py",
               "HEAD_RANGE_STATIC_AUDIT.md", "HEAD_RANGE_STATIC_EVIDENCE.json", "HEAD_RANGE_SYNTHETIC_ACCEPTANCE.json",
               "SOURCE_HEAD_RANGE_AUDIT.json", "SOURCE_HEAD_RANGE_REPORT_ZH.md", "SOURCE_HEAD_RANGE_REPORT_QA.json",
               "SOURCE_HEAD_RANGE_BY_CONTEXT.csv", "SOURCE_HEAD_RANGE_BY_SOURCE_DOMAIN.csv", "SOURCE_HEAD_RANGE_CONTEXT_POOL.csv")
VISUAL_JSON = ("FIGURE_AND_SCORING_CONTRACT.json", "SYNTHETIC_ACCEPTANCE.json", "LIMITED_REAL_ARRAY_REPLAY.json")
FIGURES = ("all_valid_candidate_ranking", "domain_risk", "horizon_window_risk", "source_query_range_diagnostic",
           "anchor_and_change_components", "same_cell_near_far", "ten_domain_mean_trajectories") + tuple(
               "domain_mean_trajectory_" + fold for fold in FOLDS)
VISUAL_PUBLIC_FILES = ("PUBLIC_SUMMARY.json", "ARRAY_REPLAY_AUTHENTICATION.json", "VISUALIZATION_REPORT_ZH.md",
                       "ALL_VALID_CANDIDATE_RANKING.csv", "ALL_VALID_OVERALL_WINDOW_METRICS.csv",
                       "DOMAIN_WINDOW_METRICS.csv", "DOMAIN_SEED_WINDOW_METRICS.csv", "ANCHOR_CHANGE_COMPONENTS.csv",
                       "SAME_CELL_NEAR_FAR.csv", "DOMAIN_MEAN_TRAJECTORY_SOURCE_DATA.csv", "DOMAIN_MEAN_TRAJECTORY_DATA.json",
                       "DOMAIN_METADATA_RISK_OVERVIEW.csv", "DOMAIN_METADATA_RISK_OVERVIEW.json",
                       "EXISTING_VALIDATED_FINDINGS_ZH.md", "FINAL_VISUALIZATION_QA.json",
                       "GLOBAL_BATTERY_EQUAL_WINDOW_METRICS.csv", "GLOBAL_BATTERY_EQUAL_WINDOW_METRICS.json",
                       "DOMAIN_VS_BATTERY_EQUAL_COMPARISON.csv", "AGGREGATION_SENSITIVITY_ZH.md")
OPERATIONAL_FILES = ("SAMBA_LINUX_GPU_ACCEPTANCE.json", "OLD_SELECTED_RETIREMENT_RECEIPT.json", "LIVE.json",
                     "CONTROLLER_SCHEDULING_REVISION.json", "TIME_V1_INTERRUPTION_RECEIPT.json", "RESOURCE_REVISION.json",
                     "SOURCE_EVALUATION_PROGRESS.json", "TARGET_EVALUATION_PROGRESS.json")
SNAPSHOT_ROOT_FILES = frozenset(("SPEC.json", "EXPERIMENT_LOCK.json", "EXECUTION_LOCK.json", "LIVE_PROGRESS.json",
    "SOURCE_TRAINING_MATRIX_COMPLETE.json", "ALL_SOURCE_SELECTIONS_SEALED.json", "EVALUATION_MATRIX_COMPLETE.json",
    "FINALIZE_PROGRESS.json", "REPORT_BUILD_STATUS.json", "ENGINEERING_INCIDENT_SUMMARY.json",
    "MATRIX_METADATA.json", "FINAL_SUMMARY.json", "STATISTICAL_PROTOCOL.json", "RUNTIME_PROGRESS.json", "SOURCE_PROBE.json",
    "MERGED_TARGET_GATE_ADAPTER.json", "PROGRESS.json"))
SNAPSHOT_FOLDERS = frozenset(("fits", "source_replay_receipts", "evaluation_receipts", "source_receipts",
                              "target_receipts", "acceptance", "failures", "arms"))

PRIVATE_PATH = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/][^\s`\"<>]*|(?<![A-Za-z0-9_.])/(?:home|root|data[0-9]*|Users|mnt|media|workspace|tmp|var|opt|srv|run|scratch)/[^\s`\"<>]*")
IP_ADDRESS = re.compile(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b")
CELL_FILE = re.compile(r"(?i)(?<![A-Za-z0-9_])[A-Za-z][A-Za-z0-9_+\-]{4,}\.pkl\b")
CREDENTIAL = re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----")
HEX_KEY = re.compile(r"^[0-9a-fA-F]{32,128}$")
PRIVATE_KEYS = frozenset(("id", "ids", "battery_id", "battery_ids", "cell_id", "cell_ids", "cell_file", "cell_files",
    "sample_id", "sample_ids", "battery_identifier", "cell_identifier", "battery_names", "cell_names",
    "source_indices", "source_row_indices", "cell_indices", "battery_indices", "predictions", "prediction",
    "labels", "label", "raw", "point_mask", "score_mask", "loss_mask", "history_soh", "history_mask",
    "target_encoded", "target_native", "queries", "learned_anchor", "anchor_label_encoded",
    "hostname", "username", "host", "ssh", "command", "cmd", "stdout", "stderr", "traceback", "pid", "ppid"))
SECRET_KEY = re.compile(r"password|credential|secret|(?:^|_)access_token|private_key", re.I)
INDIVIDUAL_KEY = re.compile(r"per_cell|per_battery|individual_values|battery_hash|cell_hash", re.I)
NUMERIC_GRIDS = frozenset(("seeds", "betas", "optimizer_betas", "query_records", "query_grid", "shape",
                           "observed_shape", "normalized_shape", "evidence_lines", "windows", "cutoffs"))
SYNTHETIC_TEST_SOURCE_SHA256 = {
    "test_pipeline.py": (
        "2457612f8d9ada0c7b7fbdf616e3b302ba90aa5aa6f8efdbac528f3c39e0a7b8",
        "b581ad2d2dcd8e8b3dbd7e5273cf3d62c74f7c88a50147ca4b64700def08c9d2",
        "bc5f4e5938006194f8cc755569c8e492d23ab660d3b9a7b4cc6e6030318b93c0",
    )
}
SYNTHETIC_TEST_FILENAMES = frozenset(name + ".pkl" for name in ("fixture_A", "fixture_B", "other"))
GENERIC_PRIVACY_REGEX_SOURCE_SHA256 = {
    "qa_metadata_strata.py": "662547c52a3301d4489857e582f4bb289e1b1c263cfe359554eb067155916652"
}
FINAL_EXECUTION_FILES = ("audit.py", "archive_coverage.py", "test_audit.py", "README_ZH.md",
                         "SYNTHETIC_ACCEPTANCE.json", "LOCAL_METADATA_SMOKE_ACCEPTANCE.json")
FINAL_VISUAL_DOCS = ("FINAL_MANIFEST_README_ZH.md", "FINAL_MANIFEST_SYNTHETIC_ACCEPTANCE.json",
                     "BUDGET_COMPARISON_SYNTHETIC_ACCEPTANCE.json", "METADATA_STRATA_ACCEPTANCE.json")
FINAL_STRATA_FILES = ("DOMAIN_METADATA_STRATA_RISKS.csv", "DOMAIN_METADATA_STRATA_PAIRED_GAINS.csv",
    "GLOBAL_METADATA_STRATA_RISKS.csv", "GLOBAL_METADATA_STRATA_PAIRED_GAINS.csv", "DOMAIN_FIELD_IDENTIFIABILITY.csv",
    "DOMAIN_METADATA_COVARIATION.csv", "METADATA_STRATA_PROTOCOL.json", "METADATA_STRATA_SUMMARY.json",
    "METADATA_STRATA_REPORT_ZH.md", "METADATA_STRATA_QA.json")
FINAL_BUDGET_FILES = ("OLD_NEW_DOMAIN_SEED_WINDOW.csv", "OLD_NEW_DOMAIN_WINDOW.csv",
    "OLD_NEW_SEED_OVERALL_WINDOW.csv", "OLD_NEW_DOMAIN_EQUAL_WINDOW.csv", "OLD_NEW_BATTERY_EQUAL_WINDOW.csv",
    "BUDGET_COMPARISON_PROTOCOL.json", "SOURCE_ADAPTATION_BUDGET_COMPARISON_ZH.md")
FINAL_WINDOWS = ("full", "near", "mid", "far800", "far1000", "tail")
FINAL_HISTORICAL_MODELS = ("SR-111", "Mamba3-Flow", "Vanilla-Mamba2-Flow", "BatteryMFormer-VIQ",
                           "IC2ML-VIQ", "MambaSL-VIQ", "iTransformer-VIQ", "RUL-Mamba-VIQ")


def final_read(path, guards):
    path = Path(path).resolve(strict=True)
    payload = path.read_bytes()
    digest = payload_sha(payload)
    require(str(path) not in guards or guards[str(path)] == digest, "FINAL_INPUT_CHANGED_DURING_VALIDATION")
    guards[str(path)] = digest
    return json.loads(payload.decode("utf-8-sig")), digest


def final_snapshot(snapshots, relative, guards):
    candidates = [Path(snapshot) / relative for snapshot in snapshots]
    path = next((path for path in reversed(candidates) if path.is_file()), None)
    require(path is not None, "FINAL_SNAPSHOT_FILE_MISSING_" + relative)
    return final_read(path, guards)


def final_required_files(root, names, guards):
    for name in names:
        path = Path(root) / name
        require(path.is_file(), "FINAL_REQUIRED_PUBLIC_FILE_MISSING_" + name)
        guards[str(path.resolve())] = sha(path)


def final_validation(snapshots, visual_public, execution_public, budget_public, final_report):
    """Authenticate final metadata and published aggregates without array access."""
    require(visual_public is not None and snapshots, "FINAL_EXPLICIT_VISUAL_AND_SOURCE_SNAPSHOTS_REQUIRED")
    visual_public, execution_public, budget_public, final_report = map(Path, (visual_public, execution_public, budget_public, final_report))
    guards = {}
    final_required_files(TASK / "execution_audit", FINAL_EXECUTION_FILES, guards)
    final_required_files(TASK / "visualization", FINAL_VISUAL_DOCS, guards)
    require(final_report.is_file(), "FINAL_RESEARCH_REPORT_REQUIRED")
    report = final_report.read_text(encoding="utf-8-sig")
    require(len(report) >= 1000 and not re.search(r"可填充模板|\[待[^\]]*\]|待实际统一评分|待新target", report),
            "FINAL_REPORT_TEMPLATE_OR_PENDING_TEXT_REJECTED")
    guards[str(final_report.resolve())] = sha(final_report)
    summary, summary_sha = final_read(visual_public / "PUBLIC_SUMMARY.json", guards)
    authentication, authentication_sha = final_read(visual_public / "ARRAY_REPLAY_AUTHENTICATION.json", guards)
    visual_qa, visual_qa_sha = final_read(visual_public / "FINAL_VISUALIZATION_QA.json", guards)
    require(summary.get("status") == "FINAL_COMPLETE_CANDIDATE_POOL" and summary.get("candidates_finalized") is True
            and summary.get("cohort_cells") == 576 and summary.get("domains") == list(FOLDS)
            and summary.get("seeds") == list(SEEDS), "FINAL_CANDIDATE_POOL_NOT_SEALED")
    require(authentication.get("status") == "PASS" and authentication.get("units") in (360, 390)
            and len(authentication.get("arrays", [])) == authentication["units"], "FINAL_360_OR390_ARRAY_REPLAY_REQUIRED")
    require(visual_qa.get("status") == "PASS" and visual_qa.get("scientific_scope") == summary["status"]
            and visual_qa.get("checks") and all(value is True for value in visual_qa["checks"].values())
            and visual_qa.get("private_pngs") == 576 and visual_qa.get("public_figure_families") == 17,
            "FINAL_COMPLETE_PLOT_AND_PRIVATE_ATLAS_QA_REQUIRED")
    for filename, digest in visual_qa.get("public_artifact_sha256", {}).items():
        path = visual_public / filename
        require(Path(filename).name == filename and path.is_file() and sha(path) == digest, "FINAL_PLOT_QA_ARTIFACT_SHA_CHANGED")
        guards[str(path.resolve())] = digest
    require(visual_qa.get("public_artifact_sha256", {}).get("PUBLIC_SUMMARY.json") == summary_sha
            and visual_qa.get("public_artifact_sha256", {}).get("ARRAY_REPLAY_AUTHENTICATION.json") == authentication_sha,
            "FINAL_PLOT_QA_SOURCE_BINDINGS_REQUIRED")
    for filename, digest in visual_qa.get("public_figure_sha256", {}).items():
        path = visual_public / "figures" / filename
        require(Path(filename).name == filename and path.is_file() and sha(path) == digest, "FINAL_FIGURE_QA_SHA_CHANGED")
        guards[str(path.resolve())] = digest
    require(len(visual_qa.get("public_figure_sha256", {})) == 51, "FINAL51_FIGURE_EXPORTS_REQUIRED")
    final_required_files(visual_public, [name for name in VISUAL_PUBLIC_FILES if name != "EXISTING_VALIDATED_FINDINGS_ZH.md"], guards)

    lock, lock_sha = final_snapshot(snapshots, "report/" + MERGED_STAGE + "/EXPERIMENT_LOCK.json", guards)
    seal, seal_sha = final_snapshot(snapshots, "results/" + MERGED_STAGE + "/ALL_SOURCE_SELECTIONS_SEALED.json", guards)
    own_locks = {stage: final_snapshot(snapshots, "report/" + stage + "/EXPERIMENT_LOCK.json", guards)[1]
                 for stage in (SOURCE_STAGE, TIME_STAGE)}
    require(lock.get("status") == "MERGED_90_V1_30_TIME_V2_LOCKED"
            and lock.get("v1_lock_sha256") == own_locks[SOURCE_STAGE] and lock.get("time_v2_lock_sha256") == own_locks[TIME_STAGE],
            "FINAL_REGISTERED_MERGED_LOCK_REQUIRED")
    require(seal.get("status") == "ALL_90_V1_30_TIME_V2_SOURCE_SELECTED" and seal.get("target_scored") is False
            and seal.get("new_optimizer_updates") == 0 and seal.get("merged_matrix_lock_sha256") == lock_sha
            and seal.get("v1_lock_sha256") == own_locks[SOURCE_STAGE] and seal.get("time_v2_lock_sha256") == own_locks[TIME_STAGE]
            and (seal.get("source_units"), seal.get("source_v1_units"), seal.get("source_time_v2_units")) == (120, 90, 30),
            "FINAL_ALL120_SOURCE_SELECTIONS_AND_REPLAYS_NOT_SEALED")
    registrations = lock.get("registrations", [])
    expected = {(arm, fold, seed) for arm in SOURCE_ARMS for fold in FOLDS for seed in SEEDS}
    require(len(registrations) == 120 and {(item["unit"]["arm"], item["unit"]["fold"], item["unit"]["seed"]) for item in registrations} == expected,
            "FINAL_REGISTERED120_COORDINATES_CHANGED")
    require(set(seal.get("units", {})) == {item["unit"]["name"] for item in registrations}, "FINAL_SOURCE_SEAL_UNITS_CHANGED")
    array_index = {}
    for row in authentication["arrays"]:
        key = (row.get("model"), row.get("fold"), row.get("seed"))
        require(key not in array_index and key[1] in FOLDS and key[2] in SEEDS
                and row.get("maximum_native_metric_difference", float("inf")) <= 1e-8
                and row.get("support_signature") == authentication.get("label_mask_scaler_support_by_fold", {}).get(key[1]),
                "FINAL_ARRAY_REPLAY_SUPPORT_OR_METRICS_CHANGED")
        array_index[key] = row
    target_receipts = {}
    logical_updates = 0
    for registration in registrations:
        unit, stage = registration["unit"], registration["execution_stage"]
        name = unit["arm"].replace("-", "_") + "__outer_" + unit["fold"] + "__seed_" + str(unit["seed"])
        require(unit["name"] == name and stage == (TIME_STAGE if unit["arm"] == "TimeMixerPP-VIQ" else SOURCE_STAGE),
                "FINAL_SOURCE_STAGE_OR_UNIT_NAME_CHANGED")
        fit, fit_sha = final_snapshot(snapshots, "results/" + stage + "/fits/" + name + ".json", guards)
        replay, replay_sha = final_snapshot(snapshots, "results/" + stage + "/source_replay_receipts/" + name + ".json", guards)
        target, target_sha = final_snapshot(snapshots, "results/" + stage + "/evaluation_receipts/" + name + ".json", guards)
        row = seal["units"][name]
        require(fit.get("status") == "COMPLETE" and fit.get("unit") == unit and fit.get("source_only") is True
                and fit.get("target_scored") is False and fit.get("selected_update", 0) > 0
                and fit.get("update0_eligible") is False and fit.get("global_denominator_preserved") is True
                and fit.get("lock_sha256") == own_locks[stage] and row.get("fit_receipt_sha256") == fit_sha,
                "FINAL_SOURCE_FIT_INCOMPLETE_OR_CHANGED")
        updates = fit.get("successful_updates", 0)
        require(2500 <= updates <= 4000 and updates % 100 == 0
                and 0 < fit["selected_update"] <= updates and fit["selected_update"] % 100 == 0
                and fit.get("validations_completed") == updates // 100,
                "FINAL_REGISTERED_TRAINING_AND_VALIDATION_BUDGET_INCOMPLETE")
        logical_updates += updates
        require(replay.get("status") == "COMPLETE_SOURCE_ONLY" and replay.get("unit") == unit
                and replay.get("target_scored") is False and replay.get("target_used_for_selection") is False
                and replay.get("new_optimizer_updates") == 0 and replay.get("independent_checks", 0) > 0
                and replay.get("validation_candidates_replayed") == fit.get("validations_completed")
                and replay.get("logical_step_ledger", {}).get("logical_updates") == updates
                and replay.get("maximum_restored_all_prediction_encoded_difference", float("inf")) <= 1e-10
                and replay.get("fit_receipt_sha256") == fit_sha and row.get("source_replay_receipt_sha256") == replay_sha,
                "FINAL_SOURCE_REPLAY_INCOMPLETE_OR_CHANGED")
        require(target.get("status") == "COMPLETE" and target.get("unit") == unit and target.get("target_scored") is True
                and target.get("target_used_for_selection") is False and target.get("new_optimizer_updates") == 0
                and target.get("execution_stage") == stage and target.get("source_selection_seal_sha256") == seal_sha
                and target.get("merged_source_matrix_lock_sha256") == lock_sha
                and target.get("merged_evaluation_adapter_sha256") == seal.get("merged_evaluator_sha256")
                and target.get("fit_receipt_sha256") == fit_sha, "FINAL_NEW120_TARGET_RECEIPTS_INCOMPLETE_OR_CHANGED")
        for key in ("selected_checkpoint_sha256", "selected_model_state_sha256"):
            require(isinstance(row.get(key), str) and len(row[key]) == 64
                    and row[key] == replay.get(key) == target.get(key), "FINAL_SOURCE_TARGET_SELECTED_MODEL_CHANGED")
        require(fit.get("selected_checkpoint_sha256") == target["selected_checkpoint_sha256"]
                and fit.get("initial_state_sha256") == target.get("initial_state_sha256")
                and replay.get("evaluator_sha256") == target.get("evaluator_sha256") == row.get("source_evaluator_sha256")
                and replay.get("outputs", {}).get("source", {}).get("archive_sha256")
                    == target.get("outputs", {}).get("source", {}).get("archive_sha256") == row.get("source_archive_sha256"),
                "FINAL_TARGET_CHECKPOINT_OR_SEALED_SOURCE_CHANGED")
        if stage == TIME_STAGE:
            require(isinstance(row.get("source_execution_adapter_sha256"), str)
                    and row["source_execution_adapter_sha256"] == replay.get("execution_adapter_sha256") == target.get("execution_adapter_sha256"),
                    "FINAL_TIME_V2_EXECUTION_IDENTITY_CHANGED")
        key = (unit["arm"], unit["fold"], unit["seed"])
        require(key in array_index and array_index[key].get("receipt_sha256") == target_sha
                and array_index[key].get("archive_sha256") == target.get("outputs", {}).get("target", {}).get("archive_sha256"),
                "FINAL_NEW_TARGET_RECEIPT_ARRAY_BINDING_CHANGED")
        target_receipts[name] = target_sha

    samba, samba_sha = final_snapshot(snapshots, "results/" + SAMBA_STAGE + "/MATRIX_METADATA.json", guards)
    samba_included = authentication["units"] == 390
    require(samba.get("source_units_complete", 0) <= 30 and samba.get("target_units_complete", 0) <= 30,
            "FINAL_SAMBA_COUNTS_INVALID")
    if samba_included:
        require(samba.get("status") == "COMPLETE" and samba.get("eligible_for_main_table") is True
                and samba.get("source_units_complete") == samba.get("target_units_complete") == 30 and not samba.get("failures"),
                "FINAL_SAMBA_UNIFORM30_COMPLETION_REQUIRED")
        samba_lock, samba_lock_sha = final_snapshot(snapshots, "results/" + SAMBA_STAGE + "/EXECUTION_LOCK.json", guards)
        source_seal, samba_seal_sha = final_snapshot(snapshots, "results/" + SAMBA_STAGE + "/ALL_SOURCE_SELECTIONS_SEALED.json", guards)
        adapter, adapter_sha = final_snapshot(snapshots, "results/" + SAMBA_STAGE + "/MERGED_TARGET_GATE_ADAPTER.json", guards)
        require(source_seal.get("status") == "ALL_30_SOURCE_FP64_EVALUATIONS_SEALED" and source_seal.get("target_scored") is False
                and source_seal.get("execution_lock_sha256") == samba_lock_sha and len(source_seal.get("units", {})) == 30,
                "FINAL_SAMBA30_SOURCE_SEAL_REQUIRED")
        require(samba_lock.get("status") == "FP64_SOURCE_EXECUTION_LOCKED" and len(samba_lock.get("selected_models", {})) == 30
                and adapter.get("status") == "MERGED_SOURCE_GATE_ADAPTER_LOCKED"
                and adapter.get("original_FP64_execution_lock_sha256") == samba_lock_sha
                and adapter.get("original_samba30_source_seal_sha256") == samba_seal_sha
                and adapter.get("merged_matrix_lock_sha256") == lock_sha,
                "FINAL_SAMBA_UNIFORM_RULE_AND_GATE_ADAPTER_REQUIRED")
        samba_names = {"SambaMixer_VIQ__outer_" + fold + "__seed_" + str(seed) for fold in FOLDS for seed in SEEDS}
        require(set(samba_lock["selected_models"]) == set(source_seal["units"]) == samba_names
                and set(samba.get("units", {}).get("target", {})) == samba_names,
                "FINAL_SAMBA_THREE_SEED_WEIGHT_IDENTITIES_REQUIRED")
        for fold in FOLDS:
            for seed in SEEDS:
                name = "SambaMixer_VIQ__outer_" + fold + "__seed_" + str(seed)
                target, digest = final_snapshot(snapshots, "results/" + SAMBA_STAGE + "/target_receipts/" + name + ".json", guards)
                selected = samba_lock["selected_models"].get(name, {})
                require(target.get("status") == "TARGET_COMPLETE" and target.get("all_registered_outputs_finite") is True
                        and isinstance(selected.get("selected_checkpoint_sha256"), str)
                        and re.fullmatch(r"[0-9a-f]{64}", selected["selected_checkpoint_sha256"]) is not None
                        and target.get("unit", {}).get("arm") == "SambaMixer-VIQ"
                        and target["unit"].get("fold") == fold and target["unit"].get("seed") == seed
                        and target.get("target_scored") is True and target.get("target_used_for_selection") is False
                        and target.get("new_optimizer_updates") == target.get("new_training_jobs") == 0
                        and target.get("original_checkpoints_reselected") is False
                        and target.get("model_state_unchanged") is True and target.get("selected_file_unchanged") is True
                        and target.get("rng_unchanged") is True and target.get("encoded_conversion_count") == 1
                        and target.get("compute_dtype") == "FP64" and target.get("native_public_output_dtype") == "FP32"
                        and target.get("execution_lock_sha256") == samba_lock_sha and target.get("rule_sha256") == samba_lock.get("rule_sha256")
                        and target.get("selected_checkpoint_sha256") == selected.get("selected_checkpoint_sha256")
                            == source_seal["units"].get(name, {}).get("selected_checkpoint_sha256")
                        and target.get("original_fit_receipt_sha256") == selected.get("fit_receipt_sha256")
                        and target.get("merged_target_gate_adapter_sha256") == adapter_sha
                        and target.get("merged_target_launcher_sha256") == adapter.get("adapter_sha256")
                        and target.get("worker_code_sha256") == samba_lock.get("worker_code_sha256")
                        and target.get("target_release_seals", {}).get("adapted120_source_seal_sha256") == seal_sha
                        and target.get("target_release_seals", {}).get("samba30_source_seal_sha256") == samba_seal_sha,
                        "FINAL_SAMBA30_UNIFORM_FINITE_RECEIPTS_REQUIRED")
                key = ("SambaMixer-VIQ", fold, seed)
                require(key in array_index and array_index[key].get("receipt_sha256") == digest
                        and array_index[key].get("archive_sha256") == target.get("archive_sha256")
                        and samba.get("units", {}).get("target", {}).get(name, {}).get("receipt_sha256") == digest,
                        "FINAL_SAMBA_TARGET_ARRAY_BINDING_CHANGED")
    else:
        require(samba.get("status") == "FAILED" and samba.get("eligible_for_main_table") is False
                and any(row.get("numerical_nonfinite") is True for row in samba.get("failures", []))
                and any(row.get("model") == "SambaMixer-VIQ" for row in summary.get("excluded_candidates", [])),
                "FINAL360_REQUIRES_EXPLICIT_UNIFORM_SAMBA_NUMERICAL_FAILURE")
    models = set(FINAL_HISTORICAL_MODELS) | set(SOURCE_ARMS) | ({"SambaMixer-VIQ"} if samba_included else set())
    require(set(array_index) == {(model, fold, seed) for model in models for fold in FOLDS for seed in SEEDS},
            "FINAL_MODEL_POOL_OR_THREE_SEED_COVERAGE_CHANGED")
    ranking = summary.get("ranking", [])
    ranked = sorted(ranking, key=lambda row: row["rank"])
    require({row["model"] for row in ranked} == models - {"SR-111"}
            and [row["rank"] for row in ranked] == list(range(1, len(models)))
            and summary.get("figure_models") == ["SR-111"] + [row["model"] for row in ranked[:5]]
            and all(row.get("selected_for_figures") is (index < 5) for index, row in enumerate(ranked)),
            "FINAL_FIXED_TOP5_RULE_CHANGED")
    require(all(row.get("window") == "full" and row.get("complete_ten_domains") is True
                and isinstance(row.get("MAPE"), (int, float)) and math.isfinite(row["MAPE"]) for row in ranked)
            and [row["model"] for row in ranked] == [row["model"] for row in sorted(ranking, key=lambda row: (row["MAPE"], row["model"]))],
            "FINAL_TOP5_MUST_USE_TEN_DOMAIN_EQUAL_FULL_MAPE")

    cost, cost_sha = final_read(execution_public / "EXECUTION_COST_SUMMARY.json", guards)
    training = cost.get("current_source_training", {})
    require(cost.get("status") == "READ_ONLY_JSON_EXECUTION_ACCOUNTING_SNAPSHOT"
            and cost.get("audit_code_sha256") == sha(TASK / "execution_audit/audit.py")
            and cost.get("archive_coverage_code_sha256") == sha(TASK / "execution_audit/archive_coverage.py")
            and cost.get("registration_lock_sha256") == own_locks
            and all(training.get(field) == 120 for field in ("registered_units", "completed_fits", "source_evaluations_complete", "target_evaluations_complete"))
            and training.get("source_score_pairs", {}).get("complete_pairs") == 120,
            "FINAL_COMPLETE120_EXECUTION_ACCOUNTING_REQUIRED")
    for field in ("logical_successful_updates", "known_physical_successful_updates", "uncertain_optimizer_steps"):
        require(training.get(field, {}).get("coverage_units") == 120 and training[field].get("unknown_units") == 0,
                "FINAL_EXECUTION_ACCOUNTING_COVERAGE_INCOMPLETE")
    require(training["logical_successful_updates"].get("known_sum") == logical_updates
            and training["known_physical_successful_updates"].get("known_sum", -1) >= logical_updates,
            "FINAL_EXECUTION_UPDATE_TOTAL_DIFFERS_FROM120_FITS")
    require(cost.get("source_debug_summary", {}).get("known_successful_discarded_updates") == 5
            and cost["source_debug_summary"].get("unknown_update_units") == 0,
            "FINAL_DISCARDED_DEBUG_COSTS_REQUIRED")
    interrupted = cost.get("interrupted_TimeV1", {})
    require(interrupted.get("status") == "FINAL_ARCHIVE_COUNTS_AVAILABLE" and interrupted.get("proof_available") is True
            and interrupted.get("completed_steps") is not None and interrupted.get("pending_steps") is not None
            and interrupted.get("separately_preserved_checkpoint_files", 0) > 0
            and interrupted.get("checkpoint_current_size_matches") == interrupted["separately_preserved_checkpoint_files"],
            "FINAL_INTERRUPTED_TIME_V1_ARCHIVE_COSTS_REQUIRED")
    require(cost.get("archive_coverage", {}).get("status") == "COMPLETE_METADATA_AND_SIZE_COVERAGE"
            and cost["archive_coverage"].get("registered_units") == 120
            and cost.get("samba", {}).get("source_complete") == samba.get("source_units_complete")
            and cost["samba"].get("target_complete") == samba.get("target_units_complete"),
            "FINAL_ARCHIVE_AND_SAMBA_COSTS_INCOMPLETE")

    budget, budget_sha = final_read(budget_public / "BUDGET_COMPARISON_PROTOCOL.json", guards)
    require(budget.get("status") == "PASS_MATCHED_AGGREGATE_BUDGET_COMPARISON" and budget.get("self_comparison") is False
            and budget.get("no_better_of_old_new_selection") is True and budget.get("arms") == list(("CPMLP-VIQ", "S-Mamba-VIQ", "PatchTST-VIQ", "TimeMixerPP-VIQ"))
            and budget.get("seeds") == list(SEEDS) and budget.get("windows") == list(FINAL_WINDOWS),
            "FINAL_REAL_BUDGET_COMPARISON_REQUIRED")
    for filename, digest in budget.get("input_csv_sha256", {}).get("new", {}).items():
        require(Path(filename).name == filename and sha(visual_public / filename) == digest, "FINAL_BUDGET_NEW_AGGREGATE_BINDING_CHANGED")
    require(len(budget.get("input_csv_sha256", {}).get("new", {})) == 4, "FINAL_BUDGET_FOUR_INPUT_TABLES_REQUIRED")
    final_required_files(budget_public, FINAL_BUDGET_FILES, guards)
    strata = visual_public / "metadata_strata"
    final_required_files(strata, FINAL_STRATA_FILES, guards)
    strata_protocol, _ = final_read(strata / "METADATA_STRATA_PROTOCOL.json", guards)
    strata_qa, strata_qa_sha = final_read(strata / "METADATA_STRATA_QA.json", guards)
    require(strata_protocol.get("exact_join_cells") == strata_protocol.get("cohort_cells") == 576
            and strata_protocol.get("unmatched_cells") == 0 and strata_protocol.get("minimum_public_cells", 0) >= 2
            and strata_protocol.get("selected_models") == summary["figure_models"]
            and strata_protocol.get("input_sha256", {}).get("summary") == summary_sha
            and strata_qa.get("status") == "PASS_PUBLIC_METADATA_STRATA_INDEPENDENT_QA"
            and strata_qa.get("checks") and all(value is True for value in strata_qa["checks"].values()),
            "FINAL_FRESH_METADATA_STRATA_QA_REQUIRED")
    evidence = dict(status="FINAL_METADATA_GATES_PASSED", included_models=len(models), included_target_units=len(array_index),
        registered_target_units=390, registered_target_matrix_complete=samba_included,
        Samba_uniform_arm_excluded=not samba_included, new_adapted_source_fits=120, new_adapted_source_replays=120,
        new_adapted_logical_successful_updates=logical_updates,
        new_adapted_target_evaluations=120, merged_source_seal_sha256=seal_sha, merged_lock_sha256=lock_sha,
        final_summary_sha256=summary_sha, array_replay_sha256=authentication_sha, final_visual_QA_sha256=visual_qa_sha,
        execution_cost_summary_sha256=cost_sha, budget_comparison_protocol_sha256=budget_sha,
        metadata_strata_QA_sha256=strata_qa_sha, final_research_report_sha256=sha(final_report),
        Samba_matrix_metadata_sha256=samba_sha, target_arrays_opened=False, new_training_jobs=0, new_optimizer_updates=0,
        source_certificate_hash_scope="prepublication scientific artifact bytes; PUBLISH_MANIFEST binds each source hash to published sanitized bytes")
    return evidence, guards


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def payload_sha(payload):
    return hashlib.sha256(payload).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def safe_false_flag(key, value):
    """Preserve negative privacy assertions before matching sensitive keys."""
    return value is False and (str(key).lower().endswith("_published")
                              or str(key).lower().endswith("_read")
                              or str(key).lower().endswith("_opened"))


def source_scan_text(payload, name):
    """Accept only synthetic literals in an exact, authenticated test source."""
    text = payload.decode("utf-8-sig")
    if GENERIC_PRIVACY_REGEX_SOURCE_SHA256.get(name) == payload_sha(payload):
        generic_alternatives = "/" + "home/" + "|/" + "data1/"
        text = text.replace(generic_alternatives, "[DECLARED_GENERIC_PRIVACY_REGEX]")
    if payload_sha(payload) in SYNTHETIC_TEST_SOURCE_SHA256.get(name, ()):
        text = CELL_FILE.sub(lambda match: "[DECLARED_SYNTHETIC_FIXTURE]"
                            if match.group() in SYNTHETIC_TEST_FILENAMES else match.group(), text)
    return text


def sanitize_text(value, removed):
    for pattern, replacement, label in ((PRIVATE_PATH, "[PRIVATE_PATH_REDACTED]", "private_path"),
                                         (IP_ADDRESS, "[HOST_REDACTED]", "host_address"),
                                         (CELL_FILE, "[INDIVIDUAL_ID_REDACTED]", "individual_filename"),
                                         (CREDENTIAL, "[CREDENTIAL_REDACTED]", "protected_token")):
        value, count = pattern.subn(replacement, value)
        removed[label] += count
    return value


def clean_json(value, removed, key=""):
    if isinstance(value, dict):
        result = {}
        for child_key, child in value.items():
            lowered = str(child_key).lower()
            if safe_false_flag(child_key, child):
                result[child_key] = False
                continue
            if lowered == "per_cell_pickle_value_read" and isinstance(child, bool):
                result[child_key] = child
                continue
            if lowered == "per_cell_metrics" and isinstance(child, list) and all(
                    isinstance(item, str) and re.fullmatch(r"[A-Za-z0-9_%]+", item) for item in child):
                result[child_key] = child
                continue
            if (lowered in PRIVATE_KEYS or lowered.endswith("_pid") or SECRET_KEY.search(lowered) or INDIVIDUAL_KEY.search(lowered)
                    or HEX_KEY.fullmatch(str(child_key)) or PRIVATE_PATH.search(str(child_key))):
                removed["private_field"] += 1
                continue
            if lowered in ("cells", "batteries", "samples") and isinstance(child, (dict, list)):
                removed["individual_collection"] += 1
                continue
            if any(word in lowered for word in ("label", "mask", "prediction")) and isinstance(child, list):
                removed["observation_array"] += 1
                continue
            result[child_key] = clean_json(child, removed, lowered)
        return result
    if isinstance(value, list):
        if len(value) > 16 and value and all(isinstance(item, (int, float, bool)) for item in value) and key not in NUMERIC_GRIDS:
            removed["numeric_array"] += 1
            return {"withheld_numeric_array_length": len(value)}
        return [clean_json(item, removed, key) for item in value]
    if isinstance(value, str):
        return sanitize_text(value, removed)
    if isinstance(value, float) and not math.isfinite(value):
        removed["nonfinite_json_scalar"] += 1
        return None
    return value


def clean_public_json(value, removed, filename):
    """Retain explicitly supported domain means without exposing cell rows."""
    if filename != "DOMAIN_MEAN_TRAJECTORY_DATA.json":
        return clean_json(value, removed)
    require(value.get("status") == "EXISTING_VALIDATED_DOMAIN_TRAJECTORIES"
            and value.get("minimum_public_cells", 0) >= 2, "PUBLIC_DOMAIN_CURVE_SUPPORT_RULE_REQUIRED")
    minimum = value["minimum_public_cells"]
    domains, public_domains = set(), []
    models = value["models"]
    require(isinstance(models, list) and len(models) == len(set(models)) == 6 and "SR-111" in models
            and all(isinstance(name, str) for name in models) and value.get("seeds") == list(SEEDS),
            "PUBLIC_SIX_MODEL_THREE_SEED_DOMAIN_CURVES_REQUIRED")
    selected = value.get("selected_arrays", [])
    require(len(selected) == 180 and {(row["model"], row["fold"], row["seed"]) for row in selected}
            == {(model, domain, seed) for model in models for domain in FOLDS for seed in SEEDS}
            and all(re.fullmatch(r"[0-9a-f]{64}", row["archive_sha256"]) for row in selected),
            "PUBLIC_DOMAIN_CURVE180_SELECTED_ARRAY_IDENTITIES_REQUIRED")
    for row in value["domain_arrays"]:
        require(row["domain"] in FOLDS and row["domain"] not in domains, "PUBLIC_DOMAIN_CURVE_IDENTITY_CHANGED")
        domains.add(row["domain"])
        records, counts, observed = row["records"], row["n_cells"], row["observed_mean"]
        require(len(records) == len(counts) == len(observed) and bool(records)
                and records == list(range(101, records[-1] + 1))
                and all(isinstance(record, int) and 101 <= record <= 5000 for record in records)
                and all(isinstance(count, int) and 0 <= count <= 576 for count in counts)
                and set(row["models"]) == set(models), "PUBLIC_DOMAIN_CURVE_GRID_OR_SUPPORT_CHANGED")
        series = [observed]
        public_models = {}
        for model in models:
            source = row["models"][model]
            require(set(source) == {"mean", "seed_min", "seed_max"}, "PUBLIC_DOMAIN_CURVE_FIELDS_CHANGED")
            require(all(len(source[key]) == len(records) for key in source), "PUBLIC_DOMAIN_CURVE_LENGTH_CHANGED")
            series.extend(source[key] for key in ("mean", "seed_min", "seed_max"))
            public_models[model] = source
        for index, count in enumerate(counts):
            scalars = [values[index] for values in series]
            require(all(item is None or isinstance(item, (int, float)) and math.isfinite(item) for item in scalars),
                    "PUBLIC_DOMAIN_CURVE_NONFINITE_VALUE")
            require(count >= minimum or all(item is None for item in scalars), "SINGLE_CELL_DOMAIN_CURVE_VALUE_FORBIDDEN")
        public_domains.append(dict(domain=row["domain"], records=records, n_cells=counts,
                                   observed_mean=observed, models=public_models))
    require(domains == set(FOLDS), "PUBLIC_DOMAIN_CURVES_REQUIRE_TEN_DOMAINS")
    output = clean_json({key: item for key, item in value.items() if key != "domain_arrays"}, removed)
    output["domain_arrays"] = public_domains
    return output


def privacy_scan(path):
    """Check a public artifact without opening any private scientific input."""
    suffix = path.suffix.lower()
    require(suffix in (".py", ".json", ".csv", ".md", ".svg", ".png", ".pdf")
            or path.name == ".gitattributes", "UNREGISTERED_PUBLIC_FILE_TYPE")
    payload = path.read_bytes()
    if path.name == ".gitattributes":
        require(payload == b"* -text\n", "PUBLIC_TASK_BYTE_PRESERVATION_ATTRIBUTES_REQUIRED")
    if suffix == ".pdf":
        from pypdf import PdfReader
        document = PdfReader(io.BytesIO(payload))
        require(not document.attachments, "PUBLIC_PDF_EMBEDDED_ATTACHMENTS_FORBIDDEN")
        text = str(document.metadata) + "\n" + "\n".join(page.extract_text() or "" for page in document.pages)
    elif suffix == ".png":
        from PIL import Image
        with Image.open(io.BytesIO(payload)) as picture:
            text = "\n".join(str(value) for value in picture.info.values() if isinstance(value, (str, int, float)))
    elif suffix == ".py":
        text = source_scan_text(payload, path.name)
    else:
        text = payload.decode("utf-8", errors="ignore")
    for label, pattern in (("private_path", PRIVATE_PATH), ("host_address", IP_ADDRESS),
                           ("individual_filename", CELL_FILE), ("credential", CREDENTIAL)):
        require(not pattern.search(text), "PUBLIC_PRIVACY_" + label.upper() + "_" + path.name)
    if suffix == ".json":
        original = read(path)
        again = clean_public_json(original, Counter(), path.name)
        require(again == original, "PUBLIC_JSON_CONTAINS_PRIVATE_FIELDS_" + path.name)
    if suffix == ".csv":
        headers = next(csv.reader(io.StringIO(text.lstrip("\ufeff"))), [])
        require(not (set(name.lower() for name in headers) & PRIVATE_KEYS), "PUBLIC_CSV_INDIVIDUAL_COLUMNS")
    return dict(status="PASS", sha256=payload_sha(payload), bytes=len(payload))


class Delivery:
    def __init__(self, output):
        self.output = output.resolve()
        require(self.output.is_relative_to(HERE), "REVIEW_OUTPUT_MUST_STAY_IN_PUBLICATION_DIRECTORY")
        require(not self.output.exists(), "FRESH_REVIEW_DIRECTORY_REQUIRED")
        self.output.mkdir(parents=True)
        self.files, self.removed, self.issues = {}, Counter(), []

    def write(self, relative, payload, origin, original_sha=None, exact=False):
        path = (self.output / relative).resolve()
        require(path.is_relative_to(self.output), "PUBLIC_REVIEW_PATH_ESCAPE")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        self.files[relative] = dict(sha256=payload_sha(payload), bytes=len(payload), origin=origin,
                                    source_sha256=original_sha, exact_source_bytes=exact)

    def json(self, relative, value, origin, original_sha=None):
        cleaned = clean_public_json(value, self.removed, Path(relative).name)
        payload = (json.dumps(cleaned, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
        self.write(relative, payload, origin, original_sha)

    def copy(self, path, relative, origin):
        payload = path.read_bytes()
        if path.suffix == ".py":
            # Keep executed code identity exact. Withhold a source containing a
            # private literal and explain the omission instead of rewriting it.
            temporary = Counter()
            text = source_scan_text(payload, path.name)
            require(sanitize_text(text, temporary) == text,
                    "PUBLIC_SOURCE_CONTAINS_PRIVATE_LITERAL_" + path.name)
            self.write(relative, payload, origin, payload_sha(payload), exact=True)
        elif path.suffix == ".json":
            value = read(path)
            if path.name == "SOURCE_HISTORY_SUMMARY.json":
                value = dict(value, units=[{key: child for key, child in unit.items() if key != "curve"}
                                          for unit in value.get("units", [])])
            self.json(relative, value, origin, payload_sha(payload))
        elif path.suffix == ".csv":
            text = payload.decode("utf-8-sig")
            reader = csv.DictReader(io.StringIO(text))
            require(not (set(name.lower() for name in (reader.fieldnames or [])) & PRIVATE_KEYS),
                    "PUBLIC_CSV_INDIVIDUAL_COLUMNS_" + path.name)
            self.write(relative, sanitize_text(text, self.removed).encode(), origin, payload_sha(payload))
        elif path.suffix == ".md":
            text = payload.decode("utf-8-sig")
            if path.name == "BASELINE_ARTIFACT_INVENTORY.md":
                text = ("当前文件记录初次工件定位时的状态。随后恢复的工件及数组复算以本目录的公开进度和visualization认证为准，原文中的待恢复状态保留其历史含义。\n\n" + text)
            self.write(relative, sanitize_text(text, self.removed).encode(), origin, payload_sha(payload))
        else:
            self.write(relative, payload, origin, payload_sha(payload), exact=True)


def add_if_present(delivery, path, relative, origin):
    if path.is_file():
        try:
            delivery.copy(path, relative, origin)
        except (ValueError, OSError) as error:
            delivery.issues.append({"file": relative, "issue": str(error)})


def public_unit(value, stage):
    unit = value.get("unit", {})
    arms = {SOURCE_STAGE: SOURCE_ARMS, TIME_STAGE: ("TimeMixerPP-VIQ",), MERGED_STAGE: SOURCE_ARMS,
            SAMBA_STAGE: ("SambaMixer-VIQ",)}[stage]
    return unit.get("arm") in arms and unit.get("fold") in FOLDS and unit.get("seed") in SEEDS


def snapshot_files(delivery, snapshot, index, observed):
    for filename in OPERATIONAL_FILES:
        add_if_present(delivery, snapshot / "operational" / filename, "results/operational/" + filename,
                       "snapshot_" + str(index) + "/operational/" + filename)
    for stage in STAGES:
        for section in ("configs", "report", "results"):
            root = snapshot / section / stage
            if not root.is_dir():
                continue
            for path in sorted(root.rglob("*.json")):
                relative = path.relative_to(root)
                accepted = (len(relative.parts) == 1 and path.name in SNAPSHOT_ROOT_FILES
                            or len(relative.parts) == 2 and relative.parts[0] in SNAPSHOT_FOLDERS)
                if not accepted:
                    continue
                try:
                    value = read(path)
                    folder = relative.parts[0] if len(relative.parts) > 1 else None
                    if folder in ("fits", "source_replay_receipts", "evaluation_receipts", "source_receipts", "target_receipts"):
                        require(public_unit(value, stage) and value["unit"]["name"] == path.stem,
                                "UNREGISTERED_UNIT_RECEIPT")
                        observed[(stage, folder, path.stem)] = value
                    destination = (("report/" + stage + "/configs/") if section == "configs" else (section + "/" + stage + "/"))
                    delivery.json(destination + relative.as_posix(), value,
                                  "snapshot_" + str(index) + "/" + section + "/" + stage + "/" + relative.as_posix(), sha(path))
                except (ValueError, OSError) as error:
                    delivery.issues.append({"file": section + "/" + stage + "/" + relative.as_posix(), "issue": str(error)})
    for package, names in (("viq10lodo_source_adaptation", SOURCE_FILES), ("viq10lodo_time_batched_v2", TIME_FILES),
                           ("viq10lodo_merged_adaptation", MERGED_FILES)):
        for filename in names:
            relative = "scripts/" + package + "/" + filename
            add_if_present(delivery, snapshot / relative, "code/" + relative,
                           "snapshot_" + str(index) + "/" + relative)


def build(output, snapshots=(), visual_public=None, final=False, execution_public=None, budget_public=None, final_report=None):
    final_evidence, final_guards = None, {}
    if final:
        execution_public = execution_public or TASK / "execution_audit/final/public"
        budget_public = budget_public or TASK / "visualization/source_adaptation_budget_comparison"
        final_report = final_report or TASK / "reports/FINAL_RESEARCH_REPORT_ZH.md"
        final_evidence, final_guards = final_validation(snapshots, visual_public, execution_public, budget_public, final_report)
    delivery = Delivery(output)
    delivery.write(".gitattributes", b"* -text\n", "publisher_generated_byte_preservation")
    field_rows = list(csv.DictReader(io.StringIO((TASK / "metadata/FIELD_SOURCE_MISSINGNESS.csv").read_text(encoding="utf-8-sig"))))
    require(len(field_rows) == 130, "REGISTERED_METADATA_FIELD_MATRIX_MUST_HAVE_130_ROWS")
    for filename in SOURCE_FILES:
        add_if_present(delivery, TASK / "scripts/viq10lodo_source_adaptation" / filename,
                       "code/scripts/viq10lodo_source_adaptation/" + filename, "local_source_adaptation/" + filename)
    for filename in TIME_FILES:
        add_if_present(delivery, TASK / "scripts/viq10lodo_time_batched_v2" / filename,
                       "code/scripts/viq10lodo_time_batched_v2/" + filename, "local_time_batched_v2/" + filename)
    for filename in MERGED_FILES:
        add_if_present(delivery, TASK / "scripts/viq10lodo_merged_adaptation" / filename,
                       "code/scripts/viq10lodo_merged_adaptation/" + filename, "local_merged_adaptation/" + filename)
    for filename in EXECUTION_FILES:
        add_if_present(delivery, TASK / "private/runtime" / filename,
                       "code/execution/" + filename, "local_execution/" + filename)
    for filename in SAMBA_FILES:
        add_if_present(delivery, TASK / "samba_numeric" / filename, "code/samba_numeric/" + filename, "local_samba_numeric/" + filename)
    for filename in METADATA_FILES:
        target = ("code/metadata/" if filename.endswith(".py") else "metadata/") + filename
        add_if_present(delivery, TASK / "metadata" / filename, target, "local_metadata/" + filename)
    for filename in AUDIT_FILES:
        target = ("code/source_adaptation_audit/" if filename.endswith(".py") else "report/source_adaptation_audit/") + filename
        add_if_present(delivery, TASK / "source_adaptation_audit" / filename,
                       target, "local_source_audit/" + filename)
    for filename in ("SOURCE_REPAIR_INDEPENDENT_REVIEW.json", "SOURCE_REPAIR_INDEPENDENT_REVIEW.md"):
        add_if_present(delivery, TASK / "reports" / filename, "report/" + filename, "local_independent_review/" + filename)
    if final:
        for filename in FINAL_EXECUTION_FILES:
            destination = ("code/execution_audit/" if filename.endswith(".py") else "report/execution_audit/") + filename
            add_if_present(delivery, TASK / "execution_audit" / filename, destination, "final_execution_audit/" + filename)
        add_if_present(delivery, Path(execution_public) / "EXECUTION_COST_SUMMARY.json",
                       "results/execution_audit/EXECUTION_COST_SUMMARY.json", "final_execution_cost_summary")
        for filename in FINAL_BUDGET_FILES:
            add_if_present(delivery, Path(budget_public) / filename,
                           "results/source_adaptation_budget_comparison/" + filename, "final_budget_comparison/" + filename)
        for filename in FINAL_STRATA_FILES:
            add_if_present(delivery, Path(visual_public) / "metadata_strata" / filename,
                           "results/final_visualization/metadata_strata/" + filename, "final_metadata_strata/" + filename)
        for filename in FINAL_VISUAL_DOCS:
            add_if_present(delivery, TASK / "visualization" / filename,
                           "report/visualization/" + filename, "final_visualization_protocol/" + filename)
        add_if_present(delivery, Path(final_report), "report/FINAL_RESEARCH_REPORT_ZH.md", "final_completed_research_report")
        add_if_present(delivery, TASK / "reports/TRAJECTORY_MAE_SUBSET_ACCEPTANCE.json",
                       "report/visualization/TRAJECTORY_MAE_SUBSET_ACCEPTANCE.json", "final_trajectory_MAE_subset_regression")
    for path in sorted((TASK / "visualization").glob("*.py")):
        add_if_present(delivery, path, "code/visualization/" + path.name, "local_visualization/" + path.name)
    for filename in VISUAL_JSON + ("README_ZH.md",):
        add_if_present(delivery, TASK / "visualization" / filename, "report/visualization/" + filename,
                       "local_visualization/" + filename)
    draft = TASK / "visualization/draft_existing_aggregates"
    for filename in ("DRAFT_PUBLIC_SUMMARY.json", "DRAFT_ALL_CANDIDATE_RANKING.csv"):
        add_if_present(delivery, draft / filename, "results/historical_draft/" + filename, "historical_draft/" + filename)
    for name in FIGURES:
        for suffix in ("png", "svg", "pdf"):
            add_if_present(delivery, draft / (name + "." + suffix), "figures/historical_draft/" + name + "." + suffix,
                           "historical_draft/" + name + "." + suffix)
    if visual_public is not None:
        for filename in VISUAL_PUBLIC_FILES:
            visual_destination = "results/final_visualization/" if final else "results/visualization/"
            visual_origin = "final_validated_visualization/" if final else "historical_validated_visualization/"
            add_if_present(delivery, visual_public / filename, visual_destination + filename, visual_origin + filename)
        for name in FIGURES:
            for suffix in ("png", "svg", "pdf"):
                add_if_present(delivery, visual_public / "figures" / (name + "." + suffix),
                               ("figures/final/" if final else "figures/") + name + "." + suffix,
                               visual_origin + name + "." + suffix)
    observed = {}
    for index, snapshot in enumerate(snapshots, 1):
        snapshot_files(delivery, snapshot.resolve(), index, observed)
    counts = {}
    for stage in STAGES:
        counts[stage] = {folder: sum(value.get("status") in ("COMPLETE", "COMPLETE_SOURCE_ONLY", "SOURCE_COMPLETE", "TARGET_COMPLETE")
                                    for (s, f, _), value in observed.items() if s == stage and f == folder)
                        for folder in ("fits", "source_replay_receipts", "evaluation_receipts", "source_receipts", "target_receipts")}
    historical_validation = None
    if visual_public is not None and (visual_public / "ARRAY_REPLAY_AUTHENTICATION.json").is_file():
        authentication = read(visual_public / "ARRAY_REPLAY_AUTHENTICATION.json")
        summary = read(visual_public / "PUBLIC_SUMMARY.json")
        require(authentication["status"] == "PASS", "HISTORICAL_ARRAY_AUTHENTICATION_REQUIRED")
        historical_validation = dict(status=authentication["status"], units=authentication["units"],
            authentication_sha256=sha(visual_public / "ARRAY_REPLAY_AUTHENTICATION.json"),
            candidate_scope_status=summary["status"], candidates_finalized=summary["candidates_finalized"],
            new_source_adaptation_results_included=final)
    progress = dict(status="FINAL_RESEARCH_DELIVERY_READY" if final else "REVIEWABLE_STAGE_PUBLICATION", generated_utc=datetime.now(timezone.utc).isoformat(),
                    metadata_domains=10, metadata_field_rows=130, registered_source_adaptation_fits=120,
                    active_V1_registered_fits=90, active_Time_V2_registered_fits=30,
                    retired_Time_V1_attempts_are_main_evaluation_units=False,
                    registered_uniform_FP64_Samba_models=30, downloaded_receipt_counts=counts,
                    runtime_counts_scope="only the explicitly supplied metadata snapshots; absent snapshots are not live progress",
                    sourceper_battery_values_published=False, per_battery_values_published=False,
                    private_arrays_published=False, checkpoints_published=False,
                    private_absolute_paths_published=False, final_research_report_completed=final,
                    historical_draft_is_new_training_result=False, issues=delivery.issues)
    progress["final_array_validation" if final else "historical_array_validation"] = historical_validation
    if final:
        progress["final_gate_evidence"] = final_evidence
    delivery.json("results/PUBLICATION_PROGRESS.json", progress, "publisher_generated")
    source_count = counts[SOURCE_STAGE]
    time_count = counts[TIME_STAGE]
    samba_count = counts[SAMBA_STAGE]
    text = ["# 数据来源与强基线接续研究阶段交付", "", "## 当前工件", "",
            "已完成冻结576块电池的十来源元数据重建及130行字段支持矩阵，保留各字段来源与缺失值。源训练审计覆盖210份真实历史及10,797条epoch记录。", "",
            "源域优化主矩阵为90个V1单元及30个TimeV2单元，共120次。TimeV2训练时按microbatch8共同计算官方FFT周期，评价按单电池执行，原参数与初始化不变。此前TimeV1的四次工程中止尝试单列成本。Samba采用独立登记的统一FP64推理规则复用30个原source-selected模型。", "",
            "| 接收的公开元数据 | 已完成回执数 |", "|---|---:|",
            "| V1 source训练快照 | " + str(source_count["fits"]) + " |",
            "| V1 source独立复算快照 | " + str(source_count["source_replay_receipts"]) + " |",
            "| V1 target评价快照 | " + str(source_count["evaluation_receipts"]) + " |",
            "| TimeV2 source训练 | " + str(time_count["fits"]) + " /30 |",
            "| TimeV2 source独立复算 | " + str(time_count["source_replay_receipts"]) + " /30 |",
            "| TimeV2 target评价 | " + str(time_count["evaluation_receipts"]) + " /30 |",
            "| Samba FP64 source | " + str(samba_count["source_receipts"]) + " /30 |",
            "| Samba FP64 target | " + str(samba_count["target_receipts"]) + " /30 |", "",
            "计数来自本次明确提供的metadata快照。V1快照保留当时登记的单元身份，最终合并门明确筛选90个非TimeV1单元与30个TimeV2单元。GPU实时进度由执行记录另行核实。历史聚合草图保留其原有draft状态，统一训练结果将在完整评分后接入。", "",
            "## 研究边界", "", "输入沿用前100条provided-record的VIQ与point mask。元数据用于解释队列，部署信息预算保持既有定义。", "",
            "已有来源和三种子存在历史研发曝光。Source监督覆盖与无支持query行的边界保留在源域审计。", "",
            "## 文件入口", "", "- 元数据矩阵与来源说明位于metadata。", "- 训练、数值规则和作图代码位于code。",
            "- 脱敏锁、fit及评分回执位于configs、report和results。", "- 公共聚合图位于figures。", "",
            "PUBLISH_MANIFEST记录原件SHA、公开文件SHA和脱敏来源。私有科学工件保存在授权存储。"]
    if historical_validation is not None:
        text += ["", "## 既有数组复算", "", "本次接入" + str(historical_validation["units"]) + "个既有评价单元的数组认证，状态为PASS。包括后续恢复的Vanilla-Mamba2-Flow工件。图表仍标注既有候选，120次新训练和Samba统一数值复算结果将在全部评分后更新。"]
    if final:
        text = ["# 数据来源与强基线研究最终交付", "",
            "完整source封存、新120个target回执、统一数组复算、图表与成本认证已通过final发布门禁。", "",
            "| 项目 | 已认证数量 |", "|---|---:|", "| 新source训练 | 120 |", "| 新source独立复算 | 120 |",
            "| 新适配target评价 | 120 |", "| 完整候选模型 | " + str(final_evidence["included_models"]) + " |",
            "| 纳入主评价的单元 | " + str(final_evidence["included_target_units"]) + " |", "",
            "Samba统一数值臂状态为" + ("完整30单元纳入。" if final_evidence["registered_target_matrix_complete"]
                else "存在明确数值失败，整臂排除。登记390单元中的360个完整单元纳入评价。"), "",
            "最终结论见[中文研究报告](FINAL_RESEARCH_REPORT_ZH.md)，聚合风险、强五选择与元数据分层位于results/final_visualization。",
            "旧原生预算与新source修订的完整对照位于results/source_adaptation_budget_comparison，执行成本位于results/execution_audit。", "",
            "历史来源与种子选择已有研发曝光。provided-record输入、上游静态容量阈值phase mask、元信息混杂和监督支持限制继续保留。",
            "原始数据、checkpoint与逐电池轨迹留在私有存储。公开PUBLISH_MANIFEST分别绑定原件SHA与脱敏发布SHA。"]
    delivery.write("report/PROGRESS_REPORT_ZH.md", ("\n".join(text) + "\n").encode(), "publisher_generated")
    readme = ("# 数据来源与强基线接续研究\n\n阶段状态见[进度报告](report/PROGRESS_REPORT_ZH.md)，科学范围见[源域适配审计](report/source_adaptation_audit/SOURCE_ADAPTATION_AUDIT.md)。\n")
    if final:
        readme = ("# SR-111十域研究最终交付\n\n最终结论见[中文研究报告](report/FINAL_RESEARCH_REPORT_ZH.md)，"
                  "认证范围见[最终交付记录](report/PROGRESS_REPORT_ZH.md)。聚合结果位于results/final_visualization，"
                  "旧新预算对照与执行成本分别位于results/source_adaptation_budget_comparison和results/execution_audit。\n")
    delivery.write("README.md", readme.encode(), "publisher_generated")
    add_if_present(delivery, Path(__file__), "tools/publish.py", "publisher_source")
    for filename in ("test_publish.py", "README_ZH.md", "SYNTHETIC_PUBLICATION_ACCEPTANCE.json"):
        add_if_present(delivery, HERE / filename, "tools/" + filename, "publisher_acceptance/" + filename)
    if final:
        for filename in ("test_publish_final_candidate.py", "README_FINAL_CANDIDATE_ZH.md", "FINAL_CANDIDATE_ACCEPTANCE.json"):
            add_if_present(delivery, HERE / filename, "tools/" + filename, "final_publisher_acceptance/" + filename)
        require(not delivery.issues, "FINAL_REQUIRED_PUBLIC_ARTIFACT_FAILED_SANITIZATION")
        require(all(Path(path).is_file() and sha(path) == digest for path, digest in final_guards.items()),
                "FINAL_SCIENTIFIC_INPUT_CHANGED_DURING_PUBLICATION")
        delivery.json("results/FINAL_PUBLICATION_EVIDENCE.json", dict(final_evidence,
            published_artifact_sha256={relative: item["sha256"] for relative, item in delivery.files.items()},
            original_artifact_sha256={relative: item["source_sha256"] for relative, item in delivery.files.items()
                                      if item["source_sha256"] is not None}), "publisher_final_certification")
    checks = {relative: privacy_scan(delivery.output / relative) for relative in sorted(delivery.files)}
    delivery.json("PRIVACY_CHECK.json", dict(status="PASS", checked_files=len(checks),
                  sourceper_battery_values_published=False, per_battery_values_published=False,
                  protected_scientific_arrays_published=False, removal_counts=dict(delivery.removed),
                  authenticated_synthetic_test_sources=[dict(filename=name, source_sha256=digest,
                    scope="declared synthetic fixture filenames in exact source bytes")
                    for name, digests in SYNTHETIC_TEST_SOURCE_SHA256.items() for digest in digests
                    if any(Path(relative).name == name and item["sha256"] == digest
                           for relative, item in delivery.files.items())],
                  authenticated_generic_privacy_regex_sources=[dict(filename=name, source_sha256=digest,
                    scope="generic privacy-detection regex literal in exact authenticated source bytes")
                    for name, digest in GENERIC_PRIVACY_REGEX_SOURCE_SHA256.items()
                    if any(Path(relative).name == name and item["sha256"] == digest
                           for relative, item in delivery.files.items())], files=checks), "publisher_generated")
    manifest = dict(status="PRIVACY_CHECKED_STAGE_PAYLOAD", schema_version=1, public_task=PUBLIC_NAME,
                    files=delivery.files, sanitized_removal_counts=dict(delivery.removed), issues=delivery.issues,
                    target_mutations_during_build=0, git_commands_executed=0, ssh_commands_executed=0,
                    sourceper_battery_values_published=False)
    (delivery.output / "PUBLISH_MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    privacy_scan(delivery.output / "PUBLISH_MANIFEST.json")
    return manifest


def verify_payload(payload):
    manifest = read(payload / "PUBLISH_MANIFEST.json")
    require(manifest["status"] == "PRIVACY_CHECKED_STAGE_PAYLOAD" and manifest["public_task"] == PUBLIC_NAME,
            "REGISTERED_PUBLICATION_MANIFEST_REQUIRED")
    for relative, item in manifest["files"].items():
        path = (payload / relative).resolve()
        require(path.is_relative_to(payload.resolve()) and sha(path) == item["sha256"], "REVIEW_PAYLOAD_CHANGED")
        privacy_scan(path)
    privacy_scan(payload / "PUBLISH_MANIFEST.json")
    return manifest


@contextmanager
def publication_lock(repo):
    directory = HERE / "transactions"
    directory.mkdir(parents=True, exist_ok=True)
    key = payload_sha(str(repo).encode())
    with (directory / (key + ".lock")).open("a+b") as stream:
        stream.seek(0)
        if not stream.read(1):
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def atomic_public_write(path, payload, transaction_id):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".publisher_" + transaction_id[:12] + ".tmp")
    if temporary.exists():
        require(temporary.read_bytes() == payload, "UNOWNED_PUBLIC_TEMPORARY_FILE_CONFLICT")
    else:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    temporary.replace(path)


def _apply(payload, repo):
    payload, repo = payload.resolve(), repo.resolve()
    manifest = verify_payload(payload)
    target = (repo / "research" / PUBLIC_NAME).resolve()
    require(target.is_relative_to(repo), "PUBLIC_TASK_DESTINATION_ESCAPE")
    previous_path = target / "PUBLISH_MANIFEST.json"
    previous = read(previous_path) if previous_path.is_file() else {"files": {}}
    if previous_path.exists():
        require(previous.get("public_task") == PUBLIC_NAME, "FOREIGN_PUBLICATION_MANIFEST")
    transaction_id = sha(payload / "PUBLISH_MANIFEST.json")
    transaction_path = HERE / "transactions" / (payload_sha(str(target).encode()) + "_" + transaction_id + ".json")
    transaction = read(transaction_path) if transaction_path.is_file() else None
    if transaction is not None:
        require(transaction["target"] == str(target) and transaction["payload_manifest_sha256"] == transaction_id,
                "PUBLISH_RECOVERY_TRANSACTION_CHANGED")
    plan = []
    for relative, item in manifest["files"].items():
        destination = (target / relative).resolve()
        require(destination.is_relative_to(target), "PUBLIC_FILE_DESTINATION_ESCAPE")
        if destination.exists():
            recovered = (transaction is not None and relative in transaction["files"]
                         and sha(destination) == transaction["files"][relative])
            require(relative in previous["files"] or recovered, "UNOWNED_PUBLIC_FILE_CONFLICT_" + relative)
            require(recovered or sha(destination) == previous["files"][relative]["sha256"],
                    "OWNED_PUBLIC_FILE_CHANGED_OUTSIDE_PUBLISHER_" + relative)
        plan.append((relative, destination, item))
    for relative in set(previous["files"]) - set(manifest["files"]):
        destination = (target / relative).resolve()
        require(destination.is_relative_to(target) and destination.is_file()
                and sha(destination) == previous["files"][relative]["sha256"], "RETAINED_OWNED_PUBLIC_FILE_CHANGED")
    if transaction is None:
        transaction = dict(status="STARTED", target=str(target), payload_manifest_sha256=transaction_id,
                           files={relative: item["sha256"] for relative, item in manifest["files"].items()})
        transaction_path.write_text(json.dumps(transaction, indent=2) + "\n", encoding="utf-8")
    # Every collision is checked before the first write. Unrelated files and
    # earlier research directories are never enumerated, deleted or staged.
    for relative, destination, _ in plan:
        atomic_public_write(destination, (payload / relative).read_bytes(), transaction_id)
    final = dict(manifest, files={**previous["files"], **manifest["files"]},
                 source_payload_manifest_sha256=transaction_id,
                 retained_previously_owned_files=sorted(set(previous["files"]) - set(manifest["files"])))
    target.mkdir(parents=True, exist_ok=True)
    atomic_public_write(previous_path, (json.dumps(final, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode(), transaction_id)
    transaction["status"] = "COMPLETE"
    transaction_path.write_text(json.dumps(transaction, indent=2) + "\n", encoding="utf-8")
    return dict(status="APPLIED_ONLY_MANIFEST_OWNED_FILES", public_task=PUBLIC_NAME,
                written_files=len(plan) + 1, deleted_files=0, git_commands_executed=0)


def apply(payload, repo):
    with publication_lock(repo.resolve()):
        return _apply(payload, repo)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", "--server-snapshot", type=Path, action="append", default=[])
    parser.add_argument("--visual-public", type=Path)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--execution-public", type=Path)
    parser.add_argument("--budget-public", type=Path)
    parser.add_argument("--final-report", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--apply", dest="apply_payload", type=Path)
    parser.add_argument("--repo", type=Path)
    args = parser.parse_args()
    require(args.final or not any((args.execution_public, args.budget_public, args.final_report)),
            "FINAL_ARTIFACT_OVERRIDES_REQUIRE_EXPLICIT_FINAL_MODE")
    if args.apply_payload:
        require(args.repo is not None and not args.dry_run and not args.final, "APPLY_REQUIRES_EXPLICIT_REPOSITORY")
        result = apply(args.apply_payload, args.repo)
    else:
        output = args.output or HERE / "review" / ("review_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f"))
        manifest = build(output, args.snapshot, args.visual_public, args.final,
                         args.execution_public, args.budget_public, args.final_report)
        result = dict(status=manifest["status"], review_directory=str(output.resolve()),
                      public_files=len(manifest["files"]) + 1, issues=manifest["issues"],
                      target_mutations=0, git_commands_executed=0)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

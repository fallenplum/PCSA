"""Build a privacy-filtered progress delivery without invoking git or training.

Input is the downloaded server_public/{configs,report,results,scripts} tree.
Only registered unit receipts, aggregate results, source locks, original wrapper
code, authentication manifests, and license texts can enter the delivery.
Missing downloads and missing arm locks produce PARTIAL evidence, never FINAL.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re


TASK_ROOT = Path(__file__).resolve().parent
STAGE = "viq_only_10lodo_baseline_validity_repair_v1"
PACKAGE = "viq10lodo_baseline_repair"
ARMS = ("S-Mamba-VIQ", "SambaMixer-VIQ", "iTransformer-VIQ", "CPMLP-VIQ",
        "PatchTST-VIQ", "TimeMixerPP-VIQ", "RUL-Mamba-VIQ")
HISTORICAL = frozenset(("iTransformer-VIQ", "CPMLP-VIQ", "PatchTST-VIQ", "TimeMixerPP-VIQ"))
FOLDS = ("CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR")
SEEDS = (31415, 2024, 1234)
FAILURE_STATUS = "PARTIAL_TARGET_NUMERICAL_FAILURE_REPORT_COMPLETE"
FAILED_UNIT = "SambaMixer_VIQ__outer_SNL__seed_1234"
FAILURE_FILES = (
    "COMPLETE_MODELS_OVERALL_METRICS.csv", "COMPLETE_MODELS_DOMAIN_SEED_WINDOW_METRICS.csv",
    "COMPLETE_MODELS_WINDOW_METRICS.csv", "COMPLETE_MODELS_SEED_SUMMARY.csv",
    "COMPLETE_MODELS_SEED_PAIRED_COMPARISONS.csv", "COMPLETE_MODELS_SR111_PAIRED_COMPARISONS.csv",
    "COMPLETE_MODELS_DOMAIN_PAIRED_COMPARISONS.csv", "COMPLETE_MODELS_SAME_CELL_NEAR_FAR.csv",
    "COMPLETE_MODELS_DOMAIN_SEED_WINDOW_PAIRS.csv", "SAMBA29_DOMAIN_SEED_WINDOW_METRICS.csv",
    "SAMBA_TARGET_COVERAGE.csv", "FAILURE_COMPARISON_SUMMARY.json",
    "SUCCESSFUL_ARRAY_REPLAY_AUTHENTICATION.json", "FAILURE_EVIDENCE_SUMMARY.json",
    "STATISTICAL_PROTOCOL.json", "FAILURE_REPORT_ZH.md", "FAILURE_DELIVERY_MANIFEST.json",
)
PRIVATE_PATH = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]|(?<![A-Za-z0-9_.])/(?:home|data[0-9]+|Users|mnt|media|workspace)/")
CREDENTIAL_VALUE = re.compile(r"(?:gh[pousr]_[A-Za-z0-9_]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)")
HEX_KEY = re.compile(r"^[0-9a-fA-F]{32,128}$")
SENSITIVE_KEY = re.compile(r"password|credential|secret|(?:^|_)access_token|private_key|per_cell|per_battery|battery_hash|cell_hash", re.I)
REMOVED_KEYS = frozenset((
    "ids", "id", "battery_ids", "cell_ids", "sample_ids", "battery_id", "cell_id", "sample_id",
    "battery_identifier", "cell_identifier", "predictions", "prediction", "labels", "label",
    "battery_names", "cell_names", "source_indices", "source_row_indices", "cell_indices", "battery_indices",
    "target_encoded", "target_native", "queries", "learned_anchor", "anchor_label_encoded",
    "history_soh", "history_mask", "raw", "point_mask", "score_mask", "loss_mask",
    "hostname", "username", "host", "ssh", "command", "cmd", "stderr", "stdout",
))
METADATA_NUMERIC_ARRAY_KEYS = frozenset((
    "seeds", "betas", "optimizer_betas", "query_records", "query_grid", "shape", "observed_shape",
    "capability", "scales", "reference_scale_grid", "source_scale_grid", "windows", "cutoffs",
))
FIT_FIELDS = frozenset((
    "status", "unit", "configuration", "build", "actual_optimizer_groups", "lock_sha256",
    "initial_state_sha256", "new_fit", "selected_epoch", "selected_update", "successful_updates",
    "attempts", "amp_skips", "epochs_completed", "source_validation", "sample_presentations",
    "successful_sample_presentations", "stop_reason", "selected_checkpoint_sha256",
    "resume_checkpoint_sha256", "validation_archive_sha256", "history_sha256", "training_seconds",
    "validation_seconds", "training_seconds_scope", "seconds_this_invocation",
    "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes", "recovery_events", "target_scored",
    "supervision_space", "native_auxiliary_objectives", "epoch_shuffle", "global_denominator_preserved",
    "update0_eligible", "compact_validation_labels_repeated", "environment", "component_label_presentations",
    "source_authentication_entry_sha256", "new_optimizer_updates", "current_round_selected_model_forward",
    "restore_evidence",
))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def unit_name(arm, fold, seed):
    return arm.replace("-", "_") + "__outer_" + fold + "__seed_" + str(seed)


def expected_units():
    return {unit_name(arm, fold, seed): {"arm": arm, "fold": fold, "seed": seed,
            "registered_action": "REUSE" if arm in HISTORICAL and seed == 2024 else "NEW_TRAIN"}
            for arm in ARMS for fold in FOLDS for seed in SEEDS}


def clean_json(value, removed, key=""):
    """Redact privacy-bearing keys before any output is serialized."""
    if isinstance(value, dict):
        result = {}
        for child_key, child in value.items():
            lowered = str(child_key).lower()
            if child_key == "per_battery_values_published" and child is False:
                result[child_key] = False
                continue
            if (lowered in REMOVED_KEYS or SENSITIVE_KEY.search(lowered)
                    or HEX_KEY.fullmatch(str(child_key)) or PRIVATE_PATH.search(str(child_key))):
                removed["private_or_individual_field"] += 1
                continue
            if lowered in ("cells", "batteries", "samples") and isinstance(child, (dict, list)):
                removed["individual_collection"] += 1
                continue
            if ("label" in lowered or "mask" in lowered or "prediction" in lowered) and isinstance(child, list):
                removed["observation_array"] += 1
                continue
            result[child_key] = clean_json(child, removed, lowered)
        return result
    if isinstance(value, list):
        if (len(value) > 16 and value and all(isinstance(x, (int, float, bool)) for x in value)
                and key not in METADATA_NUMERIC_ARRAY_KEYS):
            removed["unregistered_numeric_array"] += 1
            return {"withheld_numeric_array_length": len(value)}
        return [clean_json(child, removed, key) for child in value]
    if isinstance(value, str):
        if CREDENTIAL_VALUE.search(value):
            removed["credential_text"] += 1
            return "[CREDENTIAL_REDACTED]"
        if PRIVATE_PATH.search(value):
            removed["private_path_text"] += 1
            return "[PRIVATE_PATH_REDACTED]"
        return value
    if isinstance(value, float) and not math.isfinite(value):
        removed["nonfinite_json_scalar"] += 1
        return None
    return value


class Delivery:
    def __init__(self, output):
        self.output = output.resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.files = {}
        self.removed = Counter()
        self.issues = []

    def destination(self, relative):
        path = (self.output / relative).resolve()
        if not path.is_relative_to(self.output) or path == self.output:
            raise ValueError("PUBLIC_DESTINATION_OUTSIDE_DELIVERY")
        return path

    def write_bytes(self, relative, payload, source_label, source_sha=None, exact=False):
        path = self.destination(relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        self.files[relative] = {"sha256": digest(payload), "bytes": len(payload),
            "source": source_label, "source_sha256": source_sha,
            "exact_source_bytes": exact}

    def write_json(self, relative, value, source_label, source_sha=None):
        sanitized = clean_json(value, self.removed)
        payload = (json.dumps(sanitized, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
        self.write_bytes(relative, payload, source_label, source_sha)

    def original_source(self, source, relative, label, executed):
        payload = source.read_bytes()
        text = payload.decode("utf-8-sig")
        if PRIVATE_PATH.search(text) or CREDENTIAL_VALUE.search(text):
            self.issues.append({"code": "SOURCE_WITHHELD_PRIVATE_PATH", "file": relative})
            return
        self.write_bytes(relative, payload, label, digest(payload), exact=True)
        self.files[relative]["line_endings"] = {
            "CRLF": payload.count(b"\r\n"),
            "LF_without_CR": payload.count(b"\n") - payload.count(b"\r\n"),
            "CR_without_LF": payload.count(b"\r") - payload.count(b"\r\n"),
        }
        self.files[relative]["execution_identity"] = "DOWNLOADED_SERVER_SOURCE" if executed else "LOCAL_WRAPPER_DRAFT_VERIFY_AGAINST_ARM_LOCK"


def stage_folder(source, section):
    candidates = [source / section / STAGE, source / section]
    if section == "report":
        candidates += [source / "reports" / STAGE, source / "reports"]
    return next((path for path in candidates if path.is_dir()), None)


def safe_report_json(path):
    lowered = path.name.lower()
    return (not any(x in lowered for x in ("private", "binding", "per_cell", "per_battery", "history", "label", "prediction", "sample"))
            and path.suffix.lower() == ".json")


def failure_require(value, message):
    if not value:
        raise ValueError(message)


def verify_published_failure_artifacts(delivery, original_manifest):
    """Verify all17 actual public files against the original scientific hashes."""
    expected = dict(original_manifest["public_files"])
    manifest_relative = "failure/FAILURE_DELIVERY_MANIFEST.json"
    expected["FAILURE_DELIVERY_MANIFEST.json"] = delivery.files[manifest_relative]["source_sha256"]
    failure_require(set(expected) == set(FAILURE_FILES), "PUBLISHED_FAILURE_FILE_SET_CHANGED")
    records = {}
    for filename in FAILURE_FILES:
        relative = "failure/" + filename
        path = delivery.destination(relative)
        failure_require(path.is_file(), "PUBLISHED_FAILURE_FILE_MISSING_" + filename)
        actual = digest(path.read_bytes())
        failure_require(actual == expected[filename], "PUBLISHED_FAILURE_SHA_MISMATCH_" + filename)
        failure_require(delivery.files[relative]["sha256"] == actual, "PUBLIC_DELIVERY_SHA_RECORD_CHANGED_" + filename)
        records[filename] = {"source_sha256": expected[filename], "published_sha256": actual,
                             "bytes": path.stat().st_size}
    return {"status": "PASS_17_PUBLISHED_FAILURE_ARTIFACT_HASHES", "checked_files": 17,
            "scientific_manifest_expected_hashes_preserved": True, "files": records}


def authenticated_failure_delivery(source, results, fits, evaluations, expected, locks, lock_hashes):
    """Verify the bounded failure report using downloaded metadata and SHA only."""
    root = results / "failure_aggregates"
    manifest_path = root / "FAILURE_DELIVERY_MANIFEST.json"
    manifest = load(manifest_path)
    missing = set(expected) - set(evaluations)
    failure_require(set(fits) == set(expected) and missing == {FAILED_UNIT} and len(evaluations) == 209,
                    "FAILURE_REPORT_REQUIRES_EXACT_210_SOURCE_209_TARGET_SET")
    failure_require({path.stem for path in (results / "evaluation_receipts").glob("*.json")} == set(evaluations),
                    "FAILURE_TARGET_RECEIPT_DIRECTORY_SET_CHANGED")
    failure_require(set(locks) == set(ARMS), "FAILURE_REPORT_REQUIRES_ALL_SEVEN_ARM_LOCKS")
    wanted = {"schema_version": 1, "status": FAILURE_STATUS, "source_fit_count": 210,
              "source_replay_count": 210, "registered_baseline_target_units": 210,
              "complete_baseline_target_units": 209, "failed_baseline_target_units": 1,
              "complete_comparison_arrays": 210, "separate_incomplete_Samba_arrays": 29,
              "successful_target_arrays": 239, "all_included_arrays_verified": True,
              "original_success_gate_satisfied": False, "registered_target_matrix_complete": False}
    failure_require(all(manifest.get(key) == value for key, value in wanted.items())
                    and manifest.get("missing_target_units") == [FAILED_UNIT], "FAILURE_MANIFEST_COUNTS_OR_STATUS_CHANGED")
    complete_models = {"SR-111", *set(ARMS) - {"SambaMixer-VIQ"}}
    failure_require(set(manifest.get("complete_comparison_models", ())) == complete_models
                    and manifest.get("separate_incomplete_model") == "SambaMixer-VIQ", "FAILURE_COMPARISON_MODEL_SCOPE_CHANGED")
    public_files = manifest["public_files"]
    failure_require(set(public_files) == set(FAILURE_FILES) - {"FAILURE_DELIVERY_MANIFEST.json"}, "FAILURE_PUBLIC_FILE_ALLOWLIST_CHANGED")
    for name, expected_sha in public_files.items():
        path = root / name
        failure_require(path.is_file() and digest(path.read_bytes()) == expected_sha, "FAILURE_PUBLIC_FILE_SHA_CHANGED_" + name)
        if path.suffix == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as stream:
                fields = csv.DictReader(stream).fieldnames or []
            failure_require(not any(field.lower() in REMOVED_KEYS or SENSITIVE_KEY.search(field) for field in fields),
                            "INDIVIDUAL_FIELD_IN_FAILURE_CSV_" + name)
    for filename, field in (("build_final_report.py", "complete_builder_sha256"), ("build_failure_report.py", "failure_builder_sha256")):
        path = source / "scripts" / PACKAGE / filename
        failure_require(path.is_file() and digest(path.read_bytes()) == manifest[field], "FAILURE_BUILDER_BYTES_UNCONFIRMED_" + filename)
    source_paths = {name: results / "source_replay_receipts" / (name + ".json") for name in expected}
    failure_require({path.stem for path in source_paths[next(iter(expected))].parent.glob("*.json")} == set(expected),
                    "EXACT_210_FAILURE_SOURCE_RECEIPTS_REQUIRED")
    fit_shas = {name: digest((results / "fits" / (name + ".json")).read_bytes()) for name in expected}
    source_shas = {name: digest(path.read_bytes()) for name, path in source_paths.items()}
    evaluation_shas = {name: digest((results / "evaluation_receipts" / (name + ".json")).read_bytes()) for name in evaluations}
    failure_require(manifest["source_fit_receipt_sha256"] == fit_shas
                    and manifest["source_replay_receipt_sha256"] == source_shas
                    and manifest["target_evaluation_receipt_sha256"] == evaluation_shas, "FAILURE_RECEIPT_SHA_MAP_CHANGED")
    seal_path = results / "ALL_SOURCE_SELECTIONS_SEALED.json"
    seal, seal_sha = load(seal_path), digest(seal_path.read_bytes())
    failure_require(manifest["source_selection_seal_sha256"] == seal_sha, "FAILURE_SOURCE_SEAL_SHA_CHANGED")
    old_evaluator = manifest["evaluator_sha256"]
    evaluator_path = source / "scripts" / PACKAGE / "evaluate.py"
    failure_require(evaluator_path.is_file() and digest(evaluator_path.read_bytes()) == old_evaluator, "FAILURE_OLD_EVALUATOR_BYTES_UNCONFIRMED")
    for name, fit in fits.items():
        replay = load(source_paths[name])
        arm = expected[name]["arm"]
        failure_require(fit.get("target_scored") is False and fit.get("selected_update", 0) > 0
                        and fit["lock_sha256"] == lock_hashes[arm] and fit["configuration"] == locks[arm]["configuration"],
                        "FAILURE_SOURCE_FIT_LOCK_CHANGED_" + name)
        failure_require(replay.get("status") == "COMPLETE_SOURCE_ONLY" and replay.get("unit") == fit["unit"]
                        and replay.get("target_scored") is False and replay.get("target_used_for_selection") is False
                        and replay.get("new_optimizer_updates") == 0 and set(replay.get("outputs", {})) == {"source"}
                        and replay.get("independent_checks", 0) > 0 and math.isfinite(replay["maximum_scoring_difference"]),
                        "FAILURE_SOURCE_REPLAY_INVALID_" + name)
        failure_require(replay["fit_receipt_sha256"] == fit_shas[name]
                        and replay["selected_checkpoint_sha256"] == fit["selected_checkpoint_sha256"]
                        and replay["lock_sha256"] == fit["lock_sha256"] and replay["evaluator_sha256"] == old_evaluator
                        and seal["units"][name]["source_replay_receipt_sha256"] == source_shas[name]
                        and seal["units"][name]["source_archive_sha256"] == replay["outputs"]["source"]["archive_sha256"],
                        "FAILURE_SOURCE_REPLAY_BINDING_CHANGED_" + name)
        if name in evaluations:
            target = evaluations[name]
            failure_require(target.get("unit") == fit["unit"] and target.get("fit_receipt_sha256") == fit_shas[name]
                            and target.get("lock_sha256") == fit["lock_sha256"]
                            and target.get("source_selection_seal_sha256") == seal_sha
                            and target.get("evaluator_sha256") == old_evaluator
                            and target.get("selected_checkpoint_sha256") == fit["selected_checkpoint_sha256"]
                            and target.get("new_optimizer_updates") == 0 and set(target.get("outputs", {})) == {"source", "target"}
                            and target["outputs"]["source"]["archive_sha256"] == replay["outputs"]["source"]["archive_sha256"]
                            and target.get("independent_checks", 0) > 0 and math.isfinite(target["maximum_scoring_difference"]),
                            "FAILURE_TARGET_RECEIPT_BINDING_CHANGED_" + name)
    evidence_path = results / "failures/SAMBA_TARGET_FAILURE_EVIDENCE.json"
    evidence = load(evidence_path)
    failure_require(digest(evidence_path.read_bytes()) == manifest["failure_evidence_sha256"]
                    and evidence.get("status") == "TARGET_FORWARD_FAILED_NO_SAFE_REPAIR"
                    and evidence.get("unit", {}).get("name") == FAILED_UNIT, "FAILURE_EVIDENCE_IDENTITY_CHANGED")
    failed_fit = fits[FAILED_UNIT]
    bindings = dict(arm_lock_sha256=failed_fit["lock_sha256"], fit_receipt_sha256=fit_shas[FAILED_UNIT],
                    selected_checkpoint_sha256=failed_fit["selected_checkpoint_sha256"], source_replay_receipt_sha256=source_shas[FAILED_UNIT],
                    source_selection_seal_sha256=seal_sha, evaluator_sha256=old_evaluator)
    failure_require(evidence.get("bindings") == bindings and evidence.get("new_optimizer_updates") == 0
                    and evidence.get("target_used_for_selection") is False
                    and evidence.get("repair_acceptance", {}).get("status") == "FAILED_NONFINITE_INPUT_AFTER_APPROVED_LAYERNORM_REPAIR",
                    "FAILURE_DIAGNOSIS_BINDING_CHANGED")
    artifacts = {role: item["sha256"] for role, item in evidence["evidence_artifacts"].items()}
    failure_require(manifest.get("failure_artifact_sha256") == artifacts, "FAILURE_ARTIFACT_SHA_CHANGED")
    replay = load(root / "SUCCESSFUL_ARRAY_REPLAY_AUTHENTICATION.json")
    failure_require(replay.get("status") == "PASS_FOR239_SUCCESSFUL_ARCHIVES"
                    and replay.get("failed_unit_has_no_accepted_target_archive") is True
                    and replay.get("all_included_models_same_labels_mask_scaler") is True
                    and replay.get("per_battery_values_published") is False, "FAILURE_ARRAY_REPLAY_NOT_AUTHENTICATED")
    reference_names = {unit_name("SR-111", fold, seed) for fold in FOLDS for seed in SEEDS}
    sr_shas = manifest["SR_reference_evaluation_receipt_sha256"]
    failure_require(set(sr_shas) == reference_names and all(re.fullmatch("[0-9a-f]{64}", value) for value in sr_shas.values()),
                    "FAILURE_SR_REFERENCE_RECEIPT_SET_CHANGED")
    array_entries = replay["arrays"]
    failure_require(len(array_entries) == 239 and {row["unit"] for row in array_entries} == set(evaluations) | reference_names,
                    "EXACT_239_SUCCESSFUL_ARRAYS_REQUIRED")
    for row in array_entries:
        name = row["unit"]
        expected_sha = evaluation_shas[name] if name in evaluations else sr_shas[name]
        failure_require(row["evaluation_receipt_sha256"] == expected_sha
                        and math.isfinite(row["maximum_native_metric_replay_difference"])
                        and re.fullmatch("[0-9a-f]{64}", row["target_archive_sha256"]), "FAILURE_ARRAY_RECEIPT_REPLAY_CHANGED")
        if name in evaluations:
            failure_require(row["target_archive_sha256"] == evaluations[name]["outputs"]["target"]["archive_sha256"], "FAILURE_ARRAY_TARGET_SHA_CHANGED")
    summary = load(root / "FAILURE_COMPARISON_SUMMARY.json")
    failure_require(summary.get("status") == FAILURE_STATUS and summary.get("registered_target_matrix_complete") is False
                    and set(summary.get("complete_models", ())) == complete_models
                    and summary.get("SambaMixer", {}).get("successful_units") == 29
                    and all(summary["SambaMixer"].get("complete_10LODO_three_seed_" + key) is None for key in ("MAPE", "MAE", "RMSE")),
                    "FAILURE_SUMMARY_COMPLETENESS_CHANGED")
    gate = summary.get("gate", {})
    failure_require(gate.get("source_fits") == gate.get("source_replays") == 210
                    and gate.get("complete_target_evaluations") == 209 and gate.get("failed_target_units") == 1
                    and gate.get("original_success_gate_satisfied") is False
                    and gate.get("source_seal_sha256") == seal_sha
                    and gate.get("failure_evidence_sha256") == manifest["failure_evidence_sha256"], "FAILURE_SUMMARY_GATE_CHANGED")
    evidence_summary = load(root / "FAILURE_EVIDENCE_SUMMARY.json")
    failure_require(evidence_summary.get("failure_evidence_sha256") == manifest["failure_evidence_sha256"]
                    and evidence_summary.get("source_selection_seal_sha256") == seal_sha
                    and evidence_summary.get("evaluator_sha256") == old_evaluator, "FAILURE_EVIDENCE_SUMMARY_CHANGED")
    return manifest


def publish(source, output):
    delivery = Delivery(output)
    expected = expected_units()
    results = stage_folder(source, "results")
    configs = stage_folder(source, "configs")
    report = stage_folder(source, "report")
    fit_records, locks, lock_hashes, evaluation_records = {}, {}, {}, {}
    live = None
    for section, root in (("configs", configs), ("report", report)):
        if root is None:
            delivery.issues.append({"code": "STAGE_SECTION_NOT_DOWNLOADED", "section": section})
            continue
        for path in sorted(root.rglob("*.json")):
            if not safe_report_json(path):
                continue
            relative = path.relative_to(root).as_posix()
            try:
                value = load(path)
            except (OSError, ValueError):
                delivery.issues.append({"code": "JSON_NOT_READY", "file": section + "/" + relative})
                continue
            if "arm_locks" in path.parts and isinstance(value, dict):
                arm = value.get("arm")
                if arm in ARMS and value.get("status") == "SOURCE_TRAIN_LOCK":
                    locks[arm] = value
                    lock_hashes[arm] = digest(path.read_bytes())
            delivery.write_json(section + "/" + relative, value, "stage/" + section + "/" + relative, digest(path.read_bytes()))
    if results is not None:
        for path in sorted((results / "fits").glob("*.json")):
            try:
                value = load(path)
            except (OSError, ValueError):
                delivery.issues.append({"code": "FIT_JSON_NOT_READY", "file": path.name})
                continue
            name = value.get("unit", {}).get("name")
            if name not in expected or path.stem != name:
                delivery.issues.append({"code": "UNREGISTERED_FIT_WITHHELD", "file": path.name})
                continue
            unit = value["unit"]
            if any(unit.get(key) != expected[name][key] for key in ("arm", "fold", "seed")):
                raise ValueError("FIT_UNIT_IDENTITY_MISMATCH_" + name)
            action = expected[name]["registered_action"]
            if value.get("status") == "AUTHENTICATED_REUSE" and action != "REUSE":
                raise ValueError("UNREGISTERED_REUSE_" + name)
            if value.get("status") == "COMPLETE" and action != "NEW_TRAIN":
                raise ValueError("UNREGISTERED_NEW_FIT_" + name)
            if unit["arm"] in lock_hashes and value.get("lock_sha256") != lock_hashes[unit["arm"]]:
                raise ValueError("FIT_ORIGINAL_ARM_LOCK_SHA_MISMATCH_" + name)
            if unit["arm"] in locks and value.get("configuration") != locks[unit["arm"]]["configuration"]:
                raise ValueError("FIT_CONFIGURATION_ARM_LOCK_MISMATCH_" + name)
            fit_records[name] = value
            public = {key: child for key, child in value.items() if key in FIT_FIELDS}
            public["registered_action"] = action
            delivery.write_json("results/fits/" + path.name, public,
                                "stage/results/fits/" + path.name, digest(path.read_bytes()))
        live_path = results / "LIVE_PROGRESS.json"
        if live_path.is_file():
            live = load(live_path)
            # PIDs and device assignments are not needed to report completion.
            public_live = {key: value for key, value in live.items() if key not in ("running", "failures")}
            public_live["running_units"] = [row["unit"] for row in live.get("running", [])
                                             if row.get("unit", {}).get("name") in expected]
            public_live["failure_count"] = len(live.get("failures", []))
            delivery.write_json("results/LIVE_PROGRESS.json", public_live, "stage/results/LIVE_PROGRESS.json", digest(live_path.read_bytes()))
        for folder in ("acceptance", "source_replay_receipts"):
            for path in sorted((results / folder).glob("*.json")):
                if safe_report_json(path):
                    delivery.write_json("results/" + folder + "/" + path.name, load(path),
                                        "stage/results/" + folder + "/" + path.name, digest(path.read_bytes()))
        for filename in ("SOURCE_TRAINING_MATRIX_COMPLETE.json", "SOURCE_REUSE_AUTHENTICATION.json",
                         "ALL_SOURCE_SELECTIONS_SEALED.json", "FINALIZE_PROGRESS.json",
                         "EVALUATION_MATRIX_COMPLETE.json", "REPORT_BUILD_STATUS.json", "RESOURCE_SCHEDULING.json",
                         "ENGINEERING_INCIDENT_SUMMARY.json"):
            path = results / filename
            if path.is_file():
                delivery.write_json("results/" + filename, load(path), "stage/results/" + filename, digest(path.read_bytes()))
    else:
        delivery.issues.append({"code": "STAGE_SECTION_NOT_DOWNLOADED", "section": "results"})
    complete_new = {name for name, row in fit_records.items() if row.get("status") == "COMPLETE" and expected[name]["registered_action"] == "NEW_TRAIN"}
    complete_reuse = {name for name, row in fit_records.items() if row.get("status") == "AUTHENTICATED_REUSE"}
    source_complete = len(complete_new) == 170 and len(complete_reuse) == 40
    seal_path = results / "ALL_SOURCE_SELECTIONS_SEALED.json" if results else None
    target_gate = False
    if source_complete and seal_path is not None and seal_path.is_file():
        seal = load(seal_path)
        target_gate = (seal.get("status") == "ALL_210_SOURCE_SELECTED"
                       and seal.get("target_scored") is False
                       and set(seal.get("units", {})) == set(expected))
        if target_gate:
            target_gate = all(seal["units"][name]["receipt_sha256"] == digest(
                (results / "fits" / (name + ".json")).read_bytes()) for name in expected)
        if target_gate:
            replay_paths = {name: results / "source_replay_receipts" / (name + ".json") for name in expected}
            target_gate = all(path.is_file() and load(path).get("status") == "COMPLETE_SOURCE_ONLY"
                              and seal["units"][name].get("source_replay_receipt_sha256") == digest(path.read_bytes())
                              for name, path in replay_paths.items())
        if not target_gate:
            delivery.issues.append({"code": "SOURCE_SEAL_IDENTITY_UNCONFIRMED"})
    if results is not None:
        target_files = list((results / "evaluation_receipts").glob("*.json"))
        if target_files and not target_gate:
            delivery.issues.append({"code": "TARGET_RECEIPTS_WITHHELD_SOURCE_GATE_UNCONFIRMED", "files": len(target_files)})
        if target_gate:
            for path in sorted(target_files):
                value = load(path)
                name = value.get("unit", {}).get("name")
                if (name in expected and value.get("status") == "COMPLETE"
                        and value.get("target_scored") is True
                        and value.get("target_used_for_selection") is False):
                    evaluation_records[name] = value
                    delivery.write_json("results/evaluation_receipts/" + path.name, value,
                                        "stage/results/evaluation_receipts/" + path.name, digest(path.read_bytes()))
    # Audit products are explicitly chosen. PRIVATE manifests and array members
    # are excluded even when available in the same local directory.
    final_files = ("OVERALL_METRICS.csv", "DOMAIN_SEED_WINDOW_METRICS.csv", "WINDOW_METRICS.csv",
                   "SEED_SUMMARY.csv", "SEED_PAIRED_COMPARISONS.csv", "SR111_PAIRED_COMPARISONS.csv",
                   "DOMAIN_PAIRED_COMPARISONS.csv", "SAME_CELL_NEAR_FAR.csv",
                   "DOMAIN_SEED_WINDOW_PAIRED_COMPARISONS.csv", "COMPARISON_SUMMARY.json",
                   "STATISTICAL_PROTOCOL.json", "ARRAY_REPLAY_AUTHENTICATION.json", "FINAL_REPORT_ZH.md")
    if target_gate and len(evaluation_records) == 210:
        final_root = results / "final_aggregates"
        for filename in final_files:
            path = final_root / filename
            if not path.is_file():
                continue
            relative = "final/" + filename
            if path.suffix == ".json":
                delivery.write_json(relative, load(path), "stage/results/final_aggregates/" + filename, digest(path.read_bytes()))
            else:
                delivery.original_source(path, relative, "stage/results/final_aggregates/" + filename, True)
    failure_manifest = None
    published_failure_authentication = None
    failure_path = results / "failure_aggregates/FAILURE_DELIVERY_MANIFEST.json" if results else None
    if target_gate and len(evaluation_records) != 210 and failure_path is not None and failure_path.is_file():
        try:
            failure_manifest = authenticated_failure_delivery(source, results, fit_records, evaluation_records,
                                                              expected, locks, lock_hashes)
        except (KeyError, TypeError, ValueError, OSError) as error:
            delivery.issues.append({"code": "FAILURE_REPORT_AUTHENTICATION_FAILED", "reason": str(error)[:200]})
        if failure_manifest is not None:
            for filename in FAILURE_FILES:
                path = failure_path.parent / filename
                relative = "failure/" + filename
                if path.suffix == ".json":
                    delivery.write_json(relative, load(path), "stage/results/failure_aggregates/" + filename, digest(path.read_bytes()))
                else:
                    delivery.original_source(path, relative, "stage/results/failure_aggregates/" + filename, True)
            evidence = results / "failures/SAMBA_TARGET_FAILURE_EVIDENCE.json"
            delivery.write_json("results/failures/" + evidence.name, load(evidence),
                                "stage/results/failures/" + evidence.name, digest(evidence.read_bytes()))
            published_failure_authentication = verify_published_failure_artifacts(delivery, failure_manifest)
            delivery.write_json("audit/PUBLISHED_FAILURE_ARTIFACT_AUTHENTICATION.json", published_failure_authentication,
                                "generated_17_public_failure_file_SHA_verification")
    audit_summary = None
    audit_candidates = [source / "audit" / "REUSE_AUTHENTICATION.json", TASK_ROOT / "audit" / "REUSE_AUTHENTICATION.json"]
    audit_path = next((p for p in audit_candidates if p.is_file()), None)
    if audit_path:
        audit = load(audit_path)
        audit_summary = audit.get("summary", {})
        delivery.write_json("audit/REUSE_AUTHENTICATION.json", audit, "audit/REUSE_AUTHENTICATION.json", digest(audit_path.read_bytes()))
    for relative in ("EVALUATOR_SYNTHETIC_ACCEPTANCE.json", "official_models/CPU_OPERATOR_ACCEPTANCE.json",
                     "official_models/CPU_FULL_PREFIX_ACCEPTANCE.json", "SOURCE_GATE_SYNTHETIC_ACCEPTANCE.json",
                     "audit/INVALID_OUTPUT_CLEANUP_SUMMARY.json", "private/CUDA_MODEL_ACCEPTANCE.json",
                     "private/CUDA_NUMERICAL_RETRY.json", "private/CUDA_BUILD_ATTEMPT1.json",
                     "audit/DELIVERY_RECOVERY_SUMMARY.json", "FINALIZER_SYNTHETIC_ACCEPTANCE.json",
                     "audit/RUL_NUMERICAL_FAILURE_SUMMARY.json", "audit/RUL_NUMERICAL_COMPATIBILITY_AUTHORIZATION.json"):
        path = TASK_ROOT / relative
        if path.is_file():
            delivery.write_json("audit/" + path.name, load(path), "local/" + relative, digest(path.read_bytes()))
    limitations = TASK_ROOT / "audit/RESEARCH_LIMITATIONS.md"
    if limitations.is_file():
        delivery.original_source(limitations, "audit/RESEARCH_LIMITATIONS.md", "audit/RESEARCH_LIMITATIONS.md", False)
    source_code_root = source / "scripts" / PACKAGE
    downloaded_source = source_code_root.is_dir()
    source_code_root = source_code_root if downloaded_source else TASK_ROOT / "scripts" / PACKAGE
    for path in sorted(source_code_root.rglob("*.py")):
        if "vendor" not in path.parts and "__pycache__" not in path.parts:
            relative = "source_snapshot/scripts/" + PACKAGE + "/" + path.relative_to(source_code_root).as_posix()
            delivery.original_source(path, relative, "stage/scripts/" + PACKAGE + "/" + path.relative_to(source_code_root).as_posix(), downloaded_source)
    for path in sorted((source / "scripts").rglob("*.py")):
        relative = "source_snapshot/" + path.relative_to(source).as_posix()
        if relative not in delivery.files and "vendor" not in path.parts and "__pycache__" not in path.parts:
            delivery.original_source(path, relative, "stage/" + path.relative_to(source).as_posix(), True)
    for path in sorted((source / "src").rglob("*.py")):
        relative = "source_snapshot/" + path.relative_to(source).as_posix()
        delivery.original_source(path, relative, "stage/" + path.relative_to(source).as_posix(), True)
    for path in sorted((source / "scripts").rglob("*")):
        if path.is_file() and path.suffix in (".json", ".txt") and "vendor" not in path.parts:
            relative = "source_snapshot/" + path.relative_to(source).as_posix()
            delivery.original_source(path, relative, "stage/" + path.relative_to(source).as_posix(), True)
    # Local wrappers are drafts if they have not yet been downloaded with the
    # executed package. Their byte hashes make that boundary independently clear.
    official_root = source_code_root / "official_models"
    official_downloaded = downloaded_source and official_root.is_dir()
    official_root = official_root if official_root.is_dir() else TASK_ROOT / "official_models"
    for path in sorted(official_root.glob("*.py")):
        relative = "source_snapshot/scripts/" + PACKAGE + "/official_models/" + path.name
        if relative not in delivery.files:
            delivery.original_source(path, relative, "official_models/" + path.name, official_downloaded)
    source_bindings = {}
    for arm, lock in locks.items():
        matched, missing, mismatched = [], [], []
        for relative, expected_sha in lock.get("code_sha256", {}).items():
            item = delivery.files.get("source_snapshot/" + relative)
            if item is None:
                missing.append(relative)
            elif item["sha256"] == expected_sha:
                matched.append(relative)
                item.setdefault("matched_arm_locks", []).append(arm)
                item["execution_identity"] = "ORIGINAL_BYTES_MATCH_EXECUTION_ARM_LOCK_SHA"
            else:
                mismatched.append(relative)
        source_bindings[arm] = {"matched_published_code": matched, "not_in_this_snapshot": missing,
                                "mismatched_published_code": mismatched}
        if mismatched:
            delivery.issues.append({"code": "PUBLISHED_CODE_DIFFERS_FROM_ARM_LOCK", "arm": arm, "files": mismatched})
    numerical_bindings = []
    if results is not None:
        for path in sorted((results / "numerical_compat").glob("*.json")):
            value = load(path)
            delivery.write_json("results/numerical_compat/" + path.name, value,
                                "stage/results/numerical_compat/" + path.name, digest(path.read_bytes()))
            if value.get("status") == "APPROVED" and value.get("arm") == "RUL-Mamba-VIQ":
                matches = {}
                for relative, expected_sha in value.get("code_sha256", {}).items():
                    item = delivery.files.get("source_snapshot/" + relative)
                    matched = item is not None and item["sha256"] == expected_sha
                    matches[relative] = matched
                    if matched:
                        item["approved_numerical_compatibility_certificate_sha256"] = digest(path.read_bytes())
                    else:
                        delivery.issues.append({"code": "NUMERICAL_COMPATIBILITY_CODE_UNCONFIRMED", "file": relative})
                numerical_bindings.append({"certificate_sha256": digest(path.read_bytes()),
                                           "arm": value["arm"], "code_bindings": matches})
    manifest = official_root / "vendor" / "SOURCE_MANIFEST.json"
    if not manifest.is_file():
        manifest = official_root / "SOURCE_MANIFEST.json"
    if manifest.is_file():
        delivery.write_json("official_sources/SOURCE_MANIFEST.json", load(manifest), "official_models/vendor/SOURCE_MANIFEST.json", digest(manifest.read_bytes()))
        delivery.original_source(manifest, "source_snapshot/scripts/" + PACKAGE + "/official_models/vendor/SOURCE_MANIFEST.json",
                                 "official_models/vendor/SOURCE_MANIFEST.json", official_downloaded)
    for path in sorted((official_root / "vendor").glob("*/LICENSE*")):
        delivery.write_bytes("official_sources/licenses/" + path.parent.name + "_" + path.name,
                             path.read_bytes(), "official_models/vendor/" + path.parent.name + "/" + path.name, digest(path.read_bytes()), True)
    for path in sorted((source / "tools").glob("*")):
        if path.is_file() and path.suffix in (".py", ".sh"):
            delivery.original_source(path, "tools/" + path.name, "stage/tools/" + path.name, True)
    delivery.original_source(Path(__file__), "tools/publish_progress.py", "publish_progress.py", False)
    rows = []
    for arm in ARMS:
        arm_new = [name for name in complete_new if expected[name]["arm"] == arm]
        arm_reuse = [name for name in complete_reuse if expected[name]["arm"] == arm]
        rows.append({"arm": arm, "planned_new": 20 if arm in HISTORICAL else 30,
                     "completed_new": len(arm_new), "planned_reuse": 10 if arm in HISTORICAL else 0,
                     "authenticated_reuse": len(arm_reuse),
                     "target_evaluated": sum(expected[name]["arm"] == arm for name in evaluation_records),
                     "source_lock_present": arm in locks})
    reported_running = isinstance(live, dict) and str(live.get("status", "")).startswith("RUNNING")
    status = "RUNNING" if reported_running and not source_complete else "PARTIAL"
    final_summary_path = results / "final_aggregates/COMPARISON_SUMMARY.json" if results else None
    final_report_ready = (bool(target_gate) and len(evaluation_records) == 210
                          and final_summary_path is not None and final_summary_path.is_file()
                          and load(final_summary_path).get("status") == "COMPLETE_REGISTERED_COMPARISON"
                          and (final_summary_path.parent / "FINAL_REPORT_ZH.md").is_file())
    if final_report_ready:
        status = "COMPLETE"
    failure_report_ready = (failure_manifest is not None and published_failure_authentication is not None
                            and all("failure/" + name in delivery.files for name in FAILURE_FILES))
    if failure_report_ready:
        status = FAILURE_STATUS
    source_failures = {name: attempts for name, attempts in (live or {}).get("failures", {}).items()
                       if name in expected and name not in complete_new}
    progress = {
        "status": status, "final_report": bool(final_report_ready),
        "failure_report_complete": bool(failure_report_ready),
        "registered_target_matrix_complete": bool(target_gate and len(evaluation_records) == 210),
        "failed_target_units": [FAILED_UNIT] if failure_report_ready else [],
        "successful_target_arrays_verified": 239 if failure_report_ready else None,
        "complete_comparison_models": failure_manifest["complete_comparison_models"] if failure_report_ready else [],
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "snapshot_scope": "downloaded receipt snapshot; not a live process assertion",
        "registered_new_training_units": 170, "registered_reuse_units": 40,
        "registered_evaluation_units": 210, "seeds": list(SEEDS), "folds": list(FOLDS),
        "cohort_batteries": 576, "input": "VIQ_and_point_mask_first100_provided_records",
        "physical_cycle_mapping_certified": False, "RUL_primary_loss": "user_confirmed_masked_MSE",
        "new_training_completed": len(complete_new), "authenticated_reuse_available": len(complete_reuse),
        "new_training_pending": 170 - len(complete_new), "target_evaluated": len(evaluation_records),
        "source_units_with_failed_attempts": source_failures,
        "failed_source_units_pending_resolution": len(source_failures),
        "all_source_complete": source_complete, "target_gate_locally_confirmed": bool(target_gate),
        "arm_locks_received": len(locks), "arm_locks_expected": 7,
        "per_arm": rows, "reuse_audit_summary": audit_summary,
        "code_snapshot_source": "DOWNLOADED_SERVER_SOURCE" if downloaded_source else "LOCAL_DRAFT_EXECUTION_IDENTITY_UNCONFIRMED",
        "source_code_arm_lock_bindings": source_bindings,
        "approved_numerical_compatibility_bindings": numerical_bindings,
        "executed_code_matches_locks": (all(not row["mismatched_published_code"] for row in source_bindings.values())
                                          if any(row["matched_published_code"] for row in source_bindings.values()) else None),
        "executed_code_hash_verification_scope": "included source files listed in received arm locks; missing dependencies and unlisted files remain separately identified",
        "publication_issues": delivery.issues,
    }
    delivery.write_json("PROGRESS.json", progress, "generated_registered_progress")
    table = ["| 模型 | 新训练完成／登记 | 认证复用／登记 | target评价／30 | source锁 |",
             "|---|---:|---:|---:|---|"]
    table += ["| {arm} | {completed_new}/{planned_new} | {authenticated_reuse}/{planned_reuse} | {target_evaluated}/30 | {lock} |".format(**row, lock="已收到" if row["source_lock_present"] else "尚未收到") for row in rows]
    audit_text = "复用审计尚未下载。"
    if audit_summary is not None:
        audit_text = ("复用审计记录可复用 " + str(audit_summary.get("reusable_units", "未登记"))
                      + " 个单元，独立重算 " + str(audit_summary.get("independently_recomputed_source_candidates", "未登记"))
                      + " 个 source 候选。selected checkpoint SHA 全部一致的记录为 "
                      + str(audit_summary.get("all_selected_checkpoint_hashes_match", "未登记")) + "。")
    text = ("# VIQ-only 10LODO baseline 有效性修复进度\n\n"
            + "**当前状态为 " + status + ("，失败交付报告已完成。**\n\n" if failure_report_ready else ("，登记训练、评价和最终报告均已完成。**\n\n" if final_report_ready else "，本文件是阶段性快照。**\n\n"))
            + "登记170次新增训练、40个认证复用，共210个主评价单元。七模型、十个原LODO任务，种子31415、2024、1234。固定576块电池、前100条VIQ与point mask及原合法标签支持。物理循环映射尚未认证。RUL-Mamba采用用户确认的masked MSE，原论文SMAPE仅保留为适配披露。\n\n"
            + "新增训练完成 " + str(len(complete_new)) + "/170，认证复用收到 " + str(len(complete_reuse))
            + "/40，target评价收到 " + str(len(evaluation_records)) + "/210，source锁收到 " + str(len(locks)) + "/7。\n\n"
            + ("SambaMixer-VIQ在SNL、seed1234存在1个目标前向数值失败。170项新增训练、40项认证复用与210项source验收均已完成。完整主表覆盖六类baseline和SR-111各30项评价，共210份数组；SambaMixer的29份成功数组另表保留，合计239份成功数组已通过独立复算。其完整10LODO三种子指标保留缺失。\n\n" if failure_report_ready else "")
            + "已记录失败尝试且尚未完成的source单元为 " + str(len(source_failures)) + "，失败尝试记录保留，这些单元计入待完成数量。\n\n"
            + ("RUL-Mamba采用已获用户授权并通过源训练GPU验收的LayerNorm局部数值兼容版本。仅对原算子输出非有限且输入、参数有限的情况，使用相同公式进行FP64计算后转回FP32。普通有限路径使用原算子，独立证书记录精度例外。\n\n" if numerical_bindings else "")
            + ("SambaMixer的局部同公式推理精度例外已获授权，GPU验收记录为拒绝。修复之后仍遇到已批准LayerNorm范围之外的BiSamba非有限输出，1个目标单元保留工程失败。授权与验收结果保存在数值兼容记录中。\n\n" if failure_report_ready else "")
            + "\n".join(table) + "\n\n## 已有复用证据\n\n" + audit_text
            + "本轮复用依据包括历史selected恢复、完整source选模历史和独立数组评分。进度文件保留真实支持数量及SHA认证摘要。\n\n"
            + "## 解释与交付边界\n\n"
            + ("失败交付清单绑定210份fit、210份source replay、209份target回执、30份SR-111参考回执和239份成功数组的认证摘要。逐域、逐种子、六窗口及同电池近远端结果保存在失败交付报告中。[中文报告](failure/FAILURE_REPORT_ZH.md)\n\n" if failure_report_ready else ("全部source选择与独立验收已封存，210个baseline与30个SR-111认证数组完成统一复算。[最终中文报告](final/FINAL_REPORT_ZH.md)保留逐域、逐种子、六窗口和同电池近远端结果。\n\n" if final_report_ready else "source训练、checkpoint选择及全部source验收封存后统一评价target。本构建器保留尚未收到的执行锁与结果状态，尚待最终预测结论。\n\n"))
            + "注册参数、官方原生预算和任务适配以逐臂执行锁与数值兼容证书为准。优势是统一native SOH单位、同信息预算和可追溯source选模。风险包括既有target研发曝光、官方结构的任务适配以及复用与新增种子的执行成本不同。\n\n"
            + "公开文件包含聚合回执、配置、执行锁、认证摘要和自写代码。具有明确许可的依赖保留源码、版权与许可证，其余官方源码通过固定提交与SHA下载。逐电池标识、标签、预测、原始数据、权重及运行日志保留在授权私有位置。\n\n"
            + "source_snapshot保存原始代码字节，逐文件记录CRLF／LF情况和SHA。文件与原执行锁SHA一致时明确记录对应模型，缺少SHA绑定的本地文件保留草稿状态。历史依赖文件未全部重复包含在本快照中，缺失清单独立保留。JSON公开版本经过脱敏，原始文件SHA与公开文件SHA分别登记。\n\n"
            + ("## 拓展思考\n\n当前主表使用完整六类baseline和SR-111的相同队列，数值失败来源的覆盖范围单列保存。\n\n" if failure_report_ready else "## 拓展思考\n\n本轮首先恢复对照的有效性。模型比较需要等待所有登记单元通过相同评价门。\n\n")
            + "## 你可能想知道\n\n40个复用单元无需重复训练，其使用条件由独立source认证决定。其历史更新量与本轮新增更新量分开记录。\n")
    delivery.write_bytes("README.md", text.encode("utf-8"), "generated_progress_report")
    delivery.write_bytes("PROGRESS.md", text.encode("utf-8"), "generated_progress_report")
    delivery.write_bytes(".gitattributes", b"*.json text eol=lf\n*.md text eol=lf\nsource_snapshot/** -text\n*.py -text\n*.sh -text\nfailure/*.csv -text\n", "generated_byte_identity_policy")
    manifest = {"status": status, "final_report": bool(final_report_ready), "files": delivery.files,
                "failure_report_complete": bool(failure_report_ready),
                "registered_target_matrix_complete": bool(target_gate and len(evaluation_records) == 210),
                "redactions": dict(delivery.removed), "issues": delivery.issues,
                "no_weights_arrays_logs_credentials": True,
                "third_party_source_policy": "licensed dependencies retain source and copyright; other official sources use pinned download manifests"}
    previous_path = delivery.output / "PUBLIC_ARTIFACT_MANIFEST.json"
    if previous_path.is_file():
        previous = load(previous_path)
        for relative in set(previous.get("files", {})) - set(delivery.files):
            stale = delivery.destination(relative)
            if stale.is_file():
                stale.unlink()
    previous_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": status, "completed_new": len(complete_new),
                      "authenticated_reuse": len(complete_reuse), "target_evaluated": len(evaluation_records),
                      "files": len(delivery.files), "issues": delivery.issues}, ensure_ascii=False))
    return progress


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=TASK_ROOT / "private/server_public")
    parser.add_argument("--output", type=Path, default=TASK_ROOT.parent / "PCSA/research/baseline_validity_repair_10lodo_v1")
    args = parser.parse_args()
    publish(args.source, args.output)


if __name__ == "__main__":
    main()

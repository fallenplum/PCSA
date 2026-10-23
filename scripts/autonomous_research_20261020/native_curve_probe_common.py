"""Independent formal Z/C/F identities and source-only, published-lock guards.

No data, checkpoint, optimizer or publication operation runs at import. The
registered held-label API remains deliberately absent. Existing qualification
and its eight synthetic steps are evidence, never a budget to execute again.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(Path(__file__).parent)]
from scripts.autonomous_research_20261020 import native_curve_probe_inputs as inputs
from scripts.autonomous_research_20261020 import reference_transfer_common as _legacy
from scripts.autonomous_research_20261020 import qualify_native_curve_probe_optimizer as synthetic
from scripts.autonomous_research_20261020.native_curve_probe_analysis import GATE_SPEC
from scripts.autonomous_research_20261020.reference_transfer_safe_io import SafeIO

NAME = inputs.NAME
PRIVATE, PUBLIC, REPORT = inputs.PRIVATE, inputs.PUBLIC, inputs.REPORT
LOCK = PUBLIC / "EXECUTION_LOCK.json"
old = inputs.old
SEEDS, MODES, ARMS = (42, 3407), ("Z", "C", "F"), ("Z", "C", "F")
PHASE_SEEDS = {"P0": 42, "P1": 3407}
READ_LOCK_SHA256 = "935d68bd5b36a0fcc702259cea7fd8678f559d7a48644e5815cf5fa9abee51ff"
INPUTS_READY_SHA256 = "e24a856318c5c61fcc62dd18df770f2cc4b6352d516bb76b04d6e972d79f045f"
SYNTHETIC_SHA256 = "8931a3569634665aec94d754f8fadde439c9fd70f15540527ee36b856e4392bd"
LOCK_STATUS = "FROZEN_NATIVE_CURVE_PROBE_FORMAL_SOURCE_V1"
SOURCE_STATUS = "COMPLETE_96_NATIVE_CURVE_SOURCE_UNSCORED"
SINGLE_GATE_CHECKS = frozenset(
    [f"{name}_vs_{control}" for control in ("H_STRONG", "Z", "C")
     for name in ("full_gain", "near_nonharm", "full_rmse", "battery_fraction")]
    + ["seven_simultaneous_domains", "three_simultaneous_tasks", "required_support_all_folds"])
CONTRACT = {
    "stage": NAME, "candidate": "F", "modes": list(MODES),
    "P0_seed": 42, "P0_fits": 96, "P1_conditional_seed": 3407, "P1_conditional_fits": 96,
    "maximum_new_fits": 192, "folds": 32, "trainable_parameters": 49056, "frozen_base_parameters": 93355,
    "optimizer": "AdamW", "lr": 3e-4, "weight_decay": 1e-4,
    "betas": [.9, .999], "eps": 1e-8, "other_optimizer_arguments": "recorded_torch_defaults",
    "batch_size": 32, "clip_norm": 1., "max_epochs": 40, "patience": 10,
    "loss": "original_masked_128_query_encoded_capacity_MSE_no_new_score_threshold",
    "selection": "fused_nonheld_source_validation_equal_domain_equal_battery_MAE_strict_earliest_tie",
    "query_count": 128, "query_positions": "torch_float32_linspace_100_4999_128",
    "query_label_indices": "numpy_float64_linspace_rint_nearest_even",
    "device": "CPU_FP32_no_AMP", "torch_threads": 1, "blas_threads": 1, "workers": 0,
    "formal_fit_concurrency": 1, "automatic_fit_retries": 0,
    "new_statistic_fits": 0, "real_source_debug_optimizer_steps": 0,
    "prior_independent_synthetic_optimizer_steps_spent": 8, "additional_synthetic_steps_allowed": 0,
    "inner_evaluations": 0, "outer_evaluations": 0, "held_labels_in_training": False,
    "held_scoring_requires_own_completed_published_96_unit_phase_barrier": True,
    "P1_requires_P0_unique_F_metric_execution_and_publication_pass": True,
}
IO = SafeIO(PRIVATE, PUBLIC, clean=old.clean)
read, jwrite, save_npz, save_torch = IO.read, IO.jwrite, IO.save_npz, IO.save_torch
sha, need, digest = inputs.sha, inputs.need, inputs.digest


def source_paths():
    names = (
        "scripts/autonomous_research_20261020/native_curve_probe_common.py",
        "scripts/autonomous_research_20261020/prepare_native_curve_probe_formal.py",
        "scripts/autonomous_research_20261020/run_native_curve_probe_formal.py",
        "scripts/autonomous_research_20261020/finalize_native_curve_probe_formal.py",
        "scripts/autonomous_research_20261020/drive_native_curve_probe_formal.py",
        "scripts/autonomous_research_20261020/native_curve_probe_analysis.py",
        "tests/test_native_curve_probe_common.py",
        "tests/test_prepare_native_curve_probe_formal.py",
        "tests/test_native_curve_probe_formal_runner.py",
        "tests/test_native_curve_probe_formal_finalizer.py",
        "tests/test_native_curve_probe_formal_driver.py",
        "tests/test_native_curve_probe_analysis.py",
        "scripts/autonomous_research_20261020/reference_transfer_common.py",
        "scripts/autonomous_research_20261020/prepare_reference_context_inputs.py",
        "scripts/autonomous_research_20261020/reference_transfer_analysis.py",
        "scripts/autonomous_research_20261020/finalize_reference_transfer.py",
    )
    return {**inputs.source_paths(), **{name: ROOT / name for name in synthetic.CODE_FILES},
            **{name: ROOT / name for name in names}}


def review_paths():
    return {name: REPORT / name for name in (
        "FORMAL_PROTOCOL.md", "FORMAL_PROTOCOL_REVIEW.md", "FORMAL_COMMON_STATIC_REVIEW.md",
        "FORMAL_RUNNER_STATIC_REVIEW.md", "FORMAL_FINALIZER_STATIC_REVIEW.md", "FORMAL_DRIVER_STATIC_REVIEW.md")}


def runtime_environment():
    return inputs.runtime_environment()


def identity():
    return {"source_sha256": {name: sha(path) for name, path in source_paths().items()},
            "review_sha256": {name: sha(path) for name, path in review_paths().items()},
            "acceptance_sha256": sha(REPORT / "FORMAL_ENGINEERING_ACCEPTANCE.json"),
            "environment": runtime_environment()}


def check_acceptance():
    acceptance = read(REPORT / "FORMAL_ENGINEERING_ACCEPTANCE.json")
    need(acceptance.get("status") == "PASS" and acceptance.get("source_sha256") ==
         {name: sha(path) for name, path in source_paths().items()}, "FORMAL_ORCHESTRATION_NOT_ACCEPTED")
    for name in ("real_array_reads", "checkpoint_deserializations", "optimizer_steps", "formal_fits"):
        need(type(acceptance.get(name)) is int and acceptance[name] == 0, "NEW_ORCHESTRATION_ENGINEERING_REQUIRES_ZERO_REAL_EXECUTION")
    need(acceptance.get("prior_synthetic_qualification_sha256") == SYNTHETIC_SHA256,
         "INDEPENDENT_PRIOR_SYNTHETIC_EVIDENCE_MUST_BE_EXPLICIT")


def verify_synthetic_qualification():
    path = PUBLIC / "SYNTHETIC_TRAINING_QUALIFICATION.json"
    need(sha(path) == SYNTHETIC_SHA256, "PRIOR_EIGHT_STEP_RESULT_CHANGED")
    qualified = read(path)
    need(qualified.get("status") == "PASS_EIGHT_STEP_SYNTHETIC_TRAINING_QUALIFICATION" and
         qualified.get("optimizer_step_attempts") == qualified.get("optimizer_step_calls_completed") == 8 and
         qualified.get("real_array_reads") == qualified.get("real_checkpoint_reads") ==
             qualified.get("real_source_debug_steps") == qualified.get("new_formal_fits") == 0 and
         qualified.get("synthetic_checkpoint_discarded") is True and qualified.get("synthetic_weights_retained_or_reused") is False and
         qualified.get("parameter_counts") == {"frozen_history": 93355, "total": 142411, "trainable": 49056},
         "PRIOR_SYNTHETIC_QUALIFICATION_NOT_COMPLETE_OR_BUDGET_CHANGED")
    need(set(qualified.get("code_sha256", {})) == set(synthetic.CODE_FILES), "PRIOR_SYNTHETIC_CODE_ALLOWLIST_CHANGED")
    for name, expected in qualified["code_sha256"].items():
        need(sha(ROOT / name) == expected, "PRIOR_SYNTHETIC_QUALIFIED_SOURCE_CHANGED")
    budget = REPORT / "SYNTHETIC_TRAINING_BUDGET.json"
    need(sha(budget) == qualified["budget_sha256"], "PRIOR_SYNTHETIC_REGISTERED_BUDGET_CHANGED")
    proof_path = PRIVATE / "SYNTHETIC_TRAINING_QUALIFICATION_PUBLICATION.json"
    proof = read(proof_path)
    inputs._publication(proof, SYNTHETIC_SHA256, "PRIOR_SYNTHETIC_RESULT_PUBLICATION_REQUIRED")
    return {"result_sha256": SYNTHETIC_SHA256, "budget_sha256": qualified["budget_sha256"],
            "publication_sha256": sha(proof_path), "completed_optimizer_steps": 8,
            "new_steps_allowed": 0, "code_sha256": qualified["code_sha256"]}


def _input_state():
    manifest, artifacts = inputs.verify_ready(READ_LOCK_SHA256)
    ready_path = PUBLIC / "INPUTS_READY.json"
    need(sha(ready_path) == INPUTS_READY_SHA256, "QUALIFIED_INPUTS_READY_CHANGED")
    ready = read(ready_path)
    read_lock = read(inputs.LOCK)
    binding = {"read_lock_sha256": READ_LOCK_SHA256, "input_ready_sha256": INPUTS_READY_SHA256,
        "read_manifest_sha256": read_lock["private_read_manifest_sha256"],
        "artifact_manifest_sha256": ready["private_artifact_manifest_sha256"],
        "native_pack_sha256": ready["native_pack_sha256"],
        "read_lock_publication_sha256": sha(PRIVATE / "READ_LOCK_PUBLICATION.json"),
        "input_ready_publication_sha256": sha(PRIVATE / "INPUTS_READY_PUBLICATION.json"),
        "qualified_source_sha256": read_lock["identity"]["source_sha256"],
        "qualified_review_sha256": read_lock["identity"]["review_sha256"],
        "auxiliary_initialization_sha256": artifacts["auxiliary_initialization_sha256"]}
    return manifest, artifacts, binding


def units(seeds=(42,), *, folds=None):
    seeds = tuple(seeds)
    need(seeds in ((42,), (3407,), (42, 3407)), "REGISTERED_ORDERED_SEEDS_REQUIRED")
    if folds is None:
        folds = read(PRIVATE / "READ_MANIFEST.json")["folds"]
    need([fold["fold_id"] for fold in folds] == [f"F{i:03d}" for i in range(1, 33)], "EXACT_32_EXISTING_FOLDS_REQUIRED")
    return [{"unit_id": f"{fold['fold_id']}__{mode}__seed{seed}",
             **{key: fold[key] for key in ("fold_id", "task", "held_domain")},
             "seed": seed, "mode": mode, "phase": "P0" if seed == 42 else "P1", "kind": "NATIVE_CURVE_PROBE"}
            for fold in folds for seed in seeds for mode in MODES]


def private_run(unit):
    name = unit.get("unit_id")
    need(isinstance(name, str) and re.fullmatch(r"F(?:00[1-9]|0[12][0-9]|03[0-2])__(?:Z|C|F)__seed(?:42|3407)", name),
         "EXACT_FORMAL_UNIT_PATH_REQUIRED")
    need(name == f"{unit['fold_id']}__{unit['mode']}__seed{unit['seed']}" and
         unit["phase"] == ("P0" if unit["seed"] == 42 else "P1"), "FORMAL_UNIT_PATH_IDENTITY_CHANGED")
    return PRIVATE / "runs" / name


def receipt_path(unit):
    return PUBLIC / private_run(unit).name / "source_receipt.json"


def phase_paths(phase):
    need(phase in PHASE_SEEDS, "REGISTERED_FORMAL_PHASE_REQUIRED")
    public, private = PUBLIC / phase, PRIVATE / phase
    return {"public": public, "private": private, "report": REPORT / phase,
            "barrier": public / "SOURCE_COMPLETION.json",
            "barrier_publication": private / "SOURCE_COMPLETION_PUBLICATION.json",
            "gate": public / "GATE_DECISION.json", "gate_publication": private / "GATE_DECISION_PUBLICATION.json",
            "finalization_done": private / "FINALIZATION_DONE.json",
            "finalization_execution": private / "FINALIZATION_EXECUTION_RECEIPT.json"}


def _unit_in_lock(lock, unit):
    need(unit in lock.get("P0_units", []) + lock.get("P1_conditional_units", []), "UNREGISTERED_FORMAL_UNIT")
    private_run(unit)


def _selected_map(manifest, artifacts):
    result = {}
    for item in manifest["selected_H"]:
        name = item["unit"]["unit_id"]
        result[name] = {key: item[key] for key in ("unit", "T", "tH", "source_receipt", "execution_receipt", "selected",
            "initial_state_sha256", "common_head_initial_sha256", "selected_state_sha256")}
        result[name]["auxiliary_initial_state_sha256"] = artifacts["auxiliary_initialization_sha256"][str(item["unit"]["seed"])]
    need(len(result) == 64, "EXACT_64_QUALIFIED_SELECTED_H_REQUIRED")
    return result


def artifact_reference(path, expected_sha, *, check_bytes=False):
    path = inputs._canonical_registered_path(path)
    need(path.is_relative_to(ROOT.resolve()) and inputs.valid_sha(expected_sha), "FORMAL_ARTIFACT_REFERENCE_OUTSIDE_WORKTREE")
    if check_bytes:
        need(sha(path) == expected_sha, "FORMAL_PLAN_REGISTERED_ARTIFACT_BYTES_CHANGED")
    return {"root": "WORKTREE", "path": path.relative_to(ROOT.resolve()).as_posix(), "sha256": expected_sha}


def source_target_binding(manifest, *, check_bytes=False):
    """Bind old fit/selection supervision metadata; never decode a label array."""
    inherited = manifest["metadata_bindings"]
    old_lock = inherited["old_lock"]
    data_ready = inherited["old_data_ready"]
    labels = inherited["old_label_manifest"]
    for entry, expected in ((old_lock, inputs.OLD_PUBLIC / "EXECUTION_LOCK.json"),
                            (data_ready, inputs.OLD_PUBLIC / "DATA_READY.json"),
                            (labels, inputs.OLD_PRIVATE / "SOURCE_LABEL_READ_MANIFEST.json")):
        need(sha(inputs._exact(entry, expected)) == entry["sha256"], "OLD_SOURCE_SUPERVISION_METADATA_CHANGED")
    need(old_lock["sha256"] == inputs.OLD_LOCK_SHA256, "OLD_SOURCE_SUPERVISION_LOCK_CHANGED")
    ready = read(inputs.OLD_PUBLIC / "DATA_READY.json")
    need(ready.get("status") == "READY_REFERENCE_TRANSFER_SOURCE_LABELS" and
         ready.get("lock_sha256") == old_lock["sha256"] and
         ready.get("private_label_manifest_sha256") == labels["sha256"] and
         set(ready["folds"]) == {fold["fold_id"] for fold in manifest["folds"]}, "OLD_SOURCE_SUPERVISION_NOT_FROZEN_READY")
    folds = {}
    for fold in manifest["folds"]:
        fid = fold["fold_id"]
        need(set(ready["folds"][fid]) == {"fit", "selection"}, "SOURCE_SUPERVISION_ONLY_FIT_AND_SELECTION_ALLOWED")
        folds[fid] = {}
        for role in ("fit", "selection"):
            registered = ready["folds"][fid][role]
            need(registered["count"] == len(fold["roles"][role]), "SOURCE_SUPERVISION_FOLD_COUNT_CHANGED")
            folds[fid][role] = artifact_reference(inputs.OLD_PRIVATE / "labels" / fid / f"{role}_labels.npz",
                                                   registered["sha256"], check_bytes=check_bytes)
    return {"old_lock_sha256": old_lock["sha256"], "old_lock": old_lock, "data_ready": data_ready,
            "label_read_manifest_sha256": labels["sha256"], "label_read_manifest": labels, "folds": folds}


def selected_h(lock, unit):
    _unit_in_lock(lock, unit)
    name = f"{unit['fold_id']}__H_STRONG__seed{unit['seed']}"
    value = lock["selected_H"][name]
    need(value["unit"]["fold_id"] == unit["fold_id"] and value["unit"]["seed"] == unit["seed"] and
         value["unit"]["task"] == unit["task"] and value["unit"]["held_domain"] == unit["held_domain"],
         "QUALIFIED_SELECTED_H_WRONG_FOLD_OR_SEED")
    return value


def verify_lock(*, require_publication=True):
    lock = read(LOCK)
    need(lock.get("schema") == "NATIVE_CURVE_PROBE_EXECUTION_LOCK_V1" and lock.get("status") == LOCK_STATUS and
         lock.get("contract") == CONTRACT and lock.get("gate_spec") == GATE_SPEC and
         lock.get("identity") == identity(), "FORMAL_EXECUTION_LOCK_IDENTITY_CHANGED")
    check_acceptance()
    manifest, artifacts, binding = _input_state()
    need(lock.get("input_binding") == binding and lock.get("selected_H") == _selected_map(manifest, artifacts) and
         lock.get("folds") == [inputs._fold_public(fold) for fold in manifest["folds"]] and
         lock.get("P0_units") == units((42,), folds=manifest["folds"]) and
         lock.get("P1_conditional_units") == units((3407,), folds=manifest["folds"]), "FORMAL_MATRIX_OR_QUALIFIED_INPUT_BINDING_CHANGED")
    need(lock.get("synthetic_qualification") == verify_synthetic_qualification(), "PRIOR_SYNTHETIC_QUALIFICATION_BINDING_CHANGED")
    need(lock.get("source_target_binding") == source_target_binding(manifest), "FORMAL_SOURCE_SUPERVISION_BINDING_CHANGED")
    for name in ("old_lock", "data_ready", "label_read_manifest"):
        entry = lock["source_target_binding"][name]
        expected = {"old_lock": inputs.OLD_PUBLIC / "EXECUTION_LOCK.json",
                    "data_ready": inputs.OLD_PUBLIC / "DATA_READY.json",
                    "label_read_manifest": inputs.OLD_PRIVATE / "SOURCE_LABEL_READ_MANIFEST.json"}[name]
        need(sha(inputs._exact(entry, expected)) == entry["sha256"], "REGISTERED_SOURCE_LABEL_METADATA_CHANGED")
    lock_sha = sha(LOCK)
    if require_publication:
        inputs._publication(read(PRIVATE / "EXECUTION_LOCK_PUBLICATION.json"), lock_sha, "PUBLISHED_NEW_FORMAL_EXECUTION_LOCK_REQUIRED")
    return lock, lock_sha


def registered_folds(lock):
    manifest_path = PRIVATE / "READ_MANIFEST.json"
    need(sha(manifest_path) == lock["input_binding"]["read_manifest_sha256"], "QUALIFIED_PRIVATE_FOLD_MANIFEST_CHANGED")
    manifest = read(manifest_path)
    need(lock["P0_units"] == units((42,), folds=manifest["folds"]) and
         lock["P1_conditional_units"] == units((3407,), folds=manifest["folds"]), "REGISTERED_PRIVATE_FOLD_MATRIX_CHANGED")
    return manifest["folds"]


def registered_fold(lock, unit):
    _unit_in_lock(lock, unit)
    matches = [fold for fold in registered_folds(lock) if fold["fold_id"] == unit["fold_id"]]
    need(len(matches) == 1 and all(matches[0][key] == unit[key] for key in ("task", "held_domain")), "REGISTERED_FORMAL_FOLD_CHANGED")
    return matches[0]


def _current(lock):
    current, current_sha = verify_lock()
    need(current == lock, "CURRENT_PUBLISHED_FORMAL_LOCK_REQUIRED")
    return current_sha


def _source_receipt(unit, lock_sha, row, *, check_artifacts):
    directory = private_run(unit)
    receipt_file = receipt_path(unit)
    need(sha(receipt_file) == row["source_receipt_sha256"], "FORMAL_SOURCE_RECEIPT_CHANGED")
    receipt = read(receipt_file)
    attempt = receipt.get("attempt", {})
    need(receipt.get("status") == "COMPLETE" and receipt.get("unit") == unit and receipt.get("lock_sha256") == lock_sha and
         attempt.get("formal_fit_attempts") == attempt.get("completed_formal_fits") == 1 and
         type(receipt.get("selected_epoch")) is int and type(receipt.get("completed_epochs")) is int and
         1 <= receipt["selected_epoch"] <= receipt["completed_epochs"] <= 40,
         "FORMAL_SOURCE_UNIT_INCOMPLETE_OR_RETRIED")
    execution_path = receipt_file.parent / "execution_receipt.json"
    need(receipt.get("execution_receipt_sha256") == row["execution_receipt_sha256"] == sha(execution_path), "FORMAL_EXECUTION_RECEIPT_CHANGED")
    execution = read(execution_path)
    need(execution.get("status") == "COMPLETE" and execution.get("unit") == unit and
         execution.get("lock_sha256") == lock_sha, "FORMAL_EXECUTION_NOT_LOGICALLY_COMPLETE")
    exit_path = receipt_file.parent / "PROCESS_EXIT_RECEIPT.json"
    need(sha(exit_path) == row["process_exit_receipt_sha256"], "FORMAL_EXTERNAL_EXIT_PROOF_CHANGED")
    exited = read(exit_path)
    need(exited.get("status") == "COMPLETE_EXIT_0" and type(exited.get("exit_code")) is int and exited["exit_code"] == 0 and
         exited.get("unit_id") == unit["unit_id"] and exited.get("lock_sha256") == lock_sha and
         exited.get("source_receipt_sha256") == row["source_receipt_sha256"], "ACTUAL_FORMAL_PROCESS_EXIT_ZERO_REQUIRED")
    publication_path = directory / "UNIT_PUBLICATION.json"
    need(sha(publication_path) == row["unit_publication_sha256"], "FORMAL_UNIT_PUBLICATION_PROOF_CHANGED")
    publication = read(publication_path)
    need(publication.get("status") == "REMOTE_VERIFIED" and publication.get("unit_id") == unit["unit_id"] and
         publication.get("lock_sha256") == lock_sha and publication.get("published_repository") == "fallenplum/PCSA" and
         isinstance(publication.get("remote_commit"), str) and re.fullmatch(r"[0-9a-f]{40}", publication["remote_commit"]) is not None and
         isinstance(publication.get("branch"), str) and bool(publication["branch"]) and
         publication.get("source_receipt_sha256") == row["source_receipt_sha256"] and
         publication.get("execution_receipt_sha256") == row["execution_receipt_sha256"] and
         publication.get("process_exit_receipt_sha256") == row["process_exit_receipt_sha256"], "ACTUAL_FORMAL_UNIT_REMOTE_PUBLICATION_REQUIRED")
    for filename, key in (("held_predictions.npz", "held_prediction_sha256"), ("selected.pt", "selected_checkpoint_sha256"),
                          ("last.pt", "last_checkpoint_sha256")):
        expected = receipt["private_artifact_sha256"][filename]
        need(row[key] == expected, "FORMAL_BARRIER_ARTIFACT_DECLARATION_CHANGED")
        if check_artifacts:
            need(sha(directory / filename) == expected, "FORMAL_COMPLETED_ARTIFACT_BYTES_CHANGED")
    return receipt


def verify_source_barrier(lock, phase, *, check_artifacts=True):
    lock_sha = _current(lock)
    paths = phase_paths(phase)
    barrier = read(paths["barrier"])
    expected_units = lock["P0_units"] if phase == "P0" else lock["P1_conditional_units"]
    need(barrier.get("schema") == "NATIVE_CURVE_FORMAL_SOURCE_BARRIER_V1" and barrier.get("status") == SOURCE_STATUS and
         barrier.get("phase") == phase and barrier.get("seed") == PHASE_SEEDS[phase] and
         barrier.get("lock_sha256") == lock_sha and barrier.get("completed_units") == barrier.get("completed_new_fits") == 96 and
         barrier.get("failed_units") == 0 and [row["unit"] for row in barrier.get("units", [])] == expected_units and
         len({row["unit"]["unit_id"] for row in barrier["units"]}) == 96,
         "OWN_FORMAL_PHASE_SOURCE_BARRIER_INCOMPLETE")
    for name in ("held_label_decodes", "held_scores_computed", "inner_evaluations", "outer_evaluations"):
        need(type(barrier.get(name)) is int and barrier[name] == 0, "FORMAL_SOURCE_BARRIER_MUST_PRECEDE_HELD_SCORES")
    barrier_sha = sha(paths["barrier"])
    inputs._publication(read(paths["barrier_publication"]), barrier_sha, "OWN_FORMAL_SOURCE_BARRIER_PUBLICATION_REQUIRED")
    for row in barrier["units"]:
        _source_receipt(row["unit"], lock_sha, row, check_artifacts=check_artifacts)
    return barrier, barrier_sha


def assert_phase_authorized(lock, phase):
    lock_sha = _current(lock)
    phase_paths(phase)
    if phase == "P0":
        return
    _, barrier_sha = verify_source_barrier(lock, "P0", check_artifacts=False)
    paths = phase_paths("P0")
    gate = read(paths["gate"])
    need(gate.get("schema") == "NATIVE_CURVE_FORMAL_GATE_DECISION_V1" and
         gate.get("status") == "PASS_NATIVE_CURVE_INFORMATION_QUALIFICATION_SEED42" and
         gate.get("phase") == "P0" and gate.get("seed") == 42 and gate.get("candidate") == "F" and
         gate.get("lock_sha256") == lock_sha and gate.get("source_barrier_sha256") == barrier_sha and
         gate.get("execution_validation") == "PASS" and gate.get("metric_gate", {}).get("status") == "PASS" and
         set(gate["metric_gate"].get("checks", {})) == SINGLE_GATE_CHECKS and
         all(value is True for value in gate["metric_gate"]["checks"].values()),
         "P1_REQUIRES_UNIQUE_F_ALL_P0_METRIC_AND_EXECUTION_GATES")
    gate_sha = sha(paths["gate"])
    inputs._publication(read(paths["gate_publication"]), gate_sha, "P0_GATE_REMOTE_PUBLICATION_REQUIRED")
    need(sha(paths["finalization_done"]) == gate.get("finalization_done_sha256"), "P0_FINALIZATION_DONE_CHANGED")
    done = read(paths["finalization_done"])
    need(done.get("status") == "COMPLETE" and done.get("lock_sha256") == lock_sha and done.get("phase") == "P0" and
         done.get("source_barrier_sha256") == barrier_sha and
         done.get("private_cell_records_sha256") == gate.get("private_cell_records_sha256") and
         sha(paths["private"] / "HELD_CELL_RECORDS.json") == done.get("private_cell_records_sha256") and
         sha(paths["public"] / "RESULTS.json") == done.get("results_sha256"), "P0_FINALIZATION_COMPLETION_CHAIN_CHANGED")
    proof = read(paths["finalization_execution"])
    need(proof.get("status") == "COMPLETE_EXIT_0" and type(proof.get("exit_code")) is int and proof["exit_code"] == 0 and
         proof.get("lock_sha256") == lock_sha and proof.get("phase") == "P0" and
         proof.get("gate_sha256") == gate_sha and proof.get("source_barrier_sha256") == barrier_sha and
         proof.get("finalization_done_sha256") == gate["finalization_done_sha256"], "ACTUAL_P0_FINALIZER_EXIT_ZERO_REQUIRED")


def _guard_unit(lock, unit):
    _unit_in_lock(lock, unit)
    assert_phase_authorized(lock, unit["phase"])
    return registered_fold(lock, unit)


def load_unit_data(lock, unit):
    fold = _guard_unit(lock, unit)
    original = read(inputs.OLD_PUBLIC / "EXECUTION_LOCK.json")
    baseline = selected_h(lock, unit)["unit"]
    result = []
    for role in ("fit", "selection"):
        entry = lock["source_target_binding"]["folds"][fold["fold_id"]][role]
        expected = inputs.OLD_PRIVATE / "labels" / fold["fold_id"] / f"{role}_labels.npz"
        need(sha(inputs._exact(entry, expected)) == entry["sha256"], "FROZEN_SOURCE_SUPERVISION_BYTES_CHANGED")
        values = inputs.load_fold_prefixes(READ_LOCK_SHA256, fold["fold_id"], role)
        labels = _legacy.read_label_packs(original, baseline, role)
        need(np.array_equal(values["ids"], labels["ids"]) and np.array_equal(values["domains"], labels["domains"]),
             "FORMAL_SOURCE_INPUT_LABEL_ORDER_CHANGED")
        need(values["ids"].tolist() == fold["roles"][role] and
             labels["target"].shape == labels["mask"].shape == (len(values["ids"]), 5000) and
             labels["target"].dtype == np.float32 and labels["mask"].dtype == np.bool_, "FORMAL_SOURCE_LABEL_SCHEMA_CHANGED")
        values.update(target=labels["target"], mask=labels["mask"])
        result.append(values)
    return tuple(result)


def load_held_inputs(lock, unit):
    fold = _guard_unit(lock, unit)
    values = inputs.load_fold_prefixes(READ_LOCK_SHA256, fold["fold_id"], "held")
    need("target" not in values and "mask" not in values and values.get("role") == "source-held-inputs" and
         values["ids"].tolist() == fold["roles"]["held"], "HELD_PREFIX_API_FORBIDS_LABELS")
    return values


def build_for_unit(lock, unit):
    _guard_unit(lock, unit)
    import torch
    from src.models.native_curve_information_probe import NativeCurveInformationProbe
    bound = selected_h(lock, unit)
    model = NativeCurveInformationProbe(unit["seed"])
    need(old.state_sha(model.base) == bound["initial_state_sha256"] and
         old.state_sha(model.base.common_head.state_dict()) == bound["common_head_initial_sha256"], "FORMAL_H_INITIALIZATION_CHANGED")
    aux = old.state_sha({name: value for name, value in model.state_dict().items() if not name.startswith("base.")})
    need(aux == bound["auxiliary_initial_state_sha256"], "FORMAL_AUX_NOT_QUALIFIED_INITIALIZATION")
    path = inputs._exact(bound["selected"], inputs.OLD_PRIVATE / "runs" / bound["unit"]["unit_id"] / "selected.pt")
    need(sha(path) == bound["selected"]["sha256"], "FORMAL_SELECTED_H_HASH_CHANGED_BEFORE_LOAD")
    with inputs.open_shared_read(path) as stream:
        checkpoint = torch.load(stream, map_location="cpu", weights_only=False)
    inputs._validate_checkpoint(checkpoint, bound)
    model.base.load_state_dict(checkpoint["model_state"], strict=True)
    del checkpoint
    model.eval()
    need(old.state_sha(model.base) == bound["selected_state_sha256"] and not model.base.training and
         all(not p.requires_grad and p.grad is None for p in model.base.parameters()) and
         model.parameter_counts() == {"total": 142411, "trainable": 49056, "frozen_history": 93355}, "FORMAL_FROZEN_H_REUSE_CHANGED")
    model._native_formal_binding = {"unit_id": unit["unit_id"], "base_selected_state_sha256": bound["selected_state_sha256"],
        "auxiliary_initial_state_sha256": aux, "old_complete_checkpoint_deserializations": 1,
        "old_embedded_optimizer_rng_deserialized_but_not_applied": True}
    return model

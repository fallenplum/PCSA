"""Independent H/aux gradient-route audit identities and source-only inputs.

Importing this module never installs an overlay, opens data, loads a checkpoint,
or publishes. The original reference-transfer module and its paths are never
mutated. The sole array reader is its already-guarded prefix/source-label API.
This stage has no held-label API and cannot score held predictions.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(Path(__file__).parent)]
from scripts.autonomous_research_20261020 import reference_transfer_common as legacy
from scripts.autonomous_research_20261020.reference_transfer_safe_io import SafeIO, open_shared_read

old = legacy.old
NAME = "h_aux_route_audit_v1"
PRIVATE = ROOT / ".cache/autonomous_research_20261020" / NAME
PUBLIC = ROOT / "results/autonomous_research_20261020" / NAME
REPORT = ROOT / "report/autonomous_research_20261020" / NAME
LOCK = PUBLIC / "EXECUTION_LOCK.json"
ARMS = ("I_H", "I_MR", "J_MR")
SEEDS = (42, 3407)
OLD_LOCK_SHA256 = "7f096290660e5d8f567d38d842af1c9355cdb78333eb819bb2e35238c176dfda"
IO = SafeIO(PRIVATE, PUBLIC, clean=old.clean)
read, jwrite, save_npz, save_torch = IO.read, IO.jwrite, IO.save_npz, IO.save_torch
CONTRACT = {
    "stage": NAME, "new_neural_fits": 192, "reused_H_STRONG_fits": 64,
    "execution_units": 192, "arms": list(ARMS), "seeds": list(SEEDS),
    "optimizer": "two_disjoint_AdamW", "lr": 3e-4, "weight_decay": 1e-4,
    "optimizer_other_arguments": "torch_defaults", "clip_norm_each_group": 1.,
    "batch_size": 32, "device": "CPU_FP32", "threads": 1,
    "loss": "same_masked_128_query_encoded_MSE_for_base_and_fused",
    "base_route_ISOLATED": "gradient_LH", "base_route_JOINT": "0.5*(gradient_LH+gradient_LF)",
    "auxiliary_route": "gradient_LF", "hidden_to_auxiliary": "stop_gradient_in_all_arms",
    "paired_batch_update_optimizer_steps": 2, "new_early_stopping": False,
    "epoch_count": "matched_old_H_STRONG_completed_epochs_T_exact",
    "common_checkpoint": "matched_old_H_STRONG_selected_epoch_tH",
    "own_selected": "fused_source_selection_equal_domain_battery_MAE_strict_improvement_earliest_tie",
    "history_width": 100, "auxiliary_width": 300,
    "I_H_auxiliary": "tile_masked_H_three_times",
    "MR_auxiliary": "old_HMR_masked_features400_columns_100_400",
    "source_normalizer_refits": 0, "held_label_decodes": 0, "held_scores": 0,
    "inner_evaluations": 0, "outer_evaluations": 0,
    "real_source_debug_optimizer_updates": 0, "formal_synthetic_optimizer_updates": 0,
    "engineering_synthetic_optimizer_step_calls_spent": 8,
    "automatic_fit_retries": 0,
    "isolated_old_equality_scope": "initial_selected_tH_and_last_T_not_historical_every_step",
}


def need(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def sha(path):
    digest = hashlib.sha256()
    with open_shared_read(path) as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def runtime_environment():
    return legacy.runtime_environment()


def source_paths():
    names = (
        "scripts/autonomous_research_20261020/h_aux_route_common.py",
        "scripts/autonomous_research_20261020/run_h_aux_route_audit.py",
        "scripts/autonomous_research_20261020/prepare_h_aux_route_audit.py",
        "scripts/autonomous_research_20261020/drive_h_aux_route_audit.py",
        "scripts/autonomous_research_20261020/qualify_h_aux_route_optimizer.py",
        "scripts/autonomous_research_20261020/h_aux_route_analysis.py",
        "scripts/autonomous_research_20261020/finalize_h_aux_route_audit.py",
        "tests/test_h_aux_route_runner.py",
        "tests/test_h_aux_route_analysis.py",
        "src/models/h_aux_route_audit/__init__.py",
        "src/models/h_aux_route_audit/model.py",
        "tests/test_h_aux_route_model.py",
        "scripts/autonomous_research_20261020/reference_transfer_common.py",
        "scripts/autonomous_research_20261020/reference_transfer_analysis.py",
        "scripts/autonomous_research_20261020/finalize_reference_transfer.py",
        "scripts/autonomous_research_20261020/reference_transfer_safe_io.py",
        "scripts/run_autonomous_capacity_baselines.py",
        "src/models/c_raw_information_baselines/model.py",
    )
    return {name: ROOT / name for name in names}


def units(folds=None):
    if folds is None:
        folds = legacy.read(legacy.input_paths()["read_manifest"])["folds"]
    output = []
    for fold in folds:
        for seed in SEEDS:
            for arm in ARMS:
                output.append({"unit_id": f"{fold['fold_id']}__{arm}__seed{seed}",
                               "fold_id": fold["fold_id"], "task": fold["task"],
                               "held_domain": fold["held_domain"], "arm": arm, "seed": seed,
                               "kind": "H_AUX_ROUTE", "route": "JOINT" if arm == "J_MR" else "ISOLATED"})
    return output


def old_unit(unit, group="H_STRONG"):
    return {"fold_id": unit["fold_id"], "task": unit["task"], "held_domain": unit["held_domain"],
            "seed": unit["seed"], "kind": "MLP", "group": group,
            "unit_id": f"{unit['fold_id']}__{group}__seed{unit['seed']}"}


def private_run(unit):
    name = unit["unit_id"]
    need(Path(name).name == name and name not in ("", ".", ".."), "UNSAFE_ROUTE_UNIT_ID")
    return PRIVATE / "runs" / name


def receipt_path(unit):
    return PUBLIC / private_run(unit).name / "source_receipt.json"


def _old_receipt(unit, *, verify_artifacts):
    baseline = old_unit(unit)
    path = legacy.receipt_path(baseline)
    receipt = read(path)
    need(receipt.get("status") == "COMPLETE" and receipt.get("unit") == baseline and
         receipt.get("lock_sha256") == OLD_LOCK_SHA256, "OLD_H_STRONG_NOT_COMPLETE_OR_CHANGED")
    attempt = receipt.get("attempt", {})
    need(attempt.get("formal_fit_attempts") == attempt.get("completed_formal_fits") == 1 and
         receipt.get("completed_epochs") == attempt.get("completed_epochs") and
         isinstance(receipt.get("selected_epoch"), int) and
         1 <= receipt["selected_epoch"] <= receipt["completed_epochs"] <= 40,
         "OLD_H_STRONG_T_OR_SELECTED_EPOCH_INVALID")
    artifacts = receipt.get("private_artifact_sha256", {})
    required = {"selected.pt", "last.pt", "orders.json", "history.json", "gradient.json", "DONE.json", "CLAIM.json",
                "ledger.json", "replay.json", "held_replay.json", "held_predictions.npz",
                "validation_predictions_labels_masks.npz", "validation_metrics.json"}
    need(required <= set(artifacts), "OLD_H_STRONG_REUSE_ARTIFACT_MISSING")
    need(all(Path(name).name == name for name in artifacts), "OLD_REUSE_UNSAFE_ARTIFACT_NAME")
    execution = path.parent / "execution_receipt.json"
    need(sha(execution) == receipt.get("execution_receipt_sha256"), "OLD_H_STRONG_EXECUTION_CHANGED")
    if verify_artifacts:
        for name, expected in artifacts.items():
            need(sha(legacy.private_run(baseline) / name) == expected, "OLD_H_STRONG_REUSE_ARTIFACT_CHANGED")
    return receipt


def collect_old_binding(*, verify_artifacts=False):
    """Metadata plus opaque byte hashes only; no np.load/torch.load here."""
    original, original_sha = legacy.verify_lock()
    need(original_sha == OLD_LOCK_SHA256, "ORIGINAL_REFERENCE_TRANSFER_LOCK_CHANGED")
    manifest, _, input_binding = legacy.verified_inputs(check_artifacts=True)
    completion_path = legacy.PUBLIC / "SOURCE_COMPLETION.json"
    complete = read(completion_path)
    need(complete.get("status") == "COMPLETE_288_UNITS_416_FITS_UNSCORED" and
         complete.get("lock_sha256") == original_sha and complete.get("completed_units") == 288 and
         complete.get("completed_formal_fits") == 416, "ORIGINAL_416_SOURCE_COMPLETION_REQUIRED")
    barrier_units = {item["unit"]["unit_id"]: item for item in complete.get("units", [])}
    need(len(barrier_units) == 288, "ORIGINAL_SOURCE_BARRIER_MATRIX_CHANGED")
    reuse = {}
    for item in units(manifest["folds"]):
        key = old_unit(item)["unit_id"]
        if key in reuse:
            continue
        receipt = _old_receipt(item, verify_artifacts=verify_artifacts)
        receipt_sha = sha(legacy.receipt_path(old_unit(item)))
        need(barrier_units[key]["source_receipt_sha256"] == receipt_sha,
             "OLD_REUSE_RECEIPT_NOT_IN_ORIGINAL_SOURCE_BARRIER")
        reuse[key] = {"source_receipt_sha256": receipt_sha,
                      "execution_receipt_sha256": receipt["execution_receipt_sha256"],
                      "artifacts_sha256": receipt["private_artifact_sha256"],
                      "T": receipt["completed_epochs"], "tH": receipt["selected_epoch"],
                      "initial_state_sha256": receipt["initial_state_sha256"],
                      "common_head_initial_sha256": receipt["common_head_initial_sha256"],
                      "selected_state_sha256": receipt["selected_state_sha256"]}
    need(len(reuse) == 64, "EXACT_64_H_STRONG_REUSE_REQUIRED")
    return {"old_lock_sha256": original_sha, "old_source_completion_sha256": sha(completion_path),
            "old_data_ready_sha256": sha(legacy.PUBLIC / "DATA_READY.json"),
            "old_source_label_manifest_sha256": original["private_label_read_manifest_sha256"],
            "input_qualification_sha256": input_binding, "H_STRONG_reuse": reuse}


def initial_identity(seed):
    from src.models.h_aux_route_audit import HAuxRouteAudit
    model = HAuxRouteAudit(seed)
    return {"state_sha256": old.state_sha(model), "base_state_sha256": old.state_sha(model.base),
            "base_head_sha256": old.state_sha(model.base.common_head.state_dict()),
            "structure_sha256": hashlib.sha256(json.dumps(
                [(name, list(value.shape), str(value.dtype)) for name, value in model.state_dict().items()],
                separators=(",", ":")).encode("utf-8")).hexdigest(),
            "parameters": sum(p.numel() for p in model.parameters()),
            "base_parameters": sum(p.numel() for p in model.base_parameters()),
            "auxiliary_parameters": sum(p.numel() for p in model.auxiliary_parameters())}


def verify_lock(*, require_publication=True):
    lock = read(LOCK)
    need(lock.get("schema") == "H_AUX_ROUTE_AUDIT_EXECUTION_LOCK_V1" and
         lock.get("status") == "FROZEN_H_AUX_ROUTE_SOURCE_FUNCTION_AUDIT" and
         lock.get("contract") == CONTRACT, "WRONG_OR_CHANGED_H_AUX_ROUTE_LOCK")
    need(lock.get("environment") == runtime_environment(), "H_AUX_ROUTE_ENVIRONMENT_CHANGED")
    paths = source_paths()
    need(set(lock.get("code_sha256", {})) == set(paths), "H_AUX_ROUTE_CODE_ALLOWLIST_CHANGED")
    for name, path in paths.items():
        need(sha(path) == lock["code_sha256"][name], "H_AUX_ROUTE_CODE_CHANGED")
    need(sha(REPORT / "PROTOCOL.md") == lock.get("protocol_sha256") and
         sha(REPORT / "ENGINEERING_ACCEPTANCE.json") == lock.get("acceptance_sha256"),
         "H_AUX_ROUTE_PROTOCOL_OR_ACCEPTANCE_CHANGED")
    accepted = read(REPORT / "ENGINEERING_ACCEPTANCE.json")
    need(accepted.get("status") == "PASS" and accepted.get("source_sha256") == lock["code_sha256"] and
         accepted.get("real_source_debug_steps") == accepted.get("new_formal_fits") == 0 and
         accepted.get("synthetic_optimizer_step_calls") == 8,
         "H_AUX_ROUTE_ACCEPTANCE_NOT_PASS_OR_BUDGET_CHANGED")
    qualification_path = PUBLIC / "SYNTHETIC_OPTIMIZER_QUALIFICATION.json"
    need(sha(qualification_path) == lock.get("synthetic_qualification_sha256"), "SYNTHETIC_QUALIFICATION_CHANGED")
    qualification = read(qualification_path)
    need(qualification.get("status") == "PASS_EIGHT_STEP_SYNTHETIC_QUALIFICATION" and
         qualification.get("optimizer_step_attempts") == qualification.get("optimizer_step_calls_completed") == 8 and
         qualification.get("real_array_reads") == qualification.get("new_formal_fits") ==
         qualification.get("real_source_debug_steps") == 0 and
         qualification.get("synthetic_weights_retained_or_reused") is False,
         "EXACT_EIGHT_STEP_SYNTHETIC_QUALIFICATION_REQUIRED")
    for name, expected in qualification.get("code_sha256", {}).items():
        need(name in paths and sha(paths[name]) == expected, "SYNTHETIC_QUALIFIED_CODE_CHANGED")
    need(set(qualification.get("code_sha256", {})) == {
        "scripts/autonomous_research_20261020/qualify_h_aux_route_optimizer.py",
        "src/models/h_aux_route_audit/model.py", "src/models/c_raw_information_baselines/model.py"},
        "SYNTHETIC_QUALIFICATION_CODE_IDENTITY_INCOMPLETE")
    scoring = lock.get("old_scoring_binding", {})
    need(scoring == {"old_finalization_done_sha256": sha(legacy.PUBLIC / "FINALIZATION_DONE.json"),
                     "old_held_cell_records_sha256": sha(legacy.PRIVATE / "HELD_CELL_RECORDS.json")},
         "OLD_SCORING_ARTIFACT_IDENTITY_CHANGED")
    binding = collect_old_binding()
    need(lock.get("old_binding") == binding, "H_AUX_ROUTE_OLD_SOURCE_BINDING_CHANGED")
    expected_units = units()
    need(len(expected_units) == 192 and lock.get("units") == expected_units,
         "EXACT_192_ROUTE_UNITS_REQUIRED")
    need(set(lock.get("initialization", {})) == {str(seed) for seed in SEEDS}, "ROUTE_INITIALIZATION_SEEDS_CHANGED")
    lock_sha = sha(LOCK)
    if require_publication:
        publication = read(PRIVATE / "EXECUTION_LOCK_PUBLICATION.json")
        need(publication.get("sha256") == lock_sha and isinstance(publication.get("remote_head"), str) and
             len(publication["remote_head"]) == 40, "PUBLISHED_NEW_EXECUTION_LOCK_REQUIRED")
    return lock, lock_sha


def old_baseline(unit, lock, *, verify_artifacts=True):
    need(unit in lock["units"], "UNREGISTERED_ROUTE_UNIT")
    receipt = _old_receipt(unit, verify_artifacts=verify_artifacts)
    bound = lock["old_binding"]["H_STRONG_reuse"][old_unit(unit)["unit_id"]]
    need(sha(legacy.receipt_path(old_unit(unit))) == bound["source_receipt_sha256"] and
         receipt["private_artifact_sha256"] == bound["artifacts_sha256"] and
         receipt["completed_epochs"] == bound["T"] and receipt["selected_epoch"] == bound["tH"],
         "MATCHED_H_STRONG_REUSE_CHANGED")
    return receipt, bound


def _guard(lock, unit):
    current, current_sha = verify_lock()
    need(current == lock and unit in current["units"], "REGISTERED_CURRENT_ROUTE_LOCK_REQUIRED")
    return legacy.read(legacy.LOCK), current_sha


def load_inputs(lock, unit, role):
    """Only qualified prefixes; no labels are accepted or returned."""
    need(role in ("fit", "selection", "held"), "REGISTERED_SOURCE_PREFIX_ROLE_REQUIRED")
    original, _ = _guard(lock, unit)
    values = legacy.load_inputs(original, old_unit(unit), role)
    all_features = legacy.load_inputs(original, old_unit(unit, "HMR"), role)
    for name in ("ids", "domains", "z100", "soh_encoded"):
        need(np.array_equal(values[name], all_features[name]), "OLD_H_AND_MR_PREFIX_ALIGNMENT_CHANGED")
    need(values["S"].shape[1] == 100 and all_features["S"].shape[1] == 400 and
         np.array_equal(values["S"], all_features["S"][:, :100]), "OLD_MASKED_HMR_HISTORY_CHANGED")
    h = np.ascontiguousarray(values.pop("S"), dtype=np.float32)
    aux = np.tile(h, (1, 3)) if unit["arm"] == "I_H" else all_features["S"][:, 100:400]
    values.update(H=h, auxiliary=np.ascontiguousarray(aux, dtype=np.float32))
    return values


def load_unit_data(lock, unit):
    original, _ = _guard(lock, unit)
    output = []
    for role in ("fit", "selection"):
        values = load_inputs(lock, unit, role)
        labels = legacy.read_label_packs(original, old_unit(unit), role)
        need(np.array_equal(values["ids"], labels["ids"]) and np.array_equal(values["domains"], labels["domains"]),
             "OLD_SOURCE_INPUT_LABEL_ORDER_CHANGED")
        values.update(target=labels["target"], mask=labels["mask"])
        output.append(values)
    return tuple(output)


def load_held_inputs(lock, unit):
    return load_inputs(lock, unit, "held")


def build_for_unit(lock, unit):
    from src.models.h_aux_route_audit import HAuxRouteAudit
    need(unit in lock["units"], "UNREGISTERED_ROUTE_MODEL_UNIT")
    expected = lock["initialization"][str(unit["seed"])]
    need(initial_identity(unit["seed"]) == expected, "H_AUX_ROUTE_INITIALIZATION_CHANGED")
    reused = lock["old_binding"]["H_STRONG_reuse"][old_unit(unit)["unit_id"]]
    need(expected["base_state_sha256"] == reused["initial_state_sha256"] and
         expected["base_head_sha256"] == reused["common_head_initial_sha256"],
         "BASE_INITIALIZATION_DIFFERS_FROM_OLD_H_STRONG")
    return HAuxRouteAudit(unit["seed"])


def write_io_receipt(path):
    IO.write_receipt(path)

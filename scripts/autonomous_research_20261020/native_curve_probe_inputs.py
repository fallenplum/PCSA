"""Independently locked, bounded native-prefix and selected-H qualification.

Importing this module performs no data/weight read, preparation, fit or overlay.
``plan`` hashes a specific old-artifact allowlist without numerical decodes.
``qualify`` requires that new read lock's publication, then performs only its
registered prefix/state equivalence checks. No target/scoring/training API is
provided. Full old checkpoints are trusted, SHA-bound local products: their
embedded optimizer/RNG are deserialized, but never restored or applied.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(Path(__file__).parent)]
from scripts.autonomous_research_20261020 import native_curve_prefix_features as features
from scripts.autonomous_research_20261020.reference_transfer_safe_io import SafeIO, open_shared_read
import run_autonomous_capacity_baselines as old

NAME = "native_curve_information_probe_v1"
PRIVATE = ROOT / ".cache/autonomous_research_20261020" / NAME
PUBLIC = ROOT / "results/autonomous_research_20261020" / NAME
REPORT = ROOT / "report/autonomous_research_20261020" / NAME
LOCK = PUBLIC / "READ_LOCK.json"
HCLD_ROOT = ROOT.parent / "_hcld_observation_dynamics_worktree"
SOURCE_ROOT = HCLD_ROOT / "dataset/hcld_causal_v1"
OLD_PRIVATE = ROOT / ".cache/autonomous_research_20261020/reference_transfer_v1"
OLD_PUBLIC = ROOT / "results/autonomous_research_20261020/reference_transfer_v1"
QUAL_PRIVATE = ROOT / ".cache/autonomous_research_20261020/reference_context_qualification_v1"
QUAL_PUBLIC = ROOT / "results/autonomous_research_20261020/reference_context_qualification_v1"
ROUTE_PRIVATE = ROOT / ".cache/autonomous_research_20261020/h_aux_route_audit_v1"
ROUTE_PUBLIC = ROOT / "results/autonomous_research_20261020/h_aux_route_audit_v1"
OLD_LOCK_SHA256 = "7f096290660e5d8f567d38d842af1c9355cdb78333eb819bb2e35238c176dfda"
ROUTE_LOCK_SHA256 = "1a95e917d1270bf57c48a8a703843d6e302a966726d349ca6c9705a933a8f4c6"
ROUTE_BARRIER_SHA256 = "803348c5b8ac0050de92eea85c8764a1b32c1bb3d640f4408e5a062cd60000ed"
SEEDS = (42, 3407)
ROLES = ("fit", "selection", "held")
PREFIX_FIELDS = ("RAW", "point_valid", "coverage", "soh_real", "soh_encoded")
GLOBAL_FIELDS = PREFIX_FIELDS + ("ids", "domains")
OLD_INPUT_FIELDS = ("S", "soh_encoded", "z100", "ids", "domains")
READ_STATUS = "FROZEN_NATIVE_CURVE_PREFIX_AND_SELECTED_H_READ_PLAN_V1"
READY_STATUS = "COMPLETE_NATIVE_PREFIX_SELECTED_H_QUALIFICATION_V1"
CONTRACT = {
    "stage": NAME, "fold_count": 32, "unique_native_prefixes": 576,
    "seeds": list(SEEDS), "roles": list(ROLES), "selected_H_models": 64,
    "native_fields": list(PREFIX_FIELDS), "global_pack_fields": list(GLOBAL_FIELDS),
    "old_role_pack_fields": list(OLD_INPUT_FIELDS), "old_role_packs": 96,
    "source_scaler_jsons": 32, "derived_scaler_fields": ["keep"],
    "old_selection_archive_fields": ["queries"], "old_selection_archives": 64,
    "old_complete_checkpoint_deserializations": 64,
    "new_untrained_state_deserializations": 1, "checkpoint_deserializations": 65,
    "old_embedded_optimizer_and_rng_deserialized_but_not_applied": True,
    "source_selection_batch_size": 32, "fixed_fit_rows": "first_two_original_role_order",
    "initial_ZCF_forward_calls": 192, "untrained_roundtrip_forward_calls": 1,
    "device": "CPU_FP32_no_AMP", "torch_threads": 1, "blas_threads": 1,
    "qualify_workers": 1, "statistic_fits": 0, "formal_fits": 0,
    "optimizer_constructions": 0, "optimizer_restores": 0, "optimizer_steps": 0,
    "backward_calls": 0, "label_array_decodes": 0, "held_model_forwards": 0,
    "risk_computations": 0, "inner_outer_array_reads": 0, "automatic_retries": 0,
}
IO = SafeIO(PRIVATE, PUBLIC, clean=old.clean)
read, jwrite = IO.read, IO.jwrite


def need(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def sha(path):
    result = hashlib.sha256()
    with open_shared_read(path) as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _relative(value):
    need(isinstance(value, str) and bool(value) and not Path(value).is_absolute()
         and not PureWindowsPath(value).drive and "\\" not in value
         and ".." not in PurePosixPath(value).parts
         and value == PurePosixPath(value).as_posix(), "NONCANONICAL_RELATIVE_PATH")
    return value


def _entry(path, expected_sha=None):
    path = _canonical_registered_path(path)
    if path.is_relative_to(SOURCE_ROOT.resolve()):
        alias, root = "HCLD_C_V1", SOURCE_ROOT.resolve()
    else:
        alias, root = "WORKTREE", ROOT.resolve()
        need(path.is_relative_to(root) and path != root, "ARTIFACT_PATH_OUTSIDE_ALLOWLIST_ROOT")
    actual = sha(path)
    need(expected_sha is None or actual == expected_sha, "REGISTERED_ARTIFACT_HASH_CHANGED")
    return {"root": alias, "path": path.relative_to(root).as_posix(), "sha256": actual}


def _resolve(entry):
    need(isinstance(entry, dict) and set(entry) == {"root", "path", "sha256"}
         and valid_sha(entry["sha256"]), "ARTIFACT_ENTRY_SCHEMA_CHANGED")
    roots = {"WORKTREE": ROOT.resolve(), "HCLD_C_V1": SOURCE_ROOT.resolve()}
    need(entry["root"] in roots, "UNKNOWN_ARTIFACT_ROOT")
    root = roots[entry["root"]]
    path = (root / _relative(entry["path"])).resolve()
    need(path.is_relative_to(root) and path != root, "ARTIFACT_RESOLVED_OUTSIDE_ROOT")
    return path


def _exact(entry, expected):
    path = _resolve(entry)
    need(path == _canonical_registered_path(expected), "ARTIFACT_NOT_EXACT_REGISTERED_PATH")
    return path


def _canonical_registered_path(path):
    """Resolve approved roots, rejecting a redirected inner cell/unit path."""
    path = Path(path)
    for root in (SOURCE_ROOT, ROOT):
        if path.is_relative_to(root):
            expected = root.resolve() / path.relative_to(root)
            need(expected.resolve() == expected, "REGISTERED_PATH_SYMLINK_OR_REDIRECT")
            return expected
    raise RuntimeError("ARTIFACT_PATH_OUTSIDE_ALLOWLIST_ROOT")


def _trace_path(uid, trace, kind):
    need(kind in ("prefix", "receipt") and isinstance(uid, str) and bool(uid),
         "ONLY_PREFIX_AND_RECEIPT_TRACES_ALLOWED")
    need(isinstance(trace, dict) and set(trace) == {"path", "sha256"}
         and valid_sha(trace["sha256"]), "PREFIX_TRACE_SCHEMA_CHANGED")
    expected = (SOURCE_ROOT.resolve() / "private_cells" / hashlib.sha256(uid.encode()).hexdigest()
                / {"prefix": "prefix.npz", "receipt": "receipt.json"}[kind])
    path = (SOURCE_ROOT / _relative(trace["path"])).resolve()
    need(expected.resolve() == expected and expected.is_relative_to((SOURCE_ROOT / "private_cells").resolve()) and
         path == expected and path.is_relative_to(SOURCE_ROOT.resolve()), "WRONG_NATIVE_TRACE_PATH")
    return path


def source_paths():
    names = (
        "scripts/autonomous_research_20261020/native_curve_probe_inputs.py",
        "tests/test_native_curve_probe_inputs.py",
        "scripts/autonomous_research_20261020/native_curve_prefix_features.py",
        "tests/test_native_curve_prefix_features.py",
        "src/models/native_curve_information_probe/__init__.py",
        "src/models/native_curve_information_probe/model.py",
        "tests/test_native_curve_information_probe.py",
        "src/models/c_raw_information_baselines/__init__.py",
        "src/models/c_raw_information_baselines/model.py",
        "scripts/autonomous_research_20261020/reference_context_features.py",
        "scripts/autonomous_research_20261020/c_raw_information_features.py",
        "scripts/autonomous_research_20261020/reference_transfer_safe_io.py",
        "scripts/run_autonomous_capacity_baselines.py",
    )
    return {**{name: ROOT / name for name in names},
            "HCLD_WORKTREE/scripts/hcld_data.py": HCLD_ROOT / "scripts/hcld_data.py"}


def review_paths():
    return {name: REPORT / name for name in (
        "READ_PROTOCOL.md", "READ_GUARD_REVIEW.md", "PREFIX_FEATURES_STATIC_REVIEW.md",
        "INPUT_SCRIPT_STATIC_REVIEW.md")}


def runtime_environment():
    return old_environment()


def old_environment():
    import torch
    return {"python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__,
            "numeric_device_contract": "CPU_FP32_no_AMP"}


def identity():
    return {"source_sha256": {name: sha(path) for name, path in source_paths().items()},
            "review_sha256": {name: sha(path) for name, path in review_paths().items()},
            "acceptance_sha256": sha(REPORT / "READ_ENGINEERING_ACCEPTANCE.json"),
            "environment": runtime_environment()}


def check_acceptance():
    accepted = read(REPORT / "READ_ENGINEERING_ACCEPTANCE.json")
    need(accepted.get("status") == "PASS" and accepted.get("source_sha256") ==
         {name: sha(path) for name, path in source_paths().items()}, "NEW_READ_ENGINEERING_NOT_ACCEPTED")
    for name in ("real_array_reads", "checkpoint_deserializations", "optimizer_steps", "formal_fits"):
        need(type(accepted.get(name)) is int and accepted[name] == 0, "ENGINEERING_REAL_CONSUMPTION_NOT_ZERO")


def _metadata_paths():
    return {
        "route_lock": ROUTE_PUBLIC / "EXECUTION_LOCK.json",
        "route_barrier": ROUTE_PUBLIC / "SOURCE_COMPLETION.json",
        "route_barrier_publication": ROUTE_PRIVATE / "SOURCE_COMPLETION_PUBLICATION.json",
        "old_lock": OLD_PUBLIC / "EXECUTION_LOCK.json",
        "old_barrier": OLD_PUBLIC / "SOURCE_COMPLETION.json",
        "old_barrier_publication": OLD_PRIVATE / "SOURCE_COMPLETION_PUBLICATION.json",
        "old_data_ready": OLD_PUBLIC / "DATA_READY.json",
        "old_data_ready_publication": OLD_PRIVATE / "DATA_READY_PUBLICATION.json",
        "old_label_manifest": OLD_PRIVATE / "SOURCE_LABEL_READ_MANIFEST.json",
        "read_lock": QUAL_PUBLIC / "READ_LOCK.json",
        "inputs_ready": QUAL_PUBLIC / "INPUTS_READY.json",
        "verification": QUAL_PUBLIC / "INPUT_VERIFICATION.json",
        "read_manifest": QUAL_PRIVATE / "READ_MANIFEST.json",
        "artifact_manifest": QUAL_PRIVATE / "ARTIFACT_MANIFEST.json",
        "done": QUAL_PRIVATE / "DONE.json",
    }


def _old_unit(fold, seed):
    need(seed in SEEDS and re.fullmatch(r"F(?:00[1-9]|0[12][0-9]|03[0-2])", fold["fold_id"]),
         "UNREGISTERED_OLD_UNIT")
    return {"fold_id": fold["fold_id"], "task": fold["task"], "held_domain": fold["held_domain"],
            "seed": seed, "kind": "MLP", "group": "H_STRONG",
            "unit_id": f"{fold['fold_id']}__H_STRONG__seed{seed}"}


def _roles(fold, cells):
    need(set(fold["roles"]) == set(ROLES), "EXACT_FIT_SELECTION_HELD_ROLES_REQUIRED")
    sets = []
    for role in ROLES:
        members = fold["roles"][role]
        need(isinstance(members, list) and len(members) >= (2 if role == "fit" else 1)
             and len(set(members)) == len(members) and all(uid in cells for uid in members),
             "INVALID_ROLE_MEMBERSHIP")
        need(all((cells[uid]["domain"] == fold["held_domain"]) == (role == "held") for uid in members),
             "HELD_DOMAIN_ENTERED_FIT_OR_SELECTION")
        sets.append(set(members))
    need(not any(sets[i] & sets[j] for i in range(3) for j in range(i)), "FOLD_ROLE_OVERLAP")


def _publication(value, expected, reason):
    need(value.get("sha256") == expected, reason)
    commit = value.get("remote_head", value.get("verified_commit"))
    need(isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit) is not None, reason)


def collect_plan_manifest():
    """Specific metadata + opaque allowlist byte hashes only; no array loader."""
    paths = _metadata_paths()
    entries = {name: _entry(path, {"route_lock": ROUTE_LOCK_SHA256,
                                  "route_barrier": ROUTE_BARRIER_SHA256,
                                  "old_lock": OLD_LOCK_SHA256}.get(name))
               for name, path in paths.items() if name != "old_label_manifest"}
    docs = {name: read(path) for name, path in paths.items() if name != "old_label_manifest"}
    route, barrier, previous = docs["route_lock"], docs["route_barrier"], docs["old_lock"]
    need(route.get("status") == "FROZEN_H_AUX_ROUTE_SOURCE_FUNCTION_AUDIT" and
         barrier.get("status") == "COMPLETE_192_NEW_64_REUSED_UNSCORED" and
         barrier.get("lock_sha256") == ROUTE_LOCK_SHA256 and barrier.get("completed_new_fits") == 192 and
         barrier.get("reused_H_STRONG_fits") == 64, "CLOSED_ROUTE_IDENTITIES_REQUIRED")
    _publication(docs["route_barrier_publication"], ROUTE_BARRIER_SHA256, "ROUTE_SOURCE_BARRIER_NOT_PUBLISHED")
    binding = route["old_binding"]
    need(binding["old_lock_sha256"] == OLD_LOCK_SHA256 and
         previous.get("status") == "FROZEN_REFERENCE_TRANSFER_SOURCE_DOMAIN_HELD" and
         previous.get("environment") == runtime_environment() and
         previous["input_qualification_sha256"] == binding["input_qualification_sha256"],
         "OLD_REFERENCE_LOCK_BINDING_CHANGED")
    for name in ("read_lock", "inputs_ready", "verification", "read_manifest", "artifact_manifest", "done"):
        need(entries[name]["sha256"] == binding["input_qualification_sha256"][name],
             "OLD_INPUT_METADATA_BINDING_CHANGED")
    entries["old_label_manifest"] = _entry(paths["old_label_manifest"], binding["old_source_label_manifest_sha256"])
    need(previous["private_label_read_manifest_sha256"] == binding["old_source_label_manifest_sha256"] and
         entries["old_barrier"]["sha256"] == binding["old_source_completion_sha256"] and
         entries["old_data_ready"]["sha256"] == binding["old_data_ready_sha256"], "OLD_SOURCE_BINDING_CHANGED")
    old_barrier = docs["old_barrier"]
    need(old_barrier.get("status") == "COMPLETE_288_UNITS_416_FITS_UNSCORED" and
         old_barrier.get("lock_sha256") == OLD_LOCK_SHA256 and old_barrier.get("completed_units") == 288 and
         old_barrier.get("completed_formal_fits") == 416, "ORIGINAL_SOURCE_BARRIER_INCOMPLETE")
    _publication(docs["old_barrier_publication"], entries["old_barrier"]["sha256"], "OLD_SOURCE_BARRIER_NOT_PUBLISHED")
    data_ready = docs["old_data_ready"]
    need(data_ready.get("status") == "READY_REFERENCE_TRANSFER_SOURCE_LABELS" and
         data_ready.get("lock_sha256") == OLD_LOCK_SHA256 and
         data_ready["private_label_manifest_sha256"] == binding["old_source_label_manifest_sha256"],
         "ORIGINAL_DATA_READY_BINDING_CHANGED")
    _publication(docs["old_data_ready_publication"], entries["old_data_ready"]["sha256"], "OLD_DATA_READY_NOT_PUBLISHED")
    qlock, ready, verification, manifest, artifacts, done = (docs[name] for name in
        ("read_lock", "inputs_ready", "verification", "read_manifest", "artifact_manifest", "done"))
    need(qlock.get("status") == "FROZEN_REFERENCE_CONTEXT_PREFIX_READ_PLAN" and
         ready.get("status") == "COMPLETE_32_FOLD_PREFIX_INPUT_QUALIFICATION" and
         verification.get("status") == "PASS_SAVED_PREFIX_INPUT_VERIFICATION" and
         ready["read_lock_sha256"] == entries["read_lock"]["sha256"] == verification["read_lock_sha256"] and
         qlock["private_read_manifest_sha256"] == entries["read_manifest"]["sha256"] and
         ready["private_artifact_manifest_sha256"] == entries["artifact_manifest"]["sha256"] and
         done["inputs_ready_sha256"] == entries["inputs_ready"]["sha256"] == verification["inputs_ready_sha256"] and
         done["artifact_manifest_sha256"] == entries["artifact_manifest"]["sha256"] and
         done["read_lock_sha256"] == entries["read_lock"]["sha256"] and
         ready["identity"] == qlock["identity"] and
         ready["parent_lock_sha256"] == qlock["parent_lock_sha256"] == manifest["parent_lock_sha256"] and
         ready["source_contract_binding_sha256"] == qlock["source_contract_binding_sha256"] and
         ready["fold_count"] == verification["verified_folds"] == 32 and
         verification["verified_artifact_hashes"] == 160 and
         artifacts["consumption"] == ready["consumption"] == done["consumption"],
         "OLD_PREFIX_QUALIFICATION_CHAIN_CHANGED")
    old_folds, old_cells = manifest["folds"], manifest["source_cells"]
    need(len(old_folds) == 32 and [f["fold_id"] for f in old_folds] == [f"F{i:03d}" for i in range(1, 33)] and
         len(old_cells) == 576 and manifest["source_root_alias"] == "HCLD_C_V1", "EXACT_EXISTING_FOLDS_AND_CELLS_REQUIRED")
    by_fold = {f["fold_id"]: f for f in artifacts["folds"]}
    need(len(by_fold) == 32 and len(artifacts["folds"]) == 32, "DUPLICATE_OR_MISSING_ARTIFACT_FOLD")
    cells = {}
    for uid, cell in old_cells.items():
        need(cell["battery_id"] == uid and isinstance(cell["domain"], str) and bool(cell["domain"]), "SOURCE_CELL_IDENTITY_CHANGED")
        traces = {}
        for kind in ("prefix", "receipt"):
            trace = cell["traces"][kind]
            path = _trace_path(uid, trace, kind)
            need(sha(path) == trace["sha256"], "REGISTERED_NATIVE_TRACE_HASH_CHANGED")
            traces[kind] = dict(trace)
        cells[uid] = {"battery_id": uid, "domain": cell["domain"], "traces": traces}
    folds = []
    for fold in old_folds:
        _roles(fold, cells)
        item = by_fold[fold["fold_id"]]
        need(item["roles"] == fold["roles"] and item["task"] == fold["task"] and
             item["held_domain"] == fold["held_domain"] and item["membership_sha256"] == digest(fold["roles"]) and
             item["statistic_fit_membership_sha256"] == digest(fold["roles"]["fit"]), "OLD_FOLD_MEMBERSHIP_CHANGED")
        fit_sha = hashlib.sha256("\n".join(sorted(fold["roles"]["fit"])).encode()).hexdigest()
        need(item["source_scaler_fit_ids_sha256"] == fit_sha, "FOLD_SCALER_FIT_IDENTITY_CHANGED")
        directory = QUAL_PRIVATE / "data" / fold["fold_id"]
        bound = {name: _entry(directory / name, item["artifacts_sha256"][name]) for name in
                 ("source_scaler.json", "derived_scaler.npz", *(f"{role}_inputs.npz" for role in ROLES))}
        folds.append({**{key: fold[key] for key in ("fold_id", "task", "held_domain", "roles")},
                      "membership_sha256": item["membership_sha256"], "fit_ids_sha256": fit_sha,
                      "keep_sha256": item["keep_sha256"], "source_scaler": bound["source_scaler.json"],
                      "derived_keep": bound["derived_scaler.npz"],
                      "old_inputs": {role: bound[f"{role}_inputs.npz"] for role in ROLES}})
    barrier_units = {row["unit"]["unit_id"]: row for row in old_barrier["units"]}
    need(len(barrier_units) == len(old_barrier["units"]) == 288, "OLD_BARRIER_UNITS_DUPLICATED_OR_MISSING")
    units = []
    for fold in folds:
        for seed in SEEDS:
            unit = _old_unit(fold, seed)
            name = unit["unit_id"]
            bound = binding["H_STRONG_reuse"][name]
            receipt_path = OLD_PUBLIC / name / "source_receipt.json"
            receipt_entry = _entry(receipt_path, bound["source_receipt_sha256"])
            receipt = read(receipt_path)
            attempt = receipt.get("attempt", {})
            need(receipt.get("status") == "COMPLETE" and receipt.get("unit") == unit and
                 receipt.get("lock_sha256") == OLD_LOCK_SHA256 and receipt.get("input_dim") == 100 and
                 receipt.get("trainable_parameters") == 93355 and
                 receipt.get("completed_epochs") == bound["T"] and receipt.get("selected_epoch") == bound["tH"] and
                 type(bound["tH"]) is int and 1 <= bound["tH"] <= bound["T"] <= 40 and
                 attempt.get("formal_fit_attempts") == attempt.get("completed_formal_fits") == 1 and
                 receipt["private_artifact_sha256"] == bound["artifacts_sha256"] and
                 receipt["selected_state_sha256"] == bound["selected_state_sha256"] and
                 receipt["initial_state_sha256"] == bound["initial_state_sha256"] and
                 receipt["common_head_initial_sha256"] == bound["common_head_initial_sha256"] and
                 receipt["execution_receipt_sha256"] == bound["execution_receipt_sha256"] and
                 barrier_units[name]["unit"] == unit and
                 barrier_units[name]["source_receipt_sha256"] == receipt_entry["sha256"], "SELECTED_H_SOURCE_RECEIPT_CHANGED")
            init = previous["initialization"]["H_STRONG"][str(seed)]
            need(init["state_sha256"] == bound["initial_state_sha256"] and
                 init["head_sha256"] == bound["common_head_initial_sha256"], "OLD_H_INITIALIZATION_BINDING_CHANGED")
            execution_path = OLD_PUBLIC / name / "execution_receipt.json"
            execution_entry = _entry(execution_path, bound["execution_receipt_sha256"])
            execution = read(execution_path)
            need(execution.get("status") == "COMPLETE" and execution.get("unit") == unit and
                 execution.get("lock_sha256") == OLD_LOCK_SHA256, "SELECTED_H_EXECUTION_CHANGED")
            run = OLD_PRIVATE / "runs" / name
            units.append({"unit": unit, "T": bound["T"], "tH": bound["tH"],
                          "source_receipt": receipt_entry, "execution_receipt": execution_entry,
                          "selected": _entry(run / "selected.pt", bound["artifacts_sha256"]["selected.pt"]),
                          "selection_queries": _entry(run / "validation_predictions_labels_masks.npz",
                              bound["artifacts_sha256"]["validation_predictions_labels_masks.npz"]),
                          **{key: bound[key] for key in ("initial_state_sha256", "common_head_initial_sha256", "selected_state_sha256")}})
    need(len(units) == len(binding["H_STRONG_reuse"]) == 64, "EXACT_64_SELECTED_H_REQUIRED")
    need({fold["task"] for fold in folds} == set(old.TASKS), "OLD_TASK_SET_CHANGED")
    need(previous["query_positions"] == old.query_positions().tolist() and
         previous["contract"]["selection"] ==
             "nonheld_source_validation_equal_domain_battery_MAE_strict_improvement",
         "ORIGINAL_QUERY_OR_SELECTION_CONTRACT_CHANGED")
    return {"schema": "NATIVE_CURVE_READ_MANIFEST_V1", "source_root_alias": "HCLD_C_V1",
            "metadata_bindings": entries, "source_cells": cells, "native_ids": sorted(cells),
            "folds": folds, "selected_H": units,
            "query_positions": previous["query_positions"],
            "source_selection_rule": previous["contract"]["selection"]}


def _fold_public(fold):
    return {**{key: fold[key] for key in ("fold_id", "task", "held_domain", "membership_sha256")},
            "role_counts": {role: len(fold["roles"][role]) for role in ROLES}}


def plan():
    need(not any(path.exists() for path in (LOCK, PRIVATE / "READ_MANIFEST.json", PRIVATE / "QUALIFICATION_CLAIM.json")),
         "EXISTING_NATIVE_READ_PLAN_DO_NOT_OVERWRITE")
    check_acceptance()
    frozen = identity()
    manifest = collect_plan_manifest()
    need(identity() == frozen, "READ_IMPLEMENTATION_CHANGED_DURING_PLAN")
    jwrite(PRIVATE / "READ_MANIFEST.json", manifest)
    lock = {"schema": "NATIVE_CURVE_READ_LOCK_V1", "status": READ_STATUS, "contract": CONTRACT,
            "identity": frozen, "private_read_manifest_sha256": sha(PRIVATE / "READ_MANIFEST.json"),
            "old_route_lock_sha256": ROUTE_LOCK_SHA256, "old_route_barrier_sha256": ROUTE_BARRIER_SHA256,
            "old_reference_lock_sha256": OLD_LOCK_SHA256,
            "metadata_binding_sha256": {name: entry["sha256"] for name, entry in manifest["metadata_bindings"].items()},
            "folds": [_fold_public(fold) for fold in manifest["folds"]],
            "unique_native_prefixes": len(manifest["source_cells"]),
            "selected_H_units": [item["unit"]["unit_id"] for item in manifest["selected_H"]],
            "source_only": True, "historical_development_exposure_retained": True,
            "outer_sealed": True, "scientific_scope": "read qualification only, not training or effects",
            "plan_numeric_array_decodes": 0, "plan_checkpoint_deserializations": 0,
            "new_formal_fits": 0, "optimizer_steps": 0}
    jwrite(LOCK, lock)
    return lock


def verify_read_lock(expected_lock_sha, *, require_publication=True):
    need(valid_sha(expected_lock_sha) and sha(LOCK) == expected_lock_sha, "EXPECTED_NEW_READ_LOCK_SHA_CHANGED")
    lock = read(LOCK)
    need(lock.get("schema") == "NATIVE_CURVE_READ_LOCK_V1" and lock.get("status") == READ_STATUS
         and lock.get("contract") == CONTRACT and lock.get("identity") == identity(), "NEW_READ_LOCK_IDENTITY_CHANGED")
    check_acceptance()
    if require_publication:
        _publication(read(PRIVATE / "READ_LOCK_PUBLICATION.json"), expected_lock_sha,
                     "NEW_READ_LOCK_PUBLICATION_REQUIRED")
    path = PRIVATE / "READ_MANIFEST.json"
    need(sha(path) == lock["private_read_manifest_sha256"], "NEW_PRIVATE_READ_MANIFEST_CHANGED")
    manifest = read(path)
    need(manifest.get("schema") == "NATIVE_CURVE_READ_MANIFEST_V1" and
         lock["metadata_binding_sha256"] == {name: entry["sha256"] for name, entry in manifest["metadata_bindings"].items()} and
         lock["folds"] == [_fold_public(fold) for fold in manifest["folds"]] and
         len(manifest["source_cells"]) == lock["unique_native_prefixes"] == 576 and
         manifest["native_ids"] == sorted(manifest["source_cells"]) and
         [fold["fold_id"] for fold in manifest["folds"]] == [f"F{i:03d}" for i in range(1, 33)] and
         lock["selected_H_units"] == [row["unit"]["unit_id"] for row in manifest["selected_H"]] and
         len(set(lock["selected_H_units"])) == len(lock["selected_H_units"]) == 64,
         "NEW_MANIFEST_MATRIX_CHANGED")
    metadata_paths = _metadata_paths()
    need(set(manifest["metadata_bindings"]) == set(metadata_paths), "NEW_METADATA_ALLOWLIST_CHANGED")
    for name, entry in manifest["metadata_bindings"].items():
        need(sha(_exact(entry, metadata_paths[name])) == entry["sha256"], "INHERITED_METADATA_CHANGED_AFTER_PLAN")
    for fold in manifest["folds"]:
        _roles(fold, manifest["source_cells"])
    return lock, manifest


def counters():
    return {
        "native_prefix_open_attempts": 0, "unique_native_prefixes_decoded": 0,
        "native_field_decodes": {name: 0 for name in PREFIX_FIELDS},
        "global_pack_open_attempts": 0, "global_pack_field_decodes": {name: 0 for name in GLOBAL_FIELDS},
        "source_scaler_json_reads": 0, "derived_keep_open_attempts": 0, "derived_keep_decodes": 0,
        "old_role_pack_open_attempts": 0, "old_role_field_decodes": {name: 0 for name in OLD_INPUT_FIELDS},
        "old_selection_pack_open_attempts": 0, "old_selection_queries_decoded": 0,
        "checkpoint_load_attempts": 0, "checkpoint_deserializations": 0,
        "old_complete_checkpoint_deserializations": 0, "untrained_state_deserializations": 0,
        "old_embedded_optimizer_states_deserialized": 0, "old_embedded_rng_states_deserialized": 0,
        "source_selection_base_forward_calls": 0, "initial_reference_base_forward_calls": 0,
        "initial_ZCF_forward_calls": 0, "untrained_roundtrip_forward_calls": 0,
        "source_selection_units_verified": 0, "folds_verified": 0,
        "statistic_fits": 0, "formal_fits": 0, "optimizer_constructions": 0,
        "optimizer_restores": 0, "optimizer_steps": 0, "backward_calls": 0,
        "label_array_decodes": 0, "held_model_forwards": 0, "risk_computations": 0,
        "inner_outer_array_reads": 0, "automatic_retries": 0,
    }


def _decode_fields(path, expected_sha, names, *, counter, open_key, decode_key, exact_members=False):
    """NPZ members are lazy: never decode unspecified historical fields."""
    need(sha(path) == expected_sha, "REGISTERED_NPZ_HASH_CHANGED_BEFORE_DECODE")
    counter[open_key] += 1
    with open_shared_read(path) as stream, np.load(stream, allow_pickle=False) as pack:
        need(len(pack.files) == len(set(pack.files)) and set(names) <= set(pack.files)
             and (not exact_members or set(names) == set(pack.files)),
             "REGISTERED_NPZ_MEMBER_SCHEMA_CHANGED")
        result = {}
        for name in names:
            result[name] = pack[name].copy()
            if isinstance(counter[decode_key], dict):
                counter[decode_key][name] += 1
            else:
                counter[decode_key] += 1
    return result


def _load_scaler(fold, count):
    directory = QUAL_PRIVATE / "data" / fold["fold_id"]
    source_path = _exact(fold["source_scaler"], directory / "source_scaler.json")
    need(sha(source_path) == fold["source_scaler"]["sha256"], "SOURCE_SCALER_HASH_CHANGED")
    count["source_scaler_json_reads"] += 1
    scaler = read(source_path)
    need(scaler.get("train_ids_sha256") == fold["fit_ids_sha256"] ==
         hashlib.sha256("\n".join(sorted(fold["roles"]["fit"])).encode()).hexdigest(),
         "SOURCE_SCALER_WRONG_FIT_MEMBERS")
    path = _exact(fold["derived_keep"], directory / "derived_scaler.npz")
    keep = _decode_fields(path, fold["derived_keep"]["sha256"], ("keep",), counter=count,
                          open_key="derived_keep_open_attempts", decode_key="derived_keep_decodes")["keep"]
    need(keep.shape == (400,) and keep.dtype == np.bool_ and
         hashlib.sha256(keep.tobytes()).hexdigest() == fold["keep_sha256"], "OLD_KEEP_IDENTITY_CHANGED")
    return scaler, keep


def _rows_from_pack(pack, manifest, fold, role):
    need(role in ROLES and fold in manifest["folds"], "REGISTERED_FOLD_AND_ROLE_REQUIRED")
    need(set(pack) == set(GLOBAL_FIELDS) and pack["ids"].tolist() == manifest["native_ids"] and
         pack["domains"].tolist() == [manifest["source_cells"][uid]["domain"] for uid in manifest["native_ids"]],
         "GLOBAL_PACK_IDENTITY_CHANGED")
    index = {uid: i for i, uid in enumerate(manifest["native_ids"])}
    return [{"battery_id": uid, "fold_role": role,
             **{name: pack[name][index[uid]] for name in PREFIX_FIELDS}}
            for uid in fold["roles"][role]]


def _transform_role(pack, manifest, fold, role, scaler, keep):
    rows = _rows_from_pack(pack, manifest, fold, role)
    values = features.transform_native_prefixes(rows, scaler)
    values["S"][:, ~keep[:100]] = 0
    ids = fold["roles"][role]
    values.update(ids=np.asarray(ids, dtype=str),
                  domains=np.asarray([manifest["source_cells"][uid]["domain"] for uid in ids], dtype=str),
                  role={"fit": "source-train", "selection": "source-val", "held": "source-held-inputs"}[role])
    return values


def _compare_old_inputs(values, fold, role, count):
    path = _exact(fold["old_inputs"][role], QUAL_PRIVATE / "data" / fold["fold_id"] / f"{role}_inputs.npz")
    previous = _decode_fields(path, fold["old_inputs"][role]["sha256"], OLD_INPUT_FIELDS, counter=count,
                              open_key="old_role_pack_open_attempts", decode_key="old_role_field_decodes")
    n = len(fold["roles"][role])
    for name, shape in {"S": (n, 100), "soh_encoded": (n, 100), "z100": (n,), "ids": (n,), "domains": (n,)}.items():
        need(previous[name].shape == shape, "OLD_PREFIX_ROLE_SHAPE_CHANGED")
        if name in ("ids", "domains"):
            need(previous[name].dtype.kind in "US" and np.array_equal(previous[name], values[name]),
                 "OLD_PREFIX_ROLE_ID_OR_DOMAIN_CHANGED")
        else:
            need(previous[name].dtype == np.float32 and np.isfinite(previous[name]).all(), "OLD_PREFIX_ROLE_NUMERIC_CHANGED")
    # Old stored S was not keep-masked; the model-facing H is masked only here.
    return previous


def _validate_state(state):
    import torch
    shapes = {"extractor.0.weight": (335, 100), "extractor.0.bias": (335,),
              "extractor.2.weight": (128, 335), "extractor.2.bias": (128,),
              "common_head.weight": (128, 128), "common_head.bias": (128,), "query_positions": (128,)}
    need(isinstance(state, dict) and set(state) == set(shapes), "SELECTED_H_EXACT_STATE_KEYS_REQUIRED")
    for name, shape in shapes.items():
        value = state[name]
        need(isinstance(value, torch.Tensor) and tuple(value.shape) == shape and value.dtype == torch.float32
             and value.device.type == "cpu" and bool(torch.isfinite(value).all()), "SELECTED_H_STATE_SCHEMA_CHANGED")
    need(torch.equal(state["query_positions"], old.query_positions()), "SELECTED_H_QUERY_GRID_CHANGED")


def _validate_checkpoint(checkpoint, item):
    state = checkpoint.get("model_state")
    _validate_state(state)
    need(checkpoint.get("unit") == item["unit"] and checkpoint.get("lock_sha256") == OLD_LOCK_SHA256 and
         checkpoint.get("epoch") == item["tH"] and
         checkpoint.get("initial_state_sha256") == item["initial_state_sha256"] and
         checkpoint.get("common_head_initial_sha256") == item["common_head_initial_sha256"] and
         old.state_sha(state) == checkpoint.get("model_state_sha256") == item["selected_state_sha256"],
         "SELECTED_H_CHECKPOINT_IDENTITY_CHANGED")
    need("optimizer_state" in checkpoint and "rng" in checkpoint, "EXPECTED_COMPLETE_OLD_CHECKPOINT_REQUIRED")


def _base_replay(model, selection, item, count):
    import torch
    unit = item["unit"]
    expected = OLD_PRIVATE / "runs" / unit["unit_id"] / "validation_predictions_labels_masks.npz"
    path = _exact(item["selection_queries"], expected)
    queries = _decode_fields(path, item["selection_queries"]["sha256"], ("queries",), counter=count,
                             open_key="old_selection_pack_open_attempts", decode_key="old_selection_queries_decoded")["queries"]
    n = len(selection["S"])
    need(queries.shape == (n, 128) and queries.dtype == np.float32 and np.isfinite(queries).all(),
         "OLD_SELECTION_QUERY_SCHEMA_CHANGED")
    with torch.no_grad():
        for start in range(0, n, 32):
            count["source_selection_base_forward_calls"] += 1
            got = model.base(torch.from_numpy(selection["S"][start:start + 32]),
                             torch.from_numpy(selection["z100"][start:start + 32])).numpy()
            need(np.array_equal(got, queries[start:start + 32]), "SELECTED_H_SOURCE_SELECTION_REPLAY_NOT_EXACT")
    count["source_selection_units_verified"] += 1


def _initial_checks(model, fit, count):
    import torch
    from src.models.native_curve_information_probe import numeric_slots
    tensors = {name: torch.from_numpy(fit[name][:2]) for name in ("S", "RAW", "point_valid", "z100")}
    with torch.no_grad():
        count["initial_reference_base_forward_calls"] += 1
        expected = model.base(tensors["S"], tensors["z100"])
        last = None
        for mode in ("Z", "C", "F"):
            count["initial_ZCF_forward_calls"] += 1
            got = model(tensors["S"], numeric_slots(tensors["RAW"], tensors["point_valid"], mode),
                        tensors["point_valid"], tensors["z100"])
            need(torch.equal(got["base"], expected) and torch.equal(got["fused"], expected) and
                 torch.equal(got["residual"], torch.zeros_like(expected)), "INITIAL_ZCF_NOT_EXACT_SELECTED_H")
            last = got["fused"].clone()
    return tensors, last


def _qualify_models(fold, selected, fit, selection, count, seed_aux, unit_results):
    import torch
    from src.models.native_curve_information_probe import NativeCurveInformationProbe
    for item in selected:
        unit = item["unit"]
        for name, filename in (("source_receipt", "source_receipt.json"), ("execution_receipt", "execution_receipt.json")):
            receipt_path = _exact(item[name], OLD_PUBLIC / unit["unit_id"] / filename)
            need(sha(receipt_path) == item[name]["sha256"], "SELECTED_H_METADATA_CHANGED_BEFORE_LOAD")
        model = NativeCurveInformationProbe(unit["seed"])
        need(old.state_sha(model.base) == item["initial_state_sha256"] and
             old.state_sha(model.base.common_head.state_dict()) == item["common_head_initial_sha256"],
             "NEW_BASE_INITIALIZATION_NOT_OLD_H")
        aux_sha = old.state_sha({name: value for name, value in model.state_dict().items() if not name.startswith("base.")})
        need(seed_aux.setdefault(str(unit["seed"]), aux_sha) == aux_sha, "AUXILIARY_INITIALIZATION_CHANGED_ACROSS_FOLDS")
        path = _exact(item["selected"], OLD_PRIVATE / "runs" / unit["unit_id"] / "selected.pt")
        need(sha(path) == item["selected"]["sha256"], "SELECTED_H_HASH_CHANGED_BEFORE_LOAD")
        count["checkpoint_load_attempts"] += 1
        with open_shared_read(path) as stream:
            checkpoint = torch.load(stream, map_location="cpu", weights_only=False)
        count["checkpoint_deserializations"] += 1
        count["old_complete_checkpoint_deserializations"] += 1
        count["old_embedded_optimizer_states_deserialized"] += int("optimizer_state" in checkpoint)
        count["old_embedded_rng_states_deserialized"] += int("rng" in checkpoint)
        _validate_checkpoint(checkpoint, item)
        model.base.load_state_dict(checkpoint["model_state"], strict=True)
        del checkpoint
        model.eval()
        need(not model.base.training and all(not p.requires_grad for p in model.base.parameters()), "BASE_NOT_FROZEN_EVAL")
        base_sha = old.state_sha(model.base)
        need(base_sha == item["selected_state_sha256"], "LOADED_SELECTED_H_STATE_CHANGED")
        _base_replay(model, selection, item, count)
        tensors, expected_f = _initial_checks(model, fit, count)
        if fold["fold_id"] == "F001" and unit["seed"] == 42:
            path = PRIVATE / "qualification_untrained_state.pt"
            IO.save_torch(path, model.state_dict())
            saved_sha = sha(path)
            restored = NativeCurveInformationProbe(42)
            count["checkpoint_load_attempts"] += 1
            with open_shared_read(path) as stream:
                state = torch.load(stream, map_location="cpu", weights_only=True)
            count["checkpoint_deserializations"] += 1
            count["untrained_state_deserializations"] += 1
            restored.load_state_dict(state, strict=True)
            restored.eval()
            need(sha(path) == saved_sha and old.state_sha(restored) == old.state_sha(model), "UNTRAINED_STATE_ROUNDTRIP_CHANGED")
            with torch.no_grad():
                count["untrained_roundtrip_forward_calls"] += 1
                actual = restored(tensors["S"], tensors["RAW"], tensors["point_valid"], tensors["z100"])["fused"]
            need(torch.equal(actual, expected_f), "UNTRAINED_STATE_ROUNDTRIP_OUTPUT_CHANGED")
            del restored, state
        need(old.state_sha(model.base) == base_sha and not model.base.training and
             all(not p.requires_grad and p.grad is None for p in model.base.parameters()), "SELECTED_H_CHANGED_DURING_QUALIFICATION")
        unit_results.append({"unit_id": unit["unit_id"], "fold_id": fold["fold_id"], "seed": unit["seed"],
                             "base_initial_state_sha256": item["initial_state_sha256"],
                             "base_selected_state_sha256": base_sha, "auxiliary_initial_state_sha256": aux_sha,
                             "source_selection_replay_exact": True, "initial_ZCF_equals_H": True})
        del model


@contextmanager
def _single_thread_runtime():
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        need(torch.get_num_threads() == 1, "QUALIFICATION_TORCH_THREADS_CHANGED")
        yield


def _expected_consumption(count, *, expected_selection_calls=None):
    template = counters()
    need(isinstance(count, dict) and set(count) == set(template), "QUALIFICATION_COUNTER_SCHEMA_CHANGED")
    for name, value in template.items():
        if isinstance(value, dict):
            need(isinstance(count[name], dict) and set(count[name]) == set(value) and
                 all(type(number) is int and number >= 0 for number in count[name].values()),
                 "QUALIFICATION_COUNTER_SCHEMA_CHANGED")
        else:
            need(type(count[name]) is int and count[name] >= 0, "QUALIFICATION_COUNTER_SCHEMA_CHANGED")
    need(count["unique_native_prefixes_decoded"] == count["native_prefix_open_attempts"] == 576 and
         set(count["native_field_decodes"].values()) == {576} and count["global_pack_open_attempts"] == 1 and
         set(count["global_pack_field_decodes"].values()) == {1} and count["source_scaler_json_reads"] == 32 and
         count["derived_keep_open_attempts"] == count["derived_keep_decodes"] == 32 and
         count["old_role_pack_open_attempts"] == 96 and set(count["old_role_field_decodes"].values()) == {96} and
         count["old_selection_pack_open_attempts"] == count["old_selection_queries_decoded"] == 64 and
         count["checkpoint_load_attempts"] == count["checkpoint_deserializations"] == 65 and
         count["old_complete_checkpoint_deserializations"] == count["old_embedded_optimizer_states_deserialized"] ==
             count["old_embedded_rng_states_deserialized"] == 64 and
         count["untrained_state_deserializations"] == count["untrained_roundtrip_forward_calls"] == 1 and
         count["initial_ZCF_forward_calls"] == 192 and count["initial_reference_base_forward_calls"] == 64 and
         count["source_selection_units_verified"] == 64 and count["folds_verified"] == 32 and
         count["source_selection_base_forward_calls"] > 0,
         "READ_QUALIFICATION_CONSUMPTION_INCOMPLETE")
    if expected_selection_calls is not None:
        need(count["source_selection_base_forward_calls"] == expected_selection_calls,
             "SOURCE_SELECTION_FORWARD_COUNT_CHANGED")
    for name in ("statistic_fits", "formal_fits", "optimizer_constructions", "optimizer_restores", "optimizer_steps",
                 "backward_calls", "label_array_decodes", "held_model_forwards", "risk_computations", "inner_outer_array_reads", "automatic_retries"):
        need(type(count[name]) is int and count[name] == 0, "FORBIDDEN_QUALIFICATION_CONSUMPTION")


def qualify(expected_lock_sha):
    lock, manifest = verify_read_lock(expected_lock_sha)
    need(not (PUBLIC / "INPUTS_READY.json").exists(), "QUALIFICATION_ALREADY_COMPLETE_DO_NOT_REPEAT")
    PRIVATE.mkdir(parents=True, exist_ok=True)
    with (PRIVATE / "QUALIFICATION_CLAIM.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump({"read_lock_sha256": expected_lock_sha, "attempt": 1, "automatic_retry": False}, stream)
        stream.write("\n")
    count, completed, unit_results, seed_aux = counters(), [], [], {}
    phase = "READ_REGISTERED_NATIVE_PREFIXES"
    def ledger(status, **extra):
        jwrite(PRIVATE / "QUALIFICATION_LEDGER.json", {"status": status, "phase": phase,
               "read_lock_sha256": expected_lock_sha, "consumption": count,
               "completed_folds": list(completed), "verified_selected_H_units": len(unit_results), **extra})
    try:
        ledger("RUNNING")
        rows = {}
        for uid in manifest["native_ids"]:
            cell = manifest["source_cells"][uid]
            path = _trace_path(uid, cell["traces"]["prefix"], "prefix")
            row = _decode_fields(path, cell["traces"]["prefix"]["sha256"], PREFIX_FIELDS, counter=count,
                                 open_key="native_prefix_open_attempts", decode_key="native_field_decodes")
            features.reference._prefix_rows([{"battery_id": uid, "fold_role": "fit", **row}], fit_only=False)
            rows[uid] = row
            count["unique_native_prefixes_decoded"] += 1
            ledger("RUNNING")
        phase = "PERSIST_NATIVE_PREFIXES_ONCE"
        pack = {name: np.stack([rows[uid][name] for uid in manifest["native_ids"]]) for name in PREFIX_FIELDS}
        pack.update(ids=np.asarray(manifest["native_ids"], dtype=str),
                    domains=np.asarray([manifest["source_cells"][uid]["domain"] for uid in manifest["native_ids"]], dtype=str))
        del rows
        pack_path = PRIVATE / "native_prefixes.npz"
        IO.save_npz(pack_path, **pack)
        pack_sha = sha(pack_path)
        restored = _decode_fields(pack_path, pack_sha, GLOBAL_FIELDS, counter=count,
                                  open_key="global_pack_open_attempts", decode_key="global_pack_field_decodes", exact_members=True)
        need(all(np.array_equal(pack[name], restored[name], equal_nan=pack[name].dtype.kind == "f") for name in GLOBAL_FIELDS),
             "PERSISTED_NATIVE_PACK_NOT_EQUAL")
        del restored
        phase = "FOLD_INPUT_AND_SELECTED_H_EQUIVALENCE"
        with _single_thread_runtime():
            for fold in manifest["folds"]:
                scaler, keep = _load_scaler(fold, count)
                fit = selection = None
                for role in ROLES:
                    values = _transform_role(pack, manifest, fold, role, scaler, keep)
                    previous = _compare_old_inputs(values, fold, role, count)
                    previous["S"][:, ~keep[:100]] = 0
                    need(all(np.array_equal(values[name], previous[name]) for name in OLD_INPUT_FIELDS), "NATIVE_AND_OLD_H_INPUT_DISAGREE")
                    if role == "fit":
                        fit = {name: value[:2].copy() if isinstance(value, np.ndarray) else value for name, value in values.items()}
                    elif role == "selection":
                        selection = {name: values[name] for name in ("S", "z100")}
                    del values, previous
                selected = [item for item in manifest["selected_H"] if item["unit"]["fold_id"] == fold["fold_id"]]
                need([item["unit"] for item in selected] == [_old_unit(fold, seed) for seed in SEEDS], "FOLD_SELECTED_H_MATRIX_CHANGED")
                _qualify_models(fold, selected, fit, selection, count, seed_aux, unit_results)
                del fit, selection
                completed.append(fold["fold_id"])
                count["folds_verified"] += 1
                ledger("RUNNING")
        _expected_consumption(count, expected_selection_calls=sum(
            (len(fold["roles"]["selection"]) + 31) // 32 * len(SEEDS) for fold in manifest["folds"]))
        need(identity() == lock["identity"], "READ_IMPLEMENTATION_CHANGED_DURING_QUALIFICATION")
        phase = "SAVE_QUALIFICATION_READY"
        private_artifacts = {"schema": "NATIVE_CURVE_INPUT_ARTIFACTS_V1", "read_lock_sha256": expected_lock_sha,
            "read_manifest_sha256": lock["private_read_manifest_sha256"],
            "native_pack": _entry(pack_path, pack_sha),
            "untrained_state": _entry(PRIVATE / "qualification_untrained_state.pt"),
            "unit_checks": unit_results, "auxiliary_initialization_sha256": seed_aux, "consumption": count}
        jwrite(PRIVATE / "ARTIFACT_MANIFEST.json", private_artifacts)
        ready = {"status": READY_STATUS, "read_lock_sha256": expected_lock_sha,
            "read_manifest_sha256": lock["private_read_manifest_sha256"],
            "private_artifact_manifest_sha256": sha(PRIVATE / "ARTIFACT_MANIFEST.json"),
            "native_pack_sha256": pack_sha, "untrained_state_sha256": private_artifacts["untrained_state"]["sha256"],
            "folds": [_fold_public(fold) for fold in manifest["folds"]], "unit_checks": unit_results,
            "consumption": count, "historical_development_exposure_retained": True, "outer_sealed": True,
            "scientific_scope": "input and selected-H reuse equivalence only; no fits, label scores or predictive benefit",
            "old_complete_checkpoint_optimizer_rng_deserialized_but_not_applied": True,
            "untrained_state_is_not_a_formal_checkpoint": True}
        # READY is the final commit marker. Finish all fallible private writes
        # first; a preceding failure must never expose a successful new READY.
        ledger("COMPLETE")
        ready["private_ledger_sha256"] = sha(PRIVATE / "QUALIFICATION_LEDGER.json")
        ready_sha = hashlib.sha256((json.dumps(old.clean(ready), ensure_ascii=False,
                                               indent=2, allow_nan=False) + "\n").encode()).hexdigest()
        jwrite(PRIVATE / "DONE.json", {"status": "COMPLETE", "read_lock_sha256": expected_lock_sha,
            "inputs_ready_sha256": ready_sha,
            "artifact_manifest_sha256": sha(PRIVATE / "ARTIFACT_MANIFEST.json"), "consumption": count})
        IO.write_receipt(PRIVATE / "IO_RECEIPT.json")
        jwrite(PUBLIC / "INPUTS_READY.json", ready)
        return ready
    except BaseException as error:
        jwrite(PRIVATE / "QUALIFICATION_FAILURE.json", {"error_class": type(error).__name__,
            "message": str(error), "traceback": traceback.format_exc(), "read_lock_sha256": expected_lock_sha,
            "phase": phase, "consumption": count})
        ledger("FAILED")
        jwrite(PUBLIC / "QUALIFICATION_FAILURE.json", {"status": "FAILED", "error_class": type(error).__name__,
            "phase": phase, "read_lock_sha256": expected_lock_sha, "consumption": count,
            "automatic_retry": False, "scientific_scope": "no predictive conclusion"})
        raise


def _qualification_failed():
    return any(path.exists() for path in (PRIVATE / "QUALIFICATION_FAILURE.json", PUBLIC / "QUALIFICATION_FAILURE.json"))


def _ready(expected_lock_sha):
    lock, manifest = verify_read_lock(expected_lock_sha)
    need(not _qualification_failed(), "QUALIFICATION_FAILURE_REQUIRES_STOP")
    path = PUBLIC / "INPUTS_READY.json"
    ready = read(path)
    need(ready.get("status") == READY_STATUS and ready.get("read_lock_sha256") == expected_lock_sha and
         ready.get("read_manifest_sha256") == lock["private_read_manifest_sha256"], "NEW_QUALIFICATION_READY_REQUIRED")
    artifacts_path, done_path = PRIVATE / "ARTIFACT_MANIFEST.json", PRIVATE / "DONE.json"
    need(sha(artifacts_path) == ready["private_artifact_manifest_sha256"], "NEW_INPUT_ARTIFACT_MANIFEST_CHANGED")
    artifacts, done = read(artifacts_path), read(done_path)
    need(done.get("status") == "COMPLETE" and done.get("read_lock_sha256") == expected_lock_sha and
         done.get("inputs_ready_sha256") == sha(path) and
         done.get("artifact_manifest_sha256") == ready["private_artifact_manifest_sha256"] and
         artifacts.get("read_lock_sha256") == expected_lock_sha and
         artifacts.get("read_manifest_sha256") == lock["private_read_manifest_sha256"] and
         artifacts.get("consumption") == done.get("consumption") == ready["consumption"] and
         artifacts.get("unit_checks") == ready["unit_checks"] and
         ready["folds"] == [_fold_public(fold) for fold in manifest["folds"]], "NEW_READY_COMPLETION_CHAIN_CHANGED")
    ledger_path = PRIVATE / "QUALIFICATION_LEDGER.json"
    need(sha(ledger_path) == ready.get("private_ledger_sha256"), "NEW_READY_LEDGER_CHANGED")
    ledger = read(ledger_path)
    need(ledger.get("status") == "COMPLETE" and ledger.get("read_lock_sha256") == expected_lock_sha and
         ledger.get("consumption") == ready["consumption"] and ledger.get("completed_folds") ==
             [fold["fold_id"] for fold in manifest["folds"]] and
         ledger.get("verified_selected_H_units") == 64, "NEW_READY_LEDGER_INCOMPLETE")
    _expected_consumption(ready["consumption"], expected_selection_calls=sum(
        (len(fold["roles"]["selection"]) + 31) // 32 * len(SEEDS) for fold in manifest["folds"]))
    names = [row["unit_id"] for row in ready["unit_checks"]]
    need(names == lock["selected_H_units"] and len(set(names)) == 64 and
         all(row.get("source_selection_replay_exact") is True and row.get("initial_ZCF_equals_H") is True
             for row in ready["unit_checks"]), "NEW_READY_SELECTED_H_CHECKS_INCOMPLETE")
    aux = artifacts.get("auxiliary_initialization_sha256", {})
    need(set(aux) == {str(seed) for seed in SEEDS} and all(valid_sha(value) for value in aux.values()),
         "NEW_READY_AUXILIARY_INITIALIZATION_INCOMPLETE")
    for checked, selected in zip(ready["unit_checks"], manifest["selected_H"]):
        unit = selected["unit"]
        need(checked.get("fold_id") == unit["fold_id"] and checked.get("seed") == unit["seed"] and
             checked.get("base_initial_state_sha256") == selected["initial_state_sha256"] and
             checked.get("base_selected_state_sha256") == selected["selected_state_sha256"] and
             checked.get("auxiliary_initial_state_sha256") == aux[str(unit["seed"])],
             "NEW_READY_UNIT_STATE_BINDING_CHANGED")
    _publication(read(PRIVATE / "INPUTS_READY_PUBLICATION.json"), sha(path), "NEW_INPUTS_READY_PUBLICATION_REQUIRED")
    _exact(artifacts["native_pack"], PRIVATE / "native_prefixes.npz")
    _exact(artifacts["untrained_state"], PRIVATE / "qualification_untrained_state.pt")
    need(artifacts["native_pack"]["sha256"] == ready["native_pack_sha256"] and
         artifacts["untrained_state"]["sha256"] == ready["untrained_state_sha256"], "NEW_NATIVE_PACK_BINDING_CHANGED")
    return manifest, artifacts


def verify_ready(expected_lock_sha):
    """Verify the new published READY/completion chain without decoding arrays."""
    return _ready(expected_lock_sha)


def load_fold_prefixes(expected_lock_sha, fold_id, role, *, counts=None):
    """Ready-only source prefixes; identities are management fields, never inputs.

    Reads one shared seven-member pack plus the registered scaler/keep, applies
    the old fold transform and keep mask, and returns six model arrays with
    ids/domains/role. This API accepts no target, checkpoint or arbitrary path.
    """
    need(role in ROLES and isinstance(fold_id, str), "REGISTERED_PREFIX_ROLE_REQUIRED")
    manifest, artifacts = _ready(expected_lock_sha)
    matches = [fold for fold in manifest["folds"] if fold["fold_id"] == fold_id]
    need(len(matches) == 1, "UNKNOWN_QUALIFIED_FOLD")
    counter = counters() if counts is None else counts
    entry = artifacts["native_pack"]
    pack = _decode_fields(_exact(entry, PRIVATE / "native_prefixes.npz"), entry["sha256"], GLOBAL_FIELDS,
                           counter=counter, open_key="global_pack_open_attempts",
                           decode_key="global_pack_field_decodes", exact_members=True)
    scaler, keep = _load_scaler(matches[0], counter)
    return _transform_role(pack, manifest, matches[0], role, scaler, keep)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("plan", help="metadata and explicit byte hashes only; no numeric decodes")
    command = subparsers.add_parser("qualify", help="execute only a published independent read lock")
    command.add_argument("--lock-sha", required=True)
    args = parser.parse_args()
    result = plan() if args.command == "plan" else qualify(args.lock_sha)
    print(json.dumps({"status": result["status"], "stage": NAME}, ensure_ascii=False))


if __name__ == "__main__":
    main()

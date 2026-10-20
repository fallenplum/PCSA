"""Fixed, already-exposed C-v1 inner risk description; never train or tune.

Four entrypoints: prepare, freeze, predict-one, score-all.  Preparation may
hash whole NPZ files but decodes only the five explicit prefix members.  Future
arrays are not instantiated until 44 immutable prediction packs AND a verified
remote publication barrier exist.  This module reuses the source experiment's
independent NumPy metric implementation; it is not a third independent scorer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import run_autonomous_capacity_baselines as source
import finalize_autonomous_capacity_baselines as metrics

PUBLIC = ROOT / "results/autonomous_research_20261020/baseline_inner"
PRIVATE = ROOT / ".cache/autonomous_research_20261020/baseline_inner"
REPORT = ROOT / "report/autonomous_research_20261020"
LOCK = ROOT / "configs/AUTONOMOUS_CAPACITY_BASELINE_INNER_LOCK.json"
PROTOCOL = REPORT / "BASELINE_INNER_PROTOCOL.md"
ACCEPTANCE = REPORT / "INNER_ACCEPTANCE.json"
PREPARED = PUBLIC / "PREPARED_INPUTS.json"
BARRIER = PUBLIC / "PREDICTION_COMPLETION.json"
SCOPE = "SUPPLIED_RECORD_CAPACITY_C_V1_EXPOSED_INNER_RISK_DESCRIPTION"
STATUS = "FROZEN_READY_44_INFERENCE_ZERO_TRAINING"
REMOTE = "https://github.com/fallenplum/PCSA.git"
PREFIX_KEYS = ("S", "soh_encoded", "z100", "ids", "domains")
PACK_KEYS = ("queries", "prediction", "ids", "domains", "anchor_encoded", "query_positions")
CONTRACT = {
    "prediction_packs": 44, "neural_packs": 32, "selected_ridge_packs": 4,
    "functional_packs": 8, "predictor_fits": 0, "optimizer_updates": 0,
    "automatic_forward_retries": 0, "outer_evaluations": 0,
    "prefix_decode_whitelist": list(PREFIX_KEYS), "future_decode_before_published_barrier": 0,
    "prefix_count": 100, "query_count": 128, "dense_count": 5000,
    "score_support": "original_mask_and_real_target_gt_0.01_history_excluded",
    "selection": "reuse_all_source_selected_checkpoints_and_source_selected_ridge_alpha_no_inner_selection",
    "aggregation": "per_battery_then_domain_then_seed_within_task_then_equal_tasks_deterministic_once",
    "device": "cpu", "dtype": "float32_complex64_FITS", "batch_size": 32,
    "inference_context": "torch.no_grad_same_as_source_evaluate_model",
    "publication_remote": REMOTE,
    "future_identity": "existing_C_v1_files_only_no_materialization_or_relabeling",
    "metric_implementation": "reuse_frozen_source_finalizer.independent_metrics_not_third_independent_implementation",
}

sha = source.sha
read = metrics.read
jwrite = source.jwrite


def confined(base, relative):
    base = Path(base).resolve()
    path = (base / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(base):
        raise RuntimeError("NONRELATIVE_OR_ESCAPING_ARTIFACT_PATH")
    return path


def bound_file(base, entry):
    path = confined(base, entry["path"])
    if not path.is_file() or sha(path) != entry["sha256"]:
        raise RuntimeError("BOUND_ARTIFACT_IDENTITY_CHANGED")
    return path


def file_entry(path, base):
    return {"path": Path(path).relative_to(base).as_posix(), "sha256": sha(path)}


def source_gate():
    """Metadata and byte hashes only: no archive decoding, model or fit."""
    lock, digest = source.verify_lock()
    done = metrics.completion_gate(source.PUBLIC, digest)
    recompute_path = source.PUBLIC / "RECOMPUTATION.json"
    if not recompute_path.is_file():
        raise RuntimeError("SOURCE_INDEPENDENT_RECOMPUTATION_REQUIRED_BEFORE_INNER")
    recompute = read(recompute_path)
    required = {"status": "PASS", "scope": source.SCOPE, "lock_sha256": digest,
                "source_completion_sha256": sha(source.PUBLIC / "SOURCE_COMPLETION.json"),
                "validation_predictions_recomputed": 60, "predictor_fits": 0,
                "model_forward_calls": 0, "optimizer_updates": 0,
                "inner_evaluations": 0, "outer_evaluations": 0}
    if any(recompute.get(k) != v for k, v in required.items()):
        raise RuntimeError("SOURCE_RECOMPUTATION_NOT_PASS_OR_IDENTITY_CHANGED")
    if set(done["source_receipt_sha256"]) != set(source.all_identifiers(lock)):
        raise RuntimeError("SOURCE_COMPLETION_UNIT_REGISTRY_CHANGED")
    for identifier, expected in done["source_receipt_sha256"].items():
        path = source.PUBLIC / identifier / "source_receipt.json"
        if sha(path) != expected:
            raise RuntimeError("SOURCE_COMPLETION_RECEIPT_CHANGED")
        source.checked_receipt(identifier, digest)
    if not recompute.get("input_sha256") or not recompute.get("public_output_sha256"):
        raise RuntimeError("SOURCE_RECOMPUTATION_HASH_LEDGER_MISSING")
    for name, expected in recompute["input_sha256"].items():
        role, relative = name.split("/", 1)
        if role not in ("private", "public"):
            raise RuntimeError("UNKNOWN_SOURCE_RECOMPUTATION_ALIAS")
        base = source.PRIVATE if role == "private" else source.PUBLIC
        if sha(confined(base, relative)) != expected:
            raise RuntimeError("SOURCE_RECOMPUTED_INPUT_CHANGED")
    for name, expected in recompute["public_output_sha256"].items():
        if sha(confined(ROOT, name)) != expected:
            raise RuntimeError("SOURCE_RECOMPUTED_OUTPUT_CHANGED")
    selection_path = source.PUBLIC / "INDEPENDENT_RIDGE_SELECTION.json"
    selection = read(selection_path)
    if selection.get("status") != "PASS" or selection.get("lock_sha256") != digest:
        raise RuntimeError("INDEPENDENT_SOURCE_RIDGE_SELECTION_REQUIRED")
    if set(selection.get("selected", {})) != set(source.TASKS):
        raise RuntimeError("SOURCE_RIDGE_TASKS_CHANGED")
    old_selection = read(source.PUBLIC / "RIDGE_SELECTION.json")
    for task, chosen in selection["selected"].items():
        for key in ("unit_id", "alpha"):
            if chosen[key] != old_selection["selected"][task][key]:
                raise RuntimeError("SOURCE_RIDGE_SELECTIONS_DISAGREE")
    bindings = {name: file_entry(path, ROOT) for name, path in {
        "source_lock": source.LOCK, "source_completion": source.PUBLIC / "SOURCE_COMPLETION.json",
        "source_recomputation": recompute_path, "source_ridge_selection": selection_path,
    }.items()}
    return lock, digest, selection["selected"], bindings


def selected_units(selected_ridge):
    units = [dict(kind="NEURAL", **unit) for unit in source.formal_units()]
    for task in source.TASKS:
        chosen = selected_ridge[task]
        if chosen["alpha"] not in source.RIDGE_ALPHAS or chosen["unit_id"] != source.ridge_id(task, chosen["alpha"]):
            raise RuntimeError("UNREGISTERED_SELECTED_RIDGE")
        units.append(dict(kind="RIDGE", arm="RIDGE", task=task, **chosen))
        units.extend(dict(kind="FUNCTIONAL", arm=arm, task=task, unit_id=f"{task}__{arm}")
                     for arm in source.FUNCTIONAL_ARMS)
    if len(units) != 44 or len({u["unit_id"] for u in units}) != 44:
        raise RuntimeError("INNER_BUDGET_MUST_BE_44")
    return units


def validate_prefix(values, count):
    if set(values) != set(PREFIX_KEYS):
        raise RuntimeError("PREFIX_EXPLICIT_WHITELIST_ONLY")
    n = len(values["S"])
    if n != count or n < 1:
        raise RuntimeError("PREFIX_COHORT_COUNT_CHANGED")
    for key, shape in {"S": (n, 100), "soh_encoded": (n, 100), "z100": (n,),
                       "ids": (n,), "domains": (n,)}.items():
        if values[key].shape != shape:
            raise RuntimeError(f"PREFIX_SHAPE_CHANGED:{key}")
    for key in ("S", "soh_encoded", "z100"):
        if values[key].dtype != np.float32 or not np.isfinite(values[key]).all():
            raise RuntimeError("PREFIX_FINITE_FP32_REQUIRED")
    if any(values[key].dtype.kind not in "US" for key in ("ids", "domains")):
        raise RuntimeError("PREFIX_STRING_IDENTITIES_REQUIRED")
    if len(set(values["ids"].astype(str))) != n or not np.array_equal(values["z100"], values["soh_encoded"][:, 99]):
        raise RuntimeError("PREFIX_DUPLICATE_ID_OR_ANCHOR_MISMATCH")


def prefix_only(path, expected_sha, count):
    """Hash all bytes; decode these names only, even if target coexists."""
    if sha(path) != expected_sha:
        raise RuntimeError("PREFIX_ARCHIVE_HASH_CHANGED")
    with np.load(path, allow_pickle=False) as archive:
        values = {key: archive[key].copy() for key in PREFIX_KEYS}
    validate_prefix(values, count)
    return values


def prefix_signature(values):
    digest = hashlib.sha256()
    for key in PREFIX_KEYS:
        value = values[key]
        digest.update(key.encode()); digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode()); digest.update(value.tobytes())
    return digest.hexdigest()


def verify_source_inner_id_disjoint(task, inner_ids, old_task, data_root):
    """Reuse source identities, decoding ids only, never source labels/RAW."""
    observed = set(np.asarray(inner_ids).astype(str).tolist())
    source_ids = {}
    for role in ("train", "val"):
        path = source.source_path(data_root, task, role, old_task)
        if sha(path) != old_task[role]["sha256"]:
            raise RuntimeError("SOURCE_ID_ARCHIVE_HASH_CHANGED")
        with np.load(path, allow_pickle=False) as archive:
            ids = archive["ids"].copy()
        if (ids.shape != (old_task[role]["count"],) or ids.dtype.kind not in "US"
                or len(set(ids.astype(str).tolist())) != len(ids)):
            raise RuntimeError("INVALID_BOUND_SOURCE_ID_COHORT")
        source_ids[role] = set(ids.astype(str).tolist())
        if observed.intersection(source_ids[role]):
            raise RuntimeError(f"INNER_SOURCE_ID_OVERLAP:{role}")
    if source_ids["train"].intersection(source_ids["val"]):
        raise RuntimeError("BOUND_SOURCE_TRAIN_VAL_ID_OVERLAP")
    return True


def prepare(data_root=source.DEFAULT_DATA_ROOT):
    # The gate must precede NPZ access, including prefix-only decoding.
    old, old_sha, selection, bindings = source_gate()
    if LOCK.exists() or PREPARED.exists():
        raise RuntimeError("INNER_PREPARATION_ALREADY_EXISTS_NO_AUTOMATIC_REPLACEMENT")
    tasks = []
    for task in source.TASKS:
        old_task = source.task_entry(old, task)
        manifest_path = bound_file(data_root, old_task["manifest"])
        manifest = read(manifest_path)
        entry = manifest["files"]["inner_prefix"]
        # Existing HCLD v1 is physically split.  The decoder does not rely on
        # that fact: a future-bearing member could coexist and remains unread.
        prefix_path = Path(data_root) / task / "inner_prefix.npz"
        values = prefix_only(prefix_path, entry["sha256"], int(entry["count"]))
        verify_source_inner_id_disjoint(task, values["ids"], old_task, data_root)
        identity = prefix_signature(values)
        projection = PRIVATE / "prefix" / task / "prefix_only.npz"
        source.save_npz(projection, **values)
        future_path = Path(data_root) / task / "inner_future_after_barrier.npz"
        future_receipt_path = Path(data_root) / task / "INNER_FUTURE_RECEIPT.json"
        receipt = read(future_receipt_path)
        if (receipt.get("status") != "PASS" or receipt.get("task") != task
                or receipt.get("inner_prefix_sha256") != entry["sha256"]
                or receipt.get("sha256") != sha(future_path)
                or receipt.get("execution_lock_sha256") != old["source_contract_binding_sha256"]["execution_lock"]
                or receipt.get("labels_built_after_barrier") is not True):
            raise RuntimeError("EXISTING_C_INNER_FUTURE_RECEIPT_REQUIRED_NO_REBUILD")
        source.load_soh_std(old, task, data_root)
        tasks.append({"name": task, "count": int(entry["count"]),
                      "manifest": old_task["manifest"], "scaler": old_task["scaler"],
                      "prefix": file_entry(prefix_path, Path(data_root)),
                      "future": file_entry(future_path, Path(data_root)),
                      "future_receipt": file_entry(future_receipt_path, Path(data_root)),
                      "private_prefix_projection": file_entry(projection, PRIVATE),
                      "prefix_decoded_sha256": identity,
                      "source_inner_ID_disjoint": True,
                      "source_ID_decode_whitelist": ["ids"],
                      "past_exposure": "C_v1_original_HCLD_inner_already_exposed_not_independent_test"})
    units = selected_units(selection)
    for unit in units:
        receipt = source.checked_receipt(unit["unit_id"], old_sha)
        for key in ("unit_id", "kind", "arm", "task"):
            if receipt.get(key) != unit[key]:
                raise RuntimeError("SELECTED_SOURCE_RECEIPT_IDENTITY_CHANGED")
        name = "selected.pt" if unit["kind"] == "NEURAL" else "selected_ridge.npz"
        unit["source_receipt"] = file_entry(source.PUBLIC / unit["unit_id"] / "source_receipt.json", ROOT)
        if unit["kind"] != "FUNCTIONAL":
            path = source.PRIVATE / unit["unit_id"] / name
            unit["source_parameter"] = file_entry(path, ROOT)
            if receipt["private_artifact_sha256"].get(name) != sha(path):
                raise RuntimeError("SELECTED_PARAMETER_NOT_SOURCE_RECEIPT_BOUND")
        if unit["kind"] == "NEURAL":
            unit["selected_state_sha256"] = receipt["selected_state_sha256"]
            unit["selected_epoch"] = receipt["selected_epoch"]
            unit["initial_state_sha256"] = receipt["initial_state_sha256"]
    # Public files contain aliases/hashes and counts, never IDs or numeric arrays.
    jwrite(PREPARED, {"status": "PREPARED_PREFIX_WHITELIST_ZERO_TRAINING", "scope": SCOPE,
                     "source_bindings": bindings, "tasks": tasks, "units": units,
                     "selected_ridge": selection, "contract": CONTRACT,
                     "query_positions": old["query_positions"],
                     "implementation_sha256": sha(Path(__file__)), "protocol_sha256": sha(PROTOCOL),
                     "future_arrays_decoded": 0, "model_forward_calls": 0, "optimizer_updates": 0})
    return {"status": "PREPARED", "prediction_packs": 44, "future_arrays_decoded": 0}


def verify_prepared(prepared, data_root):
    old, _, selection, current = source_gate()
    if (prepared.get("source_bindings") != current or prepared.get("contract") != CONTRACT
            or prepared.get("selected_ridge") != selection
            or prepared.get("query_positions") != old["query_positions"]):
        raise RuntimeError("SOURCE_GATE_OR_INNER_CONTRACT_CHANGED")
    if prepared.get("implementation_sha256") != sha(Path(__file__)) or prepared.get("protocol_sha256") != sha(PROTOCOL):
        raise RuntimeError("PREPARED_IMPLEMENTATION_OR_PROTOCOL_CHANGED")
    if prepared.get("units") != selected_units_with_bindings(prepared):
        raise RuntimeError("PREPARED_44_UNIT_REGISTRY_CHANGED")
    if [t["name"] for t in prepared.get("tasks", [])] != list(source.TASKS):
        raise RuntimeError("INNER_TASKS_MUST_BE_ORIGINAL_FOUR")
    for task in prepared["tasks"]:
        old_task = source.task_entry(old, task["name"])
        if any(task[key] != old_task[key] for key in ("manifest", "scaler")):
            raise RuntimeError("SOURCE_MANIFEST_OR_SCALER_SELECTION_CHANGED")
        for key in ("manifest", "scaler", "prefix", "future", "future_receipt"):
            bound_file(data_root, task[key])
        bound_file(PRIVATE, task["private_prefix_projection"])
    for unit in prepared["units"]:
        bound_file(ROOT, unit["source_receipt"])
        receipt = read(ROOT / unit["source_receipt"]["path"])
        for key in ("kind", "unit_id", "arm", "task", "seed", "alpha"):
            if key in unit and receipt.get(key) != unit[key]:
                raise RuntimeError("SELECTED_SOURCE_RECEIPT_UNIT_CHANGED")
        if unit["kind"] == "NEURAL":
            if any(receipt[key] != unit[key] for key in ("initial_state_sha256", "selected_state_sha256", "selected_epoch")):
                raise RuntimeError("SELECTED_SOURCE_NEURAL_IDENTITY_CHANGED")
        if unit["kind"] != "FUNCTIONAL":
            bound_file(ROOT, unit["source_parameter"])


def selected_units_with_bindings(prepared):
    expected = selected_units(prepared["selected_ridge"])
    recorded = prepared.get("units", [])
    if len(recorded) != 44:
        raise RuntimeError("PREPARED_44_UNITS_REQUIRED")
    # Only binding fields may supplement the fixed source-selected registry.
    extras = {"source_receipt", "source_parameter", "selected_state_sha256", "selected_epoch", "initial_state_sha256"}
    for actual, unit in zip(recorded, expected):
        if {k: v for k, v in actual.items() if k not in extras} != unit:
            raise RuntimeError("INNER_UNIT_OR_SOURCE_SELECTION_CHANGED")
    return recorded


def freeze(reviewed_commit, data_root=source.DEFAULT_DATA_ROOT):
    if LOCK.exists():
        raise RuntimeError("INNER_LOCK_ALREADY_EXISTS")
    prepared = read(PREPARED)
    verify_prepared(prepared, data_root)
    acceptance = read(ACCEPTANCE)
    if (not acceptance.get("acceptance_pass") or acceptance.get("optimizer_updates") != 0
            or acceptance.get("real_inner_arrays_decoded") != 0):
        raise RuntimeError("ARTIFICIAL_INNER_ACCEPTANCE_REQUIRED")
    files = [Path(__file__), PROTOCOL, ROOT / "tests/test_autonomous_capacity_baseline_inner.py", ACCEPTANCE]
    # Read-only commit inspection: source controller may be publishing other
    # result files, so an unrelated dirty output does not authorize code drift.
    for path in files:
        blob = git_bytes("show", f"{reviewed_commit}:{path.relative_to(ROOT).as_posix()}")
        if hashlib.sha256(blob).hexdigest() != sha(path):
            raise RuntimeError("INNER_SOURCE_NOT_IN_REVIEWED_COMMIT")
    payload = dict(prepared, status=STATUS, reviewed_implementation_commit=reviewed_commit,
                   prepared_input_manifest=file_entry(PREPARED, ROOT),
                   source_code_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in files},
                   inner_evaluations_allowed=44, outer_evaluations_allowed=0,
                   authorization="User autonomous mandate; independently reviewed fixed zero-training inner stage")
    jwrite(LOCK, payload)
    return {"status": STATUS, "lock_sha256": sha(LOCK), "training_started": False}


def verify_lock(data_root=source.DEFAULT_DATA_ROOT):
    lock = read(LOCK)
    if (lock.get("status") != STATUS or lock.get("scope") != SCOPE
            or lock.get("inner_evaluations_allowed") != 44 or lock.get("outer_evaluations_allowed") != 0):
        raise RuntimeError("WRONG_OR_UNFROZEN_INNER_LOCK")
    required = {Path(__file__).relative_to(ROOT).as_posix(), PROTOCOL.relative_to(ROOT).as_posix(),
                "tests/test_autonomous_capacity_baseline_inner.py", ACCEPTANCE.relative_to(ROOT).as_posix()}
    if set(lock.get("source_code_sha256", {})) != required:
        raise RuntimeError("INNER_LOCK_REQUIRES_ALL_REVIEWED_CODE_AND_ACCEPTANCE")
    for name, digest in lock.get("source_code_sha256", {}).items():
        if sha(confined(ROOT, name)) != digest:
            raise RuntimeError("FROZEN_INNER_IMPLEMENTATION_CHANGED")
    bound_file(ROOT, lock["prepared_input_manifest"])
    verify_prepared(lock, data_root)
    return lock, sha(LOCK)


def task_entry(lock, task):
    found = [entry for entry in lock["tasks"] if entry["name"] == task]
    if len(found) != 1 or task not in source.TASKS:
        raise RuntimeError("INNER_TASK_NOT_REGISTERED")
    return found[0]


def pack_path(unit):
    identifier = unit["unit_id"]
    if Path(identifier).name != identifier or any(c in identifier for c in ("/", "\\", ":")):
        raise RuntimeError("UNSAFE_INNER_UNIT_ID")
    return PRIVATE / identifier / "prefix_predictions.npz"


def checked_prediction(unit, digest):
    path = PUBLIC / unit["unit_id"] / "prediction_receipt.json"
    if not path.is_file():
        raise RuntimeError("MISSING_COMPLETE_INNER_PREDICTION")
    receipt = read(path)
    if (receipt.get("status") != "COMPLETE" or receipt.get("lock_sha256") != digest
            or receipt.get("unit") != unit or receipt.get("optimizer_updates") != 0
            or receipt.get("future_arrays_decoded") != 0):
        raise RuntimeError("FAILED_INTERRUPTED_OR_CHANGED_PREDICTION_NO_AUTO_RETRY")
    if sha(pack_path(unit)) != receipt["prediction_pack_sha256"]:
        raise RuntimeError("FROZEN_INNER_PREDICTION_CHANGED")
    return receipt


def begin_prediction(unit, digest):
    receipt = PUBLIC / unit["unit_id"] / "prediction_receipt.json"
    directory = pack_path(unit).parent
    if receipt.exists():
        return checked_prediction(unit, digest)
    if directory.exists() and any(directory.iterdir()):
        raise RuntimeError("UNCOMPLETED_INNER_ATTEMPT_NO_AUTOMATIC_FORWARD_RETRY")
    directory.mkdir(parents=True, exist_ok=True)
    jwrite(directory / "attempt.json", {"status": "RUNNING", "unit": unit, "lock_sha256": digest,
                                      "automatic_retries": 0, "optimizer_updates": 0})
    return None


def restore_neural(unit, source_lock, source_lock_sha, data_root):
    """Trusted local selected checkpoint; validate identity before any forward."""
    path = bound_file(ROOT, unit["source_parameter"])
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    expected = {"lock_sha256": source_lock_sha, "unit": {k: unit[k] for k in ("unit_id", "arm", "task", "seed")},
                "epoch": unit["selected_epoch"], "model_state_sha256": unit["selected_state_sha256"],
                "initial_state_sha256": unit["initial_state_sha256"]}
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise RuntimeError(f"SOURCE_CHECKPOINT_IDENTITY_CHANGED:{key}")
    if source.state_sha(checkpoint["model_state"]) != unit["selected_state_sha256"]:
        raise RuntimeError("SOURCE_CHECKPOINT_STATE_BYTES_CHANGED")
    old_task = source.task_entry(source_lock, unit["task"])
    for key, value in {"source_train_sha256": old_task["train"]["sha256"],
                       "source_val_sha256": old_task["val"]["sha256"],
                       "scaler_sha256": old_task["scaler"]["sha256"]}.items():
        if checkpoint.get(key) != value:
            raise RuntimeError("SOURCE_CHECKPOINT_DATA_IDENTITY_CHANGED")
    model = source.build_model(unit["arm"], unit["seed"], source.load_soh_std(source_lock, unit["task"], data_root))
    if source.state_sha(model) != unit["initial_state_sha256"]:
        raise RuntimeError("SOURCE_INITIALIZATION_IDENTITY_CHANGED")
    model.load_state_dict(checkpoint["model_state"], strict=True)
    if source.state_sha(model) != unit["selected_state_sha256"]:
        raise RuntimeError("RESTORED_SOURCE_STATE_CHANGED")
    return model.eval()


def predict_one(identifier, data_root=source.DEFAULT_DATA_ROOT):
    lock, digest = verify_lock(data_root)
    found = [unit for unit in lock["units"] if unit["unit_id"] == identifier]
    if len(found) != 1:
        raise RuntimeError("UNREGISTERED_INNER_PREDICTION_UNIT")
    unit = found[0]
    previous = begin_prediction(unit, digest)
    if previous is not None:
        return previous  # Hash-verified COMPLETE is idempotent; never re-forward.
    started = time.time()
    try:
        task = task_entry(lock, unit["task"])
        prefix_path = bound_file(PRIVATE, task["private_prefix_projection"])
        values = prefix_only(prefix_path, task["private_prefix_projection"]["sha256"], task["count"])
        if prefix_signature(values) != task["prefix_decoded_sha256"]:
            raise RuntimeError("PREFIX_PROJECTION_DECODED_IDENTITY_CHANGED")
        forward_calls = 0
        if unit["kind"] == "NEURAL":
            old = read(bound_file(ROOT, lock["source_bindings"]["source_lock"]))
            model = restore_neural(unit, old, lock["source_bindings"]["source_lock"]["sha256"], data_root)
            chunks = []
            with torch.no_grad():
                for start in range(0, task["count"], CONTRACT["batch_size"]):
                    stop = start + CONTRACT["batch_size"]
                    chunks.append(model(torch.from_numpy(values["S"][start:stop]),
                                        torch.from_numpy(values["z100"][start:stop])).numpy())
                    forward_calls += 1
            queries = np.concatenate(chunks)
            if source.state_sha(model) != unit["selected_state_sha256"]:
                raise RuntimeError("INFERENCE_MUTATED_FROZEN_SOURCE_MODEL")
        elif unit["kind"] == "RIDGE":
            with np.load(bound_file(ROOT, unit["source_parameter"]), allow_pickle=False) as saved:
                coefficients = saved["coefficients"].copy()
                support = saved["query_train_support"].copy()
                if (set(saved.files) != {"coefficients", "query_train_support", "query_positions", "alpha"}
                        or not np.array_equal(saved["query_positions"], np.asarray(lock["query_positions"], np.float32))
                        or float(saved["alpha"]) != unit["alpha"]):
                    raise RuntimeError("SOURCE_RIDGE_PARAMETERS_OR_GRID_CHANGED")
            if (coefficients.shape != (128, 101) or support.shape != (128,)
                    or not np.isfinite(coefficients).all() or np.count_nonzero(coefficients[support == 0])):
                raise RuntimeError("INVALID_SOURCE_RIDGE_PARAMETERS")
            queries = source.ridge_queries(values, coefficients)
        else:
            queries, slope = source.functional_queries(values, unit["arm"])
            if slope.shape != (task["count"],) or not np.isfinite(slope).all():
                raise RuntimeError("INVALID_PREFIX_LOCAL_FUNCTIONAL_SLOPE")
        dense = source.dense_from_queries(queries, values["soh_encoded"])
        pack = dict(queries=queries, prediction=dense, ids=values["ids"], domains=values["domains"],
                    anchor_encoded=values["z100"], query_positions=np.asarray(lock["query_positions"], np.float32))
        validate_pack(pack, values, lock["query_positions"])
        source.save_npz(pack_path(unit), **pack)
        receipt = {"status": "COMPLETE", "scope": SCOPE, "lock_sha256": digest, "unit": unit,
                   "prediction_pack_sha256": sha(pack_path(unit)), "prefix_decoded_sha256": prefix_signature(values),
                   "prediction_batteries": task["count"], "model_forward_calls": forward_calls,
                   "prefix_local_OLS_estimations": task["count"] if unit["arm"] == "ANCHORED_OLS" else 0,
                   "predictor_fits": 0, "optimizer_updates": 0, "future_arrays_decoded": 0,
                   "outer_evaluations": 0, "seconds": time.time() - started}
        jwrite(PUBLIC / identifier / "prediction_receipt.json", receipt)
        jwrite(pack_path(unit).parent / "attempt.json", {"status": "COMPLETE", "lock_sha256": digest,
                                                        "optimizer_updates": 0, "automatic_retries": 0})
        seal_prediction_completion(lock, digest)
        return receipt
    except BaseException as error:
        jwrite(pack_path(unit).parent / "attempt.json", {"status": "FAILED", "lock_sha256": digest,
                                                        "error_type": type(error).__name__, "automatic_retries": 0,
                                                        "optimizer_updates": 0})
        raise


def validate_pack(pack, prefix, grid):
    n = len(prefix["S"])
    if set(pack) != set(PACK_KEYS):
        raise RuntimeError("PREFIX_PREDICTION_PACK_MUST_NOT_CONTAIN_FUTURE")
    for key in ("ids", "domains"):
        if not np.array_equal(pack[key], prefix[key]):
            raise RuntimeError("PREDICTION_COHORT_CHANGED")
    if (pack["queries"].shape != (n, 128) or pack["prediction"].shape != (n, 5000)
            or pack["queries"].dtype != np.float32 or pack["prediction"].dtype != np.float32
            or not np.isfinite(pack["queries"]).all() or not np.isfinite(pack["prediction"]).all()
            or not np.array_equal(pack["anchor_encoded"], prefix["z100"])
            or not np.array_equal(pack["query_positions"], np.asarray(grid, np.float32))
            or not np.array_equal(pack["prediction"][:, :100], prefix["soh_encoded"])):
        raise RuntimeError("PREFIX_PREDICTION_SHAPE_GRID_OR_ANCHOR_CHANGED")


def seal_prediction_completion(lock, digest):
    """Called after each pack; creates the barrier only at exactly 44 COMPLETE."""
    paths = [PUBLIC / unit["unit_id"] / "prediction_receipt.json" for unit in lock["units"]]
    if not all(path.is_file() for path in paths):
        return False
    receipts = [checked_prediction(unit, digest) for unit in lock["units"]]
    payload = {"status": "ALL_44_PREFIX_PREDICTIONS_FROZEN", "scope": SCOPE, "lock_sha256": digest,
               "prediction_packs": 44, "source_selected_neural_packs": 32, "source_selected_ridge_packs": 4,
               "functional_packs": 8, "predictor_fits": 0, "optimizer_updates": 0,
               "future_arrays_decoded": 0, "outer_evaluations": 0,
               "receipt_sha256": {u["unit_id"]: sha(p) for u, p in zip(lock["units"], paths)},
               "prediction_pack_sha256": {u["unit_id"]: r["prediction_pack_sha256"] for u, r in zip(lock["units"], receipts)}}
    if len(lock["units"]) != 44 or len(payload["receipt_sha256"]) != 44:
        raise RuntimeError("EXACTLY_44_PREDICTION_PACKS_REQUIRED")
    if BARRIER.exists() and read(BARRIER) != payload:
        raise RuntimeError("FROZEN_PREDICTION_BARRIER_CHANGED")
    if not BARRIER.exists():
        jwrite(BARRIER, payload)
    return True


def git_bytes(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.PIPE)


def verify_publication(commit):
    """Read-only Git verification, no fetch/stage/commit/push or network bypass."""
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise RuntimeError("FULL_PUBLISHED_BARRIER_COMMIT_REQUIRED")
    relative = BARRIER.relative_to(ROOT).as_posix()
    if hashlib.sha256(git_bytes("show", f"{commit}:{relative}")).hexdigest() != sha(BARRIER):
        raise RuntimeError("PUBLISHED_COMMIT_DOES_NOT_CONTAIN_CURRENT_44_BARRIER")
    branch = git_bytes("branch", "--show-current").decode().strip()
    if branch != "codex/autonomous-research-20261020":
        raise RuntimeError("DEDICATED_RESEARCH_BRANCH_REQUIRED")
    # The checkout's origin belongs to another repository.  Use the same
    # explicit publication URL as the source controller; never edit remotes.
    line = git_bytes("ls-remote", "--heads", REMOTE, f"refs/heads/{branch}").decode().strip()
    parts = line.split()
    if len(parts) != 2 or parts[1] != f"refs/heads/{branch}":
        raise RuntimeError("REMOTE_BARRIER_PUBLICATION_NOT_VERIFIED")
    remote_sha = parts[0]
    if remote_sha != commit:
        git_bytes("merge-base", "--is-ancestor", commit, remote_sha)
    return {"barrier_publication_commit": commit, "verified_remote_head": remote_sha,
            "barrier_sha256": sha(BARRIER), "publication_remote": REMOTE}


def score_gate(lock, digest, published_commit):
    if not BARRIER.is_file() or not seal_prediction_completion(lock, digest):
        raise RuntimeError("ALL_44_FROZEN_PREDICTIONS_REQUIRED_BEFORE_FUTURE_DECODE")
    barrier = read(BARRIER)
    if barrier.get("lock_sha256") != digest or barrier.get("prediction_packs") != 44:
        raise RuntimeError("WRONG_PREDICTION_BARRIER")
    return verify_publication(published_commit)


def load_future_after_gate(task, prefix, data_root):
    # Only score_all calls this, after score_gate; prepare merely hashes bytes.
    path = bound_file(data_root, task["future"])
    with np.load(path, allow_pickle=False) as saved:
        values = {key: saved[key].copy() for key in ("target", "mask", "ids", "domains")}
    n = task["count"]
    if values["target"].shape != (n, 5000) or values["mask"].shape != (n, 5000):
        raise RuntimeError("INNER_FUTURE_SHAPE_CHANGED")
    if values["target"].dtype != np.float32 or values["mask"].dtype != bool:
        raise RuntimeError("INNER_FUTURE_FP32_BOOLEAN_REQUIRED")
    if not np.isfinite(values["target"][values["mask"]]).all():
        raise RuntimeError("INNER_SUPPORTED_FUTURE_NOT_FINITE")
    if any(not np.array_equal(values[key], prefix[key]) for key in ("ids", "domains")):
        raise RuntimeError("INNER_FUTURE_PREFIX_ID_ORDER_CHANGED")
    return values


def score_all(published_commit, data_root=source.DEFAULT_DATA_ROOT):
    lock, digest = verify_lock(data_root)
    publication = score_gate(lock, digest, published_commit)
    output = PUBLIC / "INNER_COMPLETION.json"
    if output.exists():
        raise RuntimeError("INNER_SCORE_ALREADY_EXISTS_DO_NOT_RESELECT_OR_OVERWRITE")
    # Nothing above this line instantiates any future label or target mask.
    prefixes, futures = {}, {}
    for task in lock["tasks"]:
        path = bound_file(PRIVATE, task["private_prefix_projection"])
        prefixes[task["name"]] = prefix_only(path, task["private_prefix_projection"]["sha256"], task["count"])
        futures[task["name"]] = load_future_after_gate(task, prefixes[task["name"]], data_root)
    records, private_rows, domain_rows, unit_rows, support_rows = [], [], [], [], []
    task_cohorts = {}
    max_identity = 0.0
    scored_hashes = {}
    for unit in lock["units"]:
        checked_prediction(unit, digest)
        with np.load(pack_path(unit), allow_pickle=False) as saved:
            pack = {key: saved[key].copy() for key in PACK_KEYS}
        prefix, future = prefixes[unit["task"]], futures[unit["task"]]
        validate_pack(pack, prefix, lock["query_positions"])
        valid = future["mask"] & (future["target"].astype(np.float64) * .2 + .8 > .01)
        valid[:, :100] = False
        values = dict(pack, target=future["target"], original_target_mask=future["mask"], mask=valid)
        metrics.verify_prediction_archive(values, lock["query_positions"], len(prefix["S"]))
        signature = metrics.cohort_hash(values)
        if unit["task"] in task_cohorts and signature != task_cohorts[unit["task"]]:
            raise RuntimeError("INNER_MODELS_HAVE_DIFFERENT_COHORT_OR_SUPPORT")
        if unit["task"] not in task_cohorts:
            query_support = valid[:, source.query_indices()].sum(0)
            support_rows.extend({"task": unit["task"], "query_index": i,
                                 "record_index": int(source.query_indices()[i]), "supported_batteries": int(count),
                                 "zero_support": bool(count == 0)} for i, count in enumerate(query_support))
        task_cohorts[unit["task"]] = signature
        summary, rows, _, error = metrics.independent_metrics(values)
        max_identity = max(error, max_identity)
        meta = {k: unit[k] for k in ("unit_id", "kind", "arm", "task", "seed", "alpha") if k in unit}
        records.append(dict(**meta, summary=summary))
        private_rows.extend({**meta, **row} for row in rows)
        for horizon, item in summary.items():
            unit_rows.append({**meta, "horizon": horizon, **{k: v for k, v in item.items() if k != "by_domain"}})
            domain_rows.extend({**meta, "horizon": horizon, "domain": domain, **row}
                               for domain, row in item["by_domain"].items())
        scored_path = pack_path(unit).parent / "scored_predictions_labels_masks.npz"
        source.save_npz(scored_path, **values)
        scored_hashes[unit["unit_id"]] = sha(scored_path)
    ridge = {r["task"]: r for r in records if r["kind"] == "RIDGE"}
    overall, tasks, seeds = metrics.aggregate_records(records, ridge)
    # Source function labels retained internally; output column names say inner.
    for rows in (overall, tasks):
        for row in rows:
            row["prediction_units"] = row.pop("source_units")
    paired = metrics.paired_improvements(private_rows, ridge)
    outputs = {"INNER_OVERALL.csv": overall, "INNER_TASKS.csv": tasks, "INNER_SEEDS.csv": seeds,
               "INNER_DOMAINS.csv": domain_rows, "INNER_UNITS.csv": unit_rows,
               "INNER_QUERY_SUPPORT.csv": support_rows, "PAIRED_IMPROVEMENT_VS_BS.csv": paired}
    for name, rows in outputs.items():
        metrics.csvwrite(PUBLIC / name, rows)
    metrics.csvwrite(PRIVATE / "PER_BATTERY_METRICS.csv", private_rows)
    accounting = {"prediction_packs": 44, "neural_packs": 32, "ridge_packs": 4, "functional_packs": 8,
                  "predictor_fits": 0, "optimizer_updates": 0, "scoring_model_forward_calls": 0,
                  "prefix_local_OLS_estimations": sum(t["count"] for t in lock["tasks"]),
                  "outer_evaluations": 0, "future_decoding_phase": "after_44_published_prefix_prediction_barrier"}
    jwrite(PUBLIC / "EXECUTION_ACCOUNTING.json", accounting)
    lines = ["# C-v1 已暴露inner固定基线风险描述", "",
             "44个预测包全部冻结并核验远端屏障后统一评分；新增训练、optimizer更新和评分阶段forward均为0。",
             "结果是既有开发暴露队列的描述，不是独立测试、架构创新或CCF B/A达标证明。", "",
             "|基线|等任务MAE|MAPE (%)|RMSE|", "|---|---:|---:|---:|"]
    for row in overall:
        if row["horizon"] == "full":
            display = lambda k: "NA" if row[k] is None else f"{row[k]:.8f}"
            lines.append(f"|{row['arm']}|{display('mae')}|{display('mape')}|{display('rmse')}|")
    lines += ["", "神经模型先同电池/任务跨种子平均，确定性模型只计算一份。完整域/种子/时距、支持和逐电池改善见聚合表；私有预测、标签、mask及误差分解保存在本地。",
              "指标复用source阶段独立NumPy实现，不声称第三套独立复算。窗口MSE保留水平、残余和交叉项；τ仅为记录偏移。",
              "优势：source选择固定、七基线全部保留、评分前44包冻结。风险：既有inner已暴露、任务训练集重叠、容量代理不等于标准RPT健康、长距离支持不齐。",
              "不能跨旧L归因、声称RAW无信息、识别物理因果或据inner重新选模。未启动outer、额外训练、联合微调或新候选。", ""]
    report_path = REPORT / "BASELINE_INNER_RESULTS.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    jwrite(output, {"status": "COMPLETE_EXPOSED_INNER_RISK_DESCRIPTION_STOP", "scope": SCOPE,
                   "lock_sha256": digest, **publication, **accounting,
                   "scored_prediction_pack_sha256": scored_hashes,
                   "private_per_battery_metrics_sha256": sha(PRIVATE / "PER_BATTERY_METRICS.csv"),
                   "task_cohort_and_support_sha256": task_cohorts,
                   "maximum_window_MSE_identity_error": max_identity,
                   "public_output_sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in
                       [*(PUBLIC / name for name in outputs), PUBLIC / "EXECUTION_ACCOUNTING.json", report_path]},
                   "next_training_authorized": False})
    return {"status": "COMPLETE_EXPOSED_INNER_RISK_DESCRIPTION_STOP", **accounting}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "freeze", "predict-one", "score-all"))
    parser.add_argument("--unit")
    parser.add_argument("--reviewed-commit")
    parser.add_argument("--barrier-published-sha")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "prepare":
        result = prepare()
    elif args.command == "freeze":
        if not args.reviewed_commit:
            parser.error("freeze requires --reviewed-commit")
        result = freeze(args.reviewed_commit)
    elif args.command == "predict-one":
        if not args.unit:
            parser.error("predict-one requires --unit")
        result = predict_one(args.unit)
    else:
        if not args.barrier_published_sha:
            parser.error("score-all requires --barrier-published-sha")
        result = score_all(args.barrier_published_sha)
    print(json.dumps(source.clean(result), ensure_ascii=False))


if __name__ == "__main__":
    main()

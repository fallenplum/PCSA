"""Frozen historical weights under original and train-zero-guarded inputs.

This module never reads target arrays or scores predictions. Test-role callers
must freeze the reuse plan before invoking it; only prefix inputs are needed.
"""
from __future__ import annotations

import numpy as np
import torch

from . import common as c
from . import train
from .guard import indices as guard_indices
from .model import build, INPUT_DIM, SHARED_DIM, RAW_DIM
from scripts.raw_signal_strong_baseline import train as historical_train
from scripts.condition_generalization.metrics import dense_from_queries
from src.models.causal_delta_bridge.model import state_hash

ATOL = 1e-6
RTOL = 1e-6
INPUT_PIPELINE = "FULL_FP64_train_zero_assignment_then_FP32_then_NM_F_zero"


def _old_unit(unit, old_lock):
    split = unit.get("split", unit.get("task"))
    matches = [value for value in old_lock["units"]
        if value.get("split", value.get("task")) == split
        and value["arm"] == unit["arm"] and int(value["seed"]) == int(unit["seed"])]
    c.require(len(matches) == 1, "HISTORICAL_SELECTED_IDENTITY_NOT_UNIQUE")
    return matches[0]


def load_old_selected(unit, device=None):
    """Authenticate the immutable historical lock, receipt and full checkpoint."""
    old_lock_path = c.OLD_REPORT / "EXECUTION_LOCK.json"
    old_lock = c.read(old_lock_path)
    old_lock_sha = c.sha(old_lock_path)
    old_unit = _old_unit(unit, old_lock)
    directory = c.OLD_PRIVATE / "runs" / old_unit["unit_id"]
    receipt_path, selected_path = directory / "receipt.json", directory / "selected.pt"
    receipt = c.read(receipt_path)
    c.require(receipt["status"] == "COMPLETE", "HISTORICAL_SELECTED_NOT_COMPLETE")
    c.require(receipt["lock_sha256"] == old_lock_sha, "HISTORICAL_LOCK_RECEIPT_MISMATCH")
    selected_sha = c.sha(selected_path)
    c.require(selected_sha == receipt["selected_checkpoint_sha256"]
        == receipt["private_artifact_sha256"]["selected.pt"], "HISTORICAL_SELECTED_FILE_CHANGED")
    validation_sha = c.sha(directory / "source_val.npz")
    c.require(validation_sha == receipt["private_artifact_sha256"]["source_val.npz"],
        "HISTORICAL_SELECTED_VALIDATION_PREDICTIONS_CHANGED")
    device = torch.device(device if device is not None else old_lock["device"])
    state = torch.load(selected_path, map_location=device, weights_only=False)
    historical_train._validate_state(state, historical_train._identity(old_unit, old_lock_sha))
    model, initialization = build(old_unit["arm"], int(old_unit["seed"]), device)
    c.require(all(initialization[key] == old_unit[key] == receipt[key]
        for key in ("initial_state_sha256", "shared_initial_sha256")), "HISTORICAL_INITIALIZATION_CHANGED")
    c.require(state["model_state_sha256"] == receipt["selected_state_sha256"],
        "HISTORICAL_SELECTED_MODEL_RECEIPT_MISMATCH")
    c.require(state["successful_updates"] == receipt["best_step"]
        and state["best_validation_event_id"] == receipt["best_validation_event_id"],
        "HISTORICAL_SELECTED_EVENT_MISMATCH")
    model.load_state_dict(state["model"], strict=True)
    c.require(state_hash(model) == state["model_state_sha256"], "HISTORICAL_LOAD_STATE_CHANGED")
    identity = {"old_unit_id": old_unit["unit_id"], "old_lock_sha256": old_lock_sha,
        "old_receipt_sha256": c.sha(receipt_path), "old_selected_checkpoint_sha256": selected_sha,
        "old_source_validation_sha256": validation_sha,
        "old_selected_state_sha256": state["model_state_sha256"],
        "historical_best_step": receipt["best_step"], **initialization}
    return model, state, identity


def _comparison(original, guarded, selected):
    old, new = original[selected], guarded[selected]
    return {"cells": int(np.count_nonzero(selected)),
        "exact_equal": bool(np.array_equal(old, new)),
        "within_registered_tolerance": bool(np.allclose(old, new, atol=ATOL, rtol=RTOL)),
        "max_abs_difference": float(np.max(np.abs(old - new))) if old.size else 0.}


def predict_model_pair(model, pack, guard_columns=None, device=None):
    """Pure target-free forward helper, also exercised with synthetic weights."""
    device = torch.device(device if device is not None else next(model.parameters()).device)
    columns = guard_indices(pack["guard_zero_columns"] if guard_columns is None else guard_columns)
    features = np.asarray(pack["features"])
    c.require(features.dtype == np.float64 and features.ndim == 2 and features.shape[1] == INPUT_DIM,
        "INTERVENTION_REQUIRES_ORIGINAL_FULL_FP64_INPUTS")
    c.require(bool(np.isfinite(features).all()), "NONFINITE_ORIGINAL_INTERVENTION_INPUT")
    c.require(len(features) == len(pack["anchor"]) == len(pack["ids"]) > 0,
        "INTERVENTION_PREFIX_SUPPORT_CHANGED")
    guarded_pack = {"features": features, "anchor": pack["anchor"], "guard_zero_columns": columns}
    affected_full = np.any(features[:, columns] != 0, axis=1)
    # Literal FULL FP64 is the primary subset. Actual FP32 arm support is
    # supplemental, and must not redefine the declared affected population.
    effective_columns = columns
    if model.arm == "Summary-MLP-NM":
        effective_columns = columns[(columns < SHARED_DIM) | (columns >= SHARED_DIM + RAW_DIM)]
    affected_effective = np.any(features[:, effective_columns].astype(np.float32) != 0, axis=1)
    was_training = model.training
    old_queries, guarded_queries = [], []
    try:
        model.eval()
        with torch.no_grad():
            for start in range(0, len(features), 32):
                rows = slice(start, start + 32)
                old, _ = model(*historical_train.to_device(pack, rows, device, model.arm))
                guarded, _ = model(*train.to_device(guarded_pack, rows, device, model.arm))
                c.require(bool(torch.isfinite(old).all() and torch.isfinite(guarded).all()),
                    "NONFINITE_INTERVENTION_OUTPUT")
                old_queries.append(old.float().cpu().numpy())
                guarded_queries.append(guarded.float().cpu().numpy())
    finally:
        model.train(was_training)
    old_q, guard_q = np.concatenate(old_queries), np.concatenate(guarded_queries)
    old_dense, guard_dense = dense_from_queries(old_q), dense_from_queries(guard_q)
    all_rows = np.ones(len(features), bool)
    comparisons = {name: {"queries": _comparison(old_q, guard_q, selected),
            "dense": _comparison(old_dense, guard_dense, selected)}
        for name, selected in (("all", all_rows), ("affected_full_fp64", affected_full),
            ("unaffected_full_fp64", ~affected_full), ("affected_effective_arm_fp32", affected_effective),
            ("unaffected_effective_arm_fp32", ~affected_effective))}
    c.require(comparisons["unaffected_full_fp64"]["queries"]["within_registered_tolerance"]
        and comparisons["unaffected_full_fp64"]["dense"]["within_registered_tolerance"],
        "UNAFFECTED_INTERVENTION_OUTPUT_CHANGED")
    return {"old_queries": old_q, "guard_queries": guard_q, "old_prediction": old_dense,
        "guard_prediction": guard_dense, "affected_full": affected_full,
        "affected_effective": affected_effective, "comparisons": comparisons,
        "atol": ATOL, "rtol": RTOL, "target_arrays_read": False, "scoring_performed": False}


def predict_pair(unit, pack, guard_columns=None, device=None, role=None, lock=None):
    c.require(role in (None, "train", "val", "test"), "UNREGISTERED_INTERVENTION_ROLE")
    model, _, identity = load_old_selected(unit, device=device)
    result = predict_model_pair(model, pack, guard_columns=guard_columns, device=device)
    if role == "val":
        # Read only identifiers and predictions, never cached target arrays.
        old_file = c.OLD_PRIVATE / "runs" / identity["old_unit_id"] / "source_val.npz"
        cached = c.load_npz(old_file, keys=("ids", "queries", "prediction"))
        c.require(np.array_equal(cached["ids"], pack["ids"]), "HISTORICAL_VALIDATION_CELL_ORDER_CHANGED")
        c.require(cached["queries"].shape == result["old_queries"].shape
            and cached["prediction"].shape == result["old_prediction"].shape,
            "HISTORICAL_VALIDATION_PREDICTION_SUPPORT_CHANGED")
        full = np.ones(len(pack["ids"]), bool)
        replay = {"queries": _comparison(cached["queries"], result["old_queries"], full),
            "dense": _comparison(cached["prediction"], result["old_prediction"], full)}
        c.require(all(value["within_registered_tolerance"] for value in replay.values()),
            "HISTORICAL_SELECTED_VALIDATION_REPLAY_FAILED")
        result["historical_validation_replay"] = replay
    result["identity"] = identity
    result["role"] = role
    return result


def run_intervention(unit, role, pack, lock, device=None):
    """Archive new-name old/guard predictions; never alter historical artifacts."""
    c.require(role in ("train", "val", "test"), "UNREGISTERED_INTERVENTION_ROLE")
    c.require(c.read(c.LOCK) == lock, "INTERVENTION_LOCK_CHANGED")
    result = predict_pair(unit, pack, device=device, role=role, lock=lock)
    directory = c.PRIVATE / "fixed_weight_interventions" / result["identity"]["old_unit_id"] / role
    metadata = {"ids": pack["ids"], "sources": pack.get("sources", pack.get("domains")),
        "split_groups": pack["split_groups"], "anchor": pack["anchor"],
        "query_cycles": c.query_cycles(), "query_indices": c.query_indices(),
        "affected_full": result["affected_full"], "affected_effective": result["affected_effective"]}
    for name in ("old", "guard"):
        c.save_npz(directory / (name + "_input.npz"), queries=result[name + "_queries"],
            prediction=result[name + "_prediction"], **metadata)
    receipt = {"status": "COMPLETE", "unit_id": unit["unit_id"], "role": role,
        "identity": result["identity"], "lock_sha256": c.sha(c.LOCK), "input_pipeline": INPUT_PIPELINE,
        "guard_sha256": unit.get("guard_sha256"), "atol": ATOL, "rtol": RTOL,
        "target_arrays_read": False, "scoring_performed": False, "optimizer_updates": 0,
        "comparisons": result["comparisons"],
        "historical_validation_replay": result.get("historical_validation_replay"),
        "artifacts": {name: c.item(directory / (name + "_input.npz")) for name in ("old", "guard")}}
    c.write(directory / "receipt.json", receipt)
    return receipt

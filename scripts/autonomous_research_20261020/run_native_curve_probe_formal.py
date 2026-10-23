"""One claimed source fit, independent source replay and an unscored barrier.

No fit runs on import. There is no held-label reader/scorer, publisher, process
exit writer, automatic retry or resume. Only the externally locked driver may
launch one unit, observe its actual exit and publish receipts before another.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
import traceback

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.autonomous_research_20261020 import native_curve_probe_training as training
from src.models.native_curve_information_probe import NativeCurveInformationProbe

VIEWS = ("base", "fused")
SOURCE_ROLES = ("source-train", "source-val")
HELD_KEYS = frozenset(("queries", "base_queries", "residual_queries", "prediction", "base_prediction",
                       "ids", "domains", "anchor_encoded", "soh_encoded", "query_positions"))


def _common(common=None):
    if common is not None:
        return common
    from scripts.autonomous_research_20261020 import native_curve_probe_common
    return native_curve_probe_common


def need(condition, code):
    if not condition:
        raise RuntimeError(code)


def nested_equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(nested_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(nested_equal(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def epoch_order(generator, rows):
    order = torch.randperm(rows, generator=generator)
    return order, hashlib.sha256(order.numpy().tobytes()).hexdigest()


def rng_state(generator):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state().clone(), "shuffle_generator": generator.get_state().clone()}


def checked_rng_restore(state):
    """Restore into disposable RNG objects, without a new optimization step."""
    need(set(state) == {"python", "numpy", "torch", "shuffle_generator"}, "COMPLETE_CPU_RNG_STATE_REQUIRED")
    python_rng, numpy_rng = random.Random(), np.random.RandomState()
    torch_rng, shuffle_rng = torch.Generator(), torch.Generator()
    python_rng.setstate(state["python"])
    numpy_rng.set_state(state["numpy"])
    torch_rng.set_state(state["torch"])
    shuffle_rng.set_state(state["shuffle_generator"])
    need(nested_equal(python_rng.getstate(), state["python"]) and
         nested_equal(numpy_rng.get_state(), state["numpy"]) and
         torch.equal(torch_rng.get_state(), state["torch"]) and
         torch.equal(shuffle_rng.get_state(), state["shuffle_generator"]), "SERIALIZED_CPU_RNG_RESTORE_CHANGED")


def prefix_tensors(values):
    """Explicit four-field whitelist; never pass a label container to inference."""
    return {key: torch.from_numpy(np.array(values[key], copy=True)) for key in ("S", "RAW", "point_valid", "z100")}


def validate_source_roles(fit, selection):
    for values, role in zip((fit, selection), SOURCE_ROLES):
        need(values.get("role") == role, "EXACT_NONHELD_SOURCE_ROLE_REQUIRED")
        rows = len(values["S"])
        need(rows > 0, "NONEMPTY_SOURCE_ROLE_REQUIRED")
        shapes = {"S": (rows, 100), "RAW": (rows, 100, 2, 3, 150),
                  "point_valid": (rows, 100, 2, 150), "soh_encoded": (rows, 100), "z100": (rows,),
                  "target": (rows, 5000), "mask": (rows, 5000), "ids": (rows,), "domains": (rows,)}
        need(all(isinstance(values.get(key), np.ndarray) and values[key].shape == shape for key, shape in shapes.items()),
             "SOURCE_SHAPE_CHANGED")
        need(values["point_valid"].dtype == values["mask"].dtype == np.bool_, "BOOLEAN_INPUT_AND_TARGET_SUPPORT_REQUIRED")
        need(all(values[key].dtype == np.float32 for key in ("S", "RAW", "soh_encoded", "z100", "target")),
             "SOURCE_NUMERIC_FP32_REQUIRED")
        need(np.isfinite(values["target"][values["mask"]]).all(), "SUPPORTED_SOURCE_TARGET_NONFINITE")
        need(np.array_equal(values["z100"], values["soh_encoded"][:, 99]), "INPUT_ANCHOR_CHANGED")
        need(len(set(values["ids"].tolist())) == rows, "DUPLICATE_SOURCE_ROLE_MEMBER")
    need(not set(fit["ids"].tolist()) & set(selection["ids"].tolist()), "SOURCE_FIT_SELECTION_OVERLAP")


def predict_views(model, values, mode, *, common=None):
    c = _common(common)
    need("target" not in values and "mask" not in values, "INFERENCE_FORBIDS_TARGET_AND_SCORING_MASK")
    predicted = training.predict_queries(model, prefix_tensors(values), mode)
    result = {key: value.cpu().numpy() for key, value in predicted.items()}
    for key in VIEWS:
        result[key + "_dense"] = c.old.dense_from_queries(result[key], values["soh_encoded"])
        need(result[key + "_dense"].shape == (len(values["S"]), 5000) and
             np.isfinite(result[key + "_dense"]).all(), "FINITE_DENSE_PREDICTIONS_REQUIRED")
    return result


def evaluate_source(model, values, mode, *, common=None):
    c = _common(common)
    need(values.get("role") in SOURCE_ROLES and "target" in values and "mask" in values,
         "ONLY_FIT_OR_SELECTION_MAY_BE_SCORED")
    prefix = {key: value for key, value in values.items() if key not in ("target", "mask")}
    predicted = predict_views(model, prefix, mode, common=c)
    evaluated = {}
    for view in VIEWS:
        summary, rows, valid = c.old.score_predictions(predicted[view + "_dense"], values)
        evaluated[view] = {"queries": predicted[view], "prediction": predicted[view + "_dense"],
                           "summary": summary, "rows": rows, "valid": valid}
    return evaluated


def save_evaluation(directory, label, values, assessed, *, common=None):
    c = _common(common)
    for view in VIEWS:
        result = assessed[view]
        c.save_npz(directory / f"{label}_{view}_predictions_labels_masks.npz", queries=result["queries"],
                   prediction=result["prediction"], target=values["target"], mask=result["valid"],
                   original_target_mask=values["mask"], ids=values["ids"], domains=values["domains"],
                   anchor_encoded=values["z100"], query_positions=c.old.query_positions())
        c.jwrite(directory / f"{label}_{view}_metrics.json", {"summary": result["summary"], "rows": result["rows"]})


def selection_decision(score, best_score, best_epoch, stale, epoch):
    need(isinstance(score, (int, float, np.floating)) and math.isfinite(float(score)) and score >= 0,
         "FINITE_REAL_CAPACITY_SELECTION_MAE_REQUIRED")
    improved = score < best_score
    return {"improved": improved, "best_score": float(score) if improved else best_score,
            "best_epoch": epoch if improved else best_epoch, "stale": 0 if improved else stale + 1}


def _new_state_sha(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if not name.startswith("base."):
            digest.update(name.encode())
            digest.update(value.cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _gradient_report(model, seen, nonzero):
    rows = [{"name": name, "scalars": parameter.numel(), "connected": seen[name],
             "ever_nonzero_data_gradient_scalars": int(nonzero[name].sum())}
            for name, parameter in model.named_parameters() if not name.startswith("base.")]
    modules = ("curve1", "curve2", "record", "temporal", "fusion", "out")
    return {"parameter_tensors": len(rows), "trainable_parameters": sum(row["scalars"] for row in rows),
            "connected_parameter_tensors": sum(row["connected"] for row in rows),
            "ever_nonzero_parameter_tensors": sum(row["ever_nonzero_data_gradient_scalars"] > 0 for row in rows),
            "ever_nonzero_gradient_scalars": sum(row["ever_nonzero_data_gradient_scalars"] for row in rows),
            "module_ever_nonzero_data_gradient": {module: any(row["ever_nonzero_data_gradient_scalars"] > 0
                for row in rows if row["name"].startswith(module + ".")) for module in modules}, "parameters": rows,
            "all_scalar_entries_nonzero_not_required": True,
            "weight_decay_changes_not_counted_as_data_gradient": True,
            "empirical_gradient_support_not_effective_capacity": True}


def _restore_source(path, expected_sha, label, unit, lock_sha, validation, directory, attempt, progress, *, common=None):
    c = _common(common)
    need(path.parent.resolve() == directory.resolve() and path.name in ("selected.pt", "last.pt") and
         c.sha(path) == expected_sha, "NEW_OWN_CHECKPOINT_IDENTITY_CHANGED")
    attempt["checkpoint_restore_attempts"] += 1
    progress(phase="BEFORE_SOURCE_CHECKPOINT_RESTORE", checkpoint=label)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    attempt["checkpoint_restores_completed"] += 1
    current, current_sha = c.verify_lock()
    bound = c.selected_h(current, unit)
    need(current_sha == lock_sha and checkpoint["schema"] == "NATIVE_CURVE_FORMAL_CHECKPOINT_V1" and
         checkpoint["input_binding"] == current["input_binding"] and
         checkpoint["source_target_binding"] == current["source_target_binding"] and
         checkpoint["selected_H_binding"] == bound and checkpoint["contract"] == c.CONTRACT and
         checkpoint["base_state_sha256"] == bound["selected_state_sha256"], "CHECKPOINT_FROZEN_SOURCE_BINDING_CHANGED")
    need(checkpoint["unit"] == unit and checkpoint["lock_sha256"] == lock_sha and
         checkpoint["cursor"]["epoch_complete"] is True and checkpoint["cursor"]["epoch"] == checkpoint["epoch"],
         "CHECKPOINT_UNIT_LOCK_OR_CURSOR_CHANGED")
    need(checkpoint["cursor"]["batch_start"] == checkpoint["orders"][-1]["rows"] and
         len(checkpoint["history"]) == len(checkpoint["orders"]) == checkpoint["epoch"], "CHECKPOINT_EPOCH_CURSOR_INCOMPLETE")
    model = NativeCurveInformationProbe(unit["seed"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    optimizer = training.make_optimizer(model)
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    training._validate_updated_optimizer(model, optimizer)
    need(all(float(state["step"]) == checkpoint["attempt"]["optimizer_steps"] for state in optimizer.state.values()),
         "CHECKPOINT_ADAMW_STEP_CURSOR_CHANGED")
    need(nested_equal(optimizer.state_dict(), checkpoint["optimizer_state"]), "ADAMW_DISK_RESTORE_CHANGED")
    checked_rng_restore(checkpoint["rng"])
    need(c.old.state_sha(model) == checkpoint["model_state_sha256"] and
         c.old.state_sha(model.base) == checkpoint["base_state_sha256"], "MODEL_DISK_RESTORE_CHANGED")
    evaluated = evaluate_source(model, validation, unit["mode"], common=c)
    checks = {}
    for view in VIEWS:
        saved_path = directory / f"{label}_{view}_predictions_labels_masks.npz"
        with np.load(saved_path, allow_pickle=False) as saved:
            need(set(saved.files) == {"queries", "prediction", "target", "mask", "original_target_mask", "ids", "domains",
                                     "anchor_encoded", "query_positions"}, "SAVED_SOURCE_PACK_KEYS_CHANGED")
            checks[view] = {"queries_exact": np.array_equal(saved["queries"], evaluated[view]["queries"]),
                "dense_exact": np.array_equal(saved["prediction"], evaluated[view]["prediction"]),
                "scoring_mask_exact": np.array_equal(saved["mask"], evaluated[view]["valid"]),
                "target_exact": np.array_equal(saved["target"], validation["target"], equal_nan=True),
                "target_mask_exact": np.array_equal(saved["original_target_mask"], validation["mask"]),
                "member_order_exact": np.array_equal(saved["ids"], validation["ids"]),
                "domain_order_exact": np.array_equal(saved["domains"], validation["domains"]),
                "anchor_exact": np.array_equal(saved["anchor_encoded"], validation["z100"]),
                "queries_grid_exact": np.array_equal(saved["query_positions"], c.old.query_positions())}
        need(all(checks[view].values()), "SOURCE_DISK_REPLAY_DIFFERS")
        need(c.read(directory / f"{label}_{view}_metrics.json")["summary"] == evaluated[view]["summary"],
             "SOURCE_SUMMARY_DISK_REPLAY_DIFFERS")
    return model, checkpoint, evaluated, {"status": "PASS", "epoch": checkpoint["epoch"], "checks": checks,
        "model_state_exact": True, "optimizer_state_exact": True, "serialized_CPU_RNG_restore_exact": True,
        "same_inference_implementation": True, "additional_optimizer_steps": 0,
        "automatic_resume_or_real_next_update_tested": False}


def _save_held(model, checkpoint, held, unit, lock_sha, directory, attempt, progress, *, common=None):
    c = _common(common)
    need("target" not in held and "mask" not in held, "HELD_MUST_BE_PREFIX_ONLY")
    predicted = predict_views(model, held, unit["mode"], common=c)
    payload = {"queries": predicted["fused"], "base_queries": predicted["base"],
               "residual_queries": predicted["residual"], "prediction": predicted["fused_dense"],
               "base_prediction": predicted["base_dense"], "ids": held["ids"], "domains": held["domains"],
               "anchor_encoded": held["z100"], "soh_encoded": held["soh_encoded"],
               "query_positions": c.old.query_positions()}
    need(set(payload) == HELD_KEYS, "EXACT_TARGET_FREE_HELD_PACK_REQUIRED")
    c.save_npz(directory / "held_predictions.npz", **payload)
    # A second fresh model loads the delivered selected file, not a copied object.
    path = directory / "selected.pt"
    expected_sha = c.sha(path)
    attempt["checkpoint_restore_attempts"] += 1
    progress(phase="BEFORE_FRESH_HELD_REPLAY")
    own = torch.load(path, map_location="cpu", weights_only=False)
    attempt["checkpoint_restores_completed"] += 1
    need(own["unit"] == unit and own["lock_sha256"] == lock_sha and own["model_state_sha256"] == checkpoint["model_state_sha256"]
         and c.sha(path) == expected_sha, "FRESH_HELD_MODEL_IDENTITY_CHANGED")
    fresh = NativeCurveInformationProbe(unit["seed"])
    fresh.load_state_dict(own["model_state"], strict=True)
    again = predict_views(fresh, held, unit["mode"], common=c)
    checks = {key: np.array_equal(predicted[key], again[key]) for key in predicted}
    need(all(checks.values()) and c.old.state_sha(fresh.base) == checkpoint["base_state_sha256"],
         "FRESH_HELD_MODEL_REPLAY_DIFFERS")
    with np.load(directory / "held_predictions.npz", allow_pickle=False) as saved:
        need(set(saved.files) == HELD_KEYS and all(np.array_equal(saved[key], value) for key, value in payload.items()),
             "TARGET_FREE_HELD_DISK_REPLAY_DIFFERS")
    c.jwrite(directory / "held_replay.json", {"status": "PASS", "checks": checks,
        "saved_target_free_pack_exact": True, "fresh_model_from_delivered_selected_file": True,
        "base_state_exact": True, "held_label_decodes": 0, "held_scores_computed": 0,
        "selected_state_sha256": checkpoint["model_state_sha256"], "same_inference_implementation": True})


def train_unit(unit, lock, lock_sha, *, common=None):
    c = _common(common)
    need(unit in lock["P0_units"] + lock["P1_conditional_units"], "REGISTERED_NATIVE_UNIT_REQUIRED")
    c.assert_phase_authorized(lock, unit["phase"])
    current, current_sha = c.verify_lock()
    need(current == lock and current_sha == lock_sha, "CURRENT_PUBLISHED_FORMAL_LOCK_REQUIRED")
    directory = c.private_run(unit)
    need(not c.receipt_path(unit).exists() and not directory.exists(), "CLAIMED_OR_COMPLETED_FIT_NO_AUTOMATIC_RETRY")
    directory.parent.mkdir(parents=True, exist_ok=True)
    need(directory.resolve().is_relative_to((c.PRIVATE / "runs").resolve()) and not directory.is_symlink(),
         "EXACT_NEW_PRIVATE_RUN_PATH_REQUIRED")
    directory.mkdir(exist_ok=False)
    with (directory / "CLAIM.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump({"unit": unit, "lock_sha256": lock_sha, "automatic_retry": False}, stream)
        stream.write("\n")
    attempt = {"unit_attempts": 1, "formal_fit_attempts": 0, "completed_formal_fits": 0,
        "batch_attempts": 0, "completed_batches": 0, "optimizer_step_attempts": 0, "optimizer_steps": 0,
        "skipped_empty_batches": 0, "completed_epochs": 0, "checkpoint_restore_attempts": 0,
        "checkpoint_restores_completed": 0, "automatic_fit_retries": 0, "debug_optimizer_updates": 0,
        "synthetic_optimizer_updates": 0, "held_label_decodes": 0, "held_scores_computed": 0,
        "inner_evaluations": 0, "outer_evaluations": 0}
    history, orders, gradient_batches = [], [], []
    epoch, best_epoch, best_score, stale = 0, None, math.inf, 0
    model = optimizer = generator = None
    cursor = {"epoch": 0, "batch_start": 0, "epoch_complete": False, "step_state": "NOT_STARTED"}
    started = time.monotonic()

    def progress(**position):
        c.jwrite(directory / "ledger.json", {**attempt, "cursor": dict(cursor), **position})

    try:
        progress(phase="SOURCE_PREFLIGHT")
        train, validation = c.load_unit_data(lock, unit)
        validate_source_roles(train, validation)
        bound = c.selected_h(lock, unit)
        torch.set_num_threads(1)
        random.seed(unit["seed"])
        np.random.seed(unit["seed"])
        torch.default_generator.manual_seed(unit["seed"])
        model = c.build_for_unit(lock, unit)
        training.trainable_parameters(model)
        initial, base_initial, branch_initial = c.old.state_sha(model), c.old.state_sha(model.base), _new_state_sha(model)
        need(base_initial == bound["selected_state_sha256"], "BOUND_SELECTED_H_NOT_REUSED_EXACTLY")
        optimizer = training.make_optimizer(model)
        generator = torch.Generator().manual_seed(unit["seed"])
        prefix = prefix_tensors(train)
        indices = c.old.query_indices()
        target = torch.from_numpy(np.array(train["target"][:, indices], dtype=np.float32, copy=True))
        valid = torch.from_numpy(np.array(train["mask"][:, indices], dtype=np.bool_, copy=True))
        parameters = tuple((name, value) for name, value in model.named_parameters() if not name.startswith("base."))
        seen = {name: False for name, _ in parameters}
        nonzero = {name: torch.zeros_like(value, dtype=torch.bool) for name, value in parameters}
        attempt["formal_fit_attempts"] = 1
        progress(phase="FORMAL_OPTIMIZATION_START")
        for epoch in range(1, 41):
            order, digest = epoch_order(generator, len(target))
            order_row = {"epoch": epoch, "rows": len(target), "shuffle_order_sha256": digest}
            orders.append(order_row)
            c.jwrite(directory / "orders.json", orders)
            squared_sum, count_sum = 0., 0
            batch_counts = []
            for start in range(0, len(order), 32):
                batch = order[start:start + 32]
                cursor.update(epoch=epoch, batch_start=start, epoch_complete=False, step_state="BEFORE_BATCH")
                attempt["batch_attempts"] += 1
                batch_count = int(valid[batch].sum())
                batch_counts.append(batch_count)

                def before(result):
                    need(result.count == batch_count and result.count > 0, "QUERY_SUPPORT_COUNT_CHANGED")
                    summaries = []
                    for name, value in parameters:
                        need(value.grad is not None and bool(torch.isfinite(value.grad).all()), "CONNECTED_FINITE_NEW_GRADIENT_REQUIRED")
                        seen[name] = True
                        nonzero[name] |= value.grad.detach() != 0
                        summaries.append({"name": name, "nonzero_scalars": int(torch.count_nonzero(value.grad)),
                                          "data_gradient_l2_after_clip": float(torch.linalg.vector_norm(value.grad))})
                    gradient_batches.append({"epoch": epoch, "batch_start": start, "parameters": summaries,
                                             "total_norm_before_clip": result.gradient_norm_before_clip})
                    attempt["optimizer_step_attempts"] += 1
                    cursor["step_state"] = "BEFORE_OPTIMIZER_STEP"
                    progress(phase="BEFORE_OPTIMIZER_STEP", supported_queries=batch_count)

                def after(result):
                    attempt["optimizer_steps"] += 1
                    cursor["step_state"] = "OPTIMIZER_STEP_RETURNED"
                    progress(phase="OPTIMIZER_STEP_RETURNED", supported_queries=result.count)

                result = training.train_batch(model, optimizer, {key: value[batch] for key, value in prefix.items()},
                    target[batch], valid[batch], unit["mode"], before_step=before, after_step=after)
                if result.skipped:
                    need(batch_count == 0, "NONEMPTY_BATCH_INCORRECTLY_SKIPPED")
                    attempt["skipped_empty_batches"] += 1
                else:
                    need(result.optimizer_step_calls == 1, "EXACT_ONE_NEW_OPTIMIZER_STEP_REQUIRED")
                    squared_sum += result.squared_error
                    count_sum += result.count
                attempt["completed_batches"] += 1
                cursor.update(batch_start=start + len(batch), step_state="BATCH_COMPLETE")
                progress(phase="BATCH_COMPLETE", supported_queries=batch_count)
            need(count_sum > 0, "EMPTY_SUPERVISION_EPOCH")
            need(c.old.state_sha(model.base) == base_initial, "FROZEN_SELECTED_H_CHANGED")
            assessed = evaluate_source(model, validation, unit["mode"], common=c)
            score = assessed["fused"]["summary"]["full"]["mae"]
            selected = selection_decision(score, best_score, best_epoch, stale, epoch)
            best_score, best_epoch, stale = selected["best_score"], selected["best_epoch"], selected["stale"]
            history.append({"epoch": epoch, "train_fused_query_mse_encoded": squared_sum / count_sum,
                "train_query_labels": count_sum, "batch_query_counts": batch_counts,
                "optimizer_steps_cumulative": attempt["optimizer_steps"], "shuffle_order_sha256": digest,
                "selection_fused_full_mae": float(score), "improved": selected["improved"],
                "best_epoch": best_epoch, "best_score": best_score, "stale_epochs": stale,
                "source_validation": {view: assessed[view]["summary"] for view in VIEWS}})
            attempt["completed_epochs"] = epoch
            cursor.update(epoch=epoch, batch_start=len(target), epoch_complete=True, step_state="EPOCH_COMPLETE")
            checkpoint = {"schema": "NATIVE_CURVE_FORMAL_CHECKPOINT_V1", "unit": unit, "lock_sha256": lock_sha,
                "epoch": epoch, "cursor": dict(cursor), "model_state": model.state_dict(),
                "model_state_sha256": c.old.state_sha(model), "base_state_sha256": base_initial,
                "optimizer_state": optimizer.state_dict(), "rng": rng_state(generator),
                "initial_state_sha256": initial, "new_branch_initial_state_sha256": branch_initial,
                "selected_H_binding": bound, "input_binding": lock["input_binding"],
                "source_target_binding": lock["source_target_binding"], "best_epoch": best_epoch,
                "best_score": best_score, "stale_epochs": stale, "history": list(history), "orders": list(orders),
                "attempt": dict(attempt), "gradient_seen": dict(seen), "gradient_ever_nonzero": nonzero,
                "contract": c.CONTRACT, "automatic_resume": False}
            c.save_torch(directory / "last.pt", checkpoint)
            save_evaluation(directory, "last", validation, assessed, common=c)
            if selected["improved"]:
                c.save_torch(directory / "selected.pt", checkpoint)
                save_evaluation(directory, "selected", validation, assessed, common=c)
            c.jwrite(directory / "history.json", history)
            c.jwrite(directory / "gradient_batches.json", gradient_batches)
            progress(phase="EPOCH_COMPLETE")
            if stale >= 10:
                break
        gradient = _gradient_report(model, seen, nonzero)
        need(gradient["connected_parameter_tensors"] == gradient["parameter_tensors"], "A_NEW_PARAMETER_TENSOR_WAS_DISCONNECTED")
        c.jwrite(directory / "gradient.json", gradient)
        checkpoint_hashes = {name: c.sha(directory / (name + ".pt")) for name in ("selected", "last")}
        restored = {}
        for label in ("selected", "last"):
            restored[label] = _restore_source(directory / (label + ".pt"), checkpoint_hashes[label], label,
                unit, lock_sha, validation, directory, attempt, progress, common=c)
        selected_model, selected_cp, selected_eval, selected_replay = restored["selected"]
        need(selected_cp["epoch"] == best_epoch and restored["last"][1]["epoch"] == epoch, "DELIVERED_CHECKPOINT_EPOCH_CHANGED")
        c.jwrite(directory / "replay.json", {"status": "PASS", "selected": selected_replay,
                                           "last": restored["last"][3], "max_absolute_difference": 0.})
        held = c.load_held_inputs(lock, unit)
        _save_held(selected_model, selected_cp, held, unit, lock_sha, directory, attempt, progress, common=c)
        need(attempt["optimizer_step_attempts"] == attempt["optimizer_steps"] > 0 and
             attempt["batch_attempts"] == attempt["completed_batches"] and
             attempt["checkpoint_restore_attempts"] == attempt["checkpoint_restores_completed"] == 3,
             "FORMAL_STEP_BATCH_OR_RESTORE_ACCOUNTING_MISMATCH")
        attempt["completed_formal_fits"] = 1
        progress(phase="COMPLETE_LOGICAL_SOURCE_FIT")
        c.jwrite(directory / "DONE.json", {"status": "COMPLETE", "unit": unit, "lock_sha256": lock_sha, "attempt": attempt})
        c.IO.write_receipt(directory / "IO_RECEIPT.json")
        execution_path = c.receipt_path(unit).parent / "execution_receipt.json"
        c.jwrite(execution_path, {"status": "COMPLETE", "unit": unit, "lock_sha256": lock_sha,
            "attempt": attempt, "selected_epoch": best_epoch, "completed_epochs": epoch,
            "logical_source_completion_only": True, "actual_process_exit_not_yet_observed": True})
        artifacts = {path.name: c.sha(path) for path in sorted(directory.iterdir()) if path.is_file()}
        receipt = {"schema": "NATIVE_CURVE_FORMAL_SOURCE_RECEIPT_V1", "status": "COMPLETE", "unit": unit,
            "lock_sha256": lock_sha, "attempt": attempt, "selected_epoch": best_epoch, "completed_epochs": epoch,
            "selection_rule": "earliest_strict_nonheld_equal_domain_battery_real_capacity_full_MAE",
            "source_train_rows": len(train["S"]), "source_selection_rows": len(validation["S"]),
            "initial_state_sha256": initial, "new_branch_initial_state_sha256": branch_initial,
            "base_state_sha256": base_initial, "selected_state_sha256": selected_cp["model_state_sha256"],
            "selected_H_checkpoint_sha256": bound["selected"]["sha256"], "parameters": model.parameter_counts(),
            "selected_source_validation": {view: selected_eval[view]["summary"] for view in VIEWS},
            "gradient_summary": {key: value for key, value in gradient.items() if key != "parameters"},
            "private_artifact_sha256": artifacts, "execution_receipt_sha256": c.sha(execution_path),
            "seconds": time.monotonic() - started, "held_label_decodes": 0, "held_scores_computed": 0,
            "inner_evaluations": 0, "outer_evaluations": 0, "automatic_retry": False,
            "logical_source_completion_only": True, "actual_process_exit_not_yet_observed": True}
        c.jwrite(c.receipt_path(unit), receipt)
        return checked_receipt(unit, lock_sha, require_exit=False, require_publication=False, common=c)
    except BaseException as error:
        try:
            if model is not None and optimizer is not None and generator is not None:
                c.save_torch(directory / "failed_last.pt", {"unit": unit, "lock_sha256": lock_sha,
                    "cursor": dict(cursor), "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "rng": rng_state(generator), "history": history, "orders": orders, "attempt": dict(attempt),
                    "automatic_resume": False})
            progress(phase="FAILED_NO_AUTOMATIC_RETRY")
            c.jwrite(directory / "history.json", history)
            c.jwrite(directory / "gradient_batches.json", gradient_batches)
            c.jwrite(directory / "FAILURE.json", {"unit": unit, "lock_sha256": lock_sha,
                "error_type": type(error).__name__, "traceback": traceback.format_exc(), "attempt": attempt, "cursor": cursor})
            failed = {"status": "FAILED", "unit": unit, "lock_sha256": lock_sha, "attempt": attempt,
                      "error_type": type(error).__name__, "automatic_retry": False}
            c.jwrite(c.receipt_path(unit).parent / "execution_receipt.json", failed)
            c.jwrite(c.receipt_path(unit), failed)
            c.IO.write_receipt(directory / "IO_RECEIPT.json")
        except BaseException as recording_error:
            print(json.dumps({"status": "FAILED", "error_type": type(error).__name__,
                              "recording_error_type": type(recording_error).__name__}), file=sys.stderr)
        raise
    finally:
        model = optimizer = generator = None
        gc.collect()


def _check_history(receipt, directory, *, common=None):
    c = _common(common)
    history, orders = c.read(directory / "history.json"), c.read(directory / "orders.json")
    completed = receipt["completed_epochs"]
    need(len(history) == len(orders) == completed and [r["epoch"] for r in history] == list(range(1, completed + 1)),
         "COMPLETE_ORDERED_EPOCH_HISTORY_REQUIRED")
    generator = torch.Generator().manual_seed(receipt["unit"]["seed"])
    best, best_epoch, stale = math.inf, None, 0
    updates = skips = batches = 0
    for epoch, (row, order_row) in enumerate(zip(history, orders), 1):
        _, digest = epoch_order(generator, receipt["source_train_rows"])
        need(order_row == {"epoch": epoch, "rows": receipt["source_train_rows"], "shuffle_order_sha256": digest} and
             row["shuffle_order_sha256"] == digest, "REGISTERED_SEED_SHUFFLE_HISTORY_CHANGED")
        scores = row["source_validation"]["fused"]["full"]["mae"]
        need(scores == row["selection_fused_full_mae"], "SELECTION_SCORE_HISTORY_CHANGED")
        decided = selection_decision(scores, best, best_epoch, stale, epoch)
        need(all(row[key] == value for key, value in decided.items() if key != "stale") and
             row["stale_epochs"] == decided["stale"], "EARLIEST_STRICT_SELECTION_HISTORY_CHANGED")
        best, best_epoch, stale = decided["best_score"], decided["best_epoch"], decided["stale"]
        counts = row["batch_query_counts"]
        need(len(counts) == math.ceil(receipt["source_train_rows"] / 32) and all(isinstance(v, int) and v >= 0 for v in counts),
             "PER_BATCH_QUERY_SUPPORT_HISTORY_REQUIRED")
        need(sum(counts) == row["train_query_labels"] > 0, "EPOCH_QUERY_SUPPORT_TOTAL_CHANGED")
        updates += sum(v > 0 for v in counts)
        skips += sum(v == 0 for v in counts)
        batches += len(counts)
        need(row["optimizer_steps_cumulative"] == updates and (epoch == completed or stale < 10),
             "STEP_COUNT_OR_PREMATURE_CONTINUATION_CHANGED")
    need(best_epoch == receipt["selected_epoch"] and (completed == 40 or stale == 10), "PATIENCE_OR_SELECTED_EPOCH_CHANGED")
    attempt = receipt["attempt"]
    need(attempt["optimizer_steps"] == updates and attempt["skipped_empty_batches"] == skips and
         attempt["batch_attempts"] == attempt["completed_batches"] == batches, "HISTORY_BATCH_ACCOUNTING_CHANGED")
    return history, orders


def checked_receipt(unit, lock_sha, *, require_exit=True, require_publication=True, common=None):
    c = _common(common)
    receipt = c.read(c.receipt_path(unit))
    need(receipt.get("status") == "COMPLETE" and receipt.get("unit") == unit and receipt.get("lock_sha256") == lock_sha,
         "COMPLETE_SAME_UNIT_SOURCE_RECEIPT_REQUIRED")
    attempt = receipt["attempt"]
    need(attempt["formal_fit_attempts"] == attempt["completed_formal_fits"] == 1 and
         attempt["completed_epochs"] == receipt["completed_epochs"] and 1 <= receipt["selected_epoch"] <= receipt["completed_epochs"] <= 40,
         "EXACT_ONE_COMPLETE_FORMAL_FIT_REQUIRED")
    need(attempt["optimizer_step_attempts"] == attempt["optimizer_steps"] > 0 and
         attempt["checkpoint_restore_attempts"] == attempt["checkpoint_restores_completed"] == 3 and
         all(attempt[key] == 0 for key in ("automatic_fit_retries", "debug_optimizer_updates", "synthetic_optimizer_updates",
               "held_label_decodes", "held_scores_computed", "inner_evaluations", "outer_evaluations")),
         "FORMAL_COUNTERS_OR_SEALED_ROLE_CHANGED")
    directory = c.private_run(unit)
    artifacts = receipt.get("private_artifact_sha256", {})
    required = {"CLAIM.json", "DONE.json", "ledger.json", "history.json", "orders.json", "gradient.json", "gradient_batches.json",
                "selected.pt", "last.pt", "replay.json", "held_replay.json", "held_predictions.npz", "IO_RECEIPT.json"}
    for label in ("selected", "last"):
        for view in VIEWS:
            required |= {f"{label}_{view}_predictions_labels_masks.npz", f"{label}_{view}_metrics.json"}
    need(required <= set(artifacts), "REQUIRED_DELIVERY_ARTIFACT_MISSING")
    for name, digest in artifacts.items():
        need(Path(name).name == name and c.sha(directory / name) == digest, "PRIVATE_DELIVERY_ARTIFACT_CHANGED")
    done, ledger = c.read(directory / "DONE.json"), c.read(directory / "ledger.json")
    need(done == {"status": "COMPLETE", "unit": unit, "lock_sha256": lock_sha, "attempt": attempt} and
         all(ledger[key] == value for key, value in attempt.items()), "DONE_OR_LEDGER_COUNTER_CHANGED")
    replay, held_replay = c.read(directory / "replay.json"), c.read(directory / "held_replay.json")
    need(replay.get("status") == held_replay.get("status") == "PASS" and replay.get("max_absolute_difference") == 0. and
         all(replay[label].get("status") == "PASS" and replay[label]["model_state_exact"] is True and
             replay[label]["optimizer_state_exact"] is True and replay[label]["serialized_CPU_RNG_restore_exact"] is True and
             set(replay[label]["checks"]) == set(VIEWS) and all(all(checks.values()) for checks in replay[label]["checks"].values())
             for label in ("selected", "last")) and
         all(held_replay["checks"].values()) and held_replay["saved_target_free_pack_exact"] is True and
         held_replay["base_state_exact"] is True, "SOURCE_OR_HELD_REPLAY_NOT_PASS")
    _check_history(receipt, directory, common=c)
    execution_path = c.receipt_path(unit).parent / "execution_receipt.json"
    need(c.sha(execution_path) == receipt["execution_receipt_sha256"], "EXECUTION_RECEIPT_BYTES_CHANGED")
    execution = c.read(execution_path)
    need(execution.get("status") == "COMPLETE" and execution.get("unit") == unit and
         execution.get("lock_sha256") == lock_sha and execution.get("attempt") == attempt, "LOGICAL_EXECUTION_RECEIPT_CHANGED")
    if require_exit or require_publication:
        exit_path = c.receipt_path(unit).parent / "PROCESS_EXIT_RECEIPT.json"
        actual = c.read(exit_path)
        need(actual.get("status") == "COMPLETE_EXIT_0" and type(actual.get("exit_code")) is int and actual["exit_code"] == 0 and
             actual.get("unit_id") == unit["unit_id"] and actual.get("lock_sha256") == lock_sha and
             actual.get("source_receipt_sha256") == c.sha(c.receipt_path(unit)), "EXTERNAL_OBSERVED_PROCESS_EXIT_0_REQUIRED")
        if "execution_receipt_sha256" in actual:
            need(actual["execution_receipt_sha256"] == c.sha(execution_path), "PROCESS_EXIT_EXECUTION_BINDING_CHANGED")
    if require_publication:
        published = c.read(directory / "UNIT_PUBLICATION.json")
        need(published.get("status") == "REMOTE_VERIFIED" and published.get("unit_id") == unit["unit_id"] and
             published.get("lock_sha256") == lock_sha and published.get("published_repository") == "fallenplum/PCSA" and
             isinstance(published.get("branch"), str) and bool(published["branch"]) and
             re.fullmatch("[0-9a-f]{40}", published.get("remote_commit", "")) is not None and
             published.get("source_receipt_sha256") == c.sha(c.receipt_path(unit)) and
             published.get("execution_receipt_sha256") == c.sha(execution_path) and
             published.get("process_exit_receipt_sha256") == c.sha(exit_path), "EXTERNAL_REMOTE_UNIT_PUBLICATION_REQUIRED")
    return receipt


def completion_barrier(lock, lock_sha, phase, *, common=None):
    c = _common(common)
    current, current_sha = c.verify_lock()
    need(current == lock and current_sha == lock_sha, "CURRENT_PUBLISHED_LOCK_REQUIRED_FOR_BARRIER")
    c.assert_phase_authorized(lock, phase)
    need(phase in ("P0", "P1"), "REGISTERED_PHASE_REQUIRED")
    units = lock["P0_units"] if phase == "P0" else lock["P1_conditional_units"]
    seed = 42 if phase == "P0" else 3407
    need(len(units) == 96 and len({u["unit_id"] for u in units}) == 96 and
         all(u["phase"] == phase and u["seed"] == seed for u in units), "EXACT_96_REGISTERED_PHASE_UNITS_REQUIRED")
    receipts = [checked_receipt(unit, lock_sha, common=c) for unit in units]
    groups = {}
    for unit, receipt in zip(units, receipts):
        history = c.read(c.private_run(unit) / "history.json")
        groups.setdefault(unit["fold_id"], {})[unit["mode"]] = (receipt, history)
    need(len(groups) == 32 and all(set(group) == {"Z", "C", "F"} for group in groups.values()), "EXACT_32_MATCHED_TRIPLETS_REQUIRED")
    for group in groups.values():
        need(len({v[0]["initial_state_sha256"] for v in group.values()}) ==
             len({v[0]["new_branch_initial_state_sha256"] for v in group.values()}) ==
             len({v[0]["base_state_sha256"] for v in group.values()}) == 1, "MATCHED_TRIPLET_INITIALIZATION_CHANGED")
        shared = min(len(value[1]) for value in group.values())
        for i in range(shared):
            rows = [value[1][i] for value in group.values()]
            need(len({row["shuffle_order_sha256"] for row in rows}) == 1 and
                 all(row["batch_query_counts"] == rows[0]["batch_query_counts"] for row in rows),
                 "MATCHED_TRIPLET_ORDER_OR_SUPERVISION_CHANGED")
    accounting = {key: sum(row["attempt"][key] for row in receipts) for key in receipts[0]["attempt"]}
    need(accounting["completed_formal_fits"] == accounting["formal_fit_attempts"] == 96, "EXACT_96_COMPLETED_SOURCE_FITS_REQUIRED")
    rows = []
    for unit, receipt in zip(units, receipts):
        artifact = receipt["private_artifact_sha256"]
        rows.append({"unit": unit, "source_receipt_sha256": c.sha(c.receipt_path(unit)),
            "execution_receipt_sha256": receipt["execution_receipt_sha256"],
            "process_exit_receipt_sha256": c.sha(c.receipt_path(unit).parent / "PROCESS_EXIT_RECEIPT.json"),
            "unit_publication_sha256": c.sha(c.private_run(unit) / "UNIT_PUBLICATION.json"),
            "held_prediction_sha256": artifact["held_predictions.npz"],
            "selected_checkpoint_sha256": artifact["selected.pt"], "last_checkpoint_sha256": artifact["last.pt"]})
    barrier = {"schema": "NATIVE_CURVE_FORMAL_SOURCE_BARRIER_V1", "status": "COMPLETE_96_NATIVE_CURVE_SOURCE_UNSCORED",
        "phase": phase, "seed": seed, "lock_sha256": lock_sha, "completed_units": 96,
        "completed_new_fits": 96, "completed_formal_fits": 96, "failed_units": 0, "accounting": accounting,
        "formal_epochs": accounting["completed_epochs"], "optimizer_steps": accounting["optimizer_steps"],
        "optimizer_updates": accounting["optimizer_steps"], "held_label_decodes": 0, "held_scores_computed": 0,
        "inner_evaluations": 0, "outer_evaluations": 0, "all_matched_initialization_order_support_checks": True, "units": rows}
    path = c.phase_paths(phase)["barrier"]
    if path.exists():
        need(c.read(path) == barrier, "EXISTING_SOURCE_BARRIER_CHANGED")
    else:
        c.jwrite(path, barrier)
    return barrier


def snapshot(lock, lock_sha, phase, *, common=None):
    c = _common(common)
    need(phase in ("P0", "P1"), "REGISTERED_PHASE_REQUIRED")
    units = lock["P0_units"] if phase == "P0" else lock["P1_conditional_units"]
    counts = {"completed_units": 0, "failed_units": 0, "partial_units": 0, "unstarted_units": 0}
    for unit in units:
        if c.receipt_path(unit).exists():
            value = c.read(c.receipt_path(unit))
            need(value.get("unit") == unit and value.get("lock_sha256") == lock_sha, "STATUS_UNIT_IDENTITY_CHANGED")
            if value.get("status") == "COMPLETE":
                counts["completed_units"] += 1
            elif value.get("status") == "FAILED":
                counts["failed_units"] += 1
            else:
                counts["partial_units"] += 1
        elif c.private_run(unit).exists():
            counts["partial_units"] += 1
        else:
            counts["unstarted_units"] += 1
    return {"status": "METADATA_ONLY_NOT_BARRIER", "phase": phase, "lock_sha256": lock_sha, **counts,
            "source_receipts_are_not_process_exit_or_publication_proof": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "barrier", "snapshot"))
    parser.add_argument("--unit-id")
    parser.add_argument("--phase", choices=("P0", "P1"))
    parser.add_argument("--lock-sha256", required=True)
    args = parser.parse_args()
    c = _common()
    lock, lock_sha = c.verify_lock()
    need(args.lock_sha256 == lock_sha, "EXPLICIT_CURRENT_LOCK_SHA_REQUIRED")
    if args.command == "train":
        units = [unit for unit in lock["P0_units"] + lock["P1_conditional_units"] if unit["unit_id"] == args.unit_id]
        need(len(units) == 1, "EXACT_REGISTERED_UNIT_ID_REQUIRED")
        result = train_unit(units[0], lock, lock_sha, common=c)
        print(json.dumps({"status": result["status"], "unit_id": result["unit"]["unit_id"], "attempt": result["attempt"]}))
    elif args.command == "barrier":
        need(args.phase is not None, "EXPLICIT_PHASE_REQUIRED")
        result = completion_barrier(lock, lock_sha, args.phase, common=c)
        print(json.dumps({key: result[key] for key in ("status", "phase", "completed_new_fits")}))
    else:
        need(args.phase is not None, "EXPLICIT_PHASE_REQUIRED")
        print(json.dumps(snapshot(lock, lock_sha, args.phase, common=c)))


if __name__ == "__main__":
    main()

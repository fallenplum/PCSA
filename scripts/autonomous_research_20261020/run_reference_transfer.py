"""Source-domain-held direct-reference transfer runner; explicit commands only.

Only the common module may bind/load source-train and source-validation products.
This runner has no inner/outer path, additional objective, search, or fit retry.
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
import sys
import time
import traceback

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from scripts.autonomous_research_20261020 import reference_transfer_common as c


def checked_receipt(unit, lock_sha):
    receipt = c.read(c.receipt_path(unit))
    if receipt.get("status") != "COMPLETE" or receipt.get("lock_sha256") != lock_sha or receipt.get("unit") != unit:
        raise RuntimeError("PARTIAL_FAILED_OR_CHANGED_UNIT_NO_FIT_RETRY")
    directory = c.private_run(unit)
    required = {"CLAIM.json", "DONE.json", "ledger.json", "replay.json",
                "held_predictions.npz", "held_replay.json", "validation_predictions_labels_masks.npz", "validation_metrics.json"}
    required |= {"selected.pt", "last.pt", "history.json", "orders.json", "gradient.json"} if unit["kind"] == "MLP" else {"ridge_grid.npz", "grid_selection.json", "selected_ridge.npz"}
    artifacts = receipt.get("private_artifact_sha256", {})
    if not required.issubset(artifacts):
        raise RuntimeError("MISSING_FORMAL_TRAINING_ARTIFACT")
    for name, value in artifacts.items():
        if Path(name).name != name or c.sha(directory / name) != value:
            raise RuntimeError("SAVED_UNIT_ARTIFACT_CHANGED")
    path = c.receipt_path(unit).parent / "execution_receipt.json"
    if c.sha(path) != receipt["execution_receipt_sha256"]:
        raise RuntimeError("EXECUTION_RECEIPT_CHANGED")
    execution = c.read(path)
    if execution.get("status") != "COMPLETE" or execution.get("unit") != unit or execution.get("lock_sha256") != lock_sha:
        raise RuntimeError("EXECUTION_RECEIPT_IDENTITY_CHANGED")
    expected = 1 if unit["kind"] == "MLP" else 5
    if receipt["attempt"]["completed_formal_fits"] != expected or receipt["attempt"]["formal_fit_attempts"] != expected:
        raise RuntimeError("FORMAL_FIT_ACCOUNTING_CHANGED")
    return receipt


def predict_neural(model, values):
    if "target" in values or "mask" in values:
        raise RuntimeError("HELD_PREDICTOR_MUST_NOT_RECEIVE_TARGETS")
    model.eval()
    with torch.no_grad():
        query = np.concatenate([model(torch.from_numpy(values["S"][i:i+32]),
                                     torch.from_numpy(values["z100"][i:i+32])).cpu().numpy()
                                for i in range(0, len(values["S"]), 32)])
    return query, c.old.dense_from_queries(query, values["soh_encoded"])


def save_held(query, prediction, values, directory):
    if not np.isfinite(query).all() or not np.isfinite(prediction).all():
        raise RuntimeError("NONFINITE_UNSCORED_HELD_PREDICTION")
    c.old.save_npz(directory / "held_predictions.npz", queries=query, prediction=prediction,
                   ids=values["ids"], domains=values["domains"], anchor_encoded=values["z100"],
                   query_positions=c.old.query_positions().numpy())


def save_held_neural(model, values, directory, selected, lock, unit):
    query, prediction = predict_neural(model, values)
    fresh = c.build_for_unit(lock, unit)
    fresh.load_state_dict(selected["model_state"], strict=True)
    other_query, other_prediction = predict_neural(fresh, values)
    if not np.array_equal(query, other_query) or not np.array_equal(prediction, other_prediction):
        raise RuntimeError("HELD_RESTORE_PREDICTION_CHANGED")
    save_held(query, prediction, values, directory)
    c.jwrite(directory / "held_replay.json", {"status": "PASS", "query_exact": True,
             "dense_exact": True, "max_query_absolute_difference": 0., "max_dense_absolute_difference": 0.,
             "target_arrays_received": 0, "held_scores_computed": 0,
             "restore_uses_same_inference_implementation": True})


def validate_source_roles(train, validation):
    for values, role in ((train, "source-train"), (validation, "source-val")):
        if values.get("role") != role:
            raise RuntimeError("SOURCE_TRAIN_VALIDATION_ROLE_REQUIRED")
        features = values["S"]
        n = len(features)
        if (features.ndim != 2 or n == 0 or not 1 <= features.shape[1] <= 670 or
                features.dtype != np.float32 or not np.isfinite(features).all() or
                values["z100"].shape != (n,) or values["z100"].dtype != np.float32 or
                not np.isfinite(values["z100"]).all() or values["soh_encoded"].shape != (n, 100) or
                values["target"].shape != (n, 5000) or values["mask"].shape != (n, 5000) or
                values["mask"].dtype != np.bool_ or values["ids"].shape != (n,) or
                values["domains"].shape != (n,)):
            raise RuntimeError("SOURCE_ARRAY_SCHEMA_CHANGED")
    if train["S"].shape[1] != validation["S"].shape[1]:
        raise RuntimeError("SOURCE_TRAIN_VALIDATION_FEATURE_WIDTH_CHANGED")
    if set(train["ids"].tolist()) & set(validation["ids"].tolist()):
        raise RuntimeError("SOURCE_TRAIN_VALIDATION_ID_OVERLAP")


def masked_query_mse(prediction, target, valid):
    """Return (loss, squared-error sum, valid count); empty batches do no update."""
    if prediction.ndim != 2 or prediction.shape[1] != 128 or target.shape != prediction.shape or valid.shape != prediction.shape or valid.dtype != torch.bool:
        raise RuntimeError("EXACT_COMMON_128_QUERY_MASK_REQUIRED")
    count = int(valid.sum())
    if not count:
        return None, None, 0
    if not bool(torch.isfinite(prediction[valid]).all()) or not bool(torch.isfinite(target[valid]).all()):
        raise RuntimeError("NONFINITE_SUPPORTED_TRAIN_QUERY")
    # Mask both sides before subtraction: unsupported NaNs have zero gradients.
    difference = prediction.masked_fill(~valid, 0) - target.masked_fill(~valid, 0)
    squared_error = difference.square().sum()
    return squared_error / count, squared_error, count


def epoch_order(generator, rows):
    order = torch.randperm(rows, generator=generator)
    digest = hashlib.sha256(order.numpy().tobytes()).hexdigest()
    return order, digest


def _manifest(directory):
    return {path.name: c.sha(path) for path in sorted(directory.iterdir())
            if path.is_file() and path.suffix in (".json", ".pt", ".npz")}


def _rng(generator):
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                shuffle_generator=generator.get_state())


def _private_error(error):
    def decoded(value):
        return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value
    return dict(error_type=type(error).__name__, message=str(error), traceback=traceback.format_exc(),
                stdout=decoded(getattr(error, "stdout", None)), stderr=decoded(getattr(error, "stderr", None)))


def _gradient_report(parameters, seen, nonzero):
    rows = {name: dict(parameters=p.numel(), connected=bool(seen[name]),
                      ever_nonzero_entries=int(nonzero[name].sum())) for name, p in parameters}
    return dict(by_parameter=rows,
                trainable_parameters=sum(p.numel() for _, p in parameters),
                connected_parameter_tensors=sum(row["connected"] for row in rows.values()),
                parameter_tensors=len(rows),
                ever_nonzero_parameter_tensors=sum(row["ever_nonzero_entries"] > 0 for row in rows.values()),
                ever_nonzero_scalar_entries=sum(row["ever_nonzero_entries"] for row in rows.values()),
                scalar_nonzero_is_empirical_not_effective_capacity_equivalence=True)


def train_neural(unit, lock, lock_sha):
    if unit not in c.units() or unit.get("kind") != "MLP":
        raise RuntimeError("UNREGISTERED_INFORMATION_TRAINING_UNIT")
    receipt_path = c.receipt_path(unit)
    if receipt_path.exists():
        return checked_receipt(unit, lock_sha)
    directory = c.private_run(unit)
    if directory.exists() and any(directory.iterdir()):
        raise RuntimeError("EXISTING_PARTIAL_ATTEMPT_NO_AUTOMATIC_RETRY")
    directory.mkdir(parents=True, exist_ok=True)
    claim = dict(status="CLAIMED", unit=unit, lock_sha256=lock_sha, automatic_retries=0)
    # Exclusive creation prevents two invocations claiming the same fit.
    with (directory / "CLAIM.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(claim, stream, indent=2)
        stream.write("\n")
    attempt = dict(unit_attempts=1, formal_fit_attempts=0, completed_formal_fits=0,
                   optimizer_step_attempts=0, optimizer_updates=0, skipped_empty_batches=0,
                   completed_epochs=0, debug_optimizer_updates=0, synthetic_optimizer_updates=0,
                   automatic_retries=0)
    history, orders, best_score, best_epoch = [], [], math.inf, None
    started = time.monotonic()
    model = optimizer = generator = None
    current_epoch = 0

    def progress(**position):
        c.jwrite(directory / "ledger.json", dict(attempt, **position))
        c.jwrite(directory / "history.json", dict(epochs=history, attempt=dict(attempt), in_progress=position))

    try:
        progress(phase="SOURCE_PREFLIGHT")
        train, validation = c.load_unit_data(lock, unit)
        validate_source_roles(train, validation)
        torch.set_num_threads(1)
        random.seed(unit["seed"])
        np.random.seed(unit["seed"])
        torch.default_generator.manual_seed(unit["seed"])
        model = c.build_for_unit(lock, unit)
        if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in model.parameters()):
            raise RuntimeError("CPU_FP32_MODEL_REQUIRED")
        initial = c.old.state_sha(model)
        head_initial = c.old.state_sha(model.common_head.state_dict())
        parameters = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        seen = {name: False for name, _ in parameters}
        nonzero = {name: torch.zeros_like(p, dtype=torch.bool) for name, p in parameters}
        attempt["formal_fit_attempts"] = 1
        progress(phase="OPTIMIZER_CONSTRUCTION")
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        generator = torch.Generator().manual_seed(unit["seed"])
        indices = c.old.query_indices()
        target = torch.from_numpy(np.array(train["target"][:, indices], dtype=np.float32, copy=True))
        valid = torch.from_numpy(train["mask"][:, indices].copy())
        features = torch.from_numpy(np.array(train["S"], dtype=np.float32, copy=True))
        anchors = torch.from_numpy(np.array(train["z100"], dtype=np.float32, copy=True))
        for epoch in range(1, 41):
            current_epoch = epoch
            model.train()
            order, digest = epoch_order(generator, len(features))
            orders.append(dict(epoch=epoch, rows=len(features), shuffle_order_sha256=digest))
            c.jwrite(directory / "orders.json", orders)
            total_error, total_labels = 0., 0
            for start in range(0, len(order), 32):
                batch = order[start:start + 32]
                keep = valid[batch]
                if not bool(keep.any()):
                    attempt["skipped_empty_batches"] += 1
                    progress(phase="SKIPPED_EMPTY_BATCH", epoch=epoch, batch_start=start)
                    continue
                optimizer.zero_grad(set_to_none=True)
                prediction = model(features[batch], anchors[batch])
                loss, squared_error, count = masked_query_mse(prediction, target[batch], keep)
                loss.backward()
                for name, parameter in parameters:
                    if parameter.grad is None or not bool(torch.isfinite(parameter.grad).all()):
                        raise RuntimeError("DISCONNECTED_OR_NONFINITE_PARAMETER_GRADIENT")
                    seen[name] = True
                    nonzero[name] |= parameter.grad.detach() != 0
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                attempt["optimizer_step_attempts"] += 1
                progress(phase="BEFORE_OPTIMIZER_STEP", epoch=epoch, batch_start=start, batch_query_labels=count)
                optimizer.step()
                attempt["optimizer_updates"] += 1
                total_error += float(squared_error.detach())
                total_labels += count
                progress(phase="AFTER_OPTIMIZER_STEP", epoch=epoch, batch_start=start, batch_query_labels=count)
            if not total_labels:
                raise RuntimeError("NO_SOURCE_TRAIN_QUERY_LABELS")
            assessed = c.old.evaluate_model(model, validation)
            score = assessed["summary"]["full"]["mae"]
            if score is None or not math.isfinite(score) or score < 0:
                raise RuntimeError("FINITE_NONNEGATIVE_SOURCE_VALIDATION_MAE_REQUIRED")
            history.append(dict(epoch=epoch, train_query_mse_encoded=total_error / total_labels,
                                train_query_labels=total_labels, optimizer_updates=attempt["optimizer_updates"],
                                shuffle_order_sha256=digest, source_validation=assessed["summary"]))
            attempt["completed_epochs"] = epoch
            improved = score < best_score
            if improved:
                best_score, best_epoch = score, epoch
            checkpoint = dict(lock_sha256=lock_sha, unit=unit, epoch=epoch,
                              model_state=model.state_dict(), model_state_sha256=c.old.state_sha(model),
                              optimizer_state=optimizer.state_dict(), rng=_rng(generator),
                              initial_state_sha256=initial, best_epoch=best_epoch, best_score=best_score,
                              common_head_initial_sha256=head_initial,
                              source_validation_mae=score, attempt=dict(attempt), history=list(history),
                              orders=list(orders), hyperparameters=c.CONTRACT)
            c.old.save_torch(directory / "last.pt", checkpoint)
            if improved:
                c.old.save_torch(directory / "selected.pt", checkpoint)
                c.old.save_evaluation(directory, "validation", validation, assessed)
            progress(phase="EPOCH_COMPLETE", epoch=epoch)
            if epoch - best_epoch >= 10:
                break
        gradient = _gradient_report(parameters, seen, nonzero)
        c.jwrite(directory / "gradient.json", gradient)
        if (gradient["connected_parameter_tensors"] != gradient["parameter_tensors"] or
                gradient["ever_nonzero_parameter_tensors"] != gradient["parameter_tensors"]):
            raise RuntimeError("A_TRAINABLE_PARAMETER_TENSOR_NEVER_PARTICIPATED")
        selected = torch.load(directory / "selected.pt", map_location="cpu", weights_only=False)
        if (selected["lock_sha256"] != lock_sha or selected["unit"] != unit or
                selected["epoch"] != best_epoch or c.old.state_sha(selected["model_state"]) != selected["model_state_sha256"]):
            raise RuntimeError("SELECTED_CHECKPOINT_IDENTITY_CHANGED")
        fresh = c.build_for_unit(lock, unit)
        fresh.load_state_dict(selected["model_state"], strict=True)
        replay = c.old.evaluate_model(fresh, validation)
        with np.load(directory / "validation_predictions_labels_masks.npz", allow_pickle=False) as saved:
            query_exact = np.array_equal(replay["queries"], saved["queries"])
            dense_exact = np.array_equal(replay["prediction"], saved["prediction"])
            mask_exact = np.array_equal(replay["valid"], saved["mask"])
        if not query_exact or not dense_exact or not mask_exact:
            raise RuntimeError("PERSISTED_CHECKPOINT_QUERY_OR_DENSE_REPLAY_MISMATCH")
        c.jwrite(directory / "replay.json", dict(status="PASS", max_query_absolute_difference=0.,
                 max_dense_absolute_difference=0., query_exact=True, dense_exact=True, mask_exact=True,
                 selected_state_sha256=selected["model_state_sha256"], restore_uses_same_inference_implementation=True))
        held = c.load_held_inputs(lock, unit)
        save_held_neural(fresh, held, directory, selected, lock, unit)
        attempt["completed_formal_fits"] = 1
        progress(phase="COMPLETE", epoch=attempt["completed_epochs"])
        c.jwrite(directory / "DONE.json", dict(status="COMPLETE", unit=unit, lock_sha256=lock_sha, attempt=attempt))
        execution_path = receipt_path.parent / "execution_receipt.json"
        c.jwrite(execution_path, dict(status="COMPLETE", unit=unit, unit_id=unit["unit_id"],
                 lock_sha256=lock_sha, attempt=attempt, initial_state_sha256=initial,
                 common_head_initial_sha256=head_initial,
                 shuffle_order_sha256=[item["shuffle_order_sha256"] for item in orders],
                 recorded_gradient_scalars=gradient["ever_nonzero_scalar_entries"],
                 trainable_scalars=gradient["trainable_parameters"],
                 nonzero_scalar_scope="empirical_gradients_under_fixed_query_mask_not_effective_capacity",
                 inner_evaluations=0, outer_evaluations=0, automatic_retry=False))
        receipt = dict(status="COMPLETE", unit=unit, **unit,
                       lock_sha256=lock_sha, hyperparameters=c.CONTRACT,
                       selected_epoch=best_epoch, completed_epochs=attempt["completed_epochs"],
                       trainable_parameters=gradient["trainable_parameters"], input_dim=int(features.shape[1]),
                       initial_state_sha256=initial, selected_state_sha256=selected["model_state_sha256"],
                       common_head_initial_sha256=head_initial,
                       source_validation=replay["summary"], attempt=attempt,
                       checkpoint_replay_max_query_difference=0., checkpoint_replay_max_dense_difference=0.,
                       private_artifact_sha256=_manifest(directory), execution_receipt_sha256=c.sha(execution_path),
                       seconds=time.monotonic() - started, inner_evaluations=0, outer_evaluations=0)
        c.jwrite(receipt_path, receipt)
        verified = checked_receipt(unit, lock_sha)
        del fresh
        optimizer = model = None
        gc.collect()
        return verified
    except BaseException as error:
        progress(phase="FAILED", epoch=current_epoch)
        if model is not None and optimizer is not None and generator is not None:
            c.old.save_torch(directory / "failed_last.pt", dict(lock_sha256=lock_sha, unit=unit,
                model_state=model.state_dict(), optimizer_state=optimizer.state_dict(), rng=_rng(generator),
                epoch=current_epoch, history=history, orders=orders, attempt=attempt))
        c.jwrite(directory / "FAILURE.json", dict(_private_error(error), unit=unit, lock_sha256=lock_sha, attempt=attempt))
        public_failure = dict(status="FAILED", unit=unit, **unit,
                              lock_sha256=lock_sha, error_type=type(error).__name__, attempt=attempt,
                              automatic_retry=False, inner_evaluations=0, outer_evaluations=0)
        c.jwrite(receipt_path.parent / "execution_receipt.json", public_failure)
        c.jwrite(receipt_path, public_failure)
        raise


def train_ridge_grid(unit, lock, lock_sha):
    if unit not in c.units() or unit.get("kind") != "RIDGE_GRID":
        raise RuntimeError("UNREGISTERED_RIDGE_GRID")
    if c.receipt_path(unit).exists():
        return checked_receipt(unit, lock_sha)
    directory = c.private_run(unit)
    if directory.exists() and any(directory.iterdir()):
        raise RuntimeError("PARTIAL_RIDGE_GRID_NO_FIT_RETRY")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "CLAIM.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump({"unit": unit, "lock_sha256": lock_sha, "automatic_retries": 0}, stream)
        stream.write("\n")
    attempt = dict(unit_attempts=1, formal_fit_attempts=0, completed_formal_fits=0,
                   optimizer_step_attempts=0, optimizer_updates=0, completed_epochs=0,
                   debug_optimizer_updates=0, synthetic_optimizer_updates=0, automatic_retries=0)
    started = time.monotonic()
    try:
        train, selection = c.load_unit_data(lock, unit)
        validate_source_roles(train, selection)
        if train["S"].shape[1] != 100:
            raise RuntimeError("RIDGE_REQUIRES_H100")
        grid, supports, choices = [], [], []
        best, best_score, best_assessed = None, math.inf, None
        for alpha in c.RIDGE_ALPHAS:
            attempt["formal_fit_attempts"] += 1
            c.jwrite(directory / "ledger.json", dict(attempt, phase="BEFORE_RIDGE_FIT", alpha=alpha))
            coefficients, support = c.old.fit_ridge(train, alpha)
            attempt["completed_formal_fits"] += 1
            assessed = c.old.evaluate_queries(c.old.ridge_queries(selection, coefficients), selection)
            score = assessed["summary"]["full"]["mae"]
            if score is None or not math.isfinite(score):
                raise RuntimeError("NO_FINITE_RIDGE_SELECTION_RISK")
            grid.append(coefficients.copy()); supports.append(support.copy())
            choices.append({"alpha": alpha, "selection": assessed["summary"],
                            "fitted_query_nodes": int((support > 0).sum()), "unsupported_query_nodes": int((support == 0).sum())})
            c.old.save_npz(directory / "ridge_grid.npz", coefficients=np.stack(grid), query_train_support=np.stack(supports),
                           alphas=np.asarray(c.RIDGE_ALPHAS[:len(grid)], np.float64))
            c.jwrite(directory / "grid_selection.json", {"choices": choices, "best_index": best})
            if score < best_score:
                best, best_score, best_assessed = len(grid)-1, score, assessed
            c.jwrite(directory / "ledger.json", dict(attempt, phase="AFTER_RIDGE_FIT", alpha=alpha))
        chosen = grid[best]
        c.old.save_npz(directory / "selected_ridge.npz", coefficients=chosen, query_train_support=supports[best],
                       alpha=np.asarray(c.RIDGE_ALPHAS[best]), query_positions=c.old.query_positions().numpy())
        c.jwrite(directory / "grid_selection.json", {"choices": choices, "best_index": best,
                 "selected_alpha": c.RIDGE_ALPHAS[best], "tie_rule": "ascending_alpha_strict_selection_MAE_no_refit"})
        c.old.save_evaluation(directory, "validation", selection, best_assessed)
        with np.load(directory / "selected_ridge.npz", allow_pickle=False) as archive:
            restored = archive["coefficients"].copy()
        replay = c.old.ridge_queries(selection, restored)
        if not np.array_equal(replay, best_assessed["queries"]):
            raise RuntimeError("RIDGE_SELECTION_RESTORE_CHANGED")
        c.jwrite(directory / "replay.json", {"status": "PASS", "query_exact": True, "max_query_absolute_difference": 0.})
        held = c.load_held_inputs(lock, unit)
        if "target" in held or "mask" in held:
            raise RuntimeError("RIDGE_HELD_INPUTS_CONTAIN_LABELS")
        query = c.old.ridge_queries(held, chosen)
        other_query = c.old.ridge_queries(held, restored)
        prediction = c.old.dense_from_queries(query, held["soh_encoded"])
        if not np.array_equal(query, other_query):
            raise RuntimeError("RIDGE_HELD_RESTORE_CHANGED")
        save_held(query, prediction, held, directory)
        c.jwrite(directory / "held_replay.json", {"status": "PASS", "query_exact": True, "dense_exact": True,
                 "target_arrays_received": 0, "held_scores_computed": 0, "max_query_absolute_difference": 0.})
        c.jwrite(directory / "ledger.json", dict(attempt, phase="COMPLETE"))
        c.jwrite(directory / "DONE.json", {"status": "COMPLETE", "unit": unit, "lock_sha256": lock_sha, "attempt": attempt})
        execution_path = c.receipt_path(unit).parent / "execution_receipt.json"
        c.jwrite(execution_path, {"status": "COMPLETE", "unit": unit, "lock_sha256": lock_sha,
                 "attempt": attempt, "selected_alpha": c.RIDGE_ALPHAS[best], "held_scores_computed": 0,
                 "inner_evaluations": 0, "outer_evaluations": 0})
        receipt = {"status": "COMPLETE", "kind": "RIDGE_GRID", "unit": unit, "lock_sha256": lock_sha,
                   "attempt": attempt, "selected_alpha": c.RIDGE_ALPHAS[best],
                   "source_validation": best_assessed["summary"], "private_artifact_sha256": _manifest(directory),
                   "execution_receipt_sha256": c.sha(execution_path), "seconds": time.monotonic()-started,
                   "held_scores_computed": 0, "inner_evaluations": 0, "outer_evaluations": 0}
        c.jwrite(c.receipt_path(unit), receipt)
        return checked_receipt(unit, lock_sha)
    except BaseException as error:
        c.jwrite(directory / "ledger.json", dict(attempt, phase="FAILED"))
        c.jwrite(directory / "FAILURE.json", _private_error(error))
        c.jwrite(c.receipt_path(unit), {"status": "FAILED", "unit": unit, "lock_sha256": lock_sha,
                 "attempt": attempt, "error_type": type(error).__name__, "automatic_retry": False})
        raise


def available_memory_gib():
    import ctypes
    class Memory(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in
                    ("total", "available", "page_total", "page_available", "virtual_total", "virtual_available", "ext")]
    value = Memory(); value.length = ctypes.sizeof(value)
    if os.name != "nt" or not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):
        return None
    return value.available / 2**30


def write_status(lock_sha):
    completed, failed, unstarted, active = [], [], [], []
    fits = updates = epochs = 0
    for unit in c.units():
        path = c.receipt_path(unit)
        if path.exists():
            receipt = c.read(path)
            if receipt.get("lock_sha256") != lock_sha:
                raise RuntimeError("UNIT_RECEIPT_LOCK_CHANGED")
            (completed if receipt.get("status") == "COMPLETE" else failed).append(unit["unit_id"])
            ledger = receipt.get("attempt", {})
        else:
            directory = c.private_run(unit)
            if (directory / "CLAIM.json").exists():
                active.append(unit["unit_id"])
                ledger = c.read(directory / "ledger.json") if (directory / "ledger.json").exists() else {}
            else:
                unstarted.append(unit["unit_id"]); ledger = {}
        fits += ledger.get("completed_formal_fits", 0)
        updates += ledger.get("optimizer_updates", 0)
        epochs += ledger.get("completed_epochs", 0)
    result = {"status": "COMPLETE_UNSCORED" if len(completed) == 288 else "FAILED" if failed else "RUNNING",
              "lock_sha256": lock_sha, "completed_units": len(completed), "failed_units": len(failed),
              "active_units": active, "unstarted_units": len(unstarted), "completed_formal_fits": fits,
              "optimizer_updates": updates, "epochs": epochs, "held_scores_computed": 0,
              "inner_evaluations": 0, "outer_evaluations": 0}
    c.jwrite(c.PUBLIC / "RUN_STATUS.json", result)
    return result


def completion_barrier(lock, lock_sha):
    path = c.PUBLIC / "SOURCE_COMPLETION.json"
    if path.exists():
        return c.read(path)
    receipts = [checked_receipt(unit, lock_sha) for unit in c.units()]
    if sum(row["attempt"]["completed_formal_fits"] for row in receipts) != 416:
        raise RuntimeError("EXACT_416_FORMAL_FITS_REQUIRED")
    result = {"status": "COMPLETE_288_UNITS_416_FITS_UNSCORED", "lock_sha256": lock_sha,
              "completed_units": 288, "completed_formal_fits": 416, "neural_fits": 256, "ridge_fits": 160,
              "held_scores_computed": 0, "inner_evaluations": 0, "outer_evaluations": 0,
              "units": [{"unit": unit, "source_receipt_sha256": c.sha(c.receipt_path(unit)),
                         "held_prediction_sha256": row["private_artifact_sha256"]["held_predictions.npz"]}
                        for unit, row in zip(c.units(), receipts)]}
    c.jwrite(path, result)
    return result


def run(workers=4):
    import subprocess
    lock, lock_sha = c.verify_lock()
    memory = available_memory_gib()
    permitted = 4 if memory is not None and memory >= 6 and (os.cpu_count() or 1) >= 8 else 2 if memory is not None and memory >= 3 else 1
    if workers not in (1, 2, 4):
        raise RuntimeError("WORKER_COUNT_MUST_BE_1_2_OR_4")
    workers = min(workers, permitted)
    c.jwrite(c.PRIVATE / "SCHEDULER_RESOURCE.json", {"logical_cpus": os.cpu_count(), "available_memory_GiB": memory,
             "workers": workers, "torch_threads_per_process": 1, "blas_threads_per_process": 1, "device": "CPU"})
    queue = []
    for unit in c.units():
        if c.receipt_path(unit).exists():
            checked_receipt(unit, lock_sha)
        elif (c.private_run(unit) / "CLAIM.json").exists():
            raise RuntimeError("PARTIAL_UNIT_REQUIRES_INVESTIGATION_NOT_FIT_RETRY")
        else:
            queue.append(unit)
    # Existing completed receipts may be from a publication-only interruption.
    existing = [u for u in c.units() if c.receipt_path(u).exists()]
    status = write_status(lock_sha)
    if existing:
        # Keep Windows process arguments bounded even after a late interruption.
        for start in range(0, len(existing), 16):
            paths = [p for u in existing[start:start+16] for p in
                     (c.receipt_path(u), c.receipt_path(u).parent / "execution_receipt.json")]
            c.publish([*paths, c.PUBLIC / "RUN_STATUS.json"], "Publish completed reference-transfer receipts without refitting")
    active = {}
    error = None
    try:
        while queue or active:
            while queue and len(active) < workers and error is None:
                unit = queue.pop(0)
                log = c.PRIVATE / "logs" / (unit["unit_id"] + ".log")
                log.parent.mkdir(parents=True, exist_ok=True)
                stream = log.open("wb")
                process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "unit", "--index", str(c.units().index(unit))],
                                           cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
                active[process.pid] = (process, unit, stream)
            c.jwrite(c.PRIVATE / "LIVE_HANDLES.json", {"parent_pid": os.getpid(),
                     "children": [{"pid": pid, "unit": value[1]} for pid, value in active.items()]})
            finished = [(pid, row) for pid, row in active.items() if row[0].poll() is not None]
            paths = []
            for pid, (process, unit, stream) in finished:
                stream.close(); del active[pid]
                if process.returncode != 0:
                    error = "SOURCE_UNIT_FAILED_NO_RETRY"
                    continue
                checked_receipt(unit, lock_sha)
                paths.extend((c.receipt_path(unit), c.receipt_path(unit).parent / "execution_receipt.json"))
            if finished:
                status = write_status(lock_sha)
                print(json.dumps(status), flush=True)
                if paths and error is None:
                    try:
                        c.publish([*paths, c.PUBLIC / "RUN_STATUS.json"], f"Reference transfer {status['completed_units']}/288 source units")
                    except BaseException as publication_error:
                        error = "PUBLICATION_FAILED_NO_NEW_FITS"
                        c.jwrite(c.PRIVATE / "PUBLICATION_FAILURE.json", _private_error(publication_error))
            if error and not active:
                raise RuntimeError(error)
            time.sleep(1)
        status = write_status(lock_sha)
        completion_barrier(lock, lock_sha)
        c.publish([c.PUBLIC / "RUN_STATUS.json", c.PUBLIC / "SOURCE_COMPLETION.json"], "Freeze all 416 reference-transfer source fits and unscored held predictions")
        print(json.dumps(status), flush=True)
    finally:
        # Never kill/restart an optimizer because observation or publication failed.
        if active:
            c.jwrite(c.PRIVATE / "DETACHED_HANDLES.json", {"reason": "scheduler interrupted; inspect live processes before any action",
                     "children": [{"pid": pid, "unit": row[1]} for pid, row in active.items()]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "unit", "status"))
    parser.add_argument("--index", type=int)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.command == "run":
        run(args.workers)
    else:
        lock, lock_sha = c.verify_lock()
        if args.command == "status":
            print(json.dumps(write_status(lock_sha)))
        else:
            if args.index is None or not 0 <= args.index < len(c.units()):
                parser.error("unit requires a registered --index")
            unit = c.units()[args.index]
            with threadpool_limits(limits=1):
                torch.set_num_threads(1)
                (train_neural if unit["kind"] == "MLP" else train_ridge_grid)(unit, lock, lock_sha)


if __name__ == "__main__":
    main()

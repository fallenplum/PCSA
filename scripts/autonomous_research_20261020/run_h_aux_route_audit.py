"""Explicit source-only H/aux route training and an unscored prediction barrier.

No command executes on import. There is no held-label reader, evaluator,
publisher, automatic fit retry, new patience, or checkpoint-dependent epoch cap.
All arms run exactly their matched old H_STRONG T epochs. Mechanism snapshots
use its preselected tH; own fused source-selection checkpoints are separate.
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
from scripts.autonomous_research_20261020 import h_aux_route_common as c
from src.models.h_aux_route_audit import route_gradients


def epoch_order(generator, rows):
    order = torch.randperm(rows, generator=generator)
    return order, hashlib.sha256(order.numpy().tobytes()).hexdigest()


def rng_state(generator):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "shuffle_generator": generator.get_state()}


def validate_source_roles(train, validation):
    for values, expected in ((train, "source-train"), (validation, "source-val")):
        c.need(values.get("role") == expected, "SOURCE_TRAIN_SELECTION_ROLES_REQUIRED")
        n = len(values["H"])
        c.need(n > 0, "NONEMPTY_SOURCE_ROLE_REQUIRED")
        for key, shape in {"H": (n, 100), "auxiliary": (n, 300), "z100": (n,),
                           "soh_encoded": (n, 100), "target": (n, 5000), "mask": (n, 5000),
                           "ids": (n,), "domains": (n,)}.items():
            c.need(values[key].shape == shape, "SOURCE_ARRAY_SHAPE_CHANGED")
        c.need(values["mask"].dtype == np.bool_, "SOURCE_TARGET_MASK_MUST_BE_BOOLEAN")
        for key in ("H", "auxiliary", "z100", "soh_encoded", "target"):
            c.need(values[key].dtype == np.float32, "SOURCE_NUMERIC_ARRAY_MUST_BE_FP32")
            supported = values[key][values["mask"]] if key == "target" else values[key]
            c.need(np.isfinite(supported).all(), "SOURCE_SUPPORTED_INPUT_OR_TARGET_NONFINITE")
        c.need(np.array_equal(values["z100"], values["soh_encoded"][:, 99]), "SOURCE_ANCHOR_CHANGED")
    c.need(not set(train["ids"].tolist()) & set(validation["ids"].tolist()), "SOURCE_ROLE_ID_OVERLAP")


def predict_views(model, values):
    """Prefix inference only, independent of source/held label containers."""
    c.need("target" not in values and "mask" not in values, "PREDICTOR_FORBIDS_TARGETS_AND_MASKS")
    c.need(values.get("role") in ("source-train", "source-val", "source-held-inputs"), "PREFIX_ROLE_REQUIRED")
    model.eval()
    pieces = {name: [] for name in ("base", "fused", "residual")}
    with torch.no_grad():
        for start in range(0, len(values["H"]), 32):
            out = model(torch.from_numpy(values["H"][start:start+32]),
                        torch.from_numpy(values["auxiliary"][start:start+32]),
                        torch.from_numpy(values["z100"][start:start+32]))
            for name in pieces:
                pieces[name].append(out[name].detach().cpu().numpy())
    c.need(all(pieces.values()), "EMPTY_PREFIX_PREDICTION_QUEUE")
    output = {name: np.concatenate(chunks) for name, chunks in pieces.items()}
    c.need(all(value.shape == (len(values["H"]), 128) and value.dtype == np.float32 and np.isfinite(value).all()
               for value in output.values()), "NONFINITE_OR_INVALID_QUERY_PREDICTION")
    for name in ("base", "fused"):
        output[name + "_dense"] = c.old.dense_from_queries(output[name], values["soh_encoded"])
    return output


def evaluate_views(model, values):
    c.need(values.get("role") == "source-val" and "target" in values and "mask" in values,
           "SOURCE_SELECTION_ONLY_EVALUATION")
    prefix = {key: value for key, value in values.items() if key not in ("target", "mask")}
    predicted = predict_views(model, prefix)
    output = {}
    for view in ("base", "fused"):
        summary, rows, valid = c.old.score_predictions(predicted[view + "_dense"], values)
        output[view] = {"queries": predicted[view], "prediction": predicted[view + "_dense"],
                        "summary": summary, "rows": rows, "valid": valid}
    return output


def save_evaluation(directory, name, values, evaluation):
    c.save_npz(directory / f"{name}_predictions_labels_masks.npz", queries=evaluation["queries"],
               prediction=evaluation["prediction"], target=values["target"], mask=evaluation["valid"],
               original_target_mask=values["mask"], ids=values["ids"], domains=values["domains"],
               anchor_encoded=values["z100"], query_positions=c.old.query_positions().numpy())
    c.jwrite(directory / f"{name}_metrics.json", {"summary": evaluation["summary"], "cells": evaluation["rows"]})


def nested_equal(left, right):
    """Exact persisted state comparison, including optimizer tensor slots."""
    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        return isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor) and left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return isinstance(left, np.ndarray) and isinstance(right, np.ndarray) and left.dtype == right.dtype and np.array_equal(left, right)
    if isinstance(left, dict) or isinstance(right, dict):
        return isinstance(left, dict) and isinstance(right, dict) and set(left) == set(right) and all(nested_equal(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)) or isinstance(right, (tuple, list)):
        return type(left) is type(right) and len(left) == len(right) and all(nested_equal(a, b) for a, b in zip(left, right))
    return type(left) is type(right) and left == right


def load_old_checkpoint(unit, bound, which):
    c.need(which in ("selected", "last"), "REGISTERED_OLD_CHECKPOINT_REQUIRED")
    path = c.legacy.private_run(c.old_unit(unit)) / f"{which}.pt"
    c.need(c.sha(path) == bound["artifacts_sha256"][path.name], "OLD_CHECKPOINT_HASH_CHANGED_BEFORE_LOAD")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    expected_epoch = bound["tH"] if which == "selected" else bound["T"]
    c.need(checkpoint.get("unit") == c.old_unit(unit) and checkpoint.get("lock_sha256") == c.OLD_LOCK_SHA256 and
           checkpoint.get("epoch") == expected_epoch and
           c.old.state_sha(checkpoint["model_state"]) == checkpoint.get("model_state_sha256") and
           checkpoint.get("initial_state_sha256") == bound["initial_state_sha256"] and
           checkpoint.get("common_head_initial_sha256") == bound["common_head_initial_sha256"],
           "OLD_CHECKPOINT_IDENTITY_OR_STATE_CHANGED")
    if which == "selected":
        c.need(checkpoint["model_state_sha256"] == bound["selected_state_sha256"], "OLD_SELECTED_STATE_BINDING_CHANGED")
    return checkpoint


def _gradient_report(parameters, seen, nonzero):
    rows = {name: {"parameters": p.numel(), "connected": bool(seen[name]),
                   "ever_nonzero_entries": int(nonzero[name].sum())} for name, p in parameters}
    return {"by_parameter": rows, "trainable_parameters": sum(p.numel() for _, p in parameters),
            "parameter_tensors": len(rows), "connected_parameter_tensors": sum(r["connected"] for r in rows.values()),
            "ever_nonzero_parameter_tensors": sum(r["ever_nonzero_entries"] > 0 for r in rows.values()),
            "ever_nonzero_scalar_entries": sum(r["ever_nonzero_entries"] for r in rows.values()),
            "scalar_nonzero_is_empirical_not_effective_capacity_equivalence": True}


def _manifest(directory):
    return {path.name: c.sha(path) for path in sorted(directory.iterdir())
            if path.is_file() and path.suffix in (".json", ".pt", ".npz")}


def _private_error(error):
    return {"error_type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}


def _load_new_checkpoint(path, unit, lock_sha):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    c.need(checkpoint.get("unit") == unit and checkpoint.get("lock_sha256") == lock_sha and
           checkpoint.get("model_state_sha256") == c.old.state_sha(checkpoint["model_state"]) and
           set(checkpoint.get("rng", {})) == {"python", "numpy", "torch", "shuffle_generator"},
           "NEW_CHECKPOINT_IDENTITY_OR_STATE_CHANGED")
    return checkpoint


def _restore_source(path, name, unit, lock, lock_sha, validation, directory):
    checkpoint = _load_new_checkpoint(path, unit, lock_sha)
    fresh = c.build_for_unit(lock, unit)
    fresh.load_state_dict(checkpoint["model_state"], strict=True)
    assessed = evaluate_views(fresh, validation)
    checks = {}
    for view in ("base", "fused"):
        pack = directory / f"{name}_{view}_predictions_labels_masks.npz"
        with np.load(pack, allow_pickle=False) as saved:
            checks[view] = {"query_exact": np.array_equal(saved["queries"], assessed[view]["queries"]),
                            "dense_exact": np.array_equal(saved["prediction"], assessed[view]["prediction"]),
                            "mask_exact": np.array_equal(saved["mask"], assessed[view]["valid"])}
        c.need(all(checks[view].values()), "SAVED_SOURCE_PREDICTION_RESTORE_MISMATCH")
    return fresh, checkpoint, assessed, checks


def _save_held_pair(common_model, selected_model, common_cp, selected_cp, held, unit, lock, directory):
    arrays = {"ids": held["ids"], "domains": held["domains"], "anchor_encoded": held["z100"],
              "query_positions": c.old.query_positions().numpy()}
    checks = {}
    for label, model, checkpoint in (("common", common_model, common_cp), ("selected", selected_model, selected_cp)):
        first = predict_views(model, held)
        restored = c.build_for_unit(lock, unit)
        restored.load_state_dict(checkpoint["model_state"], strict=True)
        second = predict_views(restored, held)
        checks[label] = {key + "_exact": np.array_equal(first[key], second[key]) for key in first}
        c.need(all(checks[label].values()), "SAVED_CHECKPOINT_HELD_RESTORE_MISMATCH")
        arrays.update({label + "_" + key: value for key, value in first.items()})
        del restored
    c.save_npz(directory / "held_predictions.npz", **arrays)
    c.jwrite(directory / "held_replay.json", {"status": "PASS", "checks": checks,
             "max_absolute_difference": 0., "held_target_arrays_received": 0, "held_scores_computed": 0,
             "restore_uses_same_inference_implementation": True})


def train_unit(unit, lock, lock_sha):
    c.need(unit in lock["units"] and unit.get("kind") == "H_AUX_ROUTE", "UNREGISTERED_ROUTE_UNIT")
    current, current_sha = c.verify_lock()
    c.need(current == lock and current_sha == lock_sha, "CURRENT_ROUTE_EXECUTION_LOCK_REQUIRED")
    if c.receipt_path(unit).exists():
        return checked_receipt(unit, lock_sha)
    directory = c.private_run(unit)
    c.need(not directory.exists() or not any(directory.iterdir()), "PARTIAL_ROUTE_FIT_NO_AUTOMATIC_RETRY")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "CLAIM.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump({"status": "CLAIMED", "unit": unit, "lock_sha256": lock_sha, "automatic_retry": False}, stream, indent=2)
        stream.write("\n")
    attempt = {"unit_attempts": 1, "formal_fit_attempts": 0, "completed_formal_fits": 0,
               "paired_batch_attempts": 0, "paired_batch_updates": 0,
               "base_optimizer_step_attempts": 0, "base_optimizer_steps": 0,
               "auxiliary_optimizer_step_attempts": 0, "auxiliary_optimizer_steps": 0,
               "optimizer_step_attempts": 0, "optimizer_steps": 0, "skipped_empty_batches": 0,
               "completed_epochs": 0, "automatic_fit_retries": 0,
               "debug_optimizer_updates": 0, "synthetic_optimizer_updates": 0,
               "held_label_decodes": 0, "held_scores_computed": 0}
    history, orders = [], []
    epoch, best_epoch, best_score = 0, None, math.inf
    model = base_optimizer = aux_optimizer = generator = None
    started = time.monotonic()
    old_checks = {}

    def progress(**position):
        c.jwrite(directory / "ledger.json", {**attempt, **position})
        c.jwrite(directory / "history.json", {"epochs": history, "attempt": dict(attempt), "in_progress": position})

    try:
        progress(phase="SOURCE_PREFLIGHT")
        old_receipt, bound = c.old_baseline(unit, lock, verify_artifacts=True)
        T, tH = bound["T"], bound["tH"]
        old_orders = c.read(c.legacy.private_run(c.old_unit(unit)) / "orders.json")
        c.need([r["epoch"] for r in old_orders] == list(range(1, T+1)), "OLD_H_STRONG_ORDER_EPOCHS_CHANGED")
        train, validation = c.load_unit_data(lock, unit)
        validate_source_roles(train, validation)
        torch.set_num_threads(1)
        random.seed(unit["seed"])
        np.random.seed(unit["seed"])
        torch.default_generator.manual_seed(unit["seed"])
        model = c.build_for_unit(lock, unit)
        initial = c.old.state_sha(model)
        base_initial = c.old.state_sha(model.base)
        c.need(base_initial == bound["initial_state_sha256"], "INITIAL_BASE_NOT_OLD_H_STRONG")
        parameters = tuple(model.named_parameters())
        groups = model.named_parameter_sets()
        base_parameters, aux_parameters = model.base_parameters(), model.auxiliary_parameters()
        c.need(not {id(p) for p in base_parameters} & {id(p) for p in aux_parameters} and
               {id(p) for p in (*base_parameters, *aux_parameters)} == {id(p) for _, p in parameters},
               "PARAMETER_GROUPS_NOT_COMPLETE_DISJOINT")
        seen = {name: False for name, _ in parameters}
        nonzero = {name: torch.zeros_like(p, dtype=torch.bool) for name, p in parameters}
        attempt["formal_fit_attempts"] = 1
        progress(phase="OPTIMIZER_CONSTRUCTION")
        base_optimizer = torch.optim.AdamW(base_parameters, lr=3e-4, weight_decay=1e-4)
        aux_optimizer = torch.optim.AdamW(aux_parameters, lr=3e-4, weight_decay=1e-4)
        generator = torch.Generator().manual_seed(unit["seed"])
        indices = c.old.query_indices()
        target = torch.from_numpy(np.array(train["target"][:, indices], dtype=np.float32, copy=True))
        valid = torch.from_numpy(train["mask"][:, indices].copy())
        h = torch.from_numpy(np.array(train["H"], dtype=np.float32, copy=True))
        auxiliary = torch.from_numpy(np.array(train["auxiliary"], dtype=np.float32, copy=True))
        anchor = torch.from_numpy(np.array(train["z100"], dtype=np.float32, copy=True))
        for epoch in range(1, T+1):
            model.train()
            order, digest = epoch_order(generator, len(h))
            order_row = {"epoch": epoch, "rows": len(h), "shuffle_order_sha256": digest}
            c.need(order_row == old_orders[epoch-1], "SHUFFLE_ORDER_DIFFERS_FROM_MATCHED_H_STRONG")
            orders.append(order_row)
            c.jwrite(directory / "orders.json", orders)
            sums_h = sums_f = 0.
            labels = 0
            for start in range(0, len(order), 32):
                batch = order[start:start+32]
                if not bool(valid[batch].any()):
                    attempt["skipped_empty_batches"] += 1
                    progress(phase="SKIPPED_EMPTY_BATCH", epoch=epoch, batch_start=start)
                    continue
                base_optimizer.zero_grad(set_to_none=True)
                aux_optimizer.zero_grad(set_to_none=True)
                outputs = model(h[batch], auxiliary[batch], anchor[batch])
                routed = route_gradients(model, outputs, target[batch], valid[batch], unit["route"])
                c.need(not routed["skipped"] and routed["count"] > 0, "NONEMPTY_ROUTED_BATCH_REQUIRED")
                for name, parameter in parameters:
                    c.need(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()),
                           "DISCONNECTED_OR_NONFINITE_ROUTED_GRADIENT")
                    seen[name] = True
                    nonzero[name] |= parameter.grad.detach() != 0
                torch.nn.utils.clip_grad_norm_(base_parameters, 1., error_if_nonfinite=True)
                torch.nn.utils.clip_grad_norm_(aux_parameters, 1., error_if_nonfinite=True)
                attempt["paired_batch_attempts"] += 1
                attempt["base_optimizer_step_attempts"] += 1
                attempt["optimizer_step_attempts"] += 1
                progress(phase="BEFORE_BASE_STEP", epoch=epoch, batch_start=start)
                base_optimizer.step()
                attempt["base_optimizer_steps"] += 1
                attempt["optimizer_steps"] += 1
                progress(phase="AFTER_BASE_STEP", epoch=epoch, batch_start=start)
                attempt["auxiliary_optimizer_step_attempts"] += 1
                attempt["optimizer_step_attempts"] += 1
                progress(phase="BEFORE_AUXILIARY_STEP", epoch=epoch, batch_start=start)
                aux_optimizer.step()
                attempt["auxiliary_optimizer_steps"] += 1
                attempt["optimizer_steps"] += 1
                attempt["paired_batch_updates"] += 1
                sums_h += float(routed["squared_h"])
                sums_f += float(routed["squared_f"])
                labels += routed["count"]
                progress(phase="AFTER_PAIRED_STEP", epoch=epoch, batch_start=start,
                         batch_query_labels=routed["count"])
            c.need(labels > 0, "NO_SOURCE_TRAIN_QUERY_LABELS")
            assessed = evaluate_views(model, validation)
            score = assessed["fused"]["summary"]["full"]["mae"]
            c.need(score is not None and math.isfinite(score) and score >= 0, "FINITE_FUSED_SELECTION_MAE_REQUIRED")
            history.append({"epoch": epoch, "train_base_query_mse_encoded": sums_h/labels,
                            "train_fused_query_mse_encoded": sums_f/labels, "train_query_labels": labels,
                            "paired_batch_updates": attempt["paired_batch_updates"],
                            "base_optimizer_steps": attempt["base_optimizer_steps"],
                            "auxiliary_optimizer_steps": attempt["auxiliary_optimizer_steps"],
                            "shuffle_order_sha256": digest,
                            "source_validation": {view: assessed[view]["summary"] for view in ("base", "fused")}})
            improved = score < best_score
            if improved:
                best_epoch, best_score = epoch, score
            attempt["completed_epochs"] = epoch
            checkpoint = {"unit": unit, "lock_sha256": lock_sha, "epoch": epoch,
                          "T": T, "tH": tH, "model_state": model.state_dict(),
                          "model_state_sha256": c.old.state_sha(model),
                          "base_state_sha256": c.old.state_sha(model.base),
                          "base_optimizer_state": base_optimizer.state_dict(),
                          "auxiliary_optimizer_state": aux_optimizer.state_dict(),
                          "rng": rng_state(generator), "initial_state_sha256": initial,
                          "base_initial_state_sha256": base_initial,
                          "best_epoch": best_epoch, "best_score": best_score,
                          "history": list(history), "orders": list(orders), "attempt": dict(attempt),
                          "gradient_seen": dict(seen), "gradient_ever_nonzero": nonzero,
                          "contract": c.CONTRACT}
            c.save_torch(directory / "last.pt", checkpoint)
            if improved:
                c.save_torch(directory / "selected.pt", checkpoint)
                for view in ("base", "fused"):
                    save_evaluation(directory, "selected_"+view, validation, assessed[view])
            if epoch == tH:
                c.save_torch(directory / "common.pt", checkpoint)
                for view in ("base", "fused"):
                    save_evaluation(directory, "common_"+view, validation, assessed[view])
            if epoch in (tH, T):
                for endpoint, expected_epoch in (("selected", tH), ("last", T)):
                    if epoch != expected_epoch:
                        continue
                    original = load_old_checkpoint(unit, bound, endpoint)
                    state_equal = nested_equal(model.base.state_dict(), original["model_state"])
                    optimizer_equal = nested_equal(base_optimizer.state_dict(), original["optimizer_state"])
                    old_checks[endpoint] = {"epoch": epoch, "base_state_exact": state_equal,
                                            "base_optimizer_state_exact": optimizer_equal,
                                            "old_model_state_sha256": original["model_state_sha256"],
                                            "new_base_state_sha256": c.old.state_sha(model.base)}
                    if unit["route"] == "ISOLATED":
                        c.need(state_equal and optimizer_equal, "ISOLATED_BASE_DIFFERS_FROM_OLD_ENDPOINT")
                    del original
            progress(phase="EPOCH_COMPLETE", epoch=epoch)
            # Deliberately no new patience/early stopping: exactly matched T.
        gradient = _gradient_report(parameters, seen, nonzero)
        gradient["by_group"] = {name: _gradient_report(group, seen, nonzero) for name, group in groups.items()}
        c.jwrite(directory / "gradient.json", gradient)
        c.need(gradient["connected_parameter_tensors"] == gradient["parameter_tensors"] and
               gradient["ever_nonzero_parameter_tensors"] == gradient["parameter_tensors"],
               "A_ROUTED_PARAMETER_TENSOR_NEVER_PARTICIPATED")
        c.need(set(old_checks) == {"selected", "last"}, "BOTH_OLD_BASE_ENDPOINTS_REQUIRED")
        c.jwrite(directory / "base_reuse_check.json", {"status": "PASS", "route": unit["route"], "checks": old_checks,
                 "equality_required": unit["route"] == "ISOLATED", "historical_every_step_weights_checked": False,
                 "initial_base_exact": True, "all_epoch_shuffle_hashes_exact": True})
        common_model, common_cp, common_eval, common_replay = _restore_source(
            directory/"common.pt", "common", unit, lock, lock_sha, validation, directory)
        selected_model, selected_cp, selected_eval, selected_replay = _restore_source(
            directory/"selected.pt", "selected", unit, lock, lock_sha, validation, directory)
        c.need(common_cp["epoch"] == tH and selected_cp["epoch"] == best_epoch,
               "COMMON_OR_OWN_SELECTED_EPOCH_CHANGED")
        c.jwrite(directory / "replay.json", {"status": "PASS", "common": common_replay, "selected": selected_replay,
                 "max_absolute_difference": 0., "restore_uses_same_inference_implementation": True})
        held = c.load_held_inputs(lock, unit)
        _save_held_pair(common_model, selected_model, common_cp, selected_cp, held, unit, lock, directory)
        c.need(attempt["completed_epochs"] == T and
               attempt["paired_batch_updates"] == attempt["base_optimizer_steps"] == attempt["auxiliary_optimizer_steps"] and
               attempt["optimizer_steps"] == 2*attempt["paired_batch_updates"] and
               attempt["paired_batch_updates"] == old_receipt["attempt"]["optimizer_updates"] and
               attempt["skipped_empty_batches"] == old_receipt["attempt"]["skipped_empty_batches"],
               "PAIRED_OPTIMIZER_OR_OLD_BATCH_ACCOUNTING_MISMATCH")
        attempt["completed_formal_fits"] = 1
        progress(phase="COMPLETE", epoch=T)
        c.jwrite(directory / "DONE.json", {"status": "COMPLETE", "unit": unit, "lock_sha256": lock_sha, "attempt": attempt})
        c.write_io_receipt(directory / "IO_RECEIPT.json")
        execution_path = c.receipt_path(unit).parent / "execution_receipt.json"
        c.jwrite(execution_path, {"status": "COMPLETE", "unit": unit, "lock_sha256": lock_sha,
                 "attempt": attempt, "T": T, "tH": tH, "own_selected_epoch": best_epoch,
                 "old_H_STRONG_source_receipt_sha256": bound["source_receipt_sha256"],
                 "gradient_trainable_scalars": gradient["trainable_parameters"],
                 "ever_nonzero_gradient_scalars": gradient["ever_nonzero_scalar_entries"],
                 "empirical_gradient_support_not_effective_capacity": True,
                 "historical_every_step_weights_checked": False, "held_scores_computed": 0})
        receipt = {"status": "COMPLETE", "unit": unit, **unit, "lock_sha256": lock_sha,
                   "contract": c.CONTRACT, "attempt": attempt, "T": T, "tH": tH,
                   "selected_epoch": best_epoch, "completed_epochs": T,
                   "initial_state_sha256": initial, "base_initial_state_sha256": base_initial,
                   "parameters": gradient["trainable_parameters"],
                   "common_state_sha256": common_cp["model_state_sha256"],
                   "selected_state_sha256": selected_cp["model_state_sha256"],
                   "old_H_STRONG_source_receipt_sha256": bound["source_receipt_sha256"],
                   "expected_old_paired_batch_updates": old_receipt["attempt"]["optimizer_updates"],
                   "expected_old_skipped_empty_batches": old_receipt["attempt"]["skipped_empty_batches"],
                   "old_endpoint_comparison": old_checks,
                   "common_source_validation": {v: common_eval[v]["summary"] for v in ("base", "fused")},
                   "own_selected_source_validation": {v: selected_eval[v]["summary"] for v in ("base", "fused")},
                   "private_artifact_sha256": _manifest(directory),
                   "execution_receipt_sha256": c.sha(execution_path), "seconds": time.monotonic()-started,
                   "held_label_decodes": 0, "held_scores_computed": 0, "inner_evaluations": 0, "outer_evaluations": 0,
                   "automatic_retry": False, "historical_every_step_weights_checked": False}
        c.jwrite(c.receipt_path(unit), receipt)
        verified = checked_receipt(unit, lock_sha)
        del common_model, selected_model
        return verified
    except BaseException as error:
        detail = {**_private_error(error), "unit": unit, "lock_sha256": lock_sha, "attempt": dict(attempt), "epoch": epoch}
        try:
            if model is not None and base_optimizer is not None and aux_optimizer is not None and generator is not None:
                c.save_torch(directory / "failed_last.pt", {"unit": unit, "lock_sha256": lock_sha,
                             "epoch": epoch, "model_state": model.state_dict(),
                             "base_optimizer_state": base_optimizer.state_dict(),
                             "auxiliary_optimizer_state": aux_optimizer.state_dict(),
                             "rng": rng_state(generator), "history": history, "orders": orders, "attempt": dict(attempt)})
            progress(phase="FAILED", epoch=epoch)
            c.jwrite(directory / "FAILURE.json", detail)
            public = {"status": "FAILED", "unit": unit, **unit, "lock_sha256": lock_sha,
                      "attempt": dict(attempt), "error_type": type(error).__name__, "automatic_retry": False}
            c.jwrite(c.receipt_path(unit).parent / "execution_receipt.json", public)
            c.jwrite(c.receipt_path(unit), public)
            c.write_io_receipt(directory / "IO_RECEIPT.json")
        except BaseException as recording_error:
            # Preserve the original exception; no second fit or model operation.
            print(json.dumps({"status": "FAILED", "error_type": type(error).__name__,
                              "failure_recording_error_type": type(recording_error).__name__}), file=sys.stderr, flush=True)
        raise
    finally:
        model = base_optimizer = aux_optimizer = generator = None
        gc.collect()


def checked_receipt(unit, lock_sha):
    receipt = c.read(c.receipt_path(unit))
    c.need(receipt.get("status") == "COMPLETE" and receipt.get("unit") == unit and receipt.get("lock_sha256") == lock_sha,
           "PARTIAL_FAILED_OR_CHANGED_ROUTE_UNIT_NO_FIT_RETRY")
    required = {"CLAIM.json", "DONE.json", "ledger.json", "history.json", "orders.json", "gradient.json",
                "common.pt", "selected.pt", "last.pt", "base_reuse_check.json", "replay.json", "held_replay.json",
                "held_predictions.npz", "IO_RECEIPT.json"}
    for label in ("common", "selected"):
        for view in ("base", "fused"):
            required |= {f"{label}_{view}_predictions_labels_masks.npz", f"{label}_{view}_metrics.json"}
    artifacts = receipt.get("private_artifact_sha256", {})
    c.need(required <= set(artifacts), "ROUTE_COMPLETION_ARTIFACT_MISSING")
    for name, expected in artifacts.items():
        c.need(Path(name).name == name and c.sha(c.private_run(unit)/name) == expected, "ROUTE_PRIVATE_ARTIFACT_CHANGED")
    execution_path = c.receipt_path(unit).parent / "execution_receipt.json"
    c.need(c.sha(execution_path) == receipt.get("execution_receipt_sha256"), "ROUTE_EXECUTION_RECEIPT_CHANGED")
    execution = c.read(execution_path)
    attempt = receipt["attempt"]
    c.need(execution.get("status") == "COMPLETE" and execution.get("unit") == unit and
           execution.get("lock_sha256") == lock_sha and execution.get("attempt") == attempt,
           "ROUTE_EXECUTION_IDENTITY_CHANGED")
    c.need(attempt.get("formal_fit_attempts") == attempt.get("completed_formal_fits") == 1 and
           attempt.get("completed_epochs") == receipt.get("T") == receipt.get("completed_epochs") and
           attempt.get("paired_batch_attempts") == attempt.get("paired_batch_updates") == attempt.get("base_optimizer_steps") ==
           attempt.get("base_optimizer_step_attempts") == attempt.get("auxiliary_optimizer_steps") == attempt.get("auxiliary_optimizer_step_attempts") and
           attempt.get("optimizer_steps") == attempt.get("optimizer_step_attempts") == 2*attempt["paired_batch_updates"] and
           attempt.get("held_label_decodes") == attempt.get("held_scores_computed") == 0,
           "ROUTE_FORMAL_FIT_OR_OPTIMIZER_ACCOUNTING_CHANGED")
    c.need(1 <= receipt["tH"] <= receipt["T"] <= 40 and 1 <= receipt["selected_epoch"] <= receipt["T"],
           "ROUTE_SNAPSHOT_EPOCH_CHANGED")
    c.need(attempt["paired_batch_updates"] == receipt.get("expected_old_paired_batch_updates") and
           attempt["skipped_empty_batches"] == receipt.get("expected_old_skipped_empty_batches"),
           "OLD_H_STRONG_BATCH_COUNT_BINDING_CHANGED")
    if unit["route"] == "ISOLATED":
        c.need(set(receipt.get("old_endpoint_comparison", {})) == {"selected", "last"} and
               all(row.get("base_state_exact") and row.get("base_optimizer_state_exact")
                   for row in receipt["old_endpoint_comparison"].values()), "ISOLATED_BASE_OLD_ENDPOINT_PROOF_MISSING")
    return receipt


def snapshot(lock_sha=None, lock=None):
    """Anonymous counters only; never decodes arrays or computes risk."""
    if lock is None:
        lock, current_sha = c.verify_lock()
        c.need(lock_sha is None or lock_sha == current_sha, "SNAPSHOT_LOCK_SHA_CHANGED")
        lock_sha = current_sha
    counts = {"completed_units": 0, "failed_units": 0, "partial_units": 0, "unstarted_units": 0,
              "formal_fit_attempts": 0, "completed_formal_fits": 0, "paired_batch_updates": 0,
              "base_optimizer_steps": 0, "auxiliary_optimizer_steps": 0, "optimizer_steps": 0, "completed_epochs": 0}
    receipt_hashes = []
    for unit in lock["units"]:
        path, directory = c.receipt_path(unit), c.private_run(unit)
        if path.exists():
            receipt = c.read(path)
            c.need(receipt.get("unit") == unit and receipt.get("lock_sha256") == lock_sha, "SNAPSHOT_UNIT_IDENTITY_CHANGED")
            if receipt.get("status") == "COMPLETE":
                receipt = checked_receipt(unit, lock_sha)
                counts["completed_units"] += 1
                receipt_hashes.append({"unit_id": unit["unit_id"], "source_receipt_sha256": c.sha(path)})
            elif receipt.get("status") == "FAILED":
                counts["failed_units"] += 1
            else:
                raise RuntimeError("UNKNOWN_ROUTE_RECEIPT_STATUS")
            ledger = receipt.get("attempt", {})
        elif directory.exists() and any(directory.iterdir()):
            counts["partial_units"] += 1
            ledger = c.read(directory/"ledger.json") if (directory/"ledger.json").exists() else {}
        else:
            counts["unstarted_units"] += 1
            ledger = {}
        for key in counts.keys() - {"completed_units", "failed_units", "partial_units", "unstarted_units"}:
            counts[key] += ledger.get(key, 0)
    value = {"status": "COMPLETE_UNSCORED" if counts["completed_units"] == 192 else
            "FAILED_OR_PARTIAL" if counts["failed_units"] or counts["partial_units"] else "NOT_COMPLETE",
            "lock_sha256": lock_sha, **counts, "expected_new_neural_fits": 192, "reused_H_STRONG_fits": 64,
            "source_receipt_sha256": receipt_hashes, "held_label_decodes": 0, "held_scores_computed": 0,
            "inner_evaluations": 0, "outer_evaluations": 0,
            "engineering_synthetic_optimizer_step_calls_spent": 8,
            "formal_synthetic_optimizer_updates": 0, "real_source_debug_optimizer_updates": 0}
    c.jwrite(c.PUBLIC / "RUN_STATUS.json", value)
    return value


def completion_barrier(lock, lock_sha):
    current, current_sha = c.verify_lock()
    c.need(current == lock and current_sha == lock_sha, "CURRENT_ROUTE_LOCK_REQUIRED_FOR_BARRIER")
    rows = [checked_receipt(unit, lock_sha) for unit in lock["units"]]
    c.need(len(rows) == 192 and sum(r["attempt"]["completed_formal_fits"] for r in rows) == 192,
           "EXACT_192_NEW_SOURCE_FITS_REQUIRED")
    c.need(c.collect_old_binding(verify_artifacts=True) == lock["old_binding"], "ALL_64_OLD_H_STRONG_REUSE_REQUIRED")
    value = {"schema": "H_AUX_ROUTE_PREDICTION_BARRIER_V1", "status": "COMPLETE_192_NEW_64_REUSED_UNSCORED",
             "lock_sha256": lock_sha, "completed_new_fits": 192, "reused_H_STRONG_fits": 64,
             "held_label_decodes": 0, "held_scores_computed": 0, "inner_evaluations": 0, "outer_evaluations": 0,
             "units": [{"unit": unit, "source_receipt_sha256": c.sha(c.receipt_path(unit)),
                        "held_prediction_sha256": receipt["private_artifact_sha256"]["held_predictions.npz"],
                        "common_checkpoint_sha256": receipt["private_artifact_sha256"]["common.pt"],
                        "own_selected_checkpoint_sha256": receipt["private_artifact_sha256"]["selected.pt"]}
                       for unit, receipt in zip(lock["units"], rows)],
             "reused_receipt_sha256": {key: item["source_receipt_sha256"]
                                       for key, item in lock["old_binding"]["H_STRONG_reuse"].items()}}
    path = c.PUBLIC / "SOURCE_COMPLETION.json"
    if path.exists():
        c.need(c.read(path) == value, "EXISTING_ROUTE_BARRIER_CHANGED")
    else:
        c.jwrite(path, value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "unit", "snapshot", "barrier"))
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        lock, lock_sha = c.verify_lock()
        if args.command in ("train", "unit"):
            if args.index is None or not 0 <= args.index < len(lock["units"]):
                parser.error("train requires a registered zero-based --index")
            receipt = train_unit(lock["units"][args.index], lock, lock_sha)
            print(json.dumps({"status": receipt["status"], "unit_id": receipt["unit_id"], "attempt": receipt["attempt"]}), flush=True)
        elif args.command == "snapshot":
            print(json.dumps(snapshot(lock_sha, lock)), flush=True)
        else:
            print(json.dumps(completion_barrier(lock, lock_sha)), flush=True)


if __name__ == "__main__":
    main()

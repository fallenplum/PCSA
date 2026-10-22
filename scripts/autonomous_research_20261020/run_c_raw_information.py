"""Source-only direct-information baseline runner; no command means no fitting.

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
from scripts.autonomous_research_20261020 import c_raw_information_common as c


def registered_units(lock):
    expected = c.units()
    if (len(expected) != 32 or len({u["unit_id"] for u in expected}) != 32 or
            lock.get("units") != expected or tuple(c.GROUPS) != ("H", "HM", "HMR", "HMRD")):
        raise RuntimeError("EXACT_REGISTERED_32_SOURCE_UNITS_REQUIRED")
    if len({u["task"] for u in expected}) != 4 or {u["seed"] for u in expected} != {42, 3407}:
        raise RuntimeError("FOUR_SOURCE_TASKS_AND_TWO_SEEDS_REQUIRED")
    for task in {u["task"] for u in expected}:
        for seed in (42, 3407):
            if [u["group"] for u in expected if u["task"] == task and u["seed"] == seed] != list(c.GROUPS):
                raise RuntimeError("COMMON_SOURCE_INFORMATION_GROUP_QUEUE_CHANGED")
    return expected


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


def checked_receipt(unit, lock_sha):
    receipt = c.read(c.receipt_path(unit))
    if (receipt.get("status") != "COMPLETE" or receipt.get("lock_sha256") != lock_sha or
            receipt.get("unit") != unit):
        raise RuntimeError("FAILED_PARTIAL_OR_STALE_UNIT_NO_AUTOMATIC_RETRY")
    directory = c.private_run(unit)
    artifacts = receipt.get("private_artifact_sha256", {})
    required = {"CLAIM.json", "DONE.json", "history.json", "ledger.json", "orders.json",
                "gradient.json", "selected.pt", "last.pt", "replay.json",
                "validation_predictions_labels_masks.npz", "validation_metrics.json"}
    if not required.issubset(artifacts):
        raise RuntimeError("MISSING_REQUIRED_PRIVATE_TRAINING_ARTIFACTS")
    for name, digest in artifacts.items():
        if Path(name).name != name or not (directory / name).is_file() or c.sha(directory / name) != digest:
            raise RuntimeError("RECORDED_PRIVATE_ARTIFACT_CHANGED")
    execution = c.receipt_path(unit).parent / "execution_receipt.json"
    if not execution.is_file() or c.sha(execution) != receipt.get("execution_receipt_sha256"):
        raise RuntimeError("PUBLIC_EXECUTION_RECEIPT_CHANGED")
    execution_row = c.read(execution)
    if execution_row.get("status") != "COMPLETE" or execution_row.get("unit") != unit or execution_row.get("lock_sha256") != lock_sha:
        raise RuntimeError("PUBLIC_EXECUTION_RECEIPT_IDENTITY_CHANGED")
    return receipt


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


def train_unit(unit, lock, lock_sha):
    if unit not in registered_units(lock):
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
        receipt = dict(status="COMPLETE", kind="NEURAL", unit=unit, **unit,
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
        public_failure = dict(status="FAILED", kind="NEURAL", unit=unit, **unit,
                              lock_sha256=lock_sha, error_type=type(error).__name__, attempt=attempt,
                              automatic_retry=False, inner_evaluations=0, outer_evaluations=0)
        c.jwrite(receipt_path.parent / "execution_receipt.json", public_failure)
        c.jwrite(receipt_path, public_failure)
        raise


def status(lock, lock_sha):
    counts = dict(complete=0, failed=0, partial=0, not_started=0)
    attempts = updates = step_attempts = 0
    for unit in registered_units(lock):
        path = c.receipt_path(unit)
        if path.exists():
            receipt = c.read(path)
            if receipt.get("unit") != unit or receipt.get("lock_sha256") != lock_sha:
                raise RuntimeError("STALE_OR_UNREGISTERED_SOURCE_RECEIPT")
            if receipt["status"] == "COMPLETE":
                receipt = checked_receipt(unit, lock_sha)
                counts["complete"] += 1
            elif receipt["status"] == "FAILED":
                counts["failed"] += 1
            else:
                counts["partial"] += 1
            ledger = receipt.get("attempt", {})
        elif (c.private_run(unit) / "CLAIM.json").exists():
            counts["partial"] += 1
            ledger = c.read(c.private_run(unit) / "ledger.json") if (c.private_run(unit) / "ledger.json").exists() else {}
        else:
            counts["not_started"] += 1
            ledger = {}
        attempts += ledger.get("formal_fit_attempts", 0)
        updates += ledger.get("optimizer_updates", 0)
        step_attempts += ledger.get("optimizer_step_attempts", 0)
    return dict(status="COMPLETE" if counts["complete"] == 32 else "INCOMPLETE", lock_sha256=lock_sha,
                counts=counts, planned_formal_fits=32, formal_fit_attempts=attempts,
                optimizer_updates=updates, optimizer_step_attempts=step_attempts,
                debug_optimizer_updates=0, synthetic_optimizer_updates=0, automatic_retries=0,
                inner_evaluations=0, outer_evaluations=0)


def run(index=None):
    if (c.PRIVATE / "PUBLICATION_FAILURE.json").exists():
        raise RuntimeError("PRIOR_PUBLICATION_FAILED_NO_AUTOMATIC_RETRY")
    lock, lock_sha = c.verify_lock()
    queue = registered_units(lock)
    if index is not None:
        if not 0 <= index < len(queue):
            raise RuntimeError("UNIT_INDEX_MUST_BE_0_TO_31")
        queue = [queue[index]]
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        for unit in queue:
            # Recheck the immutable source/implementation identity before each fit.
            current, current_sha = c.verify_lock()
            if current_sha != lock_sha or current != lock:
                raise RuntimeError("INFORMATION_LOCK_CHANGED_DURING_QUEUE")
            try:
                train_unit(unit, lock, lock_sha)
            except BaseException:
                c.jwrite(c.PUBLIC / "RUN_STATUS.json", status(lock, lock_sha))
                if c.receipt_path(unit).exists():
                    _publish([c.receipt_path(unit), c.receipt_path(unit).parent / "execution_receipt.json",
                              c.PUBLIC / "RUN_STATUS.json"], "Record stopped C source information unit", lock, lock_sha)
                raise
            c.jwrite(c.PUBLIC / "RUN_STATUS.json", status(lock, lock_sha))
            _publish([c.receipt_path(unit), c.receipt_path(unit).parent / "execution_receipt.json",
                      c.PUBLIC / "RUN_STATUS.json"], "Record completed C source information unit", lock, lock_sha)
        final = status(lock, lock_sha)
        if final["counts"]["complete"] == 32:
            completion = dict(final, source_validation_selection_only=True,
                source_receipt_sha256={u["unit_id"]: c.sha(c.receipt_path(u)) for u in registered_units(lock)})
            c.jwrite(c.PUBLIC / "SOURCE_COMPLETION.json", completion)
            _publish([c.PUBLIC / "SOURCE_COMPLETION.json", c.PUBLIC / "RUN_STATUS.json"],
                     "Freeze all 32 C source information fits", lock, lock_sha)
    return final


def _publish(paths, message, lock, lock_sha):
    try:
        c.publish(paths, message)
    except BaseException as error:
        consumption = status(lock, lock_sha)
        c.jwrite(c.PRIVATE / "PUBLICATION_FAILURE.json", dict(_private_error(error), consumption=consumption))
        c.jwrite(c.PUBLIC / "PUBLICATION_FAILURE.json", dict(error_type=type(error).__name__,
                 phase="PUBLICATION", consumption=consumption, automatic_retry=False))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("run")
    single = commands.add_parser("unit")
    single.add_argument("--index", required=True, type=int, help="zero-based locked unit index, 0..31")
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    run(None if args.command == "run" else args.index)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

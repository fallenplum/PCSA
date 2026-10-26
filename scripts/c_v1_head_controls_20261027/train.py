"""CPU FP32 readout-only fitting API; no CLI, encoder loading, or data reader.

Only the frozen, authenticated in-memory feature packs supplied by the stage
driver are accepted.  The driver owns lock publication, 24-unit authorization,
feature-file authentication, external process receipts, and public pushes.
There is no retry, resume, hyperparameter search, inner, or outer entry point.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import os
import random
import re
import time
from typing import Any

import numpy as np
import torch

from scripts import finalize_autonomous_capacity_baselines as metrics
from src.models.c_v1_head_controls_20261027 import ARMS, PARAMETER_COUNTS, build_head, query_positions


TASKS = tuple(metrics.TASKS)
SEEDS = (42, 3407)
PACK_KEYS = frozenset({"H", "z100", "target", "original_mask", "ids", "domains",
                       "soh_encoded", "query_positions"})
ENCODER_HASH_KEYS = (
    "old_selected_checkpoint_sha256", "old_selected_model_state_sha256",
    "frozen_encoder_state_sha256", "scaler_sha256", "source_train_sha256",
    "source_val_sha256", "feature_manifest_sha256", "train_feature_sha256",
    "val_feature_sha256", "qualification_protocol_sha256")
TRAINING_CONTRACT = dict(optimizer="AdamW", lr=3e-4, weight_decay=1e-4,
    batch_size=32, max_epochs=40, patience=10, gradient_clip_norm=1.,
    loss="masked_query_MSE_encoded", amp=False, device="cpu", torch_threads=1,
    numpy_blas_threads=1, num_workers=0, query_count=128,
    query_label_indices="numpy_float64_linspace_rint_nearest_even",
    query_inference_positions="original_torch_float32_linspace_100_4999_128",
    selection="source_val_full_trajectory_equal_domain_equal_battery_MAE_strict_improvement",
    selection_tie="keep_earlier", encoder="same_selected_frozen_eval_features",
    automatic_fit_retries=0, inner_evaluations=0, outer_evaluations=0)


def _need(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def _hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _update_hash(digest, value):
    if isinstance(value, torch.nn.Module):
        value = value.state_dict()
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        digest.update(b"tensor" + str(tensor.dtype).encode() + str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    elif isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        digest.update(b"array" + str(array.dtype).encode() + str(array.shape).encode() + array.tobytes())
    elif isinstance(value, dict):
        digest.update(b"dict")
        for key in sorted(value, key=lambda item: (type(item).__name__, str(item))):
            _update_hash(digest, key)
            _update_hash(digest, value[key])
    elif isinstance(value, (tuple, list)):
        digest.update(type(value).__name__.encode())
        for item in value:
            _update_hash(digest, item)
    elif value is None or isinstance(value, (str, int, float, bool, np.generic)):
        item = value.item() if isinstance(value, np.generic) else value
        digest.update(type(item).__name__.encode() + repr(item).encode("utf-8"))
    else:
        raise TypeError("Unsupported private-state fingerprint value")


def state_sha(value) -> str:
    """Deterministic CPU state/array fingerprint, not a checkpoint byte hash."""
    digest = hashlib.sha256()
    _update_hash(digest, value)
    return digest.hexdigest()


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def _save_torch(path, payload):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
    temporary.replace(path)


def _save_npz(path, values):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **values)
    temporary.replace(path)


def query_indices():
    return np.rint(np.linspace(100, 4999, 128, dtype=np.float64)).astype(np.int64)


def _validate_pack(pack, role):
    _need(isinstance(pack, dict) and set(pack) == PACK_KEYS, f"{role}_FEATURE_PACK_KEYS_CHANGED")
    arrays = {key: np.asarray(value) for key, value in pack.items()}
    n = len(arrays["H"])
    _need(n > 0 and arrays["H"].shape == (n, 100, 64), f"{role}_FEATURE_SHAPE_CHANGED")
    shapes = {"z100": (n,), "target": (n, 5000), "original_mask": (n, 5000),
              "ids": (n,), "domains": (n,), "soh_encoded": (n, 100), "query_positions": (128,)}
    _need(all(arrays[key].shape == shape for key, shape in shapes.items()), f"{role}_ARRAY_SHAPES_CHANGED")
    for key in ("H", "z100", "target", "soh_encoded", "query_positions"):
        _need(arrays[key].dtype == np.float32, f"{role}_FP32_REQUIRED")
    _need(arrays["original_mask"].dtype == bool, f"{role}_BOOLEAN_ORIGINAL_MASK_REQUIRED")
    _need(all(arrays[key].dtype.kind in "US" for key in ("ids", "domains")), f"{role}_STRING_IDENTITIES_REQUIRED")
    _need(len(set(arrays["ids"].astype(str))) == n, f"{role}_DUPLICATE_PHYSICAL_IDS")
    _need(np.array_equal(arrays["query_positions"], query_positions().numpy()), f"{role}_QUERY_GRID_CHANGED")
    _need(all(np.isfinite(arrays[key]).all() for key in ("H", "z100", "soh_encoded")),
          f"{role}_NONFINITE_VISIBLE_FEATURES")
    _need(np.isfinite(arrays["target"][arrays["original_mask"]]).all(), f"{role}_NONFINITE_SUPPORTED_LABEL")
    _need(np.array_equal(arrays["z100"], arrays["soh_encoded"][:, 99]), f"{role}_ANCHOR_NOT_OWN_OBSERVED_RECORD99")
    return arrays


def masked_query_mse(prediction, target, valid):
    _need(prediction.dtype == torch.float32 and target.dtype == torch.float32 and
          prediction.device.type == target.device.type == "cpu", "CPU_FP32_QUERY_LOSS_REQUIRED")
    _need(prediction.ndim == 2 and prediction.shape == target.shape == valid.shape and valid.dtype == torch.bool,
          "QUERY_LOSS_SHAPES_OR_MASK_CHANGED")
    _need(bool(torch.isfinite(prediction[valid]).all()) and bool(torch.isfinite(target[valid]).all()),
          "NONFINITE_VALID_QUERY_LOSS_INPUT")
    count = int(valid.sum())
    _need(count > 0, "EMPTY_QUERY_BATCH_MUST_BE_SKIPPED")
    safe_prediction = torch.where(valid, prediction, torch.zeros_like(prediction))
    safe_target = torch.where(valid, target, torch.zeros_like(target))
    square_sum = (safe_prediction - safe_target).square().sum(dtype=torch.float32)
    return square_sum / count, square_sum, count


def dense_from_queries(queries, history, positions):
    """Original FP32 interpolation and observed first100 prefix, without fitting."""
    q, grid = np.asarray(queries), np.asarray(positions)
    _need(q.dtype == np.float32 and q.shape == (len(history), 128) and np.isfinite(q).all(),
          "INVALID_FINITE_FP32_QUERIES")
    _need(grid.dtype == np.float32 and np.array_equal(grid, query_positions().numpy()), "ORIGINAL_FP32_GRID_REQUIRED")
    at = np.arange(100, 5000, dtype=np.float32)
    right = np.searchsorted(grid, at).clip(1, 127)
    left = right - 1
    weight = (at - grid[left]) / (grid[right] - grid[left])
    future = q[:, left] + weight[None] * (q[:, right] - q[:, left])
    return np.concatenate((np.asarray(history, dtype=np.float32), future), axis=1)


def evaluate(model, values):
    """Fixed source-only MAE selection helper, accepts already validated features."""
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(values["H"]), 32):
            H = torch.from_numpy(values["H"][start:start + 32])
            z100 = torch.from_numpy(values["z100"][start:start + 32])
            outputs.append(model(H, z100).cpu().numpy())
    queries = np.concatenate(outputs)
    prediction = dense_from_queries(queries, values["soh_encoded"], values["query_positions"])
    native = values["target"].astype(np.float64) * .2 + .8
    score = values["original_mask"].copy() & (native > .01)
    score[:, :100] = False
    archive = dict(queries=queries, prediction=prediction, target=values["target"], mask=score,
                   original_target_mask=values["original_mask"], ids=values["ids"], domains=values["domains"],
                   anchor_encoded=values["z100"], query_positions=values["query_positions"])
    max_interpolation_difference = metrics.verify_prediction_archive(archive, values["query_positions"], len(queries))
    summary, rows, verified_mask, max_identity_error = metrics.independent_metrics(archive)
    _need(np.array_equal(score, verified_mask), "SOURCE_SCORE_SUPPORT_CHANGED")
    return dict(archive=archive, summary=summary, rows=rows,
                model_forward_calls=len(outputs),
                max_interpolation_difference=float(max_interpolation_difference),
                max_MSE_identity_error=float(max_identity_error))


def _save_evaluation(outdir, name, assessed):
    _save_npz(outdir / f"{name}_predictions_labels_masks.npz", assessed["archive"])
    _json(outdir / f"{name}_metrics.json", dict(summary=assessed["summary"], cells=assessed["rows"]))


def rng_state(generator):
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch_cpu=torch.get_rng_state().clone(), shuffle=generator.get_state().clone())


def restore_rng(state, generator):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    generator.set_state(state["shuffle"])


def _checkpoint_payload(model, optimizer, generator, metadata):
    return dict(metadata, model_state=model.state_dict(), model_state_sha256=state_sha(model),
                optimizer_state=optimizer.state_dict(), optimizer_state_sha256=state_sha(optimizer.state_dict()),
                rng=rng_state(generator), rng_state_sha256=state_sha(rng_state(generator)))


def fit_unit(spec, train_pack, val_pack, outdir, *, lock_sha, encoder_identity):
    """One authorized formal head fit; never called by synthetic qualification.

    The driver must authenticate feature NPZ bytes before passing arrays here.
    This API separately binds their exact in-memory array fingerprints.  Safe
    receipts carry only aggregate metrics, hashes, ordinary task/seed labels,
    and filenames.  All checkpoint/individual prediction files stay private.
    """
    _need(isinstance(spec, dict) and {"arm", "task", "seed", "unit_id", "initial_state_sha256",
          "parameter_count", "trainfeature_sha256", "valfeature_sha256"} <= set(spec), "INCOMPLETE_FROZEN_UNIT_SPEC")
    arm, task, seed = spec["arm"], spec["task"], spec["seed"]
    _need(arm in ARMS and task in TASKS and type(seed) is int and seed in SEEDS, "UNREGISTERED_HEAD_UNIT")
    _need(spec["unit_id"] == f"{task}__{arm}__seed{seed}", "HEAD_UNIT_IDENTITY_CHANGED")
    _need(_hash(lock_sha) and _hash(spec["initial_state_sha256"]), "VALID_PUBLISHED_LOCK_AND_INITIAL_HASH_REQUIRED")
    _need(isinstance(encoder_identity, dict) and encoder_identity.get("task") == task and
          encoder_identity.get("seed") == seed and all(_hash(encoder_identity.get(key)) for key in ENCODER_HASH_KEYS),
          "COMPLETE_HASHED_FROZEN_ENCODER_IDENTITY_REQUIRED")
    identity = {"task": task, "seed": seed, **{key: encoder_identity[key] for key in ENCODER_HASH_KEYS}}
    for key in ("selected_epoch", "old_completed_epochs", "old_optimizer_updates"):
        _need(type(encoder_identity.get(key)) is int and encoder_identity[key] > 0,
              "OLD_ENCODER_EXECUTION_COUNTS_REQUIRED")
        identity[key] = encoder_identity[key]
    _need(identity["selected_epoch"] <= identity["old_completed_epochs"] <= 40,
          "OLD_ENCODER_SELECTED_EPOCH_OUTSIDE_ORIGINAL_BUDGET")
    if "encoder_identity" in spec:
        _need(spec["encoder_identity"] == identity, "FROZEN_UNIT_ENCODER_IDENTITY_CHANGED")
    _need(spec["trainfeature_sha256"] == identity["train_feature_sha256"] and
          spec["valfeature_sha256"] == identity["val_feature_sha256"], "FROZEN_FEATURE_FILE_IDENTITY_CHANGED")
    _need(spec["parameter_count"] == PARAMETER_COUNTS[arm], "HEAD_PARAMETER_BUDGET_CHANGED")
    _need(all(os.environ.get(name) == "1" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")),
          "ONE_THREAD_ENVIRONMENT_REQUIRED_BEFORE_IMPORT")
    torch.set_num_threads(1)
    train, val = _validate_pack(train_pack, "TRAIN"), _validate_pack(val_pack, "VAL")
    _need(not set(train["ids"].astype(str)) & set(val["ids"].astype(str)), "SOURCE_TRAIN_VALIDATION_PHYSICAL_ID_OVERLAP")
    _need(bool(train["original_mask"][:, query_indices()].any()), "NO_SOURCE_TRAIN_QUERY_LABELS")
    val_support = val["original_mask"].copy() & (val["target"].astype(np.float64) * .2 + .8 > .01)
    val_support[:, :100] = False
    _need(bool(val_support.any()), "NO_SOURCE_VALIDATION_SELECTION_SUPPORT")
    random.seed(seed)
    np.random.seed(seed)
    model = build_head(arm, seed, torch.from_numpy(train["query_positions"].copy()))
    initial = state_sha(model)
    _need(initial == spec["initial_state_sha256"], "FROZEN_HEAD_INITIALIZATION_CHANGED")
    outdir = Path(outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    _need(not any((outdir / name).exists() for name in ("attempt.json", "receipt.json", "DONE.json", "selected.pt", "last.pt")),
          "EXISTING_HEAD_FIT_NO_AUTOMATIC_RETRY_OR_RESUME")
    source_arrays = {"train": state_sha(train), "val": state_sha(val)}
    manifest = dict(status="RUNNING", lock_sha256=lock_sha, unit_id=spec["unit_id"], arm=arm, task=task, seed=seed,
                    training_contract=TRAINING_CONTRACT, initial_state_sha256=initial,
                    trainable_parameters=PARAMETER_COUNTS[arm], frozen_encoder_parameters_updated=0,
                    encoder_identity=identity, feature_array_fingerprints=source_arrays,
                    head_initial_weights_matched_across_arms=False,
                    head_initialization="ordinary_PyTorch_initializers_same_seed_per_head_not_same_weights",
                    inner_evaluations=0, outer_evaluations=0)
    attempt = dict(formal_fit_attempts=1, optimizer_updates=0, successful_updates=0, optimizer_step_attempts=0,
                   backward_calls=0, skipped_empty_batches=0, completed_epochs=0,
                   debug_optimizer_updates=0, synthetic_optimizer_updates=0, automatic_retries=0,
                   encoder_forward_calls=0, train_head_forward_calls=0, source_validation_head_forward_calls=0,
                   postfit_source_train_forward_calls=0, postfit_source_val_forward_calls=0)
    _json(outdir / "run_manifest.json", manifest)
    _json(outdir / "attempt.json", attempt)
    started = time.monotonic()
    history, best_score, best_epoch, stale = [], math.inf, None, 0
    try:
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        generator = torch.Generator().manual_seed(seed)
        index = query_indices()
        qvalid = torch.from_numpy(train["original_mask"][:, index].copy())
        qtarget = torch.from_numpy(np.where(train["original_mask"][:, index], train["target"][:, index],
                                            np.float32(0.)).astype(np.float32))
        H, anchor = torch.from_numpy(train["H"]), torch.from_numpy(train["z100"])
        for epoch in range(1, 41):
            model.train()
            order = torch.randperm(len(H), generator=generator)
            total_sse, total_labels = 0., 0
            last_grad_norm = None
            for start in range(0, len(order), 32):
                batch = order[start:start + 32]
                valid = qvalid[batch]
                if not int(valid.sum()):
                    attempt["skipped_empty_batches"] += 1
                    continue
                optimizer.zero_grad(set_to_none=True)
                prediction = model(H[batch], anchor[batch])
                attempt["train_head_forward_calls"] += 1
                loss, square_sum, count = masked_query_mse(prediction, qtarget[batch], valid)
                _need(bool(torch.isfinite(loss)), "NONFINITE_HEAD_TRAINING_LOSS")
                attempt["backward_calls"] += 1
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                last_grad_norm = float(norm)
                attempt["optimizer_step_attempts"] += 1
                _json(outdir / "attempt.json", attempt)
                optimizer.step()
                attempt["optimizer_updates"] += 1
                attempt["successful_updates"] += 1
                total_sse += float(square_sum.detach())
                total_labels += count
                _json(outdir / "attempt.json", attempt)
            _need(total_labels > 0, "NO_SOURCE_TRAIN_QUERY_LABELS")
            assessed = evaluate(model, val)
            attempt["source_validation_head_forward_calls"] += assessed["model_forward_calls"]
            score = assessed["summary"]["full"]["mae"]
            _need(score is not None and math.isfinite(score), "NO_FINITE_SOURCE_VALIDATION_MAE")
            selected = score < best_score
            if selected:
                best_score, best_epoch, stale = score, epoch, 0
            else:
                stale += 1
            attempt["completed_epochs"] = epoch
            history.append(dict(epoch=epoch, train_query_mse_encoded=total_sse / total_labels,
                train_query_labels=total_labels, optimizer_updates=attempt["optimizer_updates"],
                shuffle_order_sha256=hashlib.sha256(order.numpy().tobytes()).hexdigest(),
                sample_order_sha256=hashlib.sha256(order.numpy().tobytes()).hexdigest(),
                source_validation=assessed["summary"], selected=selected, selected_epoch=best_epoch,
                best_source_validation_mae=best_score, stale_epochs=stale,
                last_preclip_gradient_norm=last_grad_norm, seconds=time.monotonic() - started))
            metadata = dict(lock_sha256=lock_sha, unit=dict(spec), epoch=epoch,
                initial_state_sha256=initial, encoder_identity=identity, feature_array_fingerprints=source_arrays,
                selected_source_validation_mae=score, best_source_validation_mae=best_score,
                selected_epoch=best_epoch, stale_epochs=stale, attempt=dict(attempt),
                training_contract=TRAINING_CONTRACT)
            payload = _checkpoint_payload(model, optimizer, generator, metadata)
            _save_torch(outdir / "last.pt", payload)
            if selected:
                _save_torch(outdir / "selected.pt", payload)
                _save_evaluation(outdir, "selected_source_val", assessed)
            _json(outdir / "history.json", history)
            _json(outdir / "attempt.json", attempt)
            print(json.dumps(dict(unit_id=spec["unit_id"], epoch=epoch, selected_epoch=best_epoch,
                                  source_val_mae=score, optimizer_updates=attempt["optimizer_updates"])), flush=True)
            if stale >= 10:
                break
        _need(state_sha(train) == source_arrays["train"] and state_sha(val) == source_arrays["val"],
              "FROZEN_FEATURE_ARRAYS_MUTATED_DURING_HEAD_FIT")
        selected_path = outdir / "selected.pt"
        selected_hash = _sha(selected_path)
        saved = torch.load(selected_path, map_location="cpu", weights_only=False)
        _need(saved["lock_sha256"] == lock_sha and saved["unit"] == spec and saved["encoder_identity"] == identity and
              saved["feature_array_fingerprints"] == source_arrays and saved["epoch"] == best_epoch and
              saved["best_source_validation_mae"] == best_score and saved["stale_epochs"] == 0 and
              state_sha(saved["model_state"]) == saved["model_state_sha256"], "SELECTED_HEAD_CHECKPOINT_METADATA_CHANGED")
        fresh = build_head(arm, seed, torch.from_numpy(val["query_positions"].copy()))
        fresh.load_state_dict(saved["model_state"], strict=True)
        replay_optimizer = torch.optim.AdamW(fresh.parameters(), lr=3e-4, weight_decay=1e-4)
        replay_optimizer.load_state_dict(saved["optimizer_state"])
        _need(state_sha(replay_optimizer.state_dict()) == saved["optimizer_state_sha256"], "OPTIMIZER_STATE_RESTORE_MISMATCH")
        replay_generator = torch.Generator()
        restore_rng(saved["rng"], replay_generator)
        _need(state_sha(rng_state(replay_generator)) == saved["rng_state_sha256"], "RNG_OR_SHUFFLE_STATE_RESTORE_MISMATCH")
        replay = evaluate(fresh, val)
        attempt["postfit_source_val_forward_calls"] += replay["model_forward_calls"]
        _need(state_sha(rng_state(replay_generator)) == saved["rng_state_sha256"], "EVAL_CONSUMED_TRAINING_RNG")
        metrics.assert_same(replay["summary"], history[best_epoch - 1]["source_validation"], "selected_head_replay")
        with np.load(outdir / "selected_source_val_predictions_labels_masks.npz", allow_pickle=False) as archive:
            _need(set(archive.files) == metrics.PREDICTION_KEYS, "SELECTED_SOURCE_EXPORT_KEYS_CHANGED")
            for key in metrics.PREDICTION_KEYS:
                _need(np.array_equal(archive[key], replay["archive"][key], equal_nan=True)
                      if archive[key].dtype.kind not in "US" else np.array_equal(archive[key], replay["archive"][key]),
                      "SELECTED_SOURCE_EXPORT_REPLAY_MISMATCH")
        _need(_sha(selected_path) == selected_hash, "CHECKPOINT_BYTES_CHANGED_DURING_REPLAY")
        train_replay = evaluate(fresh, train)
        attempt["postfit_source_train_forward_calls"] += train_replay["model_forward_calls"]
        _save_evaluation(outdir, "selected_source_train", train_replay)
        _json(outdir / "replay.json", dict(status="PASS", checkpoint_replay_max_query_difference=0.,
            model_state_sha256=state_sha(fresh), optimizer_state_restored=True, cpu_numpy_python_shuffle_rng_restored=True,
            source_validation=replay["summary"], source_train=train_replay["summary"],
            selected_checkpoint_sha256=selected_hash))
        _need(attempt["optimizer_updates"] == attempt["successful_updates"] ==
              attempt["optimizer_step_attempts"] == attempt["backward_calls"],
              "FORMAL_FP32_UPDATE_ACCOUNTING_MISMATCH")
        manifest.update(status="COMPLETE", completed_epochs=attempt["completed_epochs"], selected_epoch=best_epoch,
                        selected_state_sha256=state_sha(fresh), seconds=time.monotonic() - started)
        _json(outdir / "run_manifest.json", manifest)
        _json(outdir / "attempt.json", attempt)
        names = ("run_manifest.json", "attempt.json", "history.json", "selected.pt", "last.pt", "replay.json",
                 "selected_source_val_predictions_labels_masks.npz", "selected_source_val_metrics.json",
                 "selected_source_train_predictions_labels_masks.npz", "selected_source_train_metrics.json")
        artifacts = {name: _sha(outdir / name) for name in names}
        receipt = dict(status="COMPLETE", scope="C_V1_FROZEN_ENCODER_MATCHED_HEAD_SOURCE_ONLY",
            lock_sha256=lock_sha, unit_id=spec["unit_id"], arm=arm, task=task, seed=seed,
            selected_epoch=best_epoch, completed_epochs=attempt["completed_epochs"],
            trainable_parameters=PARAMETER_COUNTS[arm], frozen_encoder_parameters_updated=0,
            initial_state_sha256=initial, selected_state_sha256=state_sha(fresh),
            selected_checkpoint_sha256=selected_hash, encoder_identity=identity,
            feature_array_fingerprints=source_arrays, source_validation=replay["summary"],
            attempt=attempt, checkpoint_replay_max_query_difference=0., private_artifact_sha256=artifacts,
            runtime=dict(device="cpu", dtype="float32", amp=False, torch_threads=torch.get_num_threads(),
                torch_version=str(torch.__version__), numpy_version=str(np.__version__),
                thread_environment={name: os.environ[name] for name in
                                    ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}),
            seconds=time.monotonic() - started, inner_evaluations=0, outer_evaluations=0,
            automatic_retries=0, external_process_success_asserted=False)
        _json(outdir / "receipt.json", receipt)
        _json(outdir / "DONE.json", dict(status="COMPLETE_HEAD_SOURCE_FIT", unit_id=spec["unit_id"],
            lock_sha256=lock_sha, receipt_sha256=_sha(outdir / "receipt.json"),
            selected_checkpoint_sha256=selected_hash, last_checkpoint_sha256=artifacts["last.pt"],
            external_process_success_asserted=False))
        return receipt
    except BaseException as error:
        _json(outdir / "attempt.json", attempt)
        manifest.update(status="FAILED", seconds=time.monotonic() - started)
        _json(outdir / "run_manifest.json", manifest)
        _json(outdir / "failure.json", dict(status="FAILED_NO_AUTOMATIC_RETRY", unit_id=spec["unit_id"],
            lock_sha256=lock_sha, exception_type=type(error).__name__, attempt=attempt,
            last_complete_epoch=attempt["completed_epochs"], inner_evaluations=0, outer_evaluations=0))
        raise

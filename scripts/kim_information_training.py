"""ET/MLP fit jobs for the bounded Kim information controls.

Importing performs no disk I/O. Numerical optimization, group weighting,
selection, float precision and restore checks retain the frozen Kim source
training algorithm. Only the registered information representation changes.
HF/HP/HC are the new formal fits; HO exists for compatibility fixtures and is
reused, without new fits, by the separate formal runner.
"""
from __future__ import annotations

import copy
from collections import Counter
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

import kim_operation_baseline_core as core
import kim_information_features as features

NN_FAMILIES = ("MLP",)
INFORMATION_LEVELS = ("HF", "HP", "HC", "HO")
FEATURE_SEMANTICS = {
    "HF": "capacity_history_common_masks_and_query_only",
    "HP": "HF_plus_observed_past_plan",
    "HC": "HP_plus_query_prefix_counts_and_current_category_fixed_slot",
    "HO": "original_H_ordered_query_prefix_compatibility_only",
}
SCALER_STATIC_INFORMATION = "H"
MAX_EPOCHS = 300
PATIENCE = 30
BATCH_SIZE = 16
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
CLIP_NORM = 1.0


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def group_weights(groups, mask=None):
    groups = list(groups)
    valid = np.ones(len(groups), dtype=bool) if mask is None else np.asarray(mask, dtype=bool).any(axis=1)
    if valid.shape != (len(groups),):
        raise ValueError("GROUP_SUPPORT_SHAPE")
    counts = Counter(g for g, supported in zip(groups, valid) if supported)
    if not counts:
        raise ValueError("EMPTY_FITTING_GROUPS")
    return np.array([1.0 / (len(counts) * counts[g]) if supported else 0.0
                     for g, supported in zip(groups, valid)], dtype=np.float64)


def validation_mae(prediction, target, mask, groups):
    prediction, target = np.asarray(prediction), np.asarray(target)
    mask = np.asarray(mask, dtype=bool)
    if prediction.shape != target.shape or mask.shape != target.shape or len(groups) != len(target):
        raise ValueError("VALIDATION_SHAPE_MISMATCH")
    if not np.isfinite(prediction).all() or not np.isfinite(target[mask]).all():
        raise ValueError("NONFINITE_VALIDATION_VALUE")
    by_group = {}
    for index, group in enumerate(groups):
        support = mask[index]
        if support.any():
            by_group.setdefault(group, []).append(float(np.abs(prediction[index, support] - target[index, support]).mean()))
    if not by_group:
        raise ValueError("EMPTY_VALIDATION_SUPPORT")
    values = {str(g): float(np.mean(v)) for g, v in by_group.items()}
    return float(np.mean(list(values.values()))), values


def weighted_batch_loss(per_cell, global_weights_for_batch, total_cells):
    """Uniformly sampled rows, unbiased for the full group-weighted objective."""
    if per_cell.ndim != 1 or global_weights_for_batch.shape != per_cell.shape or not len(per_cell):
        raise ValueError("BATCH_WEIGHT_SHAPE")
    if total_cells < len(per_cell):
        raise ValueError("BATCH_EXCEEDS_REGISTERED_CELLS")
    return (per_cell * global_weights_for_batch).sum() * (float(total_cells) / len(per_cell))


def checked_targets(values, mask, n):
    values, mask = np.asarray(values, dtype=np.float64), np.asarray(mask, dtype=bool)
    if values.shape != (n, 20) or mask.shape != values.shape:
        raise ValueError("FITTING_TARGET_SHAPE")
    if not np.isfinite(values[mask]).all() or (values[mask] <= 0).any():
        raise ValueError("INVALID_SUPPORTED_CAPACITY_TARGET")
    return np.where(mask, values, 0.0), mask


def _tensor_inputs(inputs, scaler, information):
    static = torch.tensor(scaler.transform_static(inputs, information=SCALER_STATIC_INFORMATION), dtype=torch.float32)
    plan = torch.tensor(inputs.future_plan, dtype=torch.long)
    anchor = torch.tensor(core.anchor_scaled(inputs), dtype=torch.float32)
    return static, plan, anchor


def _predict_torch(model, tensors):
    model.eval()
    with torch.inference_mode():
        prediction = model(*tensors).detach().cpu().numpy().astype(np.float64) * 3.2
    if prediction.ndim != 2 or prediction.shape[1] != 20 or not np.isfinite(prediction).all():
        raise ValueError("INVALID_MODEL_PREDICTION")
    return prediction


def fit_job(*, family, information, seed, candidate, train_inputs, train_target,
            train_mask, train_groups, train_ids, predict_inputs, directory,
            validation_inputs=None, validation_target=None,
            validation_mask=None, validation_groups=None, fixed_epochs=None):
    """One formal shared-model fit. No labels are accepted for predict_inputs.

    The directory is exclusive; a claim prevents implicit retries. All training
    histories, scalers and checkpoints are private caller-owned artifacts.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    claim = directory / "FIT_CLAIM.json"
    with claim.open("x", encoding="utf-8") as stream:
        json.dump(dict(family=family, information=information, seed=int(seed), candidate=candidate), stream)
    if family not in ("ET", *NN_FAMILIES) or information not in INFORMATION_LEVELS:
        raise ValueError("UNREGISTERED_FIT")
    if validation_inputs is None and any(x is not None for x in (validation_target, validation_mask, validation_groups)):
        raise ValueError("ORPHAN_VALIDATION_LABELS")
    n = len(train_inputs.q_history)
    train_target, train_mask = checked_targets(train_target, train_mask, n)
    if len(train_groups) != n or len(train_ids) != n or len(set(train_ids)) != n:
        raise ValueError("FITTING_GROUP_SHAPE")
    scaler = core.PrefixScaler.fit(train_inputs, cell_ids=train_ids)
    write_json(directory / "SCALER.json", scaler.to_dict())
    weights = group_weights(train_groups, train_mask)
    if family in NN_FAMILIES:
        result, prediction = _fit_neural(
            family=family, information=information, seed=seed,
            train_inputs=train_inputs, train_target=train_target,
            train_mask=train_mask, weights=weights, predict_inputs=predict_inputs,
            scaler=scaler, directory=directory, validation_inputs=validation_inputs,
            validation_target=validation_target, validation_mask=validation_mask,
            validation_groups=validation_groups, fixed_epochs=fixed_epochs)
    else:
        if fixed_epochs is not None or validation_inputs is not None:
            raise ValueError("SKLEARN_JOB_DOES_NOT_SELECT_EPOCHS")
        result, prediction = _fit_sklearn(
            family=family, information=information, seed=seed, candidate=candidate,
            train_inputs=train_inputs, train_target=train_target,
            train_mask=train_mask, weights=weights, predict_inputs=predict_inputs,
            scaler=scaler, directory=directory)
    np.savez_compressed(directory / "PREDICTIONS.npz", prediction_Ah=prediction)
    result.update(family=family, information=information, seed=int(seed), candidate=candidate,
                  fitting_cells=n, fitting_groups=len(set(train_groups)),
                  fitting_target_points=int(train_mask.sum()),
                  prediction_cells=int(len(prediction)),
                  scaler_fits=1, shared_predictor_fit_attempts=1,
                  completed_shared_predictor_fits=1,
                  feature_semantics=FEATURE_SEMANTICS[information],
                  scaler_static_information=SCALER_STATIC_INFORMATION,
                  query_feature_width=core.QUERY_DIM)
    artifacts = {p.name: sha(p) for p in directory.iterdir() if p.is_file() and p.name != "FIT_DONE.json"}
    result["artifacts"] = artifacts
    write_json(directory / "FIT_DONE.json", result)
    return result, prediction


def _fit_sklearn(*, family, information, seed, candidate, train_inputs,
                 train_target, train_mask, weights, predict_inputs, scaler, directory):
    static = scaler.transform_static(train_inputs, information=SCALER_STATIC_INFORMATION)
    static_prediction = scaler.transform_static(predict_inputs, information=SCALER_STATIC_INFORMATION)
    train_features = np.asarray(features.build_query_features(
        static, train_inputs.future_plan, information), dtype=np.float64)
    prediction_features = np.asarray(features.build_query_features(
        static_prediction, predict_inputs.future_plan, information), dtype=np.float64)
    residual = train_target / 3.2 - np.asarray(core.anchor_scaled(train_inputs))[:, None]
    point_weights = weights[:, None] / np.maximum(train_mask.sum(axis=1), 1)[:, None]
    point_weights = np.broadcast_to(point_weights, train_mask.shape)
    if int(candidate) not in (3, 10) or int(seed) != 2024:
        raise ValueError("UNREGISTERED_ET_CONFIGURATION")
    estimator = ExtraTreesRegressor(n_estimators=256, max_features=1.0, max_depth=12,
                                   min_samples_leaf=int(candidate), random_state=2024, n_jobs=1)
    with threadpool_limits(limits=1):
        estimator.fit(train_features[train_mask], residual[train_mask], sample_weight=point_weights[train_mask])
    anchor = np.asarray(core.anchor_scaled(predict_inputs), dtype=np.float64)[:, None]
    shape = prediction_features.shape[:2]
    residual_prediction = estimator.predict(prediction_features.reshape(-1, prediction_features.shape[-1])).reshape(shape)
    prediction = (anchor + residual_prediction) * 3.2
    if not np.isfinite(prediction).all():
        raise ValueError("NONFINITE_SKLEARN_PREDICTION")
    joblib.dump(estimator, directory / "MODEL.joblib", compress=3)
    restored = joblib.load(directory / "MODEL.joblib")
    replay = (anchor + restored.predict(prediction_features.reshape(-1, prediction_features.shape[-1])).reshape(shape)) * 3.2
    if not np.array_equal(prediction, replay):
        raise ValueError("CHECKPOINT_REPLAY_MISMATCH")
    write_json(directory / "HISTORY.json", dict(fit_calls=1, optimizer_updates=0))
    return dict(optimizer_updates=0, completed_epochs=0, best_epoch=None,
                parameter_count=None, initial_state_sha256=None,
                exact_checkpoint_replay=True, maximum_replay_difference=0.0), prediction


def _fit_neural(*, family, information, seed, train_inputs, train_target,
                train_mask, weights, predict_inputs, scaler, directory,
                validation_inputs, validation_target, validation_mask,
                validation_groups, fixed_epochs):
    has_validation = validation_inputs is not None
    if has_validation == (fixed_epochs is not None):
        raise ValueError("CHOOSE_INNER_SELECTION_OR_FIXED_FINAL_EPOCHS")
    if has_validation and (validation_target is None or validation_mask is None or validation_groups is None):
        raise ValueError("INCOMPLETE_INNER_VALIDATION")
    if fixed_epochs is not None and not 1 <= int(fixed_epochs) <= MAX_EPOCHS:
        raise ValueError("FINAL_EPOCHS_OUTSIDE_REGISTERED_BUDGET")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = features.build_model(seed=int(seed), information=information)
    initial_sha = core.state_dict_sha256(model)
    parameter_count = sum(p.numel() for p in model.parameters())
    expected = 53458
    if parameter_count != expected:
        raise ValueError("MODEL_PARAMETER_COUNT_CHANGED")
    tensors = _tensor_inputs(train_inputs, scaler, information)
    target_tensor = torch.as_tensor(train_target / 3.2, dtype=torch.float32)
    mask_tensor = torch.as_tensor(train_mask, dtype=torch.bool)
    weight_tensor = torch.as_tensor(weights, dtype=torch.float32)
    validation_tensors = None
    if has_validation:
        validation_target, validation_mask = checked_targets(validation_target, validation_mask, len(validation_inputs.q_history))
        validation_tensors = _tensor_inputs(validation_inputs, scaler, information)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    generator = np.random.default_rng(int(seed))
    epochs = MAX_EPOCHS if has_validation else int(fixed_epochs)
    history, updates = [], 0
    best_score, best_epoch, best_state, bad_epochs = float("inf"), None, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = generator.permutation(len(train_target))
        epoch_losses, epoch_loss_weights = [], []
        for start in range(0, len(order), BATCH_SIZE):
            indices = torch.as_tensor(order[start:start + BATCH_SIZE], dtype=torch.long)
            mask = mask_tensor[indices]
            valid = mask.any(dim=1)
            if not bool(valid.any()):
                continue
            prediction = model(*(x[indices] for x in tensors))
            errors = torch.where(mask, prediction - target_tensor[indices], 0.0)
            per_cell = errors.square().sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            batch_weights = weight_tensor[indices] * valid
            loss = weighted_batch_loss(per_cell, batch_weights, len(train_target))
            if not bool(torch.isfinite(loss)):
                raise ValueError("NONFINITE_TRAINING_LOSS")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            if not bool(torch.isfinite(norm)):
                raise ValueError("NONFINITE_GRADIENT")
            optimizer.step()
            updates += 1
            epoch_losses.append(float(loss.detach()))
            epoch_loss_weights.append(float(len(indices)))
        if not epoch_losses:
            raise ValueError("NO_VALID_TRAINING_BATCH")
        row = dict(epoch=epoch, optimizer_updates=updates,
                   fitting_loss=float(np.dot(epoch_losses, epoch_loss_weights) / len(train_target)))
        if has_validation:
            validation_prediction = _predict_torch(model, validation_tensors)
            score, _ = validation_mae(validation_prediction, validation_target, validation_mask, validation_groups)
            row["source_validation_mae_Ah"] = score
            if score < best_score:
                best_score, best_epoch = score, epoch
                best_state = copy.deepcopy(model.state_dict())
                bad_epochs = 0
                torch.save(dict(state_dict=best_state, family=family, information=information, seed=int(seed), epoch=epoch), directory / "MODEL.pt")
            else:
                bad_epochs += 1
        history.append(row)
        write_json(directory / "HISTORY.json", history)
        if has_validation and bad_epochs >= PATIENCE:
            break
    if has_validation:
        if best_state is None:
            raise ValueError("NO_SELECTED_SOURCE_CHECKPOINT")
        model.load_state_dict(best_state)
    else:
        best_epoch = int(fixed_epochs)
        torch.save(dict(state_dict=model.state_dict(), family=family, information=information, seed=int(seed), epoch=best_epoch), directory / "MODEL.pt")
    prediction_tensors = _tensor_inputs(predict_inputs, scaler, information)
    prediction = _predict_torch(model, prediction_tensors)
    restored = features.build_model(seed=int(seed), information=information)
    restored.load_state_dict(torch.load(directory / "MODEL.pt", map_location="cpu", weights_only=True)["state_dict"])
    replay = _predict_torch(restored, prediction_tensors)
    if not np.array_equal(prediction, replay):
        raise ValueError("CHECKPOINT_REPLAY_MISMATCH")
    return dict(optimizer_updates=updates, completed_epochs=len(history),
                best_epoch=int(best_epoch), parameter_count=parameter_count,
                initial_state_sha256=initial_sha, exact_checkpoint_replay=True,
                maximum_replay_difference=0.0), prediction

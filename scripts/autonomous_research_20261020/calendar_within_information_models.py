"""Fold-local H/HR information controls. No file/data reads except model save/load."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from scripts.autonomous_research_20261020 import calendar_baseline_models as native
from scripts.autonomous_research_20261020 import calendar_within_information_data as data

KINDS = ('POOLED_TREND', 'BLOCK_GP', 'RIDGE', 'MLP')
MLP_CONFIG = dict(hidden=[128, 64], activation='GELU', dropout=0., final_bias=False,
                  final_weight_initialization='zero', learning_rate=1e-3, weight_decay=1e-4,
                  batch_size=256, epochs=100, gradient_clip=1., cpu_threads=1,
                  validation_evaluations=0, selection='fixed_epoch100_last_weights_no_early_stopping')
RIDGE_LAMBDA = 1e-3


class ModelContractError(ValueError): pass


def require(value, message):
    if not value:
        raise ModelContractError(message)


@dataclass
class FittedModel:
    kind: str
    arm: str
    seed: int | None
    fold: int
    state: dict
    history: list = field(default_factory=list)
    consumption: dict = field(default_factory=dict)
    config: dict = field(default_factory=dict)


def _emit(callback, event, counts, **payload):
    if callback is not None:
        callback(dict(event=event, consumption=copy.deepcopy(counts), **payload))


def _hash_bytes(value):
    return hashlib.sha256(value).hexdigest()


def state_sha256(value):
    """Complete parameter identity, including names, shapes and dtypes."""
    state = value.state_dict() if isinstance(value, torch.nn.Module) else value
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode('utf-8') + b'\0')
        digest.update(str(tensor.dtype).encode('ascii') + b'\0')
        digest.update(json.dumps(list(tensor.shape)).encode('ascii') + b'\0')
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def scaler_sha256(scaler):
    return _hash_bytes(json.dumps(scaler.to_dict(), sort_keys=True, separators=(',', ':'),
                                  ensure_ascii=False, allow_nan=False).encode('utf-8'))


def build_mlp(static_dimension, seed, fold):
    require(isinstance(static_dimension, int) and static_dimension >= 40, 'FULL_H_HR_CONTEXT_DIMENSION_REQUIRED')
    return native.build_mlp(static_dimension, data.initialization_seed(seed, fold))


def initialization_info(scaler, seed, fold):
    model = build_mlp(scaler.static_dimension, seed, fold)
    return dict(logical_seed=seed, fold=fold, actual_initialization_seed=data.initialization_seed(seed, fold),
                actual_shuffle_seed=data.shuffle_seed(seed, fold), parameter_count=sum(p.numel() for p in model.parameters()),
                initial_state_sha256=state_sha256(model), static_dimension=scaler.static_dimension,
                input_dimension=scaler.static_dimension + 3)


def initialization_signature(kind, arm, seed, fold, scaler):
    """Structure/init only: no source, targets, fit or optimizer construction."""
    require(kind in KINDS and arm in ('H', 'HR'), 'REGISTERED_MODEL_AND_INFORMATION_ARM_REQUIRED')
    data.validate_fold(fold)
    require(fold == scaler.heldout_fold, 'INITIALIZATION_FOLD_SCALER_MISMATCH')
    require((kind == 'MLP' and seed in (42, 3407)) or (kind != 'MLP' and seed is None), 'FIXED_MODEL_SEED_CONTRACT')
    if kind == 'MLP':
        model = build_mlp(scaler.static_dimension, seed, fold)
        return dict(kind=kind, **initialization_info(scaler, seed, fold),
                    parameter_shapes={name: list(p.shape) for name, p in model.named_parameters()},
                    parameter_dtypes={name: str(p.dtype) for name, p in model.named_parameters()},
                    H_HR_share_complete_parameter_initialization=True)
    require(kind not in ('POOLED_TREND', 'BLOCK_GP') or arm == 'H', 'NATIVE_CONTROLS_HAVE_NO_RESPONSE_ARM')
    if kind == 'RIDGE':
        dimension = 3 * (scaler.static_dimension + 1)
        zero = np.zeros(dimension, dtype='<f8')
        return dict(kind=kind, fold=fold, parameter_count=dimension, parameter_shapes={'coefficients': [dimension]},
                    parameter_dtypes={'coefficients': 'float64'}, initial_state_sha256=_hash_bytes(zero.tobytes()),
                    initialization_role='reference_zero_coefficients_only_closed_form_has_no_optimizer_initialization',
                    ridge_lambda=RIDGE_LAMBDA, H_HR_share_complete_parameter_initialization=True)
    if kind == 'POOLED_TREND':
        dimension = 2 * (1 + len(scaler.condition_vocab))
        return dict(kind=kind, fold=fold, parameter_count=dimension, parameter_shapes={'coefficients': [dimension]},
                    initial_state_sha256=_hash_bytes(np.zeros(dimension, dtype='<f8').tobytes()),
                    initialization_role='native_closed_form_reference_only',
                    native_config=dict(global_ridge=1e-8, condition_ridge=1e-3))
    return dict(kind=kind, fold=fold, parameter_count=4, parameter_shapes={'log_hyperparameters': [4]},
                initial_state_sha256=_hash_bytes(np.log(np.asarray(native.GP_CONFIG['initial'], dtype='<f8')).tobytes()),
                initialization_role='native_four_hyperparameters_only_posterior_and_residual_scale_are_fit_data_dependent',
                native_config=copy.deepcopy(native.GP_CONFIG))


def ridge_design(prefix, h, scaler, arm, source):
    """[1,context] outer anchored three-age-basis difference, row-major flatten."""
    query = data.old.make_query(prefix, h, scaler.base)
    age = query.history_weeks[-1]
    difference = native.age_basis(age + query.weeks) - native.age_basis(age)
    context = np.concatenate(([1.], data.context(prefix, scaler, arm, source)))
    return (context[None, :, None] * difference[:, None, :]).reshape(len(query.h_days), -1)


def _training_rows(kind, arm, seed, fold, prefixes, targets, scaler, source):
    require(kind in KINDS and arm in ('H', 'HR'), 'REGISTERED_MODEL_AND_INFORMATION_ARM_REQUIRED')
    data.validate_fold(fold)
    if kind in ('POOLED_TREND', 'BLOCK_GP'):
        require(arm == 'H', 'NATIVE_CONTROLS_HAVE_NO_RESPONSE_ARM')
    require((kind == 'MLP' and seed in (42, 3407)) or (kind != 'MLP' and seed is None),
            'FIXED_MODEL_SEED_CONTRACT')
    expected = tuple(p.uid for p in data.fold_training_prefixes(source, fold))
    actual = tuple(p.uid for p in prefixes)
    require(actual == expected == tuple(scaler.fitted_uids) and scaler.heldout_fold == fold,
            'EXACT_NONHELD_FOLD_COMPLEMENT_AND_SCALER_REQUIRED')
    require(len(actual) == len(set(actual)) and set(targets) == set(actual),
            'EXACT_NONHELD_FOLD_TARGETS_ONLY')
    for prefix in prefixes:
        data.check_source_prefix(prefix, source)
    return native._legal_rows(prefixes, targets, expected_role='train')


def _common_config(kind, arm, seed, fold, scaler, prefixes):
    return dict(kind=kind, information_arm=arm, logical_seed=seed, heldout_fold=fold,
                training_prefixes=len(prefixes), training_uid_order_sha256=data.cohort_sha256(prefixes),
                fold_scaler_sha256=scaler_sha256(scaler), heldout_label_accesses=0,
                future_validation_or_heldout_checkpoint_selection=False)


def _gradient_snapshot(model, static_dimension, update):
    by_parameter = {}
    for name, parameter in model.named_parameters():
        gradient = parameter.grad
        by_parameter[name] = None if gradient is None else float(torch.linalg.vector_norm(gradient.detach()))
    first = model.layers[0].weight.grad
    response = None if first is None else float(torch.linalg.vector_norm(first[:, static_dimension-40:static_dimension-20]))
    masks = None if first is None else float(torch.linalg.vector_norm(first[:, static_dimension-20:static_dimension]))
    return dict(optimizer_update_before=update, parameter_gradient_l2=by_parameter,
                response_value_weight_gradient_l2=response, response_mask_weight_gradient_l2=masks,
                zero_upstream_gradients_at_zero_head_initialization_are_expected=True)


def _fit_ridge(rows, arm, scaler, source, callback):
    x = np.concatenate([ridge_design(p, h, scaler, arm, source) for p, h, _ in rows])
    residual = np.concatenate([y - p.q_ratio[-1] for p, _, y in rows])
    weight = native.row_weights(rows)
    require(x.dtype == np.float64 and np.isfinite(x).all(), 'FINITE_FLOAT64_RIDGE_DESIGN_REQUIRED')
    counts = dict(fit_attempts=1, fits_completed=0, linear_solve_attempts=0, linear_solves_completed=0,
                  optimizer_step_attempts=0, completed_updates=0, supervised_rows=len(residual))
    counts['linear_solve_attempts'] += 1
    _emit(callback, 'ridge_solve_before', counts)
    normal = x.T @ (weight[:, None] * x) / len(residual) + RIDGE_LAMBDA * np.eye(x.shape[1])
    rhs = x.T @ (weight * residual) / len(residual)
    coefficients = np.linalg.solve(normal, rhs)
    require(np.isfinite(coefficients).all(), 'FINITE_RIDGE_COEFFICIENTS_REQUIRED')
    counts.update(fits_completed=1, linear_solves_completed=1)
    _emit(callback, 'ridge_solve_after', counts)
    return dict(coefficients=coefficients), [], counts, dict(ridge_lambda=RIDGE_LAMBDA,
        objective='mean_condition_cell_record_weighted_squared_error_plus_lambda_all_coefficients_L2',
        design='row_major_outer_one_plus_context_by_three_anchored_age_basis', parameter_count=len(coefficients),
        static_dimension=scaler.static_dimension, solve_calls=1, dtype='float64')


def _fit_mlp(rows, arm, seed, fold, scaler, source, callback):
    torch.set_num_threads(1)
    info = initialization_info(scaler, seed, fold)
    model = build_mlp(scaler.static_dimension, seed, fold)
    require(state_sha256(model) == info['initial_state_sha256'], 'INITIALIZATION_IDENTITY_MISMATCH')
    x = torch.tensor(np.concatenate([data.query(p, h, scaler, arm, source) for p, h, _ in rows]), dtype=torch.float32)
    x0 = torch.tensor(np.concatenate([data.query(p, np.zeros(len(h), np.int64), scaler, arm, source) for p, h, _ in rows]), dtype=torch.float32)
    anchor = torch.tensor(np.concatenate([np.full(len(h), p.q_ratio[-1]) for p, h, _ in rows]), dtype=torch.float32)
    target = torch.tensor(np.concatenate([y for _, _, y in rows]), dtype=torch.float32)
    weights = torch.tensor(native.row_weights(rows), dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=MLP_CONFIG['learning_rate'], weight_decay=MLP_CONFIG['weight_decay'])
    order_rng = np.random.default_rng(data.shuffle_seed(seed, fold))
    counts = dict(fit_attempts=1, fits_completed=0, optimizer_step_attempts=0, completed_updates=0,
                  completed_epochs=0, supervised_rows=len(target), validation_evaluations=0,
                  heldout_label_accesses=0)
    history, gradients, last = [], [], None
    _emit(callback, 'neural_fit_start', counts, initialization=info)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(data.initialization_seed(seed, fold))
        for epoch in range(1, MLP_CONFIG['epochs'] + 1):
            model.train()
            order = order_rng.permutation(len(target)); loss_sum = 0.
            shuffle_hash = _hash_bytes(order.astype('<i8').tobytes())
            for offset in range(0, len(order), MLP_CONFIG['batch_size']):
                indices = torch.tensor(order[offset:offset + MLP_CONFIG['batch_size']], dtype=torch.long)
                optimizer.zero_grad(set_to_none=True)
                prediction = model(x[indices], x0[indices], anchor[indices])
                loss = (weights[indices] * (prediction - target[indices]).abs()).mean()
                require(bool(torch.isfinite(loss)), 'FINITE_NEURAL_L1_REQUIRED')
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), MLP_CONFIG['gradient_clip'])
                require(bool(torch.isfinite(norm)), 'FINITE_NEURAL_GRADIENT_REQUIRED')
                if counts['completed_updates'] < 3:
                    snapshot = _gradient_snapshot(model, scaler.static_dimension, counts['completed_updates'])
                    gradients.append(snapshot)
                    _emit(callback, 'gradient_path_observation', counts, gradient_snapshot=snapshot)
                counts['optimizer_step_attempts'] += 1
                _emit(callback, 'optimizer_step_before', counts, epoch=epoch)
                optimizer.step()
                counts['completed_updates'] += 1
                _emit(callback, 'optimizer_step_after', counts, epoch=epoch)
                loss_sum += float(loss.detach()) * len(indices)
            counts['completed_epochs'] = epoch
            last = dict(model_state=native._cpu_state(model), optimizer_state=copy.deepcopy(optimizer.state_dict()),
                        torch_rng_state=torch.get_rng_state().clone(), shuffle_rng_state=copy.deepcopy(order_rng.bit_generator.state),
                        epoch=epoch, model_state_sha256=state_sha256(model))
            row = dict(epoch=epoch, train_weighted_L1=loss_sum/len(target),
                       completed_updates=counts['completed_updates'], shuffle_order_sha256=shuffle_hash,
                       validation_evaluations=0)
            history.append(row)
            _emit(callback, 'epoch_checkpoint', counts, last_checkpoint=last, history_row=copy.deepcopy(row))
    counts['fits_completed'] = 1
    _emit(callback, 'neural_fit_complete', counts, last_epoch=100)
    return dict(last=last, initialization=info, early_gradient_observations=gradients), history, counts, dict(
        MLP_CONFIG, **info, loss='condition_cell_record_weighted_L1',
        prediction_dtype='float32_potential_difference_then_float64_anchor_at_inference')


def fit_model(kind, arm, seed, fold, train_prefixes, train_targets, scaler, source,
              mean_state=None, callback=None):
    rows = _training_rows(kind, arm, seed, fold, train_prefixes, train_targets, scaler, source)
    config = _common_config(kind, arm, seed, fold, scaler, train_prefixes)
    config['initialization_signature'] = initialization_signature(kind, arm, seed, fold, scaler)
    if kind in ('POOLED_TREND', 'BLOCK_GP'):
        mean = None
        if kind == 'BLOCK_GP':
            require(isinstance(mean_state, FittedModel) and mean_state.kind == 'POOLED_TREND'
                    and mean_state.arm == 'H' and mean_state.fold == fold
                    and mean_state.config['training_uid_order_sha256'] == config['training_uid_order_sha256']
                    and mean_state.config['fold_scaler_sha256'] == config['fold_scaler_sha256'],
                    'REUSE_SAME_FOLD_ALREADY_FITTED_NATIVE_MEAN_REQUIRED')
            mean = mean_state.state['native']

        def wrapped(payload):
            if callback is not None:
                callback(dict(payload, kind=kind, arm=arm, fold=fold))

        result = native.fit_shared(kind, None, train_prefixes, train_targets, scaler.base,
                                   mean_state=mean, progress_callback=wrapped)
        config.update(native_config=copy.deepcopy(result.config), native_algorithm_reused_without_changes=True)
        return FittedModel(kind, arm, seed, fold, dict(native=result), copy.deepcopy(result.history),
                           copy.deepcopy(result.consumption), config)
    require(mean_state is None, 'NON_NATIVE_MODELS_DO_NOT_USE_GP_MEAN_STATE')
    if kind == 'RIDGE':
        state, history, counts, detail = _fit_ridge(rows, arm, scaler, source, callback)
    else:
        state, history, counts, detail = _fit_mlp(rows, arm, seed, fold, scaler, source, callback)
    config.update(detail)
    return FittedModel(kind, arm, seed, fold, state, history, counts, config)


def predict_grid(fitted, heldprefixes, scaler, source, grid=None):
    require(isinstance(fitted, FittedModel), 'FITTED_INFORMATION_MODEL_REQUIRED')
    require(fitted.fold == scaler.heldout_fold and fitted.config['fold_scaler_sha256'] == scaler_sha256(scaler),
            'SAVED_MODEL_FOLD_SCALER_IDENTITY_REQUIRED')
    h = native._grid(grid)
    for prefix in heldprefixes:
        data.check_source_prefix(prefix, source)
    if fitted.kind in ('POOLED_TREND', 'BLOCK_GP'):
        return native.predict_grid(fitted.state['native'], heldprefixes, scaler.base, h)
    model = None
    if fitted.kind == 'MLP':
        model = build_mlp(scaler.static_dimension, fitted.seed, fitted.fold)
        model.load_state_dict(fitted.state['last']['model_state'], strict=True)
        require(state_sha256(model) == fitted.state['last']['model_state_sha256'], 'RESTORED_PARAMETER_HASH_CHANGED')
        model.eval()
    output = []
    for prefix in heldprefixes:
        anchor = float(prefix.q_ratio[-1])
        if fitted.kind == 'RIDGE':
            value = anchor + ridge_design(prefix, h, scaler, fitted.arm, source) @ fitted.state['coefficients']
        elif fitted.kind == 'MLP':
            value = np.empty(len(h), np.float64)
            with torch.no_grad():
                for offset in range(0, len(h), 512):
                    hs = h[offset:offset+512]
                    x = torch.tensor(data.query(prefix, hs, scaler, fitted.arm, source), dtype=torch.float32)
                    x0 = torch.tensor(data.query(prefix, np.zeros(len(hs), np.int64), scaler, fitted.arm, source), dtype=torch.float32)
                    value[offset:offset+len(hs)] = anchor + model.residual(x, x0).numpy().astype(np.float64)
        else:
            raise ModelContractError('UNKNOWN_SAVED_MODEL_KIND')
        value = np.asarray(value, np.float64)
        value[h == 0] = anchor
        require(value.shape == (len(h),) and np.isfinite(value).all(), 'FINITE_FIXED_GRID_PREDICTION_REQUIRED')
        output.append(value)
    return np.stack(output) if output else np.empty((0, len(h)), np.float64)


def save_model(fitted, directory, scaler_sha256=None):
    require(isinstance(fitted, FittedModel), 'FITTED_INFORMATION_MODEL_REQUIRED')
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    name = 'MODEL.pt' if fitted.kind == 'MLP' else 'MODEL.joblib'
    path, manifest_path = directory / name, directory / 'MODEL_MANIFEST.json'
    require(not path.exists() and not manifest_path.exists(), 'SAVED_MODEL_EXISTS_NO_OVERWRITE')
    if fitted.kind == 'MLP':
        torch.save(fitted, path)
    else:
        joblib.dump(fitted, path)
    manifest = dict(schema='CALENDAR_WITHIN_INFORMATION_MODEL_V1', kind=fitted.kind, arm=fitted.arm,
                    seed=fitted.seed, fold=fitted.fold, model_file=name, model_sha256=native._sha(path),
                    scaler_sha256=scaler_sha256, config=fitted.config, consumption=fitted.consumption)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False)+'\n',
                             encoding='utf-8', newline='\n')
    return manifest


def load_model(directory):
    directory = Path(directory); manifest = json.loads((directory / 'MODEL_MANIFEST.json').read_bytes())
    name = 'MODEL.pt' if manifest['kind'] == 'MLP' else 'MODEL.joblib'
    require(manifest.get('schema') == 'CALENDAR_WITHIN_INFORMATION_MODEL_V1' and manifest['model_file'] == name
            and native._sha(directory / name) == manifest['model_sha256'], 'SAVED_MODEL_BYTES_OR_SCHEMA_CHANGED')
    fitted = torch.load(directory / name, map_location='cpu', weights_only=False) if name.endswith('.pt') else joblib.load(directory / name)
    require(isinstance(fitted, FittedModel) and all(getattr(fitted, key) == manifest[key] for key in ('kind', 'arm', 'seed', 'fold', 'config', 'consumption')),
            'SAVED_MODEL_MANIFEST_IDENTITY_CHANGED')
    return fitted

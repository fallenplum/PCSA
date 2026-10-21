"""Fixed calendar baselines. All fits receive legal in-memory products from caller.

This is baseline qualification, not a loss/capacity matched mechanism ablation.
No source/validation/test file is opened here. save/load only handle model artifacts.
The POWER profile optimizer and anchored objective differ from the paper's fit.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import copy
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import differential_evolution, minimize
from sklearn.ensemble import ExtraTreesRegressor
import torch
from torch import nn

from scripts.autonomous_research_20261020 import calendar_baseline_data as data

LOCAL_ARMS = ('HOLD', 'LINEAR', 'SQRT', 'POWER')
SHARED_ARMS = ('POOLED_TREND', 'BLOCK_GP', 'ET', 'MLP')
GRID_DAYS = np.arange(7306, dtype=np.int64)
MLP_CONFIG = dict(hidden=[128, 64], learning_rate=1e-3, weight_decay=1e-4,
                  batch_size=256, max_epochs=100, patience=10, gradient_clip=1.)
POWER_CONFIG = dict(seed=2024, popsize=15, maxiter=200, tol=1e-8, atol=1e-12,
                    polish=False, workers=1)
GP_CONFIG = dict(maxiter=25, max_evaluations=60, fixed_jitter_relative=1e-10,
                 initial=[1., 1., 1., .1], bounds=[[.05, 10.], [.1, 10.], [.1, 10.], [.001, 2.]])


class ModelContractError(ValueError): pass


@dataclass
class FittedModel:
    arm: str
    seed: int | None
    state: dict
    history: list = field(default_factory=list)
    consumption: dict = field(default_factory=dict)
    config: dict = field(default_factory=dict)


def _emit(callback, event, consumption, **extra):
    if callback is not None:
        callback(dict(event=event, consumption=copy.deepcopy(consumption), **extra))


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''): digest.update(chunk)
    return digest.hexdigest()


def _grid(grid):
    h = np.asarray(GRID_DAYS if grid is None else grid, np.float64).reshape(-1)
    if not np.isfinite(h).all() or np.any(h != np.rint(h)) or np.any(h < 0) or np.any(h > 7305):
        raise ModelContractError('FIXED_INTEGER_DAY_QUERY_REQUIRED')
    return h.astype(np.int64)


def weighted_median(values, weights):
    """Deterministic lower weighted median; weights must be nonnegative."""
    values, weights = np.asarray(values, np.float64), np.asarray(weights, np.float64)
    if values.shape != weights.shape or not np.isfinite(values).all() or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ModelContractError('INVALID_WEIGHTED_MEDIAN')
    keep = weights > 0
    if not keep.any(): return 0.
    values, weights = values[keep], weights[keep]
    order = np.argsort(values, kind='stable'); values, weights = values[order], weights[order]
    return float(values[np.searchsorted(np.cumsum(weights), weights.sum() / 2., side='left')])


def _slope(x, y):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    keep = x != 0
    return weighted_median(y[keep] / x[keep], np.abs(x[keep])) if keep.any() else 0.


def power_profile(exponent, history_weeks, history_q):
    """Profile percentage coefficient a in [0,1000] for anchored L1 loss."""
    b = float(exponent); t, q = np.asarray(history_weeks, np.float64), np.asarray(history_q, np.float64)
    if not 0 <= b <= 10 or t.shape != (4,) or q.shape != (4,) or t[-1] <= 0:
        raise ModelContractError('INVALID_POWER_PROFILE')
    if b == 0: return 0., float(np.mean(np.abs(q - q[-1])))
    # Stable t4**b - tk**b, with the t0=0 endpoint handled explicitly.
    x = np.full(4, t[-1] ** b)
    positive = t > 0
    x[positive] *= -np.expm1(b * np.log(t[positive] / t[-1]))
    a = float(np.clip(_slope(x, 100. * (q - q[-1])), 0., 1000.))
    loss = float(np.mean(np.abs(q[-1] + (a / 100.) * x - q)))
    return a, loss


def fit_local(arm, prefix, progress_callback=None):
    if arm not in LOCAL_ARMS: raise ModelContractError('UNKNOWN_LOCAL_ARM')
    data.validate_prefix(prefix)
    t, q = prefix.elapsed_days / 7., prefix.q_ratio
    counts = dict(fit_attempts=int(arm != 'HOLD'), fits_completed=0, optimizer_step_attempts=0,
                  completed_updates=0, function_evaluations=0)
    _emit(progress_callback, 'local_start', counts, arm=arm)
    state, config = {}, dict(time_unit='weeks', objective='anchored_prefix_MAE', final_anchor='fourth_ratio')
    if arm in ('LINEAR', 'SQRT'):
        basis = t if arm == 'LINEAR' else np.sqrt(t)
        state['slope'] = _slope(basis - basis[-1], q - q[-1]); counts['fits_completed'] = 1
    elif arm == 'POWER':
        def objective(candidate):
            counts['function_evaluations'] += 1
            value = power_profile(candidate[0], t, q)[1]
            _emit(progress_callback, 'local_power_evaluation', counts)
            return value
        result = differential_evolution(objective, [(0., 10.)], **POWER_CONFIG)
        b = float(result.x[0]); a, loss = power_profile(b, t, q)
        if not np.isfinite([a, b, loss]).all(): raise ModelContractError('NONFINITE_POWER_FIT')
        state = dict(coefficient_percent=a, exponent=b)
        counts.update(fits_completed=1, differential_evolution_nfev=int(result.nfev), iterations=int(result.nit),
                      converged=bool(result.success), budget_limit_finite_result=not bool(result.success))
        config.update(POWER_CONFIG, coefficient_percent_bounds=[0., 1000.], exponent_bounds=[0., 10.],
                      optimizer='one_dimensional_DE_profiled_L1_coefficient', paper_optimizer_reproduced=False)
    _emit(progress_callback, 'local_complete', counts, arm=arm)
    return FittedModel(arm, None, state, consumption=counts, config=config)


def age_basis(age_weeks):
    value = np.asarray(age_weeks, np.float64) / 52.
    if not np.isfinite(value).all() or np.any(value < 0): raise ModelContractError('INVALID_CALENDAR_AGE')
    return np.stack([value, np.sqrt(value), np.log1p(value)], axis=-1)


def query_matrix(prefix, h_days, preprocessor):
    query = data.make_query(prefix, h_days, preprocessor)
    basis = age_basis(query.history_weeks[-1] + query.weeks)
    static = np.broadcast_to(query.static, (len(query.h_days), len(query.static)))
    return np.concatenate([static, basis], axis=1)


def _legal_rows(prefixes, targets, expected_role, selection=False):
    if not prefixes or any(p.role != expected_role for p in prefixes) or len({p.uid for p in prefixes}) != len(prefixes):
        raise ModelContractError('EXPLICIT_FIT_OR_SELECTION_ROLE_REQUIRED')
    if set(targets) != {p.uid for p in prefixes}: raise ModelContractError('TARGET_PREFIX_COHORT_MISMATCH')
    accepted = 'source_validation_checkpoint_selection' if selection else 'source_supervised_fitting'
    rows = []
    for prefix in prefixes:
        data.validate_prefix(prefix); target = targets[prefix.uid]
        if target.uid != prefix.uid or target.purpose != accepted: raise ModelContractError('TARGET_PURPOSE_OR_ID_MISMATCH')
        h, y, mask = np.asarray(target.indices), np.asarray(target.ratio), np.asarray(target.mask)
        if h.shape != y.shape or h.shape != mask.shape or mask.dtype != np.bool_: raise ModelContractError('TARGET_SHAPE_OR_MASK')
        hs, ys = h[mask], y[mask]
        if not np.isfinite(ys).all() or np.any(ys <= 0) or np.any(hs <= 0) or np.any(hs > 7305) or np.any(hs != np.rint(hs)):
            raise ModelContractError('INVALID_SUPPORTED_CALENDAR_TARGET')
        if len(hs): rows.append((prefix, hs.astype(np.int64), ys.astype(np.float64)))
    if not rows: raise ModelContractError('NO_LEGAL_SUPERVISED_TARGETS')
    return rows


def row_weights(rows):
    """condition -> cell -> provided records; mean training row weight is one."""
    groups = {}
    for p, h, _ in rows: groups.setdefault(p.condition, []).append(p.uid)
    n = sum(len(h) for _, h, _ in rows); out = []
    for p, h, _ in rows:
        out.append(np.full(len(h), n / (len(groups) * len(groups[p.condition]) * len(h))))
    return np.concatenate(out)


def condition_macro_mae(predictions, rows):
    by_group = {}
    for prediction, (prefix, _, y) in zip(predictions, rows):
        prediction = np.asarray(prediction, np.float64)
        if prediction.shape != y.shape or not np.isfinite(prediction).all(): raise ModelContractError('INVALID_VALIDATION_PREDICTIONS')
        by_group.setdefault(prefix.condition, []).append(float(np.mean(np.abs(prediction - y))))
    return float(np.mean([np.mean(v) for v in by_group.values()]))


def _pooled_design(prefix, h, conditions):
    age = prefix.elapsed_days[-1] / 7.
    b = age_basis(age + np.asarray(h, np.float64) / 7.)[:, [1, 0]] - age_basis(age)[[1, 0]]
    x = np.zeros((len(b), 2 * (1 + len(conditions))), np.float64); x[:, :2] = b
    if prefix.condition in conditions:
        k = conditions.index(prefix.condition); x[:, 2 + 2 * k:4 + 2 * k] = b
    return x


class PotentialMLP(nn.Module):
    def __init__(self, static_dimension):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(static_dimension + 3, 128), nn.GELU(),
                                    nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1, bias=False))
        nn.init.zeros_(self.layers[-1].weight)

    def forward(self, query, anchor_query, anchor):
        return anchor + self.residual(query, anchor_query)

    def residual(self, query, anchor_query):
        return self.layers(query).squeeze(-1) - self.layers(anchor_query).squeeze(-1)


def build_mlp(static_dimension, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed)); return PotentialMLP(static_dimension)


def _cpu_state(model): return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _mlp_predictions(model, rows, preprocessor):
    out = []; model.eval()
    with torch.no_grad():
        for prefix, h, _ in rows:
            x = torch.tensor(query_matrix(prefix, h, preprocessor), dtype=torch.float32)
            zero = torch.tensor(query_matrix(prefix, np.zeros(len(h), np.int64), preprocessor), dtype=torch.float32)
            out.append(float(prefix.q_ratio[-1]) + model.residual(x, zero).numpy().astype(np.float64))
    return out


def _fit_mlp(seed, rows, preprocessor, validation, callback):
    if seed not in (42, 3407): raise ModelContractError('FIXED_NEURAL_SEEDS_REQUIRED')
    model = build_mlp(preprocessor.dimension, seed)
    x = torch.tensor(np.concatenate([query_matrix(p, h, preprocessor) for p, h, _ in rows]), dtype=torch.float32)
    x0 = torch.tensor(np.concatenate([query_matrix(p, np.zeros(len(h), np.int64), preprocessor) for p, h, _ in rows]), dtype=torch.float32)
    anchor = torch.tensor(np.concatenate([np.full(len(h), p.q_ratio[-1]) for p, h, _ in rows]), dtype=torch.float32)
    y = torch.tensor(np.concatenate([y for _, _, y in rows]), dtype=torch.float32)
    weight = torch.tensor(row_weights(rows), dtype=torch.float32)
    if validation is None: raise ModelContractError('FIXED_SOURCE_VALIDATION_CHECKPOINT_SELECTION_REQUIRED')
    valrows = _legal_rows(*validation, expected_role='val', selection=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=MLP_CONFIG['learning_rate'], weight_decay=MLP_CONFIG['weight_decay'])
    order_rng = np.random.default_rng(seed)
    counts = dict(fit_attempts=1, fits_completed=0, optimizer_step_attempts=0, completed_updates=0,
                  completed_epochs=0, source_validation_evaluations=0, supervised_rows=len(y))
    history = []; best = None; best_metric = float('inf'); best_epoch = 0; last = None
    _emit(callback, 'shared_fit_start', counts, arm='MLP', seed=seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for epoch in range(1, MLP_CONFIG['max_epochs'] + 1):
            model.train(); order = order_rng.permutation(len(y)); loss_sum = 0.
            for offset in range(0, len(order), MLP_CONFIG['batch_size']):
                idx = torch.tensor(order[offset:offset + MLP_CONFIG['batch_size']], dtype=torch.long)
                optimizer.zero_grad(set_to_none=True)
                prediction = model(x[idx], x0[idx], anchor[idx])
                loss = (weight[idx] * (prediction - y[idx]).abs()).mean()
                if not torch.isfinite(loss): raise ModelContractError('NONFINITE_MLP_LOSS')
                loss.backward(); norm = torch.nn.utils.clip_grad_norm_(model.parameters(), MLP_CONFIG['gradient_clip'])
                if not torch.isfinite(norm): raise ModelContractError('NONFINITE_MLP_GRADIENT')
                counts['optimizer_step_attempts'] += 1
                _emit(callback, 'optimizer_step_before', counts, epoch=epoch)
                optimizer.step(); counts['completed_updates'] += 1
                _emit(callback, 'optimizer_step_after', counts, epoch=epoch)
                loss_sum += float(loss.detach()) * len(idx)
            metric = condition_macro_mae(_mlp_predictions(model, valrows, preprocessor), valrows)
            counts['source_validation_evaluations'] += 1; counts['completed_epochs'] = epoch
            selected = metric < best_metric
            last = dict(model_state=_cpu_state(model), optimizer_state=copy.deepcopy(optimizer.state_dict()),
                        torch_rng_state=torch.get_rng_state().clone(), numpy_order_rng=copy.deepcopy(order_rng.bit_generator.state), epoch=epoch)
            if selected: best_metric = metric; best_epoch = epoch; best = copy.deepcopy(last)
            row = dict(epoch=epoch, train_weighted_mae_ratio=loss_sum / len(y),
                       source_validation_condition_macro_mae=metric, selected=selected,
                       optimizer_updates=counts['completed_updates'],
                       shuffle_order_sha256=hashlib.sha256(order.astype('<i8').tobytes()).hexdigest())
            history.append(row)
            _emit(callback, 'epoch_checkpoint', counts, epoch=epoch, selected=selected,
                  selected_checkpoint=best, last_checkpoint=last, history_row=copy.deepcopy(row))
            if epoch - best_epoch >= MLP_CONFIG['patience']: break
    counts.update(fits_completed=1, selected_epoch=best_epoch)
    config = dict(MLP_CONFIG, static_dimension=preprocessor.dimension, input_dimension=preprocessor.dimension + 3,
                  parameter_count=sum(p.numel() for p in model.parameters()), loss='condition_cell_record_weighted_L1',
                  prediction_dtype='potential_difference_float32_then_anchor_float64', selection='source_validation_condition_macro_MAE_strict_earlier_tie')
    state = dict(selected=best, last=last)
    _emit(callback, 'shared_fit_complete', counts, arm='MLP', seed=seed)
    return FittedModel('MLP', seed, state, history, counts, config)


def _matern(u, v, length):
    distance = np.sqrt(3.) * np.abs(np.asarray(u)[:, None] - np.asarray(v)[None, :]) / length
    exponential = np.exp(-distance)
    return (1. + distance) * exponential, distance * distance * exponential


def anchored_time_kernel(age1, h1, age2, h2, length, derivative=False):
    """Matern3/2 covariance of f(age+h)-f(age); h in weeks."""
    age1, age2, h1, h2 = map(lambda a: np.asarray(a, np.float64).reshape(-1), (age1, age2, h1, h2))
    u1, u2 = np.log1p((age1 + h1) / 52.), np.log1p((age2 + h2) / 52.)
    a1, a2 = np.log1p(age1 / 52.), np.log1p(age2 / 52.)
    k11, d11 = _matern(u1, u2, length); k01, d01 = _matern(a1, u2, length)
    k10, d10 = _matern(u1, a2, length); k00, d00 = _matern(a1, a2, length)
    out = k11 - k01 - k10 + k00; grad = d11 - d01 - d10 + d00
    # Algebraic zero rows/columns, rather than numeric cancellation at h=0.
    out[h1 == 0, :] = 0.; out[:, h2 == 0] = 0.
    grad[h1 == 0, :] = 0.; grad[:, h2 == 0] = 0.
    return (out, grad) if derivative else out


def _prefix_kernel(z1, z2, length):
    distance2 = np.sum((z1[:, None, :] - z2[None, :, :]) ** 2, axis=-1) / (length * length)
    k = np.exp(-.5 * distance2)
    return k, k * distance2


def _gp_signal(block1, block2, theta, scale, gradients=False):
    lt, lp, sf, _ = np.exp(theta)
    time, dt = anchored_time_kernel(block1['age'], block1['h'], block2['age'], block2['h'], lt, derivative=True)
    prefix, dp = _prefix_kernel(block1['z'], block2['z'], lp)
    amplitude2 = (sf * scale) ** 2
    signal = amplitude2 * prefix * time
    if gradients: return signal, [amplitude2 * prefix * dt, amplitude2 * dp * time, 2. * signal]
    return signal


def gp_optimizer_budget_status(result):
    """Pure status guard: only status1 is an allowed finite budget stop."""
    if result is None or bool(result.success): return False
    if int(result.status) == 1: return True
    raise ModelContractError('GP_OPTIMIZER_FAILED_OUTSIDE_FIXED_BUDGET')


def _fit_gp(rows, preprocessor, mean_state, callback):
    if not isinstance(mean_state, FittedModel) or mean_state.arm != 'POOLED_TREND':
        raise ModelContractError('REUSE_ALREADY_FITTED_POOLED_MEAN_REQUIRED')
    weights = row_weights(rows); groups = {}; start = 0; residuals = []
    for p, h, y in rows:
        mean = predict_grid(mean_state, [p], preprocessor, h)[0]
        z = data.transform_prefix(p, preprocessor)[:8]
        block = groups.setdefault(p.condition, dict(z=[], age=[], h=[], y=[], weight=[]))
        block['z'].append(np.broadcast_to(z, (len(h), 8)).copy())
        block['age'].append(np.full(len(h), p.elapsed_days[-1] / 7.)); block['h'].append(h / 7.)
        block['y'].append(y - mean); residuals.extend(y - mean)
        block['weight'].append(weights[start:start + len(h)]); start += len(h)
    for block in groups.values():
        for key in block: block[key] = np.concatenate(block[key])
    scale = max(float(np.sqrt(np.mean(np.square(residuals)))), 1e-6)
    counts = dict(fit_attempts=1, fits_completed=0, optimizer_step_attempts=0, completed_updates=0,
                  nll_evaluation_attempts=0, nll_evaluations=0, cholesky_factorizations=0,
                  completed_iterations=0, posterior_blocks=0, registered_supervised_blocks=len(groups))
    history = []; best = [float('inf'), None]
    _emit(callback, 'shared_fit_start', counts, arm='BLOCK_GP')
    class EvaluationBudgetReached(Exception): pass
    def objective(theta):
        counts['nll_evaluation_attempts'] += 1
        if counts['nll_evaluations'] >= GP_CONFIG['max_evaluations']: raise EvaluationBudgetReached()
        _emit(callback, 'gp_nll_before', counts)
        value = 0.; gradient = np.zeros(4)
        for block in groups.values():
            signal, derivatives = _gp_signal(block, block, theta, scale, gradients=True)
            noise = (np.exp(theta[3]) * scale) ** 2 / block['weight']
            k = signal + np.diag(noise + GP_CONFIG['fixed_jitter_relative'] * scale * scale)
            counts['cholesky_factorizations'] += 1
            _emit(callback, 'gp_cholesky_before', counts)
            factor = cho_factor(k, lower=True, check_finite=True)
            alpha = cho_solve(factor, block['y']); inverse = cho_solve(factor, np.eye(len(k)))
            value += .5 * (block['y'] @ alpha) + np.log(np.diag(factor[0])).sum() + .5 * len(k) * np.log(2 * np.pi)
            risk = inverse - np.outer(alpha, alpha)
            for j, derivative in enumerate(derivatives): gradient[j] += .5 * np.sum(risk * derivative)
            gradient[3] += np.sum(np.diag(risk) * noise)
        if not np.isfinite(value) or not np.isfinite(gradient).all(): raise ModelContractError('NONFINITE_GP_MARGINAL_LIKELIHOOD')
        counts['nll_evaluations'] += 1
        if value < best[0]: best[:] = [float(value), np.asarray(theta).copy()]
        history.append(dict(evaluation=counts['nll_evaluations'], nll=float(value), log_parameters=np.asarray(theta).tolist()))
        _emit(callback, 'gp_nll_after', counts, nll=float(value), parameters=np.exp(theta).tolist())
        return float(value), gradient
    def iteration(_):
        counts['completed_iterations'] += 1; _emit(callback, 'gp_iteration', counts)
    result = None; budget_reached = False
    try:
        result = minimize(objective, np.log(GP_CONFIG['initial']), jac=True, method='L-BFGS-B',
                          bounds=np.log(GP_CONFIG['bounds']), callback=iteration,
                          options=dict(maxiter=GP_CONFIG['maxiter'], maxfun=GP_CONFIG['max_evaluations']))
    except EvaluationBudgetReached: budget_reached = True
    try: result_budget_limit = gp_optimizer_budget_status(result)
    except ModelContractError:
        _emit(callback, 'gp_optimizer_failed', counts, optimizer_status=int(result.status),
              optimizer_message=str(result.message))
        raise
    if best[1] is None: raise ModelContractError('NO_FINITE_GP_ESTIMATE')
    theta = best[1]; saved = {}
    for condition, block in groups.items():
        signal = _gp_signal(block, block, theta, scale)
        noise = (np.exp(theta[3]) * scale) ** 2 / block['weight']
        counts['cholesky_factorizations'] += 1
        _emit(callback, 'gp_posterior_cholesky_before', counts)
        factor = cho_factor(signal + np.diag(noise + GP_CONFIG['fixed_jitter_relative'] * scale * scale), lower=True)
        saved[condition] = dict(block, alpha=cho_solve(factor, block['y']), cholesky_lower=np.tril(factor[0]))
        counts['posterior_blocks'] += 1
        _emit(callback, 'gp_posterior_block', counts)
    counts.update(fits_completed=1, converged=bool(result is not None and result.success),
                  budget_limit_finite_result=budget_reached or result_budget_limit)
    state = dict(mean_state=mean_state, blocks=saved, log_parameters=theta, residual_scale=scale)
    config = dict(GP_CONFIG, kernel='same_condition_RBF_prefix_times_anchored_Matern32_log_calendar_age',
                  posterior_mean_only=True, mean_fits_reused=1, prior_for_unseen_condition='pooled_mean_zero_residual',
                  selected_nll=best[0], optimizer_message=str(result.message) if result is not None else 'FIXED_EVALUATION_BUDGET')
    _emit(callback, 'shared_fit_complete', counts, arm='BLOCK_GP')
    return FittedModel('BLOCK_GP', None, state, history, counts, config)


def fit_shared(arm, seed, train_prefixes, train_targets, preprocessor, validation=None, mean_state=None, progress_callback=None):
    if arm not in SHARED_ARMS: raise ModelContractError('UNKNOWN_SHARED_ARM')
    rows = _legal_rows(train_prefixes, train_targets, 'train')
    if preprocessor.fitted_prefixes != len(train_prefixes): raise ModelContractError('FULL_TRAIN_PREFIX_SCALER_REQUIRED')
    if arm == 'MLP': return _fit_mlp(seed, rows, preprocessor, validation, progress_callback)
    if arm == 'BLOCK_GP':
        if seed is not None: raise ModelContractError('DETERMINISTIC_GP_HAS_NO_SEED')
        return _fit_gp(rows, preprocessor, mean_state, progress_callback)
    counts = dict(fit_attempts=1, fits_completed=0, optimizer_step_attempts=0, completed_updates=0)
    _emit(progress_callback, 'shared_fit_start', counts, arm=arm, seed=seed)
    weight = row_weights(rows)
    if arm == 'POOLED_TREND':
        if seed is not None: raise ModelContractError('DETERMINISTIC_TREND_HAS_NO_SEED')
        conditions = tuple(sorted({p.condition for p in train_prefixes}))
        x = np.concatenate([_pooled_design(p, h, conditions) for p, h, _ in rows])
        y = np.concatenate([y - p.q_ratio[-1] for p, _, y in rows])
        penalty = np.full(x.shape[1], 1e-3); penalty[:2] = 1e-8
        coefficients = np.linalg.solve(x.T @ (weight[:, None] * x) + np.diag(penalty), x.T @ (weight * y))
        if not np.isfinite(coefficients).all(): raise ModelContractError('NONFINITE_POOLED_TREND')
        state = dict(coefficients=coefficients, conditions=conditions)
        config = dict(condition_ridge=1e-3, global_ridge=1e-8, basis='sqrt_and_linear_weeks_div52_anchored_difference',
                      loss='condition_cell_record_weighted_squared_error')
    else:
        if seed not in (42, 3407): raise ModelContractError('FIXED_TREE_SEEDS_REQUIRED')
        x = np.concatenate([query_matrix(p, h, preprocessor) for p, h, _ in rows]); y = np.concatenate([y for _, _, y in rows])
        estimator = ExtraTreesRegressor(n_estimators=300, max_features=1., min_samples_leaf=3,
                                       criterion='squared_error', n_jobs=1, random_state=seed)
        try: estimator.fit(x, y, sample_weight=weight)
        except Exception:
            counts['completed_trees_observable'] = len(estimator.estimators_) if hasattr(estimator, 'estimators_') else None
            _emit(progress_callback, 'shared_fit_failed', counts, arm=arm, seed=seed); raise
        counts['completed_trees_observable'] = len(estimator.estimators_)
        state = dict(estimator=estimator)
        config = dict(n_estimators=300, max_features=1., min_samples_leaf=3, criterion='squared_error', n_jobs=1,
                      fit_target='ordinary_future_ratio', prediction='q4_plus_g_query_minus_g_anchor',
                      final_anchored_loss_not_directly_optimized=True)
    counts['fits_completed'] = 1
    _emit(progress_callback, 'shared_fit_complete', counts, arm=arm, seed=seed)
    return FittedModel(arm, seed, state, consumption=counts, config=config)


def predict_grid(fitted, prefixes, preprocessor, grid=None):
    h = _grid(grid); output = []
    if not isinstance(fitted, FittedModel): raise ModelContractError('SAVED_FITTED_MODEL_REQUIRED')
    neural = None
    if fitted.arm == 'MLP':
        neural = build_mlp(fitted.config['static_dimension'], fitted.seed)
        neural.load_state_dict(fitted.state['selected']['model_state'], strict=True); neural.eval()
    for prefix in prefixes:
        data.validate_prefix(prefix); anchor = float(prefix.q_ratio[-1]); age = prefix.elapsed_days[-1] / 7.; weeks = h / 7.
        if fitted.arm == 'HOLD': value = np.full(len(h), anchor)
        elif fitted.arm in ('LINEAR', 'SQRT'):
            difference = weeks if fitted.arm == 'LINEAR' else np.sqrt(age + weeks) - np.sqrt(age)
            value = anchor + fitted.state['slope'] * difference
        elif fitted.arm == 'POWER':
            b, a = fitted.state['exponent'], fitted.state['coefficient_percent'] / 100.
            difference = np.zeros(len(h)) if b == 0 else age ** b * np.expm1(b * np.log1p(weeks / age))
            value = anchor - a * difference
        elif fitted.arm == 'POOLED_TREND':
            value = anchor + _pooled_design(prefix, h, fitted.state['conditions']) @ fitted.state['coefficients']
        elif fitted.arm == 'ET':
            estimator = fitted.state['estimator']; baseline = estimator.predict(query_matrix(prefix, [0], preprocessor))[0]
            value = anchor + (estimator.predict(query_matrix(prefix, h, preprocessor)) - baseline)
        elif fitted.arm == 'MLP':
            value = np.empty(len(h), np.float64)
            with torch.no_grad():
                for offset in range(0, len(h), 512):
                    hs = h[offset:offset + 512]
                    x = torch.tensor(query_matrix(prefix, hs, preprocessor), dtype=torch.float32)
                    x0 = torch.tensor(query_matrix(prefix, np.zeros(len(hs), np.int64), preprocessor), dtype=torch.float32)
                    value[offset:offset + len(hs)] = anchor + neural.residual(x, x0).numpy().astype(np.float64)
        elif fitted.arm == 'BLOCK_GP':
            value = predict_grid(fitted.state['mean_state'], [prefix], preprocessor, h)[0]
            block = fitted.state['blocks'].get(prefix.condition)
            if block is not None:
                z = data.transform_prefix(prefix, preprocessor)[:8]
                for offset in range(0, len(h), 256):
                    hs = h[offset:offset + 256]
                    query = dict(z=np.broadcast_to(z, (len(hs), 8)), age=np.full(len(hs), age), h=hs / 7.)
                    value[offset:offset + len(hs)] += _gp_signal(query, block, fitted.state['log_parameters'], fitted.state['residual_scale']) @ block['alpha']
        else: raise ModelContractError('UNKNOWN_SAVED_MODEL_ARM')
        value = np.asarray(value, np.float64)
        # Algebraic h0 identity, with no clipping or monotonic postprocessing.
        value[h == 0] = anchor
        if value.shape != (len(h),) or not np.isfinite(value).all(): raise ModelContractError('NONFINITE_OR_WRONG_SHAPE_PREDICTION')
        output.append(value)
    return np.stack(output) if output else np.empty((0, len(h)), np.float64)


def save_model(fitted, directory, scaler_sha256=None):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    model_name = 'MODEL.pt' if fitted.arm == 'MLP' else 'MODEL.joblib'; path = directory / model_name
    if path.exists() or (directory / 'MODEL_MANIFEST.json').exists(): raise ModelContractError('MODEL_ARTIFACT_ALREADY_EXISTS')
    if fitted.arm == 'MLP': torch.save(fitted, path)
    else: joblib.dump(fitted, path)
    manifest = dict(schema='CALENDAR_BASELINE_MODEL_V1', arm=fitted.arm, seed=fitted.seed,
                    model_file=model_name, model_sha256=_sha(path), scaler_sha256=scaler_sha256,
                    config=fitted.config, consumption=fitted.consumption, history=fitted.history)
    (directory / 'MODEL_MANIFEST.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')
    return manifest


def load_model(directory):
    directory = Path(directory); manifest = json.loads((directory / 'MODEL_MANIFEST.json').read_bytes())
    expected = 'MODEL.pt' if manifest['arm'] == 'MLP' else 'MODEL.joblib'
    if manifest.get('schema') != 'CALENDAR_BASELINE_MODEL_V1' or manifest['model_file'] != expected or _sha(directory / expected) != manifest['model_sha256']:
        raise ModelContractError('PERSISTED_MODEL_IDENTITY_CHANGED')
    fitted = torch.load(directory / expected, map_location='cpu', weights_only=False) if expected.endswith('.pt') else joblib.load(directory / expected)
    if not isinstance(fitted, FittedModel) or fitted.arm != manifest['arm'] or fitted.seed != manifest['seed'] or fitted.config != manifest['config'] or fitted.consumption != manifest['consumption']:
        raise ModelContractError('PERSISTED_MODEL_MANIFEST_MISMATCH')
    return fitted

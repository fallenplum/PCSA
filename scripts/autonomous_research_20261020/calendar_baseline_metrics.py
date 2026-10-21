"""Discrete diagnostic-point risks: cell, then nominal condition, then overall."""
from __future__ import annotations

from collections import defaultdict
import numpy as np


WINDOWS = {'full': (0, 7305), 'near': (0, 90), 'middle': (90, 365), 'long': (365, 1095), 'extended': (1095, 7305)}
RISK_FIELDS = ('mae', 'rmse', 'mse', 'mape', 'bias', 'level_mse', 'residual_mse', 'cross_mse', 'negative_prediction_fraction')


class MetricContractError(ValueError): pass


def cell_metrics(prefix, target, prediction_at_targets):
    """Prediction vector has the original target-row order, including masked rows."""
    h = np.asarray(target.indices); y = np.asarray(target.ratio, np.float64); valid = np.asarray(target.mask)
    pred = np.asarray(prediction_at_targets, np.float64)
    if target.uid != prefix.uid or h.ndim != 1 or y.shape != h.shape or valid.shape != h.shape or pred.shape != h.shape or valid.dtype != bool:
        raise MetricContractError('TARGET_PREDICTION_COHORT_SHAPE')
    if np.any(~np.isfinite(h[valid])) or np.any(h[valid] != np.rint(h[valid])) or np.any(h[valid] <= 0) or np.any(h[valid] > 7305):
        raise MetricContractError('SUPPORTED_FIXED_INTEGER_DAY_COORDINATES')
    if np.any(~np.isfinite(y[valid])) or np.any(y[valid] < 0) or np.any(~np.isfinite(pred[valid])):
        raise MetricContractError('SUPPORTED_ERROR_NOT_FINITE_OR_TARGET_NEGATIVE')
    full_error = pred[valid] - y[valid]
    full_bias = float(np.mean(full_error)) if len(full_error) else None
    out = {}
    for name, (low, high) in WINDOWS.items():
        keep = valid & (h > low) & (h <= high)
        row = dict(uid=prefix.uid, condition=tuple(prefix.condition), support=int(keep.sum()), mape_support=0,
                   distinct_h=int(len(np.unique(h[keep]))), full_support=int(valid.sum()),
                   **{key: None for key in RISK_FIELDS})
        if keep.any():
            e = pred[keep] - y[keep]; positive = y[keep] > 0
            mse = float(np.mean(e * e)); residual = e - full_bias
            row.update(mae=float(np.mean(np.abs(e))), mse=mse, rmse=float(np.sqrt(mse)), bias=float(np.mean(e)),
                       mape=float(100 * np.mean(np.abs(e[positive]) / y[keep][positive])) if positive.any() else None,
                       mape_support=int(positive.sum()), level_mse=float(full_bias ** 2),
                       residual_mse=float(np.mean(residual * residual)), cross_mse=float(2 * full_bias * np.mean(residual)),
                       negative_prediction_fraction=float(np.mean(pred[keep] < 0)))
        out[name] = row
    return out


def score_observations(prefixes, targets_by_uid, predictions_by_uid):
    """Supervised source/val coordinates may be computed directly by same query function."""
    uids = [p.uid for p in prefixes]
    if len(set(uids)) != len(uids) or set(targets_by_uid) != set(uids) or set(predictions_by_uid) != set(uids):
        raise MetricContractError('ALL_ELIGIBLE_PREFIXES_REQUIRED_INCLUDING_NO_LABELS')
    out = {window: [] for window in WINDOWS}
    for prefix in prefixes:
        records = cell_metrics(prefix, targets_by_uid[prefix.uid], predictions_by_uid[prefix.uid])
        for window in WINDOWS: out[window].append(records[window])
    return out


def score_grids(prefixes, targets_by_uid, grids_by_uid):
    """Exact fixed integer-day gather, never interpolation or synthetic truth."""
    if set(grids_by_uid) != {p.uid for p in prefixes}: raise MetricContractError('ALL_FIXED_GRIDS_REQUIRED')
    observed = {}
    for prefix in prefixes:
        grid = np.asarray(grids_by_uid[prefix.uid], np.float64)
        if grid.shape != (7306,): raise MetricContractError('FIXED_7306_POINT_GRID_REQUIRED')
        target = targets_by_uid[prefix.uid]; h, valid = np.asarray(target.indices), np.asarray(target.mask)
        if valid.dtype != bool or h.shape != valid.shape: raise MetricContractError('TARGET_COORDINATE_MASK_SHAPE')
        if np.any(h[valid] != np.rint(h[valid])) or np.any(h[valid] <= 0) or np.any(h[valid] > 7305):
            raise MetricContractError('EXACT_INTEGER_GRID_INDEX_REQUIRED')
        pred = np.full(len(h), np.nan)
        pred[valid] = grid[h[valid].astype(np.int64)]
        observed[prefix.uid] = pred
    return score_observations(prefixes, targets_by_uid, observed)


def mean_seed_risks(seed_records):
    """Average each same-cell risk; no prediction ensemble or independent seed cells."""
    if not seed_records or any(set(x) != set(WINDOWS) for x in seed_records): raise MetricContractError('SEED_WINDOW_SET')
    output = {key: [] for key in WINDOWS}
    for window in WINDOWS:
        maps = [{row['uid']: row for row in seed[window]} for seed in seed_records]
        uids = [r['uid'] for r in seed_records[0][window]]
        if len(set(uids)) != len(uids) or any(set(x) != set(uids) for x in maps): raise MetricContractError('SEED_CELL_SET')
        for uid in uids:
            rows = [items[uid] for items in maps]; row = dict(rows[0])
            if any(any(r[k] != row[k] for k in ('condition', 'support', 'mape_support', 'distinct_h', 'full_support')) for r in rows):
                raise MetricContractError('SEED_PAIRED_SUPPORT_MISMATCH')
            for risk in RISK_FIELDS:
                values = [r[risk] for r in rows]
                if any(v is None for v in values) and not all(v is None for v in values): raise MetricContractError('SEED_RISK_AVAILABILITY')
                row[risk] = None if values[0] is None else float(np.mean(values))
            output[window].append(row)
    return output


def _aggregate_cells(records):
    out = dict(registered_cells=len(records), supported_cells=sum(r['support'] > 0 for r in records),
               observation_points=sum(r['support'] for r in records), positive_target_points=sum(r['mape_support'] for r in records))
    for risk in RISK_FIELDS:
        values = [r[risk] for r in records if r[risk] is not None]
        out[risk] = float(np.mean(values)) if values else None
    return out


def aggregate_condition_equal(records, condition_aliases=None):
    groups = defaultdict(list)
    for row in records: groups[tuple(row['condition'])].append(row)
    ordered = sorted(groups)
    if condition_aliases is None:
        aliases = {condition: f'G{i:03d}' for i, condition in enumerate(ordered)}
    else:
        aliases = dict(condition_aliases)
        if not all(condition in aliases for condition in ordered) or len(set(aliases.values())) != len(aliases):
            raise MetricContractError('CANONICAL_CONDITION_ALIASES_MUST_COVER_UNIQUE_CONDITIONS')
        if any(not isinstance(alias, str) or not alias.startswith('G') or not alias[1:].isdigit() for alias in aliases.values()):
            raise MetricContractError('ANONYMOUS_REGISTERED_CONDITION_ALIAS_REQUIRED')
    by_condition = {aliases[condition]: _aggregate_cells(groups[condition]) for condition in ordered}
    overall = dict(registered_cells=len(records), supported_cells=sum(r['support'] > 0 for r in records),
                   registered_conditions=len(groups), supported_conditions=sum(x['supported_cells'] > 0 for x in by_condition.values()),
                   observation_points=sum(r['support'] for r in records), positive_target_points=sum(r['mape_support'] for r in records))
    metric_condition_counts = {}
    for risk in RISK_FIELDS:
        values = [x[risk] for x in by_condition.values() if x[risk] is not None]
        overall[risk] = float(np.mean(values)) if values else None
        metric_condition_counts[risk] = len(values)
    return dict(overall=overall, by_anonymous_condition=by_condition, metric_supported_conditions=metric_condition_counts,
                weighting='mean_within_cell_then_equal_cells_within_condition_then_equal_supported_conditions',
                rmse_definition='mean_cell_RMSE_through_same_condition_weights_not_sqrt_macro_MSE',
                decomposition='full_cell_bias_reused_in_windows_MSE_equals_level_plus_residual_plus_cross',
                no_label_cells_retained=True, estimand='provided_discrete_diagnostic_points_not_uniform_daily_truth')


def summaries(window_records, condition_aliases=None):
    if set(window_records) != set(WINDOWS): raise MetricContractError('FIXED_WINDOWS_REQUIRED')
    return {window: aggregate_condition_equal(records, condition_aliases) for window, records in window_records.items()}

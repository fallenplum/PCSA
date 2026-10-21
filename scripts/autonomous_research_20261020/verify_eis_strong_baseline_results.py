"""Independent saved-array audit. No production imports, model calls, or fits.

This checks arithmetic and the saved execution ledger, not a new checkpoint
forward, an independent reconstruction of raw labels, or physical causality.
Only NumPy and the Python standard library are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


WINDOWS = {'full': (0, 96), 'near': (0, 32), 'middle': (32, 64), 'far': (64, 96)}
FIELDS = ('mae', 'mse', 'bias', 'mape', 'level_mse', 'residual_mse')
ATOL, RTOL = 1e-10, 1e-9
RAW_KEYS = tuple(f'{family}_{arm}_S{seed}' for family in ('RIDGE', 'ET', 'MLP')
                 for arm in ('H', 'HEIS') for seed in ((42, 3407) if family == 'MLP' else (2024,)))
DIRECT_KEYS = ('persistence', 'prefix_OLS')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                          encoding='utf-8', newline='\n')


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Comparisons:
    """Retain values only in the private difference table."""
    def __init__(self):
        self.checked = 0
        self.failures = []
        self.max_abs_error = 0.0

    def compare(self, expected, actual, path='root'):
        if isinstance(expected, dict):
            if not isinstance(actual, dict) or set(expected) != set(actual):
                self.checked += 1
                self.failures.append(dict(path=path, reason='KEY_SET_OR_TYPE',
                                          expected_keys=sorted(expected),
                                          actual_keys=sorted(actual) if isinstance(actual, dict) else None))
                return
            for key in expected:
                self.compare(expected[key], actual[key], path + '.' + key)
        elif isinstance(expected, list):
            if not isinstance(actual, list) or len(expected) != len(actual):
                self.checked += 1
                self.failures.append(dict(path=path, reason='LENGTH_OR_TYPE'))
                return
            for index, (a, b) in enumerate(zip(expected, actual)):
                self.compare(a, b, f'{path}[{index}]')
        else:
            self.checked += 1
            if expected is None or isinstance(expected, (str, bool, int)):
                good = type(actual) is type(expected) and actual == expected
            else:
                good = isinstance(actual, (int, float)) and not isinstance(actual, bool)
                good = good and math.isfinite(actual) and math.isfinite(expected)
                if good:
                    absolute = abs(float(expected) - float(actual))
                    self.max_abs_error = max(self.max_abs_error, absolute)
                    good = bool(np.isclose(expected, actual, atol=ATOL, rtol=RTOL))
            if not good:
                self.failures.append(dict(path=path, reason='VALUE', expected=expected, actual=actual))


def cell_errors(prediction, target, support, window):
    """Compute from each selected error vector rather than saved metrics."""
    pred, truth, valid = np.asarray(prediction), np.asarray(target), np.asarray(support)
    require(pred.shape == truth.shape == valid.shape == (24, 96) and valid.dtype == bool,
            'ARRAY_SHAPE_OR_BOOLEAN_SUPPORT')
    require(np.isfinite(pred[valid]).all() and np.isfinite(truth[valid]).all()
            and (truth[valid] >= 0).all(), 'NONFINITE_OR_NEGATIVE_SUPPORTED_TARGET')
    start, stop = WINDOWS[window]
    rows = []
    for cell in range(24):
        selected = valid[cell, start:stop]
        observed = truth[cell, start:stop][selected]
        errors = pred[cell, start:stop][selected] - observed
        row = dict(cell=cell, support=int(errors.size), positive_target_support=int((observed > 0).sum()))
        if not errors.size:
            row.update({field: None for field in FIELDS})
        else:
            average = float(np.add.reduce(errors) / errors.size)
            squared = float(np.dot(errors, errors) / errors.size)
            centered = errors - average
            row.update(mae=float(np.add.reduce(np.abs(errors)) / errors.size), mse=squared,
                       bias=average, level_mse=average * average,
                       residual_mse=float(np.dot(centered, centered) / errors.size),
                       mape=float(np.average(np.abs(errors[observed > 0]) / observed[observed > 0]) * 100)
                       if (observed > 0).any() else None)
        rows.append(row)
    return rows


def merge_seed_risks(record_sets):
    require(len(record_sets) in (1, 2) and all(len(rows) == 24 for rows in record_sets), 'SEED_SET_SIZE')
    out = []
    for cell in range(24):
        rows = [records[cell] for records in record_sets]
        common = {key: rows[0][key] for key in ('cell', 'support', 'positive_target_support')}
        require(all(all(row[key] == value for key, value in common.items()) for row in rows),
                'SEED_TARGET_SUPPORT_DISAGREEMENT')
        for field in FIELDS:
            values = [row[field] for row in rows]
            require(all(v is None for v in values) or all(v is not None for v in values), 'SEED_RISK_UNDEFINED')
            common[field] = None if values[0] is None else float(sum(values) / len(values))
        out.append(common)
    return out


def summarize(rows):
    summary = dict(registered_cells=len(rows), supported_cells=sum(row['support'] > 0 for row in rows),
                   scored_points=sum(row['support'] for row in rows),
                   positive_target_points=sum(row['positive_target_support'] for row in rows))
    for field in FIELDS:
        values = [row[field] for row in rows if row[field] is not None]
        summary[field] = float(sum(values) / len(values)) if values else None
    summary['rmse'] = math.sqrt(summary['mse']) if summary['mse'] is not None else None
    return summary


def paired_uncertainty(control, candidate, channels):
    require(len(control) == len(candidate) == len(channels) == 24 and len(set(channels)) == 8,
            'PAIR_CHANNEL_COHORT')
    for index in range(24):
        a, b = control[index], candidate[index]
        require(a['cell'] == b['cell'] == index and a['support'] == b['support'], 'PAIR_SUPPORT_CHANGED')
    if any(row['support'] == 0 for row in control):
        return dict(status='INCONCLUSIVE_FIXED_CELL_SUPPORT', mae_reduction_mAh=None,
                    relative_mae_reduction=None, ci95_mAh=None, improved_cells=None,
                    unsupported_cells=sum(row['support'] == 0 for row in control), cells=24,
                    bootstrap_unit='channel_cluster', clusters=8)
    delta = np.array([a['mae'] - b['mae'] for a, b in zip(control, candidate)], dtype=float)
    group_means = []
    for name in sorted(set(channels)):
        members = [i for i, group in enumerate(channels) if group == name]
        require(len(members) == 3, 'CHANNEL_REPLICA_COUNT')
        group_means.append(float(np.add.reduce(delta[members]) / 3))
    indices = np.random.default_rng(2024).integers(low=0, high=8, size=(20_000, 8))
    draws = np.add.reduce(np.asarray(group_means)[indices], axis=1) / 8
    gain = float(np.add.reduce(delta) / 24)
    base = summarize(control)['mae']
    return dict(mae_reduction_mAh=gain, relative_mae_reduction=gain / base if base else None,
                ci95_mAh=np.quantile(draws, [.025, .975]).tolist(),
                improved_cells=int(np.count_nonzero(delta > 0)), worsened_cells=int(np.count_nonzero(delta < 0)),
                tied_cells=int(np.count_nonzero(delta == 0)), bootstrap_unit='channel_cluster', clusters=8,
                cells=24, bootstrap_replicates=20_000, seed=2024)


def retention_gate(risks, channels, rates):
    require(set(rates) == {'lt2', '2to3', 'ge3'}, 'ALL_RATE_STRATA_REQUIRED')
    pairs, conditions, strata = {}, {}, {}
    for window in ('full', 'far'):
        pair = paired_uncertainty(risks['ET_H'][window], risks['ET_HEIS'][window], channels)
        pairs[window] = pair
        defined = pair['ci95_mAh'] is not None
        conditions[window + '_cluster_CI_positive'] = pair['ci95_mAh'][0] > 0 if defined else None
        for family in ('Ridge', 'ET', 'MLP'):
            conditions[window + '_beats_' + family + '_H'] = (
                summarize(risks['ET_HEIS'][window])['mae'] < summarize(risks[family + '_H'][window])['mae']
                if defined else None)
    conditions['far_strict_majority'] = (pairs['far']['improved_cells'] >= 13
                                        if pairs['far']['improved_cells'] is not None else None)
    for name in ('lt2', '2to3', 'ge3'):
        a, b = rates[name]['control'], rates[name]['candidate']
        require(len(a) == len(b) == 24 and all(x['support'] == y['support'] for x, y in zip(a, b)),
                'RATE_PAIR_SUPPORT_CHANGED')
        indices = [i for i in range(24) if a[i]['support'] > 0]
        count_groups = len(set(channels[i] for i in indices))
        sufficient = len(indices) >= 8 and count_groups >= 4
        value = float(sum(a[i]['mae'] - b[i]['mae'] for i in indices) / len(indices)) if indices else None
        strata[name] = dict(cells=len(indices), channels=count_groups,
                            scored_points=sum(a[i]['support'] for i in indices),
                            adequate=sufficient, mae_reduction_mAh=value)
        conditions['rate_' + name + '_nonnegative'] = value >= 0 if sufficient else None
    if False in conditions.values():
        status = 'STOP_EIS_QUALIFICATION'
    elif None in conditions.values():
        status = 'INCONCLUSIVE_FIXED_SUPPORT'
    else:
        status = 'RETAIN_CONDITIONAL_INFORMATION_CANDIDATE'
    return dict(status=status, checks=conditions, primary_pairs=pairs, rate_strata=strata,
                interpretation='source_development_conditional_risk_only_no_novelty_or_causality')


def direct_forecasts(product):
    capacities, mask = np.asarray(product['prefix_q']), np.asarray(product['prefix_q_mask'])
    require(capacities.shape == mask.shape == (24, 21) and mask.dtype == bool, 'PREFIX_SHAPE')
    carry, lines = [], []
    query_cycles = np.arange(21, 117, dtype=float)
    for cell in range(24):
        seen = np.nonzero(mask[cell])[0]
        require(len(seen) > 0, 'NO_PREFIX_ANCHOR')
        last = int(seen[-1]); value = capacities[cell, last]
        ordinary = seen[seen > 0]
        x, y = ordinary.astype(float), capacities[cell, ordinary]
        if len(x) > 1:
            centered_x = x - np.average(x)
            slope = float(np.dot(centered_x, y - np.average(y)) / np.dot(centered_x, centered_x))
        else:
            slope = 0.0
        carry.append(np.repeat(value, 96))
        lines.append(value + (query_cycles - last) * slope)
    return dict(persistence=np.asarray(carry), prefix_OLS=np.asarray(lines))


def reconstruct(product, pack, metadata, folds):
    """Independent expected public fields and private per-cell risks."""
    require(len(metadata) == 24 and [row['index'] for row in metadata] == list(range(24)), 'METADATA_COHORT')
    channels = [row['channel'] for row in metadata]
    require(len(set(channels)) == 8 and all(channels.count(c) == 3 for c in set(channels)), 'CHANNEL_COHORT')
    require(np.asarray(folds).shape == (24,) and set(np.asarray(folds).tolist()) == {0, 1, 2}, 'FOLD_SHAPE')
    for fold in range(3):
        ids = np.flatnonzero(folds == fold)
        require(len(ids) == 8 and len(set(channels[i] for i in ids)) == 8, 'FOLD_CHANNEL_BALANCE')
    registered_split = np.full(24, -1, dtype=int)
    generator = np.random.default_rng(2024)
    for channel in sorted(set(channels)):
        positions = np.array([i for i, name in enumerate(channels) if name == channel])
        registered_split[generator.permutation(positions)] = np.arange(3)
    require(np.array_equal(folds, registered_split), 'REGISTERED_FOLD_SEED_CHANGED')
    truth = np.asarray(product['targets'])
    require(truth.shape == (24, 96) and np.asarray(product['target_mask']).dtype == bool, 'TARGET_PRODUCT_SHAPE')
    actions_mask = np.asarray(product['future_actions_mask'])
    require(actions_mask.shape == (24, 96, 3) and actions_mask.dtype == bool, 'ACTION_MASK_SHAPE')
    input_support = np.minimum.accumulate(np.logical_and.reduce(actions_mask, axis=2), axis=1)
    support = input_support & product['target_mask']
    require(set(pack) == set(RAW_KEYS + DIRECT_KEYS + ('targets', 'mask', 'input_support')), 'PREDICTION_PACK_KEYS')
    require(np.array_equal(pack['targets'], truth, equal_nan=True), 'PACK_PRODUCT_TARGET_CHANGED')
    require(np.asarray(pack['mask']).dtype == bool and np.array_equal(pack['mask'], support), 'PACK_SUPPORT_CHANGED')
    require(np.asarray(pack['input_support']).dtype == bool and np.array_equal(pack['input_support'], input_support),
            'PACK_INPUT_SUPPORT_CHANGED')
    require(np.array_equal(product['conditional_query_mask'], support), 'PRODUCT_CONDITIONAL_SUPPORT_CHANGED')
    for name in RAW_KEYS:
        require(np.asarray(pack[name]).shape == (24, 96), 'MODEL_GRID_SHAPE')
        require(np.isfinite(pack[name][input_support]).all(), 'INPUT_SUPPORTED_GRID_MISSING_PREDICTION')
        require(np.isnan(pack[name][~input_support]).all(), 'OUTSIDE_INPUT_GRID_NOT_EMPTY')
    direct = direct_forecasts(product)
    for key in DIRECT_KEYS:
        require(np.asarray(pack[key]).shape == (24, 96) and np.allclose(pack[key], direct[key],
                atol=ATOL, rtol=RTOL, equal_nan=False), 'DIRECT_FUNCTION_ARRAY_CHANGED')
    detailed = {key: {w: cell_errors(pack[key], truth, support, w) for w in WINDOWS}
                for key in RAW_KEYS + DIRECT_KEYS}
    averaged = {}
    for family, display in (('RIDGE', 'Ridge'), ('ET', 'ET'), ('MLP', 'MLP')):
        for arm in ('H', 'HEIS'):
            seeds = (42, 3407) if family == 'MLP' else (2024,)
            averaged[display + '_' + arm] = {w: merge_seed_risks([detailed[f'{family}_{arm}_S{s}'][w]
                                                                 for s in seeds]) for w in WINDOWS}
    discharge = product['future_actions'][:, :, 2] / 35
    bins = {'lt2': discharge < 2, '2to3': (discharge >= 2) & (discharge < 3), 'ge3': discharge >= 3}
    rates = {}
    for name, selector in bins.items():
        rates[name] = dict(control=cell_errors(pack['ET_H_S2024'], truth, support & selector, 'far'),
                           candidate=cell_errors(pack['ET_HEIS_S2024'], truth, support & selector, 'far'))
    gate = retention_gate(averaged, channels, rates)
    numeric = dict(
        aggregates={key: {w: summarize(rows) for w, rows in windows.items()} for key, windows in averaged.items()},
        by_seed={key: {w: summarize(rows) for w, rows in detailed[key].items()} for key in RAW_KEYS},
        direct_functions={key: {w: summarize(rows) for w, rows in detailed[key].items()} for key in DIRECT_KEYS},
        comparisons={family: {w: paired_uncertainty(averaged[family + '_H'][w],
                            averaged[family + '_HEIS'][w], channels) for w in WINDOWS}
                     for family in ('Ridge', 'ET', 'MLP')}, gate=gate)
    numeric['by_source_fold'], numeric['by_anonymous_channel'], numeric['by_prefix_support'] = {}, {}, {}
    for key, windows in averaged.items():
        numeric['by_source_fold'][key] = {str(fold): {w: summarize([r for r in rows if folds[r['cell']] == fold])
                                                      for w, rows in windows.items()} for fold in range(3)}
        numeric['by_anonymous_channel'][key] = {
            f'G{index:02d}': {w: summarize([r for r in rows if channels[r['cell']] == channel])
                             for w, rows in windows.items()} for index, channel in enumerate(sorted(set(channels)))}
        numeric['by_prefix_support'][key] = {
            name: {w: summarize([r for r in rows if bool(np.asarray(product['prefix_q_mask'])[r['cell'], 1:].all()) == complete])
                   for w, rows in windows.items()}
            for name, complete in (('all_20_slots', True), ('missing_early_slots', False))}
    numeric['per_h'] = {}
    for key in RAW_KEYS + DIRECT_KEYS:
        points = []
        for column in range(96):
            selected = support[:, column]
            error = np.asarray(pack[key])[selected, column] - truth[selected, column]
            points.append(dict(h=column + 1, support=int(selected.sum()),
                               mae_mAh=float(np.average(np.abs(error))) if error.size else None))
        numeric['per_h'][key] = points
    private = dict(by_seed=detailed, mean_seed_risks=averaged, rate_records=rates, gate=gate)
    return numeric, private


def registered_units():
    units, manifest = [], []
    for family in ('RIDGE', 'ET', 'MLP'):
        for arm in ('H', 'HEIS'):
            for fold in range(3):
                for seed in ((42, 3407) if family == 'MLP' else (2024,)):
                    uid = f'{family}_{arm}_F{fold}_S{seed}'
                    parameters = ([{'alpha': a} for a in (.1, 10., 1000.)] if family == 'RIDGE' else
                                  [{'min_leaf': leaf} for leaf in (1, 3)] if family == 'ET' else [{}])
                    units.append(dict(index=len(units), uid=uid, family=family, arm=arm, fold=fold,
                                      seed=seed, parameters=parameters, expected_fits=2 * len(parameters) + 1))
                    for candidate, parameter in enumerate(parameters):
                        for inner in range(2):
                            manifest.append(dict(unit=uid, fit=f'C{candidate}_I{inner}', role='inner', **parameter))
                    manifest.append(dict(unit=uid, fit='FINAL', role='final'))
    return units, manifest


def ledger_audit(private, public, lock, folds):
    """Recount receipt-bound saved fits; do not deserialize any estimator."""
    units, manifest = registered_units()
    require(read_json(private / 'UNITS.json') == units and read_json(private / 'FIT_MANIFEST.json') == manifest,
            'REGISTERED_MANIFEST_CHANGED')
    total_fits, updates, largest_restore = 0, 0, 0.0
    input_inferences = []
    for unit in units:
        directory = private / unit['uid']
        require(not (directory / 'FAILED.json').exists(), 'FAILED_FIT_RECEIPT_PRESENT')
        receipt, published = read_json(directory / 'DONE.json'), read_json(public / f"UNIT_{unit['index']:02d}.json")
        require(published['private_unit_receipt_sha256'] == sha(directory / 'DONE.json')
                and published['private_lock_sha256'] == sha(private / 'LOCK.json'), 'PUBLIC_UNIT_SHA_CHANGED')
        require(receipt['status'] == 'COMPLETE' and receipt['unit'] == unit
                and receipt['completed_fits'] == unit['expected_fits'], 'UNIT_COMPLETION_CHANGED')
        outer_train = np.flatnonzero(folds != unit['fold']).tolist()
        validation_folds = sorted(set(folds[outer_train].tolist()))
        expected_tags = [f'C{c}_I{i}' for c in range(len(unit['parameters'])) for i in range(2)] + ['FINAL']
        require([fit['tag'] for fit in receipt['fits']] == expected_tags, 'FIT_TAGS_OR_ORDER_CHANGED')
        require({entry.name for entry in directory.iterdir() if entry.is_dir()} == set(expected_tags),
                'UNREGISTERED_FIT_DIRECTORY')
        scores, selected_epochs = [], []
        for candidate, parameter in enumerate(unit['parameters']):
            values = []
            for inner, validation_fold in enumerate(validation_folds):
                fit = receipt['fits'][candidate * 2 + inner]
                expected_train = [i for i in outer_train if folds[i] != validation_fold]
                expected_val = [i for i in outer_train if folds[i] == validation_fold]
                require(fit['fit_cells'] == expected_train and fit['val_cells'] == expected_val
                        and fit['parameter'] == parameter, 'INNER_FIT_ROLE_CHANGED')
                value = fit['metadata']['validation_mae_mAh']
                require(isinstance(value, (int, float)) and math.isfinite(value), 'INNER_RISK_UNAVAILABLE')
                values.append(value)
                if unit['family'] == 'MLP':
                    selected_epochs.append(fit['metadata']['selected_epoch'])
            scores.append(sum(values) / 2)
        selected = min(range(len(scores)), key=lambda i: scores[i])
        require(receipt['selected_candidate'] == selected, 'INNER_SELECTION_CHANGED')
        require(np.allclose(receipt['inner_candidate_macro_mae_mAh'], scores, atol=ATOL, rtol=RTOL),
                'INNER_RECORDED_SCORE_CHANGED')
        epochs = None
        if unit['family'] == 'MLP':
            require(len(selected_epochs) == 2 and all(type(e) is int and 1 <= e <= 100 for e in selected_epochs),
                    'INVALID_INNER_EPOCH')
            epochs = math.ceil(sum(selected_epochs) / 2)
        require(receipt['final_epochs'] == epochs, 'FINAL_EPOCH_RULE_CHANGED')
        final = receipt['fits'][-1]
        require(final['fit_cells'] == outer_train and final['val_cells'] is None
                and final['parameter'] == unit['parameters'][selected], 'FINAL_FIT_ROLE_CHANGED')
        if epochs is not None:
            require(final['metadata']['epochs_run'] == epochs and final['metadata']['selected_epoch'] == epochs,
                    'FINAL_EPOCH_COUNT_CHANGED')
        local_updates = 0
        for fit in receipt['fits']:
            fit_root = directory / fit['tag']
            require(read_json(fit_root / 'DONE.json') == fit and fit['status'] == 'COMPLETE', 'FIT_DONE_CHANGED')
            require(not (fit_root / 'FAILED.json').exists(), 'FAILED_FIT_MARKER_PRESENT')
            meta = fit['metadata']
            require(meta['logical_model_fits'] == 1 and meta['spec'] == fit['spec']
                    and meta['spec']['family'] == unit['family'] and meta['spec']['seed'] == unit['seed'],
                    'FIT_SPEC_OR_COUNT_CHANGED')
            if unit['family'] == 'MLP':
                require(meta['initial_state_sha256'] == lock['initial_MLP_sha256'][str(unit['seed'])],
                        'FIT_INITIAL_STATE_CHANGED')
            else:
                require(meta['optimizer_updates'] == 0, 'CLASSICAL_OPTIMIZER_UPDATE')
            require(type(meta['optimizer_updates']) is int and meta['optimizer_updates'] >= 0, 'UPDATE_LEDGER_INVALID')
            restore = fit['restoration_max_abs_mAh']
            require(math.isfinite(restore) and 0 <= restore <= 1e-5, 'RESTORATION_RECEIPT_INVALID')
            largest_restore = max(largest_restore, restore)
            local_updates += meta['optimizer_updates']
            total_fits += 1
        require(published['status'] == 'COMPLETE_SOURCE_TRAINING_UNIT' and published['unit_id'] == unit['uid']
                and published['unit_index'] == unit['index'] and published['completed_fits'] == unit['expected_fits']
                and published['inner_fits'] == unit['expected_fits'] - 1 and published['final_fits'] == 1
                and published['OOF_predictions'] == 0 and published['optimizer_updates'] == local_updates,
                'PUBLIC_UNIT_COUNTS_CHANGED')
        updates += local_updates
        input_inferences.append(dict(unit=unit['uid'], held_cells=np.flatnonzero(folds == unit['fold']).tolist()))
    require(total_fits == 108 and len(units) == 24, 'FORMAL_BUDGET_CHANGED')
    return dict(formal_fits_completed=108, failed_fits=0, unstarted_fits=0, source_units_completed=24,
                OOF_model_inferences=24, source_cells=24, source_channels=8, optimizer_updates=updates,
                checkpoint_restore_checks=108, checkpoint_restore_max_abs_mAh=largest_restore,
                pre_OOF_artifact_checks=dict(status='PASS_BEFORE_OOF', fits=108, scalers=108, checkpoints=108, units=24),
                sealed_evaluations=0), input_inferences


def _npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def verify_saved(private, public):
    """Read only completed artifacts; create new audit artifacts exactly once."""
    private, public = Path(private), Path(public)
    require(public.resolve().is_relative_to((Path(__file__).resolve().parents[2] /
            'results/autonomous_research_20261020').resolve()), 'PUBLIC_OUTPUT_NAMESPACE')
    require(private.resolve().is_relative_to((Path(__file__).resolve().parents[2] / '.cache').resolve()),
            'PRIVATE_INPUT_NAMESPACE')
    require(not (public / 'INDEPENDENT_RECOMPUTATION.json').exists()
            and not (public / 'INDEPENDENT_RECOMPUTATION_FAILED.json').exists(), 'AUDIT_OUTPUT_ALREADY_EXISTS')
    output = private / 'INDEPENDENT_VERIFICATION'
    output.mkdir(exist_ok=False)
    write_json(output / 'CLAIM.json', dict(status='CLAIMED_ONCE_INDEPENDENT_NUMPY_AUDIT', fits=0, forwards=0))
    try:
        lock, result = read_json(private / 'LOCK.json'), read_json(public / 'FINAL_RESULTS.json')
        finished = read_json(private / 'EVALUATION_DONE.json')
        require(result['status'] == finished['status'] == 'COMPLETE_FIXED_SOURCE_STRONG_BASELINES', 'SCORING_NOT_COMPLETE')
        require(finished['public_result_sha256'] == sha(public / 'FINAL_RESULTS.json')
                and finished['predictions_sha256'] == sha(private / 'OOF_PREDICTIONS.npz'), 'SCORING_RECEIPT_CHANGED')
        require(result['private_lock_sha256'] == sha(private / 'LOCK.json')
                and result['private_prediction_sha256'] == sha(private / 'OOF_PREDICTIONS.npz')
                and result['private_cell_metrics_sha256'] == sha(private / 'CELL_METRICS.json'), 'SCORING_OUTPUT_SHA_CHANGED')
        require(read_json(public / 'EXECUTION_PREPARE.json')['private_lock_sha256'] == sha(private / 'LOCK.json'),
                'PREPARE_LOCK_CHANGED')
        require(lock['expected_fits'] == 108 and lock['expected_units'] == 24, 'LOCK_BUDGET_CHANGED')
        for name, key in (('SPLIT.npz', 'split_sha256'), ('UNITS.json', 'units_sha256'),
                          ('FIT_MANIFEST.json', 'fit_manifest_sha256')):
            require(sha(private / name) == lock[key], 'LOCKED_MANIFEST_SHA_CHANGED')
        product_root = Path(lock['product_root'])
        require(set(lock['product_binding']) == {'PRODUCT.npz', 'PRIVATE_PRODUCT_RECEIPT.json', 'CELL_METADATA.json'},
                'PRODUCT_BINDING_KEYS_CHANGED')
        for name, digest in lock['product_binding'].items():
            require(sha(product_root / name) == digest, 'PRODUCT_SHA_CHANGED')
        product, pack = _npz(product_root / 'PRODUCT.npz'), _npz(private / 'OOF_PREDICTIONS.npz')
        metadata, folds = read_json(product_root / 'CELL_METADATA.json'), _npz(private / 'SPLIT.npz')['folds']
        require(np.asarray(product['cell_qualification']).shape == (24,) and product['cell_qualification'].all(),
                'PRODUCT_COHORT_NOT_QUALIFIED')
        expected, private_expected = reconstruct(product, pack, metadata, folds)
        counts, inference = ledger_audit(private, public, lock, folds)
        tracker = Comparisons()
        tracker.compare(expected, {key: result[key] for key in expected}, 'public')
        tracker.compare(counts, {key: result[key] for key in counts}, 'execution')
        saved_private = read_json(private / 'CELL_METRICS.json')
        tracker.compare(private_expected, {key: saved_private[key] for key in private_expected}, 'private')
        require(len(saved_private['inference']) == 24, 'INFERENCE_RECEIPT_COUNT')
        for saved, required in zip(saved_private['inference'], inference):
            require(saved['unit'] == required['unit'] and saved['held_cells'] == required['held_cells'],
                    'HELDOUT_INFERENCE_ROLE_CHANGED')
            required_queries = int(pack['input_support'][required['held_cells']].sum())
            tracker.compare(required_queries, saved['queries'], 'inference.' + required['unit'] + '.queries')
            require(isinstance(saved['input_sha256'], str) and len(saved['input_sha256']) == 64,
                    'INFERENCE_INPUT_HASH_INVALID')
        write_json(output / 'RECOMPUTED_CELL_AND_AGGREGATE.json', dict(numerical=expected, cells=private_expected))
        write_json(output / 'DIFFERENCES.json', tracker.failures)
        status = 'PASS_INDEPENDENT_SAVED_ARRAY_RECOMPUTATION' if not tracker.failures else 'FAIL_INDEPENDENT_SAVED_ARRAY_RECOMPUTATION'
        receipt = dict(schema='EIS_STRONG_INDEPENDENT_RECOMPUTATION_V1', status=status,
                       comparisons=tracker.checked, failed_comparisons=len(tracker.failures),
                       max_numeric_absolute_difference=tracker.max_abs_error, atol=ATOL, rtol=RTOL,
                       formal_fits_recounted=108, units_recounted=24,
                       new_fits=0, new_forwards=0, new_optimizer_updates=0,
                       raw_seed_models=8, direct_functions=2, windows=list(WINDOWS),
                       bootstrap_clusters=8, bootstrap_replicates=20_000, bootstrap_seed=2024,
                       script_sha256=sha(__file__), final_results_sha256=sha(public / 'FINAL_RESULTS.json'),
                       OOF_predictions_sha256=sha(private / 'OOF_PREDICTIONS.npz'),
                       product_sha256=sha(product_root / 'PRODUCT.npz'), split_sha256=sha(private / 'SPLIT.npz'),
                       private_recomputation_sha256=sha(output / 'RECOMPUTED_CELL_AND_AGGREGATE.json'),
                       private_difference_table_sha256=sha(output / 'DIFFERENCES.json'),
                       scope='saved_array_arithmetic_and_bound_ledger_not_raw_label_reconstruction_or_checkpoint_forward')
        write_json(public / 'INDEPENDENT_RECOMPUTATION.json', receipt)
        write_json(output / 'DONE.json', dict(status=status, public_receipt_sha256=sha(public / 'INDEPENDENT_RECOMPUTATION.json')))
        return receipt
    except Exception as error:
        write_json(output / 'FAILED.json', dict(status='BLOCKED_INDEPENDENT_RECOMPUTATION', error_type=type(error).__name__,
                                              error=str(error), fits=0, forwards=0))
        write_json(public / 'INDEPENDENT_RECOMPUTATION_FAILED.json', dict(status='BLOCKED_INDEPENDENT_RECOMPUTATION',
                   error_type=type(error).__name__, script_sha256=sha(__file__), new_fits=0, new_forwards=0))
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--private-root', type=Path, required=True)
    parser.add_argument('--public-root', type=Path, required=True)
    args = parser.parse_args()
    try:
        result = verify_saved(args.private_root, args.public_root)
        print(json.dumps(dict(status=result['status'], comparisons=result['comparisons'],
                              failed_comparisons=result['failed_comparisons']), allow_nan=False))
        return 0 if result['failed_comparisons'] == 0 else 1
    except Exception as error:
        print(json.dumps(dict(status='BLOCKED_INDEPENDENT_RECOMPUTATION', error_type=type(error).__name__)))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())

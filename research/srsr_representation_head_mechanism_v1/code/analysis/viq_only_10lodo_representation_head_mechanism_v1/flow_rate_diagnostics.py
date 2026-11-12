"""Source-first, zero-update analysis of the selected SR111 Flow states.

Input manifests bind private label-free state caches and the unchanged selected
prediction archives by SHA256. Source contexts retain their evaluation fold.
Target analysis requires the new experiment's sealed source-selection record.
Only aggregate outputs are public. Per-cell rows remain in the private output.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from flow_state_capture import CUTOFF, HORIZON_OFFSETS, PROBE_RECORDS, QUERY_RECORDS, TIME_SCALE


DOMAINS = ('CALCE', 'HUST', 'ISU_ILCC', 'MATR', 'MICH', 'RWTH',
           'SNL', 'Stanford_2', 'Tongji', 'UL_PUR')
SEEDS = (31415, 2024, 1234)
WINDOWS = {'full': (101, 5000), 'near': (101, 200), 'mid': (201, 500),
           'far800': (501, 800), 'far1000': (501, 1000), 'tail': (1001, 5000)}
HORIZON_PAIRS = ((100, 400), (100, 800), (100, 2000), (100, 4000))
POLICY = dict(version='pcsa_flow_state_rate_diagnostic_v1', cutoff=CUTOFF,
    time_scale=TIME_SCALE, fixed_offsets=HORIZON_OFFSETS.tolist(),
    horizon_pairs=[list(pair) for pair in HORIZON_PAIRS], windows=WINDOWS,
    seeds=list(SEEDS), latent_mode_dimension=16,
    decay_thresholds=[0.05], near_asymptote_interpretation='descriptive_model_latent_quantity',
    native_decode='FP32(0.8+0.2*encoded)_then_FP64',
    primary_prediction='unchanged_original_128_query_dense_interpolation',
    continuous_probes='separate_frozen_model_diagnostics_not_main_ranking',
    new_optimizer_updates=0, resampling_intervals=False)
SOURCE_SEAL_STATUS = 'ALL360_SOURCE_FITS_AND_A_PROBES_SEALED'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def native_decode(value):
    value = np.asarray(value, dtype=np.float32)
    return (np.float32(0.8) + np.float32(0.2) * value).astype(np.float64)


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def resolve_binding(binding, base):
    require(isinstance(binding, dict) and set(binding) >= {'path', 'sha256'}, 'SHA_BOUND_INPUT_REQUIRED')
    path = Path(binding['path'])
    path = path if path.is_absolute() else base / path
    require(path.is_file() and sha(path) == binding['sha256'], 'INPUT_SHA_MISMATCH')
    return path


def validate_target_gate(manifest, base):
    binding = manifest.get('source_selection_seal')
    require(isinstance(binding, dict), 'NEW_SOURCE_SELECTION_GATE_REQUIRED_BEFORE_TARGET')
    path = resolve_binding(binding, base)
    seal = json.loads(path.read_text(encoding='utf-8'))
    require(seal.get('status') == SOURCE_SEAL_STATUS, 'NEW_SOURCE_SELECTION_SEAL_NOT_COMPLETE')
    require(seal.get('target_used_for_selection') is False, 'SOURCE_ONLY_SELECTION_REQUIRED')
    require(seal.get('target_scored', False) is False, 'PRE_TARGET_SOURCE_SEAL_REQUIRED')
    if 'completed_source_fit_count' in seal:
        require(seal['completed_source_fit_count'] == 360, 'ALL_REGISTERED_NEW_SOURCE_FITS_MUST_BE_SEALED')
    return dict(source_selection_seal_sha256=binding['sha256'],
                required_status=SOURCE_SEAL_STATUS, registered_source_fit_count=360)


def authenticate_units(manifest, base, role):
    require(role in ('source', 'target'), 'SOURCE_OR_TARGET_ROLE_REQUIRED')
    gate = validate_target_gate(manifest, base) if role == 'target' else None
    units = [unit for unit in manifest['units'] if unit['role'] == role]
    expected = {(fold, seed) for fold in DOMAINS for seed in SEEDS}
    require(len(units) == 30 and {(unit['fold'], int(unit['seed'])) for unit in units} == expected,
            'COMPLETE_THIRTY_UNIT_FLOW_ROLE_REQUIRED')
    paths = []
    for unit in units:
        require(unit.get('model') == 'SR111-FLOW', 'ONLY_ORIGINAL_SELECTED_SR111_FLOW_ALLOWED')
        require(isinstance(unit.get('selected_checkpoint_sha256'), str)
                and len(unit['selected_checkpoint_sha256']) == 64, 'SELECTED_CHECKPOINT_IDENTITY_REQUIRED')
        paths.append((unit, resolve_binding(unit['cache'], base),
                      resolve_binding(unit['prediction'], base)))
    return paths, gate


def validate_arrays(cache, prediction, unit):
    required_cache = ('ids', 'domains', 'state', 'rate', 'mean', 'learned_anchor',
        'decoder_initial_encoded', 'decoder_mean_encoded', 'asymptote_encoded',
        'queries', 'probe_queries', 'probe_future_state',
        'initial_output_derivative_encoded_per_tau', 'query_records', 'probe_records',
        'cutoff', 'time_scale', 'selected_checkpoint_sha256', 'scaler_sha256')
    required_prediction = ('ids', 'domains', 'queries', 'prediction', 'target_encoded',
        'score_mask', 'anchor_label_encoded', 'anchor_capacity_state', 'learned_anchor',
        'query_records', 'scaler_sha256')
    require(all(name in cache for name in required_cache), 'FLOW_STATE_CACHE_SCHEMA_INCOMPLETE')
    require(all(name in prediction for name in required_prediction), 'ORIGINAL_PREDICTION_SCHEMA_INCOMPLETE')
    ids = cache['ids'].astype(str)
    require(len(ids) > 0 and len(set(ids)) == len(ids), 'NONEMPTY_UNIQUE_CACHE_IDS_REQUIRED')
    for key in ('ids', 'domains', 'query_records'):
        np.testing.assert_array_equal(cache[key], prediction[key])
    count = len(ids)
    require(int(cache['cutoff']) == CUTOFF and float(cache['time_scale']) == TIME_SCALE,
            'FROZEN_FLOW_TIME_COORDINATE_CHANGED')
    require(str(cache['selected_checkpoint_sha256'].item()) == unit['selected_checkpoint_sha256'],
            'FLOW_CACHE_SELECTED_CHECKPOINT_BINDING_CHANGED')
    require(str(cache['scaler_sha256'].item()) == str(prediction['scaler_sha256'].item()),
            'FLOW_CACHE_SCALER_BINDING_CHANGED')
    np.testing.assert_array_equal(cache['query_records'], QUERY_RECORDS)
    np.testing.assert_array_equal(cache['probe_records'], PROBE_RECORDS)
    np.testing.assert_array_equal(cache['queries'].astype(np.float64), prediction['queries'].astype(np.float64))
    np.testing.assert_array_equal(cache['learned_anchor'].astype(np.float64), prediction['learned_anchor'].astype(np.float64))
    for key in ('state', 'rate', 'mean'):
        require(cache[key].shape == (count, 16) and cache[key].dtype == np.float32,
                'FP32_SIXTEEN_MODE_GEOMETRY_REQUIRED')
        require(np.isfinite(cache[key]).all(), 'NONFINITE_LATENT_FLOW_ARRAY')
    require((cache['rate'] > 0).all(), 'POSITIVE_LATENT_RATES_REQUIRED')
    require((np.abs(cache['state']) <= 1).all() and (np.abs(cache['mean']) <= 1).all(),
            'ORIGINAL_TANH_STATE_AND_MEAN_RANGE_REQUIRED')
    require(cache['probe_future_state'].shape == (count, len(PROBE_RECORDS), 16)
            and cache['probe_queries'].shape == (count, len(PROBE_RECORDS)),
            'FIXED_FLOW_PROBE_GEOMETRY_REQUIRED')
    require(all(np.isfinite(cache[key]).all() for key in required_cache
                if key not in ('ids', 'domains', 'selected_checkpoint_sha256', 'scaler_sha256')),
            'NONFINITE_FLOW_CACHE_FIELD')
    require(prediction['prediction'].shape == prediction['target_encoded'].shape
            == prediction['score_mask'].shape == (count, 5000), 'FROZEN_DENSE_GEOMETRY_CHANGED')
    require(prediction['score_mask'].dtype == np.bool_, 'BOOLEAN_LEGAL_SCORING_MASK_REQUIRED')
    dense = np.stack([np.interp(np.arange(1, 5001), QUERY_RECORDS, row)
                      for row in prediction['queries']])
    np.testing.assert_array_equal(prediction['prediction'], dense)
    state, rate, mean = (cache[key] for key in ('state', 'rate', 'mean'))
    product = rate[:, None] * ((PROBE_RECORDS.astype(np.float32) - np.float32(CUTOFF))
                               / np.float32(TIME_SCALE))[None, :, None]
    restored = np.exp(-product) * state[:, None] + (-np.expm1(-product)) * mean[:, None]
    # NumPy and Torch FP32 exp kernels need a numerical, source-fixed tolerance.
    np.testing.assert_allclose(cache['probe_future_state'], restored, rtol=2e-6, atol=2e-7)
    expected_asymptote = cache['learned_anchor'] + (
        cache['decoder_mean_encoded'] - cache['decoder_initial_encoded'])
    np.testing.assert_array_equal(cache['asymptote_encoded'], expected_asymptote)
    domains = cache['domains'].astype(str)
    require(set(domains).issubset(DOMAINS), 'UNKNOWN_DOMAIN_IN_CACHE')
    if unit['role'] == 'target':
        require(set(domains) == {unit['fold']}, 'LODO_TARGET_DOMAIN_MISMATCH')
    else:
        require(unit['fold'] not in set(domains), 'SOURCE_CONTEXT_CONTAINS_OUTER_TARGET')
    target = native_decode(prediction['target_encoded'])
    legal = prediction['score_mask'] & (np.arange(1, 5001)[None] >= 101) & (target > 0.01)
    require(np.isfinite(target[legal]).all(), 'NONFINITE_LEGAL_NATIVE_TARGET')
    return dict(ids=ids, domains=domains, prediction=native_decode(dense), target=target, legal=legal,
        anchor_prediction=native_decode(cache['learned_anchor']),
        anchor_target=native_decode(prediction['anchor_label_encoded'].reshape(-1)),
        anchor_valid=prediction['anchor_capacity_state'].reshape(-1) == 1,
        continuous=native_decode(cache['probe_queries']), asymptote=native_decode(cache['asymptote_encoded']))


def scalar(value):
    return float(value) if value is not None and np.isfinite(value) else None


def diagnostic_rows(cache, prediction, unit):
    data = validate_arrays(cache, prediction, unit)
    state, rate, mean = (cache[key].astype(np.float64) for key in ('state', 'rate', 'mean'))
    initial_gap = state - mean
    initial_norm = np.linalg.norm(initial_gap, axis=-1)
    point_rows, window_rows = [], []
    for index, identity in enumerate(data['ids']):
        base = dict(role=unit['role'], evaluation_fold=unit['fold'], seed=int(unit['seed']),
                    domain=str(data['domains'][index]), id=str(identity))
        anchor_valid = bool(data['anchor_valid'][index])
        anchor = data['anchor_prediction'][index]
        anchor_target = scalar(data['anchor_target'][index]) if anchor_valid else None
        require(not anchor_valid or anchor_target is not None, 'NONFINITE_SUPPORTED_ANCHOR')
        for position, offset in enumerate(HORIZON_OFFSETS):
            record = CUTOFF + int(offset)
            tau = float(offset) / TIME_SCALE
            product = rate[index] * tau
            decay = np.exp(-product)
            analytic_gap = decay * initial_gap[index]
            norm = np.linalg.norm(analytic_gap)
            supported = bool(data['legal'][index, record - 1])
            paired = bool(supported and anchor_valid)
            pred = float(data['prediction'][index, record - 1])
            continuous = float(data['continuous'][index, position])
            truth = float(data['target'][index, record - 1]) if supported else None
            pred_drop = float(anchor - pred)
            row = dict(base, horizon=int(offset), query_record=record, tau=tau,
                future_support=int(supported), anchor_support=int(anchor_valid), paired_support=int(paired),
                initial_gap_norm=float(initial_norm[index]), latent_gap_norm_analytic_FP64=float(norm),
                latent_gap_norm_actual_FP32=float(np.linalg.norm(
                    cache['probe_future_state'][index, position].astype(np.float64) - mean[index])),
                latent_relative_gap_analytic_FP64=float(norm / initial_norm[index]) if initial_norm[index] > 0 else None,
                lambda_tau_min=float(product.min()), lambda_tau_q25=float(np.quantile(product, .25)),
                lambda_tau_median=float(np.median(product)), lambda_tau_q75=float(np.quantile(product, .75)),
                lambda_tau_max=float(product.max()), decay_mean=float(decay.mean()), decay_max=float(decay.max()),
                fraction_modes_decay_le_0_05=float(np.mean(decay <= 0.05)),
                initial_output_slope_native_per_record=float(
                    .2 * cache['initial_output_derivative_encoded_per_tau'][index] / TIME_SCALE),
                anchor_prediction=float(anchor), anchor_target=anchor_target,
                anchor_error=float(anchor - anchor_target) if anchor_valid else None,
                predicted_native=pred, continuous_prediction_native=continuous,
                asymptotic_prediction_native=float(data['asymptote'][index]),
                continuous_minus_asymptote=float(continuous - data['asymptote'][index]),
                dense_minus_continuous=float(pred - continuous),
                dense_minus_continuous_absolute=float(abs(pred - continuous)),
                predicted_drop=pred_drop, target_native=truth,
                true_drop=float(anchor_target - truth) if paired else None,
                drop_error=float(pred_drop - (anchor_target - truth)) if paired else None,
                continuous_drop_error=float(anchor - continuous - (anchor_target - truth)) if paired else None,
                asymptote_minus_current_truth=float(data['asymptote'][index] - truth) if supported else None,
                bias=float(pred - truth) if supported else None,
                MAE=float(abs(pred - truth)) if supported else None,
                MAPE=float(100 * abs(pred - truth) / truth) if supported else None)
            if paired:
                np.testing.assert_allclose(row['bias'], row['anchor_error'] - row['drop_error'], rtol=0, atol=2e-14)
            point_rows.append(row)
        for window, (left, right) in WINDOWS.items():
            keep = data['legal'][index] & (np.arange(1, 5001) >= left) & (np.arange(1, 5001) <= right)
            if not keep.any():
                continue
            error = data['prediction'][index, keep] - data['target'][index, keep]
            change = error - (anchor - anchor_target) if anchor_valid else None
            window_rows.append(dict(base, window=window, points=int(keep.sum()),
                MAE=float(np.abs(error).mean()), RMSE=float(np.sqrt(np.mean(error**2))),
                MAPE=float(100 * (np.abs(error) / data['target'][index, keep]).mean()),
                bias=float(error.mean()), anchor_support=int(anchor_valid),
                anchor_error=float(anchor - anchor_target) if anchor_valid else None,
                change_MAE=float(np.abs(change).mean()) if anchor_valid else None,
                change_bias=float(change.mean()) if anchor_valid else None))
    return point_rows, window_rows


def average_seeds(rows, coordinate):
    grouped = defaultdict(list)
    keys = ('role', 'evaluation_fold', 'domain', 'id', coordinate)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    output = []
    for key, group in sorted(grouped.items()):
        require(len(group) == 3 and {row['seed'] for row in group} == set(SEEDS), 'COMPLETE_THREE_SEED_CELL_REQUIRED')
        result = dict(zip(keys, key))
        for field in group[0]:
            if field in (*keys, 'seed'):
                continue
            values = [row[field] for row in group if row[field] is not None]
            if field != 'latent_relative_gap_analytic_FP64':
                require(len(values) in (0, 3), 'SUPPORT_MUST_MATCH_ACROSS_REGISTERED_SEEDS')
            if field in ('future_support', 'anchor_support', 'paired_support', 'query_record', 'points'):
                require(all(value == values[0] for value in values), 'SEED_SUPPORT_OR_COORDINATE_CHANGED')
            if field in ('target_native', 'anchor_target', 'true_drop') and values:
                require(all(value == values[0] for value in values), 'FIXED_LABEL_VALUES_CHANGED_ACROSS_SEEDS')
            result[field] = float(np.mean(values)) if values else None
            if field == 'latent_relative_gap_analytic_FP64':
                result[field + '_defined_seed_count'] = len(values)
        result['fitted_seeds'] = 3
        output.append(result)
    return output


def aggregate(rows, coordinate):
    grouped = defaultdict(list)
    keys = ('role', 'evaluation_fold', 'domain', coordinate)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    output = []
    for key, group in sorted(grouped.items()):
        result = dict(zip(keys, key), cells=len(group))
        for field in group[0]:
            if field in (*keys, 'id', 'fitted_seeds'):
                continue
            values = [row[field] for row in group if row[field] is not None]
            result[field] = float(np.mean(values)) if values else None
            result[field + '_support_cells'] = len(values)
        if coordinate == 'horizon':
            for field in ('future_support', 'anchor_support', 'paired_support'):
                result[field + '_cells'] = int(sum(row[field] for row in group))
        if coordinate == 'window':
            result['points_total'] = int(sum(row['points'] for row in group))
        output.append(result)
    return output


def paired_horizons(rows):
    indexed = defaultdict(dict)
    for row in rows:
        indexed[(row['role'], row['evaluation_fold'], row['domain'], row['id'])][int(row['horizon'])] = row
    output = []
    for key, values in sorted(indexed.items()):
        for first, second in HORIZON_PAIRS:
            early, late = values[first], values[second]
            if early['paired_support'] != 1 or late['paired_support'] != 1:
                continue
            result = dict(zip(('role', 'evaluation_fold', 'domain', 'id'), key),
                pair=f'{first}_{second}', first_horizon=first, second_horizon=second)
            for name, row in (('first', early), ('second', late)):
                for field in ('MAE', 'MAPE', 'bias', 'predicted_drop', 'true_drop', 'drop_error',
                              'latent_relative_gap_analytic_FP64', 'continuous_minus_asymptote'):
                    result[name + '_' + field] = row[field]
                result[name + '_overdrop_fraction'] = float(row['drop_error'] > 0)
            output.append(result)
    return output


def aggregate_pairs(pairs, point_rows):
    output = aggregate(pairs, 'pair')
    present = {(row['role'], row['evaluation_fold'], row['domain'], row['pair']) for row in output}
    contexts = {(row['role'], row['evaluation_fold'], row['domain']) for row in point_rows}
    for role, fold, domain in sorted(contexts):
        for first, second in HORIZON_PAIRS:
            pair = f'{first}_{second}'
            if (role, fold, domain, pair) not in present:
                output.append(dict(role=role, evaluation_fold=fold, domain=domain, pair=pair,
                                   cells=0, first_horizon=first, second_horizon=second))
    return sorted(output, key=lambda row: (row['role'], row['evaluation_fold'], row['domain'], row['pair']))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(manifest_path, role, public_output, private_output):
    manifest_path, public_output, private_output = map(Path, (manifest_path, public_output, private_output))
    require(not private_output.resolve().is_relative_to(public_output.resolve())
            and not public_output.resolve().is_relative_to(private_output.resolve()), 'PRIVATE_AND_PUBLIC_OUTPUTS_MUST_BE_SEPARATE')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    units, gate = authenticate_units(manifest, manifest_path.parent, role)
    points, windows = [], []
    for unit, cache_path, prediction_path in units:
        point_rows, window_rows = diagnostic_rows(load_npz(cache_path), load_npz(prediction_path), unit)
        points.extend(point_rows)
        windows.extend(window_rows)
    averaged_points = average_seeds(points, 'horizon')
    averaged_windows = average_seeds(windows, 'window')
    pairs = paired_horizons(averaged_points)
    write_csv(private_output / 'CELL_SEED_FIXED_HORIZONS.csv', points)
    write_csv(private_output / 'CELL_SEED_WINDOWS.csv', windows)
    write_csv(private_output / 'CELL_THREE_SEED_FIXED_HORIZONS.csv', averaged_points)
    write_csv(private_output / 'CELL_THREE_SEED_WINDOWS.csv', averaged_windows)
    write_csv(private_output / 'CELL_FIXED_SUPPORT_HORIZON_PAIRS.csv', pairs)
    write_csv(public_output / 'FLOW_FIXED_HORIZON_DOMAIN_PROFILE.csv', aggregate(averaged_points, 'horizon'))
    write_csv(public_output / 'FLOW_WINDOW_DOMAIN_RISKS.csv', aggregate(averaged_windows, 'window'))
    write_csv(public_output / 'FLOW_SAME_CELL_HORIZON_PAIRS.csv', aggregate_pairs(pairs, averaged_points))
    summary = dict(status='COMPLETE_SOURCE_FIRST_FROZEN_FLOW_ARRAY_DIAGNOSTIC', role=role,
        units=len(units), policy=POLICY, manifest_sha256=sha(manifest_path),
        diagnostic_code_sha256=sha(__file__), source_selection_gate=gate,
        cell_seed_point_rows=len(points), three_seed_cell_contexts=len(averaged_points) // len(HORIZON_OFFSETS),
        supported_horizon_pair_rows=len(pairs), original_scoring_cohort_changed=False,
        neural_forwards_performed_by_array_analysis=0, optimizer_updates=0,
        source_contexts_overlap=role == 'source', native_input_label_decodes='only_after_role_authentication',
        latent_rate_interpretation='model_latent_change_rate;not_a_chemical_reaction_rate',
        asymptote_interpretation='fixed_model_limit;observed_future_may_not_be_terminal',
        support_interpretation='future_point_and_anchor_support_reported_separately;no_forced_interpolation_of_missing_truth',
        near_asymptote_interpretation='latent_distance_and_decoded_gap_both_reported;no_output_error_guarantee',
        seed_aggregation='same_cell_three_fitted_seed_numeric_risks_then_domain_cell_means',
        source_aggregation='evaluation_fold_preserved;source_contexts_are_overlapping',
        public_battery_identifiers=0)
    public_output.mkdir(parents=True, exist_ok=True)
    (public_output / 'FLOW_DIAGNOSTIC_SUMMARY.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--role', choices=('source', 'target'), required=True)
    parser.add_argument('--public-output', type=Path, required=True)
    parser.add_argument('--private-output', type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.manifest, arguments.role, arguments.public_output,
                         arguments.private_output), ensure_ascii=False))


if __name__ == '__main__':
    main()

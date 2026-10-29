"""CSV views of existing public aggregates, without scoring or selection.

These views preserve every source, role, population and original denominator.
They neither load private predictions nor derive unrecorded group statistics.
"""
from __future__ import annotations

import csv
import io
import json

from . import common as c

P0_NAMES = ('P0_DATA_SUPPORT.json', 'P0_PREDICTION_SCORES.json', 'P0_CONDITION_DECOMPOSITION.json')


def _flatten(value, prefix=''):
    output = {}
    for key, item in value.items():
        name = prefix + key
        if isinstance(item, dict):
            output.update(_flatten(item, name + '_'))
        elif isinstance(item, (list, tuple)):
            output[name] = json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
        else:
            output[name] = item
    return output


def _prefix_row(row):
    result = _flatten({k: v for k, v in row.items() if k != 'RAW_coverage'})
    for item in row.get('RAW_coverage', []):
        lo, hi = item['block']
        label = f"RAW_{lo}_{hi}_{item['phase']}_{item['channel']}_"
        result.update(_flatten({k: v for k, v in item.items() if k not in ('block', 'phase', 'channel')}, label))
    return result


def _prefix_traits(row):
    """Statistics already recorded by P0; no variance or SMD reconstruction."""
    output = {}
    for field in ('SOH100', 'SOH100_minus_SOH1', 'valid_prefix_SOH', 'nominal_capacity_Ah',
                  'SOH_denominator_Ah', 'upstream_DoD_not_legal_metadata'):
        if field in row:
            stats = row[field]
            output[field] = {**stats, 'missing_known': row['canonical_cells'] - stats['n'], 'n_unit': 'cells'}
    for field, item in row.get('known_metadata', {}).items():
        output['known_' + field] = {**item['values'], 'missing_known': item['missing_cells'], 'n_unit': 'cells'}
    for item in row.get('RAW_coverage', []):
        lo, hi = item['block']
        label = f"RAW_{lo}_{hi}_{item['phase']}_{item['channel']}"
        stats = item['cell_mean_observed_value']
        output[label + '_observed_cell_mean'] = {**stats,
            'missing_known': row['canonical_cells'] - stats['n'], 'n_unit': 'cells_with_observations'}
        output[label + '_point_coverage'] = {'n': item['possible_points'], 'mean': item['coverage'],
            'median': None, 'missing_known': item['possible_points'] - item['observed_points'],
            'observed_points': item['observed_points'], 'possible_points': item['possible_points'],
            'n_unit': 'candidate_time_points_shared_channel_mask'}
    return output


def train_val_shift(prefix):
    roles = [row for row in prefix if row['scope'] == 'role']
    references = {(row['source'], row['split']): row for row in roles if row['role'] == 'train'}
    result = []
    for row in roles:
        ref = references.get((row['source'], row['split']))
        c.require(ref is not None, 'TRAIN_REFERENCE_MISSING_FROM_PUBLIC_PREFIX_SUMMARY')
        reference_traits = _prefix_traits(ref)
        for feature, stats in _prefix_traits(row).items():
            base = reference_traits[feature]
            mean_delta = stats.get('mean') - base['mean'] if stats.get('mean') is not None and base.get('mean') is not None else None
            median_delta = stats.get('median') - base['median'] if stats.get('median') is not None and base.get('median') is not None else None
            result.append({'source': row['source'], 'split': row['split'], 'role': row['role'],
                'feature': feature, 'data_use': 'prefix_description_only', 'used_for_model_routing': False,
                'canonical_cells': row['canonical_cells'], 'physical_cells': row['physical_cells'], 'protocol_groups': row['groups'],
                'status': stats.get('status', 'ESTIMABLE' if stats['n'] else 'NOT_ESTIMABLE'),
                'n': stats['n'], 'n_unit': stats['n_unit'], 'missing_known': stats['missing_known'],
                'mean': stats.get('mean'), 'median': stats.get('median'),
                'observed_points': stats.get('observed_points'), 'possible_points': stats.get('possible_points'),
                'train_n': base['n'], 'train_missing_known': base['missing_known'],
                'train_mean': base.get('mean'), 'train_median': base.get('median'),
                'mean_minus_train': mean_delta, 'median_minus_train': median_delta,
                'SMD': None, 'SMD_status': 'NOT_COMPUTED_NO_RECORDED_STANDARD_DEVIATION'})
    return result


def downsample_rows(units, full_baselines):
    output = []
    for population, receipts in (('selected_subtrain', units), ('original_full_train', full_baselines)):
        for receipt in receipts:
            identity = {'source': 'ISU_ILCC', 'split': receipt['split'], 'role': 'source_validation', 'budget': 'A',
                'model': receipt['model'], 'family': receipt['family'], 'subset_seed': receipt.get('subset_seed'),
                'training_population': population, 'train_cells': receipt.get('train_cells'),
                'train_groups': receipt.get('train_groups'), 'selected_alpha': receipt.get('selected_alpha'),
                'selected_index': receipt.get('selected_index'), 'unit_status': receipt['status'],
                'coefficient_sha256': receipt.get('coefficient_sha256'), 'guard_sha256': receipt.get('guard_sha256'),
                'prefix_scaler_sha256': receipt.get('prefix_scaler_sha256'),
                'feature_scaler_sha256': receipt.get('feature_scaler_sha256'),
                'scaler_context_sha256': receipt.get('scaler_context_sha256'),
                'selected_validation_sha256': receipt.get('selected_validation_sha256'),
                'new_Ridge_grids_for_unit_not_per_CSV_row': receipt.get('new_Ridge_grids', 0)}
            if not receipt.get('alpha_grid'):
                output.append({**identity, 'alpha_index': None, 'alpha': None, 'is_selected': None,
                               'window': None, 'status': 'EXECUTION_LIMITED',
                               'group_values_not_inferred_from_aggregate': True})
                continue
            for index, candidate in enumerate(receipt['alpha_grid']):
                for window, risk in candidate['validation'].items():
                    scalar_risk = {k: v for k, v in risk.items() if not isinstance(v, (dict, list, tuple))}
                    output.append({**identity, 'alpha_index': index, 'alpha': candidate['alpha'],
                        'is_selected': index == receipt['selected_index'], 'window': window,
                        **scalar_risk, 'group_values_not_inferred_from_aggregate': True})
    return output


def collect_tables(data, scores, decomposition, *, units=None, full_baselines=None):
    source_support, query_support = [], []
    for split in data['support']:
        for row in split['segments']:
            lo, hi = row['coordinates']
            source_support.append(_flatten({**{k: v for k, v in row.items() if k != 'coordinates'},
                'coordinate_start_inclusive': lo, 'coordinate_end_inclusive': hi,
                **{k: split[k] for k in ('trained_query_nodes', 'zero_train_query_nodes',
                                        'minimum_trained_query', 'maximum_trained_query')}}))
        query_support.extend(_flatten(row) for row in split['query_rows'])
    paired = [_flatten({k: v for k, v in row.items() if k != 'group_pairs'}) for row in scores['paired_comparisons']]
    tables = {'SOURCE_SUPPORT.csv': source_support, 'QUERY_SUPPORT.csv': query_support,
        'HORIZON_MATCHED_RISKS.csv': [_flatten(row) for row in scores['by_split_seed']],
        'HORIZON_OVERALL_RISKS.csv': [_flatten(row) for row in scores['overall']],
        'HORIZON_PAIRED.csv': paired,
        'CONDITION_DECOMPOSITION.csv': [_flatten(row) for row in decomposition['rows']],
        'PREFIX_SEMANTICS.csv': [_prefix_row(row) for row in data['prefix']],
        'TRAIN_VAL_SHIFT.csv': train_val_shift(data['prefix'])}
    if units is not None and full_baselines is not None:
        tables['ISU_DOWNSAMPLE_RIDGE.csv'] = downsample_rows(units, full_baselines)
    return tables


def render_csv(rows):
    c.public_guard(rows)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=keys, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    text = stream.getvalue()
    c.require('\r' not in text, 'CSV_MUST_HAVE_LF_ONLY')
    return text


def generate(p0_result, p1_result=None):
    """Export only public JSON, retaining source hashes before and after writes."""
    c.require(p0_result['status'] == 'COMPLETE', 'COMPLETE_P0_REQUIRED_FOR_EXPORT')
    original = {}
    for name in P0_NAMES:
        path = c.PUBLIC / name
        digest = c.sha(path)
        c.require(digest == p0_result['public_sha256'][name], 'P0_PUBLIC_INPUT_CHANGED_' + name)
        original[name] = digest
    data, scores, decomposition = (c.read(c.PUBLIC / name) for name in P0_NAMES)
    units = full = None
    if p1_result is not None:
        names = ('P1_FIT_RECEIPTS.json', 'FULL_BASELINE_VALIDATION_REPLAY.json')
        units, full = (c.read(c.PUBLIC / name) for name in names)
        c.require(c.canonical_sha(units) == c.canonical_sha(p1_result['units'])
                  and c.canonical_sha(full) == c.canonical_sha(p1_result['full_baselines']), 'P1_PUBLIC_RESULT_IDENTITY_CHANGED')
        original.update({name: c.sha(c.PUBLIC / name) for name in names})
    tables = collect_tables(data, scores, decomposition, units=units, full_baselines=full)
    outputs = {}
    for name, rows in tables.items():
        path = c.PUBLIC / name
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + '.tmp')
        temporary.write_text(render_csv(rows), encoding='utf-8', newline='')
        temporary.replace(path)
        outputs[name] = {'rows': len(rows), 'sha256': c.sha(path)}
    c.require(all(c.sha(c.PUBLIC / name) == digest for name, digest in original.items()), 'JSON_CHANGED_DURING_CSV_EXPORT')
    result = {'status': 'COMPLETE', 'source_public_json_sha256': original, 'outputs': outputs,
        'private_predictions_or_labels_read': False, 'new_fits': 0, 'new_optimizer_updates': 0,
        'P1_exported': p1_result is not None,
        'test_prefix_statistics_used_for_routing': False, 'invented_standard_deviations': False,
        'scope': 'serialization of existing authenticated public aggregates; no score or model selection changes'}
    c.public_guard(result)
    c.write(c.PUBLIC / 'CSV_EXPORTS.json', result)
    return result

"""Frozen-cache P0 descriptions; no estimator fitting or neural execution.

All coordinate intervals are inclusive stored record coordinates.  Test results
remain historical descriptions, and are never passed to a model selector.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import common as c

MODELS = ('Ridge_S_A', 'Ridge_RAW_A', 'HierMamba_Direct_A', 'HierMamba_Flow_A')
ERROR_SCALE = .2


def _digest(value):
    return c.canonical_sha(str(value))


def _stats(values):
    values = np.asarray([x for x in values if x is not None], dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return {'n': 0, 'status': 'NOT_ESTIMABLE'}
    return {'n': int(len(values)), 'mean': float(values.mean()),
            'min': float(values.min()), 'median': float(np.median(values)),
            'p90': float(np.quantile(values, .9)), 'max': float(values.max())}


def _slice(bounds):
    return slice(int(bounds[0]) - 1, int(bounds[1]))


def joint_population(mask, windows):
    """One fixed battery set, independent of predictions and future values."""
    mask = np.asarray(mask, dtype=bool)
    finite = [bounds for name, bounds in windows.items() if name != 'full']
    c.require(len(finite) == 4, 'FOUR_FINITE_WINDOWS_REQUIRED')
    return np.logical_and.reduce([mask[:, _slice(bounds)].any(1) for bounds in finite])


def prefix_summary(pack, native_cells, metadata_rows, *, source, split, role, blocks):
    """Use original physical-unit caches, never fold-standardised RAW."""
    cells = []
    for cell_id, group in zip(pack['ids'].astype(str), pack['split_groups'].astype(str)):
        native = native_cells[cell_id]
        a, m = native['arrays'], native['metadata']
        info = metadata_rows.get(cell_id, {})
        sm = np.asarray(a['soh_mask'], bool)
        soh = np.asarray(a['soh_real'], np.float64)
        pm = np.asarray(a['point_mask'], bool)
        raw = np.asarray(a['RAW'], np.float64)
        c.require(pm.shape == (100, 2, 150) and raw.shape == (100, 2, 3, 150), 'NATIVE_PREFIX_SHAPE')
        c.require(np.isfinite(raw.transpose(0, 1, 3, 2)[pm]).all(), 'NONFINITE_OBSERVED_RAW')
        anchor = float(np.asarray(a['anchor_encoded'])) * .2 + .8
        c.require(sm[-1] and abs(anchor - soh[-1]) < 1e-6, 'NATIVE_ANCHOR_INCOHERENT')
        coverage = []
        for lo, hi in blocks:
            for phase, phase_name in enumerate(('charge', 'discharge')):
                valid = pm[lo - 1:hi, phase]
                values = raw[lo - 1:hi, phase]
                for channel, name in enumerate(('V', 'I', 'Q')):
                    coverage.append({'block': [lo, hi], 'phase': phase_name, 'channel': name,
                                     'observed_points': int(valid.sum()), 'possible_points': int(valid.size),
                                     'values': _stats(values[:, channel][valid])})
        cells.append({'battery_id': cell_id, 'split_group_id': group,
                      'physical_cell_id': info.get('physical_cell_id'),
                      'nominal_capacity_Ah': m.get('nominal_capacity_Ah'),
                      'SOH_denominator_Ah': float(m['nominal_capacity_Ah']) * float(m['DoD']),
                      'SOH_denominator_definition': m.get('denominator'), 'upstream_DoD': m.get('DoD'),
                      'SOH100': float(soh[-1]), 'valid_prefix_SOH': int(sm.sum()),
                      'SOH100_minus_SOH1': float(soh[-1] - soh[0]) if sm[0] else None,
                      'coverage': coverage, 'metadata': info})
    rows = []
    for group in (None, *sorted(set(pack['split_groups'].astype(str)))):
        members = [x for x in cells if group is None or x['split_group_id'] == group]
        row = {'source': source, 'split': split, 'role': role,
               'scope': 'role' if group is None else 'protocol_group',
               'group_sha256': None if group is None else _digest(group),
               'canonical_cells': len(members),
               'physical_identity_known': sum(x['physical_cell_id'] is not None for x in members),
               'physical_cells': len({x['physical_cell_id'] for x in members})
               if all(x['physical_cell_id'] is not None for x in members) else None,
               'groups': len({x['split_group_id'] for x in members}),
               'SOH100': _stats([x['SOH100'] for x in members]),
               'SOH100_minus_SOH1': _stats([x['SOH100_minus_SOH1'] for x in members]),
               'valid_prefix_SOH': _stats([x['valid_prefix_SOH'] for x in members]),
               'nominal_capacity_Ah': _stats([x['nominal_capacity_Ah'] for x in members]),
               'SOH_denominator_Ah': _stats([x['SOH_denominator_Ah'] for x in members]),
               'upstream_DoD_not_legal_metadata': _stats([x['upstream_DoD'] for x in members])}
        row['known_metadata'] = {}
        for field in ('charge_rate_1_C', 'charge_rate_2_C', 'discharge_rate_C', 'switch_soc', 'fast_charge_end_soc'):
            values = [x['metadata'].get(field) for x in members]
            row['known_metadata'][field] = {'values': _stats(values), 'missing_cells': sum(v is None for v in values)}
        row['protocol_families'] = dict(Counter(x['metadata'].get('protocol_family', 'UNKNOWN') for x in members))
        row['RAW_coverage'] = []
        for index in range(len(members[0]['coverage'])):
            items = [x['coverage'][index] for x in members]
            values = [x['values']['mean'] for x in items if x['values']['n']]
            numerator = sum(x['observed_points'] for x in items)
            denominator = sum(x['possible_points'] for x in items)
            row['RAW_coverage'].append({**{k: items[0][k] for k in ('block', 'phase', 'channel')},
                               'observed_points': numerator, 'possible_points': denominator,
                               'coverage': numerator / denominator if denominator else None,
                               'cell_mean_observed_value': _stats(values)})
        rows.append(row)
    return rows, cells


def support_tables(packs, *, source, split, segments, query_cycles):
    q = np.asarray(query_cycles, dtype=np.int64)
    indices = q - 1
    c.require(len(q) == 128 and np.all(np.diff(q) > 0), 'FROZEN_QUERY_GRID_REQUIRED')
    query_rows, segment_rows = [], []
    for j, cycle in enumerate(q):
        row = {'source': source, 'split': split, 'cycle': int(cycle)}
        for role, pack in packs.items():
            valid = pack['target_mask'][:, indices[j]]
            row['n_' + role] = int(valid.sum())
            row['groups_' + role] = len(set(pack['split_groups'][valid].astype(str)))
        query_rows.append(row)
    trained = q[np.asarray(packs['train']['target_mask'])[:, indices].any(0)]
    for role, pack in packs.items():
        mask = np.asarray(pack['target_mask'], bool)
        for name, bounds in segments.items():
            lo, hi = map(int, bounds)
            dense = mask[:, lo - 1:hi]
            inq = (q >= lo) & (q <= hi)
            qm = mask[:, indices[inq]]
            coords = np.nonzero(dense)[1] + lo
            nearest_any = q[np.abs(coords[:, None] - q).argmin(1)] if len(coords) else np.empty(0, int)
            distance = np.abs(coords[:, None] - trained).min(1) if len(coords) and len(trained) else []
            segment_rows.append({'source': source, 'split': split, 'role': role, 'segment': name,
                'coordinates': [lo, hi], 'status': 'ESTIMABLE' if dense.any() else 'NOT_ESTIMABLE',
                'dense_points': int(dense.sum()), 'dense_cells': int(dense.any(1).sum()),
                'dense_groups': len(set(pack['split_groups'][dense.any(1)].astype(str))),
                'canonical_query_nodes': int(inq.sum()), 'supervised_query_cells_nodes': int(qm.sum()),
                'supervised_query_cells': int(qm.any(1).sum()),
                'supervised_query_nodes': int(qm.any(0).sum()),
                'trained_query_nodes_in_segment': int(((trained >= lo) & (trained <= hi)).sum()),
                'nearest_trained_query_distance_record_offsets': _stats(distance),
                'points_nearest_canonical_query_has_no_training_support': int((~np.isin(nearest_any, trained)).sum()),
                'points_beyond_max_trained_query': int((coords > trained.max()).sum()) if len(trained) else int(len(coords)),
                'points_before_min_trained_query': int((coords < trained.min()).sum()) if len(trained) else int(len(coords))})
    return {'source': source, 'split': split, 'query_rows': query_rows, 'segments': segment_rows,
            'trained_query_nodes': int(len(trained)), 'zero_train_query_nodes': int(len(q) - len(trained)),
            'minimum_trained_query': int(trained.min()) if len(trained) else None,
            'maximum_trained_query': int(trained.max()) if len(trained) else None}


def interpolate(queries, query_cycles):
    q = np.asarray(queries, np.float64)
    grid = np.asarray(query_cycles, int) - 1
    at = np.arange(100, 5000)
    right = np.searchsorted(grid, at, side='left').clip(1, 127)
    left = right - 1
    weight = (at - grid[left]) / (grid[right] - grid[left])
    result = np.zeros((len(q), 5000), np.float64)
    result[:, 100:] = q[:, left] * (1. - weight) + q[:, right] * weight
    return result


def _validated_archive(archive, pack, query_cycles):
    for field in ('ids', 'sources', 'split_groups', 'anchor', 'target_encoded', 'target_mask'):
        c.require(np.array_equal(archive[field], pack[field]), 'PREDICTION_SUPPORT_OR_IDENTITY_CHANGED_' + field)
    c.require(np.array_equal(archive['query_cycles'], query_cycles), 'PREDICTION_QUERY_GRID_CHANGED')
    replay = interpolate(archive['queries'], query_cycles)
    if 'prediction' in archive:
        c.require(np.array_equal(replay[:, 100:], archive['prediction'][:, 100:]), 'FROZEN_INTERPOLATION_MISMATCH')
    archive['prediction'] = replay
    c.require(np.isfinite(replay).all(), 'NONFINITE_PREDICTIONS')
    return archive


def score_archive(archive, spec, rule_lock):
    mask = np.asarray(archive['target_mask'], bool)
    prediction = np.asarray(archive['prediction'], np.float64)
    target = np.asarray(archive['target_encoded'], np.float64)
    c.require(mask.shape == target.shape == prediction.shape, 'SCORING_SHAPE_CHANGED')
    c.require(np.isfinite(target[mask]).all() and np.isfinite(prediction[mask]).all(), 'NONFINITE_SCORED_VALUES')
    joint = joint_population(mask, rule_lock['score_windows'])
    cells, groups = [], []
    for population, selected in (('all', np.ones(len(mask), bool)), ('JOINT_FIXED', joint)):
        for window, bounds in rule_lock['score_windows'].items():
            sl = _slice(bounds)
            for i in np.flatnonzero(selected):
                valid = mask[i, sl]
                error = ERROR_SCALE * (prediction[i, sl][valid] - target[i, sl][valid])
                cells.append({**spec, 'population': population, 'window': window,
                              'battery_id': str(archive['ids'][i]), 'split_group_id': str(archive['split_groups'][i]),
                              'points': int(valid.sum()), 'status': 'ESTIMABLE' if valid.any() else 'NOT_ESTIMABLE',
                              'mae': float(np.abs(error).mean()) if valid.any() else None,
                              'rmse': float(np.sqrt(np.square(error).mean())) if valid.any() else None,
                              'bias': float(error.mean()) if valid.any() else None})
            group_ids = sorted({r['split_group_id'] for r in cells if r['population'] == population and r['window'] == window})
            for group in group_ids:
                items = [r for r in cells if r['population'] == population and r['window'] == window and r['split_group_id'] == group]
                supported = [x for x in items if x['points']]
                groups.append({**spec, 'population': population, 'window': window, 'group_sha256': _digest(group),
                               'status': 'ESTIMABLE' if supported else 'NOT_ESTIMABLE',
                               'registered_batteries': len(items), 'batteries': len(supported),
                               'unsupported_batteries': len(items) - len(supported),
                               'points': sum(x['points'] for x in items),
                               **{k: float(np.mean([x[k] for x in supported])) if supported else None
                                  for k in ('mae', 'rmse', 'bias')}})
    return cells, groups


def condition_error_decomposition(archive, spec, windows, physical_ids):
    """A within-protocol error decomposition, not physical-state identification."""
    result = []
    groups = archive['split_groups'].astype(str)
    for group in sorted(set(groups)):
        idx = np.flatnonzero(groups == group)
        physical = [physical_ids.get(str(archive['ids'][i])) for i in idx]
        eligible = len(idx) >= 2 and None not in physical and len(set(physical)) == len(physical)
        for window, bounds in windows.items():
            base = {**spec, 'window': window, 'group_sha256': _digest(group), 'cells': len(idx),
                    'distinct_physical_cells': len(set(physical)) if None not in physical else None,
                    'mechanism_evidence': spec.get('role') == 'source_validation'}
            if not eligible:
                result.append({**base, 'status': 'NOT_ESTIMABLE', 'reason': 'singleton_or_unknown_or_duplicated_physical_identity', 'common_points': 0})
                continue
            sl = _slice(bounds)
            shared = archive['target_mask'][idx, sl].all(0)
            if not shared.any():
                result.append({**base, 'status': 'NOT_ESTIMABLE', 'reason': 'empty_all_members_shared_coordinates', 'common_points': 0})
                continue
            error = ERROR_SCALE * (archive['prediction'][idx, sl][:, shared] - archive['target_encoded'][idx, sl][:, shared])
            group_mean = error.mean(0)
            centered = error - group_mean[None]
            total, common, residual = float(np.square(error).mean()), float(np.square(group_mean).mean()), float(np.square(centered).mean())
            c.require(abs(total - common - residual) < 1e-12, 'MSE_DECOMPOSITION_IDENTITY_FAILED')
            result.append({**base, 'status': 'ESTIMABLE', 'common_points': int(shared.sum()),
                           'cell_points': int(shared.sum() * len(idx)), 'mse_total': total,
                           'mse_common': common, 'mse_centered': residual,
                           'mae_total': float(np.abs(error).mean()), 'mae_common': float(np.abs(group_mean).mean()),
                           'mae_centered': float(np.abs(centered).mean()), 'bias': float(error.mean()),
                           'common_MSE_fraction': common / total if total else None,
                           'MSE_identity_absolute_residual': abs(total - common - residual)})
    return result


def hierarchical_summary(group_rows, metrics=('mae', 'rmse', 'bias')):
    """Groups -> source -> G -> seed.  No pooling of prediction arrays."""
    by_unit = defaultdict(list)
    for row in group_rows:
        key = tuple(row[k] for k in ('source', 'role', 'model', 'split', 'seed', 'population', 'window'))
        by_unit[key].append(row)
    units = []
    for key, rows in by_unit.items():
        supported = [x for x in rows if x['batteries']]
        units.append({**dict(zip(('source', 'role', 'model', 'split', 'seed', 'population', 'window'), key)),
                      'status': 'ESTIMABLE' if supported else 'NOT_ESTIMABLE',
                      'registered_groups': len(rows), 'groups': len(supported),
                      'unsupported_groups': len(rows) - len(supported),
                      'registered_batteries': sum(x.get('registered_batteries', x['batteries']) for x in rows),
                      'batteries': sum(x['batteries'] for x in rows),
                      'points': sum(x['points'] for x in rows),
                      **{m: float(np.mean([x[m] for x in supported])) if supported else None for m in metrics}})
    summaries = []
    for key in sorted({tuple(u[k] for k in ('source', 'role', 'model', 'population', 'window')) for u in units}):
        rows = [u for u in units if tuple(u[k] for k in ('source', 'role', 'model', 'population', 'window')) == key]
        seed_means = [{m: float(np.mean([u[m] for u in rows if u['seed'] == seed and u[m] is not None]))
                      if any(u['seed'] == seed and u[m] is not None for u in rows) else None for m in metrics}
                      for seed in sorted({r['seed'] for r in rows}, key=lambda s: -1 if s is None else s)]
        summaries.append({**dict(zip(('source', 'role', 'model', 'population', 'window'), key)),
                          **{m: float(np.mean([x[m] for x in seed_means if x[m] is not None]))
                             if any(x[m] is not None for x in seed_means) else None for m in metrics},
                          'unsupported_split_seed_units': sum(r['status'] == 'NOT_ESTIMABLE' for r in rows),
                          'split_seed_units': len(rows), 'seeds': sorted({r['seed'] for r in rows}, key=lambda s: -1 if s is None else s),
                          'splits': sorted({r['split'] for r in rows}),
                          'battery_role_occurrences_not_independent_cells': sum(x['batteries'] for x in rows),
                          'point_role_occurrences': sum(x['points'] for x in rows)})
    return {'by_split_seed': units, 'overall': summaries}


def paired_comparisons(cell_rows, group_rows):
    contrasts = (('Ridge_RAW_A', 'Ridge_S_A'), ('HierMamba_Flow_A', 'HierMamba_Direct_A'),
                 ('HierMamba_Flow_A', 'Ridge_RAW_A'))
    by_key = defaultdict(dict)
    cell_key = defaultdict(dict)
    for r in group_rows:
        by_key[(r['source'], r['role'], r['split'], r['population'], r['window'], r['model'], r['seed'])][r['group_sha256']] = r
    for r in cell_rows:
        cell_key[(r['source'], r['role'], r['split'], r['population'], r['window'], r['model'], r['seed'])][r['battery_id']] = r
    output = []
    for key, candidate_groups in by_key.items():
        source, role, split, population, window, model, seed = key
        for candidate, control in contrasts:
            if model != candidate:
                continue
            control_seed = None if control.startswith('Ridge') else seed
            other_key = (source, role, split, population, window, control, control_seed)
            if other_key not in by_key:
                continue
            control_groups = by_key[other_key]
            c.require(set(candidate_groups) == set(control_groups), 'PAIRED_GROUP_SUPPORT_MISMATCH')
            group_pairs = []
            for group, x in candidate_groups.items():
                y = control_groups[group]
                c.require((x['batteries'], x['points']) == (y['batteries'], y['points']), 'PAIRED_POINT_DENOMINATOR_MISMATCH')
                if x['mae'] is not None:
                    group_pairs.append({'group_sha256': group, 'candidate_mae': x['mae'], 'control_mae': y['mae'],
                                        'gain': y['mae'] - x['mae'], 'batteries': x['batteries'], 'points': x['points']})
            xs, ys = cell_key[key], cell_key[other_key]
            c.require(set(xs) == set(ys), 'PAIRED_BATTERY_SUPPORT_MISMATCH')
            supported = [i for i in xs if xs[i]['points']]
            output.append({'source': source, 'role': role, 'split': split, 'seed': seed,
                           'population': population, 'window': window, 'candidate': candidate, 'control': control,
                           'status': 'ESTIMABLE' if group_pairs else 'NOT_ESTIMABLE',
                           'candidate_mae': float(np.mean([x['candidate_mae'] for x in group_pairs])) if group_pairs else None,
                           'control_mae': float(np.mean([x['control_mae'] for x in group_pairs])) if group_pairs else None,
                           'gain': float(np.mean([x['gain'] for x in group_pairs])) if group_pairs else None,
                           'groups': len(group_pairs), 'improved_groups': sum(x['gain'] > 0 for x in group_pairs),
                           'batteries': len(supported), 'improved_batteries': sum(xs[i]['mae'] < ys[i]['mae'] for i in supported),
                           'group_pairs': group_pairs})
    return output


def _metadata_inventory():
    rows, receipts = {}, []
    support = c.COND_PUBLIC / 'SPLIT_DESIGN_SUPPORT.json'
    committed = c.ROOT / 'results/condition_generalization_20261028/SPLIT_DESIGN_SUPPORT.json'
    c.require(c.sha(support) == c.sha(committed), 'CONDITION_METADATA_SUPPORT_CHANGED')
    census = c.COND_PRIVATE / 'CONDITION_CENSUS.json'
    c.require(c.sha(census) == c.read(support)['private_artifact_sha256']['CONDITION_CENSUS.json'], 'CONDITION_CENSUS_CHANGED')
    for row in c.read(census):
        if row['source_dataset'] == 'ISU_ILCC':
            rows[row['battery_id']] = row
    receipts.append({'role': 'ISU_static_metadata', 'sha256': c.sha(census)})
    kernel_lock = c.ROOT / 'report/regularized_nonlinear_matr_v1/RESEARCH_LOCK.json'
    manifest = c.KERNEL_PRIVATE / 'DATA_MANIFEST.json'
    c.require(c.sha(manifest) == c.read(kernel_lock)['data_manifest_sha256'], 'KERNEL_MANIFEST_CHANGED')
    cohort = c.KERNEL_PRIVATE / 'matr/COHORT.json'
    c.require(c.sha(cohort) == c.read(manifest)['MATR_cohort_sha256'], 'MATR_COHORT_METADATA_CHANGED')
    for row in c.read(cohort)['rows']:
        m = row['metadata']
        rows[row['battery_id']] = {**row, 'charge_rate_1_C': m[0], 'charge_rate_2_C': m[1],
                                   'switch_soc': m[2], 'fast_charge_end_soc': .8,
                                   'discharge_rate_C': 4., 'nominal_capacity_Ah': 1.1,
                                   'static_discharge_rate_provenance': 'original_MATR_methods_as_recorded_in_authenticated_scope'}
    receipts.append({'role': 'MATR_static_metadata', 'sha256': c.sha(cohort)})
    return rows, receipts


def _reference_specs():
    """Authenticate the frozen selection seals, each archive and NN val cache."""
    specs, unavailable = [], []
    for source, prefix, subdir in (('ISU_ILCC', 'ISU', ''), ('MATR', 'MATR', 'MATR_P3')):
        seal_path = c.V1_PUBLIC / (prefix + '_SELECTION_COMPLETE.json')
        seal_base = c.ROOT / 'results/battery_mamba_prefix_future_v1' / (prefix + '_SELECTION_COMPLETE.json')
        c.require(c.sha(seal_path) == c.sha(seal_base), 'OLD_SELECTION_SEAL_CHANGED')
        seal = c.read(seal_path)
        selected = {(x['split'], x['model'], x.get('seed')): x for x in seal['readout_units']}
        manifest_path = c.V1_PRIVATE / (prefix + '_TEST_ARCHIVE_MANIFEST.json')
        c.require(c.PREANALYSIS_LOCK.exists(), 'PREANALYSIS_REQUIRED')
        for item in c.read(manifest_path):
            if item['model'] not in MODELS or item.get('budget') != 'A':
                continue
            key = (item['split'], item['model'], item.get('seed'))
            c.require(key in selected and selected[key]['status'] == 'COMPLETE', 'ARCHIVE_NOT_FROZEN_SELECTED')
            p = Path(item['path']).resolve()
            c.require(p.is_relative_to(c.V1_PRIVATE.resolve()) and c.sha(p) == item['sha256'], 'OLD_TEST_ARCHIVE_CHANGED')
            spec = {'source': source, 'split': item['split'], 'model': item['model'], 'seed': item.get('seed'),
                    'budget': 'A', 'role': 'historical_test', 'path': str(p), 'sha256': item['sha256'],
                    'provenance': 'REUSED_SEALED_PREDICTION'}
            specs.append(spec)
            if item['model'].startswith('Hier'):
                run_dir = c.V1_PRIVATE / 'runs' / f"{item['split']}__{item['model']}__seed{item['seed']}"
                receipt = c.read(run_dir / 'receipt.json')
                c.require(receipt['selected_checkpoint_sha256'] == selected[key]['selected_checkpoint_sha256'], 'OLD_NN_SELECTED_CHECKPOINT_MISMATCH')
                val = run_dir / 'source_val.npz'
                digest = receipt['private_artifact_sha256']['source_val.npz']
                c.require(c.sha(val) == digest, 'OLD_NN_VAL_CACHE_CHANGED')
                specs.append({**spec, 'role': 'source_validation', 'path': str(val), 'sha256': digest})
        present = {(x['split'], x['model'], x['seed']) for x in specs if x['source'] == source and x['role'] == 'historical_test'}
        for split in (('G1', 'G2') if source == 'ISU_ILCC' else ('MG1', 'MG2')):
            for model in MODELS:
                for seed in ((42, 3407) if model.startswith('Hier') else (None,)):
                    if (split, model, seed) not in present:
                        unavailable.append({'source': source, 'split': split, 'model': model, 'seed': seed,
                                            'role': 'historical_test', 'status': 'UNAVAILABLE', 'reason': 'no_authenticated_frozen_selected_archive'})
    return specs, unavailable


def _clean_spec(spec):
    return {k: spec[k] for k in ('source', 'split', 'model', 'seed', 'budget', 'role')}


def replay_validation_baselines():
    """Only certified old selected coefficients; no fit or alpha re-selection."""
    from . import ridge
    specs = []
    for split in ('G1', 'G2'):
        for result in ridge.replay_full_baselines(split):
            path = c.PRIVATE / 'full_baseline_replay' / split / result['family'] / 'selected_validation.npz'
            specs.append({'source': 'ISU_ILCC', 'split': split, 'model': result['model'], 'seed': None,
                          'budget': 'A', 'role': 'source_validation', 'path': str(path),
                          'sha256': result['selected_validation_sha256'],
                          'provenance': 'REPLAYED_FROM_AUTHENTICATED_FROZEN_COEFFICIENTS'})
    data_manifest = c.read(c.KERNEL_PRIVATE / 'DATA_MANIFEST.json')
    c.require(c.sha(c.KERNEL_PRIVATE / 'DATA_MANIFEST.json') == c.read(
        c.ROOT / 'report/regularized_nonlinear_matr_v1/RESEARCH_LOCK.json')['data_manifest_sha256'], 'KERNEL_MANIFEST_CHANGED')
    matr_manifest = c.KERNEL_PRIVATE / 'matr/DATA_MANIFEST.json'
    c.require(c.sha(matr_manifest) == data_manifest['MATR_manifest_sha256'], 'MATR_FEATURE_MANIFEST_CHANGED')
    for split in ('MG1', 'MG2'):
        manifest = c.read(c.authenticated(c.KERNEL_PRIVATE, c.read(matr_manifest)['splits'][split]))
        features = c.load_npz(c.authenticated(c.KERNEL_PRIVATE, manifest['roles']['val']))
        pack = c.load_role(split, 'val')
        for key in ('ids', 'sources', 'split_groups', 'anchor', 'target_encoded', 'target_mask'):
            c.require(np.array_equal(features[key], pack[key]), 'MATR_BASELINE_VAL_IDENTITY_CHANGED_' + key)
        guard_path = c.KERNEL_PRIVATE / 'guards' / ('MATR_' + split + '.json')
        guard = c.read(guard_path)
        j0 = np.asarray(guard['j0_indices'], np.int64)
        for family, dim in (('S', 520), ('RAW', 880)):
            model = 'Ridge_' + family + '_A'
            directory = c.V1_PRIVATE / 'baselines' / split
            receipt = c.read(directory / (model + '_receipt.json'))
            coefficients = directory / (model + '.npz')
            c.require(c.sha(coefficients) == receipt['coefficient_sha256'] and
                      c.sha(guard_path) == receipt['guard_sha256'], 'MATR_FROZEN_COEFFICIENT_OR_GUARD_CHANGED')
            saved = c.load_npz(coefficients)
            index = int(saved['selected_index'])
            c.require(index == receipt['selected_index'] and float(saved['alpha_grid'][index]) == receipt['selected_alpha'],
                      'MATR_SELECTED_ALPHA_CHANGED')
            c.require(np.array_equal(saved['query_cycles'], c.query_cycles()), 'MATR_QUERY_GRID_CHANGED')
            X = features['features'][:, :dim].astype(np.float64, copy=True)
            columns = j0[j0 < dim]
            X[:, columns] = 0.
            c.require(not saved['coefficients'][:, :, columns].any(), 'MATR_GUARD_NONZERO_COEFFICIENT')
            q = X @ saved['coefficients'][index].T + saved['intercepts'][index][None] + pack['anchor'].astype(np.float64)[:, None]
            risks = ridge.score_windows(q, pack)
            c.require(abs(risks['full']['mae'] - receipt['validation']['full']['mae']) <= 1e-12,
                      'MATR_SELECTED_VALIDATION_RISK_CHANGED')
            path = c.PRIVATE / 'full_baseline_replay' / split / family / 'selected_validation.npz'
            ridge._selected_archive(path, q, pack)
            provenance = {'source': 'MATR', 'split': split, 'model': model, 'seed': None, 'budget': 'A',
                          'role': 'source_validation', 'path': str(path), 'sha256': c.sha(path),
                          'provenance': 'REPLAYED_FROM_AUTHENTICATED_FROZEN_COEFFICIENTS'}
            c.write(path.with_name('receipt.json'), {'status': 'COMPLETE', 'selected_index': index,
                    'selected_alpha': receipt['selected_alpha'], 'coefficient_sha256': c.sha(coefficients),
                    'guard_sha256': c.sha(guard_path), 'old_receipt_sha256': c.sha(directory / (model + '_receipt.json')),
                    'validation_full_native_MAE': risks['full']['mae'], 'selected_validation_sha256': c.sha(path),
                    'new_Ridge_grids': 0, 'new_alpha_selection': False, 'new_neural_training': 0})
            specs.append(provenance)
    c.write(c.PRIVATE / 'P0_RIDGE_VALIDATION_MANIFEST.json', specs)
    return specs


def run(rule_lock, *, ridge_validation_specs=None):
    """Run once after frozen rules and authenticated coefficient replays exist.

    ``ridge_validation_specs`` are supplied by the deterministic replay owner;
    each has path+sha256+source/split/model/seed=None/budget=A/role=source_validation.
    No coefficient inference, fit, alpha selection or neural call occurs here.
    """
    c.require(c.PREANALYSIS_LOCK.exists() and rule_lock == c.read(c.PREANALYSIS_LOCK), 'EXACT_FROZEN_RULES_REQUIRED')
    c.require(rule_lock['new_optimizer_updates'] == 0, 'P0_ZERO_UPDATES_REQUIRED')
    metadata, metadata_receipts = _metadata_inventory()
    specs, unavailable = _reference_specs()
    if ridge_validation_specs is None:
        ridge_validation_specs = replay_validation_baselines()
    for spec in ridge_validation_specs:
        c.require(spec['model'] in ('Ridge_S_A', 'Ridge_RAW_A') and spec['role'] == 'source_validation'
                  and spec['seed'] is None and spec['budget'] == 'A', 'RIDGE_REPLAY_INFORMATION_OR_ROLE_CHANGED')
        c.require(c.sha(spec['path']) == spec['sha256'], 'RIDGE_VALIDATION_REPLAY_CHANGED')
        specs.append(spec)
    native_cache, packs, prefix_rows, private_cells, supports = {}, {}, [], [], []
    for split in c.ALL_SPLITS:
        source = 'MATR' if split.startswith('MG') else 'ISU_ILCC'
        packs[split] = {role: c.load_role(split, role) for role in ('train', 'val', 'test')}
        for role, pack in packs[split].items():
            for cell_id in pack['ids'].astype(str):
                if cell_id not in native_cache:
                    native_cache[cell_id] = c.load_native(cell_id)
            rows, cells = prefix_summary(pack, native_cache, metadata, source=source, split=split,
                                         role=role, blocks=rule_lock['prefix_blocks'])
            prefix_rows.extend(rows)
            private_cells.extend([{**r, 'source': source, 'split': split, 'role': role} for r in cells])
        supports.append(support_tables(packs[split], source=source, split=split,
                        segments=rule_lock['support_segments'], query_cycles=rule_lock['query_cycles']))
    cell_scores, group_scores, decomposition, archive_receipts = [], [], [], []
    physical = {key: value.get('physical_cell_id') for key, value in metadata.items()}
    for spec in specs:
        archive = c.load_npz(spec['path'])
        pack = packs[spec['split']]['test' if spec['role'] == 'historical_test' else 'val']
        archive = _validated_archive(archive, pack, rule_lock['query_cycles'])
        public_spec = _clean_spec(spec)
        cells, groups = score_archive(archive, public_spec, rule_lock)
        cell_scores.extend(cells)
        group_scores.extend(groups)
        decomposition.extend(condition_error_decomposition(archive, public_spec, rule_lock['score_windows'], physical))
        archive_receipts.append({**spec, 'interpolation_exact_replay': True,
                                 'target_mask_sha256': c.array_sha({'target_mask': archive['target_mask']}),
                                 'ids_sha256': c.array_sha({'ids': archive['ids']})})
    summary = hierarchical_summary(group_scores)
    data = {'status': 'COMPLETE', 'rules_sha256': c.sha(c.PREANALYSIS_LOCK),
            'prefix': prefix_rows, 'support': supports,
            'metadata_semantics': {'RAW_units': ['V', 'A', 'Ah'], 'RAW_nominal_Ah_normalized': False,
                'point_mask_shared_across_VIQ': True, 'curve_coordinate': 'phase-local supplied-record time resampling, not certified SOC alignment',
                'SOH': 'max valid supplied-record discharge_Ah/(nominal_Ah*upstream_DoD)',
                'DoD': 'upstream denominator provenance only, not independent legal metadata',
                'metadata_budget_in_model_comparisons': 'A; metadata not supplied',
                'unknown_controls': 'temperature and unrecorded future usage remain unknown; no attribution from source names'},
            'metadata_artifacts': metadata_receipts}
    scores = {'status': 'COMPLETE', 'rules_sha256': c.sha(c.PREANALYSIS_LOCK),
              'native_error': '0.2*(encoded_prediction-encoded_target)',
              'hierarchy': 'point -> cell -> protocol group -> source -> G -> seed; sources separate',
              'RMSE_definition': 'cell pointwise RMSE, then same macro hierarchy; not sqrt of pooled MSE',
              'support_population': rule_lock['joint_definition'], 'test_use': rule_lock['test_use'],
              **summary, 'by_group': group_scores,
              'paired_comparisons': paired_comparisons(cell_scores, group_scores), 'unavailable': unavailable}
    decomp = {'status': 'COMPLETE', 'rules_sha256': c.sha(c.PREANALYSIS_LOCK), 'rows': decomposition,
              'identity': rule_lock['condition_decomposition']['identity'],
              'MAE_components_additive': False, 'singleton_groups_not_estimated': True,
              'mechanism_evidence_role': 'source_validation; historical_test is descriptive only'}
    private = {'metadata': metadata, 'prefix_cells': private_cells, 'cell_scores': cell_scores,
               'archive_receipts': archive_receipts, 'native_cache_loaded_cells': len(native_cache)}
    c.write(c.PRIVATE / 'P0_DETAILS.json', private)
    for name, content in (('P0_DATA_SUPPORT.json', data), ('P0_PREDICTION_SCORES.json', scores),
                          ('P0_CONDITION_DECOMPOSITION.json', decomp)):
        c.public_guard(content)
        c.write(c.PUBLIC / name, content)
    done = {'status': 'COMPLETE', 'rules_sha256': c.sha(c.PREANALYSIS_LOCK),
            'scored_prediction_archives': len(specs), 'neural_forward_calls': 0, 'new_Ridge_fits': 0,
            'new_optimizer_updates': 0, 'old_selected_coefficient_replays_supplied': len(ridge_validation_specs),
            'public_sha256': {name: c.sha(c.PUBLIC / name) for name in
                ('P0_DATA_SUPPORT.json', 'P0_PREDICTION_SCORES.json', 'P0_CONDITION_DECOMPOSITION.json')},
            'private_details_sha256': c.sha(c.PRIVATE / 'P0_DETAILS.json')}
    c.write(c.PUBLIC / 'P0_COMPLETE.json', done)
    return done

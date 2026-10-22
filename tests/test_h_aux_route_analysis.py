"""Invented rows exercise aggregation/gates; never fit, forward or real scoring."""
from copy import deepcopy

import pytest

from scripts.autonomous_research_20261020 import h_aux_route_analysis as a


def synthetic():
    folds = []
    for task_index, task in enumerate(a.TASKS):
        for index in range(8):
            domain = f'synthetic_D{(index + task_index * 2) % 10}'
            folds.append({'fold_id': f'F{len(folds) + 1:03d}', 'task': task, 'held_domain': domain,
                          'roles': {'held': [domain + '_a', domain + '_b']}})
    records = []
    for fold in folds:
        for group in a.GROUPS:
            for seed in ((None,) if group == 'RIDGE' else a.SEEDS):
                value = .9 if group in ('I_MR__S_FUSED', 'J_MR__S_FUSED') else 1.
                if group == 'J_MR__C_BASE': value = 1.2
                if group == 'J_MR__C_FUSED': value = 1.1
                row = {'fold_id': fold['fold_id'], 'task': fold['task'],
                       'held_domain': fold['held_domain'], 'group': group, 'seed': seed, 'cells': []}
                if group in a.ROUTE_GROUPS:
                    row['arm'], row['view'] = group.split('__')
                for uid in fold['roles']['held']:
                    for horizon, (start, stop) in a.WINDOWS.items():
                        row['cells'].append({'battery_id': uid, 'domain': fold['held_domain'],
                            'horizon': horizon, 'support': stop - start,
                            'mae': value, 'rmse': value, 'mape': 100 * value, 'bias': 0.,
                            'mse': value * value, 'level_mse': 0., 'residual_mse': value * value,
                            'cross_term': 0., 'negative_prediction_fraction': 0.})
                records.append(row)
    assert len(records) == 928
    return records, folds


def risk_change(records, group, *, seed=None, horizon=None, value=1.):
    for record in records:
        if record['group'] != group or (seed is not None and record['seed'] != seed):
            continue
        for row in record['cells']:
            if horizon is not None and row['horizon'] != horizon:
                continue
            row.update(mae=value, rmse=value, mape=value * 100, mse=value * value, residual_mse=value * value)


def test_pass_requires_single_candidate_both_seeds_both_controls():
    records, folds = synthetic()
    result = a.analyze(records, folds)
    assert result['gate']['decision'] == 'PASS_FUNCTIONAL_DIRECTION_SCREEN'
    assert result['gate']['eligible_candidates'] == ['I_MR', 'J_MR']
    assert result['overall']['H_STRONG']['full']['mae'] == 1
    assert result['overall']['I_MR__S_FUSED']['full']['mae'] == .9
    assert result['support']['total_records'] == 928
    assert result['support']['background_RIDGE_records'] == 32
    assert not result['support']['ridge_seed_duplication']
    contrast = result['common_functional_contrasts']['overall']['full']
    assert contrast['d_J']['mae'] == pytest.approx(.2)
    assert contrast['s_J']['mae'] == pytest.approx(-.1)
    assert abs(contrast['sum_minus_total']['mae']) < 1e-12


def test_cannot_mix_full_from_one_candidate_and_near_from_another():
    records, folds = synthetic()
    risk_change(records, 'I_MR__S_FUSED', horizon='near_100_150', value=1.03)
    risk_change(records, 'J_MR__S_FUSED', horizon='full', value=1.01)
    result = a.analyze(records, folds)
    assert result['gate']['decision'] == 'STOP_H_AUX_ROUTE_DIRECTION'
    assert result['gate']['eligible_candidates'] == []


def test_one_bad_seed_cannot_be_averaged_away():
    records, folds = synthetic()
    for group in ('I_MR__S_FUSED', 'J_MR__S_FUSED'):
        risk_change(records, group, seed=42, horizon='full', value=.5)
        risk_change(records, group, seed=3407, horizon='full', value=1.01)
    result = a.analyze(records, folds)
    assert result['overall']['I_MR__S_FUSED']['full']['mae'] < 1
    assert not result['gate']['all_checks_pass']


def test_improvement_fraction_averages_risks_before_seed_indicator():
    records, folds = synthetic()
    risk_change(records, 'I_MR__S_FUSED', seed=42, value=.5)
    risk_change(records, 'I_MR__S_FUSED', seed=3407, value=1.1)
    result = a.analyze(records, folds)
    item = result['comparisons']['I_MR__S_FUSED_vs_H_STRONG']['overall']['full']['paired_seed_mean']
    assert item['fraction_task_fold_equal'] == 1  # mean risks .8 < 1, not mean indicators .5.
    assert item['paired_battery_occurrences'] == 64  # seed adds no battery.


def test_isolated_common_base_cannot_drift_from_old_h_baseline():
    records, folds = synthetic()
    risk_change(records, 'I_MR__C_BASE', value=1.001)
    with pytest.raises(a.AnalysisError, match='ISOLATED_COMMON_BASE_DIFFERS'):
        a.analyze(records, folds)


def test_all_missing_near_preserves_rows_and_fails_gate():
    records, folds = synthetic()
    for record in records:
        for row in record['cells']:
            start, stop = a.WINDOWS[row['horizon']]
            row['support'] -= max(0, min(stop, 150) - max(start, 100))
            if row['support'] == 0:
                for metric in a.METRICS:
                    row.pop(metric)
    result = a.analyze(records, folds)
    assert result['overall']['H_STRONG']['near_100_150']['mae'] is None
    assert result['gate']['decision'] == 'STOP_H_AUX_ROUTE_DIRECTION'


@pytest.mark.parametrize('change', ['missing_record', 'duplicate_record', 'seeded_ridge', 'support', 'cohort', 'unknown_view'])
def test_invalid_or_unpaired_records_fail_closed(change):
    records, folds = synthetic()
    if change == 'missing_record': records.pop()
    if change == 'duplicate_record': records[-1] = deepcopy(records[0])
    if change == 'seeded_ridge':
        next(record for record in records if record['group'] == 'RIDGE')['seed'] = 42
    if change == 'support': records[1]['cells'][0]['support'] = 0
    if change == 'cohort': records[0]['cells'][0]['battery_id'] = 'unexpected'
    if change == 'unknown_view': records[0]['view'] = 'a_selected_using_held_labels'
    with pytest.raises(a.AnalysisError):
        a.analyze(records, folds)


def test_old_completion_barrier_alone_cannot_open_new_held_targets(monkeypatch):
    from scripts.autonomous_research_20261020 import finalize_h_aux_route_audit as final
    monkeypatch.setattr(final.c, 'sha', lambda path: 'lock' if path == final.c.LOCK else 'barrier')
    monkeypatch.setattr(final, '_publication', lambda digest: None)
    monkeypatch.setattr(final.c, 'read', lambda path: {
        'status': 'COMPLETE_288_UNITS_416_FITS_UNSCORED', 'lock_sha256': 'old_lock'})
    def forbidden(*args):
        raise AssertionError('old label loader must not be reached')
    monkeypatch.setattr(final.c.legacy, 'load_held_labels_after_barrier', forbidden)
    with pytest.raises(RuntimeError, match='NEW_ALL_SOURCE_COMPLETION_REQUIRED'):
        final.load_held_labels_after_new_barrier({}, 'lock', 'F001', {}, 'barrier')


def test_missing_new_publication_blocks_target_decode(monkeypatch):
    from scripts.autonomous_research_20261020 import finalize_h_aux_route_audit as final
    monkeypatch.setattr(final.c, 'sha', lambda path: 'lock' if path == final.c.LOCK else 'barrier')
    monkeypatch.setattr(final.c, 'read', lambda path: {'sha256': 'wrong', 'remote_head': 'a' * 40})
    with pytest.raises(RuntimeError, match='NEW_SOURCE_BARRIER_PUBLICATION_REQUIRED'):
        final.load_held_labels_after_new_barrier({}, 'lock', 'F001', {}, 'barrier')


def synthetic_prediction_pack():
    import numpy as np
    from scripts.autonomous_research_20261020 import finalize_h_aux_route_audit as final
    inputs = {'ids': np.array(['synthetic_a']), 'domains': np.array(['synthetic_domain']),
              'z100': np.array([.5], np.float32), 'soh_encoded': np.full((1, 100), .5, np.float32)}
    pack = {k: inputs[k].copy() for k in ('ids', 'domains')}
    pack['anchor_encoded'] = inputs['z100'].copy()
    pack['query_positions'] = final.c.old.query_positions().numpy()
    for label in ('common', 'selected'):
        pack[label + '_base'] = np.full((1, 128), .5, np.float32)
        pack[label + '_residual'] = np.full((1, 128), .125, np.float32)
        pack[label + '_fused'] = pack[label + '_base'] + pack[label + '_residual']
        for view in ('base', 'fused'):
            pack[f'{label}_{view}_dense'] = final.c.old.dense_from_queries(pack[f'{label}_{view}'], inputs['soh_encoded'])
    return pack, inputs


def test_saved_prediction_pack_keeps_prefix_and_residual_identity():
    from scripts.autonomous_research_20261020 import finalize_h_aux_route_audit as final
    pack, inputs = synthetic_prediction_pack()
    final.verify_saved_prediction(pack, inputs)
    pack['common_fused'][0, 0] += .01
    with pytest.raises(RuntimeError, match='BASE_PLUS_RESIDUAL_IDENTITY_CHANGED'):
        final.verify_saved_prediction(pack, inputs)


@pytest.mark.parametrize('field', ['target', 'mask', 'future_valid_length'])
def test_future_or_label_fields_refused_in_saved_predictions(field):
    from scripts.autonomous_research_20261020 import finalize_h_aux_route_audit as final
    pack, inputs = synthetic_prediction_pack()
    pack[field] = 0
    with pytest.raises(RuntimeError, match='SCHEMA_CHANGED_OR_TARGET_INCLUDED'):
        final.verify_saved_prediction(pack, inputs)

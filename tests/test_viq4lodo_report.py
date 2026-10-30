"""Synthetic evidence aggregation tests without battery data or fitting."""
import pytest

from scripts.viq4lodo_baselines_attribution import report as r


def row(name, domain, window, mae):
    return {'battery_id': name, 'domain': domain, 'window': window, 'points': 10,
            'MAPE': 100 * mae, 'MAE': mae, 'RMSE': mae,
            'signed_bias': mae, 'level_MSE': mae * mae, 'centered_MSE': 0.}


def test_paired_gain_uses_equal_sources_not_cell_pool():
    base = [row('a', 'one', 'full', 1.), row('b', 'one', 'full', 1.),
            row('c', 'two', 'full', 4.)]
    candidate = [row('a', 'one', 'full', 2.), row('b', 'one', 'full', 2.),
                 row('c', 'two', 'full', 2.)]
    result = r.paired_comparison(candidate, base, 'SOURCE_VAL_PRIMARY', 'fold', 'new', 'old', 'full')
    assert result['control_MAE'] == 2.5
    assert result['candidate_MAE'] == 2.
    assert result['gain_MAE'] == .5
    assert result['MAE_improved_cells'] == 1
    assert result['MAE_worsened_cells'] == 2
    assert result['MAE_improved_fraction'] == pytest.approx(1/3)


def test_pairing_fails_on_changed_cell_support():
    with pytest.raises(RuntimeError, match='SUPPORT_CHANGED'):
        r.paired_comparison([row('a', 's', 'full', 1.)], [row('b', 's', 'full', 1.)],
                           'role', 'fold', 'new', 'old', 'full')


def test_near_far_uses_same_cells_intersection_and_keeps_conflicts():
    base = [row('a', 's', 'near', 1.), row('b', 's', 'near', 1.),
            row('c', 's', 'near', 100.), row('a', 's', 'far1000', 1.), row('b', 's', 'far1000', 1.)]
    candidate = [row('a', 's', 'near', .5), row('b', 's', 'near', 2.),
                 row('c', 's', 'near', 0.), row('a', 's', 'far1000', 2.), row('b', 's', 'far1000', .5)]
    result = r.near_far_comparison(candidate, base, 'role', 'fold', 'new', 'old')[0]
    assert result['joint_cells_appearances'] == 2
    assert result['near_improved_far_worse'] == 1
    assert result['near_worse_far_improved'] == 1
    assert result['near_MAE_gain_same_cells'] == -.25
    assert result['far_MAE_gain_same_cells'] == -.25


def test_no_window_support_keeps_na_and_zero_count():
    result = r.paired_comparison([], [], 'role', 'fold', 'new', 'old', 'tail')
    assert result['paired_cells_appearances'] == 0
    assert result['gain_MAE'] is None
    assert result['MAE_improved_fraction'] is None


def test_old_ridge_and_new_baseline_identity_names():
    assert r._unit_name('HUST', 'RAW_SUMMARY') == 'HUST_RAW_SUMMARY'
    assert r._unit_name('HUST', 'B0') == 'HUST_B0_seed42'
    assert r._unit_name('HUST', 'BatteryMFormer-VIQ') == 'HUST_BatteryMFormer-VIQ_seed42'


def test_four_fold_macro_retains_window_support_counts():
    records = []
    for role in r.ROLES:
        for arm in r.MODELS:
            for i, fold in enumerate(r.c.FOLDS):
                scores = {window: {'cells': i+1, 'points': (i+1)*10,
                    **{metric: (float(i+1) if window != 'tail' or i == 0 else None)
                       for metric in r.METRICS}} for window in r.metrics.WINDOWS}
                records.append({'role': role, 'fold': fold, 'arm': arm, 'scores': scores})
    summary = r.four_fold_summaries(records)
    first = next(row for row in summary if row['role'] == r.ROLES[0] and row['arm'] == r.MODELS[0] and row['window'] == 'full')
    assert first['MAPE'] == 2.5
    assert first['sum_cells_appearances'] == 10
    tail = next(row for row in summary if row['role'] == r.ROLES[0] and row['arm'] == r.MODELS[0] and row['window'] == 'tail')
    assert tail['evaluable_folds'] == 1
    assert tail['MAPE'] == 1.


def test_common_error_profile_keeps_level_and_centered_separate():
    rows = []
    for arm in ('B0', 'B1', *r.c.ARMS):
        rows.append({'role': r.ROLES[0], 'fold': 'HUST', 'domain': 'MATR', 'window': 'full',
                     'arm': arm, 'cells': 2, 'points': 20, 'MAPE': 2., 'MAE': .02,
                     'signed_bias': -.01, 'level_MSE': .0002, 'centered_MSE': .0003})
    result = r.common_error_profiles(rows)[0]
    assert result['all_four_mean_bias_same_nonzero_sign']
    assert result['B0_MSE'] == pytest.approx(.0005)
    assert result['B0_MSE'] != result['B0_signed_bias'] ** 2

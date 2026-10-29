import numpy as np
import pytest
from scripts.signal_only_4lodo_epo import metrics as m, common as c

def test_native_and_equal_source_weighting():
    p = np.ones((3, 5000))
    y = np.zeros_like(p)
    p[2] = 2
    mask = np.ones_like(p, dtype=bool)
    result, rows = m.score(p, y, mask, ['a', 'a', 'b'])
    assert result['full']['MAE'] == pytest.approx(.3)
    assert result['full']['MAPE'] == pytest.approx(37.5)
    assert result['near']['points'] == 300
    assert all(r['level_MSE'] + r['centered_MSE'] == pytest.approx(r['RMSE'] ** 2) for r in rows)

def test_mask_and_query_interpolation():
    y = np.ones((1, 128))
    dense = m.dense_from_queries(y)
    assert dense.shape == (1, 5000)
    np.testing.assert_array_equal(dense, 1)
    mask = np.zeros((1, 5000), bool)
    mask[0, 110] = True
    result, _ = m.score(dense, np.zeros_like(dense), mask, ['a'])
    assert result['full']['points'] == 1
    assert result['far800']['MAE'] is None
    with pytest.raises(RuntimeError):
        m.score(dense, dense, np.zeros_like(mask), ['a'])

def test_resource_gate_needs_both_controls_and_no_target():
    results = {f'{f}_{a}_seed42': {'full': {'MAPE': 10., 'MAE': .03}}
        for f in c.FOLDS for a in c.ARMS}
    for f in c.FOLDS:
        results[f'{f}_B3_seed42']['full'] = {'MAPE': 9., 'MAE': .025}
    assert m.resource_gate(results)['status'] == 'RUN'
    results['MATR_B3_seed42']['full']['MAPE'] = 10.6
    assert m.resource_gate(results)['status'] == 'SKIP'

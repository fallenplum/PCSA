"""Synthetic data only; tests target information boundaries rather than formulas."""
from copy import deepcopy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('eis_features_under_test', Path(__file__).resolve().parents[1]/'scripts/autonomous_research_20261020/eis_strong_baseline_features.py')
f = importlib.util.module_from_spec(spec); spec.loader.exec_module(f)


def product():
    rng = np.random.default_rng(11)
    p = dict(prefix_q=rng.uniform(20,35,(24,21)), prefix_q_mask=np.ones((24,21),bool),
             past_actions=rng.uniform(5,80,(24,20,3)), past_actions_mask=np.ones((24,20,3),bool),
             eis=rng.uniform(1,10,(24,57,2)), eis_mask=np.ones((24,57,2),bool),
             future_actions=rng.uniform(5,80,(24,96,3)), future_actions_mask=np.ones((24,96,3),bool),
             targets=rng.uniform(10,30,(24,96)), target_mask=np.ones((24,96),bool))
    p['prefix_q_mask'][0,1:5] = False
    p['future_actions_mask'][1,-1,:] = False
    return p


def test_unseen_cells_future_labels_and_tail_do_not_change_input_or_scaler():
    p = product(); s = f.fit_scaler(p, list(range(8)))
    before = f.query_features(p, 10, 30, 'HEIS', s)
    z = deepcopy(p)
    z['targets'][:] = -9e8; z['target_mask'][:] = False
    z['future_actions'][10,30:] = 1e8; z['future_actions_mask'][10,30:] = False
    z['prefix_q'][8:] *= 4; z['eis'][8:] *= 10
    s2 = f.fit_scaler(z, list(range(8)))
    for k in s:
        np.testing.assert_array_equal(s[k], s2[k])
    # Retain the recipient prefix/current snapshot when checking the action tail.
    z['prefix_q'][10] = p['prefix_q'][10]; z['eis'][10] = p['eis'][10]
    np.testing.assert_array_equal(before, f.query_features(z, 10, 30, 'HEIS', s2))


def test_masked_zero_fill_is_not_an_observation_and_anchor_stays_prefix():
    p = product(); p['prefix_q_mask'][0,20] = False
    s = f.fit_scaler(p,list(range(8))); x = f.query_features(p,0,96,'H',s)
    assert f.anchor(p,0) == p['prefix_q'][0,19]
    p['prefix_q'][0,1:5] = 9e9; p['prefix_q'][0,20] = 9e9
    s2 = f.fit_scaler(p,list(range(8)))
    for k in s:
        np.testing.assert_array_equal(s[k],s2[k])
    np.testing.assert_array_equal(x,f.query_features(p,0,96,'H',s2))


def test_information_arms_identical_except_114_diagnostic_coordinates():
    p=product(); s=f.fit_scaler(p,list(range(8)))
    h=f.query_features(p,9,16,'H',s); he=f.query_features(p,9,16,'HEIS',s)
    assert h.shape == he.shape == (683,)
    np.testing.assert_array_equal(h[:-114],he[:-114]); assert np.all(h[-114:]==0)
    p['eis'][9]*=3
    np.testing.assert_array_equal(h,f.query_features(p,9,16,'H',s))
    assert not np.array_equal(he[-114:],f.query_features(p,9,16,'HEIS',s)[-114:])


def test_future_missingness_is_not_a_feature_or_compressed_offset():
    p=product(); s=f.fit_scaler(p,list(range(8)))
    a=f.rows(p,[1],'H',s)
    assert a['h'].tolist()==list(range(1,96))
    with pytest.raises(ValueError,match='ACTION_PREFIX'):
        f.query_features(p,1,96,'H',s)
    p['target_mask'][1,4]=False
    a=f.rows(p,[1],'H',s)
    assert 5 not in a['h'] and 6 in a['h']
    assert f.query_features(p,1,6,'H',s).shape==(683,)


def test_folds_keep_whole_cell_one_replica_per_channel_per_fold():
    channels=[str(i//3) for i in range(24)]
    folds=f.fixed_folds(channels)
    np.testing.assert_array_equal(folds,f.fixed_folds(channels))
    for fold in range(3):
        assert (folds==fold).sum()==8
        assert len({channels[i] for i in np.flatnonzero(folds==fold)})==8
    with pytest.raises(ValueError):
        f.fixed_folds(['same']*24)


def test_direct_functions_have_no_population_fit_or_future_dependency():
    p=product(); old=f.direct_predictions(p)
    p['targets']*=20; p['future_actions']*=30; p['eis']*=10
    for k,v in f.direct_predictions(p).items():
        np.testing.assert_array_equal(v,old[k])


def test_predictions_exist_for_missing_labels_without_target_access():
    p=product(); s=f.fit_scaler(p,list(range(8)))
    a=f.prediction_rows(p,[1],'HEIS',s)
    del p['targets']; del p['target_mask']
    b=f.prediction_rows(p,[1],'HEIS',s)
    for k in a:
        np.testing.assert_array_equal(a[k],b[k])
    assert len(a['h'])==95


def test_ols_uses_actual_anchor_record_coordinate_when_stale():
    p=product(); p['prefix_q'][0]=np.arange(21,dtype=float)
    p['prefix_q_mask'][0,20]=False
    assert f.anchor(p,0)==19
    assert f.direct_predictions(p)['prefix_OLS'][0,0]==21

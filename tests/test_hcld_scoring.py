from pathlib import Path
import sys
import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from hcld_scoring import score_queries, dense_prediction, ScoringContext
from hcld_common import interpolate


def labels(n):
    return np.ones((n,5000),np.float32),np.ones((n,5000),bool)


def test_metric_equal_battery_then_equal_domain_not_point_pooling():
    target,mask=labels(3)
    mask[0,101:]=False
    pred=np.stack([np.full(128,1.5),np.full(128,2.5),np.full(128,.5)]).astype(np.float32)
    summary,private=score_queries(pred,target,mask,np.array(['A','A','B']),np.array(['a','b','c']))
    np.testing.assert_allclose(private['mape'],[10.,30.,10.],atol=1e-5)
    assert summary['domain_macro_mape']==pytest.approx(15.,abs=1e-5)
    assert private['support'].tolist()==[1,4900,4900]


def test_horizon_boundary_support_and_nonpositive_target_exclusion():
    target,mask=labels(1)
    target[:,100]=-4. # real SOH 0; excluded only from metric, still sparse loss
    result,private=score_queries(np.ones((1,128),np.float32),target,mask,np.array(['A']))
    assert result['supported_points']==4899
    assert result['horizons']['101_200']['supported_points']==99
    assert result['horizons']['201_500']['supported_points']==300
    assert result['horizons']['501_1000']['supported_points']==500
    assert result['horizons']['1001_plus']['supported_points']==4000
    assert result['query_valid_points']==128


def test_interpolation_uses_float_nodes_not_integer_rounded_queries():
    nodes=np.linspace(100,4999,128,dtype=np.float32)
    pred=dense_prediction(nodes[None])
    np.testing.assert_allclose(pred[0],np.arange(100,5000)/5+.8,atol=1e-4)


def test_cached_numpy_interpolation_matches_deployment_torch_exactly():
    queries=np.random.default_rng(2024).normal(size=(17,128)).astype(np.float32)
    expected=interpolate(torch.from_numpy(queries)).numpy().astype(np.float64)/5.+.8
    np.testing.assert_array_equal(dense_prediction(queries),expected)


def test_target_scoring_context_is_identical_and_rejects_different_labels():
    target,mask=labels(2);query=np.ones((2,128),np.float32);domains=np.array(['A','B'])
    expected,private=score_queries(query,target,mask,domains)
    cached,private_cached=score_queries(query,target,mask,domains,context=ScoringContext(target,mask))
    assert expected==cached
    for key in private:np.testing.assert_array_equal(private[key],private_cached[key])
    with pytest.raises(ValueError,match='different target'):
        score_queries(query,target.copy(),mask,domains,context=ScoringContext(target,mask))


def test_invalid_nan_target_is_ignored_but_nonfinite_prediction_never_skipped():
    target,mask=labels(2)
    mask[:,300:]=False;target[:,300:]=np.nan
    result,_=score_queries(np.ones((2,128),np.float32),target,mask,np.array(['A','B']))
    assert result['supported_points']==400
    assert result['domain_macro_mape']==0.
    bad=np.ones((2,128),np.float32);bad[0,-1]=np.nan
    with pytest.raises(ValueError,match='cannot be skipped'):
        score_queries(bad,target,mask,np.array(['A','B']))


def test_zero_support_explicit_and_duplicate_identity_rejected():
    target,mask=labels(2);mask[1]=False
    result,private=score_queries(np.ones((2,128),np.float32),target,mask,np.array(['A','B']))
    assert result['unsupported_batteries']==1
    assert set(result['by_domain'])=={'A'}
    assert np.isnan(private['mape'][1])
    with pytest.raises(ValueError,match='duplicated'):
        score_queries(np.ones((2,128),np.float32),target,mask,np.array(['A','B']),np.array(['x','x']))
    with pytest.raises(ValueError,match='Full-future'):
        score_queries(np.ones((2,128),np.float32),target[:,:128],mask[:,:128],np.array(['A','B']))

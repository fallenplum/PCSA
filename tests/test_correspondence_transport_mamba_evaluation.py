"""Source-independent checks of identities, barriers and paired statistics."""
import numpy as np
import pytest
from scripts.correspondence_transport_mamba import common as c
from scripts.correspondence_transport_mamba import report
from scripts.correspondence_transport_mamba import evaluate


def test_literal_registry_and_hyphens():
    units=c.units();fresh=[u for u in units if u['action']=='new_train']
    assert len(units)==40 and len(fresh)==24
    assert all(u['name']==f"{u['fold']}_{u['arm']}_seed{u['seed']}" for u in fresh)
    assert {u['seed'] for u in fresh}=={3407,2024}
    assert len({(u['arm'],u['seed'],u['fold']) for u in units})==40


def test_immutable_primary_pair():
    spec=c.read(c.SPEC)
    assert spec['contrasts']['primary']==['CT-FEAT','CT-FULL']
    assert report.CONTRASTS['FULL_VS_FEAT']==('CT-FULL','CT-FEAT')
    assert len(report.CONTRASTS)==4
    assert spec['new_fits']*spec['max_successful_updates_per_fit']==96000


def test_bootstrap_paired_known_difference():
    class Fixed:
        def cells(self,arm,seeds):
            offset={'PM16':4,'PA16-QUERY':3,'CT-NODISP':2,'CT-FEAT':1,'CT-FULL':0}[arm]
            return {fold:{str(i):dict(points=10,domain=fold,MAPE=100+i+offset,MAE=(100+i+offset)/100,RMSE=(100+i+offset)/50) for i in range(3+j)} for j,fold in enumerate(c.FOLDS)}
    out=report.matched_intervals(Fixed())
    for metric,expected in [('MAPE',1),('MAE',.01),('RMSE',.02)]:
        v=out['FULL_VS_FEAT'][metric]
        np.testing.assert_allclose([v['estimate'],v['lower'],v['upper']],expected,atol=1e-12)
    assert out['FULL_VS_FEAT']['MAPE']['primary']
    assert not out['FULL_VS_PM16']['MAPE']['primary']


def test_missing_source_seal_prevents_target(monkeypatch,tmp_path):
    monkeypatch.setattr(c,'PUBLIC',tmp_path)
    with pytest.raises(RuntimeError,match='NEW_TARGET_BEFORE_ALL_24'):
        c.load_data('HUST','test')


def test_analysis_code_cannot_run_without_lock(monkeypatch,tmp_path):
    monkeypatch.setattr(c,'REPORT',tmp_path)
    with pytest.raises(RuntimeError,match='ANALYSIS_IMPLEMENTATION_NOT_FROZEN'):
        evaluate.verify_analysis_lock()


def test_seed_risk_average_is_not_prediction_ensemble(monkeypatch):
    table=report.Tables(c.units())
    for u in c.units():
        value=1. if u['seed']==3407 else 3.
        table.cache[u['name'],'target']=[dict(battery_id='synthetic-cell',domain=u['fold'],window='full',points=5,
            **{m:value for m in report.METRICS})]
    rows=table.cells('CT-FULL',(3407,2024))
    assert all(v['synthetic-cell']['MAPE']==2 for v in rows.values())
    assert all(len(v)==1 for v in rows.values())


def test_synthetic_amplitude_and_position_descriptors_are_distinct():
    from scripts.correspondence_transport_mamba.matching import prefix_correspondence
    raw=np.zeros((1,100,2,150,3),np.float32);mask=np.ones(raw.shape[:-1],bool)
    raw[:,1:]=.1
    amplitude=prefix_correspondence(raw,mask)
    np.testing.assert_allclose(amplitude['ct_features'][:,1,...,:3],.1,rtol=1e-6,atol=1e-7)
    assert not amplitude['ct_features'][...,3].any()
    raw[:]=0;raw[:,0,:,50:90]=1;raw[:,1:,:,60:100]=1
    position=prefix_correspondence(raw,mask)
    assert np.abs(position['ct_features'][:,1,...,3]).max()>0
    assert not np.array_equal(position['ct_w'][:,1],amplitude['ct_w'][:,1])

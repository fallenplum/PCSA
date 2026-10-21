"""Artificial scoring/gate fixtures only: no caches, fits or model execution."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.autonomous_research_20261020 import score_calendar_within_information_oof as s


def prefix(uid,condition=('T1','50','24'),role='train'):
    return SimpleNamespace(uid=uid,condition=condition,role=role,cell_type=condition[0],soc=float(condition[1]),temperature=float(condition[2]))


def fixture(phase='P0',empty=False):
    prefixes=[prefix('a'),prefix('b'),prefix('c',('T2','100','45')),prefix('no_future',('T3','50','60'))]
    aliases={p.condition:'G%03d'%i for i,p in enumerate([prefixes[0],prefixes[2],prefixes[3]])}
    targets={}
    for p in prefixes:
        h=np.array([],np.int64) if empty or p.uid=='no_future' else np.array([10,100,500,1500])
        y=np.array([],float) if not len(h) else np.array([.95,.9,.8,.7])
        targets[p.uid]=SimpleNamespace(uid=p.uid,indices=h,ratio=y,mask=np.ones(len(h),bool))
    predictions={}
    for k,name in enumerate(s.model_keys(phase)):
        predictions[name]={}
        for i,p in enumerate(prefixes):
            grid=np.full(7306,.97)
            target=targets[p.uid]
            grid[target.indices]=target.ratio+(.01+k*.001)*(1+i*.2)
            predictions[name][p.uid]=grid
    return predictions,targets,prefixes,aliases


def gate_fixture(phase='P0',base=.01,new=.0097):
    names=list(s.model_keys(phase))
    if phase=='P1':names+=['MLP_H','MLP_HR']
    models={}
    for name in names:
        candidate=name in ('RIDGE_HR','MLP_HR__seed42','MLP_HR__seed3407','MLP_HR')
        full=new if candidate else base
        models[name]={'windows':{'full':{'overall':{'mae':full,'rmse':.02}},
                                'near':{'overall':{'mae':.0105 if candidate else .01}}}}
    pairs={}
    for a,b in s.comparison_pairs(phase):
        nm=models[a]['windows']['full']['overall']['mae'];bm=models[b]['windows']['full']['overall']['mae']
        pairs[a+'_VS_'+b]={'full':dict(absolute_mae_gain=bm-nm,relative_mae_gain_percent=100*(bm-nm)/bm,
            improved_cell_fraction=.6,improved_condition_fraction=.6,improved_type_fraction=.6)}
    return models,pairs


def test_frozen_gate_inclusive_thresholds_and_strict_controls():
    models,pairs=gate_fixture()
    gate=s.evaluate_gate(models,pairs,'P0')
    assert gate['passed'] and not gate['all_failed_reasons']
    assert all(v for row in gate['pair_gates'].values() for v in row['checks'].values())
    # Equality is allowed for RMSE/near and thresholds, not strong-control superiority.
    models['POOLED_TREND']['windows']['full']['overall']['mae']=.0097
    failed=s.evaluate_gate(models,pairs,'P0')
    assert not failed['passed']
    assert 'MLP_HR__seed42:not_strictly_better_than:POOLED_TREND' in failed['all_failed_reasons']


def test_each_magnitude_coverage_and_risk_boundary_can_stop():
    models,pairs=gate_fixture(new=np.nextafter(.0097,np.inf))
    failed=s.evaluate_gate(models,pairs,'P0')
    assert not failed['pair_gates']['RIDGE_HR_VS_RIDGE_H']['checks']['full_relative_mae_gain_at_least_3pct']
    models,pairs=gate_fixture(base=.005,new=.0048)
    failed=s.evaluate_gate(models,pairs,'P0')
    assert failed['pair_gates']['RIDGE_HR_VS_RIDGE_H']['checks']['full_relative_mae_gain_at_least_3pct']
    assert not failed['pair_gates']['RIDGE_HR_VS_RIDGE_H']['checks']['full_absolute_mae_gain_at_least_0_0003']
    for field in ['improved_cell_fraction','improved_condition_fraction','improved_type_fraction']:
        models,pairs=gate_fixture();pairs['RIDGE_HR_VS_RIDGE_H']['full'][field]=np.nextafter(.6,0.)
        assert not s.evaluate_gate(models,pairs,'P0')['passed']
    models,pairs=gate_fixture();pairs['RIDGE_HR_VS_RIDGE_H']['full']['improved_type_fraction']=4/8
    assert not s.evaluate_gate(models,pairs,'P0')['passed']
    pairs['RIDGE_HR_VS_RIDGE_H']['full']['improved_type_fraction']=5/8
    assert s.evaluate_gate(models,pairs,'P0')['passed']
    for where,metric,value in [('full','rmse',np.nextafter(.02,np.inf)),('near','mae',np.nextafter(.0105,np.inf))]:
        models,pairs=gate_fixture();models['RIDGE_HR']['windows'][where]['overall'][metric]=value
        assert not s.evaluate_gate(models,pairs,'P0')['passed']


def test_p1_requires_old_ridge_new_seed_and_risk_mean_not_any_winner():
    models,pairs=gate_fixture('P1');gate=s.evaluate_gate(models,pairs,'P1')
    assert gate['passed'] and len(gate['pair_gates'])==4 and len(gate['strong_control_gates'])==2
    for key in ['RIDGE_HR_VS_RIDGE_H','MLP_HR__seed42_VS_MLP_H__seed42','MLP_HR__seed3407_VS_MLP_H__seed3407','MLP_HR_VS_MLP_H']:
        bad=copy.deepcopy(pairs);bad[key]['full']['improved_cell_fraction']=.59
        assert not s.evaluate_gate(models,bad,'P1')['passed']
    assert len(s.comparison_pairs('P0'))==5 and len(s.comparison_pairs('P1'))==13
    # The second seed needs matched H/HR confirmation, not four extra strong-control gates.
    models['MLP_HR__seed42']['windows']['full']['overall']['mae']=.0094
    models['MLP_HR__seed3407']['windows']['full']['overall']['mae']=.0097
    models['MLP_HR']['windows']['full']['overall']['mae']=.00955
    models['POOLED_TREND']['windows']['full']['overall']['mae']=.0096
    for a,b in s.comparison_pairs('P1'):
        nm=models[a]['windows']['full']['overall']['mae'];bm=models[b]['windows']['full']['overall']['mae']
        pairs[a+'_VS_'+b]['full'].update(absolute_mae_gain=bm-nm,relative_mae_gain_percent=100*(bm-nm)/bm)
    assert pairs['MLP_HR__seed3407_VS_POOLED_TREND']['full']['absolute_mae_gain']<0
    gate=s.evaluate_gate(models,pairs,'P1')
    assert gate['passed'] and set(gate['strong_control_gates'])=={'MLP_HR__seed42','MLP_HR'}
    assert gate==s._independent_gate(models,pairs,'P1')
    models['MLP_HR']['windows']['full']['overall']['mae']=.0096
    assert not s.evaluate_gate(models,pairs,'P1')['passed']
    assert not s._independent_gate(models,pairs,'P1')['passed']


def test_pure_gate_rejects_nonfinite_negative_risks():
    for checker in (s.evaluate_gate,s._independent_gate):
        for name,window,metric in [('RIDGE_HR','full','mae'),('RIDGE_H','full','mae'),
                                    ('RIDGE_HR','full','rmse'),('RIDGE_H','full','rmse'),
                                    ('RIDGE_HR','near','mae'),('RIDGE_H','near','mae'),
                                    ('POOLED_TREND','full','mae')]:
            for invalid in (None,float('nan'),float('inf'),-.001,True):
                models,pairs=gate_fixture();models[name]['windows'][window]['overall'][metric]=invalid
                assert not checker(models,pairs,'P0')['passed'],(name,window,metric,invalid)
        for fraction in ('improved_cell_fraction','improved_condition_fraction','improved_type_fraction'):
            for invalid in (None,float('nan'),float('inf'),-.1,1.01,True):
                models,pairs=gate_fixture();pairs['RIDGE_HR_VS_RIDGE_H']['full'][fraction]=invalid
                assert not checker(models,pairs,'P0')['passed'],(fraction,invalid)
        models,pairs=gate_fixture()
        for model in models.values():model['windows']['near']['overall']['mae']=0.
        assert checker(models,pairs,'P0')['passed']  # 0 <= 1.05*0 is legitimate.
        models['RIDGE_H']['windows']['full']['overall']['mae']=0.
        assert not checker(models,pairs,'P0')['passed']  # Full relative-gain denominator is not.


def test_production_and_independent_metrics_keep_condition_weights_and_no_label_cell():
    pred,targets,prefixes,aliases=fixture()
    errors={'a':1.,'b':3.,'c':10.,'no_future':0.}
    for model in pred:
        for p in prefixes:
            t=targets[p.uid];pred[model][p.uid][t.indices]=t.ratio+errors[p.uid]
    aggregate,pack,receipt=s.evaluate_models(pred,targets,prefixes,aliases,'P0')
    full=aggregate['models']['POOLED_TREND']['windows']['full']['overall']
    assert full['registered_cells']==4 and full['supported_cells']==3 and full['supported_conditions']==2
    assert full['mae']==pytest.approx(6.) and full['rmse']==pytest.approx(6.) and full['mse']==pytest.approx(52.5)
    assert receipt['status']=='PASS' and receipt['failed_comparisons']==0
    assert pack['arrays']['mask'].shape==(4,4) and not pack['arrays']['mask'][-1].any()
    assert aggregate['gate']['decision']=='STOP_INFORMATION_CANDIDATE_NO_ADDITIONAL_FITS'
    assert 'uids' not in aggregate


def test_full_bias_is_reused_with_cross_term_in_windows():
    p=prefix('one');aliases={p.condition:'G000'}
    t=SimpleNamespace(uid=p.uid,indices=np.array([10,500]),ratio=np.array([1.,1.]),mask=np.array([True,True]))
    grids={name:{p.uid:np.ones(7306)} for name in s.model_keys('P0')}
    for mapping in grids.values():mapping[p.uid][[10,500]]=[2.,4.]
    out,_,receipt=s.evaluate_models(grids,{p.uid:t},[p],aliases,'P0')
    windows=out['models']['RIDGE_H']['windows'];full=windows['full']['overall'];near=windows['near']['overall']
    assert full['mse']==5. and full['level_mse']==4. and full['residual_mse']==1.
    assert near['mse']==1. and near['level_mse']==4. and near['residual_mse']==1. and near['cross_mse']==-4.
    assert windows['extended']['overall']['mae'] is None and receipt['status']=='PASS'


def test_seed_risk_mean_retains_level_error_when_prediction_ensemble_would_cancel():
    pred,targets,prefixes,aliases=fixture('P1')
    for family in ('MLP_H','MLP_HR'):
        for seed,error in [(42,.1),(3407,-.1)]:
            for p in prefixes:
                t=targets[p.uid];pred[family+'__seed'+str(seed)][p.uid][t.indices]=t.ratio+error
    out,pack,receipt=s.evaluate_models(pred,targets,prefixes,aliases,'P1')
    risk=out['models']['MLP_HR']['windows']['full']['overall']
    assert risk['mae']==pytest.approx(.1) and risk['bias']==pytest.approx(0.,abs=1e-16)
    assert risk['level_mse']==pytest.approx(.01) and risk['mse']==pytest.approx(.01)
    assert len(pack['arrays']['model_keys'])==8 and receipt['status']=='PASS'


def test_empty_windows_and_zero_control_never_pass_by_missing_or_division():
    pred,targets,prefixes,aliases=fixture(empty=True)
    out,_,receipt=s.evaluate_models(pred,targets,prefixes,aliases,'P0')
    assert not out['gate']['passed'] and receipt['status']=='PASS'
    assert out['comparisons']['RIDGE_HR_VS_RIDGE_H']['full']['relative_mae_gain_percent'] is None
    models,pairs=gate_fixture();models['RIDGE_H']['windows']['full']['overall']['mae']=0.
    assert not s.evaluate_gate(models,pairs,'P0')['passed']
    models,pairs=gate_fixture();models['RIDGE_HR']['windows']['near']['overall']['mae']=None
    assert not s.evaluate_gate(models,pairs,'P0')['passed']


def test_saved_array_reload_uses_independent_formulas_without_production_helpers(tmp_path,monkeypatch):
    pred,targets,prefixes,aliases=fixture();aggregate,pack,_=s.evaluate_models(pred,targets,prefixes,aliases,'P0')
    np.savez_compressed(tmp_path/'pack.npz',**pack['arrays'])
    (tmp_path/'metadata.json').write_text(json.dumps(pack['cell_metadata']))
    (tmp_path/'records.json').write_text(json.dumps(pack['cell_records']))
    with np.load(tmp_path/'pack.npz',allow_pickle=False) as saved:arrays={key:saved[key].copy() for key in saved.files}
    reopened=dict(arrays=arrays,cell_metadata=json.loads((tmp_path/'metadata.json').read_text()),cell_records=json.loads((tmp_path/'records.json').read_text()))
    def forbidden(*args,**kwargs):raise AssertionError('PRODUCTION_HELPER_MUST_NOT_RUN')
    monkeypatch.setattr(s.metrics,'score_grids',forbidden);monkeypatch.setattr(s.metrics,'summaries',forbidden)
    monkeypatch.setattr(s.metrics,'aggregate_condition_equal',forbidden);monkeypatch.setattr(s,'evaluate_gate',forbidden)
    monkeypatch.setattr(s,'pair_records',forbidden);monkeypatch.setattr(s,'_model_summary',forbidden)
    result=s.independent_recompute(reopened,aggregate,aliases,'P0')
    assert result['status']=='PASS' and result['failed_comparisons']==0
    corrupt=copy.deepcopy(aggregate);corrupt['models']['RIDGE_H']['windows']['full']['overall']['mae']+=.001
    with pytest.raises(s.ScoringContractError,match='RECOMPUTATION_MISMATCH'):s.independent_recompute(reopened,corrupt,aliases,'P0')


def test_cohort_mask_positive_targets_phase_and_saved_order_are_strict():
    pred,targets,prefixes,aliases=fixture();bad=copy.deepcopy(pred);bad['RIDGE_H'].pop('a')
    with pytest.raises(s.ScoringContractError):s.evaluate_models(bad,targets,prefixes,aliases,'P0')
    badtargets=copy.deepcopy(targets);badtargets['a'].ratio[0]=0.
    with pytest.raises(s.ScoringContractError):s.evaluate_models(pred,badtargets,prefixes,aliases,'P0')
    with pytest.raises(s.ScoringContractError):s.evaluate_models(pred,targets,prefixes,aliases,'P1')
    aggregate,pack,_=s.evaluate_models(pred,targets,prefixes,aliases,'P0')
    pack['cell_metadata']=list(reversed(pack['cell_metadata']))
    with pytest.raises(s.ScoringContractError,match='ORDER_CHANGED'):s.independent_recompute(pack,aggregate,aliases,'P0')

from copy import deepcopy
import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('eis_metrics_test',Path(__file__).resolve().parents[1]/'scripts/autonomous_research_20261020/eis_strong_baseline_metrics.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_zero_target_kept_mae_without_inventing_mape_denominator():
    y=np.ones((24,96));y[0,0]=0; mask=np.ones_like(y,bool);p=y+2
    r=m.cell_risks(p,y,mask)
    assert r[0]['support']==96 and r[0]['positive_target_support']==95
    assert r[0]['mae']==2 and r[0]['mse']==4 and r[0]['level_mse']==4 and r[0]['residual_mse']==0
    assert r[0]['mape']==200


def test_level_and_shape_mse_are_additive_per_fixed_window():
    rng=np.random.default_rng(8);y=np.ones((24,96));p=rng.normal(size=(24,96));mask=rng.uniform(size=(24,96))>.1
    for w in m.WINDOWS:
        for r in m.cell_risks(p,y,mask,w):
            assert abs(r['mse']-r['level_mse']-r['residual_mse'])<1e-12


def test_seed_risks_are_averaged_without_forming_ensemble_prediction():
    y=np.ones((24,96));mask=np.ones_like(y,bool)
    a=m.cell_risks(y+1,y,mask);b=m.cell_risks(y-1,y,mask)
    merged=m.mean_seed_risks([a,b])
    assert merged[0]['bias']==0 and merged[0]['mse']==1 and merged[0]['level_mse']==1


def test_cluster_ci_uses_three_paired_cells_and_keeps_support():
    y=np.ones((24,96));mask=np.ones_like(y,bool)
    a=m.cell_risks(y+2,y,mask);b=m.cell_risks(y+1,y,mask)
    channels=[str(i//3) for i in range(24)]
    c=m.comparison(a,b,channels)
    assert c['ci95_mAh']==[1.,1.] and c['improved_cells']==24 and c['clusters']==8
    b[0]['support']-=1
    with pytest.raises(ValueError,match='SUPPORT'):
        m.comparison(a,b,channels)


def test_gate_requires_fixed_primary_and_supported_rate_strata():
    y=np.ones((24,96));mask=np.ones_like(y,bool);channels=[str(i//3) for i in range(24)]
    records={}
    for key in ['ET_H','ET_HEIS','Ridge_H','MLP_H']:
        records[key]={w:m.cell_risks(y+(1 if key=='ET_HEIS' else 2),y,mask,w) for w in m.WINDOWS}
    rate={name:dict(control=records['ET_H']['far'],candidate=records['ET_HEIS']['far']) for name in ['lt2','2to3','ge3']}
    assert m.gate(records,channels,rate)['status']=='RETAIN_CONDITIONAL_INFORMATION_CANDIDATE'
    r=deepcopy(rate)
    for rows in (r['lt2']['control'],r['lt2']['candidate']):
        for row in rows[2:]:
            row['support']=0
    assert m.gate(records,channels,r)['status']=='INCONCLUSIVE_FIXED_SUPPORT'
    records['ET_HEIS']['far']=deepcopy(records['ET_H']['far'])
    assert m.gate(records,channels,rate)['status']=='STOP_EIS_QUALIFICATION'


def test_missing_far_support_is_inconclusive_without_deleting_the_cell():
    y=np.ones((24,96));mask=np.ones_like(y,bool);mask[0,64:]=False
    a=m.cell_risks(y+2,y,mask,'far');b=m.cell_risks(y+1,y,mask,'far')
    x=m.comparison(a,b,[str(i//3) for i in range(24)])
    assert x['status']=='INCONCLUSIVE_FIXED_CELL_SUPPORT' and x['ci95_mAh'] is None and x['cells']==24
    with pytest.raises(ValueError,match='THREE'):
        m.gate({},[],{})

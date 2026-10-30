"""Scientific aggregation contracts, including unequal domain sizes."""
import pytest
from scripts.mamba_flow_fair_confirmation import common as c,report
from scripts.signal_only_4lodo_epo import metrics


def test_domain_equal_is_not_battery_equal():
    records,cells=[],{}
    for fold,n,value in zip(c.FOLDS,(1,1,1,5),(1.,2.,3.,8.)):
        for arm in c.ARMS:
            scores={}
            cc=[]
            for window in metrics.WINDOWS:
                scores[window]=dict(cells=n,points=n,
                    **{key:value for key in report.METRICS})
                cc.extend(dict(window=window,domain=fold,battery_id=str(i),points=1,
                    **{key:value for key in report.METRICS}) for i in range(n))
            records.append(dict(role=report.ROLES[1],fold=fold,arm=arm,scores=scores))
            cells[(report.ROLES[1],fold,arm)]=cc
    # Fill source entries only to keep the report's fixed two-role contract.
    for fold in c.FOLDS:
        for arm in c.ARMS:
            record=next(r for r in records if r['fold']==fold and r['arm']==arm)
            records.append(dict(record,role=report.ROLES[0]))
            cells[(report.ROLES[0],fold,arm)]=cells[(report.ROLES[1],fold,arm)]
    rows=report.summaries(records,cells)
    row=next(r for r in rows if r['role']==report.ROLES[1]
        and r['arm']=='B0-FAIR' and r['window']=='full')
    assert row['MAPE']==3.5
    assert row['cell_equal_MAPE']==5.75
    assert row['cells_appearances']==8


def test_domain_removal_is_score_only_and_preserves_four_rows():
    records=[]
    for fold,value in zip(c.FOLDS,(1.,2.,3.,10.)):
        for arm in c.ARMS:
            v=value if arm=='B0-FAIR' else 5.
            records.append(dict(role=report.ROLES[1],fold=fold,arm=arm,
                scores={'full':{key:v for key in ('MAPE','MAE','RMSE')}}))
    original=repr(records)
    rows=report.domain_removal(records)
    assert len(rows)==8
    assert {r['removed_domain'] for r in rows}==set(c.FOLDS)
    assert next(r for r in rows if r['removed_domain']=='MATR')['gain_MAPE']==3.
    assert repr(records)==original


def test_candidate_gain_sign_and_near_far_intersection():
    cells={}
    for role in report.ROLES:
        for fold in c.FOLDS:
            for arm in c.ARMS:
                rows=[]
                for window in metrics.WINDOWS:
                    names=('a','b') if window!='far1000' else ('b',)
                    for name in names:
                        value=(1. if name=='a' else 3.) if arm=='B0-FAIR' else 2.
                        rows.append(dict(window=window,domain='source',battery_id=name,
                            points=10,MAPE=value,MAE=value,RMSE=value))
                cells[(role,fold,arm)]=rows
    paired,joint=report.paired_tables(cells)
    p=next(r for r in paired if r['role']==report.ROLES[1] and r['fold']=='HUST'
        and r['window']=='full' and r['domain']=='__EQUAL_SOURCE_MACRO__')
    assert p['MAE_improved_cells']==1 and p['MAE_worsened_cells']==1
    assert p['gain_MAE']==0.
    j=next(r for r in joint if r['role']==report.ROLES[1] and r['fold']=='HUST'
        and r['far_window']=='far1000' and r['domain']=='__EQUAL_SOURCE_MACRO__')
    assert j['joint_cells']==1 and j['both_MAE_worse']==1
    assert j['near_MAE_gain_same_cells']==-1.


def test_pair_support_mismatch_is_not_silently_dropped():
    cells={}
    for role in report.ROLES:
        for fold in c.FOLDS:
            for arm in c.ARMS:
                cells[(role,fold,arm)]=[]
    cells[(report.ROLES[0],'HUST','B0-FAIR')]=[
        dict(window='full',domain='d',battery_id='extra',points=1,MAPE=1.,MAE=1.,RMSE=1.)]
    with pytest.raises(RuntimeError,match='PAIR_SUPPORT_CHANGED'):
        report.paired_tables(cells)

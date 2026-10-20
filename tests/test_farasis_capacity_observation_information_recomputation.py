"""Small hand-calculated artificial cases; zero fits and real cache reads."""
import ast
import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from scripts import verify_farasis_capacity_observation_information_results as m


def row(h,q,**changes):
    value=dict(relative_calendar_day=h,capacity_over_nominal=q,capacity_valid=q is not None and q>0,
               unique_ID=True,query_support=q is not None and q>0 and 0<=h<=365)
    value.update(changes);return value


def record():
    return dict(provided_records=[row(0,999.),row(15,1.),row(15.5,1.),row(60,1.4),row(120.25,2.)])


def test_manual_floor_ceil_interpolation_and_fixed_boundaries():
    grid=np.arange(366,dtype=float)**2
    np.testing.assert_array_equal(m.interpolate_daily(grid,[0.,1.25,365.]),[0.,1.75,133225.])
    with pytest.raises(m.ReplayBlocked):m.interpolate_daily(grid,[365.01])
    with pytest.raises(m.ReplayBlocked):m.interpolate_daily(np.zeros(365),[1.])


def test_hand_calculated_near_level_shape_and_window_boundaries():
    grid=1.+.01*np.arange(366)
    near=m.cell_score(grid,record(),'synthetic_group','synthetic_cell','near')
    assert near['support']==2 and near['shape_support']
    assert near['mae']==pytest.approx(.1525)
    assert near['mse']==pytest.approx(.0232625)
    assert near['level_mse']==pytest.approx(.02325625)
    assert near['residual_mse']==pytest.approx(.00000625)
    full=m.cell_score(grid,record(),'synthetic_group','synthetic_cell','full')
    assert full['support']==4 and full['mae']==pytest.approx(.176875)
    assert full['mape']==pytest.approx(100*(.15+.155+.2/1.4+.2025/2)/4)
    assert m.cell_score(grid,record(),'g','u','middle')['mae']==pytest.approx(.2)
    assert m.cell_score(grid,record(),'g','u','far')['mae']==pytest.approx(.2025)
    boundary=dict(provided_records=[row(30,1.),row(90,1.),row(365,1.)])
    assert [m.cell_score(grid,boundary,'g','u',w)['support'] for w in ('near','middle','far')]==[1,1,1]


def test_duplicate_coordinate_is_not_shape_and_empty_is_none():
    value=dict(provided_records=[row(10,1.),row(10,1.1)])
    score=m.cell_score(np.ones(366),value,'g','u','full')
    assert score['support']==2 and not score['shape_support']
    empty=m.aggregate([m.cell_score(np.ones(366),value,'g','u','far')])
    assert empty==dict(cells=0,groups=0,target_points=0,mae=None,mape=None,rmse=None,bias=None)


def test_original_mask_inconsistency_is_not_silently_dropped():
    for bad in [row(20,1.,query_support=False),row(20,None,query_support=True),row(366,1.,query_support=True)]:
        with pytest.raises(m.ReplayBlocked,match='ORIGINAL_QUERY_SUPPORT_RULE_MISMATCH'):
            m.selected_targets(dict(provided_records=[bad]),'full')


def test_group_equal_after_cell_mean_not_sample_or_cell_micro():
    rows=[dict(group='a',unit='a1',support=10,mae=1.,mape=10.,mse=1.,bias=1.),
          dict(group='a',unit='a2',support=1,mae=3.,mape=30.,mse=9.,bias=3.),
          dict(group='b',unit='b1',support=100,mae=10.,mape=100.,mse=100.,bias=-10.)]
    result=m.aggregate(rows)
    assert result['mae']==6. and result['mape']==60.
    assert result['rmse']==pytest.approx(math.sqrt(52.5)) and result['bias']==-4.
    assert result['cells']==3 and result['groups']==2 and result['target_points']==111


def test_paired_original_group_bootstrap_fixed_predictions_and_cells():
    control=[dict(group='a',unit='a1',support=5,mae=1.),dict(group='a',unit='a2',support=2,mae=1.),
             dict(group='b',unit='b1',support=9,mae=1.)]
    proposal=copy.deepcopy(control)
    proposal[0]['mae']=0.;proposal[2]['mae']=2.
    result=m.paired_interval(control,proposal)
    assert result['mean_gain']==-.25 and result['improved_fraction']==1/3
    assert result['ci95']==[-1.,.5]
    assert result==m.paired_interval(control,proposal)
    proposal[0]['support']=4
    with pytest.raises(m.ReplayBlocked):m.paired_interval(control,proposal)


def test_numeric_tolerance_exact_count_and_none_semantics():
    assert m.compare(dict(x=1.),dict(x=1.+5e-10))['pass']
    assert not m.compare(dict(x=1.),dict(x=1.+2e-9))['pass']
    assert not m.compare(dict(x=None),dict(x=0.))['pass']
    assert not m.compare(dict(points=0),dict(points=1))['pass']
    assert not m.compare(dict(points=0),dict(points=1e-12))['pass']
    assert not m.compare(dict(points=0),dict(other=0))['pass']


def test_incomplete_results_barrier_opens_no_target_or_prediction(tmp_path,monkeypatch):
    paths=[tmp_path/x for x in ('private','public','source','source_public')]
    for path in paths:path.mkdir()
    monkeypatch.setattr(m,'read_json',lambda p:pytest.fail('incomplete barrier must not decode JSON'))
    monkeypatch.setattr(m.np,'load',lambda *a,**k:pytest.fail('incomplete barrier must not load predictions'))
    with pytest.raises(m.ReplayBlocked,match='ALL_12_PUBLISHED_AND_SCORED_BARRIER_REQUIRED'):
        m.bindings(*paths)


def test_no_original_module_joblib_arrow_or_interpolation_imports():
    tree=ast.parse(Path(m.__file__).read_text(encoding='utf8'))
    imports=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):imports.extend(n.name for n in node.names)
        elif isinstance(node,ast.ImportFrom):imports.append(node.module)
    assert not any(any(word in name for word in ('scripts','joblib','pyarrow','sklearn','torch')) for name in imports)
    assert 'np.interp(' not in Path(m.__file__).read_text(encoding='utf8')


def test_failed_attempt_claim_is_not_automatically_retried(tmp_path,monkeypatch):
    accept=tmp_path/'synthetic_acceptance.json'
    accepted={str(Path(p).relative_to(m.ROOT)).replace('\\','/'):m.sha(p) for p in (Path(m.__file__),m.TESTS,m.PROTOCOL)}
    accept.write_text(json.dumps(dict(acceptance_pass=True,source_sha256=accepted)))
    monkeypatch.setattr(m,'ACCEPTANCE',accept)
    monkeypatch.setattr(m,'bindings',lambda *a:({}, {}, {}))
    def stop(*a):raise RuntimeError('artificial failure before any label read')
    monkeypatch.setattr(m,'load_predictions',stop)
    with pytest.raises(RuntimeError):m.verify(output_private=tmp_path/'attempt')
    assert (tmp_path/'attempt/CLAIM.json').exists() and (tmp_path/'attempt/FAILURE.json').exists()
    with pytest.raises(m.ReplayBlocked,match='ALREADY_ATTEMPTED_NO_RETRY'):m.verify(output_private=tmp_path/'attempt')


def test_window_shape_metadata_generated_without_published_result():
    lock=dict(predictable=['synthetic'],metadata={'synthetic':dict(group='synthetic_group',fold=0,cell_type='synthetic_type')})
    grids={arm:{'synthetic':np.ones(366)} for arm in m.ARMS}
    regenerated,_=m.recompute(lock,grids,{'synthetic':record()})
    for arm in m.ARMS:
        for window in m.WINDOWS:
            description=regenerated['summary'][arm][window]['shape_decomposition']
            assert description['centering_scope']=='each_cell_within_this_window'
            assert description['full_curve_bias_not_reused'] is True
            assert description['window_decompositions_are_not_additive'] is True

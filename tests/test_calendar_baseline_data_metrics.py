"""Pure artificial prefix/label separation and condition-risk tests. No fit."""
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest


HERE = Path(__file__).resolve().parents[1] / 'scripts/autonomous_research_20261020'
def module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / (name + '.py'))
    value = importlib.util.module_from_spec(spec); sys.modules[name] = value; spec.loader.exec_module(value)
    return value
d = module('calendar_baseline_data'); m = module('calendar_baseline_metrics')


def prefix(uid='A', condition=('T', '50', '24'), role='train', scale=1.):
    return d.PrefixRecord(uid, condition, role, np.array([1., .99, .98, .97]), np.array([0., 30., 60., 90.]) * scale,
                          condition[0], float(condition[1]), float(condition[2]))


def target(uid='A', h=(1, 90, 366), y=(1., 0., 2.), mask=(True, True, True)):
    return d.TargetRecord(uid, np.asarray(h), np.asarray(y), np.asarray(mask, dtype=bool), 'artificial')


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def small_source(tmp_path):
    registry = {}; artifacts = {}; eligible = {'T', 'V'}
    for uid, role in [('T', 'train'), ('V', 'val'), ('S', 'test'), ('P', 'pending')]:
        registry[uid] = dict(role=role, metadata=dict(Cell_type='TYPE', SOC='50', Temperature='24', Test_id='IDENTITY_NEVER_FORWARD'))
        if uid not in eligible: continue
        p = tmp_path / uid; p.mkdir()
        inputs = dict(prefix_eligible=True, fixed_prefix_rows=4, history_capacity_mask=[True]*4,
                      capacity_history_ratio=[1., .99, .98, .97], history_elapsed_days=[0, 30, 60, 90], anchor_ratio=.97,
                      unused_future_length=999999, unused_absolute_Q0=123456, unused_Test_id='NEVER_FORWARD')
        dump(p / 'INPUT.json', inputs)
        dump(p / 'TARGETS.json', {'records':[dict(elapsed_days=1, capacity_ratio=.96, mask=True),
                                             dict(elapsed_days=None, capacity_ratio=None, mask=False)]})
        artifacts[uid] = {name:d.sha(p/name) for name in ('INPUT.json','TARGETS.json')}
    return d.BoundSource(tmp_path, registry, eligible, artifacts, {})


def test_prefix_access_never_decodes_labels_or_sealed_and_forward_has_no_identity(tmp_path):
    source = small_source(tmp_path)
    train = d.load_prefixes(source, 'train'); val = d.load_prefixes(source, 'val')
    assert [x.uid for x in train] == ['T'] and [x.uid for x in val] == ['V']
    assert all(x['decoded_artifact']=='INPUT.json' for x in source.access_log)
    for role in ('test','pending'):
        with pytest.raises(d.DataContractError): d.load_prefixes(source, role)
    scaler = d.fit_prefix_scaler(train); query = d.make_query(train[0], [0, 1, 7305], scaler)
    assert set(query.__dataclass_fields__)=={'static','h_days','weeks','anchor_ratio','history_q','history_weeks'}
    assert not hasattr(query,'uid') and not hasattr(query,'targets') and not hasattr(query,'future_length')
    assert query.anchor_ratio == .97 and len(query.static)==12


def test_labels_have_separate_roles_and_explicit_validation_purpose(tmp_path):
    source = small_source(tmp_path); train = d.load_prefixes(source,'train'); val = d.load_prefixes(source,'val')
    labels = d.load_train_targets(source,train)
    assert labels['T'].indices.tolist()==[1,-1] and labels['T'].mask.tolist()==[True,False]
    with pytest.raises(d.DataContractError): d.load_train_targets(source,val)
    with pytest.raises(d.DataContractError): d.load_validation_targets(source,val,purpose='unrestricted_test')
    labels = d.load_validation_targets(source,val,purpose='source_validation_checkpoint_selection')
    assert labels['V'].purpose=='source_validation_checkpoint_selection'
    with pytest.raises(d.DataContractError):
        d.checked_artifact(source,'S','TARGETS.json','test')
    with pytest.raises(d.DataContractError):
        d.checked_artifact(source,'T','PROVIDED_FOUR_COLUMNS.json','train')


def test_future_label_poison_does_not_change_prefix_scaler_or_query(tmp_path):
    source = small_source(tmp_path); first = d.load_prefixes(source,'train'); scaler = d.fit_prefix_scaler(first)
    original = d.make_query(first[0],[2,90],scaler)
    dump(tmp_path/'T/TARGETS.json',{'records':[dict(elapsed_days=7305,capacity_ratio=999999.,mask=True)]})
    source.artifacts['T']['TARGETS.json']=d.sha(tmp_path/'T/TARGETS.json')  # synthetic updated label identity only
    _=d.load_train_targets(source,first); current = d.load_prefixes(source,'train'); next_scaler=d.fit_prefix_scaler(current)
    assert scaler.to_dict()==next_scaler.to_dict()
    assert np.array_equal(original.static,d.make_query(current[0],[2,90],next_scaler).static)
    assert current[0].q_ratio.tolist()==[1,.99,.98,.97]


def test_preprocessor_uses_all_train_prefixes_without_label_filter_and_unknown_vocab():
    train = [prefix('A'),prefix('B',scale=2)]  # B may have zero labels; there is no target argument.
    scaler=d.fit_prefix_scaler(train)
    assert scaler.fitted_prefixes==2 and scaler.mean[7]==135
    val=prefix('V',('UNSEEN','100','85'),role='val',scale=100)
    before=scaler.to_dict(); result=d.transform_prefix(val,scaler)
    assert scaler.to_dict()==before and result[10]==1 and result[11]==0
    with pytest.raises(d.DataContractError): d.fit_prefix_scaler(train+[val])
    with pytest.raises(d.DataContractError): d.fit_prefix_scaler([train[0],train[0]])
    restored=d.PrefixScaler.from_dict(before)
    assert np.array_equal(d.transform_prefix(val,scaler),d.transform_prefix(val,restored))


def test_queries_use_fixed_day_week_units_no_query_set_statistics():
    p=prefix();scaler=d.fit_prefix_scaler([p])
    a=d.make_query(p,[90],scaler);b=d.make_query(p,[7305,90,0,1],scaler);full=d.make_query(p,d.GRID_DAYS,scaler)
    assert a.weeks[0]==b.weeks[1]==full.weeks[90]==90/7
    assert np.array_equal(a.static,b.static) and np.array_equal(a.static,full.static)
    assert len(full.weeks)==7306 and full.weeks[-1]==7305/7
    assert np.array_equal(a.static,d.make_query(replace(p,uid='OTHER',condition=('different','x','y')),[90],scaler).static)
    for bad in ([-1],[7306],[1.5],[np.nan]):
        with pytest.raises(d.DataContractError):d.make_query(p,bad,scaler)


def test_exact_day_gather_preserves_duplicate_observations_no_interpolated_truth():
    p=prefix();t=target(h=(1,1,7305,0,9000),y=(1,2,3,np.nan,np.nan),mask=(True,True,True,False,False))
    grid=np.zeros(7306);grid[1]=4;grid[-1]=5
    risks=m.score_grids([p],{'A':t},{'A':grid})
    assert risks['full'][0]['support']==3 and risks['full'][0]['distinct_h']==2
    assert risks['full'][0]['mae']==pytest.approx((3+2+2)/3)
    assert risks['extended'][0]['support']==1
    with pytest.raises(m.MetricContractError):m.score_grids([p],{'A':target(h=(1.5,),y=(1,),mask=(True,))},{'A':grid})
    with pytest.raises(m.MetricContractError):m.score_grids([p],{'A':t},{'A':grid[:-1]})


def test_positive_mape_denominator_signed_bias_negative_fraction_and_full_window_identity():
    p=prefix();t=target();risk=m.cell_metrics(p,t,[-1,2,4]);full=risk['full'];near=risk['near']
    assert full['mae']==2 and full['mse']==4 and full['rmse']==2
    assert full['mape_support']==2 and full['support']==3 and full['mape']==150
    assert full['bias']==pytest.approx(2/3) and full['negative_prediction_fraction']==pytest.approx(1/3)
    assert full['level_mse']==pytest.approx(4/9) and full['residual_mse']==pytest.approx(32/9)
    assert near['cross_mse']==pytest.approx(-8/9) and near['bias']==0
    for row in risk.values():
        if row['support']:assert row['mse']==pytest.approx(row['level_mse']+row['residual_mse']+row['cross_mse'])


def test_condition_equal_not_micro_and_empty_cells_and_conditions_are_retained():
    prefixes=[prefix('A'),prefix('B'),prefix('C',('OTHER','50','24')),prefix('D',('EMPTY','50','24'))]
    labels={p.uid:target(p.uid,h=(1,),y=(1,),mask=(True,)) for p in prefixes}
    labels['D']=target('D',h=(),y=(),mask=())
    predictions={'A':[2.],'B':[4.],'C':[11.],'D':[]}
    rows=m.score_observations(prefixes,labels,predictions)
    result=m.summaries(rows)['full']; overall=result['overall']
    assert overall['mae']==6  # mean(mean(1,3),10), not mean(1,3,10).
    assert overall['registered_cells']==4 and overall['supported_cells']==3
    assert overall['registered_conditions']==3 and overall['supported_conditions']==2
    assert any(x['supported_cells']==0 and x['mae'] is None for x in result['by_anonymous_condition'].values())
    assert rows['full'][-1]['support']==0 and rows['full'][-1]['mae'] is None
    assert 'uid' not in str(result) and 'Cell_id' not in str(result)


def test_rmse_is_cell_risk_then_condition_average_not_sqrt_macro_mse():
    a,b=prefix('A'),prefix('B');labels={'A':target('A',h=(1,),y=(1,),mask=(True,)),'B':target('B',h=(1,),y=(1,),mask=(True,))}
    result=m.summaries(m.score_observations([a,b],labels,{'A':[1.],'B':[5.]}))['full']['overall']
    assert result['rmse']==2 and result['mse']==8 and result['rmse']!=np.sqrt(result['mse'])


def test_seed_risks_averaged_before_condition_and_not_prediction_ensemble():
    p=prefix();labels={'A':target('A',h=(1,2),y=(2,2),mask=(True,True))}
    a=m.score_observations([p],labels,{'A':[3.,3.]});b=m.score_observations([p],labels,{'A':[1.,1.]})
    result=m.mean_seed_risks([a,b]);r=result['full'][0]
    assert r['mae']==r['mse']==r['level_mse']==1 and r['bias']==0
    assert m.summaries(result)['full']['overall']['mae']==1
    assert m.score_observations([p],labels,{'A':[2.,2.]})['full'][0]['mae']==0
    broken={k:[dict(x) for x in v] for k,v in b.items()};broken['near'][0]['support']=1
    with pytest.raises(m.MetricContractError):m.mean_seed_risks([a,broken])


def test_supported_nan_and_missing_no_label_prefix_are_not_silently_dropped():
    p=prefix()
    with pytest.raises(m.MetricContractError):m.cell_metrics(p,target(),[np.nan,2,4])
    with pytest.raises(m.MetricContractError):m.score_observations([p],{}, {})
    zero=m.cell_metrics(p,target(h=(1,),y=(0,),mask=(True,)),[2])['full']
    assert zero['mape'] is None and zero['mape_support']==0 and zero['mae']==2


def test_source_prefix_and_supported_source_target_ratios_are_strictly_positive(tmp_path):
    p = prefix()
    with pytest.raises(d.DataContractError):
        d.validate_prefix(replace(p, q_ratio=np.array([1., .99, 0., .97])))
    source = small_source(tmp_path); records = d.load_prefixes(source, 'train')
    dump(tmp_path / 'T/TARGETS.json', {'records': [dict(elapsed_days=1, capacity_ratio=0., mask=True)]})
    source.artifacts['T']['TARGETS.json'] = d.sha(tmp_path / 'T/TARGETS.json')
    with pytest.raises(d.DataContractError):
        d.load_train_targets(source, records)


def test_registered_condition_aliases_are_phase_invariant_and_fail_closed(tmp_path):
    source = small_source(tmp_path)
    for row in source.registry.values(): row['condition_index'] = 17
    aliases = d.canonical_condition_aliases(source)
    a, b = prefix('A'), prefix('B', ('OTHER', '50', '24'))
    aliases = {a.condition: 'G017', b.condition: 'G041'}
    labels = {'A': target('A', h=(1,), y=(1,), mask=(True,)),
              'B': target('B', h=(1,), y=(1,), mask=(True,))}
    train = m.score_observations([a, b], labels, {'A': [2.], 'B': [4.]})
    val = m.score_observations([b], {'B': labels['B']}, {'B': [4.]})
    assert set(m.summaries(train, aliases)['full']['by_anonymous_condition']) == {'G017', 'G041'}
    assert set(m.summaries(val, aliases)['full']['by_anonymous_condition']) == {'G041'}
    with pytest.raises(m.MetricContractError): m.summaries(val, {a.condition: 'G017'})
    source.registry['V']['condition_index'] = 18  # same static condition, conflicting registered index
    with pytest.raises(d.DataContractError): d.canonical_condition_aliases(source)


def test_full_synthetic_source_binding_checks_744_opaque_artifacts_without_label_decode(tmp_path,monkeypatch):
    # A short root avoids Windows path-length issues; all bytes here are artificial.
    root=tmp_path.parent/'binding';private=root/'p';public=root/'u';private.mkdir(parents=True);public.mkdir()
    registry=[];ledgers=[];artifacts={};ledger_hashes={}
    for i in range(259):
        uid=f'R{i:04d}';role='train' if i<140 else 'val' if i<186 else 'test' if i<232 else 'pending'
        r=dict(alias=uid,index=i,role=role,condition_index=0,metadata=dict(Cell_id=f'PRIVATE_{i}'))
        l=dict(index=i,role=role,condition_index=0,prefix_eligible=(i<120 or 140<=i<181))
        registry.append(r);ledgers.append(l)
        if role not in ('train','val'):continue
        path=private/uid;path.mkdir();hashes={}
        for name in ('PROVIDED_MEMBER.raw.bin','PROVIDED_FOUR_COLUMNS.json','INPUT.json','TARGETS.json'):
            (path/name).write_bytes(b'not-json-artificial-opaque-bytes');hashes[name]=d.sha(path/name)
        l['artifact_sha256']=hashes;dump(path/'LEDGER.json',l);artifacts[uid]=hashes;ledger_hashes[uid]=d.sha(path/'LEDGER.json')
    dump(private/'PRIVATE_LOCK.json',{});dump(private/'REGISTRY.json',registry);dump(private/'CELL_LEDGERS.json',ledgers)
    dump(public/'EXECUTION_LOCK.json',{'private_lock_sha256':d.sha(private/'PRIVATE_LOCK.json')})
    dump(public/'SOURCE_QUALIFICATION.json',dict(status='COMPLETE_SOURCE_QUALIFICATION_NO_TRAINING',counters={'fit_calls':0},registry_sha256=d.sha(private/'REGISTRY.json'),private_cell_ledgers_sha256=d.sha(private/'CELL_LEDGERS.json')))
    dump(private/'SOURCE_LEDGER_VERIFICATION_PRIVATE.json',dict(unit_artifacts=artifacts,unit_ledgers_sha256=ledger_hashes))
    proof=root/'proof.json';dump(proof,dict(status='PASS_SAVED_LEDGER_AND_OPAQUE_ARTIFACT_VERIFICATION',checks={str(i):True for i in range(21)},private_verification_sha256=d.sha(private/'SOURCE_LEDGER_VERIFICATION_PRIVATE.json')))
    monkeypatch.setattr(d,'EXPECTED_LOCK_SHA',d.sha(public/'EXECUTION_LOCK.json'));monkeypatch.setattr(d,'EXPECTED_QUALIFICATION_SHA',d.sha(public/'SOURCE_QUALIFICATION.json'));monkeypatch.setattr(d,'EXPECTED_VERIFICATION_SHA',d.sha(proof))
    bound=d.bind_source(private,public,proof)
    assert len(bound.registry)==259 and len(bound.eligible)==161 and bound.access_log==[]
    assert bound.source_binding['artifact_hash_checks']==744 and bound.source_binding['ledger_hash_checks']==186
    # These INPUT/TARGETS files are deliberately not JSON; successful binding proves no decoding.
    (private/'R0000/TARGETS.json').write_bytes(b'changed')
    with pytest.raises(d.DataContractError,match='ARTIFACT_CHANGED'):d.bind_source(private,public,proof)

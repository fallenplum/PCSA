"""Artificial-only selective parsing/role/contract tests. No real products or models."""
import copy
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / 'scripts/autonomous_research_20261020/qualify_calendar_within_diagnostic.py'
spec = importlib.util.spec_from_file_location('calendar_within_test_module', path)
q = importlib.util.module_from_spec(spec); sys.modules[spec.name] = q; spec.loader.exec_module(q)
KEYS = ['0', '3', '7', '11']
RATIOS = [1., .9, .8, .7]


def columns():
    out = {c: {key: value for key, value in zip(KEYS, [10., 9., 8., 7.])} for c in q.COLUMNS}
    for i in range(3):
        out[q.COLUMNS[3*i+1]] = dict(zip(KEYS, [9., 8., 7., 6.]))
    return out


def body(value):
    inner = value if isinstance(value, str) else json.dumps(value, allow_nan=True)
    return json.dumps({'meta_data': {'DO_NOT_DECODE': ['NO_DATA']}, 'summary_data': inner}).encode()


def parse(value):
    counter = q.counters(); selected = q.parse_selected_slots(body(value), KEYS, counter)
    return selected, counter


def test_future_values_other_columns_and_column_objects_never_json_decode(monkeypatch):
    cols = columns()
    for values in cols.values(): values['future_row'] = 'POISON_FUTURE_VALUE'
    cols['future_unselected_column'] = {'0': 'POISON_OTHER_VALUE'}
    real = json.loads; seen = []
    def guarded(raw, *args, **kwargs):
        data = raw.encode() if isinstance(raw, str) else raw
        if data.lstrip().startswith((b'{', b'[')): raise AssertionError('whole object decoded')
        if data in (b'"POISON_FUTURE_VALUE"', b'"POISON_OTHER_VALUE"'): raise AssertionError('future value decoded')
        seen.append(data)
        return real(raw, *args, **kwargs)
    monkeypatch.setattr(q.json, 'loads', guarded)
    selected, count = parse(cols)
    assert selected['numeric'][q.SHARED] == [10, 9, 8, 7]
    assert count['selected_json_scalar_decodes'] == count['selected_json_scalar_decode_attempts'] == 36
    assert count['summary_string_unescapes'] == 1
    assert count['selected_column_object_decodes'] == count['future_row_scalar_decodes'] == count['other_column_value_decodes'] == 0


def test_missing_extra_column_or_fixed_row_is_masked_without_fifth_row_rescue():
    cols = columns(); del cols[q.COLUMNS[0]]; del cols[q.COLUMNS[3]][KEYS[2]]
    cols[q.COLUMNS[3]]['replacement_future'] = 99999
    selected, count = parse(cols)
    assert selected['classes'][q.COLUMNS[0]] == ['MISSING_COLUMN'] * 4
    assert selected['classes'][q.COLUMNS[3]][2] == 'MISSING_ROW'
    assert selected['numeric'][q.COLUMNS[3]][2] is None and count['selected_json_scalar_decodes'] == 31
    assert selected['row_keys'] == KEYS and not any(selected['positive_mask'][q.COLUMNS[0]])
    q.validate_shared(selected, RATIOS)


def test_column_and_row_json_member_order_do_not_change_fixed_slots():
    original = columns(); changed = {c: dict(reversed(list(v.items()))) for c,v in reversed(list(original.items()))}
    a,_ = parse(original); b,_ = parse(changed)
    assert a['numeric'] == b['numeric'] and b['row_keys'] == KEYS
    assert b['selected_order'][q.SHARED] == list(reversed(KEYS))
    assert q.validate_shared(b, RATIOS) == RATIOS


@pytest.mark.parametrize('inner', [
    '{"RPT0.2C_0_D_capacity":{"0":1,"0":2}}',
    '{"RPT0.2C_0_D_capacity":{},"RPT0.2C_0_D_capacity":{}}',
])
def test_duplicate_column_or_row_key_is_not_silently_overwritten(inner):
    with pytest.raises(q.QualificationError, match='DUPLICATE_JSON_KEY'): parse(inner)


def test_outer_container_and_selected_column_shapes_are_fail_closed():
    with pytest.raises(q.QualificationError, match='SUMMARY_CONTAINER_STRING_REQUIRED'):
        q.parse_selected_slots(json.dumps({'summary_data':columns()}).encode(),KEYS,q.counters())
    bad = columns(); bad[q.COLUMNS[0]] = [1,2,3,4]
    with pytest.raises(q.QualificationError, match='SELECTED_COLUMN_OBJECT_REQUIRED'): parse(bad)
    with pytest.raises((q.QualificationError,q.old.DataError)): parse('{')
    with pytest.raises(q.QualificationError, match='FOUR_FIXED'): q.parse_selected_slots(body(columns()),['0']*4,q.counters())


def test_selected_null_boolean_string_nonfinite_nonpositive_and_container_are_retained():
    cols = columns(); cols[q.COLUMNS[0]] = dict(zip(KEYS,[None,True,'bad','Infinity']))
    cols[q.COLUMNS[3]] = dict(zip(KEYS,[0,-1,'2',{'future_inside_container':123}]))
    selected,count = parse(cols)
    assert selected['classes'][q.COLUMNS[0]] == ['NULL','INVALID_TYPE','NOT_NUMERIC','NONFINITE']
    assert selected['classes'][q.COLUMNS[3]] == ['FINITE_NONPOSITIVE','FINITE_NONPOSITIVE','FINITE_POSITIVE','NON_SCALAR_CONTAINER']
    assert selected['positive_mask'][q.COLUMNS[3]] == [False,False,True,False]
    assert count['selected_json_scalar_decodes'] == 35 and count['selected_non_scalar_containers'] == 1
    assert set(selected['values'][q.COLUMNS[3]][3]) == {'non_scalar_container_sha256'}
    q.validate_shared(selected,RATIOS)


def test_common_third_d_numeric_strings_match_but_bad_shared_contract_stops():
    cols = columns(); cols[q.SHARED] = dict(zip(KEYS,['10','9','8','7']))
    selected,_ = parse(cols); assert q.validate_shared(selected,RATIOS)==RATIOS
    with pytest.raises(q.QualificationError,match='RATIO_MISMATCH'): q.validate_shared(selected,[1,.9,.8,.6])
    cols[q.SHARED][KEYS[1]] = None
    with pytest.raises(q.QualificationError,match='NOT_FINITE_POSITIVE'): q.validate_shared(parse(cols)[0],RATIOS)
    del cols[q.SHARED][KEYS[2]]
    with pytest.raises(q.QualificationError,match='FIXED_ROW_KEYS_CHANGED'): parse(cols)


def test_shared_ratio_overflow_never_remains_supported():
    cols = columns();cols[q.SHARED] = dict(zip(KEYS,[1e-320,1.,1.,1.]))
    with pytest.raises(q.QualificationError,match='SHARED_RATIO_NOT_FINITE_POSITIVE'):
        q.validate_shared(parse(cols)[0],RATIOS)


def test_scalar_budget_and_container_internals_are_not_free_numeric_decodes():
    counter = q.counters();counter['selected_json_scalar_decode_attempts']=q.MAX_SCALARS
    with pytest.raises(q.QualificationError,match='SCALAR_BUDGET'):q.selected_scalar(b'1',counter)
    c = q.counters();value,number,reason=q.selected_scalar(b'[1,2,{"unknown":3}]',c)
    assert reason=='NON_SCALAR_CONTAINER' and number is None
    assert c['selected_json_scalar_decodes']==0 and c['selected_non_scalar_containers']==1


def record(uid, condition, response, supported=True):
    selected,_=parse(columns())
    return dict(uid=uid,condition_alias=condition,metadata=dict(Cell_type='T',SOC='50',Temperature='24'),selection=selected,
                responses={key:[response]*4 if supported else [None]*4 for key in q.RESPONSES})


def test_predefined_response_formulas_denominators_and_missing_are_explicit():
    cols=columns();cols[q.COLUMNS[0]][KEYS[0]]=11;cols[q.COLUMNS[3]][KEYS[0]]=8
    cols[q.COLUMNS[2]][KEYS[0]]=12;cols[q.COLUMNS[1]][KEYS[0]]=9
    cols[q.COLUMNS[4]][KEYS[1]]=None
    responses=q.response_values(parse(cols)[0])
    assert responses['d02'][0]==pytest.approx(.1) and responses['d12'][0]==pytest.approx(-.2)
    assert responses['cv0'][0]==.25 and responses['cv1'][1] is None
    assert set(responses)==set(q.RESPONSES)


def test_description_cell_then_condition_mean_and_no_subgroup_values():
    rows=[record('A','G1',0),record('B','G1',2),record('C','G2',10),record('D','G3',0,False)]
    summary=q.aggregate(rows);r=summary['responses']['d02']
    assert r['condition_equal_cell_mean']==5.5 and r['supported_cells']==3 and r['supported_conditions']==2
    assert r['cell_available_slot_mean_distribution']['median']==2 and r['slot_distribution']['count']==12
    assert summary['cohort']['registered_cells']==4 and summary['by_anonymous_condition_support_only']['G3']['responses']['d02']['supported_cells']==0
    text=json.dumps(summary['static_support_only'])+json.dumps(summary['by_anonymous_condition_support_only'])
    for forbidden in ('median','q25','q75','condition_equal_cell_mean','uid'): assert forbidden not in text
    empty=q.aggregate([record('X','G0',0,False)])['responses']['cv0']
    assert empty['condition_equal_cell_mean'] is None and empty['cell_available_slot_mean_distribution']['median'] is None
    assert q.distribution([1e308,1e308])['median']==1e308


def synthetic_source(tmp_path):
    root=tmp_path/'old';root.mkdir(); registry={};artifacts={};eligible={'A','B','V'}
    for uid,role in [('A','train'),('B','train'),('V','val'),('S','test'),('P','pending'),('SHORT','train')]:
        registry[uid]=dict(role=role,condition_index=0,metadata=dict(Cell_type='T',SOC='50',Temperature='24'))
        if uid not in ('A','B'):continue
        folder=root/uid;folder.mkdir();raw=body(columns());(folder/'PROVIDED_MEMBER.raw.bin').write_bytes(raw)
        q.write(folder/'INPUT.json',dict(prefix_eligible=True,fixed_prefix_rows=4,history_capacity_mask=[True]*4,
                source_row_keys=KEYS,capacity_history_ratio=RATIOS))
        artifacts[uid]={f:q.sha(folder/f) for f in ('INPUT.json','PROVIDED_MEMBER.raw.bin')}
    return q.bound.BoundSource(root,registry,eligible,artifacts,dict(opaque_synthetic_binding=True))


def setup_mock(tmp_path,monkeypatch):
    source=synthetic_source(tmp_path)
    monkeypatch.setattr(q,'EXPECTED_CELLS',2);monkeypatch.setattr(q.bound,'bind_source',lambda:source)
    monkeypatch.setattr(q,'locations',lambda a,b:None)
    monkeypatch.setattr(q,'identity',lambda:{'synthetic_code_and_protocol_sha256':'a'*64})
    return source,tmp_path/'private',tmp_path/'public'


def test_prepare_only_train_inputs_then_build_cache_only_once_and_keep_missing(tmp_path,monkeypatch):
    source,private,public=setup_mock(tmp_path,monkeypatch)
    real=q.parse_selected_slots
    monkeypatch.setattr(q,'parse_selected_slots',lambda *args:pytest.fail('prepare decoded raw scalar'))
    q.prepare(private,public)
    assert [x['uid'] for x in q.read(private/'SELECTION.json')]==['A','B']
    assert len(source.access_log)==2 and all(x['role']=='train' and x['decoded_artifact']=='INPUT.json' for x in source.access_log)
    monkeypatch.setattr(q,'parse_selected_slots',real)
    locksha=q.sha(public/'EXECUTION_LOCK.json');result=q.build(locksha,private,public)
    assert result['cells_completed']==2 and result['counters']['selected_json_scalar_decodes']==72
    assert result['future_label_decodes']==result['val_test_pending_payload_decodes']==result['new_ZIP_member_opens']==result['fit_calls']==0
    assert 'uid' not in json.dumps(result) and 'original_ratios' not in json.dumps(result)
    assert q.read(private/'DONE.json')['qualification_sha256']==q.sha(public/'QUALIFICATION.json')
    prior=q.sha(public/'QUALIFICATION.json')
    with pytest.raises(FileExistsError):q.build(locksha,private,public)
    assert prior==q.sha(public/'QUALIFICATION.json') and not(private/'FAILURE.json').exists()


def test_bad_common_contract_preserves_failure_and_does_not_retry_or_replace_cell(tmp_path,monkeypatch):
    source,private,public=setup_mock(tmp_path,monkeypatch)
    cols=columns();cols[q.SHARED][KEYS[-1]]=6
    raw=source.private_root/'B/PROVIDED_MEMBER.raw.bin';raw.write_bytes(body(cols));source.artifacts['B'][raw.name]=q.sha(raw)
    q.prepare(private,public);locksha=q.sha(public/'EXECUTION_LOCK.json')
    with pytest.raises(q.QualificationError,match='RATIO_MISMATCH'):q.build(locksha,private,public)
    failure=q.read(private/'FAILURE.json');assert failure['completed_cells']==1 and failure['uid']=='B'
    assert q.read(public/'QUALIFICATION.json')['status']=='STOP_NO_RETRY' and not(private/'DONE.json').exists()
    assert (private/'A/SELECTED_SLOTS.json').is_file() and not(private/'V').exists()
    assert q.read(private/'B/SELECTED_SLOTS.json')['selection']['numeric'][q.SHARED][-1]==6
    assert q.read(private/'B/FAILURE.json')==failure
    with pytest.raises(FileExistsError):q.build(locksha,private,public)


def test_wrong_role_input_and_identity_drift_refused_before_cache_values(tmp_path,monkeypatch):
    source,private,public=setup_mock(tmp_path,monkeypatch)
    with pytest.raises(q.bound.DataContractError):q.bound.checked_artifact(source,'V','INPUT.json','train')
    q.prepare(private,public);locksha=q.sha(public/'EXECUTION_LOCK.json')
    monkeypatch.setattr(q,'identity',lambda:{'synthetic_code_and_protocol_sha256':'b'*64})
    with pytest.raises(q.QualificationError,match='PROTOCOL_CHANGED'):q.build(locksha,private,public)
    assert not(private/'CLAIM.json').exists() and not(private/'QUALIFICATION.json').exists()

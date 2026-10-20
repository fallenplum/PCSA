"""人工数据验收；不打开真实Farasis文件，不执行拟合。"""
import copy
import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from scripts import prepare_farasis_provided_capacity_prefixes as m

T0 = datetime(2025, 1, 1)


def tm(seconds):
    return (T0 + timedelta(seconds=seconds)).isoformat()


def table_row(key=0, seconds=5, capacity=70., index=0):
    return dict(index=index, worksheet_row=index+2, identifier=m.ids.canonical(f'rpt{key}'),
                timestamp=tm(seconds), capacity=capacity, capacity_valid=capacity is not None and capacity>0,
                capacity_raw=capacity)


def row(seconds, rpt=None, current=1., source='synthetic', **extra):
    result={'time_stamp':tm(seconds),'current (A)':current,'voltage (V)':3.5,'temp':25.,
            'source':source,'rpt':rpt,'step_no':0,'total_dischg_thrgh_ah_rounded':-1.}
    result.update(extra)
    return result


def basic_rows():
    # r=20; c=604820. Last c+1 row is audit boundary only.
    return [row(0,0),row(10,0),row(20,None),row(30,None),row(604810,None),row(604821,None)]


def feed(rows, table=None):
    state=m.PrefixState(table or [table_row()],73.)
    for observation in rows:
        keep,_,_=state.feed(observation)
        if not keep:break
    return state


def test_initial_unique_and_table_time_inside_episode():
    state=feed(basic_rows())
    assert state.status=='BUILT_PREFIX'
    assert state.reference.isoformat()==tm(20)
    assert state.inputs()['capacity_history'][0]['capacity_over_nominal']==70/73
    outside=feed(basic_rows(),[table_row(seconds=11)])
    assert outside.status=='UNCONSTRUCTIBLE_INITIAL_TABLE_TIME_OUTSIDE_EPISODE'
    assert feed(basic_rows(),[table_row(),table_row(index=1)]).status=='UNCONSTRUCTIBLE_INITIAL_RPT_ZERO_NOT_UNIQUE'


@pytest.mark.parametrize('missing',[None,float('nan')])
def test_null_and_nan_leave_initial_episode(missing):
    state=feed([row(0,0),row(10,0),row(20,missing),row(604821,None)])
    assert state.status=='BUILT_PREFIX'
    assert state.inputs()['RAW_rpt_missing_rows']==1


def test_source_change_does_not_split_same_rpt_episode():
    state=feed([row(0,0,source='a'),row(10,0,source='b'),row(20,None),row(604821,None)])
    assert len(state.events)==1
    assert state.events[0]['time_last']==tm(10)


def test_future_capacity_and_future_duplicate_do_not_rewrite_prefix():
    observations=[row(0,0),row(10,0),row(20,None),row(100,1),row(110,1),row(120,None),row(604821,None)]
    table=[table_row(),table_row(1,105,69.,1),table_row(2,700000,68.,2)]
    original=feed(observations,table)
    altered=copy.deepcopy(table)
    altered[-1].update(capacity=999999.,capacity_raw=999999.)
    altered.append(table_row(1,800000,500.,3))
    changed=feed(observations,altered)
    assert original.inputs()==changed.inputs()
    assert original.events==changed.events
    assert changed.targets()['repeated_identifier_counts']=={'1':2}
    assert original.targets()!=changed.targets()


def test_prefix_duplicate_same_episode_rejected():
    table=[table_row(),table_row(1,105,index=1),table_row(1,106,index=2)]
    state=feed([row(0,0),row(10,0),row(20,None),row(100,1),row(110,1),row(120,None)],table)
    assert state.status=='UNCONSTRUCTIBLE_DUPLICATE_PREFIX_TABLE_RECORDS'
    assert len(state.inputs()['capacity_history'])==1


def test_post_cutoff_boundary_fields_and_later_suffix_do_not_enter_inputs():
    prefix=[row(0,0),row(10,0),row(20,None),row(604810,1)]
    table=[table_row(),table_row(1,604810,index=1)]
    a=feed(prefix+[row(604821,None),row(700000,None)],table)
    b=feed(prefix+[row(604821,'UNPARSABLE',current=float('nan'),source='other'),row(999999,55)],table)
    assert a.inputs()==b.inputs()
    assert a.events==b.events
    assert len(a.inputs()['capacity_history'])==1  # boundary must not close rpt1
    assert a.episode['rpt']=='1'
    assert a.prefix_rows==4 and a.rows_examined==5
    assert a.inputs()['observed_tail_to_cutoff_seconds']==10


def test_deleting_sole_after_cutoff_witness_remains_partial():
    state=feed(basic_rows()[:-1]);state.stop('PARTIAL_FILE_ENDED_BEFORE_CUTOFF_BOUNDARY')
    assert not state.inputs()['constructible']
    assert state.inputs()['capacity_history']==feed(basic_rows()).inputs()['capacity_history']


@pytest.mark.parametrize('identifier',['unknown','rpt_1',True,''])
def test_nonmissing_unparseable_rpt_is_not_raw(identifier):
    state=feed([row(0,0),row(10,0),row(20,None),row(30,identifier)])
    assert state.status=='UNCONSTRUCTIBLE_SENSOR_RPT_FORMAT'
    assert state.raw_rows==1


def test_revisited_episode_before_cutoff_rejected():
    state=feed([row(0,0),row(10,0),row(20,None),row(30,0)])
    assert state.status=='UNCONSTRUCTIBLE_REVISITED_RPT_EPISODE'


def test_all_raw_missing_and_invalid_capacity_are_preserved():
    state=feed([row(0,0),row(10,0),row(20,1),row(604821,None)],
               [table_row(capacity=None),table_row(1,20,capacity=0,index=1)])
    assert state.status=='BUILT_PREFIX_NO_RAW'
    assert state.inputs()['RAW_support_mask'] is False
    assert state.inputs()['capacity_history'][0]['capacity_valid'] is False
    assert state.targets()['provided_records'][0]['query_support'] is False


def test_raw_value_masks_no_zero_fill():
    state=feed([row(0,0),row(10,0),row(20,None,current=float('nan'),temp=None),row(604821,None)])
    assert state.inputs()['RAW_valid_counts']==dict(current=0,voltage=1,temperature=0)
    assert state.inputs()['RAW_support_mask']


@pytest.mark.parametrize('bad',[row(10,None),dict(time_stamp=None),row(11,None,**{'time_stamp':'2025-01-01T00:00:11+00:00'})])
def test_time_fail_closed(bad):
    state=feed([row(0,0),row(10,0),bad])
    assert state.status.startswith('UNCONSTRUCTIBLE_')
    assert state.prefix_rows==2


def test_exposure_gaps_and_two_capacity_clocks():
    state=feed(basic_rows())
    inputs=state.inputs()
    assert inputs['integrated_coverage_seconds']==30
    assert inputs['unintegrated_observed_seconds']==604780
    assert inputs['observed_absolute_charge_exposure']==pytest.approx(30/3600/73)
    assert inputs['latest_capacity_measurement_age_seconds']==604815
    assert inputs['latest_capacity_availability_age_seconds']==604800


def test_calendar_targets_keep_zero_but_future_support_is_strict():
    table=[table_row(),table_row(1,604820,69.,1),table_row(2,604821,68.,2),table_row(3,604820+366*86400,67.,3)]
    state=feed(basic_rows(),table)
    targets=state.targets()['provided_records']
    assert targets[1]['query_support'] and targets[1]['relative_calendar_day']==0
    assert sum(r['query_support'] and r['relative_calendar_day']>0 for r in targets)==1
    assert targets[-1]['query_support'] is False


def synthetic_unit(tmp_path, observations=None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path=tmp_path/'synthetic.parquet'
    rows=basic_rows() if observations is None else observations
    pq.write_table(pa.Table.from_pylist(rows),path,row_group_size=4)
    file=dict(path=path.name,bytes=path.stat().st_size,sha256=m.pilot.sha(path))
    rpt=dict(path='synthetic.xlsx',sha256='metadata_only',bytes=0,
             header_contract=dict(capacity_header_original='discharge_cap',identifier_header_original='rpt'))
    record=dict(mapping=dict(audit_role='source',cell_type='PA-b1',cell='1',group='g'),
                rpt=[rpt],parquet=[file],updated=[])
    return dict(unit='F01',record=record,sensor=file,official_updated_selected=False,fold=0)


def read_arrow(path):
    import pyarrow as pa
    with pa.memory_map(str(path),'r') as stream:
        return pa.ipc.open_file(stream).read_all().to_pylist()


def test_stream_caches_only_accepted_prefix_and_raw_and_replays(tmp_path):
    unit=synthetic_unit(tmp_path)
    output=tmp_path/'out'
    state,ledger=m.stream_unit(unit,tmp_path,output,[table_row()])
    audit=read_arrow(output/'audit_sensor_prefix.arrow')
    raw=read_arrow(output/'RAW_rpt_missing_observations.arrow')
    assert len(audit)==5 and len(raw)==3
    assert all(x['offset_to_cutoff_seconds']<=0 for x in raw)
    assert all(m.timestamp(x['time_stamp'])<=state.cutoff for x in audit)
    assert ledger['rows_cached_prefix']==5 and ledger['rows_examined_including_boundary']==6
    replay=m.replay_saved_prefix(output,[table_row()],73.,state.boundary,state.status)
    assert replay.inputs()==state.inputs() and replay.events==state.events


def test_saved_raw_cache_tampering_rejected(tmp_path):
    import pyarrow as pa
    unit=synthetic_unit(tmp_path);output=tmp_path/'out'
    state,_=m.stream_unit(unit,tmp_path,output,[table_row()])
    raw=read_arrow(output/'RAW_rpt_missing_observations.arrow');raw[0]['current_A']=99.
    path=output/'RAW_rpt_missing_observations.arrow'
    original=pa.Table.from_pylist(raw)
    with pa.OSFile(str(path),'wb') as stream:
        with pa.ipc.new_file(stream,original.schema) as writer:writer.write_table(original)
    with pytest.raises(m.PrefixBlocked,match='NUMERIC_RAW_CACHE_REPLAY_MISMATCH'):
        m.replay_saved_prefix(output,[table_row()],73.,state.boundary,state.status)


def test_row_budget_partial_does_not_cache_batch_suffix(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'MAX_ROWS',4);monkeypatch.setattr(m,'BATCH_ROWS',2)
    unit=synthetic_unit(tmp_path);output=tmp_path/'out'
    state,_=m.stream_unit(unit,tmp_path,output,[table_row()])
    assert state.status=='PARTIAL_FIXED_ROW_BUDGET'
    assert len(read_arrow(output/'audit_sensor_prefix.arrow'))==4
    assert not state.inputs()['constructible']


def test_arrow_payload_budget_partial_not_consumed(tmp_path,monkeypatch):
    # Separate fake limit below Arrow batch, leaving physical reader unrestricted.
    original=m.pilot.BoundedReader
    monkeypatch.setattr(m.pilot,'BoundedReader',lambda path,budget:original(path,budget=10**8))
    monkeypatch.setattr(m,'BYTE_LIMIT',1)
    unit=synthetic_unit(tmp_path);output=tmp_path/'out'
    state,ledger=m.stream_unit(unit,tmp_path,output,[table_row()])
    assert state.status=='PARTIAL_ARROW_PAYLOAD_BUDGET' and state.prefix_rows==0
    assert read_arrow(output/'audit_sensor_prefix.arrow')==[]
    assert ledger['rows_returned_Arrow']>0


def metadata_manifest():
    cells={}
    for i in range(32):
        file=dict(path=f'old{i}',bytes=0,sha256='metadata')
        cells[str(i)]=dict(mapping=dict(audit_role='source',cell=str(i),group=f'g{i%18}',cell_type='PA-b1'),
            rpt=[dict(header_contract=dict(capacity_header_original='discharge_cap'))],parquet=[file],updated=[])
    cells['sealed']=dict(mapping=dict(audit_role='sealed'),rpt=[dict(header_contract=dict(capacity_header_original='discharge_cap'))])
    cells['other_source']=dict(mapping=dict(audit_role='source'),rpt=[dict(header_contract=dict(capacity_header_original='discharge_ah'))])
    return dict(cells=cells)


def test_metadata_fixed_cohort_fold_and_mandatory_updated():
    manifest=metadata_manifest();manifest['cells']['0']['updated']=[dict(path='updated',bytes=0,sha256='update')]
    units=m.cohort(manifest)
    assert len(units)==32 and units[0]['sensor']['path']=='updated'
    expected=sorted({f'g{i}' for i in range(18)},key=lambda g:hashlib.sha256((m.FOLD_SALT+g).encode()).hexdigest())
    for unit in units:
        assert unit['fold']==expected.index(unit['record']['mapping']['group'])%4
        m.assert_selected(unit)
    units[0]['sensor']=units[0]['record']['parquet'][0]
    with pytest.raises(m.PrefixBlocked,match='MANDATORY_OFFICIAL_VERSION_CHANGED'):m.assert_selected(units[0])


def test_role_guard_refuses_sealed_and_other_capacity_field(tmp_path):
    unit=synthetic_unit(tmp_path)
    unit['record']['mapping']['audit_role']='sealed'
    with pytest.raises(Exception):m.assert_selected(unit)
    unit['record']['mapping']['audit_role']='source'
    unit['record']['rpt'][0]['header_contract']['capacity_header_original']='discharge_ah'
    with pytest.raises(m.PrefixBlocked,match='NON_SELECTED_SOURCE_FIELD'):m.assert_selected(unit)


def frozen_test_queue(tmp_path,monkeypatch):
    private=tmp_path/'private';public=tmp_path/'public'
    private.mkdir();public.mkdir()
    unit=synthetic_unit(tmp_path)
    rpt=tmp_path/'synthetic.xlsx';rpt.write_bytes(b'identity-only-artificial-file')
    unit['record']['rpt'][0].update(bytes=rpt.stat().st_size,sha256=m.pilot.sha(rpt))
    ident=dict(synthetic=True)
    monkeypatch.setattr(m,'identity',lambda:ident)
    monkeypatch.setattr(m,'check_helpers',lambda:None)
    m.pilot.write_json(private/'LOCK.json',dict(identity=ident,units=[unit]))
    m.pilot.write_json(public/'PROVIDED_CAPACITY_PREFIX_LOCK.json',dict(identity=ident,private_lock_sha256=m.pilot.sha(private/'LOCK.json')))
    return private,public


@pytest.mark.parametrize('error',['RPT_ROW_BUDGET_EXCEEDED_NO_EXPANSION','RPT_XML_BYTE_BUDGET_EXCEEDED_NO_EXPANSION'])
def test_rpt_budget_done_partial_and_no_sensor_access(tmp_path,monkeypatch,error):
    private,public=frozen_test_queue(tmp_path,monkeypatch)
    def budget(*args,read_ledger,**kwargs):
        read_ledger.update(rows_seen=4096)
        raise m.pilot.PilotBlocked(error)
    monkeypatch.setattr(m.pilot,'read_rpt',budget)
    monkeypatch.setattr(m,'stream_unit',lambda *a,**k:pytest.fail('sensor must not open'))
    receipt=m.run_next(tmp_path,private=private,public=public)
    assert receipt['status']=='PARTIAL_'+error and not receipt['constructible']
    assert not (private/'HALT.json').exists()
    targets=json.loads((private/'F01'/'TARGETS.json').read_text())
    assert not targets['RPT_table_complete'] and targets['provided_records']==[]
    done=json.loads((private/'F01'/'DONE.json').read_text())
    assert done['cache_replay_status']=='UNAVAILABLE_NO_SENSOR_CACHE_CREATED'


def test_unexpected_rpt_failure_halts_and_is_not_retried(tmp_path,monkeypatch):
    private,public=frozen_test_queue(tmp_path,monkeypatch)
    calls=[]
    def bad(*args,**kwargs):calls.append(1);raise m.pilot.PilotBlocked('IDENTITY_BAD')
    monkeypatch.setattr(m.pilot,'read_rpt',bad)
    with pytest.raises(m.pilot.PilotBlocked):m.run_next(tmp_path,private=private,public=public)
    failure=json.loads((private/'F01'/'FAILURE.json').read_text())
    assert failure['stage']=='RPT_READ'
    with pytest.raises(m.PrefixBlocked,match='PREVIOUS_IMPLEMENTATION_FAILURE_NO_RETRY'):
        m.run_next(tmp_path,private=private,public=public)
    assert len(calls)==1


def test_done_recovery_has_no_source_reread_and_artifact_tampering_rejected(tmp_path,monkeypatch):
    private,public=frozen_test_queue(tmp_path,monkeypatch)
    def budget(*args,**kwargs):raise m.pilot.PilotBlocked('RPT_ROW_BUDGET_EXCEEDED_NO_EXPANSION')
    monkeypatch.setattr(m.pilot,'read_rpt',budget)
    m.run_next(tmp_path,private=private,public=public)
    progress=public/'provided_capacity_prefix_units/F01.json';progress.unlink()
    monkeypatch.setattr(m.pilot,'read_rpt',lambda *a,**k:pytest.fail('completed unit reread'))
    recovered=m.run_next(tmp_path,private=private,public=public)
    assert recovered['recovered_public_receipt_without_source_reread']
    (private/'F01/INPUT.json').write_text('{}')
    with pytest.raises(m.PrefixBlocked,match='COMPLETED_UNIT_ARTIFACT_CHANGED'):
        m.run_next(tmp_path,private=private,public=public)


def test_preexisting_claim_no_automatic_retry(tmp_path,monkeypatch):
    private,public=frozen_test_queue(tmp_path,monkeypatch)
    directory=private/'F01';directory.mkdir();(directory/'CLAIM.json').write_text('{}')
    with pytest.raises(m.PrefixBlocked,match='UNIT_PREVIOUSLY_ATTEMPTED_NO_RETRY'):
        m.run_next(tmp_path,private=private,public=public)


def test_support_gate_needs_valid_history_and_distinct_future_times(tmp_path):
    private=tmp_path/'private';public=tmp_path/'public';units=[]
    for i in range(32):
        name=f'F{i+1:02}';directory=private/name;directory.mkdir(parents=True)
        units.append(dict(unit=name,fold=i%4,record=dict(mapping=dict(group=f'g{i%18}'))))
        m.pilot.write_json(directory/'DONE.json',dict(constructible=True,valid_available_history_count=int(i<24),
             valid_future_records=3,valid_future_distinct_times=2))
    result=m.completion(dict(units=units),private,public)
    assert result['support_gate_pass'] and result['eligible_cells']==24
    # Two rows at one future time cannot preserve the last required cell.
    m.pilot.write_json(private/'F24/DONE.json',dict(constructible=True,valid_available_history_count=1,
             valid_future_records=2,valid_future_distinct_times=1))
    result=m.completion(dict(units=units),private,public)
    assert not result['support_gate_pass'] and result['eligible_cells']==23


def test_physical_metadata_budget_partial_without_fake_cache_replay(tmp_path,monkeypatch):
    unit=synthetic_unit(tmp_path);output=tmp_path/'out'
    monkeypatch.setattr(m,'BYTE_LIMIT',1)
    state,ledger=m.stream_unit(unit,tmp_path,output,[table_row()])
    assert state.status=='PARTIAL_PHYSICAL_BYTE_BUDGET'
    assert not (output/'audit_sensor_prefix.arrow').exists()
    assert ledger['physical_bytes_read']==0 and ledger['rows_cached_prefix']==0


def test_prepare_rejects_stale_artificial_acceptance_before_manifest_access(tmp_path,monkeypatch):
    acceptance=tmp_path/'ARTIFICIAL_ACCEPTANCE.json'
    acceptance.write_text(json.dumps(dict(acceptance_pass=True,source_sha256={})))
    monkeypatch.setattr(m,'ACCEPTANCE',acceptance)
    monkeypatch.setattr(m,'check_helpers',lambda:None)
    monkeypatch.setattr(m.pilot,'load_manifest',lambda:pytest.fail('stale preflight must stop before source metadata'))
    with pytest.raises(m.PrefixBlocked,match='ARTIFICIAL_PREFLIGHT_IDENTITY_NOT_CONFIRMED'):
        m.prepare(tmp_path,private=tmp_path/'private',public=tmp_path/'public')

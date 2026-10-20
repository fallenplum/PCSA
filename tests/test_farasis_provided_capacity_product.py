"""Pure artificial cached products; no real source targets/raw/Arrow accessed."""
import copy
import json
from pathlib import Path

import pytest

from scripts import qualify_farasis_provided_capacity_product as m


def target_row(key,stamp='2025-01-01T00:00:00',capacity=70.):
    return dict(identifier=m.source.ids.canonical(f'rpt{key}'),timestamp=stamp,capacity=capacity,
                capacity_valid=capacity is not None and capacity>0,unique_ID=True)


def targets():
    return dict(RPT_table_complete=True,repeated_identifier_counts={},provided_records=[
        target_row(0),target_row(1,'2025-02-01T00:00:00'),target_row(2,'2025-03-01T00:00:00')])


def test_recomputes_duplicates_instead_of_trusting_zero_counter():
    value=targets();value['provided_records'].append(target_row(1,'2025-04-01T00:00:00'))
    summary,detail=m.inspect_targets(value,dict(RPT_table_complete=True))
    assert summary['issues']['duplicate_ID']==2
    assert summary['issues']['repeated_count_metadata_conflict']==1
    assert summary['issues']['unique_ID_metadata_conflict']==2
    assert len(value['provided_records'])==4


def test_unparseable_original_and_forged_canonical_metadata_are_conflicts():
    value=targets();value['provided_records'][1]['identifier']['original']='rpt_1'
    summary,_=m.inspect_targets(value,dict(RPT_table_complete=True))
    assert summary['issues']['unsupported_ID']==1
    assert summary['issues']['identifier_metadata_conflict']==1


@pytest.mark.parametrize('stamp',['not-a-time',None,'2025-02-01T00:00:00+00:00'])
def test_unparseable_or_mixed_timezone_is_product_conflict(stamp):
    value=targets();value['provided_records'][1]['timestamp']=stamp
    assert m.inspect_targets(value,dict(RPT_table_complete=True))[0]['issues']['invalid_table_time']>=1


def test_no_high_capacity_threshold_and_nonpositive_mask_retained():
    value=targets();value['provided_records'][1]['capacity']=1e30
    value['provided_records'][2].update(capacity=None,capacity_valid=False)
    before=copy.deepcopy(value)
    summary,_=m.inspect_targets(value,dict(RPT_table_complete=True))
    assert not any(summary['issues'].values()) and summary['old_capacity_valid_mask_count']==2
    assert before==value


def artificial_source(tmp_path,monkeypatch):
    private=tmp_path/'source';public=tmp_path/'public';private.mkdir();public.mkdir()
    identity=dict(artificial_source=True)
    monkeypatch.setattr(m.source,'identity',lambda:identity)
    monkeypatch.setattr(m.source,'check_helpers',lambda:None)
    units=[]
    groups=sorted({f'g{i}' for i in range(18)},key=lambda g:m.hashlib.sha256((m.source.FOLD_SALT+g).encode()).hexdigest())
    for i,name in enumerate(m.UNITS):
        file=dict(path=f'synthetic{i}',bytes=0,sha256='a'*64)
        record=dict(mapping=dict(audit_role='source',cell_type='PA-b1',group=f'g{i%18}'),
                    rpt=[dict(header_contract=dict(capacity_header_original='discharge_cap'))],updated=[],parquet=[file])
        fold=groups.index(record['mapping']['group'])%4
        unit=dict(unit=name,record=record,sensor=file,fold=fold,official_updated_selected=False);units.append(unit)
        directory=private/name;directory.mkdir()
        m.write_json(directory/'TARGETS.json',targets());m.write_json(directory/'INPUT.json',dict(synthetic=True))
        (directory/'audit_sensor_prefix.arrow').write_bytes(b'opaque artificial cache not opened')
        artifacts={p.name:m.sha(p) for p in directory.iterdir()}
        done=dict(unit=name,fold=fold,status='BUILT_PREFIX',constructible=True,RAW_support=True,
                  valid_future_records=2,valid_future_distinct_times=2,valid_available_history_count=1,
                  RPT_table_complete=True,artifacts=artifacts)
        m.write_json(directory/'DONE.json',done)
        m.write_json(public/'provided_capacity_prefix_units'/f'{name}.json',m.source.public_receipt(done,directory))
    m.write_json(private/'LOCK.json',dict(identity=identity,units=units))
    m.write_json(public/'PROVIDED_CAPACITY_PREFIX_LOCK.json',dict(identity=identity,private_lock_sha256=m.sha(private/'LOCK.json'),
                 units=[dict(unit=u['unit'],fold=u['fold'],official_updated_selected=False) for u in units]))
    m.write_json(public/'PROVIDED_CAPACITY_PREFIX_COMPLETION.json',dict(units_finished=32,support_gate_pass=True))
    return private,public


def artificial_qualification(tmp_path,monkeypatch,source_private,public):
    private=tmp_path/'qualification';private.mkdir()
    protocol=tmp_path/'SYNTHETIC_PROTOCOL.md';protocol.write_text('artificial protocol')
    monkeypatch.setattr(m,'PROTOCOL',protocol)
    identity=dict(script_sha=m.sha(m.__file__),protocol_sha=m.sha(protocol),tests_sha='b'*64,acceptance_sha='c'*64)
    monkeypatch.setattr(m,'identity',lambda:identity)
    snapshot=m.barrier(source_private,public)
    m.write_json(private/'LOCK.json',dict(identity=identity,snapshot=snapshot,units=list(m.UNITS)))
    m.write_json(public/m.PUBLIC_LOCK,dict(identity=identity,private_lock_sha=m.sha(private/'LOCK.json'),snapshot=snapshot))
    return private


def test_all32_existence_barrier_precedes_any_target_hash_or_decode(tmp_path,monkeypatch):
    private,public=artificial_source(tmp_path,monkeypatch)
    (private/'F32/DONE.json').unlink()
    original=m.sha
    def no_targets(path):
        if Path(path).name=='TARGETS.json':pytest.fail('incomplete barrier opened TARGETS')
        return original(path)
    monkeypatch.setattr(m,'sha',no_targets)
    with pytest.raises(m.QualificationBlocked,match='ALL_32_SOURCE_BARRIER_NOT_COMPLETE'):m.barrier(private,public)


def test_barrier_checks_hashes_but_never_opens_arrow(tmp_path,monkeypatch):
    private,public=artificial_source(tmp_path,monkeypatch)
    original=m.sha
    def no_arrow(path):
        if Path(path).suffix=='.arrow':pytest.fail('Arrow cache must not reopen')
        return original(path)
    monkeypatch.setattr(m,'sha',no_arrow)
    assert set(m.barrier(private,public)['unit_targets_sha256'])==set(m.UNITS)
    (private/'F32/TARGETS.json').write_text('{}')
    with pytest.raises(m.QualificationBlocked,match='SOURCE_NONARROW_ARTIFACT_CHANGED'):m.barrier(private,public)


def test_pass_certificate_and_public_verifier_never_read_private_targets(tmp_path,monkeypatch):
    source_private,public=artificial_source(tmp_path,monkeypatch)
    private=artificial_qualification(tmp_path,monkeypatch,source_private,public)
    certificate=m.run(source_private=source_private,private=private,public=public)
    assert certificate['status']=='PASS' and certificate['duplicate_ID_cases']==0
    assert len(certificate['unit_targets_sha256'])==32
    original=m.read_json
    def no_targets(path):
        if Path(path).name=='TARGETS.json':pytest.fail('verifier decoded target')
        return original(path)
    monkeypatch.setattr(m,'read_json',no_targets)
    assert m.verify_public_certificate_binding(public)['status']=='PASS'
    with pytest.raises(m.QualificationBlocked,match='QUALIFICATION_ALREADY_ATTEMPTED_NO_RETRY'):
        m.run(source_private=source_private,private=private,public=public)
    public_text=(public/m.CERTIFICATE).read_text()
    assert 'rpt0' not in public_text and '2025-01-01' not in public_text
    changed=dict(m.identity(),tests_sha='d'*64)
    monkeypatch.setattr(m,'identity',lambda:changed)
    with pytest.raises(m.QualificationBlocked,match='QUALIFICATION_CURRENT_PREFLIGHT_IDENTITY_CHANGED'):
        m.verify_public_certificate_binding(public)


def test_one_incomplete_table_stops_entire_stage_without_dropping_case(tmp_path,monkeypatch):
    source_private,public=artificial_source(tmp_path,monkeypatch)
    directory=source_private/'F32'
    value=targets();value['RPT_table_complete']=False;m.write_json(directory/'TARGETS.json',value)
    done=m.read_json(directory/'DONE.json');done['RPT_table_complete']=False;done['artifacts']['TARGETS.json']=m.sha(directory/'TARGETS.json')
    m.write_json(directory/'DONE.json',done)
    m.write_json(public/'provided_capacity_prefix_units/F32.json',m.source.public_receipt(done,directory))
    private=artificial_qualification(tmp_path,monkeypatch,source_private,public)
    result=m.run(source_private=source_private,private=private,public=public)
    assert result['status']=='STOP' and result['incomplete_table_cases']==1 and len(result['units'])==32
    with pytest.raises(m.QualificationBlocked,match='PRODUCT_QUALIFICATION_NOT_PASS'):m.verify_public_certificate_binding(public)


def test_snapshot_failure_preserves_attempt_and_forbids_retry(tmp_path,monkeypatch):
    source_private,public=artificial_source(tmp_path,monkeypatch)
    private=artificial_qualification(tmp_path,monkeypatch,source_private,public)
    (source_private/'F01/TARGETS.json').write_text('{}')
    with pytest.raises(m.QualificationBlocked):m.run(source_private=source_private,private=private,public=public)
    assert (private/'CLAIM.json').exists() and (private/'FAILURE.json').exists()
    with pytest.raises(m.QualificationBlocked,match='QUALIFICATION_ALREADY_ATTEMPTED_NO_RETRY'):
        m.run(source_private=source_private,private=private,public=public)

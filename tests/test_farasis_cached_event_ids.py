"""Artificial-only cached ID/pairing/boundary/one-attempt checks."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import postprocess_farasis_cached_event_ids as audit

HEADER=dict(identifier_header_original="rpt",capacity_header_original="discharge_cap",timestamp_header_original="time_stamp")


def row(identifier="rpt1", capacity="100", when="2020-01-01T00:10:00", dcr="2020-01-01T00:11:00", worksheet=2):
    return dict(worksheet_row=worksheet,timestamp=when,
                raw_allowed_values=dict(rpt=identifier,discharge_cap=capacity,time_stamp=when,time_stamp_dcr=dcr))


def block(kind="step", identifier="1", start="2020-01-01T00:01:00", end="2020-01-01T00:40:00", closed=True):
    return dict(kind=kind,rpt_identifiers=[identifier],key=["ARTIFICIAL_RPT",identifier,"2"],
                first_row=1,last_row=2400,time_first=start,time_last=end,
                candidate_observed_block_closed=closed,long_voltage_change_bucket=True,
                net_voltage_change=-.5,positive_Ah=200.,negative_Ah=100.)


def files(tmp_path, rows, blocks):
    old,events=tmp_path/'old.json',tmp_path/'events.jsonl'
    old.write_text(json.dumps(dict(RPT_rows=rows)),encoding='utf8')
    events.write_text(''.join(json.dumps(b)+'\n' for b in blocks),encoding='utf8')
    return old,events


def test_only_exact_observed_prefix_and_integer_formats_are_accepted():
    for value,expected in [('rpt1','1'),('RPT001','1'),(' rPt2 ','2'),(1,'1'),(1.0,'1'),('01.000','1'),('0','0')]:
        got=audit.canonical(value)
        assert got['canonical']==expected and got['original']==value
    for value in ('rpt_1','rpt-1','rpt 1','rpt#1','rpt1.0','rpt１','rpt1_extra','1e0',-1,1.1,float('inf'),True,None):
        assert audit.canonical(value)['canonical'] is None


def test_time_boundaries_and_incomparable_timezone_are_distinct():
    a,b='2020-01-01T00:00:00','2020-01-01T01:00:00'
    assert audit.relation(a,a,b)=='AT_START'
    assert audit.relation(b,a,b)=='AT_END'
    assert audit.relation(a,a,a)=='AT_BOTH'
    assert audit.relation('2020-01-01T00:30:00',a,b)=='INSIDE'
    assert audit.relation(a+'+00:00',a,b)=='INCOMPARABLE_TIMEZONES'
    assert audit.relation(None,a,b)=='UNPARSED'


def test_all_duplicate_and_time_only_candidates_survive_ratio_diagnostic(tmp_path):
    rows=[row(),row('RPT01','101',worksheet=3)]
    blocks=[block(),block(kind='source'),block(start='2020-01-02T00:00:00',end='2020-01-02T01:00:00'),block(identifier=None)]
    old,events=files(tmp_path,rows,blocks)
    out=tmp_path/'out'
    result=audit.process_case(old,events,HEADER,out)
    pairs=[json.loads(s) for s in (out/'ALL_CANDIDATE_PAIRS.jsonl').read_text().splitlines()]
    saved=[json.loads(s) for s in (out/'ALL_TABLE_RECORDS.jsonl').read_text().splitlines()]
    assert len(pairs)==8 and len(saved)==2
    assert [s['identifier']['original'] for s in saved]==['rpt1','RPT01']
    assert all(s['canonical_table_record_count']==2 for s in saved)
    assert result['counts']['eligible_closed_long_voltage_down_step_pairs']==2
    assert result['counts']['negative_ratio_1_percent_eligible_pairs']==2
    assert result['counts'].get('positive_ratio_1_percent_eligible_pairs',0)==0
    assert result['counts']['eligible_unique_steps']==1 and result['counts']['eligible_unique_table_records']==2
    assert any(p['reason']=='TIME_CONTAINMENT_ONLY_ID_MISSING_OR_CONFLICTING' for p in pairs)
    assert any(p['reason']=='CANONICAL_ID_ONLY_TIME_OUTSIDE_OR_UNPARSED' for p in pairs)
    assert all(not p['unique_pair_selected'] and not p['ratio_is_quality_mask_or_unit_certificate'] for p in pairs)


def test_DCR_time_cannot_substitute_for_capacity_timestamp(tmp_path):
    old,events=files(tmp_path,[row(when='2020-02-01T00:00:00')],[block()])
    out=tmp_path/'out'
    result=audit.process_case(old,events,HEADER,out)
    pair=json.loads((out/'ALL_CANDIDATE_PAIRS.jsonl').read_text())
    assert pair['DCR_timestamp_relation']=='INSIDE'
    assert pair['capacity_timestamp_relation']=='AFTER'
    assert not pair['closed_long_step_voltage_down_ID_and_time_support']
    assert result['counts'].get('eligible_closed_long_voltage_down_step_pairs',0)==0


def test_ratio_bounds_are_inclusive_and_never_remove_candidate_rows(tmp_path):
    assert audit.within(.99) and audit.within(1.01)
    assert not audit.within(.9899) and not audit.within(1.0101) and not audit.within(None)
    old,events=files(tmp_path,[row(capacity='99999'),row(capacity='nan',worksheet=3)],[block()])
    out=tmp_path/'out'
    result=audit.process_case(old,events,HEADER,out)
    assert len((out/'ALL_CANDIDATE_PAIRS.jsonl').read_text().splitlines())==2
    assert result['counts']['eligible_closed_long_voltage_down_step_pairs']==2
    assert result['counts'].get('negative_ratio_1_percent_eligible_pairs',0)==0


def test_unsupported_identifier_remains_time_only_and_table_row_preserved(tmp_path):
    old,events=files(tmp_path,[row('rpt_1')],[block()])
    out=tmp_path/'out'
    result=audit.process_case(old,events,HEADER,out)
    assert result['counts']['unsupported_table_identifiers']==1
    assert result['counts'].get('eligible_closed_long_voltage_down_step_pairs',0)==0
    pair=json.loads((out/'ALL_CANDIDATE_PAIRS.jsonl').read_text())
    assert not pair['canonical_id_supported'] and pair['original_table_identifier']['original']=='rpt_1'


def fake_contract_tree(tmp_path,monkeypatch):
    base,public=tmp_path/'base',tmp_path/'public'
    base.mkdir();public.mkdir()
    monkeypatch.setattr(audit,'BASE',base);monkeypatch.setattr(audit,'PUBLIC',public)
    manifest=base/'PRIVATE_AUDIT_MANIFEST.json';manifest.write_text('{}')
    selection=base/'source_pilot/SELECTION.json';selection.parent.mkdir()
    cases=[dict(case=name,record=dict(mapping=dict(audit_role='source'),rpt=[dict(header_contract=HEADER)])) for name in audit.CASES]
    selection.write_text(json.dumps(dict(cases=cases)))
    monkeypatch.setattr(audit,'MANIFEST_SHA',audit.sha(manifest));monkeypatch.setattr(audit,'SELECTION_SHA',audit.sha(selection))
    old=dict(case_artifact_sha256={})
    coord=dict(status='FIXED_SOURCE_COORDINATE_EVENT_AUDIT_FINISHED_NO_MODELLING',cases_completed=10,
               identity=dict(reader_sha256=audit.COORD_READER_SHA),cases={})
    for name in audit.CASES:
        paths=audit.cache_paths(name)
        for p in paths.values():p.parent.mkdir(parents=True,exist_ok=True)
        paths['old_RPT_cache_sha256'].write_text(json.dumps(dict(RPT_rows=[])))
        paths['event_stream_sha256'].write_text('')
        paths['coordinate_case_result_sha256'].write_text('{}')
        old['case_artifact_sha256'][name]=audit.sha(paths['old_RPT_cache_sha256'])
        coord['cases'][name]=dict(events_sha256=audit.sha(paths['event_stream_sha256']),result_sha256=audit.sha(paths['coordinate_case_result_sha256']))
    audit.write(public/'SOURCE_PILOT_RESULT.json',old);audit.write(public/'COORDINATE_EVENT_RESULT.json',coord)
    return base,public,coord


def test_ten_case_barrier_before_any_value_pair_processing(tmp_path,monkeypatch):
    base,public,coord=fake_contract_tree(tmp_path,monkeypatch)
    coord['cases_completed']=9
    audit.write(public/'COORDINATE_EVENT_RESULT.json',coord)
    with pytest.raises(audit.PostprocessBlocked,match='BARRIER_NOT_REACHED'):
        audit.contract()


def test_all_ten_synthetic_cache_run_and_single_attempt_guard(tmp_path,monkeypatch):
    base,public,_=fake_contract_tree(tmp_path,monkeypatch)
    private=tmp_path/'postprocess'
    audit.prepare(private,public)
    result=audit.run(private,public)
    assert result['cases_completed']==10 and result['raw_XLSX_Arrow_reads']==result['fits']==0
    with pytest.raises(audit.PostprocessBlocked,match='SINGLE_CACHE_POSTPROCESS'):
        audit.run(private,public)


def test_changed_cache_fails_before_claim(tmp_path,monkeypatch):
    base,public,_=fake_contract_tree(tmp_path,monkeypatch)
    private=tmp_path/'postprocess'
    audit.prepare(private,public)
    p=audit.cache_paths('P01')['event_stream_sha256'];p.write_text('tampered')
    with pytest.raises(audit.PostprocessBlocked,match='IDENTITY_CHANGED'):
        audit.run(private,public)
    assert not (private/'CLAIM.json').exists()


def test_case_failure_preserved_and_stops_without_auto_retry(tmp_path,monkeypatch):
    _,public,_=fake_contract_tree(tmp_path,monkeypatch)
    private=tmp_path/'postprocess';audit.prepare(private,public)
    def fail(*args):raise ValueError('ARTIFICIAL_FAILURE')
    monkeypatch.setattr(audit,'process_case',fail)
    with pytest.raises(ValueError):audit.run(private,public)
    attempt=json.loads((private/'ATTEMPT.json').read_text())
    assert attempt['cases_completed']==0 and attempt['status']=='CACHE_POSTPROCESS_FAILED_NO_RETRY'
    assert (private/'P01/FAILURE.json').is_file() and not (private/'P02').exists()
    with pytest.raises(audit.PostprocessBlocked,match='SINGLE_CACHE_POSTPROCESS'):
        audit.run(private,public)

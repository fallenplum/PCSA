"""Only new finite-coordinate/event risks, on artificial sensor/cache values."""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import audit_farasis_coordinate_events as audit


def raw(t, current=73., source="RPT_example", rpt=1, step=1, V=4.0, counter=-1.):
    return {"time_stamp": (datetime(2020, 1, 1) + timedelta(seconds=t)).isoformat(),
            "current (A)": current, "voltage (V)": V, "temp": 25., "source": source,
            "rpt": rpt, "step_no": step, "total_dischg_thrgh_ah_rounded": counter}


def reduce(rows, rpt_rows=()):
    blocks = []
    reducer = audit.EventReducer(73., rpt_rows, blocks.append)
    for row in rows:
        if not reducer.feed(row): break
    return reducer.finish(), blocks


def cached_rpt(t="2020-01-01T00:05:00", identifier="1"):
    return dict(worksheet_row=2, rpt=identifier, file_name=None, capacity_field="discharge_cap",
                capacity_raw="73", capacity_value=73., timestamp=t, dcr_timestamp=None)


def test_trapezoid_has_Ah_units_static_nominal_and_no_extra_divide_two():
    summary, _ = reduce([raw(0), raw(30), raw(60)])
    assert summary["positive_Ah"] == pytest.approx(73 / 60)
    assert summary["negative_Ah"] == 0
    assert summary["Eobs"] == pytest.approx(1 / 60)
    assert summary["covered_seconds"] == 60


def test_sign_change_trapezoid_equals_abs_endpoint_average():
    summary, _ = reduce([raw(0, 73), raw(60, -73)])
    assert summary["positive_Ah"] == summary["negative_Ah"] == pytest.approx(73 / 120)
    assert summary["Eobs"] == pytest.approx(1 / 60)


def test_sixty_seconds_is_inclusive_and_long_gap_not_bridged():
    summary, blocks = reduce([raw(0), raw(60), raw(121), raw(181)])
    assert summary["covered_seconds"] == 120
    assert summary["unintegrated_positive_seconds"] == 61
    assert summary["interval_counts"]["LONG_GAP_NO_INTEGRATION"] == 1
    assert all(not b["candidate_observed_block_closed"] for b in blocks)


def test_source_boundary_is_not_integrated_and_revisit_is_descriptive():
    summary, _ = reduce([raw(0), raw(30, source="cycling_example"), raw(60), raw(90)])
    assert summary["covered_seconds"] == 30
    assert summary["rpt_name_to_cycling_name_transitions"] == 1
    assert summary["source_revisits"] == 1
    assert summary["measurement_completion_certified"] is False


def test_missing_current_and_unknown_source_not_zero_filled_or_bridged():
    summary, _ = reduce([raw(0), raw(30, current=None), raw(60), raw(90, source=None), raw(120)])
    assert summary["absolute_Ah"] == 0
    assert summary["current_missing_rows"] == 1
    assert summary["interval_counts"]["UNKNOWN_SOURCE_NO_INTEGRATION"] == 2


@pytest.mark.parametrize("badtime", [0, -1])
def test_nonpositive_time_stops_case_before_integral(badtime):
    summary, _ = reduce([raw(0), raw(badtime), raw(60)])
    assert summary["status"] == "UNCERTAIN_NONPOSITIVE_TIME_STOP_CASE"
    assert summary["rows_examined"] == 2 and summary["absolute_Ah"] == 0


def test_uncomparable_timezone_stops_case():
    b = raw(1)
    b["time_stamp"] += "+00:00"
    summary, _ = reduce([raw(0), b])
    assert summary["status"] == "UNCERTAIN_UNCOMPARABLE_TIME_STOP_CASE"


def test_negative_decreasing_provided_counter_never_controls_stop():
    summary, _ = reduce([raw(0, counter=0), raw(30, counter=-1), raw(60, counter=-2)])
    assert summary["rows_examined"] == 3 and summary["provided_counter_negative_differences"] == 2
    assert summary["provided_counter_negative_rows"] == 2 and summary["Eobs"] > 0


def test_closed_long_step_is_candidate_not_capacity_certificate():
    rows = [raw(0, step=1)]
    rows += [raw(60 * i, current=-73., step=2, V=4.2 - .4 * (i-1)/31) for i in range(1, 33)]
    rows += [raw(1980, step=3), raw(2040, source="cycling_example", step=4)]
    summary, blocks = reduce(rows, [cached_rpt()])
    step = next(b for b in blocks if b["kind"] == "step" and b["key"][-1] == "2")
    assert step["candidate_observed_block_closed"] and step["long_voltage_change_bucket"]
    assert step["negative_Ah"] == pytest.approx(73 * 1860 / 3600)
    assert step["net_voltage_change"] == pytest.approx(-.4)
    assert not step["completion_or_standard_full_discharge_certified"]
    assert summary["closed_long_step_candidates"] == 1
    assert step["RPT_candidate_matches"][0]["unique_capacity_correspondence_certified"] is False
    assert step["RPT_candidate_matches"][0]["raw_capacity_divided_by_negative_Ah"] > 0


def test_first_and_last_blocks_keep_truncation_and_nextsource_not_EOF():
    _, blocks = reduce([raw(0), raw(1, source="cycling_example"), raw(2, source="cycling_example")])
    sources = [b for b in blocks if b["kind"] == "source"]
    assert not sources[0]["left_boundary_observed"] and sources[0]["right_boundary_observed"]
    assert sources[1]["left_boundary_observed"] and not sources[1]["right_boundary_observed"]
    assert not any(b["candidate_observed_block_closed"] for b in sources)


def test_gap_at_left_or_right_boundary_prevents_closed_step_claim():
    _, blocks = reduce([raw(0, step=1), raw(61, step=2), raw(62, step=2), raw(63, step=3)])
    middle = next(b for b in blocks if b["kind"] == "step" and b["key"][-1] == "2")
    assert not middle["candidate_observed_block_closed"]
    _, blocks = reduce([raw(0, step=1), raw(1, step=2), raw(2, step=2), raw(63, step=3)])
    middle = next(b for b in blocks if b["kind"] == "step" and b["key"][-1] == "2")
    assert not middle["candidate_observed_block_closed"]


def test_one_to_many_RPT_time_pairs_are_preserved_without_unit_selection():
    a, b = cached_rpt(), cached_rpt()
    b.update(worksheet_row=3, capacity_field="discharge_ah", capacity_raw="262800", capacity_value=262800.)
    _, blocks = reduce([raw(0), raw(1, step=2), raw(600, step=2), raw(601, step=3)], [a,b])
    source = next(b for b in blocks if b["kind"] == "source")
    assert len(source["RPT_candidate_matches"]) == 2
    assert all(not m["unique_capacity_correspondence_certified"] for m in source["RPT_candidate_matches"])


def make_sensor_file(tmp_path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq
    p = tmp_path / "artificial.parquet"
    pq.write_table(pa.Table.from_pylist(rows),p)
    return dict(mapping=dict(audit_role="source", cell_type="PA-b1"),
                parquet=[dict(path=p.name, sha256=audit.pilot.sha(p))])


def test_arrow_cache_stops_at_consumed_row_not_returned_batch_tail(tmp_path, monkeypatch):
    import pyarrow as pa
    rows = [raw(i) for i in range(8)]
    rows[5]["time_stamp"] = rows[0]["time_stamp"]
    record = make_sensor_file(tmp_path, rows)
    monkeypatch.setattr(audit, "MAX_ROWS", 8)
    monkeypatch.setattr(audit, "BATCH_ROWS", 4)
    out = tmp_path / "audit"
    summary, ledger = audit.execute_case(dict(record=record), tmp_path, out, [])
    assert summary["rows_examined"] == ledger["rows_cached"] == 6
    assert ledger["Arrow_rows_returned"] == 8
    with pa.memory_map(str(out / "sensor_prefix.arrow"),"r") as f:
        reader = pa.ipc.open_file(f)
        assert sum(reader.get_batch(i).num_rows for i in range(reader.num_record_batches)) == 6
    replay = audit.replay_cache(out / "sensor_prefix.arrow",73.,[])
    assert replay["summary"] == summary
    assert replay["canonical_events_sha256"] == audit.pilot.sha(out / "events.jsonl")


def test_fixed_row_cap_saves_only_fixed_prefix_and_replays(tmp_path, monkeypatch):
    rows = [raw(i) for i in range(12)]
    record = make_sensor_file(tmp_path, rows)
    monkeypatch.setattr(audit, "MAX_ROWS", 8)
    monkeypatch.setattr(audit, "BATCH_ROWS", 4)
    out = tmp_path / "audit"
    summary, ledger = audit.execute_case(dict(record=record),tmp_path,out,[])
    assert ledger["rows_cached"] == ledger["Arrow_rows_returned"] == summary["rows_examined"] == 8
    assert summary["status"] == "PARTIAL_FIXED_ROW_CAP"
    replay = audit.replay_cache(out / "sensor_prefix.arrow",73.,[])
    replay["summary"]["status"] = summary["status"]
    assert replay["summary"] == summary
    assert replay["canonical_events_sha256"] == audit.pilot.sha(out / "events.jsonl")


def test_metadata_byte_budget_is_partial_without_fake_cache_pass(tmp_path, monkeypatch):
    record = make_sensor_file(tmp_path, [raw(0), raw(1)])
    monkeypatch.setattr(audit, "BYTE_LIMIT", 1)
    out = tmp_path / "audit"
    summary, ledger = audit.execute_case(dict(record=record),tmp_path,out,[])
    assert summary["status"] == "PARTIAL_PHYSICAL_BYTE_BUDGET"
    assert summary["rows_examined"] == 0 and not (out / "sensor_prefix.arrow").exists()
    assert (out / "read_ledger.json").is_file()


def test_sealed_guard_precedes_path_open_and_one_attempt_guard(tmp_path):
    with pytest.raises(audit.pilot.PilotBlocked, match="SEALED"):
        audit.execute_case(dict(record=dict(mapping=dict(audit_role="sealed"))), tmp_path,tmp_path,[])
    (tmp_path / "EXECUTION_CLAIM.json").write_text("{}")
    with pytest.raises(audit.QualificationBlocked, match="ONE_COORDINATE_ATTEMPT"):
        audit.run(tmp_path,tmp_path,private=tmp_path,public=tmp_path)


def mock_preparation(monkeypatch, records):
    cases = [dict(case=f"P{i+1:02}",record=r) for i,r in enumerate(records)]
    monkeypatch.setattr(audit,"load_preparation",lambda *args: (dict(cases=cases,old_case_cache_sha256={c['case']:'fake' for c in cases}),{}))
    monkeypatch.setattr(audit.pilot,"verify_all_files",lambda *args: 0)
    monkeypatch.setattr(audit,"rpt_cache",lambda *args: [])
    monkeypatch.setattr(audit,"identity",lambda: dict(artificial=True))


def test_program_replay_mismatch_has_current_case_failure_ledger(tmp_path,monkeypatch):
    record = make_sensor_file(tmp_path,[raw(0),raw(1)])
    mock_preparation(monkeypatch,[record])
    monkeypatch.setattr(audit,"replay_cache",lambda *args: dict(summary=dict(status="WRONG"),canonical_events_sha256="wrong"))
    private,public=tmp_path/'private',tmp_path/'public'
    private.mkdir()
    with pytest.raises(audit.QualificationBlocked,match="REPLAY_MISMATCH"):
        audit.run(tmp_path,tmp_path,private=private,public=public)
    failed=json.loads((private/'P01/CASE_FAILURE.json').read_text())
    assert failed['stage']=='REPLAY_PRIVATE_AUDIT_CACHE_AND_COMPARE_EVENTS'
    assert failed['read_ledger_present'] and failed['program_failure_stops_remaining_cases']
    assert json.loads((private/'ATTEMPT.json').read_text())['completed_cases']==0


def test_metadata_physical_budget_partial_continues_fixed_other_cases(tmp_path,monkeypatch):
    record = make_sensor_file(tmp_path,[raw(0),raw(1)])
    mock_preparation(monkeypatch,[record,record])
    monkeypatch.setattr(audit,'BYTE_LIMIT',1)
    private,public=tmp_path/'private',tmp_path/'public'
    private.mkdir()
    result=audit.run(tmp_path,tmp_path,private=private,public=public)
    assert result['cases_completed']==result['partial_or_uncertain_cases']==2
    for name in ('P01','P02'):
        record=json.loads((private/name/'RESULT.json').read_text())
        assert record['status']=='PARTIAL_PHYSICAL_BYTE_BUDGET'
        assert record['sensor_cache_sha256'] is None
        assert record['cache_replay_status']=='UNAVAILABLE_NO_CACHE_CREATED_BEFORE_PHYSICAL_BUDGET'

"""Artificial-only tests: never open real cell observations or future labels."""
import copy
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from xml.sax.saxutils import escape
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import audit_farasis_source_prefix_pilot as pilot


def record(cell, kind="PA-b1", role="source", missing=False, updated=False):
    return dict(mapping=dict(cell=str(cell), group=str(cell), cell_type=kind, audit_role=role),
                parquet=[dict(path=f"fake/{cell}.parquet", documented_missing_aging_class=missing)],
                rpt=[], updated=[dict(path="fake/update.parquet")] if updated else [])


def manifest():
    rows = [record(i * 10 + j, kind) for i, kind in enumerate(pilot.schema.NOMINAL_AH_REFERENCE, 1) for j in (1, 2, 3)]
    rows += [record(999, "PA-b1", "sealed")]
    return dict(cells={r["mapping"]["cell"]: r for r in rows})


def ids(cases):
    return [c["record"]["mapping"]["cell"] for c in cases]


def sensor_rows(q=(0, 100, 3650, 9999)):
    return [dict(zip(pilot.SENSOR_COLUMNS,
                     ((datetime(2020, 1, 1) + timedelta(seconds=i)).isoformat(),
                      (-1) ** i, 3.7, 25.0, "ARTIFICIAL_RPT", 1.0, 2, throughput)))
            for i, throughput in enumerate(q)]


def make_xlsx(path, rows, formulas=()):
    pieces = []
    for i, row in enumerate(rows, 1):
        cells = []
        for j, value in enumerate(row):
            address = f"{chr(65 + j)}{i}"
            if address in formulas:
                cells.append(f'<c r="{address}"><f>FUTURE_POISON()</f><v>99999</v></c>')
            else:
                cells.append(f'<c r="{address}" t="inlineStr"><is><t>{escape(str(value))}</t></is></c>')
        pieces.append(f'<row r="{i}">' + "".join(cells) + "</row>")
    with ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", f'<workbook xmlns="{pilot.schema.MAIN_NS}" xmlns:r="{pilot.schema.REL_NS}"><sheets><sheet name="Test" sheetId="1" r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", f'<Relationships xmlns="{pilot.schema.PACKAGE_REL_NS}"><Relationship Id="rId1" Target="worksheets/sheet1.xml" Type="worksheet"/></Relationships>')
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{pilot.schema.MAIN_NS}"><sheetData>' + "".join(pieces) + "</sheetData></worksheet>")


def rpt_record(path, kind="PA-b1", role="source"):
    r = record(123, kind, role)
    r["rpt"] = [dict(path=path.name, sha256=pilot.sha(path), bytes=path.stat().st_size)]
    return r


def test_selection_is_metadata_hash_only_and_order_independent():
    m = manifest()
    a = pilot.select_cases(m)
    b = pilot.select_cases(dict(cells=dict(reversed(list(m["cells"].items())))))
    assert ids(a) == ids(b)
    assert len(a) == 8
    assert {c["record"]["mapping"]["cell_type"] for c in a} == set(pilot.schema.NOMINAL_AH_REFERENCE)
    assert all(c["record"]["mapping"]["audit_role"] == "source" for c in a)
    altered = copy.deepcopy(m)
    for row in altered["cells"].values():
        row["ignored_future_life"] = "FUTURE_POISON"
        row["ignored_capacity_outcome"] = -99999999
    assert ids(pilot.select_cases(altered)) == ids(a)


def test_updated_and_missing_class_add_at_most_two_cases():
    m = manifest()
    chosen = set(ids(pilot.select_cases(m)))
    extra = [r for r in m["cells"].values() if r["mapping"]["audit_role"] == "source" and r["mapping"]["cell"] not in chosen]
    extra[0]["updated"] = [dict(path="fake/update.parquet")]
    extra[1]["parquet"][0]["documented_missing_aging_class"] = True
    a = pilot.select_cases(m)
    assert len(a) == 10
    assert extra[0] in [c["record"] for c in a] and extra[1] in [c["record"] for c in a]


def test_covered_missing_class_is_not_added_again():
    m = manifest()
    pilot.select_cases(m)[0]["record"]["parquet"][0]["documented_missing_aging_class"] = True
    assert len(pilot.select_cases(m)) == 8


def test_missing_source_type_blocks_instead_of_borrowing_sealed():
    m = manifest()
    for r in m["cells"].values():
        if r["mapping"]["cell_type"] == "PD": r["mapping"]["audit_role"] = "sealed"
    with pytest.raises(pilot.PilotBlocked, match="SOURCE_TYPE_MISSING"):
        pilot.select_cases(m)


@pytest.mark.parametrize("reader", [pilot.read_rpt, pilot.read_sensor_prefix])
def test_sealed_is_rejected_before_any_numeric_file_open(reader, tmp_path):
    with pytest.raises(pilot.PilotBlocked, match="SEALED_OR_UNKNOWN"):
        reader(record(2, role="sealed"), tmp_path)


def test_unknown_role_is_rejected():
    with pytest.raises(pilot.PilotBlocked): pilot.require_source(record(2, role="unknown"))


def test_registered_manifest_identity_blocks_before_decode(tmp_path):
    p = tmp_path / "manifest.json"
    p.write_text("FUTURE_POISON_MUST_NOT_PARSE")
    with pytest.raises(pilot.PilotBlocked, match="MANIFEST_CHANGED"):
        pilot.load_manifest(p)


def test_safe_file_refuses_escape(tmp_path):
    outside = tmp_path / "outside"
    outside.write_text("x")
    child = tmp_path / "child"
    child.mkdir()
    with pytest.raises(pilot.PilotBlocked, match="OUTSIDE"):
        pilot.safe_file(child, "../outside")


@pytest.mark.parametrize("capacity", ["discharge_cap", "discharge_ah"])
def test_rpt_whitelist_keeps_units_uncertain_and_ignores_poison(tmp_path, capacity):
    p = tmp_path / "rpt.xlsx"
    make_xlsx(p, [["rpt", "time_stamp", capacity, "file_name", "efc life", "is_outlier", "s", "dcr_pulse"],
                  [1, "2020-01-01 00:00:00", "73", "local-only", "FUTURE_POISON", "FUTURE_POISON", "FUTURE_POISON", "FUTURE_POISON"]], formulas=("E2", "F2", "G2", "H2"))
    rows, ledger = pilot.read_rpt(rpt_record(p), tmp_path)
    assert len(rows) == 1 and rows[0]["capacity_original_field"] == capacity
    assert rows[0]["capacity_value"] == 73 and rows[0]["raw_capacity_over_static_nominal"] == 1
    assert rows[0]["capacity_unit_conversion_applied"] is False
    assert rows[0]["timestamp_semantics"].startswith("UNCERTAIN")
    assert "FUTURE_POISON" not in json.dumps(rows)
    assert ledger["forbidden_columns_decoded"] == ledger["numeric_DCR_values_read"] == 0


def test_changed_rpt_fails_identity_before_value_parse(tmp_path):
    p = tmp_path / "rpt.xlsx"
    make_xlsx(p, [["rpt", "time_stamp", "discharge_ah"], [1, "2020-01-01", 73]])
    r = rpt_record(p)
    p.write_bytes(b"changed")
    with pytest.raises(pilot.PilotBlocked, match="CHANGED_BEFORE"):
        pilot.read_rpt(r, tmp_path)


def test_rpt_ambiguity_is_not_auto_repaired(tmp_path):
    p = tmp_path / "rpt.xlsx"
    make_xlsx(p, [["rpt", "RPT Number", "time_stamp", "discharge_ah"], [1, 1, "2020-01-01", 73]])
    with pytest.raises(pilot.schema.ContractBlocked, match="AMBIGUOUS"):
        pilot.read_rpt(rpt_record(p), tmp_path)


def test_time_conversion_does_not_invent_timezone_or_completion():
    assert pilot.time_value("2020-01-01 00:00:00") == "2020-01-01T00:00:00"
    assert pilot.time_value(1, excel=True) == "1899-12-31T00:00:00"
    assert pilot.time_value(1, excel=True, date1904=True) == "1904-01-02T00:00:00"
    assert pilot.time_value("FUTURE_POISON") is None
    assert pilot.time_order("2020-01-01T00:00:00", "2020-01-01T00:00:00+00:00") is None


def test_prefix_stops_at_first_50_using_static_nominal_and_no_future_row():
    rows = sensor_rows()
    calls = []
    def iterator():
        for i, row in enumerate(rows):
            calls.append(i)
            if i == 3: raise AssertionError("FUTURE_ROW_ACCESSED")
            yield row
    state = pilot.prefix_state(iterator(), 73)
    assert calls == [0, 1, 2]
    assert state["rows_examined"] == 3 and state["provided_coordinate_last"] == 50
    assert state["no_RPT_completion_inferred"]
    assert "NOT_CERTIFIED_EFC" in state["coordinate_name"]


def test_prefix_fixed_cap_does_not_request_extra_row():
    def iterator():
        yield from sensor_rows((0, 1))
        raise AssertionError("ROW_AFTER_CAP_ACCESSED")
    state = pilot.prefix_state(iterator(), 73, max_rows=2)
    assert state["rows_examined"] == 2 and state["stop"] == "FIXED_PREFIX_ROW_BUDGET_REACHED"


def test_prefix_counter_reset_is_uncertain_stop_without_cleaning():
    rows = sensor_rows((20, 10, None))
    rows[1]["time_stamp"] = "2019-01-01"
    state = pilot.prefix_state(rows, 73)
    assert state["throughput_nonmonotone"] == 1 and state["missing_throughput"] == 0
    assert state["time_nonmonotone"] == 1 and state["rows_examined"] == 2
    assert state["stop"] == "UNCERTAIN_COUNTER_RESET_STOP_CASE"


@pytest.mark.parametrize("value", [None, float("nan"), -1])
def test_prefix_missing_or_negative_counter_stops_case(value):
    state = pilot.prefix_state(sensor_rows((value, 3650)), 73)
    assert state["rows_examined"] == 1 and state["stop"].startswith("UNCERTAIN")


def test_counter_origin_is_reported_without_redefining_50_target():
    state = pilot.prefix_state(sensor_rows((146, 3650)), 73)
    assert state["provided_coordinate_first"] == 2
    assert state["provided_coordinate_last"] == 50
    assert state["coordinate_offset_from_first_counter"] == 48
    assert state["offset_not_used_to_redefine_target"]
    already_late = pilot.prefix_state(sensor_rows((3650, 5000)), 73)
    assert already_late["stop"] == "UNCERTAIN_FIRST_OBSERVATION_ALREADY_AT_OR_ABOVE_50_STOP_CASE"


def test_suffix_check_is_private_reducer_scope_not_upstream_certification():
    rows = sensor_rows()[:3]
    original = pilot.prefix_state(rows, 73)
    result = pilot.suffix_check(rows, 73, original)
    assert result["status"] == "PASS_CONSUMED_PREFIX_REDUCER_ONLY"
    assert not result["certifies_provider_column_causality"] and not result["raw_modified"]
    incomplete = pilot.prefix_state(rows[:2], 73)
    assert pilot.suffix_check(rows[:2], 73, incomplete)["status"].startswith("NOT_TESTABLE")


def test_time_relation_never_certifies_completion():
    state = pilot.prefix_state(sensor_rows(), 73)
    related = pilot.relate_rpt_times([dict(worksheet_row=2, timestamp=state["time_first"])], state)
    assert related[0]["timestamp_is_segment_start"]
    assert related[0]["completion_certified"] is False


def test_physical_read_budget_and_ranges(tmp_path):
    p = tmp_path / "bytes"
    p.write_bytes(b"0123456789")
    with pilot.BoundedReader(p, budget=4) as f:
        assert f.read(3) == b"012"
        assert f.ranges == [[0, 3]] and f.bytes_read == 3
        with pytest.raises(pilot.PilotBlocked, match="BYTE_BUDGET"):
            f.read(2)


def test_synthetic_parquet_prefix_ledger(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    p = tmp_path / "fake.parquet"
    pq.write_table(pa.Table.from_pylist(sensor_rows()), p)
    r = record(3)
    r["parquet"] = [dict(path=p.name, sha256=pilot.sha(p), bytes=p.stat().st_size)]
    failed = {}
    state, ledger = pilot.read_sensor_prefix(r, tmp_path, read_ledger=failed)
    assert state["rows_examined"] == 3 and ledger["rows_returned_in_Arrow_batches"] == 4
    assert ledger["physical_bytes_read"] > 0 and ledger["physical_read_ranges"]
    assert ledger["suffix_test"]["status"] == "PASS_CONSUMED_PREFIX_REDUCER_ONLY"
    assert failed["rows_converted_to_Python"] == 3


def test_arrow_payload_budget_failure_keeps_actual_read_ledger(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    p = tmp_path / "fake.parquet"
    pq.write_table(pa.Table.from_pylist(sensor_rows()), p)
    r = record(3)
    r["parquet"] = [dict(path=p.name, sha256=pilot.sha(p), bytes=p.stat().st_size)]
    monkeypatch.setattr(pilot, "MAX_RETURNED_ARROW_BYTES", 1)
    ledger = {}
    with pytest.raises(pilot.PilotBlocked, match="ARROW_PAYLOAD_BUDGET"):
        pilot.read_sensor_prefix(r, tmp_path, read_ledger=ledger)
    assert ledger["returned_Arrow_payload_bytes"] > 1
    assert ledger["rows_returned_in_Arrow_batches"] == 4 and ledger["rows_converted_to_Python"] == 0
    assert ledger["physical_bytes_read"] > 0


def test_rpt_budget_failure_retains_case_stage_and_actual_reads(tmp_path, monkeypatch):
    p = tmp_path / "rpt.xlsx"
    make_xlsx(p, [["rpt", "time_stamp", "discharge_cap"], [1, "2020-01-01", 73], [2, "2020-02-01", 72]])
    selected = dict(cases=[dict(case="P01", record=rpt_record(p))])
    monkeypatch.setattr(pilot, "MAX_RPT_ROWS", 1)
    monkeypatch.setattr(pilot, "load_selection", lambda *args: (selected, {}))
    monkeypatch.setattr(pilot, "verify_all_files", lambda *args: 247)
    private, public = tmp_path / "private", tmp_path / "public"
    private.mkdir()
    (private / "SELECTION.json").write_text("{}")
    with pytest.raises(pilot.PilotBlocked, match="RPT_ROW_BUDGET"):
        pilot.run_pilot(tmp_path, tmp_path, private=private, public=public)
    failed = json.loads((private / "P01.FAILED.json").read_text())
    ledger = failed["RPT_read_ledger"]
    assert ledger["worksheet_rows_captured"] == 1 and ledger["worksheet_nonempty_rows_seen"] == 2
    assert ledger["worksheet_rows_decoded"] == 0 and ledger["worksheet_XML_bytes_read"] > 0
    assert ledger["phase"] == "ALLOWED_ROWS_CAPTURE"
    attempt = json.loads((private / "ATTEMPT.json").read_text())
    assert attempt["status"] == "STOPPED_FINITE_SOURCE_PILOT_NO_AUTOMATIC_RETRY" and attempt["cases_completed"] == 0


def test_prepare_is_no_numeric_and_does_not_overwrite_selection(tmp_path, monkeypatch):
    m = manifest()
    monkeypatch.setattr(pilot, "load_manifest", lambda: m)
    monkeypatch.setattr(pilot, "verify_all_files", lambda *args: 247)
    private, public = tmp_path / "private", tmp_path / "public"
    receipt = pilot.prepare(tmp_path, tmp_path, private=private, public=public)
    assert receipt["observational_values_read"] == 0 and receipt["selected_cases"] == 8
    assert receipt["optimizer_updates"] == receipt["model_samples_materialized"] == 0
    selection, _ = pilot.load_selection(private, public)
    assert len(selection["cases"]) == 8
    with pytest.raises(pilot.PilotBlocked, match="ALREADY_FROZEN"):
        pilot.prepare(tmp_path, tmp_path, private=private, public=public)


def test_selection_tamper_rejected(tmp_path, monkeypatch):
    m = manifest()
    monkeypatch.setattr(pilot, "load_manifest", lambda: m)
    monkeypatch.setattr(pilot, "verify_all_files", lambda *args: 247)
    private, public = tmp_path / "private", tmp_path / "public"
    pilot.prepare(tmp_path, tmp_path, private=private, public=public)
    p = private / "SELECTION.json"
    p.write_text(p.read_text() + " ")
    with pytest.raises(pilot.PilotBlocked, match="IDENTITY_CHANGED"):
        pilot.load_selection(private, public)


def test_second_actual_attempt_is_refused_before_loading_or_opening(tmp_path):
    private = tmp_path / "private"
    private.mkdir()
    (private / "ATTEMPT.json").write_text("{}")
    with pytest.raises(pilot.PilotBlocked, match="ALREADY_ATTEMPTED"):
        pilot.run_pilot(tmp_path, tmp_path, private=private, public=tmp_path)

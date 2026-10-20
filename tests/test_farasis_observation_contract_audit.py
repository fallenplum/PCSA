"""Synthetic metadata tests. Never open real Farasis numerical records."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import audit_farasis_observation_contract as audit


def make_xlsx(path, rows, *, shared=False, formulas=None):
    strings = []
    formulas = formulas or set()
    pieces = []
    for i, row in enumerate(rows, 1):
        cells = []
        for j, value in enumerate(row):
            address = f"{chr(65 + j)}{i}"
            if value is None:
                continue
            if address in formulas:
                cells.append(f'<c r="{address}"><f>1+1</f><v>2</v></c>')
            elif shared:
                strings.append(str(value))
                cells.append(f'<c r="{address}" t="s"><v>{len(strings)-1}</v></c>')
            else:
                cells.append(f'<c r="{address}" t="inlineStr"><is><t>{escape(str(value))}</t></is></c>')
        pieces.append(f'<row r="{i}">' + "".join(cells) + '</row>')
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", f'<workbook xmlns="{audit.MAIN_NS}" xmlns:r="{audit.REL_NS}"><sheets><sheet name="Mapping" sheetId="1" r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", f'<Relationships xmlns="{audit.PACKAGE_REL_NS}"><Relationship Id="rId1" Target="worksheets/sheet1.xml" Type="worksheet"/></Relationships>')
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{audit.MAIN_NS}"><sheetData>' + "".join(pieces) + '</sheetData></worksheet>')
        if shared:
            z.writestr("xl/sharedStrings.xml", f'<sst xmlns="{audit.MAIN_NS}">' + "".join(f'<si><t>{escape(s)}</t></si>' for s in strings) + '</sst>')


def mapping_rows(life="FUTURE_LIFE_POISON_DO_NOT_CONVERT"):
    return [["cell index", "group index", "efc life", "Cell Type"],
            ["001", "1", life, "TYPE-A"], ["002", "1", life, "TYPE-A"],
            ["003", "2", life, "TYPE-B"]]


def test_life_values_are_not_converted_or_returned(tmp_path):
    p = tmp_path / "mapping.xlsx"
    make_xlsx(p, mapping_rows())
    rows, schema = audit.read_allowed_mapping(p, expected_sha256=None)
    assert rows == [dict(cell="1", group="1", cell_type="TYPE-A", mapping_row=2),
                    dict(cell="2", group="1", cell_type="TYPE-A", mapping_row=3),
                    dict(cell="3", group="2", cell_type="TYPE-B", mapping_row=4)]
    assert schema["life_values_decoded"] == 0
    assert schema["ignored_columns"] == ["C"]
    assert "POISON" not in json.dumps(rows)


def test_changing_forbidden_life_does_not_change_mapping_or_partition(tmp_path):
    a, b = tmp_path / "a.xlsx", tmp_path / "b.xlsx"
    make_xlsx(a, mapping_rows("0"))
    make_xlsx(b, mapping_rows("FUTURE 999999999999999999"))
    rows_a, _ = audit.read_allowed_mapping(a, expected_sha256=None)
    rows_b, _ = audit.read_allowed_mapping(b, expected_sha256=None)
    assert rows_a == rows_b
    assert audit.partition_groups(rows_a, source_count=1) == audit.partition_groups(rows_b, source_count=1)


def test_shared_string_reader_only_retains_requested_indices(tmp_path):
    path = tmp_path / "shared.xlsx"
    make_xlsx(path, mapping_rows(), shared=True)
    with ZipFile(path) as z:
        values = audit._shared_strings(z, {0, 1})
    assert set(values) == {0, 1}
    assert not any("POISON" in value for value in values.values())
    records, _ = audit.read_allowed_mapping(path, expected_sha256=None)
    assert records[0]["cell"] == "1"
    assert "POISON" not in json.dumps(records)


def test_formula_in_allowed_column_fails_but_forbidden_formula_is_ignored(tmp_path):
    good, bad = tmp_path / "good.xlsx", tmp_path / "bad.xlsx"
    make_xlsx(good, mapping_rows(), formulas={"C2"})
    assert len(audit.read_allowed_mapping(good, expected_sha256=None)[0]) == 3
    make_xlsx(bad, mapping_rows(), formulas={"B2"})
    with pytest.raises(audit.ContractBlocked, match="FORMULA"):
        audit.read_allowed_mapping(bad, expected_sha256=None)


def test_exact_mapping_header_and_version_required(tmp_path):
    path = tmp_path / "mapping.xlsx"
    rows = mapping_rows()
    rows[0][1] = "approximately_group"
    make_xlsx(path, rows)
    with pytest.raises(audit.ContractBlocked, match="IDENTITY_UNCONFIRMED"):
        audit.read_allowed_mapping(path)
    with pytest.raises(audit.ContractBlocked, match="EXACT_CELL_GROUP"):
        audit.read_allowed_mapping(path, expected_sha256=None)


def test_missing_metadata_or_noninteger_identity_fails(tmp_path):
    path = tmp_path / "mapping.xlsx"
    rows = mapping_rows()
    rows[1][1] = None
    make_xlsx(path, rows)
    with pytest.raises(audit.ContractBlocked, match="INCOMPLETE"):
        audit.read_allowed_mapping(path, expected_sha256=None)
    rows = mapping_rows()
    rows[1][0] = "1.5"
    make_xlsx(path, rows)
    with pytest.raises(audit.ContractBlocked, match="INVALID_CELL"):
        audit.read_allowed_mapping(path, expected_sha256=None)


def test_group_index_may_be_zero_based_without_using_lifetime(tmp_path):
    path = tmp_path / "mapping.xlsx"
    rows = mapping_rows()
    rows[1][1] = 0
    make_xlsx(path, rows)
    records, schema = audit.read_allowed_mapping(path, expected_sha256=None)
    assert records[0]["group"] == "0"
    assert schema["life_values_decoded"] == 0


def test_mapping_duplicates_fail_but_group_type_semantics_remain_explicit():
    rows = [dict(cell="1", group="1", cell_type="A"), dict(cell="2", group="2", cell_type="B")]
    audit.validate_mapping(rows, cells=2, groups=2, types=2)
    duplicate = [rows[0], dict(rows[1], cell="1")]
    with pytest.raises(audit.ContractBlocked, match="DUPLICATE"):
        audit.validate_mapping(duplicate, cells=2, groups=2, types=2)
    conflict = rows + [dict(cell="3", group="1", cell_type="B")]
    checked = audit.validate_mapping(conflict, cells=3, groups=2, types=2)
    assert checked["groups_with_multiple_recorded_types"] == 1
    assert "CLARIFY_GROUP_SAME_TYPE_VERSUS_RECORDED_TYPE_OR_BATCH_LABEL_SEMANTICS" in checked["metadata_questions"]


def test_partition_is_groupwise_deterministic_and_row_order_invariant():
    records = [dict(cell=str(i), group=str((i - 1) // 2 + 1), cell_type="A") for i in range(1, 75)]
    first = audit.partition_groups(records)
    second = audit.partition_groups(list(reversed(records)))
    assert {r["cell"]: r["audit_role"] for r in first} == {r["cell"]: r["audit_role"] for r in second}
    source = {r["group"] for r in first if r["audit_role"] == "source"}
    sealed = {r["group"] for r in first if r["audit_role"] == "sealed"}
    assert len(source) == 30 and len(sealed) == 7
    assert not source.intersection(sealed)
    assert len(first) == 74


@pytest.mark.parametrize("role", ["source", "sealed"])
def test_no_numeric_access_for_either_role(role):
    with pytest.raises(audit.NumericalReadForbidden, match="NOT_AUTHORIZED"):
        audit.require_numeric_access(role=role)
    assert audit.NUMERICAL_AUDIT_ENABLED is False


def test_rpt_schema_ignores_observation_rows(tmp_path):
    path = tmp_path / "rpt.xlsx"
    make_xlsx(path, [["RPT Number", "time_stamp", "discharge_cap", "dcr_pulse"],
                     ["FUTURE_RPT", "FUTURE_TIME", "CAPACITY_POISON", "DCR_POISON"]])
    schema = audit.xlsx_schema(path)
    assert schema["headers"] == ["RPT Number", "time_stamp", "discharge_cap", "dcr_pulse"]
    assert "POISON" not in json.dumps(schema)


def test_parquet_api_only_accesses_schema_no_rows_or_statistics(monkeypatch):
    calls = []
    class Field:
        name, type = "rpt", "double"
    class FakeFile:
        def __init__(self, path):
            calls.append(str(path))
        @property
        def schema_arrow(self):
            return [Field()]
        def read(self, *args, **kwargs):
            pytest.fail("Numerical row read is forbidden")
        @property
        def metadata(self):
            pytest.fail("Row-group statistics and lengths must remain unopened")
    import pyarrow.parquet as pq
    monkeypatch.setattr(pq, "ParquetFile", FakeFile)
    assert audit.parquet_schema("synthetic.parquet") == [{"name": "rpt", "type": "double"}]
    assert calls == ["synthetic.parquet"]


def test_inventory_exact_identity_hashes_and_does_not_decode(tmp_path):
    for folder in ("parquet_data/TYPE-A", "rpt_data/TYPE-A", "updated_data"):
        (tmp_path / folder).mkdir(parents=True)
    raw = tmp_path / "parquet_data/TYPE-A/001_raw.parquet"
    rpt = tmp_path / "rpt_data/TYPE-A/001_capacity.xlsx"
    updated = tmp_path / "updated_data/001_updated.parquet"
    for path in (raw, rpt, updated):
        path.write_bytes(b"OPAQUE_FUTURE_BYTES_NOT_DECODED")
    rows = [dict(cell="1", group="1", cell_type="TYPE-A", audit_role="sealed")]
    before = {p: p.read_bytes() for p in (raw, rpt, updated)}
    inventory = audit.inventory_files(tmp_path, rows)
    assert inventory["1"]["parquet"][0]["sha256"] == audit.sha(raw)
    assert inventory["1"]["mapping"]["audit_role"] == "sealed"
    assert {p: p.read_bytes() for p in before} == before
    (tmp_path / "parquet_data/TYPE-A/001_duplicate.parquet").write_bytes(b"opaque")
    with pytest.raises(audit.ContractBlocked, match="AMBIGUOUS"):
        audit.inventory_files(tmp_path, rows)


def test_inventory_refuses_unknown_cell_but_does_not_guess_directory_type_semantics(tmp_path):
    for folder in ("parquet_data/WRONG", "rpt_data/TYPE-A", "updated_data"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "parquet_data/WRONG/001_raw.parquet").write_bytes(b"opaque")
    (tmp_path / "rpt_data/TYPE-A/001_capacity.xlsx").write_bytes(b"opaque")
    rows = [dict(cell="1", group="1", cell_type="TYPE-A", audit_role="source")]
    inventory = audit.inventory_files(tmp_path, rows)
    assert inventory["1"]["parquet"][0]["mapping_type_exact_directory_match"] is False
    with pytest.raises(audit.ContractBlocked, match="CELL_NOT_IN_EXACT"):
        audit.inventory_files(tmp_path, [dict(cell="2", group="1", cell_type="TYPE-A")])


def test_filename_markers_are_metadata_only_not_fuzzy():
    assert audit._is_documented_missing_aging_class("TYPE-A/2_MP/001_raw.parquet")
    assert audit._is_documented_missing_aging_class("TYPE-A/2_Driving/001_raw.parquet")
    assert not audit._is_documented_missing_aging_class("TYPE-A/NOTMP/001_raw.parquet")
    with pytest.raises(audit.ContractBlocked, match="FILENAME_PREFIX"):
        audit._cell_from_filename("somewhere-cell-001.parquet")


def test_unsafe_archive_member_is_rejected():
    for name in ("../escape.xml", "/outside.xml", "D:/private/file.xml"):
        with pytest.raises(audit.ContractBlocked, match="UNSAFE"):
            audit._safe_member(name)


def test_module_exposes_no_training_or_numeric_loader():
    source = Path(audit.__file__).read_text(encoding="utf-8")
    assert "import torch" not in source
    assert "import numpy" not in source
    assert "read_table(" not in source
    assert "read_row_group(" not in source
    assert "optimizer.step" not in source


def test_original_data_output_and_existing_manifest_are_refused(tmp_path):
    data = tmp_path / "data"
    v1 = tmp_path / "v1"
    with pytest.raises(audit.ContractBlocked, match="ORIGINAL_DATA"):
        audit.run_schema_audit(data, v1, private_output=v1 / "write_forbidden", public_output=tmp_path / "public")
    private = tmp_path / "private"
    private.mkdir()
    (private / "PRIVATE_AUDIT_MANIFEST.json").write_text("{}", encoding="utf-8")
    with pytest.raises(audit.ContractBlocked, match="IMMUTABLE"):
        audit.run_schema_audit(data, v1, private_output=private, public_output=tmp_path / "public")


def test_schema_audit_publication_uses_counts_not_private_mapping(tmp_path, monkeypatch):
    data, private, public = tmp_path / "data", tmp_path / "private", tmp_path / "public"
    for folder in ("parquet_data/TYPE-A", "rpt_data/TYPE-A", "updated_data"):
        (data / folder).mkdir(parents=True)
    rows = [["cell index", "group index", "efc life", "Cell Type"]]
    for i in range(1, 75):
        rows.append([i, (i - 1) // 2 + 1, "POISON_FUTURE_LIFE", "TYPE-A"])
        (data / f"parquet_data/TYPE-A/{i:03d}_raw.parquet").write_bytes(b"OPAQUE")
        make_xlsx(data / f"rpt_data/TYPE-A/{i:03d}_capacity.xlsx",
                  [["RPT Number", "time_stamp", "discharge_cap"], ["POISON", "POISON", "POISON"]])
    mapping = data / "number_relationship.xlsx"
    make_xlsx(mapping, rows)
    real_mapping, real_validation = audit.read_allowed_mapping, audit.validate_mapping
    monkeypatch.setattr(audit, "small_file_identities", lambda *args: {"mapping": {"sha256": audit.sha(mapping)}})
    monkeypatch.setattr(audit, "read_allowed_mapping", lambda path: real_mapping(path, expected_sha256=None))
    monkeypatch.setattr(audit, "validate_mapping", lambda records: real_validation(records, cells=74, groups=37, types=1))
    monkeypatch.setattr(audit, "parquet_schema", lambda path: [{"name": name, "type": "synthetic"} for name in
                        ("time_stamp", "current (A)", "voltage (V)", "rpt", "source", "step_no")])
    report = audit.run_schema_audit(data, tmp_path / "v1", private_output=private, public_output=public)
    assert report["roles"]["source"]["groups"] == 30
    assert report["roles"]["sealed"]["groups"] == 7
    assert report["life_values_decoded"] == report["numerical_values_read"] == 0
    assert report["status"] == "SCHEMA_COMPLETE_SOURCE_NUMERICAL_AUDIT_NOT_STARTED"
    assert any("does not prohibit" in line for line in report["scope_limitations"])
    assert not any("FUTURE_OPERATING_PLAN" in item for item in report["next_source_numeric_checks"])
    published = (public / "SCHEMA_AUDIT.json").read_text(encoding="utf-8")
    assert "POISON" not in published and "001_raw" not in published
    assert str(tmp_path) not in published
    saved = json.loads((private / "PRIVATE_AUDIT_MANIFEST.json").read_text(encoding="utf-8"))
    assert len(saved["cells"]) == 74
    assert {record["mapping"]["audit_role"] for record in saved["cells"].values()} == {"source", "sealed"}


@pytest.mark.parametrize("identifier,capacity", [("RPT Number", "discharge_cap"),
                                                ("rpt", "discharge_cap"),
                                                ("RPT Number", "discharge_ah")])
def test_only_registered_observed_header_names_preserve_original_fields(identifier, capacity):
    contract = audit.rpt_header_contract({"headers": [identifier, "time_stamp", capacity,
                                                       "is_outlier", "s", "median_temperature", "current "]})
    assert contract["identifier_header_original"] == identifier
    assert contract["capacity_header_original"] == capacity
    assert contract["capacity_field_numeric_or_unit_equivalence_asserted"] is False
    assert contract["extra_fields_interpreted_as_future_visible_or_masks"] is False


@pytest.mark.parametrize("headers", [
    ["RPT Number", "rpt", "time_stamp", "discharge_cap"],
    ["RPT Number", "time_stamp", "discharge_cap", "discharge_ah"],
    ["rpt", "rpt", "time_stamp", "discharge_cap"],
])
def test_ambiguous_identifier_or_capacity_headers_refuse_automatic_choice(headers):
    with pytest.raises(audit.ContractBlocked, match="AMBIGUOUS"):
        audit.rpt_header_contract({"headers": headers})


def test_unregistered_header_names_are_not_fuzzily_expanded():
    with pytest.raises(audit.ContractBlocked, match="NOT_CONFIRMED"):
        audit.rpt_header_contract({"headers": ["RPT Index", "time_stamp", "capacity"]})
    with pytest.raises(audit.ContractBlocked, match="NOT_CONFIRMED"):
        audit.rpt_header_contract({"headers": ["RPT Number", "time_stamp", "time_stamp", "discharge_cap"]})


def test_second_attempt_preserves_negative_record_and_refuses_third(tmp_path):
    path = tmp_path / "SCHEMA_ATTEMPTS.json"
    negative = dict(attempt=1, status="BLOCKED_METADATA_CONTRACT", reason="original_failure",
                    result_json_sha256="original_bytes_hash")
    ledger = dict(full_audit_attempts_executed=1, attempts=[negative], next_full_attempt=2,
                  next_full_attempt_status="REGISTERED_NOT_STARTED",
                  next_full_attempt_identity=dict(source_script_sha256=audit.sha(Path(audit.__file__)),
                                                  protocol_sha256=audit.sha(audit.PUBLIC / "AUDIT_PROTOCOL.md")))
    audit.jwrite(path, ledger)
    audit.begin_full_schema_attempt(path)
    running = json.loads(path.read_text(encoding="utf-8"))
    assert running["attempts"][0] == negative
    assert running["attempts"][1]["status"] == "RUNNING"
    report = dict(status="SCHEMA_COMPLETE_SOURCE_NUMERICAL_AUDIT_NOT_STARTED", numerical_values_read=0, life_values_decoded=0)
    result = tmp_path / "SCHEMA_AUDIT.json"
    audit.jwrite(result, report)
    audit.finish_full_schema_attempt(path, report, result)
    finished = json.loads(path.read_text(encoding="utf-8"))
    assert finished["attempts"][0] == negative
    assert finished["full_audit_attempts_executed"] == 2
    assert finished["attempts"][1]["result_json_sha256"] == audit.sha(result)
    with pytest.raises(audit.ContractBlocked, match="NO_AUTOMATIC_RETRY"):
        audit.begin_full_schema_attempt(path)


def test_second_attempt_identity_mismatch_does_not_start_or_overwrite(tmp_path):
    path = tmp_path / "SCHEMA_ATTEMPTS.json"
    ledger = dict(full_audit_attempts_executed=1, attempts=[dict(attempt=1)], next_full_attempt=2,
                  next_full_attempt_status="REGISTERED_NOT_STARTED",
                  next_full_attempt_identity=dict(source_script_sha256="wrong", protocol_sha256="wrong"))
    audit.jwrite(path, ledger)
    original = path.read_bytes()
    with pytest.raises(audit.ContractBlocked, match="SOURCE_OR_PROTOCOL_CHANGED"):
        audit.begin_full_schema_attempt(path)
    assert path.read_bytes() == original

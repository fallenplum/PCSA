"""Finite, source-only Farasis semantics pilot; importing reads no dataset.

--prepare reads metadata and opaque identities only. --run-pilot is a separate
reviewed operation: fixed-source RPT whitelist plus bounded sensor prefixes.
No training, fitting, scaler, model samples, life/outlier columns or downloads.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import math
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import audit_farasis_observation_contract as schema

PRIVATE = ROOT / ".cache/autonomous_research_20261020/farasis_contract/source_pilot"
PUBLIC = ROOT / "report/autonomous_research_20261020/farasis_contract"
MANIFEST = ROOT / ".cache/autonomous_research_20261020/farasis_contract/PRIVATE_AUDIT_MANIFEST.json"
PROTOCOL = PUBLIC / "SOURCE_PILOT_PROTOCOL.md"
EXPECTED_MANIFEST = "07c9487ead8632352a71e3e64bee5bc6a086364d9a9675edea57e6e46ad5e151"
EXPECTED_SCHEMA_SCRIPT = "489760693b438088d3e2aa8ed62bb66a062c28de3c51c08699cb13e036056314"
SEED = "PCSA_FARASIS_PREFIX_SEMANTIC_PILOT_V1_20261021"
TARGET_DISCHARGE_NOMINAL_UNITS = 50.0
MAX_PREFIX_ROWS = 1048576
BATCH_ROWS = 8192
MAX_SENSOR_BYTES = 512 * 1024 * 1024
MAX_RETURNED_ARROW_BYTES = 512 * 1024 * 1024
MAX_RPT_XML_BYTES = 16 * 1024 * 1024
MAX_RPT_ROWS = 4096
SENSOR_COLUMNS = ("time_stamp", "current (A)", "voltage (V)", "temp", "source", "rpt", "step_no",
                  "total_dischg_thrgh_ah_rounded")
RPT_OPTIONAL = ("time_stamp_dcr", "file_name")


class PilotBlocked(RuntimeError):
    pass


def sha(path):
    return schema.sha(path)


def write_json(path, obj):
    schema.jwrite(path, obj)


def _identity():
    return dict(source_script_sha256=sha(Path(__file__)), protocol_sha256=sha(PROTOCOL),
                schema_reader_sha256=EXPECTED_SCHEMA_SCRIPT,
                manifest_sha256=EXPECTED_MANIFEST, static_evidence_sha256=schema.STATIC_EVIDENCE_SHA256)


def load_manifest(path=MANIFEST):
    path = Path(path)
    if sha(path) != EXPECTED_MANIFEST:
        raise PilotBlocked("REGISTERED_SCHEMA_MANIFEST_CHANGED")
    if sha(Path(schema.__file__)) != EXPECTED_SCHEMA_SCRIPT:
        raise PilotBlocked("REGISTERED_SCHEMA_READER_CHANGED")
    if sha(schema.STATIC_EVIDENCE) != schema.STATIC_EVIDENCE_SHA256:
        raise PilotBlocked("REGISTERED_STATIC_EVIDENCE_CHANGED")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["status"] != "SCHEMA_COMPLETE_SOURCE_NUMERICAL_AUDIT_NOT_STARTED":
        raise PilotBlocked("SCHEMA_AUDIT_NOT_COMPLETE")
    if manifest["partition_rule"]["seed"] != schema.PARTITION_SEED:
        raise PilotBlocked("ORIGINAL_ACCESS_PARTITION_CHANGED")
    return manifest


def require_source(record):
    if record.get("mapping", {}).get("audit_role") != "source":
        raise PilotBlocked("SEALED_OR_UNKNOWN_ROLE_NUMERICAL_ACCESS_REFUSED")


def metadata_rank(record):
    m = record["mapping"]
    token = f"{SEED}|cell={m['cell']}|group={m['group']}|type={m['cell_type']}"
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def select_cases(manifest):
    """No data values, file sizes, schema variant or outcome enter selection."""
    rows = list(manifest["cells"].values())
    source = [row for row in rows if row["mapping"]["audit_role"] == "source"]
    selected = []
    reasons = {}
    for kind in sorted(schema.NOMINAL_AH_REFERENCE):
        candidates = [row for row in source if row["mapping"]["cell_type"] == kind]
        if not candidates:
            raise PilotBlocked("SOURCE_TYPE_MISSING_NO_REPLACEMENT")
        row = min(candidates, key=metadata_rank)
        selected.append(row)
        reasons[row["mapping"]["cell"]] = ["HASH_FIRST_SOURCE_OF_PUBLISHED_TYPE"]
    updated = [row for row in source if row.get("updated")]
    if updated:
        row = min(updated, key=metadata_rank)
        if row not in selected:
            selected.append(row)
            reasons[row["mapping"]["cell"]] = ["SOURCE_DOCUMENTED_UPDATE_CANDIDATE"]
        else:
            reasons[row["mapping"]["cell"]].append("SOURCE_DOCUMENTED_UPDATE_CANDIDATE")
    missing = [row for row in source if row["parquet"][0]["documented_missing_aging_class"]]
    if missing and not any(row in missing for row in selected):
        row = min(missing, key=metadata_rank)
        selected.append(row)
        reasons[row["mapping"]["cell"]] = ["SOURCE_DOCUMENTED_MISSING_AGING_CLASS"]
    if len(selected) > 10:
        raise PilotBlocked("PILOT_CASE_BUDGET_EXCEEDED")
    cases = []
    for index, record in enumerate(selected):
        require_source(record)
        cases.append(dict(case=f"P{index + 1:02}", metadata_rank=metadata_rank(record),
                          reasons=reasons[record["mapping"]["cell"]], record=record))
    return cases


def safe_file(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise PilotBlocked("SOURCE_FILE_OUTSIDE_REGISTERED_ROOT_OR_MISSING")
    return path


def verify_all_files(manifest, data_root, v1_root):
    """Opaque bytes only, including sealed identity checks; no row reader here."""
    schema.small_file_identities(data_root, v1_root)
    count = 0
    for record in manifest["cells"].values():
        for kind in ("parquet", "rpt", "updated"):
            for file in record[kind]:
                path = safe_file(data_root, file["path"])
                if path.stat().st_size != file["bytes"] or sha(path) != file["sha256"]:
                    raise PilotBlocked("REGISTERED_OPAQUE_FILE_IDENTITY_CHANGED")
                count += 1
    return count


def prepare(data_root, v1_root, *, private=PRIVATE, public=PUBLIC):
    private, public = Path(private), Path(public)
    if (private / "SELECTION.json").exists():
        raise PilotBlocked("PILOT_SELECTION_ALREADY_FROZEN_NO_OVERWRITE")
    manifest = load_manifest()
    cases = select_cases(manifest)
    identities_checked = verify_all_files(manifest, data_root, v1_root)
    selection = dict(status="PREPARED_NO_OBSERVATIONAL_VALUES_READ", identity=_identity(),
                     seed=SEED, cases=cases, total_cases=len(cases), all_file_identities_checked=identities_checked,
                     selection_uses_values=False, observational_values_read=0, life_values_decoded=0)
    write_json(private / "SELECTION.json", selection)
    receipt = dict(status=selection["status"], identity=selection["identity"],
                   seed=SEED, selected_cases=len(cases), selection_sha256=sha(private / "SELECTION.json"),
                   all_file_identities_checked=identities_checked,
                   type_counts=dict(Counter(c["record"]["mapping"]["cell_type"] for c in cases)),
                   selected_role="source", sealed_numeric_access=False,
                   observational_values_read=0, life_values_decoded=0, optimizer_updates=0,
                   model_samples_materialized=0, new_partition_created=False)
    write_json(public / "SOURCE_PILOT_PREPARATION.json", receipt)
    return receipt


def load_selection(private=PRIVATE, public=PUBLIC):
    selection_path = Path(private) / "SELECTION.json"
    receipt = json.loads((Path(public) / "SOURCE_PILOT_PREPARATION.json").read_text(encoding="utf-8"))
    if sha(selection_path) != receipt["selection_sha256"] or receipt["identity"] != _identity():
        raise PilotBlocked("PREPARED_SELECTION_OR_REVIEWED_IDENTITY_CHANGED")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    manifest = load_manifest()
    if selection["cases"] != select_cases(manifest) or selection["identity"] != receipt["identity"]:
        raise PilotBlocked("PREPARED_METADATA_SELECTION_NOT_REPRODUCIBLE")
    for case in selection["cases"]:
        require_source(case["record"])
    return selection, manifest


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def time_value(value, *, excel=False, date1904=False):
    """Preserve raw strings; timezone or test completion is never inferred."""
    if value is None or str(value).strip() in ("", "NaT", "nan", "NaN"):
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    if excel:
        number = _finite(value)
        if number is not None:
            try:
                base = datetime(1904, 1, 1) if date1904 else datetime(1899, 12, 30)
                return (base + timedelta(days=number)).isoformat()
            except (OverflowError, ValueError):
                return None
    try:
        return datetime.fromisoformat(str(value).strip().replace("Z", "+00:00")).isoformat()
    except (ValueError, TypeError):
        return None


def time_order(left, right):
    if left is None or right is None:
        return None
    try:
        a, b = datetime.fromisoformat(left), datetime.fromisoformat(right)
        if (a.tzinfo is None) != (b.tzinfo is None):
            return None
        return -1 if a < b else 1 if a > b else 0
    except (TypeError, ValueError):
        return None


class MeasuredXML:
    def __init__(self, stream, ledger):
        self.stream, self.ledger = stream, ledger

    def read(self, size=-1):
        data = self.stream.read(size)
        self.ledger["worksheet_XML_bytes_read"] += len(data)
        return data

    def close(self):
        # The archive.open context owns the underlying stream.
        pass


def read_rpt(record, data_root, *, read_ledger=None):
    """Parse only fixed-source allowed columns; ignored values are not captured."""
    require_source(record)
    ledger = read_ledger if read_ledger is not None else {}
    ledger.update(phase="IDENTITY_CHECK", worksheet_rows_captured=0, worksheet_rows_decoded=0,
                  worksheet_XML_bytes_read=0, allowed_cells_captured=0,
                  forbidden_columns_decoded=0, numeric_DCR_values_read=0)
    item = record["rpt"][0]
    path = safe_file(data_root, item["path"])
    if sha(path) != item["sha256"]:
        raise PilotBlocked("RPT_FILE_CHANGED_BEFORE_NUMERICAL_READ")
    result = []
    with ZipFile(path) as archive:
        member, _ = schema.workbook_first_sheet(archive)
        if archive.getinfo(member).file_size > MAX_RPT_XML_BYTES:
            raise PilotBlocked("RPT_XML_BYTE_BUDGET_EXCEEDED_NO_EXPANSION")
        headers = schema._header(archive, member)
        contract = schema.rpt_header_contract(dict(headers=list(headers.values())))
        if any(list(headers.values()).count(name) > 1 for name in RPT_OPTIONAL):
            raise PilotBlocked("DUPLICATE_OPTIONAL_RPT_TIME_OR_LOCATOR_FIELD")
        selected_names = {contract["identifier_header_original"], contract["capacity_header_original"],
                          contract["timestamp_header_original"], *RPT_OPTIONAL}
        selected = {col: name for col, name in headers.items() if name in selected_names}
        ledger.update(phase="ALLOWED_ROWS_CAPTURE", allowed_columns=list(selected.values()),
                      worksheet_XML_uncompressed_bytes=archive.getinfo(member).file_size,
                      worksheet_XML_compressed_bytes=archive.getinfo(member).compress_size,
                      whole_workbook_opaque_sha256=item["sha256"])
        captured = []
        def collect(index, row):
            if row:
                ledger["worksheet_nonempty_rows_seen"] = ledger.get("worksheet_nonempty_rows_seen", 0) + 1
                ledger["last_seen_worksheet_row"] = index
                if len(captured) >= MAX_RPT_ROWS:
                    raise PilotBlocked("RPT_ROW_BUDGET_EXCEEDED_NO_EXPANSION")
                captured.append((index, dict(row)))
                ledger.update(worksheet_rows_captured=len(captured), last_captured_worksheet_row=index,
                              allowed_cells_captured=ledger["allowed_cells_captured"] + len(row))
        reader = schema._SheetCells(columns=set(selected), callback=collect)
        with archive.open(member) as stream:
            schema._parser(reader).parse(MeasuredXML(stream, ledger))
        requested = {int(text) for _, row in captured for kind, text in row.values() if kind == "s"}
        strings = schema._shared_strings(archive, requested)
        ledger["phase"] = "ALLOWED_ROWS_DECODE"
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        properties = workbook.find(f"{{{schema.MAIN_NS}}}workbookPr")
        date1904 = properties is not None and properties.attrib.get("date1904", "0").casefold() in ("1", "true")
        cap = contract["capacity_header_original"]
        for index, row in captured:
            decoded = {selected[col]: schema._decode_cell(value, strings) for col, value in row.items()}
            stamp_col = next((col for col, name in selected.items() if name == contract["timestamp_header_original"]), None)
            stamp_kind = row.get(stamp_col, (None, None))[0]
            raw_stamp = decoded.get(contract["timestamp_header_original"])
            capacity = _finite(decoded.get(cap))
            nominal = schema.NOMINAL_AH_REFERENCE[record["mapping"]["cell_type"]]
            result.append(dict(worksheet_row=index, raw_allowed_values=decoded,
                               identifier=decoded.get(contract["identifier_header_original"]),
                               timestamp=time_value(raw_stamp, excel=stamp_kind == "n", date1904=date1904),
                               timestamp_semantics="UNCERTAIN_START_END_OR_COMPLETION_NOT_CERTIFIED",
                               capacity_original_field=cap, capacity_value=capacity,
                               raw_capacity_over_static_nominal=capacity / nominal if capacity is not None else None,
                               nominal_Ah=nominal, capacity_unit_conversion_applied=False))
            ledger["worksheet_rows_decoded"] = len(result)
        ledger.update(phase="COMPLETE", worksheet_rows_parsed=len(captured), worksheet_row_range=[2, max((i for i, _ in captured), default=1)],
                      allowed_columns=list(selected.values()), forbidden_columns_decoded=0,
                      worksheet_XML_uncompressed_bytes=archive.getinfo(member).file_size,
                      worksheet_XML_compressed_bytes=archive.getinfo(member).compress_size,
                      whole_workbook_opaque_sha256=item["sha256"],
                      shared_string_indices_decoded=len(requested), datetime_epoch_1904=date1904,
                      parsed_timestamp_first_last=[result[0]["timestamp"], result[-1]["timestamp"]] if result else [None, None],
                      timestamp_raw_strings_preserved=True, numeric_DCR_values_read=0,
                      note="All allowed RPT rows inspected for semantic audit; these future capacity values are not model inputs")
    return result, ledger


class BoundedReader(io.RawIOBase):
    """Track physical byte reads, including Parquet footer and read-ahead."""
    def __init__(self, path, budget=MAX_SENSOR_BYTES):
        super().__init__()
        self.file = open(path, "rb")
        self.budget, self.bytes_read, self.ranges = budget, 0, []

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.file.tell()
    def seek(self, offset, whence=0): return self.file.seek(offset, whence)
    def read(self, size=-1):
        if size < 0 or self.bytes_read + size > self.budget:
            raise PilotBlocked("SENSOR_PHYSICAL_BYTE_BUDGET_REACHED_NO_EXPANSION")
        offset = self.file.tell()
        data = self.file.read(size)
        self.bytes_read += len(data)
        self.ranges.append([offset, offset + len(data)])
        return data

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def close(self):
        if not self.closed:
            self.file.close()
        super().close()


def prefix_state(rows, nominal, max_rows=MAX_PREFIX_ROWS):
    """Consume only a bounded prefix, stopping after first provided-coordinate crossing.

    Its sufficient-state audit uses no capacity labels and never estimates a
    scaler. Caller controls row reads; no max-life/footer statistics are used.
    """
    state = dict(rows_examined=0, stop="ITERATOR_EXHAUSTED_WITHOUT_CERTIFIED_COMPLETE_HISTORY",
                 time_first=None, time_last=None, time_nonmonotone=0, time_comparison_uncertain=0, missing_time=0,
                 provided_discharge_Ah_first=None, provided_discharge_Ah_last=None,
                 provided_coordinate_first=None, provided_coordinate_last=None,
                 throughput_nonmonotone=0, missing_throughput=0, negative_throughput=0,
                 current_sign_counts={"negative": 0, "zero": 0, "positive": 0, "missing": 0},
                 current_min=None, current_max=None, voltage_min=None, voltage_max=None,
                 temperature_min=None, temperature_max=None, recorded_event_segments=[])
    previous_t, previous_q = None, None
    for row in itertools.islice(rows, max_rows):
        state["rows_examined"] += 1
        t = time_value(row.get("time_stamp"))
        q = _finite(row.get("total_dischg_thrgh_ah_rounded"))
        if t is None:
            state["missing_time"] += 1
        else:
            state["time_first"] = state["time_first"] or t
            state["time_last"] = t
            if previous_t is not None:
                order = time_order(previous_t, t)
                state["time_nonmonotone"] += int(order == 1)
                state["time_comparison_uncertain"] += int(order is None)
            previous_t = t
        if q is None:
            state["missing_throughput"] += 1
            state["stop"] = "UNCERTAIN_MISSING_OR_NONFINITE_COUNTER_STOP_CASE"
            break
        else:
            state["negative_throughput"] += int(q < 0)
            if state["provided_discharge_Ah_first"] is None:
                state["provided_discharge_Ah_first"] = q
                state["provided_coordinate_first"] = q / nominal
            state["provided_discharge_Ah_last"] = q
            state["provided_coordinate_last"] = q / nominal
            if previous_q is not None and q < previous_q:
                state["throughput_nonmonotone"] += 1
                state["stop"] = "UNCERTAIN_COUNTER_RESET_STOP_CASE"
                break
            if q < 0:
                state["stop"] = "UNCERTAIN_NEGATIVE_COUNTER_STOP_CASE"
                break
            previous_q = q
        for key, low, high in (("current (A)", "current_min", "current_max"),
                               ("voltage (V)", "voltage_min", "voltage_max"),
                               ("temp", "temperature_min", "temperature_max")):
            x = _finite(row.get(key))
            if x is not None:
                state[low] = x if state[low] is None else min(state[low], x)
                state[high] = x if state[high] is None else max(state[high], x)
        current = _finite(row.get("current (A)"))
        sign = "missing" if current is None else "negative" if current < 0 else "positive" if current > 0 else "zero"
        state["current_sign_counts"][sign] += 1
        event = [str(row.get("source")), str(row.get("rpt")), str(row.get("step_no"))]
        segments = state["recorded_event_segments"]
        if not segments or segments[-1]["recorded_source_rpt_step"] != event:
            if len(segments) >= 4096:
                state["stop"] = "FIXED_SEGMENT_BUDGET_REACHED"
                break
            segments.append(dict(recorded_source_rpt_step=event, first_row=state["rows_examined"],
                                 last_row=state["rows_examined"], time_first=t, time_last=t,
                                 completion_certified=False))
        else:
            segments[-1].update(last_row=state["rows_examined"], time_last=t)
        if q is not None and q / nominal >= TARGET_DISCHARGE_NOMINAL_UNITS:
            state["stop"] = ("UNCERTAIN_FIRST_OBSERVATION_ALREADY_AT_OR_ABOVE_50_STOP_CASE" if state["rows_examined"] == 1
                             else "FIRST_PROVIDED_DISCHARGE_COORDINATE_50_CROSSING")
            break
    if state["rows_examined"] == max_rows and state["stop"] == "ITERATOR_EXHAUSTED_WITHOUT_CERTIFIED_COMPLETE_HISTORY":
        state["stop"] = "FIXED_PREFIX_ROW_BUDGET_REACHED"
    state["coordinate_name"] = "PROVIDED_DISCHARGE_THROUGHPUT_AH_DIVIDED_BY_STATIC_NOMINAL_AH_NOT_CERTIFIED_EFC"
    first, last = state["provided_discharge_Ah_first"], state["provided_discharge_Ah_last"]
    state["coordinate_offset_from_first_counter"] = (last - first) / nominal if first is not None and last is not None else None
    state["offset_not_used_to_redefine_target"] = True
    state["no_future_capacity_normalizer"] = True
    state["no_RPT_completion_inferred"] = True
    return state


def suffix_check(retained, nominal, original, max_rows=MAX_PREFIX_ROWS):
    """Private audit on already read source rows, never mutating raw files.

    This tests this reader/reducer's consumed-prefix result. It cannot certify
    how the provider constructed a cumulative column or an RPT capacity label.
    """
    if original["stop"] not in ("FIRST_PROVIDED_DISCHARGE_COORDINATE_50_CROSSING", "FIXED_PREFIX_ROW_BUDGET_REACHED"):
        return dict(status="NOT_TESTABLE_WITHOUT_REACHED_CUTOFF_OR_FIXED_ROW_CAP", raw_modified=False)
    deleted = prefix_state(iter(retained), nominal, max_rows=max_rows)
    changed_suffix = dict(retained[-1])
    changed_suffix.update({"current (A)": -999999.0, "voltage (V)": 999999.0,
                           "temp": -999999.0, "total_dischg_thrgh_ah_rounded": -999999.0,
                           "source": "PRIVATE_SYNTHETIC_SUFFIX_INTERVENTION"})
    altered = prefix_state(itertools.chain(retained, [changed_suffix]), nominal, max_rows=max_rows)
    if deleted != original or altered != original:
        raise PilotBlocked("CONSUMED_PREFIX_SUFFIX_INVARIANCE_FAILED")
    return dict(status="PASS_CONSUMED_PREFIX_REDUCER_ONLY", retained_source_rows=len(retained),
                suffix_deletion_identical=True, appended_perturbed_suffix_identical=True,
                raw_modified=False, certifies_provider_column_causality=False,
                certifies_RPT_completion=False)


def read_sensor_prefix(record, data_root, *, read_ledger=None):
    require_source(record)
    import pyarrow.parquet as pq
    item = record["parquet"][0]
    path = safe_file(data_root, item["path"])
    if sha(path) != item["sha256"]:
        raise PilotBlocked("PARQUET_CHANGED_BEFORE_NUMERICAL_READ")
    tracker = BoundedReader(path)
    fetched = 0
    arrow_bytes = 0
    retained = []
    try:
        parquet = pq.ParquetFile(tracker)
        if not set(SENSOR_COLUMNS).issubset(parquet.schema_arrow.names):
            raise PilotBlocked("REGISTERED_SENSOR_COLUMNS_MISSING_NO_ALIAS_EXPANSION")
        def rows():
            nonlocal fetched, arrow_bytes
            batches = parquet.iter_batches(batch_size=BATCH_ROWS, columns=list(SENSOR_COLUMNS), use_threads=False)
            for batch in itertools.islice(batches, MAX_PREFIX_ROWS // BATCH_ROWS):
                fetched += batch.num_rows
                arrow_bytes += batch.nbytes
                if arrow_bytes > MAX_RETURNED_ARROW_BYTES:
                    raise PilotBlocked("RETURNED_ARROW_PAYLOAD_BUDGET_EXCEEDED_STOP_NO_EXPANSION")
                # Only consumed rows are converted. Arrow still decodes one bounded
                # batch/read-ahead; its physical byte and fetched-row scope is explicit.
                for index in range(batch.num_rows):
                    row = {name: batch.column(i)[index].as_py() for i, name in enumerate(SENSOR_COLUMNS)}
                    retained.append(row)
                    yield row
        nominal = schema.NOMINAL_AH_REFERENCE[record["mapping"]["cell_type"]]
        state = prefix_state(rows(), nominal)
        ledger = dict(columns=list(SENSOR_COLUMNS), rows_returned_in_Arrow_batches=fetched,
                      returned_Arrow_payload_bytes=arrow_bytes, max_returned_Arrow_payload_bytes=MAX_RETURNED_ARROW_BYTES,
                      codec_internal_decoded_rows_and_bytes_not_observable=True,
                      rows_examined=state["rows_examined"], max_rows=MAX_PREFIX_ROWS,
                      batch_rows=BATCH_ROWS, physical_bytes_read=tracker.bytes_read,
                      physical_read_ranges=tracker.ranges, max_physical_bytes=MAX_SENSOR_BYTES,
                      time_range=[state["time_first"], state["time_last"]],
                      whole_life_row_count_or_statistics_queried=False,
                      parquet_footer_and_compressed_read_ahead_can_include_suffix=True,
                      further_RPT_neighborhood_expansion=False)
        ledger["suffix_test"] = suffix_check(retained, nominal, state)
        return state, ledger
    finally:
        if read_ledger is not None:
            read_ledger.update(rows_returned_in_Arrow_batches=fetched, returned_Arrow_payload_bytes=arrow_bytes,
                               rows_converted_to_Python=len(retained),
                               physical_bytes_read=tracker.bytes_read, physical_read_ranges=tracker.ranges,
                               columns=list(SENSOR_COLUMNS))
        tracker.close()


def relate_rpt_times(rpt_rows, prefix):
    """Timing relation is descriptive, and never a completed-RPT availability mask."""
    relations = []
    for row in rpt_rows:
        t = row["timestamp"]
        if t is None:
            relations.append(dict(worksheet_row=row["worksheet_row"], relation="UNPARSED_TIME", completion_certified=False))
            continue
        segments = [s for s in prefix["recorded_event_segments"] if time_order(s["time_first"], t) in (-1, 0)
                    and time_order(t, s["time_last"]) in (-1, 0)]
        relations.append(dict(worksheet_row=row["worksheet_row"],
                              relation="WITHIN_OBSERVED_PREFIX_SEGMENT" if segments else "OUTSIDE_READ_PREFIX_OR_BOUNDARY_NOT_CAPTURED",
                              matching_recorded_segments=[s["recorded_source_rpt_step"] for s in segments],
                              timestamp_is_segment_start=any(time_order(t, s["time_first"]) == 0 for s in segments),
                              timestamp_is_segment_end=any(time_order(t, s["time_last"]) == 0 for s in segments),
                              completion_certified=False))
    return relations


def run_pilot(data_root, v1_root, *, private=PRIVATE, public=PUBLIC):
    private, public = Path(private), Path(public)
    if (private / "ATTEMPT.json").exists() or (private / "EXECUTION_CLAIM.json").exists():
        raise PilotBlocked("SOURCE_PILOT_ALREADY_ATTEMPTED_NO_AUTOMATIC_RETRY")
    selection, manifest = load_selection(private, public)
    verify_all_files(manifest, data_root, v1_root)
    try:
        with (private / "EXECUTION_CLAIM.json").open("x", encoding="utf-8") as stream:
            json.dump(dict(identity=_identity(), selection_sha256=sha(private / "SELECTION.json")), stream)
    except FileExistsError:
        raise PilotBlocked("SOURCE_PILOT_CONCURRENT_OR_PREVIOUS_CLAIM_REFUSED")
    attempt = dict(status="RUNNING", identity=_identity(), cases_completed=0,
                   started_Asia_Shanghai=datetime.now(timezone(timedelta(hours=8))).isoformat())
    write_json(private / "ATTEMPT.json", attempt)
    try:
        for case in selection["cases"]:
            rpt_rows, rpt_ledger = [], {}
            failure_sensor_ledger = {}
            try:
                rpt_rows, rpt_ledger = read_rpt(case["record"], data_root, read_ledger=rpt_ledger)
                prefix, sensor_ledger = read_sensor_prefix(case["record"], data_root, read_ledger=failure_sensor_ledger)
            except BaseException as error:
                write_json(private / f"{case['case']}.FAILED.json", dict(case=case["case"],
                           RPT_rows=rpt_rows, RPT_read_ledger=rpt_ledger,
                           sensor_read_ledger=failure_sensor_ledger, error_class=type(error).__name__))
                raise
            result = dict(case=case["case"], mapping=case["record"]["mapping"],
                          RPT_rows=rpt_rows, RPT_read_ledger=rpt_ledger,
                          prefix_summary=prefix, sensor_read_ledger=sensor_ledger,
                          RPT_time_relations=relate_rpt_times(rpt_rows, prefix),
                          units_and_completion_status="UNCERTAIN_REQUIRES_SOURCE_PROTOCOL_INTERPRETATION",
                          life_values_decoded=0, outlier_or_s_values_decoded=0, optimizer_updates=0)
            write_json(private / f"{case['case']}.json", result)
            attempt["cases_completed"] += 1
            write_json(private / "ATTEMPT.json", attempt)
        attempt["status"] = "FINITE_SOURCE_SEMANTIC_PILOT_COMPLETE_NO_MODELLING"
    except BaseException as error:
        attempt.update(status="STOPPED_FINITE_SOURCE_PILOT_NO_AUTOMATIC_RETRY", error_class=type(error).__name__)
        write_json(private / "ATTEMPT.json", attempt)
        raise
    write_json(private / "ATTEMPT.json", attempt)
    public_result = dict(status=attempt["status"], selected_cases=len(selection["cases"]),
                         cases_completed=attempt["cases_completed"], identity=attempt["identity"],
                         selection_sha256=sha(private / "SELECTION.json"),
                         case_artifact_sha256={c["case"]: sha(private / f"{c['case']}.json") for c in selection["cases"]},
                         private_attempt_sha256=sha(private / "ATTEMPT.json"),
                         numeric_roles=["source"], sealed_numerical_values_read=0, life_values_decoded=0,
                         outlier_or_s_values_decoded=0, optimizer_updates=0, model_samples_materialized=0,
                         capacity_unit_equivalence_certified=False, RPT_completion_certified=False,
                         original_EFC_definition_certified=False,
                         note="This is an availability/semantics audit, not a forecasting experiment or a certified prefix data contract")
    write_json(public / "SOURCE_PILOT_RESULT.json", public_result)
    return public_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--run-pilot", action="store_true")
    parser.add_argument("--data-root", type=Path, default=schema.DEFAULT_DATA)
    parser.add_argument("--v1-root", type=Path, default=schema.DEFAULT_V1)
    args = parser.parse_args()
    try:
        result = prepare(args.data_root, args.v1_root) if args.prepare else run_pilot(args.data_root, args.v1_root)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (PilotBlocked, schema.ContractBlocked) as error:
        print(json.dumps(dict(status="BLOCKED_SOURCE_PILOT", reason=str(error))))
        raise SystemExit(2)
    except BaseException as error:
        print(json.dumps(dict(status="FAILED_SOURCE_PILOT", error_class=type(error).__name__)))
        raise SystemExit(2)


if __name__ == "__main__":
    main()

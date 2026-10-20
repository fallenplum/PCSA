"""Independent fixed-source coordinate/event qualification, never a trainer.

Prepare is metadata/hash-only; run reads only the original ten source sensors
and reuses the old pilot's whitelist RPT cache. Importing reads no observations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timezone, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import audit_farasis_source_prefix_pilot as pilot

PRIVATE = ROOT / ".cache/autonomous_research_20261020/farasis_contract/coordinate_events"
PUBLIC = ROOT / "report/autonomous_research_20261020/farasis_contract"
PROTOCOL = PUBLIC / "COORDINATE_EVENT_PROTOCOL.md"
DESIGN = PUBLIC / "COORDINATE_EVENT_DESIGN_REVIEW.md"
OLD_SELECTION_SHA = "ea85a2cf8e0b8e6d3c81c7e264637fa27f6f55b389184be176a8c2822cd2c342"
OLD_READER_SHA = "cbdd830104a9bccbf9364652acf422332f87b5bd99567ef0f35aa7654b73f57b"
MAX_ROWS = 1048576
BATCH_ROWS = 8192
BYTE_LIMIT = 512 * 1024 * 1024
MAX_INTERVAL_SECONDS = 60.0
LONG_SECONDS = 1800.0
LONG_VOLTAGE_CHANGE = 0.2


class QualificationBlocked(RuntimeError):
    pass


def event_line(block):
    return json.dumps(block, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"


def identity():
    return dict(reader_sha256=pilot.sha(__file__), protocol_sha256=pilot.sha(PROTOCOL),
                design_review_sha256=pilot.sha(DESIGN), old_reader_sha256=OLD_READER_SHA,
                old_selection_sha256=OLD_SELECTION_SHA, old_manifest_sha256=pilot.EXPECTED_MANIFEST)


def original_contract():
    if pilot.sha(pilot.__file__) != OLD_READER_SHA or pilot.sha(pilot.PRIVATE / "SELECTION.json") != OLD_SELECTION_SHA:
        raise QualificationBlocked("FROZEN_OLD_READER_OR_SELECTION_CHANGED")
    selection, manifest = pilot.load_selection()
    result = json.loads((PUBLIC / "SOURCE_PILOT_RESULT.json").read_text(encoding="utf-8"))
    if result.get("cases_completed") != 10 or result.get("selected_cases") != 10 or len(selection["cases"]) != 10:
        raise QualificationBlocked("ORIGINAL_TEN_CASES_NOT_ESTABLISHED")
    for case in selection["cases"]:
        pilot.require_source(case["record"])
        path = pilot.PRIVATE / f"{case['case']}.json"
        if pilot.sha(path) != result["case_artifact_sha256"][case["case"]]:
            raise QualificationBlocked("FROZEN_RPT_CACHE_ARTIFACT_CHANGED")
    return selection, manifest, result


def prepare(data_root, v1_root, *, private=PRIVATE, public=PUBLIC):
    private, public = Path(private), Path(public)
    if (private / "PREPARED.json").exists():
        raise QualificationBlocked("COORDINATE_PREPARATION_ALREADY_EXISTS")
    selection, manifest, old = original_contract()
    checked = pilot.verify_all_files(manifest, data_root, v1_root)
    record = dict(status="PREPARED_NO_NEW_SENSOR_OR_RPT_VALUES_READ", identity=identity(),
                  cases=selection["cases"], old_case_cache_sha256=old["case_artifact_sha256"],
                  original_file_identities_checked=checked)
    pilot.write_json(private / "PREPARED.json", record)
    public_record = dict(status=record["status"], identity=record["identity"], selected_source_cases=10,
                         private_preparation_sha256=pilot.sha(private / "PREPARED.json"),
                         original_file_identities_checked=checked, new_values_read=0,
                         new_selection_created=False, optimizer_updates=0, model_samples_created=0)
    pilot.write_json(public / "COORDINATE_EVENT_PREPARATION.json", public_record)
    return public_record


def load_preparation(private=PRIVATE, public=PUBLIC):
    private, public = Path(private), Path(public)
    receipt = json.loads((public / "COORDINATE_EVENT_PREPARATION.json").read_text(encoding="utf-8"))
    path = private / "PREPARED.json"
    if receipt["identity"] != identity() or pilot.sha(path) != receipt["private_preparation_sha256"]:
        raise QualificationBlocked("PREPARATION_OR_REVIEWED_IDENTITY_CHANGED")
    prepared = json.loads(path.read_text(encoding="utf-8"))
    selection, manifest, old = original_contract()
    if prepared["cases"] != selection["cases"] or prepared["old_case_cache_sha256"] != old["case_artifact_sha256"]:
        raise QualificationBlocked("ORIGINAL_SELECTION_OR_CACHE_BINDING_CHANGED")
    return prepared, manifest


def ident(value):
    if value is None:
        return None
    try:
        number = Decimal(str(value))
        if number.is_finite() and number == number.to_integral_value():
            return str(int(number))
    except InvalidOperation:
        pass
    return str(value)


def file_basename(value):
    return str(value).replace("\\", "/").split("/")[-1] if value is not None else None


def source_class(value):
    """Lexical buckets only; never authenticate operating conditions or EOF."""
    name = file_basename(value) or ""
    if re.search(r"rpt", name, re.IGNORECASE):
        return "RPT_NAME_CANDIDATE"
    if re.search(r"cycling", name, re.IGNORECASE):
        return "CYCLING_NON_RPT_NAME_CANDIDATE"
    return "OTHER_OR_UNKNOWN_NAME"


def seconds(left, right):
    if left is None or right is None:
        return None
    try:
        a, b = datetime.fromisoformat(left), datetime.fromisoformat(right)
        if (a.tzinfo is None) != (b.tzinfo is None):
            return None
        return (b - a).total_seconds()
    except (TypeError, ValueError):
        return None


def interval(a, b):
    dt = seconds(a["t"], b["t"])
    if dt is None:
        return dict(kind="UNCOMPARABLE_TIME", seconds=None)
    if dt <= 0:
        return dict(kind="NONPOSITIVE_TIME", seconds=dt)
    if a["source"] is None or b["source"] is None:
        return dict(kind="UNKNOWN_SOURCE_NO_INTEGRATION", seconds=dt)
    if a["source"] != b["source"]:
        return dict(kind="SOURCE_BOUNDARY_NO_INTEGRATION", seconds=dt)
    if dt > MAX_INTERVAL_SECONDS:
        return dict(kind="LONG_GAP_NO_INTEGRATION", seconds=dt)
    if a["I"] is None or b["I"] is None:
        return dict(kind="MISSING_CURRENT_NO_INTEGRATION", seconds=dt)
    positive = (max(a["I"], 0) + max(b["I"], 0)) * dt / 7200
    negative = (max(-a["I"], 0) + max(-b["I"], 0)) * dt / 7200
    return dict(kind="INTEGRATED", seconds=dt, positive_Ah=positive, negative_Ah=negative,
                absolute_Ah=positive + negative)


def sensor(row, index):
    I = pilot._finite(row.get("current (A)"))
    return dict(index=index, t=pilot.time_value(row.get("time_stamp")), I=I,
                V=pilot._finite(row.get("voltage (V)")), temp=pilot._finite(row.get("temp")),
                source=str(row.get("source")) if row.get("source") is not None else None,
                rpt=ident(row.get("rpt")), step=ident(row.get("step_no")),
                sign="missing" if I is None else "positive" if I > 0 else "negative" if I < 0 else "zero",
                provided_counter=pilot._finite(row.get("total_dischg_thrgh_ah_rounded")))


def keys(point):
    return dict(source=(point["source"],), step=(point["source"], point["rpt"], point["step"]),
                sign=(point["source"], point["rpt"], point["step"], point["sign"]))


def new_block(kind, key, point, left):
    return dict(kind=kind, key=list(key), source_class=source_class(point["source"]),
                first_row=point["index"], last_row=point["index"], time_first=point["t"], time_last=point["t"],
                first_voltage=point["V"], last_voltage=point["V"], current_min=point["I"], current_max=point["I"],
                temperature_min=point["temp"], temperature_max=point["temp"], rows=0,
                positive_Ah=0., negative_Ah=0., absolute_Ah=0., covered_seconds=0.,
                internal_gap_count=0, internal_gap_seconds=0., missing_current_rows=0,
                rpt_identifiers=[], sign_counts=dict(positive=0, negative=0, zero=0, missing=0),
                left_boundary_observed=left, right_boundary_observed=False,
                completion_or_standard_full_discharge_certified=False)


def update_block(block, point, inter):
    block.update(last_row=point["index"], time_last=point["t"], last_voltage=point["V"], rows=block["rows"] + 1)
    block["sign_counts"][point["sign"]] += 1
    block["missing_current_rows"] += int(point["I"] is None)
    if point["rpt"] not in block["rpt_identifiers"]:
        block["rpt_identifiers"].append(point["rpt"])
    for key, value in (("current", point["I"]), ("temperature", point["temp"])):
        if value is not None:
            for suffix, fun in (("min", min), ("max", max)):
                field = f"{key}_{suffix}"
                block[field] = value if block[field] is None else fun(block[field], value)
    if inter is not None:
        if inter["kind"] == "INTEGRATED":
            block["covered_seconds"] += inter["seconds"]
            for key in ("positive_Ah", "negative_Ah", "absolute_Ah"):
                block[key] += inter[key]
        else:
            block["internal_gap_count"] += 1
            block["internal_gap_seconds"] += inter["seconds"] or 0


def rpt_cache(case, expected_sha):
    pilot.require_source(case["record"])
    path = pilot.PRIVATE / f"{case['case']}.json"
    if pilot.sha(path) != expected_sha:
        raise QualificationBlocked("RPT_WHITELIST_CACHE_CHANGED")
    old = json.loads(path.read_text(encoding="utf-8"))
    header = case["record"]["rpt"][0]["header_contract"]
    allowed = {header["identifier_header_original"], header["capacity_header_original"],
               header["timestamp_header_original"], "time_stamp_dcr", "file_name"}
    result = []
    for row in old["RPT_rows"]:
        values = row["raw_allowed_values"]
        if not set(values).issubset(allowed):
            raise QualificationBlocked("UNREGISTERED_FIELDS_IN_OLD_WHITELIST_CACHE")
        result.append(dict(worksheet_row=row["worksheet_row"],
                           rpt=ident(values.get(header["identifier_header_original"])),
                           capacity_field=header["capacity_header_original"],
                           capacity_raw=values.get(header["capacity_header_original"]),
                           capacity_value=pilot._finite(values.get(header["capacity_header_original"])),
                           timestamp=row["timestamp"], raw_timestamp=values.get(header["timestamp_header_original"]),
                           dcr_timestamp=pilot.time_value(values.get("time_stamp_dcr")),
                           dcr_raw_timestamp=values.get("time_stamp_dcr"), file_name=values.get("file_name")))
    return result


def timestamp_relation(t, block):
    left, right = seconds(block["time_first"], t), seconds(t, block["time_last"])
    if left is None or right is None:
        return "UNPARSED_OR_UNCOMPARABLE"
    if left == 0:
        return "AT_FIRST_OBSERVED_RECORD"
    if right == 0:
        return "AT_LAST_OBSERVED_RECORD"
    if left > 0 and right > 0:
        return "INSIDE_OBSERVED_BLOCK"
    return "BEFORE_OBSERVED_BLOCK" if left < 0 else "AFTER_OBSERVED_BLOCK"


def candidate_matches(block, rpt_rows):
    result = []
    for row in rpt_rows:
        same_id = row["rpt"] is not None and row["rpt"] in block["rpt_identifiers"]
        same_file = row["file_name"] is not None and file_basename(row["file_name"]) == file_basename(block["key"][0])
        if not same_id and not same_file:
            continue
        entry = dict(worksheet_row=row["worksheet_row"], same_recorded_rpt_identifier=same_id,
                     exact_source_basename_equal=same_file, table_capacity_field=row["capacity_field"],
                     table_capacity_raw=row["capacity_raw"], capacity_timestamp_relation=timestamp_relation(row["timestamp"], block),
                     DCR_timestamp_relation=timestamp_relation(row["dcr_timestamp"], block),
                     unique_capacity_correspondence_certified=False, timestamp_is_completion_certified=False)
        if block["kind"] == "step" and block["candidate_observed_block_closed"]:
            entry["raw_capacity_divided_by_positive_Ah"] = row["capacity_value"] / block["positive_Ah"] if row["capacity_value"] is not None and block["positive_Ah"] > 0 else None
            entry["raw_capacity_divided_by_negative_Ah"] = row["capacity_value"] / block["negative_Ah"] if row["capacity_value"] is not None and block["negative_Ah"] > 0 else None
            entry["ratio_is_unit_conversion_or_pair_selection"] = False
        result.append(entry)
    return result


class EventReducer:
    def __init__(self, nominal, rpt_rows, emit):
        self.nominal, self.rpt_rows, self.emit = nominal, rpt_rows, emit
        self.previous, self.active = None, {}
        self.summary = dict(rows_examined=0, status="PREFIX_EXHAUSTED", time_first=None, time_last=None,
                            positive_Ah=0., negative_Ah=0., absolute_Ah=0., Eobs=0., covered_seconds=0.,
                            interval_counts={}, unintegrated_positive_seconds=0.,
                            provided_counter_negative_rows=0, provided_counter_negative_differences=0,
                            provided_counter_first=None, provided_counter_last=None,
                            block_counts={}, candidate_closed_step_blocks=0, closed_long_step_candidates=0,
                            source_name_row_counts={}, source_name_integrated_seconds={},
                            closed_long_step_candidates_by_source_class={},
                            rpt_name_to_cycling_name_transitions=0, source_revisits=0,
                            current_missing_rows=0, candidate_capacity_timestamps_located=0,
                            measurement_completion_certified=False, historical_anchor_created=False)
        self.seen_sources = set()

    def _close(self, kind, next_point=None):
        block = self.active.pop(kind)
        block["right_boundary_observed"] = next_point is not None
        block["next_observed_time"] = next_point["t"] if next_point else None
        right_dt = seconds(block["time_last"], next_point["t"]) if next_point else None
        block["right_boundary_interval_seconds"] = right_dt
        block["candidate_observed_block_closed"] = bool(block["left_boundary_observed"] and next_point is not None
                                                       and right_dt is not None and 0 < right_dt <= MAX_INTERVAL_SECONDS
                                                       and not block["internal_gap_count"] and not block["missing_current_rows"]
                                                       and block["key"][0] is not None)
        block["duration_seconds"] = seconds(block["time_first"], block["time_last"])
        a, b = block["first_voltage"], block["last_voltage"]
        block["net_voltage_change"] = b - a if a is not None and b is not None else None
        block["long_voltage_change_bucket"] = bool(block["duration_seconds"] is not None and block["duration_seconds"] >= LONG_SECONDS and block["net_voltage_change"] is not None and abs(block["net_voltage_change"]) >= LONG_VOLTAGE_CHANGE)
        block["long_bucket_is_capacity_or_DCR_classification"] = False
        block["RPT_candidate_matches"] = candidate_matches(block, self.rpt_rows) if kind in ("source", "step") else []
        counts = self.summary["block_counts"]
        counts[kind] = counts.get(kind, 0) + 1
        if kind == "step" and block["candidate_observed_block_closed"]:
            self.summary["candidate_closed_step_blocks"] += 1
            self.summary["closed_long_step_candidates"] += int(block["long_voltage_change_bucket"])
            if block["long_voltage_change_bucket"]:
                counts = self.summary["closed_long_step_candidates_by_source_class"]
                counts[block["source_class"]] = counts.get(block["source_class"], 0) + 1
        self.summary["candidate_capacity_timestamps_located"] += sum(m["capacity_timestamp_relation"] in ("AT_FIRST_OBSERVED_RECORD", "AT_LAST_OBSERVED_RECORD", "INSIDE_OBSERVED_BLOCK") for m in block["RPT_candidate_matches"])
        self.emit(block)

    def feed(self, raw):
        s = self.summary
        point = sensor(raw, s["rows_examined"])
        s["rows_examined"] += 1
        if point["t"] is None:
            s["status"] = "UNCERTAIN_MISSING_TIMESTAMP_STOP_CASE"
            return False
        inter = interval(self.previous, point) if self.previous else None
        if inter and inter["kind"] in ("UNCOMPARABLE_TIME", "NONPOSITIVE_TIME"):
            s["status"] = "UNCERTAIN_" + inter["kind"] + "_STOP_CASE"
            return False
        s["time_first"] = s["time_first"] or point["t"]
        s["time_last"] = point["t"]
        s["current_missing_rows"] += int(point["I"] is None)
        bucket = source_class(point["source"])
        s["source_name_row_counts"][bucket] = s["source_name_row_counts"].get(bucket, 0) + 1
        if point["provided_counter"] is not None:
            q = point["provided_counter"]
            if s["provided_counter_first"] is None:
                s["provided_counter_first"] = q
            s["provided_counter_last"] = q
            s["provided_counter_negative_rows"] += int(q < 0)
            if self.previous and self.previous["provided_counter"] is not None:
                s["provided_counter_negative_differences"] += int(q < self.previous["provided_counter"])
        if inter:
            d = s["interval_counts"]
            d[inter["kind"]] = d.get(inter["kind"], 0) + 1
            if inter["kind"] == "INTEGRATED":
                for key in ("positive_Ah", "negative_Ah", "absolute_Ah"):
                    s[key] += inter[key]
                s["covered_seconds"] += inter["seconds"]
                s["source_name_integrated_seconds"][bucket] = s["source_name_integrated_seconds"].get(bucket, 0) + inter["seconds"]
            else:
                s["unintegrated_positive_seconds"] += inter["seconds"]
        point_keys = keys(point)
        if self.previous and self.previous["source"] != point["source"]:
            s["rpt_name_to_cycling_name_transitions"] += int(source_class(self.previous["source"]) == "RPT_NAME_CANDIDATE" and source_class(point["source"]) == "CYCLING_NON_RPT_NAME_CANDIDATE")
            s["source_revisits"] += int(point["source"] in self.seen_sources)
        self.seen_sources.add(point["source"])
        for kind, key in point_keys.items():
            new = kind not in self.active or self.active[kind]["key"] != list(key)
            if new:
                if kind in self.active:
                    self._close(kind, point)
                left_supported = self.previous is not None and inter is not None and inter["seconds"] is not None and 0 < inter["seconds"] <= MAX_INTERVAL_SECONDS
                self.active[kind] = new_block(kind, key, point, left_supported)
            update_block(self.active[kind], point, None if new else inter)
        self.previous = point
        s["Eobs"] = s["absolute_Ah"] / self.nominal
        return True

    def finish(self, status=None):
        if status and not self.summary["status"].startswith("UNCERTAIN"):
            self.summary["status"] = status
        for kind in list(self.active):
            self._close(kind)
        self.summary["elapsed_seconds"] = seconds(self.summary["time_first"], self.summary["time_last"])
        self.summary["exposure_name"] = "OBSERVED_ABSOLUTE_CHARGE_EXPOSURE_NOT_EFC"
        self.summary["unknown_operation_not_zero_filled"] = True
        return self.summary


def execute_case(case, data_root, output, rpt_rows):
    pilot.require_source(case["record"])
    import pyarrow as pa
    import pyarrow.parquet as pq
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    item = case["record"]["parquet"][0]
    path = pilot.safe_file(data_root, item["path"])
    if pilot.sha(path) != item["sha256"]:
        raise QualificationBlocked("REGISTERED_SOURCE_SENSOR_CHANGED")
    nominal = pilot.schema.NOMINAL_AH_REFERENCE[case["record"]["mapping"]["cell_type"]]
    tracker = pilot.BoundedReader(path, budget=BYTE_LIMIT)
    ledger = dict(phase="OPEN_PARQUET", Arrow_rows_returned=0, Arrow_payload_bytes_returned=0,
                  rows_cached=0, columns=list(pilot.SENSOR_COLUMNS), physical_bytes_read=0,
                  physical_read_ranges=[], whole_life_stats_or_row_counts_queried=False,
                  capacity_labels_in_sensor_cache=False, codec_internal_decode_size_unknown=True)
    status = "PARTIAL_FIXED_ROW_CAP"
    try:
        with (output / "events.jsonl").open("w", encoding="utf-8", newline="\n") as events:
            reducer = EventReducer(nominal, rpt_rows, lambda block: events.write(event_line(block)))
            parquet = pq.ParquetFile(tracker)
            table_schema = parquet.schema_arrow
            if not set(pilot.SENSOR_COLUMNS).issubset(table_schema.names):
                raise QualificationBlocked("SENSOR_WHITELIST_COLUMNS_CHANGED")
            arrow_schema = pa.schema([table_schema.field(name) for name in pilot.SENSOR_COLUMNS])
            with pa.OSFile(str(output / "sensor_prefix.arrow"), "wb") as sink:
                with pa.ipc.new_file(sink, arrow_schema) as writer:
                    batches = parquet.iter_batches(batch_size=BATCH_ROWS, columns=list(pilot.SENSOR_COLUMNS), use_threads=False)
                    for _ in range(MAX_ROWS // BATCH_ROWS):
                        ledger["phase"] = "READ_NEXT_BOUNDED_BATCH"
                        try:
                            batch = next(batches)
                        except StopIteration:
                            status = "FILE_ITERATOR_EXHAUSTED_NOT_MEASUREMENT_COMPLETION_CERTIFICATE"
                            break
                        except BaseException as error:
                            if "BYTE_BUDGET" in str(error):
                                status = "PARTIAL_PHYSICAL_BYTE_BUDGET"
                                break
                            raise
                        ledger["Arrow_rows_returned"] += batch.num_rows
                        ledger["Arrow_payload_bytes_returned"] += batch.nbytes
                        if ledger["Arrow_payload_bytes_returned"] > BYTE_LIMIT:
                            status = "PARTIAL_RETURNED_ARROW_PAYLOAD_BUDGET"
                            break
                        ledger["phase"] = "REDUCE_ACCEPTED_BATCH"
                        used = 0
                        keep_going = True
                        for i in range(batch.num_rows):
                            raw = {name: batch.column(j)[i].as_py() for j, name in enumerate(pilot.SENSOR_COLUMNS)}
                            used += 1
                            keep_going = reducer.feed(raw)
                            if not keep_going:
                                break
                        writer.write_batch(batch.slice(0, used))
                        ledger["rows_cached"] += used
                        if not keep_going:
                            status = reducer.summary["status"]
                            break
            summary = reducer.finish(status)
        ledger["phase"] = "COMPLETE_OR_DECLARED_PARTIAL"
        return summary, ledger
    except BaseException as error:
        if "SENSOR_PHYSICAL_BYTE_BUDGET_REACHED_NO_EXPANSION" in str(error):
            with (output / "events.jsonl").open("a", encoding="utf-8", newline="\n") as events:
                reducer.emit = lambda block: events.write(event_line(block))
                summary = reducer.finish("PARTIAL_PHYSICAL_BYTE_BUDGET")
            ledger["phase"] = "PARTIAL_PHYSICAL_BYTE_BUDGET"
            return summary, ledger
        ledger.update(phase=ledger["phase"], error_class=type(error).__name__)
        raise
    finally:
        ledger.update(physical_bytes_read=tracker.bytes_read, physical_read_ranges=tracker.ranges)
        pilot.write_json(output / "read_ledger.json", ledger)
        tracker.close()


def replay_cache(path, nominal, rpt_rows):
    """Fresh cache entry point, same reducer; not a second numerical algorithm."""
    import pyarrow as pa
    digest = hashlib.sha256()
    def emit(block):
        digest.update(event_line(block).encode("utf-8"))
    with pa.memory_map(str(path), "r") as source:
        file = pa.ipc.open_file(source)
        reducer = EventReducer(nominal, rpt_rows, emit)
        for index in range(file.num_record_batches):
            batch = file.get_batch(index)
            for i in range(batch.num_rows):
                if not reducer.feed({name: batch.column(j)[i].as_py() for j, name in enumerate(pilot.SENSOR_COLUMNS)}):
                    summary = reducer.finish()
                    return dict(summary=summary, canonical_events_sha256=digest.hexdigest())
        summary = reducer.finish()
        return dict(summary=summary, canonical_events_sha256=digest.hexdigest())


def run(data_root, v1_root, *, private=PRIVATE, public=PUBLIC):
    private, public = Path(private), Path(public)
    claim = private / "EXECUTION_CLAIM.json"
    if claim.exists() or (private / "ATTEMPT.json").exists():
        raise QualificationBlocked("ONE_COORDINATE_ATTEMPT_ONLY_NO_RETRY")
    prepared, manifest = load_preparation(private, public)
    pilot.verify_all_files(manifest, data_root, v1_root)
    with claim.open("x", encoding="utf-8") as stream:
        json.dump(dict(identity=identity(), started=datetime.now(timezone(timedelta(hours=8))).isoformat()), stream)
    attempt = dict(status="RUNNING", identity=identity(), completed_cases=0, partial_or_uncertain_cases=0)
    pilot.write_json(private / "ATTEMPT.json", attempt)
    receipts = {}
    try:
        for case in prepared["cases"]:
            output = private / case["case"]
            output.mkdir(parents=True, exist_ok=True)
            stage = "LOAD_FROZEN_RPT_WHITELIST_CACHE"
            try:
                rows = rpt_cache(case, prepared["old_case_cache_sha256"][case["case"]])
                stage = "READ_BOUNDED_SOURCE_SENSOR"
                summary, ledger = execute_case(case, data_root, output, rows)
                if (output / "sensor_prefix.arrow").is_file():
                    stage = "REPLAY_PRIVATE_AUDIT_CACHE_AND_COMPARE_EVENTS"
                    recomputed = replay_cache(output / "sensor_prefix.arrow", pilot.schema.NOMINAL_AH_REFERENCE[case["record"]["mapping"]["cell_type"]], rows)
                    check = dict(summary)
                    check["status"] = recomputed["summary"]["status"]
                    if check != recomputed["summary"] or pilot.sha(output / "events.jsonl") != recomputed["canonical_events_sha256"]:
                        raise QualificationBlocked("SAME_ALGORITHM_CACHE_OR_EVENT_REPLAY_MISMATCH")
                    replay_status = "PASS_SAME_REDUCER_FRESH_CACHE_SUMMARY_AND_CANONICAL_EVENT_HASH"
                else:
                    if summary["rows_examined"] != 0 or not summary["status"].startswith("PARTIAL"):
                        raise QualificationBlocked("UNEXPECTED_MISSING_SENSOR_AUDIT_CACHE")
                    replay_status = "UNAVAILABLE_NO_CACHE_CREATED_BEFORE_PHYSICAL_BUDGET"
            except BaseException as error:
                pilot.write_json(output / "CASE_FAILURE.json", dict(case_alias=case["case"], stage=stage,
                                 error_class=type(error).__name__, read_ledger_present=(output / "read_ledger.json").is_file(),
                                 program_failure_stops_remaining_cases=True))
                raise
            result = dict(status=summary["status"], summary=summary, read_ledger=ledger,
                          sensor_cache_sha256=pilot.sha(output / "sensor_prefix.arrow") if (output / "sensor_prefix.arrow").is_file() else None,
                          events_sha256=pilot.sha(output / "events.jsonl"),
                          cache_replay_status=replay_status, replay_uses_same_numerical_reducer=True, source_role_only=True,
                          unit_conversion_applied=False, unique_capacity_pairing_selected=False,
                          original_EFC_recovered=False, model_samples_created=0, optimizer_updates=0)
            pilot.write_json(output / "RESULT.json", result)
            receipts[case["case"]] = dict(status=summary["status"], result_sha256=pilot.sha(output / "RESULT.json"),
                                          sensor_cache_sha256=result["sensor_cache_sha256"], events_sha256=result["events_sha256"],
                                          observed_source_blocks=summary["block_counts"].get("source", 0),
                                          closed_step_candidates=summary["candidate_closed_step_blocks"],
                                          closed_long_step_candidates=summary["closed_long_step_candidates"],
                                          observed_cycling_name_rows=summary["source_name_row_counts"].get("CYCLING_NON_RPT_NAME_CANDIDATE", 0),
                                          rpt_name_to_cycling_name_transitions=summary["rpt_name_to_cycling_name_transitions"])
            attempt["completed_cases"] += 1
            attempt["partial_or_uncertain_cases"] += int(summary["status"].startswith(("PARTIAL", "UNCERTAIN")))
            pilot.write_json(private / "ATTEMPT.json", attempt)
    except BaseException as error:
        attempt.update(status="PROGRAM_OR_IDENTITY_FAILURE_STOP_NO_RETRY", error_class=type(error).__name__)
        pilot.write_json(private / "ATTEMPT.json", attempt)
        raise
    attempt["status"] = "FIXED_SOURCE_COORDINATE_EVENT_AUDIT_FINISHED_NO_MODELLING"
    pilot.write_json(private / "ATTEMPT.json", attempt)
    result = dict(status=attempt["status"], identity=identity(), cases_completed=attempt["completed_cases"],
                  partial_or_uncertain_cases=attempt["partial_or_uncertain_cases"], cases=receipts,
                  sealed_values_read=0, new_RPT_file_values_read=0, life_values_decoded=0,
                  optimizer_updates=0, model_samples_created=0, data_contract_certified=False,
                  unique_capacity_or_DCR_events_certified=False, original_EFC_recovered=False,
                  original_pilot_modified_or_rerun=False)
    pilot.write_json(public / "COORDINATE_EVENT_RESULT.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--prepare", action="store_true")
    actions.add_argument("--run", action="store_true")
    parser.add_argument("--data-root", type=Path, default=pilot.schema.DEFAULT_DATA)
    parser.add_argument("--v1-root", type=Path, default=pilot.schema.DEFAULT_V1)
    args = parser.parse_args()
    try:
        result = prepare(args.data_root, args.v1_root) if args.prepare else run(args.data_root, args.v1_root)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except BaseException as error:
        print(json.dumps(dict(status="COORDINATE_EVENT_EXECUTION_STOPPED", error_class=type(error).__name__)))
        raise SystemExit(2)


if __name__ == "__main__":
    main()

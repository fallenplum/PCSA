"""One fixed-ten-case JSON/JSONL-only ID postprocess; no raw/Arrow/XLSX reader."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / ".cache/autonomous_research_20261020/farasis_contract"
PRIVATE = BASE / "cached_id_postprocess"
PUBLIC = ROOT / "report/autonomous_research_20261020/farasis_contract"
PROTOCOL = PUBLIC / "CACHED_ID_POSTPROCESS_PROTOCOL.md"
SELECTION_SHA = "ea85a2cf8e0b8e6d3c81c7e264637fa27f6f55b389184be176a8c2822cd2c342"
MANIFEST_SHA = "07c9487ead8632352a71e3e64bee5bc6a086364d9a9675edea57e6e46ad5e151"
COORD_READER_SHA = "31eb9c174ccadea6a70483befab3f780c2088f7946fded62ebf9e2d9bd44fb8c"
CASES = tuple(f"P{i:02}" for i in range(1, 11))
RATIO_LOW, RATIO_HIGH = 0.99, 1.01
INSIDE = {"INSIDE", "AT_START", "AT_END", "AT_BOTH"}


class PostprocessBlocked(RuntimeError):
    pass


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(path)


def line(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"


def identity():
    return dict(script_sha256=sha(__file__), protocol_sha256=sha(PROTOCOL),
                original_selection_sha256=SELECTION_SHA, original_manifest_sha256=MANIFEST_SHA,
                frozen_coordinate_reader_sha256=COORD_READER_SHA,
                descriptive_ratio_bounds=[RATIO_LOW, RATIO_HIGH])


def canonical(value):
    """Only exact numeric nonnegative integers and observed rpt+ASCII digits."""
    if value is None:
        return dict(original=value, canonical=None, rule="MISSING")
    if isinstance(value, bool):
        return dict(original=value, canonical=None, rule="REJECT_BOOL")
    if isinstance(value, int) and value >= 0:
        return dict(original=value, canonical=str(value), rule="EXACT_NUMERIC_INTEGER")
    if isinstance(value, float):
        if math.isfinite(value) and 0 <= value <= 2**53 and value.is_integer():
            return dict(original=value, canonical=str(int(value)), rule="EXACT_NUMERIC_INTEGER")
        return dict(original=None if not math.isfinite(value) else value, canonical=None, rule="REJECT_NONEXACT_NUMERIC")
    text = str(value).strip()
    if not text:
        return dict(original=value, canonical=None, rule="MISSING")
    match = re.fullmatch(r"rpt([0-9]+)", text, re.IGNORECASE)
    if match:
        return dict(original=value, canonical=str(int(match.group(1))), rule="EXACT_RPT_PREFIX_ASCII_INTEGER_V1")
    if re.fullmatch(r"[0-9]+(?:\.0+)?", text):
        return dict(original=value, canonical=str(int(Decimal(text))), rule="EXACT_NUMERIC_INTEGER_STRING")
    return dict(original=value, canonical=None, rule="UNSUPPORTED_FORMAT")


def moment(value):
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None


def relation(value, start, end):
    t, a, b = moment(value), moment(start), moment(end)
    if t is None or a is None or b is None:
        return "UNPARSED"
    if len({p.tzinfo is None for p in (t, a, b)}) != 1:
        return "INCOMPARABLE_TIMEZONES"
    if b < a:
        return "INVALID_BLOCK_INTERVAL"
    if a == t == b:
        return "AT_BOTH"
    if t == a:
        return "AT_START"
    if t == b:
        return "AT_END"
    if a < t < b:
        return "INSIDE"
    return "BEFORE" if t < a else "AFTER"


def finite(value):
    try:
        x = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return x if math.isfinite(x) else None


def ratio(raw, integral):
    a, b = finite(raw), finite(integral)
    return a / b if a is not None and b is not None and b > 0 else None


def within(value):
    return value is not None and RATIO_LOW <= value <= RATIO_HIGH


def contract():
    """Barrier plus metadata/opaque cache identity checks, not observation parsing."""
    manifest = BASE / "PRIVATE_AUDIT_MANIFEST.json"
    selection_path = BASE / "source_pilot/SELECTION.json"
    if sha(manifest) != MANIFEST_SHA or sha(selection_path) != SELECTION_SHA:
        raise PostprocessBlocked("ORIGINAL_MANIFEST_OR_SELECTION_CHANGED")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if tuple(c["case"] for c in selection["cases"]) != CASES:
        raise PostprocessBlocked("ORIGINAL_TEN_CASES_CHANGED")
    if any(c["record"]["mapping"]["audit_role"] != "source" for c in selection["cases"]):
        raise PostprocessBlocked("SEALED_OR_UNKNOWN_ROLE_REFUSED")
    old_path = PUBLIC / "SOURCE_PILOT_RESULT.json"
    coord_path = PUBLIC / "COORDINATE_EVENT_RESULT.json"
    if not coord_path.is_file():
        raise PostprocessBlocked("ALL_TEN_COORDINATE_RESULTS_BARRIER_NOT_REACHED")
    old = json.loads(old_path.read_text(encoding="utf-8"))
    coord = json.loads(coord_path.read_text(encoding="utf-8"))
    if coord.get("status") != "FIXED_SOURCE_COORDINATE_EVENT_AUDIT_FINISHED_NO_MODELLING" or coord.get("cases_completed") != 10 or set(coord["cases"]) != set(CASES):
        raise PostprocessBlocked("ALL_TEN_COORDINATE_RESULTS_BARRIER_NOT_REACHED")
    if coord["identity"]["reader_sha256"] != COORD_READER_SHA:
        raise PostprocessBlocked("UNRECOGNIZED_FROZEN_COORDINATE_READER")
    result = dict(identity=identity(), selection_sha256=SELECTION_SHA, manifest_sha256=MANIFEST_SHA,
                  old_result_sha256=sha(old_path), coordinate_result_sha256=sha(coord_path), cases=[])
    for case in selection["cases"]:
        name = case["case"]
        hashes = dict(old_RPT_cache_sha256=old["case_artifact_sha256"][name],
                      event_stream_sha256=coord["cases"][name]["events_sha256"],
                      coordinate_case_result_sha256=coord["cases"][name]["result_sha256"])
        paths = cache_paths(name)
        if any(sha(paths[key]) != expected for key, expected in hashes.items()):
            raise PostprocessBlocked("REGISTERED_CACHE_OR_RESULT_IDENTITY_CHANGED")
        result["cases"].append(dict(case=name, hashes=hashes, header=case["record"]["rpt"][0]["header_contract"]))
    return result


def cache_paths(case):
    if case not in CASES:
        raise PostprocessBlocked("CASE_OUTSIDE_FIXED_SOURCE_TEN")
    return dict(old_RPT_cache_sha256=BASE / f"source_pilot/{case}.json",
                event_stream_sha256=BASE / f"coordinate_events/{case}/events.jsonl",
                coordinate_case_result_sha256=BASE / f"coordinate_events/{case}/RESULT.json")


def prepare(private=PRIVATE, public=PUBLIC):
    private, public = Path(private), Path(public)
    if (private / "PREPARED.json").exists():
        raise PostprocessBlocked("POSTPROCESS_PREPARATION_ALREADY_FROZEN")
    frozen = contract()
    write(private / "PREPARED.json", frozen)
    result = dict(status="PREPARED_CACHE_IDENTITIES_ONLY_NO_PAIR_VALUES_COMPUTED", identity=frozen["identity"],
                  preparation_sha256=sha(private / "PREPARED.json"), source_cases=10,
                  raw_XLSX_Arrow_reads=0, fits=0)
    write(public / "CACHED_ID_POSTPROCESS_PREPARATION.json", result)
    return result


def table_rows(path, header):
    old = json.loads(Path(path).read_text(encoding="utf-8"))
    result = []
    identifier = header["identifier_header_original"]
    capacity = header["capacity_header_original"]
    for index, row in enumerate(old["RPT_rows"]):
        values = row["raw_allowed_values"]
        if len([key for key in values if key.strip().casefold() in ("rpt", "rpt number")]) != 1:
            raise PostprocessBlocked("AMBIGUOUS_CACHED_IDENTIFIER_FIELD")
        result.append(dict(table_record_index=index, worksheet_row=row["worksheet_row"],
                           identifier=canonical(values.get(identifier)), capacity_field=capacity,
                           capacity_raw=values.get(capacity), capacity_timestamp=row["timestamp"],
                           capacity_timestamp_raw=values.get(header["timestamp_header_original"]),
                           DCR_timestamp_raw=values.get("time_stamp_dcr"),
                           DCR_timestamp=values.get("time_stamp_dcr") if moment(values.get("time_stamp_dcr")) else None))
    duplicates = Counter(r["identifier"]["canonical"] for r in result if r["identifier"]["canonical"] is not None)
    for row in result:
        row["canonical_table_record_count"] = duplicates.get(row["identifier"]["canonical"], 0)
    return result


def process_case(old_path, events_path, header, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = table_rows(old_path, header)
    counts = Counter(table_records=len(rows), unsupported_table_identifiers=sum(r["identifier"]["canonical"] is None for r in rows),
                     table_records_with_repeated_canonical=sum(r["canonical_table_record_count"] > 1 for r in rows))
    per_row = {r["table_record_index"]: Counter() for r in rows}
    eligible_rows, eligible_steps = set(), set()
    positive_rows, negative_rows = set(), set()
    positive_steps, negative_steps = set(), set()
    with Path(events_path).open(encoding="utf-8") as events, (output / "ALL_CANDIDATE_PAIRS.jsonl").open("w", encoding="utf-8", newline="\n") as pairs:
        for event_index, text in enumerate(events):
            block = json.loads(text)
            if block["kind"] not in ("source", "step"):
                continue
            counts[block["kind"] + "_blocks_examined"] += 1
            originals = [canonical(v) for v in block["rpt_identifiers"]]
            available = {x["canonical"] for x in originals if x["canonical"] is not None}
            for row in rows:
                id_ok = row["identifier"]["canonical"] is not None and row["identifier"]["canonical"] in available
                temporal = relation(row["capacity_timestamp"], block["time_first"], block["time_last"])
                inside = temporal in INSIDE
                if not id_ok and not inside:
                    continue
                reason = "CANONICAL_ID_AND_CAPACITY_TIME_SUPPORTED" if id_ok and inside else "CANONICAL_ID_ONLY_TIME_OUTSIDE_OR_UNPARSED" if id_ok else "TIME_CONTAINMENT_ONLY_ID_MISSING_OR_CONFLICTING"
                eligible = bool(id_ok and inside and block["kind"] == "step" and block["candidate_observed_block_closed"]
                                and block["long_voltage_change_bucket"] and block["net_voltage_change"] is not None and block["net_voltage_change"] < 0)
                positive = ratio(row["capacity_raw"], block["positive_Ah"]) if block["kind"] == "step" else None
                negative = ratio(row["capacity_raw"], block["negative_Ah"]) if block["kind"] == "step" else None
                pair = dict(table_record_index=row["table_record_index"], worksheet_row=row["worksheet_row"],
                            original_table_identifier=row["identifier"], original_sensor_identifiers=originals,
                            canonical_id_supported=id_ok, canonical_table_record_count=row["canonical_table_record_count"],
                            event_stream_line_index=event_index, block_kind=block["kind"], original_block_key=block["key"],
                            first_row=block["first_row"], last_row=block["last_row"], reason=reason,
                            capacity_field=row["capacity_field"], capacity_raw=row["capacity_raw"],
                            capacity_timestamp=row["capacity_timestamp"], capacity_timestamp_relation=temporal,
                            DCR_timestamp_raw=row["DCR_timestamp_raw"],
                            DCR_timestamp_relation=relation(row["DCR_timestamp"], block["time_first"], block["time_last"]),
                            observed_block_candidate_closed=block["candidate_observed_block_closed"],
                            long_bucket=block["long_voltage_change_bucket"], net_voltage_change=block["net_voltage_change"],
                            closed_long_step_voltage_down_ID_and_time_support=eligible,
                            positive_Ah=block["positive_Ah"], negative_Ah=block["negative_Ah"],
                            raw_capacity_over_positive_Ah=positive, raw_capacity_over_negative_Ah=negative,
                            positive_ratio_in_1_percent=within(positive), negative_ratio_in_1_percent=within(negative),
                            ratio_is_quality_mask_or_unit_certificate=False, unique_pair_selected=False,
                            complete_test_or_online_publication_certified=False)
                pairs.write(line(pair))
                counts[reason + "_" + block["kind"]] += 1
                per_row[row["table_record_index"]][reason + "_" + block["kind"]] += 1
                if eligible:
                    counts["eligible_closed_long_voltage_down_step_pairs"] += 1
                    eligible_rows.add(row["table_record_index"]); eligible_steps.add(event_index)
                    if within(positive):
                        counts["positive_ratio_1_percent_eligible_pairs"] += 1
                        positive_rows.add(row["table_record_index"]); positive_steps.add(event_index)
                    if within(negative):
                        counts["negative_ratio_1_percent_eligible_pairs"] += 1
                        negative_rows.add(row["table_record_index"]); negative_steps.add(event_index)
    with (output / "ALL_TABLE_RECORDS.jsonl").open("w", encoding="utf-8", newline="\n") as records:
        for row in rows:
            support = per_row[row["table_record_index"]]
            row["candidate_counts"] = dict(support)
            row["unique_event_certified"] = False
            if not support: counts["table_records_without_any_candidate"] += 1
            if sum(support.values()) > 1: counts["table_records_with_multiple_candidate_blocks"] += 1
            records.write(line(row))
    counts.update(eligible_unique_table_records=len(eligible_rows), eligible_unique_steps=len(eligible_steps),
                  positive_ratio_1_percent_unique_records=len(positive_rows), negative_ratio_1_percent_unique_records=len(negative_rows),
                  positive_ratio_1_percent_unique_steps=len(positive_steps), negative_ratio_1_percent_unique_steps=len(negative_steps))
    return dict(counts= dict(counts), pairs_sha256=sha(output / "ALL_CANDIDATE_PAIRS.jsonl"),
                table_records_sha256=sha(output / "ALL_TABLE_RECORDS.jsonl"),
                descriptive_ratio_bounds=[RATIO_LOW, RATIO_HIGH], ratio_is_filter_or_unit_certificate=False,
                fits=0, raw_XLSX_Arrow_reads=0)


def run(private=PRIVATE, public=PUBLIC):
    private, public = Path(private), Path(public)
    if (private / "CLAIM.json").exists():
        raise PostprocessBlocked("SINGLE_CACHE_POSTPROCESS_ATTEMPT_NO_RETRY")
    receipt = json.loads((public / "CACHED_ID_POSTPROCESS_PREPARATION.json").read_text(encoding="utf-8"))
    if receipt["identity"] != identity() or sha(private / "PREPARED.json") != receipt["preparation_sha256"]:
        raise PostprocessBlocked("PREPARED_CODE_PROTOCOL_OR_MANIFEST_CHANGED")
    frozen = json.loads((private / "PREPARED.json").read_text(encoding="utf-8"))
    if frozen != contract():
        raise PostprocessBlocked("FROZEN_TEN_CACHE_INPUTS_CHANGED")
    with (private / "CLAIM.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(identity=identity(), single_attempt=True), stream)
    attempt = dict(status="RUNNING_CACHE_ONLY", cases_completed=0)
    write(private / "ATTEMPT.json", attempt)
    results = {}
    try:
        for case in frozen["cases"]:
            name = case["case"]
            try:
                paths = cache_paths(name)
                result = process_case(paths["old_RPT_cache_sha256"], paths["event_stream_sha256"], case["header"], private / name)
                write(private / name / "RESULT.json", result)
            except BaseException as error:
                write(private / name / "FAILURE.json", dict(case_alias=name, error_class=type(error).__name__, automatic_retry=False))
                raise
            results[name] = dict(**result, result_sha256=sha(private / name / "RESULT.json"))
            attempt["cases_completed"] += 1
            write(private / "ATTEMPT.json", attempt)
    except BaseException as error:
        attempt.update(status="CACHE_POSTPROCESS_FAILED_NO_RETRY", error_class=type(error).__name__)
        write(private / "ATTEMPT.json", attempt)
        raise
    attempt["status"] = "FIXED_TEN_CACHE_POSTPROCESS_COMPLETE"
    write(private / "ATTEMPT.json", attempt)
    result = dict(status=attempt["status"], identity=identity(), cases_completed=attempt["cases_completed"], cases=results,
                  raw_XLSX_Arrow_reads=0, fits=0, scaler_fits=0, model_samples_created=0,
                  existing_reader_or_result_modified=False, unique_pairs_or_units_or_test_completion_certified=False)
    write(public / "CACHED_ID_POSTPROCESS_RESULT.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--run", action="store_true")
    args = parser.parse_args()
    try:
        result = prepare() if args.prepare else run()
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except BaseException as error:
        print(json.dumps(dict(status="CACHE_POSTPROCESS_STOPPED", error_class=type(error).__name__)))
        raise SystemExit(2)


if __name__ == "__main__":
    main()

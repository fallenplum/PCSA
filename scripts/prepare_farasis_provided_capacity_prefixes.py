"""Fixed 32-source provided-capacity products: prepare/run-next, no training/Git.

No observation decoding on import or prepare (opaque identity hashes allowed).
Predictor inputs, future targets and
provenance are separate. A post-cutoff record is boundary evidence only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import audit_farasis_source_prefix_pilot as pilot
from scripts import postprocess_farasis_cached_event_ids as ids

PRIVATE = ROOT / ".cache/autonomous_research_20261020/farasis_contract/provided_capacity_prefixes"
PUBLIC = ROOT / "report/autonomous_research_20261020/farasis_contract"
PROTOCOL = PUBLIC / "PROVIDED_CAPACITY_PREFIX_PROTOCOL.md"
ACCEPTANCE = PUBLIC / "PROVIDED_CAPACITY_PREFIX_ACCEPTANCE.json"
TESTS = ROOT / "tests/test_farasis_provided_capacity_prefixes.py"
MAX_ROWS = 2**21
BATCH_ROWS = 8192
BYTE_LIMIT = 512 * 1024 * 1024
FOLD_SALT = "PCSA_FARASIS_PROVIDED_CAPACITY_GROUP_OOF_V1_20261021|"
REQUIRED_FREE_BYTES = 32 * 1024**3  # audit and numeric RAW-candidate caches, no cleanup
EXPECTED_HELPER_SHA = "cbdd830104a9bccbf9364652acf422332f87b5bd99567ef0f35aa7654b73f57b"
EXPECTED_ID_SHA = "e8785e35b40dcea37fadf4795b68f5268ff69c8397092b46c8c233d66edceac2"


class PrefixBlocked(RuntimeError):
    pass


def identity():
    return dict(builder_sha256=pilot.sha(__file__), protocol_sha256=pilot.sha(PROTOCOL),
                artificial_tests_sha256=pilot.sha(TESTS),artificial_acceptance_sha256=pilot.sha(ACCEPTANCE),
                manifest_sha256=pilot.EXPECTED_MANIFEST, RPT_helper_sha256=EXPECTED_HELPER_SHA,
                identifier_helper_sha256=EXPECTED_ID_SHA)


def cohort(manifest):
    rows = [record for record in manifest["cells"].values()
            if record["mapping"]["audit_role"] == "source"
            and record["rpt"][0]["header_contract"]["capacity_header_original"] == "discharge_cap"]
    rows.sort(key=lambda r: int(r["mapping"]["cell"]))
    groups = {r["mapping"]["group"] for r in rows}
    if len(rows) != 32 or len(groups) != 18:
        raise PrefixBlocked("FIXED_32_SOURCE_18_GROUP_COHORT_NOT_ESTABLISHED")
    ordered = sorted(groups, key=lambda g: hashlib.sha256((FOLD_SALT + g).encode()).hexdigest())
    folds = {group: index % 4 for index, group in enumerate(ordered)}
    result = []
    for index, record in enumerate(rows):
        if len(record["updated"]) > 1:
            raise PrefixBlocked("MULTIPLE_OFFICIAL_UPDATED_FILES_NO_CHOICE")
        selected = record["updated"][0] if record["updated"] else record["parquet"][0]
        result.append(dict(unit=f"F{index+1:02}", record=record, sensor=selected,
                           official_updated_selected=bool(record["updated"]), fold=folds[record["mapping"]["group"]]))
    return result


def assert_selected(unit):
    record = unit["record"]
    pilot.require_source(record)
    if record["rpt"][0]["header_contract"]["capacity_header_original"] != "discharge_cap":
        raise PrefixBlocked("NON_SELECTED_SOURCE_FIELD_NUMERICAL_ACCESS_REFUSED")
    expected = record["updated"][0] if record["updated"] else record["parquet"][0]
    if expected != unit["sensor"]:
        raise PrefixBlocked("MANDATORY_OFFICIAL_VERSION_CHANGED")


def check_helpers():
    if pilot.sha(pilot.__file__) != EXPECTED_HELPER_SHA or pilot.sha(ids.__file__) != EXPECTED_ID_SHA:
        raise PrefixBlocked("FROZEN_HELPER_CHANGED")


def prepare(data_root, *, private=PRIVATE, public=PUBLIC):
    private, public = Path(private), Path(public)
    if (private / "LOCK.json").exists():
        raise PrefixBlocked("PROVIDED_PREFIX_LOCK_ALREADY_FROZEN")
    check_helpers()
    acceptance=json.loads(ACCEPTANCE.read_text(encoding='utf8'))
    expected={str(Path(p).relative_to(ROOT)).replace('\\','/'):pilot.sha(p) for p in (Path(__file__),TESTS,PROTOCOL)}
    if acceptance.get('acceptance_pass') is not True or acceptance.get('source_sha256')!=expected:
        raise PrefixBlocked('ARTIFICIAL_PREFLIGHT_IDENTITY_NOT_CONFIRMED')
    units = cohort(pilot.load_manifest())
    for unit in units:
        assert_selected(unit)
        for file in (unit["sensor"], unit["record"]["rpt"][0]):
            path = pilot.safe_file(data_root, file["path"])
            if path.stat().st_size != file["bytes"] or pilot.sha(path) != file["sha256"]:
                raise PrefixBlocked("SELECTED_SOURCE_FILE_IDENTITY_CHANGED")
    free = shutil.disk_usage(ROOT).free
    if free < REQUIRED_FREE_BYTES:
        raise PrefixBlocked("INSUFFICIENT_CACHE_SPACE_NO_AUTOMATIC_CLEANUP")
    lock = dict(identity=identity(), units=units, max_rows_per_unit=MAX_ROWS,
                physical_and_returned_Arrow_byte_limit_per_unit=BYTE_LIMIT,
                batch_rows=BATCH_ROWS, fold_salt=FOLD_SALT, fold_count=4,
                free_bytes_at_prepare=free, conservative_cache_reserve_bytes=REQUIRED_FREE_BYTES)
    pilot.write_json(private / "LOCK.json", lock)
    public_lock = dict(identity=lock["identity"], private_lock_sha256=pilot.sha(private / "LOCK.json"),
                       units=[dict(unit=u["unit"], fold=u["fold"], official_updated_selected=u["official_updated_selected"]) for u in units],
                       source_cells=32, source_groups=18, max_rows_per_unit=MAX_ROWS,
                       physical_and_returned_Arrow_byte_limit_per_unit=BYTE_LIMIT,
                       free_bytes_at_prepare=free, conservative_cache_reserve_bytes=REQUIRED_FREE_BYTES,
                       new_observation_values_read=0, training_fits=0, scalers_fitted=0)
    pilot.write_json(public / "PROVIDED_CAPACITY_PREFIX_LOCK.json", public_lock)
    return public_lock


def timestamp(value):
    text = pilot.time_value(value)
    return datetime.fromisoformat(text) if text is not None else None


def delta(a, b):
    if a is None or b is None or (a.tzinfo is None) != (b.tzinfo is None):
        return None
    return (b - a).total_seconds()


def missing_rpt(value):
    return value is None or isinstance(value, float) and math.isnan(value)


def safe_rpt(value):
    if missing_rpt(value):
        return None
    result = ids.canonical(value)
    if result["canonical"] is None:
        raise PrefixBlocked("UNSUPPORTED_NONMISSING_SENSOR_RPT_IDENTIFIER")
    return result["canonical"]


def provided_rows(rows, header):
    result = []
    for index, row in enumerate(rows):
        v = row["raw_allowed_values"]
        label = ids.canonical(v.get(header["identifier_header_original"]))
        capacity = pilot._finite(v.get(header["capacity_header_original"]))
        result.append(dict(index=index, worksheet_row=row["worksheet_row"], identifier=label,
                           timestamp=row["timestamp"], capacity=capacity,
                           capacity_valid=capacity is not None and capacity > 0,
                           capacity_raw=v.get(header["capacity_header_original"])))
    return result


class PrefixState:
    """Pure logical-prefix state. Future target values never enter inputs()."""
    def __init__(self, rows, nominal):
        self.rows, self.nominal = rows, nominal
        self.table = {}
        for row in rows:
            key = row["identifier"]["canonical"]
            if key is not None:
                self.table.setdefault(key, []).append(row)
        initial = self.table.get("0", [])
        self.status = "READING"
        if len(initial) != 1:
            self.status = "UNCONSTRUCTIBLE_INITIAL_RPT_ZERO_NOT_UNIQUE"
        elif timestamp(initial[0]["timestamp"]) is None:
            self.status = "UNCONSTRUCTIBLE_INITIAL_TABLE_TIME"
        self.reference = self.cutoff = self.first = self.previous = None
        self.episode = None
        self.closed_ids = set()
        self.history, self.events = [], []
        self.rows_examined = self.prefix_rows = self.raw_rows = 0
        self.raw_valid_counts = dict(current=0, voltage=0, temperature=0)
        self.exposure_Ah = self.covered_seconds = self.unintegrated_seconds = 0.
        self.boundary = None

    def _close_episode(self, boundary):
        episode = self.episode
        if episode is None:
            return
        key = episode["rpt"]
        all_matches = self.table.get(key, [])
        start, end = timestamp(episode["time_first"]), timestamp(episode["time_last"])
        matches = [row for row in all_matches
                   if delta(start,timestamp(row["timestamp"])) is not None
                   and delta(timestamp(row["timestamp"]),end) is not None
                   and delta(start,timestamp(row["timestamp"])) >= 0
                   and delta(timestamp(row["timestamp"]),end) >= 0]
        event = dict(**episode, right_boundary_time=boundary.isoformat(),
                     left_truncated=episode["first_row"] == 0,
                     table_record_count=len(matches), online_completion_certified=False)
        if len(matches) != 1:
            event["status"] = "CONFLICT_NONUNIQUE_OR_MISSING_PROVIDED_ID"
            if len(matches)>1:
                self.status = "UNCONSTRUCTIBLE_DUPLICATE_PREFIX_TABLE_RECORDS"
            elif key=="0" and self.reference is None:
                self.status = "UNCONSTRUCTIBLE_INITIAL_TABLE_TIME_OUTSIDE_EPISODE"
        else:
            row = matches[0]
            t = timestamp(row["timestamp"])
            a, b = delta(start,t), delta(t,end)
            if a is None or b is None or a < 0 or b < 0:
                event["status"] = "UNCERTAIN_TABLE_TIME_OUTSIDE_SAME_RPT_EPISODE"
                if key == "0" and self.reference is None:
                    self.status = "UNCONSTRUCTIBLE_INITIAL_TABLE_TIME_OUTSIDE_EPISODE"
            else:
                available = boundary if boundary >= t else t
                event.update(status="OFFLINE_PROVIDED_PRODUCT_AVAILABLE_ASSUMPTION", available_time=available.isoformat(),
                             worksheet_row=row["worksheet_row"], table_record_index=row["index"])
                if key == "0" and self.reference is None:
                    self.reference, self.cutoff = available, available + timedelta(days=7)
                self.history.append(dict(available=available, record_time=t, row=row))
        self.events.append(event)
        self.closed_ids.add(key)
        self.episode = None

    def feed(self, raw):
        """Return (continue, cache_this_row, numeric_RAW_row_or_None)."""
        if self.status != "READING":
            return False, False, None
        self.rows_examined += 1
        t = timestamp(raw.get("time_stamp"))
        if t is None:
            self.status = "UNCONSTRUCTIBLE_SENSOR_TIME"
            return False, False, None
        if self.cutoff is not None:
            h = delta(self.cutoff, t)
            if h is None:
                self.status = "UNCONSTRUCTIBLE_MIXED_TIMEZONES"
                return False, False, None
            if h > 0:
                self.boundary = dict(time=t.isoformat(), sensor_row=self.rows_examined - 1,
                                     used_for_inputs_or_episode_closure=False)
                self.status = "BUILT_PREFIX" if self.raw_rows else "BUILT_PREFIX_NO_RAW"
                return False, False, None
        if self.previous is not None:
            dt = delta(self.previous["time"],t)
            if dt is None or dt <= 0:
                self.status = "UNCONSTRUCTIBLE_NONPOSITIVE_OR_INCOMPARABLE_TIME"
                return False, False, None
        try:
            rpt = safe_rpt(raw.get("rpt"))
        except PrefixBlocked:
            self.status = "UNCONSTRUCTIBLE_SENSOR_RPT_FORMAT"
            return False, False, None
        if self.episode is not None and self.episode["rpt"] != rpt:
            self._close_episode(t)
            if self.status != "READING":
                return False, False, None
        if rpt is not None and self.episode is None:
            if rpt in self.closed_ids:
                self.status = "UNCONSTRUCTIBLE_REVISITED_RPT_EPISODE"
                return False, False, None
            self.episode = dict(rpt=rpt, first_row=self.prefix_rows, last_row=self.prefix_rows,
                                time_first=t.isoformat(), time_last=t.isoformat())
        elif self.episode is not None:
            self.episode.update(last_row=self.prefix_rows,time_last=t.isoformat())
        I, V, T = (pilot._finite(raw.get(name)) for name in ("current (A)","voltage (V)","temp"))
        source = raw.get("source")
        if self.previous is not None:
            dt = delta(self.previous["time"],t)
            if dt <= 60 and self.previous["source"] is not None and source == self.previous["source"] and I is not None and self.previous["current"] is not None:
                self.exposure_Ah += (abs(I)+abs(self.previous["current"]))*dt/7200
                self.covered_seconds += dt
            else:
                self.unintegrated_seconds += dt
        self.first = self.first or t
        self.previous = dict(time=t,source=source,current=I)
        self.prefix_rows += 1
        candidate = None
        if self.reference is not None and delta(self.reference,t) >= 0 and rpt is None:
            self.raw_rows += 1
            for key,value in (("current",I),("voltage",V),("temperature",T)):
                self.raw_valid_counts[key] += int(value is not None)
            candidate = dict(offset_from_reference_seconds=delta(self.reference,t),
                             offset_to_cutoff_seconds=delta(self.cutoff,t), current_A=I,voltage_V=V,temperature_C=T,
                             current_valid=I is not None,voltage_valid=V is not None,temperature_valid=T is not None)
        return True, True, candidate

    def stop(self, reason):
        if self.status == "READING":
            self.status = reason

    def inputs(self):
        history = []
        if self.cutoff is not None:
            for item in self.history:
                if delta(item["available"], self.cutoff) >= 0:
                    row = item["row"]
                    history.append(dict(available_offset_to_cutoff_seconds=delta(self.cutoff,item["available"]),
                                        record_offset_from_reference_seconds=delta(self.reference,item["record_time"]),
                                        capacity_over_nominal=row["capacity"]/self.nominal if row["capacity_valid"] else None,
                                        capacity_valid=row["capacity_valid"]))
        valid = [h for h in history if h["capacity_valid"]]
        measurement_age = -valid[-1]["record_offset_from_reference_seconds"]+604800 if valid else None
        availability_age = -valid[-1]["available_offset_to_cutoff_seconds"] if valid else None
        return dict(constructible=self.status.startswith("BUILT"), nominal_capacity_Ah=self.nominal,
                    cutoff_offset_from_reference_seconds=604800 if self.reference is not None else None,
                    capacity_history=history, latest_capacity_age_seconds=availability_age,
                    latest_capacity_availability_age_seconds=availability_age,
                    latest_capacity_measurement_age_seconds=measurement_age,
                    observed_age_seconds=delta(self.first,self.cutoff) if self.cutoff else None,
                    observed_tail_to_cutoff_seconds=delta(self.previous['time'],self.cutoff) if self.previous and self.cutoff else None,
                    observed_absolute_charge_exposure=self.exposure_Ah/self.nominal,
                    integrated_coverage_seconds=self.covered_seconds,unintegrated_observed_seconds=self.unintegrated_seconds,
                    RAW_rpt_missing_rows=self.raw_rows,RAW_valid_counts=self.raw_valid_counts,
                    RAW_support_mask=self.raw_rows>0, predictor_contains_identifiers_or_future_targets=False)

    def targets(self):
        targets = []
        for row in self.rows:
            t = timestamp(row["timestamp"])
            dt = delta(self.cutoff,t)
            unique = row["identifier"]["canonical"] is not None and len(self.table.get(row["identifier"]["canonical"],[])) == 1
            h = dt/86400 if dt is not None else None
            targets.append(dict(**row,relative_calendar_day=h,unique_ID=unique,
                                query_support=bool(h is not None and 0<=h<=365 and unique and row["capacity_valid"]),
                                capacity_over_nominal=row["capacity"]/self.nominal if row["capacity_valid"] else None))
        return dict(calendar_query_days=list(range(366)),provided_records=targets,
                    repeated_identifier_counts={key:len(rows) for key,rows in self.table.items() if len(rows)>1},
                    future_values_are_not_predictor_inputs=True)


def stream_unit(unit,data_root,output,table):
    assert_selected(unit)
    import pyarrow as pa
    import pyarrow.parquet as pq
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    file=unit["sensor"];path=pilot.safe_file(data_root,file["path"])
    if pilot.sha(path)!=file["sha256"]:raise PrefixBlocked("SOURCE_SENSOR_CHANGED")
    nominal=pilot.schema.NOMINAL_AH_REFERENCE[unit["record"]["mapping"]["cell_type"]]
    state=PrefixState(table,nominal)
    ledger=dict(rows_returned_Arrow=0,Arrow_payload_bytes=0,rows_cached_prefix=0,rows_examined_including_boundary=0)
    tracker=pilot.BoundedReader(path,budget=BYTE_LIMIT)
    raw_schema=pa.schema([(k,pa.float64()) for k in ("offset_from_reference_seconds","offset_to_cutoff_seconds","current_A","voltage_V","temperature_C")]+[(k,pa.bool_()) for k in ("current_valid","voltage_valid","temperature_valid")])
    try:
        parquet=pq.ParquetFile(tracker)
        schema=pa.schema([parquet.schema_arrow.field(k) for k in pilot.SENSOR_COLUMNS])
        with pa.OSFile(str(output/'audit_sensor_prefix.arrow'),'wb') as p_sink,pa.OSFile(str(output/'RAW_rpt_missing_observations.arrow'),'wb') as r_sink:
            with pa.ipc.new_file(p_sink,schema) as p_writer,pa.ipc.new_file(r_sink,raw_schema) as r_writer:
                if state.status=='READING':
                    batches=parquet.iter_batches(batch_size=BATCH_ROWS,columns=list(pilot.SENSOR_COLUMNS),use_threads=False)
                    for _ in range(MAX_ROWS//BATCH_ROWS):
                        try:batch=next(batches)
                        except StopIteration:
                            state.stop('PARTIAL_FILE_ENDED_BEFORE_CUTOFF_BOUNDARY');break
                        ledger['rows_returned_Arrow']+=batch.num_rows;ledger['Arrow_payload_bytes']+=batch.nbytes
                        if ledger['Arrow_payload_bytes']>BYTE_LIMIT:
                            state.stop('PARTIAL_ARROW_PAYLOAD_BUDGET');break
                        used=0;raw_candidates=[];keep=True
                        for i in range(batch.num_rows):
                            row={name:batch.column(j)[i].as_py() for j,name in enumerate(pilot.SENSOR_COLUMNS)}
                            keep,cache,candidate=state.feed(row)
                            used+=int(cache)
                            if candidate is not None:raw_candidates.append(candidate)
                            if not keep:break
                        if used:p_writer.write_batch(batch.slice(0,used));ledger['rows_cached_prefix']+=used
                        if raw_candidates:r_writer.write_batch(pa.RecordBatch.from_pylist(raw_candidates,schema=raw_schema))
                        if not keep:break
                    state.stop('PARTIAL_FIXED_ROW_BUDGET')
    except BaseException as error:
        if 'SENSOR_PHYSICAL_BYTE_BUDGET' in str(error):state.stop('PARTIAL_PHYSICAL_BYTE_BUDGET')
        else:raise
    finally:
        ledger.update(rows_examined_including_boundary=state.rows_examined,physical_bytes_read=tracker.bytes_read,physical_read_ranges=tracker.ranges)
        pilot.write_json(output/'READ_LEDGER.json',ledger);tracker.close()
    return state,ledger


def replay_saved_prefix(output,table,nominal,boundary,status):
    """Fresh saved-prefix entry point, same state machine, no new raw read."""
    import pyarrow as pa
    state=PrefixState(table,nominal)
    path=Path(output)/'audit_sensor_prefix.arrow'
    if not path.exists():
        if state.status=='READING':state.stop(status)
        return state
    raw_path=Path(output)/'RAW_rpt_missing_observations.arrow'
    def raw_candidates():
        if not raw_path.exists():return
        with pa.memory_map(str(raw_path),'r') as raw_stream:
            file=pa.ipc.open_file(raw_stream)
            for b in range(file.num_record_batches):
                batch=file.get_batch(b)
                for i in range(batch.num_rows):
                    yield {name:batch.column(j)[i].as_py() for j,name in enumerate(batch.schema.names)}
    saved_raw=iter(raw_candidates())
    with pa.memory_map(str(path),'r') as stream:
        reader=pa.ipc.open_file(stream)
        for b in range(reader.num_record_batches):
            batch=reader.get_batch(b)
            for i in range(batch.num_rows):
                raw={name:batch.column(j)[i].as_py() for j,name in enumerate(pilot.SENSOR_COLUMNS)}
                keep,cache,candidate=state.feed(raw)
                if not keep or not cache:raise PrefixBlocked('SAVED_PREFIX_CONTAINS_NONINPUT_STOP_ROW')
                if candidate is not None and next(saved_raw,None)!=candidate:raise PrefixBlocked('NUMERIC_RAW_CACHE_REPLAY_MISMATCH')
    if next(saved_raw,None) is not None:raise PrefixBlocked('EXTRA_NONPREFIX_NUMERIC_RAW_ROWS')
    if boundary is not None:
        keep,cache,_=state.feed(dict(time_stamp=boundary['time']))
        if keep or cache:raise PrefixBlocked('SAVED_BOUNDARY_WAS_NOT_STRICTLY_AFTER_CUTOFF')
    state.stop(status)
    return state


def public_receipt(receipt,directory):
    return dict(unit=receipt['unit'],fold=receipt['fold'],status=receipt['status'],constructible=receipt['constructible'],
                RAW_support=receipt['RAW_support'],valid_future_records=receipt['valid_future_records'],
                valid_future_distinct_times=receipt['valid_future_distinct_times'],
                valid_available_history_count=receipt['valid_available_history_count'],
                private_done_sha256=pilot.sha(directory/'DONE.json'),artifact_sha256=receipt['artifacts'],fits=0,scalers=0,
                root_publish_required_before_next_unit=True)


def completion(lock,private,public):
    eligible=[]
    for unit in lock['units']:
        result=json.loads((private/unit['unit']/'DONE.json').read_text(encoding='utf8'))
        if result['constructible'] and result['valid_available_history_count']>=1 and result['valid_future_distinct_times']>=2:
            eligible.append(unit)
    groups={u['record']['mapping']['group'] for u in eligible}
    fold_counts={str(i):sum(u['fold']==i for u in eligible) for i in range(4)}
    passed=len(eligible)>=24 and len(groups)>=12 and all(fold_counts.values())
    result=dict(status='PASS_SUPPORT_ONLY_NO_TRAINING_AUTHORIZATION' if passed else 'STOP_INSUFFICIENT_FIXED_SOURCE_SUPPORT',
                units_finished=32,eligible_cells=len(eligible),eligible_groups=len(groups),eligible_cells_by_fixed_fold=fold_counts,
                requires_constructible_one_valid_history_and_two_distinct_strict_future_times=True,
                support_gate_pass=passed,training_fits=0,scalers_fitted=0,window_or_cohort_changed=False)
    pilot.write_json(public/'PROVIDED_CAPACITY_PREFIX_COMPLETION.json',result)
    return result


def run_next(data_root,*,private=PRIVATE,public=PUBLIC):
    private,public=Path(private),Path(public)
    if (private/'HALT.json').exists():raise PrefixBlocked('PREVIOUS_IMPLEMENTATION_FAILURE_NO_RETRY')
    public_lock=json.loads((public/'PROVIDED_CAPACITY_PREFIX_LOCK.json').read_text(encoding='utf8'))
    if identity()!=public_lock['identity'] or pilot.sha(private/'LOCK.json')!=public_lock['private_lock_sha256']:
        raise PrefixBlocked('LOCK_CODE_OR_PROTOCOL_CHANGED')
    lock=json.loads((private/'LOCK.json').read_text(encoding='utf8'));check_helpers()
    unit=None
    for candidate in lock['units']:
        directory=private/candidate['unit'];done=directory/'DONE.json'
        if done.exists():
            receipt=json.loads(done.read_text(encoding='utf8'))
            if any(pilot.sha(directory/name)!=value for name,value in receipt['artifacts'].items()):raise PrefixBlocked('COMPLETED_UNIT_ARTIFACT_CHANGED')
            progress=public/'provided_capacity_prefix_units'/f"{candidate['unit']}.json"
            expected=public_receipt(receipt,directory)
            if not progress.exists():
                pilot.write_json(progress,expected)
                return dict(**expected,recovered_public_receipt_without_source_reread=True)
            if json.loads(progress.read_text(encoding='utf8'))!=expected:raise PrefixBlocked('PUBLIC_UNIT_RECEIPT_CHANGED')
            continue
        if (directory/'CLAIM.json').exists():raise PrefixBlocked('UNIT_PREVIOUSLY_ATTEMPTED_NO_RETRY')
        unit=candidate;break
    if unit is None:return completion(lock,private,public)
    output=private/unit['unit'];output.mkdir(parents=True,exist_ok=True)
    assert_selected(unit)
    for file in (unit['sensor'],unit['record']['rpt'][0]):
        if pilot.sha(pilot.safe_file(data_root,file['path']))!=file['sha256']:raise PrefixBlocked('SELECTED_UNIT_FILE_CHANGED')
    with (output/'CLAIM.json').open('x',encoding='utf8') as claim:json.dump(dict(identity=identity(),unit=unit['unit']),claim)
    read_ledger={};stage='RPT_READ'
    try:
        table_complete=True
        try:
            rpt,table_ledger=pilot.read_rpt(unit['record'],data_root,read_ledger=read_ledger)
        except pilot.PilotBlocked as error:
            allowed={'RPT_ROW_BUDGET_EXCEEDED_NO_EXPANSION','RPT_XML_BYTE_BUDGET_EXCEEDED_NO_EXPANSION'}
            if str(error) not in allowed:raise
            table_complete=False;table=[];table_ledger=read_ledger
            nominal=pilot.schema.NOMINAL_AH_REFERENCE[unit['record']['mapping']['cell_type']]
            state=PrefixState([],nominal);state.status='PARTIAL_'+str(error)
            ledger=dict(rows_returned_Arrow=0,Arrow_payload_bytes=0,rows_cached_prefix=0,
                        rows_examined_including_boundary=0,physical_bytes_read=0,physical_read_ranges=[],
                        sensor_not_opened_due_to_RPT_budget=True)
            pilot.write_json(output/'READ_LEDGER.json',ledger)
        else:
            table=provided_rows(rpt,unit['record']['rpt'][0]['header_contract'])
            stage='SENSOR_PREFIX_READ'
            state,ledger=stream_unit(unit,data_root,output,table)
        replay_status='NOT_APPLICABLE_UNCONSTRUCTIBLE_INPUT'
        if state.status.startswith(('BUILT','PARTIAL')):
            if (output/'audit_sensor_prefix.arrow').exists():
                stage='SAVED_PREFIX_REPLAY'
                replay=replay_saved_prefix(output,table,state.nominal,state.boundary,state.status)
                if replay.inputs()!=state.inputs() or replay.events!=state.events:
                    raise PrefixBlocked('SAME_STATE_SAVED_PREFIX_REPLAY_MISMATCH')
                replay_status='SAME_STATE_AND_RAW_CACHE_REPLAY_PASS'
            else:replay_status='UNAVAILABLE_NO_SENSOR_CACHE_CREATED'
        stage='ARTIFACT_SAVE'
        pilot.write_json(output/'INPUT.json',state.inputs())
        pilot.write_json(output/'TARGETS.json',dict(**state.targets(),RPT_table_complete=table_complete))
        pilot.write_json(output/'AVAILABILITY_AUDIT.json',dict(reference=state.reference.isoformat() if state.reference else None,
             cutoff=state.cutoff.isoformat() if state.cutoff else None,events=state.events,open_episode=state.episode,
             post_cutoff_boundary=state.boundary,table_read_ledger=table_ledger,table_records=table,
             provided_product_offline_availability_assumption=True,full_test_or_online_publication_certified=False))
        pilot.write_json(output/'PROVENANCE.json',dict(unit=unit,identity=identity(),model_input=False))
        artifacts={p.name:pilot.sha(p) for p in output.iterdir() if p.is_file() and p.name!='CLAIM.json'}
        valid_future=[r for r in state.targets()['provided_records'] if r['query_support'] and r['relative_calendar_day']>0]
        receipt=dict(unit=unit['unit'],fold=unit['fold'],status=state.status,artifacts=artifacts,
             constructible=state.inputs()['constructible'],RAW_support=state.raw_rows>0,
             valid_future_records=len(valid_future),valid_future_distinct_times=len({timestamp(r['timestamp']) for r in valid_future}),
             valid_available_history_count=sum(h['capacity_valid'] for h in state.inputs()['capacity_history']),
             cache_replay_status=replay_status,RPT_table_complete=table_complete,
             fits=0,scalers=0,old_files_modified=False)
        pilot.write_json(output/'DONE.json',receipt)
    except BaseException as error:
        pilot.write_json(output/'FAILURE.json',dict(unit=unit['unit'],stage=stage,error_class=type(error).__name__,RPT_read_ledger=read_ledger))
        pilot.write_json(private/'HALT.json',dict(unit=unit['unit'],error_class=type(error).__name__,automatic_retry=False))
        raise
    public_dir=public/'provided_capacity_prefix_units';public_dir.mkdir(parents=True,exist_ok=True)
    progress=public_receipt(receipt,output)
    pilot.write_json(public_dir/f"{unit['unit']}.json",progress)
    return progress


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    actions=parser.add_mutually_exclusive_group(required=True);actions.add_argument('--prepare',action='store_true');actions.add_argument('--run-next',action='store_true')
    parser.add_argument('--data-root',type=Path,default=pilot.schema.DEFAULT_DATA);args=parser.parse_args()
    try:
        result=prepare(args.data_root) if args.prepare else run_next(args.data_root)
        print(json.dumps(result,ensure_ascii=False,indent=2))
    except BaseException as error:
        print(json.dumps(dict(status='PROVIDED_PREFIX_BUILD_STOPPED',error_class=type(error).__name__)))
        raise SystemExit(2)


if __name__=='__main__':main()

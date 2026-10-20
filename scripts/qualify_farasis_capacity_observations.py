"""V2 cached capacity-observation qualification; no raw/Arrow read or fit."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import qualify_farasis_provided_capacity_product as old
from scripts import adjudicate_farasis_structural_empty_v2 as adjudicator

source = old.source
PUBLIC = source.PUBLIC / 'observation_product_v2'
PRIVATE = ROOT / '.cache/autonomous_research_20261020/farasis_contract/observation_product_v2'
PROTOCOL = PUBLIC / 'PROTOCOL.md'
TESTS = ROOT / 'tests/test_farasis_capacity_observations.py'
ACCEPTANCE = PUBLIC / 'ACCEPTANCE.json'
CERTIFICATE = 'QUALIFICATION.json'
PUBLIC_LOCK = 'EXECUTION_LOCK.json'
NAMESPACE = 'capacity_observation_product_v2'
UNITS = old.UNITS
MAP_KEYS = ('unit_targets_sha256', 'unit_done_sha256', 'unit_public_receipt_sha256', 'unit_artifact_sha256')
CONFLICT_KEYS = old.CONFLICT_KEYS + ('partial_capacity_observation', 'unproved_empty_row',
                                    'row_identity_conflict', 'structural_proof_not_consumed')
EMPTY_CLASS = 'STRUCTURAL_EMPTY_CAPACITY_NON_OBSERVATION'
FIELD_HEADERS = dict(identifier='RPT Number', timestamp='time_stamp', capacity='discharge_cap')


class ObservationQualificationBlocked(RuntimeError):
    pass


sha = old.sha
read_json = old.read_json
write_json = old.write_json


def identity():
    return dict(script_sha=sha(__file__), protocol_sha=sha(PROTOCOL),
                tests_sha=sha(TESTS), acceptance_sha=sha(ACCEPTANCE))


def _require(condition, message):
    if not condition:
        raise ObservationQualificationBlocked(message)


def _same_keys(value, names):
    return isinstance(value, dict) and set(value) == set(names)


def _check_public_source(snapshot, prefix_public):
    """Public receipt/hash checks only; no private INPUT/TARGETS/Arrow opened."""
    prefix_public = Path(prefix_public)
    _require(snapshot.get('source_lock_sha') == sha(prefix_public / 'PROVIDED_CAPACITY_PREFIX_LOCK.json')
             and snapshot.get('source_completion_sha') == sha(prefix_public / 'PROVIDED_CAPACITY_PREFIX_COMPLETION.json'),
             'SOURCE_PUBLIC_IDENTITY_CHANGED')
    public_source = read_json(prefix_public / 'PROVIDED_CAPACITY_PREFIX_LOCK.json')
    _require(snapshot.get('source_private_lock_sha') == public_source.get('private_lock_sha256'),
             'SOURCE_PRIVATE_LOCK_PUBLIC_BINDING_CHANGED')
    _require(public_source.get('identity') == source.identity(), 'SOURCE_CURRENT_PREFLIGHT_IDENTITY_CHANGED')
    for key in MAP_KEYS:
        _require(_same_keys(snapshot.get(key), UNITS), 'ALL_32_PUBLIC_BINDINGS_REQUIRED')
    for name in UNITS:
        path = prefix_public / 'provided_capacity_prefix_units' / f'{name}.json'
        receipt = read_json(path)
        _require(sha(path) == snapshot['unit_public_receipt_sha256'][name]
                 and receipt.get('private_done_sha256') == snapshot['unit_done_sha256'][name]
                 and receipt.get('artifact_sha256') == snapshot['unit_artifact_sha256'][name]
                 and receipt.get('artifact_sha256', {}).get('TARGETS.json') == snapshot['unit_targets_sha256'][name],
                 'SOURCE_UNIT_PUBLIC_BINDING_CHANGED')


def old_stop_binding(prefix_public, snapshot):
    """Bind, never overwrite or reinterpret, the completed original STOP."""
    prefix_public = Path(prefix_public)
    path = prefix_public / old.CERTIFICATE
    lock_path = prefix_public / old.PUBLIC_LOCK
    certificate, lock = read_json(path), read_json(lock_path)
    _require(certificate.get('status') == 'STOP', 'ORIGINAL_STOP_MUST_REMAIN')
    _require(lock.get('identity') == old.identity()
             and certificate.get('script_sha') == old.identity()['script_sha']
             and certificate.get('protocol_sha') == old.identity()['protocol_sha'], 'OLD_QUALIFICATION_IDENTITY_CHANGED')
    _require(certificate.get('qualification_public_lock_sha') == sha(lock_path)
             and certificate.get('private_lock_sha') == lock.get('private_lock_sha'), 'OLD_STOP_LOCK_BINDING_CHANGED')
    _require(lock.get('snapshot') == snapshot
             and all(certificate.get(key) == value for key, value in snapshot.items()), 'OLD_STOP_SOURCE_SNAPSHOT_CHANGED')
    return dict(old_STOP_certificate_sha=sha(path), old_qualification_public_lock_sha=sha(lock_path),
                old_qualification_private_lock_sha=lock['private_lock_sha'], old_status='STOP')


def first_technical_failure_binding(prefix_public, stop):
    """The failed first technical attempt is history, never EMPTY evidence."""
    path = Path(prefix_public) / 'structural_empty_adjudication' / 'ENGINEERING_FAILURE.json'
    _require(path.is_file(), 'FIRST_TECHNICAL_FAILURE_HISTORY_REQUIRED')
    failure = read_json(path)
    _require(failure.get('status') == 'FAILED_ENGINEERING_CAUSE_UNRECOVERED'
             and failure.get('old_STOP_certificate_sha') == stop['old_STOP_certificate_sha']
             and failure.get('workbook_attempts') == 1 and failure.get('fits') == 0
             and failure.get('raw_cell_evidence_saved') is False
             and failure.get('old_files_modified') is False and failure.get('retried_old_entrypoint') is False,
             'FIRST_TECHNICAL_FAILURE_HISTORY_CHANGED')
    _require(all(old._digest(failure.get(k)) for k in ('private_failure_sha', 'private_claim_sha',
                                                      'private_lock_sha', 'original_workbook_sha')),
             'FIRST_TECHNICAL_FAILURE_HASH_INVALID')
    return dict(first_technical_failure_public_sha=sha(path),
                first_technical_failure_private_sha=failure['private_failure_sha'],
                first_technical_failure_private_claim_sha=failure['private_claim_sha'],
                first_technical_failure_private_lock_sha=failure['private_lock_sha'],
                first_technical_failure_workbook_sha=failure['original_workbook_sha'],
                first_technical_status='FAILED_ENGINEERING_CAUSE_UNRECOVERED')


def public_adjudication_binding(prefix_public, snapshot, stop):
    """Require actual EMPTY result, never a prepared lock or inferred cached blank."""
    directory = Path(prefix_public) / 'structural_empty_adjudication_v2'
    result_path, lock_path = directory / 'ADJUDICATION.json', directory / 'EXECUTION_LOCK.json'
    _require(result_path.is_file() and lock_path.is_file(), 'ACTUAL_THREE_CELL_EMPTY_EVIDENCE_REQUIRED')
    result, lock = read_json(result_path), read_json(lock_path)
    _require(result.get('status') == 'STRUCTURAL_EMPTY_NON_OBSERVATION'
             and result.get('all_three_strictly_empty_no_formula') is True, 'THREE_CELL_ADJUDICATION_NOT_EMPTY')
    _require(result.get('identity') == adjudicator.identity() == lock.get('identity'),
             'THREE_CELL_ADJUDICATION_IDENTITY_CHANGED')
    _require(result.get('private_lock_sha') == lock.get('private_lock_sha')
             and result.get('source_private_lock_sha') == snapshot['source_private_lock_sha']
             and lock.get('source_private_lock_sha') == snapshot['source_private_lock_sha']
             and result.get('old_STOP_certificate_sha') == stop['old_STOP_certificate_sha']
             and lock.get('old_STOP_certificate_sha') == stop['old_STOP_certificate_sha'], 'THREE_CELL_SOURCE_OR_STOP_CHANGED')
    unit, index, row = result.get('unit'), result.get('old_target_index'), result.get('worksheet_row')
    _require(unit in UNITS and type(index) is int and index >= 0 and type(row) is int and row >= 2,
             'THREE_CELL_ROW_IDENTITY_INVALID')
    failure = first_technical_failure_binding(prefix_public, stop)
    prior_fields = dict(first_attempt_failure_public_sha=failure['first_technical_failure_public_sha'],
                        first_attempt_failure_private_sha=failure['first_technical_failure_private_sha'],
                        first_attempt_claim_private_sha=failure['first_technical_failure_private_claim_sha'],
                        first_attempt_lock_private_sha=failure['first_technical_failure_private_lock_sha'])
    _require(all(result.get(k) == v and lock.get(k) == v for k, v in prior_fields.items())
             and result.get('original_workbook_sha') == failure['first_technical_failure_workbook_sha'],
             'FIRST_TECHNICAL_FAILURE_BINDING_CHANGED')
    columns = result.get('header_columns')
    _require(_same_keys(columns, FIELD_HEADERS)
             and len(set(columns.values())) == 3
             and all(isinstance(v, str) and re.fullmatch('[A-Z]+', v) for v in columns.values()),
             'THREE_CELL_HEADER_COLUMNS_INVALID')
    addresses = {key: f'{columns[key]}{row}' for key in FIELD_HEADERS}
    _require(lock.get('unit') == unit and lock.get('worksheet_row') == row
             and lock.get('old_target_index') == index and lock.get('registered_headers') == FIELD_HEADERS,
             'THREE_CELL_REGISTERED_FIELDS_CHANGED')
    cells = result.get('target_cells')
    _require(_same_keys(cells, FIELD_HEADERS)
             and all(cells[key].get('address') == addresses[key] and cells[key].get('strict_empty') is True
                     and cells[key].get('formula') is False for key in FIELD_HEADERS),
             'THREE_CELL_FORMULA_OR_NONEMPTY_VALUE')
    ledger = result.get('ledger', {})
    _require(type(ledger.get('header_metadata_cells_decoded')) is int
             and 3 <= ledger['header_metadata_cells_decoded'] <= 64 and ledger.get('resolved_target_cells') == 3
             and ledger.get('other_row_values_collected') == 0 and ledger.get('target_numeric_or_datetime_conversions') == 0
             and ledger.get('workbook_attempts') == 1 and ledger.get('prior_workbook_attempts') == 1
             and ledger.get('total_workbook_attempts') == 2 and ledger.get('workbook_archives_opened') == 1
             and type(ledger.get('worksheet_XML_bytes')) is int and 0 < ledger['worksheet_XML_bytes'] <= 16 * 1024 * 1024
             and type(ledger.get('auxiliary_XML_bytes')) is int and 0 < ledger['auxiliary_XML_bytes'] <= 1024 * 1024,
             'THREE_CELL_READ_SCOPE_CHANGED')
    _require(result.get('old_STOP_preserved') is True
             and result.get('first_failed_attempt_preserved') is True
             and result.get('original_rows_cohort_inputs_masks_modified') is False
             and result.get('other_unread_columns_declared_empty') is False
             and result.get('fit_authorized') is False and result.get('fits') == 0
             and result.get('Parquet_files_opened') == 0, 'THREE_CELL_SAFETY_DECLARATION_CHANGED')
    _require(result.get('original_workbook_sha') == lock.get('original_workbook_sha')
             and old._digest(result.get('original_workbook_sha'))
             and old._digest(result.get('private_evidence_sha')), 'THREE_CELL_EVIDENCE_HASH_INVALID')
    return dict(adjudication_result_sha256=sha(result_path), adjudication_public_lock_sha=sha(lock_path),
                adjudication_private_lock_sha=lock['private_lock_sha'],
                adjudication_private_evidence_sha=result['private_evidence_sha'],
                adjudication_identity=result['identity'], unit=unit, target_index=index, worksheet_row=row,
                original_workbook_sha=result['original_workbook_sha'],
                source_targets_sha256=snapshot['unit_targets_sha256'][unit], classification=EMPTY_CLASS,
                header_columns=columns, **failure)


def actual_evidence_binding(prefix_private, prefix_public, snapshot, stop, adjudication_private):
    """Identity-only reads of saved adjudication; never decode raw cell evidence."""
    proof = public_adjudication_binding(prefix_public, snapshot, stop)
    directory = Path(adjudication_private)
    required = [directory / 'LOCK.json', directory / 'DONE.json', directory / 'RAW_CELL_EVIDENCE.json', directory / 'READ_LEDGER.json']
    _require(all(p.is_file() for p in required), 'ACTUAL_ADJUDICATION_COMPLETION_REQUIRED')
    lock, done = read_json(required[0]), read_json(required[1])
    _require(sha(required[0]) == proof['adjudication_private_lock_sha']
             and sha(required[2]) == proof['adjudication_private_evidence_sha']
             and done == dict(status='STRUCTURAL_EMPTY_NON_OBSERVATION', public_result_sha=proof['adjudication_result_sha256']),
             'ACTUAL_ADJUDICATION_ARTIFACT_CHANGED')
    source_lock = read_json(Path(prefix_private) / 'LOCK.json')
    units = [u for u in source_lock['units'] if u['unit'] == proof['unit']]
    _require(len(units) == 1 and units[0]['record']['mapping']['audit_role'] == 'source'
             and len(units[0]['record']['rpt']) == 1, 'ADJUDICATED_SOURCE_WORKBOOK_NOT_UNIQUE')
    file = units[0]['record']['rpt'][0]
    expected = list(FIELD_HEADERS.values())
    _require(file['sha256'] == proof['original_workbook_sha']
             and all(file['schema']['headers'].count(v) == 1 for v in expected)
             and [file['header_contract'][k] for k in ('identifier_header_original', 'timestamp_header_original', 'capacity_header_original')] == expected,
             'ADJUDICATED_WORKBOOK_OR_FIELDS_CHANGED')
    expected_source = dict(source_private_lock_sha=snapshot['source_private_lock_sha'],
                           source_public_lock_sha=snapshot['source_lock_sha'],
                           old_STOP_certificate_sha=stop['old_STOP_certificate_sha'], unit=proof['unit'],
                           worksheet_row=proof['worksheet_row'], old_target_index=proof['target_index'], file=file,
                           registered_headers=FIELD_HEADERS,
                           first_attempt_failure_public_sha=proof['first_technical_failure_public_sha'],
                           first_attempt_failure_private_sha=proof['first_technical_failure_private_sha'],
                           first_attempt_claim_private_sha=proof['first_technical_failure_private_claim_sha'],
                           first_attempt_lock_private_sha=proof['first_technical_failure_private_lock_sha'])
    _require(lock.get('identity') == adjudicator.identity()
             and lock.get('source') == expected_source
             and lock.get('maximum_header_metadata_cells') == 64
             and lock.get('maximum_cumulative_worksheet_XML_bytes') == 16 * 1024 * 1024
             and lock.get('maximum_cumulative_auxiliary_XML_bytes') == 1024 * 1024
             and lock.get('additional_workbook_attempts') == 1 and lock.get('total_workbook_attempts_limit') == 2,
             'ADJUDICATION_PRIVATE_SOURCE_BINDING_CHANGED')
    ledger = read_json(required[3])
    result = read_json(Path(prefix_public) / 'structural_empty_adjudication_v2' / 'ADJUDICATION.json')
    _require(ledger == result['ledger'], 'ACTUAL_ADJUDICATION_READ_LEDGER_CHANGED')
    return dict(**proof, adjudication_private_done_sha=sha(required[1]), adjudication_private_ledger_sha=sha(required[3]))


def _finite_positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _strict_cached_empty(row):
    return (row.get('identifier', {}).get('original') in (None, '')
            and row.get('timestamp') is None and row.get('capacity_raw') in (None, '')
            and row.get('capacity') is None and row.get('capacity_valid') is False
            and row.get('capacity_over_nominal') is None and row.get('relative_calendar_day') is None
            and row.get('unique_ID') is False and row.get('query_support') is False)


def inspect_targets(targets, done, unit, proofs):
    """Classify all original rows without mutating a row, value, mask, or cohort."""
    rows = targets.get('provided_records')
    _require(isinstance(rows, list), 'PROVIDED_RECORDS_SCHEMA_INVALID')
    issues = {key: 0 for key in CONFLICT_KEYS}
    complete = targets.get('RPT_table_complete') is True and done.get('RPT_table_complete') is True
    issues['incomplete_table'] = int(not complete)
    details, canonical, parsed_times, consumed = [], [], [], set()
    valid_count, nonobservations = 0, 0
    local_proofs = {(p['target_index'], p['worksheet_row']): p for p in proofs if p['unit'] == unit}
    _require(len(local_proofs) == sum(p['unit'] == unit for p in proofs), 'DUPLICATE_STRUCTURAL_PROOF')
    worksheet_rows = []
    for index, row in enumerate(rows):
        _require(isinstance(row, dict), 'PROVIDED_RECORD_SCHEMA_INVALID')
        row_number = row.get('worksheet_row'); worksheet_rows.append(row_number)
        if type(row.get('index')) is not int or row.get('index') != index or type(row_number) is not int or row_number < 2:
            issues['row_identity_conflict'] += 1
        recalculated = source.ids.canonical(row.get('identifier', {}).get('original'))
        key = recalculated['canonical']; canonical.append(key)
        if row.get('identifier') != recalculated:
            issues['identifier_metadata_conflict'] += 1
        proof = local_proofs.get((index, row_number))
        blank = _strict_cached_empty(row)
        if proof is not None and blank and key is None:
            consumed.add((index, row_number)); nonobservations += 1
            details.append(dict(index=index, worksheet_row=row_number, classification=EMPTY_CLASS,
                                original_row_and_masks_retained=True))
            continue
        if proof is not None or blank:
            issues['unproved_empty_row'] += 1
        if key is None:
            issues['unsupported_ID'] += 1
        stamp = row.get('timestamp')
        try:
            if not isinstance(stamp, str):
                raise ValueError()
            parsed_times.append(datetime.fromisoformat(stamp.replace('Z', '+00:00')))
        except (TypeError, ValueError):
            issues['invalid_table_time'] += 1
        valid = _finite_positive(row.get('capacity'))
        if row.get('capacity_valid') is not valid:
            issues['target_validity_metadata_conflict'] += 1
        if not valid or not _finite_positive(row.get('capacity_over_nominal')):
            issues['partial_capacity_observation'] += 1
        h = row.get('relative_calendar_day')
        finite_h = type(h) in (int, float) and math.isfinite(h)
        expected_query = bool(finite_h and 0 <= h <= 365 and row.get('unique_ID') is True and valid)
        if row.get('query_support') is not expected_query:
            issues['target_validity_metadata_conflict'] += 1
        valid_count += int(row.get('capacity_valid') is True)
        details.append(dict(index=index, worksheet_row=row_number, classification='CAPACITY_OBSERVATION',
                            original_row_and_masks_retained=True))
    if len(set(worksheet_rows)) != len(worksheet_rows):
        issues['row_identity_conflict'] += 1
    counts = Counter(key for key in canonical if key is not None)
    repeated = {key: n for key, n in counts.items() if n > 1}
    issues['duplicate_ID'] = sum(repeated.values())
    issues['initial_zero_contract'] = int(counts.get('0', 0) != 1)
    if targets.get('repeated_identifier_counts') != repeated:
        issues['repeated_count_metadata_conflict'] += 1
    if len({t.tzinfo is None for t in parsed_times}) > 1:
        issues['invalid_table_time'] += 1
    for row, key in zip(rows, canonical):
        if row.get('unique_ID') is not (key is not None and counts[key] == 1):
            issues['unique_ID_metadata_conflict'] += 1
    issues['structural_proof_not_consumed'] = len(set(local_proofs) - consumed)
    return dict(issues=issues, table_complete=complete, original_rows=len(rows),
                capacity_observations=len(rows) - nonobservations,
                structural_empty_non_observations=nonobservations,
                old_capacity_valid_mask_count=valid_count), details


def _bindings(prefix_private, prefix_public, adjudication_private):
    # Actual EMPTY must exist before even the opaque cached-TARGETS barrier.
    actual_path = Path(prefix_public) / 'structural_empty_adjudication_v2' / 'ADJUDICATION.json'
    _require(actual_path.is_file(),
             'ACTUAL_THREE_CELL_EMPTY_EVIDENCE_REQUIRED')
    actual = read_json(actual_path)
    _require(actual.get('status') == 'STRUCTURAL_EMPTY_NON_OBSERVATION'
             and actual.get('all_three_strictly_empty_no_formula') is True, 'THREE_CELL_ADJUDICATION_NOT_EMPTY')
    _require(all((Path(adjudication_private) / name).is_file()
                 for name in ('LOCK.json', 'DONE.json', 'RAW_CELL_EVIDENCE.json', 'READ_LEDGER.json')),
             'ACTUAL_ADJUDICATION_COMPLETION_REQUIRED')
    snapshot = old.barrier(prefix_private, prefix_public)
    stop = old_stop_binding(prefix_public, snapshot)
    old_private_lock_path = Path(old.PRIVATE) / 'LOCK.json'
    _require(old_private_lock_path.is_file()
             and sha(old_private_lock_path) == stop['old_qualification_private_lock_sha'], 'OLD_STOP_PRIVATE_LOCK_CHANGED')
    old_private_lock = read_json(old_private_lock_path)
    _require(old_private_lock.get('identity') == old.identity() and old_private_lock.get('snapshot') == snapshot,
             'OLD_STOP_PRIVATE_LOCK_IDENTITY_CHANGED')
    proof = actual_evidence_binding(prefix_private, prefix_public, snapshot, stop, adjudication_private)
    return dict(snapshot=snapshot, old_stop=stop, structural_proofs=[proof])


def prepare(*, prefix_private=source.PRIVATE, prefix_public=source.PUBLIC,
            private=PRIVATE, public=None, adjudication_private=adjudicator.PRIVATE):
    private = Path(private); public = Path(public) if public is not None else Path(prefix_public) / 'observation_product_v2'
    _require(not (private / 'LOCK.json').exists() and not (public / PUBLIC_LOCK).exists(), 'V2_QUALIFICATION_LOCK_ALREADY_EXISTS')
    accepted = read_json(ACCEPTANCE)
    expected = {str(Path(p).relative_to(ROOT)).replace('\\', '/'): sha(p) for p in (Path(__file__), TESTS, PROTOCOL)}
    _require(accepted.get('acceptance_pass') is True and accepted.get('source_sha256') == expected
             and accepted.get('actual_sklearn_fits') == 0, 'V2_ARTIFICIAL_ACCEPTANCE_NOT_CURRENT')
    bindings = _bindings(prefix_private, prefix_public, adjudication_private)
    lock = dict(identity=identity(), **bindings, namespace=NAMESPACE, units=list(UNITS),
                new_rule_introduced_after_original_STOP=True, original_192_fit_plan='NEVER_START',
                successor_cumulative_actual_fit_attempt_cap=192, training_matrix_generated=False,
                targets_JSON_decoded=False, raw_or_Arrow_values_read=0, fits=0)
    write_json(private / 'LOCK.json', lock)
    result = dict(lock, private_lock_sha=sha(private / 'LOCK.json'), single_attempt=True)
    write_json(public / PUBLIC_LOCK, result)
    return result


def run(*, prefix_private=source.PRIVATE, prefix_public=source.PUBLIC,
        private=PRIVATE, public=None, adjudication_private=adjudicator.PRIVATE):
    private = Path(private); public = Path(public) if public is not None else Path(prefix_public) / 'observation_product_v2'
    _require(not (private / 'CLAIM.json').exists(), 'V2_ALREADY_ATTEMPTED_NO_RETRY')
    lock, pub = read_json(private / 'LOCK.json'), read_json(public / PUBLIC_LOCK)
    _require(lock.get('identity') == identity() == pub.get('identity')
             and pub.get('private_lock_sha') == sha(private / 'LOCK.json')
             and all(pub.get(k) == v for k, v in lock.items()), 'V2_EXECUTION_IDENTITY_CHANGED')
    with (private / 'CLAIM.json').open('x', encoding='utf8') as stream:
        json.dump(dict(identity=identity(), automatic_retry=False), stream)
    stage = 'ALL_32_AND_ACTUAL_EVIDENCE_HASH_BARRIER'
    try:
        bindings = _bindings(prefix_private, prefix_public, adjudication_private)
        _require(all(lock.get(k) == v for k, v in bindings.items()), 'V2_SOURCE_STOP_OR_EVIDENCE_CHANGED')
        summaries, details = {}, {}; stage = 'QUALIFICATION_ONLY_CACHED_TARGETS_JSON_DECODE'
        for name in UNITS:
            summaries[name], details[name] = inspect_targets(
                read_json(Path(prefix_private) / name / 'TARGETS.json'),
                read_json(Path(prefix_private) / name / 'DONE.json'), name, lock['structural_proofs'])
        conflicts = {key + '_cases': sum(s['issues'][key] > 0 for s in summaries.values()) for key in CONFLICT_KEYS}
        passed = not any(conflicts.values()) and lock['snapshot']['source_support_gate_pass']
        result = dict(status='PASS' if passed else 'STOP', namespace=NAMESPACE, identity=identity(),
                      **lock['snapshot'], **lock['old_stop'], structural_proofs=lock['structural_proofs'],
                      all_32_RPT_tables_complete=all(s['table_complete'] for s in summaries.values()),
                      **conflicts, units=list(UNITS), unit_summaries=summaries,
                      original_rows=sum(s['original_rows'] for s in summaries.values()),
                      capacity_observations=sum(s['capacity_observations'] for s in summaries.values()),
                      structural_empty_non_observations=sum(s['structural_empty_non_observations'] for s in summaries.values()),
                      private_lock_sha=sha(private / 'LOCK.json'), qualification_public_lock_sha=sha(public / PUBLIC_LOCK),
                      new_rule_introduced_after_original_STOP=True, original_192_fit_plan='NEVER_START',
                      successor_cumulative_actual_fit_attempt_cap=192, training_matrix_generated=False,
                      targets_JSON_decoded_qualification_only=True, raw_or_Arrow_values_read=0,
                      fits=0, scalers_fitted=0, original_rows_cohort_inputs_masks_modified=False,
                      source_standard_C3_status='NO_GO_UNCHANGED', online_instrument_or_standard_SOH_certified=False,
                      Arrow_hash_scope='BOUND_TO_EXISTING_DONE_AND_PUBLIC_RECEIPT_NOT_REOPENED')
        write_json(private / 'DETAILS.json', details)
        write_json(public / CERTIFICATE, result)
        write_json(private / 'DONE.json', dict(status=result['status'], certificate_sha=sha(public / CERTIFICATE), fits=0))
        return result
    except BaseException as error:
        write_json(private / 'FAILURE.json', dict(stage=stage, error_class=type(error).__name__,
                                                error_message=str(error), automatic_retry=False))
        raise


def verify_public_certificate_binding(prefix_public=source.PUBLIC):
    """Public JSON/hash only: no private files, targets, Arrow, workbook or fit."""
    prefix_public = Path(prefix_public); public = prefix_public / 'observation_product_v2'
    path = public / CERTIFICATE
    certificate, lock = read_json(path), read_json(public / PUBLIC_LOCK)
    _require(lock.get('identity') == identity() == certificate.get('identity'), 'V2_CURRENT_PREFLIGHT_IDENTITY_CHANGED')
    _require(certificate.get('status') == 'PASS' and certificate.get('namespace') == NAMESPACE
             and certificate.get('all_32_RPT_tables_complete') is True
             and certificate.get('source_support_gate_pass') is True
             and all(certificate.get(k + '_cases') == 0 for k in CONFLICT_KEYS), 'V2_PRODUCT_QUALIFICATION_NOT_PASS')
    _require(certificate.get('private_lock_sha') == lock.get('private_lock_sha')
             and certificate.get('qualification_public_lock_sha') == sha(public / PUBLIC_LOCK), 'V2_LOCK_BINDING_CHANGED')
    snapshot = lock['snapshot']
    _require(all(certificate.get(k) == v for k, v in snapshot.items()), 'V2_SOURCE_SNAPSHOT_CHANGED')
    _check_public_source(snapshot, prefix_public)
    stop = old_stop_binding(prefix_public, snapshot)
    _require(lock.get('old_stop') == stop and all(certificate.get(k) == v for k, v in stop.items()), 'V2_OLD_STOP_CHANGED')
    public_proof = public_adjudication_binding(prefix_public, snapshot, stop)
    proofs = certificate.get('structural_proofs')
    _require(isinstance(proofs, list) and len(proofs) == 1 and lock.get('structural_proofs') == proofs
             and all(proofs[0].get(k) == v for k, v in public_proof.items()), 'V2_ACTUAL_EMPTY_PROOF_CHANGED')
    _require(certificate.get('original_rows_cohort_inputs_masks_modified') is False
             and certificate.get('new_rule_introduced_after_original_STOP') is True
             and certificate.get('original_192_fit_plan') == 'NEVER_START'
             and certificate.get('successor_cumulative_actual_fit_attempt_cap') == 192
             and certificate.get('training_matrix_generated') is False and certificate.get('fits') == 0,
             'V2_SCOPE_OR_BUDGET_DECLARATION_CHANGED')
    _require(_same_keys(certificate.get('unit_summaries'), UNITS), 'V2_ALL_32_SUMMARIES_REQUIRED')
    summaries = certificate['unit_summaries']
    _require(certificate.get('structural_empty_non_observations') == len(proofs)
             and certificate.get('original_rows') == sum(s['original_rows'] for s in summaries.values())
             and certificate.get('capacity_observations') == sum(s['capacity_observations'] for s in summaries.values())
             and certificate['original_rows'] == certificate['capacity_observations'] + certificate['structural_empty_non_observations'],
             'V2_ROW_ACCOUNTING_CHANGED')
    return dict(certificate_sha256=sha(path), source_lock_sha=snapshot['source_lock_sha'],
                source_completion_sha=snapshot['source_completion_sha'], status='PASS', namespace=NAMESPACE,
                old_STOP_certificate_sha=stop['old_STOP_certificate_sha'],
                adjudication_result_sha256=public_proof['adjudication_result_sha256'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--prepare', action='store_true'); actions.add_argument('--run', action='store_true')
    args = parser.parse_args()
    try:
        result = prepare() if args.prepare else run()
        print(json.dumps(dict(status=result.get('status', 'PREPARED'), namespace=NAMESPACE, units=32, fits=0)))
    except BaseException as error:
        print(json.dumps(dict(status='V2_QUALIFICATION_STOPPED', error_class=type(error).__name__)))
        raise SystemExit(2)


if __name__ == '__main__':
    main()

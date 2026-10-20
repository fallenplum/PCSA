"""Artificial-only qualification tests: zero data readers, scalers or fits."""
import copy
from pathlib import Path

import pytest

from scripts import qualify_farasis_capacity_observations as m


def row(index, key=None, capacity=70., stamp=None):
    key = index if key is None else key
    return dict(index=index, worksheet_row=index + 2,
                identifier=m.source.ids.canonical(f'rpt{key}'),
                timestamp=stamp or f'2025-0{index + 1}-01T00:00:00',
                capacity=capacity, capacity_raw=capacity, capacity_valid=True,
                relative_calendar_day=index * 20., unique_ID=True,
                query_support=True, capacity_over_nominal=capacity / 75.)


def blank(index):
    return dict(index=index, worksheet_row=index + 2, identifier=m.source.ids.canonical(''),
                timestamp=None, capacity=None, capacity_raw=None, capacity_valid=False,
                relative_calendar_day=None, unique_ID=False, query_support=False, capacity_over_nominal=None)


def targets():
    return dict(RPT_table_complete=True, repeated_identifier_counts={}, provided_records=[row(i) for i in range(3)])


def proof_for(unit='F07', index=3):
    return dict(unit=unit, target_index=index, worksheet_row=index + 2, classification=m.EMPTY_CLASS)


def test_valid_observations_unchanged_with_no_capacity_threshold():
    value = targets(); value['provided_records'][1].update(capacity=1e30, capacity_raw=1e30, capacity_over_nominal=1e30 / 75.)
    before = copy.deepcopy(value)
    summary, detail = m.inspect_targets(value, {'RPT_table_complete': True}, 'F01', [])
    assert not any(summary['issues'].values()) and summary['capacity_observations'] == 3
    assert summary['old_capacity_valid_mask_count'] == 3 and before == value


def test_proved_structural_row_retained_without_masks_or_values_changed():
    value = targets(); value['provided_records'].append(blank(3)); before = copy.deepcopy(value)
    summary, detail = m.inspect_targets(value, {'RPT_table_complete': True}, 'F07', [proof_for()])
    assert not any(summary['issues'].values())
    assert (summary['original_rows'], summary['capacity_observations'], summary['structural_empty_non_observations']) == (4, 3, 1)
    assert detail[-1]['classification'] == m.EMPTY_CLASS and before == value


def test_empty_without_actual_proof_is_stop_not_implicit_exemption():
    value = targets(); value['provided_records'].append(blank(3))
    summary, _ = m.inspect_targets(value, {'RPT_table_complete': True}, 'F07', [])
    assert summary['issues']['unproved_empty_row'] == 1
    assert summary['issues']['unsupported_ID'] == 1 and summary['issues']['invalid_table_time'] == 1
    assert summary['structural_empty_non_observations'] == 0


@pytest.mark.parametrize('field,value', [('capacity_raw', ' '), ('capacity', 12.), ('timestamp', '2025-01-01T00:00:00'),
                                        ('query_support', True), ('capacity_valid', True), ('capacity_over_nominal', .5)])
def test_partial_or_nonempty_row_cannot_consume_structural_proof(field, value):
    data = targets(); data['provided_records'].append(blank(3)); data['provided_records'][-1][field] = value
    summary, _ = m.inspect_targets(data, {'RPT_table_complete': True}, 'F07', [proof_for()])
    assert summary['structural_empty_non_observations'] == 0
    assert summary['issues']['structural_proof_not_consumed'] == 1 and any(summary['issues'].values())


def test_proof_is_generic_identity_rule_not_f07_exemption():
    data = targets(); data['provided_records'].append(blank(3))
    summary, _ = m.inspect_targets(data, {'RPT_table_complete': True}, 'F19', [proof_for('F19')])
    assert not any(summary['issues'].values()) and summary['structural_empty_non_observations'] == 1
    bad, _ = m.inspect_targets(data, {'RPT_table_complete': True}, 'F19', [proof_for('F19', 2)])
    assert bad['issues']['unproved_empty_row'] == 2 and bad['issues']['structural_proof_not_consumed'] == 1


def test_invalid_capacity_is_observation_damage_not_structural_blank():
    data = targets(); data['provided_records'][1].update(capacity=None, capacity_raw='broken', capacity_valid=False,
                                                       capacity_over_nominal=None, query_support=False)
    summary, _ = m.inspect_targets(data, {'RPT_table_complete': True}, 'F01', [])
    assert summary['issues']['partial_capacity_observation'] == 1 and summary['structural_empty_non_observations'] == 0


def test_duplicates_and_metadata_conflicts_remain_stop():
    data = targets(); data['provided_records'][2]['identifier'] = m.source.ids.canonical('rpt1')
    summary, _ = m.inspect_targets(data, {'RPT_table_complete': True}, 'F01', [])
    assert summary['issues']['duplicate_ID'] == 2
    assert summary['issues']['unique_ID_metadata_conflict'] == 2
    assert summary['issues']['repeated_count_metadata_conflict'] == 1


def test_missing_actual_result_rejected_before_target_barrier(tmp_path, monkeypatch):
    monkeypatch.setattr(m.old, 'barrier', lambda *args: pytest.fail('target barrier reached without actual proof'))
    with pytest.raises(m.ObservationQualificationBlocked, match='ACTUAL_THREE_CELL_EMPTY_EVIDENCE_REQUIRED'):
        m._bindings(tmp_path / 'private', tmp_path / 'public', tmp_path / 'proof')


def test_incomplete_table_remains_conflict():
    summary, _ = m.inspect_targets(targets(), {'RPT_table_complete': False}, 'F01', [])
    assert summary['issues']['incomplete_table'] == 1


def artificial_source(tmp_path, monkeypatch):
    private, public = tmp_path / 'source', tmp_path / 'public'; private.mkdir(); public.mkdir()
    source_identity = {'artificial_source': True}
    monkeypatch.setattr(m.source, 'identity', lambda: source_identity)
    monkeypatch.setattr(m.source, 'check_helpers', lambda: None)
    groups = sorted({f'g{i}' for i in range(18)}, key=lambda g: m.hashlib.sha256((m.source.FOLD_SALT + g).encode()).hexdigest())
    units = []
    for i, name in enumerate(m.UNITS):
        workbook = dict(path=f'artificial{i}.xlsx', bytes=0, sha256='a' * 64,
                        header_contract=dict(identifier_header_original='RPT Number', timestamp_header_original='time_stamp',
                                             capacity_header_original='discharge_cap'),
                        schema=dict(headers=['RPT Number', 'time_stamp', 'discharge_cap'], first_sheet_name='Synthetic'))
        sensor = dict(path='artificial', sha256='b' * 64, bytes=0)
        record = dict(mapping=dict(audit_role='source', cell_type='PA-b1', group=f'g{i % 18}'),
                      rpt=[workbook], updated=[], parquet=[sensor])
        unit = dict(unit=name, record=record, sensor=sensor,
                    fold=groups.index(record['mapping']['group']) % 4, official_updated_selected=False)
        units.append(unit); directory = private / name; directory.mkdir()
        value = targets()
        if name == 'F07':
            value['provided_records'].append(blank(3))
        m.write_json(directory / 'TARGETS.json', value); m.write_json(directory / 'INPUT.json', {'synthetic': True})
        (directory / 'audit_sensor_prefix.arrow').write_bytes(b'opaque artificial; never opened')
        artifacts = {p.name: m.sha(p) for p in directory.iterdir()}
        done = dict(unit=name, fold=unit['fold'], status='BUILT_PREFIX', constructible=True, RAW_support=True,
                    valid_future_records=2, valid_future_distinct_times=2, valid_available_history_count=1,
                    RPT_table_complete=True, artifacts=artifacts)
        m.write_json(directory / 'DONE.json', done)
        m.write_json(public / 'provided_capacity_prefix_units' / f'{name}.json', m.source.public_receipt(done, directory))
    m.write_json(private / 'LOCK.json', dict(identity=source_identity, units=units))
    m.write_json(public / 'PROVIDED_CAPACITY_PREFIX_LOCK.json', dict(identity=source_identity, private_lock_sha256=m.sha(private / 'LOCK.json'),
                 units=[dict(unit=u['unit'], fold=u['fold'], official_updated_selected=False) for u in units]))
    m.write_json(public / 'PROVIDED_CAPACITY_PREFIX_COMPLETION.json', dict(units_finished=32, support_gate_pass=True))
    return private, public, units


def artificial_stage(tmp_path, monkeypatch):
    source_private, public, units = artificial_source(tmp_path, monkeypatch)
    snapshot = m.old.barrier(source_private, public)
    old_identity = dict(script_sha='1' * 64, protocol_sha='2' * 64, tests_sha='3' * 64, acceptance_sha='4' * 64)
    monkeypatch.setattr(m.old, 'identity', lambda: old_identity)
    old_private = tmp_path / 'old_qualification'
    monkeypatch.setattr(m.old, 'PRIVATE', old_private)
    m.write_json(old_private / 'LOCK.json', dict(identity=old_identity, snapshot=snapshot))
    old_lock = dict(identity=old_identity, private_lock_sha=m.sha(old_private / 'LOCK.json'), snapshot=snapshot)
    m.write_json(public / m.old.PUBLIC_LOCK, old_lock)
    m.write_json(public / m.old.CERTIFICATE, dict(status='STOP', **snapshot, script_sha=old_identity['script_sha'],
                 protocol_sha=old_identity['protocol_sha'], private_lock_sha=old_lock['private_lock_sha'],
                 qualification_public_lock_sha=m.sha(public / m.old.PUBLIC_LOCK)))
    stop = m.old_stop_binding(public, snapshot)
    m.write_json(public / 'structural_empty_adjudication/ENGINEERING_FAILURE.json', dict(
        status='FAILED_ENGINEERING_CAUSE_UNRECOVERED', old_STOP_certificate_sha=stop['old_STOP_certificate_sha'],
        workbook_attempts=1, fits=0, raw_cell_evidence_saved=False, old_files_modified=False,
        retried_old_entrypoint=False, private_failure_sha='f' * 64, private_claim_sha='e' * 64,
        private_lock_sha='d' * 64, original_workbook_sha='a' * 64))
    first_failure = m.first_technical_failure_binding(public, stop)
    adjudication_private, adjudication_public = tmp_path / 'adjudication', public / 'structural_empty_adjudication_v2'
    proof_identity = dict(script_sha='6' * 64, protocol_sha='7' * 64, tests_sha='8' * 64, acceptance_sha='9' * 64)
    monkeypatch.setattr(m.adjudicator, 'identity', lambda: proof_identity)
    file = units[6]['record']['rpt'][0]
    prior = dict(first_attempt_failure_public_sha=first_failure['first_technical_failure_public_sha'],
                 first_attempt_failure_private_sha=first_failure['first_technical_failure_private_sha'],
                 first_attempt_claim_private_sha=first_failure['first_technical_failure_private_claim_sha'],
                 first_attempt_lock_private_sha=first_failure['first_technical_failure_private_lock_sha'])
    source_binding = dict(source_private_lock_sha=snapshot['source_private_lock_sha'], source_public_lock_sha=snapshot['source_lock_sha'],
                          old_STOP_certificate_sha=stop['old_STOP_certificate_sha'], unit='F07', worksheet_row=5, old_target_index=3,
                          file=file, registered_headers=m.FIELD_HEADERS, **prior)
    m.write_json(adjudication_private / 'LOCK.json', dict(identity=proof_identity, source=source_binding,
                 maximum_header_metadata_cells=64, maximum_cumulative_worksheet_XML_bytes=16 * 1024 * 1024,
                 maximum_cumulative_auxiliary_XML_bytes=1024 * 1024, additional_workbook_attempts=1, total_workbook_attempts_limit=2))
    m.write_json(adjudication_private / 'RAW_CELL_EVIDENCE.json', {'synthetic_raw_proof': True})
    m.write_json(adjudication_public / 'EXECUTION_LOCK.json', dict(identity=proof_identity, private_lock_sha=m.sha(adjudication_private / 'LOCK.json'),
                 source_private_lock_sha=snapshot['source_private_lock_sha'], old_STOP_certificate_sha=stop['old_STOP_certificate_sha'],
                 original_workbook_sha=file['sha256'], unit='F07', worksheet_row=5, old_target_index=3,
                 registered_headers=m.FIELD_HEADERS, **prior))
    ledger = dict(header_metadata_cells_decoded=3, resolved_target_cells=3, other_row_values_collected=0,
                  target_numeric_or_datetime_conversions=0, workbook_attempts=1, prior_workbook_attempts=1,
                  total_workbook_attempts=2, workbook_archives_opened=1, worksheet_XML_bytes=1000, auxiliary_XML_bytes=500)
    m.write_json(adjudication_public / 'ADJUDICATION.json', dict(status='STRUCTURAL_EMPTY_NON_OBSERVATION', unit='F07', old_target_index=3,
                 worksheet_row=5, identity=proof_identity, source_private_lock_sha=snapshot['source_private_lock_sha'],
                 old_STOP_certificate_sha=stop['old_STOP_certificate_sha'], original_workbook_sha=file['sha256'],
                 private_lock_sha=m.sha(adjudication_private / 'LOCK.json'), private_evidence_sha=m.sha(adjudication_private / 'RAW_CELL_EVIDENCE.json'),
                 **prior,
                 all_three_strictly_empty_no_formula=True, header_columns=dict(identifier='B', timestamp='D', capacity='F'),
                 target_cells={key: dict(address=column + '5', present=False, formula=False, style_only=False, strict_empty=True)
                               for key, column in dict(identifier='B', timestamp='D', capacity='F').items()},
                 ledger=ledger, old_STOP_preserved=True, first_failed_attempt_preserved=True,
                 original_rows_cohort_inputs_masks_modified=False, other_unread_columns_declared_empty=False,
                 fit_authorized=False, fits=0, Parquet_files_opened=0))
    m.write_json(adjudication_private / 'DONE.json', dict(status='STRUCTURAL_EMPTY_NON_OBSERVATION',
                 public_result_sha=m.sha(adjudication_public / 'ADJUDICATION.json')))
    m.write_json(adjudication_private / 'READ_LEDGER.json', ledger)
    bindings = m._bindings(source_private, public, adjudication_private)
    private, v2_public = tmp_path / 'v2', public / 'observation_product_v2'
    this_identity = dict(script_sha='a' * 64, protocol_sha='b' * 64, tests_sha='c' * 64, acceptance_sha='d' * 64)
    monkeypatch.setattr(m, 'identity', lambda: this_identity)
    lock = dict(identity=this_identity, **bindings, namespace=m.NAMESPACE, units=list(m.UNITS),
                new_rule_introduced_after_original_STOP=True, original_192_fit_plan='NEVER_START',
                successor_cumulative_actual_fit_attempt_cap=192, training_matrix_generated=False,
                targets_JSON_decoded=False, raw_or_Arrow_values_read=0, fits=0)
    m.write_json(private / 'LOCK.json', lock)
    m.write_json(v2_public / m.PUBLIC_LOCK, dict(lock, private_lock_sha=m.sha(private / 'LOCK.json'), single_attempt=True))
    return source_private, public, private, adjudication_private


def test_artificial_all32_run_pass_preserves_old_stop_and_public_verifier_is_public_only(tmp_path, monkeypatch):
    source_private, public, private, adjudication_private = artificial_stage(tmp_path, monkeypatch)
    before = (public / m.old.CERTIFICATE).read_bytes()
    original_read, original_sha = m.read_json, m.sha
    def no_raw_proof_decode(path):
        assert Path(path).name != 'RAW_CELL_EVIDENCE.json'
        return original_read(path)
    def no_arrow(path):
        assert Path(path).suffix != '.arrow'
        return original_sha(path)
    monkeypatch.setattr(m, 'read_json', no_raw_proof_decode); monkeypatch.setattr(m, 'sha', no_arrow)
    result = m.run(prefix_private=source_private, prefix_public=public, private=private, adjudication_private=adjudication_private)
    assert result['status'] == 'PASS' and result['structural_empty_non_observations'] == 1
    assert result['original_rows'] == 97 and result['capacity_observations'] == 96
    assert result['unit_summaries']['F07']['old_capacity_valid_mask_count'] == 3
    assert before == (public / m.old.CERTIFICATE).read_bytes()
    def public_only(path):
        assert Path(path).is_relative_to(public)
        return original_read(path)
    monkeypatch.setattr(m, 'read_json', public_only)
    assert m.verify_public_certificate_binding(public)['status'] == 'PASS'
    with pytest.raises(m.ObservationQualificationBlocked, match='V2_ALREADY_ATTEMPTED_NO_RETRY'):
        m.run(prefix_private=source_private, prefix_public=public, private=private, adjudication_private=adjudication_private)
    public_text = (public / 'observation_product_v2' / m.CERTIFICATE).read_text()
    assert '2025-01-01' not in public_text and 'artificial0.xlsx' not in public_text and 'rpt0' not in public_text


def test_changed_actual_result_or_old_stop_blocks_before_decode(tmp_path, monkeypatch):
    source_private, public, private, adjudication_private = artificial_stage(tmp_path, monkeypatch)
    result_path = public / 'structural_empty_adjudication_v2/ADJUDICATION.json'
    value = m.read_json(result_path); value['target_cells']['identifier']['formula'] = True; m.write_json(result_path, value)
    with pytest.raises(m.ObservationQualificationBlocked, match='THREE_CELL_FORMULA_OR_NONEMPTY_VALUE'):
        m.run(prefix_private=source_private, prefix_public=public, private=private, adjudication_private=adjudication_private)
    assert (private / 'FAILURE.json').exists() and (private / 'CLAIM.json').exists()
    with pytest.raises(m.ObservationQualificationBlocked, match='V2_ALREADY_ATTEMPTED_NO_RETRY'):
        m.run(prefix_private=source_private, prefix_public=public, private=private, adjudication_private=adjudication_private)


def test_missing_adjudication_done_is_not_actual_completion(tmp_path, monkeypatch):
    source_private, public, private, adjudication_private = artificial_stage(tmp_path, monkeypatch)
    (adjudication_private / 'DONE.json').unlink()
    with pytest.raises(m.ObservationQualificationBlocked, match='ACTUAL_ADJUDICATION_COMPLETION_REQUIRED'):
        m._bindings(source_private, public, adjudication_private)


def test_original_stop_cannot_be_relabelled_pass(tmp_path, monkeypatch):
    source_private, public, private, adjudication_private = artificial_stage(tmp_path, monkeypatch)
    path = public / m.old.CERTIFICATE; certificate = m.read_json(path); certificate['status'] = 'PASS'; m.write_json(path, certificate)
    with pytest.raises(m.ObservationQualificationBlocked, match='ORIGINAL_STOP_MUST_REMAIN'):
        m._bindings(source_private, public, adjudication_private)


@pytest.mark.parametrize('change', ['nonempty', 'prepared_only', 'shifted_address', 'duplicate_column', 'first_failure_changed'])
def test_only_actual_matching_semantic_three_field_proof_qualifies(tmp_path, monkeypatch, change):
    source_private, public, private, adjudication_private = artificial_stage(tmp_path, monkeypatch)
    path = public / 'structural_empty_adjudication_v2/ADJUDICATION.json'; value = m.read_json(path)
    if change == 'prepared_only':
        path.unlink()
    else:
        if change == 'nonempty': value['status'] = 'NONEMPTY_STOP'
        elif change == 'shifted_address': value['target_cells']['capacity']['address'] = 'F6'
        elif change == 'duplicate_column': value['header_columns']['capacity'] = 'B'
        else: value['first_attempt_failure_public_sha'] = '0' * 64
        m.write_json(path, value)
    with pytest.raises(m.ObservationQualificationBlocked):
        m._bindings(source_private, public, adjudication_private)


def test_prepare_is_hash_only_no_targets_decode_and_creates_no_fit_matrix(tmp_path, monkeypatch):
    source_private, public, private, adjudication_private = artificial_stage(tmp_path, monkeypatch)
    (private / 'LOCK.json').unlink(); (public / 'observation_product_v2' / m.PUBLIC_LOCK).unlink()
    accepted_path = tmp_path / 'ARTIFICIAL_ACCEPTANCE.json'
    expected = {str(Path(p).relative_to(m.ROOT)).replace('\\', '/'): m.sha(p) for p in (Path(m.__file__), m.TESTS, m.PROTOCOL)}
    m.write_json(accepted_path, dict(acceptance_pass=True, source_sha256=expected, actual_sklearn_fits=0))
    monkeypatch.setattr(m, 'ACCEPTANCE', accepted_path)
    original = m.read_json
    def no_target_decode(path):
        assert Path(path).name not in ('TARGETS.json', 'RAW_CELL_EVIDENCE.json')
        return original(path)
    monkeypatch.setattr(m, 'read_json', no_target_decode)
    result = m.prepare(prefix_private=source_private, prefix_public=public, private=private, adjudication_private=adjudication_private)
    assert result['fits'] == 0 and result['targets_JSON_decoded'] is False
    assert result['training_matrix_generated'] is False and result['original_192_fit_plan'] == 'NEVER_START'
    assert sorted(p.name for p in private.iterdir()) == ['LOCK.json']


def test_public_receipt_drift_cannot_pass_downstream_verification(tmp_path, monkeypatch):
    source_private, public, private, adjudication_private = artificial_stage(tmp_path, monkeypatch)
    result = m.run(prefix_private=source_private, prefix_public=public, private=private, adjudication_private=adjudication_private)
    assert result['status'] == 'PASS'
    path = public / 'provided_capacity_prefix_units/F32.json'
    value = m.read_json(path); value['artifact_sha256']['TARGETS.json'] = '0' * 64; m.write_json(path, value)
    with pytest.raises(m.ObservationQualificationBlocked, match='SOURCE_UNIT_PUBLIC_BINDING_CHANGED'):
        m.verify_public_certificate_binding(public)

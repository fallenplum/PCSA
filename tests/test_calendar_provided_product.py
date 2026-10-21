"""Synthetic-only calendar role/reader/first-four contracts. No model libraries."""
import copy
from datetime import date, timedelta
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import zipfile

import pytest


P = Path(__file__).resolve().parents[1] / 'scripts/autonomous_research_20261020/qualify_calendar_provided_product.py'
s = importlib.util.spec_from_file_location('calendar_provided_synthetic_only', P)
m = importlib.util.module_from_spec(s); sys.modules[s.name] = m; s.loader.exec_module(m)


def rows(days=(0, 30, 60, 90, 120, 180), qs=(100, 99, 98, 97, 96, 95)):
    first = date(2020, 1, 1)
    return [dict(row_key=str(k), **{m.COLS[0]: k, m.COLS[1]: (first + timedelta(days=d)).isoformat(),
              m.COLS[2]: d, m.COLS[3]: q}) for k, (d, q) in enumerate(zip(days, qs))]


def counter():
    return dict(summary_container_string_unescapes=0, selected_column_object_decodes=0)


def payload(records):
    selected = {col: {r['row_key']: r[col] for r in records} for col in m.COLS}
    selected['PRIVATE_UNUSED_FEATURE'] = {'0': 'INNER_UNSELECTED_DO_NOT_CONSTRUCT'}
    return json.dumps({'meta_data': {'PRIVATE_META': 'OUTER_META_DO_NOT_DECODE'}, 'summary_data': json.dumps(selected),
                       'comment': 'OUTER_COMMENT_DO_NOT_DECODE'}).encode()


def metadata_and_directory(group_sizes=(1, 2, 3, 5), pending=1):
    metadata = []; directory = []
    for group, n in enumerate(group_sizes):
        for k in range(n):
            cell = f'SYNTHETIC_PRIVATE_{group}_{k}'
            metadata.append(dict(Cell_type=f'TYPE_{group}', SOC='50', Temperature='24', Cell_id=cell,
                                 Cell_chemistry='X', Form_factor='pouch', Test_id=f'TEST_{group}',
                                 **{'Approximate Recording Frequency': 'monthly'}))
            directory.append(dict(name=f'sum/{cell}_sum.json', declared_bytes=1, compressed_bytes=1,
                                  crc32=1, compression_method=0, directory=False))
    for k in range(pending):
        x = dict(metadata[0]); x['Cell_id'] = f'PENDING_PRIVATE_{k}'; metadata.append(x)
    return metadata, directory


def configure_counts(monkeypatch, metadata, directory):
    monkeypatch.setattr(m, 'EXPECTED_REGISTERED', len(metadata)); monkeypatch.setattr(m, 'EXPECTED_PROVIDED', len(directory))


def test_static_roles_exact_small_group_rules_and_no_suffix_filter(monkeypatch):
    meta, directory = metadata_and_directory(); meta[0]['Cell_type'] += '_v2'
    configure_counts(monkeypatch, meta, directory); registry = m.static_registry(meta, directory)
    by = {r['metadata']['Cell_id']: r for r in registry}
    assert by[meta[0]['Cell_id']]['role'] == 'train'  # Provided _v2 is not excluded.
    assert sum(r['role'] == 'pending' for r in registry) == 1
    for group, n in enumerate((1, 2, 3, 5)):
        records = sorted((x for x in registry if x['member'] and x['metadata']['Test_id'] == f'TEST_{group}'), key=lambda x:x['order_hash'])
        expected = ['train'] if n == 1 else ['val', 'train'] if n == 2 else ['val', 'test'] + ['train'] * (n - 2)
        assert [x['role'] for x in records] == expected
        assert all(x['order_hash'] == hashlib.sha256((m.SALT + x['metadata']['Cell_id']).encode()).hexdigest() for x in records)


def test_registry_roles_independent_of_mapping_order_and_retains_pending(monkeypatch):
    meta, directory = metadata_and_directory((10,), pending=2); configure_counts(monkeypatch, meta, directory)
    first = m.static_registry(meta, directory); second = m.static_registry(meta[::-1], directory[::-1])
    assert {x['metadata']['Cell_id']: x['role'] for x in first} == {x['metadata']['Cell_id']: x['role'] for x in second}
    assert m.role_counts(first)['role_counts'] == dict(train=6, val=2, test=2, pending=2)


@pytest.mark.parametrize('change', ['duplicate_ID', 'duplicate_member', 'unknown_member', 'member_budget', 'total_budget'])
def test_registry_fails_before_payload_on_identity_or_budget(change, monkeypatch):
    meta, directory = metadata_and_directory((3,), 0); configure_counts(monkeypatch, meta, directory)
    if change == 'duplicate_ID': meta[1]['Cell_id'] = meta[0]['Cell_id']
    elif change == 'duplicate_member': directory.append(copy.deepcopy(directory[0]))
    elif change == 'unknown_member': directory[0]['name'] = 'sum/UNKNOWN_sum.json'
    elif change == 'member_budget': directory[0]['declared_bytes'] = m.MEMBER_CAP + 1
    else: monkeypatch.setattr(m, 'TOTAL_CAP', 1)
    with pytest.raises(m.ContractError): m.static_registry(meta, directory)


def test_selective_four_columns_skips_outer_values_and_unused_inner_object(monkeypatch):
    raw = payload(rows()); loads = m.json.loads; decoded = []
    def restricted(value, *a, **k):
        b = value if isinstance(value, bytes) else value.encode()
        assert b'OUTER_META_DO_NOT_DECODE' not in b and b'OUTER_COMMENT_DO_NOT_DECODE' not in b
        # Container unescape necessarily contains all inner text; it is not inner field interpretation.
        if b'INNER_UNSELECTED_DO_NOT_CONSTRUCT' in b: assert b[:1] == b'"'
        decoded.append(b); return loads(value, *a, **k)
    monkeypatch.setattr(m.json, 'loads', restricted)
    counts = counter(); result = m.parse_four_columns(raw, counts)
    assert result == rows() and counts == dict(summary_container_string_unescapes=1, selected_column_object_decodes=4)


def test_original_row_order_and_diag_gaps_are_not_compressed_or_sorted():
    data = rows(); keys = ['9', '2', '20', '1', '7', '0']
    for k, row in enumerate(data): row['row_key'] = keys[k]; row[m.COLS[0]] = k * 3
    parsed = m.parse_four_columns(payload(data), counter())
    inputs, targets, ledger = m.build_cell_product(parsed)
    assert inputs['source_row_keys'] == keys[:4] and inputs['prefix_eligible']
    assert inputs['provided_history_diag_num'] == [0, 3, 6, 9]
    assert ledger['diag_num_nonunit_forward_gaps'] == 5 and [x['source_row_key'] for x in targets['records']] == keys[4:]


@pytest.mark.parametrize('problem', ['short', 'zero_Q0', 'missing_fourth_Q', 'same_day', 'bad_date', 'days_mismatch'])
def test_first_four_failure_is_not_rescued_by_later_good_records(problem):
    data = rows()
    if problem == 'short': data = data[:3]
    elif problem == 'zero_Q0': data[0][m.COLS[3]] = 0
    elif problem == 'missing_fourth_Q': data[3][m.COLS[3]] = None
    elif problem == 'same_day': data[3][m.COLS[1]] = data[2][m.COLS[1]]; data[3][m.COLS[2]] = 60
    elif problem == 'bad_date': data[2][m.COLS[1]] = '2020-02-31'
    else: data[3][m.COLS[2]] = 90 / 7
    inputs, targets, ledger = m.build_cell_product(data)
    assert not inputs['prefix_eligible'] and inputs['anchor_ratio'] is None and ledger['prefix_reasons']
    assert not any(x['mask'] for x in targets['records'])


def test_future_values_dates_and_extra_maximum_do_not_change_prefix_or_normalization():
    data = rows(); original, _, _ = m.build_cell_product(data)
    changed = copy.deepcopy(data); changed[4][m.COLS[3]] = 1e6; changed[5][m.COLS[1]] = 'bad'; changed[5][m.COLS[2]] = None
    current, target, _ = m.build_cell_product(changed)
    assert current == original and current['anchor_ratio'] == .97
    assert current['capacity_history_ratio'] == [1, .99, .98, .97]
    assert target['records'][0]['capacity_ratio'] == 10000 and target['records'][0]['mask']
    assert not target['records'][1]['mask']


def test_future_masks_independent_duplicates_kept_horizon_and_calendar_units():
    data = rows(days=(0, 1, 2, 3, 3, 4, 4, 7308, 7309), qs=(100,) * 9)
    inputs, targets, ledger = m.build_cell_product(data); r = targets['records']
    assert inputs['history_span_days'] == 3
    assert [x['elapsed_days'] for x in r] == [0, 1, 1, 7305, 7306]
    assert [x['mask'] for x in r] == [False, True, True, True, False]
    assert ledger['positive_supported_duplicate_date_rows'] == 1
    assert ledger['window_support'] == dict(near=2, middle=0, long=0, extended=1)


def test_bad_future_capacity_and_day_alignment_are_per_row_not_global_filters():
    data = rows(); data[4][m.COLS[3]] = float('nan'); data[5][m.COLS[2]] = 999
    inputs, targets, ledger = m.build_cell_product(data)
    assert inputs['prefix_eligible'] and not any(x['mask'] for x in targets['records'])
    assert ledger['future_reason_counts']['FUTURE_CAPACITY_NOT_FINITE_POSITIVE'] == 1
    assert ledger['future_reason_counts']['FUTURE_PROVIDED_DAYS_DATE_MISMATCH'] == 1


def test_finite_positive_raw_capacity_ratio_overflow_explicitly_masks_without_clipping():
    data = rows(qs=(1e-308, 1e-308, 1e-308, 1e-308, 1e308, 1e-308))
    original = copy.deepcopy(data)
    inputs, targets, _ = m.build_cell_product(data)
    assert inputs['prefix_eligible'] and not targets['records'][0]['mask'] and targets['records'][1]['mask']
    assert targets['records'][0]['reasons'] == ['NUMERICAL_RATIO_NOT_FINITE']
    assert data == original and targets['records'][0]['provided_capacity'] == 1e308
    data[3][m.COLS[3]] = 1e308
    inputs, targets, _ = m.build_cell_product(data)
    assert not inputs['prefix_eligible'] and 'NUMERICAL_RATIO_NOT_FINITE' in inputs['prefix_reasons']
    assert not any(x['mask'] for x in targets['records'])


@pytest.mark.parametrize('role', ['test', 'pending'])
def test_sealed_or_pending_refused_before_archive_open(role):
    class ForbiddenArchive:
        def open(self, *args): raise AssertionError('sealed data reader was reached')
    record = dict(role=role, member={'name': 'never_open', 'declared_bytes': 10})
    counts = dict(member_open_attempts=0, returned_member_bytes=0, member_CRC_checks=0)
    with pytest.raises(m.ContractError, match='SEALED_TEST_OR_PENDING'):
        m.read_member(ForbiddenArchive(), record, counts, bytearray())
    assert counts['member_open_attempts'] == 0


def synthetic_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(m, 'ROOT', tmp_path)
    ar = tmp_path / 'archive'; mr = tmp_path / 'metadata'; ar.mkdir(); mr.mkdir()
    meta, _ = metadata_and_directory((5,), pending=1)
    raw = payload(rows()); directory = []
    with zipfile.ZipFile(ar / 'joule_declass_sum.zip', 'w') as z:
        for record in meta[:-1]: z.writestr(f"sum/{record['Cell_id']}_sum.json", raw)
    with zipfile.ZipFile(ar / 'joule_declass_sum.zip') as z: directory = m.directory_of(z)
    m.dump(ar / 'PRIVATE_DIRECTORY.json', directory); m.dump(mr / 'PRIVATE_STATIC_MAPPING.json', meta)
    monkeypatch.setattr(m, 'ARCHIVE_SHA', m.sha(ar / 'joule_declass_sum.zip'))
    monkeypatch.setattr(m, 'ARCHIVE_BYTES', (ar / 'joule_declass_sum.zip').stat().st_size)
    monkeypatch.setattr(m, 'DIRECTORY_SHA', m.sha(ar / 'PRIVATE_DIRECTORY.json')); monkeypatch.setattr(m, 'MAPPING_SHA', m.sha(mr / 'PRIVATE_STATIC_MAPPING.json'))
    configure_counts(monkeypatch, meta, directory)
    monkeypatch.setattr(m, 'identity', lambda: {'script_sha256': 'synthetic-only'})
    private = tmp_path / '.cache/product'; public = tmp_path / 'results/autonomous_research_20261020/product'
    return ar, mr, private, public


def test_synthetic_prepare_and_build_once_no_test_open_public_private_separation(tmp_path, monkeypatch):
    ar, mr, private, public = synthetic_environment(tmp_path, monkeypatch)
    original_open = zipfile.ZipFile.open
    monkeypatch.setattr(zipfile.ZipFile, 'open', lambda *a, **k: (_ for _ in ()).throw(AssertionError('prepare must not open members')))
    prep = m.prepare(ar, mr, private, public)
    assert prep['member_payload_opens'] == 0 and prep['observation_decodes'] == 0
    registry = json.loads((private / 'REGISTRY.json').read_bytes()); test_names = {r['member']['name'] for r in registry if r['role'] == 'test'}
    actual_opens = []
    def guarded(self, name, *a, **k):
        assert name not in test_names; actual_opens.append(name)
        return original_open(self, name, *a, **k)
    monkeypatch.setattr(zipfile.ZipFile, 'open', guarded)
    result = m.build(private, public, m.sha(public / 'EXECUTION_LOCK.json'))
    assert result['status'] == 'COMPLETE_SOURCE_QUALIFICATION_NO_TRAINING'
    assert len(actual_opens) == result['counters']['member_open_attempts'] == 4  # train3 + val1
    assert result['counters']['member_CRC_checks'] == 4 and result['counters']['test_member_opens'] == 0
    assert result['status_counts'] == dict(PREFIX_ELIGIBLE=4, SEALED_TEST_NOT_OPENED=1, PENDING_NOT_PROVIDED=1)
    assert result['counters']['fit_calls'] == result['counters']['optimizer_updates'] == 0
    for r in registry:
        out = private / r['alias']
        assert out.exists() is (r['role'] in ('train', 'val'))
        if out.exists(): assert (out / 'INPUT.json').exists() and (out / 'TARGETS.json').exists()
    published = (public / 'SOURCE_QUALIFICATION.json').read_bytes()
    assert b'\r' not in published and b'SYNTHETIC_PRIVATE' not in published and str(tmp_path).encode() not in published
    with pytest.raises(FileExistsError): m.build(private, public, m.sha(public / 'EXECUTION_LOCK.json'))


def test_mask_support_failure_retains_role_and_marks_condition_no_training_support(tmp_path, monkeypatch):
    ar, mr, private, public = synthetic_environment(tmp_path, monkeypatch)
    m.prepare(ar, mr, private, public)
    original = m.build_cell_product
    def ineligible(data):
        bad = copy.deepcopy(data); bad[0][m.COLS[3]] = 0
        return original(bad)
    monkeypatch.setattr(m, 'build_cell_product', ineligible)
    result = m.build(private, public, m.sha(public / 'EXECUTION_LOCK.json'))
    assert result['status_counts']['PREFIX_INELIGIBLE_RETAINED'] == 4
    assert result['role_counts'] == dict(train=3, val=1, test=1, pending=1)
    condition = next(iter(result['anonymous_conditions'].values()))
    assert not condition['eligible_train_prefix_exists'] and condition['supervised_train_points'] == 0


def test_valid_prefix_with_no_future_labels_is_retained_not_called_supervised_support(tmp_path, monkeypatch):
    ar, mr, private, public = synthetic_environment(tmp_path, monkeypatch)
    m.prepare(ar, mr, private, public)
    original = m.build_cell_product
    def no_future(data):
        data = copy.deepcopy(data)
        for row in data[4:]: row[m.COLS[3]] = 0
        return original(data)
    monkeypatch.setattr(m, 'build_cell_product', no_future)
    result = m.build(private, public, m.sha(public / 'EXECUTION_LOCK.json'))
    assert result['status_counts']['PREFIX_ELIGIBLE'] == 4
    condition = next(iter(result['anonymous_conditions'].values()))
    assert condition['eligible_train_prefix_exists'] and not condition['supervised_train_points_exist']
    assert not condition['eligible_train_with_future_supervision_exists']
    assert condition['eligible_train_with_future_supervision_cells'] == 0
    assert condition['supervised_train_points'] == 0

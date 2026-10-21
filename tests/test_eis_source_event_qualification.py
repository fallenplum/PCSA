"""Artificial data only: no real archive, reading scope, or numerical observation."""

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest


PROJECT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('own_eis_event_test_module', PROJECT / 'scripts/autonomous_research_20261020/qualify_eis_source_events.py')
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)


def counter():
    return {'numeric_scalar_parse_attempts': 0, 'numeric_scalar_parses_completed': 0}


def payload(kind, wrong=False):
    header = '\t'.join(q.HEADERS[kind]) + '\n'
    if wrong:
        return (header + '0\tNaN\t-3600\t0\t0\t0\t\n').encode()
    if kind == 'GCPL':
        return (header + '0\t4\t-3600\t0\t0\t0\t\n1\t3\t-3600\t1\t0\t0\t\n').encode()
    return (header + '100\t1\t-2\t0\t\n10\t2\t0\t1\t\n1\t3\t2\t2\t\n').encode()


def entries():
    out = []
    for cell, channel in [('SOURCE_ALPHA', '1'), ('SOURCE_BETA', '2')]:
        for block, formation, steps in [(0, True, [3, 4]), (2, False, range(1, 17))]:
            for step in steps:
                kind = 'GEIS' if (not formation and step % 2) or (formation and step == 4) else 'GCPL'
                name = f'raw-data/variable-discharge/{cell}/{cell}_{block:03d}{"a" if formation else ""}_{step:02d}_{kind}_CA{channel}.txt'
                out.append({'name': name, 'compressed_bytes': len(payload(kind)), 'declared_bytes': len(payload(kind)),
                            'crc32': 1, 'compression_method': 0, 'directory': False})
    return out


def header_selection(directory):
    out = []
    for item in directory:
        cell, block, formation, step, kind, _ = q.parsed_key(item)
        if formation or step <= 4:
            out.append({**item, 'cell': cell, 'block': block, 'formation': formation, 'step': step, 'kind': kind})
    return out


@pytest.fixture
def prepared_fixture(tmp_path, monkeypatch):
    """A tiny independent synthetic ZIP plus synthetic earlier-stage receipts."""
    monkeypatch.setattr(q, 'ROOT', tmp_path)
    archive_root, header_root = tmp_path / 'old_archive', tmp_path / 'old_headers'
    archive_root.mkdir(); header_root.mkdir()
    archive = archive_root / 'raw-data.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_STORED) as z:
        for index, item in enumerate(entries()):
            kind = q.parsed_key(item)[4]
            z.writestr(item['name'], payload(kind, wrong=index == 5))
    with zipfile.ZipFile(archive) as z:
        directory = q.directory_of(z)
    q.dump(archive_root / 'PRIVATE_DIRECTORY.json', directory)
    q.dump(header_root / 'PRIVATE_SELECTION.json', header_selection(directory))
    archive_sha = q.sha(archive)
    q.dump(header_root / 'PRIVATE_HEADER_RECEIPT.json', {'status': 'COMPLETE_HEADERS_ONLY', 'numeric_parses': 0,
        'member_payload_opens': 12, 'selection_sha256': q.sha(header_root / 'PRIVATE_SELECTION.json'), 'archive_sha256': archive_sha})
    q.dump(archive_root / 'ACQUISITION.json', {'status': 'COMPLETE_ARCHIVE_AND_DIRECTORY_ONLY',
        'bytes_received': archive.stat().st_size, 'actual_sha256': archive_sha, 'actual_md5': q.ARCHIVE_MD5,
        'directory_sha256': q.sha(archive_root / 'PRIVATE_DIRECTORY.json')})
    monkeypatch.setattr(q, 'ARCHIVE_SIZE', archive.stat().st_size)
    monkeypatch.setattr(q, 'ARCHIVE_SHA256', archive_sha)
    monkeypatch.setattr(q, 'HEADER_SELECTION_SHA256', q.sha(header_root / 'PRIVATE_SELECTION.json'))
    monkeypatch.setattr(q, 'HEADER_RECEIPT_SHA256', q.sha(header_root / 'PRIVATE_HEADER_RECEIPT.json'))
    private = tmp_path / '.cache' / 'event_case'
    public = tmp_path / 'results/autonomous_research_20261020/event_case'
    return archive_root, header_root, private, public


def test_missing_step_not_replaced_by_later_block():
    directory = entries(); headers = header_selection(directory)
    missing = directory[10]
    directory.remove(missing)
    later = dict(missing, name=missing['name'].replace('_002_', '_003_'))
    directory.append(later)
    with pytest.raises(q.QualificationError, match='MISSING_FIXED_EVENT'):
        q.select_events(directory, headers)


@pytest.mark.parametrize('other_channel', [False, True])
def test_duplicate_event_refuses_ambiguity(other_channel):
    directory = entries(); headers = header_selection(directory)
    other = dict(directory[10])
    if other_channel:
        other['name'] = other['name'].replace('_CA1.', '_CA8.')
    directory.append(other)
    with pytest.raises(q.QualificationError, match='DUPLICATE_EVENT'):
        q.select_events(directory, headers)


@pytest.mark.parametrize('budget', ['member', 'total'])
def test_budget_blocks_before_any_payload_open(prepared_fixture, monkeypatch, budget):
    ar, hr, private, public = prepared_fixture
    directory, headers, binding = q.source_binding(ar, hr)
    if budget == 'member':
        directory[10]['declared_bytes'] = q.MEMBER_CAP + 1
    else:
        for item in directory:
            item['declared_bytes'] = 1_000_000
    monkeypatch.setattr(q, 'source_binding', lambda *args: (directory, headers, binding))
    opens = []
    monkeypatch.setattr(zipfile.ZipFile, 'open', lambda *args, **kwargs: opens.append(1))
    with pytest.raises(q.QualificationError, match='BYTE_BUDGET'):
        q.prepare(ar, hr, private, public)
    assert opens == []
    failure = json.loads((private / 'PREPARE_FAILURE.json').read_text())
    assert failure['payload_opens'] == 0


@pytest.mark.parametrize('alteration', ['trailing', 'rename', 'bom'])
def test_exact_header_rejects_reinterpretation(alteration):
    body = payload('GEIS')
    if alteration == 'trailing':
        body = body.replace(b'time/s\t\n', b'time/s\n', 1)
    elif alteration == 'rename':
        body = body.replace(b'Re(Z)/Ohm', b'Re(Z)/mOhm', 1)
    else:
        body = b'\xef\xbb\xbf' + body
    with pytest.raises(q.QualificationError, match='HEADER'):
        q.parse_rows(body, 'GEIS', counter())


@pytest.mark.parametrize('value', ['nan', 'inf', 'not_a_number'])
def test_invalid_scalar_not_silently_masked(value):
    body = payload('GEIS').replace(b'100\t1\t', ('100\t' + value + '\t').encode(), 1)
    counts = counter()
    with pytest.raises(q.QualificationError):
        q.parse_rows(body, 'GEIS', counts)
    assert counts['numeric_scalar_parse_attempts'] == 2
    assert counts['numeric_scalar_parses_completed'] == 1


def test_clock_rollback_is_described_and_raw_values_preserved():
    array = np.array([[0., 4., -3600., 0., 0., 0.], [60., 3., -3600., 60., 0., 0.], [0., 3., -3600., 60., 0., 0.]])
    before = array.copy()
    stats = q.member_statistics(array, 'GCPL')
    np.testing.assert_array_equal(array, before)
    assert stats['clock_backward_pairs'] == 1 and not stats['time_modified']
    assert not stats['discharge_runs'][0]['integral_is_physical_exposure_certified']


def test_milliampere_seconds_integral_and_capacity_increment():
    array = q.parse_rows(payload('GCPL'), 'GCPL', counter())
    run = q.member_statistics(array, 'GCPL')['discharge_runs'][0]
    assert run['signed_record_order_trapezoid_mAh'] == pytest.approx(1.0)
    assert run['logged_capacity_increment_mAh'] == pytest.approx(1.0)
    assert run['last_logged_capacity_mAh'] == pytest.approx(1.0)


def test_contiguous_current_runs_not_merged_across_rest():
    array = np.array([[0, 4, 2, 0, 0, 1], [1, 4, 2, 0, 0, 1], [2, 4, 0, 0, 0, 1],
                      [3, 4, 3, 0, 0, 1], [4, 4, 3, 0, 0, 1]], dtype=float)
    stats = q.member_statistics(array, 'GCPL')
    assert [x['rows'] for x in stats['positive_current_runs']] == [2, 2]
    assert stats['target_last_negative_current_oxred0_capacity_mAh'] is None


def test_frequency_rows_repeats_signs_are_not_averaged():
    array = np.array([[10, 2, -1, 0], [1, 4, 0, 1], [10, 6, 1, 2], [1, 8, 2, 3]], dtype=float)
    before = array.copy(); stats = q.member_statistics(array, 'GEIS')
    assert stats['rows'] == 4 and stats['unique_frequencies'] == 2 and stats['repeated_frequency_rows'] == 2
    assert stats['minus_imaginary_sign_counts'] == {'negative': 1, 'zero': 1, 'positive': 2}
    np.testing.assert_array_equal(array, before)


def test_missing_component_retains_all_cycle_keys_and_no_clock_jump():
    selected = q.select_events(entries(), header_selection(entries()))
    arrays, records = {}, []
    for index, item in enumerate(selected):
        array = q.parse_rows(payload(item['kind']), item['kind'], counter())
        records.append({'statistics': q.member_statistics(array, item['kind'])})
        if index != 5:
            arrays[index] = array
    events = q.compare_events(selected, records, arrays)
    assert len(events['cycles']) == 8
    assert [x['cycle_in_block'] for x in events['cycles'][:4]] == [1, 2, 3, 4]
    assert events['cycles'][0]['complete_components'] == 3
    assert events['clock_boundaries'][4]['status'] == 'UNAVAILABLE_COMPONENT_NOT_SKIPPED'
    assert events['clock_boundaries'][5]['status'] == 'UNAVAILABLE_COMPONENT_NOT_SKIPPED'
    assert events['clock_boundaries'][0]['relation'] == 'within_formation'
    assert events['clock_boundaries'][1]['relation'] == 'formation_to_normal'
    assert events['clock_boundaries'][5]['relation'] == 'cross_cycle'


def test_grid_comparison_separates_exact_and_tolerance():
    selected = q.select_events(entries(), header_selection(entries()))
    a = q.parse_rows(payload('GEIS'), 'GEIS', counter())
    b = a.copy(); b[0, 0] += 1e-8
    arrays = {1: a, 2: b}
    records = [{'statistics': {'first_time_seconds': 0., 'last_time_seconds': 2.}} for _ in selected]
    pairs = q.compare_events(selected, records, arrays)['frequency_grid_pairs']
    assert len(pairs) == 1 and not pairs[0]['ordered_grid_exact'] and pairs[0]['ordered_grid_within_tolerance']


def test_fixed_set_run_keeps_failure_raw_other_members_and_private_only_values(prepared_fixture):
    ar, hr, private, public = prepared_fixture
    q.prepare(ar, hr, private, public)
    summary = q.run(private, public)
    assert summary['member_payload_open_attempts'] == 36
    assert summary['completed_members'] == 35 and summary['failed_members'] == 1
    assert summary['full_member_crc_checks'] == 36
    assert summary['planned_cycle_keys'] == 8 and summary['complete_cycle_keys'] == 7
    assert (private / 'M005.raw.bin').read_bytes() == payload('GCPL', wrong=True)
    assert not (private / 'M005.npz').exists()
    assert len(list(private.glob('M*.npz'))) == 35
    receipt = json.loads((private / 'PRIVATE_EVENT_RECEIPT.json').read_text())
    assert receipt['members'][5]['status'] == 'FAILED_MEMBER_RETAINED'
    public_bytes = (public / 'SOURCE_EVENT_QUALIFICATION.json').read_bytes()
    assert b'\r' not in public_bytes
    for text in ['SOURCE_ALPHA', 'SOURCE_BETA', 'capacity_mAh', str(ar), str(hr)]:
        assert text not in public_bytes.decode()
    assert summary['fit_calls'] == summary['forward_calls'] == summary['optimizer_updates'] == 0
    before = public_bytes
    with pytest.raises(FileExistsError):
        q.run(private, public)
    assert (public / 'SOURCE_EVENT_QUALIFICATION.json').read_bytes() == before


def test_changed_header_receipt_fails_before_opening_members(prepared_fixture):
    ar, hr, private, public = prepared_fixture
    q.prepare(ar, hr, private, public)
    with (hr / 'PRIVATE_HEADER_RECEIPT.json').open('a') as f:
        f.write(' ')
    with pytest.raises(q.QualificationError, match='HEADER_IDENTITY'):
        q.run(private, public)
    result = json.loads((public / 'SOURCE_EVENT_QUALIFICATION.json').read_text())
    assert result['member_payload_open_attempts'] == 0 and result['returned_bytes'] == 0


def test_crc_corruption_is_recorded_and_remaining_fixed_members_continue(prepared_fixture, monkeypatch):
    ar, hr, private, public = prepared_fixture
    archive = ar / 'raw-data.zip'
    with zipfile.ZipFile(archive) as z:
        info = z.infolist()[0]
        offset = info.header_offset + 30 + len(info.filename.encode()) + len(info.extra)
    with archive.open('r+b') as stream:
        stream.seek(offset); first = stream.read(1); stream.seek(offset); stream.write(bytes([first[0] ^ 1]))
    new_sha = q.sha(archive)
    acquisition = json.loads((ar / 'ACQUISITION.json').read_text()); acquisition['actual_sha256'] = new_sha
    q.dump(ar / 'ACQUISITION.json', acquisition)
    header = json.loads((hr / 'PRIVATE_HEADER_RECEIPT.json').read_text()); header['archive_sha256'] = new_sha
    q.dump(hr / 'PRIVATE_HEADER_RECEIPT.json', header)
    monkeypatch.setattr(q, 'ARCHIVE_SHA256', new_sha)
    monkeypatch.setattr(q, 'HEADER_RECEIPT_SHA256', q.sha(hr / 'PRIVATE_HEADER_RECEIPT.json'))
    q.prepare(ar, hr, private, public)
    summary = q.run(private, public)
    assert summary['member_payload_open_attempts'] == 36 and summary['failed_members'] == 2
    assert summary['full_member_crc_checks'] == 35
    receipt = json.loads((private / 'PRIVATE_EVENT_RECEIPT.json').read_text())
    assert receipt['members'][0]['error_type'] == 'BadZipFile'
    assert receipt['members'][35]['status'] == 'COMPLETE'

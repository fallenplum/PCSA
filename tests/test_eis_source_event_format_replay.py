"""Synthetic cached bytes only; no archive and no real source observations."""

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


PROJECT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('own_eis_format_replay_test_module', PROJECT / 'scripts/autonomous_research_20261020/replay_eis_source_event_format.py')
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)


def counts():
    return {'numeric_scalar_parse_attempts': 0, 'numeric_scalar_parses_completed': 0, 'numeric_rows_parsed': 0,
            'rows_without_trailing_empty': 0, 'rows_with_explicit_trailing_empty': 0}


def body(kind, trailing='mixed', bad=False):
    header = '\t'.join(q.HEADERS[kind]) + '\n'
    rows = ['0\t4\t-3600\t0\t0\t0', '1\t3\t-3600\t1\t0\t0'] if kind == 'GCPL' else ['100\t1\t-2\t0', '10\t2\t0\t1', '1\t3\t2\t2']
    if bad:
        rows[0] = rows[0].replace('\t4\t', '\tnan\t', 1)
    return (header + ''.join(row + ('\t' if trailing == 'all' or (trailing == 'mixed' and i) else '') + '\n' for i, row in enumerate(rows))).encode()


def selection():
    out = []
    for cell in ['ARTIFICIAL_ALPHA', 'ARTIFICIAL_BETA']:
        for block, formation, steps in [(0, True, [3, 4]), (2, False, range(1, 17))]:
            for step in steps:
                kind = 'GEIS' if (formation and step == 4) or (not formation and step % 2) else 'GCPL'
                out.append({'cell': cell, 'block': block, 'formation': formation, 'step': step, 'kind': kind,
                            'cycle_in_block': None if formation else (step - 1) // 4 + 1, 'declared_bytes': len(body(kind))})
    return out


@pytest.fixture
def synthetic_source(tmp_path, monkeypatch):
    monkeypatch.setattr(q, 'ROOT', tmp_path)
    source = tmp_path / '.cache/artificial_v1'
    source.mkdir(parents=True)
    selected = selection(); records = []; total = 0
    for index, item in enumerate(selected):
        data = body(item['kind'])
        (source / f'M{index:03d}.raw.bin').write_bytes(data)
        total += len(data)
        records.append({'member_index': index, 'kind': item['kind'], 'status': 'FAILED_MEMBER_RETAINED',
                        'returned_bytes': len(data), 'full_member_crc_checked': True,
                        'raw_sha256': hashlib.sha256(data).hexdigest(), 'error': 'ROW_WIDTH_OR_TRAILING_FIELD_AT_2'})
    q.dump(source / 'PRIVATE_SELECTION.json', selected)
    lock = {'identity': {'script_sha256': q.V1_SHA}, 'selection_sha256': q.sha(source / 'PRIVATE_SELECTION.json')}
    q.dump(source / 'PRIVATE_LOCK.json', lock)
    receipt = {'status': 'COMPLETE_FIXED_SET_WITH_MEMBER_FAILURES', 'member_payload_open_attempts': 36,
               'numeric_scalar_parse_attempts': 0, 'numeric_scalar_parses_completed': 0,
               'selection_sha256': lock['selection_sha256'], 'private_lock_sha256': q.sha(source / 'PRIVATE_LOCK.json'),
               'identity': lock['identity'], 'returned_bytes': total, 'members': records}
    q.dump(source / 'PRIVATE_EVENT_RECEIPT.json', receipt)
    monkeypatch.setattr(q, 'V1_RECEIPT_SHA', q.sha(source / 'PRIVATE_EVENT_RECEIPT.json'))
    monkeypatch.setattr(q, 'V1_LOCK_SHA', q.sha(source / 'PRIVATE_LOCK.json'))
    monkeypatch.setattr(q, 'EXPECTED_CACHED_BYTES', total)
    return source, tmp_path / '.cache/new_replay', tmp_path / 'results/autonomous_research_20261020/new_replay'


@pytest.mark.parametrize('kind', ['GCPL', 'GEIS'])
def test_both_optional_trailing_formats_same_values(kind):
    c1, c2, c3 = counts(), counts(), counts()
    a = q.parse_rows(body(kind, 'none'), kind, c1)
    b = q.parse_rows(body(kind, 'all'), kind, c2)
    c = q.parse_rows(body(kind), kind, c3)
    np.testing.assert_array_equal(a, b); np.testing.assert_array_equal(a, c)
    assert c1['rows_without_trailing_empty'] == len(a) and c2['rows_with_explicit_trailing_empty'] == len(a)
    assert c1['numeric_scalar_parses_completed'] == a.size
    if kind == 'GCPL':
        assert a[0, 2] == -3600 and a[-1, 3] == 1
    else:
        assert a[:, 2].tolist() == [-2, 0, 2]


@pytest.mark.parametrize('row', ['0\t4\t-3600\t0\t0', '0\t4\t-3600\t0\t0\t0\textra',
                                    '0\t4\t-3600\t0\t0\t0\t\t', '', '0\t4\t-3600\t0\t0\t0\t '])
def test_missing_required_extra_and_blank_rows_rejected(row):
    data = ('\t'.join(q.HEADERS['GCPL']) + '\n' + row + '\n').encode()
    with pytest.raises(q.ReplayError):
        q.parse_rows(data, 'GCPL', counts())


@pytest.mark.parametrize('token', ['', 'nan', 'inf', 'word'])
def test_required_scalar_not_filled_or_coerced(token):
    data = ('\t'.join(q.HEADERS['GEIS']) + '\n100\t' + token + '\t-2\t0\n').encode()
    with pytest.raises(q.ReplayError):
        q.parse_rows(data, 'GEIS', counts())


@pytest.mark.parametrize('data', [b'\xef\xbb\xbf', b'WRONG_HEADER\n'])
def test_bom_and_header_mismatch_not_relaxed(data):
    data = data + body('GEIS') if data.startswith(b'\xef') else data
    with pytest.raises(q.ReplayError, match='HEADER'):
        q.parse_rows(data, 'GEIS', counts())


def test_units_signs_order_and_rollback_stay_unchanged():
    data = ('\t'.join(q.HEADERS['GCPL']) + '\n0\t4\t-3600\t0\t0\t0\n60\t3\t-3600\t60\t0\t0\n0\t3\t-3600\t60\t0\t0\n').encode()
    array = q.parse_rows(data, 'GCPL', counts()); original = array.copy()
    stats = q.frozen_v1().member_statistics(array, 'GCPL')
    np.testing.assert_array_equal(array, original)
    assert array[:, 0].tolist() == [0, 60, 0] and stats['clock_backward_pairs'] == 1
    assert not stats['time_modified']


def test_missing_cycle_cannot_be_compressed():
    selected = selection(); del selected[10]
    with pytest.raises(q.ReplayError, match='SOURCE_SET_COUNT'):
        q.validate_selection(selected)
    selected = selection(); selected[10]['cycle_in_block'] = 1
    with pytest.raises(q.ReplayError, match='CYCLE_KEY'):
        q.validate_selection(selected)


def test_prepare_only_hashes_and_never_numeric_parses(synthetic_source, monkeypatch):
    source, private, public = synthetic_source
    monkeypatch.setattr(q, 'parse_rows', lambda *args: pytest.fail('numeric parse during prepare'))
    result = q.prepare(source, private, public)
    assert result['numeric_scalar_parse_attempts'] == 0 and result['new_ZIP_member_opens'] == 0
    assert not (private / 'CLAIM.json').exists()


def test_tampered_cache_rejected_before_any_numeric_parse(synthetic_source, monkeypatch):
    source, private, public = synthetic_source
    q.prepare(source, private, public)
    original = (source / 'M035.raw.bin').read_bytes()
    (source / 'M035.raw.bin').write_bytes(original.replace(b'3600', b'3601', 1))
    monkeypatch.setattr(q, 'parse_rows', lambda *args: pytest.fail('parsed before all hashes passed'))
    with pytest.raises(q.ReplayError, match='RAW_SHA'):
        q.run(private, public)
    failure = json.loads((private / 'PRIVATE_REPLAY_RECEIPT.json').read_text())
    assert failure['numeric_scalar_parse_attempts'] == 0 and failure['members'] == []


def test_bad_v1_receipt_or_crc_flag_cannot_be_waived(synthetic_source, monkeypatch):
    source, private, public = synthetic_source
    rp = source / 'PRIVATE_EVENT_RECEIPT.json'; d = json.loads(rp.read_text()); d['members'][0]['full_member_crc_checked'] = False
    q.dump(rp, d); monkeypatch.setattr(q, 'V1_RECEIPT_SHA', q.sha(rp))
    with pytest.raises(q.ReplayError, match='CRC_FORMAT_FAILURE'):
        q.prepare(source, private, public)


def test_full_artificial_cache_run_has_no_v1_parser_run_or_zip_calls(synthetic_source, monkeypatch):
    source, private, public = synthetic_source
    q.prepare(source, private, public)
    old = q.frozen_v1()
    for name in ['parse_rows', 'run', 'read_member', 'source_binding', 'select_events']:
        monkeypatch.setattr(old, name, lambda *args: pytest.fail('V1 parser/reader entry called'))
    original_zip = old.zipfile.ZipFile
    output_zip_writes = []

    def only_output_writes(file, *args, **kwargs):
        mode = kwargs.get('mode', args[0] if args else 'r')
        assert mode == 'w', 'an input ZIP was reopened'
        assert Path(file).parent == private
        output_zip_writes.append(1)
        return original_zip(file, *args, **kwargs)

    monkeypatch.setattr(old.zipfile, 'ZipFile', only_output_writes)
    monkeypatch.setattr(q, 'frozen_v1', lambda: old)
    result = q.run(private, public)
    assert result['completed_members'] == 36 and result['failed_members'] == 0
    assert result['planned_cycle_keys'] == result['complete_cycle_keys'] == 8
    assert result['numeric_scalar_parse_attempts'] > 0 and result['v1_status_preserved'] == 'COMPLETE_FIXED_SET_WITH_MEMBER_FAILURES'
    assert result['new_ZIP_member_opens'] == result['new_CRC_checks'] == result['fit_calls'] == result['forward_calls'] == 0
    output = (public / 'SOURCE_EVENT_FORMAT_REPLAY.json').read_bytes()
    assert b'\r' not in output
    for secret in ['ARTIFICIAL_ALPHA', 'ARTIFICIAL_BETA', str(source), 'capacity_mAh']:
        assert secret not in output.decode()
    assert len(list(private.glob('R*.npz'))) == 36
    assert len(output_zip_writes) == 36
    with pytest.raises(FileExistsError):
        q.run(private, public)
    assert (public / 'SOURCE_EVENT_FORMAT_REPLAY.json').read_bytes() == output


def test_bad_member_kept_and_future_cycles_not_shifted(synthetic_source, monkeypatch):
    source, private, public = synthetic_source
    index = 5; p = source / f'M{index:03d}.raw.bin'; data = body('GCPL', bad=True); p.write_bytes(data)
    sp = source / 'PRIVATE_SELECTION.json'; selected = json.loads(sp.read_text()); selected[index]['declared_bytes'] = len(data); q.dump(sp, selected)
    lp = source / 'PRIVATE_LOCK.json'; lock = json.loads(lp.read_text()); lock['selection_sha256'] = q.sha(sp); q.dump(lp, lock)
    rp = source / 'PRIVATE_EVENT_RECEIPT.json'; d = json.loads(rp.read_text())
    delta = len(data) - d['members'][index]['returned_bytes']; d['returned_bytes'] += delta
    d['members'][index].update(returned_bytes=len(data), raw_sha256=hashlib.sha256(data).hexdigest())
    d.update(selection_sha256=q.sha(sp), private_lock_sha256=q.sha(lp)); q.dump(rp, d)
    monkeypatch.setattr(q, 'V1_LOCK_SHA', q.sha(lp)); monkeypatch.setattr(q, 'V1_RECEIPT_SHA', q.sha(rp))
    monkeypatch.setattr(q, 'EXPECTED_CACHED_BYTES', d['returned_bytes'])
    q.prepare(source, private, public); result = q.run(private, public)
    assert result['completed_members'] == 35 and result['failed_members'] == 1
    assert result['planned_cycle_keys'] == 8 and result['complete_cycle_keys'] == 7
    assert (private / 'R005.raw.bin').read_bytes() == data
    events = json.loads((private / 'PRIVATE_EVENT_COMPARISONS.json').read_text())
    assert [x['cycle_in_block'] for x in events['cycles'][:4]] == [1, 2, 3, 4]
    assert events['cycles'][0]['complete_components'] == 3
    assert events['clock_boundaries'][5]['status'] == 'UNAVAILABLE_COMPONENT_NOT_SKIPPED'


def test_member_budget_fails_before_cached_body_read():
    selected = selection(); selected[0]['declared_bytes'] = q.MEMBER_CAP + 1
    with pytest.raises(q.ReplayError, match='MEMBER_CACHE_BYTE_BUDGET'):
        q.validate_selection(selected)

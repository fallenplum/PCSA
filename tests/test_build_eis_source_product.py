"""Artificial records and archives only: no source data, scaler, model, or fit."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/autonomous_research_20261020/build_eis_source_product.py'
spec = importlib.util.spec_from_file_location('synthetic_eis_product', SCRIPT)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)


def runs(mask):
    groups = []
    for k in np.flatnonzero(mask):
        if groups and groups[-1][-1] == k - 1:
            groups[-1].append(k)
        else:
            groups.append([k])
    return [np.asarray(x) for x in groups]


def gcpl(currents=(0, 2, 4, 0, 8, 10, 0), capacity=30):
    out = np.zeros((len(currents), 6), dtype=float)
    out[:, 0] = np.arange(len(currents)); out[:, 1] = 3.5
    out[:, 2] = currents; out[:, 3] = capacity
    return out


def eis():
    return np.column_stack((np.geomspace(1e4, 0.1, 57), np.arange(57) / 10, np.arange(57) / 20, np.arange(57)))


def full_support(n=24):
    out = m.empty_product(n, eis()[:, 0])
    out['prefix_q'][:] = 30; out['prefix_q_mask'][:] = True
    out['eis_mask'][:] = True
    out['future_actions'][:] = 4; out['future_actions_mask'][:] = True
    out['targets'][:] = 25; out['target_mask'][:] = True
    return out


def test_charge_sample_mean_and_discharge_median_are_distinct_rules():
    assert m.extract_gcpl(gcpl(), 'charge', runs)['currents_mA'] == [3, 9]
    d = m.extract_gcpl(gcpl((0, -2, -3, -100, 0), capacity=0), 'discharge', runs)
    assert d['discharge_current_mA'] == 3 and d['capacity_mAh'] == 0 and d['capacity_supported']


@pytest.mark.parametrize('times', [(0, 1, 1, 3), (0, 2, 1, 3)])
def test_clock_equal_or_rollback_is_not_repaired(times):
    x = gcpl((0, -3, -3, 0)); x[:, 0] = times
    assert m.extract_gcpl(x, 'discharge', runs)['reason'] == 'GCPL_CLOCK_NOT_STRICTLY_INCREASING'


@pytest.mark.parametrize('current,role', [((0, 2, 0), 'charge'), ((1, 0, 2, 0, 3), 'charge'), ((-1, 0, -2), 'discharge')])
def test_ambiguous_current_runs_are_unsupported(current, role):
    assert not m.extract_gcpl(gcpl(current), role, runs)['supported']


def test_negative_capacity_does_not_remove_supported_current():
    x = m.extract_gcpl(gcpl((0, -3, -3, 0), -1), 'discharge', runs)
    assert x['supported'] and not x['capacity_supported'] and x['discharge_current_mA'] == 3


def test_eis_order_sign_and_grid_are_preserved_without_interpolation():
    x = eis(); before = x.copy()
    assert m.extract_eis(x, x[:, 0]) == {'supported': True, 'frequency_grid_exact': True}
    nearby = x.copy(); nearby[:, 0] *= 1 + 1e-10
    assert m.extract_eis(nearby, x[:, 0])['supported']
    assert not m.extract_eis(x[::-1], x[:, 0])['supported']
    bad = x.copy(); bad[1, 0] = bad[0, 0]
    assert not m.extract_eis(bad, x[:, 0])['supported']
    assert np.array_equal(x, before)


def test_eis_clock_and_positive_frequency_are_required():
    x = eis(); x[1, 3] = 0
    assert not m.extract_eis(x, eis()[:, 0])['supported']
    x = eis(); x[0, 0] = 0
    assert not m.extract_eis(x, eis()[:, 0])['supported']


def test_missing_fixed_cycles_are_not_compressed_and_last_anchor_is_used():
    p = full_support(); p['prefix_q_mask'][0, 1:5] = False; p['prefix_q_mask'][0, 20] = False
    p['prefix_q'][0, 19] = 29
    s = m.finalize_support(p)
    assert s['all_source_cells_qualified'] and p['anchor_cycle'][0] == 19 and p['anchor_q'][0] == 29
    assert np.array_equal(p['prefix_cycle_keys'], np.arange(21))
    assert not p['prefix_q_mask'][0, 1:5].any()


def test_gate_is_all_24_with_fixed_minima_and_q0_optional():
    p = full_support(); p['prefix_q_mask'][:, 0] = False
    p['prefix_q_mask'][:, 1:9] = False
    p['target_mask'][:, 48:] = False
    assert m.finalize_support(p)['all_source_cells_qualified']
    p['prefix_q_mask'][5, 9] = False
    assert not m.finalize_support(p)['all_source_cells_qualified'] and len(p['prefix_q']) == 24
    assert m.finalize_support(full_support(23))['all_source_cells_qualified'] is False


def test_zero_targets_retained_and_future_missing_action_support_is_prefix_based():
    p = full_support(); p['targets'][0, 0] = 0; p['future_actions_mask'][0, 50, 0] = False
    s = m.finalize_support(p)
    assert s['zero_targets_retained'] == 1 and p['conditional_query_mask'][0, :50].all()
    assert not p['conditional_query_mask'][0, 50:].any()
    assert s['conditional_query_support_count_histogram']['50'] == 1


def test_future_target_and_query_tail_changes_do_not_modify_legal_inputs():
    p = full_support(); original = m.prefix_inputs(p); query = m.query_action_prefix(p, 0, 3)
    p['targets'][:] = 1e6; p['future_actions'][0, 3:] = 999
    for k, value in original.items():
        assert np.array_equal(value, m.prefix_inputs(p)[k])
    assert np.array_equal(query, m.query_action_prefix(p, 0, 3))
    with pytest.raises(m.ProductError, match='FUTURE_OR_UNAUTHORIZED_EIS'):
        m.ingest(p, 0, {'kind': 'GEIS', 'formation': False, 'block': 8, 'step': 1}, eis(), {'supported': True})
    p['future_actions_mask'][0, 1, 0] = False
    with pytest.raises(m.ProductError, match='QUERY_CONDITIONS_UNSUPPORTED'):
        m.query_action_prefix(p, 0, 3)


def fake_metadata():
    directory, cohort, role_cells = [], {'cells': []}, []
    for ci in range(24):
        name, channel = f'SYNTHETIC_{ci:02d}', str(ci // 3)
        cohort['cells'].append({'cell': name, 'alias': f'F{ci:02d}', 'channels_from_all_matching_filenames': [channel]})
        keys = [(0, True, 3, 'GCPL')] + [(b, False, s, 'GEIS' if s % 2 else 'GCPL') for b in range(2, 31) for s in range(1, 17) if s % 2 == 0 or (b == 7 and s == 1)]
        required = []
        for block, formation, step, kind in keys:
            filename = f'raw-data/variable-discharge/{name}/{name}_{block:03d}{"a" if formation else ""}_{step:02d}_{kind}_CA{channel}.txt'
            member = {'name': filename, 'compressed_bytes': 1, 'declared_bytes': 1, 'crc32': 1, 'compression_method': 0, 'directory': False}
            directory.append(member)
            required.append({'block': block, 'formation': formation, 'step': step, 'kind': kind,
                             'provided_record_cycle': None if formation else (block - 2) * 4 + (step - 1) // 4 + 1,
                             'candidate_count': 1, 'members': [member]})
        role_cells.append({'cell': name, 'required_roles': required})
    return directory, cohort, {'source_cells': 24, 'cells': role_cells, 'cohort_order_unchanged': True}


def test_metadata_has_fixed_5616_roles_and_does_not_filter_missing_cell():
    d, c, r = fake_metadata(); r['cells'][0]['required_roles'][1].update(candidate_count=0, members=[])
    selected, cells = m.metadata_selection(d, c, r)
    assert len(selected) == 5616 and len(cells) == 24 and not selected[1]['members']


@pytest.mark.parametrize('violation', ['duplicate', 'source', 'future_eis', 'member_cap', 'total_cap', 'cohort'])
def test_metadata_rejects_out_of_contract_before_payload(violation, monkeypatch):
    d, c, r = fake_metadata()
    if violation == 'duplicate':
        d.append(d[0].copy())
    elif violation == 'source':
        name = r['cells'][0]['required_roles'][0]['members'][0]['name']
        r['cells'][0]['required_roles'][0]['members'][0]['name'] = name.replace('variable-discharge', 'fixed-discharge')
    elif violation == 'future_eis':
        r['cells'][0]['required_roles'][3]['kind'] = 'GEIS'
    elif violation == 'member_cap':
        r['cells'][0]['required_roles'][0]['members'][0]['declared_bytes'] = m.MEMBER_CAP + 1
    elif violation == 'total_cap':
        monkeypatch.setattr(m, 'TOTAL_CAP', 2)
    else:
        c['cells'].pop()
    with pytest.raises(m.ProductError):
        m.metadata_selection(d, c, r)


def test_read_role_crc_failure_keeps_returned_partial_bytes(tmp_path):
    path = tmp_path / 'bad.zip'; body = b'artificial-only'
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_STORED) as z:
        z.writestr('one', body)
    raw = bytearray(path.read_bytes()); start = raw.index(body); raw[start] ^= 1; path.write_bytes(raw)
    counts = {'new_ZIP_member_open_attempts': 0, 'returned_member_bytes': 0, 'full_member_CRC_checks': 0}
    record = {'returned_bytes': 0}; retained = bytearray()
    with zipfile.ZipFile(path) as z, pytest.raises(zipfile.BadZipFile):
        m.read_role(z, {'name': 'one', 'declared_bytes': len(body)}, counts, record, retained)
    assert counts['new_ZIP_member_open_attempts'] == 1 and counts['full_member_CRC_checks'] == 0
    assert record['returned_bytes'] == len(retained)


def write_payload(kind, charge):
    header = {'GCPL': 'time/s\tEcell/V\t<I>/mA\tCapacity/mA.h\tP/W\tox/red\t\n',
              'GEIS': 'freq/Hz\tRe(Z)/Ohm\t-Im(Z)/Ohm\ttime/s\t\n'}[kind]
    values = eis() if kind == 'GEIS' else gcpl() if charge else gcpl((0, -3, -3, 0))
    return (header + ''.join('\t'.join(str(x) for x in row) + '\n' for row in values)).encode()


def synthetic_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(m, 'ROOT', tmp_path)
    ar, mr, vr = (tmp_path / name for name in ('archive', 'metadata', 'reference'))
    for path in (ar, mr, vr):
        path.mkdir()
    _, cohort, roles = fake_metadata()
    with zipfile.ZipFile(ar / 'raw-data.zip', 'w', compression=zipfile.ZIP_STORED) as z:
        for cell in roles['cells']:
            for e in cell['required_roles']:
                charge = not e['formation'] and e['step'] % 4 == 2
                z.writestr(e['members'][0]['name'], write_payload(e['kind'], charge))
    with zipfile.ZipFile(ar / 'raw-data.zip') as z:
        directory = m.directory_of(z)
    byname = {x['name']: x for x in directory}
    for cell in roles['cells']:
        for e in cell['required_roles']:
            e['members'] = [byname[e['members'][0]['name']]]
    m.dump(ar / 'PRIVATE_DIRECTORY.json', directory)
    archive_sha = m.sha(ar / 'raw-data.zip')
    monkeypatch.setattr(m, 'ARCHIVE_SHA', archive_sha); monkeypatch.setattr(m, 'ARCHIVE_SIZE', (ar / 'raw-data.zip').stat().st_size)
    m.dump(ar / 'ACQUISITION.json', {'status': 'COMPLETE_ARCHIVE_AND_DIRECTORY_ONLY', 'actual_sha256': archive_sha,
                                   'bytes_received': m.ARCHIVE_SIZE, 'directory_sha256': m.sha(ar / 'PRIVATE_DIRECTORY.json')})
    cohort['source_identity'] = {'saved_directory_sha256': m.sha(ar / 'PRIVATE_DIRECTORY.json')}
    m.dump(mr / 'SOURCE_COHORT_METADATA.json', cohort)
    roles['source_cohort_metadata_sha256'] = m.sha(mr / 'SOURCE_COHORT_METADATA.json')
    m.dump(mr / 'PROPOSED_PRODUCT_ROLE_METADATA.json', roles)
    monkeypatch.setattr(m, 'COHORT_SHA', m.sha(mr / 'SOURCE_COHORT_METADATA.json'))
    monkeypatch.setattr(m, 'ROLE_METADATA_SHA', m.sha(mr / 'PROPOSED_PRODUCT_ROLE_METADATA.json'))
    np.savez_compressed(vr / 'R001.npz', values=eis())
    m.dump(vr / 'PRIVATE_LOCK.json', {'synthetic': True})
    m.dump(vr / 'PRIVATE_REPLAY_RECEIPT.json', {'status': 'COMPLETE_CACHE_FORMAT_REPLAY', 'identity': {'script_sha256': m.V2_SHA},
           'private_lock_sha256': m.sha(vr / 'PRIVATE_LOCK.json'), 'members': [{}, {'member_index': 1, 'kind': 'GEIS', 'status': 'COMPLETE', 'array_sha256': m.sha(vr / 'R001.npz')}]})
    monkeypatch.setattr(m, 'V2_RECEIPT_SHA', m.sha(vr / 'PRIVATE_REPLAY_RECEIPT.json'))
    monkeypatch.setattr(m, 'V2_LOCK_SHA', m.sha(vr / 'PRIVATE_LOCK.json'))
    monkeypatch.setattr(m, 'identity', lambda: {'script_sha256': 'synthetic-only', 'test_sha256': 'synthetic-only', 'protocol_sha256': 'synthetic-only'})
    private = tmp_path / '.cache/test_product'; public = tmp_path / 'results/autonomous_research_20261020/test_product'
    return ar, mr, vr, private, public


def test_artificial_full_prepare_run_once_crc_private_public_contract(tmp_path, monkeypatch):
    ar, mr, vr, private, public = synthetic_environment(tmp_path, monkeypatch)
    fresh = m.fresh_archive_hash; fresh_calls = []
    monkeypatch.setattr(m, 'fresh_archive_hash', lambda p: (fresh_calls.append(p), fresh(p))[1])
    original_load = np.load
    monkeypatch.setattr(np, 'load', lambda *a, **k: (_ for _ in ()).throw(AssertionError('prepare must not load arrays')))
    prepared = m.prepare(ar, mr, vr, private, public)
    assert prepared['new_ZIP_member_opens'] == 0 and prepared['numeric_scalar_parse_attempts'] == 0 and len(fresh_calls) == 1
    monkeypatch.setattr(np, 'load', original_load)
    monkeypatch.setattr(m, 'fresh_archive_hash', lambda p: (_ for _ in ()).throw(AssertionError('run must not rehash entire zip')))
    result = m.run(private, public)
    assert result['status'] == 'PASS_FIXED_SOURCE_DATA_PRODUCT' and result['source_cells'] == 24
    assert result['new_ZIP_member_open_attempts'] == result['full_member_CRC_checks'] == 5616
    assert result['reference_numeric_loads'] == 1 and result['roles_processed'] == 5616
    assert result['fit_calls'] == result['forward_calls'] == result['optimizer_updates'] == 0
    assert result['all_source_cells_qualified'] and result['conditional_queries_supported_total'] == 24 * 96
    assert sum(1 for _ in (private / 'PRIVATE_ROLE_LEDGER.jsonl').open(encoding='utf-8')) == 5616
    with np.load(private / 'PRODUCT.npz', allow_pickle=False) as saved:
        assert saved['prefix_q'].shape == (24, 21) and saved['eis_mask'].shape == (24, 57, 2)
        assert saved['target_mask'].all() and saved['cell_qualification'].all()
    publicbytes = (public / 'SOURCE_PRODUCT_QUALIFICATION.json').read_bytes()
    assert b'\r' not in publicbytes and b'SYNTHETIC_00' not in publicbytes and str(tmp_path).encode() not in publicbytes
    assert not list(public.glob('*.npz')) and not list(private.glob('UNSUPPORTED*'))
    with pytest.raises(FileExistsError):
        m.run(private, public)


def test_identity_mutation_stops_before_payload(tmp_path, monkeypatch):
    ar, mr, vr, private, public = synthetic_environment(tmp_path, monkeypatch)
    m.prepare(ar, mr, vr, private, public)
    selection = private / 'PRIVATE_SELECTION.json'; selection.write_bytes(selection.read_bytes() + b' ')
    with pytest.raises(m.ProductError, match='PRODUCT_SELECTION_CHANGED'):
        m.run(private, public)
    receipt = json.loads((private / 'PRIVATE_PRODUCT_RECEIPT.json').read_bytes())
    assert receipt['new_ZIP_member_open_attempts'] == 0 and receipt['reference_numeric_loads'] == 0
    assert receipt['status'] == 'STOP_NO_RETRY'

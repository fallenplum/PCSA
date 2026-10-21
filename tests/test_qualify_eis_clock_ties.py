"""Artificial cached records only; no source data or model calls."""
import copy
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest


P = Path(__file__).resolve().parents[1] / 'scripts/autonomous_research_20261020/qualify_eis_clock_ties.py'
spec = importlib.util.spec_from_file_location('synthetic_eis_clock_ties', P)
m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m)


def array(n=8):
    x = np.zeros((n, 6)); x[:, 0] = np.arange(n); x[3, 0] = x[2, 0]
    x[:, 1] = 3.5; x[1:-1, 2] = -np.arange(1, n - 1); x[:, 3] = np.arange(n)
    return x


def role():
    return dict(role_index=1299, cell_index=5, block=17, formation=False, step=16, kind='GCPL', cycle=64,
                returned_bytes=m.RAW_BYTES, crc_passed=True, status='UNSUPPORTED_FIXED_RULE', parsed_rows=m.EXPECTED_ROWS,
                description=dict(supported=False, reason='GCPL_CLOCK_NOT_STRICTLY_INCREASING', clock_backward_pairs=0, clock_equal_pairs=1))


def product():
    builder, _ = m.dependencies()
    p = builder.empty_product(24, np.geomspace(1e4, .1, 57))
    p['prefix_q'][:] = 30; p['prefix_q_mask'][:] = True
    p['prefix_q_mask'][:4, 1:5] = False
    p['past_actions'][:] = 4; p['past_actions_mask'][:] = True
    p['eis'][:] = np.arange(114).reshape(57, 2); p['eis_mask'][:] = True
    p['future_actions'][:] = 4; p['future_actions_mask'][:] = True
    p['targets'][:] = 25; p['target_mask'][:] = True
    p['targets'][5, 43] = 0; p['target_mask'][5, 43] = False
    p['future_actions'][5, 43, 2] = 0; p['future_actions_mask'][5, 43, 2] = False
    for cell in (2, 6):
        p['target_mask'][cell, -1] = False; p['future_actions_mask'][cell, -1] = False
    builder.finalize_support(p)
    return p, builder


def test_equal_time_retains_original_rows_and_uses_declared_nonintegral_statistics():
    x = array(); before = x.copy(); result = m.adjudicate_array(x)
    assert result['discharge_current_mA'] == 3.5 and result['capacity_mAh'] == 6
    assert result['rows'] == 8 and result['discharge_run_rows'] == 6
    assert result['clock_equal_pairs'] == 1 and result['clock_backward_pairs'] == 0
    assert m.same_array_bytes(before, x)


@pytest.mark.parametrize('problem', ['rollback', 'no_tie', 'two_ties', 'two_runs', 'no_run', 'negative', 'nonfinite', 'missing_column'])
def test_no_further_semantic_relaxation(problem):
    x = array()
    if problem == 'rollback': x[3, 0] = 1
    elif problem == 'no_tie': x[3, 0] = 3
    elif problem == 'two_ties': x[5, 0] = x[4, 0]
    elif problem == 'two_runs': x[4, 2] = 0
    elif problem == 'no_run': x[:, 2] = 0
    elif problem == 'negative': x[-2, 3] = -1
    elif problem == 'nonfinite': x[0, 4] = np.nan
    else: x = x[:, :5]
    with pytest.raises(m.TieError): m.adjudicate_array(x)


def test_zero_capacity_is_an_observation_not_filled_missing():
    x = array(); x[-2, 3] = 0
    assert m.adjudicate_array(x)['capacity_mAh'] == 0


def test_only_four_primitive_entries_change_empty_files_remain_missing():
    old, builder = product(); before = {k: v.copy() for k, v in old.items()}
    assert int(old['cell_qualification'].sum()) == 23
    new, support = m.apply_one_role(old, role(), m.adjudicate_array(array()), builder.finalize_support)
    assert support['all_source_cells_qualified'] and support['qualified_cells'] == 24
    assert support['conditional_query_support_count_histogram'] == {'96': 22, '95': 2}
    assert not new['target_mask'][2, -1] and not new['target_mask'][6, -1]
    assert new['target_mask'][5, 43] and new['future_actions_mask'][5, 43, 2]
    for key in before:
        assert m.same_array_bytes(old[key], before[key])
        if key not in m.DERIVED | {'targets', 'target_mask', 'future_actions', 'future_actions_mask'}:
            assert m.same_array_bytes(new[key], before[key])


def test_unauthorized_location_and_preexisting_support_are_refused():
    old, builder = product(); wrong = role(); wrong['cycle'] = 63
    with pytest.raises(m.TieError, match='ONLY_FIXED_SOURCE_ROLE_ALLOWED'):
        m.apply_one_role(old, wrong, m.adjudicate_array(array()), builder.finalize_support)
    old['target_mask'][5, 43] = True
    with pytest.raises(m.TieError, match='SOURCE_ROLE_MUST_BE_UNSUPPORTED'):
        m.apply_one_role(old, role(), m.adjudicate_array(array()), builder.finalize_support)


def test_unrelated_primitive_mutation_is_detected():
    old, builder = product()
    def bad_finalize(p):
        support = builder.finalize_support(p); p['prefix_q'][0, 0] += 1
        return support
    with pytest.raises(m.TieError, match='OTHER_PRIMITIVE_PRODUCT_BYTES_CHANGED'):
        m.apply_one_role(old, role(), m.adjudicate_array(array()), bad_finalize)


def artificial_source(tmp_path, monkeypatch):
    monkeypatch.setattr(m, 'ROOT', tmp_path)
    source = tmp_path / '.cache/source_v1'; source.mkdir(parents=True)
    old, _ = product(); np.savez_compressed(source / 'PRODUCT.npz', **old)
    values = array(m.EXPECTED_ROWS)
    body = ('time/s\tEcell/V\t<I>/mA\tCapacity/mA.h\tP/W\tox/red\t\n' + ''.join('\t'.join(str(v) for v in row) + '\n' for row in values)).encode()
    (source / 'UNSUPPORTED_01299.raw.bin').write_bytes(body)
    monkeypatch.setattr(m, 'RAW_BYTES', len(body))
    savedrole = role(); savedrole['raw_sha256'] = savedrole['retained_raw_sha256'] = m.sha(source / 'UNSUPPORTED_01299.raw.bin')
    rows = [{} for _ in range(5616)]; rows[1299] = savedrole
    (source / 'PRIVATE_ROLE_LEDGER.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in rows), encoding='utf-8', newline='\n')
    m.dump(source / 'CELL_METADATA.json', [{'index': i, 'cell': 'ARTIFICIAL_PRIVATE_' + str(i)} for i in range(24)])
    m.dump(source / 'PRIVATE_LOCK.json', {'identity': {'script_sha256': m.BUILDER_SHA}})
    oldreceipt = dict(status='STOP_FIXED_SOURCE_DATA_PRODUCT_QUALIFICATION', qualified_cells=23, all_source_cells_qualified=False,
                      private_lock_sha256=m.sha(source / 'PRIVATE_LOCK.json'), product_sha256=m.sha(source / 'PRODUCT.npz'),
                      role_ledger_sha256=m.sha(source / 'PRIVATE_ROLE_LEDGER.jsonl'), cell_metadata_sha256=m.sha(source / 'CELL_METADATA.json'),
                      role_status_counts={'SUPPORTED': 5579, 'MISSING_FIXED_ROLE': 34, 'FAILED_ROLE_RETAINED': 2, 'UNSUPPORTED_FIXED_RULE': 1},
                      full_member_CRC_checks=5582, returned_member_bytes=752908984,
                      numeric_scalar_parse_attempts=43852854, numeric_scalar_parses_completed=43852854)
    m.dump(source / 'PRIVATE_PRODUCT_RECEIPT.json', oldreceipt)
    monkeypatch.setattr(m, 'SOURCE_HASHES', {name: m.sha(source / name) for name in m.SOURCE_HASHES})
    monkeypatch.setattr(m, 'identity', lambda: {'script_sha256': 'artificial-only'})
    private = tmp_path / '.cache/ties_v2'; public = tmp_path / 'results/autonomous_research_20261020/ties_v2'
    return source, private, public


def test_artificial_prepare_is_metadata_only_then_one_cached_run_no_source_overwrite(tmp_path, monkeypatch):
    source, private, public = artificial_source(tmp_path, monkeypatch)
    oldhashes = {p.name: m.sha(p) for p in source.iterdir()}
    original_load = np.load
    monkeypatch.setattr(np, 'load', lambda *a, **k: (_ for _ in ()).throw(AssertionError('numeric load forbidden in prepare')))
    prepared = m.prepare(source, private, public)
    assert prepared['product_array_loads'] == prepared['cached_member_numeric_parses'] == 0
    monkeypatch.setattr(np, 'load', original_load)
    result = m.run(private, public)
    assert result['status'] == 'PASS_FIXED_SOURCE_DATA_PRODUCT' and result['source_v1_status'].startswith('STOP_')
    assert result['cached_member_numeric_parses'] == result['product_array_loads'] == 1
    assert result['numeric_scalar_parse_attempts'] == result['numeric_scalar_parses_completed'] == 11928
    assert result['numeric_rows_parsed'] == 1988
    assert result['new_ZIP_member_open_attempts'] == result['full_member_CRC_checks'] == result['fit_calls'] == result['forward_calls'] == result['optimizer_updates'] == 0
    assert {p.name: m.sha(p) for p in source.iterdir()} == oldhashes
    assert (private / 'CELL_METADATA.json').read_bytes() == (source / 'CELL_METADATA.json').read_bytes()
    assert (private / 'PRIVATE_ROLE_LEDGER.jsonl').read_bytes() == (source / 'PRIVATE_ROLE_LEDGER.jsonl').read_bytes()
    published = (public / 'SOURCE_PRODUCT_QUALIFICATION.json').read_bytes()
    assert b'\r' not in published and b'ARTIFICIAL_PRIVATE' not in published and str(tmp_path).encode() not in published
    with pytest.raises(FileExistsError): m.run(private, public)


def test_source_identity_drift_before_prepare_stops_without_numeric_load(tmp_path, monkeypatch):
    source, private, public = artificial_source(tmp_path, monkeypatch)
    (source / 'UNSUPPORTED_01299.raw.bin').write_bytes(b'changed')
    monkeypatch.setattr(np, 'load', lambda *a, **k: (_ for _ in ()).throw(AssertionError('must stop before arrays')))
    with pytest.raises(m.TieError, match='FIXED_V1_SOURCE_BYTES_CHANGED'):
        m.prepare(source, private, public)
    assert (private / 'PREPARE_FAILURE.json').exists() and not (private / 'PRIVATE_LOCK.json').exists()


def test_run_parse_failure_keeps_claim_failure_and_never_loads_product(tmp_path, monkeypatch):
    source, private, public = artificial_source(tmp_path, monkeypatch)
    m.prepare(source, private, public)
    builder, _ = m.dependencies()
    class FailedParser:
        @staticmethod
        def parse_rows(*args): raise ValueError('ARTIFICIAL_PARSE_FAILURE')
    monkeypatch.setattr(m, 'dependencies', lambda: (builder, FailedParser))
    with pytest.raises(ValueError, match='ARTIFICIAL_PARSE_FAILURE'): m.run(private, public)
    failure = json.loads((private / 'FAILURE.json').read_bytes())
    assert failure['stage'] == 'PARSE_ONE_FIXED_CACHED_ROLE' and failure['product_array_loads'] == 0
    assert failure['cached_member_numeric_parses'] == 1 and failure['error'] == 'ARTIFICIAL_PARSE_FAILURE'
    assert (private / 'CLAIM.json').exists() and not (private / 'PRODUCT.npz').exists()
    with pytest.raises(FileExistsError): m.run(private, public)

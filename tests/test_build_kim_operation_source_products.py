"""Builder control-flow fixtures: every read_case is monkeypatched; no real data."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import build_kim_operation_source_products as builder


def dump(path, value):
    Path(path).write_text(json.dumps(value), encoding='utf-8')


def fake_cases():
    # Unsorted aliases test the actual selection rule, without any measurements.
    return [
        dict(uid='K009', group='GF2', order='FLMH', rep=1, uncompressed_bytes=45),
        dict(uid='K011', group='GH2', order='HFLM', rep=1, uncompressed_bytes=50),
        dict(uid='K002', group='GF1', order='FMLH', rep=2, uncompressed_bytes=20),
        dict(uid='K004', group='GH1', order='HMLF', rep=2, uncompressed_bytes=25),
        dict(uid='K001', group='GL1', order='LMFH', rep=1, uncompressed_bytes=30),
        dict(uid='K003', group='GM1', order='MLFH', rep=1, uncompressed_bytes=35),
    ]


def fake_product(*, partial=False, prefix=True, target_points=20, bytes_read=10):
    return {
        'inputs': {'capacity_history_Ah': [3.2, None, 3.1, 3.0, 2.9],
                   'capacity_history_mask': [True, False, True, True, True],
                   'diagnostic_mV': [None] + [-10.0]*9,
                   'diagnostic_mask': [False] + [True]*9,
                   'past_plan': [0]*4, 'future_plan': [0]*2+[1]*6+[2]*6+[3]*6,
                   'anchor_capacity_Ah': 2.9, 'current_slot': 4},
        'targets': {'capacity_Ah': [2.12345 if i < target_points else None for i in range(20)],
                    'mask': [i < target_points for i in range(20)], 'future_slots': list(range(5, 25))},
        'audit': {'prefix': {'status': 'PASS_PREFIX' if prefix else 'INELIGIBLE_PREFIX'},
                  'targets': {'issues': []},
                  'partial_reason': 'FIXED_BYTE_CAP' if partial else None,
                  'read_ledger': {'returned_uncompressed_bytes': bytes_read,
                                  'record_rows_returned': 3,
                                  'member_CRC_recomputed': False}},
    }


def freeze(tmp_path, monkeypatch, mode='pilot', cases=None, clock_policy='strict'):
    archive = tmp_path/'SYNTHETIC_ARCHIVE_IDENTITY_ONLY.zip'
    archive.write_bytes(b'artificial byte identity, never opened as a zip')
    archive_sha = builder.data.sha256_file(archive)
    monkeypatch.setattr(builder.data, 'ARCHIVE_SHA256', archive_sha)
    metadata = tmp_path/'PRIVATE_SYNTHETIC_METADATA.json'
    dump(metadata, {'archive_sha256': archive_sha, 'cases': cases or fake_cases()})
    destination = tmp_path/'products_scope'
    public = builder.freeze_scope(metadata, archive, destination, mode, clock_policy)
    return destination, public


def execute(root):
    return builder.execute(root, builder.data.sha256_file(root/'PUBLIC_SCOPE.json'))


def test_selection_fixed_F_H_min_UID_independent_of_input_list_order():
    cases = fake_cases()
    assert [c['uid'] for c in builder.selection(cases)] == ['K002', 'K004']
    assert builder.selection(list(reversed(cases))) == builder.selection(cases)


def test_missing_F_H_category_contract_cannot_silently_select_L_M():
    with pytest.raises(ValueError, match='FIRST_CATEGORY_CONTRACT'):
        builder.selection([c for c in fake_cases() if c['order'][0] in 'LM'])


@pytest.mark.parametrize('mode', [None, 'fulL_typo'])
def test_unknown_product_mode_refused_before_opening_any_source(tmp_path, mode):
    with pytest.raises(ValueError, match='INVALID_PRODUCT_MODE'):
        builder.freeze_scope(None, None, tmp_path/'REFUSED', mode)
    assert not (tmp_path/'REFUSED').exists()


@pytest.mark.parametrize('sizes,cap,expected', [((20, 25), 64, 45), ((100, 1000), 64, 128)])
def test_scope_byte_sum_per_case_caps_and_aggregate_privacy(tmp_path, monkeypatch, sizes, cap, expected):
    cases = fake_cases()
    for case, size in zip((cases[2], cases[3]), sizes):
        case['uncompressed_bytes'] = size
    monkeypatch.setattr(builder.data, 'MAX_CASE_BYTES', cap)
    monkeypatch.setattr(builder.data, 'MAX_CASE_ROWS', 23)
    root, public = freeze(tmp_path, monkeypatch, cases=cases)
    private = builder.read(root/'PRIVATE_SCOPE.json')
    assert [c['uid'] for c in private['selected_cases']] == ['K002', 'K004']
    assert public['max_case_bytes'] == cap and public['max_case_rows'] == 23
    assert public['total_byte_upper_bound'] == expected
    assert public['max_total_rows'] == 46 and public['selected_cell_count'] == 2
    assert public['dynamic_members_permitted'] == public['shared_fits_permitted'] == 0
    text = json.dumps(public)
    assert 'private_archive' not in text and 'selected_cases' not in text
    assert 'K002' not in text and 'FMLH' not in text and str(tmp_path) not in text


def test_full_scope_retains_every_metadata_case_without_selection(tmp_path, monkeypatch):
    root, public = freeze(tmp_path, monkeypatch, mode='full')
    scope = builder.read(root/'PRIVATE_SCOPE.json')
    assert scope['selected_cases'] == fake_cases()
    assert public['selected_cell_count'] == len(fake_cases())
    assert public['total_byte_upper_bound'] == sum(c['uncompressed_bytes'] for c in fake_cases())


def test_record_policy_has_explicit_narrow_scope_and_reports_clock_events(tmp_path, monkeypatch):
    root, public = freeze(tmp_path, monkeypatch, clock_policy='record_order')
    assert public['schema'] == 'KIM_RECORD_ORDER_PRODUCTS_V2'
    assert public['physical_chronology_certified'] is False
    def fake_reader(archive, case, **kwargs):
        assert kwargs['clock_policy'] == 'record_order'
        value = fake_product()
        value['audit']['prefix'].update(clock_backward_count=1, max_clock_backward_seconds=60.0)
        return value
    monkeypatch.setattr(builder.data, 'read_case', fake_reader)
    result = execute(root)
    assert result['clock_backward_events'] == 2
    assert result['cells_with_clock_backward_events'] == 2
    assert result['maximum_clock_backward_seconds'] == 60.0
    assert result['physical_chronology_certified'] is False
    assert result['cells'] == 2


def test_success_saves_inputs_and_targets_separately_and_hashes_every_artifact(tmp_path, monkeypatch):
    root, public = freeze(tmp_path, monkeypatch)
    calls = []
    def fake_reader(archive, case, **kwargs):
        calls.append((case['uid'], kwargs))
        return fake_product()
    monkeypatch.setattr(builder.data, 'read_case', fake_reader)
    receipt = execute(root)
    assert [v[0] for v in calls] == ['K002', 'K004']
    assert all(v[1] == {'max_bytes': public['max_case_bytes'], 'max_rows': public['max_case_rows'],
                       'clock_policy': 'strict'} for v in calls)
    assert receipt['fits'] == receipt['optimizer_updates'] == receipt['scaler_fits'] == 0
    assert receipt['returned_uncompressed_bytes'] == 20 and receipt['record_rows_returned'] == 6
    records = builder.read(root/'products/CASES.json')
    completion = builder.read(root/'products/PRODUCTS_COMPLETION.json')
    assert completion['status'] == 'PASS' and completion['source_cells'] == 2
    assert completion['source_groups'] == 2
    assert completion['cases_sha256'] == builder.data.sha256_file(root/'products/CASES.json')
    assert receipt['source_cases_sha256'] == builder.data.sha256_file(root/'products/CASES.json')
    assert len(records) == 2
    for record in records:
        folder = root/'products'/record['uid']
        assert record['input_sha256'] == builder.data.sha256_file(folder/'INPUTS.npz')
        assert record['target_sha256'] == builder.data.sha256_file(folder/'TARGETS.npz')
        assert record['audit_sha256'] == builder.data.sha256_file(folder/'AUDIT.json')
        with np.load(folder/'INPUTS.npz', allow_pickle=False) as inp:
            assert set(inp.files) == {'q_history', 'q_mask', 'di', 'di_mask', 'past_plan', 'future_plan'}
            assert inp['q_history'].shape == (1, 5) and np.isnan(inp['q_history'][0, 1])
            assert inp['di'].shape == (1, 10) and inp['future_plan'].shape == (1, 20)
            assert not any(np.any(a == 2.12345) for a in (inp['q_history'], inp['di']))
        with np.load(folder/'TARGETS.npz', allow_pickle=False) as target:
            assert set(target.files) == {'capacity_Ah', 'mask'}
            assert target['capacity_Ah'].shape == (1, 20) and target['mask'].all()


def test_full_completion_schema_counts_all_cases_without_deletion(tmp_path, monkeypatch):
    root, _ = freeze(tmp_path, monkeypatch, mode='full')
    monkeypatch.setattr(builder.data, 'read_case', lambda *args, **kwargs: fake_product())
    execute(root)
    completion = builder.read(root/'products/PRODUCTS_COMPLETION.json')
    assert completion['status'] == 'PASS' and completion['mode'] == 'full'
    assert completion['source_cells'] == len(fake_cases())
    assert completion['source_groups'] == len({c['group'] for c in fake_cases()})
    assert completion['cases_sha256'] == builder.data.sha256_file(root/'products/CASES.json')


@pytest.mark.parametrize('change', [
    {'partial': True}, {'prefix': False}, {'target_points': 1},
])
def test_support_failure_keeps_failed_case_artifacts_claim_and_pending_case(tmp_path, monkeypatch, change):
    root, _ = freeze(tmp_path, monkeypatch)
    calls = []
    def fake_reader(archive, case, **kwargs):
        calls.append(case['uid'])
        return fake_product(**change)
    monkeypatch.setattr(builder.data, 'read_case', fake_reader)
    with pytest.raises(ValueError, match='FIXED_SUPPORT_GATE_NOT_MET'):
        execute(root)
    assert calls == ['K002']
    assert (root/'products/K002/INPUTS.npz').is_file()
    assert (root/'products/K002/TARGETS.npz').is_file()
    assert not (root/'products/K004').exists() and not (root/'PUBLIC_RECEIPT.json').exists()
    assert not (root/'products/PRODUCTS_COMPLETION.json').exists()
    failure = builder.read(root/'PRIVATE_FAILURE.json')
    assert failure['status'] == 'FAILED_NO_RETRY' and failure['completed_cells'] == 1
    assert len(builder.read(root/'PRIVATE_SCOPE.json')['selected_cases']) == 2
    with pytest.raises(FileExistsError):
        execute(root)
    assert calls == ['K002']


def test_reader_exception_retains_partial_ledger_without_retry_or_next_case(tmp_path, monkeypatch):
    root, _ = freeze(tmp_path, monkeypatch)
    calls = []
    def fake_reader(archive, case, **kwargs):
        calls.append(case['uid'])
        exc = builder.data.DataContractError('SYNTHETIC_TIME_FORMAT')
        exc.read_ledger = {'returned_uncompressed_bytes': 17, 'record_rows_returned': 1}
        exc.partial_result = {'inputs': {'synthetic_only': True}}
        raise exc
    monkeypatch.setattr(builder.data, 'read_case', fake_reader)
    with pytest.raises(builder.data.DataContractError, match='SYNTHETIC_TIME_FORMAT'):
        execute(root)
    failure = builder.read(root/'PRIVATE_FAILURE.json')
    assert calls == ['K002'] and failure['completed_cells'] == 0
    assert failure['failing_read_ledger']['returned_uncompressed_bytes'] == 17
    assert failure['partial_result']['inputs']['synthetic_only'] is True


def test_published_private_and_code_hash_guards_precede_any_reader_call(tmp_path, monkeypatch):
    root, _ = freeze(tmp_path, monkeypatch)
    def forbidden(*args, **kwargs):
        pytest.fail('read_case must never run in a guard failure')
    monkeypatch.setattr(builder.data, 'read_case', forbidden)
    with pytest.raises(ValueError, match='PUBLISHED_SCOPE_HASH'):
        builder.execute(root, '0'*64)
    assert not (root/'EXECUTION_CLAIM.json').exists()
    scope = builder.read(root/'PRIVATE_SCOPE.json')
    original = copy.deepcopy(scope)
    scope['script_sha256'] = '0'*64
    dump(root/'PRIVATE_SCOPE.json', scope)
    with pytest.raises(ValueError, match='PRIVATE_SCOPE_HASH'):
        execute(root)
    public = builder.read(root/'PUBLIC_SCOPE.json')
    public['private_scope_sha256'] = builder.data.sha256_file(root/'PRIVATE_SCOPE.json')
    dump(root/'PUBLIC_SCOPE.json', public)
    with pytest.raises(ValueError, match='CODE_CHANGED'):
        execute(root)
    assert not (root/'EXECUTION_CLAIM.json').exists()


def test_total_byte_overrun_is_saved_then_stops_without_second_read(tmp_path, monkeypatch):
    root, public = freeze(tmp_path, monkeypatch)
    calls = []
    def fake_reader(archive, case, **kwargs):
        calls.append(case['uid'])
        return fake_product(bytes_read=public['total_byte_upper_bound'] + 1)
    monkeypatch.setattr(builder.data, 'read_case', fake_reader)
    with pytest.raises(ValueError, match='TOTAL_READ_BYTE_BUDGET'):
        execute(root)
    assert calls == ['K002'] and (root/'products/K002/AUDIT.json').is_file()
    assert builder.read(root/'PRIVATE_FAILURE.json')['completed_cells'] == 1

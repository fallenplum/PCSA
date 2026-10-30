from pathlib import Path
import hashlib

import numpy as np
import pytest

from scripts.mamba_flow_fair_confirmation import common as c, data, replay


def test_array_hash_includes_shape_and_dtype():
    value = np.arange(8, dtype=np.float32)
    assert data.array_sha(value) == data.array_sha(value.copy())
    assert data.array_sha(value) != data.array_sha(value.reshape(2, 4))
    assert data.array_sha(value) != data.array_sha(value.astype(np.float64))


def test_fixed_queries_and_masked_prefix_standardization():
    from scripts.signal_only_4lodo_epo.data import signal_inputs, standardize
    raw = np.ones((100, 2, 3, 150), np.float32)
    mask = np.ones((100, 2, 150), bool)
    mask[0, 0, 0] = False
    raw[0, 0, :, 0] = np.nan
    values, point_mask = signal_inputs({'RAW': raw, 'point_valid': mask})
    scaler = {'schema': 'CHANNEL_POOLED_SOURCE_TRAIN_AFFINE_V1',
        'fit_role': 'source_train_only', 'mean': [1., 1., 1.], 'scale': [2., 3., 4.]}
    result = standardize(values, point_mask, scaler)
    assert result.dtype == np.float32 and np.isfinite(result).all()
    assert not result[~point_mask].any()
    assert np.array_equal(c.queries(), np.rint(np.linspace(101, 5000, 128)).astype(np.int64))


def test_target_gate_runs_before_any_load(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('TARGET_WAS_LOADED')
    monkeypatch.setattr(data, 'verify_reuse', forbidden)
    with pytest.raises(RuntimeError, match='TARGET_REQUIRES_ALL_TWELVE'):
        data.load('HUST', 'test')


def test_twelve_source_seal_exact_identity(tmp_path, monkeypatch):
    public, lock = tmp_path/'public', tmp_path/'lock.json'
    c.write(lock, {'frozen': True})
    monkeypatch.setattr(c, 'PUBLIC', public)
    monkeypatch.setattr(c, 'LOCK', lock)
    rows = {}
    for unit in c.units():
        path = public/'fits'/(unit['name']+'.json')
        c.write(path, {'status': 'COMPLETE', 'unit': unit, 'lock_sha256': c.sha(lock)})
        rows[unit['name']] = c.sha(path)
    seal = tmp_path/'seal.json'
    c.write(seal, {'status': 'ALL_12_SOURCE_SELECTIONS_SEALED',
        'lock_sha256': c.sha(lock), 'unit_receipts': rows})
    assert data.verify_source_seal(seal)['unit_receipts'] == rows
    victim = public/'fits'/(c.units()[0]['name']+'.json')
    c.write(victim, {'status': 'COMPLETE', 'unit': c.units()[0],
        'lock_sha256': c.sha(lock), 'tampered': True})
    with pytest.raises(RuntimeError, match='SEALED_SOURCE_RECEIPT_CHANGED'):
        data.verify_source_seal(seal)


def test_eleven_source_seal_is_rejected(tmp_path, monkeypatch):
    lock = tmp_path/'lock.json'
    c.write(lock, {'frozen': True})
    monkeypatch.setattr(c, 'LOCK', lock)
    seal = tmp_path/'seal.json'
    c.write(seal, {'status': 'ALL_12_SOURCE_SELECTIONS_SEALED',
        'lock_sha256': c.sha(lock), 'unit_receipts':
            {u['name']: '0'*64 for u in c.units()[:-1]}})
    with pytest.raises(RuntimeError, match='INVALID_TWELVE_SOURCE_SELECTION_SEAL'):
        data.verify_source_seal(seal)


def test_role_reader_has_explicit_label_whitelist(tmp_path, monkeypatch):
    arrays, rolefile = tmp_path/'source.npz', tmp_path/'roles.json'
    c.write(rolefile, {'train': ['synthetic_0', 'synthetic_1']})
    raw = np.zeros((2, 100, 2, 150, 3), np.float32)
    point_mask = np.ones(raw.shape[:-1], bool)
    mask = np.zeros((2, 5000), bool)
    mask[:, 100:200] = True
    c.save_npz(arrays, raw=raw, point_mask=point_mask,
        ids=np.array(['synthetic_0', 'synthetic_1']), domains=np.array(['fake', 'fake']),
        query_records=c.queries(), scaler_sha256=np.array('synthetic_scaler_sha'),
        target_encoded=np.zeros((2, 5000), np.float32), loss_mask=mask,
        score_mask=mask, legacy_score_mask=mask, original_target_mask=mask,
        anchor_label_encoded=np.zeros(2, np.float32), anchor_capacity_state=np.ones(2, np.uint8),
        forbidden_SOH=np.array([987., 654.]), path_features=np.array([123.]))
    identity = {'epo': tmp_path, 'manifest': {'folds': {'HUST':
        {'roles': {}, 'scaler': {'sha256': 'synthetic_scaler_sha'}}},
        'cells': {'synthetic_0': {'domain': 'fake'}, 'synthetic_1': {'domain': 'fake'}}}}
    monkeypatch.setattr(data, '_role_files', lambda *args: (tmp_path/'meta.json', arrays))
    monkeypatch.setattr(data, '_authenticated', lambda *args: rolefile)
    monkeypatch.setattr(c, 'COUNTS', {'HUST': (2, 2, 2)})
    input_only = data._load_fixed(identity, 'HUST', 'train', labels=False)
    assert set(input_only) == set(data._INPUT_KEYS)
    assert 'target_encoded' not in input_only and 'forbidden_SOH' not in input_only
    labeled = data._load_fixed(identity, 'HUST', 'train', labels=True)
    assert set(labeled) == set(data._INPUT_KEYS) | set(data._LABEL_KEYS)
    assert 'path_features' not in labeled


def test_role_hash_guard_rejects_uninventoried_archive(tmp_path):
    identity = {'epo': tmp_path, 'inventory': {'artifacts': []}}
    with pytest.raises(RuntimeError, match='FIXED_ROLE_ARCHIVE_CHANGED'):
        data._role_files(identity, 'HUST', 'train')


def _history(scores):
    return [{'update': index*100, 'optimizer_updates': index*100,
        'optimizer_attempts': index*100+1, 'amp_overflow_skipped_updates': 1,
        'sample_presentations': (index*100+1)*32,
        'source_validation': {'full': {'point_MAPE': score}}}
        for index, score in enumerate(scores, 1)]


def test_selection_waits_until_1500_then_counts_ten():
    result = replay.selection_replay(_history([1.]+[2.]*24))
    assert result['selected_update'] == 100
    assert result['stop_update'] == 2500
    assert result['early_stopping_stale'] == 10
    assert result['decisions'][14]['early_stopping_stale'] == 0
    assert result['decisions'][15]['early_stopping_stale'] == 1


def test_selection_tie_tolerance_keeps_earliest():
    result = replay.selection_replay(_history([1., 1.-1e-13, .99]))
    assert [r['selected'] for r in result['decisions']] == [True, False, True]
    assert result['selected_update'] == 300
    assert result['stop_update'] is None


def test_selection_cap_is_successful_updates():
    history = _history([float(41-i) for i in range(1, 41)])
    result = replay.selection_replay(history)
    assert result['last_update'] == result['stop_update'] == result['selected_update'] == 4000
    assert result['stop_reason'] == 'UPDATE_CAP'
    assert history[-1]['optimizer_attempts'] == 4001


def test_selection_rejects_continuing_after_stop():
    with pytest.raises(RuntimeError, match='FAIR_CONTINUED_AFTER_PRESPECIFIED_STOP'):
        replay.selection_replay(_history([1.]+[2.]*25))


def test_selection_rejects_missing_validation():
    history = _history([1., .9, .8])
    with pytest.raises(RuntimeError, match='FAIR_VALIDATION_CADENCE_CHANGED'):
        replay.selection_replay(history[::2])


def test_independent_score_matches_native_and_macro_contract():
    from scripts.signal_only_4lodo_epo.metrics import score
    target = np.full((3, 5000), 1., np.float32)
    prediction = np.broadcast_to(np.array([.5, 1.5, 2.])[:, None], (3, 5000)).copy()
    mask = np.zeros_like(target, bool)
    mask[0, 100:110] = True
    mask[0, 500:510] = True
    mask[1, 100:200] = True
    mask[2, 100:130] = True
    target[~mask] = np.nan
    domains = np.array(['a', 'a', 'b'])
    archive = dict(prediction=prediction, target_encoded=target,
        score_mask=mask, domains=domains)
    expected, _ = score(prediction, target, mask, domains)
    actual = replay.independent_scores(archive)
    checks = replay.Checks()
    checks.compare(actual, expected)
    assert checks.maximum_absolute_difference == 0
    assert actual['full']['cells'] == 3 and actual['full']['source_count'] == 2
    assert actual['tail']['MAE'] is None and actual['tail']['cells'] == 0


def test_independent_interpolation_exact_query_identity():
    values = np.arange(256, dtype=np.float64).reshape(2, 128)
    dense = replay.interpolate(values)
    assert np.array_equal(dense[:, c.queries()-1], values)
    assert np.all(dense[:, :100] == values[:, :1])


def test_recursive_checks_tolerate_container_numeric_roundoff():
    checks = replay.Checks()
    checks.compare({'data': [1., 2., None]}, {'data': [1.+1e-14, 2., None]})
    assert checks.count == 3
    with pytest.raises(RuntimeError, match='REPLAY_NUMBER'):
        checks.compare([1.], [2.])


def test_step_replay_checks_tail_skip_order_and_sample_counts(tmp_path):
    unit = {'name': 'synthetic_B0', 'arm': 'B0-FAIR', 'seed': 42}
    pack = {'raw': np.zeros((35, 1)), 'loss_mask': np.zeros((35, 5000), bool),
        'anchor_capacity_state': np.ones(35, np.uint8)}
    pack['loss_mask'][:, 100:201] = True
    updates, skipped, samples, successful, epoch, cursor = 0, 0, 0, 0, 1, 0
    for attempt, finite in enumerate([True, False, True], 1):
        order = np.random.default_rng(np.random.SeedSequence([42, epoch, 20261030])).permutation(35)
        batch = order[cursor:cursor+32]
        updates += int(finite)
        skipped += int(not finite)
        samples += len(batch)
        successful += len(batch) if finite else 0
        next_cursor, next_epoch = cursor+len(batch), epoch
        if next_cursor == 35:
            next_cursor, next_epoch = 0, epoch+1
        commit = tmp_path/'journal'/f'commit_{attempt:06d}.json'
        c.write(commit, {'attempt': attempt, 'gradient_finite': finite,
            'logical_optimizer_step': finite})
        c.write(tmp_path/'steps'/f'attempt_{attempt:06d}.json',
            dict(attempt=attempt, optimizer_updates=updates, amp_overflow_skipped_updates=skipped,
                epoch=epoch, next_epoch=next_epoch, next_cursor=next_cursor,
                samples=len(batch), gradient_finite=finite,
                batch_indices_sha256=hashlib.sha256(np.ascontiguousarray(batch).tobytes()).hexdigest(),
                query_denominator=int(pack['loss_mask'][batch][:, c.queries()-1].sum()),
                anchor_denominator=len(batch), recovery_denominator=0, alignment_denominator=0,
                sample_presentations=samples, successful_sample_presentations=successful,
                commit_sha256=c.sha(commit)))
        cursor, epoch = next_cursor, next_epoch
    receipt = dict(optimizer_attempts=3, optimizer_updates=2, amp_overflow_skipped_updates=1,
        sample_presentations=67, successful_sample_presentations=64, epochs_completed=1)
    proof = replay.verify_step_ledger(unit, tmp_path, pack, receipt, [], replay.Checks())
    assert proof['sample_presentations_verified'] == 67
    assert proof['successful_sample_presentations_verified'] == 64
    assert proof['next_cursor_verified'] == 32
    path = tmp_path/'steps/attempt_000003.json'
    row = c.read(path)
    row['batch_indices_sha256'] = '0'*64
    c.write(path, row)
    with pytest.raises(RuntimeError, match='REPLAY_VALUE'):
        replay.verify_step_ledger(unit, tmp_path, pack, receipt, [], replay.Checks())

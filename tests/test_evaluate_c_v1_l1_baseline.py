"""Artificial prefixes/receipts and mock models only; no fit or real data."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

PATH = Path(__file__).resolve().parents[1] / 'scripts/autonomous_research_20261020/evaluate_c_v1_l1_baseline.py'
spec = importlib.util.spec_from_file_location('c_v1_l1_eval_test', PATH)
e = importlib.util.module_from_spec(spec); sys.modules[spec.name] = e; spec.loader.exec_module(e)


def prefix_values(task='T', n=2):
    return dict(S=np.zeros((n, 100), np.float32), soh_encoded=np.zeros((n, 100), np.float32),
                z100=np.zeros(n, np.float32), ids=np.array([f'ARTIFICIAL_{task}_{i}' for i in range(n)]),
                domains=np.array(['ARTIFICIAL_DOMAIN'] * n))


def fake_plan(root, monkeypatch):
    private, public, old_private = root / 'private', root / 'public', root / 'old_inner'
    private.mkdir(); public.mkdir(); old_private.mkdir()
    monkeypatch.setattr(e.legacy, 'PRIVATE', old_private)
    units = e.l1.units(); tasks = []
    grid = torch.linspace(100, 4999, 128, dtype=torch.float32).numpy().tolist()
    for task in e.base.TASKS:
        values = prefix_values(task)
        path = old_private / 'prefix' / task / 'prefix.npz'; path.parent.mkdir(parents=True)
        # Poisoned future object raises if accidentally decoded with allow_pickle=False.
        np.savez(path, **values, future_target=np.array([object()], dtype=object))
        tasks.append(dict(name=task, count=2, private_prefix_projection=dict(
            path=path.relative_to(old_private).as_posix(), sha256=e.sha(path)),
            prefix_decoded_sha256=e.legacy.prefix_signature(values)))
    lock = dict(bindings=dict(units=units, query_positions=grid, source_completion_sha256='SOURCE_COMPLETE'))
    plan = dict(tasks=tasks, data_root=str(root / 'data'), source_private_root=str(root / 'l1source'),
                source_public_root=str(root / 'l1public'), old_inner_units={u['unit_id']: dict(kind='NEURAL', **u) for u in units})
    monkeypatch.setattr(e, 'verify_lock', lambda *a, **k: (lock, plan, {}))
    return private, public, lock, plan


class MockModel:
    def __call__(self, s, anchor):
        assert not torch.is_grad_enabled()
        return torch.zeros((len(s), 128), dtype=torch.float32)


def completed_pack(private, public, unit, digest='LOCK'):
    identifier = unit['unit_id']; directory = private / identifier; directory.mkdir()
    (directory / 'prefix_predictions.npz').write_bytes(b'ARTIFICIAL_OPAQUE_PACK')
    e.write(directory / 'attempt.json', dict(status='COMPLETE', lock_sha256=digest))
    receipt = dict(status='COMPLETE', unit=unit, lock_sha256=digest,
                   predictor_fits=0, optimizer_updates=0, future_arrays_decoded=0, outer_evaluations=0,
                   prediction_batteries=2, model_forward_calls=1,
                   prediction_pack_sha256=e.sha(directory / 'prefix_predictions.npz'))
    e.write(public / identifier / 'prediction_receipt.json', receipt)


def test_incomplete_source_gate_precedes_any_legacy_inner_access(tmp_path, monkeypatch):
    public = tmp_path / 'sourcepub'; public.mkdir()
    e.write(public / 'SOURCE_COMPLETION.json', dict(status='RUNNING', neural_fits=7))
    monkeypatch.setattr(e.l1, 'verify_lock', lambda *a: ({}, {}, {}))
    monkeypatch.setattr(e.legacy, 'verify_lock', lambda *a: pytest.fail('inner gate opened before source completion'))
    with pytest.raises(RuntimeError, match='ALL_EIGHT_SOURCE'):
        e.source_gate('SOURCE', tmp_path / 'sourcepriv', public)


def test_prepare_is_hash_only_and_lock_detects_dependency_drift(tmp_path, monkeypatch):
    binding = dict(source_lock_sha256='SOURCE', units=e.l1.units())
    locations = dict(source_private_root='ARTIFICIAL_PRIVATE', source_public_root='ARTIFICIAL_PUBLIC', data_root='ARTIFICIAL_DATA', tasks=[])
    monkeypatch.setattr(e, 'source_gate', lambda *a: (deepcopy(binding), deepcopy(locations), {}))
    monkeypatch.setattr(e, 'identity', lambda: {'artificial.py': 'CODE'})
    monkeypatch.setattr(e, 'check_locations', lambda *a: None)
    monkeypatch.setattr(np, 'load', lambda *a, **k: pytest.fail('prepare decoded an archive'))
    private, public = tmp_path / 'private', tmp_path / 'public'
    result = e.prepare('SOURCE', private, public)
    assert result['future_arrays_decoded'] == result['prefix_arrays_decoded'] == 0
    e.verify_lock(result['lock_sha256'], private, public)
    text = (public / 'EXECUTION_LOCK.json').read_text()
    assert 'ARTIFICIAL_PRIVATE' not in text and 'ARTIFICIAL_DATA' not in text
    binding['source_lock_sha256'] = 'CHANGED'
    with pytest.raises(RuntimeError, match='BOUND_SOURCE'):
        e.verify_lock(result['lock_sha256'], private, public)


def test_prediction_whitelist_no_grad_and_completed_skip(tmp_path, monkeypatch):
    private, public, lock, plan = fake_plan(tmp_path, monkeypatch)
    monkeypatch.setattr(e, 'restore_model', lambda *a: (MockModel(), 'STATE'))
    monkeypatch.setattr(e.base, 'state_sha', lambda *a: 'STATE')
    identifier = lock['bindings']['units'][0]['unit_id']
    receipt = e.predict_one(identifier, 'LOCK', private, public)
    assert receipt['future_arrays_decoded'] == 0 and receipt['model_forward_calls'] == 1
    with np.load(private / identifier / 'prefix_predictions.npz', allow_pickle=False) as saved:
        assert set(saved.files) == set(e.legacy.PACK_KEYS)
        assert not any('target' in key or 'mask' in key for key in saved.files)
    monkeypatch.setattr(e, 'restore_model', lambda *a: pytest.fail('completed pack re-forwarded'))
    assert e.predict_one(identifier, 'LOCK', private, public) == receipt
    assert not (public / 'PREDICTION_COMPLETION.json').exists()


def test_failed_prediction_keeps_private_error_and_never_retries(tmp_path, monkeypatch):
    private, public, lock, _ = fake_plan(tmp_path, monkeypatch)
    identifier = lock['bindings']['units'][0]['unit_id']
    def fail(*a):
        raise RuntimeError('ARTIFICIAL_PRIVATE_PATH_SHOULD_NOT_BE_PUBLIC')
    monkeypatch.setattr(e, 'restore_model', fail)
    with pytest.raises(RuntimeError, match='ARTIFICIAL_PRIVATE'):
        e.predict_one(identifier, 'LOCK', private, public)
    assert 'ARTIFICIAL_PRIVATE_PATH' in (private / identifier / 'attempt.json').read_text()
    assert 'ARTIFICIAL_PRIVATE_PATH' not in (public / identifier / 'prediction_receipt.json').read_text()
    monkeypatch.setattr(e, 'restore_model', lambda *a: pytest.fail('failed prediction retried'))
    with pytest.raises(RuntimeError, match='INCOMPLETE'):
        e.predict_one(identifier, 'LOCK', private, public)


def test_eight_pack_barrier_and_mutated_pack_rejected(tmp_path, monkeypatch):
    private, public, lock, _ = fake_plan(tmp_path, monkeypatch)
    units = lock['bindings']['units']
    for unit in units[:7]:
        completed_pack(private, public, unit)
    assert not e.seal_predictions(lock, 'LOCK', private, public)
    completed_pack(private, public, units[7])
    assert e.seal_predictions(lock, 'LOCK', private, public)
    assert e.read(public / 'PREDICTION_COMPLETION.json')['prediction_packs'] == 8
    (private / units[0]['unit_id'] / 'prefix_predictions.npz').write_bytes(b'MUTATED')
    with pytest.raises(RuntimeError, match='PACK_CHANGED'):
        e.seal_predictions(lock, 'LOCK', private, public)


def test_score_cannot_open_future_or_claim_before_barrier(tmp_path, monkeypatch):
    private, public, _, _ = fake_plan(tmp_path, monkeypatch)
    monkeypatch.setattr(e.legacy, 'load_future_after_gate', lambda *a: pytest.fail('future decoded early'))
    monkeypatch.setattr(e, 'load_npz', lambda *a: pytest.fail('saved labels decoded early'))
    with pytest.raises(RuntimeError, match='ALL_EIGHT_PREFIX'):
        e.score_all('LOCK', 'a' * 40, private, public)
    assert not (private / 'SCORE_CLAIM.json').exists()


def test_publication_uses_explicit_pcsa_and_all_receipts(tmp_path, monkeypatch):
    public = tmp_path / 'public'; public.mkdir()
    for name in ('EXECUTION_LOCK.json', 'PREDICTION_COMPLETION.json'):
        e.write(public / name, {'ARTIFICIAL': True})
    for unit in e.l1.units():
        e.write(public / unit['unit_id'] / 'prediction_receipt.json', {'ARTIFICIAL': True})
    seen = []
    def git_bytes(*args):
        seen.append(args)
        if args[0] == 'show':
            return (e.ROOT / args[1].split(':', 1)[1]).read_bytes()
        if args[0] == 'branch':
            return b'codex/autonomous-research-20261020\n'
        if args[0] == 'ls-remote':
            assert args[2] == 'https://github.com/fallenplum/PCSA.git'
            return ('a' * 40 + '\trefs/heads/codex/autonomous-research-20261020\n').encode()
        raise AssertionError(args)
    monkeypatch.setattr(e.legacy, 'git_bytes', git_bytes)
    result = e.verify_publication('a' * 40, public)
    assert result['publication_remote'] == e.REMOTE and sum(x[0] == 'show' for x in seen) == 10
    monkeypatch.setattr(e.legacy, 'git_bytes', lambda *a: b'DIFFERENT_BARRIER_BLOB')
    with pytest.raises(RuntimeError, match='PUBLISHED_COMMIT'):
        e.verify_publication('a' * 40, public)


def test_seed_risk_pairing_keeps_support_and_rejects_duplicates():
    rows = []
    for arm in ('MSE', 'L1'):
        for seed in (42, 3407):
            rows.append(dict(phase='exposed_inner', task='TASK', horizon='full', battery_id='ARTIFICIAL',
                             domain='DOMAIN', arm=arm, seed=seed, support=10,
                             mae=2. if arm == 'MSE' else (1. if seed == 42 else 3.)))
    result = e.paired_improvements(rows)[0]
    assert result['tied_batteries'] == 1 and result['improved_fraction'] == 0 and result['equal_domain_mae_reduction'] == 0
    bad = deepcopy(rows); bad[0]['support'] = 9
    with pytest.raises(RuntimeError, match='SUPPORT'):
        e.paired_improvements(bad)
    with pytest.raises(RuntimeError, match='DUPLICATED'):
        e.paired_improvements(rows + [rows[0]])


def scored_values(prefix, query_value, grid):
    queries = np.full((len(prefix['S']), 128), query_value, np.float32)
    target = np.zeros((len(prefix['S']), 5000), np.float32)
    original = np.ones_like(target, bool); valid = original.copy(); valid[:, :100] = False
    return dict(queries=queries, prediction=e.base.dense_from_queries(queries, prefix['soh_encoded']),
                target=target, mask=valid, original_target_mask=original,
                ids=prefix['ids'], domains=prefix['domains'], anchor_encoded=prefix['z100'],
                query_positions=np.asarray(grid, np.float32))


def test_artificial_full_score_32_saved_packs_no_model_calls(tmp_path, monkeypatch):
    private, public, lock, plan = fake_plan(tmp_path, monkeypatch)
    old_source_private, old_source_public = tmp_path / 'mse_source', tmp_path / 'mse_public'
    monkeypatch.setattr(e.base, 'PRIVATE', old_source_private); monkeypatch.setattr(e.base, 'PUBLIC', old_source_public)
    data_root = Path(plan['data_root']); data_root.mkdir()
    for task in plan['tasks']:
        prefix = prefix_values(task['name'])
        future_path = data_root / task['name'] / 'future.npz'; future_path.parent.mkdir()
        e.base.save_npz(future_path, target=np.zeros((2, 5000), np.float32), mask=np.ones((2, 5000), bool),
                        ids=prefix['ids'], domains=prefix['domains'])
        task['future'] = dict(path=future_path.relative_to(data_root).as_posix(), sha256=e.sha(future_path))
    for unit in lock['bindings']['units']:
        identifier = unit['unit_id']; prefix = prefix_values(unit['task'])
        old = scored_values(prefix, .5, lock['bindings']['query_positions'])
        new = scored_values(prefix, .25, lock['bindings']['query_positions'])
        old_dir = e.legacy.PRIVATE / identifier
        e.base.save_npz(old_dir / 'scored_predictions_labels_masks.npz', **old)
        e.base.save_npz(old_dir / 'prefix_predictions.npz', **{k: old[k] for k in e.legacy.PACK_KEYS})
        e.base.save_npz(private / identifier / 'prefix_predictions.npz', **{k: new[k] for k in e.legacy.PACK_KEYS})
        e.write(private / identifier / 'attempt.json', dict(status='COMPLETE', lock_sha256='LOCK'))
        e.write(public / identifier / 'prediction_receipt.json', dict(status='COMPLETE', unit=unit, lock_sha256='LOCK',
                predictor_fits=0, optimizer_updates=0, future_arrays_decoded=0, outer_evaluations=0,
                prediction_batteries=2, model_forward_calls=1,
                prediction_pack_sha256=e.sha(private / identifier / 'prefix_predictions.npz')))
        for arm, values, priv, pub in (('MSE', old, old_source_private, old_source_public),
                                      ('L1', new, Path(plan['source_private_root']), Path(plan['source_public_root']))):
            values = dict(values, ids=np.array([f'ARTIFICIAL_VAL_{unit["task"]}_{i}' for i in range(2)]))
            e.base.save_npz(priv / identifier / 'selected_source_val_predictions_labels_masks.npz', **values)
            summary = e.metrics.independent_metrics(values)[0]
            e.write(pub / identifier / 'source_receipt.json', dict(source_validation=summary))
    e.write(Path(plan['source_public_root']) / 'SOURCE_COMPLETION.json', dict(optimizer_updates=0, completed_epochs=0))
    monkeypatch.setattr(e, 'score_gate', lambda *a: {'publication_remote': e.REMOTE, 'barrier_publication_commit': 'a' * 40})
    monkeypatch.setattr(e, 'restore_model', lambda *a: pytest.fail('scoring restored a model'))
    monkeypatch.setattr(e, 'predict_queries', lambda *a: pytest.fail('scoring called model'))
    result = e.score_all('LOCK', 'a' * 40, private, public)
    assert result['scoring_model_forward_calls'] == result['new_fits'] == 0
    done = e.read(public / 'RESULTS.json')
    assert done['source_validation_packs_recomputed'] == done['exposed_inner_packs_recomputed'] == 16
    assert len(done['overall']) == 40 and len(done['comparisons']) == 20
    full = [r for r in done['comparisons'] if r['phase'] == 'exposed_inner' and r['horizon'] == 'full'][0]
    assert full['task_mean_improved_fraction'] == 1 and full['equal_task_equal_domain_mae_reduction'] > 0
    assert str(tmp_path) not in (public / 'RESULTS.json').read_text()
    with pytest.raises(RuntimeError, match='SCORE_ALREADY_ATTEMPTED'):
        e.score_all('LOCK', 'a' * 40, private, public)

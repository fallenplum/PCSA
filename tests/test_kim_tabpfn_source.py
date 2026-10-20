"""Artificial arrays and a mock backend only: no real model/scaler fits.

Neither TabPFNRuntime nor real research products are opened in this suite.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_kim_tabpfn_source as runner


def cases():
    result = []
    for group, order in enumerate(map(''.join, itertools.permutations('LMFH'))):
        for rep in (1, 2, 3):
            result.append(dict(uid=f'artificial_{group:02}_{rep}', group=f'artificial_group_{group:02}',
                first_category=order[0], fold=group % 3, rep=rep, order=order,
                prefix_input_path=f'artificial_{group:02}_{rep}/INPUTS.npz', input_sha256='a' * 64,
                target_path=f'artificial_{group:02}_{rep}/TARGETS.npz', target_sha256='b' * 64))
    return sorted(result, key=lambda value: value['uid'])


def fold_arrays():
    rng = np.random.default_rng(17)
    train, query = np.zeros((48, 46), dtype=np.float32), np.zeros((24, 46), dtype=np.float32)
    for value in (train, query):
        value[:, :5] = rng.normal(size=(len(value), 5))
        value[:, 5:10] = 1
        value[:, 20:30] = 1
        value[:, 30:46] = np.tile(np.eye(4, dtype=np.float32)[0], 4)
    plan = np.repeat(np.arange(4), [2, 6, 6, 6])
    return dict(static_train=train, static_query=query,
        plan_train=np.tile(plan, (48, 1)), plan_query=np.tile(plan, (24, 1)),
        y_train=rng.normal(0, .02, 960).astype(np.float64), train_mask=np.ones(960, dtype=bool),
        anchor_scaled=np.full(24, .9, dtype=np.float64))


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    private, public = tmp_path / 'private', tmp_path / 'public'
    source = tmp_path / 'fake_source'
    source.mkdir()
    runner.new_json(source / 'CASES.json', {'artificial': True})
    runner.new_json(source / 'PRODUCTS_COMPLETION.json', {'artificial': True})
    legacy_private, legacy_public = tmp_path / 'fake_old_private', tmp_path / 'fake_old_public'
    runner.new_json(legacy_private / 'LOCK.json', {'artificial_legacy_lock': True})
    runner.new_json(legacy_public / 'EXECUTION_LOCK.json', {'artificial_legacy_lock': True})
    monkeypatch.setattr(runner, 'OLD_PRIVATE', legacy_private)
    monkeypatch.setattr(runner, 'OLD_PUBLIC', legacy_public)
    previous = dict(cases=cases(), product_root=str(source), identity={})
    scaler_paths = {}
    for fold in range(3):
        path, receipt = tmp_path / f'old_scaler_{fold}.json', tmp_path / f'old_receipt_{fold}.json'
        runner.new_json(path, {'artificial_scaler_state_only': True})
        runner.new_json(receipt, {'artificial_completed_legacy_fit': True})
        scaler_paths[str(fold)] = dict(path=str(path), sha256=runner.sha(path),
            old_unit={'unit': f'OLD{fold}', 'fold': fold}, old_receipt_path=str(receipt),
            old_receipt_sha256=runner.sha(receipt))
    proof = dict(runtime_versions={'tabpfn': 'artificial_version'},
                 fixed_checkpoint_sha256=runner.MODEL_SHA, proof_sha256='e' * 64)
    environment = tmp_path / 'FAKE_ENVIRONMENT.json'
    runner.new_json(environment, dict(status='INSTALLED_AND_IMPORT_QUALIFIED_NOT_MODEL_QUALIFIED',
        local_venv_verified=True, versions={'tabpfn': 'artificial_version'}))
    monkeypatch.setattr(runner, 'ENVIRONMENT', environment)
    load_folds = []
    def load_fold(fitting, held, product_root, scaler_state):
        assert len(fitting) == 48 and len(held) == 24
        assert not {c['uid'] for c in fitting}.intersection(c['uid'] for c in held)
        load_folds.append(held[0]['fold'])
        return fold_arrays()
    monkeypatch.setattr(runner, 'qualification_binding', lambda: proof)
    monkeypatch.setattr(runner, 'legacy_preparation', lambda: (previous, scaler_paths, [], {'sklearn': 'old_base_only'}))
    monkeypatch.setattr(runner, 'identity', lambda: {'artificial_script.py': 'c' * 64})
    monkeypatch.setattr(runner, 'implementation_commit', lambda: 'd' * 40)
    monkeypatch.setattr(runner, 'scored_source_bindings', lambda: {})
    monkeypatch.setattr(runner, '_load_fold_data', load_fold)
    result = runner.prepare(private, public)
    return private, public, result, load_folds


def test_registered_budget_and_roles():
    units = runner.make_units()
    assert len(units) == 12 and sum(u['expected_fits'] for u in units) == 12
    assert {u['information'] for u in units} == {'HF', 'HP', 'HC', 'HO'}
    runner._registered_cases(cases())
    broken = cases()
    broken[0]['group'] = broken[3]['group']
    with pytest.raises(ValueError):
        runner._registered_cases(broken)


def test_contexts_use_legacy_masked_feature_api_and_anchor_units():
    raw = fold_arrays()
    arrays = {arm: runner._context_arrays(raw, arm) for arm in runner.INFOS}
    for value in arrays.values():
        runner.validate_arrays(value)
        assert value['X_train'].shape == (960, 133)
        assert np.array_equal(value['y_train'], raw['y_train'])
    assert np.all(arrays['HF']['X_train'][:, 30:130] == 0)
    assert np.all(arrays['HP']['X_train'][:, 46:130] == 0)
    assert np.all(arrays['HC']['X_train'][:, 46:122] == 0)
    residual = np.full(480, -.05, dtype=np.float64)
    result = runner._restore_Ah(residual, raw['anchor_scaled'])
    np.testing.assert_array_equal(result, np.full((24, 20), (.9 - .05) * 3.2))
    arrays['HF']['train_mask'][0] = False
    with pytest.raises(ValueError, match='SUPPORT'):
        runner.validate_arrays(arrays['HF'])


def test_qualification_fails_before_any_context_decode(tmp_path, monkeypatch):
    def refused():
        raise ValueError('QUALIFICATION_NOT_PASS')
    monkeypatch.setattr(runner, 'qualification_binding', refused)
    monkeypatch.setattr(runner, 'legacy_preparation', lambda: pytest.fail('legacy data touched before qualification'))
    with pytest.raises(ValueError, match='QUALIFICATION'):
        runner.prepare(tmp_path / 'private', tmp_path / 'public')
    failure = runner.read_json(tmp_path / 'private/PREPARE_FAILURE.json')
    assert failure['model_fits'] == failure['scaler_fits'] == 0


def test_preparation_twelve_packs_three_fold_label_decodes_and_public_privacy(prepared):
    private, public, result, loads = prepared
    assert loads == [0, 1, 2]
    lock = runner.read_json(private / 'LOCK.json')
    assert lock['prepare_environment']['sklearn'] == 'old_base_only'
    assert lock['target_file_decodes_during_prepare'] == 144
    assert lock['preparation_is_globally_label_blind'] is False
    text = (public / 'EXECUTION_LOCK.json').read_text(encoding='utf-8')
    for forbidden in ('artificial_00_1', 'artificial_group_', str(private), str(private.parent), 'target_path'):
        assert forbidden not in text
    assert result['prepare_model_fits'] == result['prepare_scaler_fits'] == 0
    assert len(result['contexts']) == 12


def test_role_check_precedes_prepared_npz_decode(prepared, monkeypatch):
    private, _, _, _ = prepared
    lock = runner.read_json(private / 'LOCK.json')
    unit = lock['units'][0]
    path = private / 'contexts' / unit['unit'] / 'ROLES.json'
    role = runner.read_json(path)
    role['heldout_ids'][0] = role['fitting_ids'][0]
    path.write_text(json.dumps(role), encoding='utf-8')
    monkeypatch.setattr(np, 'load', lambda *a, **k: pytest.fail('np.load before complete role guard'))
    with pytest.raises(ValueError, match='ROLE_DRIFT'):
        runner._load_context(unit, lock, private)


class FakeUsedStep:
    in_keys = ('main',)
    def __init__(self):
        self.callbacks = []
    def register_forward_pre_hook(self, callback, *, with_kwargs):
        assert with_kwargs is True
        self.callbacks.append(callback)
        return SimpleNamespace(remove=lambda: self.callbacks.remove(callback))


class MockRuntime:
    """Own fake context, no sklearn/TabPFN implementation or optimizer used."""
    def __init__(self, *, failure=None):
        self.failure = failure
        self.fit_attempts = self.fits = self.predict_attempts = self.predictions = self.forward = 0
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return None
    def make_estimator(self):
        return SimpleNamespace(model_=FakeUsedStep())
    def fit(self, estimator, x, y, phase):
        self.fit_attempts += 1
        if self.failure == 'fit':
            raise ValueError('private simulated failure at X:/do/not/publish')
        estimator.X, estimator.y = np.array(x), np.array(y)
        estimator.parameter = 'frozen-fake-parameters'
        self.fits += 1
    def parameter_sha(self, estimator):
        return hashlib.sha256(estimator.parameter.encode()).hexdigest()
    def predict(self, estimator, x, phase):
        self.predict_attempts += 1
        self.predictions += 1
        self.forward += 8
        import torch
        input_tensor = torch.tensor([[[0., 0.]], [[1., 1.]], [[2., 2.]]])
        for member in range(8):
            for callback in estimator.model_.callbacks:
                callback(estimator.model_, ({'main': input_tensor},), {'single_eval_pos': 2})
        value = np.asarray(x[:, 0], dtype=np.float64) * .001
        if self.failure == 'replay' and self.predictions == 2:
            value += .1
        return value
    def dump(self, estimator, path):
        assert not estimator.model_.callbacks, 'Prediction hook closure must be removed before pickle'
        with path.open('xb') as stream:
            pickle.dump(estimator, stream)
    def load(self, path):
        with path.open('rb') as stream:
            return pickle.load(stream)
    def snapshot(self):
        return dict(context_fit_attempts=self.fit_attempts, context_fits_completed=self.fits,
            predict_attempts=self.predict_attempts, predicts_completed=self.predictions,
            model_forward_attempts=self.forward, model_forwards_completed=self.forward,
            blocked_network_attempts=0, forbidden_learning_attempts=0, optimizer_updates=0,
            parameter_freezes_completed=self.fits,
            versions={'tabpfn': 'artificial_version'}, gpu_peak_allocated_bytes=0,
            gpu_peak_reserved_bytes=0, elapsed_seconds=0.)


def fake_runtime_gate(prepared, monkeypatch, failure=None):
    private, public, result, _ = prepared
    lock = runner.read_json(private / 'LOCK.json')
    checkpoint = private / 'FAKE_OFFICIAL_MODEL_BYTES.ckpt'
    checkpoint.write_bytes(b'no-model-real-bytes')
    lock['checkpoint_path'] = str(checkpoint)
    # Pure fixture identity changes are allowed only in this private temporary lock.
    runner.write_ledger(private / 'LOCK.json', lock)
    result['private_lock_sha256'] = runner.sha(private / 'LOCK.json')
    runner.write_ledger(public / 'EXECUTION_LOCK.json', result)
    monkeypatch.setattr(runner, 'MODEL_BYTES', checkpoint.stat().st_size)
    monkeypatch.setattr(runner, 'MODEL_SHA', runner.sha(checkpoint))
    monkeypatch.setattr(runner, 'verified_lock', lambda *a: lock)
    runtime = MockRuntime(failure=failure)
    monkeypatch.setattr(runner, '_runtime_factory', lambda *a: runtime)
    monkeypatch.setattr(runner, '_used_feature_modules', lambda estimator: [estimator.model_])
    return private, public, lock, runtime


def test_one_mock_fit_two_predictions_persisted_restore_and_no_retry(prepared, monkeypatch):
    private, public, lock, runtime = fake_runtime_gate(prepared, monkeypatch)
    actual_open = Path.open
    def forbidden_target_open(path, *args, **kwargs):
        if path.name.upper().startswith('TARGETS'):
            pytest.fail('source TARGETS file opened by inference or replay')
        return actual_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', forbidden_target_open)
    receipt = runner.run_unit('T001', private, public,
                             published_lock_sha256=runner.sha(public / 'EXECUTION_LOCK.json'))
    assert (runtime.fits, runtime.predictions, runtime.forward) == (1, 2, 16)
    assert receipt['context_fits_completed'] == 1 and receipt['optimizer_updates'] == 0
    assert receipt['heldout_target_decodes'] == 0 and receipt['actual_forward_calls'] == 16
    assert receipt['used_count_guard']['checks_equal'] == 16
    assert runner.verify_completed(lock['units'][0], private, public) == receipt
    skip = runner.run_unit('T001', private, public,
                          published_lock_sha256=runner.sha(public / 'EXECUTION_LOCK.json'))
    assert skip['status'] == 'VERIFIED_COMPLETION_SKIPPED'
    assert runtime.fits == 1 and runtime.predictions == 2
    # Context/predict/restore never opens a source TARGETS file (there are none).
    assert not list(private.rglob('TARGETS*'))


@pytest.mark.parametrize('failure', ['fit', 'replay'])
def test_mock_failure_stops_next_unit_and_public_error_is_sanitized(prepared, monkeypatch, failure):
    private, public, _, runtime = fake_runtime_gate(prepared, monkeypatch, failure)
    digest = runner.sha(public / 'EXECUTION_LOCK.json')
    with pytest.raises(ValueError):
        runner.run_unit('T001', private, public, published_lock_sha256=digest)
    receipt = runner.read_json(public / 'units/T001.json')
    assert receipt['status'] == 'HALT_NO_RETRY'
    assert 'do/not/publish' not in json.dumps(receipt)
    actual = runtime.fit_attempts
    with pytest.raises(ValueError, match='PRIOR_UNIT_FAILURE'):
        runner.run_unit('T002', private, public, published_lock_sha256=digest)
    assert runtime.fit_attempts == actual


def test_incomplete_claim_stops_and_barrier_requires_all_twelve(prepared, monkeypatch):
    private, public, lock, runtime = fake_runtime_gate(prepared, monkeypatch)
    runner.new_json(private / 'units/T001/CLAIM.json', {'artificial_crash': True})
    with pytest.raises(ValueError, match='PRIOR_UNFINISHED'):
        runner.run_unit('T002', private, public,
                        published_lock_sha256=runner.sha(public / 'EXECUTION_LOCK.json'))
    monkeypatch.setattr(runner, 'audit_lock', lambda *a, **k: lock)
    with pytest.raises(FileNotFoundError):
        runner.verify_complete(private, public)
    assert runtime.fit_attempts == 0 and not (public / 'PREDICTION_FREEZE.json').exists()


def test_runtime_counter_gate_and_runtime_env_are_separate_from_legacy(prepared, monkeypatch):
    snapshot = MockRuntime().snapshot()
    with pytest.raises(ValueError, match='RUNTIME_COUNTERS'):
        runner._validate_runtime(snapshot, {'tabpfn': 'artificial_version'})
    private, public, _, _ = prepared
    lock = runner.read_json(private / 'LOCK.json')
    monkeypatch.setattr(runner, 'runtime_environment', lambda: {'sklearn': 'old_base_only'})
    with pytest.raises(ValueError, match='ISOLATED_RUNTIME_ENVIRONMENT_DRIFT'):
        runner.audit_lock(private, public, require_runtime_environment=True)
    monkeypatch.setattr(runner, 'runtime_environment', lambda: lock['runtime_environment'])
    with pytest.raises(ValueError, match='REGISTERED_WORKSPACE_PRIVATE_VENV'):
        runner.audit_lock(private, public, require_runtime_environment=True)


def test_exact_used_counts_equal_is_allowed_without_forward():
    import torch
    x = torch.tensor([[[0., 0.]], [[1., 0.]], [[2., 0.]]])
    original = x.clone()
    runner.compare_used_counts(x, 2)
    assert torch.equal(x, original)


def test_exact_used_counts_changed_by_companion_is_refused_without_forward():
    import torch
    x = torch.tensor([[[0., 0.]], [[1., 0.]], [[2., 0.]], [[2., 1.]]])
    with pytest.raises(ValueError, match='QUERY_COMPANION_CHANGED'):
        runner.compare_used_counts(x, 2)

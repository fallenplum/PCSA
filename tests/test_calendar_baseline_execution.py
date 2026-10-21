"""Pure guards and artificial prefix preparation; no model fits or data opens."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.autonomous_research_20261020 import run_calendar_strong_baselines as m


def test_single_numeric_thread_includes_blas_not_only_torch():
    pools = m.thread_receipt()
    assert m.torch.get_num_threads() == 1
    assert all(p['num_threads'] == 1 for p in pools)


def test_exact_ten_units_and_fixed_model_parameter_budget():
    rows = m.units()
    assert len(rows) == 10 and len({r['unit_id'] for r in rows}) == 10
    assert [r['arm'] for r in rows[:4]] == ['HOLD', 'LINEAR', 'SQRT', 'POWER']
    assert {(r['arm'], r['seed']) for r in rows[6:]} == {(a, s) for a in ('ET', 'MLP') for s in (42, 3407)}
    assert sum(r['kind'] == 'SHARED' for r in rows) == 6
    with pytest.raises(RuntimeError):
        m.spec('UNREGISTERED_NEW_MODEL')


def test_exclusive_claim_refuses_running_or_interrupted_without_fit(tmp_path):
    private, public = tmp_path / 'private', tmp_path / 'public'
    unit = m.spec('HOLD')
    directory, prior = m.begin_unit(unit, 'lock', private, public)
    assert directory.is_dir() and prior is None
    assert m.read(public / 'HOLD/receipt.json')['status'] == 'RUNNING'
    with pytest.raises(RuntimeError, match='NO_RETRY'):
        m.begin_unit(unit, 'lock', private, public)
    (public / 'HOLD/receipt.json').unlink()
    with pytest.raises(RuntimeError, match='NO_RETRY'):
        m.begin_unit(unit, 'lock', private, public)


def test_wrong_lock_stops_before_source_or_array_decoding(monkeypatch, tmp_path):
    monkeypatch.setattr(m, 'locations', lambda *a: None)
    monkeypatch.setattr(m, 'sha', lambda path: 'actual')
    def forbidden(*args, **kwargs):
        raise AssertionError('must not decode source or arrays')
    monkeypatch.setattr(m.data, 'bind_source', forbidden)
    monkeypatch.setattr(m.np, 'load', forbidden)
    with pytest.raises(RuntimeError, match='EXPECTED_PUBLISHED'):
        m.verify_lock('wrong', tmp_path / 'p', tmp_path / 'q')


def test_artificial_prepare_all_prefixes_no_labels_models_or_optimizer(monkeypatch, tmp_path):
    monkeypatch.setattr(m, 'locations', lambda *a: None)
    monkeypatch.setattr(m, 'reviewed_commit', lambda: 'f' * 40)
    monkeypatch.setattr(m, 'identity', lambda: {'synthetic_reviewed_source': 'abc'})
    monkeypatch.setattr(m, 'runtime', lambda: m.ENVIRONMENT)
    prefixes = []
    for k in range(161):
        role = 'train' if k < 120 else 'val'
        prefixes.append(m.data.PrefixRecord(f'SYN{k}', ('TYPE', '50', '24'), role,
                        np.array([1., .99, .98, .97]), np.array([0., 2., 4., 6.]), 'TYPE', 50., 24.))
    source = SimpleNamespace(registry={p.uid: {'condition_index': 3} for p in prefixes},
                             access_log=[], source_binding={'synthetic': True})
    monkeypatch.setattr(m.data, 'bind_source', lambda: source)
    def loader(bound, role):
        rows = [p for p in prefixes if p.role == role]
        source.access_log.extend({'decoded_artifact': 'INPUT.json', 'role': role, 'uid': p.uid} for p in rows)
        return rows
    monkeypatch.setattr(m.data, 'load_prefixes', loader)
    def forbidden(*args, **kwargs):
        raise AssertionError('prepare must not fit model or decode target')
    monkeypatch.setattr(m.data, 'load_train_targets', forbidden)
    monkeypatch.setattr(m.data, 'load_validation_targets', forbidden)
    monkeypatch.setattr(m.models, 'fit_local', forbidden)
    monkeypatch.setattr(m.models, 'fit_shared', forbidden)
    private, public = tmp_path / 'p', tmp_path / 'q'
    result = m.prepare(private, public)
    assert result['target_decodes'] == result['model_fits'] == result['optimizer_updates'] == 0
    assert len(m.load_prefix_cache(private / 'prefixes.npz')) == 161
    lock = m.read(public / 'EXECUTION_LOCK.json')
    assert lock['budget']['local_parameter_estimates'] == 483
    assert lock['budget']['shared_parameter_fits'] == 6
    assert lock['validation_labels_used_for_neural_checkpoint_selection']
    assert lock['prediction_barrier_is_not_label_blinding']
    assert m.read(private / 'scaler.json')['fitted_prefixes'] == 120
    with pytest.raises(RuntimeError, match='ALREADY_ATTEMPTED'):
        m.prepare(private, public)


def test_missing_complete_artifacts_and_changed_manifest_rejected(tmp_path):
    private, public = tmp_path / 'p', tmp_path / 'q'
    directory = private / 'HOLD'; directory.mkdir(parents=True)
    (directory / 'dummy.txt').write_bytes(b'artificial')
    manifest = m.artifact_manifest(directory)
    m.write(directory / 'ARTIFACTS.json', manifest)
    m.write(public / 'HOLD/receipt.json', dict(status='COMPLETE', unit=m.spec('HOLD'), lock_sha256='lock',
            private_artifact_manifest_sha256=m.sha(directory / 'ARTIFACTS.json')))
    with pytest.raises(RuntimeError, match='COMPLETE_MODEL_GRID_ARTIFACTS_REQUIRED'):
        m.checked_receipt('HOLD', 'lock', private, public)
    (directory / 'dummy.txt').write_bytes(b'changed')
    with pytest.raises(RuntimeError, match='PRIVATE_BASELINE_ARTIFACT_CHANGED'):
        m.checked_receipt('HOLD', 'lock', private, public)

"""Synthetic role, checkpoint-barrier and publication checks; zero step calls."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.autonomous_research_20261020 import run_h_aux_route_audit as r
from src.models.h_aux_route_audit import HAuxRouteAudit

ROOT = Path(__file__).resolve().parents[1]


def unit(arm='I_MR', seed=42):
    fold = {'fold_id': 'F001', 'task': 'synthetic_task', 'held_domain': 'synthetic_domain'}
    return next(u for u in r.c.units([fold]) if u['arm'] == arm and u['seed'] == seed)


def prefixes(role='source-held-inputs', n=3):
    h = np.arange(n * 100, dtype=np.float32).reshape(n, 100) / 100
    h[:, 2] = 0  # Simulates an already source-fit-inactive H column.
    all_features = np.concatenate((h, np.ones((n, 300), np.float32)), axis=1)
    all_features[:, 103] = 0  # Simulates an inactive original M/R column.
    common = {'soh_encoded': h.copy(), 'z100': h[:, 99].copy(),
              'ids': np.array([f'fake_{i}' for i in range(n)]),
              'domains': np.array(['synthetic_domain'] * n), 'role': role}
    return h, all_features, common


@pytest.mark.parametrize('arm', ['I_H', 'I_MR', 'J_MR'])
@pytest.mark.parametrize('seed', [42, 3407])
def test_prefix_mapping_reuses_exact_masked_h_and_auxiliary_slots(monkeypatch, arm, seed):
    h, all_features, common = prefixes()
    monkeypatch.setattr(r.c, '_guard', lambda *args: ({}, 'fake_lock'))
    calls = []
    def old_inputs(lock, old_unit, role):
        calls.append((old_unit['group'], role))
        return {**common, 'S': (h if old_unit['group'] == 'H_STRONG' else all_features).copy()}
    monkeypatch.setattr(r.c.legacy, 'load_inputs', old_inputs)
    result = r.c.load_held_inputs({}, unit(arm, seed))
    assert calls == [('H_STRONG', 'held'), ('HMR', 'held')]
    assert np.array_equal(result['H'], h)
    expected = np.tile(h, (1, 3)) if arm == 'I_H' else all_features[:, 100:400]
    assert np.array_equal(result['auxiliary'], expected)
    assert result['H'].dtype == result['auxiliary'].dtype == np.float32
    assert result['H'].flags.c_contiguous and result['auxiliary'].flags.c_contiguous
    assert 'target' not in result and 'mask' not in result and 'S' not in result


@pytest.mark.parametrize('role', ['inner', 'outer', 'test', 'held_labels'])
def test_new_input_api_rejects_unregistered_roles_before_old_reader(monkeypatch, role):
    def forbidden(*args):
        raise AssertionError('old source reader must not be reached')
    monkeypatch.setattr(r.c, '_guard', forbidden)
    with pytest.raises(RuntimeError, match='REGISTERED_SOURCE_PREFIX_ROLE'):
        r.c.load_inputs({}, unit(), role)


def test_held_prediction_has_four_capacity_views_and_no_label_inputs():
    h, aux, values = prefixes()
    values.update(H=h, auxiliary=aux[:, 100:400].copy())
    result = r.predict_views(HAuxRouteAudit(42), values)
    assert set(result) == {'base', 'fused', 'residual', 'base_dense', 'fused_dense'}
    assert result['base_dense'].shape == result['fused_dense'].shape == (3, 5000)
    assert np.array_equal(result['base'], result['fused'])
    assert np.array_equal(result['base_dense'][:, :100], values['soh_encoded'])
    for forbidden in ('target', 'mask'):
        with pytest.raises(RuntimeError, match='FORBIDS_TARGETS_AND_MASKS'):
            r.predict_views(HAuxRouteAudit(42), {**values, forbidden: np.zeros((3, 5000))})


def test_new_source_evaluation_refuses_held_role_even_if_labels_supplied():
    h, aux, values = prefixes()
    values.update(H=h, auxiliary=aux[:, 100:400], target=np.zeros((3, 5000), np.float32),
                  mask=np.ones((3, 5000), bool))
    with pytest.raises(RuntimeError, match='SOURCE_SELECTION_ONLY'):
        r.evaluate_views(HAuxRouteAudit(42), values)


def test_shuffle_generator_identity_does_not_depend_on_auxiliary_construction():
    a, b = torch.Generator().manual_seed(42), torch.Generator().manual_seed(42)
    for epoch in range(3):
        x, before = r.epoch_order(a, 35)
        HAuxRouteAudit(3407)
        y, after = r.epoch_order(b, 35)
        assert torch.equal(x, y) and before == after


@pytest.mark.parametrize('completed', [192, 191])
def test_new_barrier_requires_all_new_fits_even_if_old_stage_complete(monkeypatch, tmp_path, completed):
    units = [{'unit_id': f'fake_{i}'} for i in range(192)]
    binding = {'H_STRONG_reuse': {f'old_{i}': {'source_receipt_sha256': str(i)} for i in range(64)}}
    lock = {'units': units, 'old_binding': binding}
    monkeypatch.setattr(r.c, 'PUBLIC', tmp_path)
    monkeypatch.setattr(r.c, 'verify_lock', lambda: (lock, 'new_lock'))
    monkeypatch.setattr(r.c, 'collect_old_binding', lambda **kwargs: binding)
    monkeypatch.setattr(r.c, 'receipt_path', lambda u: tmp_path / u['unit_id'] / 'source_receipt.json')
    monkeypatch.setattr(r.c, 'sha', lambda path: 'a' * 64)
    monkeypatch.setattr(r.c, 'jwrite', lambda path, value: path.write_text(json.dumps(value)))
    def receipt(u, lock_sha):
        i = units.index(u)
        return {'attempt': {'completed_formal_fits': int(i < completed)},
                'private_artifact_sha256': {name: 'b' * 64 for name in ('held_predictions.npz', 'common.pt', 'selected.pt')}}
    monkeypatch.setattr(r, 'checked_receipt', receipt)
    if completed != 192:
        with pytest.raises(RuntimeError, match='EXACT_192_NEW_SOURCE_FITS'):
            r.completion_barrier(lock, 'new_lock')
    else:
        value = r.completion_barrier(lock, 'new_lock')
        assert value['status'] == 'COMPLETE_192_NEW_64_REUSED_UNSCORED'
        assert len(value['units']) == 192 and len(value['reused_receipt_sha256']) == 64
        assert value['held_scores_computed'] == value['held_label_decodes'] == 0


def load_driver():
    path = ROOT / 'scripts/autonomous_research_20261020/drive_h_aux_route_audit.py'
    spec = importlib.util.spec_from_file_location('h_aux_route_driver_tested', path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    return driver


def test_publisher_rejects_private_files_before_staging(monkeypatch, tmp_path):
    driver = load_driver()
    class Result:
        stdout = driver.BRANCH
    calls = []
    def fake_git(args, **kwargs):
        calls.append(args)
        return Result()
    monkeypatch.setattr(driver, 'git', fake_git)
    monkeypatch.setattr(driver.c, 'PUBLIC', tmp_path / 'public')
    private = tmp_path / 'private' / 'labels.json'
    private.parent.mkdir()
    private.write_text('{}')
    with pytest.raises(RuntimeError, match='PUBLICATION_ALLOWLIST'):
        driver.publish([private], 'must refuse')
    assert calls == [['branch', '--show-current']]


def test_publisher_rejects_unrelated_staged_files(monkeypatch, tmp_path):
    driver = load_driver()
    monkeypatch.setattr(driver, 'ROOT', tmp_path)
    monkeypatch.setattr(driver.c, 'PUBLIC', tmp_path / 'public')
    public = driver.c.PUBLIC / 'synthetic_receipt.json'
    public.parent.mkdir()
    public.write_text('{}')
    calls = []
    class Result:
        returncode = 0
        stdout = ''
    def fake_git(args, **kwargs):
        calls.append(args)
        out = Result()
        if args == ['branch', '--show-current']: out.stdout = driver.BRANCH
        if args == ['diff', '--cached', '--name-only']: out.stdout = 'unrelated.txt\n'
        return out
    monkeypatch.setattr(driver, 'git', fake_git)
    with pytest.raises(RuntimeError, match='UNRELATED_FILES_STAGED'):
        driver.publish([public], 'must refuse')
    assert not any(args[0] in ('commit', 'push') for args in calls)

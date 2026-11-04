"""Finite stage-routing tests with synthetic metadata and zero optimizer work."""
from pathlib import Path

import pytest

from scripts.common_flow_linux_confirmation import common as c
from scripts.common_flow_linux_confirmation import runtime_entry as entry


@pytest.fixture
def registry(monkeypatch, tmp_path):
    new, reused = [], []
    for arm in c.ARMS:
        for fold in c.FOLDS:
            for seed in (3407, 2024):
                fresh = arm == 'PM16' or arm == 'OA16' and (fold == 'HUST' or (fold == 'RWTH' and seed == 3407))
                row = dict(name=f'{fold}_{arm}_seed{seed}'+('_LINUX_CONFIRM' if fresh else ''),
                           arm=arm, fold=fold, seed=seed)
                (new if fresh else reused).append(row)
    path = tmp_path/'SPEC.json'
    c.write(path, dict(new_units=new, reuse_units=reused))
    monkeypatch.setattr(c, 'SPEC', path)
    return c.units()


def test_exact_11_from_zero_and_21_immutable_identities(registry):
    assert len(registry) == 32
    assert sum(unit['action'] == 'new_train' for unit in registry) == 11
    assert sum(unit['action'] == 'reuse' for unit in registry) == 21
    assert sum(unit['arm'] == 'PM16' and unit['action'] == 'new_train' for unit in registry) == 8
    assert all(unit['legacy_arm'] == ('O-MULTI' if unit['arm'] == 'OM16' else None) for unit in registry)
    assert all(set(unit) == {'name', 'arm', 'fold', 'seed', 'action', 'legacy_arm'} for unit in registry)
    assert all(c.base_name(unit) == unit['name'].removesuffix('_LINUX_CONFIRM') for unit in registry)


def test_registry_rejects_unregistered_twelfth_fit(registry):
    specification = c.read(c.SPEC)
    row = specification['reuse_units'].pop()
    row['name'] += '_LINUX_CONFIRM'
    specification['new_units'].append(row)
    c.write(c.SPEC, specification)
    with pytest.raises(AssertionError):
        c.units()


def test_target_guard_precedes_any_archive_access(registry, monkeypatch, tmp_path):
    monkeypatch.setattr(c, 'PUBLIC', tmp_path/'new_public')
    monkeypatch.setattr(c.np, 'load', lambda *args, **kwargs: pytest.fail('TARGET_ARRAY_OPEN'))
    monkeypatch.setattr(c, 'legacy_root', lambda: pytest.fail('DATA_BINDING_ACCESSED_BEFORE_SEAL'))
    with pytest.raises(RuntimeError, match='ALL_11_NEW_SOURCE'):
        c.load_data('HUST', 'test', include_aux_anchors=False)


def test_source_seal_requires_all_11_exact_receipts(registry, monkeypatch, tmp_path):
    monkeypatch.setattr(c, 'PUBLIC', tmp_path/'public')
    monkeypatch.setattr(c, 'REPORT', tmp_path/'report')
    c.write(c.REPORT/'EXPERIMENT_LOCK.json', {'synthetic': True})
    receipts = {}
    for unit in registry:
        if unit['action'] == 'new_train':
            path = c.PUBLIC/'fits'/(unit['name']+'.json')
            c.write(path, dict(status='COMPLETE', unit=unit))
            receipts[unit['name']] = c.sha(path)
    seal = dict(status='ALL_11_NEW_SOURCE_SELECTIONS_SEALED',
                new_fit_receipt_sha256=receipts, lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'))
    c.write(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json', seal)
    assert c.verify_source_seal() == seal
    receipts.pop(next(iter(receipts)))
    c.write(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json', seal)
    with pytest.raises(RuntimeError, match='INVALID_LINUX_CONFIRMATION_SOURCE_SEAL'):
        c.verify_source_seal()


def test_runtime_rebind_preserves_old_initializer_directory(registry, monkeypatch, tmp_path):
    from scripts.common_flow_state_encoder_factorial import common as old
    from scripts.common_flow_state_encoder_factorial import model
    from scripts.common_flow_state_encoder_factorial import runtime_entry as initializer
    monkeypatch.setattr(c, 'PRIVATE', tmp_path/'new_private')
    monkeypatch.setattr(c, 'PUBLIC', tmp_path/'new_public')
    monkeypatch.setattr(c, 'REPORT', tmp_path/'new_report')
    monkeypatch.setattr(c, 'OLD_PRIVATE', tmp_path/'old_private')
    monkeypatch.setattr(c, 'OLD_PUBLIC', tmp_path/'old_public')
    c.write(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json', {'synthetic_hash_identity': 1})
    c.write(c.OLD_PUBLIC/'INPUT_REUSE_AUTHENTICATION.json', {'synthetic_hash_identity': 1})
    monkeypatch.setattr(model, 'CANONICAL_DIRECTORY', c.OLD_PRIVATE/'initializations')
    monkeypatch.setattr(initializer, 'MANIFEST', c.OLD_PRIVATE/'initializations/pooled_projection_manifest.json')
    monkeypatch.setattr(initializer, 'install', lambda: model.build)
    for field in ('ROOT', 'STAGE', 'PRIVATE', 'PUBLIC', 'REPORT', 'CONFIG', 'SPEC', 'TASK',
                  'FOLDS', 'QUERY', 'units', 'verify_lock', 'verify_source_seal', 'load_data',
                  'anchor_root', 'loss_root', 'previous_root', 'legacy_root'):
        monkeypatch.setattr(old, field, getattr(old, field))
    monkeypatch.setattr(old, entry.BOUND_MARKER, False, raising=False)
    entry.install(require_lock=False)
    assert old.PRIVATE == c.PRIVATE and old.PUBLIC == c.PUBLIC and old.REPORT == c.REPORT
    assert old.load_data is c.load_data and old.verify_source_seal is c.verify_source_seal
    assert model.CANONICAL_DIRECTORY == c.OLD_PRIVATE/'initializations'
    assert initializer.MANIFEST == c.OLD_PRIVATE/'initializations/pooled_projection_manifest.json'
    assert all(not str(path).startswith(str(c.OLD_PRIVATE)) for path in (old.PRIVATE, old.PUBLIC, old.REPORT))


def test_formal_environment_rejects_laptop_substitution():
    environment = dict(platform='Linux', python='3.11.9', torch='2.9.1+cu128',
        cuda_runtime='12.8', gpu='NVIDIA RTX A6000', visible_cuda_devices=1,
        cudnn_benchmark=False, cudnn_deterministic=True,
        cuda_matmul_allow_tf32=False, cudnn_allow_tf32=False)
    entry.require_linux_environment(environment)
    environment['gpu'] = 'NVIDIA GeForce RTX 4060 Laptop GPU'
    with pytest.raises(AssertionError, match='RTX_A6000'):
        entry.require_linux_environment(environment)

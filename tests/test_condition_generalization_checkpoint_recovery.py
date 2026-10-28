"""Purely synthetic tests for bounded I/O retry and explicit repair identity."""
from pathlib import Path
import pytest
import torch
from scripts.condition_generalization import checkpoint_recovery as r


def test_replace_retry_serializes_once_and_preserves_rng(tmp_path, monkeypatch):
    target = tmp_path/'resume.pt'
    original_replace, original_save = Path.replace, torch.save
    calls, sleeps, serializations = [], [], []
    def replacement(path, destination):
        calls.append((path, destination))
        if len(calls) < 3:
            raise PermissionError('synthetic Windows reader lock')
        return original_replace(path, destination)
    def save(*args, **kwargs):
        serializations.append(True)
        return original_save(*args, **kwargs)
    monkeypatch.setattr(Path, 'replace', replacement)
    monkeypatch.setattr(torch, 'save', save)
    monkeypatch.setattr(r.time, 'sleep', sleeps.append)
    before = torch.get_rng_state().clone()
    r.save_checkpoint_with_retry(target, {'value': torch.ones(2)})
    assert len(calls) == 3 and len(serializations) == 1 and sleeps == [.25, .25]
    assert torch.equal(torch.get_rng_state(), before)
    assert torch.equal(torch.load(target, weights_only=False)['value'], torch.ones(2))


def test_retry_limit_keeps_complete_tmp_and_existing_checkpoint(tmp_path, monkeypatch):
    target = tmp_path/'resume.pt'
    torch.save({'previous': True}, target)
    calls, sleeps = [], []
    def locked(path, destination):
        calls.append(True)
        raise PermissionError('synthetic persistent lock')
    monkeypatch.setattr(Path, 'replace', locked)
    monkeypatch.setattr(r.time, 'sleep', sleeps.append)
    with pytest.raises(PermissionError):
        r.save_checkpoint_with_retry(target, {'next': torch.ones(1)})
    assert len(calls) == 8 and sleeps == [.25] * 7
    assert torch.load(target, weights_only=False) == {'previous': True}
    assert torch.equal(torch.load(target.with_name('resume.pt.tmp'), weights_only=False)['next'], torch.ones(1))


def test_manifest_binds_only_approved_new_files_and_old_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(r.c, 'ROOT', tmp_path)
    for name in (r.HELPER_PATH, r.TEST_PATH):
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('synthetic source\n', encoding='utf-8')
    lock = {'task_id': 'synthetic frozen task'}
    identity = {'lock_sha256': 'unchanged-original-lock'}
    monkeypatch.setattr(r, 'validate_frozen_identity', lambda: (lock, identity))
    manifest_path = tmp_path/'repair.json'
    r.register_manifest(manifest_path)
    assert r.verify_manifest(manifest_path)[0] == lock
    (tmp_path/r.HELPER_PATH).write_text('changed helper\n', encoding='utf-8')
    with pytest.raises(RuntimeError, match='REPAIR_HELPER_OR_TEST_CHANGED'):
        r.verify_manifest(manifest_path)


def test_checkpoint_inspection_refuses_possible_active_writer():
    with pytest.raises(RuntimeError, match='CONFIRMED_STOPPED_WRITERS'):
        r.inspect_checkpoint('unused.pt', 'unused')

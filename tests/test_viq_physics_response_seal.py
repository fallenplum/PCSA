"""Synthetic guard checks without weights, arrays, forward calls or updates."""
from pathlib import Path
import os
import sys

import pytest


class ReachedSourceLoader(Exception):
    pass


@pytest.fixture
def guarded_stage(tmp_path, monkeypatch):
    runtime_root = os.environ.get('PCSA_AUTHENTICATED_RUNTIME_ROOT')
    if runtime_root:
        import scripts
        source = str(Path(runtime_root) / 'scripts')
        if source not in scripts.__path__:
            scripts.__path__.append(source)
        sys.path.insert(0, runtime_root)
    from scripts.viq_physics_response import data, runtime
    binding = dict(private_root=str(tmp_path / 'SYNTHETIC_PRIVATE'),
                   public_root=str(tmp_path / 'SYNTHETIC_PUBLIC'),
                   execution_lock=str(tmp_path / 'SYNTHETIC_STAGE_LOCK.json'))
    unit = dict(name='SYNTHETIC_DEV_UNIT', context='SYNTHETIC_SOURCE_CONTEXT', fold='HUST',
                arm='CFG_SYNTHETIC', seed=2024, config={})
    spec_path = tmp_path / 'SYNTHETIC_SPEC.json'
    data.write(spec_path, dict(development_units=[unit], fixed_confirmation_units=[]))
    stage_sha, confirmation_sha = 'a' * 64, 'c' * 64
    public, private = Path(binding['public_root']), Path(binding['private_root'])
    data.write(public / 'fits' / (unit['name'] + '.json'), dict(synthetic_not_research=True))
    selected = private / 'fits' / unit['name'] / 'selected.pt'
    selected.parent.mkdir(parents=True, exist_ok=True)
    selected.write_bytes(b'SYNTHETIC_DUMMY_BYTES_NOT_A_CHECKPOINT')
    data.write(public / 'P2_SOURCE_SEALED.json', dict(status='DONE_WITH_EVIDENCE', source_only=True))
    seal = dict(status='DONE_WITH_EVIDENCE', lock_sha256=confirmation_sha, expected_completed_fits=1,
                P2_source_seal_sha256=data.sha(public / 'P2_SOURCE_SEALED.json'),
                new_source_selections=[dict(name=unit['name'], original_stage_lock_sha256=stage_sha,
                    fit_receipt_sha256=data.sha(public / 'fits' / (unit['name'] + '.json')),
                    selected_checkpoint_sha256=data.sha(selected))])
    monkeypatch.setattr(runtime, 'initialize_environment', lambda: None)
    monkeypatch.setattr(runtime, 'authenticate', lambda *_: stage_sha)
    return data, runtime, binding, spec_path, unit, seal


def test_runtime_inner_rejected_before_seal_without_loading_data(guarded_stage, monkeypatch):
    data, runtime, binding, spec_path, unit, _ = guarded_stage
    monkeypatch.setattr(data, 'load', lambda *_args, **_kwargs: pytest.fail('Early inner data load'))
    with pytest.raises(FileNotFoundError, match='ALL_SOURCE_SELECTIONS_SEALED'):
        runtime.evaluate(binding, spec_path, unit, 'inner', 'cpu')


def test_inner_preserves_original_stage_lock_and_checks_p2_identity(guarded_stage, monkeypatch):
    data, runtime, binding, spec_path, unit, seal = guarded_stage
    public = Path(binding['public_root'])
    data.write(public / 'ALL_SOURCE_SELECTIONS_SEALED.json', seal)

    def reached(*_args, **_kwargs):
        raise ReachedSourceLoader

    monkeypatch.setattr(data, 'load', reached)
    # The global seal belongs to CONFIRMATION. This development unit retains
    # the distinct lock of its original source-training stage.
    with pytest.raises(ReachedSourceLoader):
        runtime.evaluate(binding, spec_path, unit, 'inner', 'cpu')
    with pytest.raises(AssertionError):
        runtime.evaluate(binding, spec_path, unit, 'test', 'cpu')
    data.write(public / 'P2_SOURCE_SEALED.json', dict(status='SYNTHETIC_MUTATED'))
    with pytest.raises(AssertionError):
        runtime.evaluate(binding, spec_path, unit, 'inner', 'cpu')


def test_data_inner_requires_seal_before_parent_loading(guarded_stage, monkeypatch):
    data, _, binding, _, _, seal = guarded_stage

    def reached(_binding):
        raise ReachedSourceLoader

    monkeypatch.setattr(data, 'parent_binding', reached)
    with pytest.raises(FileNotFoundError, match='ALL_SOURCE_SELECTIONS_SEALED'):
        data.load(binding, 'SYNTHETIC_CONTEXT', 'HUST', 'inner')
    public = Path(binding['public_root'])
    data.write(public / 'ALL_SOURCE_SELECTIONS_SEALED.json', seal)
    with pytest.raises(ReachedSourceLoader):
        data.load(binding, 'SYNTHETIC_CONTEXT', 'HUST', 'inner')
    seal['expected_completed_fits'] = 2
    data.write(public / 'ALL_SOURCE_SELECTIONS_SEALED.json', seal)
    with pytest.raises(AssertionError):
        data.load(binding, 'SYNTHETIC_CONTEXT', 'HUST', 'inner')


"""Synthetic integration contracts; no real fits, target scoring or Git traffic."""
from pathlib import Path
import sys
import types

import pytest

from scripts.signal_only_4lodo_epo import common as c, data, driver, metrics, preprocessing, publication
from scripts import signal_only_4lodo_epo as package
import numpy as np


def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(c, 'ROOT', tmp_path)
    monkeypatch.setattr(c, 'PRIVATE', tmp_path / '.cache' / c.STAGE)
    monkeypatch.setattr(c, 'PUBLIC', tmp_path / 'results' / c.STAGE)
    monkeypatch.setattr(c, 'REPORT', tmp_path / 'report' / c.STAGE)
    monkeypatch.setattr(c, 'CONFIG', tmp_path / 'configs' / 'config.json')
    monkeypatch.setattr(c, 'LOCK', c.REPORT / 'EXPERIMENT_LOCK.json')
    for path in (c.PRIVATE, c.PUBLIC, c.REPORT):
        path.mkdir(parents=True, exist_ok=True)


def test_finite_registered_matrix_has_exact_contexts_and_seeds():
    initial, confirmation = c.units(False), c.units(True)
    assert len(initial) == 20 and len(confirmation) == 24
    assert len({u['name'] for u in initial + confirmation}) == 44
    assert {u['seed'] for u in initial} == {42}
    assert {u['seed'] for u in confirmation} == {2024, 3407}
    assert {u['arm'] for u in confirmation} == {'B1', 'B3', 'B4'}
    assert {u['fold'] for u in initial} == {'HUST', 'RWTH', 'ISU_ILCC', 'MATR'}
    assert len(c.FOLDS) * len(driver.RIDGE_FAMILIES) == 8


@pytest.mark.parametrize('decision,expected_neural', [('SKIP', 20), ('RUN', 44)])
def test_full_driver_source_seal_precedes_every_fake_target_read(tmp_path, monkeypatch, decision, expected_neural):
    sandbox(tmp_path, monkeypatch)
    events = []
    monkeypatch.setattr(driver.torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(driver.torch.cuda, 'empty_cache', lambda: None)

    def prepare():
        c.write(c.LOCK, {'status': 'synthetic-lock'})
        events.append(('prepare',))
        return c.read(c.LOCK)

    def source_phase(units, lock_sha, include_ridge):
        events.append(('source_phase', len(units), include_ridge))
        assert not any(event[0] == 'target' for event in events)
        assert not (c.PUBLIC / 'SOURCE_SELECTION_SEAL.json').exists()
        for unit in units:
            c.write(c.PUBLIC / 'fits' / (unit['name'] + '.json'), {'status': 'COMPLETE',
                'unit': unit, 'lock_sha256': lock_sha, 'optimizer_updates': 0,
                'source_validation': {'full': {'point_MAPE': 2., 'MAPE': 3., 'MAE': .03}}})
        if include_ridge:
            for fold in c.FOLDS:
                for family in driver.RIDGE_FAMILIES:
                    name = fold + '_' + family
                    c.write(c.PUBLIC / 'ridge' / (name + '.json'), {'status': 'COMPLETE',
                        'fold': fold, 'family': family, 'lock_sha256': lock_sha})

    def gate(source_results):
        assert len(source_results) == 20
        assert set(source_results) == {u['name'] for u in c.units()}
        assert not any(event[0] == 'target' for event in events)
        events.append(('source_gate', decision))
        return {'status': decision, 'additional_fits': 24 if decision == 'RUN' else 0}

    def load(fold, role, source_selection_seal=None):
        assert role == 'test'
        seal = data._verify_target_seal(source_selection_seal)
        assert len(seal['expected_units']) == expected_neural + 8
        assert seal['confirmation_decision'] == decision
        events.append(('target', fold))
        return {'synthetic_no_labels_or_predictions': True}

    def target(unit, pack, family, seal_path):
        data._verify_target_seal(seal_path)
        assert pack == {'synthetic_no_labels_or_predictions': True}
        events.append(('fake_target_unit', unit['name']))
        return {'status': 'SYNTHETIC_ONLY', 'name': unit['name']}

    def report():
        events.append(('report',))
        assert len([e for e in events if e[0] == 'fake_target_unit']) == expected_neural + 8
        return {'status': 'SYNTHETIC_REPORT'}

    monkeypatch.setattr(driver, 'prepare', prepare)
    monkeypatch.setattr(driver, 'verify_lock', lambda: c.read(c.LOCK))
    monkeypatch.setattr(driver, '_source_phase', source_phase)
    monkeypatch.setattr(metrics, 'resource_gate', gate)
    monkeypatch.setattr(preprocessing, 'load', load)
    monkeypatch.setattr(driver, '_target_unit', target)
    monkeypatch.setattr(publication, 'safe_publish', lambda name: events.append(('publish', name)))
    fake_replay=types.SimpleNamespace(run=lambda: events.append(('replay',)))
    fake_report=types.SimpleNamespace(generate=report)
    monkeypatch.setitem(sys.modules, 'scripts.signal_only_4lodo_epo.replay', fake_replay)
    monkeypatch.setitem(sys.modules, 'scripts.signal_only_4lodo_epo.report', fake_report)
    monkeypatch.setattr(package,'replay',fake_replay,raising=False)
    monkeypatch.setattr(package,'report',fake_report,raising=False)
    result = driver.run_all()
    assert result == {'status': 'SYNTHETIC_REPORT'}
    phases = [e for e in events if e[0] == 'source_phase']
    assert phases == [('source_phase', 20, True)] + ([('source_phase', 24, False)] if decision == 'RUN' else [])
    first_target = next(i for i,e in enumerate(events) if e[0] == 'target')
    assert all(i < first_target for i,e in enumerate(events) if e[0] in ('source_phase','source_gate'))
    assert [e[1] for e in events if e[0] == 'target'] == list(c.FOLDS)


def test_failed_unit_is_retained_and_blocks_gate_and_target(tmp_path, monkeypatch):
    sandbox(tmp_path, monkeypatch)
    monkeypatch.setattr(driver.torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(driver, 'prepare', lambda: c.write(c.LOCK, {'synthetic': True}))
    monkeypatch.setattr(driver, 'verify_lock', lambda: None)
    monkeypatch.setattr(publication, 'safe_publish', lambda name: None)
    calls = []

    def source_phase(units, lock_sha, include_ridge):
        calls.append(len(units))
        driver._failure(units[0]['name'], 'NEURAL', RuntimeError('synthetic failure; no training'))

    monkeypatch.setattr(driver, '_source_phase', source_phase)
    monkeypatch.setattr(metrics, 'resource_gate', lambda *a: pytest.fail('gate after failed unit'))
    monkeypatch.setattr(preprocessing, 'load', lambda *a, **k: pytest.fail('target read after failure'))
    with pytest.raises(RuntimeError, match='FORMAL_UNIT_FAILURES_RETAINED_NO_TARGET_SCORING'):
        driver.run_all()
    assert calls == [20]
    failure = c.read(c.PUBLIC / 'failures' / (c.units()[0]['name'] + '.json'))
    assert failure['status'] == 'FAILED_RETAINED'
    assert failure['no_automatic_fresh_retry'] is True


@pytest.mark.parametrize('kind,expected_error', [('config','EXPERIMENT_CONFIG_CHANGED'),
    ('data','FROZEN_DATA_MANIFEST_CHANGED'), ('code','FROZEN_CODE_CHANGED'),
    ('document','FROZEN_DOCUMENT_CHANGED')])
def test_frozen_config_data_code_and_documents_cannot_change(tmp_path, monkeypatch, kind, expected_error):
    sandbox(tmp_path, monkeypatch)
    code = c.ROOT / 'module.py'; code.write_text('x = 1\n')
    doc = c.REPORT / 'MODEL_SPEC.md'; doc.write_text('frozen\n')
    c.write(c.CONFIG, {'synthetic': 'config'})
    data_path = c.PRIVATE / 'DATA_MANIFEST.json'; c.write(data_path, {'synthetic': 'data'})
    c.write(c.LOCK, {'config_sha256':c.sha(c.CONFIG),'data_manifest_sha256':c.sha(data_path),
        'code_sha256':{'module.py':c.sha(code)},
        'document_sha256':{doc.relative_to(c.ROOT).as_posix():c.sha(doc)}})
    monkeypatch.setattr(data, 'prepare', lambda: None)
    driver.verify_lock()
    changed = {'config':c.CONFIG,'data':data_path,'code':code,'document':doc}[kind]
    changed.write_text('changed\n')
    with pytest.raises(RuntimeError, match=expected_error):
        driver.verify_lock()


def test_cached_test_preprocessing_still_requires_exact_source_seal(tmp_path, monkeypatch):
    sandbox(tmp_path, monkeypatch)
    # The gate must run before any cache metadata, manifest or target label is read.
    with pytest.raises(RuntimeError, match='TARGET_LABELS_REQUIRE_SOURCE_SELECTION_SEAL'):
        preprocessing.load('HUST','test')


def test_microbatch_trim_never_discards_supported_token_after_mask_hole():
    pack={'raw':np.zeros((1,100,2,150,3),np.float32),
          'point_mask':np.ones((1,100,2,150),bool),
          'path_features':np.zeros((1,100,2,4,16),np.float32),
          'path_mask':np.zeros((1,100,2,4),bool)}
    pack['path_mask'][...,0]=True
    pack['path_mask'][...,3]=True
    pack['path_features'][...,3,0]=42.
    # Real extractor produces packed tokens. A defensive packed-only rejection
    # is also valid; silently dropping a supported token is never valid.
    try:
        tensors=driver.train.make_tensors(pack,slice(None),'cpu')
    except RuntimeError as error:
        assert 'PACKED' in str(error) or 'PADDING' in str(error)
        return
    assert tensors['path_features'].shape[-2]==4
    assert bool((tensors['path_features'][...,3,0]==42.).all())


def test_resource_gate_uses_source_macro_not_point_weighted_selection_risk():
    results={f'{fold}_{arm}_seed42':{'full':{'MAPE':10.,'MAE':.03,'point_MAPE':1.}}
             for fold in c.FOLDS for arm in c.ARMS}
    for fold in c.FOLDS:
        results[f'{fold}_B3_seed42']['full']={'MAPE':9.,'MAE':.025,'point_MAPE':100.}
    assert metrics.resource_gate(results)['status']=='RUN'


def test_publication_allowlist_excludes_private_arrays_weights_and_unrelated_files(tmp_path, monkeypatch):
    sandbox(tmp_path, monkeypatch)
    wanted = c.ROOT / 'scripts/signal_only_4lodo_epo/a.py'
    wanted.parent.mkdir(parents=True); wanted.write_text('x=1\n')
    c.write(c.PUBLIC / 'aggregate.json', {'mean': 1.})
    c.write(c.PRIVATE / 'private.json', {'private': True})
    (c.PUBLIC / 'weights.pt').write_bytes(b'not-a-real-weight')
    (c.PUBLIC / 'labels.npz').write_bytes(b'not-real-labels')
    unrelated = c.ROOT / 'other.csv'; unrelated.write_text('a,b\n')
    allowed = set(publication.allowed_paths())
    assert 'scripts/signal_only_4lodo_epo/a.py' in allowed
    assert (c.PUBLIC/'aggregate.json').relative_to(c.ROOT).as_posix() in allowed
    assert not any('.cache/' in p or p.endswith(('.npz','.pt')) for p in allowed)
    assert 'other.csv' not in allowed


def test_unreviewed_staged_file_blocks_git_add_and_push(tmp_path, monkeypatch):
    sandbox(tmp_path, monkeypatch)
    calls=[]

    def git(*args, **kwargs):
        calls.append(args)
        if args == ('branch','--show-current'): return c.BRANCH
        if args == ('diff','--cached','--name-only'): return 'unrelated_private.csv'
        pytest.fail('publication reached mutation after unreviewed stage')

    monkeypatch.setattr(publication,'git',git)
    with pytest.raises(RuntimeError,match='UNREVIEWED_STAGED_FILES'):
        publication.publish('synthetic')
    assert not any(a[0] in ('add','commit','push') for a in calls)


def test_publication_failure_is_local_and_does_not_invoke_training(tmp_path, monkeypatch):
    sandbox(tmp_path, monkeypatch)
    monkeypatch.setattr(publication,'publish',lambda name: (_ for _ in ()).throw(RuntimeError('synthetic offline')))
    monkeypatch.setattr(driver.train,'fit',lambda *a,**k: pytest.fail('publication must not train'))
    assert publication.safe_publish('synthetic publish') is None
    receipts=list((c.PRIVATE/'publication_failures').glob('*.json'))
    assert len(receipts)==1
    assert c.read(receipts[0])['repeat_training'] is False

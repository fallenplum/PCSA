import pytest
import numpy as np

from scripts.source_transfer_failure_v1 import common as c, driver


def test_authenticated_rejects_path_escape_and_byte_change(tmp_path):
    root = tmp_path / 'private'
    root.mkdir()
    outside = tmp_path / 'other.json'
    outside.write_text('{}')
    with pytest.raises(RuntimeError, match='ARTIFACT_HASH_OR_ROOT_CHANGED'):
        c.authenticated(root, {'path': '../other.json', 'sha256': c.sha(outside)})
    p = root / 'inside.json'
    p.write_text('{}')
    item = c.item(p, root)
    p.write_text('{"changed":true}')
    with pytest.raises(RuntimeError, match='ARTIFACT_HASH_OR_ROOT_CHANGED'):
        c.authenticated(root, item)


def test_historical_test_targets_require_preanalysis_before_decode(tmp_path, monkeypatch):
    monkeypatch.setattr(c, 'PREANALYSIS_LOCK', tmp_path / 'missing.json')
    monkeypatch.setattr(c, 'data_manifest', lambda: {'splits': {'G1': {
        'roles': {'test_prefix': {'name': 'prefix'}}, 'test_target_archive': {'name': 'target'}}}})
    monkeypatch.setattr(c, 'resolve_ref', lambda item: item['name'])
    calls = []
    def load(path, keys=None):
        calls.append(path)
        return {'ids': np.array(['synthetic'])}
    monkeypatch.setattr(c, 'load_npz', load)
    with pytest.raises(RuntimeError, match='PREANALYSIS_RULES_REQUIRED'):
        c.load_role('G1', 'test')
    assert calls == ['prefix']


def test_stale_synthetic_receipt_blocks_any_preparation(tmp_path, monkeypatch):
    monkeypatch.setattr(c, 'LOCK', tmp_path / 'not_yet_frozen.json')
    monkeypatch.setattr(c, 'ROOT', tmp_path)
    monkeypatch.setattr(c, 'PUBLIC', tmp_path / 'public')
    code = tmp_path / 'module.py'
    code.write_text('CURRENT=1\n')
    monkeypatch.setattr(driver, 'code_paths', lambda: [code])
    c.write(c.PUBLIC / 'SYNTHETIC_TESTS.json', {'status': 'PASS', 'tests_failed': 0,
            'code_sha256': {'module.py': 'old hash'}})
    monkeypatch.setattr(driver, 'check_p0', lambda: pytest.fail('stale acceptance must precede P0/fit'))
    with pytest.raises(RuntimeError, match='LIVE_CODE_SYNTHETIC_ACCEPTANCE_REQUIRED'):
        driver.prepare()
    assert not c.LOCK.exists()


def test_p0_tamper_blocks_new_grids(tmp_path, monkeypatch):
    monkeypatch.setattr(c, 'PUBLIC', tmp_path / 'public')
    monkeypatch.setattr(c, 'PRIVATE', tmp_path / 'private')
    monkeypatch.setattr(c, 'PREANALYSIS_LOCK', tmp_path / 'rules.json')
    c.write(c.PREANALYSIS_LOCK, {'fixed': True})
    c.write(c.PUBLIC / 'p0.json', {'metric': 1})
    c.write(c.PRIVATE / 'P0_DETAILS.json', {'private': True})
    c.write(c.PUBLIC / 'P0_COMPLETE.json', {'status': 'COMPLETE',
            'rules_sha256': c.sha(c.PREANALYSIS_LOCK),
            'public_sha256': {'p0.json': c.sha(c.PUBLIC / 'p0.json')},
            'private_details_sha256': c.sha(c.PRIVATE / 'P0_DETAILS.json'),
            'new_Ridge_fits': 0, 'new_optimizer_updates': 0, 'neural_forward_calls': 0})
    assert driver.check_p0()['status'] == 'COMPLETE'
    c.write(c.PUBLIC / 'p0.json', {'metric': 2})
    with pytest.raises(RuntimeError, match='P0_AGGREGATE_CHANGED'):
        driver.check_p0()

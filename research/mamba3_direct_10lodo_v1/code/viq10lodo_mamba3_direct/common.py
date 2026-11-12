"""Frozen VIQ-only ten-domain task contract for one direct-head control."""
from pathlib import Path
from scripts.viq10lodo import common as base

ROOT = Path(__file__).resolve().parents[2]
STAGE = 'viq_only_10lodo_mamba3_direct_v1'
PRIVATE = ROOT / '.cache' / STAGE
PUBLIC = ROOT / 'results' / STAGE
REPORT = ROOT / 'report' / STAGE
CONFIG = ROOT / 'configs' / STAGE
SPEC = CONFIG / 'SPEC.json'
FOLDS = base.FOLDS
SEEDS = (31415, 2024, 1234)
ARMS = NEW_ARMS = ('Mamba3-Direct',)
QUERY = base.QUERY
read, write, sha = base.read, base.write, base.sha
save_npz, atomic_replace, process_lock = base.save_npz, base.atomic_replace, base.process_lock


def units():
    rows = read(SPEC)['new_units']
    assert len(rows) == 30 and len({row['name'] for row in rows}) == 30
    return rows


def load_data(fold, role, *, arm=None, include_aux_anchors=True, **kwargs):
    if role == 'test':
        verify_source_seal()
    return base.load_data(fold, role, include_reference=False,
                          include_capacity_state=role == 'train' and include_aux_anchors,
                          include_aux_life=False)


def verify_lock():
    lock = read(REPORT / 'EXPERIMENT_LOCK.json')
    assert lock['units'] == units() and lock['new_fits'] == 30
    for relative, expected in {**lock['code_sha256'], **lock['artifact_sha256']}.items():
        assert sha(ROOT / relative) == expected, relative
    return lock


def verify_source_seal():
    verify_lock()
    seal = read(PUBLIC / 'SOURCE_SELECTIONS_SEALED.json')
    assert seal['status'] == 'ALL_30_SOURCE_SELECTIONS_AND_REPLAYS_SEALED'
    assert seal['lock_sha256'] == sha(REPORT / 'EXPERIMENT_LOCK.json')
    assert set(seal['fit_receipt_sha256']) == {row['name'] for row in units()}
    for name, expected in seal['fit_receipt_sha256'].items():
        assert sha(PUBLIC / 'fits' / (name + '.json')) == expected
        assert sha(PUBLIC / 'source_replay_receipts' / (name + '.json')) == seal['source_replay_sha256'][name]
    return seal

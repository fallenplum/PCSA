"""One frozen VIQ-only cohort and source-only training contract."""
from pathlib import Path
import numpy as np
import torch
from scripts.viq10lodo import common as base

ROOT = Path(__file__).resolve().parents[2]
STAGE = 'viq_only_10lodo_srsr_head_anchor_v1'
PRIVATE = ROOT / '.cache' / STAGE
PUBLIC = ROOT / 'results' / STAGE
REPORT = ROOT / 'report' / STAGE
CONFIG = ROOT / 'configs' / STAGE
SPEC = CONFIG / 'SPEC.json'
FOLDS = base.FOLDS
SEEDS = (31415, 2024, 1234)
NEW_ARMS = ('SR111-DIRECT', 'SR000-DIRECT', 'SR000-QUERY', 'RLinear-VIQ',
            'SR111-AnchorRaw', 'SR111-AnchorDeep')
ARMS = NEW_ARMS
QUERY = base.QUERY
read, write, sha = base.read, base.write, base.sha
save_npz, atomic_replace, process_lock = base.save_npz, base.atomic_replace, base.process_lock


def units():
    rows = read(SPEC)['new_units']
    assert len(rows) == 176 and len({row['name'] for row in rows}) == 176
    return rows


def load_data(fold, role, *, arm=None, include_aux_anchors=True, **kwargs):
    if role == 'test':
        verify_source_seal()
    return base.load_data(
        fold, role, include_reference=True,
        include_capacity_state=role == 'train' and include_aux_anchors,
        include_aux_life=False)


def inputs_for(pack, index, arm=None, device='cuda'):
    """Only the frozen deployment tensors enter any predictor."""
    result = {
        'raw': torch.as_tensor(np.ascontiguousarray(pack['raw'][index]),
                               dtype=torch.float32, device=device),
        'point_mask': torch.as_tensor(np.ascontiguousarray(pack['point_mask'][index]),
                                      dtype=torch.bool, device=device),
    }
    if 'reference' in pack:
        result['reference'] = torch.as_tensor(np.ascontiguousarray(pack['reference'][index]),
                                              dtype=torch.float32, device=device)
    return result


def verify_lock():
    lock = read(REPORT / 'EXPERIMENT_LOCK.json')
    assert lock['units'] == units() and lock['new_fits'] == 176
    for relative, expected in {**lock['code_sha256'], **lock['artifact_sha256']}.items():
        assert sha(ROOT / relative) == expected, relative
    return lock


def verify_source_seal():
    verify_lock()
    seal = read(PUBLIC / 'SOURCE_SELECTIONS_SEALED.json')
    assert seal['status'] == 'ALL_176_SOURCE_SELECTIONS_AND_REPLAYS_SEALED'
    assert seal['lock_sha256'] == sha(REPORT / 'EXPERIMENT_LOCK.json')
    assert set(seal['fit_receipt_sha256']) == {row['name'] for row in units()}
    for name, expected in seal['fit_receipt_sha256'].items():
        assert sha(PUBLIC / 'fits' / (name + '.json')) == expected
        assert sha(PUBLIC / 'source_replay_receipts' / (name + '.json')) == seal['source_replay_sha256'][name]
    return seal

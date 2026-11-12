"""The unchanged cohort and source-only boundary for experiments A through D."""
from __future__ import annotations

import functools
from pathlib import Path
import numpy as np
import torch

from scripts.viq10lodo import common as base


ROOT = Path(__file__).resolve().parents[2]
STAGE = 'viq_only_10lodo_representation_head_mechanism_v1'
PRIVATE = ROOT / '.cache' / STAGE
PUBLIC = ROOT / 'results' / STAGE
REPORT = ROOT / 'report' / STAGE
CONFIG = ROOT / 'configs' / STAGE
SPEC = CONFIG / 'SPEC.json'
FOLDS = base.FOLDS
SEEDS = (31415, 2024, 1234)
QUERY = base.QUERY
CUTOFFS = (40, 60, 80, 100)
ENCODERS = ('FLOW', 'DIRECT', 'QUERY')
HEADS = ('FLOW', 'DIRECT', 'QUERY')
NEW_ARMS = tuple('B-' + encoder + '-' + head for encoder in ENCODERS for head in HEADS) + (
    'D-RAW-LINEAR', 'D-NORM-LINEAR', 'D-FULL-MLP')
read, write, sha = base.read, base.write, base.sha
save_npz, atomic_replace, process_lock = base.save_npz, base.atomic_replace, base.process_lock


def math_flags():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def units():
    rows = read(SPEC)['new_units']
    assert len(rows) == len({row['name'] for row in rows}) == 360
    return rows


def encoder_units():
    rows = read(SPEC)['encoder_units']
    assert len(rows) == len({row['name'] for row in rows}) == 90
    return rows


def binding(encoder, fold, seed):
    names = read(PRIVATE / 'SOURCE_BINDINGS.json')['units']
    return next(row for row in names if row['encoder'] == encoder
                and row['fold'] == fold and row['seed'] == int(seed))


def cache_paths(encoder, fold, seed, role):
    name = f'{encoder}__{fold}__seed{int(seed)}'
    root = PRIVATE / 'representations' / name
    return root / (role + '.npz'), root / (role + '.json')


def supervision_path(fold, role):
    return PRIVATE / 'supervision' / fold / (role + '.npz')


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def load_supervision(fold, role):
    if role == 'test':
        verify_source_seal()
    path = supervision_path(fold, role)
    metadata = read(path.with_suffix('.json'))
    assert metadata['archive_sha256'] == sha(path)
    pack = arrays(path)
    pack['supervision_archive_path'] = path.relative_to(ROOT).as_posix()
    pack['supervision_archive_sha256'] = metadata['archive_sha256']
    return pack


def load_data(fold, role, *, arm, seed=None, encoder=None, include_aux_anchors=True, **kwargs):
    if role == 'test':
        verify_source_seal()
    pack = load_supervision(fold, role)
    if arm.startswith('B-'):
        producer = encoder or arm.split('-')[1]
        path, receipt_path = cache_paths(producer, fold, seed, role)
        receipt = read(receipt_path)
        assert receipt['status'] == 'COMPLETE_FROZEN_REPRESENTATION_CACHE'
        assert receipt['archive_sha256'] == sha(path)
        cached = arrays(path)
        np.testing.assert_array_equal(cached['ids'], pack['ids'])
        np.testing.assert_array_equal(cached['domains'], pack['domains'])
        pack['summary_by_cutoff'] = cached['summary_by_cutoff']
        pack['anchor_by_cutoff'] = cached['anchor_by_cutoff']
        pack['representation_cache_sha256'] = receipt['archive_sha256']
        pack['kind'] = 'B'
    else:
        original = base.load_data(fold, role, include_reference=False,
                                  include_capacity_state=role == 'train', include_aux_life=False)
        np.testing.assert_array_equal(original['ids'], pack['ids'])
        for name in ('raw', 'point_mask'):
            pack[name] = original[name]
        pack['kind'] = 'D'
    return pack


def inputs_for(pack, index, arm=None, device='cuda'):
    if pack['kind'] == 'B':
        return {key: torch.as_tensor(np.ascontiguousarray(pack[key][index]), dtype=torch.float32,
                                     device=device)
                for key in ('summary_by_cutoff', 'anchor_by_cutoff')}
    return dict(raw=torch.as_tensor(np.ascontiguousarray(pack['raw'][index]),
                                    dtype=torch.float32, device=device),
                point_mask=torch.as_tensor(np.ascontiguousarray(pack['point_mask'][index]),
                                           dtype=torch.bool, device=device))


@functools.lru_cache(maxsize=1)
def verify_lock():
    lock = read(REPORT / 'EXPERIMENT_LOCK.json')
    assert lock['units'] == units() and lock['new_fits'] == 360
    for relative, expected in {**lock['code_sha256'], **lock['artifact_sha256']}.items():
        assert sha(ROOT / relative) == expected, relative
    return lock


def verify_source_seal():
    verify_lock()
    path = PUBLIC / 'SOURCE_SELECTIONS_SEALED.json'
    seal = read(path)
    assert seal['status'] == 'ALL360_SOURCE_FITS_AND_A_PROBES_SEALED'
    assert seal['target_used_for_selection'] is False and seal['analytic_probe_fits'] == 900
    assert seal['lock_sha256'] == sha(REPORT / 'EXPERIMENT_LOCK.json')
    assert seal['a_source_probes_sha256'] == sha(PUBLIC / 'A_SOURCE_PROBES_COMPLETE.json')
    assert len(seal['fit_receipt_sha256']) == len(seal['source_replay_sha256']) == 360
    for name, expected in seal['fit_receipt_sha256'].items():
        assert sha(PUBLIC / 'fits' / (name + '.json')) == expected
        assert sha(PUBLIC / 'source_replay_receipts' / (name + '.json')) == seal['source_replay_sha256'][name]
    return seal

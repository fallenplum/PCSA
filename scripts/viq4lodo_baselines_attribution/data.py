"""Authenticate and reuse the prior locked caches; no split/scaler/data rebuild."""
from pathlib import Path
import numpy as np
from . import common as c

PRIOR_LOCK_SHA = 'ed85c2a7b761ddc4ee203d40c9b78ada91b0c6724146248f3ca9c2daed8458f7'
PRIOR_MANIFEST_SHA = '0df7371ca38551815bf75c479bf48253d251f196410501853696f7ff052d90ae'

def verify_prior():
    c.require(c.sha(c.PRIOR_REPORT / 'EXPERIMENT_LOCK.json') == PRIOR_LOCK_SHA,
        'PRIOR_LOCK_CHANGED')
    c.require(c.sha(c.PRIOR_PRIVATE / 'DATA_MANIFEST.json') == PRIOR_MANIFEST_SHA,
        'PRIOR_DATA_MANIFEST_CHANGED')
    lock = c.read(c.PRIOR_REPORT / 'EXPERIMENT_LOCK.json')
    for rel, digest in lock['code_sha256'].items():
        c.require(c.sha(c.ROOT / rel) == digest, 'INHERITED_FROZEN_CODE_CHANGED_' + rel)
    complete = c.read(c.PRIOR_PUBLIC / 'COMPLETE.json')
    c.require(complete['status'] == 'COMPLETE_VERIFIED'
        and complete['experiment_lock_sha256'] == PRIOR_LOCK_SHA, 'PRIOR_NOT_COMPLETE')
    manifest = c.read(c.PRIOR_PRIVATE / 'DATA_MANIFEST.json')
    return manifest

def load_prior_pack(fold, role, include_path=True):
    c.require(fold in c.FOLDS and role in ('train', 'val', 'test'), 'UNKNOWN_PRIOR_ROLE')
    manifest = verify_prior()
    root = c.PRIOR_PRIVATE / 'features' / fold
    metadata = c.read(root / (role + '.json'))
    c.require(metadata['data_manifest_sha256'] == PRIOR_MANIFEST_SHA
        and c.sha(root / (role + '.npz')) == metadata['archive_sha256'], 'PRIOR_CACHE_CHANGED')
    if role == 'test':
        c.require(c.sha(c.PRIOR_PUBLIC / 'SOURCE_SELECTION_SEAL.json') ==
            metadata['source_selection_seal_sha256'], 'PRIOR_TARGET_SEAL_CHANGED')
    wanted = {'raw', 'point_mask', 'ids', 'domains', 'query_records', 'scaler_sha256',
        'target_encoded', 'loss_mask', 'score_mask', 'legacy_score_mask',
        'anchor_label_encoded', 'anchor_capacity_state', 'original_target_mask'}
    if include_path:
        wanted |= {'path_features', 'path_mask', 'path_bin_index', 'path_run_index', 'path_run_starts'}
    with np.load(root / (role + '.npz'), allow_pickle=False) as archive:
        pack = {k: archive[k].copy() for k in archive.files if k in wanted}
    count = c.COUNTS[fold][('train', 'val', 'test').index(role)]
    c.require(pack['raw'].shape == (count, 100, 2, 150, 3)
        and pack['point_mask'].shape == (count, 100, 2, 150), 'PRIOR_ROLE_SHAPE_CHANGED')
    role_record = manifest['folds'][fold]['roles']
    role_file = c.PRIOR_PRIVATE / role_record['path']
    c.require(c.sha(role_file) == role_record['sha256'], 'PRIOR_ROLES_CHANGED')
    c.require(pack['ids'].astype(str).tolist() == c.read(role_file)[role], 'PRIOR_ROLE_ORDER_CHANGED')
    c.require(np.isfinite(pack['raw']).all() and not pack['raw'][~pack['point_mask']].any(),
        'INVALID_RAW_SUPPORT_OR_NONFINITE')
    c.require(np.array_equal(pack['query_records'], c.queries()), 'FIXED_QUERY_COORDINATES_CHANGED')
    return pack

def load_for_new_model(fold, role, source_selection_seal=None):
    if role == 'test':
        c.require(source_selection_seal is not None, 'NEW_MODEL_TARGET_REQUIRES_NEW_SOURCE_SEAL')
        seal = c.read(source_selection_seal)
        c.require(seal['status'] == 'ALL_8_SOURCE_SELECTIONS_SEALED'
            and seal['lock_sha256'] == c.sha(c.LOCK)
            and set(seal['unit_receipts']) == {u['name'] for u in c.units()},
            'NEW_SOURCE_SEAL_INVALID')
        for name, digest in seal['unit_receipts'].items():
            c.require(c.sha(c.PUBLIC / 'fits' / (name + '.json')) == digest,
                'SEALED_SOURCE_RECEIPT_CHANGED')
    return load_prior_pack(fold, role, include_path=False)

def reuse_inventory():
    verify_prior()
    files = [c.PRIOR_REPORT / 'EXPERIMENT_LOCK.json', c.PRIOR_PUBLIC / 'COMPLETE.json',
        c.PRIOR_PUBLIC / 'SOURCE_SELECTION_SEAL.json', c.PRIOR_PUBLIC / 'TARGET_RESULTS.json',
        c.PRIOR_PRIVATE / 'DATA_MANIFEST.json']
    for fold in c.FOLDS:
        for role in ('train', 'val', 'test'):
            root = c.PRIOR_PRIVATE / 'features' / fold
            meta = c.read(root / (role + '.json'))
            c.require(c.sha(root / (role + '.npz')) == meta['archive_sha256'], 'CACHE_INVENTORY_CHANGED')
            files += [root / (role + '.json'), root / (role + '.npz')]
        for arm in c.OLD_ARMS:
            name = fold + '_' + arm + ('_seed42' if arm.startswith('B') else '')
            family = 'fits' if arm.startswith('B') else 'ridge'
            receipt = c.read(c.PRIOR_PUBLIC / family / (name + '.json'))
            selected = c.PRIOR_PRIVATE / family / name / ('selected.pt' if family == 'fits' else 'coefficients.npz')
            key = 'selected_checkpoint_sha256' if family == 'fits' else 'coefficient_sha256'
            c.require(c.sha(selected) == receipt[key], 'PRIOR_SELECTED_CHANGED')
            va = c.PRIOR_PRIVATE / family / name / 'source_validation.npz'
            c.require(c.sha(va) == receipt['validation_archive_sha256'], 'PRIOR_VALIDATION_CHANGED')
            tr = c.read(c.PRIOR_PUBLIC / 'target_receipts' / (name + '.json'))
            ta = c.PRIOR_PRIVATE / 'target' / (name + '.npz')
            c.require(c.sha(ta) == tr['archive_sha256'], 'PRIOR_TARGET_CHANGED')
            files += [selected, va, ta, c.PRIOR_PUBLIC / family / (name + '.json'),
                c.PRIOR_PUBLIC / 'target_receipts' / (name + '.json')]
    private = {'status': 'AUTHENTICATED_REUSE_NO_NEW_DATA_AUDIT',
        'artifacts': [{'relative_to_prior_root': p.relative_to(c.PRIOR_ROOT).as_posix(),
            'sha256': c.sha(p)} for p in files],
        'new_ridge_fits': 0, 'new_splits': 0, 'new_scalers': 0,
        'counts': c.COUNTS, 'prior_lock_sha256': PRIOR_LOCK_SHA,
        'data_manifest_sha256': PRIOR_MANIFEST_SHA}
    c.write(c.PRIVATE / 'REUSE_INVENTORY.json', private)
    public = {k: v for k, v in private.items() if k != 'artifacts'}
    public.update(authenticated_artifact_count=len(files),
        private_inventory_sha256=c.sha(c.PRIVATE / 'REUSE_INVENTORY.json'))
    c.write(c.PUBLIC / 'REUSE_AUTHENTICATION.json', public)
    return public

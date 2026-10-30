"""Authenticated byte-for-byte reuse of the existing VIQ four-LODO data.

No split, target, preprocessing statistic or label is reconstructed here. The
one preparation replay verifies only the existing RAW-prefix affine transform;
target labels are not decoded until all twelve new source selections are sealed.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from . import common as c


ATTR_LOCK_SHA = 'bd90a999ea45a3794e05299a07de3f2652e295db24972c0fe2a3a66d1ac918e0'
ATTR_COMPLETE_SHA = 'ce656af5f39dbef07ad266be1fa610ee800fd128edaff0cca88f9320b606205e'
EPO_LOCK_SHA = 'ed85c2a7b761ddc4ee203d40c9b78ada91b0c6724146248f3ca9c2daed8458f7'
EPO_MANIFEST_SHA = '0df7371ca38551815bf75c479bf48253d251f196410501853696f7ff052d90ae'
_INPUT_KEYS = ('raw', 'point_mask', 'ids', 'domains', 'query_records', 'scaler_sha256')
_LABEL_KEYS = ('target_encoded', 'loss_mask', 'score_mask', 'legacy_score_mask',
    'anchor_label_encoded', 'anchor_capacity_state', 'original_target_mask')


def _roots():
    return (c.ROOT.parent/'_viq4lodo_baselines_attribution_worktree',
        c.ROOT.parent/'_signal_only_4lodo_epo_worktree')


def array_sha(value):
    a = np.ascontiguousarray(value)
    return hashlib.sha256(str(a.dtype).encode() + str(tuple(a.shape)).encode()
        + a.tobytes()).hexdigest()


def _old_identity(full=False):
    attr, epo = _roots()
    lock_file = attr/'report/viq4lodo_baselines_attribution_v1/EXPERIMENT_LOCK.json'
    complete_file = attr/'results/viq4lodo_baselines_attribution_v1/COMPLETE.json'
    auth_file = attr/'results/viq4lodo_baselines_attribution_v1/REUSE_AUTHENTICATION.json'
    inventory_file = attr/'.cache/viq4lodo_baselines_attribution_v1/REUSE_INVENTORY.json'
    c.require(c.sha(lock_file) == ATTR_LOCK_SHA and c.sha(complete_file) == ATTR_COMPLETE_SHA,
        'PREDECESSOR_FROZEN_IDENTITY_CHANGED')
    lock, complete, auth = c.read(lock_file), c.read(complete_file), c.read(auth_file)
    c.require(complete['status'] == 'COMPLETE_VERIFIED'
        and complete['experiment_lock_sha256'] == ATTR_LOCK_SHA
        and c.sha(auth_file) == lock['reuse_authentication_sha256']
        and c.sha(inventory_file) == auth['private_inventory_sha256'],
        'PREDECESSOR_REUSE_AUTHENTICATION_CHAIN_CHANGED')
    inventory = c.read(inventory_file)
    c.require(len(inventory['artifacts']) == auth['authenticated_artifact_count'] == 149,
        'PREDECESSOR_REUSE_INVENTORY_COUNT_CHANGED')
    manifest_file = epo/'.cache/signal_only_4lodo_epo_v1/DATA_MANIFEST.json'
    c.require(c.sha(manifest_file) == EPO_MANIFEST_SHA
        and c.sha(epo/'report/signal_only_4lodo_epo_v1/EXPERIMENT_LOCK.json') == EPO_LOCK_SHA,
        'ORIGINAL_DATA_LOCK_OR_MANIFEST_CHANGED')
    if full:
        for row in inventory['artifacts']:
            path = (epo/row['relative_to_prior_root']).resolve()
            c.require(path.is_relative_to(epo.resolve()) and c.sha(path) == row['sha256'],
                'PREDECESSOR_REUSED_ARTIFACT_CHANGED')
        for rel, digest in lock['code_sha256'].items():
            c.require(c.sha(c.ROOT/rel) == digest, 'INHERITED_SOURCE_IMPLEMENTATION_CHANGED')
        for row in complete['outputs']:
            c.require(c.sha(attr/row['path']) == row['sha256'],
                'PREDECESSOR_COMPLETION_OUTPUT_CHANGED')
    return {'attr': attr, 'epo': epo, 'inventory': inventory,
        'inventory_sha256': c.sha(inventory_file), 'auth_sha256': c.sha(auth_file),
        'manifest': c.read(manifest_file)}


def _authenticated(epo, record):
    root = (epo/'.cache/signal_only_4lodo_epo_v1').resolve()
    path = (root/record['path']).resolve()
    c.require(path.is_relative_to(root) and c.sha(path) == record['sha256'],
        'ORIGINAL_FOLD_ARTIFACT_CHANGED')
    return path


def _role_files(identity, fold, role):
    root = identity['epo']/'.cache/signal_only_4lodo_epo_v1/features'/fold
    meta_file, arrays_file = root/(role+'.json'), root/(role+'.npz')
    hashes = {r['relative_to_prior_root']: r['sha256'] for r in identity['inventory']['artifacts']}
    for path in (meta_file, arrays_file):
        rel = path.relative_to(identity['epo']).as_posix()
        c.require(rel in hashes and c.sha(path) == hashes[rel], 'FIXED_ROLE_ARCHIVE_CHANGED')
    meta = c.read(meta_file)
    c.require(meta['data_manifest_sha256'] == EPO_MANIFEST_SHA
        and meta['archive_sha256'] == c.sha(arrays_file), 'ROLE_MANIFEST_IDENTITY_CHANGED')
    return meta_file, arrays_file


def _load_fixed(identity, fold, role, labels):
    c.require(fold in c.FOLDS and role in ('train', 'val', 'test'), 'UNKNOWN_FIXED_DATA_ROLE')
    _, arrays = _role_files(identity, fold, role)
    wanted = set(_INPUT_KEYS) | (set(_LABEL_KEYS) if labels else set())
    with np.load(arrays, allow_pickle=False) as archive:
        pack = {key: archive[key].copy() for key in archive.files if key in wanted}
    count = c.COUNTS[fold][('train', 'val', 'test').index(role)]
    records = identity['manifest']['folds'][fold]
    roles = c.read(_authenticated(identity['epo'], records['roles']))
    c.require(pack['raw'].shape == (count, 100, 2, 150, 3)
        and pack['point_mask'].shape == (count, 100, 2, 150)
        and pack['raw'].dtype == np.float32 and pack['point_mask'].dtype == np.bool_,
        'FIXED_RAW_SHAPE_OR_DTYPE_CHANGED')
    c.require(pack['ids'].astype(str).tolist() == roles[role]
        and pack['domains'].astype(str).tolist()
            == [identity['manifest']['cells'][name]['domain'] for name in roles[role]],
        'FIXED_ROLE_ORDER_CHANGED')
    c.require(np.isfinite(pack['raw']).all() and not pack['raw'][~pack['point_mask']].any(),
        'RAW_MASK_OR_FINITE_CONTRACT_CHANGED')
    c.require(np.array_equal(pack['query_records'], c.queries())
        and str(pack['scaler_sha256']) == records['scaler']['sha256'],
        'QUERY_OR_SCALER_IDENTITY_CHANGED')
    if labels:
        for key in ('loss_mask', 'score_mask', 'legacy_score_mask', 'original_target_mask'):
            c.require(pack[key].shape == (count, 5000) and pack[key].dtype == np.bool_,
                'SUPERVISION_MASK_SHAPE_CHANGED')
        c.require(pack['target_encoded'].shape == (count, 5000)
            and np.isfinite(pack['target_encoded'][pack['loss_mask']]).all()
            and not (pack['score_mask'] & ~pack['loss_mask']).any(),
            'SUPERVISION_LABEL_OR_SUPPORT_CHANGED')
        aa = pack['anchor_capacity_state'] == 1
        c.require(np.isfinite(pack['anchor_label_encoded'][aa]).all(),
            'CERTIFIED_ANCHOR_NONFINITE')
    return pack


def prepare_reuse():
    """Verify existing prefix/scaler→cache equality; write no new data cache."""
    public_file = c.PUBLIC/'INPUT_EQUIVALENCE.json'
    if public_file.exists():
        verify_reuse(full=True)
        return c.read(public_file)
    from scripts.signal_only_4lodo_epo.data import signal_inputs, standardize
    identity = _old_identity(full=True)
    manifest, epo = identity['manifest'], identity['epo']
    private_rows, public_rows, prefixes = [], [], {}
    for fold in c.FOLDS:
        records = manifest['folds'][fold]
        scaler_path = _authenticated(epo, records['scaler'])
        scaler = c.read(scaler_path)
        c.require(scaler['fit_role'] == 'source_train_only', 'NON_SOURCE_SCALER')
        for role in ('train', 'val', 'test'):
            pack = _load_fixed(identity, fold, role, labels=role != 'test')
            for index, name in enumerate(pack['ids'].astype(str)):
                entry = manifest['cells'][name]
                prefix = Path(entry['prefix_absolute_path'])
                if name not in prefixes:
                    c.require(c.sha(prefix) == entry['prefix_sha256'], 'UNSTANDARDIZED_PREFIX_CHANGED')
                    prefixes[name] = {'path': str(prefix), 'sha256': entry['prefix_sha256']}
                with np.load(prefix, allow_pickle=False) as z:
                    raw, point_mask = signal_inputs({'RAW': z['RAW'], 'point_valid': z['point_valid']})
                c.require(array_sha(raw) == entry['input_array_sha256']
                    and array_sha(point_mask) == entry['mask_array_sha256']
                    and np.array_equal(point_mask, pack['point_mask'][index])
                    and np.array_equal(standardize(raw, point_mask, scaler), pack['raw'][index]),
                    'UNSTANDARDIZED_PREFIX_TO_FIXED_CACHE_NOT_EQUAL')
            meta_file, arrays_file = _role_files(identity, fold, role)
            fields = {key: array_sha(value) for key, value in pack.items()}
            row = {'fold': fold, 'role': role, 'cells': len(pack['raw']),
                'archive_sha256': c.sha(arrays_file), 'metadata_sha256': c.sha(meta_file),
                'scaler_sha256': c.sha(scaler_path), 'field_sha256': fields,
                'target_labels_decoded': role != 'test',
                'input_replay_equal': True, 'maximum_input_difference': 0.}
            private_rows.append(row)
            public_rows.append({key: value for key, value in row.items() if key != 'field_sha256'}
                | {'raw_sha256': fields['raw'], 'point_mask_sha256': fields['point_mask'],
                   'fixed_query_sha256': fields['query_records'],
                   'label_and_supervision_identity': 'entire_frozen_archive_SHA;not_decoded_before_source_seal'
                       if role == 'test' else 'private_field_SHA_and_entire_frozen_archive_SHA'})
            del pack
    private = {'status': 'EXACT_OLD_DATA_REUSE_NO_REBUILD', 'roles': private_rows,
        'prefixes': prefixes, 'predecessor_reuse_inventory_sha256': identity['inventory_sha256'],
        'predecessor_reuse_authentication_sha256': identity['auth_sha256'],
        'original_manifest_sha256': EPO_MANIFEST_SHA, 'new_splits': 0,
        'new_scalers': 0, 'new_labels': 0, 'new_data_cache_files': 0}
    private_file = c.PRIVATE/'INPUT_IDENTITY_MANIFEST.json'
    c.write(private_file, private)
    auth = {'status': 'AUTHENTICATED_REUSE', 'previous_stage_inventory_artifacts': 149,
        'previous_stage_lock_sha256': ATTR_LOCK_SHA, 'previous_stage_complete_sha256': ATTR_COMPLETE_SHA,
        'previous_stage_reuse_inventory_sha256': identity['inventory_sha256'],
        'previous_stage_reuse_authentication_sha256': identity['auth_sha256'],
        'original_data_manifest_sha256': EPO_MANIFEST_SHA,
        'input_identity_manifest_sha256': c.sha(private_file), 'new_splits': 0,
        'new_scalers': 0, 'new_labels': 0, 'new_data_cache_files': 0}
    auth_file = c.PUBLIC/'REUSE_AUTHENTICATION.json'
    c.write(auth_file, auth)
    result = {'status': 'PASS', 'roles_verified': 12, 'original_prefixes_verified': len(prefixes),
        'input_replay': 'original_RAW_and_point_valid;original_source_scaler;bitwise_equal_to_fixed_cache',
        'maximum_input_difference': 0., 'new_target_labels_decoded_before_source_seal': False,
        'target_raw_prefix_inputs_verified': True, 'new_model_forwards': 0, 'new_optimizer_updates': 0,
        'new_data_audit_or_cleaning': False, 'query_definition': 'round(linspace(101,5000,128))',
        'input_identity_manifest_sha256': c.sha(private_file),
        'reuse_authentication_sha256': c.sha(auth_file), 'roles': public_rows}
    c.write(public_file, result)
    return result


def verify_reuse(full=False):
    identity = _old_identity(full=full)
    private_file = c.PRIVATE/'INPUT_IDENTITY_MANIFEST.json'
    auth_file, public_file = c.PUBLIC/'REUSE_AUTHENTICATION.json', c.PUBLIC/'INPUT_EQUIVALENCE.json'
    auth, public = c.read(auth_file), c.read(public_file)
    c.require(c.sha(auth_file) == public['reuse_authentication_sha256']
        and c.sha(private_file) == auth['input_identity_manifest_sha256']
        == public['input_identity_manifest_sha256']
        and identity['inventory_sha256'] == auth['previous_stage_reuse_inventory_sha256'],
        'CURRENT_INPUT_REUSE_IDENTITY_CHANGED')
    if full:
        frozen = c.read(private_file)
        for row in frozen['prefixes'].values():
            c.require(c.sha(Path(row['path'])) == row['sha256'],
                'FROZEN_UNSTANDARDIZED_PREFIX_CHANGED')
        for fold in c.FOLDS:
            for key in ('roles', 'scaler', 'capacity_states'):
                _authenticated(identity['epo'], identity['manifest']['folds'][fold][key])
            for role in ('train', 'val', 'test'):
                _role_files(identity, fold, role)
    return identity


def verify_source_seal(source_selection_seal):
    c.require(source_selection_seal is not None, 'TARGET_REQUIRES_ALL_TWELVE_SOURCE_SELECTIONS')
    path = Path(source_selection_seal)
    seal = c.read(path)
    expected = {unit['name'] for unit in c.units()}
    c.require(seal['status'] == 'ALL_12_SOURCE_SELECTIONS_SEALED'
        and seal['lock_sha256'] == c.sha(c.LOCK)
        and set(seal['unit_receipts']) == expected and len(expected) == 12,
        'INVALID_TWELVE_SOURCE_SELECTION_SEAL')
    for name, digest in seal['unit_receipts'].items():
        receipt = c.PUBLIC/'fits'/(name+'.json')
        value = c.read(receipt)
        c.require(c.sha(receipt) == digest and value['status'] == 'COMPLETE'
            and value['lock_sha256'] == c.sha(c.LOCK)
            and value['unit']['name'] == name, 'SEALED_SOURCE_RECEIPT_CHANGED')
    return seal


def load(fold, role, source_selection_seal=None):
    if role == 'test':
        verify_source_seal(source_selection_seal)
    identity = verify_reuse()
    pack = _load_fixed(identity, fold, role, labels=True)
    expected = next(r for r in c.read(c.PRIVATE/'INPUT_IDENTITY_MANIFEST.json')['roles']
        if r['fold'] == fold and r['role'] == role)
    for key, digest in expected['field_sha256'].items():
        c.require(array_sha(pack[key]) == digest, 'FIXED_ROLE_FIELD_CHANGED_'+key)
    return pack


load_role = load

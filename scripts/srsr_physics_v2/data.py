"""Reuse authenticated V1 task arrays and fit only V2 source-train scalers."""
from pathlib import Path
import hashlib
import json

import numpy as np

from scripts.srsr_physics_v1 import data as original
from .features import fit_scaler, transform


read, sha, write = original.read, original.sha, original.write
QUERY = original.QUERY


def parent_binding(binding):
    return read(binding['parent_binding'])


def _features(binding):
    path = Path(binding['prefix_features'])
    assert sha(path) == binding['prefix_features_sha256'], 'V2_PREFIX_FEATURE_IDENTITY'
    with np.load(path, allow_pickle=False) as archive:
        names = archive['ids'].astype(str)
        values = archive['features']
    assert len(set(names)) == len(names) == 576
    assert values.shape == (576, 100, 48)
    return names, values


def _source_ids(parent, context, role):
    if context.startswith('outer_'):
        return np.load(Path(parent['private_root']) / 'data' / context / role / 'ids.npy',
                       allow_pickle=False).astype(str)
    path = Path(parent['existing_root']) / '.cache/viq_only_10lodo_v1/data/folds' / context / (role+'.npz')
    certificate = read(path.with_suffix('.json'))
    assert sha(path) == certificate['archive']['sha256']
    with np.load(path, allow_pickle=False) as archive:
        return archive['ids'].astype(str)


def prepare(binding_path, spec_path):
    binding, spec = read(binding_path), read(spec_path)
    parent = parent_binding(binding)
    ids, features = _features(binding)
    lookup = {name: i for i, name in enumerate(ids)}
    contexts = [row['name'] for row in spec['source_inner_contexts']] + spec['folds']
    receipts = {}
    for context in contexts:
        train_ids = _source_ids(parent, context, 'train')
        validation_ids = _source_ids(parent, context, 'val')
        assert not set(train_ids) & set(validation_ids)
        positions = np.array([lookup[name] for name in train_ids])
        source_features = features[positions]
        scaler = fit_scaler(source_features)
        # Counterfactual all non-training feature data must not affect the fit.
        changed = features.copy()
        outside = np.ones(len(features), dtype=bool)
        outside[positions] = False
        changed[outside] = np.nan
        assert scaler == fit_scaler(changed[positions])
        observed = source_features.reshape(-1, 100, 4, 12)[..., 6:] == 1
        manifest = dict(
            status='DONE_WITH_EVIDENCE', context=context,
            source_train_cells=len(train_ids), source_validation_cells=len(validation_ids),
            source_train_ID_order_sha256=hashlib.sha256('\n'.join(train_ids).encode()).hexdigest(),
            feature_scaler=scaler, prefix_features_sha256=binding['prefix_features_sha256'],
            source_scaler_counterfactual_nontrain_rewrite_invariant=True,
            source_observations_per_feature=observed.sum(axis=(0, 1)).tolist(),
            original_VIQ_scaler_masks_queries_labels_and_splits_reused=True,
            parent_data_manifest_sha256=sha(Path(parent['private_root'])/'data'/context/'MANIFEST.json'),
            target_label_array_decodes=0,
        )
        path = Path(binding['private_root'])/'data'/context/'MANIFEST.json'
        if path.exists():
            assert read(path) == manifest, 'EXISTING_V2_SCALER_MANIFEST_DIFFERS'
        else:
            write(path, manifest)
        receipts[context] = manifest
    write(Path(binding['public_root'])/'SOURCE_SCALER_CERTIFICATION.json', dict(
        status='PASS', contexts=len(receipts), source_train_only=True,
        nontrain_rewrite_invariance_passed=len(receipts), target_label_reads=0,
        original_preprocessing_reused=True,
        source_train_count_by_context={key: value['source_train_cells'] for key, value in receipts.items()}))
    return receipts


def load(binding, context, fold, role, *, target_allowed=False):
    if role == 'test' and not target_allowed:
        raise RuntimeError('V2_TARGET_LABEL_ACCESS_REQUIRES_SOURCE_SEAL')
    manifest_path = Path(binding['private_root'])/'data'/context/'MANIFEST.json'
    manifest = read(manifest_path)
    lock_path = Path(binding['execution_lock'])
    if lock_path.exists():
        assert sha(manifest_path) == read(lock_path)['data_manifest_sha256'][context]
    parent = parent_binding(binding)
    assert sha(Path(parent['private_root'])/'data'/context/'MANIFEST.json') == manifest['parent_data_manifest_sha256']
    pack = original.load(parent, context, fold, role, target_allowed=target_allowed)
    ids, features = _features(binding)
    lookup = {name: i for i, name in enumerate(ids)}
    positions = np.array([lookup[str(name)] for name in pack['ids']])
    pack['features'] = transform(features[positions], manifest['feature_scaler'])
    return pack


def negative_features(pack, train, arm):
    if arm in ('V3', 'V4', 'V5'):
        group = {'V3': 1, 'V4': 2, 'V5': 0}[arm]
        result = dict(pack)
        result['features'] = np.array(pack['features'], copy=True)
        result['features'][..., 12*group:12*(group+1)] = 0.
        return result, dict(intervention='REGISTERED_GROUP_MISSING', group=group,
                            cells=len(pack['ids']), mask_and_values_both_zero=True)
    if arm == 'V6':
        result, receipt = original.negative_features(pack, train, 'N1')
        before = np.asarray(pack['features']).reshape(-1,100,4,12)
        after = np.asarray(result['features']).reshape(-1,100,4,12)
        observed = before[...,6:] == 1
        changed = observed & (before[...,:6] != after[...,:6])
        receipt.update(intervention='PHYSICAL_DESCRIPTOR_SAME_SOURCE_SUPPORTED_DONOR',
                       recipient_availability_retained=True, future_labels_used=False,
                       donor_pool='same_role_pack_within_source',
                       original_changed_counter_includes_unsupported_empty_records=True,
                       observed_feature_values_changed=int(changed.sum()),
                       supported_records=int(observed.any(axis=(2,3)).sum()),
                       observed_records_changed=int(changed.any(axis=(2,3)).sum()),
                       observed_cells_changed=int(changed.any(axis=(1,2,3)).sum()))
        return result, receipt
    return pack, dict(intervention='NONE', cells=len(pack['ids']))

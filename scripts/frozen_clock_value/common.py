"""Frozen experiment identities and authenticated data/cache access."""
from functools import lru_cache
from pathlib import Path
import hashlib

import numpy as np

from scripts.common_flow_state_encoder_factorial import common as original

ROOT = Path(__file__).resolve().parents[2]
STAGE = 'frozen_clock_value_v1'
PRIVATE = ROOT / '.cache' / STAGE
PUBLIC = ROOT / 'results' / STAGE
REPORT = ROOT / 'report' / STAGE
CONFIG = ROOT / 'configs' / STAGE
SPEC = CONFIG / 'SPEC.json'
TASK = CONFIG / 'TASK_SPEC.md'
FOLDS = ('HUST', 'RWTH', 'ISU_ILCC', 'MATR')
SEEDS = (3407, 2024)
NEW_ARMS = ('FNC-RATE', 'FNC-CLOCK')
ARMS = ('PM16', *NEW_ARMS)
QUERY = np.linspace(101, 5000, 128).round().astype(np.int64)
CACHE_FIELDS = ('state', 'condition', 'rate', 'mean', 'anchor')
read, write, sha = original.read, original.write, original.sha
save_npz, atomic_replace, process_lock = original.save_npz, original.atomic_replace, original.process_lock


def resolve(path):
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def units():
    return read(SPEC)['units']


def base_name(unit):
    return f"{unit['fold']}_PM16_seed{unit['seed']}"


def base_binding(unit):
    row = dict(read(PRIVATE / 'BASE_BINDINGS.json')[base_name(unit)])
    for field in ('selected_path', 'source_archive', 'target_archive', 'fit_receipt_path'):
        row[field] = resolve(row[field])
    return row


def initializer_binding(seed):
    row = dict(read(PRIVATE / 'INITIALIZER_BINDINGS.json')[str(seed)])
    for field in ('archive_path', 'base_archive_path'):
        row[field] = resolve(row[field])
    return row


@lru_cache(maxsize=64)
def authenticated(path, expected):
    path = Path(path)
    assert sha(path) == expected, f'ARTIFACT_IDENTITY_MISMATCH:{path.name}'
    return path


def verify_lock():
    lock = read(REPORT / 'EXPERIMENT_LOCK.json')
    assert (lock['new_fits'], lock['reused_units'], lock['logical_units'], lock['max_new_successful_updates']) == (16, 8, 24, 64000)
    assert lock['units'] == units()
    for relative, digest in lock['code_sha256'].items():
        assert sha(ROOT / relative) == digest, relative
    for relative, digest in lock['artifact_sha256'].items():
        assert sha(ROOT / relative) == digest, relative
    return lock


def verify_source_seal():
    seal = read(PUBLIC / 'SOURCE_SELECTIONS_SEALED.json')
    assert seal['status'] == 'ALL_16_SOURCE_SELECTIONS_SEALED'
    assert seal['lock_sha256'] == sha(REPORT / 'EXPERIMENT_LOCK.json')
    names = {u['name'] for u in units() if u['action'] == 'new_train'}
    assert set(seal['fit_receipt_sha256']) == names
    for name, digest in seal['fit_receipt_sha256'].items():
        assert sha(PUBLIC / 'fits' / (name + '.json')) == digest
    return seal


def verify_diagnostic_seal():
    verify_source_seal()
    seal = read(PUBLIC / 'SOURCE_MECHANISM_DIAGNOSTICS_SEALED.json')
    assert seal['status'] == 'ALL_16_SOURCE_DIAGNOSTICS_SEALED'
    assert seal['lock_sha256'] == sha(REPORT / 'EXPERIMENT_LOCK.json')
    for name, digest in seal['receipt_sha256'].items():
        assert sha(PUBLIC / 'source_diagnostic_receipts' / (name + '.json')) == digest
    assert len(seal['receipt_sha256']) == 16
    return seal


def data_path(fold, role):
    assert fold in FOLDS and role in ('train', 'val', 'test')
    if role == 'test':
        verify_diagnostic_seal()
    path = resolve(read(PRIVATE / 'DATA_BINDINGS.json')[fold + '/' + role])
    expected = read(PUBLIC / 'INPUT_REUSE_AUTHENTICATION.json')['archives'][fold + '/' + role]['sha256']
    return authenticated(str(path), expected)


def load_data(fold, role, include_aux_anchors=True):
    fields = ('raw', 'point_mask', 'ids', 'domains', 'query_records', 'scaler_sha256',
              'target_encoded', 'loss_mask', 'score_mask', 'legacy_score_mask',
              'anchor_label_encoded', 'anchor_capacity_state', 'original_target_mask')
    return _load_fields(fold, role, fields, include_aux_anchors)


def load_targets(fold, role, include_aux_anchors=True):
    fields = ('ids', 'domains', 'query_records', 'scaler_sha256', 'target_encoded',
              'loss_mask', 'score_mask', 'legacy_score_mask', 'anchor_label_encoded',
              'anchor_capacity_state', 'original_target_mask')
    return _load_fields(fold, role, fields, include_aux_anchors)


def _load_fields(fold, role, fields, auxiliary):
    with np.load(data_path(fold, role), allow_pickle=False) as archive:
        pack = {key: archive[key].copy() for key in fields}
    assert np.array_equal(pack['query_records'], QUERY)
    auth = read(PUBLIC / 'INPUT_REUSE_AUTHENTICATION.json')['folds'][fold]
    assert str(pack['scaler_sha256']) == auth['scaler_sha256']
    if role == 'train' and auxiliary:
        path = resolve(read(PRIVATE / 'AUXILIARY_BINDINGS.json')[fold])
        authenticated(str(path), auth['aux_support_sha256'])
        with np.load(path, allow_pickle=False) as archive:
            pack['capacity_state'] = archive['capacity_state'].copy()
    return pack


def cache_directory(fold, seed, role, cutoff):
    assert fold in FOLDS and seed in SEEDS
    assert role in ('train', 'val', 'test')
    assert cutoff in ((40, 60, 80, 100) if role == 'train' else (100,))
    return PRIVATE / 'base_cache' / f'{fold}_PM16_seed{seed}' / role / f'K{cutoff}'


def load_cache(fold, seed, role, cutoff=100):
    if role == 'test':
        verify_diagnostic_seal()
    directory = cache_directory(fold, seed, role, cutoff)
    manifest_path = directory / 'manifest.json'
    authentication_path = PUBLIC / 'SOURCE_CACHE_AUTHENTICATION.json'
    if role != 'test' and authentication_path.exists():
        expected = read(authentication_path)['manifests'][manifest_path.relative_to(ROOT).as_posix()]
        assert sha(manifest_path) == expected, 'FROZEN_SOURCE_CACHE_MANIFEST_IDENTITY'
    manifest = read(manifest_path)
    assert manifest['status'] == 'COMPLETE'
    assert (manifest['fold'], manifest['seed'], manifest['role'], manifest['cutoff']) == (fold, seed, role, cutoff)
    binding = base_binding(dict(fold=fold, seed=seed))
    assert manifest['selected_checkpoint_sha256'] == binding['selected_checkpoint_sha256']
    expected_input = read(PUBLIC / 'INPUT_REUSE_AUTHENTICATION.json')['archives'][fold + '/' + role]['sha256']
    assert manifest['input_archive_sha256'] == expected_input
    assert manifest['scaler_sha256'] == read(PUBLIC / 'INPUT_REUSE_AUTHENTICATION.json')['folds'][fold]['scaler_sha256']
    path = authenticated(str(directory / 'states.npz'), manifest['archive_sha256'])
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == set(CACHE_FIELDS)
        result = {key: archive[key].copy() for key in CACHE_FIELDS}
    for key, values in result.items():
        assert values.dtype == np.float32 and np.isfinite(values).all()
        assert values.shape == ((manifest['cells'],) if key == 'anchor' else (manifest['cells'], 16))
    return result


def array_hash(array):
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(value.shape).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()

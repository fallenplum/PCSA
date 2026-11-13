"""Fixed state/condition factorial and this round's source-sealed data access."""
from pathlib import Path
from contextlib import contextmanager
import hashlib
import json
import os
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STAGE = 'common_flow_state_encoder_factorial_v1'
PRIVATE = ROOT / '.cache' / STAGE
PUBLIC = ROOT / 'results' / STAGE
REPORT = ROOT / 'report' / STAGE
CONFIG = ROOT / 'configs' / STAGE
SPEC = CONFIG / 'SPEC.json'
TASK = CONFIG / 'TASK_SPEC.md'
FOLDS = ('HUST', 'RWTH', 'ISU_ILCC', 'MATR')
QUERY = np.linspace(101, 5000, 128, dtype=np.float64).round().astype(np.int64)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
        indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')
    atomic_replace(temporary, path)


def atomic_replace(source, destination):
    for retry in range(41):
        try:
            os.replace(source, destination)
            return
        except OSError as error:
            if os.name != 'nt' or getattr(error, 'winerror', None) not in (5, 32, 33) or retry == 40:
                raise
            time.sleep(.25)


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, **arrays)
    atomic_replace(temporary, path)


def anchor_root():
    return Path(read(PRIVATE / 'BINDING.json')['anchor_root'])


def loss_root():
    return Path(read(PRIVATE / 'BINDING.json')['loss_root'])


def previous_root():
    return Path(read(PRIVATE / 'BINDING.json')['previous_root'])


def legacy_root():
    return Path(read(PRIVATE / 'BINDING.json')['legacy_root'])


def units():
    result = []
    for row in read(SPEC)['units']:
        action = 'reuse' if row['action'] == 'reuse' else 'new_train'
        assert row['action'] in ('reuse', 'train_from_original_seed')
        unit = dict(name=f"{row['fold']}_{row['arm']}_seed{row['seed']}",
            fold=row['fold'], arm=row['arm'], seed=int(row['seed']), action=action,
            legacy_arm='O-MULTI' if action == 'reuse' else None)
        result.append(unit)
    assert len(result) == 32 and len({row['name'] for row in result}) == 32
    return result


def verify_lock():
    lock = read(REPORT / 'EXPERIMENT_LOCK.json')
    assert lock['new_fits'] == 24 and lock['reused_units'] == 8
    assert lock['logical_units'] == 32 and lock['max_new_successful_updates'] == 96000
    for relative, expected in lock['code_sha256'].items():
        assert sha(ROOT / relative) == expected, relative
    for key, path in (
        ('specification_sha256', SPEC),
        ('task_sha256', TASK),
        ('input_authentication_sha256', PUBLIC / 'INPUT_REUSE_AUTHENTICATION.json'),
        ('reuse_authentication_sha256', PUBLIC / 'REUSE_AUTHENTICATION.json'),
        ('initialization_authentication_sha256', REPORT / 'INITIALIZATION_AUTHENTICATION.json')):
        assert sha(path) == lock[key], key
    assert lock['units'] == units()
    assert sha(ROOT / lock['P0_path']) == lock['P0_sha256']
    canonical = lock['canonical_initializers']
    manifest_path = PRIVATE / 'initializations/manifest.json'
    assert sha(manifest_path) == canonical['manifest_sha256']
    assert read(manifest_path)['entries'] == canonical['entries']
    for record in canonical['entries'].values():
        relative = Path(record['file'])
        assert not relative.is_absolute() and '..' not in relative.parts and len(relative.parts) == 1
        assert sha(PRIVATE / 'initializations' / relative) == record['archive_sha256']
    for field, path in (
        ('authentication_sha256', PUBLIC / 'CANONICAL_INITIALIZER_AUTHENTICATION.json'),
        ('provenance_sha256', PUBLIC / 'CANONICAL_INITIALIZER_PROVENANCE.json'),
        ('local_constructor_difference_sha256', REPORT / 'LOCAL_CONSTRUCTOR_INITIALIZATION_DIFFERENCE.json'),
        ('initializer_platform_differences_sha256', REPORT / 'INITIALIZER_PLATFORM_DIFFERENCES.json')):
        assert sha(path) == canonical[field], field
    return lock


def verify_source_seal():
    path = PUBLIC / 'SOURCE_SELECTIONS_SEALED.json'
    if not path.exists():
        raise RuntimeError('NEW_TARGET_BEFORE_THIS_ROUND_24_SOURCE_SELECTIONS_SEALED')
    seal = read(path)
    expected = {row['name'] for row in units() if row['action'] == 'new_train'}
    if (seal.get('status') != 'ALL_24_NEW_SOURCE_SELECTIONS_SEALED'
            or set(seal.get('new_fit_receipt_sha256', {})) != expected or len(expected) != 24):
        raise RuntimeError('INVALID_THIS_ROUND_24_SOURCE_SEAL')
    assert seal['lock_sha256'] == sha(REPORT / 'EXPERIMENT_LOCK.json')
    for name, digest in seal['new_fit_receipt_sha256'].items():
        assert sha(PUBLIC / 'fits' / (name + '.json')) == digest
    return seal


def load_data(fold, role, include_aux_anchors=True):
    assert fold in FOLDS and role in ('train', 'val', 'test')
    assert type(include_aux_anchors) is bool
    if role == 'test':
        # The previous study's seal does not authorize this round's target read.
        verify_source_seal()
    private = legacy_root() / '.cache/state_dynamics_shared_flow_v1'
    auth = read(PUBLIC / 'INPUT_REUSE_AUTHENTICATION.json')
    assert sha(private / 'DATA_AUTHENTICATION.json') == auth['legacy_data_authentication_sha256']
    path = Path(read(PRIVATE / 'DATA_BINDINGS.json')[fold + '/' + role])
    assert sha(path) == auth['archives'][fold + '/' + role]['sha256']
    keys = ('raw', 'point_mask', 'ids', 'domains', 'query_records', 'scaler_sha256',
            'target_encoded', 'loss_mask', 'score_mask', 'legacy_score_mask',
            'anchor_label_encoded', 'anchor_capacity_state', 'original_target_mask')
    with np.load(path, allow_pickle=False) as archive:
        pack = {key: archive[key].copy() for key in keys}
    assert np.array_equal(pack['query_records'], QUERY)
    assert str(pack['scaler_sha256']) == auth['folds'][fold]['scaler_sha256']
    if role == 'train' and include_aux_anchors:
        auxiliary = private / 'data' / fold / 'aux_support.npz'
        assert sha(auxiliary) == auth['folds'][fold]['aux_support_sha256']
        with np.load(auxiliary, allow_pickle=False) as archive:
            pack['capacity_state'] = archive['capacity_state'].copy()
    return pack


@contextmanager
def process_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as handle:
        if os.name == 'nt':
            import msvcrt
            if handle.tell() == 0:
                handle.write(b'0')
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == 'nt':
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

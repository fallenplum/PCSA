"""Fixed anchor/change cohort, private bindings and this round's target gate."""
from pathlib import Path
from contextlib import contextmanager
import hashlib
import json
import os
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STAGE = 'anchor_change_coordinates_v1'
PRIVATE = ROOT / '.cache' / STAGE
PUBLIC = ROOT / 'results' / STAGE
REPORT = ROOT / 'report' / STAGE
FOLDS = ('HUST', 'RWTH', 'ISU_ILCC', 'MATR')
QUERY = np.linspace(101, 5000, 128, dtype=np.float64).round().astype(np.int64)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(4194304), b''):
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
    """At most 40 Windows sharing/access retries; preserve the last exception."""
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


def _root(name):
    return Path(read(PRIVATE / 'BINDING.json')[name])


def loss_root(): return _root('loss_root')
def previous_root(): return _root('previous_root')
def legacy_root(): return _root('legacy_root')


def builder_arm(unit):
    arm = unit['arm'] if isinstance(unit, dict) else unit
    assert arm in ('O-COORD', 'P-COORD', 'O-BOTH', 'P-BOTH')
    return 'O-MULTI' if arm.startswith('O-') else 'P-MULTI'


def units():
    rows = []
    for original in read(REPORT / 'SUPPLIED_SPEC.json')['new_fits']:
        unit = dict(name=original['name'], fold=original['fold'], arm=original['arm'],
            seed=int(original['seed']), action='new_train', legacy_arm=original['base_builder'])
        assert unit['name'] == f"{unit['fold']}_{unit['arm']}_seed{unit['seed']}"
        assert unit['legacy_arm'] == builder_arm(unit)
        rows.append(unit)
    for arm in ('O-BOTH', 'P-BOTH'):
        for fold in FOLDS:
            for seed in (3407, 2024):
                rows.append(dict(name=f'{fold}_{arm}_seed{seed}', fold=fold,
                    arm=arm, seed=seed, action='reuse', legacy_arm=builder_arm(arm)))
    assert len(rows) == 32 and len({row['name'] for row in rows}) == 32
    return rows


def verify_lock():
    lock = read(REPORT / 'EXPERIMENT_LOCK.json')
    assert lock['new_fits'] == lock['reused_units'] == 16
    assert lock['logical_units'] == 32 and lock['max_new_successful_updates'] == 64000
    for relative, digest in lock['code_sha256'].items():
        assert sha(ROOT / relative) == digest, relative
    for field, path in (
        ('specification_sha256', REPORT / 'SUPPLIED_SPEC.json'), ('task_sha256', REPORT / 'TASK_SPEC.md'),
        ('input_authentication_sha256', PUBLIC / 'INPUT_REUSE_AUTHENTICATION.json'),
        ('reuse_authentication_sha256', PUBLIC / 'REUSE_AUTHENTICATION.json'),
        ('initialization_authentication_sha256', REPORT / 'INITIALIZATION_AUTHENTICATION.json'),
        ('P0_sha256', ROOT / lock.get('P0_path', 'results/' + STAGE + '/P0_ACCEPTANCE.json'))):
        assert sha(path) == lock[field], field
    assert units() == lock['units']
    return lock


def verify_source_seal():
    path = PUBLIC / 'SOURCE_SELECTIONS_SEALED.json'
    if not path.exists():
        raise RuntimeError('NEW_TARGET_BEFORE_THIS_ROUND_16_SOURCE_SELECTIONS_SEALED')
    seal = read(path)
    expected = {unit['name'] for unit in units() if unit['action'] == 'new_train'}
    if (seal.get('status') != 'ALL_16_NEW_SOURCE_SELECTIONS_SEALED'
            or set(seal.get('new_fit_receipt_sha256', {})) != expected or len(expected) != 16):
        raise RuntimeError('INVALID_THIS_ROUND_16_SOURCE_SEAL')
    assert seal['lock_sha256'] == sha(REPORT / 'EXPERIMENT_LOCK.json')
    for name, digest in seal['new_fit_receipt_sha256'].items():
        assert sha(PUBLIC / 'fits' / (name + '.json')) == digest
    return seal


def load_capacity_support(fold, role, ids=None):
    assert fold in FOLDS and role in ('train', 'val', 'test')
    if role == 'test':
        verify_source_seal()
    auth = read(PUBLIC / 'INPUT_REUSE_AUTHENTICATION.json')
    if role == 'train':
        path = legacy_root() / '.cache/state_dynamics_shared_flow_v1/data' / fold / 'aux_support.npz'
        assert sha(path) == auth['folds'][fold]['aux_support_sha256']
        with np.load(path, allow_pickle=False) as values:
            state = values['capacity_state'].copy()
        if ids is not None:
            assert state.shape[0] == len(ids)
        return state
    record = auth['capacity_support'][fold + '/' + role]
    path = Path(read(PRIVATE / 'CAPACITY_SUPPORT_BINDINGS.json')[fold + '/' + role])
    assert sha(path) == record['sha256']
    with np.load(path, allow_pickle=False) as values:
        state, names = values['capacity_state'].copy(), values['ids'].copy()
    assert list(state.shape) == record['shape'] and state.shape[1] == 100
    if ids is None:
        data_path = Path(read(PRIVATE / 'DATA_BINDINGS.json')[fold + '/' + role])
        assert sha(data_path) == auth['archives'][fold + '/' + role]['sha256']
        with np.load(data_path, allow_pickle=False) as values:
            ids = values['ids'].copy()
    np.testing.assert_array_equal(names, ids)
    return state


def load_data(fold, role, include_aux_anchors=True):
    assert fold in FOLDS and role in ('train', 'val', 'test')
    if role == 'test':
        verify_source_seal()
    auth = read(PUBLIC / 'INPUT_REUSE_AUTHENTICATION.json')
    original = legacy_root() / '.cache/state_dynamics_shared_flow_v1/DATA_AUTHENTICATION.json'
    assert sha(original) == auth['legacy_data_authentication_sha256']
    path = Path(read(PRIVATE / 'DATA_BINDINGS.json')[fold + '/' + role])
    assert sha(path) == auth['archives'][fold + '/' + role]['sha256']
    keys = ('raw', 'point_mask', 'ids', 'domains', 'query_records', 'scaler_sha256',
        'target_encoded', 'loss_mask', 'score_mask', 'legacy_score_mask',
        'anchor_label_encoded', 'anchor_capacity_state', 'original_target_mask')
    with np.load(path, allow_pickle=False) as values:
        pack = {key: values[key].copy() for key in keys}
    np.testing.assert_array_equal(pack['query_records'], QUERY)
    assert str(pack['scaler_sha256']) == auth['folds'][fold]['scaler_sha256']
    if include_aux_anchors:
        pack['capacity_state'] = load_capacity_support(fold, role, pack['ids'])
    return pack


@contextmanager
def process_lock(path):
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

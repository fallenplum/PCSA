"""Frozen record100 experiment registry and authenticated local bindings."""
from pathlib import Path
import hashlib
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / '.cache/sr111_physical_view_v1'
REPORT = ROOT / 'research/sr111_physical_view_v1/report'
CONFIG = ROOT / 'configs/sr111_physical_view_v1'
PUBLIC = ROOT / 'results/sr111_physical_view_v1'
FOLDS = ('MATR', 'HUST', 'MICH', 'ISU_ILCC')
SEEDS = (11, 22, 33)
ARMS = ('O', 'F', 'R', 'O_D', 'F_D', 'R_D')
DOMAIN_COUNTS = dict(CALCE=5, HUST=44, ISU_ILCC=142, MATR=103, MICH=30,
                     RWTH=48, SNL=32, Stanford_2=101, Tongji=69, UL_PUR=2)
QUERY = np.linspace(101, 5000, 128).round().astype(np.int64)
BASE_COMMIT = '054db2b6b7ff5e687a9f59369941e2856dc2fc2b'
BRANCH = 'codex/sr111-physical-observable-record100-v1'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                                    allow_nan=False, default=json_value) + '\n', encoding='utf-8')
    temporary.replace(path)


def bindings():
    result = read(PRIVATE / 'DATA_DISCOVERY_PRIVATE.json')
    assert result['domain_counts'] == DOMAIN_COUNTS
    assert len(result['cells']) == 576
    assert set(result['folds']) == set(FOLDS)
    for key in ('physical_binding', 'signal_manifest'):
        assert sha(result[key + '_path']) == result[key + '_sha256'], 'PARENT_DATA_IDENTITY_CHANGED'
    physical_bindings = read(result['physical_binding_path'])['cells']
    assert set(physical_bindings) == set(result['cells'])
    assert all(row['sha256'] == physical_bindings[name]['sha256']
               for name, row in result['cells'].items())
    for fold, row in result['folds'].items():
        assert sha(row['split_path']) == row['split_sha256']
        split = read(row['split_path'])
        assert split['outer_test_dataset'] == fold and split['hash_seed'] == 20260908
        for current, original in (('source_train_ids', 'train'),
                                  ('source_validation_ids', 'val'), ('target_ids', 'test')):
            assert row[current] == split[original], 'ORDERED_FROZEN_ROLE_LIST_CHANGED'
        groups = [set(row[key]) for key in ('source_train_ids', 'source_validation_ids', 'target_ids')]
        assert set.union(*groups) == set(result['cells'])
        assert sum(map(len, groups)) == 576
        assert {result['cells'][name]['domain'] for name in groups[0]} == set(DOMAIN_COUNTS) - {fold}
        assert all(result['cells'][name]['domain'] == fold for name in groups[2])
    return result


def binding_identity(registered=None):
    """Identity of consumed cells and ordered roles, independent of audit notes."""
    registered = bindings() if registered is None else registered
    cells = {name: {key: row[key] for key in
             ('sha256', 'domain', 'input_array_sha256', 'mask_array_sha256')}
             for name, row in registered['cells'].items()}
    identity = dict(cells=cells, domain_counts=registered['domain_counts'],
                    folds={fold: {key: row[key] for key in
                           ('split_sha256', 'source_train_ids',
                            'source_validation_ids', 'target_ids')}
                           for fold, row in registered['folds'].items()})
    return hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def load_physical(name, registered=None):
    registered = bindings() if registered is None else registered
    entry = registered['cells'][name]
    assert sha(entry['path']) == entry['sha256']
    with np.load(entry['path'], allow_pickle=False) as archive:
        value = archive['physical_viq'].copy()
        mask = archive['point_mask'].copy()
    assert value.shape == (100, 2, 150, 3) and value.dtype == np.float32
    assert mask.shape == value.shape[:-1] and mask.dtype == np.bool_
    assert np.isfinite(value[mask]).all()
    return value, mask


def initializer(seed):
    manifest = read(REPORT / 'INITIALIZER_AUTHENTICATION.json')
    entry = manifest['base_archives'][str(seed)]
    path = PRIVATE / 'initializations' / entry['filename']
    assert sha(path) == entry['sha256']
    return path, entry


def verify_lock():
    lock = read(REPORT / 'EXPERIMENT_LOCK.json')
    assert lock['new_fits'] == 72 and lock['max_new_successful_updates'] == 288000
    assert lock['units'] == read(CONFIG / 'UNITS.json')
    assert lock['binding_identity_sha256'] == binding_identity()
    for relative, digest in lock['code_sha256'].items():
        assert sha(ROOT / relative) == digest, relative
    for relative, digest in lock['artifact_sha256'].items():
        assert sha(ROOT / relative) == digest, relative
    return lock


def verify_source_seal():
    lock = verify_lock()
    seal = read(REPORT / 'SOURCE_SELECTIONS_SEALED.json')
    assert seal['status'] == 'ALL_72_SOURCE_SELECTIONS_SEALED'
    assert seal['lock_sha256'] == sha(REPORT / 'EXPERIMENT_LOCK.json')
    assert set(seal['fit_receipt_sha256']) == {unit['name'] for unit in lock['units']}
    for name, digest in seal['fit_receipt_sha256'].items():
        receipt_path = PUBLIC / 'fits' / (name + '.json')
        assert sha(receipt_path) == digest
        receipt = read(receipt_path)
        assert receipt['status'] == 'COMPLETE'
        assert sha(PRIVATE / 'fits' / name / 'selected.pt') == receipt['selected_checkpoint_sha256']
    return seal


def units():
    return [dict(name=f'{fold}_{arm}_seed{seed}', fold=fold, seed=seed, arm=arm,
                 max_successful_updates=4000)
            for seed in SEEDS for fold in FOLDS for arm in ARMS]

"""Fixed 72-fit registry, data identities and source/target execution gates."""
from pathlib import Path
import hashlib
import numpy as np
from scripts.common_flow_state_encoder_factorial import common as base

ROOT = Path(__file__).resolve().parents[2]
STAGE = 'self_reference_selection_factorial_v1'
PRIVATE = ROOT / '.cache' / STAGE
PUBLIC = ROOT / 'results' / STAGE
REPORT = ROOT / 'report' / STAGE
CONFIG = ROOT / 'configs' / STAGE
SPEC, TASK = CONFIG / 'SPEC.json', CONFIG / 'TASK_SPEC.md'
FOLDS = ('HUST', 'RWTH', 'ISU_ILCC', 'MATR')
SEEDS = (3407, 2024)
NEW_ARMS = ('SR-100', 'SR-010', 'SR-001', 'SR-110', 'SR-101', 'SR-011', 'SR-111', 'NORM', 'FUSE')
ARMS = ('PM16', *NEW_ARMS)
FACTOR_ARMS = ('PM16', 'SR-001', 'SR-010', 'SR-011', 'SR-100', 'SR-101', 'SR-110', 'SR-111')
QUERY = np.linspace(101, 5000, 128).round().astype(np.int64)
RECORDS = (1, 5, 10, 20, 40, 60, 80, 100)
SCALES = (.5, 1., 2.)
read, write, sha = base.read, base.write, base.sha
save_npz, atomic_replace, process_lock = base.save_npz, base.atomic_replace, base.process_lock


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def units():
    units = read(SPEC)['units']
    assert len(units) == 80 and len({u['name'] for u in units}) == 80
    return units


def statistics():
    return read(SPEC)['statistics']


def verify_lock():
    lock = read(REPORT / 'EXPERIMENT_LOCK.json')
    assert (lock['new_fits'], lock['reused_units'], lock['logical_units'], lock['max_new_successful_updates']) == (72, 8, 80, 288000)
    assert lock['units'] == units()
    for relative, digest in lock['code_sha256'].items():
        assert sha(ROOT / relative) == digest, relative
    for relative, digest in lock['artifact_sha256'].items():
        assert sha(ROOT / relative) == digest, relative
    return lock


def verify_source_seal():
    seal = read(PUBLIC / 'SOURCE_SELECTIONS_SEALED.json')
    assert seal['status'] == 'ALL_72_SOURCE_SELECTIONS_SEALED'
    assert seal['lock_sha256'] == sha(REPORT / 'EXPERIMENT_LOCK.json')
    names = {u['name'] for u in units() if u['action'] == 'new_train'}
    assert set(seal['fit_receipt_sha256']) == names
    for name, digest in seal['fit_receipt_sha256'].items():
        assert sha(PUBLIC / 'fits' / (name + '.json')) == digest
    return seal


def verify_diagnostic_seal():
    verify_source_seal()
    seal = read(PUBLIC / 'SOURCE_MECHANISM_DIAGNOSTICS_SEALED.json')
    assert seal['status'] == 'ALL_80_SOURCE_DIAGNOSTICS_SEALED'
    assert seal['lock_sha256'] == sha(REPORT / 'EXPERIMENT_LOCK.json')
    assert len(seal['receipt_sha256']) == 80
    for name, digest in seal['receipt_sha256'].items():
        assert sha(PUBLIC / 'source_diagnostic_receipts' / (name + '.json')) == digest
    return seal


def base_binding(unit):
    name = f"{unit['fold']}_PM16_seed{unit['seed']}"
    row = dict(read(PRIVATE / 'BASE_BINDINGS.json')[name])
    for field in ('selected_path', 'source_archive', 'target_archive', 'fit_receipt_path'):
        row[field] = resolve(row[field])
    return row


def initializer(seed):
    row = read(PUBLIC / 'INITIALIZER_AUTHENTICATION.json')['base_archives'][str(seed)]
    path = PRIVATE / 'initializations' / row['filename']
    assert sha(path) == row['sha256']
    return path, row


def original_data_path(fold, role):
    assert fold in FOLDS and role in ('train', 'val', 'test')
    if role == 'test':
        verify_diagnostic_seal()
    path = resolve(read(PRIVATE / 'DATA_BINDINGS.json')[fold + '/' + role])
    expected = read(PUBLIC / 'INPUT_REUSE_AUTHENTICATION.json')['archives'][fold + '/' + role]['sha256']
    assert sha(path) == expected
    return path


def load_data(fold, role, include_aux_anchors=True):
    fields = ('raw', 'point_mask', 'ids', 'domains', 'query_records', 'scaler_sha256',
              'target_encoded', 'loss_mask', 'score_mask', 'legacy_score_mask',
              'anchor_label_encoded', 'anchor_capacity_state', 'original_target_mask')
    with np.load(original_data_path(fold, role), allow_pickle=False) as archive:
        pack = {key: archive[key].copy() for key in fields}
    assert np.array_equal(pack['query_records'], QUERY)
    if role == 'test':
        from .views import prepare_role
        prepare_role(fold, role)
    path = PRIVATE / 'views' / fold / (role + '.npz')
    receipt = read(PRIVATE / 'views' / fold / (role + '.json'))
    if role != 'test' and (PUBLIC / 'SOURCE_REFERENCE_VIEW_AUDIT.json').exists():
        locked = next(r for r in read(PUBLIC / 'SOURCE_REFERENCE_VIEW_AUDIT.json')['rows'] if r['fold'] == fold and r['role'] == role)
        assert receipt == locked
    assert sha(path) == receipt['archive_sha256']
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['ids'], pack['ids'])
        pack['reference'] = archive['reference'].copy()
        pack['reference_valid'] = archive['reference_valid'].copy()
        pack['reference_scale'] = archive['reference_scale'].copy()
        pack['reference_phase'] = archive['reference_phase'].copy()
    if role == 'train' and include_aux_anchors:
        path = resolve(read(PRIVATE / 'AUXILIARY_BINDINGS.json')[fold])
        assert sha(path) == read(PUBLIC / 'INPUT_REUSE_AUTHENTICATION.json')['folds'][fold]['aux_support_sha256']
        with np.load(path, allow_pickle=False) as archive:
            pack['capacity_state'] = archive['capacity_state'].copy()
    return pack


def subset_indices(ids, maximum=32):
    return np.asarray(sorted(range(len(ids)), key=lambda i: hashlib.sha256(
        ('pcsa_sr_selection_source_subset_v1/' + str(ids[i])).encode()).hexdigest())[:maximum], dtype=np.int64)

"""Fixed 16-fit ablation and authenticated legacy record-protocol inputs."""
from pathlib import Path
import numpy as np
from scripts.common_flow_state_encoder_factorial import common as base


ROOT = Path(__file__).resolve().parents[2]
STAGE = 'sr_module_ablation_record100_v1'
PRIVATE = ROOT / '.cache' / STAGE
PUBLIC = ROOT / 'results' / STAGE
REPORT = ROOT / 'report' / STAGE
CONFIG = ROOT / 'configs' / STAGE
SPEC = CONFIG / 'SPEC.json'
TASK = CONFIG / 'TASK_SPEC.md'
PREVIOUS = ROOT.parent / '_self_reference_selection_worktree'
FOLDS = ('HUST', 'RWTH', 'ISU_ILCC', 'MATR')
SEEDS = (3407, 2024)
NEW_ARMS = ('SR-GlobalRef', 'SR-NoCross')
REUSE_ARMS = ('PM16', 'NORM', 'FUSE', 'SR-111')
ARMS = (*REUSE_ARMS, *NEW_ARMS)
QUERY = np.linspace(101, 5000, 128).round().astype(np.int64)
read, write, sha = base.read, base.write, base.sha
save_npz, atomic_replace, process_lock = base.save_npz, base.atomic_replace, base.process_lock


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def units():
    rows = read(SPEC)['units']
    assert len(rows) == 16 and len({row['name'] for row in rows}) == 16
    return rows


def verify_lock():
    lock = read(REPORT / 'EXPERIMENT_LOCK.json')
    assert (lock['new_fits'], lock['max_new_successful_updates']) == (16, 64000)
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
    assert set(seal['fit_receipt_sha256']) == {unit['name'] for unit in units()}
    for name, digest in seal['fit_receipt_sha256'].items():
        assert sha(PUBLIC / 'fits' / (name + '.json')) == digest
    return seal


def initializer(seed):
    row = read(PUBLIC / 'INITIALIZER_AUTHENTICATION.json')['base_archives'][str(seed)]
    path = PRIVATE / 'initializations' / row['filename']
    assert sha(path) == row['sha256']
    return path, row


def original_data_path(fold, role):
    assert fold in FOLDS and role in ('train', 'val', 'test')
    if role == 'test':
        verify_source_seal()
    record = read(PRIVATE / 'INPUT_BINDINGS.json')['roles'][fold + '/' + role]
    expected = read(PUBLIC / 'SOURCE_DATA_IDENTITIES.json')['roles'][fold + '/' + role]
    assert record['archive_sha256'] == expected['archive_sha256']
    path = resolve(record['archive_path'])
    assert sha(path) == record['archive_sha256']
    return path


def scalers(fold):
    record = read(PRIVATE / 'INPUT_BINDINGS.json')['scalers'][fold]
    expected = read(PUBLIC / 'SOURCE_DATA_IDENTITIES.json')['scalers'][fold]
    rows = []
    for kind in ('original', 'reference'):
        item = record[kind]
        assert item['sha256'] == expected[kind]
        path = resolve(item['path'])
        assert sha(path) == item['sha256']
        rows.append(read(path))
    return tuple(rows)


def physical_cell(name):
    record = read(PRIVATE / 'PHYSICAL_BINDINGS.json')['cells'][str(name)]
    assert record['sha256'] == read(PRIVATE / 'PHYSICAL_IDENTITIES.json')[str(name)]
    path = resolve(record['path'])
    assert sha(path) == record['sha256']
    with np.load(path, allow_pickle=False) as archive:
        raw, mask = archive['physical_viq'].copy(), archive['point_mask'].copy()
    assert raw.shape == (100, 2, 150, 3) and raw.dtype == np.float32
    assert mask.shape == raw.shape[:-1] and mask.dtype == bool
    return raw, mask


def load_data(fold, role, *, arm, include_aux_anchors=True):
    assert arm in NEW_ARMS
    fields = ('raw', 'point_mask', 'ids', 'domains', 'query_records', 'scaler_sha256',
              'target_encoded', 'loss_mask', 'score_mask', 'legacy_score_mask',
              'anchor_label_encoded', 'anchor_capacity_state', 'original_target_mask')
    with np.load(original_data_path(fold, role), allow_pickle=False) as archive:
        pack = {key: archive[key].copy() for key in fields}
    record = read(PRIVATE / 'INPUT_BINDINGS.json')['roles'][fold + '/' + role]
    if arm == 'SR-GlobalRef':
        from .views import prepare_role
        receipt = prepare_role(fold, role)
        if role != 'test' and (PUBLIC / 'SOURCE_GLOBAL_REFERENCE_VIEW_AUDIT.json').exists():
            expected = next(row for row in read(PUBLIC / 'SOURCE_GLOBAL_REFERENCE_VIEW_AUDIT.json')['rows']
                            if row['fold'] == fold and row['role'] == role)
            assert {key: value for key, value in receipt.items() if key != 'archive_path'} == expected
        path = PRIVATE / 'views' / fold / (role + '.npz')
        assert sha(path) == receipt['archive_sha256']
    else:
        path = resolve(record['reference_path'])
        assert record['reference_sha256'] == read(PUBLIC / 'SOURCE_DATA_IDENTITIES.json')['roles'][fold + '/' + role]['reference_sha256']
        assert sha(path) == record['reference_sha256']
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['ids'], pack['ids'])
        pack['reference'] = archive['reference'].copy()
    if role == 'train' and include_aux_anchors:
        auxiliary = read(PRIVATE / 'INPUT_BINDINGS.json')['auxiliary'][fold]
        assert auxiliary['sha256'] == read(PUBLIC / 'SOURCE_DATA_IDENTITIES.json')['auxiliary'][fold]
        path = resolve(auxiliary['path'])
        assert sha(path) == auxiliary['sha256']
        with np.load(path, allow_pickle=False) as archive:
            pack['capacity_state'] = archive['capacity_state'].copy()
    np.testing.assert_array_equal(pack['query_records'], QUERY)
    return pack

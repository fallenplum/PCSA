"""New-stage identities and guards around the unchanged common-Flow code."""
from pathlib import Path

import numpy as np

from scripts.common_flow_state_encoder_factorial import common as original


ROOT = Path(__file__).resolve().parents[2]
STAGE = 'common_flow_linux_confirmation_v1'
PRIVATE = ROOT/'.cache'/STAGE
PUBLIC = ROOT/'results'/STAGE
REPORT = ROOT/'report'/STAGE
CONFIG = ROOT/'configs'/STAGE
SPEC = CONFIG/'SPEC.json'
TASK = CONFIG/'TASK_SPEC.md'
OLD_PRIVATE = ROOT/'.cache/common_flow_state_encoder_factorial_v1'
OLD_PUBLIC = ROOT/'results/common_flow_state_encoder_factorial_v1'
OLD_REPORT = ROOT/'report/common_flow_state_encoder_factorial_v1'
FOLDS = ('HUST', 'RWTH', 'ISU_ILCC', 'MATR')
ARMS = ('OM16', 'PM16', 'OA16', 'PA16')
QUERY = np.linspace(101, 5000, 128, dtype=np.float64).round().astype(np.int64)

read = original.read
write = original.write
sha = original.sha
atomic_replace = original.atomic_replace
save_npz = original.save_npz
process_lock = original.process_lock


def base_name(unit):
    return f"{unit['fold']}_{unit['arm']}_seed{unit['seed']}"


def builder_arm(unit):
    arm = unit if isinstance(unit, str) else unit['arm']
    assert arm in ARMS, 'REGISTERED_FOUR_ARM_REQUIRED'
    return arm


def units():
    specification = read(SPEC)
    result = []
    for action, key in (('new_train', 'new_units'), ('reuse', 'reuse_units')):
        for row in specification[key]:
            arm = builder_arm(row)
            unit = dict(name=row['name'], fold=row['fold'], arm=arm,
                seed=int(row['seed']), action=action,
                legacy_arm='O-MULTI' if arm == 'OM16' else None)
            assert unit['fold'] in FOLDS and unit['seed'] in (3407, 2024)
            expected = base_name(unit)+('_LINUX_CONFIRM' if action == 'new_train' else '')
            assert unit['name'] == expected, 'UNIT_NAME_IS_PREDETERMINED'
            result.append(unit)
    assert len(result) == 32 and len({unit['name'] for unit in result}) == 32
    assert {(unit['arm'], unit['fold'], unit['seed']) for unit in result} == {
        (arm, fold, seed) for arm in ARMS for fold in FOLDS for seed in (3407, 2024)}
    new = [unit for unit in result if unit['action'] == 'new_train']
    expected = {f'{fold}_PM16_seed{seed}' for fold in FOLDS for seed in (3407, 2024)}
    expected |= {'HUST_OA16_seed3407', 'HUST_OA16_seed2024', 'RWTH_OA16_seed3407'}
    assert len(new) == 11 and {base_name(unit) for unit in new} == expected
    return result


def binding_root(key):
    return Path(read(PRIVATE/'BINDING.json')[key])


def anchor_root():
    return binding_root('anchor_root')


def loss_root():
    return binding_root('loss_root')


def previous_root():
    return binding_root('previous_root')


def legacy_root():
    return binding_root('legacy_root')


def verify_lock():
    lock = read(REPORT/'EXPERIMENT_LOCK.json')
    previous_path = OLD_REPORT/'EXPERIMENT_LOCK.json'
    previous = read(previous_path)
    assert (lock['new_fits'], lock['reused_units'], lock['logical_units'],
            lock['max_new_successful_updates']) == (11, 21, 32, 44000)
    assert lock['original_experiment_lock_sha256'] == sha(previous_path)
    assert lock['units'] == units()
    assert lock['initializations'] == previous['initializations'], 'ORIGINAL_INITIALIZERS_REQUIRED'
    for relative, digest in previous['code_sha256'].items():
        assert lock['code_sha256'].get(relative) == digest
    for relative, digest in lock['code_sha256'].items():
        path = (ROOT/relative).resolve()
        assert path.is_relative_to(ROOT.resolve()) and sha(path) == digest, relative
    for field, path in (
        ('specification_sha256', SPEC), ('task_sha256', TASK),
        ('input_authentication_sha256', PUBLIC/'INPUT_REUSE_AUTHENTICATION.json'),
        ('reuse_authentication_sha256', PUBLIC/'REUSE_AUTHENTICATION.json')):
        assert lock[field] == sha(path), field
    assert lock['input_authentication_sha256'] == previous['input_authentication_sha256']
    p0 = (ROOT/lock['P0_path']).resolve()
    assert p0.is_relative_to(PUBLIC.resolve()) and sha(p0) == lock['P0_sha256']
    assert read(p0)['status'] == 'PASS'
    return lock


def verify_source_seal():
    path = PUBLIC/'SOURCE_SELECTIONS_SEALED.json'
    if not path.exists():
        raise RuntimeError('NEW_TARGET_BEFORE_ALL_11_NEW_SOURCE_SELECTIONS_SEALED')
    seal = read(path)
    new = {unit['name']: unit for unit in units() if unit['action'] == 'new_train'}
    if (seal.get('status') != 'ALL_11_NEW_SOURCE_SELECTIONS_SEALED'
            or set(seal.get('new_fit_receipt_sha256', {})) != set(new) or len(new) != 11):
        raise RuntimeError('INVALID_LINUX_CONFIRMATION_SOURCE_SEAL')
    assert seal['lock_sha256'] == sha(REPORT/'EXPERIMENT_LOCK.json')
    for name, digest in seal['new_fit_receipt_sha256'].items():
        receipt_path = PUBLIC/'fits'/(name+'.json')
        assert sha(receipt_path) == digest
        receipt = read(receipt_path)
        assert receipt['status'] == 'COMPLETE' and receipt['unit'] == new[name]
    return seal


def load_data(fold, role, include_aux_anchors=True):
    """Preserve the original archive fields, hashes, and train-only scaling."""
    assert fold in FOLDS and role in ('train', 'val', 'test')
    assert type(include_aux_anchors) is bool
    if role == 'test':
        verify_source_seal()
    private = legacy_root()/'.cache/state_dynamics_shared_flow_v1'
    authentication = read(PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')
    assert sha(private/'DATA_AUTHENTICATION.json') == authentication['legacy_data_authentication_sha256']
    path = Path(read(PRIVATE/'DATA_BINDINGS.json')[fold+'/'+role])
    assert sha(path) == authentication['archives'][fold+'/'+role]['sha256']
    keys = ('raw', 'point_mask', 'ids', 'domains', 'query_records', 'scaler_sha256',
        'target_encoded', 'loss_mask', 'score_mask', 'legacy_score_mask',
        'anchor_label_encoded', 'anchor_capacity_state', 'original_target_mask')
    with np.load(path, allow_pickle=False) as archive:
        pack = {key: archive[key].copy() for key in keys}
    assert np.array_equal(pack['query_records'], QUERY)
    assert str(pack['scaler_sha256']) == authentication['folds'][fold]['scaler_sha256']
    if role == 'train' and include_aux_anchors:
        auxiliary = private/'data'/fold/'aux_support.npz'
        assert sha(auxiliary) == authentication['folds'][fold]['aux_support_sha256']
        with np.load(auxiliary, allow_pickle=False) as archive:
            pack['capacity_state'] = archive['capacity_state'].copy()
    return pack

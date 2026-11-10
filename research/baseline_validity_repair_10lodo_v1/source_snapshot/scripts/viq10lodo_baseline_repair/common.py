"""Per-architecture source locks over the unchanged VIQ-only LODO caches."""
from pathlib import Path
import os

from scripts.viq10lodo import common as base


ROOT = base.ROOT
STAGE = 'viq_only_10lodo_baseline_validity_repair_v1'
PRIVATE = Path(os.environ.get('PCSA_REPAIR_PRIVATE_ROOT', str(ROOT / '.cache' / STAGE)))
PUBLIC = ROOT / 'results' / STAGE
REPORT = ROOT / 'report' / STAGE
CONFIG = ROOT / 'configs' / STAGE
SPEC = CONFIG / 'SPEC.json'
FOLDS = base.FOLDS
SEEDS = (31415, 2024, 1234)
ARMS = ('S-Mamba-VIQ', 'SambaMixer-VIQ', 'iTransformer-VIQ', 'CPMLP-VIQ',
        'PatchTST-VIQ', 'TimeMixerPP-VIQ', 'RUL-Mamba-VIQ')
NATIVE_ARMS = ARMS
QUERY = base.QUERY.copy()
read, write, sha = base.read, base.write, base.sha
save_npz, atomic_replace, process_lock = base.save_npz, base.atomic_replace, base.process_lock


def units():
    return [dict(name=arm.replace('-', '_') + '__outer_' + fold + '__seed_' + str(seed),
                 arm=arm, fold=fold, seed=seed, action='new_train', reuse=False)
            for seed in SEEDS for fold in FOLDS for arm in ARMS]


def configurations():
    return {arm: read(CONFIG / 'arms' / (arm + '.json')) for arm in ARMS
            if (CONFIG / 'arms' / (arm + '.json')).is_file()}


def arm_lock_path(arm):
    if arm not in ARMS:
        raise ValueError('UNREGISTERED_ARM')
    return REPORT / 'arm_locks' / (arm + '.json')


def verify_lock(arm):
    lock = read(arm_lock_path(arm))
    if lock['status'] != 'SOURCE_TRAIN_LOCK' or lock['arm'] != arm:
        raise ValueError('ARM_LOCK_IDENTITY')
    for relative, digest in lock['code_sha256'].items():
        if sha(ROOT / relative) != digest:
            raise ValueError('LOCKED_CODE_CHANGED_' + relative)
    for relative, digest in lock['artifact_sha256'].items():
        if sha(ROOT / relative) != digest:
            raise ValueError('LOCKED_ARTIFACT_CHANGED_' + relative)
    if configurations()[arm] != lock['configuration']:
        raise ValueError('LOCKED_CONFIGURATION_CHANGED')
    return lock


def verify_source_seal():
    seal = read(PUBLIC / 'ALL_SOURCE_SELECTIONS_SEALED.json')
    expected = {unit['name'] for unit in units()}
    if set(seal['units']) != expected or seal['target_scored'] is not False:
        raise ValueError('ALL_210_SOURCE_SELECTIONS_REQUIRED')
    for name, item in seal['units'].items():
        if sha(PUBLIC / 'fits' / (name + '.json')) != item['receipt_sha256']:
            raise ValueError('SEALED_SOURCE_RECEIPT_CHANGED_' + name)
    return seal


def load_data(fold, role, **kwargs):
    if role == 'test':
        verify_source_seal()
    if role not in ('train', 'val', 'test') or fold not in FOLDS:
        raise ValueError('UNREGISTERED_DATA_ROLE')
    allowed = {key: value for key, value in kwargs.items()
               if key in ('include_reference', 'include_capacity_state', 'include_aux_life')}
    return base.load_data(fold, role, **allowed)

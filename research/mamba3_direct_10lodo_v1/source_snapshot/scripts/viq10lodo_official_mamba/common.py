from pathlib import Path
from scripts.viq10lodo import common as base
from scripts.viq10lodo_seed_extension import common as extension

ROOT = Path(__file__).resolve().parents[2]
STAGE = 'viq_only_10lodo_official_mamba_v1'
PRIVATE = ROOT / '.cache' / STAGE
PUBLIC = ROOT / 'results' / STAGE
REPORT = ROOT / 'report' / STAGE
CONFIG = ROOT / 'configs' / STAGE
SPEC = CONFIG / 'SPEC.json'
FOLDS = base.FOLDS
SEEDS = (31415, 2024, 1234)
ARMS = ('MambaSL-VIQ', 'Mamba3-Flow')
NATIVE_ARMS = ('MambaSL-VIQ',)
NEW_ARMS = FLOW_ARMS = ('Mamba3-Flow',)
QUERY = base.QUERY
read, write, sha = base.read, base.write, base.sha
save_npz, atomic_replace, process_lock = base.save_npz, base.atomic_replace, base.process_lock

def units():
    value = read(SPEC)['new_units']
    assert len(value) == 60 and len({row['name'] for row in value}) == 60
    return value

def configurations():
    return read(SPEC)['configurations']

def base_initializer(seed):
    return base.initializer(seed) if seed == 2024 else extension.initializer(seed)

def load_data(fold, role, *, arm=None, include_aux_anchors=True, include_reference=False,
              include_capacity_state=False, include_aux_life=False):
    if role == 'test':
        verify_source_seal()
    capacity = include_capacity_state or (arm == 'Mamba3-Flow' and role == 'train' and include_aux_anchors)
    return base.load_data(fold, role, include_reference=False, include_capacity_state=capacity,
                          include_aux_life=False)

def verify_lock():
    lock = read(REPORT / 'EXPERIMENT_LOCK.json')
    assert lock['units'] == units() and lock['new_fits'] == 60
    for relative, digest in {**lock['code_sha256'], **lock['artifact_sha256']}.items():
        assert sha(ROOT / relative) == digest, relative
    return lock

def verify_source_seal():
    verify_lock()
    seal = read(PUBLIC / 'SOURCE_SELECTIONS_SEALED.json')
    assert seal['lock_sha256'] == sha(REPORT / 'EXPERIMENT_LOCK.json')
    assert set(seal['fit_receipt_sha256']) == {unit['name'] for unit in units()}
    for name, digest in seal['fit_receipt_sha256'].items():
        assert sha(PUBLIC / 'fits' / (name + '.json')) == digest
    return seal

from pathlib import Path
from scripts.viq10lodo import common as base
from scripts.viq10lodo_seed_extension import common as extension

ROOT = Path(__file__).resolve().parents[2]
STAGE = 'viq_only_10lodo_sr_flow_query_v1'
PRIVATE = ROOT / '.cache' / STAGE
PUBLIC = ROOT / 'results' / STAGE
REPORT = ROOT / 'report' / STAGE
CONFIG = ROOT / 'configs' / STAGE
SPEC = CONFIG / 'SPEC.json'
FOLDS = base.FOLDS
SEEDS = (31415, 2024, 1234)
NEW_ARMS = ('SR111-QUERY',)
QUERY = base.QUERY
read, write, sha = base.read, base.write, base.sha
save_npz, atomic_replace, process_lock = base.save_npz, base.atomic_replace, base.process_lock

def units():
    rows = read(SPEC)['new_units']
    assert len(rows) == 30 and len({row['name'] for row in rows}) == 30
    return rows

def load_data(fold, role, include_aux_anchors=True):
    if role == 'test':
        verify_source_seal()
    return base.load_data(fold, role, include_reference=True,
                          include_capacity_state=role == 'train' and include_aux_anchors)

def verify_lock():
    lock = read(REPORT / 'EXPERIMENT_LOCK.json')
    assert lock['units'] == units() and lock['new_fits'] == 30
    for relative, digest in {**lock['code_sha256'], **lock['artifact_sha256']}.items():
        assert sha(ROOT / relative) == digest, relative
    return lock

def verify_source_seal():
    verify_lock()
    seal = read(PUBLIC / 'SOURCE_SELECTIONS_SEALED.json')
    assert seal['lock_sha256'] == sha(REPORT / 'EXPERIMENT_LOCK.json')
    assert set(seal['fit_receipt_sha256']) == {unit['name'] for unit in units()}
    for name,digest in seal['fit_receipt_sha256'].items():
        assert sha(PUBLIC / 'fits' / (name+'.json')) == digest
    return seal

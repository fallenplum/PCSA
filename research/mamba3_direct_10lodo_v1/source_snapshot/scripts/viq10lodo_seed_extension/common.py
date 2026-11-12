"""Independent eight-new-seed Flow extension over the frozen ten-domain VIQ-only data."""
from pathlib import Path
import json, hashlib
import numpy as np
from scripts.viq10lodo import common as old

ROOT=Path(__file__).resolve().parents[2]
STAGE="viq_only_10lodo_flow_seed_extension_v1"
PRIVATE=ROOT/'.cache'/STAGE
PUBLIC=ROOT/'results'/STAGE
REPORT=ROOT/'report'/STAGE
CONFIG=ROOT/'configs'/STAGE
SPEC=CONFIG/'SPEC.json'
TASK=CONFIG/'TASK_SPEC.md'
FOLDS=('CALCE','HUST','ISU_ILCC','MATR','MICH','RWTH','SNL','Stanford_2','Tongji','UL_PUR')
SEEDS=(42,111,555,777,1234,2025,2026,31415)
ARMS=('SR-111','Vanilla-Mamba2-Flow')
FLOW_ARMS=ARMS
NATIVE_ARMS=()
QUERY=np.linspace(101,5000,128).round().astype(np.int64)
read,write,sha=old.read,old.write,old.sha
save_npz,atomic_replace,process_lock=old.save_npz,old.atomic_replace,old.process_lock

def units():
    value=read(SPEC)['units']
    assert len(value)==160 and len({u['name'] for u in value})==160
    return value

def configurations():
    return read(SPEC)['configurations']

def load_data(fold,role,*,include_reference=False,include_capacity_state=False,include_aux_life=False):
    return old.load_data(fold,role,include_reference=include_reference,
                         include_capacity_state=include_capacity_state,
                         include_aux_life=include_aux_life)

def initializer(seed):
    auth=read(PUBLIC/'FLOW_INITIALIZER_AUTHENTICATION.json')
    item=auth['new_archives'][str(seed)]
    path=PRIVATE/'initializations'/item['filename']
    assert sha(path)==item['sha256']
    return path,item

def verify_lock():
    lock=read(REPORT/'EXPERIMENT_LOCK.json')
    assert lock['units']==units()
    assert lock['new_fits']==160 and lock['main_units']==160
    for rel,digest in lock['code_sha256'].items():
        assert sha(ROOT/rel)==digest,rel
    for rel,digest in lock['artifact_sha256'].items():
        assert sha(ROOT/rel)==digest,rel
    return lock

def verify_source_seal():
    lock=verify_lock()
    seal=read(PUBLIC/'SOURCE_SELECTIONS_SEALED.json')
    assert seal['lock_sha256']==sha(REPORT/'EXPERIMENT_LOCK.json')
    names={u['name'] for u in units()}
    assert set(seal['fit_receipt_sha256'])==names
    for name,digest in seal['fit_receipt_sha256'].items():
        assert sha(PUBLIC/'fits'/(name+'.json'))==digest
    return seal

def source_bindings():
    return old.source_bindings()

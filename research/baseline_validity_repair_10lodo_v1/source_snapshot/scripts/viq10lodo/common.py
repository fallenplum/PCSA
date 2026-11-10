"""Frozen input contracts and role gates for the 100-unit ten-domain study."""
from pathlib import Path
import json
import hashlib
import numpy as np
from scripts.common_flow_state_encoder_factorial import common as old

ROOT = Path(__file__).resolve().parents[2]
STAGE = 'viq_only_10lodo_v1'
PRIVATE = ROOT / '.cache' / STAGE
PUBLIC = ROOT / 'results' / STAGE
REPORT = ROOT / 'report' / STAGE
CONFIG = ROOT / 'configs' / STAGE
SPEC = CONFIG / 'SPEC.json'
TASK = CONFIG / 'TASK_SPEC.md'
FOLDS = ('CALCE','HUST','ISU_ILCC','MATR','MICH','RWTH','SNL','Stanford_2','Tongji','UL_PUR')
SEEDS = (3407, 2024)
ARMS = ('SR-111','Vanilla-Mamba2-Flow','BatteryMFormer-VIQ','IC2ML-VIQ','CPTransformer-VIQ')
FLOW_ARMS = ('SR-111','Vanilla-Mamba2-Flow')
NATIVE_ARMS = ('BatteryMFormer-VIQ','IC2ML-VIQ','CPTransformer-VIQ')
QUERY = np.linspace(101,5000,128).round().astype(np.int64)
read,write,sha = old.read,old.write,old.sha
save_npz,atomic_replace,process_lock = old.save_npz,old.atomic_replace,old.process_lock


def resolve(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT/path


def units():
    value=read(SPEC)['units']
    assert len(value)==100 and len({r['name'] for r in value})==100
    return value


def verify_lock():
    lock=read(REPORT/'EXPERIMENT_LOCK.json')
    assert lock['units']==units()
    assert lock['new_fits']==84 and lock['reused_units']==16
    for relative,digest in lock['code_sha256'].items():
        assert sha(ROOT/relative)==digest,relative
    for relative,digest in lock['artifact_sha256'].items():
        assert sha(ROOT/relative)==digest,relative
    return lock


def verify_source_seal():
    seal=read(PUBLIC/'SOURCE_SELECTIONS_SEALED.json')
    assert seal['status']=='ALL_84_NEW_AND_16_REUSED_SOURCE_SELECTIONS_SEALED'
    assert seal['lock_sha256']==sha(REPORT/'EXPERIMENT_LOCK.json')
    names={u['name'] for u in units() if u['action']=='new_train'}
    assert set(seal['fit_receipt_sha256'])==names
    for name,digest in seal['fit_receipt_sha256'].items():
        assert sha(PUBLIC/'fits'/(name+'.json'))==digest
    return seal


def load_data(fold,role,*,include_reference=False,include_capacity_state=False,include_aux_life=False):
    from .data import load_pack
    return load_pack(fold,role,include_reference=include_reference,
                     include_capacity_state=include_capacity_state,include_aux_life=include_aux_life)


def initializer(seed):
    item=read(PUBLIC/'FLOW_INITIALIZER_AUTHENTICATION.json')['base_archives'][str(seed)]
    path=PRIVATE/'initializations'/item['filename']
    assert sha(path)==item['sha256']
    return path,item


def source_bindings():
    return read(PRIVATE/'SOURCE_BINDINGS.json')


def configurations():
    return read(SPEC)['configurations']


def base_binding(unit):
    row=read(PRIVATE/'REUSE_BINDINGS.json')[unit['name']]
    expected=read(PUBLIC/'REUSE_AUTHENTICATION.json')['units'][unit['name']]
    for key in ('selected_checkpoint_sha256','source_archive_sha256','target_archive_sha256','fit_receipt_sha256','old_unit'):
        assert row[key]==expected[key], 'REUSE_PUBLIC_IDENTITY_MISMATCH_'+key
    for field in ('selected_path','source_archive','target_archive','fit_receipt_path'):
        row[field]=resolve(row[field])
    return row

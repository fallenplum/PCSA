from pathlib import Path
import numpy as np
from scripts.viq10lodo import common as base
ROOT=Path(__file__).resolve().parents[2]
STAGE="viq_only_10lodo_top3_native_v1"
PRIVATE=ROOT/'.cache'/STAGE
BASE_PRIVATE=base.PRIVATE
PUBLIC=ROOT/'results'/STAGE
REPORT=ROOT/'report'/STAGE
CONFIG=ROOT/'configs'/STAGE
SPEC=CONFIG/'SPEC.json'
FOLDS=base.FOLDS
SEEDS=(31415,2024,1234)
ARMS=NATIVE_ARMS=('BatteryMFormer-VIQ','IC2ML-VIQ')
FLOW_ARMS=()
QUERY=base.QUERY
read,write,sha=base.read,base.write,base.sha
atomic_replace,save_npz,process_lock=base.atomic_replace,base.save_npz,base.process_lock
def units():return read(SPEC)['new_units']
def configurations():return read(SPEC)['configurations']
def load_data(fold,role,**kwargs):
    if role=='test':verify_source_seal()
    return base.load_data(fold,role,**kwargs)
def verify_lock():
    lock=read(REPORT/'EXPERIMENT_LOCK.json')
    assert lock['units']==units() and lock['new_fits']==40
    for rel,h in {**lock['code_sha256'],**lock['artifact_sha256']}.items():assert sha(ROOT/rel)==h,rel
    return lock
def verify_source_seal():
    verify_lock();s=read(PUBLIC/'SOURCE_SELECTIONS_SEALED.json')
    assert s['lock_sha256']==sha(REPORT/'EXPERIMENT_LOCK.json')
    assert set(s['fit_receipt_sha256'])=={u['name'] for u in units()}
    for n,h in s['fit_receipt_sha256'].items():assert sha(PUBLIC/'fits'/(n+'.json'))==h
    return s

from pathlib import Path
import numpy as np
from functools import lru_cache
from scripts.viq10lodo import common as base
from scripts.viq10lodo_seed_extension import common as extension
ROOT=Path(__file__).resolve().parents[2]
STAGE='viq_only_10lodo_top3_ablation_v1'
PRIVATE=ROOT/'.cache'/STAGE
PUBLIC=ROOT/'results'/STAGE
REPORT=ROOT/'report'/STAGE
CONFIG=ROOT/'configs'/STAGE
SPEC=CONFIG/'SPEC.json'
FOLDS=base.FOLDS
SEEDS=(31415,2024,1234)
NEW_ARMS=('SR-GlobalRef','SR-NoCross')
QUERY=base.QUERY
read,write,sha=base.read,base.write,base.sha
save_npz,atomic_replace,process_lock=base.save_npz,base.atomic_replace,base.process_lock
def units():return read(SPEC)['new_units']
def resolve(p):
    p=Path(p);return p if p.is_absolute() else ROOT/p
def initializer(seed):return base.initializer(seed) if seed==2024 else extension.initializer(seed)
def verify_lock():
    lock=read(REPORT/'EXPERIMENT_LOCK.json')
    assert lock['units']==units() and lock['new_fits']==52
    for rel,h in {**lock['code_sha256'],**lock['artifact_sha256']}.items():assert sha(ROOT/rel)==h,rel
    return lock
def verify_source_seal():
    verify_lock();s=read(PUBLIC/'SOURCE_SELECTIONS_SEALED.json')
    assert s['lock_sha256']==sha(REPORT/'EXPERIMENT_LOCK.json')
    assert set(s['fit_receipt_sha256'])=={u['name'] for u in units()}
    for n,h in s['fit_receipt_sha256'].items():assert sha(PUBLIC/'fits'/(n+'.json'))==h
    return s
def original_data_path(fold,role):
    if role=='test':verify_source_seal()
    p=base.PRIVATE/'data/folds'/fold/(role+'.npz')
    rec=read(p.with_suffix('.json'))['archive'];assert sha(p)==rec['sha256']
    return p
def scalers(fold):
    m=read(base.PRIVATE/'data/DATA_MANIFEST.json')['folds'][fold];out=[]
    for kind in ('scaler','reference_scaler'):
        p=base.PRIVATE/m[kind]['path'];assert sha(p)==m[kind]['sha256'];out.append(read(p))
    return tuple(out)
@lru_cache(maxsize=1)
def _reference_metadata():return read(base.PRIVATE/'data/REFERENCE_CELL_STATISTICS.json')['cells']
def physical_cell(name):
    item=_reference_metadata()[str(name)]['physical_cache']
    p=base.PRIVATE/item['path'];assert sha(p)==item['sha256']
    with np.load(p,allow_pickle=False) as a:return a['physical_viq'].copy(),a['point_mask'].copy()
def load_data(fold,role,*,arm,include_aux_anchors=True):
    if role=='test':verify_source_seal()
    pack=base.load_data(fold,role,include_reference=True,include_capacity_state=role=='train' and include_aux_anchors)
    if arm=='SR-GlobalRef':
        from .views import prepare_role
        r=prepare_role(fold,role);p=PRIVATE/'views'/fold/(role+'.npz');assert sha(p)==r['archive_sha256']
        with np.load(p,allow_pickle=False) as a:
            np.testing.assert_array_equal(a['ids'],pack['ids']);pack['reference']=a['reference'].copy()
    assert arm in NEW_ARMS
    return pack

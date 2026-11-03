"""Frozen multiprefix cohort, paths and fail-closed target access."""
from pathlib import Path
import hashlib,json,os
import numpy as np
from contextlib import contextmanager

ROOT=Path(__file__).resolve().parents[2]
STAGE='multiprefix_signal_confirmation_v1'
PRIVATE=ROOT/'.cache'/STAGE
PUBLIC=ROOT/'results'/STAGE
REPORT=ROOT/'report'/STAGE
FOLDS=('HUST','RWTH','ISU_ILCC','MATR')
QUERY=np.linspace(101,5000,128,dtype=np.float64).round().astype(np.int64)

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for x in iter(lambda:f.read(4*1024*1024),b''):h.update(x)
    return h.hexdigest()
def write(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n');os.replace(tmp,p)
def save_npz(path,**arrays):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
    os.replace(tmp,p)
def units():
    rows=[]
    for row in read(REPORT/'SUPPLIED_SPEC.json')['units']:
        x=dict(row);x['name']=f"{x['fold']}_{x['arm']}_seed{x['seed']}";rows.append(x)
    return rows
def legacy_root():return Path(read(PRIVATE/'BINDING.json')['legacy_root'])
def load_data(fold,role):
    assert fold in FOLDS and role in ('train','val','test')
    if role=='test':verify_source_seal()
    old=legacy_root()/'.cache/state_dynamics_shared_flow_v1'
    frozen=read(PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')
    assert sha(old/'DATA_AUTHENTICATION.json')==frozen['legacy_data_authentication_sha256']
    auth=read(old/'DATA_AUTHENTICATION.json');p=old/'data'/fold/(role+'.npz')
    if not p.exists():p=Path(read(PRIVATE/'DATA_BINDINGS.json')[fold+'/'+role])
    assert sha(p)==auth['archives'][fold+'/'+role]['sha256']
    keys=('raw','point_mask','ids','domains','query_records','scaler_sha256','target_encoded','loss_mask','score_mask','legacy_score_mask','anchor_label_encoded','anchor_capacity_state','original_target_mask')
    with np.load(p,allow_pickle=False) as z:pack={k:z[k].copy() for k in keys}
    assert np.array_equal(pack['query_records'],QUERY)
    assert str(pack['scaler_sha256'])==auth['folds'][fold]['scaler_sha256']
    if role=='train':
        assert sha(old/'data'/fold/'aux_support.npz')==frozen['folds'][fold]['aux_support_sha256']
        with np.load(old/'data'/fold/'aux_support.npz',allow_pickle=False) as z:pack['capacity_state']=z['capacity_state'].copy()
    return pack
def verify_lock():
    x=read(REPORT/'EXPERIMENT_LOCK.json')
    for rel,digest in x['code_sha256'].items():assert sha(ROOT/rel)==digest,rel
    assert x['new_fits']==20 and x['max_new_successful_updates']==80000
    for key,path in [('input_authentication_sha256',PUBLIC/'INPUT_REUSE_AUTHENTICATION.json'),('reuse_authentication_sha256',PUBLIC/'REUSE_AUTHENTICATION.json'),('initialization_authentication_sha256',REPORT/'INITIALIZATION_AUTHENTICATION.json')]:assert sha(path)==x[key]
    for key,path in [('specification_sha256',REPORT/'SUPPLIED_SPEC.json'),('task_sha256',REPORT/'TASK_SPEC.md'),('pooled_seed42_archive_sha256',PRIVATE/'initializations/pooled_seed42.pt')]:assert sha(path)==x[key]
    return x

def verify_source_seal():
    p=PUBLIC/'SOURCE_SELECTIONS_SEALED.json'
    if not p.exists():raise RuntimeError('NEW_TARGET_BEFORE_NEW_SOURCE_SEAL')
    x=read(p)
    if x.get('status')!='ALL_20_NEW_SOURCE_SELECTIONS_SEALED' or len(x.get('new_fit_receipt_sha256',{}))!=20:raise RuntimeError('INVALID_NEW_SOURCE_SEAL')
    assert x['lock_sha256']==sha(REPORT/'EXPERIMENT_LOCK.json')
    for name,digest in x['new_fit_receipt_sha256'].items():assert sha(PUBLIC/'fits'/(name+'.json'))==digest
    return x

@contextmanager
def process_lock(path):
    import fcntl
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as f:
        fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:fcntl.flock(f.fileno(),fcntl.LOCK_UN)

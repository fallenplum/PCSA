from pathlib import Path
import hashlib
import json
import os
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STAGE = 'state_dynamics_shared_flow_v1'
PRIVATE = ROOT/'.cache'/STAGE
PUBLIC = ROOT/'results'/STAGE
REPORT = ROOT/'report'/STAGE
FOLDS = ('HUST','RWTH','ISU_ILCC','MATR')
ARMS = ('C0','C-MU','C-MS','C-AU','C-AS')
QUERY = np.linspace(101,5000,128,dtype=np.float64).round().astype(np.int64)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
    os.replace(tmp,path)


def save_npz(path, **arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f,**arrays)
    os.replace(tmp,path)


def load_data(fold, role):
    if role=='test' and not (PUBLIC/'SOURCE_SELECTIONS_SEALED.json').exists():
        raise RuntimeError('TARGET_BEFORE_SOURCE_SELECTION_SEAL')
    manifest=read(PRIVATE/'DATA_AUTHENTICATION.json')
    path=PRIVATE/'data'/fold/(role+'.npz')
    assert sha(path)==manifest['archives'][fold+'/'+role]['sha256']
    wanted=('raw','point_mask','ids','domains','query_records','scaler_sha256','target_encoded',
        'loss_mask','score_mask','legacy_score_mask','anchor_label_encoded','anchor_capacity_state','original_target_mask')
    with np.load(path,allow_pickle=False) as z: pack={k:z[k].copy() for k in wanted}
    assert np.array_equal(pack['query_records'],QUERY)
    assert str(pack['scaler_sha256'])==manifest['folds'][fold]['scaler_sha256']
    if role=='train':
        with np.load(PRIVATE/'data'/fold/'aux_support.npz',allow_pickle=False) as z:
            pack['capacity_state']=z['capacity_state'].copy()
    return pack


def units(stage='P1', selected=None):
    spec=read(REPORT/'SUPPLIED_SPEC.json')
    rows=[dict(x) for x in spec['planned_units'] if x['stage']==stage]
    for row in rows:
        if selected:
            row['backbone']=selected
            row['arm']={'Sstar':'C-'+selected+'S','Ustar':'C-'+selected+'U'}.get(row['arm'],row['arm'])
        row['name']=f"{row['stage']}_{row['fold']}_{row['arm']}_seed{row['seed']}"
    return rows

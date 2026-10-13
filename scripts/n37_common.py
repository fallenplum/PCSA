from pathlib import Path
import json,csv,hashlib,numpy as np
ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT.parent/'_n36_change_context_worktree'
OUT=ROOT/'results/n37';LOCK=ROOT/'configs/N37_PHYSICAL_CHANGE_PROBE_LOCK.json'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def csvwrite(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)) or ['status']);w.writeheader();w.writerows(rows)

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def name(t):return f"outer_{t['outer_fold']}__inner_{t['inner_holdout']}"

def contracts():
    old=read(PARENT/'configs/N36_LOCK.json')
    return old['tasks'],{name(t):old['source_contracts'][name(t)] for t in old['tasks']}

def source_rows():
    _,c=contracts();allowed=set(i for value in c.values() for i in value['ids']['train'])
    lookup={r['file_name']:r for r in read(PARENT/'results/li_prefix_operating_features/MANIFEST.json')['raw_identity']}
    assert allowed<=lookup.keys()
    return [{**lookup[i],'source_train_tasks':[k for k,v in c.items() if i in v['ids']['train']]} for i in sorted(allowed)]

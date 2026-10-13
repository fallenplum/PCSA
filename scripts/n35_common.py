"""N35 contract and IO helpers. All split transforms are label-independent."""
from pathlib import Path
import sys,hashlib,json,csv,random
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import _bootstrap
import run_n14_source_holdout_coordinates as n14
import run_n1_candidate_screen as n1
import run_n1a_input_attribution as n1a
import run_n6_factorized_decoder as n6
import run_n7_pretraining_audit as n7
import run_n32_local_cycle_attribution as n32
from src.models.n35_dual_axis import N35Model
from src.models.n35_dual_axis.model import B_CELLS,L_CELLS,F_CELLS,EXTRA
OUT=ROOT/'results/n35'; LOCKPATH=ROOT/'configs/N35_DUAL_AXIS_LOCK.json'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for v in iter(lambda:f.read(1024*1024),b''): h.update(v)
    return h.hexdigest()
def jwrite(p,o):
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=True)+'\n',encoding='utf-8');temp.replace(p)
def cwrite(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)) or ['status']);w.writeheader();w.writerows(rows)
def thash(s):
    h=hashlib.sha256()
    for k,v in sorted(s.items()): h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def seed(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
def taskname(t):return f"outer_{t['outer_fold']}__inner_{t['inner_holdout']}"
def permutation(battery,n,tag):
    s=int.from_bytes(hashlib.sha256(f'N35|{tag}|{battery}'.encode()).digest()[:8],'little')
    return np.random.default_rng(s).permutation(n).astype(np.int64)
def load_task(task):
    from src.paper_bdtf.core import materialize_fold_corpus
    path=ROOT/'cache/fold_corpora'/f"{task['outer_fold']}.npz"
    if not path.exists():materialize_fold_corpus(task['outer_fold'],ROOT/'cache/fold_corpora')
    data,tr,va,inner,path=n14.load_task(task)
    # Hard exclusion precedes Dataset/scaler/model construction. n14 reads
    # stored arrays before indexing: no claim of OS-level label access audit.
    audit=n32.split_audit(task,data,tr,va,inner)
    assert not np.any(data['canonical_dataset_id'].astype(str)==task['outer_fold'])
    return data,tr,va,inner,path,audit
class CachedDataset(torch.utils.data.Dataset):
    def __init__(self,data,indices,stats):
        self.indices=np.asarray(indices);self.rows=[];self.include_donor=False
        ds=n32.N32Dataset(data,indices,stats,'N1A-V4_SOH_RAW')
        for i in range(len(ds)):
            row=ds[i];bid=row['battery_id'];row['cycle_permutation']=torch.from_numpy(permutation(bid,100,'cycles'))
            row['patch_permutation']=torch.from_numpy(np.stack([permutation(bid,15,f'patch{k}') for k in range(100)]))
            self.rows.append(row)
        self.donor=np.arange(len(ds))
        groups={}
        for i,r in enumerate(self.rows):groups.setdefault(r['dataset'],[]).append(i)
        self.singleton=[]
        for d,ids in groups.items():
            ids=sorted(ids,key=lambda i:self.rows[i]['battery_id'])
            if len(ids)==1:self.singleton.extend(ids)
            else:self.donor[ids]=np.roll(ids,1)
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=dict(self.rows[i])
        if self.include_donor:r['local_curves']=self.rows[self.donor[i]]['curves']
        return r

def kwargs(b,cell):
    return {'cycle_permutation':b['cycle_permutation'],'patch_permutation':b['patch_permutation'],'local_curves':b['local_curves'] if cell=='F9_DUAL_WRONG_BATTERY_RAW' else None}
def bdev(b,d):return {k:v.to(d,non_blocking=True) if torch.is_tensor(v) else v for k,v in b.items()}
def build(cell,s,device):
    seed(s);base=n7.build_base(device)
    basehash=thash(base.state_dict());common=thash({k:v for k,v in base.state_dict().items() if k.startswith(('position','history_blocks','history_norm','direct_head'))})
    rng=torch.get_rng_state();crng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None
    # Equal local branch initial tensors for all interventions of that branch.
    torch.manual_seed(s+3500);model=N35Model(cell,base).to(device)
    torch.set_rng_state(rng)
    if crng is not None:torch.cuda.set_rng_state_all(crng)
    return model,basehash,common

NECESSARY={
 'B4_CYCLEPATCH_GLOBAL':['B1_SOH_ONLY_SAME_BACKBONE','B3_PER_BATTERY_CYCLE_SHUFFLE'],
 'L2_PATCH_TEMP_CONV5':['L0_PATCH_STATIC','L1_PATCH_K1'],
 'L3_PATCH_DILATED_TCN':['L0_PATCH_STATIC','L1_PATCH_K1','L6_TCN_SHUFFLED_CYCLES','L7_TCN_BROKEN_PATCH_ALIGNMENT','L8_TCN_NO_PATCH_ID','L9_TCN_EARLY_PATCH_MEAN'],
 'L4_PATCH_TEMP_MLP':['L0_PATCH_STATIC','L3_PATCH_DILATED_TCN'],
 'L5_PATCH_TEMP_ATTN':['L3_PATCH_DILATED_TCN','L4_PATCH_TEMP_MLP'],
 'F1_DUAL_TCN_LATE':['F0_GLOBAL_NULL_BRANCH','F3_GLOBAL_CAPACITY_MATCHED','F10_DUAL_LOCAL_NULL_CONTROL','F9_DUAL_WRONG_BATTERY_RAW','L3C_LOCAL_CAPACITY_MATCHED','F11_DUAL_SOH_ONLY','F12_DUAL_CYCLE_SHUFFLE'],
 'F4_DUAL_TEMP_MLP':['F1_DUAL_TCN_LATE','L4_PATCH_TEMP_MLP','F3_GLOBAL_CAPACITY_MATCHED'],
 'F5_DUAL_ABS_PLUS_DELTA':['F1_DUAL_TCN_LATE','F5C_ABS_DUPLICATE','F5N_DELTA_NULL'],
 'F6_DUAL_MULTISCALE':['F1_DUAL_TCN_LATE','F6C_SINGLE_SCALE_DUPLICATE'],
 'F7_CYCLEPATCH_PLUS_LOCAL_TCN':['B4_CYCLEPATCH_GLOBAL','F1_DUAL_TCN_LATE','F3_GLOBAL_CAPACITY_MATCHED'],
 'F2_DUAL_TCN_GATED':['F1_DUAL_TCN_LATE','F3_GLOBAL_CAPACITY_MATCHED'],
 'F8_DUAL_CROSS_ATTENTION':['F1_DUAL_TCN_LATE','F3_GLOBAL_CAPACITY_MATCHED']}

"""N36 IO/provenance and source-only data contracts."""
from pathlib import Path
import sys,json,csv,hashlib,random,gc
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import _bootstrap
import n35_common as prior
import run_n35_batch as prior_batch
from src.models.n36_change_context.model import N36Model,CELLS,NAMES
from src.models.n36_change_context.encoders import reference_change,descriptors,public_soh,derangement
n1=prior.n1;n1a=prior.n1a;n14=prior.n14;n32=prior.n32;n6=prior.n6;n7=prior.n7
sha=prior.sha;thash=prior.thash;seed=prior.seed;bdev=prior.bdev;taskname=prior.taskname
OUT=ROOT/'results/n36';LOCKPATH=ROOT/'configs/N36_LOCK.json'
PARENT='fe3e47e41f19afd399f8d975067fefe688de133f'
TASKS=json.loads((ROOT/'configs/N35_DUAL_AXIS_LOCK.json').read_text())['tasks']
P3TASKS=TASKS+[{'outer_fold':'MATR','inner_holdout':'HUST'},{'outer_fold':'UL_PUR','inner_holdout':'CALCE'}]

def clean(o):
    if isinstance(o,dict):return {str(k):clean(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)):return [clean(v) for v in o]
    if isinstance(o,np.ndarray):return clean(o.tolist())
    if isinstance(o,np.generic):return clean(o.item())
    if isinstance(o,float) and not np.isfinite(o):return None
    if isinstance(o,Path):return str(o)
    return o
def jwrite(p,o):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(clean(o),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');t.replace(p)
cwrite=prior.cwrite
def shash(stats):return hashlib.sha256(b''.join(v.tobytes() for k,v in sorted(stats.items()))).hexdigest()

class Dataset(prior.CachedDataset):
    def __init__(self,data,indices,stats):
        super().__init__(data,indices,stats)
        self.donor,self.singleton=derangement([r['battery_id'] for r in self.rows],[r['dataset'] for r in self.rows])
        self.include_donor=False
        for row in self.rows:
            ref,delta=reference_change(row['curves'][None],row['cycle_mask'][None])
            row['reference']=ref[0];row['delta']=delta[0]
            valid=torch.nonzero(row['cycle_mask'],as_tuple=True)[0].numpy()
            ix=np.arange(100);ix[valid]=valid[prior.permutation(row['battery_id'],len(valid),'N36_valid_cycles')]
            row['cycle_permutation']=torch.from_numpy(ix)
    def __getitem__(self,i):
        row=dict(self.rows[i])
        if self.include_donor:
            donor=self.rows[self.donor[i]]
            row['donor_delta']=donor['delta'];row['donor_context']=donor['reference'];row['donor_reference']=donor['reference']
        # Omit known illegal future metadata from all batches.
        row.pop('eol_index',None)
        return row

DATASETS={}
def get_data(task):
    key=taskname(task)
    if key not in DATASETS:
        DATASETS.clear();n14.DATA_CACHE.clear();gc.collect()
        data,tr,va,inner,path,audit=prior.load_task(task);stats=n1.fit_stats(data,tr)
        sets={k:Dataset(data,ix,stats) for k,ix in [('train',tr),('val',va),('inner',inner)]}
        mean=torch.stack([r['reference'] for r in sets['train'].rows]).mean(0)[None]
        DATASETS[key]=(sets,audit,sha(path),stats,mean)
    return DATASETS[key]

def kwargs(b,cell,mean):
    args={}
    if cell in {'A5','A6','A15'}:
        name={'A5':'donor_delta','A6':'donor_context','A15':'donor_reference'}[cell];args[name]=b[name]
    if cell=='A13':args['mean_context']=mean.to(b['curves'])
    if cell=='A14':args['cycle_permutation']=b['cycle_permutation']
    return args

def build(cell,s,device):
    seed(s);base=n7.build_base(device);initial=thash(base.state_dict())
    common=thash({k:v for k,v in base.state_dict().items() if k.startswith(('position','history_blocks','history_norm','direct_head'))})
    rng=torch.get_rng_state();crng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None
    torch.manual_seed(s+3600);model=N36Model(cell,base).to(device)
    torch.set_rng_state(rng)
    if crng is not None:torch.cuda.set_rng_state_all(crng)
    return model,initial,common

def metrics(pred,target,mask,bids,domains):
    rows=n32.metric_rows_with_horizons(pred,target,mask,bids,domains)
    for row,pr,y,m in zip(rows,pred,target,mask):
        real=.8+.2*y;estimate=.8+.2*pr
        for tau in (50,100,200,400):
            ix=99+tau;valid=bool(m[ix])
            row[f'tau{tau}_valid']=int(valid)
            row[f'tau{tau}_mape_percent']=float(abs(estimate[ix]-real[ix])/max(abs(real[ix]),.01)*100) if valid and real[ix]>.01 else float('nan')
    summary=n32.metric_summary(rows)
    return rows,summary

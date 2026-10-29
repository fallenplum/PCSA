"""Fixed assets, no-label selection boundary and aggregate publication."""
from __future__ import annotations
import hashlib,json,time
from pathlib import Path
import numpy as np
from scripts.causal_delta_bridge.common import public_guard,canonical_sha,array_sha

ROOT=Path(__file__).resolve().parents[2]
STAGE='mamba_query_observability_20261029'
PRIVATE=ROOT/'.cache'/STAGE
PUBLIC=ROOT/'results'/STAGE
REPORT=ROOT/'report'/STAGE
CONFIG=ROOT/'configs/MAMBA_QUERY_OBSERVABILITY_20261029.json'
LOCK=REPORT/'EXPERIMENT_LOCK.json'
BASE='9dddcf66f0b3b4ea4cdc91ac685e20344eed4418'
BRANCH='codex/mamba-query-observability-20261029'
REMOTE='https://github.com/fallenplum/PCSA.git'
OLD_ROOT=ROOT.parent/'_raw_signal_strong_baseline_worktree'
OLD_PRIVATE=OLD_ROOT/'.cache/raw_signal_strong_baseline_v1'
OLD_PUBLIC=OLD_ROOT/'results/raw_signal_strong_baseline_v1'
OLD_REPORT=OLD_ROOT/'report/raw_signal_strong_baseline_v1'
BRIDGE_ROOT=ROOT.parent/'_causal_delta_bridge_20261028_worktree'
BRIDGE_PRIVATE=BRIDGE_ROOT/'.cache/causal_delta_bridge_20261028'
SPLITS=('G1','G2')
ETAS=(0.,.1,1.)
ALPHAS=(.0001,.001,.01,.1,1.,10.,100.,1000.,10000.)

def require(ok,why):
    if not ok:raise RuntimeError(why)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def replace(source,target):
    for i in range(8):
        try:Path(source).replace(target);return
        except PermissionError:
            if i==7:raise
            time.sleep(.25)

def write(path,value,*,exclusive=False):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    require(not exclusive or not p.exists(),'EXCLUSIVE_ARTIFACT_EXISTS')
    tmp=p.with_name(p.name+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
    replace(tmp,p)

def save_npz(path,**arrays):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
    replace(tmp,p)

def load_npz(path,keys=None):
    with np.load(path,allow_pickle=False) as z:
        require(keys is None or set(keys)<=set(z.files),'MISSING_NPZ_FIELDS')
        return {k:z[k].copy() for k in (z.files if keys is None else keys)}

def query_cycles():return np.rint(np.linspace(101.,5000.,128,dtype=np.float64)).astype(np.int64)
def query_indices():return query_cycles()-1

def authenticated(root,item):
    root=Path(root).resolve();p=(root/item['path']).resolve()
    require(p.is_relative_to(root) and sha(p)==item['sha256'],'ARTIFACT_HASH_OR_ROOT_CHANGED')
    return p

def item(path,root=PRIVATE):
    return {'path':Path(path).relative_to(root).as_posix(),'sha256':sha(path)}

COND_ROOT=ROOT.parent/'_condition_generalization_worktree'
COND_PRIVATE=COND_ROOT/'.cache/condition_generalization_20261028'
COND_PUBLIC=COND_ROOT/'results/condition_generalization_20261028'
COND_REPORT=COND_ROOT/'report/condition_generalization_20261028'

REPAIR_ROOT=ROOT.parent/'_train_zero_column_repair_worktree'
REPAIR_PRIVATE=REPAIR_ROOT/'.cache/train_zero_column_repair_v1'
REPAIR_PUBLIC=REPAIR_ROOT/'results/train_zero_column_repair_v1'
REPAIR_REPORT=REPAIR_ROOT/'report/train_zero_column_repair_v1'

KERNEL_ROOT=ROOT.parent/'_regularized_nonlinear_matr_worktree'
KERNEL_PRIVATE=KERNEL_ROOT/'.cache/regularized_nonlinear_matr_v1'
KERNEL_PUBLIC=KERNEL_ROOT/'results/regularized_nonlinear_matr_v1'
KERNEL_REPORT=KERNEL_ROOT/'report/regularized_nonlinear_matr_v1'
PRIOR_ART=ROOT/'report/mamba_prior_art'
SEEDS=(42,3407)
P1_ARMS=('QSR_FULL_A','QSR_PROJECTED_A','QSR_BYPASS_A')
P2_ARMS=('QSR_FULL_B','QSR_PROJECTED_B','QSR_BYPASS_B')
ARMS=P1_ARMS+P2_ARMS
V1_ROOT=ROOT.parent/'_battery_mamba_prefix_future_worktree'
V1_PRIVATE=V1_ROOT/'.cache/battery_mamba_prefix_future_v1'
V1_PUBLIC=V1_ROOT/'results/battery_mamba_prefix_future_v1'
V1_REPORT=V1_ROOT/'report/battery_mamba_prefix_future_v1'
V1_LOCK=V1_REPORT/'RESEARCH_LOCK.json'

V2_ROOT=ROOT.parent/'_mamba_flow_v2_worktree'
V2_PRIVATE=V2_ROOT/'.cache/mamba_flow_v2'
V2_PUBLIC=V2_ROOT/'results/mamba_flow_v2'
V2_REPORT=V2_ROOT/'report/mamba_flow_v2'
V2_LOCK=V2_REPORT/'EXECUTION_LOCK.json'

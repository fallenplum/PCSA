"""Small residual mechanism controls. No training or file writes on import."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from frozen_wave_core import SmallModel

ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/'wave_gain_20261016_171722Z'
ARMS=('A_stats_residual','B_stats_real_wave','C_stats_permuted_wave')

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,value):
    p=ROOT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8',newline='\n') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')
def ids_hash(names):return hashlib.sha256(json.dumps(sorted(names)).encode()).hexdigest()
def net(arm):return SmallModel('stats_mlp' if arm==ARMS[0] else 'stats_wave')
def metric(y,logp):
    p=np.exp(np.clip(logp,-10,20));e=np.abs(p-y)
    return {'mape_percent':float(100*np.mean(e/y)),'mae_cycles':float(e.mean()),
            'rmse_cycles':float(np.sqrt(np.mean((p-y)**2))),'risk20':float(np.mean(e/y>.2))}
def permutation(cells,roles,source,master_seed=20261016):
    """Label-free uniform rejection sampling of a derangement in each role."""
    cells=list(cells);lookup={n:i for i,n in enumerate(cells)}
    if len(lookup)!=len(cells):raise ValueError('Duplicate cell identity')
    donor=np.full(len(cells),-1,dtype=int);audit=[];seen=set()
    for role,names in sorted(roles.items()):
        names=sorted(names);n=len(names)
        if n<2:raise ValueError('Derangement requires at least two cells per role')
        if seen.intersection(names):raise ValueError('Role overlap')
        seen.update(names)
        if not set(names)<=set(cells):raise ValueError('Unknown cell')
        seed=int.from_bytes(hashlib.sha256(f'{master_seed}|{source}|{role}'.encode()).digest()[:8],'little')
        rng=np.random.default_rng(seed);attempts=0;first_fixed=None
        while True:
            p=rng.permutation(n);attempts+=1;fixed=int(np.sum(p==np.arange(n)))
            if first_fixed is None:first_fixed=fixed
            if fixed==0:break
            if attempts>10000:raise RuntimeError('Derangement generation limit')
        for i,j in enumerate(p):donor[lookup[names[i]]]=lookup[names[j]]
        audit.append({'source':source,'role':role,'n':n,'seed':seed,'attempts':attempts,
                      'first_unrestricted_fixed_points':first_fixed,'final_fixed_points':0,
                      'unrestricted_whole_identity_probability':math.exp(-math.lgamma(n+1)),
                      'unrestricted_expected_fixed_points':1,
                      'mapping':[{'recipient':names[i],'donor':names[j]} for i,j in enumerate(p)]})
    if set(cells)!=seen or np.any(donor<0):raise ValueError('Roles do not partition cohort')
    if len(set(donor))!=len(cells) or np.any(donor==np.arange(len(cells))):raise ValueError('Invalid derangement')
    return donor,audit
def assemble_oof(train_cells,fold_metadata,fold_predictions):
    lookup={n:i for i,n in enumerate(train_cells)};out=np.full(len(train_cells),np.nan);seen=set()
    for row,p in zip(fold_metadata,fold_predictions):
        names=row['held_cells']
        if seen.intersection(names) or not set(names)<=set(train_cells):raise ValueError('Invalid held cells')
        p=np.asarray(p,dtype=float)
        if p.shape!=(len(names),) or not np.isfinite(p).all():raise ValueError('Invalid OOF predictions')
        out[[lookup[n] for n in names]]=p;seen.update(names)
    if seen!=set(train_cells) or not np.isfinite(out).all():raise ValueError('Incomplete OOF')
    return out
def residual_target(logy_fit,oof):
    r=np.asarray(logy_fit)-np.asarray(oof)
    if r.ndim!=1 or not np.isfinite(r).all():raise ValueError('Bad target')
    mu=float(r.mean());std=max(float(r.std()),1e-6)
    return (r-mu)/std,mu,std

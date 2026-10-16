"""N46 fixed-task IO, paired controls and real-SOH evaluation. No outer evaluation."""
from __future__ import annotations
import contextlib,csv,hashlib,json,math,os,random,subprocess,sys,time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import _bootstrap
import n35_common as old
from src.models.n46_prefix_response.model import (N46Adapter,N46Config,N46Output,
    deterministic_support_mode,interpolate_at,safe_masked_mse,training_losses,working_covariance)
from src.models.n46_prefix_response.control_heads import GenericCorrection,DirectResponseCorrection
from src.models.n46_prefix_response.time_fe_baseline import AnchoredTimeFE
OUT=ROOT/'results/n46'; REPORT=ROOT/'report/n46'; LOCK=ROOT/'configs/N46_E02_EXECUTION_LOCK.json'
DESIGN=ROOT/'experiment_packages/n46_v0_1/N46_DESIGN_v0.1.json'
STATE=ROOT/'.cache/n46'; SEGMENTS=[('full',100,5000),('101_200',100,200),('201_500',200,500),('501_1000',500,1000),('1001_plus',1000,5000)]
sha=old.sha; jwrite=old.jwrite; cwrite=old.cwrite; thash=old.thash; taskname=old.taskname
TASK_CACHE={}

def seed(s):
    old.seed(s);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False

def contract():return json.loads(DESIGN.read_text(encoding='utf-8'))

def load_task(task):
    key=taskname(task)
    if key not in TASK_CACHE:
        TASK_CACHE.clear();old.n14.DATA_CACHE.clear()
        choices=[Path(os.environ['PCSA_N46_CORPUS_CACHE'])] if os.environ.get('PCSA_N46_CORPUS_CACHE') else []
        choices += [ROOT/'cache/fold_corpora',ROOT.parent/'_n40_prefix_adaptive_refinement_worktree/cache/fold_corpora']
        cache=next((p for p in choices if (p/f"{task['outer_fold']}.npz").is_file()),None)
        if cache is None:raise FileNotFoundError('N46 requires existing fold corpus; no automatic rematerialization')
        previous=old.n14.ROOT
        try:
            old.n14.ROOT=cache.parent.parent
            data,tr,va,inner,path=old.n14.load_task(task)
        finally:old.n14.ROOT=previous
        audit=old.n32.split_audit(task,data,tr,va,inner)
        stats=old.n1.fit_stats(data,tr)
        sets={role:TensorSplit(data,idx,stats) for role,idx in [('train',tr),('val',va),('inner',inner)]}
        TASK_CACHE[key]=(sets,audit,path,stats)
    return TASK_CACHE[key]

class TensorSplit:
    """Cache the unchanged N32 rows once; labels never passed to model.forward."""
    def __init__(self,data,indices,stats):
        ds=old.n32.N32Dataset(data,indices,stats,'N1A-V4_SOH_RAW')
        rows=[ds[i] for i in range(len(ds))]
        self.ids=[r['battery_id'] for r in rows];self.domains=[r['dataset'] for r in rows]
        names=['curves','physical','cycle_mask','target','target_mask','soh_prefix','source_index']
        self.tensors={k:torch.stack([r[k] for r in rows]) for k in names}
        self.tensors['observed']=torch.isfinite(self.tensors['soh_prefix'])&self.tensors['cycle_mask']
        assert bool((self.tensors['physical'][:,:,1:]==0).all())
        assert bool(self.tensors['cycle_mask'][:,99].all())
        self.scaler=stats
    def __len__(self):return len(self.ids)
    def to(self,device):
        self.tensors={k:v.to(device) for k,v in self.tensors.items()};return self
    def batch(self,indices):
        ix=indices.to(self.tensors['curves'].device)
        return {k:v[ix] for k,v in self.tensors.items()}

class ControlArm(nn.Module):
    """Exactly the same three base passes, with zero or one real control head."""
    prefix_summary=N46Adapter.prefix_summary
    def __init__(self,base,variant,head_seed):
        super().__init__();self.base=base;self.cfg=N46Config();self.variant=variant
        devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(head_seed)
            self.head=GenericCorrection() if variant=='C_POOL' else DirectResponseCorrection() if variant=='C_RESP' else None
    def forward(self,curves,physical,cycle_mask,encoded_soh_prefix,soh_observed_mask=None):
        observed=torch.isfinite(encoded_soh_prefix)&cycle_mask.bool()
        if soh_observed_mask is not None:observed &= soh_observed_mask.bool()
        if not bool(observed[:,99].all()):raise ValueError('Missing observed SOH100')
        p={100:self.prefix_summary(curves,physical,cycle_mask,encoded_soh_prefix,observed,100)}
        for k in self.cfg.support_cutoffs:
            with deterministic_support_mode(self.base),torch.autocast(curves.device.type,enabled=False):
                p[k]=self.prefix_summary(curves.float(),physical.float(),cycle_mask,encoded_soh_prefix,observed,k)
        means=[];labels=[];valid=[]
        for k in self.cfg.support_cutoffs:
            ix=torch.tensor([k+h-1 for h in self.cfg.support_offsets],device=curves.device)
            mask=observed[:,ix]&p[k].anchor_valid[:,None]
            means.append(interpolate_at(p[k].mean_queries,p[k].grid,ix.float()))
            labels.append(torch.where(mask,encoded_soh_prefix[:,ix],0.).float());valid.append(mask)
        mu=torch.cat(means,1);y=torch.cat(labels,1);mask=torch.cat(valid,1)
        response=torch.where(mask,y-mu.detach(),0.);main=p[100]
        with torch.autocast(curves.device.type,enabled=False):
            if self.variant=='C_POOL':correction=self.head(main.pooled.float(),main.anchor)
            elif self.variant=='C_RESP':correction=self.head(main.pooled.float(),main.anchor,response,mask)
            else:correction=torch.zeros_like(main.mean_queries)
        adapted=main.mean_queries.detach()+correction if self.head is not None else main.mean_queries
        diag={'pooled_100':main.pooled.detach(),'anchor_100':main.anchor.detach(),'query_correction':correction,
              'valid_support_count':mask.sum(1),'gamma':torch.tanh(self.head.gamma_raw) if self.head is not None else correction.new_zeros(())}
        return N46Output(main.mean_queries,adapted,main.grid,mu,y,mask,response,diag)

class SOHMLP(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(100,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,128))
    def forward(self,physical,encoded_soh_prefix):
        return encoded_soh_prefix[:,99,None]+self.net(physical[:,:,0])

def build(variant,s,device):
    seed(s)
    if variant=='SOH_MLP':return SOHMLP().to(device)
    if variant.startswith('FE_R'):
        rank,ridge=variant.removeprefix('FE_R').split('_L')
        return AnchoredTimeFE(int(rank),float(ridge)).to(device)
    base=old.n7.build_base(device)
    if variant.startswith('P_'):
        cfg=N46Config(covariance_beta=0. if variant=='P_IID' else 1.)
        model=N46Adapter(base,cfg,mode='isotropic' if variant=='P_ISO' else 'gls',
                         head_seed=460000+s,shuffle_response=variant=='P_SHUFFLE')
    else:model=ControlArm(base,variant,460000+s)
    return model.to(device)

def forward(model,variant,b):
    if variant=='SOH_MLP':
        q=model(b['physical'],b['soh_prefix']);return {'queries':q,'mean':q,'output':None,'prefix_loss':q.new_zeros(())}
    if variant.startswith('FE_'):
        out=model(b['soh_prefix'],b['observed'])
        aux=safe_masked_mse(out['mean_prefix'],b['soh_prefix'],out['prefix_mask'])
        return {'queries':out['adapted_queries'],'mean':out['mean_queries'],'output':out,'prefix_loss':aux}
    out=model(b['curves'],b['physical'],b['cycle_mask'],b['soh_prefix'],b['observed'])
    return {'queries':out.adapted_queries,'mean':out.mean_queries,'output':out,
            'prefix_loss':safe_masked_mse(out.support_mean,out.support_labels,out.support_mask)}

def query_grid(device):return torch.linspace(100.,4999.,128,device=device,dtype=torch.float32)

def metric_rows(q,target,mask,ids,domains):
    # Float query positions and original linear interpolation, never EOL-scaled.
    full=old.n1a.interpolate_queries(q.float(),query_grid(q.device),5000).cpu().numpy()
    target=target.cpu().numpy();mask=mask.cpu().numpy().astype(bool).copy();mask[:,:100]=False
    real=target*.2+.8;err=(full-target)*.2;rows=[]
    for i,bid in enumerate(ids):
        for name,a,z in SEGMENTS:
            valid=mask[i,a:z]&(real[i,a:z]>.01);n=int(valid.sum())
            e=err[i,a:z][valid];y=real[i,a:z][valid]
            rows.append({'battery_id':bid,'dataset':domains[i],'segment':name,'valid_points':n,
                'mape_percent':float(np.mean(np.abs(e)/y)*100) if n else None,
                'mae':float(np.mean(np.abs(e))) if n else None,'rmse':float(np.sqrt(np.mean(e*e))) if n else None,
                'signed_bias_soh':float(np.mean(e)) if n else None})
    return rows

def summarize(rows,segment='full'):
    r=[x for x in rows if x['segment']==segment and x['valid_points']>0]
    if not r:return {'dataset_macro_mape_percent':None,'battery_count':0,'valid_points':0}
    domains=sorted({x['dataset'] for x in r})
    return {'dataset_macro_mape_percent':float(np.mean([np.mean([x['mape_percent'] for x in r if x['dataset']==d]) for d in domains])),
            'battery_micro_mape_percent':float(np.mean([x['mape_percent'] for x in r])),
            'battery_count':len(r),'dataset_count':len(domains),'valid_points':sum(x['valid_points'] for x in r),
            **{key:float(np.mean([x[key] for x in r])) for key in ['mae','rmse','signed_bias_soh']}}

def diagnostics(out,b,ids,domains,variant):
    if out is None or isinstance(out,dict):return []
    d=out.diagnostics;r=out.response.detach().float();mask=out.support_mask
    corr=d['query_correction'].detach().float();rows=[]
    if 'gram' in d:
        gram=d['gram'].detach().float();eig=torch.linalg.eigvalsh(gram)
        sing=torch.linalg.svdvals(d['whitened_basis'].detach().float())
        vv=mask.float();rho=working_covariance(N46Config(covariance_beta=0. if variant=='P_IID' else 1.)).to(r.device)
        principal=rho[None]*vv[:,:,None]*vv[:,None,:]+torch.diag_embed(1-vv)
        chol=torch.linalg.cholesky(principal);n=vv.sum(1).clamp_min(1.)
        used=d['response_used'].detach().float()
        rw=torch.linalg.solve_triangular(chol,used[:,:,None],upper=False).squeeze(-1)/n.sqrt()[:,None]
        fitted=torch.einsum('bnr,br->bn',d['whitened_basis'].detach().float(),d['coefficients'].detach().float())
    for i,bid in enumerate(ids):
        v=r[i][mask[i]];before=(out.support_labels[i]-out.support_mean[i]).detach()
        row={'battery_id':bid,'dataset':domains[i],'support_count':int(mask[i].sum()),'gamma':float(d['gamma']),
            'response_mean':float(v.mean()) if len(v) else None,'response_rms':float(v.square().mean().sqrt()) if len(v) else None,
            'correction_rms_encoded':float(corr[i].square().mean().sqrt()),'correction_abs_max_encoded':float(corr[i].abs().max()),
            'base_support_mse_encoded':float(before[mask[i]].square().mean()) if len(v) else None}
        if 'gram' in d:
            coeff=d['coefficients'][i].detach();row.update({'coeff_norm':float(coeff.norm()),'effective_df':float(d['effective_df'][i]),
                'gram_min_eigenvalue':float(eig[i,0]),'gram_max_eigenvalue':float(eig[i,-1]),
                'regularized_gram_condition':float((eig[i,-1]+.1)/(eig[i,0]+.1)),
                'support_response_whitened_mse_before':float(rw[i].square().sum()),
                'support_response_whitened_mse_after_fit':float((rw[i]-fitted[i]).square().sum()),
                'support_response_whitened_mse_after_deployed_gamma':float((rw[i]-d['gamma']*fitted[i]).square().sum()),
                'singular_values':json.dumps(sing[i].cpu().tolist()),'numerical_rank_relative_1e6':int((sing[i]>sing[i,0]*1e-6).sum())})
        rows.append(row)
    return rows

@torch.no_grad()
def evaluate(model,variant,split,collect=False):
    model.eval();rows=[];diag=[];base_rows=[];qall=[]
    for start in range(0,len(split),32):
        ix=torch.arange(start,min(start+32,len(split)));b=split.batch(ix)
        result=forward(model,variant,b);q=result['queries'].float()
        assert bool(torch.isfinite(q).all())
        ids=split.ids[start:start+len(ix)];domains=split.domains[start:start+len(ix)]
        rows.extend(metric_rows(q,b['target'],b['target_mask'],ids,domains))
        if collect:
            diag.extend(diagnostics(result['output'],b,ids,domains,variant));qall.append(q.cpu())
            base_rows.extend(metric_rows(result['mean'].float(),b['target'],b['target_mask'],ids,domains))
    return rows,summarize(rows),diag,base_rows,torch.cat(qall) if collect else None

def lock_check():
    lock=json.loads(LOCK.read_text(encoding='utf-8'))
    for path,h in lock['source_sha256'].items():assert sha(ROOT/path)==h,('LOCKED_SOURCE_CHANGED',path)
    receipt=json.loads((REPORT/'EXECUTION_E02_REMOTE_RECEIPT.json').read_text(encoding='utf-8'))
    assert receipt['lock_sha256']==sha(LOCK) and receipt['remote_verified'] is True
    return lock

def accepted_run_lock(lock,run_lock_sha,variant):
    if run_lock_sha==sha(LOCK):return True
    accepted=lock.get('accepted_prior_locks',{}).get(run_lock_sha)
    if not accepted or variant not in accepted['allowed_variants']:return False
    assert sha(ROOT/accepted['path'])==run_lock_sha,'PRIOR_LOCK_CHANGED'
    return True

def verify_task_lock(task,sets,audit,corpus,stats,lock):
    registered=lock['source_contracts'][taskname(task)]
    assert sha(corpus)==registered['corpus_sha256'],'LOCKED_CORPUS_CHANGED'
    assert audit==registered['split_audit'],'LOCKED_SPLIT_CHANGED'
    digest=hashlib.sha256(b''.join(v.tobytes() for _,v in sorted(stats.items()))).hexdigest()
    assert digest==registered['stats_sha256'],'LOCKED_SCALER_CHANGED'
    for role in ('train','val','inner'):
        ids=sorted(sets[role].ids)
        assert ids==registered['roles'][role]['ids'],('LOCKED_BATTERY_IDS_CHANGED',role)

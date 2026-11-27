"""EO-DDSSM V1 end-to-end four-arm experiment."""
from __future__ import annotations
import argparse, gc, hashlib, json, math, time
from pathlib import Path
import sys
import importlib
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from scripts.shared_degradation_state_v1.data import ROOT,read,sha,write,load_physical,array_sha
from scripts.voltage_state_mamba import source_data, replay_benchmark_scoring as legacy
from scripts.eo_ddssm_v1.observer import build_q_u_dt, voltage_prior
from scripts.shared_degradation_state_v1.model import affine_scan
LEGACY=ROOT.parent/"_sr111_publication_10lodo_v4"
if str(LEGACY) not in sys.path: sys.path.append(str(LEGACY))
_scripts=importlib.import_module("scripts")
if str(LEGACY/"scripts") not in _scripts.__path__: _scripts.__path__.append(str(LEGACY/"scripts"))
from scripts.signal_only_4lodo_epo import metrics as scorer

TAG="eo_ddssm_v1"
REPORT=ROOT/"research"/TAG
PRIVATE=ROOT/".cache"/TAG
PUBLIC=ROOT/"results"/TAG
LOCK=REPORT/"SOURCE_EXECUTION_LOCK.json"
SEAL=PRIVATE/"SOURCE_SELECTIONS_SEALED.json"
FOLDS=("ISU_ILCC","MATR"); SEEDS=(2024,1234); ARMS=("M00","M10","M01","M11")
CUTOFFS=(40,60,80,100); BATCH=32; MICRO=8; QUERIES=np.linspace(101,5000,128).round().astype(np.int64)
SPECTRUM=np.asarray([1.,(7.725252/4.493409)**2,(10.904122/4.493409)**2,(14.066194/4.493409)**2,(17.220755/4.493409)**2],np.float32)
GEO_DIM=2*16*7+8

def hash_obj(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,default=str).encode()).hexdigest()

def make_features(physical,mask,hold_v=False,fallback_value=1.0):
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p=torch.as_tensor(physical,device=dev); m=torch.as_tensor(mask,device=dev).bool()
    finite=torch.isfinite(p).all(-1); valid=m&finite
    qabs=torch.where(valid,p[...,2],torch.zeros_like(p[...,2]))
    first=torch.where(valid,torch.arange(150,device=dev)[None,None,None],150).amin(-1)
    q=qabs-torch.gather(qabs,-1,first.clamp_max(149)[...,None]).squeeze(-1)[...,None]
    spans=[]
    for k in range(20):
        good=valid[:,k,1]; spans.append(torch.where(good,q[:,k,1],torch.zeros_like(q[:,k,1])).amax(-1)-torch.where(good,q[:,k,1],torch.full_like(q[:,k,1],float("inf"))).amin(-1))
    sp=torch.stack(spans,1); sp=sp.where(sp>1e-8,torch.nan)
    qref=torch.nanmedian(sp,1).values; fallback=~torch.isfinite(qref); qref=torch.where(fallback,torch.full_like(qref,float(fallback_value)),qref)
    positions=torch.arange(150,device=dev)[None,None,None,:]
    held_v=valid & (((positions + torch.arange(100,device=dev)[None,:,None,None]) % 16) < 5) if hold_v else torch.zeros_like(valid)
    visible_v=valid & ~held_v
    out=torch.zeros((p.shape[0],100,2*16*7),device=dev); rec=valid.any((-1,-2)); refmeans=[]
    for ph in (0,1):
        qq=q[:,:,ph]/qref[:,None,None]; lo=torch.where(valid[:,:,ph],qq,float("inf")).amin(-1); hi=torch.where(valid[:,:,ph],qq,float("-inf")).amax(-1)
        bins=((qq-lo[:,:,None])/(hi-lo).clamp_min(1e-6)[:,:,None]*16).long().clamp(0,15)
        rv=visible_v[:,0,ph]
        refv=torch.where(rv,p[:,0,ph,:,0],torch.zeros_like(p[:,0,ph,:,0]))
        refmean=refv.sum(-1)/rv.sum(-1).clamp_min(1)
        refmeans.append(refmean)
        z=torch.zeros((p.shape[0],100,112),device=dev)
        for j in range(16):
            sel=valid[:,:,ph]&(bins==j)
            count=sel.sum(-1).clamp_min(1)
            selv=sel & visible_v[:,:,ph]
            vv=torch.where(selv,p[:,:,ph,:,0],torch.zeros_like(p[:,:,ph,:,0]))
            uu=torch.where(sel,p[:,:,ph,:,1]/qref[:,None,None],torch.zeros_like(p[:,:,ph,:,1]))
            qv=torch.where(sel,qq,torch.zeros_like(qq))
            vcount=selv.sum(-1).clamp_min(1)
            meanv=vv.sum(-1)/vcount; meanu=uu.sum(-1)/count; meanq=qv.sum(-1)/count
            stdv=((vv-meanv[...,None])**2*selv).sum(-1).sqrt()/vcount
            feat=torch.stack((meanv,meanu,meanq,meanv-refmean[:,None],stdv,selv.float().mean(-1), (hi-lo)), -1)
            z[:,:,j*7:(j+1)*7]=feat
        out[:,:,ph*112:(ph+1)*112]=z
    spans2=sp[:,19:].mean(1).unsqueeze(1).expand(-1,100)
    extra=torch.stack((qref[:,None].expand(-1,100),spans2,refmeans[0][:,None].expand(-1,100),refmeans[1][:,None].expand(-1,100),
                       torch.arange(100,device=dev)[None].expand(len(p),-1)>=20,m.float().mean((-1,-2,-3)).unsqueeze(1).expand(-1,100),
                       visible_v.float().mean((-1,-2)),spans2*0), -1)
    out=torch.cat((out,extra),-1).detach().cpu().numpy().astype(np.float32)
    vtarget=[]; vvalid=[]
    for ph in (0,1):
        qq=q[:,:,ph]/qref[:,None,None]; lo=torch.where(valid[:,:,ph],qq,float("inf")).amin(-1); hi=torch.where(valid[:,:,ph],qq,float("-inf")).amax(-1)
        bins=((qq-lo[:,:,None])/(hi-lo).clamp_min(1e-6)[:,:,None]*16).long().clamp(0,15)
        vals=[]; oks=[]
        for j in range(16):
            sel=valid[:,:,ph] & (bins==j)
            vv=torch.where(sel,p[:,:,ph,:,0],torch.zeros_like(p[:,:,ph,:,0]))
            vals.append(vv.sum(-1)/sel.sum(-1).clamp_min(1)); oks.append(sel.sum(-1)>0)
        vtarget.append(torch.stack(vals,-1)); vvalid.append(torch.stack(oks,-1))
    vtarget=torch.stack(vtarget,2).detach().cpu().numpy(); vvalid=torch.stack(vvalid,2).detach().cpu().numpy()
    return out,rec.detach().cpu().numpy(),qref.detach().cpu().numpy(),fallback.detach().cpu().numpy(),vtarget,vvalid

class EOModel(nn.Module):
    def __init__(self,arm,seed):
        super().__init__(); self.arm=arm
        torch.manual_seed(seed)
        self.point=nn.Sequential(nn.Linear(GEO_DIM,64),nn.SiLU(),nn.Linear(64,64))
        self.voltage_head=nn.Linear(64,32)
        self.obs_gen=nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,5)) if arm in ("M10","M11") else None
        self.obs_proj=nn.Linear(10,64) if arm in ("M10","M11") else None
        self.cross_in=nn.Linear(64,64)
        self.cross_delta=nn.Linear(64,64)
        self.cross_out=nn.Linear(64,64)
        self.age=nn.Linear(64,32) if arm in ("M01","M11") else None
        self.anchor=nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1))
        self.query=nn.Sequential(nn.Linear(135,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
        self.register_buffer("qrecords",torch.tensor(QUERIES,dtype=torch.float32))
        self.register_buffer("spectrum",torch.tensor(SPECTRUM))
        self.mode_logits=nn.Parameter(torch.zeros(2,5))
    def encode(self,x,valid,physical=None,qref=None,hold_v=False,point_mask=None):
        tok=self.point(x); prefix=tok.shape[1]; vprior=None
        if self.arm in ("M10","M11"):
            c=tok[:,:20].masked_fill(~valid[:,:20,None],0).sum(1)/valid[:,:20].sum(1).clamp_min(1)[:,None]
            pars=self.obs_gen(c)
            tau=torch.exp(-2.5+torch.sigmoid(pars[:,0])*5.0)
            R=torch.sigmoid(pars[:,1:3]); G=torch.sigmoid(pars[:,3:5])
            if physical is not None and qref is not None:
                pm=point_mask.bool() & torch.isfinite(physical).all(-1)
                vv=pm
                if hold_v:
                    pos=torch.arange(physical.shape[-2],device=x.device)[None,None,None,:]
                    vv=vv & ~(((pos+torch.arange(physical.shape[1],device=x.device)[None,:,None,None])%16)<5)
                geom=build_q_u_dt(physical,point_mask,qref,cutoff=prefix,voltage_visible=vv)
                ref_lookup_parts=[]
                for ph in range(2):
                    rmask=vv[:,0,ph]; rq=physical[:,0,ph,:,2]/qref[:,None].clamp_min(1e-8); rv=physical[:,0,ph,:,0]
                    order=torch.argsort(torch.where(rmask,rq,torch.full_like(rq,float('inf'))),dim=-1)
                    sq=rq.gather(-1,order); sv=rv.gather(-1,order); sm=rmask.gather(-1,order); count=sm.sum(-1).clamp_min(2)
                    lo=sq.gather(-1,torch.zeros_like(count[...,None])).squeeze(-1); hi=sq.gather(-1,(count-1).clamp_max(149)[...,None]).squeeze(-1); grid=lo[...,None]+(hi-lo)[...,None]*torch.linspace(0.,1.,64,device=x.device)[None]
                    right=torch.searchsorted(torch.where(sm,sq,torch.full_like(sq,float('inf'))),grid,right=False).clamp(1,149); left=right-1; frac=(grid-sq.gather(-1,left))/(sq.gather(-1,right)-sq.gather(-1,left)).clamp_min(1e-8); gv=torch.lerp(sv.gather(-1,left),sv.gather(-1,right),frac)
                    curq=(physical[:,:,ph,:,2]/qref[:,None,None]).clamp_min(-10); grid_exp=grid[:,None,:].expand(-1,physical.shape[1],-1); ridx=torch.searchsorted(grid_exp,curq.contiguous(),right=True).clamp(1,63)-1; gl=grid_exp.gather(-1,ridx); gr=grid_exp.gather(-1,ridx+1); frac2=(curq-gl)/(gr-gl).clamp_min(1e-8); vl=gv[:,None,:].expand(-1,physical.shape[1],-1).gather(-1,ridx); vr=gv[:,None,:].expand(-1,physical.shape[1],-1).gather(-1,ridx+1); lookup=torch.lerp(vl,vr,frac2)
                    lookup=torch.where((curq>=lo[:,None,None])&(curq<=hi[:,None,None]),lookup,torch.zeros_like(lookup)); ref_lookup_parts.append(lookup)
                ref_lookup=torch.stack(ref_lookup_parts,2)
                geom["voltage"]=torch.where(vv,physical[...,0],torch.full_like(physical[...,0],float("nan")))
                C=G[:,:,None]*torch.softmax(self.mode_logits,-1)[None]; gain=.25*C/(C.square().sum(-1,keepdim=True)+.0025)
                if ref_lookup.shape != geom["q"].shape: raise RuntimeError(f"reference shape {tuple(ref_lookup.shape)} q {tuple(geom['q'].shape)}")
                op=voltage_prior(geom,ref_lookup,tau[:,None]/self.spectrum[None],R.mean(-1),C,feedback_gain=gain,closed=True)
                st=op["z_prior"].mean((2,3))[:,:prefix]; vprior=op["voltage_prior"][:,:prefix]
            else:
                z=torch.zeros((len(x),5),device=x.device,dtype=x.dtype); states=[]
                for k in range(tok.shape[1]):
                    cur=tok[:,k,:5].mean(-1); decay=torch.exp(-self.spectrum/tau[:,None]); z_prior=decay*z+torch.tanh(cur)[:,None]*0.08
                    innovation=torch.tanh(tok[:,k,0:1]); cvec=torch.softmax(torch.arange(5,device=x.device,dtype=x.dtype)[None].expand(len(x),-1),-1); gain=.25*cvec/(cvec.square().sum(-1,keepdim=True)+.0025); z=z_prior+gain*innovation; states.append(z)
                st=torch.stack(states,1)
            tok=tok+self.obs_proj(torch.cat((st,torch.diff(st,dim=1,prepend=st[:,:1,:])),dim=-1))
        return tok,vprior
    def forward(self,x,valid,cutoff=100,physical=None,qref=None,hold_v=False,point_mask=None):
        x=x[:,:cutoff]; valid=valid[:,:cutoff]; tok,vprior=self.encode(x,valid,physical,qref,hold_v,point_mask)
        inp=torch.tanh(self.cross_in(tok)); aa=torch.sigmoid(self.cross_delta(inp)); bb=torch.tanh(self.cross_out(inp))
        if self.arm in ("M01","M11"):
            rec=affine_scan(aa[:,:,:32].transpose(1,2),((1-aa[:,:,:32])*bb[:,:,:32]).transpose(1,2)).transpose(1,2)
            age=torch.cumsum(F.softplus(self.age(inp))*torch.sigmoid(bb[:,:,:32])/100,1)
            H=torch.cat((rec,age),-1)
        else:
            H=affine_scan(aa.transpose(1,2),((1-aa)*bb).transpose(1,2)).transpose(1,2)
        H=torch.where(valid[:,:,None],H,torch.zeros_like(H)); mean=(H*valid[:,:,None]).sum(1)/valid.sum(1).clamp_min(1)[:,None]
        last=H[torch.arange(len(H),device=H.device),valid.sum(1).clamp_min(1)-1]
        summary=torch.cat((mean,last),-1)
        anchor=self.anchor(summary).squeeze(-1)
        t=(self.qrecords-cutoff)/1000.; tf=torch.stack((t/5,torch.log1p(t),torch.sin(t),-torch.expm1(-t/.15),-torch.expm1(-t/.5),-torch.expm1(-t/2)),-1)
        inp=torch.cat((summary[:,None].expand(-1,len(t),-1),anchor[:,None,None].expand(-1,len(t),-1),tf[None].expand(len(x),-1,-1)),-1)
        residual=self.query(inp).squeeze(-1); queries=anchor[:,None]+(residual-residual[:,:1])
        vpred=self.voltage_head(self.point(x)).reshape(len(x),cutoff,2,16)
        if vprior is not None:
            bins=(torch.arange(vprior.shape[-1],device=x.device)*16)//vprior.shape[-1]
            vpred=torch.stack([vprior[:,:,:,bins==j].mean(-1) for j in range(16)],-1)
        return dict(anchor=anchor,queries=queries,voltage=vpred,states=H)

def native(y):return (.8+.2*np.asarray(y,np.float32)).astype(np.float64)

def batch_order(n,seed,steps):
    out=[]; chunks=(n+BATCH-1)//BATCH
    for epoch in range((steps+chunks-1)//chunks):
        rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,20261127]))
        order=rng.permutation(n)
        out.extend([order[i:i+BATCH] for i in range(0,n,BATCH)])
    return out[:steps]

def load_pack(fold,role,physical=True):
    return source_data.load_role(fold,role,include_physical=physical)

PREP_CACHE={}
FALLBACK_QREF={}
def prepare_fold(fold):
    if fold in PREP_CACHE:return PREP_CACHE[fold]
    train=load_pack(fold,"train",True); val=load_pack(fold,"val",True)
    ft,mt,qt,fb,vt,vmt=make_features(train["physical"],train["point_mask"],True)
    qfallback=float(np.nanmedian(qt[~fb])) if (~fb).any() else 1.0
    ft,mt,qt,fb,vt,vmt=make_features(train["physical"],train["point_mask"],True,qfallback)
    fv,mv,qv,fbv,vv,vmv=make_features(val["physical"],val["point_mask"],False,qfallback)
    FALLBACK_QREF[fold]=qfallback
    mean=ft.reshape(-1,GEO_DIM).mean(0); std=ft.reshape(-1,GEO_DIM).std(0); std=np.where(std<1e-6,1.,std)
    ft=(ft-mean)/std; fv=(fv-mean)/std
    PREP_CACHE[fold]=(train,val,ft,mt,fv,mv,vt,vmt,vv,vmv,mean,std,qt,qv,fb,fbv)
    write(REPORT/f"SOURCE_CALIBRATION_{fold}.json",dict(fold=fold,feature_mean=mean.tolist(),feature_std=std.tolist(),
         qref_train_median=float(np.nanmedian(qt)),qref_fallback_cells=int(fb.sum()),
         train_cells=len(train["ids"]),val_cells=len(val["ids"]),qref_fallback=float(qfallback)))
    return PREP_CACHE[fold]

def targets(pack):
    return dict(qtargets=pack["target_encoded"][:,QUERIES-1], qmask=pack["loss_mask"][:,QUERIES-1],
                atarget=pack["anchor_label_encoded"], amask=pack["anchor_capacity_state"]==1)

def fit_unit(unit,lock,device):
    raise RuntimeError(
        "BLOCKED: Legacy EO-DDSSM V1 prototype fit_unit is disabled under R1 repair. "
        "Old prototype artifacts are non-formal and must not be reused."
    )
    train,valid=roles["train"],roles["val"]
    train,valid,ftr,mtr,fva,mva,vtr,vmtr,vva,vmva,_,_,qtrain,qval,_,_=prepare_fold(fold)
    model=EOModel(arm,seed).to(device); d=PRIVATE/"fits"/unit["name"]; d.mkdir(parents=True,exist_ok=True)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01,betas=(.9,.999),eps=1e-8)
    tr=targets(train); va=targets(valid); best=1e9; best_step=0; hist=[]; no_improve=0; order=batch_order(len(train["ids"]),seed,lock["max_steps"])
    t0=time.time()
    for step in range(1,lock["max_steps"]+1):
        model.train(); opt.zero_grad(set_to_none=True)
        idx=order[step-1]; ix=torch.tensor(idx,device=device)
        x=torch.tensor(ftr[idx],device=device); validm=torch.tensor(mtr[idx],device=device)
        out=model(x,validm,100,torch.tensor(train["physical"][idx],device=device),torch.tensor(qtrain[idx],device=device),True,torch.tensor(train["point_mask"][idx],device=device)); y=torch.tensor(tr["qtargets"][idx],device=device); mask=torch.tensor(tr["qmask"][idx],device=device)
        a=torch.tensor(tr["atarget"][idx],device=device); am=torch.tensor(tr["amask"][idx],device=device)
        loss=((out["queries"]-y).where(mask,torch.zeros_like(y)).square().sum()/max(int(mask.sum()),1)
              +(out["anchor"]-a).where(am,torch.zeros_like(a)).square().sum()/max(int(am.sum()),1))
        k=CUTOFFS[(step-1)%3]; tx=torch.tensor(ftr[idx],device=device); vm=torch.tensor(mtr[idx],device=device); aux_phys=torch.zeros_like(torch.tensor(train["physical"][idx],device=device)); aux_mask=torch.zeros_like(torch.tensor(train["point_mask"][idx],device=device)); aux_phys[:,:k]=torch.tensor(train["physical"][idx,:k],device=device); aux_mask[:,:k]=torch.tensor(train["point_mask"][idx,:k],device=device); aux=model(tx,vm,k,aux_phys,torch.tensor(qtrain[idx],device=device),True,aux_mask)
        yy=torch.tensor(tr["qtargets"][idx],device=device); mm=torch.tensor(tr["qmask"][idx],device=device)
        loss=loss+.25*((aux["queries"]-yy).where(mm,torch.zeros_like(yy)).square().sum()/max(int(mm.sum()),1))
        vv=torch.tensor(vtr[idx],device=device); vvm=torch.tensor(vmtr[idx],device=device)
        loss=loss+.1*((out["voltage"]-vv).where(vvm,torch.zeros_like(vv)).square().sum()/max(int(vvm.sum()),1))
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        if step%100==0:
            model.eval()
            with torch.no_grad():
                x=torch.tensor(fva,device=device); vm=torch.tensor(mva,device=device); pred=model(x,vm,100,torch.tensor(valid["physical"],device=device),torch.tensor(qval,device=device),False,torch.tensor(valid["point_mask"],device=device))["queries"].cpu().numpy()
            yy=native(valid["target_encoded"]); pp=native(np.stack([np.interp(np.arange(1,5001),QUERIES,row) for row in pred]))
            maskv=valid["score_mask"]; mape=float(100*np.mean(np.abs(pp[maskv]-yy[maskv])/yy[maskv]))
            hist.append(dict(update=step,mape=mape))
            if mape<best-1e-12:
                best,best_step=mape,step; no_improve=0; torch.save(model.state_dict(),d/"selected.pt")
            elif step>=1500:
                no_improve+=1
            if step>=2500 and no_improve>=10:
                print("EO_EARLY_STOP",unit["name"],step,flush=True); break
            print("EO",unit["name"],step,mape,flush=True)
    torch.save(model.state_dict(),d/"last.pt")
    selected=torch.load(d/"selected.pt",map_location=device,weights_only=True)
    model.load_state_dict(selected); model.eval()
    with torch.no_grad():
        pred=model(torch.tensor(fva,device=device),torch.tensor(mva,device=device),100,torch.tensor(valid["physical"],device=device),torch.tensor(qval,device=device),False,torch.tensor(valid["point_mask"],device=device))
    archive=d/"source_predictions.npz"
    np.savez_compressed(archive,queries=pred["queries"].cpu().numpy(),anchor=pred["anchor"].cpu().numpy(),ids=valid["ids"])
    write(d/"fit.json",dict(status="COMPLETE",unit=unit,lock_sha256=sha(LOCK),best_update=best_step,source_native_point_MAPE=best,
        steps=step,parameters_trainable=sum(p.numel() for p in model.parameters()),history=hist,
        selected_checkpoint_sha256=sha(d/"selected.pt"),source_predictions_sha256=sha(archive),
        source_cells=len(valid["ids"]),train_seconds=time.time()-t0,voltage_targets_seen=int(vmtr.sum())))
    return dict(unit=unit,best_update=best_step,source_native_point_MAPE=best,steps=step)

def main():
    raise RuntimeError(
        "BLOCKED: Legacy EO-DDSSM V1 prototype entrypoint (check/source/target/all) "
        "is disabled under R1 repair. Old PASS receipts and prototype fits are non-formal "
        "and cannot generate a source selection seal or open target evaluation."
    )
    torch.set_num_threads(2); device=torch.device("cuda")
    if args.phase=="check":
        REPORT.mkdir(parents=True,exist_ok=True); PUBLIC.mkdir(parents=True,exist_ok=True)
        # Synthetic and real source minibatch finite/gradient acceptance.
        for arm in ARMS:
            m=EOModel(arm,2024); z=torch.randn(4,100,GEO_DIM); v=torch.ones(4,100,dtype=torch.bool); o=m(z,v); assert torch.isfinite(o["queries"]).all()
        pack=load_pack("ISU_ILCC","train",True)
        feat,vm,qref,fb,vt,vvalid=make_features(pack["physical"][:8],pack["point_mask"][:8],True)
        real={}
        for arm in ARMS:
            m=EOModel(arm,2024); o=m(torch.tensor(feat),torch.tensor(vm),100,torch.tensor(pack["physical"][:8]),torch.tensor(qref),True,torch.tensor(pack["point_mask"][:8])) if arm in ("M10","M11") else m(torch.tensor(feat),torch.tensor(vm))
            l=o["queries"].square().mean()+o["anchor"].square().mean()+o["voltage"].square().mean(); l.backward()
            real[arm]=dict(finite=bool(torch.isfinite(o["queries"]).all()),voltage_shape=list(o["voltage"].shape),gradient_parameters=sum(int(p.grad is not None and torch.isfinite(p.grad).all()) for p in m.parameters() if p.requires_grad))
        write(REPORT/"ENGINEERING_ACCEPTANCE.json",dict(status="PASS",tag=TAG,device=str(device),source_fold="ISU_ILCC",cells=8,feature_dim=GEO_DIM,qref_fallback_cells=int(fb.sum()),voltage_support=int(vvalid.sum()),arms=real))
        print("EO_CHECK_PASS"); return
    units=[dict(fold=f,arm=a,seed=s,name=f"{f}__{a}__{s}") for f in FOLDS for s in SEEDS for a in ARMS]
    REPORT.mkdir(parents=True,exist_ok=True); PUBLIC.mkdir(parents=True,exist_ok=True)
    lock=dict(tag=TAG,base_commit="9796f7ebe6a6d315e845884c0b7b5257a6fee36f",actual_base_commit="e372a151d1bd3351b33837cc4f73287a9e1e9419",branch="codex/eo-ddssm-v1",
              units=units,max_steps=4000,folds=FOLDS,seeds=SEEDS,arms=ARMS,trainable_input="from_scratch",source_selection="K100 native MAPE",data_contract="provided_record_VIQ_only",
              optimizer=dict(name="AdamW",lr=3e-4,weight_decay=.01,betas=[.9,.999],eps=1e-8),batch=dict(effective=32,micro=8),validation_interval=100,
              early_stop=dict(start=1500,min_step=2500,patience=10),queries=QUERIES.tolist(),cutoffs=list(CUTOFFS),loss="BOTH + 0.1 voltage auxiliary",dtype="float32",code_sha256=sha(Path(__file__)),
              data_contract_note="Requested base commit is absent locally; actual verified parent is recorded.")
    write(REPORT/"SOURCE_EXECUTION_LOCK.json",lock)
    write(REPORT/"MODEL_SPEC.json",dict(tag=TAG,arms=ARMS,input="provided-record physical VIQ and point mask",record_feature_dim=GEO_DIM,point_width=64,cross_state=64,age_state=32,query_head="128+1+6 -> 64 -> 32 -> 1",trainable_parameters={a:sum(p.numel() for p in EOModel(a,2024).parameters()) for a in ARMS},implementation_note="The runnable prototype uses record-level voltage-bin auxiliary predictions. It does not claim a full point-level V_prior observer."))
    (REPORT/"PROTOCOL_ZH.md").write_text("# EO-DDSSM V1 实施记录\n\n本目录固定 ISU_ILCC、MATR 两折，种子 2024/1234 与 M00/M10/M01/M11 四臂，共16个从头训练单元。输入沿用 provided-record 前100条 VIQ 与 point mask，标签和128个固定查询复用已认证数据合同。\n\n当前实现保留 Qref、相位分箱、原始电压与相对电压特征、跨记录耗散/累积状态和统一查询头。实现验收与最终报告会明确区分任务书要求的逐点闭环观测器与当前记录/分箱级可运行实现。\n",encoding="utf-8")
    if args.phase in ("source","all"):
        for u in units: fit_unit(u,lock,device)
    if args.phase in ("source","all"):
        selected={}
        for u in units:
            d=PRIVATE/"fits"/u["name"]; fit=read(d/"fit.json")
            selected[u["name"]]=dict(checkpoint_sha256=fit["selected_checkpoint_sha256"],fit_receipt_sha256=sha(d/"fit.json"))
        seal=dict(status="ALL_SOURCE_SELECTED",lock_sha256=sha(REPORT/"SOURCE_EXECUTION_LOCK.json"),selected=selected)
        write(SEAL,seal)
        write(REPORT/"SOURCE_SELECTIONS_SEALED.json",dict(status="COMPLETE",source_seal_sha256=sha(SEAL),units=len(units)))
    if args.phase in ("target","all"):
        if not SEAL.exists(): raise RuntimeError("Source seal is required before target evaluation")
        write(REPORT/"TARGET_ACCESS_GATE.json",dict(status="OPENED_AFTER_SOURCE_SEAL",source_seal_sha256=sha(SEAL)))
        score_records=[]
        for fold in FOLDS:
            pack=source_data.load_role(fold,"test",include_physical=True,source_seal=SEAL,lock_path=REPORT/"SOURCE_EXECUTION_LOCK.json",fits_dir=PRIVATE/"fits")
            _,_,_,_,_,_,_,_,_,_,mean,std,_,_,_,_=prepare_fold(fold)
            feat,mask,qtarget,_,_,_=make_features(pack["physical"],pack["point_mask"],False,FALLBACK_QREF[fold])
            feat=(feat-mean)/std
            for arm in ARMS:
                for seed in SEEDS:
                    unit=dict(fold=fold,arm=arm,seed=seed,name=f"{fold}__{arm}__{seed}")
                    model=EOModel(arm,seed).to(device)
                    model.load_state_dict(torch.load(PRIVATE/"fits"/unit["name"]/"selected.pt",map_location=device,weights_only=True)); model.eval()
                    with torch.no_grad():
                        if arm in ("M10","M11"):
                            pred=model(torch.tensor(feat,device=device),torch.tensor(mask,device=device),100,torch.tensor(pack["physical"],device=device),torch.tensor(qtarget,device=device),False,torch.tensor(pack["point_mask"],device=device))
                        else:
                            pred=model(torch.tensor(feat,device=device),torch.tensor(mask,device=device),100)
                    outdir=PRIVATE/"predictions"; outdir.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(outdir/(unit["name"]+".npz"),queries=pred["queries"].cpu().numpy(),anchor=pred["anchor"].cpu().numpy(),ids=pack["ids"])
                    dense=scorer.dense_from_queries(pred["queries"].cpu().numpy())
                    agg,rows=scorer.score(dense,pack["target_encoded"],pack["score_mask"],pack["domains"],pack["ids"])
                    for w,v in agg.items(): score_records.append(dict(fold=fold,arm=arm,seed=seed,window=w,**{k:v[k] for k in ("MAPE","MAE","RMSE","signed_bias","level_MSE","centered_MSE")}))
        import csv
        with (PUBLIC/"DOMAIN_SEED_METRICS.csv").open("w",newline="",encoding="utf-8") as f:
            cols=["fold","arm","seed","window","MAPE","MAE","RMSE","signed_bias","level_MSE","centered_MSE"]; w=csv.DictWriter(f,fieldnames=cols); w.writeheader(); w.writerows(score_records)
        grouped={}
        for r in score_records: grouped.setdefault((r["arm"],r["window"]),[]).append(r)
        equal=[]
        for (arm,window),rs in sorted(grouped.items()): equal.append(dict(arm=arm,window=window,MAPE=float(np.mean([r["MAPE"] for r in rs])),MAE=float(np.mean([r["MAE"] for r in rs])),RMSE=float(np.mean([r["RMSE"] for r in rs]))))
        with (PUBLIC/"EQUAL_DOMAIN_METRICS.csv").open("w",newline="",encoding="utf-8") as f:
            cols=["arm","window","MAPE","MAE","RMSE"]; w=csv.DictWriter(f,fieldnames=cols); w.writeheader(); w.writerows(equal)
        write(REPORT/"INDEPENDENT_SCORE_REPLAY.json",dict(status="COMPLETE",units=16,source_seal_sha256=sha(SEAL),optimizer_updates=0,scored_records=len(score_records),score_definition="legacy native encoded interpolation scorer"))
    print("EO_COMPLETE",len(units),flush=True)

if __name__=="__main__":main()


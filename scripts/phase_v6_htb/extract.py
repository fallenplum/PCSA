"""Frozen V5b summaries only. Never call the training entry point."""
import hashlib, time
from quick import f, np, OLD, ROOT, OUT
import torch
from torch.nn.functional import softplus

DEV=torch.device("cuda:0")
LOCK="68c90ccf67ba191e08c801bc6e767bcd69c48627f7ba974b25bd193095cc429f"
assert f.sha(OLD/"preflight.json")==LOCK
for name,expected in f.read(OLD/"preflight.json")["code"].items():
    assert f.sha(OLD/name)==expected
from prepare_oof import lite
from v5b_models import build_v5b_model


def retention(m,raw,step):
    # From the last charge token, include every intervening rest token.
    dt=softplus(raw[:,:,-m.nheads:].float()+m.dt_bias)
    log_decay=dt.double().cumsum(1)*(-m.A_log.double().exp())
    t=torch.arange(step.shape[1],device=DEV)[None]
    c=torch.where(step==0,t,-1).amax(1)
    v=torch.where(step==2,t,step.shape[1]).amin(1)
    end=torch.where(step==2,t,-1).amax(1)
    ok=(c>=0)&(c<v)&(end>=v)
    i=torch.arange(len(step),device=DEV)[ok]
    start=log_decay[i,c[ok]]
    return torch.stack([log_decay[i,q[ok]]-start for q in [v,end]],1).cpu().numpy()


def batch_aux(net,bt,ix,jx):
    step=bt["step_id"][ix,jx]
    L=min(step.shape[1],max(64,((int((step<3).sum(1).max())+63)//64)*64))
    step=step[:,:L]
    taps={}
    def capture(name):
        def hook(m,args,y):
            taps[name]=y
        return hook
    def check(m,args):
        assert (args[0][...,[1,13]]==0).all()
    handles=[net.aux_r_head.register_forward_hook(capture("r")),
             net.aux_eps_head.register_forward_hook(capture("eps")),net.in_proj.register_forward_pre_hook(check)]
    native=lite._run_aux_packed(net,bt,ix,jx)
    for h in handles:
        h.remove()
    iq=bt["iq_raw"][ix,jx,:L]
    target=bt["eta_raw"][ix,jx,:L]
    pred=(.5*softplus(taps["r"])[:,None]*iq).sum(-1)+.1*torch.tanh(taps["eps"].squeeze(-1))
    valid=bt["u_valid"][ix,None]&((step==0)|(step==2))&(iq[:,:,0].abs()>=.05)&target.isfinite()
    n=valid.sum(1)
    se=torch.where(valid,pred-target,0.).double().square().sum(1)
    assert int(n.sum())==int(native["n_sup_pts"])
    native_sse=float(native["rmse_v"])**2*int(n.sum())
    diff=abs(float(se.sum())-native_sse)
    assert diff<1e-6+native_sse*2e-6
    return n,se,diff


@torch.inference_mode()
def extract(net,wave,macro,stats,matrix,arm,held):
    # Reproduce the original 64-cell prediction batches; accumulate the
    # auxiliary reconstruction once per cycle, then take prefix sums.
    n=len(macro)
    latent=np.empty((n,4,96),np.float32)
    sq=np.zeros((n,100))
    count=np.zeros_like(sq)
    saved=[]
    errors=[]
    pred=np.empty((n,4,5000),np.float32)
    for j,s in enumerate(f.PREFIX):
        for start in range(0,n,64):
            ci=torch.arange(start,min(n,start+64),device=DEV)
            sl=slice(start,start+len(ci))
            bt=lite._build_batch_tensors(wave,macro,stats,ci,torch.full_like(ci,j),s)
            captures={}
            def features(m,args):
                captures["h"]=args[0]
            hooks=[net.b3_head.register_forward_pre_hook(features)]
            if j==3:
                ix,jx=torch.where(bt["cyc_valid"])
                if arm=="A0" and held:
                    m2=net.cycle_backbone.layers[0].mamba2
                    def capture(m,args,out):
                        st=bt["step_id"][ix,jx,:out.shape[1]]
                        saved.append(retention(m2,out,st))
                    hooks.append(m2.in_proj.register_forward_hook(capture))
            knots,_=net.forward_b3_knots(bt["pt_in"],bt["dt_sec"],bt["step_id"],bt["z_raw"],
                        bt["bypass"],bt["cyc_valid"],bt["x_macro"],torch.full_like(ci,s))
            for hook in hooks:
                hook.remove()
            latent[sl,j]=captures["h"].cpu().numpy()
            pred[sl,j]=(knots@matrix).cpu().numpy()
            if j==3:
                nn,se,diff=batch_aux(net,bt,ix,jx)
                errors.append(diff)
                pos=(ix.cpu().numpy()+start,jx.cpu().numpy())
                sq[pos]=se.cpu().numpy()
                count[pos]=nn.cpu().numpy()
    idx=np.array(f.PREFIX)-1
    return pred,latent,sq.cumsum(1)[:,idx],count.cumsum(1)[:,idx],saved,max(errors)


def main():
    start=time.time()
    lite.set_strict_fp32_determinism()
    data,rec=f.inputs(OLD,OLD)
    files=f.read(OLD/"prepared.json")["files"]
    matrix=torch.tensor(lite.build_b3_interp_matrix_fp64(),device=DEV,dtype=torch.float32)
    reports=[]
    for k in range(5):
        name=f"fold{k}.pt"
        fold=f.trusted(OLD/name,files[name])
        stats={n:v.to(DEV) for n,v in fold["stats"].items()}
        sets=[(role,fold[role],{n:v[fold[role]].to(DEV) for n,v in data["wave"].items()},
               fold[mac].to(DEV)) for role,mac in [("held","ev"),("fit","tr")]]
        for z,seed in enumerate(f.SEEDS):
            output=ROOT/f"features_{k}_{z}.npz"
            if output.exists():
                reports.extend(f.read(output.with_suffix(".json")))
                continue
            values={}
            for arm in ("A0","G7"):
                row=next(r for r in rec if (r["arm"],r["seed"],r["fold"])==(arm,seed,k))
                folder=OLD/f"f{k}_s{seed}_{arm}"
                ckpt=f.trusted(folder/"resume.pt",row["files"]["resume.pt"])
                assert row==f.read(folder/"done.json")
                assert ckpt["lock"]==row["lock"]==LOCK and ckpt["epoch"]==60
                order=hashlib.sha256()
                rng=torch.Generator().manual_seed(seed+10007)
                for _ in range(60):
                    order.update(torch.randperm(len(fold["fit"])*4,generator=rng).numpy().tobytes())
                assert order.hexdigest()==row["order"] and torch.equal(rng.get_state(),ckpt["sampler"])
                model=build_v5b_model(arm,seed,DEV)
                model.load_state_dict(ckpt["model"],strict=True)
                model.eval().requires_grad_(False)
                old=f.trusted(folder/"e60.pt",row["files"]["e60.pt"])
                errs=[]
                for role,ids,wave,macro in sets:
                    y,h,sq,n,saved,err=extract(model,wave,macro,stats,matrix,arm,role=="held")
                    errs.append(err)
                    if role=="held":
                        mx=float(np.max(abs(y-old["delta"])))
                        assert mx<=2e-6,mx
                        if saved:
                            values["log_decay"]=np.concatenate(saved)
                    scores=np.full((len(ids),4),np.nan)
                    for i,j,_,truth,arr in f.trajectories(
                        {"labels":{key:val[ids] for key,val in data["labels"].items()}},y[:,:,None,None,:]):
                        scores[i,j]=((arr.ravel()-truth)**2).mean()*1e6
                    ref=old["outer" if role=="held" else "train"]
                    np.testing.assert_allclose(scores,ref,atol=.002,rtol=1e-5)
                    if role=="held":
                        score_diff=float(np.nanmax(abs(scores-ref)))
                    if arm=="A0":
                        values[role+"_h"]=h
                        values[role+"_n"]=n
                    else:
                        assert np.array_equal(values[role+"_n"],n)
                        values[role+"_G7"]=y
                    values[role+"_"+arm+"_sse"]=sq
                reports.append(dict(fold=k,seed=seed,arm=arm,delta_max=mx,outer_max=score_diff,
                    sse_max=max(errs),resume_sha=row["files"]["resume.pt"],e60_sha=row["files"]["e60.pt"],
                    paired_order=row["order"],elapsed_train=ckpt["elapsed"],elapsed_extraction=time.time()-start))
                del model,ckpt
            f.emit(output.with_suffix(".json"),reports[-2:])
            tmp=output.with_suffix(".tmp.npz")
            np.savez(tmp,**values)
            tmp.replace(output)
            print(k,seed,"seconds",round(time.time()-start,1),flush=True)
    assert len(reports)==50
    f.emit(OUT/"forward.csv",reports)

if __name__=="__main__":
    main()

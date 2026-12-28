"""Fold/S-specific calibration. Labels and domains are never used to score a query."""
import time
from quick import np,f,OLD,ROOT,OUT,PRE,distance

NAMES=["P-RC","P-proxy","L","R"]


def leverage(x,ref,query):
    center=x[ref].mean(0)
    scale=x[ref].std(0)
    z=(x-center)/np.where(scale>0,scale,1.)
    fit=z[ref]
    test=z[query]
    return (test*np.linalg.solve(fit.T@fit+np.eye(fit.shape[1]),test.T).T).sum(1)


def logo(fn,fit,held,g):
    result=np.empty(len(g))
    for key in np.unique(g[fit]):
        use=g[fit]==key
        result[fit[use]]=fn(fit[~use],fit[use])
    result[held]=fn(fit,held)
    return result


def calibrate(x,g,fit):
    keep=fit[np.isfinite(x[fit])]
    finite=np.isfinite(x)
    rank=np.zeros_like(x)
    trust=np.ones_like(x)
    high=np.zeros_like(x,bool)
    if len(keep)==0:
        return rank,trust,high,finite,[np.nan,np.nan]
    _,ix,n=np.unique(g[keep],return_inverse=True,return_counts=True)
    order=np.argsort(x[keep])
    vals=x[keep][order]
    cdf=np.r_[0.,np.cumsum(1/n[ix[order]])]
    cdf/=cdf[-1]
    q=vals[np.searchsorted(cdf[1:],[.8-1e-13,.95-1e-13])]
    rank[finite]=(cdf[np.searchsorted(vals,x[finite],"left")]+cdf[np.searchsorted(vals,x[finite],"right")])/2
    if q[1]>q[0]:
        high[finite]=x[finite]>q[0]
        trust[high]=np.exp(-.5*((x[high]-q[0])/(q[1]-q[0]))**2)
    return rank,trust,high,finite,q


def main():
    start=time.time()
    data,_=f.inputs(OLD,OLD)
    g=data["groups"]
    files=f.read(OLD/"prepared.json")["files"]
    rc=np.load(ROOT/"rc.npy")
    store=np.empty((4,5,578,4,4))
    table=[]
    retention=[]
    for k in range(5):
        name=f"fold{k}.pt"
        fold=f.trusted(OLD/name,files[name])
        fit,held=fold["fit"],fold["held"]
        macro=np.empty((578,4,13))
        macro[fit],macro[held]=fold["tr"].numpy()[:,:,:13],fold["ev"].numpy()[:,:,:13]
        inp=[]
        for j in range(4):
            pair=[]
            for blocks in ([rc[:,j]],[macro[:,j],rc[:,j]]):
                pair.append(logo(lambda a,b:distance(blocks,g,a,b),fit,held,g))
            inp.append(pair)
        for z,seed in enumerate(f.SEEDS):
            path=ROOT/f"features_{k}_{z}.npz"
            while not path.exists():
                time.sleep(4)
            h=np.empty((578,4,96))
            ratio=np.full((578,4),np.nan)
            with np.load(path) as cache:
                retention.append(cache["log_decay"])
                for role,ids in [("fit",fit),("held",held)]:
                    h[ids]=cache[role+"_h"]
                    n=cache[role+"_n"]
                    sse=[cache[role+"_"+a+"_sse"] for a in ["A0","G7"]]
                    r=[np.sqrt(v/np.maximum(n,1)) for v in sse]
                    ratio[ids]=np.where(n>0,np.log((r[0]+1e-6)/(r[1]+1e-6)),np.nan)
            raw=np.zeros((4,578,4))
            tt=np.zeros_like(raw)
            for j,s in enumerate(f.PREFIX):
                lev=logo(lambda a,b:leverage(h[:,j],a,b),fit,held,g)
                for m,x in enumerate([*inp[j],lev,ratio[:,j]]):
                    rank,t,high,finite,q=calibrate(x,g,fit)
                    store[m,z,held,j]=np.stack([rank,t,high,finite],1)[held]
                    raw[m,:,j],tt[m,:,j]=x,t
                    table.append(dict(name=NAMES[m],fold=k,seed=seed,S=s,calibration_n=int(finite[fit].sum()),
                        held_n=int(finite[held].sum()),q80=q[0],q95=q[1],degenerate=int(not q[1]>q[0]),
                        held_mean_t=t[held].mean(),held_high=int(high[held].sum())))
            np.savez(ROOT/f"score_{k}_{z}.npz",score=raw,t=tt)
        print("fold",k,time.time()-start,flush=True)
    assert np.isfinite(store).all()
    np.save(ROOT/"scores.npy",store)
    f.emit(OUT/"calibration.csv",table)
    logs=np.concatenate(retention)
    rows=[]
    for j,label in enumerate(["discharge_start","discharge_last"]):
        for head in range(8):
            a=logs[:,j,head]
            p=np.exp(a)
            rows.append(dict(position=label,head=head,n=len(a),median_log=np.median(a),
               p05=np.quantile(p,.05),p50=np.quantile(p,.5),p95=np.quantile(p,.95),
               fp32_underflow=(np.exp(a.astype(np.float32))==0).mean(),over_1e_minus6=(p>1e-6).mean()))
    f.emit(OUT/"retention.csv",rows)
    f.emit(OUT/"memory_check.json",dict(continuous_time_verified=False,cycles_x_seeds=len(logs),
           any_head_gt_1e_minus6=float((logs[:,0].max(1)>np.log(1e-6)).mean()),optional_deltaM=False))
    print("done",flush=True)

if __name__=="__main__":
    main()

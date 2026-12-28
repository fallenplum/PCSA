"""Post-lock domain, direction, support and physical-order diagnostics."""
from screen import *
from risk_stats import aggregate


def physical():
    data,_=f.inputs(OLD,OLD)
    wave=data["wave"]
    ok=wave["cyc_valid"].numpy()
    step=wave["step_id"].numpy()
    dt=wave["dt_sec"].numpy()
    typ=np.zeros_like(ok,int)
    rest=np.zeros_like(ok)
    for i,j in zip(*np.where(ok)):
        x=step[i,j]
        use=x[(x==0)|(x==2)]
        runs=use[np.r_[True,use[1:]!=use[:-1]]] if len(use) else []
        if len(runs)<2:
            typ[i,j]=3
        elif len(runs)>2:
            typ[i,j]=2
        else:
            typ[i,j]=int(runs[0]==2)
            a,b=np.flatnonzero(x==runs[0])[-1],np.flatnonzero(x==runs[1])[0]
            rest[i,j]=(x[a+1:b]==1).any()
    rows=[]
    for name in ["all",*np.unique(data["domains"])]:
        use=data["domains"]==name if name!="all" else np.ones(578,bool)
        for s in f.PREFIX:
            v=ok[use,:s]
            t=typ[use,:s]
            sec=dt[use,:s]
            st=step[use,:s]
            strict=v&(t==0)
            first=v.cumsum(1)<=(v.sum(1,keepdims=True)+1)//2
            both=(strict&first).any(1)&(strict&~first).any(1)
            a=(st<3)&v[...,None]
            rows.append(dict(domain=name,S=s,cells=int(use.sum()),valid_cycles=int(v.sum()),
                valid_cells=int(v.any(1).sum()),strict_cycles=int(strict.sum()),
                strict_fraction=strict.sum()/v.sum(),strict_cells=int(strict.any(1).sum()),
                both_halves_cells=int(both.sum()),both_halves_fraction=both.mean(),
                reverse=int(((t==1)&v).sum()),multiple=int(((t==2)&v).sum()),incomplete=int(((t==3)&v).sum()),
                strict_with_rest=int((strict&rest[use,:s]).sum()),rest_token_fraction=((st==1)&a).sum()/a.sum(),
                mean_clipped_seconds=sec[a].astype(float).sum()/v.sum()))
    f.emit(OUT/"physical.csv",rows)
    return rows


def ci(x,w,g):
    _,ids=np.unique(g,return_inverse=True)
    count=np.bincount(ids,weights=w)
    gw,sw=draw_weights(10000,count)
    table=aggregate(x*w[:,None,None],ids,len(count))
    return np.einsum("ij,ijk->ik",sw,(gw@table.reshape(len(count),-1)).reshape(len(sw),5,-1))


def bounds(values):
    lo,hi=np.quantile(values[6:10006],[.025,.975])
    return dict(estimate=values[0],lo=lo,hi=hi,seed_min=values[10006:10011].min(),
      seed_max=values[10006:10011].max(),group_min=values[10011:].min(),group_max=values[10011:].max())


def mechanisms(d):
    valid=np.isfinite(d["mom"][:,0,0,0,0,:4]).all(-1)
    i=d["i"][valid]
    g=d["group"][valid]
    assert (len(i),len(set(i)),len(set(g)))==(435,115,103)
    w=1/np.bincount(i)[i]
    rows=[]
    for label,a in [("A0-G7",d["mom"][:,0,0]),("Local-G7",d["mom"][:,1,0]),("A0-Local",d["aux"][:,0])]:
        values=[]
        for k,name in enumerate(BANDS[:-1]):
            draws=ci(a[valid,:,:3,k],w,g)
            r,c,q=draws.T
            assert (r>0).all() and (q>0).all()
            values.append(dict(R=r*1e6,C=c*1e6,Q=q*1e6,D=(q-2*c)*1e6,
                        rho=c/np.sqrt(r*q),k=np.sqrt(q/r),alpha=np.clip(c/q,0,1)))
        values.append({key:values[3][key]-values[4][key] for key in values[0]})
        for band,stats in zip(BANDS[:-1]+["far-minus-near"],values):
            for key,v in stats.items():
                rows.append(dict(pair=label,band=band,metric=key,**bounds(v)))
        if label=="A0-G7":
            np.testing.assert_allclose([values[4]["rho"][0],values[3]["rho"][0],
                    values[4]["k"][0],values[3]["k"][0]],[.302,.055,.366,.912],atol=.001)
    f.emit(OUT/"direction.csv",rows)


def quadrants(d):
    quad,blind=[],[]
    for a,enc in enumerate(("A0","Local")):
        for r in (0,2):
            for b in (4,3):
                y=d["mom"][:,a,r,:,:,b]
                use=np.isfinite(y[:,0,0])
                ids=d["i"][use]
                w=1/np.bincount(ids)[ids]
                w=np.broadcast_to((w/w.sum()/5)[:,None],(len(w),5))
                gap=(y[use,:,2]-2*y[use,:,1])*1e6
                harm=np.maximum(gap,0)
                benefit=np.maximum(-gap,0)
                pos=gap>0
                q90=np.nan
                if pos.any():
                    ix=np.argsort(gap[pos])
                    c=np.cumsum(w[pos][ix])
                    q90=gap[pos][ix][np.searchsorted(c,c[-1]*.9)]
                for m,name in enumerate(NAMES):
                    desc=dict(encoder=enc,rule=RULES[r],band=BANDS[b],score=name)
                    high=d["scores"][use,m,:,2].astype(bool)
                    ok=d["scores"][use,m,:,3].astype(bool)
                    low=(~high)&ok
                    for tag,sel in [("low_harm",low&pos),("low_gain",low&(gap<0)),
                            ("high_harm",high&pos),("high_gain",high&(gap<0)),("tie",ok&(gap==0)),("missing",~ok)]:
                        hit=sel.any(1)
                        quad.append(dict(**desc,quadrant=tag,cells=len(set(ids[hit])),
                          prefixes=int(hit.sum()),groups=len(set(d["group"][use][hit])),
                          seed_rows=int(sel.sum()),weight=w[sel].sum(),loss=(w*harm)[sel].sum(),
                          benefit=(w*benefit)[sel].sum()))
                    def frac(x,y):
                        return (w*x).sum()/(w*y).sum() if (w*y).sum()>0 else "NA"
                    blind.append(dict(**desc,blind_loss=frac(low*harm,harm),
                        rejected_gain=frac(high*benefit,benefit),positive_q90=q90,
                        blind_extreme_weight=frac(low&(gap>q90),gap>q90),
                        blind_extreme_loss=frac(low*harm*(gap>q90),harm*(gap>q90)),
                        low_extreme_mass=(w*(low&(gap>q90))).sum()))
    f.emit(OUT/"quadrants.csv",quad)
    f.emit(OUT/"blind.csv",blind)

def domains(d):
    rows,detail,coverage,paired=[],[],[],[]
    dom=d["dom"]
    g=d["group"]
    prefix=d["j"]
    scopes=[*f.scopes(dom),("no_SNL",dom!="SNL",False),
            ("no_SNL_MATR",~np.isin(dom,["SNL","MATR"]),False)]
    complete=(d["scores"][:,:,:,3]>0).all((1,2))
    scopes.append(("complete",complete,False))
    for name,use,equal in scopes:
        if not use.any():
            continue
        w=d["w"]*use
        if equal:
            for domain in np.unique(dom[use]):
                sel=dom==domain
                w[sel]/=w[sel].sum()
        w=w/w.sum()
        def mean(x):
            return np.einsum("i,ij->",w,x)/5
        for m,score in enumerate(NAMES):
            rank,t,hi,ok=d["scores"][:,m].transpose(2,0,1)
            coverage.append(dict(scope=name,score=score,cells=len(set(d["i"][use])),
                groups=len(set(g[use])),prefixes=int(use.sum()),common_complete=int((use&complete).sum()),
                valid_fraction=mean(ok),mean_t=mean(t),high_fraction=mean(hi)))
        for a,enc in enumerate(("A0","Local")):
            for r,rule in enumerate(RULES):
                base,c,q=d["mom"][:,a,r,:,:3,-1].transpose(2,0,1)
                for m,score in enumerate(NAMES):
                    t=d["scores"][:,m,:,1]
                    allw=d["w"]/578
                    mu=allw@t.mean(1)
                    mu2=allw@(t*t).mean(1)
                    num=allw@c.mean(1)
                    den=allw@q.mean(1)
                    opt=np.clip(num/den,0,1) if den>0 else 0
                    def byS(arr):
                        return np.array([np.average(arr[prefix==s].mean(1),weights=allw[prefix==s])
                                         for s in range(4)])[prefix,None]
                    ms=byS(t)
                    def loss(v,u=None):
                        return base-2*v*c+(v*v if u is None else u)*q
                    actual=loss(t)
                    full=loss(1)
                    vs=dict(B=base,full=full,equal=loss(mu),random=loss(mu,mu2),
                            equal_S=loss(ms),random_S=loss(ms,byS(t*t)),oracle=loss(opt),gate=actual)
                    desc=dict(scope=name,encoder=enc,rule=rule,score=score)
                    rows.append(dict(**desc,**{k:mean(v)*1e6 for k,v in vs.items()},
                            **{"gate_minus_"+k:mean(actual-v)*1e6 for k,v in vs.items() if k!="gate"},
                            net_retained=mean(base-actual)/mean(base-full) if mean(base-full)>0 else "NA",
                            foregone_gain=mean(np.maximum(0,actual-full)*(full<base))*1e6,
                            recovered_harm=mean(np.maximum(0,full-actual)*(full>base))*1e6))
                    if r==2 and m==0 and not equal and name!="complete":
                        xx=np.stack([actual-vs[k] for k in ["B","full","equal_S"]],-1)
                        est=ci(xx[use]*1e6,d["w"][use],g[use])
                        for j,k in enumerate(["B","full","equal_S"]):
                            paired.append(dict(**desc,ref=k,**bounds(est[:,j])))
        if name in ["Train_578","RWTH","SNL","Stanford_2"]:
            paths=[("G7",d["aux"][:,1])]
            for a,enc in enumerate(["A0","Local"]):
                for k,kind in enumerate(RULES+NAMES):
                    paths.append((enc+"_"+kind,d["mom"][:,a,k]))
            for model,arr in paths:
                for k,band in enumerate(BANDS):
                    r,c,q,signed,slope,part=arr[:,:,:,k].transpose(2,0,1)
                    have=np.isfinite(r[:,0])&use
                    def cond(x):
                        mask=np.isfinite(x[:,0])&use
                        if not mask.any():
                            return np.nan
                        tw=1/np.bincount(d["i"][mask])[d["i"][mask]]
                        return np.average(x[mask].mean(1),weights=tw)
                    detail.append(dict(scope=name,model=model,band=band,cells=len(set(d["i"][have])),
                        pairs=int(have.sum()),groups=len(set(g[have])),signed_mean=cond(signed),
                        slope_mse=cond(slope)*1e6,conditional_mse=cond(r-2*c+q)*1e6,
                        contribution=mean(part)*1e6))
    for filename,table in [("domains",rows),("coverage",coverage),("bands",detail),("domain_intervals",paired)]:
        f.emit(OUT/(filename+".csv"),table)


def main():
    assert (OUT/"decision.json").exists()
    d=load()
    physical()
    print("order checked",flush=True)
    mechanisms(d)
    quadrants(d)
    print("direction checked",flush=True)
    domains(d)
    print("done",flush=True)


if __name__=="__main__":
    main()

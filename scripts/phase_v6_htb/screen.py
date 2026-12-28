"""Stage 0. Lock the primary choice before any domain-specific safety tables."""
from quick import f,np,ROOT,OLD,OUT,PRE
from scores import NAMES
from risk_stats import (corrections,summarize,draw_weights,estimates,METRICS,REFS,
                        evaluate,test,BANDS,RULES)

def build():
    data,rec=f.inputs(OLD,OLD)
    preds=np.empty((578,4,5,3,5000),np.float32)
    for r in rec:
        unit=OLD/("f{fold}_s{seed}_{arm}".format(**r))
        target=preds[:,:,:,:, :]
        target[data["fold"]==r["fold"],:,f.SEEDS.index(r["seed"]),f.ARMS.index(r["arm"])]=f.trusted(
            unit/"e60.pt",r["files"]["e60.pt"])["delta"]
    scores=np.load(ROOT/"scores.npy").transpose(2,3,0,1,4)
    ix=[]
    allmom=[]
    aux=[]
    checks=[]
    for i,j,h,y,x in f.trajectories(data,preds):
        ix.append((i,j))
        b=x[:,2]
        # One row per spectrum, seed, statistic and band.
        trial=[]
        for a in range(2):
            d=corrections(h,b,x[:,a])
            trust=scores[i,j,:, :,1]
            variants=[*d.transpose(1,0,2)]
            variants.extend([d[:,2]*v[:,None] for v in trust])
            trial.append(np.stack([summarize(y,b,v,h) for v in variants]))
        allmom.append(np.stack(trial))
        aux.append(np.stack([summarize(y,x[:,1],x[:,0]-x[:,1],h),
                             summarize(y,b,b*0,h)]))
        checks.append(np.stack([(((b+(x[:,0]-b)*mult)-y)**2).mean(-1)
                   for mult in [1.,.25,.5,.75,h<=500,.25*(h<=500)]]))
    i,j=np.array(ix).T
    assert len(ix)==2309
    np.savez(ROOT/"moments.npz",i=i,j=j,scores=scores[i,j],mom=np.stack(allmom),aux=np.stack(aux),
          check=np.stack(checks),dom=data["domains"][i],group=data["groups"][i])


def load():
    with np.load(ROOT/"moments.npz") as cache:
        d={k:cache[k] for k in cache.files}
    i=d["i"]
    d["w"]=1/np.bincount(i)[i]
    return d


def curve_and_area(base,rank,t,x,w,est,curves,areas):
    grid=np.linspace(0,1,101)
    paths=[]
    for z,seed in enumerate(f.SEEDS):
        r,c,q=x[:,z].T
        e=evaluate(rank[:,z],t[:,z],w,r,c,q)
        low=evaluate(q-2*c,t[:,z],w,r,c,q)
        np.testing.assert_allclose(e["excess_area"]*1e6,est[z+1,10],atol=1e-7)
        assert low["area"]<=e["area"]+1e-12
        terms=[]
        for stats in [e,low]:
            terms.append(np.interp(grid,stats["coverage"],stats["risk"])*1e6)
        paths.append(np.stack([terms[0],(e["base"]+grid*(e["full"]-e["base"]))*1e6,terms[1]]))
        areas.append(dict(**base,seed=seed,area=e["area"]*1e6,random_area=e["random_area"]*1e6,
                    lower_bound=low["area"]*1e6,excess=e["excess_area"]*1e6))
    for seed,arr in zip([*f.SEEDS,"mean"],paths+[np.mean(paths,0)]):
        for cov,(risk,null,ideal) in zip(grid,arr.T):
            curves.append(dict(**base,seed=seed,coverage=round(cov,2),risk=round(risk,6),
                               random=round(null,6),ideal=round(ideal,6)))


def rules(v,wins,nonconstant):
    return dict(nonconstant=bool(nonconstant),area=bool(v["excess_area"]<0),
                better_full=bool(v["gate_minus_full"]<0),better_equal_S=bool(v["gate_minus_equal_S"]<0),
                seed_pass=wins>=4,better_G7=bool(v["gate_minus_B"]<0))


def compare(d):
    w,prefix,g=d["w"],d["j"],d["group"]
    labels,inv=np.unique(g,return_inverse=True)
    n=np.bincount(inv,weights=w)
    assert len(labels)==271 and abs(n.sum()-578)<1e-8
    gw,sw=draw_weights(10000,n)
    curves,areas,soft,intervals,loo,candidates=[],[],[],[],[],[]
    for a,enc in enumerate(["A0","Local"]):
        for m,name in enumerate(NAMES):
            rank,t,high,finite=d["scores"][:,m].transpose(2,0,1)
            for r,rule in enumerate(RULES):
                base=dict(encoder=enc,score=name,rule=rule)
                x=d["mom"][:,a,r,:,:3,-1]
                est=estimates(rank,t,x,w,prefix,inv,gw,sw)
                curve_and_area(base,rank,t,x,w,est,curves,areas)
                for row,seed in enumerate(["all",*f.SEEDS]):
                    vals=dict(zip(METRICS,est[row]))
                    soft.append(dict(**base,seed=seed,**vals))
                values=dict(zip(METRICS,est[0]))
                if r==2:
                    actual=d["mom"][:,a,m+3,:,:3,-1]
                    r0,c0,q0=actual.transpose(2,0,1)
                    np.testing.assert_allclose(w@(r0-2*c0+q0)/w.sum()*1e6,est[1:6,7],atol=1e-7)
                quant=np.quantile(est[6:10006],[.025,.975],axis=0)
                for col,key in enumerate(METRICS):
                    omit=est[10006:,col]
                    intervals.append(dict(**base,metric=key,estimate=est[0,col],lo=quant[0,col],hi=quant[1,col],
                         omit_seed_min=omit[:5].min(),omit_seed_max=omit[:5].max(),
                         omit_group_min=omit[5:].min(),omit_group_max=omit[5:].max(),
                         group_at_min=labels[omit[5:].argmin()],group_at_max=labels[omit[5:].argmax()]))
                if r==2 and a==0:
                    wins=int((est[1:6,METRICS.index("gate_minus_equal_S")]<0).sum())
                    conditions=rules(values,wins,np.ptp(rank)>0 and np.ptp(t)>0)
                    passed=all(conditions.values())
                    candidates.append(dict(name=name,strict=m==0,eligible=m==0 and passed,
                         proxy_only=m!=0,coverage=float(w@finite.mean(1)/w.sum()),
                         criteria=conditions,numerical_pass=passed,seed_wins=wins,values=values,
                         reason=PRE["candidates"][name]))
                    for k,v in enumerate(est[10006:]):
                        loo.append(dict(score=name,omit="seed" if k<5 else "group",
                                      id=f.SEEDS[k] if k<5 else labels[k-5],**dict(zip(METRICS,v))))
            print(enc,name,"OK",flush=True)
    ranked=sorted([c for c in candidates if c["eligible"]],key=lambda c:c["values"]["excess_area"])
    selected=ranked[0]["name"] if ranked else None
    lock=dict(selected=selected,candidates=candidates,prereg=f.sha(ROOT/"preregistration.json"))
    if (OUT/"selection.json").exists():
        assert lock==f.read(OUT/"selection.json")
    else:
        f.emit(OUT/"selection.json",lock)
    for filename,rows in [("curves",curves),("areas",areas),("soft",soft),("intervals",intervals),("leave_one_out",loo)]:
        f.emit(OUT/(filename+".csv"),rows)
    return lock


def safety(d,lock):
    assert lock==f.read(OUT/"selection.json")
    rows=[]
    for domain in ["SNL","Stanford_2","RWTH"]:
        w=d["w"]*(d["dom"]==domain)
        w=w/w.sum()
        x=d["mom"][:,0,2:,:,:3,-1]
        base,c,q=x.transpose(3,0,1,2)
        delta=w@(q-2*c).mean(2)*1e6
        for j,name in enumerate(NAMES):
            gain=delta[0]-delta[j+1]
            passed=delta[j+1]<0 if delta[0]<0 else (gain>0 if domain=="SNL" else True)
            rows.append(dict(domain=domain,score=name,selected=name==lock["selected"],
                         full_minus_G7=delta[0],gate_minus_G7=delta[j+1],loss_recovered=gain,
                         gain_lost=-gain,passed=bool(passed)))
    f.emit(OUT/"safety.csv",rows)
    go=lock["selected"] is not None and all(r["passed"] for r in rows if r["selected"])
    reason="strict candidate passed numerical and domain checks" if go else (
            "selected candidate failed domain safety; no reselection" if lock["selected"] else
            "P-RC failed preregistered criteria; proxies cannot authorize training")
    if not go and any(x["numerical_pass"] and x["proxy_only"] for x in lock["candidates"]):
        reason+=". 须补严格标定"
    decision=dict(**lock,verdict="GO" if go else "NO-GO",reason=reason,domain_checks=rows,exploratory=True,
       missing=["No C1 branch/verified G0 units","No verified raw Train Z","No independent time continuity",
                "No strictly group-held-out encoders for L/R"],frozen_config=PRE,stage1_authorized=go)
    f.emit(OUT/"decision.json",decision)
    print(decision["verdict"],reason,flush=True)


if __name__=="__main__":
    test()
    assert (OUT/"forward.csv").exists() and (OUT/"retention.csv").exists()
    if not (ROOT/"moments.npz").exists():
        build()
    records=load()
    lock=compare(records)
    safety(records,lock)

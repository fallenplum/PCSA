"""Forecast-only combinations. All arrays remain on the training host."""
import numpy as np
from frozen import ARMS, SEEDS, BANDS, EPOCHS, PREFIX, avg, trajectories, emit, scopes, scope_mean

ENC=ARMS[:2]
RULES=["w25","w50","w75","smooth","reverse","H200","H500","H1000","oracle"]
MODELS=list(ARMS)+[a+"_"+r for a in ENC for r in RULES]
M=len(MODELS)
SHAPE=["rise_rate","upward_step","slope_mse_x1e6","jump_200","jump_500","jump_1000",
       "gate_step_200","gate_step_500","gate_step_1000"]
INDEX=MODELS.index
DRAWS=10000
RNG=2026


def gates(h,a):
    u=np.clip((h-200)/800,0,1)
    w=1-3*u**2+2*u**3
    return np.stack([np.full(len(h),v) for v in (.25,.5,.75)]+
                    [w,1-w,h<=200,h<=500,h<=1000,np.full(len(h),a)])


def optimum(s):
    num,den=s[...,::2],s[...,1::2]
    return np.clip(np.divide(num,den,out=np.zeros_like(num),where=den>0),0,1)


def moments(data,pred):
    terms=np.full((578,4,5,4),np.nan)
    for i,j,h,y,x in trajectories(data,pred):
        d=x[:,:2]-x[:,2:3]
        terms[i,j,:,::2]=((y-x[:,2:3])*d).mean(-1)*1e6
        terms[i,j,:,1::2]=(d*d).mean(-1)*1e6
    return avg(terms,1)


def evaluate(data,pred,alpha):
    shape=(578,4,5,M)
    score=np.full(shape,np.nan)
    contrib=np.full(shape+(4,),np.nan)
    cond=np.full(shape+(4,),np.nan)
    same=np.full(shape+(5,),np.nan)
    bias=np.full((578,4,M,2),np.nan)
    curve=np.full(shape+(len(SHAPE),),np.nan)
    dec=np.full((578,4,5,2,2),np.nan)
    max_identity=0.
    support=np.zeros((578,4,4),bool)
    for i,j,h,y,x in trajectories(data,pred):
        g=x[:,2:3]
        w=np.stack([gates(h,a) for a in alpha])
        d=x[:,:2]-g
        p=g[:,None]+w[None]*d[:,:,None]
        paths=np.concatenate((x,p.reshape(5,M-3,len(h))),axis=1)
        sq=(paths-y)**2*1e6
        score[i,j]=sq.mean(-1)
        e2=sq[:,:2,None]
        g2=sq[:,2:3,None]
        disagreement=d[:,:,None]**2*1e6
        identity=(1-w)*g2+w*e2-w*(1-w)*disagreement
        max_identity=max(max_identity,float(np.max(np.abs(identity-sq[:,3:].reshape(identity.shape)))))
        # Positive terms are reductions from the 50:50 baseline to smooth.
        sm=w[:,3]
        dec[i,j,:,:,0]=((.5-sm)*(sq[:,:2]-sq[:,2:3])).mean(-1)
        dec[i,j,:,:,1]=((sm*(1-sm)-.25)*disagreement[:,:,0]).mean(-1)
        bias[i,j,:,0]=((paths.mean(0)-y)**2).mean(-1)*1e6
        bias[i,j,:,1]=paths.var(0,ddof=0).mean(-1)*1e6
        for b,part in enumerate(np.split(sq,np.searchsorted(h,[201,501,1001]),axis=-1)):
            contrib[i,j,:,:,b]=part.sum(-1)/len(h)
            if part.shape[-1]:
                cond[i,j,:,:,b]=part.mean(-1)
        if np.isfinite(cond[i,j,0,0]).all():
            same[i,j,:,:,:4]=cond[i,j]
            same[i,j,:,:,4]=sq[:,:,h<=500].mean(-1)
        adj=np.diff(h)==1
        step=np.diff(paths,axis=-1)
        if adj.any():
            slope=step[...,adj]
            curve[i,j,:,:,0]=(slope>0).mean(-1)
            curve[i,j,:,:,1]=np.maximum(slope,0).mean(-1)
            curve[i,j,:,:,2]=((slope-np.diff(y)[adj])**2).mean(-1)*1e6
        for b,knot in enumerate((200,500,1000)):
            q=np.searchsorted(h,knot)
            if q+1<len(h) and h[q]==knot and h[q+1]==knot+1:
                curve[i,j,:,:,3+b]=abs(step[...,q])
                curve[i,j,:,:3,6+b]=0
                curve[i,j,:,3:,6+b]=abs((w[:,:,q+1]-w[:,:,q])*d[:,:,None,q]).reshape(5,-1)
        for b,knot in enumerate((500,1000,2000,5000)):
            support[i,j,b]=(abs(h-knot)<=50).any()
    assert max_identity<1e-6
    np.testing.assert_allclose(score,contrib.sum(-1),rtol=1e-10,atol=1e-7)
    np.testing.assert_allclose(score.mean(2),bias.sum(-1),rtol=1e-10,atol=1e-7)
    for a,enc in enumerate(ENC):
        np.testing.assert_allclose(score[...,INDEX(enc+"_w50")]-score[...,INDEX(enc+"_smooth")],
                                   dec[...,a,:].sum(-1),rtol=1e-10,atol=1e-7)
    return dict(score=avg(score,1),part=avg(contrib,1),cond=avg(cond,1),same=same,
                moments=avg(bias,1),curve=avg(curve,1),decomp=avg(dec,1),support=support,
                identity=max_identity,coverage=np.isfinite(cond[:,:,0,0]))


def corrected(raw,alpha):
    out=raw[...,:M].copy()
    for a,enc in enumerate(ENC):
        w=alpha[...,a]
        out[...,INDEX(enc+"_oracle")]=out[...,2]-2*w*raw[...,M+2*a]+w*w*raw[...,M+2*a+1]
    return out


def contrasts():
    for enc in ENC:
        main=enc+"_smooth"
        for ref in ["G7",enc]+[enc+"_"+v for v in RULES if v!="smooth"]:
            yield main,ref
        for rule in RULES:
            if rule!="smooth":
                yield enc+"_"+rule,"G7"
    yield "A0_smooth","Local_smooth"
    yield "A0","G7"
    yield "Local","G7"


def counts(data,mask):
    return dict(cells=int(mask.sum()),groups=len(set(data["groups"][mask])),
                domains=len(set(data["domains"][mask])))


def group_draws(x,g,weights,seed_weights):
    # Cluster multiplicities shared across seeds, paired seed multiplicities across clusters.
    _,inv,n=np.unique(g,return_inverse=True,return_counts=True)
    total=np.zeros((len(n),*x.shape[1:]))
    np.add.at(total,inv,x)
    result=np.empty((len(weights),x.shape[-1]))
    for start in range(0,len(weights),250):
        sl=slice(start,start+250)
        w=weights[sl]
        v=(w@total.reshape(len(n),-1)).reshape(len(w),5,-1)
        result[sl]=np.einsum("bs,bsm->bm",seed_weights[sl],v)/(w@n)[:,None]
    return result,weights@n


def multinomial(rng,n):
    return rng.multinomial(n,np.full(n,1/n),size=DRAWS).astype(float)


def uncertainty(data,results,terms,alpha,out):
    dom,g=data["domains"],data["groups"]
    x=np.concatenate([results["score"],terms],axis=-1)
    np.testing.assert_allclose(corrected(x,alpha),x[...,:M],rtol=1e-10,atol=1e-7)
    rng=np.random.default_rng(RNG)
    sw=multinomial(rng,5)/5
    main,_=group_draws(x,g,multinomial(rng,len(set(g))),sw)
    ma=optimum(main[:,M:])
    boot={"Train_578":corrected(main,ma)}
    # Secondary scopes use one full stratified draw across all ten domains.
    # Each draw refits the oracle on ALL sampled cells, never on one domain.
    area={}
    assert sum(len(set(g[dom==d])) for d in set(dom))==len(set(g))
    for d in np.unique(dom):
        use=dom==d
        area[d]=group_draws(x[use],g[use],multinomial(rng,len(set(g[use]))),sw)
    def combine(names,equal):
        if equal:
            return np.mean([area[d][0] for d in names],0)
        return sum(area[d][0]*area[d][1][:,None] for d in names)/sum(area[d][1] for d in names)[:,None]
    strat=optimum(combine(sorted(area),False)[:,M:])
    for label,mask,eq in scopes(dom):
        if label not in boot:
            boot[label]=corrected(combine(np.unique(dom[mask]),eq),strat)
    comparisons=list(contrasts())
    pairs=[]
    for label,mask,eq in scopes(dom):
        point=scope_mean(x,dom,mask,eq).mean(0)
        for lhs,rhs in comparisons:
            i,j=INDEX(lhs),INDEX(rhs)
            delta=boot[label][:,i]-boot[label][:,j]
            lo,hi=np.quantile(delta,[.025,.975])
            pairs.append(dict(scope=label,model=lhs,reference=rhs,difference=point[i]-point[j],
                              lo=lo,hi=hi,**counts(data,mask)))
    emit(out/"paired.csv",pairs)
    loo=[]
    for axis,ids in [("seed",SEEDS),("group",np.unique(g))]:
        for val in ids:
            v=x[:,np.array(SEEDS)!=val] if axis=="seed" else x[g!=val]
            raw=v.mean((0,1))
            w=optimum(raw[M:])
            est=corrected(raw,w)
            loo.append(dict(omit=axis,id=val,A0_alpha=w[0],Local_alpha=w[1],
                        **{lhs+"-vs-"+rhs:est[INDEX(lhs)]-est[INDEX(rhs)] for lhs,rhs in comparisons}))
    emit(out/"leave_one_out.csv",loo)
    return {a:dict(weight=float(alpha[i]),bootstrap_quantiles=np.quantile(ma[:,i],[.025,.975]).tolist())
            for i,a in enumerate(ENC)}

def matched(data,res,out):
    raw=res["same"]
    dom,g=data["domains"],data["groups"]
    keep=np.isfinite(raw[:,:,0,0,0])
    cells=keep.any(1)
    x=avg(raw,1)
    pieces=[]
    for name,sel,eq in scopes(dom):
        use=sel&cells
        if not use.any():
            continue
        means=scope_mean(x,dom,use,eq).mean(0)
        for b,label in enumerate(BANDS+["1-500"]):
            pieces.append(dict(scope=name,band=label,**counts(data,use),prefix_pairs=int(keep[use].sum()),
                          **dict(zip(MODELS,means[:,b])),A0_minus_G7=means[0,b]-means[2,b],
                          Local_minus_G7=means[1,b]-means[2,b]))
    emit(out/"same_prefix.csv",pieces)
    rng=np.random.default_rng(RNG)
    weights=multinomial(rng,len(set(g[cells])))
    sw=multinomial(rng,5)/5
    stats=[]
    for a,enc in enumerate(ENC):
        gap=raw[:,:,:,a]-raw[:,:,:,2]
        d=np.stack((gap[...,4],gap[...,3],gap[...,3]-gap[...,4]),-1)
        paired=avg(d,1)[cells]
        draws,_=group_draws(paired,g[cells],weights,sw)
        for z,seed in enumerate([*SEEDS,"mean"]):
            pair=d.mean(2) if seed=="mean" else d[:,:,z]
            near,far,_=pair[keep].T
            per=paired.mean(1) if seed=="mean" else paired[:,z]
            for q,metric in enumerate(("near_1_500","far_1001plus","far_minus_near")):
                lo,hi=np.quantile(draws[:,q],[.025,.975]) if seed=="mean" else ("","")
                stats.append(dict(encoder=enc,seed=seed,contrast=metric,gap=per[:,q].mean(),
                   lo=lo,hi=hi,**counts(data,cells),pairs=len(near),negative_pairs=int((pair[keep][:,q]<0).sum()),
                   positive_pairs=int((pair[keep][:,q]>0).sum()),negative_cells=int((per[:,q]<0).sum()),
                   positive_cells=int((per[:,q]>0).sum()),E_near_G7_far=int(((near<0)&(far>0)).sum()),
                   G7_near_E_far=int(((near>0)&(far<0)).sum())))
    emit(out/"same_prefix_signs.csv",stats)


def details(data,res,epoch,out):
    dom,g=data["domains"],data["groups"]
    forecast=res["score"]
    metrics,seed_rows,shapes,bands,breakdown,md=[],[],[],[],[],[]
    for name,mask,eq in scopes(dom):
        def reduce(x):
            return scope_mean(x,dom,mask,eq)
        byseed=reduce(forecast)
        scores=byseed.mean(0)
        parts=reduce(res["part"]).mean(0)
        cond=reduce(res["cond"]).mean(0)
        np.testing.assert_allclose(parts.sum(-1),scores,rtol=1e-10,atol=1e-7)
        curve=reduce(res["curve"]).mean(0)
        decomp=reduce(res["decomp"]).mean(0)
        base=dict(scope=name,**counts(data,mask))
        for a,enc in enumerate(ENC):
            reduction=scores[INDEX(enc+"_w50")]-scores[INDEX(enc+"_smooth")]
            breakdown.append(dict(scope=name,encoder=enc,reduction_vs_half=reduction,
                                  reweight=decomp[a,0],disagreement=decomp[a,1]))
        for z,seed in enumerate(SEEDS):
            seed_rows.append(dict(scope=name,seed=seed,**dict(zip(MODELS,byseed[z]))))
        for m,model in enumerate(MODELS):
            metrics.append(dict(**base,model=model,mse=scores[m],minus_G7=scores[m]-scores[2],
                      minus_A0_smooth=scores[m]-scores[INDEX("A0_smooth")]))
            take=np.isfinite(res["curve"][:,0,m])
            shapes.append(dict(scope=name,model=model,**dict(zip(SHAPE,curve[m])),
                **{key+"_cells":int((mask&take[:,q]).sum()) for q,key in enumerate(SHAPE[:6])}))
            for b,label in enumerate(BANDS):
                hits=res["coverage"][:,:,b]&mask[:,None]
                bands.append(dict(scope=name,model=model,band=label,
                     **counts(data,hits.any(1)),prefix_pairs=int(hits.sum()),
                     contribution=parts[m,b],minus_G7_contribution=parts[m,b]-parts[2,b],
                     conditional=cond[m,b],conditional_minus_G7=cond[m,b]-cond[2,b]))
    emit(out/"models.csv",metrics)
    emit(out/"seed_scores.csv",seed_rows)
    emit(out/"shapes.csv",shapes)
    emit(out/"bands.csv",bands)
    emit(out/"mixture_identity.csv",breakdown)
    for name,mask in [("Train_578",np.ones(len(dom),bool)),("remaining7",~np.isin(dom,["SNL","MATR","Stanford_2"]))]+[(d,dom==d) for d in sorted(set(dom))]:
        moments=res["moments"][mask].mean(0)
        for m,model in enumerate(MODELS):
            u,v=moments[m]
            md.append(dict(scope=name,**counts(data,mask),model=model,mean_prediction_error2=u,
                      seed_variance=v,mse=u+v,weighted_error2=u*mask.mean(),weighted_variance=v*mask.mean(),
                      weighted_error2_minus_G7=(u-moments[2,0])*mask.mean(),
                      weighted_variance_minus_G7=(v-moments[2,1])*mask.mean()))
    emit(out/"seed_decomposition.csv",md)
    support=[]
    for k in range(5):
        fit=data["fold"]!=k
        for b,node in enumerate([500,1000,2000,5000]):
            for j,s in enumerate([*PREFIX,"any"]):
                hit=res["support"][:,:,b]&fit[:,None]
                if s!="any":
                    hit=hit[:,j:j+1]
                support.append(dict(fold=k,node=node,half_width=50,prefix=s,train_groups=len(set(g[fit])),
                       pairs=int(hit.sum()),**counts(data,hit.any(1))))
    emit(out/"training_support.csv",support)
    epochs=[]
    groups=[]
    for e,ep in enumerate(EPOCHS):
        for name,mask,eq in [*scopes(dom),("non_SNL",dom!="SNL",False)]:
            vals=scope_mean(epoch[e],dom,mask,eq)
            for z,seed in enumerate([*SEEDS,"mean"]):
                a,l,b=vals.mean(0) if seed=="mean" else vals[z]
                epochs.append(dict(scope=name,epoch=ep,seed=seed,A0=a,Local=l,G7=b,
                                   A0_minus_G7=a-b,Local_minus_G7=l-b,A0_minus_Local=a-l))
        for key in np.unique(g):
            mask=g==key
            a,l,b=epoch[e,mask].mean((0,1))
            groups.append(dict(domain=dom[mask][0],group=key,cells=int(mask.sum()),epoch=ep,
                  A0_minus_G7=a-b,Local_minus_G7=l-b,A0_minus_Local=a-l,
                  **{m+"_minus_G7":(forecast[mask,:,INDEX(m)]-forecast[mask,:,2]).mean() if e==2 else ""
                     for m in ("A0_smooth","Local_smooth","A0_w50","Local_w50")}))
    emit(out/"epoch_gaps.csv",epochs)
    emit(out/"condition_gaps.csv",groups)


def main():
    import argparse
    from pathlib import Path
    from frozen import read_predictions,validate,read,sha
    from aggregate_audit import compute_hard_switch_aggregate
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--archive",type=Path,default=Path("reports/phase_v5b"))
    p.add_argument("--out",type=Path,default=Path("reports/phase_v5c"))
    args=p.parse_args()
    out=args.out.resolve()
    assert not any(out==d.resolve() or d.resolve() in out.parents for d in (args.root,args.archive))
    gate=read(out/"cache_check.json")["cache"]
    assert gate["status"]=="verified_shapes" and gate["matched_e60"]==75
    data,pred,outer=read_predictions(args.root,args.archive)
    epoch,audit=validate(data,pred,outer,args.archive)
    print("verified",audit,flush=True)
    terms=moments(data,pred)
    alpha=optimum(terms.mean((0,1)))
    res=evaluate(data,pred,alpha)
    np.testing.assert_allclose(res["score"][:,:,:3],epoch[-1],atol=1e-7,rtol=1e-10)
    _,switches,_=compute_hard_switch_aggregate(args.archive)
    dom=data["domains"]
    cross={name:scope_mean(res["score"],dom,mask,eq) for name,mask,eq in scopes(dom)}
    err=max(abs(cross[r["scope"]][SEEDS.index(r["seed"]),INDEX(r["encoder"]+"_H"+str(r["H"]))]-
                r["hard_H_mse"]) for r in switches)
    assert err<1e-7 and len(switches)==480
    print("mixtures",alpha,"switch error",err,flush=True)
    details(data,res,epoch,out)
    matched(data,res,out)
    oracle=uncertainty(data,res,terms,alpha,out)
    audit.update(oracle=oracle,max_point_identity_error=res["identity"],hard_switch_checks=len(switches),
                 hard_switch_max_error=err,paired_draws=DRAWS,bootstrap_seed=RNG,
                 scripts={f.name:sha(f) for f in Path(__file__).parent.glob("*.py") if f.name in
                          ("frozen.py","fusion.py","aggregate_audit.py","measure_cost.py")})
    emit(out/"validation.json",audit)
    print("complete",flush=True)


if __name__=="__main__":
    main()

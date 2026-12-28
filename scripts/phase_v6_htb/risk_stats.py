"""Stage 0 statistics. Reuse summaries only; no model fitting."""
import numpy as np
from pathlib import Path
from ElectroSSM_V6_risk import evaluate

BANDS=["1-200","201-500","501-1000","1001+","1-500","all"]
RULES=["raw","smooth","bounded"]
REFS=["B","full","equal","random","equal_S","random_S","oracle","gate"]
METRICS=REFS+["mean_t","alpha","excess_area"]+["gate_minus_"+k for k in REFS[:-1]]


def corrections(h,b,e):
    u=np.clip((h-200)/800,0,1)
    g=1.-3*u**2+2*u**3
    g=np.where(h==0,0.,g)
    tau=np.minimum(.05,.5*abs(b)+.005)
    return np.stack([e-b,g*(e-b),g*tau*np.tanh((e-b)/tau)],1)


def summarize(y,b,d,h):
    # Raw SOH units, last dimension holds R,C,Q,signed error,slope MSE,contribution.
    r=y-b
    z=d-r
    adj=np.diff(h)==1
    result=[]
    for lo,hi in [(1,200),(201,500),(501,1000),(1001,5000),(1,500),(1,5000)]:
        mask=(h>=lo)&(h<=hi)
        good=adj&mask[1:]&mask[:-1]
        x=np.full((len(b),6),np.nan)
        if mask.any():
            c=r[:,mask]
            a=d[:,mask]
            x[:,:4]=np.stack([(c*c).mean(1),(c*a).mean(1),(a*a).mean(1),(a-c).mean(1)],1)
            x[:,5]=((a-c)**2).sum(1)/len(h)
            if good.any():
                x[:,4]=(np.diff(z,axis=1)[:,good]**2).mean(1)
        else:
            x[:,5]=0
        result.append(x)
    return np.stack(result,2)


def aggregate(x,groups,n):
    v=np.zeros((n,*x.shape[1:]))
    np.add.at(v,groups,x)
    return v


def draw_weights(n,counts,ns=5):
    rng=np.random.default_rng(2026)
    k=len(counts)
    sw=rng.multinomial(ns,np.ones(ns)/ns,size=n)/ns
    gw=rng.multinomial(k,np.ones(k)/k,size=n).astype(float)
    # original, each seed alone, bootstrap, each seed omitted, each group omitted
    a=np.ones((1+ns,k))
    b=np.r_[np.ones((1,ns))/ns,np.eye(ns)]
    g=np.vstack([a,gw,np.ones((ns,k)),1-np.eye(k)])
    s=np.vstack([b,sw,(1-np.eye(ns))/(ns-1),np.ones((k,ns))/ns])
    denom=(g@counts)[:,None]
    return np.divide(g,denom,where=denom>0,out=np.full_like(g,np.nan)),s


def bilinear(score,delta,weight,groups,n):
    # For each row, its excess area coefficient is 1/2 minus its weighted
    # midrank. The rank is linear in resampled group multiplicities.
    order=np.argsort(score)
    sorted_score=score[order]
    g=groups[order]
    w=weight[order]
    by_group=np.zeros((len(g)+1,n))
    by_group[1+np.arange(len(g)),g]=w
    np.cumsum(by_group,axis=0,out=by_group)
    left=by_group[np.searchsorted(sorted_score,sorted_score,"left")]
    right=by_group[np.searchsorted(sorted_score,sorted_score,"right")]
    return aggregate((w*delta[order])[:,None]*(by_group[-1]-left-right)*.5,g,n)


def estimates(rank,t,mom,weight,prefix,groups,gw,sw):
    # mom [row,seed,3], group weights normalized per resampled cell.
    r,c,q=mom.transpose(2,0,1)
    p=np.ones_like(r)
    v=np.stack([p,r,c,q,t,t*t,r-2*c*t+q*t*t],-1)
    n=gw.shape[1]
    stats=np.zeros((len(gw),4,7))
    for s in range(4):
        mask=prefix==s
        x=aggregate(v[mask]*weight[mask,None,None],groups[mask],n)
        stats[:,s]=np.einsum("bs,bsm->bm",sw,(gw@x.reshape(n,-1)).reshape(len(gw),5,7))
    _,base,u,v,a,a2,gate=stats.sum(1).T
    alpha=np.clip(np.divide(u,v,where=v>0,out=np.zeros_like(v)),0,1)
    full=base-2*u+v
    opt=base-2*alpha*u+alpha**2*v
    same=base-2*a*u+a*a*v
    random=base-2*a*u+a2*v
    mass,_,us,vs,ta,t2,_=stats.transpose(2,0,1)
    inv=np.divide(1,mass,out=np.zeros_like(mass),where=mass>0)
    aS=ta*inv
    sameS=base+(-2*aS*us+aS**2*vs).sum(1)
    randS=base+(-2*aS*us+t2*inv*vs).sum(1)
    area=np.zeros(len(sw))
    for z in range(5):
        mat=bilinear(rank[:,z],q[:,z]-2*c[:,z],weight,groups,n)
        area+=sw[:,z]*np.einsum("ij,ij->i",gw@mat,gw)
    scores=np.column_stack([base,full,same,random,sameS,randS,opt,gate])*1e6
    return np.column_stack([scores,a,alpha,area*1e6,scores[:,7,None]-scores[:,:7]])


def naive(rank,t,mom,w,pre,sw):
    w=w/w.sum()
    avg=lambda x: w@x@sw
    r,c,q=mom.transpose(2,0,1)
    a=avg(t)
    u=avg(c)
    v=avg(q)
    alpha=np.clip(u/v,0,1) if v else 0
    aS=np.zeros((len(w),1))
    bS=aS.copy()
    for j in range(4):
        m=pre==j
        if w[m].sum():
            aS[m]=w[m]@t[m]@sw/w[m].sum()
            bS[m]=w[m]@(t[m]**2)@sw/w[m].sum()
    def risk(x,x2=None):
        return avg(r-2*x*c+(x*x if x2 is None else x2)*q)
    v=np.array([risk(0),risk(1),risk(a),risk(a,avg(t*t)),risk(aS),risk(aS,bS),risk(alpha),risk(t)])*1e6
    m=w>0
    ar=sum(sw[z]*evaluate(rank[m,z],t[m,z],w[m],*mom[m,z].T)["excess_area"] for z in range(5))
    return np.r_[v,a,alpha,ar*1e6,v[-1]-v[:-1]]


def test():
    from ElectroSSM_V6_risk import self_test
    self_test()
    rng=np.random.default_rng(52)
    g=np.repeat([0,1,1,2,3,4],[1,2,4,3,1,4])
    prefix=np.concatenate([np.arange(k) for k in (1,2,4,3,1,4)])
    w=np.repeat([1.,.5,.25,1/3,1.,.25],[1,2,4,3,1,4])
    r,d=rng.normal(size=(2,len(g),5,8))*.05
    x=np.stack([r*r,r*d,d*d],-1).mean(2)
    rank=rng.integers(0,4,size=r.shape[:2])
    trust=rng.random(rank.shape)
    gw,sw=draw_weights(24,np.array([1,2,1,1,1]))
    for score in (rank,np.zeros_like(rank)):
        a=estimates(score,trust,x,w,prefix,g,gw,sw)
        b=np.stack([naive(score,trust,x,w*gg[g],prefix,ss) for gg,ss in zip(gw,sw)])
        np.testing.assert_allclose(a,b,atol=1e-7)
    h=np.arange(5001)
    z=corrections(h,np.zeros((5,len(h))),np.ones((5,len(h))))
    assert (z[:,1:,0]==0).all() and (z[:,1:,1000:]==0).all()
    assert (z[:,2]<=.005).all()
    print("PASS paired group draws, ties, unequal prefixes, constant controls and boundaries")


if __name__=="__main__":
    test()

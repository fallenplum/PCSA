"""HTB-ElectroSSM. NumPy audit helper. No training. Only reads V5c summary tables in CLI mode.

Run: python ElectroSSM_V6_risk.py --report reports/phase_v5c
From Python, call evaluate with one row per cell/prefix for one seed at a time.
R, C, Q are weighted within each row over valid evaluation times: mean((y-B)^2),
mean((y-B)*d), mean(d^2), in consistent units. d is the candidate correction.
Lower score = accept sooner. Ties are averaged as randomized policy losses, NOT predictions.
All cross-row weights are normalized internally. Use 1/n_valid_prefixes_per_cell.
"""
import argparse
import csv
from pathlib import Path
import numpy as np

def evaluate(score, trust, weight, R, C, Q):
    s,t,w,r,c,q = [np.asarray(z,dtype=np.float64) for z in (score,trust,weight,R,C,Q)]
    if not len(s) or any(x.shape!=s.shape or x.ndim!=1 or not np.isfinite(x).all() for x in (s,t,w,r,c,q)):
        raise ValueError("Expected same-length finite vectors")
    if (w<=0).any() or (t<0).any() or (t>1).any() or (q<0).any() or (r<0).any():
        raise ValueError("Invalid weights, trust or second moments")
    if np.any(c*c > r*q+1e-9*(1+r*q)):
        raise ValueError("Inconsistent moments. Check masks and units.")
    w=w/w.sum()
    def avg(v): return float(w@v)
    delta=q-2*c
    b,u,v=avg(r),avg(c),avg(q)
    # Pool tied scores. Each threshold probabilistically accepts a fraction of the tied mass.
    _,inv=np.unique(s,return_inverse=True)
    cover=np.r_[0.,np.cumsum(np.bincount(inv,weights=w))]
    risk=b+np.r_[0.,np.cumsum(np.bincount(inv,weights=w*delta))]
    area=float(np.sum(np.diff(cover)*(risk[:-1]+risk[1:])*0.5))
    unshrunk=b-2*u+v
    null=(b+unshrunk)*.5
    a=avg(t)
    a_star=float(np.clip(u/v,0,1)) if v>0 else 0.
    fixed=b-2*a*u+a*a*v
    gated=avg(r-2*t*c+t*t*q)
    return dict(coverage=cover,risk=risk,base=b,full=unshrunk,area=area,random_area=null,
                excess_area=area-null,trust_mse=gated,mean_trust=a,same_mean_mse=fixed,
                excess_same_mean=gated-fixed,independent_trust_mse=b-2*a*u+avg(t*t)*v,
                hindsight_alpha=a_star,hindsight_mse=b-2*a_star*u+a_star*a_star*v)

def self_test():
    s=np.array([1.,0.])
    args=([0.,1.],[1.,1.],[1.,1.],[-1.,1.],[1.,1.])
    z=evaluate(s,*args)
    np.testing.assert_allclose(z['risk'],[1.,.5,2.])
    np.testing.assert_allclose([z['area'],z['random_area'],z['trust_mse']],[1.,1.5,.5])
    for scores in ([0.,0.],[0.,1.]):
        a=evaluate(scores,*args)
        np.testing.assert_allclose(a['area'],1.5 if scores[0]==scores[1] else 2.)
    rng=np.random.default_rng(2026)
    for n in (1,7,31):
        r,d=rng.normal(size=(2,n,13))
        t=rng.uniform(size=n)
        w=rng.uniform(size=n)
        R,C,Q=[m.mean(1) for m in (r*r,r*d,d*d)]
        a=evaluate(np.arange(n),t,w,R,C,Q)
        expected=np.average(((r-t[:,None]*d)**2).mean(1),weights=w)
        np.testing.assert_allclose(a['trust_mse'],expected)
        z=evaluate(np.ones(n),np.full(n,.3),w,R,C,Q)
        np.testing.assert_allclose([z['excess_area'],z['excess_same_mean']],[0.,0.],atol=1e-12)
        z=evaluate(np.ones(n),t,w,R,np.zeros(n),np.zeros(n))
        np.testing.assert_allclose(z['base'],z['trust_mse'])
    print('PASS weighted fallback curve, ties, random baseline, gate identity, zero correction')

def verify_archive(root):
    def read(name):
        with (root/name).open(encoding='utf-8-sig',newline='') as f:
            return list(csv.DictReader(f))
    bands=read('bands.csv')
    models=read('models.csv')
    print("Scope: H500 correction as fraction of A0-G7. Delta MSE vs G7, x1e6")
    for sc in ['Train_578','SNL','Stanford_2','RWTH']:
        rows=[r for r in bands if r['scope']==sc and r['band'] in ('1-200','201-500')]
        vals=[]
        for m in ('A0_w25','A0_w50','A0_w75','A0'):
            p=[float(r['minus_G7_contribution']) for r in rows if r['model']==m]
            if len(p)!=2: raise ValueError('Missing bands for '+sc+' '+m)
            vals.append(sum(p))
        q=2*(vals[-1]-2*vals[1])
        c=(q-vals[-1])/2
        x=np.array([.25,.5,.75,1.])
        np.testing.assert_allclose(vals,x*x*q-2*x*c,atol=1e-7)
        ref=[float(r['minus_G7']) for r in models if r['scope']==sc and r['model']=='A0_H500']
        np.testing.assert_allclose(ref,[vals[-1]],atol=1e-7)
        print(sc,dict(zip(x.tolist(),[round(a,4) for a in vals])))
    print('PASS V5c hard switch and quadratic identity')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--report',type=Path,help='Frozen V5c summary directory')
    args=parser.parse_args()
    self_test()
    if args.report is not None: verify_archive(args.report)

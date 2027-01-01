"""PCSA W1-W3 reference utilities. NumPy only. No model training data is opened here.
Run python wave_pair_core.py [reports/phase_v5b/assignment.csv] to test.
y and predictions for one (S,h) are per-cell scalars, expressed as SOH fractions.
All functions take ONE split at a time. Callers enforce train/held separation.
"""
import csv
import hashlib
import io
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ASSIGN = '2edef61f8e73d4357d8483056ae1dd9413e748d7b9d40e990c54e6f8d0ca8e95'


def check_assignment(path):
    raw = Path(path).read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
    if hashlib.sha256(raw).hexdigest() != ASSIGN:
        raise ValueError('assignment differs from V5b')
    rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    assert sorted(int(r['index']) for r in rows) == list(range(578))
    assert len({r['name_sha256'] for r in rows}) == 578
    groups = Counter(r['group'] for r in rows)
    assert len({(r['group'], r['domain'], r['fold']) for r in rows}) == len(groups) == 271
    def size(rr):
        ns = [n for n in Counter(x['group'] for x in rr).values() if n >= 2]
        return (len(ns), sum(ns), sum(n*(n-1)//2 for n in ns), sum(n//2 for n in ns))
    assert size(rows) == (88, 395, 2242, 176)
    print('scope,repeat_groups,cells,possible_pairs,max_disjoint_pairs')
    print('ALL', *size(rows), sep=',')
    for k in ['fold', 'domain']:
        for v in sorted({r[k] for r in rows}):
            print(k+'_'+v, *size([r for r in rows if r[k] == v]), sep=',')


def edges(groups, eligible=None, match=None, tol=0.005):
    """All unordered within-group pairs. match has columns [early level, early decline].
    No decisions here use future y differences. eligible is a cell-level mask.
    """
    g = np.asarray(groups)
    n = len(g)
    ok = np.ones(n, bool) if eligible is None else np.asarray(eligible, bool)
    assert g.shape == ok.shape == (n,)
    i, j = np.triu_indices(n, k=1)
    keep = (g[i] == g[j]) & ok[i] & ok[j]
    if match is not None:
        m = np.asarray(match, float)
        assert m.shape == (n, 2)
        keep &= (np.abs(m[i]-m[j]) <= tol+1e-12).all(axis=1)
    return i[keep], j[keep]


def group_loss(y, prediction, groups, ij):
    """Returns group ids, equal-pair MSE in 1e-6, MAE in pp, number of pairs.
    For seed or permutation replicates, call once per replicate then average losses.
    """
    i,j = ij
    g = np.asarray(groups)
    y,p = np.asarray(y,float),np.asarray(prediction,float)
    assert y.shape == p.shape == g.shape and g.ndim == 1
    assert len(i)>0 and np.all(i<j) and np.all(g[i]==g[j])
    ids, gi, n = np.unique(g[i], return_inverse=True, return_counts=True)
    e = (p[i]-p[j]) - (y[i]-y[j])
    if not np.isfinite(e).all():
        raise ValueError('no model-specific pair dropping')
    mse = np.bincount(gi,weights=e**2) * 1e6/n
    mae = np.bincount(gi,weights=np.abs(e)) * 100/n
    return ids,mse,mae,n


def pair_krr_grid(K, K_query, y, groups, lambdas):
    """All training pairs, not caliper pairs. K[n,n], K_query[q,n].
    Objective = mean_g mean_pairs ((f_i-f_j)-(y_i-y_j))^2 + lam ||f||^2_H.
    One eigendecomposition for all lambdas. No query labels or group means needed.
    Returns individual scores [q, n_lam]. Only differences have an interpretation.
    """
    K,Kq,y,g = map(np.asarray,(K,K_query,y,groups))
    n=len(g)
    a=np.asarray(lambdas,float)
    assert K.shape==(n,n) and y.shape==(n,) and Kq.ndim==2 and Kq.shape[1]==n
    assert (a>0).all() and (a.ndim==1) and np.isfinite(y).all()
    assert np.isfinite(Kq).all() and np.isfinite(K).all() and np.allclose(K,K.T)
    _, inv, sizes=np.unique(g,return_inverse=True,return_counts=True)
    ng=int((sizes>=2).sum())
    if ng==0:
        raise ValueError('no repeated training groups')
    # L = mean_g mean_pairs (e_i-e_j)(e_i-e_j)^T. B = L^{1/2}.
    def apply_B(A):
        sums=np.zeros((len(sizes),A.shape[1]),float)
        np.add.at(sums, inv, A)
        scale=np.sqrt(2./(ng*np.maximum(sizes-1,1)))*(sizes>=2)
        return (A-sums[inv]/sizes[inv,None])*scale[inv,None]
    H=apply_B(apply_B(K.astype(float)).T)
    eig,V=np.linalg.eigh((H+H.T)*.5)
    if eig.min() < -1e-8*max(1.,float(eig.max())):
        raise ValueError('non PSD kernel')
    u=V.T @ apply_B(y.astype(float)[:,None])
    coef=apply_B(V @ (u/(np.maximum(eig,0.)[:,None]+a[None,:])))
    return Kq @ coef


def simultaneous(gain_gc, n_boot=10000, seed=2026):
    """Shared resampling of eligible groups. gain_gc is [group, contrast].
    For deterministic paired probes, same groups across all contrasts in the family.
    For neural models report a separate paired group x seed bootstrap.
    """
    x=np.asarray(gain_gc,float)
    assert x.ndim==2 and len(x)>=2 and x.shape[1]>0 and np.isfinite(x).all()
    n=len(x)
    freq=np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=n_boot)
    b=freq @ x/n
    mu=x.mean(0)
    sd=b.std(0,ddof=1)
    live=sd>1e-10*np.maximum(1.,np.abs(mu))
    q=np.nan
    lo=hi=None
    if live.any():
        q=np.quantile(np.max(np.abs((b[:,live]-mu[live])/sd[live]),axis=1),.975)
    lo=np.where(live,mu-q*sd,np.nan)
    hi=np.where(live,mu+q*sd,np.nan)
    return dict(mean=mu,lo=lo,hi=hi,critical=q,nondegenerate=live,
                percentile=np.quantile(b,[.025,.975],axis=0))


def synthetic_order_check():
    """Positive and null controls on constructed data only. No PCSA labels."""
    g=np.repeat(np.arange(30), 2)
    # Each pair has identical conditions and unordered response, opposite order.
    r=np.where(np.arange(len(g))%2==0,1.,-1.)
    cond=np.cos(g*.57)
    seq=np.stack([0*r, r,-r,0*r],axis=1)
    summary=np.column_stack([cond,np.sort(seq,axis=1)])
    W=np.column_stack([summary,seq])
    def kernel(x,t):
        return x@t.T + 1.
    def score(X, y):
        pred=np.full(len(g),np.nan)
        for k in range(5):
            valid=g%5==k
            train=~valid
            pred[valid]=pair_krr_grid(kernel(X[train],X[train]),kernel(X[valid],X[train]),
                                      y[train],g[train],[.001])[:,0]
        return float(group_loss(y,pred,g,edges(g))[1].mean())
    common=.04+.005*cond
    dynamic=common+.01*r
    baseline, ordered=score(summary,dynamic),score(W,dynamic)
    null_b, null_w=score(summary,common),score(W,common)
    assert baseline>399 and ordered<.01
    assert abs(null_b)<1e-10 and abs(null_w)<1e-10
    print('synthetic order + null checks PASS',baseline,ordered,null_b,null_w)


def selftest():
    rng=np.random.default_rng(455)
    X=rng.normal(size=(10,5))
    g=np.array([0,0,0,1,1,2,2,2,2,3])
    y=rng.normal(size=len(g))
    z=rng.normal(size=(6,5))
    i,j=edges(g)
    assert len(i)==10 and len(set(zip(i,j)))==10
    k,loss,mae,count=group_loss(y,y,g,(i,j))
    assert (loss==0).all() and (count==[3,1,6]).all()
    assert np.allclose(group_loss(y, y+g*2., g, (i,j))[1],0)
    m=np.zeros((10,2)); m[0,0]=.005; m[1,1]=.006
    assert len(edges(g,match=m)[0])==8
    yy=y.copy(); yy[-1]=9999.
    lams=[.001,.1,1.]
    p=pair_krr_grid(X@X.T,z@X.T,y,g,lams)
    assert np.allclose(p,pair_krr_grid(X@X.T,z@X.T,yy+g*1.5,g,lams))
    w=np.sqrt(1/(len(k)*count[g[i]]))
    A=(X[i]-X[j])*w[:,None]
    target=(y[i]-y[j])*w
    for idx,lam in enumerate(lams):
        expected=z@np.linalg.solve(A.T@A+lam*np.eye(5),A.T@target)
        np.testing.assert_allclose(p[:,idx],expected,atol=1e-9,rtol=1e-8)
    gain=np.column_stack([rng.normal(size=70),np.zeros(70)])
    r=simultaneous(gain)
    assert np.isfinite(r['lo'][0]) and np.isnan(r['lo'][1])
    print('synthetic tests PASS')


if __name__=='__main__':
    selftest()
    synthetic_order_check()
    if len(sys.argv)>1:
        check_assignment(sys.argv[1])

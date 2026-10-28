"""Fresh FP64 residual Ridge grids, with group-macro source validation selection."""
from __future__ import annotations
from collections import defaultdict
import hashlib
import numpy as np
from . import common as c, data, metrics
from scripts.causal_delta_bridge import ridge as old

ALPHAS = old.ALPHA_GRID

def features(pack, scaler=None):
    ff=old.extract_features(pack)
    if scaler is None:
        scaler=old.fit_shared_scaler(ff)
    return {'S':old.transform_features(ff,scaler,'S'), 'A':old.transform_features(ff,scaler,'A')},scaler

def matrix(base, pack, variant):
    x=base[variant.split('+')[0]]
    if variant.endswith('+M'):
        x=np.concatenate((x,pack['metadata'].astype(np.float64)),axis=1)
    c.require(x.dtype==np.float64 and np.isfinite(x).all(),'INVALID_RIDGE_FEATURES')
    return x

def fit_grid(X, target, mask, anchor):
    mask=mask[:,c.query_indices()]
    y=np.where(mask,target[:,c.query_indices()].astype(np.float64)-anchor[:,None],0.)
    co=np.zeros((len(ALPHAS),128,X.shape[1]),dtype=np.float64)
    inter=np.zeros((len(ALPHAS),128),dtype=np.float64)
    groups=defaultdict(list)
    for j in range(128):
        groups[mask[:,j].tobytes()].append(j)
    diagnostics=[]
    for js in groups.values():
        rows=mask[:,js[0]]; n=int(rows.sum())
        rec={'query_indices':js,'cells':n,'support_sha256':hashlib.sha256(rows.tobytes()).hexdigest()}
        if not n:
            diagnostics.append(dict(rec,solver='NO_SOURCE_ZERO_RESIDUAL'));continue
        xx=X[rows]; yy=y[np.ix_(rows,js)]; xm=xx.mean(0); ym=yy.mean(0)
        xc=xx-xm; yc=yy-ym
        if n==1:
            inter[:,js]=ym
            diagnostics.append(dict(rec,solver='ONE_SOURCE_INTERCEPT'));continue
        if n<=X.shape[1]:
            values,vectors=old._positive_spectrum(xc@xc.T)
            right=xc.T@vectors; projected=vectors.T@yc
        else:
            values,vectors=old._positive_spectrum(xc.T@xc)
            right=vectors; projected=vectors.T@(xc.T@yc)
        for a,alpha in enumerate(ALPHAS):
            beta=right@(projected/(values[:,None]+alpha))
            co[a,js,:]=beta.T; inter[a,js]=ym-xm@beta
        diagnostics.append(dict(rec,solver='CENTERED_FP64_EIGH',factorizations=1))
    c.require(np.isfinite(co).all() and np.isfinite(inter).all(),'NONFINITE_RIDGE_GRID')
    return co,inter,mask.sum(0),diagnostics

def queries(X,anchor,coef,intercept):
    return X@coef.T+intercept[None,:]+anchor[:,None]

def fit(split,variants,lock):
    directory=c.PRIVATE/'ridge'/split
    receipt=directory/'receipt.json'
    if receipt.exists():
        r=c.read(receipt);c.require(r['lock_sha256']==c.sha(c.LOCK),'RIDGE_LOCK_CHANGED')
        for f in r['files']:
            c.authenticated(c.PRIVATE,f)
        return r
    train=data.load_pack(split,'train'); val=data.load_pack(split,'val')
    tf,scaler=features(train); vf,_=features(val,scaler)
    c.write(directory/'feature_scaler.json',old.serialize_scaler(scaler))
    ledger=[]; files=[]
    for variant in variants:
        try:
            X=matrix(tf,train,variant); V=matrix(vf,val,variant)
            co,inter,support,solver=fit_grid(X,train['target_encoded'],train['target_mask'],train['anchor'].astype(np.float64))
            risk=[]
            for i,alpha in enumerate(ALPHAS):
                q=queries(V,val['anchor'].astype(np.float64),co[i],inter[i]); dense=metrics.dense_from_queries(q)
                summary,_=metrics.score(dense,val['target_encoded'],val['target_mask'],val['ids'],val['sources'],val['split_groups'])
                risk.append({'alpha':alpha,'mae':summary['full']['mae'],'validation':summary})
            best=0
            for i in range(1,len(ALPHAS)):
                if risk[i]['mae']<risk[best]['mae']-1e-12 or abs(risk[i]['mae']-risk[best]['mae'])<=1e-12 and ALPHAS[i]>ALPHAS[best]:
                    best=i
            path=directory/(variant.replace('+','_')+'.npz')
            c.save_npz(path,coefficients=co,intercepts=inter,source_support=support,selected_index=np.asarray(best),alpha_grid=np.asarray(ALPHAS),query_cycles=c.query_cycles())
            files.append({'path':path.relative_to(c.PRIVATE).as_posix(),'sha256':c.sha(path)})
            ledger.append({'model':'Ridge-'+variant,'variant':variant,'split':split,'status':'COMPLETE','seed':None,
                'selected_alpha':ALPHAS[best],'selected_index':best,'feature_dimension':X.shape[1],
                'source_zero_query_count':int((support==0).sum()),'selection_metric':'full_native_group_macro_MAE_equal_source',
                'tie_rule':'within_1e-12_choose_larger_alpha','alpha_grid':risk,'solver_groups':solver,
                'coefficient_sha256':c.sha(path),'validation':risk[best]['validation']})
        except Exception as error:
            c.write(directory/(variant.replace('+','_')+'_failure.json'),{'error_type':type(error).__name__,'error':str(error)})
            ledger.append({'model':'Ridge-'+variant,'variant':variant,'split':split,'seed':None,'status':'FAILED','error_type':type(error).__name__})
    files.append({'path':(directory/'feature_scaler.json').relative_to(c.PRIVATE).as_posix(),'sha256':c.sha(directory/'feature_scaler.json')})
    r={'status':'COMPLETE' if all(g['status']=='COMPLETE' for g in ledger) else 'PARTIAL','lock_sha256':c.sha(c.LOCK),'split':split,'grids':ledger,'files':files,'new_fitted_grids':sum(g['status']=='COMPLETE' for g in ledger),'attempted_grids':len(variants),'reused_old_coefficients':0,'reused_old_alpha_or_scaler':False}
    c.write(receipt,r)
    return r

def predict(split,variant,pack):
    directory=c.PRIVATE/'ridge'/split
    receipt=c.read(directory/'receipt.json')
    c.require(receipt['lock_sha256']==c.sha(c.LOCK),'RIDGE_LOCK_CHANGED')
    for f in receipt['files']:
        c.authenticated(c.PRIVATE,f)
    scaler=old.deserialize_scaler(c.read(directory/'feature_scaler.json'))
    ff,_=features(pack,scaler)
    saved=c.load_npz(directory/(variant.replace('+','_')+'.npz'))
    c.require(np.array_equal(saved['query_cycles'],c.query_cycles()),'RIDGE_GRID_CHANGED')
    i=int(saved['selected_index'])
    return queries(matrix(ff,pack,variant),pack['anchor'].astype(np.float64),saved['coefficients'][i],saved['intercepts'][i])

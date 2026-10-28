"""Synthetic mathematics and serialization checks; no data-backed training."""
import hashlib
import numpy as np
import pytest
from scripts.regularized_nonlinear_matr import kernel as k

def example():
    rng=np.random.default_rng(20261029)
    X=rng.normal(size=(11,7)).astype(np.float64)
    X[:,0]=3. # Constant nonzero input is retained; intercept is not penalized.
    anchor=rng.normal(size=11)
    y=rng.normal(size=(11,6));mask=np.ones((11,6),bool)
    mask[:4,1]=False;mask[:,2]=False;mask[:,3]=False;mask[4,3]=True
    mask[::2,4]=False;mask[:4,5]=False
    return X,y,mask,anchor

def explicit_ridge(X,Y,mask,anchor,V,van,alpha):
    output=np.zeros((len(V),Y.shape[1]))
    for j in range(Y.shape[1]):
        valid=mask[:,j];xx=X[valid];yy=Y[valid,j]-anchor[valid]
        if not len(yy):continue
        output[:,j]=yy.mean()
        if len(yy)<2:continue
        xc=xx-xx.mean(0);yc=yy-yy.mean()
        coef=np.linalg.solve(xc.T@xc+alpha*np.eye(X.shape[1]),xc.T@yc)
        output[:,j]+=(V-xx.mean(0))@coef
    return output+van[:,None]

def test_linear_kernel_all_nine_alphas_matches_unpenalized_intercept_ridge():
    X,y,mask,anchor=example();V=np.random.default_rng(4).normal(size=(5,7));V[:,0]=-8.;van=np.arange(5.)
    model=k.fit_grid(X,y,mask,anchor,query_indices=np.arange(6),etas=(0.,))
    for alpha in k.ALPHAS:
        q=k.predict(model,V,van,0.,alpha)
        expected=explicit_ridge(X,y,mask,anchor,V,van,alpha)
        np.testing.assert_allclose(q,expected,atol=1e-8,rtol=1e-7)
    assert np.array_equal(k.predict(model,V,van,0.,1.)[:,2],van)
    expected=van+(y[4,3]-anchor[4])
    np.testing.assert_array_equal(k.predict(model,V,van,0.,1.)[:,3],expected)

def test_mixed_kernel_matches_direct_centered_solve_with_query_specific_support():
    X,y,mask,anchor=example();V=X[:3]+.2;van=anchor[:3]
    model=k.fit_grid(X,y,mask,anchor,query_indices=np.arange(6))
    for eta in k.ETAS:
        K=k.kernel_matrix(X,X,model['geometry'],eta);Kv=k.kernel_matrix(V,X,model['geometry'],eta)
        for alpha in (1e-4,1.,10000.):
            q=k.predict(model,V,van,eta,alpha)
            for j in range(6):
                ix=np.flatnonzero(mask[:,j]);yy=y[ix,j]-anchor[ix]
                expected=np.zeros(3)
                if len(ix):expected+=yy.mean()
                if len(ix)>1:
                    sub=K[np.ix_(ix,ix)];kc,col,grand=k.center_kernel(sub)
                    a=np.linalg.solve(kc+alpha*np.eye(len(ix)),yy-yy.mean())
                    cross=Kv[:,ix];cross=cross-cross.mean(1)[:,None]-col[None,:]+grand
                    expected+=cross@a
                np.testing.assert_allclose(q[:,j],expected+van,atol=3e-8,rtol=1e-7)

def test_geometry_uses_only_actual_training_columns_and_prespecified_scale():
    X,_,_,_=example();g=k.fit_geometry(X)
    d,_=k.squared_distances(X);positive=d[np.triu_indices(len(X),1)];positive=positive[positive>0]
    assert g['ell2']==np.median(positive)
    KL=X@X.T;KR=np.exp(-d/(2*g['ell2']));H=np.eye(len(X))-np.ones((len(X),len(X)))/len(X)
    np.testing.assert_allclose(g['s'],np.trace(H@KL@H)/np.trace(H@KR@H),rtol=1e-14)
    padded=np.pad(X,((0,0),(0,360)))
    gp=k.fit_geometry(padded)
    assert gp['ell2']==g['ell2'];np.testing.assert_allclose(gp['s'],g['s'],rtol=1e-14)

def test_prediction_holdout_changes_cannot_mutate_geometry_or_coefficients(tmp_path):
    X,y,mask,anchor=example();g=k.fit_geometry(X)
    model=k.fit_grid(X,y,mask,anchor,query_indices=np.arange(6),geometry=g)
    path=tmp_path/'before.npz';k.save_model(path,model);before=hashlib.sha256(path.read_bytes()).hexdigest()
    v=np.full((2,7),1e6,np.float64)
    for eta in k.ETAS:k.predict(model,v,np.zeros(2),eta,1.)
    k.save_model(path,model)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==before
    assert g==model['geometry']

def test_degenerate_geometry_keeps_only_linear_without_inventing_scale():
    X=np.ones((4,5),np.float64);g=k.fit_geometry(X)
    assert g['status']=='DEGENERATE_FEATURE_GEOMETRY' and g['allowed_etas']==[0.]
    model=k.fit_grid(X,np.zeros((4,2)),np.ones((4,2),bool),np.arange(4.),query_indices=np.arange(2))
    assert np.array_equal(model['etas'],[0.])
    assert model['costs']['candidate_combinations']==9
    with pytest.raises(ValueError,match='DEGENERATE_ETA'):k.kernel_matrix(X,X,g,.1)

def test_distance_roundoff_guard_refuses_materially_negative_or_nonfinite_values():
    result,rec=k._distance_guard(np.asarray([[0.,-1e-16],[1.,0.]],np.float64))
    assert rec['negative_distance_roundoff_count']==1 and result[0,1]==0
    with pytest.raises(ValueError,match='MATERIALLY_NEGATIVE'):k._distance_guard(np.asarray([[-.001,1.]],np.float64))
    with pytest.raises(ValueError,match='NONFINITE'):k._distance_guard(np.asarray([[np.nan]],np.float64))

def test_save_load_is_pickle_free_and_reproduces_all_candidates(tmp_path):
    X,y,mask,anchor=example();model=k.fit_grid(X,y,mask,anchor,query_indices=np.arange(6))
    path=tmp_path/'model.npz';k.save_model(path,model);loaded=k.load_model(path)
    with np.load(path,allow_pickle=False) as z:assert z['metadata_json'].dtype.kind=='U'
    for pair,q in k.predict_grid(model,X,anchor).items():
        np.testing.assert_array_equal(q,k.predict(loaded,X,anchor,*pair))
    assert loaded['costs']==model['costs']

def test_costs_equation_residual_psd_and_supported_target_validation():
    X,y,mask,anchor=example();model=k.fit_grid(X,y,mask,anchor,query_indices=np.arange(6))
    assert model['costs']['candidate_combinations']==27
    assert model['costs']['actual_eigh_factorizations']==9 # three nontrivial supports per eta
    assert sum(x['new_eigh_factorizations'] for x in model['ledger'])==9
    assert all(x['max_equation_normwise_backward_error_over_this_eta_grid']<=k.BACKWARD_ERROR_TOLERANCE for x in model['ledger'])
    bad=y.copy();bad[0,0]=np.nan
    with pytest.raises(ValueError,match='SUPPORTED_TRAIN_TARGET'):k.fit_grid(X,bad,mask,anchor,query_indices=np.arange(6))
    y[~mask]=np.nan
    good=k.fit_grid(X,y,mask,anchor,query_indices=np.arange(6))
    np.testing.assert_array_equal(model['duals'],good['duals'])

def test_whole_trajectory_tie_rule_prefers_smaller_eta_then_larger_alpha():
    from scripts.regularized_nonlinear_matr.equivalence import select
    rows=[{'eta':1.,'alpha':10000.,'mae':.1},
        {'eta':0.,'alpha':10.,'mae':.1+5e-13},
        {'eta':0.,'alpha':100.,'mae':.1+7e-13},
        {'eta':.1,'alpha':10000.,'mae':.1}]
    assert select(rows)==rows[2]
    rows.append({'eta':1.,'alpha':.0001,'mae':.1-1e-10})
    assert select(rows)==rows[-1]

def test_default128_queries_preserve_unsupervised_rule_and_own_anchor_once():
    X=np.arange(12,dtype=np.float64).reshape(4,3);target=np.zeros((4,5000));mask=np.zeros((4,5000),bool)
    anchor=np.arange(4,dtype=np.float64)+.25
    mask[2,100]=True;target[2,100]=anchor[2]+.7
    model=k.fit_grid(X,target,mask,anchor,etas=(0.,))
    assert len(model['query_indices'])==128 and model['query_indices'][0]==100 and model['query_indices'][-1]==4999
    q=k.predict(model,X,anchor,0.,1.)
    np.testing.assert_array_equal(q[:,0],anchor+(target[2,100]-anchor[2]))
    np.testing.assert_array_equal(q[:,1:],np.broadcast_to(anchor[:,None],(4,127)))

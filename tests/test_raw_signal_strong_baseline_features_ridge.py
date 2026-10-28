"""Necessary feature identity and linear-solver checks, using synthetic prefixes."""
from __future__ import annotations
import numpy as np
import pytest
from scripts.raw_signal_strong_baseline import features as f, ridge as r
from scripts.causal_delta_bridge import ridge as legacy
from scripts.condition_generalization import ridge as solver


def prefix(n=3):
    raw=np.empty((n,100,2,3,150),np.float32)
    for b in range(n):
        for block,level in enumerate((1.,2.,3.,7.)):
            raw[b,block*25:(block+1)*25]=level+b*.4
    raw+=np.arange(3,dtype=np.float32)[None,None,None,:,None]*10
    raw+=np.arange(2,dtype=np.float32)[None,None,:,None,None]*.1
    raw+=np.arange(150,dtype=np.float32)[None,None,None,None,:]*.001
    mask=np.ones((n,100,2,150),bool)
    mask[:,5:25,0,:10]=False
    # Later observations cannot revive a bin absent from all first five slots.
    mask[:,:5,1,40:50]=False
    transformed=np.where(mask[:,:,:,None,:],(raw-3.7)/2.3,0.).astype(np.float32)
    native=np.where(mask[:,:,:,None,:],raw,np.nan).astype(np.float32)
    soh=np.linspace(-1.,1.,100,dtype=np.float32)[None,:]+np.arange(n,dtype=np.float32)[:,None]*.1
    soh_mask=np.ones((n,100),bool);soh_mask[:,10]=False;soh[:,10]=0
    return {"RAW":transformed,"RAW_unstandardized":native,"point_mask":mask,
        "S":soh,"soh_mask":soh_mask,"anchor":np.ones(n,np.float32),
        "metadata":np.stack((np.arange(n,dtype=np.float32),-np.arange(n,dtype=np.float32)),axis=1)}


def test_exact_old_full_features_and_fixed_channel_time_order():
    pack=prefix();old=legacy.extract_features(pack);scale=legacy.fit_shared_scaler(old)
    bundle=f.extract_bundle(pack,scale)
    expected=np.concatenate((legacy.transform_features(old,scale,"A"),pack["metadata"].astype(np.float64)),axis=1)
    assert np.array_equal(bundle["features"],expected)
    assert np.array_equal(bundle["raw_supported"],old["summary_supported"])
    for variant,count in f.RAW_DIMENSIONS.items():
        if variant=="MEAN":continue
        matrix=f.matrix(bundle,variant)
        assert matrix.shape==(3,522+count)
        assert np.array_equal(matrix[:,:520],expected[:,:520])
        assert np.array_equal(matrix[:,-2:],expected[:,-2:])
        selected=f.column_indices(variant)
        assert np.array_equal(matrix[:,520:-2],expected[:,520+selected])
    grid=np.arange(360).reshape(4,2,3,15)
    np.testing.assert_array_equal(f.column_indices("I"),np.sort(grid[:,:,1,:].reshape(-1)))
    np.testing.assert_array_equal(f.column_indices("ENDS"),np.r_[grid[0].ravel(),grid[3].ravel()])


def test_mean_uses_native_values_supported_point_weights_and_train_only_scale():
    pack=prefix();scale=legacy.fit_shared_scaler(legacy.extract_features(pack))
    bundle=f.extract_bundle(pack,scale)
    means=bundle["mean_raw"].reshape(3,2,3,15)
    expected=(50*1.+250*2.+250*3.+250*7.)/800+np.arange(10).mean()*.001
    np.testing.assert_allclose(means[0,0,0,0],expected,atol=2e-7)
    assert abs(means[0,0,0,0]-((1+2+3+7)/4+np.arange(10).mean()*.001))>.5
    assert not bundle["mean_supported"].reshape(3,2,3,15)[:,1,:,4].any()
    assert not means[:,1,:,4].any()
    first={k:v[:2] if isinstance(v,np.ndarray) else v for k,v in bundle.items()}
    scaler=f.fit_mean_scaler(first)
    with_mean=f.add_mean_features(bundle,scaler)
    assert f.matrix(with_mean,"MEAN").shape==(3,612)
    supported=np.asarray(first["mean_supported"])
    values=first["mean_raw"]
    np.testing.assert_allclose(np.asarray(scaler["mean"]),np.where(supported,values,0).sum(0)/np.maximum(supported.sum(0),1))
    changed=dict(bundle);changed["mean_raw"]=bundle["mean_raw"].copy();changed["mean_raw"][2]+=1000
    transformed=f.add_mean_features(changed,scaler)
    assert np.array_equal(transformed["mean_features"][:2],with_mean["mean_features"][:2])
    assert scaler["train_cells"]==2


def test_native_mean_requires_explicit_original_prefix_and_preserves_missing_zero():
    pack=prefix();scale=legacy.fit_shared_scaler(legacy.extract_features(pack))
    del pack["RAW_unstandardized"]
    with pytest.raises(ValueError,match="PREFIX_AND_NATIVE_RAW_FIELDS_REQUIRED"):
        f.extract_bundle(pack,scale)


def test_deleted_and_zero_filled_ridge_fits_are_equivalent_all_nine_alphas():
    rng=np.random.default_rng(6402)
    pack={"features":rng.normal(size=(7,882)).astype(np.float64)}
    X=f.matrix(pack,"I");Z=f.matrix(pack,"I",zero_fill=True)
    target=np.zeros((7,5000),np.float64);mask=np.zeros((7,5000),bool);anchor=rng.normal(size=7)
    from scripts.raw_signal_strong_baseline import common as c
    idx=c.query_indices()[:3]
    mask[:,idx]=True;target[:,idx]=rng.normal(size=(7,3))+anchor[:,None]
    beta,inter,support,_=solver.fit_grid(X,target,mask,anchor)
    zero_beta,zero_inter,zero_support,_=solver.fit_grid(Z,target,mask,anchor)
    assert np.array_equal(support,zero_support)
    for i in range(9):
        pred=solver.queries(X,anchor,beta[i],inter[i])
        zero_pred=solver.queries(Z,anchor,zero_beta[i],zero_inter[i])
        np.testing.assert_allclose(pred,zero_pred,rtol=0,atol=5e-11)
        np.testing.assert_allclose(pred[:,3:],anchor[:,None]+np.zeros((7,125)),rtol=0,atol=0)
    omitted=np.setdiff1d(np.arange(360),f.column_indices("I"))
    assert not zero_beta[:,:,520+omitted].any()


def test_alpha_tie_policy_keeps_largest_alpha_within_fixed_tolerance():
    risks=[{"mae":1.+i*1e-14} for i in range(9)]
    assert r.select_alpha(risks)==8
    risks[3]["mae"]=.8
    assert r.select_alpha(risks)==3

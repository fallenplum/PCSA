import itertools
import numpy as np
import torch
from scripts.correspondence_transport_mamba.matching import monotone_path,prefix_correspondence
from scripts.correspondence_transport_mamba.model import transported_scan,RegionalMemory
from src.models.battery_mamba_prefix_future.model import serial_ssd_reference


def test_identity_no_diffusion():
    rng=np.random.default_rng(7);curve=rng.normal(size=(1,1,2,150,3))
    raw=np.repeat(curve,100,axis=1);mask=rng.random((1,1,2,150))>.2;mask=np.repeat(mask,100,axis=1)
    result=prefix_correspondence(raw,mask)
    np.testing.assert_array_equal(result['ct_w'][:,1:],np.broadcast_to(np.eye(15),result['ct_w'][:,1:].shape))
    assert np.max(np.abs(result['ct_features'][...,0:5]))==0
    assert not result['ct_fallback'].any()


def test_dp_exhaustive_small():
    rng=np.random.default_rng(3)
    def paths(i,j,n,m):
        if (i,j)==(n-1,m-1):yield [(i,j)];return
        for a,b in ((i+1,j+1),(i+1,j),(i,j+1)):
            if a<n and b<m:
                for rest in paths(a,b,n,m):yield [(i,j)]+rest
    for n,m in itertools.product(range(1,5),repeat=2):
        cost=np.full((15,15),100.);cost[:n,:m]=rng.random((n,m))
        w,fb=monotone_path(cost,np.arange(n),np.arange(m),band=14)
        assert not fb
        occupied=w>0
        actual=cost[occupied].sum()
        expected=min(sum(cost[a,b] for a,b in path) for path in paths(0,0,n,m))
        assert abs(actual-expected)<1e-12
        np.testing.assert_allclose(w.sum(-1)[:n],1)


def test_fallback_missing_support():
    w,fb=monotone_path(np.zeros((15,15)),np.array([0,7]),np.array([7,14]))
    assert fb and w[7,7]==1 and w.sum()==1
    w,fb=monotone_path(np.zeros((15,15)),np.array([0]),np.array([],dtype=int))
    assert not fb and not w.any()


def scan_fixture():
    torch.manual_seed(12);dtype=torch.float64
    x=torch.randn(2,5,2,3,4,2,dtype=dtype)
    dt=torch.rand(2,5,2,3,4,dtype=dtype)*.1
    b=torch.randn(2,5,2,3,2,dtype=dtype);cc=torch.randn_like(b)
    A=-torch.rand(4,dtype=dtype);D=torch.randn(4,dtype=dtype)
    valid=torch.ones(2,5,2,3,dtype=torch.bool)
    w=torch.eye(3,dtype=dtype).expand(2,5,2,3,3).clone()
    return x,dt,A,b,cc,D,w,valid


def test_identity_matches_serial_ssd():
    x,dt,A,b,cc,D,w,valid=scan_fixture()
    y=transported_scan(x,dt,A,b,cc,D,w,valid)
    for p,j in itertools.product(range(2),range(3)):
        expected=serial_ssd_reference(x[:,:,p,j],dt[:,:,p,j],A,b[:,:,p,j],cc[:,:,p,j],D)
        torch.testing.assert_close(y[:,:,p,j],expected,rtol=1e-12,atol=1e-12)


def test_transport_coordinate_relabel():
    x,dt,A,b,cc,D,w,valid=scan_fixture()
    w=torch.rand_like(w);w=w/w.sum(-1,keepdim=True)
    original=transported_scan(x,dt,A,b,cc,D,w,valid)
    perm=torch.tensor([2,0,1]);inverse=torch.argsort(perm)
    changed=transported_scan(x[:,:,:,perm],dt[:,:,:,perm],A,b[:,:,:,perm],cc[:,:,:,perm],D,w[:,:,:,perm][:,:,:,:,perm],valid[:,:,:,perm])
    torch.testing.assert_close(changed[:,:,:,inverse],original,rtol=1e-12,atol=1e-12)


def test_known_marker_transport():
    x=torch.zeros(1,2,1,3,1,1,dtype=torch.float64);x[0,0,0,0]=1
    dt=torch.ones(1,2,1,3,1,dtype=torch.float64);A=torch.zeros(1,dtype=torch.float64)
    b=torch.ones(1,2,1,3,1,dtype=torch.float64);cc=b.clone();D=A.clone()
    w=torch.zeros(1,2,1,3,3,dtype=torch.float64);w[0,1,0,1,0]=1
    y=transported_scan(x,dt,A,b,cc,D,w,torch.ones(1,2,1,3,dtype=torch.bool))
    assert y[0,1,0,1]==1 and y[0,1,0,0]==0


def test_mask_clears_memory():
    args=list(scan_fixture());args[-1][:,2]=False
    y=transported_scan(*args)
    assert not y[:,2].any()
    x,dt,A,b,cc,D,w,valid=args
    expected=transported_scan(x[:,3:],dt[:,3:],A,b[:,3:],cc[:,3:],D,w[:,3:],valid[:,3:])
    torch.testing.assert_close(y[:,3:],expected)


def test_full_nodisp_equivalence_zero_displacement():
    torch.manual_seed(3);full=RegionalMemory().double().eval();small=RegionalMemory().double().eval();small.load_state_dict(full.state_dict())
    old=small.input_projection;small.input_projection=torch.nn.Linear(70,32).double()
    with torch.no_grad():
        small.input_projection.weight.copy_(torch.cat((old.weight[:,:67],old.weight[:,68:]),-1));small.input_projection.bias.copy_(old.bias)
        full.fusion.weight.fill_(.01);small.fusion.weight.fill_(.01)
    t=torch.randn(2,4,2,15,64,dtype=torch.float64);f=torch.randn(2,4,2,15,7,dtype=torch.float64);f[...,3]=0
    w=torch.eye(15,dtype=torch.float64).expand(2,4,2,15,15);v=torch.ones(2,4,2,15,dtype=torch.bool)
    a=full(t,f,w,v);b=small(t,f,w,v,nodisp=True)
    for aa,bb in zip(a,b):torch.testing.assert_close(aa,bb,rtol=1e-12,atol=1e-12)


def test_missing_patch_and_nonfinite():
    x=np.zeros((1,100,2,150,3),np.float32);m=np.ones(x.shape[:-1],bool)
    m[:,1,0]=False;x[:,1,0]=np.nan
    result=prefix_correspondence(x,m)
    assert not result['ct_w'][:,1,0].any() and not result['ct_w'][:,2,0].any()
    assert np.isfinite(result['ct_features']).all()
    m[:,1,0,0]=True
    try:prefix_correspondence(x,m)
    except ValueError:pass
    else:raise AssertionError('LEGAL_NAN_NOT_REJECTED')


def test_transport_max_patch_norm_nonexpansion():
    rng=np.random.default_rng(4);s=rng.normal(size=(15,512));w=rng.random((15,15));w/=w.sum(-1,keepdims=True)
    assert np.linalg.norm(w@s,axis=-1).max()<=np.linalg.norm(s,axis=-1).max()+1e-12


def test_prefix_cache_causality_and_shape_amplitude():
    rng=np.random.default_rng(5);x=rng.normal(size=(1,100,2,150,3)).astype(np.float32);m=np.ones(x.shape[:-1],bool)
    first=prefix_correspondence(x,m);x[:,40:]=10000
    second=prefix_correspondence(x,m)
    for k in first:np.testing.assert_array_equal(first[k][:,:40],second[k][:,:40])
    # A known shifted marker can induce a nonidentity path; identity amplitude change need not.
    current=np.arange(15);a=np.zeros((15,3));a[5:9]=1;b=np.zeros_like(a);b[6:10]=1
    u=np.arange(15)/14;cost=((b[:,None]-a[None])**2).mean(-1)+.25*(u[:,None]-u[None])**2
    w,_=monotone_path(cost,current,current);assert not np.array_equal(w,np.eye(15))

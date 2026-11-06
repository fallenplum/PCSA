import numpy as np
import pytest
import torch
from scripts.future_subspace_distillation.teacher import MaskedFactorTeacher,pilot_mask,information_summary
from scripts.future_subspace_distillation.losses import per_sample_kd

def teacher():
    t=MaskedFactorTeacher(rank=3)
    t.mean=np.array([.1,.2,.3,.4]);t.basis=np.array([[1.,0,0],[0,2.,0],[1.,1,0],[0.,0,0.]])
    t.noise=.2;t.eligible=np.ones(4,dtype=bool)
    return t

def test_posterior_direct_solve():
    t=teacher();y=np.array([[2.,3.,6.,7.]]);m=np.array([[1,0,1,0]],bool)
    p=t.posterior(y,m);b=t.basis[m[0]]
    s=np.linalg.inv(np.eye(3)+b.T@b/.2)
    np.testing.assert_allclose(p['covariance'][0],s,atol=1e-14)
    np.testing.assert_allclose(p['code'][0],s@b.T@(y[0,m[0]]-t.mean[m[0]])/.2)

def test_information_psd_bounded():
    p=teacher().posterior(np.ones((2,4)),np.array([[1,0,1,0],[1,1,1,1]],bool))
    e=np.linalg.eigvalsh(p['information']);assert e.min()>-1e-14 and e.max()<1.

def test_no_observations():
    p=teacher().posterior(np.full((1,4),np.nan),np.zeros((1,4),bool))
    np.testing.assert_array_equal(p['code'],np.zeros((1,3)))
    np.testing.assert_array_equal(p['information'],np.zeros((1,3,3)))
    np.testing.assert_array_equal(p['covariance'][0],np.eye(3))

def test_masked_label_poison_invariance():
    t=teacher();m=np.array([[1,0,1,0]],bool)
    np.testing.assert_array_equal(t.posterior(np.ones((1,4)),m)['code'],t.posterior(np.array([[1,np.nan,1,np.inf]]),m)['code'])

def test_observed_nonfinite_fails():
    with pytest.raises(ValueError):teacher().posterior(np.full((1,4),np.nan),np.ones((1,4),bool))

def test_nullspace_not_supervised():
    p=teacher().posterior(np.ones((1,4)),np.ones((1,4),bool))
    assert np.linalg.norm(p['information'][0]@np.array([0,0,1.]))==0

def test_more_support_covariance_order():
    t=teacher();y=np.ones((1,4))
    a=t.posterior(y,np.array([[1,0,0,0]],bool))['covariance'][0]
    b=t.posterior(y,np.ones((1,4),bool))['covariance'][0]
    assert np.linalg.eigvalsh(a-b).min()>-1e-14

def test_orthogonal_gauge_invariance():
    t=teacher();p=t.posterior(np.ones((1,4)),np.ones((1,4),bool))
    r,_=np.linalg.qr(np.random.default_rng(4).normal(size=(3,3)))
    t.basis=t.basis@r;q=t.posterior(np.ones((1,4)),np.ones((1,4),bool))
    np.testing.assert_allclose(q['code'],p['code']@r,atol=1e-13)
    e=np.array([.2,.3,.5])-p['code'][0];er=e@r
    np.testing.assert_allclose(e@p['information'][0]@e,er@q['information'][0]@er)

def test_iso_sub_same_trace():
    p=teacher().posterior(np.ones((2,4)),np.ones((2,4),bool));C=p['information']
    np.testing.assert_allclose(np.trace(C,axis1=-2,axis2=-1),np.trace(np.eye(3)[None]*np.trace(C,axis1=-2,axis2=-1)[:,None,None]/3,axis1=-2,axis2=-1))

def test_loss_direct_formula():
    z=torch.randn(5,3,dtype=torch.float64);t=torch.randn_like(z);a=torch.randn(5,3,3,dtype=z.dtype);C=a@a.transpose(-1,-2)
    e=z-t
    torch.testing.assert_close(per_sample_kd(z,t,C,'FSD-SUB'),(e[:,:,None]*C*e[:,None,:]).sum((1,2))/3)
    torch.testing.assert_close(per_sample_kd(z,t,C,'FSD-ISO'),C.diagonal(dim1=-2,dim2=-1).mean(-1)*e.square().mean(-1))

def test_microbatch_denominator_gradient():
    p=torch.randn(5,3,requires_grad=True);code=torch.randn(5,3);C=torch.eye(3).expand(5,3,3).clone();C[0]=0
    loss=per_sample_kd(p,code,C,'FSD-SUB').sum()/5;g=torch.autograd.grad(loss,p)[0]
    pieces=[per_sample_kd(p[i:i+2],code[i:i+2],C[i:i+2],'FSD-SUB').sum()/5 for i in range(0,5,2)]
    torch.testing.assert_close(torch.autograd.grad(sum(pieces),p)[0],g)
    assert not g[0].any()

def test_teacher_detached_from_loss():
    p=torch.randn(2,3,requires_grad=True);code=torch.randn(2,3,requires_grad=True);C=torch.eye(3).expand(2,3,3).requires_grad_()
    per_sample_kd(p,code,C,'FSD-SUB').sum().backward()
    assert p.grad is not None and code.grad is None and C.grad is None

def test_pilot_boundaries_and_determinism():
    ids=np.array(['a','b']);mask=np.array([[1]*10,[1,1,1,1,0,0,0,0,0,0]],bool)
    v,h=pilot_mask(ids,mask,np.arange(10));v2,h2=pilot_mask(ids,mask,np.arange(10))
    assert h[0].sum()==2 and not h[1].any() and v[0,0] and v[0,-1]
    np.testing.assert_array_equal(h,h2);assert not (v&h).any();np.testing.assert_array_equal(v|h,mask)

def test_masked_em_fixed_iterations_and_empty_column():
    rng=np.random.default_rng(4);y=rng.normal(size=(15,5));m=rng.random(y.shape)>.2;m[:,-1]=False;y[~m]=np.nan
    t=MaskedFactorTeacher(rank=3).fit(y,m,100)
    assert len(t.history)==100 and t.noise>=1e-4 and not t.basis[-1].any() and t.mean[-1]==0
    assert np.isfinite(t.posterior(y,m)['code']).all()

def test_save_restore_and_canonical_gauge(tmp_path):
    rng=np.random.default_rng(3);y=rng.normal(size=(20,7));m=rng.random(y.shape)>.2
    t=MaskedFactorTeacher(rank=3).fit(y,m,100);path=tmp_path/'teacher.npz';t.save(path);u=MaskedFactorTeacher.load(path)
    np.testing.assert_array_equal(t.posterior(y,m)['code'],u.posterior(y,m)['code'])
    assert np.all(np.diff(t.singular_values)<=0)
    for j in range(3):assert t.basis[np.argmax(abs(t.basis[:,j])),j]>=0

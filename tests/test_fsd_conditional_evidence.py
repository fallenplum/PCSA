import numpy as np
import pytest
import torch
from scripts.fsd_conditional_evidence.evidence import natural_parameters
from scripts.fsd_conditional_evidence.losses import per_sample_evidence
def fixture():
    rng=np.random.default_rng(20261106);B=rng.normal(size=(7,3));y=rng.normal(size=7);m=rng.normal(size=7);mask=np.array([1,0,1,1,0,1,1],bool)
    return B,y,m,mask,.7
def posterior(B,y,m,mask,noise):
    b=B[mask];S=np.linalg.solve(np.eye(B.shape[1])+b.T@b/noise,np.eye(B.shape[1]));mu=S@b.T@(y[mask]-m[mask])/noise
    return S,mu,np.eye(len(S))-S
def test_woodbury_C():
    B,y,m,k,s=fixture();p=natural_parameters(B,m,s,y,k);_,_,C=posterior(B,y,m,k,s);np.testing.assert_allclose(p['C'],C,atol=1e-13)
def test_woodbury_mu():
    B,y,m,k,s=fixture();p=natural_parameters(B,m,s,y,k);_,mu,_=posterior(B,y,m,k,s);np.testing.assert_allclose(p['mu'],mu,atol=1e-13)
def test_quadratic_constant_identity():
    B,y,m,k,s=fixture();p=natural_parameters(B,m,s,y,k);u=np.array([.2,-.5,.8]);r=y[k]-m[k]-B[k]@u
    np.testing.assert_allclose(r@np.linalg.solve(B[k]@B[k].T+s*np.eye(k.sum()),r),u@p['C']@u-2*u@p['mu']+p['kappa'])
def test_marginal_gradient():
    B,y,m,k,s=fixture();p=natural_parameters(B,m,s,y,k);u=torch.tensor([[.2,-.5,.8]],dtype=torch.float64,requires_grad=True)
    mu=torch.tensor(p['mu'][None]);C=torch.tensor(p['C'][None]);loss=per_sample_evidence(u,mu,C).sum()
    g=torch.autograd.grad(loss,u)[0]
    torch.testing.assert_close(g,2*(u@C[0]-mu)/3)
def test_same_code_hessian():
    B,y,m,k,s=fixture();p=natural_parameters(B,m,s,y,k);C=torch.tensor(p['C']);mu=torch.tensor(p['mu']);u=torch.ones(3,dtype=torch.float64)
    a=torch.autograd.functional.hessian(lambda z:(z@C@z-2*z@mu)/3,u)
    b=torch.autograd.functional.hessian(lambda z:(z-mu)@C@(z-mu)/3,u)
    torch.testing.assert_close(a,b);torch.testing.assert_close(a,2*C/3)
def test_posterior_update_gradient():
    B,y,m,k,s=fixture();S,mu,C=posterior(B,y,m,k,s);u=np.array([.2,-.5,.8])
    np.testing.assert_allclose(C@u-mu,u-(S@u+mu))
def test_one_dimension_counterexample():
    B=np.ones((1,1));p=natural_parameters(B,np.zeros(1),1.,np.ones(1),np.ones(1,bool))
    assert p['mu'][0]==.5 and p['C'][0,0]==.5
    assert 2*(p['C'][0,0]*1-p['mu'][0])==0
    assert 2*p['C'][0,0]*(.5-p['mu'][0])==0
def test_nullspace_unsupervised():
    B=np.array([[1.,0.],[2.,0.]]);p=natural_parameters(B,np.zeros(2),1.,np.ones(2),np.ones(2,bool))
    a=np.array([.2,0]);b=np.array([.2,9.])
    assert a@p['C']@a-2*a@p['mu']==b@p['C']@b-2*b@p['mu']
def test_no_observations():
    p=natural_parameters(np.ones((3,2)),np.zeros(3),1.,np.full(3,np.nan),np.zeros(3,bool))
    assert not p['mu'].any() and not p['C'].any() and p['kappa']==0 and p['support']==0
def test_orthogonal_gauge():
    B,y,m,k,s=fixture();p=natural_parameters(B,m,s,y,k);R,_=np.linalg.qr(np.random.default_rng(5).normal(size=(3,3)));q=natural_parameters(B@R,m,s,y,k)
    u=np.array([.2,.4,-.5]);v=R.T@u
    np.testing.assert_allclose(u@p['C']@u-2*u@p['mu'],v@q['C']@v-2*v@q['mu'])
def test_negative_loss_is_preserved():
    u=torch.ones(1,8);mu=torch.ones(1,8);C=torch.eye(8).unsqueeze(0)*.5
    assert per_sample_evidence(u,mu,C).item()==-1.5
def test_missing_poison_and_legal_failure():
    B,y,m,k,s=fixture();dirty=y.copy();dirty[~k]=np.nan
    np.testing.assert_array_equal(natural_parameters(B,m,s,y,k)['mu'],natural_parameters(B,m,s,dirty,k)['mu'])
    dirty[k]=np.inf
    with pytest.raises(ValueError):natural_parameters(B,m,s,dirty,k)
def test_teacher_has_no_gradient():
    u=torch.ones(2,8,requires_grad=True);mu=torch.ones(2,8,requires_grad=True);C=torch.eye(8).repeat(2,1,1).requires_grad_()
    per_sample_evidence(u,mu,C).sum().backward();assert u.grad is not None and mu.grad is None and C.grad is None
def test_full_batch_microbatch_gradient():
    u=torch.randn(7,8,requires_grad=True);mu=torch.randn(7,8);C=torch.eye(8).repeat(7,1,1);C[0]=0;mu[0]=0
    full=per_sample_evidence(u,mu,C).sum()/7;g=torch.autograd.grad(full,u)[0]
    chunks=sum(per_sample_evidence(u[i:i+3],mu[i:i+3],C[i:i+3]).sum()/7 for i in range(0,7,3))
    torch.testing.assert_close(torch.autograd.grad(chunks,u)[0],g);assert not g[0].any()

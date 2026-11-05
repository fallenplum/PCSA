import copy
import math
import pytest
import torch
from torch import nn
from scripts.predictive_geometry_flow.geometry import (
    analytic_jacobian,metric_factor,apply_geometry,PredictiveGeometryRefiner,
    PROBE_INDICES,MODES,BETA,RADIUS)


def decoder(dtype=torch.float64,device='cpu'):
    with torch.random.fork_rng():
        torch.manual_seed(20261105)
        return nn.Sequential(nn.Linear(16,64),nn.GELU(),nn.Linear(64,1,bias=False)).to(device=device,dtype=dtype)


def residual(d,q,tau):
    us,um,lograte=q.split(16,-1)
    s,mu,rate=us.tanh(),um.tanh(),lograte.exp()
    clock=rate[:,None]*tau[None,:,None]
    z=torch.exp(-clock)*s[:,None]-torch.expm1(-clock)*mu[:,None]
    return d(z).squeeze(-1)-d(s).squeeze(-1)[:,None]


@pytest.mark.parametrize('dtype,tolerance',[(torch.float64,1e-12),(torch.float32,3e-6)])
@pytest.mark.parametrize('cutoff',[40,60,80,100])
def test_analytic_jacobian_includes_both_readouts_and_coordinate_chains(dtype,tolerance,cutoff):
    torch.manual_seed(17)
    q=(.2*torch.randn(2,48,dtype=dtype)).requires_grad_(True)
    d=decoder(dtype)
    original=torch.linspace(101,5000,128,dtype=torch.float64).round().long()
    tau=(original[list(PROBE_INDICES)].to(dtype)-cutoff)/1000
    us,um,lr=q.split(16,-1)
    actual=analytic_jacobian(d,us.tanh(),um.tanh(),lr.exp(),tau)
    expected=[]
    y=residual(d,q,tau)
    for index in range(16):
        expected.append(torch.autograd.grad(y[:,index].sum(),q,retain_graph=True)[0]*(.2/4))
    torch.testing.assert_close(actual,torch.stack(expected,1),rtol=tolerance,atol=tolerance)


@pytest.mark.parametrize('dtype,tolerance',[(torch.float64,1e-11),(torch.float32,2e-6)])
def test_woodbury_spectral_and_same_norm_control(dtype,tolerance):
    torch.manual_seed(31)
    j=torch.randn(3,16,48,dtype=dtype,requires_grad=True)
    u=torch.randn(3,48,dtype=dtype,requires_grad=True)
    v=RADIUS*u/torch.sqrt(1+u.square().sum(-1,keepdim=True))
    normal,factor,trace=metric_factor(j)
    assert not normal.requires_grad and not factor.requires_grad
    geom,rho,iso=apply_geometry(v,normal,factor,trace)
    full=torch.eye(48,dtype=dtype)+BETA*normal.transpose(-2,-1)@normal
    direct=torch.linalg.solve(full,v[...,None]).squeeze(-1)
    torch.testing.assert_close(geom,direct,rtol=tolerance,atol=tolerance)
    eigen=torch.linalg.eigvalsh(full)
    assert eigen.min()>=1-tolerance and eigen.max()<=5+tolerance
    assert bool((geom.norm(dim=-1)<=v.norm(dim=-1)+tolerance).all())
    assert bool(((normal@geom[...,None]).norm(dim=(-2,-1))<=(normal@v[...,None]).norm(dim=(-2,-1))+tolerance).all())
    torch.testing.assert_close(iso.norm(dim=-1),geom.norm(dim=-1),rtol=tolerance,atol=tolerance)
    assert bool(((normal@geom[...,None]).norm(dim=(-2,-1))<=(normal@iso[...,None]).norm(dim=(-2,-1))+tolerance).all())
    geom.square().sum().backward()
    assert j.grad is None and torch.isfinite(u.grad).all() and u.grad.norm()>0


def test_zero_metric_and_zero_proposal_have_finite_first_order_gradients():
    j=torch.zeros(2,16,48,dtype=torch.float64)
    v=torch.zeros(2,48,dtype=torch.float64,requires_grad=True)
    normal,factor,trace=metric_factor(j)
    geom,rho,iso=apply_geometry(v,normal,factor,trace)
    assert torch.equal(rho,torch.ones_like(rho)) and torch.equal(geom,v)
    (geom.sum()+iso.sum()).backward()
    assert torch.equal(v.grad,torch.full_like(v,2.))


def test_zero_proposal_isotropic_fallback_is_mean_contraction():
    j=torch.arange(1536,dtype=torch.float64).reshape(2,16,48)/1000
    normal,factor,trace=metric_factor(j)
    full=torch.eye(48,dtype=j.dtype)+BETA*normal.transpose(-2,-1)@normal
    direct=torch.linalg.solve(full,torch.eye(48,dtype=j.dtype).expand_as(full))
    _,rho,_=apply_geometry(torch.zeros(2,48,dtype=j.dtype),normal,factor,trace)
    torch.testing.assert_close(rho,direct.diagonal(dim1=-2,dim2=-1).mean(-1))


def test_large_finite_rates_do_not_make_geometry_nan():
    d=decoder(torch.float32)
    state=torch.zeros(2,16);mean=torch.ones_like(state)*.2
    rate=torch.full_like(state,1e38)
    tau=torch.tensor([0.,.001,4.9])
    j=analytic_jacobian(d,state,mean,rate,tau)
    assert torch.isfinite(j).all() and torch.equal(j[:,0],torch.zeros_like(j[:,0]))


@pytest.mark.parametrize('mode',MODES)
def test_refiner_initialization_and_nonzero_path_without_optimizer(mode):
    torch.manual_seed(9)
    refiner=PredictiveGeometryRefiner(mode).double()
    d=decoder();summary=torch.randn(2,128,dtype=torch.float64,requires_grad=True)
    us=torch.randn(2,16,dtype=torch.float64,requires_grad=True)*.2
    um=torch.randn(2,16,dtype=torch.float64,requires_grad=True)*.2
    rate=torch.ones(2,16,dtype=torch.float64,requires_grad=True)
    records=torch.linspace(101,5000,128,dtype=torch.float64).round().long()
    (s,m,l),info=refiner(summary,us,um,rate,d,records,100,details=True)
    assert torch.equal(info['delta'],torch.zeros_like(info['delta']))
    (s.square().sum()+m.square().sum()+l.sum()).backward()
    assert refiner.proposal[-1].weight.grad.norm()>0
    assert torch.equal(refiner.proposal[0].weight.grad,torch.zeros_like(refiner.proposal[0].weight.grad))
    refiner.zero_grad(set_to_none=True)
    with torch.no_grad():refiner.proposal[-1].weight.fill_(.02)
    summary=summary.detach().requires_grad_(True)
    (s,m,l),info=refiner(summary,us.detach(),um.detach(),rate.detach(),d,records,100,details=True)
    assert torch.all(info['delta'].norm(dim=-1)<RADIUS)
    assert torch.all(s.abs()<=1) and torch.all(m.abs()<=1) and torch.all(l>0)
    (s.sum()+m.sum()+l.sum()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in refiner.parameters())
    assert refiner.proposal[0].weight.grad.norm()>0 and summary.grad.norm()>0
    assert not info['jacobian'].requires_grad and not info['rho'].requires_grad


def test_normalization_and_probe_indices_are_exact_contract():
    expected=torch.linspace(0,127,16,dtype=torch.float64).round().long().tolist()
    assert expected==list(PROBE_INDICES)
    for mode in MODES:assert sum(p.numel() for p in PredictiveGeometryRefiner(mode).parameters())==5712


def test_same_norm_iso_linear_bound_allows_equality():
    j=torch.zeros(1,16,48,dtype=torch.float64);j[0,0,0]=1.;j[0,1,1]=.1
    normal,factor,trace=metric_factor(j)
    v=torch.zeros(1,48,dtype=torch.float64);v[0,1]=.1
    geom,_,iso=apply_geometry(v,normal,factor,trace)
    torch.testing.assert_close(geom,iso,rtol=1e-12,atol=1e-12)

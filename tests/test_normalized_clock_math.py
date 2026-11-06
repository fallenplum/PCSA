"""23 independent specification tests; no data, checkpoints or optimizer."""
import math
import pytest
import torch
from scripts.normalized_clock_flow.clock import normalized_clock,parameters_from_raw,rate_basis,rate_multiplier,ClockController
from scripts.state_dynamics_shared_flow.model import flow

@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_identity(dtype):
    r=torch.zeros(2,3,dtype=dtype);t=torch.linspace(0,4.96,129,dtype=dtype)[None]
    T,v=normalized_clock(t,r);assert torch.equal(T,t.expand_as(T)) and torch.equal(v,torch.ones_like(v))
    g,c,w=parameters_from_raw(r);assert torch.count_nonzero(g)==0
    torch.testing.assert_close(c,torch.ones_like(c));torch.testing.assert_close(w,torch.full_like(w,.25))

@pytest.mark.parametrize('g',[-8.,0.,8.])
def test_origin(g):
    r=torch.tensor([[g,.3,-.6]],dtype=torch.float64);t=torch.zeros(1,1,dtype=torch.float64,requires_grad=True)
    T,v=normalized_clock(t,r);assert torch.count_nonzero(T)==0 and torch.equal(v,torch.ones_like(v))
    torch.testing.assert_close(torch.autograd.grad(T.sum(),t)[0],v,rtol=1e-12,atol=1e-12)

@pytest.mark.parametrize('r',[[-1000.,-1000.,-1000.],[1000.,1000.,1000.],[-1000.,1000.,-1000.],[1000.,-1000.,1000.]])
def test_extreme_bounds(r):
    r=torch.tensor([r],dtype=torch.float32,requires_grad=True);t=torch.linspace(0,4.96,257)[None]
    T,v=normalized_clock(t,r);assert torch.isfinite(T).all() and torch.isfinite(v).all()
    assert (v>=.25-2e-6).all() and (v<=4+2e-6).all()
    assert (T>=t/4-2e-6).all() and (T<=4*t+2e-6).all()
    assert torch.isfinite(torch.autograd.grad(T.sum(),r)[0]).all()

@pytest.mark.parametrize('r',[[1.,-.3,.2],[-1.,.4,-.5]])
def test_state_ode_derivatives(r):
    r=torch.tensor([r],dtype=torch.float64);t=torch.tensor([[1.1]],dtype=torch.float64,requires_grad=True)
    T,v=normalized_clock(t,r);s=t.new_tensor(.8);mu=t.new_tensor(-.4);rate=t.new_tensor(1.7)
    z=flow(s,T,(rate,mu));dz=torch.autograd.grad(z.sum(),t,create_graph=True)[0];ddz=torch.autograd.grad(dz.sum(),t)[0]
    t2=t.detach().requires_grad_();_,v2=normalized_clock(t2,r);dv=torch.autograd.grad(v2.sum(),t2)[0]
    torch.testing.assert_close(dz,-rate*v*(z-mu),atol=1e-11,rtol=1e-11)
    torch.testing.assert_close(ddz,(rate.square()*v.square()-rate*dv)*(z-mu),atol=1e-11,rtol=1e-11)

@pytest.mark.parametrize('r',[[1.,.2,-.2],[-1.,-.4,.8]])
def test_two_time_composition(r):
    r=torch.tensor([r],dtype=torch.float64);T,_=normalized_clock(torch.tensor([[0.,.4,1.8]],dtype=torch.float64),r)
    state=torch.tensor([[.7,-.6]],dtype=torch.float64);theta=(state.new_tensor([[.5,3.]]),state.new_tensor([[-.3,.2]]))
    a=flow(state,T[:,1,None]-T[:,0,None],theta);b=flow(a,T[:,2,None]-T[:,1,None],theta)
    torch.testing.assert_close(b,flow(state,T[:,2,None]-T[:,0,None],theta),atol=1e-12,rtol=1e-12)

def test_clock_restart_is_not_translation_semigroup():
    r=torch.tensor([[2.,0.,0.]],dtype=torch.float64);T,_=normalized_clock(torch.tensor([[.4,.7,1.1]],dtype=torch.float64),r)
    assert float(abs(T[0,0]+T[0,1]-T[0,2]))>1e-3

def test_latent_convex_bounds():
    r=torch.tensor([[-4.,.2,1.],[3.,-.2,-1.]])
    T,_=normalized_clock(torch.linspace(0,4.96,128)[None],r)
    s=torch.linspace(-1,1,16)[None,:,None];mu=-s;rate=torch.logspace(-1,2,16)[None,:,None]
    z=flow(s,T[:,None],(rate,mu));assert (z.abs()<=1+1e-6).all()

@pytest.mark.parametrize('raw',[[-1000.]*3,[0.]*3,[1000.]*3])
def test_rate_multiplier_bounds(raw):
    rate=torch.logspace(math.log10(.3),math.log10(30),16);P=rate_basis(rate)
    m=rate_multiplier(torch.tensor([raw]),P);assert torch.isfinite(m).all() and (m>=.25-1e-6).all() and (m<=4+1e-6).all()

def test_query_reorder_subset_independence():
    t=torch.tensor([[0.,.2,1.,4.9]],dtype=torch.float64);r=torch.tensor([[1.,.3,-.2]],dtype=torch.float64)
    T,v=normalized_clock(t,r);idx=torch.tensor([3,1,0]);a,b=normalized_clock(t[:,idx],r)
    torch.testing.assert_close(a,T[:,idx],atol=0,rtol=0);torch.testing.assert_close(b,v[:,idx],atol=0,rtol=0)

def test_global_parameter_count_and_shared_values():
    m=ClockController('NC-GLOBAL',3407,torch.logspace(-1,1,16));r=m(torch.randn(7,16));assert sum(p.numel() for p in m.parameters())==3 and torch.equal(r[0],r[-1])

def test_rate_controller_all_coordinates_have_gradient():
    rate=torch.logspace(-1,1,16,dtype=torch.float64);raw=torch.zeros(2,3,dtype=torch.float64,requires_grad=True)
    val=rate_multiplier(raw,rate_basis(rate))*rate[None];g=torch.autograd.grad(val.square().sum(),raw)[0]
    assert torch.isfinite(g).all() and (g.abs().sum(0)>0).all()

def test_initial_clock_degeneracy_and_activation():
    t=torch.linspace(.1,4.9,128,dtype=torch.float64)[None]
    r=torch.zeros(1,3,dtype=torch.float64,requires_grad=True);T,_=normalized_clock(t,r);g=torch.autograd.grad(T.sum(),r)[0]
    assert g[0,0]!=0 and torch.count_nonzero(g[0,1:])==0
    r=torch.tensor([[.4,0.,0.]],dtype=torch.float64,requires_grad=True);T,_=normalized_clock(t,r);g=torch.autograd.grad(T.sum(),r)[0]
    assert (g.abs()>0).all()

def test_conditional_rate_initial_tensor_and_rng_identity():
    rate=torch.logspace(-1,1,16);torch.manual_seed(123);before=torch.get_rng_state()
    a=ClockController('NC-RATE',2024,rate);b=ClockController('NC-COND',2024,rate)
    assert torch.equal(before,torch.get_rng_state())
    assert sum(p.numel() for p in a.parameters())==323
    for name,tensor in a.state_dict().items():assert torch.equal(tensor,b.state_dict()[name])

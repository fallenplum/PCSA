import copy
import numpy as np
import pytest
import torch
from src.models.battery_mamba_prefix_future.model import (
    build,DenseMamba2,dense_ssd,serial_ssd_reference,MatchedQueryHead)
from scripts.battery_mamba_prefix_future.model import ARMS,build as build_arm


def synthetic(batch=2,device='cpu',metadata_dim=2):
    g=torch.Generator().manual_seed(2718)
    raw=torch.randn(batch,100,2,3,150,generator=g)
    S=torch.randn(batch,100,generator=g)
    sm=torch.rand(batch,100,generator=g)>.1;sm[:,99]=True
    pm=torch.rand(batch,100,2,150,generator=g)>.15
    M=torch.randn(batch,metadata_dim,generator=g);anchor=torch.randn(batch,generator=g)
    return [v.to(device) for v in (raw,S,sm,pm,M,anchor)]


def activate_readout(model):
    with torch.no_grad():
        values=torch.linspace(-.03,.03,128,device=model.query_head.readout[-1].weight.device)
        model.query_head.readout[-1].weight.copy_(values[None])


def test_dense_scan_exact_reference_forward_and_gradients():
    g=torch.Generator().manual_seed(25)
    x=torch.randn(2,13,3,5,generator=g,dtype=torch.float64,requires_grad=True)
    dt=(torch.rand(2,13,3,generator=g,dtype=torch.float64)*.2).requires_grad_()
    A=(-torch.rand(3,generator=g,dtype=torch.float64)).requires_grad_()
    B=torch.randn(2,13,4,generator=g,dtype=torch.float64,requires_grad=True)
    C=torch.randn(2,13,4,generator=g,dtype=torch.float64,requires_grad=True)
    D=torch.randn(3,generator=g,dtype=torch.float64,requires_grad=True)
    args=(x,dt,A,B,C,D);a=dense_ssd(*args);b=serial_ssd_reference(*args)
    assert torch.allclose(a,b,atol=2e-12,rtol=2e-12)
    ag=torch.autograd.grad(a.square().mean(),args,retain_graph=True)
    bg=torch.autograd.grad(b.square().mean(),args)
    for u,v in zip(ag,bg):assert torch.allclose(u,v,atol=2e-12,rtol=2e-12)


def test_full_mamba_block_is_causal_and_finite():
    torch.manual_seed(7);model=DenseMamba2().eval()
    x=torch.randn(2,19,64);changed=x.clone();changed[:,10:]=torch.randn_like(changed[:,10:])*100
    a=model(x);b=model(changed)
    assert torch.isfinite(a).all() and torch.equal(a[:,:10],b[:,:10])


@pytest.mark.parametrize('architecture',['FlatMamba','HierMamba','HierGRU'])
def test_matched_heads_full_state_and_encoder_initialization(architecture):
    a,ah=build(architecture,'Direct',42);b,bh=build(architecture,'Flow',42)
    assert ah['initial_state_sha256']==bh['initial_state_sha256']
    assert ah['encoder_initial_sha256']==bh['encoder_initial_sha256']
    assert ah['registered_parameters']==bh['registered_parameters']
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    assert a.query_head.readout[-1].bias is None


def test_fixed_components_preserve_parent_rng_and_frontend():
    torch.manual_seed(98);before=torch.get_rng_state().clone()
    cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    a,ah=build('FlatMamba','Direct',42);b,bh=build('HierMamba','Flow',42)
    assert torch.equal(before,torch.get_rng_state())
    if cuda is not None:assert all(torch.equal(x,y) for x,y in zip(cuda,torch.cuda.get_rng_state_all()))
    for k,v in a.frontend.state_dict().items():assert torch.equal(v,b.frontend.state_dict()[k])
    for k,v in a.history.state_dict().items():assert torch.equal(v,b.history.state_dict()[k])


@pytest.mark.parametrize('arm',ARMS)
def test_full_shape_initial_anchor_and_no_future_input(arm):
    model,h=build_arm(arm,42,'cpu');model.eval();p=synthetic()
    with torch.no_grad():q=model(*p)
    assert q.shape==(2,128) and torch.isfinite(q).all()
    assert torch.equal(q,p[-1][:,None].expand_as(q))
    assert model.query_cycles[0]==101 and model.query_cycles[-1]==5000
    with pytest.raises(ValueError,match='RAW_B100'):model(p[0][:,:99],*p[1:])


@pytest.mark.parametrize('mode',['Direct','Flow'])
def test_exact_anchor_query_grid_invariance_and_missing_corruption(mode):
    model,_=build('HierMamba',mode,3407,metadata_enabled=True);model.eval();activate_readout(model)
    p=synthetic();q=torch.tensor([100.,101.,150.,500.,5000.])
    with torch.no_grad():a=model(*p,query_cycles=q)
    assert torch.equal(a[:,0],p[-1])
    changed=[v.clone() for v in p]
    observed=p[3][:,:,:,None,:].expand_as(p[0]);changed[0][~observed]=float('nan');changed[1][~p[2]]=float('nan')
    with torch.no_grad():
        b=model(*changed,query_cycles=q)
        q2=torch.tensor([100.,101.,123.,150.,234.,500.,678.,5000.]);c=model(*p,query_cycles=q2)
    assert torch.equal(a,b)
    assert torch.allclose(a,c[:,[0,1,3,5,7]],atol=2e-7,rtol=2e-6)
    changed[0]=torch.where(observed,p[0]+.2,0.)
    with torch.no_grad():d=model(*changed,query_cycles=q)
    assert not torch.allclose(a[:,1:],d[:,1:],atol=1e-8,rtol=1e-8)


def test_unknown_metadata_budget_enforced_inside_model():
    p=synthetic();other=[v.clone() for v in p];other[4].fill_(1e6)
    a,_=build('HierMamba','Flow',42,metadata_enabled=False);a.eval();activate_readout(a)
    b,_=build('HierMamba','Flow',42,metadata_enabled=True);b.eval();activate_readout(b)
    with torch.no_grad():
        assert torch.equal(a(*p),a(*other))
        assert not torch.allclose(b(*p),b(*other))


def test_fixed_flow_has_semigroup_and_never_recomputes_context():
    head=MatchedQueryHead('Flow').double()
    z=torch.randn(3,64,dtype=torch.float64);M=torch.randn(3,2,dtype=torch.float64)
    context=head.make_context(z,M)
    one=head.evolve(z,context,torch.tensor([1.7],dtype=torch.float64))[:,0]
    first=head.evolve(z,context,torch.tensor([.4],dtype=torch.float64))[:,0]
    two=head.evolve(first,context,torch.tensor([1.3],dtype=torch.float64))[:,0]
    assert torch.allclose(one,two,atol=3e-14,rtol=3e-14)
    assert (context['rate']<0).all()
    assert torch.equal(head.evolve(z,context,0.)[:,0],z)


@pytest.mark.parametrize('mode',['Direct','Flow'])
def test_context_parameters_and_observed_inputs_have_gradient_paths(mode):
    model,_=build('HierMamba',mode,42,metadata_enabled=True);model.eval();activate_readout(model)
    p=synthetic(1);p[0].requires_grad_();p[1].requires_grad_();p[4].requires_grad_()
    out=model(*p);out[:,[1,16,64,127]].square().mean().backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() and bool(v.grad.abs().sum()>0) for v in (p[0],p[1],p[4]))
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters())
    assert all(bool(v.grad.abs().sum()>0) for v in model.query_head.context.parameters())


def test_metadata_dimension_three_adapter():
    model,h=build_arm('HierMamba_Flow_B',42,'cpu',metadata_dim=3);model.eval()
    with torch.no_grad():q=model(*synthetic(1,metadata_dim=3))
    assert q.shape==(1,128) and h['model_spec']['metadata_slots']==3


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_CPU_CUDA_complete_block_forward_and_gradients():
    torch.manual_seed(92);cpu=DenseMamba2().eval();gpu=copy.deepcopy(cpu).cuda().eval()
    a=torch.randn(2,13,64,requires_grad=True);b=a.detach().cuda().requires_grad_()
    ca=cpu(a);cb=gpu(b)
    ca.square().mean().backward();cb.square().mean().backward()
    assert torch.allclose(ca,cb.cpu(),atol=2e-5,rtol=2e-4)
    assert torch.allclose(a.grad,b.grad.cpu(),atol=2e-7,rtol=2e-3)
    for x,y in zip(cpu.parameters(),gpu.parameters()):assert torch.allclose(x.grad,y.grad.cpu(),atol=3e-7,rtol=3e-3)

"""Finite synthetic identities; no optimizer or data files."""
import pytest
import torch
from scripts.mode_query_flow.mode_query import ModeReader

def sample(arm='MQ-FLOW',seed=3407):
    torch.manual_seed(5)
    H=torch.randn(3,7,64);valid=torch.ones(3,7,dtype=torch.bool);valid[0,2]=False;valid[2]=False
    reference=torch.logspace(-.5,1.5,16)
    return ModeReader(arm,seed,reference),H,valid,reference[None].expand(3,-1).clone()

@pytest.mark.parametrize('arm',['MQ-FLOW','MQ-STATIC'])
def test_parameter_count(arm):
    r,*_=sample(arm);assert sum(p.numel() for p in r.parameters())==5136
    assert r.key.bias is None and r.value.bias is None

@pytest.mark.parametrize('seed',[3407,2024])
def test_initial_pair(seed):
    a,H,m,l=sample('MQ-FLOW',seed);b,_,_,_=sample('MQ-STATIC',seed)
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    assert torch.equal(a(H,m,l)[0],b(H,m,l)[0])

@pytest.mark.parametrize('arm',['MQ-FLOW','MQ-STATIC'])
def test_mask_and_empty(arm):
    r,H,m,l=sample(arm);s,d=r(H,m,l)
    assert torch.count_nonzero(d['attention'][~m[:,None].expand(-1,16,-1)])==0
    torch.testing.assert_close(d['attention'][:2].sum(-1),torch.ones(2,16))
    assert torch.count_nonzero(s[2])==0 and torch.count_nonzero(d['attention'][2])==0

@pytest.mark.parametrize('arm',['MQ-FLOW','MQ-STATIC'])
def test_invalid_poison(arm):
    r,H,m,l=sample(arm);a=r(H,m,l)[0];H[~m]=float('nan');assert torch.equal(a,r(H,m,l)[0])

@pytest.mark.parametrize('arm',['MQ-FLOW','MQ-STATIC'])
def test_visible_nonfinite_rejected(arm):
    r,H,m,l=sample(arm);H[0,0,0]=float('nan')
    with pytest.raises(ValueError):r(H,m,l)

@pytest.mark.parametrize('arm',['MQ-FLOW','MQ-STATIC'])
def test_rate_path(arm):
    r,H,m,l=sample(arm);l.requires_grad_();s,_=r(H,m,l)
    g=torch.autograd.grad(s.square().sum(),l,allow_unused=True)[0]
    if arm=='MQ-STATIC':assert g is None
    else:assert g is not None and torch.isfinite(g).all() and g.norm()>0

def test_mode_locality():
    r,H,m,l=sample();a,ad=r(H,m,l);l[:,4]*=2;b,bd=r(H,m,l)
    keep=torch.arange(16)!=4;assert torch.equal(a[:,keep],b[:,keep])
    assert torch.equal(ad['query'][:,keep],bd['query'][:,keep]);assert not torch.equal(a[:2,4],b[:2,4])

@pytest.mark.parametrize('arm',['MQ-FLOW','MQ-STATIC'])
def test_learned_gradients(arm):
    r,H,m,l=sample(arm);r(H,m,l)[0].square().sum().backward()
    for p in r.parameters():assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0

@pytest.mark.parametrize('arm',['MQ-FLOW','MQ-STATIC'])
def test_batch_split(arm):
    r,H,m,l=sample(arm);a=r(H,m,l)[0];b=torch.cat([r(H[i:i+1],m[i:i+1],l[i:i+1])[0] for i in range(3)])
    torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)

@pytest.mark.parametrize('arm',['MQ-FLOW','MQ-STATIC'])
def test_reload(arm):
    r,H,m,l=sample(arm);other,*_=sample(arm,2024);other.load_state_dict(r.state_dict())
    assert torch.equal(r(H,m,l)[0],other(H,m,l)[0])

def test_encoding_lipschitz():
    r,*_=sample();x=torch.randn(4,16);y=x+.02*torch.randn_like(x)
    assert ((r.phi(x)-r.phi(y)).norm(dim=-1)<=r.omega.square().sum().sqrt()*(x-y).abs()+1e-6).all()

def test_isolated_rng():
    torch.manual_seed(2);before=torch.get_rng_state().clone();ModeReader('MQ-FLOW',3407,torch.ones(16))
    assert torch.equal(before,torch.get_rng_state())

@pytest.mark.parametrize('bad',[0.,-1.,float('nan')])
def test_illegal_rates(bad):
    r,H,m,l=sample();l[0,0]=bad
    with pytest.raises(ValueError):r(H,m,l)

def test_static_sample_dependence():
    r,H,m,l=sample('MQ-STATIC');s,d=r(H,m,l)
    assert not torch.equal(s[0],s[1]);assert not torch.equal(d['attention'][0],d['attention'][1])

"""Finite, optimizer-free checks of the registered conditional head objective."""
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from scripts.source_transfer_meta.meta import partitions,meta_term,risk,head_outputs,counts


class TinyHead(nn.Module):
    def __init__(self):
        super().__init__();self.first=nn.Linear(3,2);self.last=nn.Linear(2,1)
    def forward(self,h,queries,cutoff):
        z=torch.tanh(self.first(h));anchor=self.last(z).squeeze(-1)
        q=(queries.to(h.dtype)-cutoff)/1000.
        return dict(queries=anchor[:,None]+torch.sin(z[:,0,None]*q[None]),anchor=anchor)


def fixture():
    torch.manual_seed(47);head=TinyHead().double();n=5
    cache=dict(main_summary=torch.randn(n,3,dtype=torch.float64),aux_summary=torch.randn(n,3,dtype=torch.float64),
        future_targets=torch.randn(n,3,dtype=torch.float64),future_mask=torch.tensor([[1,1,1],[1,0,1],[0,1,1],[1,1,0],[1,0,1]],dtype=torch.bool),
        anchor_targets=torch.randn(n,dtype=torch.float64),anchor_mask=torch.tensor([1,0,1,1,1],dtype=torch.bool),
        aux_anchor_targets=torch.randn(n,dtype=torch.float64),aux_anchor_mask=torch.tensor([1,1,0,1,1],dtype=torch.bool))
    return head,cache,torch.tensor([101,1000,5000]),np.array([0,0,1,1,0],dtype=bool)


def full_risk(head,cache,q):
    ix=slice(None)
    outputs=(head(cache['main_summary'],q,100),head(cache['aux_summary'],q,60))
    return risk(outputs,cache,ix,counts(cache))


def test_rotating_partition_and_independent_rng():
    d=np.array(['a','a','b','c','c','b']);sources=('a','b','c')
    ts=torch.get_rng_state().clone();ns=np.random.get_state();mask=np.ones((6,3),bool)
    selected=[]
    for update in range(6):
        p=partitions(d,sources,3407,update,0,mask);selected.append(p['heldout_domain'])
        assert p['usable'] and p['DOM'].sum()==p['MIX'].sum()
        assert not p['source_overlap']['DOM']
        assert np.array_equal(p['MIX'],partitions(d,sources,3407,update,0,mask)['MIX'])
    assert selected==['a','b','c','a','b','c']
    assert torch.equal(ts,torch.get_rng_state())
    after=np.random.get_state();assert ns[0]==after[0] and np.array_equal(ns[1],after[1]) and ns[2:]==after[2:]


def test_joint_skip_without_resampling():
    d=np.array(['a','a','b','b']);mask=np.zeros((4,3),bool);mask[:2]=True
    p=partitions(d,('a','b'),2024,0,0,mask)
    assert not p['usable'] and p['heldout_domain']=='a' and p['DOM'].sum()==p['MIX'].sum()==2
    only=partitions(['a']*4,('a','b'),2024,0,0,np.ones((4,3),bool))
    assert not only['usable'] and only['heldout_domain'] is None


def test_full_denominators_partition_identity_and_mask_before_square():
    h,c,q,b=fixture();params=dict(h.named_parameters());a=~torch.tensor(b);bb=~a;den=counts(c)
    A=risk(head_outputs(h,params,c,a,q,60),c,a,den);B=risk(head_outputs(h,params,c,bb,q,60),c,bb,den)
    torch.testing.assert_close(A+B,full_risk(h,c,q),rtol=1e-14,atol=1e-14)
    expected=full_risk(h,c,q)
    for values,mask in [('future_targets','future_mask'),('anchor_targets','anchor_mask'),('aux_anchor_targets','aux_anchor_mask')]:c[values][~c[mask]]=float('nan')
    actual=full_risk(h,c,q);torch.testing.assert_close(expected,actual,rtol=0,atol=0)
    assert all(torch.isfinite(g).all() for g in torch.autograd.grad(actual,tuple(h.parameters())))


def test_alpha_zero_value_and_gradient_identity():
    h,c,q,b=fixture();params=dict(h.named_parameters());base=full_risk(h,c,q)
    expected=torch.autograd.grad(base,tuple(params.values()))
    base=full_risk(h,c,q);term,record=meta_term(h,params,c,b,q,60,alpha=0.,diagnostics=True)
    assert float(term.detach())==0. and record['virtual_step_norm']==0.
    actual=torch.autograd.grad(base+term,tuple(params.values()))
    for x,y in zip(expected,actual):torch.testing.assert_close(x,y,rtol=1e-13,atol=1e-13)


def test_finite_difference_exact_second_order():
    h,c,q,b=fixture();params=dict(h.named_parameters());values=tuple(params.values())
    def objective():return full_risk(h,c,q)+meta_term(h,params,c,b,q,60)[0]
    expected=torch.autograd.grad(objective(),values);epsilon=1e-6
    for parameter,gradient in zip(values,expected):
        flat=parameter.view(-1)
        for i in range(flat.numel()):
            original=float(flat[i].detach())
            with torch.no_grad():flat[i]=original+epsilon
            right=float(objective().detach())
            with torch.no_grad():flat[i]=original-epsilon
            left=float(objective().detach())
            with torch.no_grad():flat[i]=original
            assert abs((right-left)/(2*epsilon)-float(gradient.view(-1)[i]))<2e-7


def test_meta_encoder_path_detached_and_base_preserved():
    h,c,q,b=fixture();encoder=nn.Linear(2,3).double();x=torch.randn(5,2,dtype=torch.float64)
    c['main_summary']=encoder(x);c['aux_summary']=encoder(2*x)
    base=full_risk(h,c,q);expected=torch.autograd.grad(base,tuple(encoder.parameters()),retain_graph=True)
    term,_=meta_term(h,dict(h.named_parameters()),c,b,q,60)
    actual=torch.autograd.grad(base+term,tuple(encoder.parameters()))
    for a,v in zip(actual,expected):torch.testing.assert_close(a,v,rtol=0,atol=0)


def test_no_mutation_of_weights_or_optimizer_state():
    h,c,q,b=fixture();params=dict(h.named_parameters());before=deepcopy(h.state_dict())
    opt=torch.optim.AdamW(h.parameters(),lr=3e-4);state=deepcopy(opt.state_dict())
    term,_=meta_term(h,params,c,b,q,60,diagnostics=True);torch.autograd.grad(term,tuple(params.values()))
    assert state==opt.state_dict()
    for name,value in h.state_dict().items():assert torch.equal(value,before[name])


def test_registered_budget_and_guard():
    from scripts.source_transfer_meta import common as c
    u=c.units();assert len(u)==32 and sum(r['action']=='new_train' for r in u)==16
    assert c.read(c.SPEC)['budget']['max_real_optimizer_updates']==64000
    assert c.read(c.SPEC)['budget']['max_virtual_inner_steps']==64000

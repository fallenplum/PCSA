"""Meaningful update-path tests before expensive real HCLD experiments."""
import copy
from pathlib import Path
import sys
import numpy as np
import pytest
import torch
from torch import nn
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'scripts')]
from hcld_common import (seed,query_grid,query_indices,query_labels,interpolate,masked_sse,
                        parameter_groups,save_resume,load_resume,state_sha)
from run_hcld import effective_update


class Small(nn.Module):
    def __init__(self,dropout=0.):
        super().__init__();self.soh=nn.Sequential(nn.Linear(100,16),nn.Dropout(dropout),nn.Linear(16,128))
        self.raw=nn.Linear(100,128);self.fusion=nn.Linear(256,128)
    def forward_branches(self,S,z100,RAW=None,observed=None):
        a=self.soh(S)+z100[:,None];b=self.raw(S)+z100[:,None]
        return dict(joint=a+self.fusion(torch.cat((a,b),-1)),soh=a,raw=b)


def data():
    seed(47017);mask=torch.rand(7,128)>.7;mask[0,:]=True;mask[4:6,:20]=False
    y=torch.randn(7,128);y[~mask]=float('nan')
    return dict(S=torch.randn(7,100),z100=torch.randn(7),target=y,mask=mask)


def test_weighted_microbatches_equal_one_full_update():
    d=data();seed(2024);a=Small();b=copy.deepcopy(a)
    oa=torch.optim.AdamW(parameter_groups(a),lr=3e-4);ob=torch.optim.AdamW(parameter_groups(b),lr=3e-4)
    ra=effective_update(a,oa,d,'H_ALIGN',1,microbatch=2);rb=effective_update(b,ob,d,'H_ALIGN',1,microbatch=7)
    assert ra['optimizer_steps']==rb['optimizer_steps']==1
    assert ra['microbatches']==4 and ra['valid_queries']==int(d['mask'].sum())
    for aa,bb in zip(a.parameters(),b.parameters()):torch.testing.assert_close(aa,bb,atol=2e-7,rtol=1e-6)
    assert all(int(x['step'])==1 for x in oa.state.values())


def test_no_query_labels_skips_update_even_with_invalid_nans():
    d=data();d['mask'].zero_();d['target'].fill_(float('nan'));m=Small();opt=torch.optim.AdamW(parameter_groups(m));before=state_sha(m)
    r=effective_update(m,opt,d,'H_ALIGN',1)
    assert r['optimizer_steps']==0 and not opt.state and state_sha(m)==before


def test_warmup_omits_fusion_updates_then_starts_once():
    d=data();m=Small();opt=torch.optim.AdamW(parameter_groups(m),lr=3e-4)
    before={n:p.clone() for n,p in m.fusion.named_parameters()}
    r=effective_update(m,opt,d,'H_FULL',30,microbatch=3)
    assert r['warmup'] and all(torch.equal(before[n],p) for n,p in m.fusion.named_parameters())
    assert all(p not in opt.state for p in m.fusion.parameters())
    r=effective_update(m,opt,d,'H_FULL',31,microbatch=3)
    assert not r['warmup'] and all(int(opt.state[p]['step'])==1 for p in m.fusion.parameters())
    assert all(int(opt.state[p]['step'])==2 for p in m.soh.parameters())


def test_resume_restores_model_adam_rng_loader_exactly(tmp_path):
    d=data();seed(42);m=Small(.1);o=torch.optim.AdamW(parameter_groups(m),lr=3e-4);g=torch.Generator().manual_seed(42)
    effective_update(m,o,d,'H_ALIGN',1,microbatch=3);torch.randperm(7,generator=g)
    p=tmp_path/'resume.pt';save_resume(p,m,o,g,1,1,[{'epoch':1}],identity='locked')
    expected_order=torch.randperm(7,generator=g)
    effective_update(m,o,d,'H_ALIGN',2,microbatch=3);expected=state_sha(m)
    other=Small(.1);oo=torch.optim.AdamW(parameter_groups(other),lr=3e-4);gg=torch.Generator()
    loaded=load_resume(p,other,oo,gg,'locked');actual_order=torch.randperm(7,generator=gg)
    effective_update(other,oo,d,'H_ALIGN',2,microbatch=3)
    assert torch.equal(expected_order,actual_order) and state_sha(other)==expected
    assert loaded['optimizer_updates']==1 and loaded['epoch']==1
    with pytest.raises(ValueError):load_resume(p,other,oo,gg,'another-lock')


def test_query_coordinate_rounding_and_dense_interpolation():
    expected=np.rint(np.linspace(100,4999,128)).astype(np.int64)
    assert np.array_equal(query_indices().numpy(),expected)
    assert (query_grid()!=query_indices()).any()
    linear=query_grid()[None,:]*.01+1.
    torch.testing.assert_close(interpolate(linear),torch.arange(100,5000)[None,:]*.01+1.,atol=6e-6,rtol=1e-6)
    y=torch.arange(5000)[None,:].float();mask=torch.ones_like(y,dtype=torch.bool)
    gathered,_=query_labels(y,mask);assert torch.equal(gathered[0],torch.tensor(expected,dtype=torch.float32))
    assert torch.equal(query_labels(y[:,100:],mask[:,100:])[0],gathered)


def test_invalid_masked_target_has_no_gradient_effect_and_valid_nonfinite_fails():
    x=torch.randn(2,128,requires_grad=True);y=torch.randn(2,128);v=torch.rand(2,128)>.4
    a=masked_sse(x,y,v);ga=torch.autograd.grad(a,x)[0]
    y[~v]=float('nan');b=masked_sse(x,y,v);gb=torch.autograd.grad(b,x)[0]
    assert torch.equal(a,b) and torch.equal(ga,gb)
    y[v]=float('nan')
    with pytest.raises(ValueError):masked_sse(x,y,v)


def test_bias_and_norm_no_weight_decay():
    m=nn.Sequential(nn.Linear(100,10),nn.LayerNorm(10),nn.Linear(10,128))
    group=parameter_groups(m);yes={n for g in group if g['weight_decay'] for n in g['parameter_names']}
    no={n for g in group if not g['weight_decay'] for n in g['parameter_names']}
    assert yes=={'0.weight','2.weight'} and no=={'0.bias','1.weight','1.bias','2.bias'}


def test_matched_controls_share_common_initial_tensors():
    from hcld_factory import create_model
    reference=create_model('H_FULL',42).state_dict()
    for variant in ('B_S','B_R','B_CAT','H_FIXED','H_ALIGN'):
        m=create_model(variant,42)
        for name,value in m.state_dict().items():
            if name in reference and value.shape==reference[name].shape:
                assert torch.equal(value,reference[name]),(variant,name)


def test_native_auxiliary_objective_uses_effective_batch_denominators():
    class NativeAux(Small):
        def auxiliary_loss_terms(self,branches,target,valid):
            recovery=masked_sse(branches['raw'],target,valid)
            alignment=torch.where(valid.any(-1),branches['joint'].square().mean(-1),0.).sum()
            return dict(recovery_sum=recovery,recovery_count=valid.sum(),alignment_sum=alignment,
                        alignment_count=valid.any(-1).sum(),recovery_weight=100.,alignment_weight=10.)
    d=data();d['mask'][6].zero_();d['target'][6].fill_(float('nan'))
    a=NativeAux();b=copy.deepcopy(a)
    oa=torch.optim.AdamW(parameter_groups(a),lr=3e-4);ob=torch.optim.AdamW(parameter_groups(b),lr=3e-4)
    ra=effective_update(a,oa,d,'B_BMF',1,microbatch=2);rb=effective_update(b,ob,d,'B_BMF',1,microbatch=7)
    assert ra['optimizer_steps']==rb['optimizer_steps']==1
    assert ra['native_aux_loss']==pytest.approx(rb['native_aux_loss'],rel=1e-6)
    for aa,bb in zip(a.parameters(),b.parameters()):
        # Compare gradients directly: FP32 reduction order changes near-zero
        # derivatives, which Adam/eps can amplify in the final parameter step.
        torch.testing.assert_close(aa.grad,bb.grad,atol=1e-7,rtol=2e-5)
        torch.testing.assert_close(aa,bb,atol=2e-6,rtol=1e-5)


def test_model_factory_preserves_caller_rng_streams():
    from hcld_factory import create_model
    seed(3407);cpu=torch.get_rng_state().clone()
    cuda=[s.clone() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else []
    _=create_model('H_FIXED',2024)
    assert torch.equal(torch.get_rng_state(),cpu)
    if cuda:
        assert all(torch.equal(a,b) for a,b in zip(cuda,torch.cuda.get_rng_state_all()))


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable; formal CUDA recovery gate remains unverified')
def test_cuda_dropout_optimizer_resume_is_exact(tmp_path):
    batch={k:v.to('cuda:0') for k,v in data().items()};seed(42)
    model=Small(.1).to('cuda:0');optimizer=torch.optim.AdamW(parameter_groups(model),lr=3e-4)
    generator=torch.Generator().manual_seed(42)
    effective_update(model,optimizer,batch,'H_ALIGN',1,microbatch=3)
    path=tmp_path/'cuda_resume.pt';save_resume(path,model,optimizer,generator,1,1,[],identity='cuda-locked')
    effective_update(model,optimizer,batch,'H_ALIGN',2,microbatch=3);expected=state_sha(model)
    restored=Small(.1).to('cuda:0');other=torch.optim.AdamW(parameter_groups(restored),lr=3e-4)
    load_resume(path,restored,other,generator,'cuda-locked')
    effective_update(restored,other,batch,'H_ALIGN',2,microbatch=3)
    assert state_sha(restored)==expected
    assert all(int(value['step'])==2 for value in other.state.values())

"""Synthetic engineering checks only: no fit, labels or optimizer updates."""
import copy
import pytest
import torch
from src.models.battery_mamba_prefix_future import model as old
from src.models.mamba_flow_v2 import model as new


@pytest.fixture(autouse=True)
def numerical_policy():
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(4)


def synthetic(batch=1,device='cpu',metadata_dim=2):
    g=torch.Generator().manual_seed(2718)
    raw=torch.randn(batch,100,2,3,150,generator=g)
    S=torch.randn(batch,100,generator=g)
    sm=torch.rand(batch,100,generator=g)>.1;sm[:,99]=True
    pm=torch.rand(batch,100,2,150,generator=g)>.15
    # A genuine all-missing interior record exercises the legacy mask order.
    sm[:,17]=False;pm[:,17]=False
    M=torch.randn(batch,metadata_dim,generator=g);anchor=torch.randn(batch,generator=g)
    return [v.to(device) for v in (raw,S,sm,pm,M,anchor)]


def activate_readout(model):
    head=model.base.query_head if hasattr(model,'base') else model.query_head
    with torch.no_grad():head.readout[-1].weight.copy_(torch.linspace(-.03,.03,128,device=head.readout[-1].weight.device)[None])


def scan_arguments():
    g=torch.Generator().manual_seed(25)
    x=torch.randn(2,13,3,5,generator=g,dtype=torch.float64,requires_grad=True)
    dt=(torch.rand(2,13,3,generator=g,dtype=torch.float64)*.2).requires_grad_()
    A=(-torch.rand(3,generator=g,dtype=torch.float64)).requires_grad_()
    B=torch.randn(2,13,4,generator=g,dtype=torch.float64,requires_grad=True)
    C=torch.randn(2,13,4,generator=g,dtype=torch.float64,requires_grad=True)
    D=torch.randn(3,generator=g,dtype=torch.float64,requires_grad=True)
    return x,dt,A,B,C,D


def test_actual_ssd_sequence_final_readout_and_gradients_match_recurrence():
    x,dt,A,B,C,D=scan_arguments();args=(x,dt,A,B,C,D)
    states=new.all_ssd_states(x,dt,A,B)
    ref=new.serial_ssd_states_reference(x,dt,A,B)
    final=new.final_ssd_state(x,dt,A,B)
    torch.testing.assert_close(states,ref,atol=2e-12,rtol=2e-12)
    torch.testing.assert_close(final,ref[:,-1],atol=2e-12,rtol=2e-12)
    observed=(states*C[:,:,None,None,:]).sum(-1)+D[None,None,:,None]*x
    torch.testing.assert_close(observed,old.dense_ssd(*args),atol=2e-12,rtol=2e-12)
    a=torch.autograd.grad(states.square().mean()+final.square().mean(),args[:4],retain_graph=True)
    b=torch.autograd.grad(ref.square().mean()+ref[:,-1].square().mean(),args[:4])
    for u,v in zip(a,b):torch.testing.assert_close(u,v,atol=2e-12,rtol=2e-12)


@pytest.mark.parametrize('seed',[42,3407])
@pytest.mark.parametrize('head',['Direct','Flow'])
@pytest.mark.parametrize('metadata_dim',[2,3])
def test_P1_is_exact_legacy_model_init_and_forward(seed,head,metadata_dim):
    a,ah=new.build('HierGRU_'+head+'_B',seed,metadata_dim=metadata_dim)
    b,bh=old.build('HierGRU',head,seed,metadata_enabled=True,metadata_dim=metadata_dim)
    assert ah==bh
    assert list(a.state_dict())==list(b.state_dict())
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    a.eval();b.eval();activate_readout(a);activate_readout(b)
    with torch.no_grad():assert torch.equal(a(*synthetic(metadata_dim=metadata_dim)),b(*synthetic(metadata_dim=metadata_dim)))


def test_matched_P2_init_hashes_parameter_count_and_parent_rng():
    torch.manual_seed(87);rng=torch.get_rng_state().clone()
    a,ah=new.build('Mamba_SSMCarry_A',42);b,bh=new.build('Mamba_SSMBypass_A',42)
    _,oh=old.build('HierMamba','Flow',42)
    assert torch.equal(rng,torch.get_rng_state())
    assert ah['initial_state_sha256']==bh['initial_state_sha256']
    assert ah['registered_parameters']==bh['registered_parameters']==153616
    assert sum(p.numel() for p in a.state_driver.parameters())==19240
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    assert ah['encoder_initial_sha256']==oh['encoder_initial_sha256']
    assert ah['head_initial_sha256']==oh['head_initial_sha256']
    assert ah['model_spec']['missing_slot_recurrence_skipping_introduced'] is False


def test_exposing_block_keeps_observed_outputs_and_all_gradients_exact():
    torch.manual_seed(7);base=old.DenseMamba2().double().eval()
    expose=copy.deepcopy(base);expose.__class__=new.StateExposingMamba2
    x=torch.randn(2,19,64,dtype=torch.float64,requires_grad=True)
    xx=x.detach().clone().requires_grad_()
    a=base(x);b,ctx=expose(xx,return_state=True)
    assert torch.equal(a,b)
    assert ctx['state100'].shape==(2,8,16,16)
    a.square().mean().backward();b.square().mean().backward()
    assert torch.equal(x.grad,xx.grad)
    for p,q in zip(base.parameters(),expose.parameters()):assert torch.equal(p.grad,q.grad)
    states=new.serial_ssd_states_reference(ctx['x'],ctx['delta'],ctx['A'],ctx['B'])
    torch.testing.assert_close(ctx['state100'],states[:,-1],atol=2e-12,rtol=2e-12)


def test_exposure_preserves_legacy_encoder_mask_and_pooling():
    p=synthetic();a,_=new.build('Mamba_SSMCarry_A',42);b,_=old.build('HierMamba','Direct',42)
    a.eval();b.eval()
    with torch.no_grad():
        z,h,m,ctx=a.encode_prefix_state(*p[:-1]);zz,hh,mm=b.encode_prefix(*p[:-1])
    assert torch.equal(z,zz) and torch.equal(h,hh) and torch.equal(m,mm)
    assert torch.equal(h[:,17],torch.zeros_like(h[:,17]))
    # Legacy SSM does update at the masked record: no new skip semantics.
    states=new.serial_ssd_states_reference(ctx['x'],ctx['delta'],ctx['A'],ctx['B'])
    assert not torch.equal(states[:,17],states[:,16])
    torch.testing.assert_close(ctx['state100'],states[:,-1],atol=2e-7,rtol=2e-6)


def test_fixed_context_positive_flow_semigroup_and_rank_one_factors():
    torch.manual_seed(72);driver=new.LowRankStateDriver().double()
    z=torch.randn(2,64,dtype=torch.float64);A=torch.randn(8,dtype=torch.float64)
    ctx=driver(z,A);state=torch.randn(2,8,16,16,dtype=torch.float64)
    assert torch.isfinite(ctx['Lambda']).all() and (ctx['Lambda']>0).all()
    assert torch.equal(new.evolve_state(state,ctx,0.)[:,0],state)
    one=new.evolve_state(state,ctx,1.7)[:,0]
    first=new.evolve_state(state,ctx,.4)[:,0]
    two=new.evolve_state(first,ctx,1.3)[:,0]
    torch.testing.assert_close(one,two,atol=3e-14,rtol=3e-14)
    for key in ['P','Sinf']:
        singular=torch.linalg.svdvals(ctx[key])
        assert (singular[...,1:]<1e-14).all()


def test_full_vs_contracted_state_output_and_gradient_equivalence_float64():
    g=torch.Generator().manual_seed(15)
    state=torch.randn(2,8,16,16,generator=g,dtype=torch.float64,requires_grad=True)
    target=torch.randn(2,8,16,16,generator=g,dtype=torch.float64,requires_grad=True)
    rate=torch.rand(2,8,generator=g,dtype=torch.float64,requires_grad=True)
    C=torch.randn(2,16,generator=g,dtype=torch.float64,requires_grad=True)
    projection=torch.randn(128,64,generator=g,dtype=torch.float64,requires_grad=True)
    ctx={'Sinf':target,'Lambda':rate};tau=torch.tensor([0.,.001,.2,1.,4.9],dtype=torch.float64)
    full=((new.evolve_state(state,ctx,tau)-state[:,None])*C[:,None,None,None,:]).sum(-1)
    contracted=new.contracted_state_increment(state,ctx,C,tau)
    a=full.flatten(-2)@projection;b=contracted.flatten(-2)@projection
    torch.testing.assert_close(a,b,atol=2e-13,rtol=2e-13)
    args=(state,target,rate,C,projection)
    ag=torch.autograd.grad(a.square().mean(),args,retain_graph=True)
    bg=torch.autograd.grad(b.square().mean(),args)
    for u,v in zip(ag,bg):torch.testing.assert_close(u,v,atol=3e-13,rtol=3e-13)


def test_null_C100_state_directions_are_unobservable():
    torch.manual_seed(16)
    state=torch.randn(2,8,16,16,dtype=torch.float64)
    C=torch.randn(2,16,dtype=torch.float64);direction=torch.randn_like(state)
    direction=direction-(direction*C[:,None,None]).sum(-1,keepdim=True)/C.square().sum(-1)[:,None,None,None]*C[:,None,None]
    ctx={'Sinf':torch.randn_like(state),'Lambda':torch.rand(2,8,dtype=torch.float64)}
    a=new.contracted_state_increment(state,ctx,C,torch.tensor([.2,1.7],dtype=torch.float64))
    b=new.contracted_state_increment(state+direction,ctx,C,torch.tensor([.2,1.7],dtype=torch.float64))
    torch.testing.assert_close(a,b,atol=2e-14,rtol=2e-14)


@pytest.mark.parametrize('arm',['Mamba_SSMCarry_A','Mamba_SSMBypass_A'])
def test_P2_shape_anchor_mask_raw_influence_query_consistency_and_A_budget(arm):
    model,h=new.build(arm,3407);model.eval();p=synthetic();activate_readout(model)
    q=torch.tensor([100.,101.,150.,500.,5000.])
    with torch.no_grad():a,ctx=model(*p,query_cycles=q,return_context=True)
    assert a.shape==(1,5) and torch.isfinite(a).all() and torch.equal(a[:,0],p[-1])
    assert ctx['S_init'].shape==(1,8,16,16)
    changed=[v.clone() for v in p]
    observed=p[3][:,:,:,None,:].expand_as(p[0]);changed[0][~observed]=float('nan');changed[1][~p[2]]=float('nan')
    changed[4].fill_(1e6)
    with torch.no_grad():
        b=model(*changed,query_cycles=q)
        order=torch.tensor([4,2,2,0,1,3]);c=model(*p,query_cycles=q[order])
        union=torch.unique(torch.cat((q,torch.arange(100.,5001.,31.))))
        u=model(*p,query_cycles=union)
        standard=model(*p)
    assert torch.equal(a,b)
    torch.testing.assert_close(c,a[:,order],atol=2e-7,rtol=2e-6)
    torch.testing.assert_close(a,u[:,torch.searchsorted(union,q)],atol=2e-7,rtol=2e-6)
    assert standard.shape==(1,128)
    changed[0]=torch.where(observed,p[0]+.2,0.)
    with torch.no_grad():d=model(*changed,query_cycles=q)
    assert not torch.allclose(a[:,1:],d[:,1:],atol=1e-8,rtol=1e-8)


def test_actual_carry_branch_and_active_driver_readout_gradient_paths():
    model,_=new.build('Mamba_SSMCarry_A',42);model.eval();activate_readout(model)
    p=synthetic();p[0].requires_grad_();p[1].requires_grad_()
    q,ctx=model(*p,return_context=True);ctx['actual_state100'].retain_grad()
    q[:,[1,16,64,127]].square().mean().backward()
    assert ctx['actual_state100'].grad is not None and ctx['actual_state100'].grad.abs().sum()>0
    for module in [model.state_driver,model.base.query_head.context]:
        for value in module.parameters():
            assert value.grad is not None and torch.isfinite(value.grad).all() and value.grad.abs().sum()>0
    for value in [p[0],p[1],model.base.history[-1].mixer.A_log]:
        assert value.grad is not None and torch.isfinite(value.grad).all() and value.grad.abs().sum()>0
    # Capacity control retains the encoder memory through z100/C100/A_log;
    # only its explicit additive S100 branch is absent.
    bypass,_=new.build('Mamba_SSMBypass_A',42);bypass.eval()
    with torch.no_grad():
        _,bc=bypass(*synthetic(),return_context=True)
    assert torch.equal(bc['S_init'],bc['P'])
    torch.testing.assert_close(ctx['S_init'].detach(),ctx['P'].detach()+ctx['actual_state100'].detach(),atol=0,rtol=0)


def test_initial_readout_zero_then_conditional_gradients_activate_without_optimizer():
    model,_=new.build('Mamba_SSMCarry_A',42);model.eval();p=synthetic()
    q=model(*p);assert torch.equal(q,p[-1][:,None].expand_as(q))
    q.sum().backward()
    assert model.state_driver.output.weight.grad.abs().sum()==0
    model.zero_grad(set_to_none=True);activate_readout(model)
    model(*p).square().mean().backward()
    assert model.state_driver.output.weight.grad.abs().sum()>0


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_CPU_CUDA_observed_state_output_and_gradients():
    torch.manual_seed(92);cpu=new.StateExposingMamba2().eval();gpu=copy.deepcopy(cpu).cuda().eval()
    a=torch.randn(2,13,64,requires_grad=True);b=a.detach().cuda().requires_grad_()
    ca,cc=cpu(a,return_state=True);ga,gc=gpu(b,return_state=True)
    loss=ca.square().mean()+cc['state100'].square().mean();gloss=ga.square().mean()+gc['state100'].square().mean()
    loss.backward();gloss.backward()
    torch.testing.assert_close(ca,ga.cpu(),atol=2e-5,rtol=2e-4)
    torch.testing.assert_close(cc['state100'],gc['state100'].cpu(),atol=2e-7,rtol=2e-4)
    torch.testing.assert_close(a.grad,b.grad.cpu(),atol=2e-7,rtol=2e-3)
    for x,y in zip(cpu.parameters(),gpu.parameters()):torch.testing.assert_close(x.grad,y.grad.cpu(),atol=3e-7,rtol=3e-3)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_CUDA_complete_P2_bfloat16_scan_state_and_flow_stay_float32():
    model,_=new.build('Mamba_SSMCarry_A',42,'cuda');model.eval();activate_readout(model)
    p=synthetic(device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        q,ctx=model(*p,return_context=True)
        q.square().mean().backward()
    assert q.dtype==torch.float32 and torch.isfinite(q).all()
    for key in ['Lambda','P','Sinf','S_init','actual_state100','C100']:assert ctx[key].dtype==torch.float32
    assert all(v.grad is None or torch.isfinite(v.grad).all() for v in model.parameters())


def test_rejects_unregistered_arm_future_prefix_and_negative_queries():
    with pytest.raises(ValueError,match='UNREGISTERED'):new.build('unregistered',42)
    model,_=new.build('Mamba_SSMCarry_A',42);p=synthetic()
    with pytest.raises(ValueError,match='RAW_B100'):model(p[0][:,:99],*p[1:])
    with pytest.raises(ValueError,match='AT_OR_AFTER'):model(*p,query_cycles=torch.tensor([99.]))

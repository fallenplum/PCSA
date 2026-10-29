"""Pre-fit synthetic QSR checks. All optimizer update counts are exactly zero."""
import copy
import numpy as np
import pytest
import torch
from src.models.mamba_query_observability import model as qsr
from src.models.mamba_flow_v2 import model as v2
from src.models.battery_mamba_prefix_future import model as old


@pytest.fixture(autouse=True)
def policy():
    torch.set_num_threads(4);torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False


def synthetic(batch=1,metadata_dim=2,device='cpu'):
    g=torch.Generator().manual_seed(2718)
    raw=torch.randn(batch,100,2,3,150,generator=g);S=torch.randn(batch,100,generator=g)
    sm=torch.rand(batch,100,generator=g)>.1;sm[:,99]=True
    pm=torch.rand(batch,100,2,150,generator=g)>.15
    sm[:,17]=False;pm[:,17]=False
    M=torch.randn(batch,metadata_dim,generator=g);a=torch.randn(batch,generator=g)
    return [v.to(device) for v in (raw,S,sm,pm,M,a)]


def activate(net):
    with torch.no_grad():net.base.query_head.readout[-1].weight.copy_(torch.linspace(-.03,.03,128,device=net.base.query_head.readout[-1].weight.device)[None])


def mathematical_context(net,seed=11):
    g=torch.Generator().manual_seed(seed);dtype=next(net.parameters()).dtype
    z=torch.randn(2,64,generator=g,dtype=dtype,requires_grad=True)
    S=torch.randn(2,8,16,16,generator=g,dtype=dtype,requires_grad=True)
    C=torch.randn(2,16,generator=g,dtype=dtype,requires_grad=True)
    M=torch.zeros(2,net.metadata_dim,dtype=dtype)
    ssm={'state100':S,'C100':C,'A_log':net.base.history[-1].mixer.A_log}
    return net.make_context(z,M,ssm,U_metadata=M),(z,S,C)


@pytest.mark.parametrize('budget',['A','B'])
@pytest.mark.parametrize('metadata_dim',[2,3])
def test_all_three_arms_share_graph_initialization_and_V2_components(budget,metadata_dim):
    torch.manual_seed(47);before=torch.get_rng_state().clone()
    nets=[qsr.build('QSR_'+mode+'_'+budget,42,metadata_dim=metadata_dim) for mode in ('FULL','PROJECTED','BYPASS')]
    assert torch.equal(before,torch.get_rng_state())
    _,prior=v2.build('Mamba_SSMCarry_A',42,metadata_dim=metadata_dim)
    hashes=[h for _,h in nets]
    assert len({h['initial_state_sha256'] for h in hashes})==1
    assert len({h['registered_parameters'] for h in hashes})==1
    assert hashes[0]['registered_parameters']==(170768 if metadata_dim==2 else 171280)
    assert hashes[0]['encoder_initial_sha256']==prior['encoder_initial_sha256']
    assert hashes[0]['state_driver_initial_sha256']==prior['state_driver_initial_sha256']
    assert hashes[0]['head_initial_sha256']==prior['head_initial_sha256']
    assert all(torch.equal(v,nets[1][0].state_dict()[k]) for k,v in nets[0][0].state_dict().items())


def test_new_wrapper_keeps_observed_encoder_tokens_state_and_mask_identical_to_V2():
    net,_=qsr.build('QSR_FULL_B',42);prior,_=v2.build('Mamba_SSMCarry_A',42)
    net.eval();prior.eval();p=synthetic()
    with torch.no_grad():
        z,h,M,ssm=net.encode_prefix_state(*p[:-1]);zz,hh,MM,oldssm=prior.encode_prefix_state(*p[:-1])
    assert torch.equal(z,zz) and torch.equal(h,hh) and torch.equal(M,MM)
    for key in ['state100','x','delta','A','B','C','pre_gate_observed_output']:assert torch.equal(ssm[key],oldssm[key])
    states=v2.serial_ssd_states_reference(ssm['x'],ssm['delta'],ssm['A'],ssm['B'])
    torch.testing.assert_close(ssm['state100'],states[:,-1],atol=2e-7,rtol=2e-6)
    assert not torch.equal(states[:,17],states[:,16])
    assert torch.equal(h[:,17],torch.zeros_like(h[:,17]))


def test_actual_SSD_state_FP64_independent_serial_and_gradients():
    g=torch.Generator().manual_seed(92)
    x=torch.randn(2,13,3,5,generator=g,dtype=torch.float64,requires_grad=True)
    dt=(torch.rand(2,13,3,generator=g,dtype=torch.float64)*.2).requires_grad_()
    A=(-torch.rand(3,generator=g,dtype=torch.float64)).requires_grad_()
    B=torch.randn(2,13,4,generator=g,dtype=torch.float64,requires_grad=True)
    reference=x.new_zeros(2,3,5,4)
    for k in range(13):reference=torch.exp(dt[:,k]*A)[...,None,None]*reference+dt[:,k,:,None,None]*x[:,k,:,:,None]*B[:,k,None,None,:]
    actual=v2.final_ssd_state(x,dt,A,B)
    torch.testing.assert_close(actual,reference,atol=2e-12,rtol=2e-12)
    args=(x,dt,A,B)
    ag=torch.autograd.grad(actual.square().mean(),args,retain_graph=True)
    bg=torch.autograd.grad(reference.square().mean(),args)
    for a,b in zip(ag,bg):torch.testing.assert_close(a,b,atol=2e-12,rtol=2e-12)


@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_strict_C_projection_zero_tiny_and_orthogonal_U_finite_gradients(dtype):
    torch.manual_seed(4)
    C=torch.randn(3,16,dtype=dtype);C[0]=0.;C[1]*=1e-12;C.requires_grad_()
    U=torch.randn(3,2,8,16,dtype=dtype,requires_grad=True)
    S=torch.randn(3,8,16,16,dtype=dtype,requires_grad=True)
    unit,norm=qsr.C_geometry(C);perp,nn=qsr.orthogonal_query_directions(U,C)
    parallel=qsr.parallel_state(S,C)
    tol=5e-7 if dtype==torch.float32 else 3e-15
    assert torch.equal(norm,nn) and torch.equal(unit[0],torch.zeros_like(unit[0]))
    assert torch.equal(perp[0],torch.zeros_like(perp[0])) and torch.equal(parallel[0],torch.zeros_like(parallel[0]))
    assert norm[1]>0
    torch.testing.assert_close((perp*unit[:,None,None]).sum(-1),torch.zeros(3,2,8,dtype=dtype),atol=tol,rtol=0)
    torch.testing.assert_close((S*C[:,None,None]).sum(-1),(parallel*C[:,None,None]).sum(-1),atol=tol,rtol=tol)
    (perp.square().sum()+parallel.square().sum()+norm.sum()).backward()
    for v in [C,U,S]:assert v.grad is not None and torch.isfinite(v.grad).all()
    # No <=epsilon branch: arbitrarily small nonzero C retains its direction.
    tiny=torch.full((1,16),1e-30,dtype=dtype)
    direction,n=qsr.C_geometry(tiny)
    assert torch.isfinite(direction).all() and n.item()>0
    torch.testing.assert_close(direction,torch.full_like(direction,.25),atol=tol,rtol=tol)


@pytest.mark.parametrize('mode',['FULL','PROJECTED','BYPASS'])
def test_three_basis_matches_full_state_formula_and_gradients_FP64(mode):
    net,_=qsr.build('QSR_'+mode+'_A',42);net=net.double()
    ctx,inputs=mathematical_context(net)
    tau=torch.tensor([0.,.001,.2,1.,4.9],dtype=torch.float64)
    state=v2.evolve_state(ctx['S_init'],ctx,tau)
    Cq=qsr.query_C(ctx,tau)
    explicit=(state*Cq[:,:,:,None,:]).sum(-1)-(ctx['S_init']*ctx['C100'][:,None,None,:]).sum(-1)[:,None]
    compact=qsr.query_state_increment(ctx,tau)
    torch.testing.assert_close(explicit,compact,atol=2e-12,rtol=2e-12)
    args=(*inputs,net.state_driver.output.weight,net.query_projection.weight,net.base.history[-1].mixer.A_log)
    ag=torch.autograd.grad(explicit.square().mean(),args,retain_graph=True,allow_unused=True)
    bg=torch.autograd.grad(compact.square().mean(),args,allow_unused=True)
    for a,b in zip(ag,bg):
        assert (a is None)==(b is None)
        if a is not None:torch.testing.assert_close(a,b,atol=2e-12,rtol=2e-12)


@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_FULL_PROJECTED_CFIX_bitwise_outputs_and_all_parameter_gradients(dtype):
    a,_=qsr.build('QSR_FULL_A',42);b,_=qsr.build('QSR_PROJECTED_A',42)
    a=a.to(dtype).eval();b=b.to(dtype).eval();activate(a);activate(b)
    p=synthetic();p=[v.to(dtype) if v.is_floating_point() else v for v in p]
    aa=a(*p,fixed_C=True);bb=b(*p,fixed_C=True)
    assert torch.equal(aa,bb)
    aa.square().mean().backward();bb.square().mean().backward()
    for (name,x),(other,y) in zip(a.named_parameters(),b.named_parameters()):
        assert name==other and (x.grad is None)==(y.grad is None)
        if x.grad is not None:assert torch.equal(x.grad,y.grad),name


def test_CFIX_shared_C0_is_bitwise_at_exact_zero_and_tiny_C():
    a,_=qsr.build('QSR_FULL_A',42);b,_=qsr.build('QSR_PROJECTED_A',42)
    for scale in [0.,1e-30,1e-12,1.]:
        ca,_=mathematical_context(a);cb,_=mathematical_context(b)
        C=ca['C100'].detach()*scale
        z=ca['z100'];ssm={'state100':ca['actual_state100'],'C100':C,'A_log':a.base.history[-1].mixer.A_log}
        M=torch.zeros(2,2)
        ca=a.make_context(z,M,ssm);cb=b.make_context(z,M,ssm)
        x=qsr.query_state_increment(ca,[0.,.1,4.9],fixed_C=True)
        y=qsr.query_state_increment(cb,[0.,.1,4.9],fixed_C=True)
        assert torch.equal(x,y) and torch.isfinite(x).all()


def test_FULL_CFIX_matches_original_V2_Carry_function_and_readout_order():
    net,_=qsr.build('QSR_FULL_A',42);prior,_=v2.build('Mamba_SSMCarry_A',42)
    net.eval();prior.eval();activate(net);activate(prior);p=synthetic()
    queries=torch.tensor([100.,101.,150.,500.,1000.,5000.])
    with torch.no_grad():a=net(*p,query_cycles=queries,fixed_C=True);b=prior(*p,query_cycles=queries)
    torch.testing.assert_close(a,b,atol=2e-7,rtol=2e-6)


def test_zero_U_reduces_to_CFIX_and_query_C_start_boundary():
    net,_=qsr.build('QSR_FULL_A',42);net=net.double()
    with torch.no_grad():net.query_projection.weight.zero_();net.query_projection.bias.zero_()
    ctx,_=mathematical_context(net);tau=torch.tensor([0.,.1,1.,4.9],dtype=torch.float64)
    a=qsr.query_state_increment(ctx,tau);b=qsr.query_state_increment(ctx,tau,fixed_C=True)
    assert torch.equal(a,b)
    C=qsr.query_C(ctx,tau)
    assert torch.equal(C[:,0],ctx['C100'][:,None,:].expand(-1,8,-1))
    assert torch.equal(C,qsr.query_C(ctx,tau,fixed_C=True))


def test_FULL_PROJECTED_extra_memory_is_transient_and_not_all_state_observable():
    full,_=qsr.build('QSR_FULL_A',42);proj,_=qsr.build('QSR_PROJECTED_A',42)
    full=full.double();proj=proj.double()
    a,inputs=mathematical_context(full);b,_=mathematical_context(proj)
    tau=torch.tensor([0.,.1,1.,4.9,10000.],dtype=torch.float64)
    actual=qsr.query_state_increment(a,tau)-qsr.query_state_increment(b,tau)
    perp=inputs[1]-qsr.parallel_state(inputs[1],inputs[2])
    deltaC=qsr.query_C(a,tau)-qsr.query_C(a,tau,fixed_C=True)
    expected=torch.exp(-tau[None,:,None]*a['Lambda'][:,None,:])[...,None]*(perp[:,None]*deltaC[:,:,:,None,:]).sum(-1)
    torch.testing.assert_close(actual,expected,atol=2e-12,rtol=2e-12)
    assert torch.equal(actual[:,0],torch.zeros_like(actual[:,0]))
    assert actual[:,1:4].abs().max()>1e-6
    assert actual[:,-1].abs().max()<1e-12
    # Three vectors/head span <=3 of N16; a jointly orthogonal perturbation
    # must be invisible when z/C/driver/U are held fixed.
    basis=a['basis'].permute(0,2,3,1)
    Q,_=torch.linalg.qr(basis)
    torch.manual_seed(22);change=torch.randn_like(inputs[1])
    coords=torch.einsum('bhpn,bhnk->bhpk',change,Q)
    change=change-torch.einsum('bhpk,bhnk->bhpn',coords,Q)
    ssm={'state100':inputs[1]+change,'C100':inputs[2],'A_log':full.base.history[-1].mixer.A_log}
    other=full.make_context(inputs[0],torch.zeros(2,2,dtype=torch.float64),ssm)
    torch.testing.assert_close(qsr.query_state_increment(a,tau),qsr.query_state_increment(other,tau),atol=2e-12,rtol=2e-12)


@pytest.mark.parametrize('arm',qsr.ARMS)
def test_complete_shape_anchor_mask_query_reorder_repeat_and_chunk_consistency(arm):
    net,_=qsr.build(arm,3407);net.eval();activate(net);p=synthetic()
    q=torch.tensor([100.,101.,150.,500.,5000.])
    with torch.no_grad():a,ctx=net(*p,query_cycles=q,return_context=True)
    assert torch.equal(a[:,0],p[-1]) and torch.isfinite(a).all()
    altered=[v.clone() for v in p];observed=p[3][:,:,:,None,:].expand_as(p[0])
    altered[0][~observed]=float('nan');altered[1][~p[2]]=float('nan')
    q64=torch.as_tensor(np.rint(np.linspace(101,5000,64)),dtype=torch.float32)
    union=torch.unique(torch.cat((q64,net.query_cycles.float(),q)))
    with torch.no_grad():
        masked=net(*altered,query_cycles=q)
        order=torch.tensor([4,2,2,0,1,3]);reorder=net.queries_from_context(ctx,p[-1],q[order])
        u=net.queries_from_context(ctx,p[-1],union)
        chunks=torch.cat([net.queries_from_context(ctx,p[-1],q[:2]),net.queries_from_context(ctx,p[-1],q[2:])],1)
        standard=net.queries_from_context(ctx,p[-1],net.query_cycles)
        short=net.queries_from_context(ctx,p[-1],q64)
    assert torch.equal(a,masked)
    for x,y in [(a,u[:,torch.searchsorted(union,q)]),(a,chunks),(reorder,a[:,order]),
        (standard,u[:,torch.searchsorted(union,net.query_cycles.float())]),(short,u[:,torch.searchsorted(union,q64)])]:
        torch.testing.assert_close(x,y,atol=2e-7,rtol=2e-6)


@pytest.mark.parametrize('mode',['FULL','PROJECTED','BYPASS'])
def test_B_metadata_only_changes_U_all_other_context_is_A_and_U_gradients_activate(mode):
    a,_=qsr.build('QSR_'+mode+'_A',42);b,_=qsr.build('QSR_'+mode+'_B',42)
    a.eval();b.eval();activate(a);activate(b)
    p=synthetic();other=[v.clone() for v in p];other[4]+=2.
    with torch.no_grad():
        aa,ac=a(*p,return_context=True);aaa,acc=a(*other,return_context=True)
        ba,bc=b(*p,return_context=True);bb,bcc=b(*other,return_context=True)
    assert torch.equal(aa,aaa)
    for key in ['z100','C100','actual_state100','P','Sinf','Lambda','metadata']:
        assert torch.equal(bc[key],bcc[key]) and torch.equal(ac[key],bc[key]),key
    for key in ['rate','drift']:assert torch.equal(bc['readout_context'][key],bcc['readout_context'][key])
    assert not torch.equal(bc['U_raw'],bcc['U_raw']) and not torch.allclose(ba,bb,atol=1e-8,rtol=1e-8)
    p[4].requires_grad_();b.zero_grad(set_to_none=True)
    b(*p).square().mean().backward()
    assert p[4].grad is not None and torch.isfinite(p[4].grad).all() and p[4].grad.abs().sum()>0
    for value in b.query_projection.parameters():assert value.grad is not None and torch.isfinite(value.grad).all() and value.grad.abs().sum()>0


def test_zero_head_then_manual_nonzero_head_activates_U_without_optimizer():
    net,_=qsr.build('QSR_FULL_A',42);net.eval();p=synthetic()
    out=net(*p);assert torch.equal(out,p[-1][:,None].expand_as(out))
    out.sum().backward();assert net.query_projection.weight.grad.abs().sum()==0
    net.zero_grad(set_to_none=True);activate(net);net(*p).square().mean().backward()
    assert torch.isfinite(net.query_projection.weight.grad).all() and net.query_projection.weight.grad.abs().sum()>0


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_CUDA_FP32_and_BF16_full_paths_finite_and_U_gradient():
    cpu,_=qsr.build('QSR_FULL_B',42);cpu.eval();activate(cpu)
    gpu=copy.deepcopy(cpu).cuda().eval();a=synthetic();b=[v.cuda() for v in a]
    ca,cc=cpu(*a,return_context=True);ga,gc=gpu(*b,return_context=True)
    torch.testing.assert_close(ca,ga.cpu(),atol=2e-5,rtol=2e-4)
    for key in ['actual_state100','C100','U_perp','Lambda','P_basis','Sinf_basis']:
        torch.testing.assert_close(cc[key],gc[key].cpu(),atol=2e-7,rtol=2e-4)
    ca.square().mean().backward();ga.square().mean().backward()
    torch.testing.assert_close(cpu.query_projection.weight.grad,gpu.query_projection.weight.grad.cpu(),atol=3e-7,rtol=3e-3)
    gpu.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        out,ctx=gpu(*b,return_context=True)
        out.square().mean().backward()
    assert out.dtype==torch.float32 and torch.isfinite(out).all()
    for key in ['Lambda','U_perp','P_basis','actual_state100']:assert ctx[key].dtype==torch.float32
    assert all(v.grad is None or torch.isfinite(v.grad).all() for v in gpu.parameters())


def test_rejects_CFIX_training_arm_and_nonprefix_input():
    with pytest.raises(ValueError,match='UNREGISTERED'):qsr.build('QSR_FULL_CFIX_A',42)
    net,_=qsr.build('QSR_FULL_A',42);p=synthetic()
    with pytest.raises(ValueError,match='RAW_B100'):net(p[0][:,:99],*p[1:])

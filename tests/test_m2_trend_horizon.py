import ast
import copy
import io
from pathlib import Path
import pytest
import torch
from torch import nn
from src.models.m2_trend_horizon import M2Model, TrendCorrection
from src.models.m1_state_audit import M1Model, trend_features
from src.models.m0_anchored_mamba2 import masked_future_mse
from scripts.m0_common import module_hash, set_seed

ROOT=Path(__file__).resolve().parents[1]
@pytest.fixture(autouse=True)
def setup(): torch.set_num_threads(4); set_seed(2024)
def inputs():
    return [torch.randn(2,100,4,300,device='cuda'),torch.randn(2,100,3,device='cuda'),
        torch.ones(2,100,dtype=torch.bool,device='cuda'),torch.randn(2,100,device='cuda')]
def rng(): return (torch.get_rng_state().clone(),torch.cuda.get_rng_state().clone())
def restore(states): torch.set_rng_state(states[0]); torch.cuda.set_rng_state(states[1])
def assert_rng(a,b): assert all(torch.equal(x,y) for x,y in zip(a,b))

def test_exact_original_n13_network_and_trend_math():
    tree=ast.parse((ROOT/'scripts/run_n13_trend_conditioned_correction.py').read_text())
    network=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='TrendCorrection')
    old=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='N13Model')
    slope=next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name=='slope_features')
    namespace={'torch':torch,'nn':nn}
    exec(compile(ast.Module(body=[network,slope],type_ignores=[]),'<original-N13>','exec'),namespace)
    set_seed(123); a=namespace['TrendCorrection']()
    set_seed(123); b=TrendCorrection()
    assert module_hash(a)==module_hash(b) and sum(p.numel() for p in b.parameters())==225
    prefix=torch.randn(3,100)
    assert torch.equal(trend_features(prefix),namespace['slope_features'](None,prefix))
    a.output.weight.data.fill_(.25); b.load_state_dict(a.state_dict()); a.eval();b.eval()
    f=torch.randn(7,5); assert torch.equal(a(f),b(f))

@pytest.mark.parametrize('seed',[42,2024,3407])
def test_shared_initial_backbone_correction_and_cpu_rng(seed):
    hashes=[];cs=[];states=[]
    for v in ('B0','B1','B2','B3'):
        set_seed(seed); m=M2Model(v,seed)
        hashes.append(module_hash(m.base));states.append(rng())
        if m.correction is not None: cs.append(module_hash(m.correction))
    assert len(set(hashes))==len(set(cs))==1
    for s in states: assert_rng(s,states[0])
    set_seed(seed); reference=M1Model('R2_NO_SSM',{})
    assert module_hash(reference)==hashes[0];assert_rng(rng(),states[0])

@pytest.mark.parametrize('variant',['B1','B2','B3'])
@pytest.mark.parametrize('amp',[False,True])
def test_zero_start_two_training_batches_preserve_baseline_global_rng(variant,amp):
    set_seed(2024); candidate=M2Model(variant,2024).cuda().train()
    set_seed(2024); ref=M1Model('R2_SPLIT' if variant=='B3' else 'R2_NO_SSM',{}).cuda().train()
    x=inputs()
    for _ in range(2):
        before=rng()
        with torch.no_grad(), torch.autocast('cuda',dtype=torch.float16,enabled=amp): a=ref(*x)
        after=rng();restore(before)
        with torch.no_grad(), torch.autocast('cuda',dtype=torch.float16,enabled=amp): b=candidate(*x)
        assert torch.equal(a.trajectory_queries,b.trajectory_queries)
        assert torch.equal(a.history,b.history); assert_rng(after,rng())
        assert candidate.correction_rng is not None

@pytest.mark.parametrize('variant',['B1','B2','B3'])
def test_official_cuda_amp_masked_loss_backward_and_checkpointed_dropout(variant):
    m=M2Model(variant,2024).cuda().train(); x=inputs()
    target=torch.randn(2,128,device='cuda');mask=torch.ones_like(target,dtype=torch.bool);mask[:,70:]=False
    with torch.autocast('cuda',dtype=torch.float16): y=m(*x);loss=masked_future_mse(y.trajectory_queries,target,mask)
    loss.backward()
    assert y.trajectory_queries.shape==(2,128) and m.full_trajectory(y).shape==(2,5000)
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)
    assert torch.count_nonzero(m.correction.output.weight.grad)>0
    # Exercise a trained, nonzero correction and a real serialization boundary.
    m.correction.output.weight.data.fill_(.1)
    buffer=io.BytesIO();torch.save({'model':m.state_dict(),'rng':rng(),'correction_rng':m.correction_rng},buffer)
    with torch.no_grad(): expect=m(*x).trajectory_queries
    end=rng();correction_end=m.correction_rng.clone()
    buffer.seek(0);saved=torch.load(buffer,weights_only=False)
    rebuilt=M2Model(variant,2024).cuda().train();rebuilt.load_state_dict(saved['model']);rebuilt.correction_rng=saved['correction_rng']
    restore(saved['rng'])
    with torch.no_grad(): actual=rebuilt(*x).trajectory_queries
    assert torch.equal(expect,actual);assert_rng(end,rng())
    assert torch.equal(correction_end,rebuilt.correction_rng)

def test_only_observable_trend_differs_and_horizon_is_original_n13():
    x=inputs();a=M2Model('B1',2024).cuda();b=M2Model('B2',2024).cuda()
    aa=a.correction_features(x[3],torch.float32);bb=b.correction_features(x[3],torch.float32)
    assert torch.equal(aa[:,:,3:],bb[:,:,3:])
    assert torch.equal(aa[:,:,:3],torch.zeros_like(aa[:,:,:3]))
    assert torch.equal(bb[:,0,:3],trend_features(x[3]))
    tau=torch.linspace(0,1,128).cuda();assert torch.equal(bb[0,:,3],tau) and torch.equal(bb[0,:,4],tau.square())
    future=torch.randn(2,5000,device='cuda');before=b.correction_features(future[:,:100],torch.float32);future[:,100:]=1e6
    assert torch.equal(before,b.correction_features(future[:,:100],torch.float32))
    with pytest.raises(ValueError): b.correction_features(future,torch.float32)

def test_b1_b2_same_training_network_when_input_trend_zero():
    set_seed(2024);a=M2Model('B1',2024).cuda().train()
    set_seed(2024);b=M2Model('B2',2024).cuda().train()
    for m in (a,b): m.correction.output.weight.data.fill_(.1)
    x=inputs();x[3].fill_(.8);before=rng()
    with torch.no_grad(): y=a(*x).trajectory_queries
    after=rng();restore(before)
    with torch.no_grad(): z=b(*x).trajectory_queries
    assert torch.equal(y,z);assert_rng(after,rng());assert torch.equal(a.correction_rng,b.correction_rng)

def test_unique_battery_gate_does_not_count_repeated_fold_votes():
    from scripts.audit_m2_trend_horizon import battery_gains
    candidates=[{'battery_id':'a','dataset':'X','mape_percent':1.},{'battery_id':'b','dataset':'Y','mape_percent':3.}]
    baselines=[{'battery_id':'a','dataset':'X','mape_percent':2.},{'battery_id':'b','dataset':'Y','mape_percent':1.}]
    pairs=[(candidates,baselines)]*4
    values=battery_gains(pairs)
    assert len(values)==2 and sorted(v['gain_pp'] for v in values)==[-2.,1.]
    assert all(v['appearances']==4 for v in values)

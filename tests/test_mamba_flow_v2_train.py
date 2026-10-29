"""Durable execution boundaries on synthetic inputs; no real-data optimization."""
import sys
import types
from pathlib import Path
import numpy as np
import pytest
import torch
from scripts.mamba_flow_v2 import common as c,train
from src.models.causal_delta_bridge.model import state_hash


@pytest.fixture(autouse=True)
def cpu_threads():
    old=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def synthetic_pack(n,prefix='synthetic',metadata_dim=2):
    S=np.zeros((n,100),np.float32);S[:,0]=np.arange(n,dtype=np.float32)/max(n,1)
    mask=np.ones((n,5000),bool);mask[:,:100]=False
    return {'RAW':np.zeros((n,100,2,3,150),np.float32),'S':S,
        'soh_mask':np.ones((n,100),bool),'point_mask':np.ones((n,100,2,150),bool),
        'metadata':np.ones((n,metadata_dim),np.float32),'anchor':np.zeros(n,np.float32),
        'ids':np.asarray([prefix+str(i) for i in range(n)]),'sources':np.repeat('synthetic',n),
        'split_groups':np.repeat('synthetic_group',n),'target_encoded':np.ones((n,5000),np.float32),
        'target_mask':mask}


def test_prefix_transport_field_order_budget_and_target_independence():
    pack=synthetic_pack(2);before=pack['metadata'].copy()
    a=train.to_device(pack,slice(None),torch.device('cpu'),'Mamba_SSMCarry_A')
    b=train.to_device(pack,slice(None),torch.device('cpu'),'HierGRU_Direct_B')
    assert [tuple(x.shape) for x in a]==[(2,100,2,3,150),(2,100),(2,100),(2,100,2,150),(2,2),(2,)]
    assert a[2].dtype==a[3].dtype==torch.bool
    assert not a[4].count_nonzero() and torch.equal(b[4],torch.ones(2,2))
    np.testing.assert_array_equal(before,pack['metadata'])
    pack['target_encoded'][:]=123456;pack['target_mask'][:]=False
    again=train.to_device(pack,slice(None),torch.device('cpu'),'Mamba_SSMCarry_A')
    assert all(torch.equal(x,y) for x,y in zip(a,again))


def test_missing_or_nonfinite_prefix_is_rejected_before_forward():
    pack=synthetic_pack(2);pack['point_mask'][0,0,0,0]=False;pack['RAW'][0,0,0,0,0]=1
    with pytest.raises(RuntimeError,match='MISSING'):train.to_device(pack,slice(None),'cpu','Mamba_SSMCarry_A')
    pack['RAW'][0,0,0,0,0]=float('nan')
    with pytest.raises(RuntimeError,match='NONFINITE'):train.to_device(pack,slice(None),'cpu','Mamba_SSMCarry_A')


@pytest.mark.parametrize('count,effective,actual',[(0,0,200),(8,6400,6600)])
def test_phase_specific_budget_cap(tmp_path,count,effective,actual):
    budget=train.UpdateBudget(tmp_path/'updates.jsonl','frozen',[str(i) for i in range(count)])
    assert budget.identity['max_effective_updates']==effective
    assert budget.identity['max_actual_updates']==actual
    with pytest.raises(RuntimeError,match='MATRIX_LIMIT'):
        train.UpdateBudget(tmp_path/'illegal.jsonl','frozen',[str(i) for i in range(17)])


def test_abandoned_step_cost_is_preserved_across_resume(tmp_path):
    p=tmp_path/'updates.jsonl';b=train.UpdateBudget(p,'lock',['one'])
    first,_=b.reserve('one',1);b.settle(first,True)
    lost,_=b.reserve('one',2);skip,_=b.reserve('one',2);b.settle(skip,False)
    restored=train.UpdateBudget(p,'lock',['one'])
    restored.reconcile('one',{'pending_budget_token':first,'pending_budget_successful':True})
    assert restored.reservations[lost]['outcome']=='ABANDONED'
    assert restored.unit_counts('one')==dict(attempted=3,successful=1,amp_skipped=1,uncertain_or_abandoned=1,charged_updates=2)


def test_main_phases_have_independent_eight_unit_budgets(tmp_path):
    units=[{'unit_id':phase+'_'+str(i),'phase':phase,'arm':arm} for phase,arm in
        [('P1','HierGRU_Direct_B'),('P2','Mamba_SSMCarry_A')] for i in range(8)]
    lock={'units':units,'training':{'effective_total':12800,'physical_total_including_recovery':13200}}
    train._verify_contract(lock)
    for phase in ('P1','P2'):
        chosen,actual,gate=train._phase_units(next(u for u in units if u['phase']==phase),lock)
        assert actual==phase and len(chosen)==8 and gate is None
        budget=train.UpdateBudget(tmp_path/(phase+'.jsonl'),'frozen',[u['unit_id'] for u in chosen])
        assert budget.identity['max_effective_updates']==6400 and budget.identity['max_actual_updates']==6600
    bad=dict(lock,training=dict(lock['training'],physical_total_including_recovery=13000))
    with pytest.raises(RuntimeError,match='CONTRACT_CHANGED'):train._verify_contract(bad)


def test_p3_requires_exact_selected_matrix_hash_and_same_budget(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'PUBLIC',tmp_path/'public');monkeypatch.setattr(c,'LOCK',tmp_path/'lock.json')
    templates=[{'unit_id':str(i),'arm':'Mamba_SSMCarry_A','split':'MG1','metadata_dim':3} for i in range(8)]
    lock={'units':[],'p3_unit_templates':templates};c.write(c.LOCK,lock)
    with pytest.raises(RuntimeError,match='REQUIRES_APPROVED'):train._phase_units(templates[0],lock)
    gate={'status':'APPROVED','lock_sha256':c.sha(c.LOCK),'selected_units':templates,
        'selected_units_sha256':c.canonical_sha(templates)}
    c.write(c.PUBLIC/'P3_GATE.json',gate)
    chosen,phase,gate_sha=train._phase_units(templates[0],lock)
    assert chosen==templates and phase=='P3' and gate_sha==c.sha(c.PUBLIC/'P3_GATE.json')
    gate['selected_units_sha256']='wrong';c.write(c.PUBLIC/'P3_GATE.json',gate)
    with pytest.raises(RuntimeError,match='HASH_CHANGED'):train._phase_units(templates[0],lock)


class ScalarModel(torch.nn.Module):
    arm='Mamba_SSMCarry_A'
    def __init__(self):
        super().__init__();self.weight=torch.nn.Parameter(torch.zeros(()))
    def forward(self,RAW,S,soh_mask,point_mask,metadata,anchor):
        value=torch.nn.functional.dropout(S[:,:1],p=.2,training=self.training)
        return (self.weight+.01*value+anchor[:,None]).expand(-1,128)


def synthetic_build(arm,seed,device='cpu',metadata_dim=2):
    torch.manual_seed(seed);model=ScalarModel().to(device);model.arm=arm
    return model,{'initial_state_sha256':state_hash(model),'shared_initial_sha256':state_hash(dict(model.named_parameters()))}


@pytest.mark.parametrize('interruption_step',[1,25])
def test_synthetic_mid_epoch_resume_full_state_and_due_validation(tmp_path,monkeypatch,interruption_step):
    data_module=types.ModuleType('scripts.mamba_flow_v2.data')
    packs={'train':synthetic_pack(65,'train'),'val':synthetic_pack(2,'val')}
    data_module.load_pack=lambda split,role:packs[role]
    monkeypatch.setitem(sys.modules,'scripts.mamba_flow_v2.data',data_module)
    monkeypatch.setattr(train,'build',synthetic_build)
    _,hashes=synthetic_build('Mamba_SSMCarry_A',42)
    unit={'unit_id':'synthetic','phase':'P2','split':'G1','arm':'Mamba_SSMCarry_A','seed':42,'metadata_dim':2,**hashes}
    lock={'device':'cpu','units':[unit],'training':{'precision':'FP32','batch_size':32}}
    monkeypatch.setattr(c,'LOCK',tmp_path/'lock.json');c.write(c.LOCK,lock)

    class LimitedBudget(train.UpdateBudget):
        def reserve(self,unit_id,next_update):
            if self.unit_counts(unit_id)['successful']>=interruption_step+1:return None,'GLOBAL_ACTUAL_UPDATE_LIMIT'
            return super().reserve(unit_id,next_update)
    class InterruptedBudget(LimitedBudget):
        def settle(self,token,successful):
            super().settle(token,successful)
            if self.unit_counts('synthetic')['successful']==interruption_step:raise KeyboardInterrupt('durable synthetic interruption')

    states=[]
    for name,interrupted in [('resumed',True),('uninterrupted',False)]:
        folder=tmp_path/name;monkeypatch.setattr(c,'PRIVATE',folder)
        journal=folder/'updates.jsonl'
        if interrupted:
            with pytest.raises(KeyboardInterrupt):train.fit(unit,lock,budget=InterruptedBudget(journal,c.sha(c.LOCK),['synthetic']))
        result=train.fit(unit,lock,budget=LimitedBudget(journal,c.sha(c.LOCK),['synthetic']))
        assert result['effective_successful_updates']==result['physical_step_attempts']==interruption_step+1
        assert result['validation_checkpoints_complete']
        assert result['precision']=='FP32' and result['batch_size']==32
        assert len(result['validation_checkpoints'])==(2 if interruption_step==25 else 1)
        for point in result['validation_checkpoints']:
            checkpoint=torch.load(c.authenticated(folder,point),weights_only=False)
            assert checkpoint['successful_updates']==point['step']
            train._validate_state(checkpoint,train._identity(unit,c.sha(c.LOCK)))
        states.append(torch.load(folder/'runs/synthetic/last.pt',weights_only=False))
    for key in ('model_state_sha256','optimizer_state_sha256','rng_state_sha256','validation_history','batch_order','next_batch_offset'):
        if isinstance(states[0][key],np.ndarray):np.testing.assert_array_equal(states[0][key],states[1][key])
        else:assert states[0][key]==states[1][key]


def test_fp32_evaluation_preserves_train_mode_and_rng(tmp_path,monkeypatch):
    model,_=synthetic_build('Mamba_SSMCarry_A',42);model.train()
    pack=synthetic_pack(2);before=torch.get_rng_state().clone()
    q,dense,summary,_=train.evaluate_model(model,pack,torch.device('cpu'))
    assert model.training and torch.equal(before,torch.get_rng_state())
    assert q.dtype==np.float32 and dense.dtype==np.float64 and summary['full']['mae'] is not None


def test_replace_retry_does_not_repeat_serialization_or_consume_rng(tmp_path,monkeypatch):
    p=tmp_path/'checkpoint.pt';original_replace=Path.replace;original_save=torch.save
    calls={'save':0,'replace':0}
    def saving(*args,**kwargs):calls['save']+=1;return original_save(*args,**kwargs)
    def replacing(self,target):
        calls['replace']+=1
        if calls['replace']<3:raise PermissionError('synthetic sharing lock')
        return original_replace(self,target)
    monkeypatch.setattr(torch,'save',saving);monkeypatch.setattr(Path,'replace',replacing);monkeypatch.setattr(train.time,'sleep',lambda _:None)
    before=torch.get_rng_state().clone();train.save_checkpoint(p,{'weight':torch.ones(2)})
    assert calls==dict(save=1,replace=3) and torch.equal(before,torch.get_rng_state())


def test_frozen_backend_policy_disables_tf32_without_rng_consumption():
    old=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,torch.get_float32_matmul_precision())
    try:
        torch.set_float32_matmul_precision('medium');torch.backends.cudnn.allow_tf32=True
        before=torch.get_rng_state().clone()
        policy=train.configure_numerics()
        assert policy=={'cuda_matmul_allow_tf32':False,'cudnn_allow_tf32':False,'float32_matmul_precision':'highest'}
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
        assert torch.get_float32_matmul_precision()=='highest' and torch.equal(before,torch.get_rng_state())
        assert train.configure_numerics()==policy
    finally:
        torch.set_float32_matmul_precision(old[2])
        torch.backends.cuda.matmul.allow_tf32=old[0];torch.backends.cudnn.allow_tf32=old[1]

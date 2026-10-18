from pathlib import Path
import sys
import math
import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from hcld_common import seed, state_sha, parameter_groups, read_json, masked_sse, query_labels
from run_hcld import (TrainingConfig, SourceArrays, best_epoch, should_stop,
                      fit_engine, configuration, task_key, effective_update, evaluate_source)


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.soh_branch=nn.Sequential(nn.Dropout(.1),nn.Linear(100,128))
    def forward_branches(self,S,z100,RAW=None,observed=None):
        q=self.soh_branch(S)+z100[:,None]
        return dict(joint=q,soh=q,raw=None,diagnostics={'toy_energy':S.detach().square().mean()})


class ToyData:
    def __init__(self,n=5):
        generator=torch.Generator().manual_seed(912)
        self.ids=np.array([f'id{x}' for x in range(n)])
        self.domains=np.array(['A' if x%2 else 'B' for x in range(n)])
        self.target=np.full((n,5000),.3,np.float32)
        self.mask=np.ones((n,5000),bool)
        self.data=dict(S=torch.randn(n,100,generator=generator)*.1,z100=torch.zeros(n),
                       target=torch.from_numpy(self.target),mask=torch.from_numpy(self.mask))
    def __len__(self):return len(self.ids)
    def batch(self,indices):return {key:value[indices] for key,value in self.data.items()}


class NativeToy(ToyModel):
    def forward_branches(self,S,z100,RAW=None,observed=None):
        output=super().forward_branches(S,z100,RAW,observed)
        output.update(memory_weights=S.new_tensor([.25,.75])[None].expand(len(S),-1),
                      gate=S.new_full((len(S),1),.2))
        return output
    def auxiliary_loss_terms(self,output,target,valid):
        return dict(recovery_sum=masked_sse(output['joint'],target,valid),recovery_count=valid.sum(),
                    alignment_sum=valid.any(-1).sum()*.5,alignment_count=valid.any(-1).sum(),
                    recovery_weight=100.,alignment_weight=10.)


def row(epoch,score):
    return dict(epoch=epoch,source_validation=dict(metrics=dict(joint=dict(domain_macro_mape=score))))


def test_source_selection_tie_warmup_and_minimum_epoch_patience():
    history=[row(1,.1),row(30,.2),row(31,2.),row(32,2.),row(70,3.)]
    assert best_epoch(history,'H_FULL')['epoch']==31
    assert best_epoch(history,'H_ALIGN')['epoch']==1
    config=TrainingConfig()
    assert not should_stop(history,'H_FULL',config)
    history.append(row(80,3.))
    assert should_stop(history,'H_FULL',config)
    assert best_epoch([row(30,1.)],'H_FULL') is None


def test_native_auxiliary_evaluation_uses_global_counts_and_batched_scalar_reports():
    seed(42);model=NativeToy();data=ToyData(3)
    data.mask[0,101:]=False;data.mask[2]=False
    summary,_,_=evaluate_source(model,data,batch_size=2)
    assert summary['losses']['native_recovery_weighted']==pytest.approx(
        summary['metrics']['joint']['query_mse_encoded']*100.,rel=1e-5)
    assert summary['losses']['native_alignment_weighted']==5.
    expected_entropy=-(.25*math.log(.25)+.75*math.log(.75))
    assert summary['diagnostics']['memory_attention_entropy']==pytest.approx(expected_entropy,rel=1e-6)
    assert summary['diagnostics']['memory_gate_mean']==pytest.approx(.2)
    assert summary['diagnostics']['toy_energy']==pytest.approx(float(data.data['S'].square().mean()),rel=1e-6)


def test_resume_replays_exact_optimizer_rng_and_shuffle_history(tmp_path):
    data=ToyData();identity=dict(task='toy',registered='same-fixed-identity')
    def run(folder,max_epochs):
        seed(42);model=ToyModel();optimizer=torch.optim.AdamW(parameter_groups(model),lr=3e-4)
        config=TrainingConfig(max_epochs=max_epochs,minimum_epochs=10,patience=40,
                              effective_batch=4,microbatch=2,evaluation_batch=3,device='cpu')
        result=fit_engine(model,optimizer,data,data,config,'B_S',42,identity,
                          tmp_path/folder/'public',tmp_path/folder/'private',ToyModel)
        return result,model
    complete,full=run('full',4)
    first,_=run('resumed',2)
    assert first['optimizer_updates']==4 # final partial effective batch is kept
    resumed,second=run('resumed',4)
    assert complete['optimizer_updates']==resumed['optimizer_updates']==8
    assert state_sha(full)==state_sha(second)
    assert complete['source_validation_mape']==resumed['source_validation_mape']
    history=read_json(tmp_path/'resumed/public/HISTORY.json')
    assert [r['epoch'] for r in history]==[1,2,3,4]
    assert resumed['replay']['status']=='PASS'
    assert resumed['inner_evaluations']==resumed['outer_evaluations']==0
    assert not resumed['budget40_present']
    public_history=read_json(tmp_path/'resumed/public/HISTORY.json')
    full_history=read_json(tmp_path/'resumed/private/history_full.json')
    assert 'horizons' not in public_history[0]['train']['metrics']['joint']
    assert 'by_domain' in public_history[0]['source_validation']['metrics']['joint']
    assert 'horizons' in full_history[0]['train']['metrics']['joint']


def test_budget40_snapshot_is_diagnostic_and_preserves_source_selected_checkpoint(tmp_path):
    seed(42);model=ToyModel();data=ToyData(2)
    optimizer=torch.optim.AdamW(parameter_groups(model),lr=0.)
    config=TrainingConfig(max_epochs=40,minimum_epochs=40,patience=100,
                          effective_batch=2,microbatch=2,evaluation_batch=2,device='cpu')
    result=fit_engine(model,optimizer,data,data,config,'B_S',42,{'task':'toy-budget'},
                      tmp_path/'public',tmp_path/'private',ToyModel)
    budget=read_json(tmp_path/'public/BUDGET40.json')
    assert result['budget40_present'] and result['optimizer_updates']==40
    assert result['selected_epoch']==1
    assert budget['epoch']==40 and budget['selection_use'] is False
    selected=torch.load(tmp_path/'private/selected.pt',weights_only=False)
    snapshot=torch.load(tmp_path/'private/budget40.pt',weights_only=False)
    assert selected['state_sha256']==snapshot['state_sha256']
    assert snapshot['kind']=='BUDGET40_DIAGNOSTIC_ONLY'


def test_formal_configuration_fixed_matrix_and_bmf_native_optimizer():
    default=configuration({'training':{'microbatch':32}},'H_ALIGN','cpu')
    assert default.microbatch==32 and default.effective_batch==32
    bmf=configuration({},'B_BMF','cpu')
    assert bmf.lr==1.5e-4 and bmf.weight_decay==0
    with pytest.raises(ValueError,match='max300'):
        configuration({'training':{'max_epochs':40}},'H_FULL','cpu')
    assert task_key(dict(outer_fold='HUST',inner_holdout='ISU_ILCC'))=='outer_HUST__inner_ISU_ILCC'


def test_device_aggregated_group_diagnostics_match_independent_cpu_reference():
    seed(42);reference=ToyModel();actual=ToyModel();actual.load_state_dict(reference.state_dict())
    reference.soh_branch[0].p=actual.soh_branch[0].p=0.
    optim_ref=torch.optim.AdamW(parameter_groups(reference),lr=3e-4)
    optim_actual=torch.optim.AdamW(parameter_groups(actual),lr=3e-4)
    batch=ToyData(3).batch(torch.arange(3))
    before={name:p.detach().clone() for name,p in reference.named_parameters()}
    y,valid=query_labels(batch['target'],batch['mask'])
    prediction=reference.forward_branches(batch['S'],batch['z100'])['joint']
    (masked_sse(prediction,y,valid)/valid.sum()).backward()
    squared=sum(float(p.grad.double().square().sum()) for p in reference.parameters())
    count=sum(p.numel() for p in reference.parameters())
    torch.nn.utils.clip_grad_norm_(reference.parameters(),1.)
    optim_ref.step()
    change=sum(float((p.detach()-before[name]).double().square().sum()) for name,p in reference.named_parameters())
    previous=sum(float(p.double().square().sum()) for p in before.values())
    report=effective_update(actual,optim_actual,batch,'B_S',1,microbatch=3)
    result=report['gradient_groups']['soh_branch']
    assert result['gradient_norm']==pytest.approx(math.sqrt(squared),rel=1e-12)
    assert result['gradient_rms']==pytest.approx(math.sqrt(squared/count),rel=1e-12)
    assert result['relative_update_norm']==pytest.approx(math.sqrt(change)/math.sqrt(previous),rel=1e-12)
    assert state_sha(actual)==state_sha(reference)


def cache(path):
    n=2
    point=np.ones((n,100,2,150),bool)
    point[:,0,0,0]=False
    observed=np.broadcast_to(point[:,:,:,None,:],(n,100,2,3,150)).copy()
    raw=np.ones(observed.shape,np.float32);raw[~observed]=np.nan
    result=dict(S=np.zeros((n,100),np.float32),z100=np.zeros(n,np.float32),
          RAW=raw,observed=observed,target=np.ones((n,5000),np.float32),
          mask=np.ones((n,5000),bool),ids=np.array(['a','b']),domains=np.array(['A','B']),
          point_valid=point,coverage=point.reshape(n,100,2,15,10).mean(-1).astype(np.float32),
          soh_encoded=np.zeros((n,100),np.float32))
    np.savez(path,**result)
    return result


def test_source_loader_sanitizes_invalid_nan_and_validates_coverage_lineage(tmp_path):
    arrays=cache(tmp_path/'train.npz')
    data=SourceArrays(tmp_path/'train.npz')
    assert torch.isfinite(data.tensors['RAW']).all()
    arrays['coverage'][:,0,0,0]=0.
    np.savez(tmp_path/'val.npz',**arrays)
    with pytest.raises(ValueError,match='Coverage disagrees'):
        SourceArrays(tmp_path/'val.npz')
    with pytest.raises(ValueError,match='only train.npz or val.npz'):
        SourceArrays(tmp_path/'inner_prefix.npz')


def test_source_loader_rejects_identity_and_valid_nonfinite(tmp_path):
    arrays=cache(tmp_path/'train.npz')
    arrays['ids']=np.array(['a','a']);np.savez(tmp_path/'train.npz',**arrays)
    with pytest.raises(ValueError,match='Duplicated'):
        SourceArrays(tmp_path/'train.npz')
    arrays['ids']=np.array(['a','b']);arrays['RAW'][0,1,0,0,0]=np.nan
    np.savez(tmp_path/'train.npz',**arrays)
    with pytest.raises(ValueError,match='Nonfinite valid RAW'):
        SourceArrays(tmp_path/'train.npz')

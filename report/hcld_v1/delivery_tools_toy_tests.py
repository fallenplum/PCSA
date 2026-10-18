"""Post-registration output helper CPU tests; no real source/future/weights/GPU."""
import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('hcld_post_registration_tools',ROOT/'report/hcld_v1/delivery_tools.py')
tool=importlib.util.module_from_spec(spec);spec.loader.exec_module(tool)
ORIGINAL_COMPLETED_GUARD=tool.completed_guard


@pytest.fixture
def synthetic(tmp_path,monkeypatch):
    root=tmp_path/'SYNTHETIC_ONLY';report=root/'report/hcld_v1';report.mkdir(parents=True)
    output=report/'post_registration_delivery';private=root/'.cache/hcld_v1/output'
    monkeypatch.setattr(tool,'ROOT',root);monkeypatch.setattr(tool,'REPORT',report)
    monkeypatch.setattr(tool,'OUTPUT',output);monkeypatch.setattr(tool,'PRIVATE',private)
    monkeypatch.setattr(tool,'identity',lambda:dict(tool_sha256='SYNTHETIC_ONLY',fixed_seed=2024))
    monkeypatch.setattr(tool,'sha',lambda path:'SYNTHETIC_ONLY')
    cells=[dict(variant=v,task=tool.FIXED_TASK,seed=2024,selected_sha256=v+'_TOY',selected_path='NOT_LOADED',execution_identity={}) for v in tool.VARIANTS]
    monkeypatch.setattr(tool,'completed_guard',lambda:dict(cells=cells))
    def read(path):
        name=Path(path).name
        if name=='ENSEMBLE_SELECTION.json':return dict(tasks=[dict(task=tool.FIXED_TASK,selected_a=0.)])
        if name=='MATRIX_CONV_MAC_COUNTS.json':return dict(models=[dict(variant=v,batch=b,MACs=100*b) for v in tool.VARIANTS for b in (1,32)])
        if name in ('BATCH32_PROFILE.json','SYNTHETIC_PROFILE.json'):
            return dict(synthetic_optimizer_updates=7,models=[dict(variant=v,total_parameters=1,trainable_parameters=1) for v in tool.VARIANTS])
        if name=='FIT_REGISTRATION.json':return dict(training=dict(minimum_epochs=80))
        if name=='SOURCE_DONE.json':return dict(epochs_completed=80,optimizer_updates=80,elapsed_seconds_this_invocation=1.)
        if name=='HISTORY.json':return [dict(training=dict(optimizer_steps=1),seconds=.01) for _ in range(80)]
        if name=='P0_SOURCE_LEARNING.json':return dict(debug_fits=7,optimizer_updates=560,all_states_discarded=True)
        if name=='INTERRUPTION.json':return dict(exception_type='OutOfMemoryError',message='SYNTHETIC CUDA out of memory')
        raise AssertionError('Unexpected source/future/weights file read: '+name)
    monkeypatch.setattr(tool,'read_json',read)
    def no_gpu(*args,**kwargs):raise AssertionError('GPU API called during CPU toy check')
    for name in ('is_available','mem_get_info','synchronize','reset_peak_memory_stats','empty_cache','get_device_name','memory_allocated'):
        monkeypatch.setattr(torch.cuda,name,no_gpu)
    n=33;ids=np.array([f'SYNTHETIC_PRIVATE_{i:02}' for i in range(n)]);domains=np.array(['TOY_A' if i%2==0 else 'TOY_B' for i in range(n)])
    path=root/'toy_source.npz';raw=np.zeros((n,100,2,3,150),dtype=np.float32)
    target=np.zeros((n,5000),dtype=np.float32);mask=np.zeros_like(target,dtype=bool);mask[:,:300]=True
    np.savez_compressed(path,ids=ids,domains=domains,S=np.zeros((n,100),dtype=np.float32),z100=np.zeros(n,dtype=np.float32),RAW=raw,
        observed=np.ones(raw.shape,dtype=bool),target=target,mask=mask)
    monkeypatch.setattr(tool,'source_metadata',lambda:(path,ids,domains))
    calls={v:[] for v in tool.VARIANTS}
    class Model(torch.nn.Module):
        def __init__(self,variant):super().__init__();self.value=torch.nn.Parameter(torch.ones(1));self.variant=variant
        def forward(self,S,z100,RAW,observed):calls[self.variant].append(len(S));return (S[:,:1]*0.+self.value*0.).expand(-1,128)
        def forward_branches(self,*args):raise AssertionError('Auxiliary path called during deployment')
    factory=lambda entry,device:Model(entry['variant']).to(device)
    monkeypatch.setattr(tool,'selected_model',factory)
    return root,output,private,ids,calls,factory


def test_real_batch_shapes_and_both_ensemble_models_execute_with_zero_a(synthetic):
    root,output,private,ids,calls,_=synthetic
    result=tool.deployment_profile('cpu')
    assert result['status']=='PASS_REAL_SOURCE_SELECTED_DEPLOYMENT' and result['profiled_cases']==16
    assert result['unique_batch32_batteries']==32
    assert calls['B_S'].count(32)==50 and calls['B_R'].count(32)==50
    assert calls['B_CAT'].count(32)==25
    ensemble=next(row for row in result['models'] if row['variant']=='B_ENS')
    assert ensemble['ensemble_a']==0. and ensemble['inference_models']==2 and ensemble['total_parameters']==2
    assert ensemble['inference']['32']['reference_matrix_conv_MACs_full_observations']==6400
    private_selection=json.loads((private/'FIXED_SOURCE_SELECTION.json').read_text())
    assert len(private_selection['latency_batch32'])==32 and private_selection['latency_batch32'][0]['battery_id']==ids[0]


def test_model_loading_oom_is_retained_for_both_batches_and_ensemble(synthetic,monkeypatch):
    _,_,_,_,_,factory=synthetic
    def fail(entry,device):
        if entry['variant']=='B_R':raise torch.cuda.OutOfMemoryError('SYNTHETIC_ONLY')
        return factory(entry,device)
    monkeypatch.setattr(tool,'selected_model',fail)
    result=tool.deployment_profile('cpu')
    assert result['status']=='COMPLETE_WITH_PROFILE_FAILURES' and result['profiled_cases']==16
    assert result['oom_cases']==4
    assert result['observed_oom_exception_events']==2


def test_fixed_rule_plot_export_has_no_actual_id_text(synthetic,monkeypatch):
    root,output,private,ids,_,_=synthetic
    monkeypatch.setattr(tool,'cached_source_queries',lambda entry,ids,domains:np.zeros((len(ids),128),dtype=np.float32))
    result=tool.plots()
    assert len(result['curves'])==2
    assert result['curves'][0]['battery']==tool.pseudonym(ids[0])
    assert result['curves'][1]['battery']==tool.pseudonym(ids[1])
    for curve in result['curves']:
        assert (root/curve['png']).exists()
        assert 'SYNTHETIC_PRIVATE_' not in (root/curve['svg']).read_text()


def test_attempt_audit_does_not_turn_mentions_into_exact_failure_rate(synthetic):
    root,_,_,_,_,_=synthetic
    log=root/'.cache/hcld_v1/logs/source.log';log.parent.mkdir(parents=True)
    log.write_text('CUDA out of memory\nNonfinite gradient\n')
    marker=root/'results/hcld_v1/P1'/tool.FIXED_TASK/'B_S/seed_42/INTERRUPTION.json';marker.parent.mkdir(parents=True);marker.write_text('{}')
    result=tool.attempts()
    assert result['formal_source_fit_registrations']==56 and result['debug_fits']==7
    assert result['retained_oom_failure_marker_count']==1
    assert result['historical_training_attempts_exact'] is None and result['solver_failure_rate'] is None
    assert result['logs'][0]['oom_matching_lines']==1 and result['logs'][0]['nonfinite_matching_lines']==1
    assert result['complete_append_only_attempt_ledger_available'] is False


def test_output_helper_requires_final_verification_not_only_summary(synthetic,monkeypatch):
    root,_,_,_,_,_=synthetic
    monkeypatch.setattr(tool,'require_execution_ready',lambda:{})
    monkeypatch.setattr(tool,'verify_barrier',lambda root:dict(ONLY_SYNTHETIC=True))
    verification=None
    def read(path):
        if Path(path).name=='FINALIZE_STATUS.json':
            return dict(status='REPORT_READY_NEEDS_INTERPRETATION',verified_inner_neural_completions=56,
                verified_inner_ensemble_completions=8,source_barrier_sha256='SYNTHETIC_ONLY',public_artifacts={})
        if Path(path).name=='P1_DELIVERY_VERIFICATION.json':
            if verification is None:raise FileNotFoundError('No final identity verification yet')
            return verification
        raise AssertionError('Unexpected data read')
    monkeypatch.setattr(tool,'read_json',read)
    with pytest.raises(FileNotFoundError,match='No final identity'):ORIGINAL_COMPLETED_GUARD()
    import itertools
    cells=[dict(task=tool.task_key(t),variant=v,seed=s,selected_sha256='SYNTHETIC_ONLY',source_done_sha256='SYNTHETIC_ONLY',done_sha256='SYNTHETIC_ONLY')
        for t,v,s in itertools.product(tool.TASKS,tool.VARIANTS,tool.SEEDS)]
    verification=dict(status='PASS_COMPLETE_P1_IDENTITIES',formal_fits=56,execution_lock_sha256='SYNTHETIC_ONLY',cells=cells)
    assert ORIGINAL_COMPLETED_GUARD()==dict(ONLY_SYNTHETIC=True)


@pytest.mark.parametrize('entry',('default','alias','explicit','cli'))
def test_cuda_memory_probe_receives_explicit_index_without_using_gpu(synthetic,monkeypatch,entry):
    seen=[]
    class MemoryProbeFinished(RuntimeError):pass
    def memory_probe(device):
        assert isinstance(device,torch.device) and device.type=='cuda' and device.index==0
        seen.append(str(device))
        # End before any prefix transfer/model loading/real CUDA work.
        raise MemoryProbeFinished('CPU mock received cuda:0')
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'mem_get_info',memory_probe)
    with pytest.raises(MemoryProbeFinished,match='CPU mock received'):
        if entry=='default':tool.deployment_profile()
        elif entry=='alias':tool.deployment_profile('cuda')
        elif entry=='explicit':tool.deployment_profile('cuda:0')
        else:
            monkeypatch.setattr(tool.sys,'argv',['delivery_tools.py','profile','--device','cuda:0'])
            tool.main()
    assert seen==['cuda:0']

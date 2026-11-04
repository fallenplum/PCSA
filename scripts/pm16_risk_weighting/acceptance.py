"""Bounded risk-operator and original-network checks without optimizer updates."""
from pathlib import Path
import inspect
import subprocess
import sys
import time
import torch
from . import common as c
from .model import build
from .train import configuration
from scripts.common_flow_state_encoder_factorial.model import build as reference_build
from scripts.signal_only_4lodo_epo.model import parameter_hash


def run(device='cuda:0'):
    start=time.perf_counter()
    from .runtime_entry import runtime_environment,require_linux_environment
    environment,_=runtime_environment()
    require_linux_environment(environment)
    log=c.PRIVATE/'acceptance_pytest.txt'
    temporary=c.PRIVATE/('pytest_'+str(time.time_ns()))
    with log.open('w',encoding='utf-8') as handle:
        result=subprocess.run([sys.executable,'-m','pytest','-q',
            'tests/test_pm16_risk_weighting.py','--basetemp',str(temporary),
            '--disable-warnings'],cwd=c.ROOT,stdout=handle,stderr=subprocess.STDOUT)
    assert result.returncode==0,'RISK_OPERATOR_SYNTHETIC_TESTS_FAILED'
    old=c.read(c.INITIAL_REPORT/'EXPERIMENT_LOCK.json')
    for relative,digest in old['code_sha256'].items():
        assert c.sha(c.ROOT/relative)==digest,relative
    initial=[];profiles=[]
    generator=torch.Generator().manual_seed(20261105)
    raw=torch.randn((2,100,2,150,3),generator=generator).to(device)
    mask=(torch.rand((2,100,2,150),generator=generator)>.1).to(device)
    for seed in (3407,2024):
        candidate,metadata=build('PM16-BAL',seed,require_canonical=True)
        reference,_=reference_build('PM16',seed,require_canonical=True)
        expected=old['initializations']['PM16/'+str(seed)]
        assert parameter_hash(candidate)==parameter_hash(reference)==expected['initial_state_sha256']
        assert metadata['parameters']==metadata['active_parameters']==100525
        assert type(candidate) is type(reference)
        assert candidate.forward.__func__ is reference.forward.__func__
        assert candidate.infer.__func__ is reference.infer.__func__
        assert not set(inspect.signature(candidate.forward).parameters).intersection(
            {'domains','source_domain','weights','future_query_coefficient','soh','dataset_id'})
        candidate.to(device).eval();reference.to(device).eval()
        for cutoff in (40,60,80,100):
            with torch.no_grad():
                actual=candidate(raw=raw,point_mask=mask,cutoff=cutoff)
                expected_output=reference(raw=raw,point_mask=mask,cutoff=cutoff)
                for key in ('queries','anchor'):
                    assert torch.equal(actual[key],expected_output[key])
                changed=raw.clone();changed[:,cutoff:]=float('nan')
                changed_mask=mask.clone();changed_mask[:,cutoff:]=True
                altered=candidate(raw=changed,point_mask=changed_mask,cutoff=cutoff)
                assert torch.equal(actual['queries'],altered['queries'])
                assert torch.equal(actual['anchor'],altered['anchor'])
            profiles.append(dict(seed=seed,cutoff=cutoff,status='PASS',forward_bitwise_equal=True,
                future_slots_ignored=True,new_model_parameters=0,optimizer_updates=0))
        probe=raw.clone().requires_grad_(True)
        value=candidate(raw=probe,point_mask=mask,cutoff=40)['queries'].sum()
        value.backward()
        assert torch.isfinite(probe.grad).all() and torch.count_nonzero(probe.grad[:,40:])==0
        assert parameter_hash(candidate)==expected['initial_state_sha256']
        initial.append(dict(seed=seed,initial_state_sha256=expected['initial_state_sha256'],
            parameters=100525,new_model_parameters=0,status='PASS'))
        del candidate,reference,value,probe
        torch.cuda.empty_cache()
    weights={fold:c.read(c.PUBLIC/'weights'/(fold+'.json')) for fold in c.FOLDS}
    for fold,row in weights.items():
        assert c.sha(c.PRIVATE/'weights'/(fold+'.npz'))==row['archive_sha256']
        assert row['target_arrays_read']==row['model_forward_calls']==row['optimizer_updates']==0
    value=dict(status='PASS',environment=environment,synthetic_test_count=15,
        synthetic_test_output_sha256=c.sha(log),initializations=initial,forward_profiles=profiles,
        frozen_original_model_files_verified=len(old['code_sha256']),
        training_configuration=configuration('PM16-BAL'),weights=weights,
        source_domain_information_used_for_loss_only=True,source_or_target_model_debug_updates=0,
        real_data_model_forward_calls=0,synthetic_optimizer_updates=0,new_model_parameters=0,
        runtime_entry_sha256=c.sha(c.ROOT/'scripts/pm16_risk_weighting/runtime_entry.py'),
        seconds=time.perf_counter()-start)
    c.write(c.PUBLIC/'P0_ACCEPTANCE.json',value)
    print('PM16_BALANCED_RISK_ACCEPTANCE_PASS_ZERO_OPTIMIZER',flush=True)
    return value

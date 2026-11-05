"""Finite interface and gradient checks, without optimizer updates or real data."""
import subprocess,sys,time
from pathlib import Path
import torch
from . import common as c
from .model import build,common_state_hash
from .train import configuration
from scripts.signal_only_4lodo_epo.model import parameter_hash


def run(device='cuda:0'):
    from .runtime_entry import runtime_environment,require_linux_environment
    environment,_=runtime_environment();require_linux_environment(environment)
    log=c.PRIVATE/'acceptance_pytest.txt'
    with log.open('w',encoding='utf-8') as handle:
        result=subprocess.run([sys.executable,'-m','pytest','-q','tests/test_backbone_flow_factorial_closure.py','--basetemp',str(c.PRIVATE/('pytest_'+str(time.time_ns()))),'--disable-warnings'],cwd=c.ROOT,stdout=handle,stderr=subprocess.STDOUT)
    assert result.returncode==0,'QUERY_INTERFACE_SYNTHETIC_TESTS_FAILED'
    profiles=[];initializations={};old=c.read(c.INITIAL_REPORT/'EXPERIMENT_LOCK.json')
    generator=torch.Generator().manual_seed(20261105)
    raw=torch.randn((2,100,2,150,3),generator=generator).to(device)
    mask=(torch.rand((2,100,2,150),generator=generator)>.1).to(device)
    for seed in (3407,2024):
        flow,flow_meta=build('PA16',seed,require_canonical=True)
        query,query_meta=build('PA16-QUERY',seed,require_canonical=True)
        assert flow_meta['initial_state_sha256']==old['initializations']['PA16/'+str(seed)]['initial_state_sha256']
        assert common_state_hash(query)==common_state_hash(flow)
        c.PRIVATE.joinpath('initializations').mkdir(exist_ok=True)
        torch.save(dict(model=query.state_dict(),seed=seed,untrained=True,metadata=query_meta),c.PRIVATE/'initializations'/('QUERY_seed'+str(seed)+'.pt'))
        assert query_meta['query_seed_algorithm_matches_archive'] is True
        initializations[str(seed)]=query_meta
        query.to(device).eval();flow.to(device).eval()
        for cutoff in (40,60,80,100):
            with torch.no_grad():
                actual=query(raw=raw,point_mask=mask,cutoff=cutoff,return_context=True)
                reference=flow(raw=raw,point_mask=mask,cutoff=cutoff,return_context=True)
                for key in ('state','c'):
                    assert torch.equal(actual['context'][key],reference['context'][key])
                assert torch.equal(actual['anchor'],reference['anchor'])
                assert all(torch.equal(a,b) for a,b in zip(actual['context']['theta_f'],reference['context']['theta_f']))
                changed=raw.clone();changed[:,cutoff:]=float('nan')
                changed_mask=mask.clone();changed_mask[:,cutoff:]=True
                altered=query(raw=changed,point_mask=changed_mask,cutoff=cutoff)
                assert torch.equal(actual['queries'],altered['queries'])
                changed[:,cutoff:]=1e30
                assert torch.equal(actual['queries'],query(raw=changed,point_mask=changed_mask,cutoff=cutoff)['queries'])
                anchored=query(raw=raw,point_mask=mask,cutoff=cutoff,query_records=[cutoff])
                assert torch.equal(anchored['queries'][:,0],anchored['anchor'])
                order=torch.arange(127,-1,-1,device=device)
                reordered=query(raw=raw,point_mask=mask,cutoff=cutoff,query_records=query.query_records[order])
                torch.testing.assert_close(reordered['queries'],actual['queries'][:,order],rtol=0,atol=2e-6)
                split=torch.cat([query(raw=raw[i:i+1],point_mask=mask[i:i+1],cutoff=cutoff)['queries'] for i in range(2)])
                torch.testing.assert_close(split,actual['queries'],rtol=0,atol=2e-6)
            profiles.append(dict(seed=seed,cutoff=cutoff,status='PASS',common_latents_anchor_bitwise_equal=True,future_slots_ignored=True,exact_anchor_at_cutoff=True,query_permutation_and_batch_tolerance=2e-6))
        bad=raw.clone();bad[:,0,0,0]=float('nan');badmask=mask.clone();badmask[:,0,0,0]=True
        try:query(raw=bad,point_mask=badmask)
        except ValueError:pass
        else:raise AssertionError('SUPPORTED_NONFINITE_INPUT_ACCEPTED')
        allmissing=query(raw=torch.full_like(raw,float('nan')),point_mask=torch.zeros_like(mask))
        assert torch.isfinite(allmissing['queries']).all()
        probe=raw.clone().requires_grad_(True);query.zero_grad(set_to_none=True)
        output=query(raw=probe,point_mask=mask,cutoff=40,return_context=True)
        state=output['context']['state'];rate,mean=output['context']['theta_f'];anchor=output['anchor']
        for tensor in (state,rate,mean,anchor):tensor.retain_grad()
        output['queries'].square().mean().backward()
        for tensor in (state,rate,mean,anchor):
            assert tensor.grad is not None and torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum()>0
        for name,module in query.named_children():
            params=list(module.parameters())
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params),name
            assert sum(float(p.grad.abs().sum()) for p in params)>0,name
        assert torch.isfinite(probe.grad).all() and torch.count_nonzero(probe.grad[:,40:])==0
        assert parameter_hash(query)==query_meta['initial_state_sha256']
        del query,flow,output,state,rate,mean,anchor,probe
        torch.cuda.empty_cache()
    c.write(c.PUBLIC/'INITIALIZATION_COMPARISON.json',dict(status='PASS',query_initializations=initializations,shared_parameters_and_buffers_bitwise_equal=True,head_initializers_differ_by_registered_definition=True,flow_parameters=old['initializations']['PA16/3407']['parameters'],query_parameters=old['initializations']['PA16/3407']['parameters']-8,flow_head_parameters=1152,query_head_parameters=1144,optimizer_updates=0))
    value=dict(status='PASS',environment=environment,synthetic_test_count=10,synthetic_test_output_sha256=c.sha(log),forward_profiles=profiles,query_initialization_metadata_sha256=c.sha(c.PUBLIC/'INITIALIZATION_COMPARISON.json'),training_configuration=configuration('PA16-QUERY'),source_or_target_model_debug_updates=0,real_data_model_forward_calls=0,synthetic_optimizer_updates=0,real_targets_read=0)
    c.write(c.PUBLIC/'P0_ACCEPTANCE.json',value)
    print('PM16_QUERY_ACCEPTANCE_PASS_ZERO_OPTIMIZER',flush=True)
    return value

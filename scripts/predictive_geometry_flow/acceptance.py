"""Finite synthetic Linux/GPU integration acceptance, with zero optimizer updates."""
from pathlib import Path
import platform,subprocess,sys,time
import torch
from . import common as c
from .model import build
from .geometry import MODES
from scripts.common_flow_state_encoder_factorial.runtime_entry import state_hash

TOLERANCE=2e-6


def run(device='cuda:0'):
    assert platform.system()=='Linux' and torch.device(device).type=='cuda'
    torch.set_num_threads(2)
    test_log=c.PRIVATE/'acceptance_pytest.txt'
    with test_log.open('w',encoding='utf-8') as handle:
        tests=subprocess.run([sys.executable,'-m','pytest','-q','tests/test_predictive_geometry_flow.py',
            '--basetemp',str(c.PRIVATE/('pytest_gpu_host_'+str(time.time_ns())))],cwd=c.ROOT,stdout=handle,stderr=subprocess.STDOUT)
    assert tests.returncode==0,'GEOMETRY_REFERENCE_MATH_TESTS_FAILED'
    generator=torch.Generator(device='cpu').manual_seed(20261105)
    raw=(.1*torch.randn(2,100,2,150,3,generator=generator)).to(device)
    mask=(torch.rand(2,100,2,150,generator=generator)>.15).to(device)
    mask[:,7]=False
    initial={};archives={};maximum=0.;checks=0;grad_modules=set()
    for seed in (3407,2024):
        base,base_meta=build('PM16',seed,require_canonical=True)
        initial['PM16/'+str(seed)]=base_meta
        base=base.to(device).eval()
        hashes=[]
        for arm in MODES:
            network,meta=build(arm,seed,require_canonical=True)
            assert meta['parameters']==meta['active_parameters']==106237
            assert sum(p.numel() for p in network.refiner.parameters())==5712
            base_tensors={k:v for k,v in network.state_dict().items() if not k.startswith('refiner.')}
            assert state_hash(base_tensors)==base_meta['initial_state_sha256']
            hashes.append(meta['initial_state_sha256']);initial[arm+'/'+str(seed)]=meta
            filename=arm.replace('-','_')+'_seed'+str(seed)+'.pt'
            archive=c.PRIVATE/'initializations'/filename;archive.parent.mkdir(parents=True,exist_ok=True)
            torch.save(dict(model={k:v.detach().cpu().clone() for k,v in network.state_dict().items()},
                untrained=True,seed=seed,arm=arm,initial_state_sha256=meta['initial_state_sha256']),archive)
            archives[arm+'/'+str(seed)]=dict(filename=filename,sha256=c.sha(archive),initial_state_sha256=meta['initial_state_sha256'])
            network=network.to(device).eval()
            with torch.no_grad():
                for cutoff in (40,60,80,100):
                    query=torch.tensor([cutoff,101,1000,5000],device=device)
                    expected=base(raw,mask,query_records=query,cutoff=cutoff)
                    actual=network(raw,mask,query_records=query,cutoff=cutoff,return_context=True)
                    diff=float((actual['queries']-expected['queries']).abs().max());maximum=max(maximum,diff)
                    torch.testing.assert_close(actual['queries'],expected['queries'],rtol=TOLERANCE,atol=TOLERANCE)
                    assert torch.equal(actual['queries'][:,0],actual['anchor'])
                    assert actual['context']['refinement']['normalized_jacobian'].shape==(2,16,48)
                    hidden=raw.clone()
                    hidden[:,cutoff:]=float('nan')
                    obscured=network(hidden,mask,query_records=query,cutoff=cutoff)
                    torch.testing.assert_close(actual['queries'],obscured['queries'],rtol=0,atol=0)
                    hidden[:,cutoff:]=1e30
                    torch.testing.assert_close(actual['queries'],network(hidden,mask,query_records=query,cutoff=cutoff)['queries'],rtol=0,atol=0)
                    reordered=network(raw,mask,query_records=query.flip(0),cutoff=cutoff,return_context=True)
                    torch.testing.assert_close(reordered['queries'],actual['queries'].flip(1),rtol=TOLERANCE,atol=TOLERANCE)
                    torch.testing.assert_close(reordered['context']['refinement']['normalized_jacobian'],actual['context']['refinement']['normalized_jacobian'],rtol=0,atol=0)
                    single=network(raw,mask,query_records=query[2:3],cutoff=cutoff)
                    torch.testing.assert_close(single['queries'],actual['queries'][:,2:3],rtol=TOLERANCE,atol=TOLERANCE)
                    split=torch.cat([network(raw[k:k+1],mask[k:k+1],query_records=query,cutoff=cutoff)['queries'] for k in range(2)])
                    torch.testing.assert_close(split,actual['queries'],rtol=TOLERANCE,atol=TOLERANCE)
                    checks+=7
                missing=network(torch.zeros_like(raw),torch.zeros_like(mask))
                assert torch.isfinite(missing['queries']).all()
                invalid=raw.clone();invalid[0,0,0,0,0]=float('nan')
                invalid_mask=mask.clone();invalid_mask[0,0,0,0]=True
                try:network(invalid,invalid_mask)
                except ValueError:pass
                else:raise AssertionError('LEGAL_INPUT_NONFINITE_MUST_FAIL')
            # Backpropagation only. These synthetic model copies are discarded.
            network.zero_grad(set_to_none=True)
            output=network(raw,mask)
            (output['queries'].square().mean()+output['anchor'].square().mean()).backward()
            assert network.refiner.proposal[-1].weight.grad.norm()>0
            assert torch.equal(network.refiner.proposal[0].weight.grad,torch.zeros_like(network.refiner.proposal[0].weight.grad))
            network.zero_grad(set_to_none=True)
            with torch.no_grad():
                network.refiner.proposal[-1].weight.fill_(.02)
                network.refiner.proposal[-1].bias.fill_(.01)
            output=network(raw,mask,return_context=True)
            info=output['context']['refinement']
            assert not info['jacobian'].requires_grad and not info['rho'].requires_grad
            assert torch.all(info['delta'].norm(dim=-1)<.25)
            (output['queries'].square().mean()+output['anchor'].square().mean()).backward()
            for name,module in network.named_children():
                parameters=[p for p in module.parameters() if p.requires_grad]
                if not parameters:continue
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters),name
                assert sum(float(p.grad.abs().sum()) for p in parameters)>0,name
                grad_modules.add(name)
            assert network.refiner.proposal[0].weight.grad.norm()>0
            del network
            torch.cuda.empty_cache()
        assert len(set(hashes))==1
        del base
    old=c.read(c.CLOSURE_REPORT/'EXPERIMENT_LOCK.json')['initializations']
    for seed in (3407,2024):initial['PA16-QUERY/'+str(seed)]=old['PA16-QUERY/'+str(seed)]
    c.write(c.PUBLIC/'INITIALIZATION_COMPARISON.json',dict(initializations=initial,untrained_archives=archives,
        all_three_same_seed_full_states_equal=True,base_parameters=100525,new_parameters=5712,total_parameters=106237))
    result=dict(status='PASS',integration_checks=checks,reference_math_tests=18,reference_math_test_log_sha256=c.sha(test_log),maximum_zero_refinement_encoded_difference=maximum,
        tested_code_sha256={p.relative_to(c.ROOT).as_posix():c.sha(p) for p in
            [c.ROOT/'scripts/predictive_geometry_flow'/name for name in ('model.py','geometry.py','acceptance.py')]+[c.ROOT/'tests/test_predictive_geometry_flow.py']},
        FP32_output_tolerance=TOLERANCE,synthetic_only=True,real_data_debug_optimizer_updates=0,
        synthetic_optimizer_updates=0,all_common_modules_trainable=True,nonzero_refinement_gradient_modules=sorted(grad_modules),
        initial_first_layer_zero_gradient_expected=True,full_input_gradient_not_called_prediction_metric=True,
        independent_fixed_probes=True,future_label_or_mask_metric_inputs=False)
    c.write(c.PUBLIC/'P0_ACCEPTANCE.json',result)
    print('PREDICTIVE_GEOMETRY_GPU_ACCEPTANCE_PASS',checks,flush=True)
    return result

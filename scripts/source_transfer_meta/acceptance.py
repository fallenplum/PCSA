"""Finite synthetic Linux/A6000 integration; no optimizer updates."""
import platform,subprocess,sys,time
import numpy as np
import torch
from . import common as c
from .model import build,FunctionalHead,head_parameters,HEAD_MODULES,NEW_ARMS
from .meta import partitions,accumulate_meta,meta_term
from .train import microbatch_objective
from scripts.common_flow_state_encoder_factorial import train as original_train
from scripts.signal_only_4lodo_epo.train import seed_training


def run(device='cuda:0'):
    assert platform.system()=='Linux' and torch.device(device).type=='cuda'
    torch.set_num_threads(2)
    test_log=c.PRIVATE/'acceptance_pytest.txt'
    with test_log.open('w',encoding='utf-8') as handle:
        tests=subprocess.run([sys.executable,'-m','pytest','-q','tests/test_source_transfer_meta.py',
            '--basetemp',str(c.PRIVATE/('pytest_gpu_host_'+str(time.time_ns())))],cwd=c.ROOT,stdout=handle,stderr=subprocess.STDOUT)
    assert tests.returncode==0,'CONDITIONAL_META_MATH_TESTS_FAILED'
    generator=torch.Generator().manual_seed(20261106)
    raw=(.1*torch.randn(4,100,2,150,3,generator=generator)).to(device)
    mask=(torch.rand(4,100,2,150,generator=generator)>.15).to(device);mask[:,7]=False
    qmask=torch.ones(4,128,device=device,dtype=torch.bool);qmask[0,2:]=False
    target=torch.randn(4,128,generator=generator).to(device);target[~qmask]=float('nan')
    aa=torch.tensor([.5,.4,.3,.2],device=device);am=torch.tensor([1,0,1,1],device=device,dtype=torch.bool)
    ay=aa+.1;auxam=torch.tensor([1,1,0,1],device=device,dtype=torch.bool)
    args=(dict(raw=raw,point_mask=mask),target,qmask,aa,am,int(qmask.sum()),int(am.sum()),60,ay,auxam,int(auxam.sum()))
    initial={};archives={};checks=0;maximum=0.;encoder_difference=0.
    for seed in (3407,2024):
        base,base_meta=build('PM16',seed,require_canonical=True);initial['PM16/'+str(seed)]=base_meta
        base=base.to(device).eval();hashes=[]
        for arm in NEW_ARMS:
            base.eval()
            network,metadata=build(arm,seed,require_canonical=True)
            assert sum(p.numel() for p in network.parameters())==100525
            assert sum(p.numel() for p in head_parameters(network).values())==18953
            assert metadata['initial_state_sha256']==base_meta['initial_state_sha256']
            hashes.append(metadata['initial_state_sha256']);initial[arm+'/'+str(seed)]=metadata
            filename=arm.replace('-','_')+'_seed'+str(seed)+'.pt';path=c.PRIVATE/'initializations'/filename;path.parent.mkdir(parents=True,exist_ok=True)
            torch.save(dict(model={k:v.detach().cpu().clone() for k,v in network.state_dict().items()},
                untrained=True,seed=seed,arm=arm,initial_state_sha256=metadata['initial_state_sha256']),path)
            archives[arm+'/'+str(seed)]=dict(filename=filename,sha256=c.sha(path),initial_state_sha256=metadata['initial_state_sha256'])
            network=network.to(device).eval()
            with torch.no_grad():
                for cutoff in (40,60,80,100):
                    query=torch.tensor([cutoff,101,1000,5000],device=device)
                    expected=base(raw,mask,query_records=query,cutoff=cutoff)
                    actual=network(raw,mask,query_records=query,cutoff=cutoff,return_context=True)
                    difference=float((actual['queries']-expected['queries']).abs().max());maximum=max(maximum,difference)
                    torch.testing.assert_close(actual['queries'],expected['queries'],rtol=0,atol=0)
                    assert torch.equal(actual['queries'][:,0],actual['anchor'])
                    assert actual['context']['summary'].shape==(4,128)
                    direct=FunctionalHead(network)(actual['context']['summary'],query,cutoff)
                    torch.testing.assert_close(actual['queries'],direct['queries'],rtol=0,atol=0)
                    changed=raw.clone();changed[:,cutoff:]=float('nan')
                    torch.testing.assert_close(actual['queries'],network(changed,mask,query_records=query,cutoff=cutoff)['queries'],rtol=0,atol=0)
                    changed[:,cutoff:]=1e30
                    torch.testing.assert_close(actual['queries'],network(changed,mask,query_records=query,cutoff=cutoff)['queries'],rtol=0,atol=0)
                    checks+=5
            # Same original stochastic forward/backward, then add only head meta-gradients.
            base.train();base.zero_grad(set_to_none=True);seed_training(20261106)
            expected,_=original_train.microbatch_objective(base,'PM16',*args);expected.backward()
            network.train();network.zero_grad(set_to_none=True);seed_training(20261106)
            actual,components,cache,_=microbatch_objective(network,arm,*args)
            actual.backward();torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            for (name,p),(other,q) in zip(network.named_parameters(),base.named_parameters()):
                assert name==other
                torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)
            before={n:p.grad.detach().clone() for n,p in network.named_parameters() if n.split('.')[0] not in HEAD_MODULES}
            partition=partitions(['SRC_A','SRC_A','SRC_B','SRC_B'],('SRC_A','SRC_B'),seed,0,0,qmask.cpu().numpy())
            head=FunctionalHead(network);parameters=head_parameters(network)
            zero,_=meta_term(head,parameters,cache,partition[arm.rsplit('-',1)[1]],network.query_records,60,alpha=0.)
            assert float(zero.detach())==0.
            for gradient in torch.autograd.grad(zero,tuple(parameters.values())):
                torch.testing.assert_close(gradient,torch.zeros_like(gradient),rtol=0,atol=1e-7)
            snapshot={n:p.detach().clone() for n,p in network.named_parameters()}
            record=accumulate_meta(network,head,cache,partition,arm,60,diagnostics=True)
            assert not record['skipped'] and record['virtual_inner_steps']==1 and record['meta_head_gradient_norm']>0
            assert abs(record['A_full']+record['B_before']-float(actual.detach()))<2e-6
            for name,p in network.named_parameters():
                assert torch.equal(p,snapshot[name]) and p.grad is not None and torch.isfinite(p.grad).all()
                if name in before:
                    difference=float((p.grad-before[name]).abs().max());encoder_difference=max(encoder_difference,difference)
                    assert torch.equal(p.grad,before[name])
            checks+=7
            del network,head;torch.cuda.empty_cache()
        assert len(set(hashes))==1
        del base;torch.cuda.empty_cache()
    old=c.read(c.CLOSURE_REPORT/'EXPERIMENT_LOCK.json')['initializations']
    for seed in (3407,2024):initial['PA16-QUERY/'+str(seed)]=old['PA16-QUERY/'+str(seed)]
    c.write(c.PUBLIC/'INITIALIZATION_COMPARISON.json',dict(initializations=initial,untrained_archives=archives,
        all_DOM_MIX_PM16_same_seed_full_states_equal=True,total_parameters=100525,head_parameters=18953,encoder_parameters=81572,new_parameters=0))
    files=[c.ROOT/'scripts/source_transfer_meta'/n for n in ('model.py','meta.py','train.py','acceptance.py')]+[c.ROOT/'tests/test_source_transfer_meta.py']
    result=dict(status='PASS',integration_checks=checks,reference_math_tests=8,reference_math_test_log_sha256=c.sha(test_log),
        maximum_original_PM16_encoded_difference=maximum,maximum_meta_encoder_gradient_difference=encoder_difference,
        tested_code_sha256={p.relative_to(c.ROOT).as_posix():c.sha(p) for p in files},synthetic_only=True,
        real_data_debug_optimizer_updates=0,synthetic_optimizer_updates=0,nonzero_GPU_synthetic_virtual_steps=4,
        zero_alpha_GPU_synthetic_virtual_constructions=4,CPU_synthetic_virtual_constructions='bounded_eight_test_cases_including_finite_difference;discarded',
        full_denominator_replacement_verified=True,head_second_order_finite_difference_CPU=True,
        base_loss_and_all_gradients_original_PM16_identical=True,alpha_zero_recovery_verified=True,
        real_optimizer_or_parameter_state_changed=False,extra_meta_encoder_forwards=0)
    c.write(c.PUBLIC/'P0_ACCEPTANCE.json',result);print('SOURCE_TRANSFER_META_GPU_ACCEPTANCE_PASS',checks,flush=True)
    return result

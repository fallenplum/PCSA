"""Bounded synthetic acceptance on Linux/A6000, zero optimizer updates."""
import inspect,platform,subprocess,sys,time
import numpy as np
import torch
from . import common as c
from .model import build,ARMS
from .teacher_stage import run as fit_teachers
from scripts.common_flow_state_encoder_factorial.runtime_entry import state_hash

def run(device='cuda:0'):
    assert platform.system()=='Linux' and torch.device(device).type=='cuda'
    log=c.PRIVATE/'acceptance_pytest.txt'
    with log.open('w',encoding='utf-8') as out:
        test=subprocess.run([sys.executable,'-m','pytest','-q','tests/test_future_subspace_distillation.py',
            '--basetemp',str(c.PRIVATE/('p0_'+str(time.time_ns())))],cwd=c.ROOT,stdout=out,stderr=subprocess.STDOUT)
    assert test.returncode==0,'FSD_MATH_TESTS_FAILED'
    rng=np.random.default_rng(20261106)
    raw=torch.tensor(rng.normal(size=(2,100,2,150,3))*.1,dtype=torch.float32,device=device)
    mask=torch.tensor(rng.random((2,100,2,150))>.1,device=device);mask[:,7]=False
    inp=dict(raw=raw,point_mask=mask)
    initial={};archives={};checks=0;maximum=0.;gradient_checks=[]
    for seed in (3407,2024):
        base,bmeta=build('PM16',seed,require_canonical=True);initial['PM16/'+str(seed)]=bmeta;base=base.to(device).eval()
        fullstate=None
        for arm in ARMS:
            network,meta=build(arm,seed,require_canonical=True);initial[arm+'/'+str(seed)]=meta
            state={k:v.detach().cpu().clone() for k,v in network.state_dict().items()}
            assert not any('teacher' in k for k in state)
            if fullstate is None:fullstate=state
            for name,value in state.items():assert torch.equal(value,fullstate[name]),name
            assert meta['common_initial_state_sha256']==bmeta['initial_state_sha256']
            filename=arm+'_seed'+str(seed)+'.pt';path=c.PRIVATE/'initializations'/filename;path.parent.mkdir(parents=True,exist_ok=True)
            torch.save(dict(model=state,untrained=True,seed=seed,arm=arm,initial_state_sha256=meta['initial_state_sha256']),path)
            archives[arm+'/'+str(seed)]=dict(filename=filename,sha256=c.sha(path))
            assert set(inspect.signature(network.forward).parameters)=={'raw','point_mask','query_records','cutoff','return_context','fusion_zero'}
            network=network.to(device).eval()
            for cutoff in (40,60,80,100):
                query=torch.tensor([cutoff,101,1000,5000],device=device)
                with torch.no_grad():
                    expected=base(**inp,query_records=query,cutoff=cutoff)
                    out=network(**inp,query_records=query,cutoff=cutoff)
                    diff=float((out['queries']-expected['queries']).abs().max());maximum=max(maximum,diff)
                    torch.testing.assert_close(out['queries'],expected['queries'],rtol=1e-6,atol=2e-6)
                    assert torch.equal(out['queries'][:,0],out['anchor'])
                    dirty=raw.clone();dirty[:,cutoff:]=float('nan');dirty[~mask]=float('nan')
                    torch.testing.assert_close(network(raw=dirty,point_mask=mask,query_records=query,cutoff=cutoff)['queries'],out['queries'],rtol=0,atol=0)
                    torch.testing.assert_close(network(**inp,query_records=query.flip(0),cutoff=cutoff)['queries'],out['queries'].flip(1),rtol=1e-6,atol=2e-6)
                    torch.testing.assert_close(network(**inp,query_records=query[2:3],cutoff=cutoff)['queries'],out['queries'][:,2:3],rtol=1e-6,atol=2e-6)
                    split=torch.cat([network(raw=raw[i:i+1],point_mask=mask[i:i+1],query_records=query,cutoff=cutoff)['queries'] for i in range(2)])
                    torch.testing.assert_close(split,out['queries'],rtol=1e-6,atol=2e-6)
                checks+=6
            network.zero_grad(set_to_none=True)
            network(**inp)['queries'].square().mean().backward()
            assert network.future_fusion.weight.grad.norm()>0
            assert not network.future_code[0].weight.grad.any()
            network.zero_grad(set_to_none=True)
            with torch.no_grad():network.future_fusion.weight.fill_(.005)
            network(**inp)['queries'].square().mean().backward()
            for name,module in network.named_children():
                pp=list(module.parameters())
                if pp:
                    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in pp),name
                    assert sum(float(p.grad.abs().sum()) for p in pp)>0,name
            gradient_checks.append(dict(arm=arm,seed=seed,zero_fusion_initial_code_main_gradient_zero=True,
                nonzero_synthetic_fusion_all_active_modules_have_gradient=True,optimizer_updates=0))
            with torch.no_grad():
                network.eval();assert torch.isfinite(network(raw=torch.full_like(raw,float('nan')),point_mask=torch.zeros_like(mask))['queries']).all()
                dirty=raw.clone();dirty[0,0,0,0]=float('nan')
                badmask=mask.clone();badmask[0,0,0,0]=True
                try:network(raw=dirty,point_mask=badmask)
                except ValueError:pass
                else:raise AssertionError('OBSERVED_NONFINITE_NOT_REJECTED')
                expected=network(**inp)['queries']
                # Export/load without teacher products: no teacher fitted or loaded anywhere in this function yet.
                restored,_=build(arm,seed,require_canonical=True);restored.load_state_dict(network.cpu().state_dict());restored=restored.to(device).eval();network=network.to(device)
                torch.testing.assert_close(restored(**inp)['queries'],expected,rtol=1e-6,atol=2e-6)
            network.train();network.zero_grad(set_to_none=True)
            network(raw=raw.repeat(4,1,1,1,1),point_mask=mask.repeat(4,1,1,1))['queries'].square().mean().backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in network.parameters())
            checks+=6
            del restored,network;torch.cuda.empty_cache()
        del base
    old=c.read(c.CLOSURE_REPORT/'EXPERIMENT_LOCK.json')['initializations']
    for seed in (3407,2024):initial['PA16-QUERY/'+str(seed)]=old['PA16-QUERY/'+str(seed)]
    c.write(c.PUBLIC/'INITIALIZATION_COMPARISON.json',dict(initializations=initial,untrained_archives=archives,
        three_full_states_equal=True,base_parameters=100525,new_parameters=5416,total_parameters=105941))
    fit_teachers()
    paths=[c.ROOT/'scripts/future_subspace_distillation'/name for name in ('common.py','teacher.py','teacher_stage.py','model.py','losses.py','io.py','acceptance.py')]+[c.ROOT/'tests/test_future_subspace_distillation.py']
    value=dict(status='PASS',integration_checks=checks,mathematical_tests=15,maximum_zero_fusion_encoded_difference=maximum,
        tested_code_sha256={p.relative_to(c.ROOT).as_posix():c.sha(p) for p in paths},gradient_checks=gradient_checks,
        debug_optimizer_updates=0,synthetic_optimizer_updates=0,restore_atol=2e-6,restore_rtol=1e-6,
        exported_student_teacher_independent=True,teacher_fit_manifest_sha256=c.sha(c.PUBLIC/'TEACHER_FIT_MANIFEST.json'))
    c.write(c.PUBLIC/'P0_ACCEPTANCE.json',value);print('FSD_P0_PASS',checks,flush=True)
    return value

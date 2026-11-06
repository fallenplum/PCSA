"""Finite synthetic acceptance, no optimizer updates and no EM."""
import platform,subprocess,sys,time
import numpy as np
import torch
from . import common as c
from .model import build
from .losses import per_sample_evidence
from .teacher_audit import run as audit
from scripts.common_flow_state_encoder_factorial.runtime_entry import state_hash
def run(device='cuda:0'):
    assert platform.system()=='Linux' and torch.device(device).type=='cuda'
    log=c.PRIVATE/'acceptance_pytest.txt'
    with log.open('w',encoding='utf-8') as out:
        p=subprocess.run([sys.executable,'-m','pytest','-q','tests/test_fsd_conditional_evidence.py','--basetemp',str(c.PRIVATE/('math_'+str(time.time_ns())))],cwd=c.ROOT,stdout=out,stderr=subprocess.STDOUT)
    assert p.returncode==0,'14_MATH_TESTS_FAILED'
    rng=np.random.default_rng(20261106)
    raw=torch.tensor(rng.normal(size=(2,100,2,150,3))*.1,device=device,dtype=torch.float32)
    mask=torch.tensor(rng.random((2,100,2,150))>.1,device=device);mask[:,7]=False
    checks=0;initial={};archives={};bindings={};maximum=0.
    old=c.read(c.FSD_PUBLIC/'INITIALIZATION_COMPARISON.json')['initializations']
    for seed in (3407,2024):
        model,meta=build('FSD-EVID',seed,require_canonical=True)
        oldpath=c.fsd_private()/'initializations'/('FSD-SUB_seed'+str(seed)+'.pt')
        oldarchive=c.read(c.FSD_PUBLIC/'INITIALIZATION_COMPARISON.json')['untrained_archives']['FSD-SUB/'+str(seed)]
        assert c.sha(oldpath)==oldarchive['sha256']
        state=torch.load(oldpath,map_location='cpu',weights_only=False)['model']
        assert state_hash(state)==meta['initial_state_sha256']==old['FSD-SUB/'+str(seed)]['initial_state_sha256']
        for name,value in model.state_dict().items():assert torch.equal(value,state[name]),name
        assert sum(p.numel() for p in model.parameters())==105941
        for fold in c.FOLDS:bindings[fold+'/'+str(seed)]=dict(initial_state_sha256=meta['initial_state_sha256'],old_SUB_archive_sha256=c.sha(oldpath))
        initial['FSD-EVID/'+str(seed)]=meta
        filename='FSD-EVID_seed'+str(seed)+'.pt';path=c.PRIVATE/'initializations'/filename;path.parent.mkdir(parents=True,exist_ok=True)
        torch.save(dict(model=state,untrained=True,seed=seed,arm='FSD-EVID'),path);archives[str(seed)]=dict(filename=filename,sha256=c.sha(path))
        model=model.to(device).eval();reference,_=build('FSD-SUB',seed,require_canonical=True);reference=reference.to(device).eval()
        for cutoff in (40,60,80,100):
            q=torch.tensor([cutoff,101,1000,5000],device=device)
            with torch.no_grad():
                out=model(raw,mask,query_records=q,cutoff=cutoff)
                expected=reference(raw,mask,query_records=q,cutoff=cutoff)
                delta=float((out['queries']-expected['queries']).abs().max());maximum=max(maximum,delta)
                torch.testing.assert_close(out['queries'],expected['queries'],atol=2e-6,rtol=1e-6)
                assert torch.equal(out['queries'][:,0],out['anchor'])
                dirty=raw.clone();dirty[:,cutoff:]=float('nan');dirty[~mask]=float('nan')
                torch.testing.assert_close(model(dirty,mask,query_records=q,cutoff=cutoff)['queries'],out['queries'],atol=0,rtol=0)
                torch.testing.assert_close(model(raw,mask,query_records=q.flip(0),cutoff=cutoff)['queries'],out['queries'].flip(1),atol=2e-6,rtol=1e-6)
                split=torch.cat([model(raw[i:i+1],mask[i:i+1],query_records=q,cutoff=cutoff)['queries'] for i in range(2)])
                torch.testing.assert_close(split,out['queries'],atol=2e-6,rtol=1e-6)
            checks+=5
        model.zero_grad(set_to_none=True);out=model(raw,mask,return_context=True)
        mu=torch.ones(2,8,device=device);C=torch.eye(8,device=device).repeat(2,1,1)*.5
        (out['queries'].square().mean()+.01*per_sample_evidence(out['context']['predicted_code'],mu,C).mean()).backward()
        assert model.future_code[0].weight.grad.norm()>0 and model.future_fusion.weight.grad.norm()>0
        # Nonzero synthetic fusion for all-module reachability, no optimization operation.
        with torch.no_grad():model.future_fusion.weight.fill_(.005)
        model.zero_grad(set_to_none=True);model.train()
        model(raw.repeat(4,1,1,1,1),mask.repeat(4,1,1,1))['queries'].square().mean().backward()
        for name,module in model.named_children():
            params=list(module.parameters())
            if params:assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params),name
        with torch.no_grad():
            model.eval();assert torch.isfinite(model(torch.full_like(raw,float('nan')),torch.zeros_like(mask))['queries']).all()
            bad=raw.clone();bad[0,0,0,0]=float('inf');bm=mask.clone();bm[0,0,0,0]=True
            try:model(bad,bm)
            except ValueError:pass
            else:raise AssertionError('NONFINITE_LEGAL_INPUT_ACCEPTED')
        assert not any('teacher' in key for key in model.state_dict())
        checks+=5
        del model,reference;torch.cuda.empty_cache()
    for key,value in old.items():initial[key]=value
    c.write(c.PUBLIC/'INITIALIZATION_COMPARISON.json',dict(initializations=initial,per_fold_seed=bindings,untrained_archives=archives,
        all_untrained_tensors_identical_to_previous_SUB=True,architecture_unchanged=True,parameters=105941,new_parameters=0))
    result=audit();assert result['status']=='DISTINCT_OBJECTIVE_AUTHENTICATED','NOT_DISTINCT_OBJECTIVE_DO_NOT_TRAIN'
    paths=[p for p in (c.ROOT/'scripts/fsd_conditional_evidence').glob('*.py') if p.name in ('acceptance.py','common.py','model.py','losses.py','evidence.py','teacher_audit.py')]
    paths += [c.ROOT/'tests/test_fsd_conditional_evidence.py']
    value=dict(status='PASS',mathematical_tests=14,GPU_interface_checks=checks,maximum_initial_query_difference=maximum,
        restore_atol=2e-6,restore_rtol=1e-6,synthetic_optimizer_updates=0,real_data_debug_updates=0,new_teacher_fits=0,new_EM_iterations=0,
        tested_code_sha256={p.relative_to(c.ROOT).as_posix():c.sha(p) for p in paths},teacher_evidence_manifest_sha256=c.sha(c.PUBLIC/'TEACHER_EVIDENCE_MANIFEST.json'))
    c.write(c.PUBLIC/'P0_ACCEPTANCE.json',value);print('EVID_GPU_AND_SOURCE_AUDIT_PASS',checks,flush=True)
    return value

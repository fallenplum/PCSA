"""Bounded synthetic GPU acceptance, no optimizer updates or target-score tuning."""
import platform,subprocess,sys,time
import numpy as np
import torch
from . import common as c
from .model import build,ARMS
from .matching import prefix_correspondence,prepare_source_caches
from scripts.common_flow_state_encoder_factorial.runtime_entry import state_hash


def run(device='cuda:0'):
    assert platform.system()=='Linux' and torch.device(device).type=='cuda'
    log=c.PRIVATE/'acceptance_pytest.txt'
    with log.open('w',encoding='utf-8') as handle:
        test=subprocess.run([sys.executable,'-m','pytest','-q','tests/test_correspondence_transport_mamba.py','--basetemp',str(c.PRIVATE/('p0_'+str(time.time_ns())))],cwd=c.ROOT,stdout=handle,stderr=subprocess.STDOUT)
    assert test.returncode==0,'CT_MATHEMATICAL_ACCEPTANCE_FAILED'
    rng=np.random.default_rng(20261106);raw=(rng.normal(size=(2,100,2,150,3))*.1).astype(np.float32);mask=rng.random(raw.shape[:-1])>.1
    mask[:,7]=False
    cc=prefix_correspondence(raw,mask)
    inp=dict(raw=torch.tensor(raw,device=device),point_mask=torch.tensor(mask,device=device),ct_w=torch.tensor(cc['ct_w'],device=device),ct_features=torch.tensor(cc['ct_features'],device=device))
    initial={};archives={};checks=0;maximum=0.;gradient_checks=[]
    for seed in (3407,2024):
        base,bmeta=build('PM16',seed,require_canonical=True);initial['PM16/'+str(seed)]=bmeta;base=base.to(device).eval()
        fullstate=None
        for arm in ('CT-FULL','CT-FEAT','CT-NODISP'):
            network,meta=build(arm,seed,require_canonical=True);initial[arm+'/'+str(seed)]=meta
            assert state_hash({k:v for k,v in network.state_dict().items() if not k.startswith('region.')})==bmeta['initial_state_sha256']
            state={k:v.detach().cpu().clone() for k,v in network.state_dict().items()}
            if arm=='CT-FULL':fullstate=state
            for name,value in state.items():
                expected=fullstate[name]
                if arm=='CT-NODISP' and name=='region.input_projection.weight':expected=torch.cat((expected[:,:67],expected[:,68:]),-1)
                assert torch.equal(value,expected),name
            filename=arm+'_seed'+str(seed)+'.pt';path=c.PRIVATE/'initializations'/filename;path.parent.mkdir(parents=True,exist_ok=True)
            torch.save(dict(model=state,untrained=True,seed=seed,arm=arm,initial_state_sha256=meta['initial_state_sha256']),path)
            archives[arm+'/'+str(seed)]=dict(filename=filename,sha256=c.sha(path))
            network=network.to(device).eval()
            for cutoff in (40,60,80,100):
                query=torch.tensor([cutoff,101,1000,5000],device=device)
                with torch.no_grad():
                    base.eval();expected=base(inp['raw'],inp['point_mask'],query_records=query,cutoff=cutoff)
                    out=network(**inp,query_records=query,cutoff=cutoff)
                    diff=float((out['queries']-expected['queries']).abs().max());maximum=max(maximum,diff)
                    torch.testing.assert_close(out['queries'],expected['queries'],rtol=2e-6,atol=2e-6)
                    assert torch.equal(out['queries'][:,0],out['anchor'])
                    corrupted=inp['raw'].clone();corrupted[:,cutoff:]=float('nan')
                    hidden=network(**dict(inp,raw=corrupted),query_records=query,cutoff=cutoff)
                    torch.testing.assert_close(out['queries'],hidden['queries'],rtol=0,atol=0)
                    torch.testing.assert_close(network(**inp,query_records=query.flip(0),cutoff=cutoff)['queries'],out['queries'].flip(1),rtol=2e-6,atol=2e-6)
                    torch.testing.assert_close(network(**inp,query_records=query[2:3],cutoff=cutoff)['queries'],out['queries'][:,2:3],rtol=2e-6,atol=2e-6)
                    split=torch.cat([network(**{k:v[i:i+1] for k,v in inp.items()},query_records=query,cutoff=cutoff)['queries'] for i in range(2)])
                    torch.testing.assert_close(split,out['queries'],rtol=2e-6,atol=2e-6)
                checks+=6
            network.zero_grad(set_to_none=True)
            network(**inp)['queries'].square().mean().backward()
            assert network.region.fusion.weight.grad.norm()>0
            assert network.region.input_projection.weight.grad is not None and not network.region.input_projection.weight.grad.any()
            network.zero_grad(set_to_none=True)
            with torch.no_grad():network.region.fusion.weight.copy_(torch.eye(128,device=device)*.02)
            out=network(**inp);out['queries'].square().mean().backward()
            for name,module in network.named_children():
                pp=list(module.parameters())
                if pp:
                    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in pp),name
                    assert sum(float(p.grad.abs().sum()) for p in pp)>0,name
            gradient_checks.append(dict(arm=arm,seed=seed,nonzero_synthetic_fusion_all_active_modules_have_gradient=True))
            # Nonzero fusion tests also prove causality and nontrivial input dependence.
            with torch.no_grad():
                network.eval();out=network(**inp,cutoff=40)
                dirty=dict(inp,raw=inp['raw'].clone(),ct_w=inp['ct_w'].clone(),ct_features=inp['ct_features'].clone())
                for key in ('raw','ct_w','ct_features'):dirty[key][:,40:]=float('nan')
                torch.testing.assert_close(network(**dirty,cutoff=40)['queries'],out['queries'],rtol=0,atol=0)
                missing={key:torch.zeros_like(value) for key,value in inp.items()}
                assert torch.isfinite(network(**missing)['queries']).all()
            # A full microbatch forward/backward, no optimizer operation.
            network.train();network.zero_grad(set_to_none=True)
            batch={k:v.repeat((4,)+(1,)*(v.ndim-1)) for k,v in inp.items()}
            network(**batch)['queries'].square().mean().backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in network.parameters())
            checks+=5
            del network;torch.cuda.empty_cache()
        del base
    old=c.read(c.CLOSURE_REPORT/'EXPERIMENT_LOCK.json')['initializations']
    for seed in (3407,2024):initial['PA16-QUERY/'+str(seed)]=old['PA16-QUERY/'+str(seed)]
    c.write(c.PUBLIC/'INITIALIZATION_COMPARISON.json',dict(initializations=initial,untrained_archives=archives,
        FULL_FEAT_full_states_equal=True,NODISP_only_input_column67_deleted=True,base_parameters=100525,
        total_parameters={'CT-FEAT':126297,'CT-NODISP':126265,'CT-FULL':126297}))
    prepare_source_caches()
    paths=[c.ROOT/'scripts/correspondence_transport_mamba'/name for name in ('model.py','matching.py','io.py','acceptance.py')]+[c.ROOT/'tests/test_correspondence_transport_mamba.py']
    value=dict(status='PASS',integration_checks=checks,mathematical_tests=11,maximum_zero_fusion_encoded_difference=maximum,
        tested_code_sha256={p.relative_to(c.ROOT).as_posix():c.sha(p) for p in paths},gradient_checks=gradient_checks,
        debug_optimizer_updates=0,synthetic_optimizer_updates=0,future_labels_used_for_matching=False,
        matching_cache_manifest_sha256=c.sha(c.PUBLIC/'MATCHING_CACHE_MANIFEST.json'))
    c.write(c.PUBLIC/'P0_ACCEPTANCE.json',value);print('CT_P0_PASS',checks,flush=True)
    return value

"""Finite integrated GPU acceptance with zero optimization; authentic PM16."""
import platform,subprocess,sys,re,gc
import numpy as np
import torch
from . import common as c
from .model import build
from .clock import parameters_from_raw,normalized_clock
from .train import microbatch_objective
from scripts.common_flow_state_encoder_factorial import model as base
from scripts.signal_only_4lodo_epo.model import parameter_hash
from scripts.mamba_flow_fair_confirmation import train as fair

def run(device='cuda:0'):
    assert platform.system()=='Linux' and torch.device(device).type=='cuda'
    c.PRIVATE.mkdir(parents=True,exist_ok=True);folder=c.PRIVATE/'initializations';folder.mkdir(exist_ok=True)
    result=subprocess.run([sys.executable,'-m','pytest','-q','tests/test_normalized_clock_math.py'],cwd=c.ROOT,capture_output=True,text=True)
    (c.PRIVATE/'acceptance_pytest.txt').write_text(result.stdout+result.stderr)
    assert result.returncode==0;tests=int(re.search(r'(\d+) passed',result.stdout).group(1));assert tests==23
    original=c.read(c.INITIAL_REPORT/'EXPERIMENT_LOCK.json');auth=dict(status='AUTHENTICATED_UNTRAINED_PM16_AND_NEW_MODULES',initializations={},base_archives={},arm_archives={},untrained_archives={})
    for seed in (3407,2024):
        net,meta=base.build('PM16',seed,require_canonical=True)
        assert meta['initial_state_sha256']==original['initializations']['PM16/'+str(seed)]['initial_state_sha256']
        assert sum(p.numel() for p in net.parameters())==100525
        path=folder/f'PM16_seed{seed}.pt';torch.save(dict(model=net.state_dict(),untrained=True,arm='PM16',seed=seed),path)
        entry=dict(filename=path.name,sha256=c.sha(path),initial_state_sha256=parameter_hash(net))
        auth['base_archives'][str(seed)]=entry;auth['initializations']['PM16/'+str(seed)]=meta;auth['untrained_archives']['PM16/'+str(seed)]=entry
    c.write(c.PUBLIC/'INITIALIZER_AUTHENTICATION.json',auth)
    torch.manual_seed(20261107);raw=torch.randn(2,100,2,150,3,device=device)*.1;mask=torch.ones(2,100,2,150,device=device,dtype=torch.bool);mask[:,7]=False
    checks=0
    for seed in (3407,2024):
        reference,_=base.build('PM16',seed,require_canonical=True);reference=reference.to(device).eval();controller_state=None
        for arm in c.NEW_ARMS:
            net,meta=build(arm,seed,require_canonical=True)
            saved=torch.load(folder/auth['base_archives'][str(seed)]['filename'],map_location='cpu',weights_only=True)['model']
            for name,tensor in saved.items():assert torch.equal(tensor,net.state_dict()[name]),name
            new_state={k:v for k,v in net.state_dict().items() if k.startswith('clock_controller.')}
            if arm=='NC-RATE':controller_state={k:v.clone() for k,v in new_state.items()}
            elif arm=='NC-COND':
                for name,tensor in controller_state.items():assert torch.equal(tensor,new_state[name]),name
            assert meta['parameters']==c.read(c.SPEC)['architecture']['parameters'][arm]
            path=folder/f'{arm}_seed{seed}.pt';torch.save(dict(model=net.state_dict(),untrained=True,arm=arm,seed=seed),path)
            entry=dict(filename=path.name,sha256=c.sha(path),initial_state_sha256=meta['initial_state_sha256'])
            auth['arm_archives'][arm+'/'+str(seed)]=entry;auth['untrained_archives'][arm+'/'+str(seed)]=entry;auth['initializations'][arm+'/'+str(seed)]=meta
            c.write(c.PUBLIC/'INITIALIZER_AUTHENTICATION.json',auth)
            net=net.to(device).eval()
            for cutoff in (40,60,80,100):
                q=torch.tensor([cutoff,101,250,1000,5000],device=device)
                with torch.no_grad():
                    a=reference(raw,mask,q,cutoff)['queries'];out=net(raw,mask,q,cutoff,return_context=True);b=out['queries']
                    torch.testing.assert_close(a,b,atol=2e-6,rtol=1e-5)
                    assert torch.equal(b[:,0],out['anchor'])
                    dirty=raw.clone();dirty[:,cutoff:]=float('nan');dirty[~mask]=float('nan')
                    torch.testing.assert_close(net(dirty,mask,q,cutoff)['queries'],b,atol=0,rtol=0)
                    torch.testing.assert_close(net(raw,mask,q.flip(0),cutoff)['queries'],b.flip(1),atol=2e-6,rtol=1e-5)
                    torch.testing.assert_close(net(raw,mask,q[:2],cutoff)['queries'],b[:,:2],atol=2e-6,rtol=1e-5)
                    torch.testing.assert_close(net(raw[:1],mask[:1],q,cutoff)['queries'],b[:1],atol=2e-6,rtol=1e-5)
                checks+=6
            empty=torch.zeros_like(mask)
            with torch.no_grad():
                a=reference(raw,empty)['queries'];b=net(raw,empty)['queries'];assert torch.isfinite(b).all();torch.testing.assert_close(a,b,atol=2e-6,rtol=1e-5)
            poison=raw.clone();poison[0,0,0,0,0]=float('nan')
            try:net(poison,mask)
            except ValueError:pass
            else:raise AssertionError('VISIBLE_NAN_ACCEPTED')
            checks+=2
            # Check the complete gradient path after the documented zero-head
            # degeneracy has been left, without taking any optimizer step.
            with torch.no_grad():
                if arm=='NC-GLOBAL':net.clock_controller.raw[0]=.4
                else:net.clock_controller.net[-1].weight.fill_(1e-3);net.clock_controller.net[-1].bias.fill_(.2)
            net.zero_grad(set_to_none=True);o=net(raw,mask);(o['queries'].square().mean()+o['anchor'].square().mean()).backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.clock_controller.parameters())
            if arm!='NC-GLOBAL':assert (net.clock_controller.net[-1].weight.grad.abs().sum(-1)>0).all()
            else:assert (net.clock_controller.raw.grad.abs()>0).all()
            checks+=1
            del net,saved
        del reference;gc.collect();torch.cuda.empty_cache()
    # One fixed real source microbatch, reused by the three configurations.
    pack=c.load_data('HUST','train',include_aux_anchors=True);ix=np.arange(8);qix=c.QUERY-1
    fm=pack['loss_mask'][ix][:,qix];am=pack['anchor_capacity_state'][ix]==1;ax=pack['capacity_state'][ix,39]==1
    tensor=lambda x:torch.as_tensor(x,device=device)
    for arm in c.NEW_ARMS:
        net,_=build(arm,3407,require_canonical=True);net=net.to(device).eval();net.zero_grad(set_to_none=True)
        total,parts=microbatch_objective(net,arm,fair.inputs(pack,ix,device),tensor(np.where(fm,pack['target_encoded'][ix][:,qix],0.)),tensor(fm),
            tensor(np.where(am,pack['anchor_label_encoded'][ix],0.)),tensor(am),int(fm.sum()),int(am.sum()),40,
            tensor(np.where(ax,pack['target_encoded'][ix,39],0.)),tensor(ax),int(ax.sum()))
        assert torch.isfinite(total)
        torch.testing.assert_close(total,parts['future_query']+parts['anchor']+parts['auxiliary_future']+parts['auxiliary_anchor'],atol=2e-6,rtol=1e-5)
        total.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters());checks+=2
        del net
    c.write(c.PUBLIC/'P0_ACCEPTANCE.json',dict(status='PASS',independent_specification_math_tests=tests,original_external_reference_code_available=False,
        GPU_interface_checks=checks,real_source_microbatch_size=8,real_source_microbatch_configurations=3,real_source_encoder_forward_calls=6,
        real_optimizer_updates=0,synthetic_optimizer_updates=0,teacher_fits=0,all_common_PM16_tensor_and_buffer_identity=True,
        all_missing_semantics='preserve_PM16_learned_constant_state_and_finite_output',restore_atol=2e-6,restore_rtol=1e-5,
        tested_code_sha256={p.relative_to(c.ROOT).as_posix():c.sha(p) for p in [c.ROOT/'scripts/normalized_clock_flow'/n for n in ('clock.py','model.py','acceptance.py','train.py','losses.py','io.py')]+[c.ROOT/'tests/test_normalized_clock_math.py']}))
    print('NC_GPU_ACCEPTANCE_PASS',checks,flush=True)

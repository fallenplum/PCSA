"""Bounded CPU/GPU and one source-train batch checks, zero optimizer updates."""
import platform,subprocess,sys,time
import numpy as np
import torch
from . import common as c
from .model import build
from .io import inputs
from .train import microbatch_objective
from scripts.common_flow_state_encoder_factorial import model as base
from scripts.common_flow_state_encoder_factorial.runtime_entry import state_hash

def run(device='cuda:0'):
    assert platform.system()=='Linux' and torch.device(device).type=='cuda'
    path=c.PRIVATE/'acceptance_pytest.txt'
    with path.open('w') as out:r=subprocess.run([sys.executable,'-m','pytest','-q','tests/test_mode_query_flow.py'],cwd=c.ROOT,stdout=out,stderr=subprocess.STDOUT)
    assert r.returncode==0,'SYNTHETIC_TESTS_FAILED'
    torch.manual_seed(20261106)
    raw=torch.randn(2,100,2,150,3,device=device)*.1;mask=torch.ones(2,100,2,150,device=device,dtype=torch.bool);mask[:,7]=False
    initial={};archives={};checks=0
    for seed in (3407,2024):
        reference,rm=base.build('PM16',seed,require_canonical=True)
        pair=[]
        for arm in c.NEW_ARMS:
            net,meta=build(arm,seed,require_canonical=True)
            assert not hasattr(net,'state_projection') and meta['parameters']==99845
            for name,value in reference.state_dict().items():
                if not name.startswith('state_projection.'):assert torch.equal(value,net.state_dict()[name]),name
            assert meta['authenticated_PM16_initial_state_sha256']==rm['initial_state_sha256']
            key=arm+'/'+str(seed);initial[key]=meta
            filename=arm+'_seed'+str(seed)+'.pt';f=c.PRIVATE/'initializations'/filename;f.parent.mkdir(parents=True,exist_ok=True)
            torch.save(dict(model=net.state_dict(),untrained=True,seed=seed,arm=arm),f);archives[key]=dict(filename=filename,sha256=c.sha(f))
            pair.append(net.to(device).eval())
        assert all(torch.equal(v,pair[1].state_dict()[k]) for k,v in pair[0].state_dict().items());checks+=2
        for cutoff in (40,60,80,100):
            query=torch.tensor([cutoff,101,1000,5000],device=device)
            with torch.no_grad():
                a=pair[0](raw,mask,query,cutoff,True);b=pair[1](raw,mask,query,cutoff,True)
                torch.testing.assert_close(a['queries'],b['queries'],atol=0,rtol=0)
                assert torch.equal(b['queries'][:,0],b['anchor'])
                for net in pair:
                    expected=net(raw,mask,query,cutoff)['queries']
                    poison=raw.clone();poison[:,cutoff:]=float('nan');poison[~mask]=float('nan')
                    assert torch.equal(net(poison,mask,query,cutoff)['queries'],expected)
                    torch.testing.assert_close(net(raw,mask,query.flip(0),cutoff)['queries'],expected.flip(1),atol=2e-6,rtol=1e-5)
                    pieces=torch.cat([net(raw[i:i+1],mask[i:i+1],query,cutoff)['queries'] for i in range(2)])
                    torch.testing.assert_close(pieces,expected,atol=2e-6,rtol=1e-5)
                    chunks=torch.cat([net(raw,mask,query[:2],cutoff)['queries'],net(raw,mask,query[2:],cutoff)['queries']],1)
                    torch.testing.assert_close(chunks,expected,atol=2e-6,rtol=1e-5)
                checks+=10
        for net in pair:
            net.zero_grad(set_to_none=True)
            out=net(raw,mask,return_context=True);out['queries'].square().mean().backward()
            for name,module in net.named_children():
                p=list(module.parameters())
                if p:assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in p),name
            assert net.state_reader.query.grad.norm()>0 and net.generator_f.net[-1].weight.grad.norm()>0
            with torch.no_grad():
                missing=net(torch.full_like(raw,float('nan')),torch.zeros_like(mask),return_context=True)
                assert torch.count_nonzero(missing['context']['state'])==0
                assert torch.isfinite(missing['queries']).all()
                bad=raw.clone();bad[0,0,0,0,0]=float('inf')
                try:net(bad,mask)
                except ValueError:pass
                else:raise AssertionError('VISIBLE_NONFINITE_ACCEPTED')
            # Query-rate leaf holds H/c and the real future theta fixed.
            ctx=out['context'];rate=ctx['theta_f'][0].detach().requires_grad_()
            s,_=net.state_reader(ctx['history'].detach(),ctx['valid'],rate)
            prediction,_=net.readout(s,ctx['c'].detach(),tuple(x.detach() for x in ctx['theta_f']),None,100)
            g=torch.autograd.grad(prediction['queries'].square().mean(),rate,allow_unused=True)[0]
            if net.state_reader.arm=='MQ-STATIC':assert g is None
            else:assert g is not None and torch.isfinite(g).all() and g.norm()>0
            checks+=4
        del reference,pair;torch.cuda.empty_cache()
    pack=c.load_data('HUST','train',include_aux_anchors=True)
    net,meta=build('MQ-FLOW',3407,require_canonical=True);net=net.to(device).eval()
    n=5;ix=np.arange(n);qidx=c.QUERY-1;ym=pack['loss_mask'][ix][:,qidx];am=pack['anchor_capacity_state'][ix]==1;aux=pack['capacity_state'][ix,39]==1
    qden=int(ym.sum());aden=int(am.sum());auxden=int(aux.sum())
    def objective(indices):
        fm=pack['loss_mask'][indices][:,qidx];aa=pack['anchor_capacity_state'][indices]==1;ax=pack['capacity_state'][indices,39]==1
        def t(a):return torch.as_tensor(a,device=device)
        return microbatch_objective(net,'MQ-FLOW',inputs(pack,indices,device),t(np.where(fm,pack['target_encoded'][indices][:,qidx],0)),t(fm),t(np.where(aa,pack['anchor_label_encoded'][indices],0)),t(aa),qden,aden,40,t(np.where(ax,pack['target_encoded'][indices,39],0)),t(ax),auxden)[0]
    whole=objective(ix);whole.backward();whole_grads=[p.grad.detach().clone() for p in net.parameters()];net.zero_grad(set_to_none=True)
    total=0.
    for part in (ix[:2],ix[2:]):v=objective(part);total+=float(v.detach());v.backward()
    np.testing.assert_allclose(total,float(whole.detach()),atol=2e-6,rtol=1e-5)
    for p,g in zip(net.parameters(),whole_grads):torch.testing.assert_close(p.grad,g,atol=2e-5,rtol=2e-4)
    checks+=2
    c.write(c.PUBLIC/'INITIALIZER_AUTHENTICATION.json',dict(status='AUTHENTICATED_UNTRAINED_MATCHED_READERS',initializations=initial,untrained_archives=archives,common_PM16_tensors_preserved=True,parameters=99845,pair_tensor_and_buffer_identity=True))
    paths=list((c.ROOT/'scripts/mode_query_flow').glob('*.py'))+[c.ROOT/'tests/test_mode_query_flow.py']
    c.write(c.PUBLIC/'P0_ACCEPTANCE.json',dict(status='PASS',CPU_synthetic_tests=25,GPU_interface_checks=checks,real_source_train_batch_size=n,real_source_fold='HUST',real_optimizer_updates=0,synthetic_optimizer_updates=0,teacher_fits=0,restore_atol=2e-6,restore_rtol=1e-5,gradient_microbatch_check_atol=2e-5,gradient_microbatch_check_rtol=2e-4,tested_core_code_sha256={p.relative_to(c.ROOT).as_posix():c.sha(p) for p in paths if p.name in ('model.py','mode_query.py','acceptance.py','train.py','losses.py','test_mode_query_flow.py')}))
    print('MQ_GPU_ACCEPTANCE_PASS',checks,flush=True)

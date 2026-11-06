"""Finite synthetic acceptance; archived initializers, zero optimizer updates."""
import platform,subprocess,sys,re
import torch
from . import common as c
from .model import build
from .diagnostic import route_vjps

def run(device='cuda:0'):
    assert platform.system()=='Linux' and torch.device(device).type=='cuda'
    c.PRIVATE.mkdir(parents=True,exist_ok=True)
    result=subprocess.run([sys.executable,'-m','pytest','-q','tests/test_mode_query_gradient_routing.py'],cwd=c.ROOT,capture_output=True,text=True)
    (c.PRIVATE/'acceptance_pytest.txt').write_text(result.stdout+result.stderr)
    assert result.returncode==0
    test_count=int(re.search(r'(\d+) passed',result.stdout).group(1))
    checks=0;auth=c.read(c.PUBLIC/'INITIALIZER_AUTHENTICATION.json')
    torch.manual_seed(20261107);raw=torch.randn(2,100,2,150,3)*.1
    mask=torch.ones(2,100,2,150,dtype=torch.bool);mask[:,7]=False
    for seed in (3407,2024):
        nets={a:build(a,seed,require_canonical=True)[0] for a in ('MQ-FLOW','MQ-SG','MQ-STATIC')}
        saved=torch.load(c.PRIVATE/'initializations'/auth['untrained_archives']['MQ-FLOW/'+str(seed)]['filename'],map_location='cpu',weights_only=True)['model']
        for name,tensor in saved.items():
            assert torch.equal(tensor,nets['MQ-SG'].state_dict()[name]) and torch.equal(tensor,nets['MQ-FLOW'].state_dict()[name]),name
        checks+=1
        for dev,dtype in (('cpu',torch.float64),(device,torch.float32)):
            flow=nets['MQ-FLOW'].to(device=dev,dtype=dtype).eval();sg=nets['MQ-SG'].to(device=dev,dtype=dtype).eval()
            r=raw.to(device=dev,dtype=dtype);m=mask.to(dev)
            for cutoff in (40,60,80,100):
                q=torch.tensor([cutoff,101,1000,5000],device=dev)
                with torch.no_grad():
                    a=flow(r,m,q,cutoff)['queries'];b=sg(r,m,q,cutoff)['queries']
                    torch.testing.assert_close(a,b,atol=0,rtol=0)
                    dirty=r.clone();dirty[:,cutoff:]=float('nan');dirty[~m]=float('nan')
                    torch.testing.assert_close(sg(dirty,m,q,cutoff)['queries'],b,atol=0,rtol=0)
                    torch.testing.assert_close(sg(r,m,q.flip(0),cutoff)['queries'],b.flip(1),atol=2e-6,rtol=1e-5)
                    torch.testing.assert_close(sg(r,m,q[:2],cutoff)['queries'],b[:,:2],atol=2e-6,rtol=1e-5)
                checks+=4
        sg=nets['MQ-SG'];static=nets['MQ-STATIC'].to(device=device,dtype=torch.float32).eval();r=raw.to(device);m=mask.to(device)
        # Initial STATIC and SG use identical values and gradients.
        static.load_state_dict(sg.state_dict(),strict=True)
        for net in (sg,static):
            net.zero_grad(set_to_none=True);out=net(r,m,return_context=True)
            (out['queries'].square().mean()+out['anchor'].square().mean()).backward()
        for (name,p),(other,q) in zip(sg.named_parameters(),static.named_parameters()):
            assert name==other and (p.grad is None)==(q.grad is None)
            if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=2e-6,rtol=1e-5)
        assert sg.state_reader.query.grad.norm()>0 and sg.frontend is not None
        with torch.no_grad():out=sg(r,m,return_context=True)
        target=torch.randn_like(out['queries']);valid=torch.ones_like(target,dtype=torch.bool);am=torch.ones(2,device=device,dtype=torch.bool)
        rows,_=route_vjps(sg,out['context'],target,valid,torch.zeros(2,device=device),am,'MQ-SG')
        assert all(row['gR_norm']==0 for row in rows) and rows[-1]['gF_norm']>0
        checks+=3
        del nets,flow,sg,static,out
        torch.cuda.empty_cache()
    c.write(c.PUBLIC/'P0_ACCEPTANCE.json',dict(status='PASS',CPU_synthetic_tests=test_count,interface_checks=checks,
        real_source_train_batch_size=0,real_optimizer_updates=0,synthetic_optimizer_updates=0,teacher_fits=0,
        exact_archived_MQ_FLOW_parameters_and_buffers_restored=True,restore_atol=2e-6,restore_rtol=1e-5,
        tested_code_sha256={p.relative_to(c.ROOT).as_posix():c.sha(p) for p in (c.ROOT/'scripts/mode_query_gradient_routing').glob('*.py')}))
    print('MQ_SG_GPU_ACCEPTANCE_PASS',checks,flush=True)

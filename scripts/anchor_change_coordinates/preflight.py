"""Finite actual-interface acceptance; no real-data fit or optimizer update."""
import gc
import platform
import re
import subprocess
import sys
from unittest.mock import patch
import numpy as np
import torch
from . import common as c
from .train import configuration, initialized_model, microbatch_objective


def diagnostic_acceptance():
    from .diagnostics import decompose
    p=np.asarray([[1.,2.,np.nan],[3.,4.,5.]])
    y=np.asarray([[.9,1.8,np.nan],[3.1,4.2,5.3]])
    a=np.asarray([.8,np.nan]);ak=np.asarray([.7,np.nan])
    m=np.asarray([[True,True,False],[True,True,True]])
    am=np.asarray([True,False])
    rows=decompose(p,a,y,ak,m,am)
    assert len(rows)==2 and all(row['full_query_points']==5 for row in rows)
    assert all(row['paired_query_points']==2 and row['unpaired_future_points']==3 for row in rows)
    assert max(row['identity_abs_error'] for row in rows)<1e-12
    empty=decompose(np.full_like(p,np.nan),np.full_like(a,np.nan),np.full_like(y,np.nan),
        np.full_like(ak,np.nan),np.zeros_like(m),np.zeros_like(am))
    assert all(row['legacy_auxiliary_MSE']==row['coordinate_auxiliary_MSE']==0 for row in empty)
    broken=p.copy();broken[0,0]=np.nan
    try:decompose(broken,a,y,ak,m,am)
    except AssertionError:pass
    else:raise AssertionError('DIAGNOSTIC_LEGAL_NAN_ACCEPTED')
    return dict(status='PASS',synthetic_cases=3,model_forwards=0,optimizer_updates=0)


def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    path=c.PRIVATE/'preflight/pytest.txt';path.parent.mkdir(parents=True,exist_ok=True)
    tests=sorted(str(p.relative_to(c.ROOT)) for p in (c.ROOT/'tests').glob('test_anchor_change_coordinates*.py'))
    assert tests
    proc=subprocess.run([sys.executable,'-m','pytest','-q',*tests],cwd=c.ROOT,capture_output=True,text=True)
    path.write_text(proc.stdout+'\n'+proc.stderr,encoding='utf-8',newline='\n')
    assert proc.returncode==0, 'REGISTERED_SYNTHETIC_ACCEPTANCE_FAILED_SEE_PRIVATE_LOG'
    matches=re.findall(r'(\d+) passed',proc.stdout)
    assert matches
    diagnostic_checks=diagnostic_acceptance()
    hashes={};profiles=[]
    initial=c.read(c.REPORT/'INITIALIZATION_AUTHENTICATION.json')['initializations']
    for seed in (3407,2024):
        for arm in ('O-COORD','P-COORD'):
            model,meta=initialized_model(dict(arm=arm,seed=seed))
            builder=c.builder_arm(dict(arm=arm))
            assert meta['initial_state_sha256']==initial[builder+'/'+str(seed)]['initial_state_sha256']
            hashes[arm+'/'+str(seed)]=meta['initial_state_sha256'];del model
    # This round's seal must reject before even attempting a new target NPZ.
    assert not (c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json').exists()
    with patch.object(c.np,'load',side_effect=AssertionError('PRESEAL_TARGET_ARRAY_OPEN')):
        try:c.load_data('HUST','test',include_aux_anchors=False)
        except RuntimeError:pass
        else:raise AssertionError('THIS_ROUND_TARGET_GUARD_MISSING')
    for arm in ('O-COORD','P-COORD'):
        torch.cuda.reset_peak_memory_stats()
        model,meta=initialized_model(dict(arm=arm,seed=3407));model=model.cuda().train()
        raw=torch.randn(8,100,2,150,3,device='cuda')
        mask=torch.rand(8,100,2,150,device='cuda')>.1
        y=torch.randn(8,128,device='cuda');qm=torch.ones_like(y,dtype=torch.bool)
        ak=torch.randn(8,device='cuda');am=torch.ones(8,dtype=torch.bool,device='cuda')
        calls=[]
        handle=model.register_forward_pre_hook(lambda module,args,kwargs:calls.append(kwargs.get('cutoff',100)),with_kwargs=True)
        loss,parts=microbatch_objective(model,arm,dict(raw=raw,point_mask=mask),y,qm,ak,am,1024,8,40,ak,am,8)
        assert bool(torch.isfinite(loss));loss.backward();torch.cuda.synchronize();handle.remove()
        assert calls==[100,40]
        gradients=[p.grad for p in model.parameters() if p.grad is not None]
        assert gradients and all(bool(torch.isfinite(g).all()) for g in gradients)
        assert any(bool((g!=0).any()) for g in gradients)
        profiles.append(dict(arm=arm,parameters=meta['parameters'],forward_calls=2,backward_calls=1,
            optimizer_updates=0,cutoff_sequence=calls,peak_allocated_bytes=torch.cuda.max_memory_allocated()))
        del model,raw,mask,y,qm,ak,am,loss,parts,gradients
        gc.collect();torch.cuda.empty_cache()
    result=dict(status='PASS',environment=dict(python=platform.python_version(),torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name()),passed_tests=int(matches[-1]),
        pytest_terminal_summary=matches[-1]+' passed;full_log_private',pytest_output_sha256=c.sha(path),
        same_seed_initializations=hashes,synthetic_GPU_profiles=profiles,
        diagnostic_aggregation_acceptance=diagnostic_checks,
        target_access_guard_cases=1,training_configurations={a:configuration(a) for a in ('O-COORD','P-COORD')},
        real_data_debug_updates=0,synthetic_optimizer_updates=0,new_target_arrays_read=0,
        gradient_summaries_registered_optional_not_run=True)
    c.write(c.PUBLIC/'P0_ACCEPTANCE.json',result)
    print('COORDINATES_P0_PASS',int(matches[-1]),'TESTS ZERO_OPTIMIZER_UPDATES',flush=True)


if __name__=='__main__':main()

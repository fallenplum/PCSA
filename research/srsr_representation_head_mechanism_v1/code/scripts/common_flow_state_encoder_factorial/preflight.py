"""Finite synthetic acceptance and optional source-only legacy replay."""
import gc
import platform
import re
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from . import common as c
from .train import configuration, initialized_model, microbatch_objective
from scripts.mamba_flow_fair_confirmation import train as fair
from scripts.signal_only_4lodo_epo import metrics


def source_replay():
    """Keep the original tolerance and the archive identity across hardware."""
    bindings=c.read(c.PRIVATE/'REUSE_BINDINGS.json')
    rows=[]
    for unit in c.units():
        if unit['action']!='reuse':
            continue
        binding=bindings[unit['name']]
        if binding['selected_path'] is None:
            rows.append(dict(unit=unit,status='NA_CHECKPOINT_UNAVAILABLE',model_forward_calls=0))
            continue
        pack=c.load_data(unit['fold'],'val',include_aux_anchors=False)
        model,_=initialized_model(unit)
        selected=torch.load(binding['selected_path'],map_location='cpu',weights_only=False)
        model.load_state_dict(selected['model'])
        model=model.cuda()
        actual=fair.predict(model,pack,'cuda',8)
        with np.load(binding['source_archive'],allow_pickle=False) as saved:
            for key in ('target_encoded','score_mask','loss_mask','ids','domains'):
                np.testing.assert_array_equal(pack[key],saved[key])
            query_difference=float(np.max(np.abs(actual['queries']-saved['queries'])))
            anchor_difference=float(np.max(np.abs(actual['learned_anchor']-saved['learned_anchor'])))
            dense_difference=float(np.max(np.abs(actual['prediction']-saved['prediction'])))
            original_scores,_=metrics.score(saved['prediction'],saved['target_encoded'],
                saved['score_mask'],saved['domains'],saved['ids'])
        scores,_=metrics.score(actual['prediction'],pack['target_encoded'],pack['score_mask'],
            pack['domains'],pack['ids'])
        maximum=max(query_difference,anchor_difference,dense_difference)
        rows.append(dict(unit=unit,status='PASS_ORIGINAL_TOLERANCE' if maximum<=1e-10 else
            'CROSS_ENVIRONMENT_DIFFERENCE_RECORDED_ARCHIVE_RISK_RETAINED',
            original_tolerance=1e-10,tolerance_widened=False,
            maximum_query_encoded_difference=query_difference,
            maximum_anchor_encoded_difference=anchor_difference,
            maximum_dense_encoded_difference=dense_difference,
            source_point_MAPE_difference=scores['full']['point_MAPE']-original_scores['full']['point_MAPE'],
            source_cells=len(pack['raw']),model_forward_calls=(len(pack['raw'])+7)//8,
            reused_risk_identity='authenticated_original_selected_archive',new_optimizer_updates=0))
        del model,selected,pack,actual
        gc.collect()
        torch.cuda.empty_cache()
    result=dict(status='COMPLETE_SOURCE_ONLY',rows=rows,new_target_arrays_read=0,
        optimizer_updates=0,original_tolerance=1e-10,tolerance_widened=False)
    c.write(c.PUBLIC/'LEGACY_SOURCE_REPLAY.json',result)
    return result


def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    path=c.PRIVATE/'preflight/pytest.txt'
    path.parent.mkdir(parents=True,exist_ok=True)
    tests=sorted(str(item.relative_to(c.ROOT)) for item in
        (c.ROOT/'tests').glob('test_common_flow_state_encoder_factorial*.py'))
    assert tests
    result=subprocess.run([sys.executable,'-m','pytest','-q',*tests],cwd=c.ROOT,
        capture_output=True,text=True,encoding='utf-8',errors='replace')
    path.write_text(result.stdout+'\n'+result.stderr,encoding='utf-8',newline='\n')
    assert result.returncode==0,'SYNTHETIC_ACCEPTANCE_FAILED_SEE_PRIVATE_LOG'
    matches=re.findall(r'(\d+) passed',result.stdout)
    assert matches
    initial=c.read(c.REPORT/'INITIALIZATION_AUTHENTICATION.json')['initializations']
    hashes={}
    for seed in (3407,2024):
        for arm in ('OM16','PM16','OA16','PA16'):
            model,metadata=initialized_model(dict(arm=arm,seed=seed))
            key=arm+'/'+str(seed)
            assert metadata['initial_state_sha256']==initial[key]['initial_state_sha256']
            hashes[key]=metadata['initial_state_sha256']
            del model
    assert not (c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json').exists()
    with patch.object(c.np,'load',side_effect=AssertionError('PRESEAL_TARGET_ARRAY_OPEN')):
        try:
            c.load_data('HUST','test',include_aux_anchors=False)
        except RuntimeError:
            pass
        else:
            raise AssertionError('ROUND_SOURCE_SEAL_GUARD_MISSING')
    profiles=[]
    for arm in ('OM16','PM16','OA16','PA16'):
        torch.cuda.reset_peak_memory_stats()
        model,metadata=initialized_model(dict(arm=arm,seed=3407))
        model=model.cuda().train()
        raw=torch.randn(8,100,2,150,3,device='cuda')
        mask=torch.rand(8,100,2,150,device='cuda')>.1
        target=torch.randn(8,128,device='cuda')
        support=torch.ones_like(target,dtype=torch.bool)
        anchor=torch.randn(8,device='cuda')
        anchor_mask=torch.ones(8,dtype=torch.bool,device='cuda')
        calls=[]
        handle=model.register_forward_pre_hook(lambda module,args,kwargs:
            calls.append(kwargs.get('cutoff',100)),with_kwargs=True)
        started=time.perf_counter()
        loss,parts=microbatch_objective(model,arm,dict(raw=raw,point_mask=mask),
            target,support,anchor,anchor_mask,1024,8,40,anchor,anchor_mask,8)
        loss.backward()
        torch.cuda.synchronize()
        handle.remove()
        assert calls==[100,40] and bool(torch.isfinite(loss))
        gradients=[parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        assert gradients and all(bool(torch.isfinite(gradient).all()) for gradient in gradients)
        assert any(bool((gradient!=0).any()) for gradient in gradients)
        profiles.append(dict(arm=arm,parameters=metadata['parameters'],forward_calls=2,
            backward_calls=1,optimizer_updates=0,cutoff_sequence=calls,
            seconds=time.perf_counter()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        del model,raw,mask,target,support,anchor,anchor_mask,loss,parts,gradients
        gc.collect()
        torch.cuda.empty_cache()
    replay=source_replay()
    gpu_information=subprocess.check_output(['nvidia-smi',
        '--query-gpu=driver_version,memory.total','--format=csv,noheader,nounits'],text=True)
    driver_version,total_memory=gpu_information.splitlines()[0].split(',')
    result=dict(status='PASS',environment=dict(python=platform.python_version(),numpy=np.__version__,
        torch=str(torch.__version__),cuda_runtime=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),driver_version=driver_version.strip(),
        gpu_total_MiB=int(total_memory.strip()),platform=platform.system()),
        passed_tests=int(matches[-1]),pytest_terminal_summary=matches[-1]+' passed;full_log_private',
        pytest_output_sha256=c.sha(path),same_seed_initializations=hashes,
        synthetic_GPU_profiles=profiles,target_access_guard_cases=1,
        legacy_source_replay_sha256=c.sha(c.PUBLIC/'LEGACY_SOURCE_REPLAY.json'),
        legacy_source_forward_environment_differences=sum(row['status'].startswith('CROSS_')
            for row in replay['rows']),
        training_configurations={arm:configuration(arm) for arm in ('OM16','PM16','OA16','PA16')},
        real_data_debug_updates=0,synthetic_optimizer_updates=0,new_target_arrays_read=0,
        resource_policy=dict(maximum_workers=4,device=0,minimum_free_gpu_MiB=2048,
            minimum_available_host_GiB=3,minimum_free_private_disk_GiB=4,
            minimum_free_workspace_disk_GiB=1,CPU_threads_per_worker=2,
            launch_spacing_seconds=20,admit_additional_worker_below_GPU_utilization_percent=90,
            allocation_basis='finite_single_worker_profiles_and_live_free_memory_admission',
            dataloader_worker_processes=0,other_projects_processes_modified=False))
    c.write(c.PUBLIC/'P0_ACCEPTANCE.json',result)
    print('COMMON_FLOW_FACTORIAL_P0_PASS',matches[-1],'TESTS ZERO_OPTIMIZER_UPDATES',flush=True)


if __name__=='__main__':
    main()

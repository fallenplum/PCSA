"""Finite synthetic acceptance, reuse-sample check and execution freeze."""
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import numpy as np
import torch
from . import common as c
from .model import build
from .train import configuration
from scripts.mamba_flow_fair_confirmation import train as fair


def run():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    if (c.REPORT/'EXPERIMENT_LOCK.json').exists():
        verify_lock();return
    assert c.sha(c.PRIVATE/'DATA_AUTHENTICATION.json')==c.sha(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')
    auth=c.read(c.PRIVATE/'DATA_AUTHENTICATION.json')
    for role,record in auth['archives'].items():
        fold,label=role.split('/')
        assert c.sha(c.PRIVATE/'data'/fold/(label+'.npz'))==record['sha256']
    for fold in c.FOLDS:
        assert c.sha(c.PRIVATE/'data'/fold/'scaler.json')==auth['folds'][fold]['scaler_sha256']
        assert c.sha(c.PRIVATE/'data'/fold/'aux_support.npz')==auth['folds'][fold]['aux_support_sha256']
    strong=c.read(c.PUBLIC/'BASELINE_REUSE_AUTHENTICATION.json')
    pending_strong=[]
    for name,row in strong.items():
        root=c.PRIVATE/'reused_baselines'/name
        if all((root/p).exists() for p in ['receipt.json','selected.pt','source_validation.npz']):
            assert c.sha(root/'receipt.json')==row['receipt_sha256']
            assert c.sha(root/'selected.pt')==row['selected_checkpoint_sha256']
            assert c.sha(root/'source_validation.npz')==row['validation_archive_sha256']
        else:pending_strong.append(name)
    test=subprocess.run([sys.executable,'-m','pytest','-q','tests/test_state_dynamics_shared_flow.py',
        '--disable-warnings','--tb=short'],cwd=c.ROOT,capture_output=True,text=True)
    (c.PRIVATE/'preflight').mkdir(parents=True,exist_ok=True)
    (c.PRIVATE/'preflight/pytest.txt').write_text(test.stdout+test.stderr,encoding='utf-8')
    assert test.returncode==0, 'SYNTHETIC_ACCEPTANCE_FAILED'
    profile=[]
    raw=torch.randn(8,100,2,150,3,device='cuda')
    mask=torch.rand(8,100,2,150,device='cuda')>.1
    for arm in ['C0','C-MS','C-AS']:
        net,meta=build(arm,42);net.cuda().train()
        opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.01)
        torch.cuda.reset_peak_memory_stats();tic=time.perf_counter()
        for _ in range(2):
            opt.zero_grad(set_to_none=True);out=net(raw,mask)
            loss=out['queries'].square().mean()+out['anchor'].square().mean()
            loss.backward();opt.step()
        torch.cuda.synchronize()
        profile.append(dict(arm=arm,synthetic_optimizer_updates=2,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),seconds=time.perf_counter()-tic))
        del net,opt;torch.cuda.empty_cache()
    del raw,mask
    reuse=c.read(c.PUBLIC/'C0_REUSE_AUTHENTICATION.json');samples=[]
    for fold in c.FOLDS:
        net,meta=build('C0',42)
        path=c.PRIVATE/'reused'/fold/'selected.pt'
        assert c.sha(path)==reuse[fold]['selected_checkpoint_sha256']
        state=torch.load(path,map_location='cpu',weights_only=False)
        assert state.get('initial_sha256',state.get('initial_state_sha256'))==reuse[fold]['initial_state_sha256']
        net.load_state_dict(state['model']);net.cuda().eval()
        val=c.load_data(fold,'val');ix=slice(0,2)
        with torch.no_grad():out=net(**fair.inputs(val,ix,'cuda'))
        with np.load(c.PRIVATE/'reused'/fold/'source_validation.npz',allow_pickle=False) as z:
            diff=float(np.max(np.abs(out['queries'].cpu().numpy()-z['queries'][:2])))
        # Cross-platform forward verification, not bitwise hardware equivalence.
        assert diff<=2e-5, 'C0_REUSED_FORWARD_DIFFERENCE'
        samples.append(dict(fold=fold,cells=2,maximum_encoded_difference=diff,tolerance=2e-5,
            stored_original_training_initial_identity_verified=True,
            reconstructed_server_initial_hash_match=meta['initial_state_sha256']==reuse[fold]['initial_state_sha256'],
            server_constructor_not_used_as_new_reused_training=True))
        del net,val;torch.cuda.empty_cache()
    all_meta={}
    for seed in [42,3407,2024]:
        for arm in c.ARMS:
            net,meta=build(arm,seed);all_meta[arm+'/'+str(seed)]=meta
    env=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
        cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
        TF32=False,cudnn_deterministic=True,cudnn_benchmark=False,threads_per_worker=2,
        device_scheduling='dynamic_shared_GPUs;live_memory_and_utilization;max2workers_perGPU;no_external_process_changes',
        microbatch=8,effective_batch=32,synthetic_GPU_optimizer_updates=6,
        synthetic_CPU_recovery_test_optimizer_calls=6,new_real_debug_updates=0)
    c.write(c.PUBLIC/'P0_ACCEPTANCE.json',dict(status='PASS',synthetic_pytest_output_sha256=c.sha(c.PRIVATE/'preflight/pytest.txt'),
        synthetic_pytest_summary=test.stdout.splitlines()[-1],synthetic_GPU_profile=profile,
        reused_C0_samples=samples,environment=env,
        conditional_strong_baseline_copies_pending=pending_strong,
        pending_strong_weights_must_authenticate_before_their_use=True))
    registry=[]
    for stage in ['P1','P2','P3']:
        for u in c.units(stage):
            registry.append(dict(u,status='EXACT_REUSE' if u['arm']=='C0' and u['seed']==42 else
                'PLANNED' if stage=='P1' else 'CONDITIONAL_NOT_STARTED'))
    c.write(c.PUBLIC/'RUN_REGISTRY.json',registry)
    paths=set()
    inherited=c.read(c.REPORT.parent/'mamba_flow_fair_confirmation_v1/FAIR_COMPARISON_LOCK.json')
    paths.update(inherited['code_sha256'])
    paths.update(p.relative_to(c.ROOT).as_posix() for p in (c.ROOT/'scripts/state_dynamics_shared_flow').glob('*.py'))
    paths.add('tests/test_state_dynamics_shared_flow.py')
    paths.add('configs/state_dynamics_shared_flow_v1.json')
    for rel in list(paths):
        for parent in (c.ROOT/rel).parents:
            if parent==c.ROOT:break
            init=parent/'__init__.py'
            if init.is_file():paths.add(init.relative_to(c.ROOT).as_posix())
    lock=dict(status='FROZEN_BEFORE_NEW_REAL_UPDATES',base_commit='a492c08627033b9ba93e6f8a15930e69d4a844fc',
        code_sha256={p:c.sha(c.ROOT/p) for p in sorted(paths)},
        specification_sha256=c.sha(c.REPORT/'SUPPLIED_SPEC.json'),task_sha256=c.sha(c.REPORT/'TASK_SPEC.md'),
        input_authentication_sha256=c.sha(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json'),
        C0_reuse_authentication_sha256=c.sha(c.PUBLIC/'C0_REUSE_AUTHENTICATION.json'),
        strong_baseline_reuse_sha256=c.sha(c.PUBLIC/'BASELINE_REUSE_AUTHENTICATION.json'),
        P0_sha256=c.sha(c.PUBLIC/'P0_ACCEPTANCE.json'),registry_sha256=c.sha(c.PUBLIC/'RUN_REGISTRY.json'),
        initializations=all_meta,core_configuration=configuration('C-MS'),
        statistics=dict(bootstrap_seed=20261103,replicates=10000,primary_comparison_coverage=.975,
            other_coverage=.95,unit='battery_within_fixed_domain;paired_methods_and_seed;seed_risks_averaged_first',
            source_confidence_intervals='not_reported;descriptive_source_gates_only'),
        diagnostics=dict(seed=20261103,theta_permutation='within_source;singleton_undiagnosable',
            jacobian_selection='first2_by_sha256(ID)within_source',missing_random_fraction=.1,
            missing_block_zero_based=[39,59],protected_record=100),
        reuse_failure_rebuilds=0,default_new_fit_limit=88,hard_new_fit_limit=92,
        baseline_hardware_change_disclosed='historical_C0_PyTorch2.4.1_Windows_vs_new_server_environment',
        source_only_stage_decisions=True,target_used_for_model_selection=False)
    c.write(c.REPORT/'EXPERIMENT_LOCK.json',lock)
    print('P0_FROZEN',c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),flush=True)


def verify_lock():
    lock=c.read(c.REPORT/'EXPERIMENT_LOCK.json')
    for path,digest in lock['code_sha256'].items():assert c.sha(c.ROOT/path)==digest, path
    assert c.sha(c.REPORT/'SUPPLIED_SPEC.json')==lock['specification_sha256']
    assert c.sha(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')==lock['input_authentication_sha256']
    assert c.sha(c.PRIVATE/'DATA_AUTHENTICATION.json')==lock['input_authentication_sha256']
    assert c.sha(c.PUBLIC/'BASELINE_REUSE_AUTHENTICATION.json')==lock['strong_baseline_reuse_sha256']
    return lock


if __name__=='__main__':run()

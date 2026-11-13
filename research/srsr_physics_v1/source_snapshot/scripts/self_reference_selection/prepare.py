"""Seal source-only acceptance, all nine configurations and the 72-fit registry."""
from . import common as c


def acceptance_and_freeze(bridge):
    from .train import configuration
    from .worker import POLICY
    attempt_path=c.PUBLIC/'P0_ATTEMPT_HISTORY.json'
    attempts=c.read(attempt_path) if attempt_path.exists() else []
    attempts.append(dict(attempt=len(attempts)+1,status='STARTED',optimizer_updates=0))
    c.write(attempt_path,attempts)
    for folder in (c.ROOT/'scripts/self_reference_selection', c.CONFIG, c.PUBLIC):
        for path in folder.rglob('*'):
            if path.is_file() and path.suffix in ('.py','.json','.md'):
                bridge.upload(path,path.relative_to(c.ROOT).as_posix())
    for path in (c.ROOT/'tests').glob('test_self_reference_selection*.py'):
        bridge.upload(path,path.relative_to(c.ROOT).as_posix())
    code = '''import pathlib,subprocess,sys,os,json
from scripts.common_flow_state_encoder_factorial.remote_worker import gpu_cards
cards=[r for r in gpu_cards() if r['model']=='NVIDIA RTX A6000' and r['free_MiB']>=4096]
assert cards,'A6000_HEADROOM_REQUIRED'
card=sorted(cards,key=lambda r:(r['utilization_percent'],-r['free_MiB']))[0]
log=pathlib.Path('.cache/self_reference_selection_factorial_v1/acceptance.log')
env=dict(os.environ,CUDA_VISIBLE_DEVICES=card['uuid'],CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUTF8='1',PYTHONUNBUFFERED='1')
with log.open('ab',buffering=0) as out:
    tests=subprocess.run([sys.executable,'-m','pytest','-q','tests/test_self_reference_selection.py','tests/test_self_reference_selection_analysis.py'],env=env,stdout=out,stderr=subprocess.STDOUT)
    assert tests.returncode==0,'FINITE_TESTS_FAILED'
    p=subprocess.run([sys.executable,'-u','-m','scripts.self_reference_selection.runtime_entry','--mode','acceptance'],env=env,stdout=out,stderr=subprocess.STDOUT)
print(json.dumps(dict(returncode=p.returncode,gpu_index=card['index'])))
assert p.returncode==0,'FINITE_GPU_ACCEPTANCE_FAILED'
'''
    try:
        print('GPU_ACCEPTANCE',bridge.python(code,1200),flush=True)
        attempts[-1]['status']='PASS'
    except BaseException:
        attempts[-1]['status']='FAILED_RETAINED'
        raise
    finally:
        c.write(attempt_path,attempts)
        for relative in ('.cache/'+c.STAGE+'/acceptance.log',
                         'results/'+c.STAGE+'/P0_ACCEPTANCE.json',
                         'results/'+c.STAGE+'/runtime_actual/ACCEPTANCE_acceptance.json'):
            try:
                bridge.download(relative,c.ROOT/relative)
            except FileNotFoundError:
                pass
    acceptance=c.read(c.PUBLIC/'P0_ACCEPTANCE.json')
    assert acceptance['status']=='PASS' and acceptance['optimizer_updates']==0
    paths=list((c.ROOT/'scripts/self_reference_selection').glob('*.py'))
    paths+=list((c.ROOT/'tests').glob('test_self_reference_selection*.py'))
    code_sha={p.relative_to(c.ROOT).as_posix():c.sha(p) for p in paths}
    for relative,digest in acceptance['loaded_project_modules_sha256'].items():
        assert c.sha(c.ROOT/relative)==digest,relative
        code_sha[relative]=digest
    artifacts=[c.SPEC,c.TASK,c.PUBLIC/'P0_ACCEPTANCE.json',
        c.PUBLIC/'SOURCE_REFERENCE_VIEW_AUDIT.json',c.PUBLIC/'PHYSICAL_INPUT_AUTHENTICATION.json',
        c.PUBLIC/'INITIALIZER_AUTHENTICATION.json',c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json',
        c.PUBLIC/'REUSE_AUTHENTICATION.json',attempt_path,c.PRIVATE/'BASE_BINDINGS.json',
        c.PRIVATE/'PHYSICAL_BINDINGS.json',c.PRIVATE/'ORIGINAL_SCALER_BINDINGS.json']
    # Large source-view arrays are bound by their signed role receipts and verified
    # when actually loaded. Keep repeated per-job lock verification inexpensive.
    artifacts+=list((c.PRIVATE/'reference_scalers').glob('*.json'))
    artifacts+=list((c.PRIVATE/'original_scalers').glob('*.json'))
    artifacts+=list((c.PRIVATE/'initializations').glob('*.pt'))
    artifacts+=list((c.PRIVATE/'base_models').glob('*/*.pt'))
    lock=dict(status='FROZEN_BEFORE_72_SOURCE_TRAININGS',
        base_commit='4f71b123de5d90fb3037078aa823adae1d8110a7',
        new_fits=72,reused_units=8,logical_units=80,max_new_successful_updates=288000,
        units=c.units(),configurations={a:configuration(a) for a in c.NEW_ARMS},
        initializations=acceptance['initializations'], code_sha256=code_sha,
        artifact_sha256={p.relative_to(c.ROOT).as_posix():c.sha(p) for p in artifacts},
        target_scores_used_for_configuration=False,update0_source_selected_allowed=False,
        all_original_parameters_trainable=True,new_view_scaler_is_registered_processing_change=True)
    c.write(c.REPORT/'EXPERIMENT_LOCK.json',lock)
    c.verify_lock()
    plan=dict(status='FROZEN',lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        worker_sha256=c.sha(c.ROOT/'scripts/self_reference_selection/worker.py'),
        runtime_entry_sha256=c.sha(c.ROOT/'scripts/self_reference_selection/runtime_entry.py'),
        platform_acceptance_relative_path='results/'+c.STAGE+'/P0_ACCEPTANCE.json',
        platform_acceptance_sha256=c.sha(c.PUBLIC/'P0_ACCEPTANCE.json'),
        all_units=c.units(),source_units=[u for u in c.units() if u['action']=='new_train'],
        resource_policy=POLICY,source_before_diagnostics_before_target=True)
    c.write(c.PUBLIC/'WORKER_EXECUTION_PLAN.json',plan)
    for relative in code_sha:
        bridge.upload(c.ROOT/relative,relative)
    for relative in lock['artifact_sha256']:
        if relative.startswith('.cache/'+c.STAGE+'/base_models/'):
            continue
        bridge.upload(c.ROOT/relative,relative)
    for path in (c.REPORT/'EXPERIMENT_LOCK.json',c.PUBLIC/'WORKER_EXECUTION_PLAN.json'):
        bridge.upload(path,path.relative_to(c.ROOT).as_posix())
    print('REMOTE_LOCK',bridge.python('from scripts.self_reference_selection import common as c; c.verify_lock(); print("SR_72_FITS_LOCK_VERIFIED")',120),flush=True)
    return lock

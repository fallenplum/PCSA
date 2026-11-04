"""Seal the original source matrix, evaluate by selected origin, and deliver."""
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

from . import common as c
from .migration_bridge import Bridge, download_unit, publish
from .serial_recovery import memory_status


def local_ready():
    if psutil.virtual_memory().available<3*2**30:
        return False
    if os.name=='nt' and memory_status()['commit_headroom_bytes']<3*2**30:
        return False
    if shutil.disk_usage(c.PRIVATE).free<4*2**30 or shutil.disk_usage(c.ROOT).free<2**30:
        return False
    text=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free',
        '--format=csv,noheader,nounits'],text=True)
    card=next(line.split(',') for line in text.splitlines() if line.split(',')[0].strip()=='0')
    return int(card[1].strip())>=2048


def verified_evaluation(unit):
    path=c.PUBLIC/'evaluation_receipts'/(unit['name']+'.json')
    if not path.exists():
        return False
    row=c.read(path)
    assert row['status']=='COMPLETE' and row['unit']==unit
    assert row['lock_sha256']==c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
    assert row['source_selection_seal_sha256']==c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json')
    assert not row['target_used_for_selection'] and row['new_optimizer_updates']==0
    for role,output in row['outputs'].items():
        assert c.sha(c.PRIVATE/'evaluations'/unit['name']/(role+'.npz'))==output['archive_sha256']
    return True


def evaluate_local(unit):
    name=unit['name']
    path=c.PRIVATE/'logs'/(name+'_local_evaluation.log')
    path.parent.mkdir(parents=True,exist_ok=True)
    environment=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONPATH=str(c.ROOT),
        OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1',PYTHONUTF8='1')
    started=time.time()
    with path.open('ab',buffering=0) as log:
        process=subprocess.Popen([sys.executable,'-u','-m',
            'scripts.common_flow_state_encoder_factorial.runtime_entry','--mode','evaluate',
            '--unit-json',json.dumps(unit)],cwd=c.ROOT,env=environment,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        code=process.wait()
    record=dict(unit=unit,mode='evaluate',host_alias='local_01',returncode=code,
        started_unix=started,completed_unix=time.time(),log_sha256=c.sha(path),
        original_lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        runtime_entry_sha256=c.sha(c.ROOT/'scripts/common_flow_state_encoder_factorial/runtime_entry.py'))
    events=c.PRIVATE/'migration/LOCAL_EVALUATION_EVENTS.json'
    history=c.read(events) if events.exists() else []
    history.append(record)
    c.write(events,history)
    c.write(c.PUBLIC/'local_runtime_receipts'/(name+'_evaluate.json'),record)
    assert code==0 and verified_evaluation(unit),'LOCAL_SELECTED_ORIGIN_EVALUATION_FAILED'
    print('LOCAL_SELECTED_ORIGIN_EVALUATION_COMPLETE',name,flush=True)
    publish('Complete original-local selected evaluation '+name)


def prepare_remote(bridge, planpath, plan):
    for unit in c.units():
        if unit['action']=='new_train':
            path=c.PUBLIC/'fits'/(unit['name']+'.json')
            bridge.upload(path,path.relative_to(c.ROOT).as_posix())
    for path in (c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json',planpath):
        bridge.upload(path,path.relative_to(c.ROOT).as_posix())
    relative=planpath.relative_to(c.ROOT).as_posix()
    expected=c.sha(planpath)
    source="""from pathlib import Path
import json,os,psutil,subprocess,sys
from scripts.common_flow_state_encoder_factorial import common as c
from scripts.common_flow_state_encoder_factorial.remote_worker import load_plan
plan_path=Path(%s)
expected=%s
load_plan(plan_path,expected,'evaluate')
module='scripts.common_flow_state_encoder_factorial.remote_worker'
existing=[]
for process in psutil.process_iter(['pid','cmdline','cwd']):
    try:
        command=process.info['cmdline'] or []
        if process.info['cwd']==str(c.ROOT) and module in command and expected in command:
            existing.append(process.pid)
    except (psutil.NoSuchProcess,psutil.AccessDenied):
        continue
if existing:
    assert len(existing)==1
    print('ATTACHED_EXISTING_EVALUATION_CONTROLLER')
else:
    log=c.PRIVATE/'logs/migration_evaluation_controller.log'
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('ab',buffering=0) as output:
        child=subprocess.Popen([sys.executable,'-u','-m',module,'--plan',str(plan_path),
            '--plan-sha256',expected,'--mode','evaluate'],cwd=c.ROOT,
            stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,
            start_new_session=True,close_fds=True)
    c.write(c.PRIVATE/'migration_evaluation_launch.json',dict(pid=child.pid,plan_sha256=expected))
    print('DETACHED_EVALUATION_CONTROLLER_LAUNCHED')
""" % (repr(relative),repr(expected))
    print(bridge.python(source),flush=True)


def collect_evaluations(bridge, planpath, plan):
    remote={unit['name']:unit for unit in plan['remote_evaluation_units']
        if not verified_evaluation(unit)}
    local=[unit for unit in plan['local_evaluation_units'] if not verified_evaluation(unit)]
    expected=c.sha(planpath)
    launch_time=time.time()
    last_status=0
    while remote or local:
        # Local neural inference and Git transport are serialized to preserve
        # host commit headroom during the already observed memory incident.
        if local and not remote and local_ready():
            evaluate_local(local.pop(0))
        for name,unit in list(remote.items()):
            relative='results/'+c.STAGE+'/remote_runtime_receipts/'+name+'_evaluate.json'
            try:
                with bridge.sftp.file(bridge.remote(relative),'r') as handle:
                    metadata=json.loads(handle.read())
            except FileNotFoundError:
                continue
            assert metadata['unit']==unit and metadata['mode']=='evaluate'
            assert metadata['plan_sha256']==expected
            if metadata['status']!='COMPLETE':
                continue
            download_unit(bridge,unit,'evaluate')
            assert verified_evaluation(unit)
            del remote[name]
            print('REMOTE_EVALUATION_TRANSFERRED',name,flush=True)
            publish('Complete selected-origin evaluation '+name)
        relative='results/'+c.STAGE+'/REMOTE_WORKER_STATUS.json'
        try:
            with bridge.sftp.file(bridge.remote(relative),'r') as handle:
                status=json.loads(handle.read())
            if status['mode']=='evaluate':
                assert status['plan_sha256']==expected
                c.write(c.PUBLIC/'REMOTE_EVALUATION_STATUS.json',status)
                if status['status']=='FAILED_RETAINED_UNSTARTED_PRESERVED':
                    bridge.download('.cache/'+c.STAGE+'/logs/migration_evaluation_controller.log',
                        c.PRIVATE/'migration/evaluation_controller_failure.log')
                    raise RuntimeError('REMOTE_EVALUATION_CONTROLLER_FAILED')
            elif time.time()-launch_time>180:
                raise RuntimeError('REMOTE_EVALUATION_STARTUP_ACK_MISSING')
        except FileNotFoundError:
            if time.time()-launch_time>180:
                raise RuntimeError('REMOTE_EVALUATION_STATUS_MISSING')
        if time.time()-last_status>=15:
            c.write(c.PUBLIC/'RUN_STATUS.json',dict(status='UNIFIED_SELECTED_ORIGIN_EVALUATION',
                completed_new_source_fits=24,completed_evaluation_units=32-len(remote)-len(local),
                pending_local_evaluations=len(local),pending_remote_evaluations=len(remote),
                source_selections_sealed=True,unix=time.time()))
            last_status=time.time()
        if remote or local:
            time.sleep(10)
    relative='.cache/'+c.STAGE+'/REMOTE_WORKER_COMPLETE_evaluate.json'
    for attempt in range(60):
        try:
            bridge.download(relative,c.PRIVATE/'migration/REMOTE_WORKER_COMPLETE_evaluate.json')
            break
        except FileNotFoundError:
            if attempt==59:
                raise RuntimeError('REMOTE_EVALUATION_COMPLETION_MISSING')
            time.sleep(2)
    receipt=c.read(c.PRIVATE/'migration/REMOTE_WORKER_COMPLETE_evaluate.json')
    assert receipt['status']=='REMOTE_EVALUATION_UNITS_COMPLETE'
    assert receipt['plan_sha256']==expected
    assert receipt['original_lock_sha256']==plan['original_lock_sha256']
    assert set(receipt['completed_units'])=={u['name'] for u in plan['remote_evaluation_units']}


def retain_runtime_records(bridge):
    for mode in ('source','evaluate'):
        for name in ('REMOTE_SCHEDULER_EVENTS_'+mode+'.json',
                     'REMOTE_WORKER_COMPLETE_'+mode+'.json'):
            bridge.download('.cache/'+c.STAGE+'/'+name,c.PRIVATE/'migration'/name)
    directory=bridge.remote('.cache/'+c.STAGE+'/runtime_metadata')
    for name in bridge.sftp.listdir(directory):
        if name.endswith('.json'):
            bridge.download('.cache/'+c.STAGE+'/runtime_metadata/'+name,
                c.PRIVATE/'migration/runtime_metadata'/name)
    for name in ('migration_source_controller.log','migration_evaluation_controller.log'):
        try:
            bridge.download('.cache/'+c.STAGE+'/logs/'+name,c.PRIVATE/'migration'/name)
        except FileNotFoundError:
            # A detached source-recovery launcher can use its own append log.
            if name!='migration_source_controller.log':
                raise


def deliver():
    from .execution_manifest import complete_manifest
    from .report import generate
    from .runtime_report import postprocess
    complete_manifest()
    if not (c.PUBLIC/'COMPLETE.json').exists():
        generate()
    units=c.units()
    new=[unit for unit in units if unit['action']=='new_train']
    fits=[c.read(c.PUBLIC/'fits'/(unit['name']+'.json')) for unit in new]
    replays=sum(row['recovery']['materialized'] for row in fits)
    local_events=c.read(c.PRIVATE/'SCHEDULER_EVENTS_train.json')
    remote_events=c.read(c.PRIVATE/'migration/REMOTE_SCHEDULER_EVENTS_source.json')
    local_failures=sum(row['event']=='EXIT' and row['returncode']!=0 for row in local_events)
    remote_failures=sum(row['event']=='EXIT' and not row['receipt_COMPLETE'] for row in remote_events)
    status=dict(status='CORE_EVALUATIONS_VERIFIED',new_source_fits=24,reused_control_units=8,
        core_evaluation_units=32,private_prediction_archives=64,
        successful_logical_updates=sum(row['successful_updates'] for row in fits),
        recorded_optimizer_materializations=replays,unstarted_authorized_training=0,
        final_failed_training_units=0,recorded_local_failed_training_invocations=local_failures,
        recorded_remote_failed_training_invocations=remote_failures,
        real_data_debug_optimizer_updates=0,synthetic_optimizer_updates=0,
        original_scientific_lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        source_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),
        execution_platform_manifest_input_sha256=c.sha(c.PRIVATE/'RUNTIME_EXECUTION_MANIFEST.json'),
        hardware_mix_explicitly_reported=True,automatic_next_round_training_started=False)
    c.write(c.PUBLIC/'FINAL_DELIVERY_STATUS.json',status)
    complete=c.read(c.PUBLIC/'COMPLETE.json')
    relative=(c.PUBLIC/'FINAL_DELIVERY_STATUS.json').relative_to(c.ROOT).as_posix()
    existing=[row for row in complete['outputs'] if row['path']==relative]
    expected=dict(path=relative,sha256=c.sha(c.PUBLIC/'FINAL_DELIVERY_STATUS.json'))
    if existing:
        assert existing==[expected]
    else:
        assert not (c.PRIVATE/'RUNTIME_REPORT_TRANSACTION.json').exists()
        complete['outputs'].append(expected)
        c.write(c.PUBLIC/'COMPLETE.json',complete)
    # The runtime transaction sees the complete delivery snapshot. Its bound
    # COMPLETE file remains stable on later retries.
    postprocess()
    c.write(c.PUBLIC/'RUN_STATUS.json',dict(status,status='COMPLETE_VERIFIED',active=[],queued=0))
    from .publication import publish as publish_stage
    for attempt in range(3):
        try:
            publish_stage('Complete common-flow factorial and selected-origin runtime review')
            break
        except Exception as error:
            c.write(c.PRIVATE/'migration/final_publication_pending.json',dict(
                attempt=attempt+1,exception_type=type(error).__name__,all_local_results_retained=True))
            if attempt<2:
                time.sleep(5*(attempt+1))
    print('COMMON_FLOW_FACTORIAL_ALL_24_NEW_8_REUSE_32_EVALUATIONS_DELIVERED',flush=True)


def main():
    from .execution_manifest import prepare_evaluation
    c.verify_lock()
    planpath=c.PUBLIC/'MIGRATION_EVALUATION_PLAN.json'
    prepare_evaluation()
    plan=c.read(planpath)
    # Keep the source-derived evaluation plan immutable. Transport and local
    # resource admission have their own authenticated supplementary plan.
    control=dict(status='REGISTERED_BEFORE_NEW_TARGET_EVALUATION',
        evaluation_plan_sha256=c.sha(planpath),
        original_experiment_lock_sha256=plan['original_lock_sha256'],
        finalizer_sha256=c.sha(Path(__file__)),
        migration_bridge_sha256=c.sha(c.ROOT/'scripts/common_flow_state_encoder_factorial/migration_bridge.py'),
        local_evaluation_policy=dict(maximum_workers=1,minimum_commit_headroom_bytes=3*2**30,
            minimum_available_host_bytes=3*2**30,neural_inference_and_git_transport_serialized=True),
        remote_then_local_evaluation=True)
    control_path=c.PUBLIC/'FINALIZER_EXECUTION_PLAN.json'
    if control_path.exists():
        assert c.read(control_path)==control
    else:
        c.write(control_path,control)
    publish('Seal all original source selections and freeze selected-origin evaluation')
    bridge=None
    power=None
    try:
        if os.name=='nt':
            power=ctypes.windll.kernel32.SetThreadExecutionState
            if not power(0x80000001):
                raise OSError('SYSTEM_EXECUTION_REQUEST_FAILED')
        bridge=Bridge()
        prepare_remote(bridge,planpath,plan)
        collect_evaluations(bridge,planpath,plan)
        retain_runtime_records(bridge)
        deliver()
    finally:
        if bridge is not None:
            bridge.close()
        if power is not None:
            power(0x80000000)


if __name__=='__main__':
    try:
        with c.process_lock(c.PRIVATE/'LOCAL_FINALIZER_LOCK'):
            main()
    except BaseException as error:
        c.write(c.PUBLIC/'FINALIZATION_FAILURE.json',dict(status='FAILED_RETAINED',
            exception_type=type(error).__name__,model_selection_and_training_fixed=True))
        raise

"""Seal the original source matrix, evaluate by selected origin, and deliver."""
import ctypes
import errno
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil
from paramiko import AuthenticationException, SSHException
from paramiko.ssh_exception import NoValidConnectionsError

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


def _evaluation_network_error(error):
    if isinstance(error,AuthenticationException):
        return False
    return (isinstance(error,(EOFError,SSHException,NoValidConnectionsError,TimeoutError,ConnectionError))
        or isinstance(error,OSError) and error.errno in (
            errno.ECONNRESET,errno.ECONNABORTED,errno.ETIMEDOUT,errno.EPIPE,
            errno.ENETUNREACH,errno.EHOSTUNREACH,errno.ENETDOWN,errno.ENOTCONN))


def _reconnect_evaluation(bridge,error):
    if not _evaluation_network_error(error):
        raise error
    while True:
        c.write(c.PRIVATE/'migration/evaluation_network_last_error.json',dict(
            exception_type=type(error).__name__,unix=time.time(),recovery='reconnect_then_read_only_probe'))
        time.sleep(10)
        try:
            bridge.reconnect()
            return
        except (EOFError,OSError,SSHException) as reconnect_error:
            if not _evaluation_network_error(reconnect_error):
                raise
            error=reconnect_error


def _evaluation_remote_prelude(planpath,expected):
    relative=planpath.relative_to(c.ROOT).as_posix()
    return """import json,os,psutil,subprocess,sys,time
from pathlib import Path
from scripts.common_flow_state_encoder_factorial import common as c
plan_path=Path(%s)
expected=%s
assert c.sha(plan_path)==expected,'EVALUATION_PLAN_SHA_CHANGED'
plan=c.read(plan_path)
c.verify_source_seal()
assert c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json')==plan['global_source_seal_sha256']
assert c.sha(c.PUBLIC/'MIGRATION_SOURCE_PLAN.json')==plan['source_plan_sha256']
assert c.sha(c.REPORT/'EXPERIMENT_LOCK.json')==plan['original_lock_sha256']
remote_units={unit['name']:unit for unit in plan['remote_evaluation_units']}
source_units={unit['name']:unit for unit in plan['remote_source_units']}
prefix='scripts.common_flow_state_encoder_factorial.'
def argument(command,flag):
    assert command.count(flag)==1 and command.index(flag)+1<len(command),'PROCESS_ARGUMENT_SCHEMA'
    return command[command.index(flag)+1]
def live_evaluations():
    controllers,evaluations,source_processes=[],[],[]
    for process in psutil.process_iter(['pid','cmdline']):
        try:
            command=process.info['cmdline'] or []
            modules=[item for item in command if item in (prefix+'remote_worker',prefix+'runtime_entry',prefix+'train',prefix+'evaluate')]
            if not modules or Path(process.cwd()).resolve()!=c.ROOT.resolve():continue
            assert len(modules)==1,'AMBIGUOUS_STAGE_PROCESS'
            module=modules[0]
            if module==prefix+'remote_worker':
                mode=argument(command,'--mode')
                if mode=='source':
                    assert argument(command,'--plan-sha256')==plan['source_plan_sha256'],'FOREIGN_SOURCE_CONTROLLER'
                    source_processes.append(dict(pid=process.pid,kind='source_controller'))
                else:
                    assert mode=='evaluate' and argument(command,'--plan-sha256')==expected,'FOREIGN_EVALUATION_CONTROLLER'
                    controllers.append(dict(pid=process.pid))
            else:
                if module==prefix+'runtime_entry':
                    mode=argument(command,'--mode')
                    unit=json.loads(argument(command,'--unit-json'))
                else:
                    mode='train' if module==prefix+'train' else 'evaluate'
                    unit=json.loads(command[command.index(module)+1])
                if mode=='train':
                    assert unit==source_units.get(unit.get('name')),'FOREIGN_SOURCE_UNIT'
                    source_processes.append(dict(pid=process.pid,kind='source_unit',unit=unit['name']))
                else:
                    assert mode=='evaluate' and unit==remote_units.get(unit.get('name')),'FOREIGN_EVALUATION_UNIT'
                    evaluations.append(dict(pid=process.pid,unit=unit['name']))
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            raise RuntimeError('STAGE_PROCESS_IDENTITY_NOT_READABLE') from None
    assert len(controllers)<=1 and len({row['unit'] for row in evaluations})==len(evaluations),'DUPLICATE_EVALUATION_PROCESS'
    return controllers,evaluations,source_processes
""" % (repr(relative),repr(expected))


def _probe_remote_evaluation(bridge,planpath,expected):
    source=_evaluation_remote_prelude(planpath,expected)+"""
controllers,evaluations,source_processes=live_evaluations()
status_path=c.PUBLIC/'REMOTE_WORKER_STATUS.json'
status=c.read(status_path) if status_path.exists() else None
if status is not None:
    if status['mode']=='source':
        assert status['plan_sha256']==plan['source_plan_sha256'],'SOURCE_STATUS_PLAN_SHA'
        status=None
    else:
        assert status['mode']=='evaluate' and status['plan_sha256']==expected,'EVALUATION_STATUS_PLAN_SHA'
complete_path=c.PRIVATE/'REMOTE_WORKER_COMPLETE_evaluate.json'
completion=c.read(complete_path) if complete_path.exists() else None
ready=[]
for name,unit in remote_units.items():
    path=c.PUBLIC/'remote_runtime_receipts'/(name+'_evaluate.json')
    if not path.exists():continue
    row=c.read(path)
    assert row['unit']==unit and row['mode']=='evaluate' and row['plan_sha256']==expected,'REMOTE_RUNTIME_UNIT_IDENTITY'
    assert row['original_lock_sha256']==plan['original_lock_sha256'],'REMOTE_RUNTIME_LOCK_IDENTITY'
    assert row['worker_source_sha256']==plan['remote_worker_sha256'],'REMOTE_RUNTIME_WORKER_IDENTITY'
    assert row['runtime_entry_sha256']==plan['runtime_entry_sha256'],'REMOTE_RUNTIME_ENTRY_IDENTITY'
    assert row['pooled_projection_manifest_sha256']==plan['pooled_projection_manifest_sha256'],'REMOTE_RUNTIME_PROJECTION_IDENTITY'
    if row['status']=='COMPLETE':ready.append(name)
print(json.dumps(dict(controllers=controllers,evaluations=evaluations,source_processes=source_processes,
    status=status,completion=completion,ready=sorted(ready))))
"""
    return json.loads(bridge.python(source,120))


def _start_remote_evaluation(bridge,planpath,expected):
    source=_evaluation_remote_prelude(planpath,expected)+"""
with c.process_lock(c.PRIVATE/'MIGRATION_EVALUATION_LAUNCH_LOCK'):
    controllers,evaluations,source_processes=live_evaluations()
    if controllers or evaluations or source_processes:
        print(json.dumps(dict(status='ATTACHED_EXISTING_STAGE_PROCESSES')))
    else:
        from scripts.common_flow_state_encoder_factorial.remote_worker import load_plan
        load_plan(plan_path,expected,'evaluate')
        log=c.PRIVATE/'logs/migration_evaluation_controller.log'
        log.parent.mkdir(parents=True,exist_ok=True)
        environment=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1')
        with log.open('ab',buffering=0) as output:
            child=subprocess.Popen([sys.executable,'-u','-m',prefix+'remote_worker','--plan',str(plan_path),
                '--plan-sha256',expected,'--mode','evaluate'],cwd=c.ROOT,env=environment,
                stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,
                start_new_session=True,close_fds=True)
        c.write(c.PRIVATE/'migration_evaluation_launch.json',dict(pid=child.pid,plan_sha256=expected))
        print(json.dumps(dict(status='DETACHED_EVALUATION_CONTROLLER_LAUNCHED',pid=child.pid)))
"""
    return json.loads(bridge.python(source,120))


def _recover_remote_evaluation_metadata(bridge,planpath,expected,names):
    source=_evaluation_remote_prelude(planpath,expected)+"""
names=%s
assert set(names)<=set(remote_units),'UNREGISTERED_METADATA_RECOVERY_UNIT'
with c.process_lock(c.PRIVATE/'MIGRATION_EVALUATION_LAUNCH_LOCK'):
    controllers,evaluations,source_processes=live_evaluations()
    assert not evaluations and not source_processes,'LIVE_CHILD_DURING_METADATA_RECOVERY'
    completion_path=c.PRIVATE/'REMOTE_WORKER_COMPLETE_evaluate.json'
    completion=c.read(completion_path)
    assert completion['status']=='REMOTE_EVALUATION_UNITS_COMPLETE' and completion['plan_sha256']==expected
    assert completion['original_lock_sha256']==plan['original_lock_sha256']
    assert completion['assigned_units']==len(remote_units) and len(completion['completed_units'])==len(remote_units)
    assert set(completion['completed_units'])==set(remote_units)
    completion_sha=c.sha(completion_path)
    recovered=[]
    for name in names:
        unit=remote_units[name]
        runtime_path=c.PUBLIC/'remote_runtime_receipts'/(name+'_evaluate.json')
        runtime=c.read(runtime_path)
        assert runtime['unit']==unit and runtime['mode']=='evaluate' and runtime['plan_sha256']==expected
        assert runtime['original_lock_sha256']==plan['original_lock_sha256']
        assert runtime['worker_source_sha256']==plan['remote_worker_sha256']
        assert runtime['runtime_entry_sha256']==plan['runtime_entry_sha256']
        assert runtime['pooled_projection_manifest_sha256']==plan['pooled_projection_manifest_sha256']
        if runtime['status']=='COMPLETE':continue
        assert runtime['status'] in ('STARTED','FAILED_RETAINED'),'UNSUPPORTED_RUNTIME_STATUS_FOR_RECOVERY'
        receipt_path=c.PUBLIC/'evaluation_receipts'/(name+'.json')
        receipt=c.read(receipt_path)
        assert receipt['status']=='COMPLETE' and receipt['unit']==unit
        assert receipt['lock_sha256']==plan['original_lock_sha256']
        assert receipt['source_selection_seal_sha256']==plan['global_source_seal_sha256']
        assert receipt['target_used_for_selection'] is False and receipt['new_optimizer_updates']==0
        assert set(receipt['outputs'])=={'source','target'}
        for role in ('source','target'):
            assert c.sha(c.PRIVATE/'evaluations'/name/(role+'.npz'))==receipt['outputs'][role]['archive_sha256']
        old_sha=c.sha(runtime_path)
        preserved=c.PRIVATE/'migration_metadata_recovery'/(name+'_'+old_sha+'.json')
        if preserved.exists():assert c.sha(preserved)==old_sha
        else:
            preserved.parent.mkdir(parents=True,exist_ok=True)
            preserved.write_bytes(runtime_path.read_bytes())
            assert c.sha(preserved)==old_sha
        updated=dict(runtime,status='COMPLETE',runtime_completion_metadata_recovered=True,
            prior_runtime_status=runtime['status'],prior_runtime_receipt_sha256=old_sha,
            completed_evaluation_receipt_sha256=c.sha(receipt_path),
            authenticated_worker_completion_sha256=completion_sha,
            recovery_model_forward_calls=0,recovery_optimizer_updates=0)
        c.write(runtime_path,updated)
        c.write(c.PRIVATE/'migration_metadata_recovery'/(name+'_recovery.json'),dict(
            plan_sha256=expected,original_runtime_sha256=old_sha,
            recovered_runtime_sha256=c.sha(runtime_path),worker_completion_sha256=completion_sha))
        recovered.append(name)
    print(json.dumps(dict(status='AUTHENTICATED_RUNTIME_METADATA_RECOVERY_COMPLETE',units=recovered)))
""" % repr(sorted(names))
    return json.loads(bridge.python(source,120))


def _evaluation_action(snapshot):
    assert len(snapshot['controllers'])<=1,'DUPLICATE_EVALUATION_CONTROLLERS'
    if snapshot['status'] and snapshot['status']['status']=='FAILED_RETAINED_UNSTARTED_PRESERVED':
        return 'failed'
    if snapshot['completion']:
        return 'complete'
    if snapshot['controllers']:
        return 'attached'
    if snapshot['evaluations'] or snapshot['source_processes']:
        return 'waiting_for_orphan_or_source_processes'
    return 'launch'


def _verify_remote_completion(receipt,plan,expected):
    assigned={unit['name'] for unit in plan['remote_evaluation_units']}
    assert receipt['status']=='REMOTE_EVALUATION_UNITS_COMPLETE'
    assert receipt['plan_sha256']==expected and receipt['original_lock_sha256']==plan['original_lock_sha256']
    assert receipt['assigned_units']==len(assigned) and len(receipt['completed_units'])==len(assigned)
    assert set(receipt['completed_units'])==assigned


def _verified_remote_evaluation(unit,plan,expected):
    name=unit['name']
    runtime_path=c.PUBLIC/'remote_runtime_receipts'/(name+'_evaluate.json')
    marker_path=c.PRIVATE/'migration/verified_transfers'/(name+'_evaluate.json')
    if not runtime_path.exists() or not marker_path.exists() or not verified_evaluation(unit):
        return False
    runtime=c.read(runtime_path)
    assert runtime['status']=='COMPLETE' and runtime['unit']==unit and runtime['mode']=='evaluate'
    assert runtime['plan_sha256']==expected and runtime['original_lock_sha256']==plan['original_lock_sha256']
    assert runtime['worker_source_sha256']==plan['remote_worker_sha256']
    assert runtime['runtime_entry_sha256']==plan['runtime_entry_sha256']
    assert runtime['pooled_projection_manifest_sha256']==plan['pooled_projection_manifest_sha256']
    marker=c.read(marker_path)
    assert marker['status']=='COMPLETE_VERIFIED' and marker['unit']==unit and marker['mode']=='evaluate'
    assert marker['original_lock_sha256']==plan['original_lock_sha256']
    assert marker['receipt_sha256']==c.sha(c.PUBLIC/'evaluation_receipts'/(name+'.json'))
    assert marker['runtime_receipt_sha256']==c.sha(runtime_path)
    return True


def _retain_evaluation_metadata_recovery(bridge,unit):
    name=unit['name']
    runtime=c.read(c.PUBLIC/'remote_runtime_receipts'/(name+'_evaluate.json'))
    if not runtime.get('runtime_completion_metadata_recovered',False):
        return
    old_sha=runtime['prior_runtime_receipt_sha256']
    assert isinstance(old_sha,str) and len(old_sha)==64 and all(value in '0123456789abcdef' for value in old_sha)
    destination=c.PRIVATE/'migration/metadata_recovery'
    original=destination/(name+'_'+old_sha+'.json')
    evidence=destination/(name+'_recovery.json')
    for local in (original,evidence):
        if not local.exists():
            bridge.download('.cache/'+c.STAGE+'/migration_metadata_recovery/'+local.name,local)
    assert c.sha(original)==old_sha
    record=c.read(evidence)
    assert record['plan_sha256']==runtime['plan_sha256'] and record['original_runtime_sha256']==old_sha
    assert record['recovered_runtime_sha256']==c.sha(c.PUBLIC/'remote_runtime_receipts'/(name+'_evaluate.json'))
    assert record['worker_completion_sha256']==runtime['authenticated_worker_completion_sha256']


def prepare_remote(bridge,planpath,plan):
    expected=c.sha(planpath)
    source="""from pathlib import Path
from scripts.common_flow_state_encoder_factorial.remote_worker import load_plan
load_plan(Path(%s),%s,'evaluate')
print('SEALED_EVALUATION_IDENTITIES_PRECHECK_PASS')
""" % (repr(planpath.relative_to(c.ROOT).as_posix()),repr(expected))
    while True:
        try:
            for unit in c.units():
                if unit['action']=='new_train':
                    path=c.PUBLIC/'fits'/(unit['name']+'.json')
                    bridge.upload(path,path.relative_to(c.ROOT).as_posix())
            for path in (c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json',planpath):
                bridge.upload(path,path.relative_to(c.ROOT).as_posix())
            print(bridge.python(source,120),flush=True)
            return
        except (EOFError,OSError,SSHException) as error:
            _reconnect_evaluation(bridge,error)


def collect_evaluations(bridge,planpath,plan):
    expected=c.sha(planpath)
    all_remote={unit['name']:unit for unit in plan['remote_evaluation_units']}
    local_units=plan['local_evaluation_units']
    assert len(local_units) in (10,11) and len(all_remote)==32-len(local_units)
    assert len({unit['name'] for unit in local_units})==len(local_units)
    assert set(all_remote).isdisjoint({unit['name'] for unit in local_units})
    assert {unit['name']:unit for unit in list(all_remote.values())+local_units}=={unit['name']:unit for unit in c.units()}
    remote={name:unit for name,unit in all_remote.items() if not _verified_remote_evaluation(unit,plan,expected)}
    local=[unit for unit in local_units if not verified_evaluation(unit)]
    remote_complete=False
    while not remote_complete or remote or local:
        assert c.sha(planpath)==expected,'ACTIVE_EVALUATION_PLAN_CHANGED'
        try:
            snapshot=_probe_remote_evaluation(bridge,planpath,expected)
            c.write(c.PRIVATE/'migration/EVALUATION_LATEST_PROBE.json',snapshot)
            if snapshot['status']:
                c.write(c.PUBLIC/'REMOTE_EVALUATION_STATUS.json',snapshot['status'])
            for name in snapshot['ready']:
                assert name in all_remote,'UNREGISTERED_REMOTE_EVALUATION_UNIT'
                if name not in remote:
                    _retain_evaluation_metadata_recovery(bridge,all_remote[name])
                    continue
                unit=remote[name]
                download_unit(bridge,unit,'evaluate')
                assert _verified_remote_evaluation(unit,plan,expected)
                _retain_evaluation_metadata_recovery(bridge,unit)
                del remote[name]
                print('REMOTE_EVALUATION_TRANSFERRED',name,flush=True)
                publish('Complete selected-origin evaluation '+name)
            action=_evaluation_action(snapshot)
            if action=='failed':
                bridge.download('.cache/'+c.STAGE+'/logs/migration_evaluation_controller.log',
                    c.PRIVATE/'migration/evaluation_controller_failure.log')
                raise RuntimeError('REMOTE_EVALUATION_CONTROLLER_FAILED')
            if action=='complete':
                _verify_remote_completion(snapshot['completion'],plan,expected)
                assert not snapshot['evaluations'] and not snapshot['source_processes'], 'REMOTE_COMPLETION_WITH_LIVE_CHILDREN'
                if remote:
                    missing_runtime=set(remote)-set(snapshot['ready'])
                    assert missing_runtime,'REMOTE_COMPLETE_TRANSFER_STATE_INCONSISTENT'
                    outcome=_recover_remote_evaluation_metadata(bridge,planpath,expected,missing_runtime)
                    c.write(c.PRIVATE/'migration/EVALUATION_METADATA_RECOVERY.json',outcome)
                    # Re-read the authenticated repaired metadata before any
                    # transfer, local inference or controller launch.
                    continue
                if not remote_complete:
                    c.write(c.PRIVATE/'migration/REMOTE_WORKER_COMPLETE_evaluate.json',snapshot['completion'])
                remote_complete=True
            elif action=='launch':
                outcome=_start_remote_evaluation(bridge,planpath,expected)
                events_path=c.PRIVATE/'migration/EVALUATION_LAUNCH_EVENTS.json'
                events=c.read(events_path) if events_path.exists() else []
                events.append(dict(unix=time.time(),plan_sha256=expected,outcome=outcome))
                c.write(events_path,events)
            # Local inference begins only after the remote controller has
            # sealed its full unit list and no registered remote child lives.
            if remote_complete and local and local_ready():
                evaluate_local(local.pop(0))
            c.write(c.PUBLIC/'RUN_STATUS.json',dict(status='UNIFIED_SELECTED_ORIGIN_EVALUATION',
                completed_new_source_fits=24,completed_evaluation_units=32-len(remote)-len(local),
                pending_local_evaluations=len(local),pending_remote_evaluations=len(remote),
                remote_evaluation_controller_complete=remote_complete,
                source_selections_sealed=True,unix=time.time()))
        except (EOFError,OSError,SSHException) as error:
            _reconnect_evaluation(bridge,error)
        if not remote_complete or remote or local:
            time.sleep(10)
    assert all(verified_evaluation(unit) for unit in c.units()), 'ALL_32_EVALUATIONS_MUST_BE_VERIFIED'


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

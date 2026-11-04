"""Bounded Linux scheduling for eight balanced-risk fits and two sealed evaluation phases."""
from pathlib import Path, PurePosixPath
import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time

import psutil

from . import common as c
from scripts.common_flow_state_encoder_factorial.remote_worker import gpu_cards, choose_card


MODULE = 'scripts.pm16_risk_weighting.runtime_entry'
MODES = dict(source='train', source_replay='source_replay', evaluate='evaluate')
POLICY = dict(maximum_workers=4, workers_per_physical_gpu=1,
    minimum_free_gpu_MiB=8192, minimum_available_host_bytes=8*2**30,
    minimum_free_disk_bytes=8*2**30, no_admission_timeout_seconds=1800,
    launch_spacing_seconds=2, poll_seconds=2)


def require(condition,code):
    if not condition:
        raise AssertionError(code)


def digest(value):
    require(isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value),'SHA256_REQUIRED')


def gpu_class(model):
    return model in ('NVIDIA RTX A6000','RTX A6000')


def resource_policy(plan):
    configured=plan.get('resource_policy',{})
    require(isinstance(configured,dict) and set(configured)<=set(POLICY),'UNREGISTERED_RESOURCE_POLICY')
    policy=dict(POLICY,**configured)
    require(type(policy['maximum_workers']) is int and 1<=policy['maximum_workers']<=4,'FOUR_WORKER_CAP')
    require(type(policy['workers_per_physical_gpu']) is int and policy['workers_per_physical_gpu']==1,'ONE_OWN_WORKER_PER_CARD')
    for key in ('minimum_free_gpu_MiB','minimum_available_host_bytes','minimum_free_disk_bytes'):
        require(type(policy[key]) is int and policy[key]>=POLICY[key],'RESOURCE_MINIMUM_CANNOT_BE_WEAKENED')
    require(type(policy['no_admission_timeout_seconds']) is int
        and 1<=policy['no_admission_timeout_seconds']<=1800,'BOUNDED_ADMISSION_WAIT_REQUIRED')
    for key in ('launch_spacing_seconds','poll_seconds'):
        require(type(policy[key]) in (int,float) and 1<=policy[key]<=60,'INVALID_SCHEDULER_INTERVAL')
    return policy


def authenticate_plan(path,expected,phase):
    digest(expected)
    require(c.sha(path)==expected,'WORKER_PLAN_SHA')
    plan=c.read(path)
    for field,file in (
        ('lock_sha256',c.REPORT/'EXPERIMENT_LOCK.json'),
        ('worker_sha256',Path(__file__)),
        ('runtime_entry_sha256',c.ROOT/'scripts/pm16_risk_weighting/runtime_entry.py')):
        digest(plan[field])
        require(c.sha(file)==plan[field],'WORKER_BOUND_CODE_OR_LOCK_SHA')
    relative=PurePosixPath(plan['platform_acceptance_relative_path'])
    require(not relative.is_absolute() and '..' not in relative.parts
        and '\\' not in str(relative) and ':' not in str(relative),'ACCEPTANCE_RELATIVE_PATH_REQUIRED')
    acceptance_path=c.ROOT/relative.as_posix()
    require(acceptance_path.resolve().is_relative_to(c.ROOT.resolve()),'ACCEPTANCE_PATH_ESCAPE')
    digest(plan['platform_acceptance_sha256'])
    require(c.sha(acceptance_path)==plan['platform_acceptance_sha256'],'PLATFORM_ACCEPTANCE_SHA')
    require(c.read(acceptance_path)['status']=='PASS','PLATFORM_ACCEPTANCE_REQUIRED')
    lock=c.verify_lock()
    units=c.units()
    source=[unit for unit in units if unit['action']=='new_train']
    require(len(units)==16 and len(source)==8 and len({u['name'] for u in units})==16,'FIXED_8_PLUS_8_REGISTRY')
    require(plan['all_units']==units and plan['source_units']==source,'WORKER_UNIT_REGISTRY_CHANGED')
    require(all(unit['name']==f"{unit['fold']}_PM16_BAL_seed{unit['seed']}" for unit in source),'FRESH_CONFIRMATION_NAMES_REQUIRED')
    phase_guard(phase)
    return plan,lock,source if phase=='source' else units,resource_policy(plan)


def phase_guard(phase):
    require(phase in MODES,'UNREGISTERED_PHASE')
    if phase!='source':
        c.verify_source_seal()
    if phase=='evaluate':
        from .evaluate import verify_source_replay_seal
        verify_source_replay_seal()


def receipt_path(unit,phase):
    folder=dict(source='fits',source_replay='source_replay_receipts',evaluate='evaluation_receipts')[phase]
    return c.PUBLIC/folder/(unit['name']+'.json')


def source_lineage(unit,plan,lock,create):
    root=c.PRIVATE/'fits'/unit['name']
    path=root/'FRESH_START_LINEAGE.json'
    expected=dict(unit=unit,lock_sha256=plan['lock_sha256'],
        initial_state_sha256=lock['initializations'][unit['arm']+'/'+str(unit['seed'])]['initial_state_sha256'],
        source_weight_archive_sha256=lock['weights'][unit['fold']]['archive_sha256'],
        runtime_entry_sha256=plan['runtime_entry_sha256'],
        required_start='authenticated_untrained_model_and_new_original_AdamW',
        fit_root_empty_before_first_dispatch=True,old_selected_or_old_resume_imported=False)
    if path.exists():
        require(c.read(path)==expected,'SOURCE_LINEAGE_CHANGED')
    else:
        require(create,'COMPLETED_SOURCE_MISSING_FRESH_LINEAGE')
        require(not root.exists() or not any(root.iterdir()),'NEW_CONFIRMATION_CANNOT_IMPORT_OLD_FIT')
        c.write(path,expected)
    begin=root/'BEGIN.json'
    if begin.exists():
        metadata=c.read(begin)
        require(metadata['unit']==unit and metadata['lock_sha256']==plan['lock_sha256']
            and metadata['build']['initial_state_sha256']==expected['initial_state_sha256'],'SOURCE_BEGIN_IDENTITY')
        require((root/'last.pt').is_file(),'EXISTING_BEGIN_REQUIRES_SAME_TRAJECTORY_RESUME')
    else:
        require({item.name for item in root.iterdir()}<={'FRESH_START_LINEAGE.json','PROCESS_LOCK'},
            'UNAUTHENTICATED_SOURCE_RESUME_WITHOUT_BEGIN')


def verify_actual_runtime(unit,phase,plan,expected_pid=None,card=None):
    mode=MODES[phase]
    path=c.PUBLIC/'runtime_actual'/(unit['name']+'_'+mode+'.json')
    row=c.read(path)
    require(row['status']=='COMPLETE' and row['unit']==unit and row['mode']==mode,'ACTUAL_RUNTIME_UNIT_COMPLETE')
    require(row['lock_sha256']==plan['lock_sha256']
        and row['runtime_entry_sha256']==plan['runtime_entry_sha256'],'ACTUAL_RUNTIME_BOUND_IDENTITY')
    environment=row['environment']
    require(environment['platform']=='Linux' and environment['python']=='3.11.9'
        and environment['torch']=='2.9.1+cu128' and environment['cuda_runtime']=='12.8'
        and gpu_class(environment['gpu']),'ACTUAL_RUNTIME_ENVIRONMENT_CLASS')
    private=c.PRIVATE/'runtime_actual'/(unit['name']+'_'+mode+'.json')
    require(c.sha(private)==row['private_runtime_receipt_sha256'],'PRIVATE_ACTUAL_RUNTIME_SHA')
    identity=c.read(private)['private_process_identity']
    if expected_pid is not None:
        require(identity['pid']==expected_pid,'ACTUAL_RUNTIME_PROCESS_IDENTITY')
    if card is not None:
        require(identity['visible_devices']==card['uuid'],'ACTUAL_RUNTIME_ASSIGNED_CARD')
    return c.sha(path)


def verify_selected_identity(unit,row,phase):
    if unit['action']=='new_train':
        fit=c.read(c.PUBLIC/'fits'/(unit['name']+'.json'))
        selected=c.PRIVATE/'fits'/unit['name']/'selected.pt'
        selected_sha=fit['selected_checkpoint_sha256']
        reference_sha=fit['validation_archive_sha256']
    else:
        auth=c.read(c.PUBLIC/'REUSE_AUTHENTICATION.json')[unit['name']]
        binding=c.read(c.PRIVATE/'REUSE_BINDINGS.json')[unit['name']]
        require(c.sha(binding['fit_receipt_path'])==auth['old_fit_receipt_sha256'],'REUSED_FIT_RECEIPT_SHA')
        fit=c.read(binding['fit_receipt_path'])
        selected=Path(binding['selected_path']) if binding.get('selected_path') else None
        selected_sha=auth['selected_checkpoint_sha256']
        reference_sha=auth['source_archive_sha256']
    require(row['selected_checkpoint_sha256']==selected_sha
        and row['source_validation_archive_sha256']==fit['validation_archive_sha256'],
        'SOURCE_SELECTED_MODEL_AND_VALIDATION_IDENTITY')
    if selected is not None and selected.exists():
        require(c.sha(selected)==selected_sha,'SOURCE_SELECTED_CHECKPOINT_SHA')
    if phase=='source_replay':
        require(row['reference_source_archive_sha256']==reference_sha,'REPLAY_REFERENCE_ARCHIVE_IDENTITY')


def completed(unit,phase,plan,lock,expected_pid=None,card=None):
    path=receipt_path(unit,phase)
    if not path.exists():
        return False
    row=c.read(path)
    require(row['status']=='COMPLETE' and row['unit']==unit and row['lock_sha256']==plan['lock_sha256'],
        'COMPLETED_UNIT_RECEIPT_IDENTITY')
    if phase=='source':
        source_lineage(unit,plan,lock,create=False)
        require(type(row['successful_updates']) is int and 0<row['successful_updates']<=4000,'PER_FIT_UPDATE_CAP')
        require(row['configuration']==lock['configurations'][unit['arm']], 'FROZEN_SOURCE_CONFIGURATION')
        require(row['source_weight_archive_sha256']==lock['weights'][unit['fold']]['archive_sha256'],
            'FROZEN_SOURCE_TRAIN_RISK_COEFFICIENTS')
        require(row['build']['initial_state_sha256']==lock['initializations'][unit['arm']+'/'+str(unit['seed'])]['initial_state_sha256'],
            'FROZEN_FULL_MODEL_INITIALIZATION')
        for filename,key in (('selected.pt','selected_checkpoint_sha256'),('last.pt','resume_checkpoint_sha256'),
            ('history.json','history_sha256'),('source_validation.npz','validation_archive_sha256')):
            require(c.sha(c.PRIVATE/'fits'/unit['name']/filename)==row[key],'SOURCE_CORE_SHA')
    else:
        phase_guard(phase)
        require(row['source_selection_seal_sha256']==c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),'SOURCE_SELECTION_SEAL_SHA')
        verify_selected_identity(unit,row,phase)
        root=c.PRIVATE/'evaluations'/unit['name']
        if phase=='source_replay':
            require(c.sha(root/'source.npz')==row['source_archive_sha256'],'REPLAY_MAIN_SOURCE_ARCHIVE_SHA')
            if row['linux_replay_available']:
                require(c.sha(c.PRIVATE/'source_replays'/unit['name']/'source.npz')
                    ==row['linux_source_archive_sha256'],'LINUX_SOURCE_REPLAY_ARCHIVE_SHA')
            else:
                require(unit['action']=='reuse' and row['linux_source_archive_sha256'] is None,'NEW_SOURCE_REPLAY_MUST_BE_AVAILABLE')
        else:
            require(set(row['outputs'])=={'source','target'},'EXACT_SOURCE_TARGET_EVALUATION_OUTPUTS')
            require(row['target_used_for_selection'] is False and row['new_optimizer_updates']==0,'EVALUATION_IS_FROZEN')
            for role in ('source','target'):
                require(c.sha(root/(role+'.npz'))==row['outputs'][role]['archive_sha256'],'EVALUATION_ARCHIVE_SHA')
    actual_path=c.PUBLIC/'runtime_actual'/(unit['name']+'_'+MODES[phase]+'.json')
    if not actual_path.exists():
        return False
    actual=c.read(actual_path)
    require(actual['unit']==unit and actual['mode']==MODES[phase]
        and actual['lock_sha256']==plan['lock_sha256']
        and actual['runtime_entry_sha256']==plan['runtime_entry_sha256'],'PENDING_RUNTIME_UNIT_IDENTITY')
    if actual['status']!='COMPLETE':
        require(actual['status'] in ('STARTED','FAILED_RETAINED'),'UNKNOWN_RUNTIME_COMPLETION_STATE')
        return False
    verify_actual_runtime(unit,phase,plan,expected_pid,card)
    return True


def refuse_orphans(allowed=()):
    for process in psutil.process_iter(['pid','cmdline']):
        try:
            if process.info['pid'] in allowed:
                continue
            command=process.info['cmdline'] or []
            if MODULE not in command:
                continue
            if Path(process.cwd()).resolve()==c.ROOT.resolve():
                raise RuntimeError('LIVE_REGISTERED_ENTRY_REQUIRES_RECONCILIATION')
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            raise RuntimeError('REGISTERED_PROCESS_IDENTITY_NOT_READABLE') from None


def available_card(running,policy):
    if len(running)>=policy['maximum_workers']:
        return None
    if psutil.virtual_memory().available<policy['minimum_available_host_bytes']:
        return None
    if min(shutil.disk_usage(c.ROOT).free,shutil.disk_usage(c.PRIVATE).free)<policy['minimum_free_disk_bytes']:
        return None
    cards=[card for card in gpu_cards() if gpu_class(card['model'])]
    return choose_card(cards,running,policy)


def dispatch_receipt(unit,phase,plan,expected,status,gpu_model=None,recover_existing=False):
    path=c.PUBLIC/'remote_runtime_receipts'/(unit['name']+'_'+phase+'.json')
    value=dict(status=status,unit=unit,phase=phase,mode=MODES[phase],
        execution_plan_sha256=expected,lock_sha256=plan['lock_sha256'],
        worker_sha256=c.sha(Path(__file__)),runtime_entry_sha256=plan['runtime_entry_sha256'])
    if gpu_model is not None:
        value['gpu_model']=gpu_model
    if status=='COMPLETE':
        actual=c.PUBLIC/'runtime_actual'/(unit['name']+'_'+MODES[phase]+'.json')
        value.update(actual_runtime_sha256=c.sha(actual),receipt_sha256=c.sha(receipt_path(unit,phase)))
        if path.exists():
            prior=c.read(path)
            if prior['status']=='COMPLETE':
                require(all(prior.get(key)==item for key,item in value.items()),'EXISTING_COMPLETE_DISPATCH_IDENTITY')
                return
            if recover_existing:
                previous_sha=c.sha(path)
                backup=c.PRIVATE/'dispatch_metadata_recovery'/(unit['name']+'_'+phase+'_'+previous_sha+'.json')
                backup.parent.mkdir(parents=True,exist_ok=True)
                if not backup.exists():
                    backup.write_bytes(path.read_bytes())
                require(c.sha(backup)==previous_sha,'PRESERVED_DISPATCH_METADATA_SHA')
                value.update(dispatch_metadata_recovered=True,prior_dispatch_sha256=previous_sha)
    c.write(path,value)


def write_status(phase,expected,assigned,finished,running,failures,status):
    remaining=sorted({u['name'] for u in assigned}-set(finished)-set(running)-set(failures))
    c.write(c.PUBLIC/('WORKER_STATUS_'+phase+'.json'),dict(status=status,phase=phase,
        execution_plan_sha256=expected,worker_sha256=c.sha(Path(__file__)),
        assigned_units=len(assigned),completed_units=sorted(finished),active_units=sorted(running),
        failed_units=sorted(failures),unstarted_units=remaining,
        source_checkpoint_selection_only=phase=='source',automatic_next_phase_started=False))


def run(path,expected,phase):
    require(platform.system()=='Linux' and sys.version_info[:3]==(3,11,9),'REGISTERED_LINUX_PYTHON_REQUIRED')
    plan,lock,assigned,policy=authenticate_plan(path,expected,phase)
    event_path=c.PRIVATE/('WORKER_EVENTS_'+phase+'.json')
    events=c.read(event_path) if event_path.exists() else []
    with c.process_lock(c.PRIVATE/'WORKER_CONTROLLER_LOCK'):
        refuse_orphans()
        finished={unit['name'] for unit in assigned if completed(unit,phase,plan,lock)}
        for unit in assigned:
            if unit['name'] in finished:
                dispatch_receipt(unit,phase,plan,expected,'COMPLETE',recover_existing=True)
        queue=[unit for unit in assigned if unit['name'] not in finished]
        running,failures={},set()
        last_launch,last_status,no_admission_since,last_telemetry_error=0.,0.,None,0.
        while queue or running:
            require(c.sha(path)==expected,'ACTIVE_EXECUTION_PLAN_CHANGED')
            for name,job in list(running.items()):
                code=job['process'].poll()
                if code is None:
                    continue
                job['log'].close()
                error_type=None
                try:
                    success=code==0 and completed(job['unit'],phase,plan,lock,job['process'].pid,job['card'])
                except Exception as error:
                    success=False
                    error_type=type(error).__name__
                events.append(dict(event='EXIT',unit=name,phase=phase,pid=job['process'].pid,
                    GPU_uuid=job['card']['uuid'],physical_gpu_index=job['card']['index'],
                    returncode=code,receipt_COMPLETE=success,verification_exception=error_type,
                    execution_plan_sha256=expected,unix=time.time()))
                c.write(event_path,events)
                if success:
                    finished.add(name)
                    dispatch_receipt(job['unit'],phase,plan,expected,'COMPLETE',job['card']['model'])
                    print('LINUX_CONFIRM_UNIT_COMPLETE',phase,name,flush=True)
                else:
                    failures.add(name)
                    dispatch_receipt(job['unit'],phase,plan,expected,'FAILED_RETAINED',job['card']['model'])
                    print('LINUX_CONFIRM_UNIT_FAILED_RETAINED',phase,name,flush=True)
                del running[name]
            if failures:
                if not running:
                    break
            elif queue and time.time()-last_launch>=policy['launch_spacing_seconds']:
                try:
                    card=available_card(running,policy)
                except (OSError,subprocess.SubprocessError) as error:
                    card=None
                    if time.time()-last_telemetry_error>=60:
                        events.append(dict(event='RESOURCE_TELEMETRY_UNAVAILABLE',phase=phase,
                            exception_type=type(error).__name__,execution_plan_sha256=expected,unix=time.time()))
                        c.write(event_path,events)
                        last_telemetry_error=time.time()
                if card is None:
                    if not running:
                        if no_admission_since is None:
                            no_admission_since=time.monotonic()
                        if time.monotonic()-no_admission_since>=policy['no_admission_timeout_seconds']:
                            write_status(phase,expected,assigned,finished,running,failures,'RESOURCE_CONSTRAINED')
                            print('LINUX_CONFIRM_RESOURCE_CONSTRAINED',phase,len(queue),flush=True)
                            return
                else:
                    no_admission_since=None
                    refuse_orphans({job['process'].pid for job in running.values()})
                    unit=queue.pop(0)
                    if phase=='source':
                        source_lineage(unit,plan,lock,create=True)
                    mode=MODES[phase]
                    log_path=c.PRIVATE/'logs'/(unit['name']+'_'+phase+'.log')
                    log_path.parent.mkdir(parents=True,exist_ok=True)
                    log=log_path.open('ab',buffering=0)
                    environment=dict(os.environ,CUDA_VISIBLE_DEVICES=card['uuid'],CUDA_DEVICE_ORDER='PCI_BUS_ID',
                        PYTHONPATH=str(c.ROOT),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1',PYTHONUTF8='1')
                    process=subprocess.Popen([sys.executable,'-u','-m',MODULE,'--mode',mode,'--unit-json',json.dumps(unit)],
                        cwd=c.ROOT,env=environment,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                        start_new_session=True,close_fds=True)
                    running[unit['name']]=dict(process=process,unit=unit,card=card,log=log)
                    dispatch_receipt(unit,phase,plan,expected,'STARTED',card['model'])
                    events.append(dict(event='START',phase=phase,unit=unit['name'],pid=process.pid,
                        GPU_uuid=card['uuid'],physical_gpu_index=card['index'],gpu_model=card['model'],
                        available_gpu_MiB=card['free_MiB'],gpu_utilization_percent=card['utilization_percent'],
                        python_executable=sys.executable,execution_plan_sha256=expected,unix=time.time()))
                    c.write(event_path,events)
                    last_launch=time.time()
            if running:
                no_admission_since=None
            if time.time()-last_status>=15:
                write_status(phase,expected,assigned,finished,running,failures,
                    'DRAINING_ACTIVE_AFTER_FAILURE' if failures else 'RUNNING')
                last_status=time.time()
            time.sleep(policy['poll_seconds'])
        if failures:
            write_status(phase,expected,assigned,finished,{},failures,'FAILED_RETAINED_UNSTARTED_PRESERVED')
            raise RuntimeError('REGISTERED_UNITS_FAILED;UNSTARTED_UNITS_RETAINED')
        require(len(finished)==len(assigned),'PHASE_REGISTRY_INCOMPLETE')
        if phase=='source':
            require(sum(c.read(receipt_path(unit,phase))['successful_updates'] for unit in assigned)<=32000,
                'EIGHT_FIT_LOGICAL_UPDATE_CAP')
        hashes={unit['name']:c.sha(receipt_path(unit,phase)) for unit in assigned}
        c.write(c.PUBLIC/('WORKER_PHASE_COMPLETE_'+phase+'.json'),dict(status='COMPLETE',phase=phase,
            execution_plan_sha256=expected,lock_sha256=plan['lock_sha256'],assigned_units=len(assigned),
            completed_units=sorted(finished),receipt_sha256=hashes,automatic_next_phase_started=False))
        write_status(phase,expected,assigned,finished,{},set(),'COMPLETE')
        print('LINUX_CONFIRM_PHASE_COMPLETE',phase,len(finished),flush=True)


def selftest():
    policy=resource_policy({})
    cards=[dict(index=i,uuid='synthetic-'+str(i),model='NVIDIA RTX A6000',free_MiB=9000+i,
        utilization_percent=100-i) for i in range(8)]
    require(gpu_class(cards[0]['model']) and not gpu_class('NVIDIA A100'),'FIXED_A6000_CLASS')
    selected=choose_card(cards,{},policy)
    require(selected['index']==7,'BUSY_SHARED_GPU_ALLOWED')
    require(choose_card(cards,{'one':dict(card=selected)},policy)['index']==6,'ONE_OWN_WORKER_PER_GPU')
    require(choose_card(cards,{str(i):dict(card=cards[i]) for i in range(4)},policy) is None,'GLOBAL_FOUR_WORKER_CAP')
    require(choose_card([dict(cards[0],free_MiB=8191)],{},policy) is None,'EIGHT_GIB_GPU_FREE_REQUIRED')
    for invalid in (dict(maximum_workers=5),dict(minimum_free_gpu_MiB=4096),dict(no_admission_timeout_seconds=1801)):
        try:
            resource_policy(dict(resource_policy=invalid))
        except AssertionError:
            pass
        else:
            raise AssertionError('WEAKENED_RESOURCE_CONTRACT_ACCEPTED')
    print('LINUX_CONFIRM_WORKER_SYNTHETIC_PASS 8_CASES TRAINING_0 TARGET_ARRAY_READS_0',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan')
    parser.add_argument('--plan-sha256')
    parser.add_argument('--phase',choices=tuple(MODES))
    parser.add_argument('--selftest',action='store_true')
    args=parser.parse_args()
    if args.selftest:
        selftest()
        return
    require(args.plan and args.plan_sha256 and args.phase,'EXPLICIT_FROZEN_PLAN_AND_PHASE_REQUIRED')
    run(Path(args.plan),args.plan_sha256,args.phase)


if __name__=='__main__':
    main()

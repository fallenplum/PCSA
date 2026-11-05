"""Complete the fixed remote phases and preserve every finished unit locally."""
from pathlib import Path
import json
import re
import time
from paramiko import SSHException

from . import common as c
from .transport import download_unit, publish_retry


def probe(bridge, phase, assigned):
    source = '''import json,pathlib,psutil
root=pathlib.Path.cwd()
public=root/'results'/STAGE
def read(p): return json.loads(p.read_text()) if p.exists() else None
status=read(public/('WORKER_STATUS_'+PHASE+'.json'))
complete=read(public/('WORKER_PHASE_COMPLETE_'+PHASE+'.json'))
parents=[]; children=[]
for process in psutil.process_iter(['pid','cmdline']):
    try:
        args=process.info['cmdline'] or []
        if process.cwd()!=str(root): continue
        if 'scripts.correspondence_transport_mamba.worker' in args and PHASE in args: parents.append(process.pid)
        if 'scripts.correspondence_transport_mamba.runtime_entry' in args: children.append(process.pid)
    except (psutil.NoSuchProcess,psutil.AccessDenied,FileNotFoundError): continue
folder={'source':'fits','source_replay':'source_replay_receipts','evaluate':'evaluation_receipts'}[PHASE]
ready=[]
for name in NAMES:
    receipt=read(public/folder/(name+'.json'))
    dispatch=read(public/'remote_runtime_receipts'/(name+'_'+PHASE+'.json'))
    if receipt and dispatch and receipt.get('status')==dispatch.get('status')=='COMPLETE': ready.append(name)
print(json.dumps(dict(status=status,completion=complete,parents=parents,children=children,ready=ready)))
'''
    for key, value in dict(STAGE=repr(c.STAGE), PHASE=repr(phase),
                           NAMES=repr([unit['name'] for unit in assigned])).items():
        source = re.sub(r'\b'+key+r'\b', lambda match: value, source)
    return json.loads(bridge.python(source, 120))


def launch(bridge, phase, plan_path):
    relative = plan_path.relative_to(c.ROOT).as_posix()
    source = '''import json,pathlib,subprocess,sys
root=pathlib.Path.cwd()
log=root/'.cache'/STAGE/('controller_'+PHASE+'.log')
log.parent.mkdir(parents=True,exist_ok=True)
with log.open('ab',buffering=0) as out:
    process=subprocess.Popen([sys.executable,'-u','-m','scripts.correspondence_transport_mamba.worker',
      '--plan',PLAN,'--plan-sha256',EXPECTED,'--phase',PHASE],cwd=root,stdin=subprocess.DEVNULL,
      stdout=out,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
print(json.dumps(dict(pid=process.pid,phase=PHASE)))
'''
    for key, value in dict(STAGE=repr(c.STAGE), PHASE=repr(phase), PLAN=repr(relative),
                           EXPECTED=repr(c.sha(plan_path))).items():
        source = re.sub(r'\b'+key+r'\b', lambda match: value, source)
    print('LAUNCHED', bridge.python(source, 60), flush=True)


def run_phase(bridge, phase):
    assigned = [unit for unit in c.units() if phase != 'source' or unit['action'] == 'new_train']
    registry = {unit['name']: unit for unit in assigned}
    plan_path = c.PUBLIC/'WORKER_EXECUTION_PLAN.json'
    verified = {}
    for unit in assigned:
        path = c.PRIVATE/'verified_transfers'/(unit['name']+'_'+phase+'.json')
        if path.exists():
            marker = c.read(path)
            folder = dict(source='fits', source_replay='source_replay_receipts', evaluate='evaluation_receipts')[phase]
            assert marker['unit'] == unit and marker['receipt_sha256'] == c.sha(c.PUBLIC/folder/(unit['name']+'.json'))
            receipt = c.read(c.PUBLIC/folder/(unit['name']+'.json'))
            if phase == 'source':
                for filename, key in (('selected.pt','selected_checkpoint_sha256'),
                    ('last.pt','resume_checkpoint_sha256'), ('history.json','history_sha256'),
                    ('source_validation.npz','validation_archive_sha256')):
                    assert c.sha(c.PRIVATE/'fits'/unit['name']/filename) == receipt[key]
            elif phase == 'evaluate':
                for role in ('source', 'target'):
                    assert c.sha(c.PRIVATE/'evaluations'/unit['name']/(role+'.npz')) == receipt['outputs'][role]['archive_sha256']
            else:
                assert c.sha(c.PRIVATE/'evaluations'/unit['name']/'source.npz') == receipt['source_archive_sha256']
                if receipt['linux_replay_available']:
                    assert c.sha(c.PRIVATE/'source_replays'/unit['name']/'source.npz') == receipt['linux_source_archive_sha256']
            verified[unit['name']] = True
    consecutive_network_failures = 0
    while True:
        try:
            snapshot = probe(bridge, phase, assigned)
            c.write(c.PRIVATE/('LATEST_PROBE_'+phase+'.json'), snapshot)
            if snapshot['status']:
                c.write(c.PUBLIC/('WORKER_STATUS_'+phase+'.json'), snapshot['status'])
            newly_downloaded = False
            for name in snapshot['ready']:
                assert name in registry
                if name in verified:
                    continue
                download_unit(bridge, registry[name], phase)
                verified[name] = True
                print('LOCAL_UNIT_VERIFIED', phase, name, flush=True)
                newly_downloaded = True
            if newly_downloaded:
                publish_retry('Preserve registered '+phase+' completions')
            status = (snapshot['status'] or {}).get('status')
            if status in ('RESOURCE_CONSTRAINED', 'FAILED_RETAINED_UNSTARTED_PRESERVED'):
                for name in registry:
                    try:
                        bridge.download('.cache/'+c.STAGE+'/logs/'+name+'_'+phase+'.log',
                            c.PRIVATE/'logs'/(name+'_'+phase+'.log'))
                    except FileNotFoundError:
                        pass
                raise RuntimeError('REMOTE_PHASE_'+status)
            if snapshot['completion']:
                complete = snapshot['completion']
                assert complete['status'] == 'COMPLETE' and complete['assigned_units'] == len(assigned)
                assert complete['execution_plan_sha256'] == c.sha(plan_path)
                assert set(complete['completed_units']) == set(registry)
                if snapshot['parents'] or snapshot['children']:
                    time.sleep(5)
                    continue
                assert set(verified) == set(registry)
                c.write(c.PUBLIC/('WORKER_PHASE_COMPLETE_'+phase+'.json'), complete)
                bridge.download('.cache/'+c.STAGE+'/WORKER_EVENTS_'+phase+'.json',
                    c.PRIVATE/('WORKER_EVENTS_'+phase+'.json'))
                return
            if not snapshot['parents'] and not snapshot['children']:
                launch(bridge, phase, plan_path)
            c.write(c.PUBLIC/'RUN_STATUS.json', dict(status='RUNNING', phase=phase,
                completed_units=len(verified), assigned_units=len(assigned),
                previous_scientific_results_preserved=True))
            consecutive_network_failures = 0
        except (EOFError, OSError, SSHException) as error:
            consecutive_network_failures += 1
            c.write(c.PRIVATE/'NETWORK_RECOVERY.json', dict(
                consecutive_failures=consecutive_network_failures, exception_type=type(error).__name__))
            if consecutive_network_failures >= 10:
                raise
            time.sleep(10)
            bridge.reconnect()
        time.sleep(15)


def upload_public(bridge, path):
    bridge.upload(path, path.relative_to(c.ROOT).as_posix())


def seal_sources(bridge):
    receipts = {unit['name']: c.PUBLIC/'fits'/(unit['name']+'.json')
        for unit in c.units() if unit['action'] == 'new_train'}
    assert len(receipts) == 24
    total = sum(c.read(path)['successful_updates'] for path in receipts.values())
    assert total <= 96000
    path = c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'
    value = dict(status='ALL_24_NEW_SOURCE_SELECTIONS_SEALED',
        lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        new_fit_receipt_sha256={name:c.sha(path) for name,path in receipts.items()},
        new_successful_updates=total, no_new_target_evaluation_before_source_seal=True)
    if path.exists():
        assert c.read(path) == value
    else:
        c.write(path, value)
    c.verify_source_seal()
    upload_public(bridge, path)


def seal_analysis(bridge):
    ready_path = c.REPORT/'ANALYSIS_IMPLEMENTATION_READY.json'
    deadline=time.monotonic()+3600
    while not (ready_path.exists() and c.read(ready_path)['status']=='PASS'):
        if time.monotonic()>deadline:raise RuntimeError('ANALYSIS_IMPLEMENTATION_NOT_READY_WITHIN_BOUND')
        time.sleep(5)
    paths = [c.ROOT/'scripts/correspondence_transport_mamba'/name for name in ('evaluate.py', 'report.py','diagnostic.py')]
    paths += list((c.ROOT/'tests').glob('test_correspondence_transport_mamba*evaluation*.py'))
    for path in paths:
        upload_public(bridge, path)
    lock_path = c.REPORT/'ANALYSIS_EXECUTION_LOCK.json'
    value = dict(status='FROZEN_BEFORE_NEW_TARGET',
        source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),
        new_experiment_lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        code_sha256={path.relative_to(c.ROOT).as_posix():c.sha(path) for path in paths},
        ready_receipt_sha256=c.sha(ready_path), target_used_to_choose_analysis=False)
    if lock_path.exists():
        assert c.read(lock_path) == value
    else:
        c.write(lock_path, value)
    upload_public(bridge, ready_path)
    upload_public(bridge, lock_path)
    publish_retry('Seal all eight shared-query source selections and evaluation code')


def run(bridge):
    c.verify_lock()
    for relative in c.verify_lock()['code_sha256']:
        upload_public(bridge, c.ROOT/relative)
    for path in (c.REPORT/'EXPERIMENT_LOCK.json', c.PUBLIC/'WORKER_EXECUTION_PLAN.json',
                 c.PUBLIC/'P0_ACCEPTANCE.json', c.PUBLIC/'REUSE_AUTHENTICATION.json'):
        upload_public(bridge, path)
    publish_retry('Freeze eight fixed shared-query training trajectories')
    run_phase(bridge, 'source')
    seal_sources(bridge)
    seal_analysis(bridge)
    run_phase(bridge, 'source_replay')
    from .evaluate import seal_source_replays
    seal_source_replays()
    upload_public(bridge,c.PUBLIC/'SOURCE_CORRESPONDENCE_DIAGNOSTICS_SEALED.json')
    upload_public(bridge, c.PUBLIC/'SOURCE_REPLAYS_SEALED.json')
    publish_retry('Seal all thirty-two source prediction replays')
    run_phase(bridge, 'evaluate')
    from .report import generate
    generate()
    c.write(c.PUBLIC/'RUN_STATUS.json', dict(status='COMPLETE_VERIFIED',
        new_training_completed=24, reused_units=16, evaluation_units=40,
        automatic_additional_training_started=False))
    publish_retry('Complete PM16 Flow versus Query results and bounded research decision')
    print('CORRESPONDENCE_TRANSPORT_24_NEW_16_REUSED_40_EVALUATED_DELIVERED', flush=True)

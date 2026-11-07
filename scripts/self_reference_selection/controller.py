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
        if (('scripts.self_reference_selection.worker' in args) or (any(a.endswith('worker_entry.py') for a in args))) and PHASE in args: parents.append(process.pid)
        if 'scripts.self_reference_selection.runtime_entry' in args: children.append(process.pid)
    except (psutil.NoSuchProcess,psutil.AccessDenied,FileNotFoundError): continue
folder={'source':'fits','source_diagnostic':'source_diagnostic_receipts','evaluate':'evaluation_receipts'}[PHASE]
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
    source = '''import json,pathlib,subprocess,sys,os
root=pathlib.Path.cwd()
log=root/'.cache'/STAGE/('controller_'+PHASE+'.log')
log.parent.mkdir(parents=True,exist_ok=True)
with log.open('ab',buffering=0) as out:
    environment=dict(os.environ,PYTHONPATH=str(root),PYTHONUNBUFFERED='1',PYTHONUTF8='1')
    process=subprocess.Popen([sys.executable,'-u',str(root/'scripts/self_reference_selection/worker_entry.py'),'--plan',PLAN,'--plan-sha256',EXPECTED,'--phase',PHASE],cwd=root,env=environment,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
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
            folder = dict(source='fits', source_diagnostic='source_diagnostic_receipts', evaluate='evaluation_receipts')[phase]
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
    assert len(receipts) == 72
    total = sum(c.read(path)['successful_updates'] for path in receipts.values())
    assert total <= 288000
    path = c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'
    value = dict(status='ALL_72_SOURCE_SELECTIONS_SEALED',
        lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
        fit_receipt_sha256={name:c.sha(path) for name,path in receipts.items()},
        new_successful_updates=total, no_new_target_evaluation_before_source_seal=True)
    if path.exists():
        assert c.read(path) == value
    else:
        c.write(path, value)
    c.verify_source_seal()
    c.write(c.PUBLIC/'SOURCE_SELECTIONS_COMPLETE.json',value)
    upload_public(bridge, path)


def run(bridge):
    lock = c.verify_lock()
    for relative in lock['code_sha256']:
        upload_public(bridge, c.ROOT / relative)
    for path in (c.REPORT / 'EXPERIMENT_LOCK.json',
                 c.PUBLIC / 'WORKER_EXECUTION_PLAN.json',
                 c.PUBLIC / 'P0_ACCEPTANCE.json'):
        upload_public(bridge, path)
    publish_retry('Freeze seventy-two self-reference selection runs and eight original PM16 controls')
    run_phase(bridge, 'source')
    seal_sources(bridge)
    publish_retry('Seal all seventy-two source-selected self-reference models')
    run_phase(bridge, 'source_diagnostic')
    from .diagnostic import seal
    seal()
    for name in ('SOURCE_MECHANISM_DIAGNOSTICS_SEALED.json',
                 'SELECTION_MECHANISM_DIAGNOSTICS.json'):
        upload_public(bridge, c.PUBLIC / name)
    publish_retry('Seal all eighty source-only selection-kernel diagnostics before target evaluation')
    run_phase(bridge, 'evaluate')
    for fold in c.FOLDS:
        for suffix in ('.npz','.json'):
            relative='.cache/'+c.STAGE+'/views/'+fold+'/test'+suffix
            bridge.download(relative,c.ROOT/relative)
    from .report import generate
    generate()
    from .independent_review import run as independent_review
    independent_review()
    c.write(c.PUBLIC / 'RUN_STATUS.json', dict(
        status='COMPLETE_VERIFIED',
        new_training_completed=72,
        reused_units=8,
        evaluation_units=80,
        automatic_additional_training_started=False,
    ))
    publish_retry('Complete self-reference selection factorial and matched normalization and fusion controls')
    print('SR_72_NEW_8_REUSED_80_EVALUATED_DELIVERED', flush=True)

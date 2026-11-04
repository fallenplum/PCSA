"""Bounded local scheduler, source seal, and one unified factorial evaluation."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

from . import common as c


def receipt_path(unit, mode):
    directory='fits' if mode=='train' else 'evaluation_receipts'
    return c.PUBLIC/directory/(unit['name']+'.json')


def publish(message):
    """Publish only the stage allowlist after each completed formal unit."""
    from .publication import publish as publish_stage
    try:
        publish_stage(message)
    except Exception as error:
        # A network/authentication failure preserves the complete local unit.
        # Keep its details private because transport errors can contain paths.
        path=c.PRIVATE/'publication_incidents.json'
        incidents=c.read(path) if path.exists() else []
        incidents.append(dict(unix=time.time(),message=message,
            exception_type=type(error).__name__,detail=str(error)))
        c.write(path,incidents)
        c.write(c.PUBLIC/'PUBLICATION_STATUS.json',dict(status='LOCAL_PRESERVED_PUSH_PENDING',
            incidents=len(incidents),last_exception_type=type(error).__name__))
        print('PUBLICATION_PENDING',type(error).__name__,flush=True)


def check_old_workers(events, queue):
    names={unit['name'] for unit in queue}
    for event in events:
        if event['event']!='START' or event['unit'] not in names:
            continue
        try:
            command=' '.join(psutil.Process(event['pid']).cmdline())
        except psutil.NoSuchProcess:
            continue
        if 'scripts.common_flow_state_encoder_factorial.' in command and event['unit'] in command:
            raise RuntimeError('LIVE_PREVIOUS_WORKER_REFUSE_DUPLICATE:'+event['unit'])


def resources_ready(active, maximum_workers):
    if active>=maximum_workers:
        return None
    if psutil.virtual_memory().available<3*2**30:
        return None
    if shutil.disk_usage(c.PRIVATE).free<4*2**30 or shutil.disk_usage(c.ROOT).free<1*2**30:
        return None
    output=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
        '--format=csv,noheader,nounits'],text=True)
    cards=[tuple(int(item.strip()) for item in line.split(',')) for line in output.splitlines()]
    # This run is explicitly assigned to the local 4060, device zero.
    card=next(row for row in cards if row[0]==0)
    return card if card[1]>=2048 and (active==0 or card[2]<90) else None


def schedule(units, mode):
    assert mode in ('train','evaluate')
    queue=[unit for unit in units if not receipt_path(unit,mode).exists()]
    eventpath=c.PRIVATE/('SCHEDULER_EVENTS_'+mode+'.json')
    events=c.read(eventpath) if eventpath.exists() else []
    check_old_workers(events,queue)
    policy=c.read(c.PUBLIC/'P0_ACCEPTANCE.json')['resource_policy']
    maximum=policy['maximum_workers']
    running={}
    failures=[]
    last=0
    last_launch=0
    while queue or running:
        for name, job in list(running.items()):
            code=job['process'].poll()
            if code is None:
                continue
            job['log'].close()
            success=code==0 and receipt_path(job['unit'],mode).exists()
            events.append(dict(event='EXIT',unit=name,returncode=code,gpu=0,unix=time.time()))
            del running[name]
            c.write(eventpath,events)
            if success:
                publish('Complete '+mode+' '+name)
            else:
                failures.append(name)
        # Preserve other running trajectories if one worker fails. Unstarted
        # units stay queued until the implementation issue is resolved.
        if failures and not running:
            break
        if queue and not failures and time.time()-last_launch>=policy['launch_spacing_seconds']:
            card=resources_ready(len(running),maximum)
            if card is not None:
                unit=queue.pop(0)
                path=c.PRIVATE/'logs'/(unit['name']+'_'+mode+'.log')
                path.parent.mkdir(parents=True,exist_ok=True)
                log=path.open('ab',buffering=0)
                environment=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONPATH=str(c.ROOT),
                    OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1',
                    PYTHONUTF8='1')
                process=subprocess.Popen([sys.executable,'-u','-m',
                    'scripts.common_flow_state_encoder_factorial.'+mode,json.dumps(unit)],
                    cwd=c.ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                last_launch=time.time()
                running[unit['name']]=dict(process=process,log=log,unit=unit)
                events.append(dict(event='START',unit=unit['name'],pid=process.pid,gpu=0,
                    free_MiB=card[1],utilization_percent=card[2],unix=time.time()))
                c.write(eventpath,events)
        if time.time()-last>=15:
            c.write(c.PUBLIC/'RUN_STATUS.json',dict(status=mode.upper(),
                active=[dict(unit=name,gpu=0) for name in running],queued=len(queue),failed=failures,
                phase_completed_receipts=sum(receipt_path(unit,mode).exists() for unit in units),
                unix=time.time()))
            last=time.time()
        time.sleep(2)
    if failures:
        raise RuntimeError('FORMAL_WORKERS_FAILED:'+','.join(failures))


def main():
    c.verify_lock()
    units=c.units()
    new=[unit for unit in units if unit['action']=='new_train']
    assert len(new)==24 and len(units)==32
    sealed=c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'
    if not sealed.exists():
        schedule(new,'train')
    receipts={unit['name']:c.read(receipt_path(unit,'train')) for unit in new}
    assert sum(row['successful_updates'] for row in receipts.values())<=96000
    for unit in new:
        receipt=receipts[unit['name']]
        assert receipt['status']=='COMPLETE' and receipt['unit']==unit
        assert c.sha(c.PRIVATE/'fits'/unit['name']/'selected.pt')==receipt['selected_checkpoint_sha256']
    if not sealed.exists():
        assert not list((c.PUBLIC/'evaluation_receipts').glob('*.json'))
        c.write(sealed,dict(status='ALL_24_NEW_SOURCE_SELECTIONS_SEALED',
            lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
            new_fit_receipt_sha256={name:c.sha(receipt_path(unit,'train')) for name,unit in
                ((unit['name'],unit) for unit in new)},
            reuse_authentication_sha256=c.sha(c.PUBLIC/'REUSE_AUTHENTICATION.json'),
            input_authentication_sha256=c.sha(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json'),
            all_units=units,source_checkpoint_selection_only=True,new_target_evaluations_at_seal=0))
        publish('Seal all 24 common-flow source selections')
    c.verify_source_seal()
    schedule(units,'evaluate')
    from .report import generate
    generate(units)
    c.write(c.PUBLIC/'RUN_STATUS.json',dict(status='COMPLETE_VERIFIED',active=[],queued=0,failed=[],
        completed_new_source_fits=24,completed_core_evaluations=32,reused_units=8,unix=time.time()))
    publish('Complete common-flow state-encoder factorial research report')
    print('COMMON_FLOW_FACTORIAL_COMPLETE_VERIFIED',flush=True)


if __name__=='__main__':
    try:
        with c.process_lock(c.PRIVATE/'DRIVER_LOCK'):
            main()
    except BaseException as error:
        c.write(c.PUBLIC/'PIPELINE_FAILURE.json',dict(status='FAILED_RETAINED',
            exception_type=type(error).__name__,no_automatic_new_hypotheses=True))
        raise

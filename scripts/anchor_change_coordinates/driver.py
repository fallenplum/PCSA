"""16 mandatory source fits, finite diagnostics, seal, then 32 evaluations."""
import json,os,shutil,subprocess,sys,time
from pathlib import Path
from . import common as c


def receipt_path(unit,mode):
    if mode in ('train','evaluate'):
        return c.PUBLIC/('fits' if mode=='train' else 'evaluation_receipts')/(unit['name']+'.json')
    role='source' if mode=='diagnose_source' else 'heldout'
    return c.PUBLIC/'diagnostic_receipts'/(unit['name']+'_'+role+'.json')


def schedule(units,mode):
    assert mode in ('train','evaluate','diagnose_source','diagnose_heldout')
    queue=[unit for unit in units if not receipt_path(unit,mode).exists()]
    eventpath=c.PRIVATE/('SCHEDULER_EVENTS_'+mode+'.json')
    events=c.read(eventpath) if eventpath.exists() else []
    for event in events:
        if event['event']!='START' or not any(unit['name']==event['unit'] for unit in queue):continue
        process=Path('/proc')/str(event['pid'])
        try:
            command=(process/'cmdline').read_bytes().decode(errors='replace')
            if 'scripts.anchor_change_coordinates.' in command and event['unit'] in command:
                raise RuntimeError('LIVE_PREVIOUS_WORKER_REFUSE_DUPLICATE:'+event['unit'])
        except FileNotFoundError:pass
    running={};failed=[];last=0
    while queue or running:
        for name,job in list(running.items()):
            code=job['process'].poll()
            if code is not None:
                job['log'].close()
                if code or not receipt_path(job['unit'],mode).exists():failed.append(name)
                events.append(dict(event='EXIT',unit=name,returncode=code,gpu=job['gpu'],unix=time.time()))
                del running[name]
        if queue and len(running)<8 and shutil.disk_usage(c.PRIVATE).free>=8*2**30:
            output=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
                                            '--format=csv,noheader,nounits'],text=True)
            gpus=[tuple(int(value.strip()) for value in line.split(',')) for line in output.splitlines()]
            own=lambda gpu:sum(job['gpu']==gpu for job in running.values())
            available=[gpu for gpu in gpus if gpu[1]>=4096 and own(gpu[0])<2]
            # Prefer capacity on lightly loaded devices before heavily shared
            # devices. This is a resource rule, not a scientific model choice.
            available.sort(key=lambda gpu:(gpu[2]+35*own(gpu[0]),own(gpu[0]),-gpu[1]))
            if available:
                gpu,free,util=available[0];unit=queue.pop(0)
                path=c.PRIVATE/'logs'/(unit['name']+'_'+mode+'.log')
                path.parent.mkdir(parents=True,exist_ok=True);log=path.open('ab',buffering=0)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONPATH=str(c.ROOT),
                         OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1')
                module='scripts.anchor_change_coordinates.'+('diagnostics' if mode.startswith('diagnose_') else mode)
                argument=unit if not mode.startswith('diagnose_') else dict(unit=unit,
                    role='source' if mode=='diagnose_source' else 'heldout')
                process=subprocess.Popen([sys.executable,'-u','-m',module,json.dumps(argument)],
                    cwd=c.ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                running[unit['name']]=dict(process=process,gpu=gpu,log=log,unit=unit)
                events.append(dict(event='START',unit=unit['name'],pid=process.pid,gpu=gpu,
                    free_MiB=free,utilization_percent=util,unix=time.time()))
        if time.time()-last>=15:
            c.write(eventpath,events)
            c.write(c.PUBLIC/'RUN_STATUS.json',dict(status=mode.upper(),
                active=[dict(unit=name,gpu=job['gpu']) for name,job in running.items()],
                queued=len(queue),failed=failed,phase_completed_receipts=sum(
                    receipt_path(unit,mode).exists() for unit in units),unix=time.time()))
            last=time.time()
        time.sleep(2)
    c.write(eventpath,events)
    if failed:raise RuntimeError('FORMAL_WORKERS_FAILED:'+','.join(failed))


def main():
    c.verify_lock();units=c.units()
    new=[unit for unit in units if unit['action']=='new_train']
    old=[unit for unit in units if unit['action']=='reuse']
    assert len(new)==len(old)==16 and len(units)==32
    pre=c.PUBLIC/'SOURCE_COORDINATE_PRE.json'
    if not pre.exists():
        assert not list((c.PUBLIC/'fits').glob('*.json')), 'PRE_DIAGNOSTIC_MISSING_AFTER_FITS'
        schedule(old,'diagnose_source')
        records=[c.read(receipt_path(unit,'diagnose_source')) for unit in old]
        c.write(pre,dict(status='COMPLETED_BEFORE_NEW_SOURCE_TRAINING',
            lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
            rows=[row for receipt in records for row in receipt['rows']],
            unavailable=[unit['unit']['name'] for unit in records if unit['status']!='COMPLETE'],
            forward_microbatches=sum(record['forward_microbatches'] for record in records),
            optimizer_updates=0,optional_gradient_summary_performed=False))
    sealed=c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'
    if not sealed.exists():schedule(new,'train')
    receipts={unit['name']:c.read(c.PUBLIC/'fits'/(unit['name']+'.json')) for unit in new}
    assert sum(row['successful_updates'] for row in receipts.values())<=64000
    for unit in new:
        receipt=receipts[unit['name']]
        assert receipt['status']=='COMPLETE' and receipt['unit']==unit
        assert c.sha(c.PRIVATE/'fits'/unit['name']/'selected.pt')==receipt['selected_checkpoint_sha256']
    schedule(units,'diagnose_source')
    if not sealed.exists():
        assert not list((c.PUBLIC/'evaluation_receipts').glob('*.json'))
        c.write(sealed,dict(status='ALL_16_NEW_SOURCE_SELECTIONS_SEALED',
            lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
            new_fit_receipt_sha256={name:c.sha(c.PUBLIC/'fits'/(name+'.json')) for name in receipts},
            reuse_authentication_sha256=c.sha(c.PUBLIC/'REUSE_AUTHENTICATION.json'),
            input_authentication_sha256=c.sha(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json'),
            all_units=units,source_checkpoint_selection_only=True,new_target_evaluations_at_seal=0))
    c.verify_source_seal()
    schedule(units,'evaluate')
    schedule(units,'diagnose_heldout')
    from .diagnostics import consolidate
    consolidate()
    from .report import generate
    generate(units)
    c.write(c.PUBLIC/'RUN_STATUS.json',dict(status='COMPLETE_VERIFIED',active=[],queued=0,failed=[],
        completed_new_source_fits=16,completed_core_evaluations=32,reused_units=16,unix=time.time()))
    print('ANCHOR_CHANGE_COORDINATES_COMPLETE_VERIFIED',flush=True)


if __name__=='__main__':
    try:
        with c.process_lock(c.PRIVATE/'DRIVER_LOCK'):main()
    except BaseException as error:
        c.write(c.PUBLIC/'PIPELINE_FAILURE.json',dict(status='FAILED_RETAINED',
            exception_type=type(error).__name__,no_automatic_new_hypotheses=True))
        raise

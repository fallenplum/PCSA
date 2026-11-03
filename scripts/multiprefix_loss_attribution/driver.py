"""Twenty-four registered source fits, a new source seal, then 40 evaluations."""
import json,os,shutil,subprocess,sys,time
from . import common as c

def schedule(units,mode):
    folder='fits' if mode=='train' else 'evaluation_receipts'
    queue=[u for u in units if not (c.PUBLIC/folder/(u['name']+'.json')).exists()]
    eventpath=c.PRIVATE/('SCHEDULER_EVENTS_'+mode+'.json')
    events=c.read(eventpath) if eventpath.exists() else []
    for event in events:
        if event['event']!='START' or not any(u['name']==event['unit'] for u in queue):continue
        proc=__import__('pathlib').Path('/proc')/str(event['pid'])
        if proc.exists():
            try:
                command=(proc/'cmdline').read_bytes().decode(errors='replace')
                if 'scripts.multiprefix_loss_attribution.' in command and event['unit'] in command:raise RuntimeError('LIVE_PREVIOUS_WORKER_REFUSE_DUPLICATE:'+event['unit'])
            except FileNotFoundError:pass
    running={};failed=[];last=0
    while queue or running:
        for name,x in list(running.items()):
            code=x['process'].poll()
            if code is not None:
                x['log'].close()
                if code or not (c.PUBLIC/folder/(name+'.json')).exists():failed.append(name)
                events.append(dict(event='EXIT',unit=name,returncode=code,gpu=x['gpu'],unix=time.time()))
                del running[name]
        if queue and len(running)<8 and shutil.disk_usage(c.PRIVATE).free>=8*2**30:
            out=subprocess.run(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
            gpus=[tuple(int(x.strip()) for x in s.split(',')) for s in out.stdout.splitlines()]
            available=[x for x in gpus if x[1]>=4096 and sum(y['gpu']==x[0] for y in running.values())<2]
            # Spread our workers before stacking them on a shared device.
            available.sort(key=lambda x:(sum(y['gpu']==x[0] for y in running.values()),x[2],-x[1]))
            if available:
                gpu,free,util=available[0];u=queue.pop(0)
                p=c.PRIVATE/'logs'/(u['name']+'_'+mode+'.log');p.parent.mkdir(parents=True,exist_ok=True);log=p.open('ab',buffering=0)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONPATH=str(c.ROOT),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1')
                module='scripts.multiprefix_loss_attribution.'+('train' if mode=='train' else 'evaluate')
                proc=subprocess.Popen([sys.executable,'-u','-m',module,json.dumps(u)],cwd=c.ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                running[u['name']]=dict(process=proc,gpu=gpu,log=log)
                events.append(dict(event='START',unit=u['name'],pid=proc.pid,gpu=gpu,free_MiB=free,utilization_percent=util,unix=time.time()))
        if time.time()-last>=15:
            c.write(eventpath,events)
            c.write(c.PUBLIC/'RUN_STATUS.json',dict(status='SOURCE_TRAINING' if mode=='train' else 'SEALED_EVALUATION',active=[dict(unit=k,gpu=v['gpu']) for k,v in running.items()],queued=len(queue),failed=failed,complete_receipts=len(list((c.PUBLIC/folder).glob('*.json'))),unix=time.time()))
            last=time.time()
        time.sleep(2)
    c.write(eventpath,events)
    if failed:raise RuntimeError('FORMAL_WORKERS_FAILED:'+','.join(failed))

def main():
    c.verify_lock();units=c.units();new=[u for u in units if u['action']=='new_train']
    assert len(new)==24 and len(units)==40
    sealed=c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'
    if not sealed.exists():schedule(new,'train')
    receipts={u['name']:c.read(c.PUBLIC/'fits'/(u['name']+'.json')) for u in new}
    assert sum(x['successful_updates'] for x in receipts.values())<=96000
    for unit in new:
        receipt=receipts[unit['name']]
        assert receipt['status']=='COMPLETE' and receipt['unit']==unit
        assert c.sha(c.PRIVATE/'fits'/unit['name']/'selected.pt')==receipt['selected_checkpoint_sha256']
    if not sealed.exists():
        assert not list((c.PUBLIC/'evaluation_receipts').glob('*.json'))
        c.write(sealed,dict(status='ALL_24_NEW_SOURCE_SELECTIONS_SEALED',lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),new_fit_receipt_sha256={n:c.sha(c.PUBLIC/'fits'/(n+'.json')) for n in receipts},reuse_authentication_sha256=c.sha(c.PUBLIC/'REUSE_AUTHENTICATION.json'),input_authentication_sha256=c.sha(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json'),all_units=units,source_checkpoint_selection_only=True,new_target_evaluations_at_seal=0))
    else:
        proof=c.read(sealed);assert proof['lock_sha256']==c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
        for name,digest in proof['new_fit_receipt_sha256'].items():assert c.sha(c.PUBLIC/'fits'/(name+'.json'))==digest
    schedule(units,'evaluate')
    from .report import generate
    generate(units)
    c.write(c.PRIVATE/'LAST_SCHEDULER_TELEMETRY.json',c.read(c.PUBLIC/'RUN_STATUS.json'))
    c.write(c.PUBLIC/'RUN_STATUS.json',dict(status='COMPLETE_VERIFIED',active=[],queued=0,failed=[],
        completed_new_source_fits=24,completed_core_evaluations=40,reused_units=16,unix=time.time()))

if __name__=='__main__':
    try:
        with c.process_lock(c.PRIVATE/'DRIVER_LOCK'):main()
    except BaseException as e:
        c.write(c.PUBLIC/'PIPELINE_FAILURE.json',dict(status='FAILED_RETAINED',exception_type=type(e).__name__,no_automatic_new_hypotheses=True))
        raise

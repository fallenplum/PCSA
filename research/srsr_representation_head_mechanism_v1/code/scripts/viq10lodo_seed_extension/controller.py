import argparse,json,math,os,shutil,subprocess,sys,time
import psutil
from . import common as c
def gpu_rows():
    out=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    return [dict(zip(('index','free_mib','utilization'),map(int,row.split(',')))) for row in out.strip().splitlines()]
def snapshot():
    rows=[]
    for u in c.units():
        path=c.PUBLIC/'fits'/(u['name']+'.json');progress=c.PUBLIC/'progress'/(u['name']+'.json')
        status='SOURCE_COMPLETE' if path.exists() else 'SOURCE_TRAINING' if progress.exists() else 'PENDING'
        rows.append(dict(name=u['name'],arm=u['arm'],fold=u['fold'],seed=u['seed'],status=status))
    return dict(unix=time.time(),units=rows,new_source_complete=sum(r['status']=='SOURCE_COMPLETE' for r in rows),
                evaluation_complete=len(list((c.PUBLIC/'evaluation_receipts').glob('*.json'))),gpu=gpu_rows(),
                memory_available=psutil.virtual_memory().available,disk_free=shutil.disk_usage(c.ROOT).free,
                controller_state=c.read(c.PRIVATE/'CONTROLLER_STATE.json') if (c.PRIVATE/'CONTROLLER_STATE.json').exists() else {})
def seal():
    c.verify_lock(); fits={}
    for u in c.units():
        p=c.PUBLIC/'fits'/(u['name']+'.json'); row=c.read(p)
        allowed=set(c.read(c.REPORT/'EXPERIMENT_LOCK.json').get('execution_lock_history',[]))|{c.sha(c.REPORT/'EXPERIMENT_LOCK.json')}
        assert row['status']=='COMPLETE' and row['lock_sha256'] in allowed
        assert c.sha(c.PRIVATE/'fits'/u['name']/'selected.pt')==row['selected_checkpoint_sha256']
        fits[u['name']]=c.sha(p)
    assert len(fits)==160
    c.write(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json',dict(status='ALL_160_NEW_SOURCE_SELECTIONS_SEALED',
      lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),fit_receipt_sha256=fits,
      target_labels_used_for_selection=False,sealed_unix=time.time()))
def schedule(phase):
    active={};handles={};failed=set();events=[]; todo=c.units();directory='fits' if phase=='source' else 'evaluation_receipts'
    while True:
        for name,(proc,u,gpu) in list(active.items()):
            code=proc.poll()
            if code is None: continue
            handles.pop(name).close(); active.pop(name)
            event=dict(event='FINISH',name=name,phase=phase,gpu=gpu,returncode=code,unix=time.time());events.append(event)
            c.write(c.PRIVATE/('WORKER_EVENTS_'+phase+'.json'),events)
            if code: failed.add(name)
        pending=[u for u in todo if not (c.PUBLIC/directory/(u['name']+'.json')).exists() and u['name'] not in active and u['name'] not in failed]
        if not pending and not active:
            if failed: raise RuntimeError('FAILED_UNITS_RETAINED_FOR_REPAIR')
            return
        used={v[2] for v in active.values()}
        devices=sorted(gpu_rows(),key=lambda r:(r['utilization'],-r['free_mib'],r['index']))
        for dev in devices:
            if not pending or len(active)>=6: break
            if dev['index'] in used or dev['index'] not in {0,1,2,4,5,6} or dev['free_mib']<8192 or dev['utilization']>20: continue
            if psutil.virtual_memory().available<8*2**30 or shutil.disk_usage(c.ROOT).free<1*2**30: break
            u=pending.pop(0); name=u['name']; log=c.PRIVATE/'logs'/(name+'_'+phase+'.log');log.parent.mkdir(parents=True,exist_ok=True)
            h=log.open('a',encoding='utf-8')
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(dev['index']),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONUNBUFFERED='1')
            proc=subprocess.Popen([sys.executable,'-m','scripts.viq10lodo_seed_extension.run_unit','--name',name,'--phase',phase],cwd=c.ROOT,env=env,stdout=h,stderr=subprocess.STDOUT)
            active[name]=(proc,u,dev['index']);handles[name]=h;used.add(dev['index'])
            events.append(dict(event='START',name=name,phase=phase,gpu=dev['index'],pid=proc.pid,unix=time.time()))
            c.write(c.PRIVATE/('WORKER_EVENTS_'+phase+'.json'),events)
        c.write(c.PRIVATE/'CONTROLLER_STATE.json',dict(status='RUNNING_'+phase.upper(),active=[dict(name=n,pid=v[0].pid,gpu=v[2]) for n,v in active.items()],pending=len(pending),failed=sorted(failed),unix=time.time()))
        time.sleep(20)
def main():
    with c.process_lock(c.PRIVATE/'CONTROLLER_LOCK'):
        c.verify_lock(); schedule('source'); seal()
        c.write(c.PRIVATE/'CONTROLLER_STATE.json',dict(status='SOURCE_SEALED_WAITING_TARGET',unix=time.time()))
        while not (c.PRIVATE/'TARGET_DATA_READY.json').exists(): time.sleep(30)
        c.verify_source_seal(); schedule('evaluate')
        c.write(c.PRIVATE/'CONTROLLER_STATE.json',dict(status='ALL_160_EVALUATIONS_COMPLETE',unix=time.time()))
if __name__=='__main__': main()







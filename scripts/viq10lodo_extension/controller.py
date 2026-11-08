"""Share eight GPUs with the existing queue and seal all 180 model selections."""
import math,os,shutil,subprocess,sys,time
import psutil
from . import common as c
from scripts.viq10lodo.controller import gpu_rows

def old_state():
    p=c.base.PRIVATE/'CONTROLLER_STATE.json';return c.read(p) if p.exists() else {}

def old_reservations():
    result=[]
    for row in old_state().get('active',[]):
        try:
            proc=psutil.Process(row['pid']);cmd=proc.cmdline()
            if proc.is_running() and proc.status()!=psutil.STATUS_ZOMBIE and 'scripts.viq10lodo.run_unit' in cmd:result.append(row)
        except psutil.NoSuchProcess:pass
    return result

def required_gpu_mib(unit,phase):
    if phase=='evaluate':return 4096
    p=c.PUBLIC/'finite_acceptance'/(unit['arm'].replace('-','_')+'__outer_HUST__seed_3407.json')
    r=c.read(p);return max(4096,math.ceil(r['cuda_peak_allocated_bytes']/2**20*1.35)+2048)

def schedule(phase):
    active={};handles={};failed=set();events=[];kind='fits' if phase=='source' else 'evaluation_receipts'
    while True:
        for name,(process,unit,gpu) in list(active.items()):
            code=process.poll()
            if code is None:continue
            handles.pop(name).close();active.pop(name);events.append(dict(event='FINISH',name=name,phase=phase,gpu=gpu,returncode=code,unix=time.time()))
            if code:failed.add(name)
            c.write(c.PRIVATE/('WORKER_EVENTS_'+phase+'.json'),events)
        pending=[u for u in c.units() if not (c.PUBLIC/kind/(u['name']+'.json')).exists() and u['name'] not in active and u['name'] not in failed]
        if not pending and not active:
            if failed:raise RuntimeError('FAILED_EXTENSION_UNITS_REQUIRE_CHECKPOINT_RECOVERY')
            return
        old=old_reservations() if phase=='source' else []
        # The old scheduler is unaware of this extension. Wait until all of its
        # remaining jobs have been admitted before sharing freed devices.
        old_pending=old_state().get('pending',0) if phase=='source' else 0
        used={v[2] for v in active.values()}|{r['gpu'] for r in old}
        if not old_pending:
            for device in sorted(gpu_rows(),key=lambda r:(r['utilization'],-r['free_mib'],r['index'])):
                if not pending or len(active)+len(old)>=8:break
                if device['index'] in used or device['free_mib']<required_gpu_mib(pending[0],phase):continue
                if psutil.virtual_memory().available<8*2**30 or shutil.disk_usage(c.ROOT).free<12*2**30:break
                unit=pending.pop(0);name=unit['name'];log=c.PRIVATE/'logs'/(name+'_'+phase+'.log');log.parent.mkdir(parents=True,exist_ok=True)
                handle=log.open('a',encoding='utf-8');env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(device['index']),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONUNBUFFERED='1')
                proc=subprocess.Popen([sys.executable,'-m','scripts.viq10lodo_extension.run_unit','--name',name,'--phase',phase],cwd=c.ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT)
                active[name]=(proc,unit,device['index']);handles[name]=handle;used.add(device['index'])
                events.append(dict(event='START',name=name,phase=phase,gpu=device['index'],pid=proc.pid,unix=time.time()));c.write(c.PRIVATE/('WORKER_EVENTS_'+phase+'.json'),events)
        c.write(c.PRIVATE/'CONTROLLER_STATE.json',dict(status='RUNNING_'+phase.upper(),active=[dict(name=n,pid=v[0].pid,gpu=v[2]) for n,v in active.items()],pending=len(pending),failed=sorted(failed),old_active_reserved=len(old),old_pending_before_extension_admission=old_pending,unix=time.time()))
        time.sleep(20)

def seal():
    from .source_selection_audit import run
    c.verify_lock();c.verify_base_source_seal();audit=run(require_complete=True);assert audit['complete']
    fits={}
    for unit in c.units():
        p=c.PUBLIC/'fits'/(unit['name']+'.json');r=c.read(p)
        assert r['status']=='COMPLETE' and r['selected_update']>0 and r['unit']==unit and r['new_fit'] and not r['target_scored']
        assert r['lock_sha256']==c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
        assert c.sha(c.PRIVATE/'fits'/unit['name']/'selected.pt')==r['selected_checkpoint_sha256']
        fits[unit['name']]=c.sha(p)
    c.write(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json',dict(status=c.SOURCE_SEAL_STATUS,lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),base_lock_sha256=c.BASE_LOCK_SHA256,base_source_selection_seal_sha256=c.sha(c.base.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),base_update0_source_policy_audit_sha256=c.sha(c.PUBLIC/'OLD_NATIVE_UPDATE0_SOURCE_HISTORY_AUDIT.json'),fit_receipt_sha256=fits,combined_main_units=180,combined_new_fits=164,combined_reused_units=16,target_labels_used_for_selection=False,sealed_unix=time.time()))

def main():
    with c.process_lock(c.PRIVATE/'CONTROLLER_LOCK'):
        c.verify_lock();schedule('source')
        while not (c.base.PUBLIC/'SOURCE_SELECTIONS_SEALED.json').exists():time.sleep(30)
        seal();c.write(c.PRIVATE/'CONTROLLER_STATE.json',dict(status='ALL_180_SOURCE_SELECTED_WAITING_OLD_TARGET_EVALUATION',unix=time.time()))
        # All model choices are sealed before the original100 and new80 target
        # evaluations run in sequence, preventing two independent GPU schedulers.
        while old_state().get('status')!='ALL_100_EVALUATIONS_COMPLETE':time.sleep(30)
        c.verify_source_seal();schedule('evaluate')
        c.write(c.PRIVATE/'CONTROLLER_STATE.json',dict(status='ALL_180_EVALUATIONS_COMPLETE',unix=time.time()))
if __name__=='__main__':main()

"""Bounded GPU scheduler. Source selection is sealed before target admission."""
import argparse,json,math,os,shlex,shutil,subprocess,sys,time
from pathlib import Path
import psutil
from . import common as c

def gpu_rows():
    output=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    return [dict(zip(('index','free_mib','utilization'),map(int,row.split(',')))) for row in output.strip().splitlines()]

def required_gpu_mib(unit):
    if unit['arm'] in c.FLOW_ARMS:return 8192
    receipt=c.PUBLIC/'finite_acceptance'/(unit['arm'].replace('-','_')+'__outer_HUST__seed_3407.json')
    measured=c.read(receipt)
    assert measured['source_forward_backward_microbatch']==128
    return max(8192,math.ceil(measured['cuda_peak_allocated_bytes']/2**20*1.35)+4096)

def snapshot():
    rows=[]
    for u in c.units():
        path=c.PUBLIC/'fits'/(u['name']+'.json')
        progress=c.PUBLIC/'progress'/(u['name']+'.json')
        if u['action']=='reuse':status='REUSE_AUTHENTICATED'
        elif path.exists():status='SOURCE_COMPLETE'
        elif progress.exists():status='SOURCE_TRAINING'
        else:status='PENDING'
        row=dict(name=u['name'],arm=u['arm'],fold=u['fold'],seed=u['seed'],status=status)
        if progress.exists():row['progress']=c.read(progress)
        rows.append(row)
    return dict(unix=time.time(),units=rows,new_source_complete=sum(r['status']=='SOURCE_COMPLETE' for r in rows),reused=sum(r['status']=='REUSE_AUTHENTICATED' for r in rows),evaluation_complete=len(list((c.PUBLIC/'evaluation_receipts').glob('*.json'))),gpu=gpu_rows(),memory_available=psutil.virtual_memory().available,disk_free=shutil.disk_usage(c.ROOT).free,controller_state=c.read(c.PRIVATE/'CONTROLLER_STATE.json') if (c.PRIVATE/'CONTROLLER_STATE.json').exists() else {})

def seal():
    c.verify_lock();fits={}
    for unit in c.units():
        if unit['action']=='reuse':continue
        p=c.PUBLIC/'fits'/(unit['name']+'.json');row=c.read(p)
        assert row['status']=='COMPLETE' and row['lock_sha256']==c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
        assert c.sha(c.PRIVATE/'fits'/unit['name']/'selected.pt')==row['selected_checkpoint_sha256']
        fits[unit['name']]=c.sha(p)
    assert len(fits)==84
    c.write(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json',dict(status='ALL_84_NEW_AND_16_REUSED_SOURCE_SELECTIONS_SEALED',lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),fit_receipt_sha256=fits,reuse_authentication_sha256=c.sha(c.PUBLIC/'REUSE_AUTHENTICATION.json'),sealed_unix=time.time(),target_labels_used_for_selection=False))

def schedule(phase):
    active={};events=[];handles={}
    todo=[u for u in c.units() if phase!='source' or u['action']=='new_train']
    directory='fits' if phase=='source' else 'evaluation_receipts'
    retry_count={}
    while True:
        for name,(process,unit,gpu) in list(active.items()):
            code=process.poll()
            if code is None:continue
            handles.pop(name).close();active.pop(name)
            event=dict(name=name,phase=phase,gpu=gpu,returncode=code,unix=time.time());events.append(event)
            c.write(c.PRIVATE/('WORKER_EVENTS_'+phase+'.json'),events)
            if code!=0:
                c.write(c.PRIVATE/'CONTROLLER_STATE.json',dict(status='ENGINEERING_FAILURE_REQUIRES_REPAIR',event=event,other_workers_continue_to_selected=True))
                # A failed unit is never reset or silently restarted.
                retry_count[name]=True
        pending=[u for u in todo if not (c.PUBLIC/directory/(u['name']+'.json')).exists() and u['name'] not in active and u['name'] not in retry_count]
        if not pending and not active:
            if retry_count:raise RuntimeError('FAILED_UNITS_RETAINED_REPAIR_WITHOUT_NEW_INITIALIZATION')
            return
        used={v[2] for v in active.values()}
        devices=sorted(gpu_rows(),key=lambda r:(r['utilization'], -r['free_mib'],r['index']))
        for device in devices:
            if not pending or len(active)>=8:break
            if device['index'] in used or device['free_mib']<required_gpu_mib(pending[0]):continue
            if psutil.virtual_memory().available<8*2**30 or shutil.disk_usage(c.ROOT).free<6*2**30:break
            unit=pending.pop(0);name=unit['name'];log=c.PRIVATE/'logs'/(name+'_'+phase+'.log');log.parent.mkdir(parents=True,exist_ok=True)
            handle=log.open('a',encoding='utf-8');env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(device['index']),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONUNBUFFERED='1')
            process=subprocess.Popen([sys.executable,'-m','scripts.viq10lodo.run_unit','--name',name,'--phase',phase],cwd=c.ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT)
            active[name]=(process,unit,device['index']);handles[name]=handle;used.add(device['index'])
            events.append(dict(name=name,phase=phase,gpu=device['index'],pid=process.pid,event='START',unix=time.time()))
            c.write(c.PRIVATE/('WORKER_EVENTS_'+phase+'.json'),events)
        c.write(c.PRIVATE/'CONTROLLER_STATE.json',dict(status='RUNNING_'+phase.upper(),active=[dict(name=n,pid=v[0].pid,gpu=v[2]) for n,v in active.items()],pending=len(pending),failed=list(retry_count),unix=time.time()))
        time.sleep(20)

def collect_remote(bridge):
    # Public outputs are collected throughout source execution. Private full
    # fits are transferred once complete to avoid changing files during reads.
    code="from pathlib import Path\nimport json\nr=Path.cwd()\nprint(json.dumps([p.relative_to(r).as_posix() for base in ['results/"+c.STAGE+"','report/"+c.STAGE+"'] for p in (r/base).rglob('*') if p.is_file()]))"
    for relative in json.loads(bridge.python(code)):
        bridge.download(relative,c.ROOT/relative)

def main():
    with c.process_lock(c.PRIVATE/'CONTROLLER_LOCK'):
        c.verify_lock();schedule('source');seal()
        c.write(c.PRIVATE/'CONTROLLER_STATE.json',dict(status='SOURCE_SEALED_WAITING_TARGET_DATA',unix=time.time()))
        while not (c.PRIVATE/'TARGET_DATA_READY.json').exists():time.sleep(30)
        c.verify_source_seal();schedule('evaluate')
        c.write(c.PRIVATE/'CONTROLLER_STATE.json',dict(status='ALL_100_EVALUATIONS_COMPLETE',unix=time.time()))
if __name__=='__main__':main()

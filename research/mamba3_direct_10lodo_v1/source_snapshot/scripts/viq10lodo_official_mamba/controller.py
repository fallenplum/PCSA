import os,sys,time,subprocess,shutil
import psutil
from . import common as c
def gpu_rows():
    s=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    return [dict(zip(('index','free','util'),map(int,line.split(',')))) for line in s.strip().splitlines()]
def main():
    with c.process_lock(c.PRIVATE/'CONTROLLER_LOCK'):
        c.verify_lock();active={};events=[];failed=set()
        while True:
            for name,v in list(active.items()):
                if v['p'].poll() is None:continue
                code=v['p'].returncode;v['h'].close();del active[name]
                events.append(dict(event='FINISH',name=name,returncode=code,unix=time.time()))
                if code:failed.add(name)
            pending=[u for u in c.units() if not (c.PUBLIC/'fits'/(u['name']+'.json')).exists() and u['name'] not in active and u['name'] not in failed]
            if not pending and not active:break
            for d in sorted(gpu_rows(),key=lambda r:(r['util'],-r['free'])):
                if d['index'] in (3,7):continue
                assigned=sum(v['gpu']==d['index'] for v in active.values())
                if assigned>=1:continue
                for u in list(pending):
                    need=12000 if u['arm']=='Mamba3-Flow' else 7000
                    if d['free']<need or len(active)>=4 or psutil.virtual_memory().available<16*2**30 or shutil.disk_usage(c.ROOT).free<4*2**30:continue
                    log=c.PRIVATE/'logs'/(u['name']+'.log');log.parent.mkdir(parents=True,exist_ok=True);h=log.open('a')
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(d['index']),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONUNBUFFERED='1')
                    p=subprocess.Popen([sys.executable,'-m','scripts.viq10lodo_official_mamba.run_unit','--name',u['name']],cwd=c.ROOT,env=env,stdin=subprocess.DEVNULL,stdout=h,stderr=subprocess.STDOUT)
                    active[u['name']]=dict(p=p,h=h,gpu=d['index']);pending.remove(u);d['free']-=need;assigned+=1
                    events.append(dict(event='START',name=u['name'],pid=p.pid,gpu=d['index'],unix=time.time()))
                    if assigned>=1:break
            c.write(c.PRIVATE/'WORKER_EVENTS.json',events)
            c.write(c.PRIVATE/'CONTROLLER_STATE.json',dict(status='RUNNING_SOURCE',active=[dict(name=n,pid=v['p'].pid,gpu=v['gpu']) for n,v in active.items()],complete=len(list((c.PUBLIC/'fits').glob('*.json'))),pending=len(pending),failed=sorted(failed),unix=time.time()))
            time.sleep(20)
        if failed:raise RuntimeError('FAILED_UNITS_RETAINED:'+','.join(sorted(failed)))
        fits={}
        for u in c.units():
            p=c.PUBLIC/'fits'/(u['name']+'.json');r=c.read(p)
            assert r['status']=='COMPLETE' and r['lock_sha256']==c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
            assert c.sha(c.PRIVATE/'fits'/u['name']/'selected.pt')==r['selected_checkpoint_sha256']
            fits[u['name']]=c.sha(p)
        c.write(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json',dict(status='ALL_60_NEW_SOURCE_SELECTIONS_SEALED',fit_receipt_sha256=fits,lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),target_scored=False,unix=time.time()))
        c.write(c.PRIVATE/'CONTROLLER_STATE.json',dict(status='SOURCE_SEALED_WAITING_ALL_ABLATIONS',complete=60,unix=time.time()))
if __name__=='__main__':main()

"""Bounded source-only matrix scheduler with per-job recovery and GPU headroom."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import time

from . import common as c


def gpu_snapshot():
    result = subprocess.run(['nvidia-smi',
        '--query-gpu=index,memory.free,utilization.gpu', '--format=csv,noheader,nounits'],
        text=True, capture_output=True, check=True)
    return {int(row[0]):dict(free_mib=int(row[1]),utilization=int(row[2]))
            for row in csv.reader(result.stdout.splitlines())}


def completed(unit):
    path=c.PUBLIC/'fits'/(unit['name']+'.json')
    return path.exists() and c.read(path).get('status') in ('COMPLETE','AUTHENTICATED_REUSE')


class AdoptedWorker:
    """Observe an authenticated existing worker across scheduler restarts."""
    def __init__(self,pid,unit):
        self.pid=pid
        self.unit=unit

    def poll(self):
        path=Path('/proc')/str(self.pid)
        try:
            command=(path/'cmdline').read_bytes().split(b'\0')
            state=(path/'stat').read_text().split(') ',1)[1].split()[0]
        except FileNotFoundError:
            return 0 if completed(self.unit) else 1
        if state=='Z':
            return 0 if completed(self.unit) else 1
        allowed=(b'scripts.viq10lodo_baseline_repair.run_unit',
                 b'scripts.viq10lodo_baseline_repair.run_rul_unit')
        if (not any(name in command for name in allowed) or
            self.unit['name'].encode() not in command):
            c.write(c.PRIVATE/'controller_incidents'/(self.unit['name']+'_pid_recycled_'+str(time.time_ns())+'.json'),
                    dict(unit=self.unit,pid=self.pid,event='PID_NO_LONGER_IDENTIFIES_WORKER',
                         completed_receipt_present=completed(self.unit),other_process_untouched=True))
            return 0 if completed(self.unit) else 1
        return None


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpus',type=int,nargs='+',required=True)
    parser.add_argument('--poll-seconds',type=int,default=30)
    parser.add_argument('--backend-site',type=Path)
    parser.add_argument('--jobs-per-gpu',type=int,default=2)
    parser.add_argument('--rul-compat-certificate-sha256')
    args=parser.parse_args()
    compatibility=None
    retry_limits={}
    if args.rul_compat_certificate_sha256:
        from .numerical_compat_execution import load_approval
        compatibility=load_approval(expected_sha256=args.rul_compat_certificate_sha256)
        retry_limits=compatibility['certificate'].get('retry_limit_by_unit',{})
        rul_names={unit['name'] for unit in c.units() if unit['arm']=='RUL-Mamba-VIQ'}
        if any(name not in rul_names or limit not in (2,3,4) for name,limit in retry_limits.items()):
            raise ValueError('NUMERICAL_COMPAT_RETRY_ALLOWANCE_OUTSIDE_BOUNDED_RUL_SCOPE')
    c.PRIVATE.mkdir(parents=True,exist_ok=True)
    running={}
    failures={}
    started=time.time()
    with c.process_lock(c.PRIVATE/'controller.lock'):
        previous=c.PUBLIC/'LIVE_PROGRESS.json'
        if previous.exists():
            failures.update(c.read(previous).get('failures',{}))
            recovery=[]
            for row in c.read(previous).get('running',[]):
                worker=AdoptedWorker(row['pid'],row['unit'])
                if worker.poll() is None:
                    slot=0
                    while (row['gpu'],slot) in running:
                        slot+=1
                    running[(row['gpu'],slot)]=dict(process=worker,handle=None,unit=row['unit'])
                    recovery.append(row)
            c.write(c.PRIVATE/'controller_recovery'/str(time.time_ns())/ 'ADOPTED.json',
                    dict(workers=recovery,source_models_interrupted=False))
        while True:
            for slot,entry in list(running.items()):
                exit_code=entry['process'].poll()
                if exit_code is None:
                    continue
                if entry['handle'] is not None:
                    entry['handle'].close()
                if exit_code:
                    name=entry['unit']['name']
                    failures[name]=failures.get(name,0)+1
                    c.write(c.PRIVATE/'controller_incidents'/(name+'_'+str(time.time_ns())+'.json'),
                            dict(unit=entry['unit'],exit_code=exit_code,gpu=slot[0],
                                 attempts=failures[name],automatic_retry_limit=retry_limits.get(name,2),
                                 numerical_compatibility_certificate_sha256=(compatibility['sha256'] if compatibility else None)))
                del running[slot]
            pending=[unit for unit in c.units() if not completed(unit)]
            if not pending:
                c.write(c.PUBLIC/'SOURCE_TRAINING_MATRIX_COMPLETE.json',
                        dict(status='ALL210_SOURCE_UNITS_COMPLETE',target_scored=False,
                             seconds=time.time()-started))
                break
            active_names={entry['unit']['name'] for entry in running.values()}
            ready=[]
            for unit in pending:
                acceptance=c.PUBLIC/'acceptance'/(unit['arm']+'.json')
                held_for_reuse_audit = unit['seed']==2024 and unit['arm'] in (
                    'iTransformer-VIQ','CPMLP-VIQ','PatchTST-VIQ','TimeMixerPP-VIQ')
                if (held_for_reuse_audit or unit['name'] in active_names or
                    failures.get(unit['name'],0)>=retry_limits.get(unit['name'],2) or not acceptance.exists()):
                    continue
                if c.read(acceptance).get('status')!='PASS':
                    continue
                ready.append(unit)
            snapshot=gpu_snapshot()
            slots=[(gpu,index) for index in range(args.jobs_per_gpu) for gpu in args.gpus]
            for slot in slots:
                gpu=slot[0]
                if slot in running or not ready or snapshot.get(gpu,{}).get('free_mib',0)<14000:
                    continue
                unit=ready.pop(0)
                environment=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',
                                 MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
                if args.backend_site is not None:
                    paths=(str(args.backend_site),str(args.backend_site.parent/'extension'),
                           environment.get('PYTHONPATH',''))
                    environment['PYTHONPATH']=os.pathsep.join(paths)
                log=c.PRIVATE/'logs'/(unit['name']+'.log')
                log.parent.mkdir(parents=True,exist_ok=True)
                handle=log.open('a',buffering=1)
                worker='run_rul_unit' if unit['arm']=='RUL-Mamba-VIQ' else 'run_unit'
                command=[sys.executable,'-u','-m',
                    'scripts.viq10lodo_baseline_repair.'+worker,'--name',unit['name']]
                if unit['arm']=='RUL-Mamba-VIQ' and compatibility is not None:
                    command[3]='scripts.viq10lodo_baseline_repair.run_rul_unit_numerical_compat'
                    command+=['--certificate-sha256',compatibility['sha256']]
                process=subprocess.Popen(command,
                    cwd=c.ROOT,env=environment,stdout=handle,stderr=subprocess.STDOUT)
                running[slot]=dict(process=process,handle=handle,unit=unit)
                snapshot[gpu]['free_mib']-=6000
            c.write(c.PUBLIC/'LIVE_PROGRESS.json',dict(
                status='RUNNING_SOURCE_ONLY',completed=sum(completed(unit) for unit in c.units()),
                pending=len(pending),running=[dict(gpu=slot[0],slot=slot[1],pid=entry['process'].pid,unit=entry['unit'])
                    for slot,entry in running.items()],failures=failures,
                source_before_target=True,unix=time.time(),
                numerical_compatibility_certificate_sha256=(compatibility['sha256'] if compatibility else None),
                retry_limit_by_unit=retry_limits))
            time.sleep(args.poll_seconds)


if __name__=='__main__':
    main()

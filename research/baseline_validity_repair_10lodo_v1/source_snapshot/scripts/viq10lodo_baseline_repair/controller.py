"""Bounded source-only matrix scheduler with per-job recovery and GPU headroom."""
import argparse
from collections import Counter
import csv
import os
from pathlib import Path
import subprocess
import sys
import time

from . import common as c


WORKER_MODULES = (
    'scripts.viq10lodo_baseline_repair.run_unit',
    'scripts.viq10lodo_baseline_repair.run_rul_unit',
    'scripts.viq10lodo_baseline_repair.run_rul_unit_numerical_compat',
)


def process_stat(path):
    fields=(path/'stat').read_text().rsplit(') ',1)[1].split()
    return fields[0],int(fields[19])


def process_cwd(path):
    return (path/'cwd').resolve(strict=True)


def worker_arguments(command):
    """Recognize the actual Python -m module and exactly one --name option."""
    if command.count('-m')!=1:
        return None
    index=command.index('-m')
    if index not in (1,2) or (index==2 and command[1]!='-u'):
        return None
    if index+1>=len(command) or command[index+1] not in WORKER_MODULES:
        return None
    names=[]
    for position,value in enumerate(command[index+2:],index+2):
        if value=='--name':
            if position+1>=len(command):
                return None
            names.append(command[position+1])
        elif value.startswith('--name='):
            names.append(value.split('=',1)[1])
    return (command[index+1],names[0]) if len(names)==1 else None


def worker_identity(pid,registered,proc_root=Path('/proc')):
    """Read an exact project worker identity, including immutable PID birth."""
    path=proc_root/str(pid)
    try:
        state,start_time=process_stat(path)
        if state in ('Z','X'):
            return None
        command=[value.decode('utf-8','surrogateescape') for value in
                 (path/'cmdline').read_bytes().split(b'\0') if value]
        arguments=worker_arguments(command)
        if arguments is None or arguments[1] not in registered:
            return None
        if process_cwd(path)!=c.ROOT.resolve():
            return None
        environment=dict(value.split(b'=',1) for value in
                         (path/'environ').read_bytes().split(b'\0') if b'=' in value)
        visible=environment.get(b'CUDA_VISIBLE_DEVICES',b'').decode('ascii')
        if not visible.isdecimal():
            return None
        final_state,final_start=process_stat(path)
        if final_state in ('Z','X') or final_start!=start_time:
            return None
    except (FileNotFoundError,ProcessLookupError,PermissionError,ValueError,IndexError,UnicodeError):
        return None
    module,name=arguments
    unit=registered[name]
    if module!=WORKER_MODULES[0] and unit['arm']!='RUL-Mamba-VIQ':
        return None
    return dict(pid=int(pid),start_time_ticks=start_time,module=module,gpu=int(visible),unit=unit)


def scan_workers(registered,proc_root=Path('/proc')):
    return [identity for path in proc_root.iterdir() if path.name.isdecimal()
            for identity in [worker_identity(int(path.name),registered,proc_root)] if identity is not None]


def adopt_missing_workers(running,identities,proc_root=Path('/proc')):
    """Recover every real owner, including duplicate lock contenders, untouched."""
    known={(entry['process'].pid,entry.get('start_time_ticks')) for entry in running.values()}
    adopted=[]
    for identity in identities:
        identity_key=(identity['pid'],identity['start_time_ticks'])
        if identity_key in known:
            continue
        # A newly launched child can be recorded before exec completes. Match
        # its PID once the authoritative /proc snapshot is available.
        existing=next((entry for entry in running.values()
                       if entry['process'].pid==identity['pid']
                       and entry.get('start_time_ticks') is None),None)
        if existing is not None:
            existing.update(start_time_ticks=identity['start_time_ticks'],module=identity['module'])
            known.add(identity_key)
            continue
        gpu=identity['gpu']
        slot=0
        while (gpu,slot) in running:
            slot+=1
        worker=AdoptedWorker(identity['pid'],identity['unit'],identity['start_time_ticks'],proc_root)
        running[(gpu,slot)]=dict(process=worker,handle=None,unit=identity['unit'],
                                start_time_ticks=identity['start_time_ticks'],module=identity['module'],
                                log_path=c.PRIVATE/'logs'/(identity['unit']['name']+'.log'))
        known.add(identity_key)
        adopted.append(identity)
    return adopted


def gpu_worker_counts(running):
    return Counter(slot[0] for slot in running)


def lock_conflict_log(entry):
    path=entry.get('log_path')
    if path is None or not path.is_file():
        return False
    with path.open('rb') as stream:
        size=stream.seek(0,os.SEEK_END)
        stream.seek(max(int(entry.get('log_offset',0)),size-32768))
        text=stream.read().decode('utf-8','replace')
    lines=[line.strip() for line in text.splitlines() if line.strip()]
    return bool(lines and lines[-1].startswith('BlockingIOError:')
                and 'process_lock' in text and 'fcntl.flock' in text)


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
    def __init__(self,pid,unit,start_time_ticks=None,proc_root=Path('/proc')):
        self.pid=pid
        self.unit=unit
        self.start_time_ticks=start_time_ticks
        self.proc_root=proc_root

    def poll(self):
        path=self.proc_root/str(self.pid)
        try:
            if process_stat(path)[0] in ('Z','X'):
                return 0 if completed(self.unit) else 1
        except FileNotFoundError:
            return 0 if completed(self.unit) else 1
        identity=worker_identity(self.pid,{self.unit['name']:self.unit},self.proc_root)
        if identity is None and not path.exists():
            return 0 if completed(self.unit) else 1
        if identity is None or (self.start_time_ticks is not None
                                and identity['start_time_ticks']!=self.start_time_ticks):
            c.write(c.PRIVATE/'controller_incidents'/(self.unit['name']+'_pid_recycled_'+str(time.time_ns())+'.json'),
                    dict(unit=self.unit,pid=self.pid,event='PID_NO_LONGER_IDENTIFIES_WORKER',
                         expected_start_time_ticks=self.start_time_ticks,
                         completed_receipt_present=completed(self.unit),other_process_untouched=True))
            return 0 if completed(self.unit) else 1
        self.start_time_ticks=identity['start_time_ticks']
        return None


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpus',type=int,nargs='+',required=True)
    parser.add_argument('--poll-seconds',type=int,default=30)
    parser.add_argument('--backend-site',type=Path)
    parser.add_argument('--jobs-per-gpu',type=int,default=2)
    parser.add_argument('--rul-compat-certificate-sha256')
    args=parser.parse_args()
    if args.jobs_per_gpu<1 or args.poll_seconds<1 or len(set(args.gpus))!=len(args.gpus):
        raise ValueError('POSITIVE_DISTINCT_GPU_SCHEDULING_CONFIGURATION_REQUIRED')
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
    lock_conflicts={}
    registered={unit['name']:unit for unit in c.units()}
    started=time.time()
    with c.process_lock(c.PRIVATE/'controller.lock'):
        previous=c.PUBLIC/'LIVE_PROGRESS.json'
        if previous.exists():
            prior=c.read(previous)
            failures.update(prior.get('failures',{}))
            lock_conflicts.update(prior.get('lock_conflicts',{}))
            recovery=[]
            for row in prior.get('running',[]):
                name=row.get('unit',{}).get('name')
                if name not in registered:
                    continue
                identity=worker_identity(row['pid'],registered)
                if (identity is not None and identity['unit']['name']==name
                    and row.get('start_time_ticks') in (None,identity['start_time_ticks'])):
                    recovery.extend(adopt_missing_workers(running,[identity]))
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
                    conflict=exit_code>0 and lock_conflict_log(entry)
                    if conflict:
                        lock_conflicts[name]=lock_conflicts.get(name,0)+1
                    else:
                        failures[name]=failures.get(name,0)+1
                    c.write(c.PRIVATE/'controller_incidents'/(name+'_'+str(time.time_ns())+'.json'),
                            dict(unit=entry['unit'],exit_code=exit_code,gpu=slot[0],
                                 event='WORKER_LOCK_CONFLICT' if conflict else 'WORKER_EXIT_WITHOUT_COMPLETION',
                                 counted_as_retry_failure=not conflict,
                                 model_initializations=0 if conflict else None,
                                 optimizer_updates=0 if conflict else None,
                                 attempts=failures.get(name,0),automatic_retry_limit=retry_limits.get(name,2),
                                 numerical_compatibility_certificate_sha256=(compatibility['sha256'] if compatibility else None)))
                del running[slot]
            recovered=adopt_missing_workers(running,scan_workers(registered))
            if recovered:
                c.write(c.PRIVATE/'controller_recovery'/str(time.time_ns())/'PROC_ADOPTED.json',
                        dict(workers=recovered,source_models_interrupted=False,
                             authority='exact_module_unit_project_cwd_and_PID_start_time'))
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
            gpu_counts=gpu_worker_counts(running)
            slots=[(gpu,index) for index in range(args.jobs_per_gpu) for gpu in args.gpus]
            for slot in slots:
                gpu=slot[0]
                if (slot in running or gpu_counts[gpu]>=args.jobs_per_gpu or not ready
                    or snapshot.get(gpu,{}).get('free_mib',0)<14000):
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
                log_offset=handle.tell()
                worker='run_rul_unit' if unit['arm']=='RUL-Mamba-VIQ' else 'run_unit'
                command=[sys.executable,'-u','-m',
                    'scripts.viq10lodo_baseline_repair.'+worker,'--name',unit['name']]
                if unit['arm']=='RUL-Mamba-VIQ' and compatibility is not None:
                    command[3]='scripts.viq10lodo_baseline_repair.run_rul_unit_numerical_compat'
                    command+=['--certificate-sha256',compatibility['sha256']]
                process=subprocess.Popen(command,
                    cwd=c.ROOT,env=environment,stdout=handle,stderr=subprocess.STDOUT)
                try:
                    start_time=process_stat(Path('/proc')/str(process.pid))[1]
                except FileNotFoundError:
                    start_time=None
                running[slot]=dict(process=process,handle=handle,unit=unit,
                    start_time_ticks=start_time,module=command[3],log_path=log,log_offset=log_offset)
                gpu_counts[gpu]+=1
                snapshot[gpu]['free_mib']-=6000
            c.write(c.PUBLIC/'LIVE_PROGRESS.json',dict(
                status='RUNNING_SOURCE_ONLY',completed=sum(completed(unit) for unit in c.units()),
                pending=len(pending),running=[dict(gpu=slot[0],slot=slot[1],pid=entry['process'].pid,
                    start_time_ticks=entry.get('start_time_ticks'),module=entry.get('module'),unit=entry['unit'],
                    stdout_log_relative='logs/'+entry['unit']['name']+'.log')
                    for slot,entry in running.items()],failures=failures,
                lock_conflicts=lock_conflicts,actual_project_workers_per_gpu=dict(gpu_counts),
                source_before_target=True,unix=time.time(),
                numerical_compatibility_certificate_sha256=(compatibility['sha256'] if compatibility else None),
                retry_limit_by_unit=retry_limits))
            time.sleep(args.poll_seconds)


if __name__=='__main__':
    main()

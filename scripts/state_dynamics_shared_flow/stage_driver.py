"""Server queue: finite P1, preregistered source gates, then sealed evaluation."""
import json
import os
import shutil
import subprocess
import sys
import time
from . import common as c
from . import gates
from .preflight import run as preflight, verify_lock


def gpu_snapshot():
    result=subprocess.run(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
        '--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    return [tuple(int(x.strip()) for x in line.split(',')) for line in result.stdout.splitlines()]


def run_stage(units,mode='train'):
    folder='fits' if mode=='train' else 'evaluation_receipts'
    queue=[u for u in units if mode!='train' or not (u['arm']=='C0' and u['seed']==42)]
    queue=[u for u in queue if not (c.PUBLIC/folder/(u['name']+'.json')).exists()]
    event_path=c.PRIVATE/('SCHEDULER_EVENTS_'+mode+'.json')
    events=c.read(event_path) if event_path.exists() else []
    running={};failed=[];last_telemetry=0
    while queue or running:
        for name,info in list(running.items()):
            status=info['process'].poll()
            if status is not None:
                info['log'].close()
                if status or not (c.PUBLIC/folder/(name+'.json')).exists():failed.append(name)
                events.append(dict(event='EXIT',unit=name,returncode=status,gpu=info['gpu'],unix=time.time()))
                del running[name]
        if queue and len(running)<8 and shutil.disk_usage(c.PRIVATE).free>=4*2**30:
            snapshot=gpu_snapshot();count={g:sum(v['gpu']==g for v in running.values()) for g,_,_ in snapshot}
            # Memory is only one criterion; live compute load also ranks placement.
            next_strong=queue[0]['arm'].endswith('-FAIR')
            strong_running=sum(v['strong'] for v in running.values())
            enough_disk=not next_strong or (strong_running<2 and shutil.disk_usage(c.PRIVATE).free>=12*2**30)
            available=[row for row in snapshot if row[1]>=4096 and count[row[0]]<2 and enough_disk]
            available.sort(key=lambda row:(row[2]+35*count[row[0]],-row[1]))
            if available:
                gpu,free,util=available[0];unit=queue.pop(0)
                logpath=c.PRIVATE/'logs'/(unit['name']+'.log');logpath.parent.mkdir(parents=True,exist_ok=True)
                log=logpath.open('ab',buffering=0)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
                    PYTHONUNBUFFERED='1',PYTHONPATH=str(c.ROOT))
                module='scripts.state_dynamics_shared_flow.'+('train' if mode=='train' else 'evaluate')
                proc=subprocess.Popen([sys.executable,'-u','-m',module,
                    json.dumps(unit)],cwd=c.ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                running[unit['name']]=dict(process=proc,log=log,gpu=gpu,strong=next_strong)
                events.append(dict(event='START',unit=unit['name'],pid=proc.pid,gpu=gpu,
                    free_MiB=free,utilization_percent=util,unix=time.time()))
        if time.time()-last_telemetry>=15:
            c.write(c.PRIVATE/('SCHEDULER_EVENTS_'+mode+'.json'),events)
            c.write(c.PUBLIC/'RUN_STATUS.json',dict(status='SOURCE_TRAINING' if mode=='train' else 'SEALED_EVALUATION',
                active=[dict(unit=n,gpu=v['gpu']) for n,v in running.items()],queued=len(queue),failed=len(failed),
                complete_receipts=len(list((c.PUBLIC/folder).glob('*.json'))),unix=time.time()))
            last_telemetry=time.time()
        time.sleep(2)
    c.write(c.PRIVATE/('SCHEDULER_EVENTS_'+mode+'.json'),events)
    if failed:raise RuntimeError('FORMAL_UNITS_FAILED_'+','.join(failed))


def main():
    preflight();verify_lock()
    c.write(c.PUBLIC/'EXECUTION_STATUS.json',dict(status='SOURCE_TRAINING',
        user_explicitly_authorized_temporary_server_data=True,private_data_staged=True,
        private_weights_staged=True,old_target_predictions_transferred=False,
        execution_lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),new_target_results_read=False))
    run_stage(c.units('P1'))
    decision=gates.decide();selected=decision['selected_backbone']
    executed=c.units('P1')
    if selected:
        p2=c.units('P2',selected);run_stage(p2);executed+=p2
        c.write(c.PUBLIC/'P2_SOURCE_DECISION.json',dict(status='COMPLETE_NO_IMPLEMENTATION_FAILURE',
            primary_r_unchanged=16,primary_cutoff_unchanged=100,P3_triggered=True,
            basis='P1_SOURCE_GATE_AND_P2_IMPLEMENTATION_INTEGRITY;P2_not_hyperparameter_search',
            target_results_read=False))
        p3=c.units('P3',selected);run_stage(p3);executed+=p3
    else:
        for stage in ['P2','P3']:
            c.write(c.PUBLIC/(stage+'_SOURCE_DECISION.json'),dict(status='NOT_TRIGGERED',
                basis='P1_SOURCE_GATE_FAILED',new_fits=0,target_results_read=False))
    receipt_hashes={u['name']:c.sha(c.PUBLIC/'fits'/(u['name']+'.json')) for u in executed
        if not (u['arm']=='C0' and u['seed']==42)}
    c.write(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json',dict(status='ALL_AUTHORIZED_SOURCE_SELECTIONS_SEALED',
        lock_sha256=c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),unit_receipts=receipt_hashes,
        reused_C0_sha256=c.sha(c.PUBLIC/'C0_REUSE_AUTHENTICATION.json'),
        reused_strong_baselines_sha256=c.sha(c.PUBLIC/'BASELINE_REUSE_AUTHENTICATION.json'),
        P1_decision_sha256=c.sha(c.PUBLIC/'P1_SOURCE_DECISION.json'),
        P2_decision_sha256=c.sha(c.PUBLIC/'P2_SOURCE_DECISION.json'),
        P3_decision_sha256=c.sha(c.PUBLIC/'P3_SOURCE_DECISION.json'),
        selected_backbone=selected,all_units=executed,new_target_evaluations_at_seal=0))
    from .evaluate import run
    run(executed,selected)


if __name__=='__main__':
    try:main()
    except BaseException as e:
        c.write(c.PUBLIC/'PIPELINE_FAILURE.json',dict(status='FAILED_RETAINED',exception_type=type(e).__name__,
            new_target_changes_authorized=False))
        raise

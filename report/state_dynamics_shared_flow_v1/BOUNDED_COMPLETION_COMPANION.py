"""Finish predeclared evaluation/report compatibility after the original driver.

No training can be launched here. It requires all 88 selected source fits.
Legacy checkpoint numerical identity failures are retained, not loosened.
"""
from pathlib import Path
import json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.state_dynamics_shared_flow import common as c


def launch(script,args,gpu,logname):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONPATH=str(ROOT),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    path=c.PRIVATE/'logs'/logname;path.parent.mkdir(parents=True,exist_ok=True)
    log=path.open('ab',buffering=0)
    p=subprocess.Popen([sys.executable,'-u',str(c.REPORT/script),*args],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    return p,log


def main(controller_pid):
    while Path('/proc',str(controller_pid)).exists():time.sleep(10)
    seal_path=c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'
    assert seal_path.exists(),'SOURCE_NOT_SEALED_NO_COMPANION_TRAINING_AUTHORITY'
    seal=c.read(seal_path);assert seal['selected_backbone']=='M'
    assert len(seal['unit_receipts'])==88
    for name,digest in seal['unit_receipts'].items():assert c.sha(c.PUBLIC/'fits'/(name+'.json'))==digest
    assert c.read(c.PUBLIC/'LEGACY_WEIGHT_REEVALUATION.json')['status']=='PASS_CURRENT_ENVIRONMENT_ONLY'
    units=list(seal['all_units'])
    reused=[]
    for arm in ['CPTransformer-VIQ-FAIR','BatteryMFormer-VIQ-FAIR']:
        for fold in c.FOLDS:
            u=dict(stage='P3',arm=arm,fold=fold,seed=42,name=f'P3_{fold}_{arm}_seed42',action='EXACT_FAIR_SELECTED_WEIGHT_REUSE')
            units.append(u);reused.append(u)
    missing=[u for u in units if not (c.PUBLIC/'evaluation_receipts'/(u['name']+'.json')).exists()]
    assert all(u in reused for u in missing),'UNEXPECTED_NEW_MODEL_EVALUATION_FAILURE_REQUIRES_INSPECTION'
    jobs=[]
    for i,u in enumerate(missing):
        while len(jobs)>=2:
            p,log=jobs.pop(0);assert p.wait()==0,'LEGACY_REEVALUATION_FAILED';log.close()
        # Require a measured memory margin; use any shared card meeting it.
        while True:
            result=subprocess.run(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
            gpus=[tuple(int(x.strip()) for x in line.split(',')) for line in result.stdout.splitlines()]
            available=[g for g in gpus if g[1]>=6144]
            if available:break
            time.sleep(15)
        available.sort(key=lambda x:(x[2],-x[1]));gpu=available[i%min(2,len(available))][0]
        jobs.append(launch('EVALUATION_REUSE_COMPATIBILITY.py',[json.dumps(u)],gpu,'compat_'+u['name']+'.log'))
    for p,log in jobs:assert p.wait()==0,'LEGACY_REEVALUATION_FAILED';log.close()
    # Complete distributions/windows already required by task section 10.4.
    jobs=[]
    for shard in range(4):
        result=subprocess.run(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
        gpus=[tuple(int(x.strip()) for x in line.split(',')) for line in result.stdout.splitlines()]
        available=sorted([g for g in gpus if g[1]>=4096],key=lambda x:(x[2],-x[1]))
        assert available,'NO_GPU_FOR_INFERENCE_ONLY_DIAGNOSTIC'
        gpu=available[shard%len(available)][0]
        jobs.append(launch('COMPLETE_REGISTERED_STATE_DIAGNOSTICS.py',[str(shard),'4'],gpu,'registered_diagnostic_'+str(shard)+'.log'))
    for p,log in jobs:assert p.wait()==0,'REGISTERED_DIAGNOSTIC_FAILED';log.close()
    assert len(list((c.PUBLIC/'evaluation_receipts').glob('*.json')))==100
    code=c.REPORT/'REPORT_METADATA_COMPATIBILITY.py'
    subprocess.run([sys.executable,'-u',str(code)],cwd=ROOT,check=True)
    c.write(c.PUBLIC/'COMPLETION_COMPATIBILITY_RESOLUTION.json',dict(status='COMPLETE_WITH_DISCLOSED_LEGACY_ENVIRONMENT_DIFFERENCE',
        training_started_by_companion=0,optimizer_updates=0,new_checkpoint_selections=0,
        original_pipeline_failure_retained=(c.PUBLIC/'PIPELINE_FAILURE.json').exists(),
        legacy_cross_environment_identity_failure_retained=True,
        full_score_replay_and_current_environment_weight_replay_complete=True,
        registered_diagnostic_shards=4,source_seal_sha256=c.sha(seal_path),script_sha256=c.sha(Path(__file__))))
    print('BOUNDED_COMPANION_COMPLETE',flush=True)


if __name__=='__main__':main(int(sys.argv[1]))

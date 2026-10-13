"""Exercise authorized resume without repeating completed forecasting fits."""
from n35_common import *
import subprocess,time

def snapshot():
    out={}
    for stage in ['P1','P2']:
        for p in sorted((OUT/stage).glob('*/*/seed*/manifest.json')):
            m=json.loads(p.read_text());assert m['status'] in ['COMPLETE','REUSED']
            assert m['inner_assessment_count']==1
            out[str(p.relative_to(ROOT))]={'manifest_sha256':sha(p),
                'artifact_sha256':{f:sha(p.parent/f) for f in m['artifact_sha256']},
                'inner_assessment_count':m['inner_assessment_count'],
                'selected_state_hash':m['selected_state_hash'],'checkpoint_sha256':m['checkpoint_sha256']}
    assert len(out)==224
    return out

def run():
    before=snapshot();t=time.time();command=[sys.executable,'scripts/continue_n35_reporting.py',
        '--stage','all','--resume','--max-gpu-hours','48']
    log=ROOT/'.cache/n35_resume_verification.log';log.parent.mkdir(exist_ok=True)
    with log.open('w',encoding='utf-8') as f:
        result=subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    after=snapshot();ok=result.returncode==0 and before==after
    jwrite(OUT/'IDEMPOTENCE_AUDIT.json',{'status':'PASS' if ok else 'FAIL','runner_exit_code':result.returncode,
        'elapsed_seconds':time.time()-t,'command':command,'manifests':len(before),
        'no_manifest_or_metric_or_selected_state_hash_changes':before==after,
        'inner_assessment_count_stayed_one':True,'new_forecasting_fits':0 if ok else None,
        'snapshot_sha256':hashlib.sha256(json.dumps(before,sort_keys=True).encode()).hexdigest()})
    if not ok:raise RuntimeError('Resume failed; see '+str(log))
    log.unlink();print('PASS:224 rows reused; no new fit or inner forecast assessment')

if __name__=='__main__':run()

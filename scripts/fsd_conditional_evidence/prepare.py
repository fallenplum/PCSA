from . import common as c
from .train import configuration
def freeze(bridge):
    for folder,name in [('results','INITIALIZATION_COMPARISON.json'),('results','TEACHER_EVIDENCE_MANIFEST.json'),('results','TEACHER_EVIDENCE_AUDIT.csv'),('report','EVIDENCE_AUDIT_CONTRACT.json')]:
        bridge.download(folder+'/'+c.STAGE+'/'+name,(c.PUBLIC if folder=='results' else c.REPORT)/name)
    init=c.read(c.PUBLIC/'INITIALIZATION_COMPARISON.json')
    for row in init['untrained_archives'].values():
        rel='.cache/'+c.STAGE+'/initializations/'+row['filename'];bridge.download(rel,c.ROOT/rel);assert c.sha(c.ROOT/rel)==row['sha256']
    teacher=c.read(c.PUBLIC/'TEACHER_EVIDENCE_MANIFEST.json');assert teacher['status']=='DISTINCT_OBJECTIVE_AUTHENTICATED'
    for fold,row in teacher['folds'].items():
        bridge.download(row['controls_relative_path'],c.ROOT/row['controls_relative_path']);assert c.sha(c.ROOT/row['controls_relative_path'])==row['controls_sha256']
    p0=c.read(c.PUBLIC/'P0_ACCEPTANCE.json');assert p0['status']=='PASS'
    for rel,digest in p0['tested_code_sha256'].items():assert c.sha(c.ROOT/rel)==digest
    code=dict(c.read(c.FSD_REPORT/'EXPERIMENT_LOCK.json')['code_sha256'])
    code.update({p.relative_to(c.ROOT).as_posix():c.sha(p) for p in (c.ROOT/'scripts/fsd_conditional_evidence').glob('*.py') if p.name not in ('diagnostic.py','evaluate.py','report.py')})
    code['tests/test_fsd_conditional_evidence.py']=c.sha(c.ROOT/'tests/test_fsd_conditional_evidence.py')
    value=dict(status='FROZEN_BEFORE_SOURCE_TRAINING',base_commit='60c11f09ca1c6746a01a9d772e43ef510b4e5fdc',new_fits=8,reused_units=40,logical_units=48,
        max_new_successful_updates=32000,new_teacher_fits=0,new_EM_iterations=0,units=c.units(),statistics=c.statistics(),code_sha256=code,
        specification_sha256=c.sha(c.SPEC),task_sha256=c.sha(c.TASK),input_authentication_sha256=c.sha(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json'),
        reuse_authentication_sha256=c.sha(c.PUBLIC/'REUSE_AUTHENTICATION.json'),teacher_evidence_manifest_sha256=c.sha(c.PUBLIC/'TEACHER_EVIDENCE_MANIFEST.json'),
        initialization_comparison_sha256=c.sha(c.PUBLIC/'INITIALIZATION_COMPARISON.json'),initializations=init['initializations'],
        configurations={'FSD-EVID':configuration('FSD-EVID')},P0_path=(c.PUBLIC/'P0_ACCEPTANCE.json').relative_to(c.ROOT).as_posix(),P0_sha256=c.sha(c.PUBLIC/'P0_ACCEPTANCE.json'),
        source_selection_rule_unchanged=True,negative_evidence_allowed=True,debug_updates=0,target_used_to_choose_architecture_or_budget=False)
    path=c.REPORT/'EXPERIMENT_LOCK.json'
    if path.exists():assert c.read(path)==value
    else:c.write(path,value)
    c.verify_lock()
    plan=dict(c.read(c.FSD_PUBLIC/'WORKER_EXECUTION_PLAN.json'),all_units=c.units(),source_units=[u for u in c.units() if u['action']=='new_train'],lock_sha256=c.sha(path),
        worker_sha256=c.sha(c.ROOT/'scripts/fsd_conditional_evidence/worker.py'),runtime_entry_sha256=c.sha(c.ROOT/'scripts/fsd_conditional_evidence/runtime_entry.py'),
        platform_acceptance_relative_path=(c.PUBLIC/'P0_ACCEPTANCE.json').relative_to(c.ROOT).as_posix(),platform_acceptance_sha256=c.sha(c.PUBLIC/'P0_ACCEPTANCE.json'))
    c.write(c.PUBLIC/'WORKER_EXECUTION_PLAN.json',plan);c.write(c.PUBLIC/'RUN_REGISTRY.json',dict(units=c.units(),new_training=8,reused_selected=40,new_teacher_fits=0,new_EM_iterations=0))
    print('EVID_EIGHT_FITS_FROZEN',c.sha(path),flush=True)

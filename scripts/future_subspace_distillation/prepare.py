"""Freeze teacher, initialization, data, training and the finite dispatch registry."""
from . import common as c
from .train import configuration

def freeze(bridge):
    names=('INITIALIZATION_COMPARISON.json','TEACHER_FIT_MANIFEST.json','TEACHER_SUPPORT_SPECTRUM.csv',
        'TEACHER_CODE_SPECTRUM_AND_SUPPORT.csv','TEACHER_MASKED_COMPLETION.csv','TEACHER_COMPUTE_LEDGER.csv')
    for name in names:bridge.download('results/'+c.STAGE+'/'+name,c.PUBLIC/name)
    bridge.download('report/'+c.STAGE+'/TEACHER_FIT_LOCK.json',c.REPORT/'TEACHER_FIT_LOCK.json')
    comparison=c.read(c.PUBLIC/'INITIALIZATION_COMPARISON.json')
    for row in comparison['untrained_archives'].values():
        relative='.cache/'+c.STAGE+'/initializations/'+row['filename']
        bridge.download(relative,c.ROOT/relative);assert c.sha(c.ROOT/relative)==row['sha256']
    teacher=c.read(c.PUBLIC/'TEACHER_FIT_MANIFEST.json')
    assert teacher['statistical_fits']==8 and teacher['em_passes']==800
    exceptions={f:teacher['fits'][f]['exception'] for f in c.FOLDS if teacher['fits'][f]['exception'] is not None}
    if exceptions:raise RuntimeError('REGISTERED_TEACHER_EXCEPTION_REQUIRES_REDUCED_DISPATCH:'+str(exceptions))
    # Preserve all eight fitted parameters and the four source-only code caches locally before fitting students.
    for fold in c.FOLDS:
        for filename in ('pilot_visible80.npz','pilot_visible80_receipt.json','pilot_visible80_em_history.json',
            'final_all_source_train.npz','final_all_source_train_receipt.json','final_all_source_train_em_history.json','training_products.npz'):
            relative='.cache/'+c.STAGE+'/teachers/'+fold+'/'+filename
            bridge.download(relative,c.ROOT/relative)
    p0=c.read(c.PUBLIC/'P0_ACCEPTANCE.json');assert p0['status']=='PASS'
    for rel,digest in p0['tested_code_sha256'].items():assert c.sha(c.ROOT/rel)==digest
    code=dict(c.read(c.CLOSURE_REPORT/'EXPERIMENT_LOCK.json')['code_sha256'])
    paths=[p for p in (c.ROOT/'scripts/future_subspace_distillation').glob('*.py') if p.name not in ('evaluate.py','report.py','diagnostic.py')]
    paths += [c.ROOT/'tests/test_future_subspace_distillation.py']
    code.update({p.relative_to(c.ROOT).as_posix():c.sha(p) for p in paths})
    value=dict(status='FROZEN_BEFORE_SOURCE_TRAINING',base_commit='da1f2c562e1fe63c34553ed738442789eef56194',
        new_fits=24,reused_units=16,logical_units=40,max_new_successful_updates=96000,units=c.units(),statistics=c.statistics(),
        specification_sha256=c.sha(c.SPEC),task_sha256=c.sha(c.TASK),
        input_authentication_sha256=c.sha(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json'),
        reuse_authentication_sha256=c.sha(c.PUBLIC/'REUSE_AUTHENTICATION.json'),
        original_model_lock_sha256=c.sha(c.INITIAL_REPORT/'EXPERIMENT_LOCK.json'),
        P0_path=(c.PUBLIC/'P0_ACCEPTANCE.json').relative_to(c.ROOT).as_posix(),P0_sha256=c.sha(c.PUBLIC/'P0_ACCEPTANCE.json'),
        initialization_comparison_sha256=c.sha(c.PUBLIC/'INITIALIZATION_COMPARISON.json'),
        teacher_fit_manifest_sha256=c.sha(c.PUBLIC/'TEACHER_FIT_MANIFEST.json'),teacher_fit_lock_sha256=c.sha(c.REPORT/'TEACHER_FIT_LOCK.json'),
        initializations=comparison['initializations'],configurations={a:configuration(a) for a in c.NEW_ARMS},code_sha256=code,
        analysis_code_separately_locked_before_new_target=True,primary_effect='R(FSD-ISO)-R(FSD-SUB)',
        debug_optimizer_updates=0,target_used_to_choose_architecture_or_budget=False)
    path=c.REPORT/'EXPERIMENT_LOCK.json'
    if path.exists():assert c.read(path)==value
    else:c.write(path,value)
    c.verify_lock()
    previous=c.read(c.CLOSURE_PUBLIC/'WORKER_EXECUTION_PLAN.json')
    plan=dict(previous,all_units=c.units(),source_units=[u for u in c.units() if u['action']=='new_train'],lock_sha256=c.sha(path),
        worker_sha256=c.sha(c.ROOT/'scripts/future_subspace_distillation/worker.py'),
        runtime_entry_sha256=c.sha(c.ROOT/'scripts/future_subspace_distillation/runtime_entry.py'),
        platform_acceptance_relative_path=(c.PUBLIC/'P0_ACCEPTANCE.json').relative_to(c.ROOT).as_posix(),
        platform_acceptance_sha256=c.sha(c.PUBLIC/'P0_ACCEPTANCE.json'))
    c.write(c.PUBLIC/'WORKER_EXECUTION_PLAN.json',plan)
    c.write(c.PUBLIC/'RUN_REGISTRY.json',dict(units=c.units(),new_training=24,fixed_reuse=16,successful_update_cap=96000,teacher_fits=8,teacher_em_passes=800))
    print('FSD_24_NEW_16_REUSED_TEACHERS_FROZEN',c.sha(path),flush=True)

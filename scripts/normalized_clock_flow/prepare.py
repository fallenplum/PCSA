"""Freeze code, initialization, labels and all 24 fits before optimization."""
from . import common as c
from .train import configuration

def freeze(bridge):
    for name in ('INITIALIZER_AUTHENTICATION.json','P0_ACCEPTANCE.json','SOURCE_SHAPE_DESCRIPTION.json'):
        bridge.download('results/'+c.STAGE+'/'+name,c.PUBLIC/name)
    assert c.read(c.PUBLIC/'P0_ACCEPTANCE.json')['status']=='PASS'
    init=c.read(c.PUBLIC/'INITIALIZER_AUTHENTICATION.json')
    for entry in init['untrained_archives'].values():
        relative='.cache/'+c.STAGE+'/initializations/'+entry['filename'];local=c.ROOT/relative
        if not local.exists():bridge.download(relative,local)
        assert c.sha(local)==entry['sha256']
    code={p.relative_to(c.ROOT).as_posix():c.sha(p) for p in (c.ROOT/'scripts/normalized_clock_flow').glob('*.py')}
    code.update({p.relative_to(c.ROOT).as_posix():c.sha(p) for p in (c.ROOT/'tests').glob('test_normalized_clock*.py')})
    value=dict(status='FROZEN_BEFORE_SOURCE_TRAINING',base_commit='28e7fc8ab8280394260d0fb93e26deb2d5756d99',new_fits=24,reused_units=16,logical_units=40,max_new_successful_updates=96000,
        new_teacher_fits=0,new_EM_iterations=0,units=c.units(),statistics=c.statistics(),code_sha256=code,
        specification_sha256=c.sha(c.SPEC),task_sha256=c.sha(c.TASK),input_authentication_sha256=c.sha(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json'),reuse_authentication_sha256=c.sha(c.PUBLIC/'REUSE_AUTHENTICATION.json'),
        initialization_comparison_sha256=c.sha(c.PUBLIC/'INITIALIZER_AUTHENTICATION.json'),initializations=init['initializations'],configurations={a:configuration(a) for a in c.NEW_ARMS},
        P0_sha256=c.sha(c.PUBLIC/'P0_ACCEPTANCE.json'),source_shape_description_sha256=c.sha(c.PUBLIC/'SOURCE_SHAPE_DESCRIPTION.json'),debug_updates=0,target_used_for_architecture_or_budget=False)
    path=c.REPORT/'EXPERIMENT_LOCK.json'
    if path.exists():assert c.read(path)==value
    else:c.write(path,value)
    analysis={p.relative_to(c.ROOT).as_posix():c.sha(p) for p in (c.ROOT/'scripts/normalized_clock_flow').glob('*.py') if p.name in ('diagnostic.py','evaluate.py','report.py')}
    analysis.update({p.relative_to(c.ROOT).as_posix():c.sha(p) for p in (c.ROOT/'tests').glob('test_normalized_clock*.py')})
    c.write(c.REPORT/'ANALYSIS_EXECUTION_LOCK.json',dict(status='FROZEN_BEFORE_SOURCE_TRAINING',new_experiment_lock_sha256=c.sha(path),code_sha256=analysis,target_used_to_choose_analysis=False))
    plan=dict(all_units=c.units(),source_units=[u for u in c.units() if u['action']=='new_train'],lock_sha256=c.sha(path),worker_sha256=c.sha(c.ROOT/'scripts/normalized_clock_flow/worker.py'),runtime_entry_sha256=c.sha(c.ROOT/'scripts/normalized_clock_flow/runtime_entry.py'),
        platform_acceptance_relative_path=(c.PUBLIC/'P0_ACCEPTANCE.json').relative_to(c.ROOT).as_posix(),platform_acceptance_sha256=c.sha(c.PUBLIC/'P0_ACCEPTANCE.json'),
        resource_policy=dict(maximum_workers=8,workers_per_physical_gpu=1,minimum_free_gpu_MiB=8192,minimum_available_host_bytes=16*2**30,minimum_free_disk_bytes=8*2**30,launch_spacing_seconds=2,poll_seconds=2))
    c.write(c.PUBLIC/'WORKER_EXECUTION_PLAN.json',plan);c.write(c.PUBLIC/'RUN_REGISTRY.json',dict(units=c.units(),new_training=24,reused_selected=16,new_teacher_fits=0,new_EM_iterations=0))
    c.verify_lock()
    for relative in code:bridge.upload(c.ROOT/relative,relative)
    for p in (path,c.REPORT/'ANALYSIS_EXECUTION_LOCK.json',c.PUBLIC/'WORKER_EXECUTION_PLAN.json',c.PUBLIC/'INITIALIZER_AUTHENTICATION.json'):
        bridge.upload(p,p.relative_to(c.ROOT).as_posix())
    print('NC_SCIENTIFIC_AND_ANALYSIS_CODE_FROZEN',c.sha(path),flush=True)

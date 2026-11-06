"""Freeze both scientific and analysis implementations before the first formal update."""
from . import common as c
from .train import configuration
def freeze(bridge):
    for p in list((c.ROOT/'scripts/mode_query_flow').glob('*.py'))+list((c.ROOT/'tests').glob('test_mode_query_flow*.py')):
        bridge.upload(p,p.relative_to(c.ROOT).as_posix())
    print(bridge.python("import subprocess,sys\nsubprocess.run([sys.executable,'-m','pytest','-q','tests/test_mode_query_flow_evaluation.py'],check=True)\nprint('MQ_FOUR_ANALYSIS_TESTS_LINUX_PASS_NO_UPDATES')",120),flush=True)
    for name in ('INITIALIZER_AUTHENTICATION.json','P0_ACCEPTANCE.json'):
        bridge.download('results/'+c.STAGE+'/'+name,c.PUBLIC/name)
    p0=c.read(c.PUBLIC/'P0_ACCEPTANCE.json');assert p0['status']=='PASS'
    for rel,h in p0['tested_core_code_sha256'].items():assert c.sha(c.ROOT/rel)==h
    init=c.read(c.PUBLIC/'INITIALIZER_AUTHENTICATION.json')
    for entry in init['untrained_archives'].values():
        rel='.cache/'+c.STAGE+'/initializations/'+entry['filename'];bridge.download(rel,c.ROOT/rel);assert c.sha(c.ROOT/rel)==entry['sha256']
    old=c.read(c.ROOT/'report/fsd_conditional_evidence_v1/EXPERIMENT_LOCK.json')
    initial=dict(init['initializations'])
    for arm in ('PM16','PA16-QUERY'):
        for seed in (3407,2024):initial[arm+'/'+str(seed)]=old['initializations'][arm+'/'+str(seed)]
    code=dict(c.read(c.INITIAL_REPORT/'EXPERIMENT_LOCK.json')['code_sha256'])
    code.update({p.relative_to(c.ROOT).as_posix():c.sha(p) for p in (c.ROOT/'scripts/mode_query_flow').glob('*.py')})
    code.update({p.relative_to(c.ROOT).as_posix():c.sha(p) for p in (c.ROOT/'tests').glob('test_mode_query_flow*.py')})
    value=dict(status='FROZEN_BEFORE_SOURCE_TRAINING',base_commit='ce58641af359def22391ecc5fe7fab74853ded0d',new_fits=16,reused_units=16,logical_units=32,max_new_successful_updates=64000,new_teacher_fits=0,new_EM_iterations=0,units=c.units(),statistics=c.statistics(),code_sha256=code,
        specification_sha256=c.sha(c.SPEC),task_sha256=c.sha(c.TASK),input_authentication_sha256=c.sha(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json'),reuse_authentication_sha256=c.sha(c.PUBLIC/'REUSE_AUTHENTICATION.json'),initialization_comparison_sha256=c.sha(c.PUBLIC/'INITIALIZER_AUTHENTICATION.json'),initializations=initial,configurations={a:configuration(a) for a in c.NEW_ARMS},P0_sha256=c.sha(c.PUBLIC/'P0_ACCEPTANCE.json'),debug_updates=0,target_used_for_architecture_or_budget=False)
    path=c.REPORT/'EXPERIMENT_LOCK.json'
    if path.exists():assert c.read(path)==value
    else:c.write(path,value)
    analysis_paths=[p for p in (c.ROOT/'scripts/mode_query_flow').glob('*.py') if p.name in ('diagnostic.py','evaluate.py','report.py')]+list((c.ROOT/'tests').glob('test_mode_query_flow*evaluation*.py'))
    assert len(analysis_paths)>=4
    c.write(c.REPORT/'ANALYSIS_EXECUTION_LOCK.json',dict(status='FROZEN_BEFORE_SOURCE_TRAINING',new_experiment_lock_sha256=c.sha(path),code_sha256={p.relative_to(c.ROOT).as_posix():c.sha(p) for p in analysis_paths},target_used_to_choose_analysis=False))
    plan=c.read(c.ROOT/'results/fsd_conditional_evidence_v1/WORKER_EXECUTION_PLAN.json')
    plan.update(all_units=c.units(),source_units=[u for u in c.units() if u['action']=='new_train'],lock_sha256=c.sha(path),worker_sha256=c.sha(c.ROOT/'scripts/mode_query_flow/worker.py'),runtime_entry_sha256=c.sha(c.ROOT/'scripts/mode_query_flow/runtime_entry.py'),platform_acceptance_relative_path=(c.PUBLIC/'P0_ACCEPTANCE.json').relative_to(c.ROOT).as_posix(),platform_acceptance_sha256=c.sha(c.PUBLIC/'P0_ACCEPTANCE.json'))
    c.write(c.PUBLIC/'WORKER_EXECUTION_PLAN.json',plan);c.write(c.PUBLIC/'RUN_REGISTRY.json',dict(units=c.units(),new_training=16,reused_selected=16,teacher_fits=0))
    c.verify_lock()
    # P0 and all analysis/scientific files are identical on the execution server.
    for relative in code:bridge.upload(c.ROOT/relative,relative)
    for p in (path,c.REPORT/'ANALYSIS_EXECUTION_LOCK.json',c.PUBLIC/'WORKER_EXECUTION_PLAN.json',c.PUBLIC/'INITIALIZER_AUTHENTICATION.json'):
        bridge.upload(p,p.relative_to(c.ROOT).as_posix())
    print('MQ_ALL_SCIENTIFIC_AND_ANALYSIS_CODE_FROZEN_BEFORE_16_FITS',c.sha(path),flush=True)

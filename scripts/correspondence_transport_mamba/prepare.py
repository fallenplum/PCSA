"""Freeze exactly 24 fresh PG trajectories and sixteen authenticated references."""
from . import common as c
from .train import configuration


def freeze(bridge):
    bridge.download('results/'+c.STAGE+'/INITIALIZATION_COMPARISON.json',c.PUBLIC/'INITIALIZATION_COMPARISON.json')
    bridge.download('results/'+c.STAGE+'/MATCHING_CACHE_MANIFEST.json',c.PUBLIC/'MATCHING_CACHE_MANIFEST.json')
    comparison=c.read(c.PUBLIC/'INITIALIZATION_COMPARISON.json')
    for row in comparison['untrained_archives'].values():
        relative='.cache/'+c.STAGE+'/initializations/'+row['filename']
        bridge.download(relative,c.ROOT/relative)
        assert c.sha(c.ROOT/relative)==row['sha256']
    p0=c.read(c.PUBLIC/'P0_ACCEPTANCE.json');assert p0['status']=='PASS'
    for relative,digest in p0['tested_code_sha256'].items():assert c.sha(c.ROOT/relative)==digest
    code=dict(c.read(c.CLOSURE_REPORT/'EXPERIMENT_LOCK.json')['code_sha256'])
    paths=[p for p in (c.ROOT/'scripts/correspondence_transport_mamba').glob('*.py') if p.name not in ('evaluate.py','report.py','diagnostic.py')]
    paths += [c.ROOT/'tests/test_correspondence_transport_mamba.py']
    code.update({p.relative_to(c.ROOT).as_posix():c.sha(p) for p in paths})
    for relative,digest in code.items():assert c.sha(c.ROOT/relative)==digest,relative
    value=dict(status='FROZEN_BEFORE_SOURCE_TRAINING',base_commit='92f582437882dcfc9a160ba445c819d911e70e94',
        new_fits=24,reused_units=16,logical_units=40,max_new_successful_updates=96000,units=c.units(),
        statistics=c.statistics(),specification_sha256=c.sha(c.SPEC),task_sha256=c.sha(c.TASK),
        input_authentication_sha256=c.sha(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json'),
        reuse_authentication_sha256=c.sha(c.PUBLIC/'REUSE_AUTHENTICATION.json'),
        original_model_lock_sha256=c.sha(c.INITIAL_REPORT/'EXPERIMENT_LOCK.json'),
        P0_path=(c.PUBLIC/'P0_ACCEPTANCE.json').relative_to(c.ROOT).as_posix(),P0_sha256=c.sha(c.PUBLIC/'P0_ACCEPTANCE.json'),
        initialization_comparison_sha256=c.sha(c.PUBLIC/'INITIALIZATION_COMPARISON.json'),
        initializations=comparison['initializations'],configurations={arm:configuration(arm) for arm in ('CT-NODISP','CT-FEAT','CT-FULL')},
        code_sha256=code,analysis_code_separately_locked_before_new_target=True,
        primary_effect='R(CT-FEAT)-R(CT-FULL)',debug_optimizer_updates=0,
        matching_cache_manifest_sha256=c.sha(c.PUBLIC/'MATCHING_CACHE_MANIFEST.json'),target_used_to_choose_architecture_or_budget=False)
    path=c.REPORT/'EXPERIMENT_LOCK.json'
    if path.exists():assert c.read(path)==value
    else:c.write(path,value)
    c.verify_lock()
    previous=c.read(c.CLOSURE_PUBLIC/'WORKER_EXECUTION_PLAN.json')
    plan=dict(previous,all_units=c.units(),source_units=[u for u in c.units() if u['action']=='new_train'],
        lock_sha256=c.sha(path),worker_sha256=c.sha(c.ROOT/'scripts/correspondence_transport_mamba/worker.py'),
        runtime_entry_sha256=c.sha(c.ROOT/'scripts/correspondence_transport_mamba/runtime_entry.py'),
        platform_acceptance_relative_path=(c.PUBLIC/'P0_ACCEPTANCE.json').relative_to(c.ROOT).as_posix(),
        platform_acceptance_sha256=c.sha(c.PUBLIC/'P0_ACCEPTANCE.json'))
    c.write(c.PUBLIC/'WORKER_EXECUTION_PLAN.json',plan)
    c.write(c.PUBLIC/'RUN_REGISTRY.json',dict(units=c.units(),new_training=24,fixed_reuse=16,successful_update_cap=96000))
    print('PG_24_NEW_16_REUSED_FROZEN',c.sha(path),flush=True)

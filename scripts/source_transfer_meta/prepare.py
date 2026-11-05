"""Freeze the sixteen conditional head-meta fits and sixteen old references."""
from . import common as c
from .train import configuration


def freeze(bridge):
    bridge.download('results/'+c.STAGE+'/INITIALIZATION_COMPARISON.json',c.PUBLIC/'INITIALIZATION_COMPARISON.json')
    comparison=c.read(c.PUBLIC/'INITIALIZATION_COMPARISON.json')
    for row in comparison['untrained_archives'].values():
        relative='.cache/'+c.STAGE+'/initializations/'+row['filename']
        bridge.download(relative,c.ROOT/relative)
        assert c.sha(c.ROOT/relative)==row['sha256']
    p0=c.read(c.PUBLIC/'P0_ACCEPTANCE.json');assert p0['status']=='PASS'
    for relative,digest in p0['tested_code_sha256'].items():assert c.sha(c.ROOT/relative)==digest
    code=dict(c.read(c.CLOSURE_REPORT/'EXPERIMENT_LOCK.json')['code_sha256'])
    paths=[p for p in (c.ROOT/'scripts/source_transfer_meta').glob('*.py') if p.name not in ('evaluate.py','report.py','diagnostic.py')]
    paths += [c.ROOT/'tests/test_source_transfer_meta.py']
    code.update({p.relative_to(c.ROOT).as_posix():c.sha(p) for p in paths})
    for relative,digest in code.items():assert c.sha(c.ROOT/relative)==digest,relative
    value=dict(status='FROZEN_BEFORE_SOURCE_TRAINING',base_commit='88304768420ee0291d14e430c07b13415d549d86',
        new_fits=16,reused_units=16,logical_units=32,max_new_successful_updates=64000,max_virtual_inner_steps=64000,units=c.units(),
        statistics=c.statistics(),specification_sha256=c.sha(c.SPEC),task_sha256=c.sha(c.TASK),
        input_authentication_sha256=c.sha(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json'),
        reuse_authentication_sha256=c.sha(c.PUBLIC/'REUSE_AUTHENTICATION.json'),
        original_model_lock_sha256=c.sha(c.INITIAL_REPORT/'EXPERIMENT_LOCK.json'),
        P0_path=(c.PUBLIC/'P0_ACCEPTANCE.json').relative_to(c.ROOT).as_posix(),P0_sha256=c.sha(c.PUBLIC/'P0_ACCEPTANCE.json'),
        initialization_comparison_sha256=c.sha(c.PUBLIC/'INITIALIZATION_COMPARISON.json'),
        initializations=comparison['initializations'],configurations={arm:configuration(arm) for arm in ('PM16-META-DOM','PM16-META-MIX')},
        code_sha256=code,analysis_code_separately_locked_before_new_target=True,
        primary_effect='R(META-MIX)-R(META-DOM)',debug_optimizer_updates=0,
        head_second_order=True,encoder_gradient='base_only',new_deployment_parameters=0,
        grouping_update_convention='zero_based_successful_updates_completed_before_this_step',
        target_used_to_choose_architecture_or_budget=False)
    path=c.REPORT/'EXPERIMENT_LOCK.json'
    if path.exists():assert c.read(path)==value
    else:c.write(path,value)
    c.verify_lock()
    previous=c.read(c.CLOSURE_PUBLIC/'WORKER_EXECUTION_PLAN.json')
    plan=dict(previous,all_units=c.units(),source_units=[u for u in c.units() if u['action']=='new_train'],
        lock_sha256=c.sha(path),worker_sha256=c.sha(c.ROOT/'scripts/source_transfer_meta/worker.py'),
        runtime_entry_sha256=c.sha(c.ROOT/'scripts/source_transfer_meta/runtime_entry.py'),
        platform_acceptance_relative_path=(c.PUBLIC/'P0_ACCEPTANCE.json').relative_to(c.ROOT).as_posix(),
        platform_acceptance_sha256=c.sha(c.PUBLIC/'P0_ACCEPTANCE.json'))
    c.write(c.PUBLIC/'WORKER_EXECUTION_PLAN.json',plan)
    c.write(c.PUBLIC/'RUN_REGISTRY.json',dict(units=c.units(),new_training=16,fixed_reuse=16,successful_update_cap=64000,virtual_step_cap=64000))
    print('SOURCE_TRANSFER_META_16_NEW_16_REUSED_FROZEN',c.sha(path),flush=True)

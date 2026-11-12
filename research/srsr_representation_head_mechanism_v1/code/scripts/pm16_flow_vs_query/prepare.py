"""Freeze the accepted decoder experiment and execute all registered phases."""
from pathlib import Path
import json
from . import common as c
from .transport import Bridge
from .controller import run
from .train import configuration


def freeze(bridge):
    for relative in ('results/'+c.STAGE+'/INITIALIZATION_COMPARISON.json',
        '.cache/'+c.STAGE+'/initializations/QUERY_seed3407.pt',
        '.cache/'+c.STAGE+'/initializations/QUERY_seed2024.pt'):
        bridge.download(relative,c.ROOT/relative)
    p0=c.read(c.PUBLIC/'P0_ACCEPTANCE.json');assert p0['status']=='PASS'
    original=c.read(c.INITIAL_REPORT/'EXPERIMENT_LOCK.json')
    comparison=c.read(c.PUBLIC/'INITIALIZATION_COMPARISON.json')
    code=dict(c.read(c.OLD_REPORT/'EXPERIMENT_LOCK.json')['code_sha256'])
    new_paths=[p for p in (c.ROOT/'scripts/pm16_flow_vs_query').glob('*.py') if p.name not in ('evaluate.py','report.py')]
    new_paths += [c.ROOT/'tests/test_pm16_flow_vs_query.py']
    code.update({p.relative_to(c.ROOT).as_posix():c.sha(p) for p in new_paths})
    for relative,digest in code.items():assert c.sha(c.ROOT/relative)==digest
    initial={}
    for seed in (3407,2024):
        initial['PM16/'+str(seed)]=original['initializations']['PM16/'+str(seed)]
        initial['PM16-QUERY/'+str(seed)]=comparison['query_initializations'][str(seed)]
    lock=dict(status='FROZEN_BEFORE_SOURCE_TRAINING',base_commit='a292a215310ffc80cbf6cd15291741fcc6ea4c28',
        new_fits=8,reused_units=8,logical_units=16,max_new_successful_updates=32000,units=c.units(),
        statistics=c.statistics(),specification_sha256=c.sha(c.SPEC),task_sha256=c.sha(c.TASK),
        input_authentication_sha256=c.sha(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json'),reuse_authentication_sha256=c.sha(c.PUBLIC/'REUSE_AUTHENTICATION.json'),
        original_model_lock_sha256=c.sha(c.INITIAL_REPORT/'EXPERIMENT_LOCK.json'),
        P0_path=(c.PUBLIC/'P0_ACCEPTANCE.json').relative_to(c.ROOT).as_posix(),P0_sha256=c.sha(c.PUBLIC/'P0_ACCEPTANCE.json'),
        initialization_comparison_sha256=c.sha(c.PUBLIC/'INITIALIZATION_COMPARISON.json'),
        initializations=initial,configurations={'PM16-QUERY':configuration('PM16-QUERY')},code_sha256=code,
        analysis_code_separately_locked_before_new_target=True,positive_effect_definition='R(QUERY)-R(FLOW)',
        relative_MAPE_gain_definition='(R(QUERY)-R(FLOW))/R(QUERY)',source_selected_control_fixed=True,
        debug_optimizer_updates=0,target_used_to_choose_architecture_or_budget=False)
    path=c.REPORT/'EXPERIMENT_LOCK.json'
    if path.exists():assert c.read(path)==lock
    else:c.write(path,lock)
    c.verify_lock()
    previous=c.read(c.ROOT/'results/pm16_risk_weighting_v1/WORKER_EXECUTION_PLAN.json')
    plan=dict(previous,all_units=c.units(),source_units=[u for u in c.units() if u['action']=='new_train'],
        lock_sha256=c.sha(path),worker_sha256=c.sha(c.ROOT/'scripts/pm16_flow_vs_query/worker.py'),
        runtime_entry_sha256=c.sha(c.ROOT/'scripts/pm16_flow_vs_query/runtime_entry.py'),
        platform_acceptance_relative_path=(c.PUBLIC/'P0_ACCEPTANCE.json').relative_to(c.ROOT).as_posix(),
        platform_acceptance_sha256=c.sha(c.PUBLIC/'P0_ACCEPTANCE.json'))
    plan_path=c.PUBLIC/'WORKER_EXECUTION_PLAN.json'
    if plan_path.exists():assert c.read(plan_path)==plan
    else:c.write(plan_path,plan)
    c.write(c.PUBLIC/'RUN_REGISTRY.json',dict(units=c.units(),new_training=8,fixed_reuse=8,successful_update_cap=32000))
    print('DECODER_EXPERIMENT_FROZEN',c.sha(path),flush=True)


def main():
    bridge=Bridge()
    try:
        freeze(bridge)
        run(bridge)
    finally:bridge.close()


if __name__=='__main__':main()

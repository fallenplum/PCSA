"""Freeze the finite acceptance, cache identities and exact sixteen-fit budget."""
from pathlib import Path
import json
import shlex

from . import common as c


def run_acceptance(bridge):
    source = '''import pathlib,subprocess,sys,os,json
from scripts.common_flow_state_encoder_factorial.remote_worker import gpu_cards
cards=[r for r in gpu_cards() if r['model']=='NVIDIA RTX A6000' and r['free_MiB']>=4096]
assert cards,'A6000_HEADROOM_REQUIRED'
card=sorted(cards,key=lambda r:(r['utilization_percent'],-r['free_MiB']))[0]
log=pathlib.Path('.cache/frozen_clock_value_v1/acceptance.log')
env=dict(os.environ,CUDA_VISIBLE_DEVICES=card['uuid'],CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUTF8='1')
with log.open('ab',buffering=0) as out:
    p=subprocess.run([sys.executable,'-u','-m','scripts.frozen_clock_value.runtime_entry','--mode','acceptance'],env=env,stdout=out,stderr=subprocess.STDOUT)
print(json.dumps(dict(returncode=p.returncode,gpu_index=card['index'])))
assert p.returncode==0,'FINITE_GPU_ACCEPTANCE_FAILED'
'''
    try:
        print('GPU_ACCEPTANCE', bridge.python(source, 300), flush=True)
    finally:
        for relative in ('.cache/' + c.STAGE + '/acceptance.log',
                         'results/' + c.STAGE + '/P0_ACCEPTANCE.json',
                         'results/' + c.STAGE + '/runtime_actual/ACCEPTANCE_acceptance.json'):
            try:
                bridge.download(relative, c.ROOT / relative)
            except FileNotFoundError:
                pass
    assert c.read(c.PUBLIC / 'P0_ACCEPTANCE.json')['status'] == 'PASS'


def freeze(bridge):
    path = c.REPORT / 'EXPERIMENT_LOCK.json'
    if path.exists():
        return c.verify_lock()
    from .train import configuration
    from .worker import POLICY
    acceptance = c.read(c.PUBLIC / 'P0_ACCEPTANCE.json')
    assert acceptance['status'] == 'PASS' and acceptance['optimizer_updates'] == 0
    assert c.read(c.PUBLIC / 'CACHE_INPUT_GUARD_REVIEW.json')['status'] == 'PASS'
    assert c.read(c.PUBLIC / 'PRETRAIN_VALIDATION.json')['status'] == 'PASS'
    assert len(acceptance['initializations']) == 16
    assert not list((c.PUBLIC / 'fits').glob('*.json'))
    assert not list((c.PUBLIC / 'evaluation_receipts').glob('*.json'))
    new_code = list((c.ROOT / 'scripts/frozen_clock_value').glob('*.py'))
    new_code += list((c.ROOT / 'tests').glob('test_frozen_clock*.py'))
    inherited = acceptance.get('loaded_project_modules_sha256', {})
    code = {p.relative_to(c.ROOT).as_posix(): c.sha(p) for p in new_code}
    for relative, digest in inherited.items():
        assert c.sha(c.ROOT / relative) == digest, relative
        code[relative] = digest
    for relative in ('scripts/normalized_clock_flow/clock.py',
                     'scripts/normalized_clock_flow/losses.py',
                     'scripts/mamba_flow_fair_confirmation/train.py',
                     'scripts/common_flow_state_encoder_factorial/evaluate.py',
                     'scripts/common_flow_state_encoder_factorial/report.py',
                     'scripts/common_flow_state_encoder_factorial/publication.py'):
        code[relative] = c.sha(c.ROOT / relative)
    artifacts = [c.SPEC, c.TASK, c.PUBLIC / 'BASE_CHECKPOINT_AUTHENTICATION.json',
        c.PUBLIC / 'INITIALIZER_AUTHENTICATION.json', c.PUBLIC / 'INPUT_REUSE_AUTHENTICATION.json',
        c.PUBLIC / 'SOURCE_CACHE_AUTHENTICATION.json', c.PUBLIC / 'CACHE_INPUT_GUARD_REVIEW.json',
        c.PUBLIC / 'PRETRAIN_VALIDATION.json', c.PUBLIC / 'P0_ACCEPTANCE.json',
        c.PUBLIC / 'P0_ATTEMPT_HISTORY.json',
        c.PRIVATE / 'BASE_BINDINGS.json', c.PRIVATE / 'INITIALIZER_BINDINGS.json']
    # Binding content uses relative paths and has the same bytes on Windows/Linux.
    for p in (c.PRIVATE / 'base_models').rglob('*'):
        if p.is_file():
            artifacts.append(p)
    artifacts += list((c.PRIVATE / 'initializations').glob('*.pt'))
    source_manifest = c.read(c.PUBLIC / 'SOURCE_CACHE_AUTHENTICATION.json')['manifests']
    for relative, digest in source_manifest.items():
        p = c.ROOT / relative
        assert c.sha(p) == digest
        artifacts.extend((p, p.parent / 'states.npz'))
    lock = dict(status='FROZEN_BEFORE_SOURCE_ADAPTER_TRAINING',
        base_commit='03fc37db2e92f2bbdbfdcc1cf0b20c9350fb1adb',
        new_fits=16, reused_units=8, logical_units=24, max_new_successful_updates=64000,
        units=c.units(), configurations={arm: configuration(arm) for arm in c.NEW_ARMS},
        initializations=acceptance['initializations'],
        code_sha256=code,
        artifact_sha256={p.relative_to(c.ROOT).as_posix(): c.sha(p) for p in set(artifacts)},
        target_scores_used_for_configuration=False, update0_source_selected_allowed=True,
        source_cache_encoding_version=c.read(c.PUBLIC / 'CACHE_INPUT_GUARD_REVIEW.json'),
        formal_optimization_parameters=323, original_frozen_parameters=100525,
        original_base_training_cost_retained_separately=True)
    c.write(path, lock)
    c.verify_lock()
    plan = dict(status='FROZEN', lock_sha256=c.sha(path),
        worker_sha256=c.sha(c.ROOT / 'scripts/frozen_clock_value/worker.py'),
        runtime_entry_sha256=c.sha(c.ROOT / 'scripts/frozen_clock_value/runtime_entry.py'),
        platform_acceptance_relative_path='results/' + c.STAGE + '/P0_ACCEPTANCE.json',
        platform_acceptance_sha256=c.sha(c.PUBLIC / 'P0_ACCEPTANCE.json'),
        all_units=c.units(), source_units=[u for u in c.units() if u['action'] == 'new_train'],
        resource_policy=POLICY, source_before_diagnostics_before_target=True)
    c.write(c.PUBLIC / 'WORKER_EXECUTION_PLAN.json', plan)
    for relative in code:
        bridge.upload(c.ROOT / relative, relative)
    for relative in lock['artifact_sha256']:
        # Source state arrays/manifests are already on the server and are checked there.
        if relative.startswith('.cache/' + c.STAGE + '/base_cache/'):
            continue
        bridge.upload(c.ROOT / relative, relative)
    bridge.upload(path, path.relative_to(c.ROOT).as_posix())
    bridge.upload(c.PUBLIC / 'WORKER_EXECUTION_PLAN.json', 'results/' + c.STAGE + '/WORKER_EXECUTION_PLAN.json')
    print('REMOTE_LOCK', bridge.python('from scripts.frozen_clock_value import common as c; c.verify_lock(); print("FNC_FROZEN_16_FITS_64000_UPDATES")', 120), flush=True)
    return lock

"""Freeze P1 only after real data/engineering/source-learning gates pass."""
from __future__ import annotations
import argparse
import subprocess
from hcld_common import *


def git(*args):return subprocess.run(['git',*args],cwd=ROOT,check=True,capture_output=True,text=True).stdout.strip()


def create_lock():
    path=ROOT/'configs/HCLD_EXECUTION_LOCK.json'
    if path.exists():raise RuntimeError('Existing execution lock cannot be overwritten')
    data=read_json(REPORT/'DATA_CONTRACT.json');debug=read_json(REPORT/'P0_SOURCE_LEARNING.json')
    profile=read_json(REPORT/'BATCH32_PROFILE.json');tests=read_json(REPORT/'P0_VERIFICATION.json')
    if data.get('status')!='PASS' or not data.get('prefix_causality_verified'):
        raise RuntimeError('C data contract not passed')
    if debug.get('status')!='PASS_SOURCE_LEARNABILITY_ONLY' or debug.get('debug_fits')!=7:
        raise RuntimeError('Seven real source eight-cell learning checks not passed')
    if tests.get('status')!='PASS_P0_READY_FOR_REGISTRATION':raise RuntimeError('P0 verification not passed')
    if profile['status']!='PASS_SYNTHETIC_ONLY' or any(r['effective_batch_training']['microbatch']!=32 for r in profile['models']):
        raise RuntimeError('All-model physical32 profile not passed')
    patch_path=REPORT/'REGISTRATION_SOURCE_DIFF.patch'
    patch=subprocess.run(['git','diff','--binary','b547f8bb5f4a78ca3c9656c765537099741ccace','--',
        'scripts/*hcld*.py','src/models/hcld','tests/test_hcld*.py','configs/HCLD_IMPLEMENTATION_SCOPE.json','experiment_packages/hcld_v1'],
        cwd=ROOT,check=True,capture_output=True).stdout
    patch_path.write_bytes(patch)
    value=dict(status='LOCKED_PENDING_REMOTE_REGISTRATION',study='HCLD_C_V1_P1',revision='C01',
        base_review=BASE,parent_engineering_commit='b547f8bb5f4a78ca3c9656c765537099741ccace',
        git_head_before_lock=git('rev-parse','HEAD'),branch=git('branch','--show-current'),
        source_diff_from_engineering_path=str(patch_path.relative_to(ROOT)),source_diff_from_engineering_sha256=sha(patch_path),
        required_repository='fallenplum/PCSA',source_sha256=source_hashes(),
        data_contract_sha256=sha(REPORT/'DATA_CONTRACT.json'),
        p0_sha256={name:sha(REPORT/name) for name in ('P0_SOURCE_LEARNING.json','P0_VERIFICATION.json','PACKAGE_COMPLETE_RECEIPT.json','BATCH32_PROFILE.json','MATRIX_CONV_MAC_COUNTS.json')},
        tasks=TASKS,variants=VARIANTS,seeds=SEEDS,formal_units=56,historical_fit_reuse=0,
        training=dict(max_epochs=300,minimum_epochs=80,patience=40,effective_batch=32,microbatch=32,
            gradient_accumulation=1,evaluation_batch=32,lr=3e-4,weight_decay=1e-4,clip=1.,cache_on_device=True,
            precision='FP32',tf32=False,warmup_H_FULL_epochs=30,joint_aux_soh=.1,joint_aux_raw=.1,
            B_BMF_native=dict(lr=1.5e-4,weight_decay=0.,recovery=100.,alignment=10.,life=0.)),
        implementation_scope=read_json(ROOT/'configs/HCLD_IMPLEMENTATION_SCOPE.json'),
        source_selection='full supported future per-battery MAPE then equal-domain mean; H_FULL eligible epoch31+',
        query_loss='128 query np.rint(float64 linspace100..4999); valid-point MSE in encoded SOH',
        inner_barrier='all56 source fits complete and selected checkpoint hashes sealed; source-only B_ENS a chosen before inner',
        command_sequence=['run_hcld.py source-matrix','finalize_hcld.py barrier','finalize_hcld.py inner','finalize_hcld.py summary','verify_hcld.py final'],
        ensemble=dict(weights=[0.,.25,.5,.75,1.],rule='task-level a across two seeds source-validation mean domain-MAPE; a*B_S+(1-a)*B_R; ties smallest a',
            neural_fits=0,inference_models=2),
        post_inner_scientific_changes_authorized=False,P2_P3_or_third_seed_automatic=False,outer_access_authorized=False,
        historical_domains_remain_development_exposed=True)
    write_json(path,value);print('LOCK_CREATED',sha(path))


def remote_receipt():
    lock=ROOT/'configs/HCLD_EXECUTION_LOCK.json';branch=git('branch','--show-current');head=git('rev-parse','HEAD')
    value=git('ls-remote','https://github.com/fallenplum/PCSA.git','refs/heads/'+branch).split()
    if not value or value[0]!=head:raise RuntimeError('Remote SHA does not equal current registration commit')
    # The lock must actually belong to the published commit, not just the disk.
    published=subprocess.run(['git','show',head+':configs/HCLD_EXECUTION_LOCK.json'],cwd=ROOT,check=True,capture_output=True).stdout
    if hashlib.sha256(published).hexdigest()!=sha(lock):raise RuntimeError('Published lock bytes mismatch')
    receipt=dict(remote_verified=True,repository='https://github.com/fallenplum/PCSA',branch=branch,
        remote_registration_commit=head,execution_lock_sha256=sha(lock),remote_head_sha256=value[0],
        formal_fits_at_registration=0,inner_evaluations=0,outer_evaluations=0)
    write_json(REPORT/'EXECUTION_REMOTE_RECEIPT.json',receipt);print('REMOTE_REGISTRATION_VERIFIED',head)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('lock','remote-receipt'));a=p.parse_args()
    create_lock() if a.action=='lock' else remote_receipt()

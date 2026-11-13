"""Prepare, freeze, run twelve source trajectories, seal, then score once."""
from __future__ import annotations
import gc
import re
import subprocess
import sys
import traceback

import numpy as np
import torch

from . import common as c, data, publication, train


def environment():
    import platform
    import einops
    import pytest
    return dict(python=platform.python_version(), torch=torch.__version__,
        numpy=np.__version__, einops=einops.__version__, pytest=pytest.__version__,
        cuda=torch.version.cuda, gpu_name=torch.cuda.get_device_name(0),
        gpu_total_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
        torch_cpu_threads=torch.get_num_threads(), cudnn_deterministic=True,
        cudnn_benchmark=False, matmul_TF32=False, cudnn_TF32=False,
        device_policy='one_formal_unit_at_a_time;in_process_loader_workers0')


def code_paths():
    paths = [c.ROOT/'scripts/run_mamba_flow_fair_confirmation.py', c.ROOT/'configs/baselines.json']
    paths += list((c.ROOT/'scripts/mamba_flow_fair_confirmation').glob('*.py'))
    paths += list((c.ROOT/'tests').glob('test_mamba_flow_fair_*.py'))
    # Bind all inherited computational dependencies already authenticated in
    # the prior study, not merely the newly written runner.
    for lock in (c.ATTR_REPORT/'EXPERIMENT_LOCK.json', c.EPO_REPORT/'EXPERIMENT_LOCK.json'):
        paths += [c.ROOT/rel for rel in c.read(lock)['code_sha256']]
    return sorted(set(paths))


def verify_lock():
    lock = c.read(c.LOCK)
    c.require(c.sha(c.CONFIG) == lock['config_sha256'], 'FAIR_CONFIG_CHANGED')
    for rel, digest in lock['code_sha256'].items():
        c.require(c.sha(c.ROOT/rel) == digest, 'FROZEN_FAIR_CODE_CHANGED_'+rel)
    for rel, digest in lock['document_sha256'].items():
        c.require(c.sha(c.ROOT/rel) == digest, 'FROZEN_FAIR_DOCUMENT_CHANGED_'+rel)
    c.require(c.sha(c.PUBLIC/'INPUT_EQUIVALENCE.json') == lock['input_equivalence_sha256'],
        'FROZEN_INPUT_EQUIVALENCE_CHANGED')
    c.require(c.sha(c.PUBLIC/'REUSE_AUTHENTICATION.json') == lock['reuse_authentication_sha256'],
        'FROZEN_REUSE_AUTHENTICATION_CHANGED')
    for name,key in (('LOSS_SCALE_TESTS.json','loss_scale_tests_sha256'),
            ('EXECUTION_ENVIRONMENT.json','execution_environment_sha256'),
            ('SYNTHETIC_PROFILE.json','synthetic_profile_sha256')):
        c.require(c.sha(c.PUBLIC/name)==lock[key],'FROZEN_ACCEPTANCE_OR_ENVIRONMENT_CHANGED_'+name)
    data.verify_reuse(full=False)
    return lock


def prepare():
    if c.LOCK.exists():
        return verify_lock()
    from .models import build
    from scripts.signal_only_4lodo_epo.train import state_hash
    c.require(publication.git('branch','--show-current') == c.BRANCH
        and publication.git('rev-parse','HEAD') == c.BASE, 'EXACT_BASE_AND_ISOLATED_BRANCH_REQUIRED')
    for root in (c.PRIVATE,c.PUBLIC,c.REPORT):
        root.mkdir(parents=True,exist_ok=True)
    source = c.ROOT.parent/'CODEX_TASK_PCSA_MAMBA_FLOW_FAIR_CONFIRMATION_20261030.md'
    (c.REPORT/'TASK_SPEC.md').write_text(source.read_text(encoding='utf-8-sig'),
        encoding='utf-8',newline='\n')
    if not (c.PUBLIC/'INPUT_EQUIVALENCE.json').exists():
        data.prepare_reuse()
    data.verify_reuse(full=True)
    profile_file=c.PRIVATE/'SYNTHETIC_FULL_MODEL_PROFILE.json'
    profile=c.read(profile_file)
    c.require(profile['status'].startswith('PASS')
        and len(profile['rows'])==3 and {r['arm'] for r in profile['rows']}==set(c.ARMS)
        and sum(r['optimizer_attempts'] for r in profile['rows'])==3
        and profile['real_data_reads']==0 and profile['real_data_optimizer_updates']==0,
        'SYNTHETIC_FULL_MODEL_PROFILE_REQUIRED_BEFORE_FREEZE')
    test_log = c.PRIVATE/'FINAL_SYNTHETIC_ACCEPTANCE.log'
    test_paths = sorted((c.ROOT/'tests').glob('test_mamba_flow_fair_*.py'))
    with test_log.open('w',encoding='utf-8',newline='\n') as stream:
        result = subprocess.run([sys.executable,'-m','pytest','-q',
            *[p.relative_to(c.ROOT).as_posix() for p in test_paths],
            '--basetemp=.cache/mamba_flow_fair_confirmation_v1/t'],
            cwd=c.ROOT,stdout=stream,stderr=subprocess.STDOUT)
    c.require(result.returncode == 0, 'FINAL_FAIR_SYNTHETIC_ACCEPTANCE_FAILED')
    log_text = test_log.read_text(encoding='utf-8')
    passed = re.findall(r'(\d+) passed',log_text)
    c.require(bool(passed),'NO_SYNTHETIC_PASS_COUNT')
    initializations = {}
    for arm in c.ARMS:
        model, metadata = build(arm,42,device='cpu')
        initializations[arm] = dict(metadata,state_sha256=state_hash(model.state_dict()))
        del model
        gc.collect()
    configuration = dict(stage=c.STAGE,base_commit=c.BASE,branch=c.BRANCH,
        units=c.units(),seed=42,new_formal_trajectories=12,new_ridge_fits=0,
        models={arm:train.configuration(arm) for arm in c.ARMS},fold_counts=c.COUNTS,
        input_contract='same_first100_provided_records_VIQ_and_point_valid_only',
        all_model_outputs_are_encoded=True,
        task_native_B0_phrase_correction='fixed_B0_returns_encoded_queries_and_anchor;no_extra_conversion',
        common_loss='masked_query_encoded_MSE_plus_masked_anchor_encoded_MSE;separate_effective_batch_denominators;weights1',
        native_evaluation='FP32(.8+.2*encoded);metrics_accumulate_FP64',
        effective_batch=32,successful_update_cap=4000,validation_successful_update_interval=100,
        initial_state_is_checkpoint_candidate=False,
        early_stopping='reset_counter_at_update1500;then10_consecutive_nonimproving_validations;earliest2500',
        selection='source_val_full_point_weighted_native_MAPE;improvement_gt1e-12;earliest_tie',
        future_queries=c.queries().tolist(),
        inference_rule='fixed128_queries_interpolated_to_original5000_records;no_clipping_or_offset',
        original_direct_heads_retained=True,B0_flow_head_unchanged=True,
        BMF_original_auxiliary='source_train_only;100*dense_point_weighted_recovery_encoded_MSE+10*sample_mean_alignment',
        remaining_differences=['head','parameter_count','learning_rate','weight_decay','dropout',
            'BMF_auxiliary','B0_FP32_vs_adapters_FP16','initialization_and_optimization_path'],
        shuffle='epoch_seeded_permutation_shared_across_methods;tail_real_size;no_filling_duplicates',
        target_readout='only_after_all12_source_selection_receipts_sealed',
        source_validation_appearances=191,source_validation_distinct_provided_ids=56,
        target_distinct_provided_ids=337,target_historically_exposed=True,
        new_real_debug_fits=0,new_real_debug_optimizer_updates=0,
        main_comparisons=['B0-FAIR_vs_CPTransformer-VIQ-FAIR','B0-FAIR_vs_BatteryMFormer-VIQ-FAIR'],
        primary='per_cell_then_equal_source_within_fold;then_four_folds_equal_weight',
        secondary='target_all337_cells_equal_weight;source191_appearances_not_independent',
        domain_removal_sensitivity='four_descriptive_three_domain_means;never_delete_primary_domain',
        dominance_description='positive_main_gain_and_all_four_leave_one_domain_out_gains;no_target_reselection',
        next_model_search_or_additional_seeds_authorized=False,stop_after_report=True)
    c.write(c.CONFIG,configuration)
    acceptance = dict(status='PASS',tests_passed=int(passed[-1]),tests_failed=0,
        private_log_sha256=c.sha(test_log),real_data_optimizer_updates=0,
        input_kind='synthetic_only',source_native_error_example=.02,
        corresponding_encoded_error=.1,
        required_assertions=['future_and_anchor_encoded_weight1','effective_batch_microbatch_denominators',
            'masked_NaN_safe_backward','anchor_coordinate100','same_original_initialization',
            'successful_update_schedule_and_journal_recovery'])
    c.write(c.PUBLIC/'LOSS_SCALE_TESTS.json',acceptance)
    c.write(c.PUBLIC/'EXECUTION_ENVIRONMENT.json',environment())
    c.write(c.PUBLIC/'SYNTHETIC_PROFILE.json',dict(status='PASS_WITH_RECORDED_ENGINEERING_FIX',
        private_profile_sha256=c.sha(profile_file),synthetic_optimizer_attempts=3,
        successful_synthetic_updates=sum(r['successful_updates'] for r in profile['rows']),
        amp_skipped_synthetic_updates=sum(r['amp_skipped_updates'] for r in profile['rows']),
        real_data_reads=0,real_data_optimizer_updates=0,formal_trajectories_started=0,
        CP_same_logical_attempt_recovery_materializations=1,synthetic_weights_discarded=True,
        diagnostic_index_failure_and_fix_retained=True,
        CP_original_failed_context_poststep_state_not_available_for_bitwise_comparison=True,
        journal_recovery_bitwise_evidence='separate_synthetic_CPU_CUDA_tests;full_model_original_gradient_intent_recovery',
        rows=[{key:r[key] for key in ('arm','status','optimizer_attempts','successful_updates',
            'amp_skipped_updates','parameters','peak_gpu_allocated_bytes','peak_gpu_reserved_bytes',
            'forward_backward_seconds','intent_bytes','intent_write_seconds','commit_seconds',
            'journal_seconds') if key in r} for r in profile['rows']]))
    docs = [p for p in c.REPORT.glob('*') if p.is_file() and p!=c.LOCK]
    lock = dict(status='FROZEN_BEFORE_ANY_NEW_REAL_UPDATE',base_commit=c.BASE,
        config_sha256=c.sha(c.CONFIG),initializations=initializations,
        code_sha256={p.relative_to(c.ROOT).as_posix():c.sha(p) for p in code_paths()},
        document_sha256={p.relative_to(c.ROOT).as_posix():c.sha(p) for p in docs},
        loss_scale_tests_sha256=c.sha(c.PUBLIC/'LOSS_SCALE_TESTS.json'),
        input_equivalence_sha256=c.sha(c.PUBLIC/'INPUT_EQUIVALENCE.json'),
        reuse_authentication_sha256=c.sha(c.PUBLIC/'REUSE_AUTHENTICATION.json'),
        execution_environment_sha256=c.sha(c.PUBLIC/'EXECUTION_ENVIRONMENT.json'),
        synthetic_profile_sha256=c.sha(c.PUBLIC/'SYNTHETIC_PROFILE.json'),
        formal_trajectory_maximum=12,successful_update_maximum=48000,
        new_real_debug_fits=0,new_real_debug_optimizer_updates=0,created_unix=c.now())
    c.write(c.LOCK,lock,exclusive=True)
    return lock


def status(stage,active=None,row=None):
    receipts=[c.read(p) for p in sorted((c.PUBLIC/'fits').glob('*.json'))]
    value=dict(status=stage,active_unit=active,new_neural_complete=len(receipts),
        new_neural_expected=12,failed_units=len(list((c.PUBLIC/'failures').glob('*.json'))),
        formal_successful_updates_completed_units=sum(r['optimizer_updates'] for r in receipts),
        new_target_results_created=(c.PUBLIC/'TARGET_RESULTS.json').exists(),updated_unix=c.now())
    if row is not None:
        for key in ('optimizer_updates','optimizer_attempts','selected_update','successful_updates',
                'best_update','stale','sample_presentations','seconds'):
            if key in row:
                value['active_'+key]=row[key]
    c.write(c.PUBLIC/'RUN_STATUS.json',value)


def source_seal():
    receipts={}
    for unit in c.units():
        path=c.PUBLIC/'fits'/(unit['name']+'.json')
        value=c.read(path)
        c.require(value['status']=='COMPLETE' and value['lock_sha256']==c.sha(c.LOCK),
            'INCOMPLETE_FAIR_SOURCE_SELECTION')
        receipts[unit['name']]=c.sha(path)
    value=dict(status='ALL_12_SOURCE_SELECTIONS_SEALED',lock_sha256=c.sha(c.LOCK),
        unit_receipts=receipts,new_target_scored_at_seal=False)
    path=c.PUBLIC/'SOURCE_SELECTION_SEAL.json'
    if path.exists():
        c.require(c.read(path)==value,'SOURCE_SELECTION_SEAL_CHANGED')
    else:
        c.write(path,value,exclusive=True)
    return path


def target_unit(unit,pack,seal):
    from .models import build
    from scripts.signal_only_4lodo_epo import metrics
    name=unit['name']
    destination=c.PRIVATE/'target'/(name+'.npz')
    receipt_path=c.PUBLIC/'target_receipts'/(name+'.json')
    if receipt_path.exists():
        old=c.read(receipt_path)
        c.require(old['source_seal_sha256']==c.sha(seal)
            and old['archive_sha256']==c.sha(destination),'TARGET_REUSE_IDENTITY_CHANGED')
        return old
    source=c.read(c.PUBLIC/'fits'/(name+'.json'))
    weight=c.PRIVATE/'fits'/name/'selected.pt'
    c.require(c.sha(weight)==source['selected_checkpoint_sha256'],'SELECTED_CHECKPOINT_CHANGED')
    model,_=build(unit['arm'],42,device='cuda')
    saved=torch.load(weight,map_location='cuda',weights_only=False)
    model.load_state_dict(saved['model'],strict=True)
    outputs=train.predict(model,pack)
    legal,cells=metrics.score(outputs['prediction'],pack['target_encoded'],pack['score_mask'],
        pack['domains'],pack['ids'])
    legacy,_=metrics.score(outputs['prediction'],pack['target_encoded'],pack['legacy_score_mask'],
        pack['domains'],pack['ids'])
    c.save_npz(destination,**outputs,target_encoded=pack['target_encoded'],score_mask=pack['score_mask'],
        legacy_score_mask=pack['legacy_score_mask'],ids=pack['ids'],domains=pack['domains'])
    c.write(c.PRIVATE/'target'/(name+'_per_cell.json'),cells)
    receipt=dict(status='COMPLETE',unit=unit,scores=legal,legacy_scores=legacy,
        archive_sha256=c.sha(destination),source_seal_sha256=c.sha(seal),
        selected_checkpoint_sha256=source['selected_checkpoint_sha256'],
        source_only_selection=True,post_target_model_changes=False)
    c.write(receipt_path,receipt,exclusive=True)
    del model,saved
    gc.collect()
    torch.cuda.empty_cache()
    return receipt


def settings():
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False


def run_all():
    settings()
    c.require(torch.cuda.is_available(),'CUDA_REQUIRED')
    if (c.PUBLIC/'COMPLETE.json').exists():
        verify_lock()
        return c.read(c.PUBLIC/'COMPLETE.json')
    prepare()
    for fold in c.FOLDS:
        verify_lock()
        tr,va=data.load(fold,'train'),data.load(fold,'val')
        for unit in [u for u in c.units() if u['fold']==fold]:
            if (c.PUBLIC/'failures'/(unit['name']+'.json')).exists():
                continue
            verify_lock()
            status('SOURCE_TRAINING',unit['name'])
            try:
                train.fit(unit,tr,va,c.sha(c.LOCK),
                    on_validation=lambda u,row:status('SOURCE_TRAINING',u['name'],row),
                    on_step=lambda u,row:status('SOURCE_TRAINING',u['name'],row)
                        if row['attempt']%10==0 else None)
            except Exception as error:
                c.write(c.PRIVATE/'failures'/(unit['name']+'.json'),
                    dict(unit=unit,error=str(error),traceback=traceback.format_exc(),
                        fresh_restart_not_authorized=True))
                c.write(c.PUBLIC/'failures'/(unit['name']+'.json'),
                    dict(unit=unit,status='FAILED_RETAINED',error_type=type(error).__name__))
                print('FORMAL_UNIT_FAILED_RETAINED',unit['name'],type(error).__name__,flush=True)
        del tr,va
        gc.collect()
        torch.cuda.empty_cache()
    if list((c.PUBLIC/'failures').glob('*.json')):
        status('PARTIAL_FAILURES_NO_NEW_TARGET_READOUT')
        raise RuntimeError('FAIR_FORMAL_FAILURES_RETAINED_NO_NEW_TARGET_READOUT')
    seal=source_seal()
    results=[]
    for fold in c.FOLDS:
        verify_lock()
        status('TARGET_READOUT',fold)
        pack=data.load(fold,'test',source_selection_seal=seal)
        for unit in [u for u in c.units() if u['fold']==fold]:
            results.append(target_unit(unit,pack,seal))
        del pack
        gc.collect()
        torch.cuda.empty_cache()
    c.write(c.PUBLIC/'TARGET_RESULTS.json',results)
    from . import replay,report
    replay.run()
    report.generate()
    status('COMPLETE_VERIFIED')
    return c.read(c.PUBLIC/'COMPLETE.json')

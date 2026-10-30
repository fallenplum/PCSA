"""Finite P0 plus eight-fit source-selection / target-readout sequence."""
from __future__ import annotations
import gc
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import numpy as np
import torch
from . import common as c, data, train, publication
from scripts.signal_only_4lodo_epo import metrics

def code_paths():
    paths = [c.ROOT / 'scripts/run_viq4lodo_baselines_attribution.py',
        c.ROOT / 'scripts/run_paper_cell.py', c.ROOT / 'configs/baselines.json']
    paths.extend(sorted((c.ROOT / 'scripts/viq4lodo_baselines_attribution').glob('*.py')))
    paths.extend(sorted((c.ROOT / 'tests').glob('test_viq4lodo_*.py')))
    paths.extend(sorted((c.ROOT / 'baselines/BatteryMFormer').rglob('*.py')))
    return sorted(set(paths))

def verify_lock():
    lock = c.read(c.LOCK)
    c.require(c.sha(c.CONFIG) == lock['config_sha256'], 'NEW_CONFIG_CHANGED')
    for rel, digest in lock['code_sha256'].items():
        c.require(c.sha(c.ROOT / rel) == digest, 'NEW_FROZEN_CODE_CHANGED_' + rel)
    for rel, digest in lock['document_sha256'].items():
        c.require(c.sha(c.ROOT / rel) == digest, 'NEW_FROZEN_DOCUMENT_CHANGED_' + rel)
    data.verify_prior()
    return lock

def prepare():
    if c.LOCK.exists():
        return verify_lock()
    from .adapters import build
    c.require(publication.git('branch', '--show-current') == c.BRANCH
        and publication.git('rev-parse', 'HEAD') == c.BASE, 'EXACT_BASE_AND_NEW_BRANCH_REQUIRED')
    for root in (c.PRIVATE, c.PUBLIC, c.REPORT):
        root.mkdir(parents=True, exist_ok=True)
    task = c.ROOT.parent / 'CODEX_TASK_PCSA_VIQ4LODO_BASELINES_AND_ATTRIBUTION_V1.md'
    (c.REPORT / 'TASK_DESIGN.md').write_text(task.read_text(encoding='utf-8-sig'),
        encoding='utf-8', newline='\n')
    data.reuse_inventory()
    log = c.PRIVATE / 'SYNTHETIC_ACCEPTANCE.log'
    started = time.perf_counter()
    tests = sorted((c.ROOT / 'tests').glob('test_viq4lodo_*.py'))
    with log.open('w', encoding='utf-8', newline='\n') as stream:
        result = subprocess.run([sys.executable, '-m', 'pytest', '-q',
            *[p.relative_to(c.ROOT).as_posix() for p in tests],
            '--basetemp=.cache/viq4lodo_baselines_attribution_v1/final_acceptance'],
            cwd=c.ROOT, stdout=stream, stderr=subprocess.STDOUT)
    c.require(result.returncode == 0, 'NEW_SYNTHETIC_ACCEPTANCE_FAILED')
    import re
    counts = re.findall(r'(\d+) passed', log.read_text(encoding='utf-8'))
    c.require(bool(counts), 'NEW_ACCEPTANCE_COUNT_MISSING')
    profile = c.read(c.PRIVATE / 'SYNTHETIC_PROFILE.json')
    c.require(profile['status'] == 'PASS'
        and profile['adapters_sha256'] == c.sha(c.ROOT / 'scripts/viq4lodo_baselines_attribution/adapters.py')
        and profile['train_sha256'] == c.sha(c.ROOT / 'scripts/viq4lodo_baselines_attribution/train.py')
        and all(row['microbatch'] == train.MICROBATCH for row in profile['rows']),
        'SYNTHETIC_PROFILE_MUST_MATCH_FINAL_ADAPTER_AND_TRAIN_CODE')
    initializations = {}
    for arm in c.ARMS:
        model, metadata = build(arm, 42, device='cpu')
        initializations[arm] = {**metadata, 'state_sha256': train.state_hash(model.state_dict())}
        del model
        gc.collect()
    configuration = {'stage': c.STAGE, 'base_commit': c.BASE, 'branch': c.BRANCH,
        'units': c.units(), 'new_neural_fit_maximum': 8, 'new_ridge_fits': 0,
        'seed': 42, 'fold_counts': c.COUNTS,
        'models': {arm: train.configuration(arm) for arm in c.ARMS},
        'task': 'first100_provided_records_VIQ_and_point_valid_only',
        'no_input_fields': ['SOH', 'SOH100', 'cycle_features', 'metadata', 'EOL', 'future_length', 'source_id'],
        'reuse_prior_lock_sha256': data.PRIOR_LOCK_SHA,
        'reuse_prior_data_manifest_sha256': data.PRIOR_MANIFEST_SHA,
        'fixed_queries': c.queries().tolist(),
        'native_conversion': 'float32(.8)+float32(.2)*encoded; native_metrics_accumulate_FP64',
        'future_main_loss': 'masked_encoded_MSE_fixed128; effective_batch_supported_query_denominator',
        'anchor_loss': 'native_MSE_weight1_on_original_head_record100; state1_only; no_true_anchor_input',
        'known_EPO_objective_difference': 'old_anchor_encoded; new_task_anchor_native=.04*encoded',
        'BMF_auxiliary': 'original_training_only_100*masked_dense_recovery_encoded_MSE+10*sample_mean_embedding_alignment;life0',
        'new_common_supervision_vs_BMF_auxiliary': 'future_query128_and_anchor_separate_from_original_dense_recovery',
        'prediction': 'retain_original_5000_head_and_raw_outputs; select128_and_interpolate_for_primary_score',
        'unsupervised_output_rows': '4871_rows_not_directly_main_supervised; excluded_from_primary_interpolation',
        'selection': 'source_val_K100_full_point_weighted_native_MAPE; strict_gt1e-12_improvement_earliest_tie',
        'primary': 'per_cell_macro_then_equal_source;four_target_folds_equal_weight',
        'optimizer': 'original_actual_AdamW;constantlr;FP16_GradScaler;no_actual_gradient_clipping',
        'effective_batch': {'CPTransformer-VIQ': 512, 'BatteryMFormer-VIQ': 128},
        'microbatch': train.MICROBATCH, 'loader': 'in_process;workers0;no_pin;no_persistent',
        'P0_A': 'saved_anchor_only;certified_anchor_subset;native_identity;oracle_not_deployable',
        'P0_B': 'B3_train_val_only;no_scale_search;frozen_area_removal_not_B4_retraining',
        'P0_results_used_for_baseline_changes': False,
        'P0_exposed_target_diagnostic': True,
        'target_already_historically_exposed': True,
        'new_target_readout': 'only_after_all8_source_receipts_sealed',
        'source_validation_appearances': 191, 'source_validation_distinct_provided_ids': 56,
        'new_real_debug_fits': 0, 'new_real_debug_optimizer_updates': 0,
        'synthetic_profile': {'optimizer_attempts': sum(row['optimizer_attempts'] for run in profile['all_runs'] for row in run['rows']),
            'successful_optimizer_updates': sum(row['successful_updates'] for run in profile['all_runs'] for row in run['rows']),
            'overflow_skipped_updates': sum(row['amp_overflow_skipped_updates'] for run in profile['all_runs'] for row in run['rows']),
            'discarded_weights': True, 'real_data_seen': False},
        'post_target_changes_or_added_models_allowed': False, 'stop_after_report': True}
    c.write(c.CONFIG, configuration)
    acceptance = {'status': 'PASS', 'tests_passed': int(counts[-1]), 'tests_failed': 0,
        'private_log_sha256': c.sha(log), 'seconds': time.perf_counter() - started,
        'real_data_optimizer_updates': 0, 'test_input_kind': 'synthetic_only',
        'synthetic_profile_sha256': c.sha(c.PRIVATE / 'SYNTHETIC_PROFILE.json'),
        'synthetic_profile': profile}
    c.write(c.PUBLIC / 'SYNTHETIC_ACCEPTANCE.json', acceptance)
    docs = sorted(p for p in c.REPORT.iterdir() if p.is_file() and p != c.LOCK)
    code = {p.relative_to(c.ROOT).as_posix(): c.sha(p) for p in code_paths()}
    lock = {'status': 'FROZEN_BEFORE_P0_RESULT_AND_ANY_NEW_REAL_FIT',
        'base_commit': c.BASE, 'config_sha256': c.sha(c.CONFIG), 'code_sha256': code,
        'document_sha256': {p.relative_to(c.ROOT).as_posix(): c.sha(p) for p in docs},
        'initializations': initializations, 'new_formal_fit_count': 8,
        'reuse_authentication_sha256': c.sha(c.PUBLIC / 'REUSE_AUTHENTICATION.json'),
        'synthetic_acceptance_sha256': c.sha(c.PUBLIC / 'SYNTHETIC_ACCEPTANCE.json'),
        'created_unix': c.now()}
    c.write(c.LOCK, lock, exclusive=True)
    return lock

def status(stage, active=None, row=None):
    receipts = [c.read(p) for p in sorted((c.PUBLIC / 'fits').glob('*.json'))]
    value = {'status': stage, 'active_unit': active, 'new_neural_complete': len(receipts),
        'new_neural_expected': 8, 'new_ridge_fits': 0,
        'failed_units': len(list((c.PUBLIC / 'failures').glob('*.json'))),
        'formal_optimizer_updates_completed_units': sum(r['optimizer_updates'] for r in receipts),
        'new_target_results_created': (c.PUBLIC / 'TARGET_RESULTS.json').exists(), 'updated_unix': c.now()}
    if row is not None:
        value.update(active_epoch=row['epoch'], active_selected_epoch=row['best_epoch'],
            active_optimizer_updates=row['optimizer_updates'],
            active_epoch_seconds=row['seconds'],
            active_source_validation_point_MAPE=row['source_validation']['full']['point_MAPE'])
    c.write(c.PUBLIC / 'RUN_STATUS.json', value)

def source_seal():
    receipts = {}
    for unit in c.units():
        path = c.PUBLIC / 'fits' / (unit['name'] + '.json')
        value = c.read(path)
        c.require(value['status'] == 'COMPLETE' and value['lock_sha256'] == c.sha(c.LOCK),
            'INCOMPLETE_NEW_SOURCE_SELECTION')
        receipts[unit['name']] = c.sha(path)
    seal = {'status': 'ALL_8_SOURCE_SELECTIONS_SEALED', 'lock_sha256': c.sha(c.LOCK),
        'unit_receipts': receipts, 'new_target_scored_at_seal': False}
    path = c.PUBLIC / 'SOURCE_SELECTION_SEAL.json'
    if path.exists():
        c.require(c.read(path) == seal, 'NEW_SOURCE_SELECTION_SEAL_CHANGED')
    else:
        c.write(path, seal, exclusive=True)
    return path

def target_unit(unit, pack, seal):
    from .adapters import build
    name = unit['name']
    destination = c.PRIVATE / 'target' / (name + '.npz')
    receipt_path = c.PUBLIC / 'target_receipts' / (name + '.json')
    if receipt_path.exists():
        old = c.read(receipt_path)
        c.require(old['source_seal_sha256'] == c.sha(seal)
            and old['archive_sha256'] == c.sha(destination), 'NEW_TARGET_ARCHIVE_CHANGED')
        return old
    source = c.read(c.PUBLIC / 'fits' / (name + '.json'))
    weight = c.PRIVATE / 'fits' / name / 'selected.pt'
    c.require(c.sha(weight) == source['selected_checkpoint_sha256'], 'NEW_SELECTED_WEIGHT_CHANGED')
    model, _ = build(unit['arm'], unit['seed'], device='cuda')
    saved = torch.load(weight, map_location='cuda', weights_only=False)
    model.load_state_dict(saved['model'], strict=True)
    outputs = train.predict(model, pack)
    legal, cells = metrics.score(outputs['prediction'], pack['target_encoded'],
        pack['score_mask'], pack['domains'], pack['ids'])
    legacy, _ = metrics.score(outputs['prediction'], pack['target_encoded'],
        pack['legacy_score_mask'], pack['domains'], pack['ids'])
    c.save_npz(destination, **outputs, target_encoded=pack['target_encoded'],
        score_mask=pack['score_mask'], legacy_score_mask=pack['legacy_score_mask'],
        ids=pack['ids'], domains=pack['domains'])
    c.write(c.PRIVATE / 'target' / (name + '_per_cell.json'), cells)
    receipt = {'status': 'COMPLETE', 'unit': unit, 'scores': legal, 'legacy_scores': legacy,
        'archive_sha256': c.sha(destination), 'source_seal_sha256': c.sha(seal),
        'selected_checkpoint_sha256': source['selected_checkpoint_sha256'],
        'source_only_selection': True, 'post_target_model_changes': False}
    c.write(receipt_path, receipt, exclusive=True)
    del model, saved
    gc.collect()
    torch.cuda.empty_cache()
    return receipt

def run_all():
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    c.require(torch.cuda.is_available(), 'CUDA_REQUIRED_FOR_FINITE_BASELINE_MATRIX')
    if (c.PUBLIC / 'COMPLETE.json').exists():
        verify_lock()
        return c.read(c.PUBLIC / 'COMPLETE.json')
    prepare()
    publication.safe_publish('freeze VIQ four LODO baseline attribution contract')
    from . import diagnostics
    status('FROZEN_WEIGHT_DIAGNOSTICS')
    for component, operation in (('anchor', diagnostics.run_anchor_diagnostics),
            ('epo', lambda: diagnostics.run_epo_diagnostics(device='cuda'))):
        try:
            operation()
        except Exception as error:
            c.write(c.PRIVATE / 'diagnostic_failures' / (component + '.json'),
                {'component': component, 'error': str(error), 'traceback': traceback.format_exc(),
                    'unaffected_baselines_continue': True})
            c.write(c.PUBLIC / 'diagnostic_failures' / (component + '.json'),
                {'component': component, 'status': 'FAILED_RETAINED',
                    'error_type': type(error).__name__, 'unaffected_baselines_continue': True})
            print('DIAGNOSTIC_COMPONENT_FAILED', component, type(error).__name__, flush=True)
    publication.safe_publish('complete frozen VIQ anchor and area diagnostics')
    for fold in c.FOLDS:
        verify_lock()
        tr = data.load_for_new_model(fold, 'train')
        va = data.load_for_new_model(fold, 'val')
        for unit in [u for u in c.units() if u['fold'] == fold]:
            if (c.PUBLIC / 'failures' / (unit['name'] + '.json')).exists():
                continue
            verify_lock()
            status('SOURCE_TRAINING', unit['name'])
            try:
                train.fit(unit, tr, va, c.sha(c.LOCK),
                    on_epoch=lambda u, row: status('SOURCE_TRAINING', u['name'], row))
            except Exception as error:
                c.write(c.PRIVATE / 'failures' / (unit['name'] + '.json'),
                    {'unit': unit, 'exception': str(error), 'traceback': traceback.format_exc(),
                        'fresh_restart_not_authorized': True})
                c.write(c.PUBLIC / 'failures' / (unit['name'] + '.json'),
                    {'unit': unit, 'status': 'FAILED_RETAINED', 'error_type': type(error).__name__})
                print('BASELINE_FAILED', unit['name'], type(error).__name__, flush=True)
            publication.safe_publish('complete ' + unit['name'])
        del tr, va
        gc.collect()
        torch.cuda.empty_cache()
    if list((c.PUBLIC / 'failures').glob('*.json')):
        status('PARTIAL_FAILURES_NO_NEW_TARGET_READOUT')
        publication.safe_publish('retain source only VIQ baseline failures')
        raise RuntimeError('BASELINE_FAILURES_RETAINED_NO_NEW_TARGET_READOUT')
    seal = source_seal()
    publication.safe_publish('seal all eight VIQ source selections')
    target_results = []
    for fold in c.FOLDS:
        verify_lock()
        status('TARGET_READOUT', fold)
        pack = data.load_for_new_model(fold, 'test', source_selection_seal=seal)
        for unit in [u for u in c.units() if u['fold'] == fold]:
            target_results.append(target_unit(unit, pack, seal))
        del pack
        gc.collect()
        torch.cuda.empty_cache()
        publication.safe_publish('complete VIQ baseline target readout ' + fold)
    c.write(c.PUBLIC / 'TARGET_RESULTS.json', target_results)
    from . import replay, report
    replay.run()
    report.generate()
    status('COMPLETE_VERIFIED')
    publication.safe_publish('complete VIQ baseline attribution research report')
    return c.read(c.PUBLIC / 'COMPLETE.json')

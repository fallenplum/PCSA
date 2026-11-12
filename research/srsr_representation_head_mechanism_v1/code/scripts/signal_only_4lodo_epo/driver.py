"""Frozen B0--B4 four-LODO matrix, conditional confirmation, then one target readout."""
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
from . import common as c, data, metrics, preprocessing, publication, ridge, train

RIDGE_FAMILIES = ('RAW_SUMMARY', 'PATH_SUMMARY')

def code_paths():
    pp = list((c.ROOT / 'scripts/signal_only_4lodo_epo').glob('*.py'))
    pp += list((c.ROOT / 'tests').glob('test_epo_*.py'))
    pp += [c.ROOT / 'scripts/run_signal_only_4lodo_epo.py',
        c.ROOT / 'src/models/battery_mamba_prefix_future/model.py',
        c.ROOT / 'scripts/causal_delta_bridge/common.py']
    return sorted(set(pp))

def verify_lock():
    lock = c.read(c.LOCK)
    c.require(c.sha(c.CONFIG) == lock['config_sha256'], 'EXPERIMENT_CONFIG_CHANGED')
    c.require(c.sha(c.PRIVATE / 'DATA_MANIFEST.json') == lock['data_manifest_sha256'], 'FROZEN_DATA_MANIFEST_CHANGED')
    for path, digest in lock['code_sha256'].items():
        c.require(c.sha(c.ROOT / path) == digest, 'FROZEN_CODE_CHANGED_' + path)
    for path, digest in lock['document_sha256'].items():
        c.require(c.sha(c.ROOT / path) == digest, 'FROZEN_DOCUMENT_CHANGED_' + path)
    data.prepare()
    return lock

def prepare():
    if c.LOCK.exists():
        return verify_lock()
    from .model import build
    c.require(publication.git('branch', '--show-current') == c.BRANCH, 'WRONG_EXPERIMENT_BRANCH')
    c.require(publication.git('rev-parse', 'HEAD') == c.BASE, 'EXACT_BASE_REQUIRED_BEFORE_INITIAL_FREEZE')
    data.prepare()
    source_task = c.ROOT.parent / 'PCSA_SIGNAL_ONLY_4LODO_EPO_MAMBA_DESIGN.md'
    design = c.REPORT / 'TASK_DESIGN.md'
    design.write_text(source_task.read_text(encoding='utf-8-sig'), encoding='utf-8', newline='\n')
    cp = code_paths()
    test_log = c.PRIVATE / 'SYNTHETIC_ACCEPTANCE.log'
    test_log.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with test_log.open('w', encoding='utf-8', newline='\n') as stream:
        process = subprocess.run([sys.executable, '-m', 'pytest', '-q',
            *[str(p.relative_to(c.ROOT)) for p in sorted((c.ROOT / 'tests').glob('test_epo_*.py'))],
            '--basetemp=.cache/signal_only_4lodo_epo_v1/final_acceptance'],
            cwd=c.ROOT, stdout=stream, stderr=subprocess.STDOUT)
    c.require(process.returncode == 0, 'SYNTHETIC_ACCEPTANCE_FAILED_SEE_PRIVATE_LOG')
    import re
    matches = re.findall(r'(\d+) passed', test_log.read_text(encoding='utf-8'))
    c.require(bool(matches), 'PYTEST_SUCCESS_COUNT_REQUIRED')
    code = {p.relative_to(c.ROOT).as_posix(): c.sha(p) for p in cp}
    profile = c.read(c.PRIVATE / 'FINAL_SYNTHETIC_PROFILE.json')
    c.require(profile['model_sha256'] == c.sha(c.ROOT / 'scripts/signal_only_4lodo_epo/model.py')
        and profile['path_sha256'] == c.sha(c.ROOT / 'scripts/signal_only_4lodo_epo/path.py'),
        'SYNTHETIC_PROFILE_MUST_MATCH_FINAL_MODEL_AND_PATH')
    c.require(train.MICROBATCH == 16 and train.EFFECTIVE_BATCH == 32, 'PROFILED_EFFECTIVE_BATCH_REQUIRED')
    tests = {'status': 'PASS', 'tests_passed': int(matches[-1]), 'tests_failed': 0,
        'private_log_sha256': c.sha(test_log), 'code_sha256': code,
        'seconds': time.perf_counter() - started, 'real_data_debug_fits': 0,
        'real_data_debug_optimizer_updates': 0, 'synthetic_profile_preserved': True,
        'final_profile_sha256': c.sha(c.PRIVATE / 'FINAL_SYNTHETIC_PROFILE.json')}
    c.write(c.PUBLIC / 'SYNTHETIC_ACCEPTANCE.json', tests)
    initializations = {}
    for seed in (42, 2024, 3407):
        for arm in c.ARMS:
            model, meta = build(arm, seed, device='cpu')
            initializations[f'{arm}_seed{seed}'] = meta
            del model
        c.require(initializations[f'B3_seed{seed}']['initial_state_sha256'] ==
            initializations[f'B4_seed{seed}']['initial_state_sha256'], 'B3_B4_IDENTICAL_INITIALIZATION_REQUIRED')
    config = {'stage': c.STAGE, 'base_commit': c.BASE, 'branch': c.BRANCH,
        'task_id': data.TASK_ID, 'phase1_units': c.units(), 'confirmation_units_if_gate_passes': c.units(True),
        'neural_fit_limits': {'mandatory_phase1': 20, 'conditional_extra': 24, 'maximum_total': 44},
        'ridge_grids': [{'name': f'{fold}_{family}', 'fold': fold, 'family': family}
            for fold in c.FOLDS for family in RIDGE_FAMILIES],
        'ridge_alphas': list(c.ALPHAS), 'ridge_feature_dimensions': {'RAW_SUMMARY': 480, 'PATH_SUMMARY': 2176},
        'ridge_information': 'only_VIQ_and_derived_support; no_SOH_no_metadata_no_true_anchor',
        'ridge_missing_query_rule': 'interpolate_supported_fitted_functions_constant_extrapolation',
        'epochs_max': train.EPOCHS, 'patience': train.PATIENCE,
        'effective_batch': train.EFFECTIVE_BATCH, 'microbatch': train.MICROBATCH,
        'optimizer': 'AdamW', 'learning_rate': train.LR, 'weight_decay': train.WEIGHT_DECAY,
        'gradient_clip_norm': train.CLIP, 'scheduler': 'constant_learning_rate', 'precision': 'FP32',
        'future_supervision': '128_rint_linspace101_5000_query_masked_MSE_encoded',
        'dense_scoring': 'linear_interpolation_of_fixed_128_queries; pre101_values_are_unscored_placeholders',
        'anchor_supervision': 'source_only_record100_state1_masked_MSE_encoded_weight1',
        'anchor_denominator': 'effective_batch_count_state1; no_battery_removed',
        'query_loss_denominator': 'effective_batch_total_supported_queries; no_cell_reweighting',
        'source_selection': 'K100_full_native_point_weighted_MAPE_source_validation_only',
        'checkpoint_ties': 'strict_improvement_gt1e-12_earliest',
        'ridge_alpha_ties': 'within1e-12_larger_alpha',
        'primary_reporting': 'K100_native_per_cell_MAPE_then_equal_source; four_target_domains_equal_weight',
        'known_original_selection_difference': 'old_six_baselines_all_K1to100_point_weighted; original_equal_scores_reset_patience',
        'resource_gate': {'comparison_controls': ['B1', 'B4'], 'all_comparisons_must_pass': True,
            'source_contexts_equal_weight': True, 'mean_relative_macro_MAPE_improvement_min': .02,
            'mean_native_MAE_improvement_min': .0005, 'positive_contexts_min': 3,
            'worst_context_relative_MAPE_improvement_min': -.05, 'target_information_used': False},
        'data_contract': 'old_label_values_and_splits; confirmed_capacity_support_projection; native_record_local_VIQ',
        'batch_padding': 'remove_only_trailing_invalid_path_padding_per_microbatch_all_arms',
        'target_scoring': 'only_after_exact_all_source_selection_receipts_and_optional_confirmation_sealed',
        'old_targets_already_historically_exposed': True, 'new_target_scores_used_for_changes': False,
        'new_external_data_download': False, 'additional_baseline_adaptations': 'listed_24_seed42_units_not_launched',
        'stop_after_finite_report': True}
    c.write(c.CONFIG, config)
    documents = [p for p in sorted(c.REPORT.glob('*')) if p.suffix in ('.md', '.json', '.csv') and p != c.LOCK]
    documents.append(c.PUBLIC / 'SYNTHETIC_ACCEPTANCE.json')
    documents.append(c.PUBLIC / 'SOURCE_PREPROCESSING_QA.json')
    documents.extend(sorted((c.PUBLIC / 'preprocessing').glob('*.json')))
    lock = {'status': 'FROZEN_BEFORE_ANY_FORMAL_NEURAL_OR_RIDGE_FIT', 'config_sha256': c.sha(c.CONFIG),
        'data_manifest_sha256': c.sha(c.PRIVATE / 'DATA_MANIFEST.json'), 'code_sha256': code,
        'document_sha256': {p.relative_to(c.ROOT).as_posix(): c.sha(p) for p in documents},
        'initializations': initializations, 'test_count': int(matches[-1]), 'created_unix': c.now(),
        'real_data_debug_fits': 0, 'real_data_debug_optimizer_updates': 0,
        'synthetic_performance_updates_excluded_from_formal_training': True}
    c.write(c.LOCK, lock, exclusive=True)
    return lock

def _failure(name, family, error):
    detail = {'status': 'FAILED_RETAINED', 'name': name, 'family': family,
        'error_type': type(error).__name__, 'private_error': str(error),
        'traceback': traceback.format_exc(), 'no_automatic_fresh_retry': True}
    c.write(c.PRIVATE / 'failures' / (name + '.json'), detail)
    c.write(c.PUBLIC / 'failures' / (name + '.json'), {k: detail[k] for k in
        ('status', 'name', 'family', 'error_type', 'no_automatic_fresh_retry')})
    print('FORMAL_UNIT_FAILED', name, type(error).__name__, flush=True)

def _status(stage, active=None):
    completed = [c.read(p) for p in sorted((c.PUBLIC / 'fits').glob('*.json'))]
    rr = list((c.PUBLIC / 'ridge').glob('*.json'))
    failures = list((c.PUBLIC / 'failures').glob('*.json'))
    c.write(c.PUBLIC / 'RUN_STATUS.json', {'status': stage, 'active_unit': active,
        'neural_units_complete': len(completed), 'ridge_grids_complete': len(rr),
        'failed_units': len(failures), 'formal_optimizer_updates': sum(r['optimizer_updates'] for r in completed),
        'target_results_created': (c.PUBLIC / 'TARGET_RESULTS.json').exists(), 'updated_unix': c.now()})

def _source_phase(units, lock_sha, include_ridge):
    for fold in c.FOLDS:
        subset = [u for u in units if u['fold'] == fold]
        verify_lock()
        tr, va = preprocessing.load(fold, 'train'), preprocessing.load(fold, 'val')
        if include_ridge:
            for family in RIDGE_FAMILIES:
                name = fold + '_' + family
                if (c.PUBLIC / 'failures' / (name + '.json')).exists():
                    continue
                _status('SOURCE_RIDGE', name)
                try:
                    ridge.fit(fold, family, tr, va, lock_sha)
                except Exception as error:
                    _failure(name, 'RIDGE', error)
                publication.safe_publish('complete ' + name)
        for unit in subset:
            if (c.PUBLIC / 'failures' / (unit['name'] + '.json')).exists():
                continue
            verify_lock()
            _status('SOURCE_NEURAL', unit['name'])
            try:
                def epoch_progress(active, row):
                    _status('SOURCE_NEURAL', active['name'])
                    status = c.read(c.PUBLIC / 'RUN_STATUS.json')
                    status.update(active_epoch=row['epoch'], active_selected_epoch=row['best_epoch'],
                        active_optimizer_updates=row['optimizer_updates'],
                        active_epoch_seconds=row['seconds'],
                        active_source_validation_point_MAPE=row['source_validation']['full']['point_MAPE'],
                        formal_optimizer_updates_including_active=status['formal_optimizer_updates'] + row['optimizer_updates'])
                    c.write(c.PUBLIC / 'RUN_STATUS.json', status)
                train.fit(unit, tr, va, lock_sha, device='cuda', on_epoch=epoch_progress)
            except Exception as error:
                _failure(unit['name'], 'NEURAL', error)
            _status('SOURCE_UNIT_FINISHED', unit['name'])
            publication.safe_publish('complete ' + unit['name'])
        del tr, va
        gc.collect()
        torch.cuda.empty_cache()

def seal_source(gate):
    neural_units = c.units() + (c.units(True) if gate['status'] == 'RUN' else [])
    ridge_units = [{'name': fold + '_' + family, 'fold': fold, 'arm': family, 'seed': None}
        for fold in c.FOLDS for family in RIDGE_FAMILIES]
    receipts = {}
    for unit in neural_units + ridge_units:
        folder = 'fits' if unit['seed'] is not None else 'ridge'
        path = c.PUBLIC / folder / (unit['name'] + '.json')
        value = c.read(path)
        c.require(value['status'] == 'COMPLETE' and value['lock_sha256'] == c.sha(c.LOCK), 'INCOMPLETE_SOURCE_SELECTION')
        receipts[unit['name']] = c.sha(path)
    seal = {'status': 'ALL_SOURCE_SELECTIONS_SEALED', 'phase1_complete': True,
        'ridge_selections_complete': True, 'confirmation_decision': gate['status'],
        'expected_units': sorted(receipts), 'unit_receipts': receipts,
        'experiment_lock_sha256': c.sha(c.LOCK), 'neural_units': neural_units, 'ridge_units': ridge_units,
        'created_unix': c.now()}
    seal_path = c.PUBLIC / 'SOURCE_SELECTION_SEAL.json'
    if seal_path.exists():
        existing = c.read(seal_path)
        c.require(all(existing[k] == seal[k] for k in seal if k != 'created_unix'), 'SOURCE_SELECTION_SEAL_CHANGED')
    else:
        c.write(seal_path, seal, exclusive=True)
    data._verify_target_seal(seal_path)
    return neural_units, ridge_units, seal_path

def _target_unit(unit, pack, family, seal_path):
    from .model import build
    data._verify_target_seal(seal_path)
    name = unit['name']
    root = c.PRIVATE / 'target'
    result_path = c.PUBLIC / 'target_receipts' / (name + '.json')
    archive = root / (name + '.npz')
    if result_path.exists():
        old = c.read(result_path)
        c.require(old['source_seal_sha256'] == c.sha(seal_path) and old['archive_sha256'] == c.sha(archive),
            'COMPLETED_TARGET_ARCHIVE_CHANGED')
        return old
    if family == 'NEURAL':
        source_receipt = c.read(c.PUBLIC / 'fits' / (name + '.json'))
        checkpoint = c.PRIVATE / 'fits' / name / 'selected.pt'
        c.require(c.sha(checkpoint) == source_receipt['selected_checkpoint_sha256'], 'SELECTED_WEIGHT_CHANGED')
        model, _ = build(unit['arm'], unit['seed'], device='cuda')
        state = torch.load(checkpoint, map_location='cuda', weights_only=False)
        model.load_state_dict(state['model'], strict=True)
        q, anchor = train.predict(model, pack, 'cuda')
        del model, state
        torch.cuda.empty_cache()
        extra = {'learned_anchor': anchor}
    else:
        source_receipt = c.read(c.PUBLIC / 'ridge' / (name + '.json'))
        coeff = c.load_npz(c.PRIVATE / 'ridge' / name / 'coefficients.npz')
        c.require(c.sha(c.PRIVATE / 'ridge' / name / 'coefficients.npz') == source_receipt['coefficient_sha256'],
            'FROZEN_RIDGE_COEFFICIENT_CHANGED')
        vv = ridge.features.transform(ridge.feature_matrix(pack, unit['arm']), coeff)
        q = ridge.predict_grid(vv, coeff['coefficients'], coeff['intercept'], coeff['support_count'])[source_receipt['selected_index']]
        extra = {}
    dense = metrics.dense_from_queries(q)
    scored, rows = metrics.score(dense, pack['target_encoded'], pack['score_mask'], pack['domains'], pack['ids'])
    legacy, legacy_rows = metrics.score(dense, pack['target_encoded'], pack['legacy_score_mask'], pack['domains'], pack['ids'])
    c.save_npz(archive, queries=q, prediction=dense, target_encoded=pack['target_encoded'],
        score_mask=pack['score_mask'], legacy_score_mask=pack['legacy_score_mask'],
        ids=pack['ids'], domains=pack['domains'], **extra)
    c.write(root / (name + '_per_cell.json'), {'legal': rows, 'legacy': legacy_rows})
    result = {'status': 'COMPLETE', 'unit': unit, 'family': family, 'scores': scored, 'legacy_scores': legacy,
        'archive_sha256': c.sha(archive), 'source_seal_sha256': c.sha(seal_path),
        'selected_checkpoint_or_coefficient_sha256': source_receipt.get('selected_checkpoint_sha256', source_receipt.get('coefficient_sha256')),
        'model_changed_after_target_score': False, 'source_only_selection': True}
    c.write(result_path, result, exclusive=True)
    return result

def run_all():
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    c.require(torch.cuda.is_available(), 'FORMAL_NEURAL_MATRIX_REQUIRES_CUDA')
    if (c.PUBLIC / 'COMPLETE.json').exists():
        verify_lock()
        publication.safe_publish('verify completed signal only EPO study')
        return c.read(c.PUBLIC / 'COMPLETE.json')
    prepare()
    publication.safe_publish('freeze signal only four LODO EPO controls')
    lock_sha = c.sha(c.LOCK)
    _source_phase(c.units(), lock_sha, include_ridge=True)
    if list((c.PUBLIC / 'failures').glob('*.json')):
        _status('PARTIAL_FAILED_UNITS_NO_TARGET_SCORING')
        publication.safe_publish('retain failed units and source only partial EPO evidence')
        raise RuntimeError('FORMAL_UNIT_FAILURES_RETAINED_NO_TARGET_SCORING')
    source_results = {u['name']: c.read(c.PUBLIC / 'fits' / (u['name'] + '.json'))['source_validation'] for u in c.units()}
    gate_path = c.PUBLIC / 'SOURCE_RESOURCE_GATE.json'
    gate = metrics.resource_gate(source_results)
    if gate_path.exists():
        c.require(c.read(gate_path) == gate, 'SOURCE_RESOURCE_DECISION_CHANGED')
    else:
        c.write(gate_path, gate, exclusive=True)
    publication.safe_publish('seal source only EPO resource decision')
    if gate['status'] == 'RUN':
        _source_phase(c.units(True), lock_sha, include_ridge=False)
    c.require(not list((c.PUBLIC / 'failures').glob('*.json')), 'FAILED_CONFIRMATION_NO_TARGET_SCORING')
    neural, linear, seal_path = seal_source(gate)
    publication.safe_publish('seal all source selections before target readout')
    verify_lock()
    results = []
    for fold in c.FOLDS:
        _status('TARGET_READOUT', fold)
        pack = preprocessing.load(fold, 'test', source_selection_seal=seal_path)
        for unit in [u for u in neural if u['fold'] == fold]:
            results.append(_target_unit(unit, pack, 'NEURAL', seal_path))
        for unit in [u for u in linear if u['fold'] == fold]:
            results.append(_target_unit(unit, pack, 'RIDGE', seal_path))
        publication.safe_publish('complete frozen target readout ' + fold)
        del pack
        gc.collect()
    c.write(c.PUBLIC / 'TARGET_RESULTS.json', results)
    from . import replay, report
    replay.run()
    decision = report.generate()
    _status('COMPLETE_VERIFIED')
    publication.safe_publish('complete signal only EPO mechanism research report')
    return decision

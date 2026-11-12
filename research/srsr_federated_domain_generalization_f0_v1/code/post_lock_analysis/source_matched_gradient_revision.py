"""Lock-external source diagnostic repair with one common auxiliary cutoff.

The 191 locked scientific files remain byte-identical. Only diagnostics.vectors_for
is replaced in this process. No optimizer, target prediction, or target label is used.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib
from pathlib import Path
import sys

sys.dont_write_bytecode = True

LOCK_SHA = '778302008d9de15648f1be27e44eec009a74440f57c6f658ca88f4ebcebad201'
DIAGNOSTICS_KEY = 'scripts/srsr_fdg_f0_v1/diagnostics.py'
ORIGINAL_CUTOFFS = dict(probe1=80, probe2=40, small_complete=80, small_loo=60)
REVISION_NAME = 'SOURCE_DIAGNOSTIC_EXECUTION_REVISION.json'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_before_target(c):
    """Inspect metadata/output existence without opening a target data archive."""
    pipeline = c.PRIVATE / 'PIPELINE.json'
    if pipeline.exists():
        phases = c.read(pipeline).get('phases', [])
        require(not any(row.get('phase') == 'target_and_scoring' for row in phases),
                'TARGET_PIPELINE_PHASE_ALREADY_STARTED')
    require(not (c.PUBLIC / 'FINAL_RESULTS.json').exists(), 'FINAL_TARGET_RESULTS_ALREADY_EXIST')
    require(not any((c.PUBLIC / 'evaluations').glob('*.json')), 'TARGET_RECEIPTS_ALREADY_EXIST')
    evaluation = c.PRIVATE / 'evaluation'
    require(not any(evaluation.rglob('target_predictions.npz'))
            and not any(evaluation.rglob('target_scores.json')), 'TARGET_OUTPUT_ALREADY_EXISTS')


def verify_source(c, d, root):
    require(Path(c.ROOT).resolve() == root, 'EXPLICIT_RUNTIME_ROOT_MISMATCH')
    lock_path = c.REPORT / 'EXPERIMENT_LOCK.json'
    require(digest(lock_path) == LOCK_SHA, 'REGISTERED_F0_LOCK_REQUIRED')
    lock = c.read(lock_path)
    require(len(lock['code_sha256']) == 191, 'ALL191_LOCKED_SCIENTIFIC_FILES_REQUIRED')
    require(c.verify_lock() == LOCK_SHA, 'LOCK_OR_REGISTERED_ARTIFACT_HASH_CHANGED')
    require(DIAGNOSTICS_KEY in lock['code_sha256']
            and digest(d.__file__) == lock['code_sha256'][DIAGNOSTICS_KEY],
            'LOCKED_DIAGNOSTICS_IDENTITY_CHANGED')
    require(d.c is c, 'DIAGNOSTICS_COMMON_MODULE_IDENTITY_CHANGED')
    seal_path = c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json'
    seal = c.read(seal_path)
    require(seal.get('status') == 'ALL15_FORMAL_SOURCE_SELECTIONS_SEALED'
            and seal.get('lock_sha256') == LOCK_SHA
            and seal.get('target_used_for_selection') is False, 'ALL15_SOURCE_SEAL_REQUIRED')
    paths = sorted((c.PUBLIC / 'fits').glob('*.json'))
    require(len(paths) == 15 and set(seal['receipts']) == {path.stem for path in paths},
            'EXACT15_SOURCE_RECEIPTS_REQUIRED')
    seen, selected_hashes = set(), {}
    for path in paths:
        require(c.sha(path) == seal['receipts'][path.stem], 'SEALED_SOURCE_RECEIPT_CHANGED')
        row = c.read(path)
        key = (row['fold'], row['arm'])
        require(key in {(fold, arm) for fold in c.FOLDS for arm in c.ARMS} and key not in seen,
                'UNREGISTERED_OR_DUPLICATE_SOURCE_CONTEXT')
        require(row['unit'] == path.stem and row['status'] == 'COMPLETE'
                and row['phase'] == 'formal' and row['seed'] == 2024
                and row['lock_sha256'] == LOCK_SHA and row['target_labels_read'] == 0,
                'SOURCE_FIT_IDENTITY_CHANGED')
        require(row['rounds'] == c.ROUNDS == 22 and row['local_steps'] == c.LOCAL_STEPS == 20
                and row['gradient_equivalents'] == 3960, 'FORMAL_SOURCE_BUDGET_CHANGED')
        require('/' not in row['unit'] and '\\' not in row['unit'] and row['unit'] not in ('.', '..'),
                'UNSAFE_SOURCE_UNIT')
        selected = c.PRIVATE / 'fits' / row['unit'] / 'selected.pt'
        require(c.sha(selected) == row['selected_sha256'], 'SELECTED_CHECKPOINT_CHANGED')
        selected_hashes[row['unit']] = row['selected_sha256']
        seen.add(key)
    return lock, c.sha(seal_path), selected_hashes


def corrected_vectors(d, c, calls):
    def vectors_for(model, pack, index, fold, client, tag, device):
        require(tag in ORIGINAL_CUTOFFS, 'UNREGISTERED_DIAGNOSTIC_TAG')
        original_step = c.stable_seed(tag) % 100000
        original_cutoff = (40, 60, 80)[original_step % 3]
        require(original_cutoff == ORIGINAL_CUTOFFS[tag], 'ORIGINAL_HASHED_CUTOFF_IDENTITY_CHANGED')
        corrected_step = 3 * original_step
        _, loss, counts = d.objective_gradient(model, pack, index, fold, client,
                                               0, corrected_step, device)
        require(counts['auxiliary_cutoff'] == 40, 'CORRECTED_PROBE_CUTOFF_MUST_BE40')
        calls[tag] += 1
        vectors, receipt = d.groups.gradient_vectors(model)
        random_vectors, random_receipt = d.groups.gradient_vectors(
            model, d.groups.matched_random_layout(20261113))
        return vectors, receipt, random_vectors, random_receipt, dict(loss=loss, **counts)
    return vectors_for


def run_with_modules(root, device, d, c):
    root = Path(root).resolve()
    lock, seal_sha, selected_hashes = verify_source(c, d, root)
    verify_before_target(c)
    directory = c.PRIVATE / 'source_diagnostics'
    require(not directory.exists(), 'SOURCE_DIAGNOSTICS_ALREADY_EXIST_NO_OVERWRITE')
    for name in ('SOURCE_GRADIENT_DIAGNOSTICS.json', 'SOURCE_ANALYSES_SEALED.json', REVISION_NAME):
        require(not (c.PUBLIC / name).exists(), 'EXISTING_DIAGNOSTIC_OR_REVISION_REQUIRES_REVIEW/' + name)
    original_steps = {tag: c.stable_seed(tag) % 100000 for tag in ORIGINAL_CUTOFFS}
    require({tag: (40, 60, 80)[step % 3] for tag, step in original_steps.items()} == ORIGINAL_CUTOFFS,
            'REGISTERED_ORIGINAL_FOUR_CUTOFFS_CHANGED')
    registration = dict(
        status='REGISTERED_BEFORE_FIRST_CORRECTED_SOURCE_GRADIENT',
        registered_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
        scientific_lock_sha256=LOCK_SHA, locked_scientific_source_files=191,
        original_diagnostics_sha256=lock['code_sha256'][DIAGNOSTICS_KEY],
        revision_wrapper_sha256=digest(__file__), source_selection_seal_sha256=seal_sha,
        revision='common_K40_auxiliary_objective_for_all_registered_source_gradient_probes',
        original_auxiliary_cutoffs=ORIGINAL_CUTOFFS, original_hashed_local_steps=original_steps,
        revised_auxiliary_cutoff=40, revised_local_step='3*(stable_seed(tag)%100000)', round_index=0,
        main_query_support_and_BOTH_loss_unchanged=True, source_minibatch_indices_unchanged=True,
        selected_parameter_points_unchanged=True, semantic_and_matched_random_layouts_unchanged=True,
        random_partition_seed=20261113, dropout_seed_changes_with_adjusted_step=True,
        within_client_and_leave_one_out_include_dropout_perturbation=True,
        leave_one_out_is_not_isolated_battery_removal_effect=True,
        expected_contexts=15, expected_context_arms=['INITIAL', 'CENTRAL', 'FEDAVG', 'FEDPROX', 'SCAFFOLD'],
        new_optimizer_updates=0, formal_training_changed=False, scientific_code_modified=False,
        selected_checkpoints_modified=False, target_data_reads=0, target_labels_read=0,
        target_used_for_revision_selection=False, device=str(device))
    revision_path = c.PUBLIC / REVISION_NAME
    c.write(revision_path, registration)
    preregistration_sha = c.sha(revision_path)
    c.write(c.PRIVATE / 'source_diagnostic_revision/PREREGISTERED.json', registration)
    calls = Counter()
    original = d.vectors_for
    d.vectors_for = corrected_vectors(d, c, calls)
    try:
        c.math_flags()
        d.analyze(device=device)
        paths = sorted(directory.glob('*.json'))
        expected = {(fold, arm) for fold in c.FOLDS
                    for arm in ('INITIAL', 'CENTRAL', 'FEDAVG', 'FEDPROX', 'SCAFFOLD')}
        require(len(paths) == 15, 'ALL15_CORRECTED_CONTEXT_OUTPUTS_REQUIRED')
        seen, output_sha = set(), {}
        support_checks = 0
        for path in paths:
            value = c.read(path)
            identity = (value['fold'], value['arm'])
            require(identity in expected and identity not in seen, 'CORRECTED_CONTEXT_IDENTITY_CHANGED')
            require(value['optimizer_updates'] == value['target_data_reads'] == 0,
                    'DIAGNOSTIC_ZERO_UPDATE_SOURCE_ONLY_REQUIRED')
            for support in value['supports'].values():
                for name in ('first', 'second'):
                    require(support[name]['auxiliary_cutoff'] == 40, 'SAVED_PROBE_SUPPORT_NOT_K40')
                    support_checks += 1
            seen.add(identity)
            output_sha[path.relative_to(c.PRIVATE).as_posix()] = c.sha(path)
        require(seen == expected and calls['probe1'] == calls['probe2'] == 15 * 9,
                'EXACT_REGISTERED_SOURCE_CLIENT_PROBES_REQUIRED')
        summary_path = c.PUBLIC / 'SOURCE_GRADIENT_DIAGNOSTICS.json'
        analysis_path = c.PUBLIC / 'SOURCE_ANALYSES_SEALED.json'
        summary, analysis = c.read(summary_path), c.read(analysis_path)
        require(summary['status'] == 'COMPLETE_SOURCE_ONLY_DIAGNOSTICS'
                and summary['contexts'] == 15 and summary['optimizer_updates'] == summary['target_data_reads'] == 0,
                'CORRECTED_PUBLIC_SUMMARY_REQUIRED')
        require(analysis['status'] == 'SOURCE_ANALYSES_COMPLETE_BEFORE_TARGET'
                and analysis['source_seal_sha256'] == seal_sha
                and analysis['diagnostic_sha256'] == c.sha(summary_path), 'SOURCE_ANALYSIS_SEAL_CHANGED')
        require(c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json') == seal_sha,
                'SOURCE_SELECTION_SEAL_MODIFIED')
        require(c.verify_lock() == LOCK_SHA, 'SCIENTIFIC_CODE_OR_ARTIFACT_CHANGED_AFTER_DIAGNOSTICS')
        for unit, expected_sha in selected_hashes.items():
            require(c.sha(c.PRIVATE / 'fits' / unit / 'selected.pt') == expected_sha,
                    'SELECTED_CHECKPOINT_MODIFIED_BY_DIAGNOSTICS')
        verify_before_target(c)
        receipt = dict(registration, status='COMPLETE_CORRECTED_SOURCE_K40_DIAGNOSTICS',
                       completed_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                       preregistration_sha256=preregistration_sha,
                       probe_calls_by_tag=dict(calls), all_probe_calls_auxiliary_cutoff40=True,
                       saved_support_checks=support_checks, completed_contexts=15,
                       private_context_output_sha256=output_sha,
                       public_summary_sha256=c.sha(summary_path), source_analysis_seal_sha256=c.sha(analysis_path))
        c.write(revision_path, receipt)
        return receipt
    except BaseException as error:
        c.write(revision_path, dict(registration, status='FAILED_CORRECTED_SOURCE_DIAGNOSTICS',
                preregistration_sha256=preregistration_sha, failure_type=type(error).__name__,
                partial_probe_calls_by_tag=dict(calls), partial_outputs_retained=True))
        raise
    finally:
        d.vectors_for = original


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root))
    d = importlib.import_module('scripts.srsr_fdg_f0_v1.diagnostics')
    c = importlib.import_module('scripts.srsr_fdg_f0_v1.common')
    result = run_with_modules(root, args.device, d, c)
    print(result['status'], result['completed_contexts'], flush=True)


if __name__ == '__main__':
    main()

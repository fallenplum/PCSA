"""Zero-training final local delivery check, run only after COMPLETE.

This supplement does not alter frozen experiment modules, decode prediction
arrays, restore checkpoints, contact a server or publish Git changes. Private
paths and per-file manifests are written only to the private delivery index.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.multiprefix_signal_confirmation import common as c
from scripts.causal_delta_bridge.common import public_guard


def _need(value, code):
    if not value:
        raise AssertionError(code)


def _digest(value):
    return (isinstance(value, str) and len(value) == 64
            and all(character in '0123456789abcdef' for character in value))


class LocalIndex:
    def __init__(self):
        self.rows = {}

    def add(self, path, kind, unit=None, expected=None, prior_authenticated=False,
            expected_bytes=None):
        path = Path(path).resolve()
        _need(path.is_file(), 'REQUIRED_LOCAL_ARTIFACT_MISSING')
        stat = path.stat()
        if expected_bytes is not None:
            _need(stat.st_size == expected_bytes, 'LOCAL_ARTIFACT_SIZE_MISMATCH')
        key = str(path)
        if key not in self.rows:
            _need(not prior_authenticated or _digest(expected), 'PRIOR_HASH_REQUIRED')
            actual = expected if prior_authenticated else c.sha(path)
            self.rows[key] = dict(
                absolute_path=key,
                relative_path=Path(os.path.relpath(path, c.ROOT)).as_posix(),
                sha256=actual, bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                SHA_basis=('prior_authenticated_delivery_index;current_original_path_and_size'
                           if prior_authenticated else 'current_file_bytes'),
                kinds=[], units=[])
        row = self.rows[key]
        if expected is not None:
            _need(_digest(expected) and row['sha256'] == expected,
                  'LOCAL_ARTIFACT_SHA_MISMATCH')
        if kind not in row['kinds']:
            row['kinds'].append(kind)
        if unit is not None and unit not in row['units']:
            row['units'].append(unit)
        return row

    def tree(self, root, kind, unit):
        root = Path(root).resolve()
        _need(root.is_dir(), 'REQUIRED_ARTIFACT_DIRECTORY_MISSING')
        # These completed trees are immutable. Read bytes concurrently, while
        # merging rows in the original sorted order on the main thread.
        paths = sorted(root.rglob('*'))
        known = set(self.rows)
        def read_one(path):
            if not path.is_file():
                return None
            path = path.resolve()
            _need(path.is_relative_to(root), 'ARTIFACT_TREE_ESCAPES_ROOT')
            key = str(path)
            if key in known:
                return key, None
            stat = path.stat()
            return key, dict(absolute_path=key,
                relative_path=Path(os.path.relpath(path, c.ROOT)).as_posix(),
                sha256=c.sha(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                SHA_basis='current_file_bytes', kinds=[], units=[])
        count = 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            for result in pool.map(read_one, paths):
                if result is None:
                    continue
                key, row = result
                if key not in self.rows:
                    self.rows[key] = row
                saved = self.rows[key]
                if kind not in saved['kinds']:
                    saved['kinds'].append(kind)
                if unit not in saved['units']:
                    saved['units'].append(unit)
                count += 1
        _need(count > 0, 'REQUIRED_ARTIFACT_DIRECTORY_EMPTY')
        return count


def _marker(index, kind, name):
    path = c.PRIVATE / 'bridge_receipts' / (kind + '_' + name + '.json')
    row = c.read(path)
    _need(row['status'] == 'DOWNLOADED_HASH_VERIFIED'
          and row['unit'] == name and row['kind'] == kind,
          'BRIDGE_MARKER_IDENTITY_MISMATCH')
    _need(_digest(row['sha256']) and type(row['bytes']) is int and row['bytes'] > 0,
          'BRIDGE_ARCHIVE_IDENTITY_INVALID')
    index.add(path, 'local_bridge_' + kind, name)


def _prerequisites(index):
    c.verify_lock()
    seal = c.verify_source_seal()
    complete_path = c.PUBLIC / 'COMPLETE.json'
    _need(complete_path.is_file(), 'COMPLETE_REQUIRED_BEFORE_EVALUATION_READS')
    complete = c.read(complete_path)
    _need(complete['status'] == 'COMPLETE_VERIFIED'
          and complete['new_training_completed'] == 20
          and complete['reused_units'] == 28 and complete['evaluation_units'] == 48
          and complete['failed_training'] == complete['unstarted_authorized_training'] == 0,
          'FINAL_EXECUTION_COUNTS_NOT_COMPLETE')
    _need(complete['lock_sha256'] == c.sha(c.REPORT / 'EXPERIMENT_LOCK.json')
          and complete['source_selection_seal_sha256'] == c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json'),
          'COMPLETE_LOCK_OR_SEAL_MISMATCH')
    _need(0 < complete['successful_updates'] <= 80000, 'FORMAL_UPDATE_BUDGET_INVALID')
    units = {unit['name']: unit for unit in c.units()}
    new = {name: unit for name, unit in units.items() if unit['action'] == 'new_train'}
    reused = {name: unit for name, unit in units.items() if unit['action'] == 'reuse'}
    _need(len(units) == 48 and len(new) == 20 and len(reused) == 28,
          'REGISTERED_UNIT_MATRIX_INVALID')
    _need({row['name']: row for row in seal['all_units']} == units
          and set(seal['new_fit_receipt_sha256']) == set(new), 'SOURCE_SEAL_MATRIX_MISMATCH')
    index.add(c.REPORT / 'EXPERIMENT_LOCK.json', 'frozen_execution_lock')
    index.add(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json', 'new_source_selection_seal')
    index.add(complete_path, 'complete_receipt')
    outputs = complete['outputs']
    _need(isinstance(outputs, list) and bool(outputs), 'COMPLETE_OUTPUT_MANIFEST_EMPTY')
    seen = set()
    for row in outputs:
        _need(set(row) == {'path', 'sha256'} and isinstance(row['path'], str),
              'COMPLETE_OUTPUT_ENTRY_INVALID')
        rel = Path(row['path'])
        _need(not rel.is_absolute() and '..' not in rel.parts
              and rel.as_posix() not in seen, 'COMPLETE_OUTPUT_PATH_INVALID')
        path = (c.ROOT / rel).resolve()
        _need(path.is_relative_to(c.PUBLIC.resolve())
              or path.is_relative_to(c.REPORT.resolve()), 'COMPLETE_OUTPUT_OUTSIDE_PUBLIC_SCOPE')
        seen.add(rel.as_posix())
        index.add(path, 'complete_output', expected=row['sha256'])
    return complete, units, new, reused, len(outputs)


def _existing_audits(index, complete, new, reused):
    ledger_path = c.PUBLIC / 'SOURCE_LEDGER_INDEPENDENT_AUDIT.json'
    ledger = c.read(ledger_path)
    verifier = c.REPORT / 'LOCAL_ARTIFACT_VERIFIER.py'
    _need(ledger['status'] == 'PASS_ALL_NEW_SOURCE_UNITS'
          and ledger['new_training_units_verified'] == 20
          and set(ledger['units']) == set(new)
          and ledger['successful_updates'] == complete['successful_updates']
          and ledger['new_model_forwards'] == ledger['new_optimizer_calls'] == ledger['target_arrays_read'] == 0
          and ledger['verifier_sha256'] == c.sha(verifier), 'LOCAL_SOURCE_LEDGER_NOT_AUTHENTICATED_PASS')
    for name, row in ledger['units'].items():
        _need(row['status'] == 'PASS' and row['unit'] == name
              and row['checkpoint_restores'] == 2
              and row['source_receipt_sha256'] == c.sha(c.PUBLIC / 'fits' / (name + '.json')),
              'LOCAL_SOURCE_LEDGER_UNIT_CHANGED')
    support_path = c.PUBLIC / 'LOCAL_FINAL_IDENTITY_AND_SUPPORT_VERIFICATION.json'
    support = c.read(support_path)
    _need(support['status'] == 'PASS' and support['new_training_units'] == 20
          and support['reused_units'] == 28 and support['core_evaluation_units'] == 48
          and support['local_prediction_archives_SHA_verified'] == 96
          and support['identical_support_across_models_within_each_fold_role'] is True
          and support['original_frozen_cache_support_verified'] is True
          and support['exact_archived_bytes_authenticated_separately_by_SHA'] is True
          and support['new_model_forwards'] == support['new_optimizer_calls'] == 0
          and support['verifier_sha256'] == c.sha(verifier), 'LOCAL_96_ARCHIVE_AUDIT_NOT_AUTHENTICATED_PASS')
    supplementary_path = c.PUBLIC / 'SUPPLEMENTARY_REUSE_RECEIPT_IDENTITY.json'
    supplementary = c.read(supplementary_path)
    _need(supplementary['status'] == 'PASS' and supplementary['reused_receipts_passed'] == 28
          and supplementary['reused_receipts_failed'] == 0 and set(supplementary['units']) == set(reused)
          and supplementary['execution_lock_sha256'] == complete['lock_sha256']
          and supplementary['frozen_reuse_authentication_sha256'] == c.sha(c.PUBLIC / 'REUSE_AUTHENTICATION.json')
          and supplementary['supplementary_script_sha256'] == c.sha(c.REPORT / 'SUPPLEMENTARY_REUSE_IDENTITY_CHECK.py'),
          'SUPPLEMENTARY_28_REUSE_IDENTITIES_NOT_AUTHENTICATED_PASS')
    _need(all(row['status'] == 'PASS' and row['actual_receipt_sha256'] == row['expected_receipt_sha256']
              for row in supplementary['units'].values()), 'SUPPLEMENTARY_REUSE_UNIT_NOT_PASS')
    for path, kind in ((ledger_path, 'local_source_ledger'), (support_path, 'local_96_support_audit'),
                       (supplementary_path, 'supplementary_reuse_identity'), (verifier, 'local_audit_program')):
        index.add(path, kind)
    return ledger


def _new_fits(index, new, ledger):
    _need({path.stem for path in (c.PUBLIC / 'fits').glob('*.json')} == set(new),
          'LOCAL_NEW_FIT_SET_MISMATCH')
    files, snapshots = 0, 0
    for name, unit in sorted(new.items()):
        _marker(index, 'fits', name)
        receipt_path = c.PUBLIC / 'fits' / (name + '.json')
        receipt = c.read(receipt_path)
        root = c.PRIVATE / 'fits' / name
        _need(receipt['status'] == 'COMPLETE' and receipt['unit'] == unit
              and receipt['lock_sha256'] == c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'),
              'NEW_FIT_RECEIPT_IDENTITY_INVALID')
        _need(receipt['successful_updates'] == ledger['units'][name]['successful_updates']
              and receipt['selected_update'] == ledger['units'][name]['selected_update'],
              'NEW_FIT_SOURCE_AUDIT_STATE_MISMATCH')
        index.add(receipt_path, 'new_fit_receipt', name)
        for filename, field in (('selected.pt', 'selected_checkpoint_sha256'),
                                ('last.pt', 'resume_checkpoint_sha256'),
                                ('history.json', 'history_sha256'),
                                ('source_validation.npz', 'validation_archive_sha256')):
            index.add(root / filename, 'new_' + filename, name, receipt[field])
        history = c.read(root / 'history.json')
        _need(len(history) == receipt['validation_count'], 'TRAINING_HISTORY_COUNT_MISMATCH')
        for row in history:
            for field, digest_field in (('validation_archive_path', 'validation_archive_sha256'),
                                         ('cell_archive_path', 'cell_archive_sha256')):
                path = (root / row[field]).resolve()
                _need(path.is_relative_to(root.resolve()), 'VALIDATION_SNAPSHOT_ESCAPES_FIT')
                index.add(path, 'new_validation_snapshot', name, row[digest_field])
        _need(len(list((root / 'steps').glob('*.json'))) == receipt['attempts'],
              'NEW_TRAINING_STEP_RECORDS_MISSING')
        files += index.tree(root, 'complete_new_fit_file', name)
        snapshots += len(history)
        print('DELIVERY_FIT_INDEXED', name, 'FILES', files, flush=True)
    return files, snapshots


def _reuse(index, reused):
    auth = c.read(c.PUBLIC / 'REUSE_AUTHENTICATION.json')
    bindings = c.read(c.PRIVATE / 'REUSE_BINDINGS.json')
    _need(set(auth) == set(bindings) == set(reused), 'REUSE_BINDING_SET_INVALID')
    original_resume = 0
    for name in sorted(reused):
        row, binding = auth[name], bindings[name]
        index.add(binding['selected_path'], 'reused_selected', name, row['selected_checkpoint_sha256'])
        index.add(binding['evaluation_receipt_path'], 'reused_original_evaluation_receipt', name,
                  row['old_evaluation_receipt_sha256'])
        index.add(binding['fit_receipt_path'], 'reused_original_fit_receipt', name,
                  row['old_fit_receipt_sha256'])
        fit = c.read(binding['fit_receipt_path'])
        fit_root = Path(binding['fit_root'])
        for filename, field in (('history.json', 'history_sha256'),
                                ('source_validation.npz', 'validation_archive_sha256')):
            index.add(fit_root / filename, 'reused_' + filename, name, fit[field])
        last = fit_root / 'last.pt'
        if not last.exists():
            # C0 seed42 was copied without its resume file; retain and verify
            # its original FAIR trajectory rather than inventing a new fit.
            _need(row['old_unit']['arm'] == 'C0' and row['old_unit']['seed'] == 42,
                  'REUSED_RESUME_CHECKPOINT_MISSING')
            original = (c.legacy_root().parent / '_mamba_flow_fair_confirmation_worktree'
                        / '.cache/mamba_flow_fair_confirmation_v1/fits' / fit['unit']['name'])
            last = original / 'last.pt'
            index.add(original / 'history.json', 'reused_original_training_history', name,
                      fit['history_sha256'])
            original_resume += 1
        index.add(last, 'reused_original_resume', name, fit['resume_checkpoint_sha256'])
    _need(original_resume == 4, 'REUSED_C0_ORIGINAL_RESUME_DEPENDENCIES_INVALID')
    return original_resume


def _evaluations_and_cutoffs(index, units, new):
    _need({path.stem for path in (c.PUBLIC / 'evaluation_receipts').glob('*.json')} == set(units),
          'LOCAL_48_EVALUATION_SET_MISMATCH')
    archive_count, cutoff_count = 0, 0
    seal_sha = c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json')
    for name, unit in sorted(units.items()):
        _marker(index, 'evaluations', name)
        path = c.PUBLIC / 'evaluation_receipts' / (name + '.json')
        receipt = c.read(path)
        _need(receipt['status'] == 'COMPLETE' and receipt['unit'] == unit
              and receipt['source_selection_seal_sha256'] == seal_sha
              and receipt['target_used_for_selection'] is False and receipt['new_optimizer_updates'] == 0
              and receipt['reused_archives'] == (unit['action'] == 'reuse'),
              'EVALUATION_RECEIPT_IDENTITY_INVALID')
        index.add(path, 'local_evaluation_receipt', name)
        selected = (c.PRIVATE / 'fits' / name / 'selected.pt' if name in new
                    else Path(c.read(c.PRIVATE / 'REUSE_BINDINGS.json')[name]['selected_path']))
        index.add(selected, 'evaluated_selected_checkpoint', name, receipt['selected_checkpoint_sha256'])
        for role in ('source', 'target'):
            index.add(c.PRIVATE / 'evaluations' / name / (role + '.npz'),
                      'local_prediction_archive_with_labels_and_masks', name,
                      receipt['outputs'][role]['archive_sha256'])
            index.add(c.PRIVATE / 'evaluations' / name / (role + '_cells.json'),
                      'private_per_battery_metrics', name)
            archive_count += 1
        if name in new:
            _marker(index, 'diagnostics', name)
            root = c.PRIVATE / 'cutoff_analysis' / name
            expected = {'K40.npz', 'K60.npz', 'K80.npz'}
            if unit['arm'] == 'O-MULTI':
                expected.add('K100_theta.npz')
            _need({path.name for path in root.glob('*.npz')} == expected,
                  'REGISTERED_SOURCE_CUTOFF_ARCHIVES_MISSING_OR_EXTRA')
            cutoff_count += len(expected)
            index.tree(root, 'source_only_short_prefix_analysis', name)
            summary_path = c.PUBLIC / 'cutoff_analysis' / (name + '.json')
            summary = c.read(summary_path)
            _need(summary['unit'] == name and summary['scope'] == 'source_validation_only'
                  and summary['optimizer_updates'] == 0 and summary['model_or_threshold_selected'] is False
                  and summary['extra_query_or_supervision_labels_used'] is False,
                  'SOURCE_CUTOFF_SUMMARY_SCOPE_INVALID')
            index.add(summary_path, 'source_only_cutoff_summary', name)
    _need(archive_count == 96 and cutoff_count == 68, 'LOCAL_ARCHIVE_COUNTS_INVALID')
    return archive_count, cutoff_count


def _data_and_scalers(index):
    old_private = c.legacy_root() / '.cache/state_dynamics_shared_flow_v1'
    old_public = c.legacy_root() / 'results/state_dynamics_shared_flow_v1'
    auth = c.read(c.PUBLIC / 'INPUT_REUSE_AUTHENTICATION.json')
    index.add(old_private / 'DATA_AUTHENTICATION.json', 'old_frozen_data_authentication',
              expected=auth['legacy_data_authentication_sha256'])
    prior_path = old_private / 'LOCAL_DELIVERY_INDEX.json'
    prior_summary_path = old_public / 'LOCAL_DELIVERY_SUMMARY.json'
    prior_summary = c.read(prior_summary_path)
    _need(prior_summary['status'] == 'ALL_PRIMARY_PRIVATE_ARTIFACTS_LOCAL_SHA_VERIFIED',
          'OLD_DATA_INDEX_NOT_VERIFIED')
    index.add(prior_path, 'prior_private_delivery_index', expected=prior_summary['private_index_sha256'])
    index.add(prior_summary_path, 'prior_public_delivery_summary')
    prior = c.read(prior_path)
    _need(prior['status'] == 'PRIVATE_FULL_DELIVERY_INDEX', 'OLD_PRIVATE_INDEX_INVALID')
    candidates = {str(Path(row['path']).resolve()): row for row in prior['artifacts']
                  if row['kind'] == 'immutable_processed_data'}
    bindings = c.read(c.PRIVATE / 'DATA_BINDINGS.json')
    expected_names = {fold + '/' + role for fold in c.FOLDS for role in ('train', 'val', 'test')}
    _need(set(bindings) == set(auth['archives']) == expected_names, 'DATA_BINDING_SET_CHANGED')
    for name in sorted(expected_names):
        path = Path(bindings[name]).resolve()
        row = candidates.get(str(path))
        expected = auth['archives'][name]
        _need(row is not None and row['sha256'] == expected['sha256']
              and row['role'] == name.split('/')[1], 'ORIGINAL_DATA_PATH_OR_PRIOR_IDENTITY_CHANGED')
        index.add(path, 'original_frozen_data_cache', name, expected['sha256'],
                  prior_authenticated=True, expected_bytes=expected['bytes'])
    for fold in c.FOLDS:
        for filename, field in (('scaler.json', 'scaler_sha256'), ('aux_support.npz', 'aux_support_sha256')):
            index.add(old_private / 'data' / fold / filename, filename, fold, auth['folds'][fold][field])
        _need(c.read(old_private / 'data' / fold / 'scaler.json')['fit_role'] == 'source_train_only',
              'SCALER_NOT_SOURCE_TRAIN_ONLY')
    for filename in ('DATA_BINDINGS.json', 'REUSE_BINDINGS.json', 'BINDING.json'):
        index.add(c.PRIVATE / filename, 'private_local_binding')


def _planned_relocation(index):
    """Keep operational history distinct from the frozen logical fit budget."""
    path = c.PUBLIC / 'PLANNED_RELOCATION_VERIFICATION.json'
    row = c.read(path)
    expected = dict(planned_relocations=1, new_unique_training_trajectories=0,
        new_logical_optimizer_updates=0, physical_optimizer_replay_steps=18,
        maximum_unpersisted_training_batch_recomputation=1,
        maximum_incomplete_validation_recomputation=1,
        committed_intent_hashes_verified=18,
        full_pre_relocation_commit_files_verified=1)
    _need(row['status'] == 'PASS' and all(type(row.get(key)) is int and row[key] == value
                                         for key, value in expected.items()),
          'PLANNED_RELOCATION_NOT_VERIFIED_PASS')
    limitations = ('all_pre_relocation_commit_prefix_hashes_independently_available',
                   'pre_relocation_last_checkpoint_full_copy_retained',
                   'pre_relocation_INTENT_full_copies_retained',
                   'cross_gpu_bitwise_training_equivalence_proven')
    _need(all(row.get(key) is False for key in limitations),
          'PLANNED_RELOCATION_EVIDENCE_BOUNDARY_NOT_EXPLICIT')
    name = 'MATR_P-MULTI_seed2024'
    operation_path = c.PRIVATE / 'operations' / (name + '_GPU_RELOCATION.json')
    operation = c.read(operation_path)
    _need(operation['status'] == 'PLANNED_RELOCATION_COMPLETED_SAME_TRAINING_IDENTITY'
          and operation['unit']['name'] == name and operation['old_gpu'] == 7 and operation['new_gpu'] == 3
          and operation['scientific_configuration_changed'] is False
          and operation['new_initialization_training'] is False
          and operation['new_unique_training_trajectory'] is False
          and operation['lock_sha256'] == c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'),
          'PLANNED_RELOCATION_OPERATION_IDENTITY_INVALID')
    _need(row['pre_relocation_last_checkpoint_sha256'] == operation['last_checkpoint_sha256']
          and row['pre_relocation_last_commit_sha256'] == operation['last_commit_sha256'],
          'PRE_RELOCATION_FINGERPRINT_BINDING_MISMATCH')
    for artifact, digest_field, kind in (
        (c.REPORT / 'PLANNED_RELOCATION_VERIFIER.py', 'verifier_sha256', 'planned_relocation_verifier'),
        (operation_path, 'relocation_operation_sha256', 'planned_relocation_operation'),
        (c.PRIVATE / 'fits' / name / 'RECOVERY_ACCOUNTING.json', 'recovery_accounting_sha256', 'planned_recovery_accounting'),
        (c.PUBLIC / 'fits' / (name + '.json'), 'source_receipt_sha256', 'planned_relocation_source_receipt'),
        (c.PUBLIC / 'SOURCE_LEDGER_INDEPENDENT_AUDIT.json', 'source_ledger_audit_sha256', 'planned_relocation_source_audit'),
        (c.PRIVATE / 'bridge_receipts' / ('fits_' + name + '.json'), 'local_fit_bridge_marker_sha256', 'planned_relocation_bridge_marker')):
        index.add(artifact, kind, name, row[digest_field])
    index.add(path, 'planned_relocation_independent_verification')
    operation_files = index.tree(c.PRIVATE / 'operations', 'private_operational_history', name)
    worker_logs = index.tree(c.PRIVATE / 'logs', 'private_worker_log', None)
    for filename in ('logs/' + name + '_planned_resume.log', 'planned_resume_watcher.log',
                     'driver.log', 'SCHEDULER_EVENTS_train.json', 'SCHEDULER_EVENTS_evaluate.json',
                     'migrate_one.py', 'resume_after_relocation.py', 'start_resume_watcher.py',
                     'operations/RESUME_WATCHER_LAUNCH.json', 'operations/UNCHANGED_PIPELINE_RESTART.json'):
        index.add(c.PRIVATE / filename, 'planned_relocation_log_or_operational_program', name)
    if 'scheduler_events_sha256' in row:
        index.add(c.PRIVATE / 'SCHEDULER_EVENTS_train.json', 'planned_relocation_scheduler_events',
                  name, row['scheduler_events_sha256'])
    return dict(expected, **{key: False for key in limitations},
                private_operational_files_SHA_indexed=operation_files,
                private_worker_logs_SHA_indexed=worker_logs,
                verification_receipt_sha256=c.sha(path))


def run():
    index = LocalIndex()
    complete, units, new, reused, complete_outputs = _prerequisites(index)
    ledger = _existing_audits(index, complete, new, reused)
    fit_files, snapshots = _new_fits(index, new, ledger)
    original_resumes = _reuse(index, reused)
    predictions, cutoffs = _evaluations_and_cutoffs(index, units, new)
    _data_and_scalers(index)
    relocation = _planned_relocation(index)
    bridge_path = c.PRIVATE / 'LOCAL_BRIDGE_COMPLETE.json'
    bridge = c.read(bridge_path)
    _need(bridge['status'] == 'ALL_COMPLETED_UNIT_ARCHIVES_LOCAL'
          and bridge['fits'] == 20 and bridge['evaluations'] == 48,
          'LOCAL_BRIDGE_NOT_COMPLETE')
    index.add(bridge_path, 'local_bridge_complete')
    index.add(Path(__file__), 'final_delivery_verifier')
    private_path = c.PRIVATE / 'LOCAL_DELIVERY_INDEX.json'
    c.write(private_path, dict(
        status='PRIVATE_COMPLETE_LOCAL_DELIVERY_INDEX',
        execution_lock_sha256=complete['lock_sha256'],
        complete_receipt_sha256=c.sha(c.PUBLIC / 'COMPLETE.json'),
        artifacts=[index.rows[key] for key in sorted(index.rows)],
        complete_new_fit_roots={name: str((c.PRIVATE / 'fits' / name).resolve()) for name in sorted(new)},
        embedded_optimizer_RNG_and_AMP_scaler_retention='selected.pt_and_last.pt;40_prior_source_ledger_restores_PASS;current_bytes_SHA_reverified',
        planned_relocation_verification=relocation,
        recovery_evidence_boundary='18_recorded_INTENT_hashes_and_last_pre_relocation_COMMIT_authenticated;no_independent_full_checkpoint_or_INTENT_copies_or_full_pre_relocation_COMMIT_prefix;unpersisted_batch_and_validation_recomputation_each_bounded_by_one',
        prediction_labels_masks_and_identifiers='96_local_prediction_archives;prior_array_support_PASS;current_bytes_SHA_reverified',
        data_cache_identity_scope='prior_authenticated_index_SHA_plus_same_original_path_and_size;not_a_fresh_hash_of_original_data_bytes',
        old_9591_state_diagnostics_required_or_reaudited=False,
        new_prediction_array_decodes=0, new_checkpoint_restores=0,
        model_forward_calls=0, optimizer_updates=0,
        PRIVATE_PATHS_WEIGHTS_LABELS_MASKS_IDENTIFIERS_MUST_NOT_BE_PUBLISHED=True))
    output = dict(
        status='PASS', execution_lock_sha256=complete['lock_sha256'],
        complete_receipt_sha256=c.sha(c.PUBLIC / 'COMPLETE.json'),
        complete_output_files_SHA_verified=complete_outputs,
        new_training_completed=20, reused_units=28, core_evaluation_units=48,
        new_selected_checkpoints=20, new_resume_checkpoints=20,
        reused_selected_checkpoints=28, reused_original_resume_checkpoints=28,
        reused_original_FAIR_resume_dependencies=original_resumes,
        checkpoint_optimizer_RNG_and_AMP_scaler_prior_restores_PASS=40,
        complete_new_fit_files_SHA_indexed=fit_files,
        training_validation_snapshots_SHA_indexed=snapshots,
        local_prediction_archives_with_labels_and_masks_SHA_verified=predictions,
        registered_source_cutoff_archives_SHA_indexed=cutoffs,
        fit_bridge_markers=20, evaluation_bridge_markers=48, source_cutoff_bridge_markers=20,
        source_ledger_units_PASS=20, supplementary_reuse_receipt_identities_PASS=28,
        frozen_original_data_cache_bindings_verified=12, source_train_scalers_SHA_verified=4,
        auxiliary_support_archives_SHA_verified=4,
        planned_relocations=relocation['planned_relocations'],
        new_unique_training_trajectories_from_relocation=relocation['new_unique_training_trajectories'],
        new_logical_optimizer_updates_from_relocation=relocation['new_logical_optimizer_updates'],
        physical_optimizer_replay_steps=relocation['physical_optimizer_replay_steps'],
        maximum_unpersisted_training_batch_recomputation=relocation['maximum_unpersisted_training_batch_recomputation'],
        maximum_incomplete_validation_recomputation=relocation['maximum_incomplete_validation_recomputation'],
        pre_relocation_INTENT_hashes_verified=relocation['committed_intent_hashes_verified'],
        full_pre_relocation_commit_files_verified=relocation['full_pre_relocation_commit_files_verified'],
        all_pre_relocation_commit_prefix_hashes_independently_available=False,
        pre_relocation_last_checkpoint_full_copy_retained=False,
        pre_relocation_INTENT_full_copies_retained=False,
        cross_gpu_bitwise_training_equivalence_proven=False,
        private_operational_files_SHA_indexed=relocation['private_operational_files_SHA_indexed'],
        private_worker_logs_SHA_indexed=relocation['private_worker_logs_SHA_indexed'],
        planned_relocation_verification_sha256=relocation['verification_receipt_sha256'],
        original_data_bytes_rehashed=False, original_data_identity_reuses_prior_authenticated_index=True,
        private_artifact_entries=len(index.rows), private_delivery_index_sha256=c.sha(private_path),
        verifier_sha256=c.sha(Path(__file__)), prediction_arrays_decoded=0,
        checkpoints_restored=0, model_forward_calls=0, optimizer_updates=0,
        old_9591_state_diagnostics_required_or_reaudited=False,
        Git_publish_calls=0, private_paths_or_arrays_in_public_output=False)
    public_guard(output)
    c.write(c.PUBLIC / 'FINAL_DELIVERY_VERIFICATION.json', output)
    print('FINAL_LOCAL_DELIVERY_PASS 20_NEW 28_REUSED 48_EVAL 96_ARCHIVES', flush=True)
    return output


if __name__ == '__main__':
    run()

"""Bounded local delivery checks: 24 new source fits and 80 core NPZ files.

No model is constructed or forwarded and no optimizer is instantiated or run.
Step files are enumerated by name only. Per-step hashes/losses and RAW caches
are not reread; frozen receipts provide component counts, while server replay
authenticates and independently scores the complete validation histories.
"""
from pathlib import Path
import argparse
import math
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.multiprefix_loss_attribution import common as c

PROGRESS = c.PUBLIC/'LOCAL_SOURCE_DELIVERY_PROGRESS.json'
FINAL = c.PUBLIC/'LOCAL_DELIVERY_VERIFICATION.json'
INDEX = c.PRIVATE/'LOCAL_CORE_FILE_INDEX.json'
SUPPORT_KEYS = ('target_encoded', 'score_mask', 'loss_mask', 'ids', 'domains',
                'legacy_score_mask', 'anchor_label_encoded', 'anchor_capacity_state')
CORE = (('selected.pt', 'selected_checkpoint_sha256'),
        ('last.pt', 'resume_checkpoint_sha256'), ('history.json', 'history_sha256'),
        ('source_validation.npz', 'validation_archive_sha256'))
torch.set_num_threads(2)


def require(condition, label):
    if not condition:
        raise AssertionError(label)


class Inventory:
    """Cache SHA only for the named core files, never for a directory tree."""
    def __init__(self, lock_sha):
        self.lock_sha, self.verifier_sha = lock_sha, c.sha(Path(__file__))
        self.entries = {}
        if INDEX.exists():
            previous = c.read(INDEX)
            require(previous['verifier_sha256'] == self.verifier_sha
                    and previous['lock_sha256'] == lock_sha, 'CORE_INDEX_IDENTITY')
            self.entries = previous['entries']

    def add(self, path, role, expected=None):
        path = Path(path).resolve()
        require(path.is_file(), 'CORE_ENTITY_FILE_MISSING')
        key, stat = str(path), path.stat()
        old = self.entries.get(key)
        unchanged = (old is not None and old['bytes'] == stat.st_size
                     and old['mtime_ns'] == stat.st_mtime_ns)
        digest = old['sha256'] if unchanged else c.sha(path)
        after = path.stat()
        require((stat.st_size, stat.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                'CORE_FILE_CHANGED_DURING_READ')
        if expected is not None:
            require(digest == expected, 'CORE_FILE_SHA256_MISMATCH')
        roles = set(old.get('roles', [])) if old else set()
        roles.add(role)
        self.entries[key] = dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                                 sha256=digest, roles=sorted(roles))
        return digest

    def flush(self):
        c.write(INDEX, dict(status='NAMED_CORE_FILES_INDEXED', entries=self.entries,
            file_count=len(self.entries), lock_sha256=self.lock_sha,
            verifier_sha256=self.verifier_sha,
            scope='named_core_files_only;no_step_file_hashes;no_recursive_tree_scan',
            cached_SHA_reused_only_when_path_size_and_mtime_ns_unchanged=True))
        return c.sha(INDEX)


def _finite_tensors(value):
    if torch.is_tensor(value):
        require(bool(torch.isfinite(value).all()), 'NONFINITE_CHECKPOINT_TENSOR')
    elif isinstance(value, dict):
        for item in value.values():
            _finite_tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _finite_tensors(item)


def _point_mape(archive):
    p = (np.float32(.8)+np.float32(.2)*archive['prediction'].astype(np.float32)).astype(np.float64)
    y = (np.float32(.8)+np.float32(.2)*archive['target_encoded'].astype(np.float32)).astype(np.float64)
    mask = archive['score_mask'].copy()
    mask[:, :100] = False
    mask &= y > .01
    total, points = 0., 0
    for number in range(len(p)):
        use = mask[number]
        count = int(use.sum())
        if count:
            require(np.isfinite(p[number, use]).all() and np.isfinite(y[number, use]).all(),
                    'NONFINITE_SCORED_SELECTED_PREDICTION')
            total += float(100*np.mean(np.abs(p[number, use]-y[number, use])/y[number, use]))*count
            points += count
    require(points > 0, 'NO_SOURCE_SCORING_SUPPORT')
    return total/points, points


def _replay_selection(history, receipt, cfg):
    require(len(history) == receipt['validation_count'] == receipt['successful_updates']//100,
            'SOURCE_HISTORY_COUNT')
    best, selected, stale = float('inf'), None, 0
    for index, row in enumerate(history, 1):
        update = index*100
        require(row['update'] == row['attempt'] == update and update <= 4000,
                'SOURCE_HISTORY_UPDATE_ORDER')
        value = row['source_validation']['full']['point_MAPE']
        require(math.isfinite(value), 'NONFINITE_SAVED_SOURCE_SELECTION_SCORE')
        improve = value < best-cfg['checkpoint_tie_tolerance']
        if improve:
            best, selected = value, update
        stale = 0 if update <= 1500 or improve else stale+1
        require(row['selected'] is improve and row['stale'] == stale, 'SOURCE_SELECTION_RULE')
        require(index == len(history) or not (update == 4000 or stale >= 10),
                'SOURCE_TRAINING_CONTINUED_AFTER_STOP')
    require(selected == receipt['selected_update'] and (history[-1]['update'] == 4000 or stale >= 10),
            'SOURCE_SELECTED_UPDATE_OR_STOP')
    require(receipt['cap_reached'] is (history[-1]['update'] == 4000)
            and receipt['patience_reached'] is (stale >= 10), 'SOURCE_STOP_FLAGS')
    chosen = next(row for row in history if row['update'] == selected)
    require(chosen['source_validation'] == receipt['source_validation'], 'SOURCE_SELECTED_SAVED_SCORE')
    return chosen, stale


def _schedule(train_cells, updates, arm):
    """Count batch geometry only; no shuffle regeneration or label access."""
    require(train_cells > 0, 'POSITIVE_TRAIN_CELL_COUNT')
    counts = {str(k): dict(attempts=0, samples=0) for k in (40, 60, 80, 100)}
    cursor, epoch, samples, microbatches = 0, 1, 0, 0
    prefix_samples = {}
    for step in range(updates):
        batch = min(32, train_cells-cursor)
        cutoff = 100 if arm == 'O-REPEAT100' else (40, 60, 80)[step % 3]
        counts[str(cutoff)]['attempts'] += 1
        counts[str(cutoff)]['samples'] += batch
        samples += batch
        microbatches += (batch+7)//8
        cursor += batch
        if cursor == train_cells:
            cursor, epoch = 0, epoch+1
        if (step+1) % 100 == 0:
            prefix_samples[step+1] = samples
    return dict(counts=counts, samples=samples, microbatches=microbatches,
                cursor=cursor, epoch=epoch, prefix_samples=prefix_samples)


def _accounting(receipt, last_state):
    arm, updates = receipt['unit']['arm'], receipt['successful_updates']
    require(receipt['attempts'] == updates and receipt['amp_skips'] == 0
            and 2500 <= updates <= 4000, 'SUCCESSFUL_UPDATE_BUDGET')
    require(last_state['epoch'] > 1, 'TRAIN_CARDINALITY_NOT_INFERABLE_FROM_CHECKPOINT')
    numerator = last_state['samples']-last_state['cursor']
    require(numerator % (last_state['epoch']-1) == 0, 'CHECKPOINT_EPOCH_SAMPLE_GEOMETRY')
    train_cells = numerator//(last_state['epoch']-1)
    schedule = _schedule(train_cells, updates, arm)
    require(schedule['samples'] == receipt['sample_presentations']
            == receipt['successful_sample_presentations'] == receipt['auxiliary_input_presentations']
            == last_state['samples'] == last_state['successful_samples']
            == last_state['aux_input_presentations'], 'SAMPLE_PRESENTATION_TOTALS')
    require((schedule['epoch'], schedule['cursor']) == (last_state['epoch'], last_state['cursor']),
            'FINAL_BATCH_CURSOR')
    require(receipt['training_main_forward_microbatches']
            == receipt['training_auxiliary_forward_microbatches'] == schedule['microbatches'],
            'MAIN_AUXILIARY_FORWARD_TOTALS')
    use_future, use_anchor = arm != 'O-AUX-ANCHOR', arm != 'O-AUX-FUTURE'
    require(receipt['auxiliary_future_supervision'] is use_future
            and receipt['auxiliary_anchor_supervision'] is use_anchor
            and receipt['auxiliary_anchor_support_loaded'] is (arm == 'O-AUX-ANCHOR')
            and receipt['independent_second_forward'] is True
            and receipt['additional_model_parameters'] == 0, 'AUXILIARY_COMPONENT_FLAGS')
    main_q, main_a = receipt['main_future_label_presentations'], receipt['main_anchor_label_presentations']
    aux_q, aux_a = receipt['auxiliary_future_label_presentations'], receipt['auxiliary_anchor_label_presentations']
    require(0 < main_q <= 128*schedule['samples'] and 0 < main_a <= schedule['samples'],
            'MAIN_LEGAL_LABEL_VISITS')
    require(aux_q == (main_q if use_future else 0), 'AUXILIARY_FUTURE_LABEL_VISITS')
    if arm == 'O-AUX-FUTURE':
        require(aux_a == 0, 'FUTURE_ONLY_ACCESSED_AUXILIARY_ANCHOR')
    elif arm == 'O-REPEAT100':
        require(aux_a == main_a, 'REPEAT100_ANCHOR_LABEL_VISITS')
    else:
        require(0 < aux_a <= schedule['samples'], 'ANCHOR_ONLY_LEGAL_LABEL_VISITS')
    ledger = receipt['per_cutoff_supervision']
    require(set(ledger) == set(schedule['counts']), 'CUTOFF_ACCOUNTING_KEYS')
    require(receipt['auxiliary_cutoff_counts']
            == {k: value['attempts'] for k, value in schedule['counts'].items()}, 'CUTOFF_ROTATION_COUNTS')
    for cutoff, recorded in ledger.items():
        require(recorded['attempts'] == schedule['counts'][cutoff]['attempts']
                and recorded['samples'] == schedule['counts'][cutoff]['samples'], 'CUTOFF_ATTEMPT_SAMPLE_TOTALS')
        require(0 <= recorded['future_label_visits'] <= 128*recorded['samples']
                and 0 <= recorded['anchor_label_visits'] <= recorded['samples'], 'CUTOFF_LABEL_VISIT_BOUNDS')
        if not use_future:
            require(recorded['future_label_visits'] == 0, 'ANCHOR_ONLY_FUTURE_VISITS_NONZERO')
        if not use_anchor:
            require(recorded['anchor_label_visits'] == 0, 'FUTURE_ONLY_ANCHOR_VISITS_NONZERO')
        if recorded['attempts']:
            require(not use_future or recorded['future_label_visits'] > 0, 'ENABLED_FUTURE_COMPONENT_UNUSED')
            require(not use_anchor or recorded['anchor_label_visits'] > 0, 'ENABLED_ANCHOR_COMPONENT_UNUSED')
    require(sum(x['samples'] for x in ledger.values()) == schedule['samples']
            and sum(x['attempts'] for x in ledger.values()) == updates
            and sum(x['future_label_visits'] for x in ledger.values()) == aux_q
            and sum(x['anchor_label_visits'] for x in ledger.values()) == aux_a, 'PER_CUTOFF_SUPERVISION_TOTALS')
    return train_cells, schedule


def _checkpoint(path, expected_update, unit, initial, lock_sha, cfg, history):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    require(checkpoint['unit'] == unit and checkpoint['lock_sha256'] == lock_sha
            and checkpoint['initial_state_sha256'] == initial, 'CHECKPOINT_EXECUTION_IDENTITY')
    state = checkpoint['state']
    require(state['update'] == state['attempt'] == state['last_validated'] == expected_update
            and state['skips'] == 0 and state['history'] == history[:expected_update//100],
            'CHECKPOINT_UPDATE_AND_HISTORY')
    require(state['history'] and state['samples'] == state['history'][-1]['sample_presentations'],
            'CHECKPOINT_SAMPLE_PRESENTATIONS')
    require(checkpoint['scaler'] == {}, 'FP32_CHECKPOINT_SCALER')
    rng = checkpoint['rng']
    require(set(rng) == {'python', 'numpy', 'torch', 'cuda'}, 'CHECKPOINT_RNG_KEYS')
    require(rng['torch'].dtype == torch.uint8 and rng['torch'].ndim == 1
            and rng['torch'].numel() > 0 and isinstance(rng['cuda'], list) and len(rng['cuda']) == 1,
            'CHECKPOINT_SINGLE_VISIBLE_DEVICE_RNG')
    require(all(x.dtype == torch.uint8 and x.ndim == 1 and x.numel() > 0 for x in rng['cuda']),
            'CHECKPOINT_CUDA_RNG_FORMAT')
    require(isinstance(rng['python'], tuple) and len(rng['python']) == 3
            and rng['numpy'][0] == 'MT19937' and len(rng['numpy'][1]) == 624,
            'CHECKPOINT_PYTHON_NUMPY_RNG_FORMAT')
    optimizer = checkpoint['optimizer']
    steps = [float(item['step']) for item in optimizer['state'].values() if 'step' in item]
    require(steps and max(steps) == expected_update and all(0 <= x <= expected_update for x in steps),
            'CHECKPOINT_OPTIMIZER_UPDATE_COUNTERS')
    for group in optimizer['param_groups']:
        require(group['lr'] == cfg['learning_rate'] and group['weight_decay'] == cfg['weight_decay']
                and tuple(group['betas']) == tuple(cfg['betas']) and group['eps'] == cfg['eps']
                and group['amsgrad'] is cfg['amsgrad'], 'CHECKPOINT_OPTIMIZER_CONFIGURATION')
    _finite_tensors(checkpoint['model']); _finite_tensors(optimizer['state'])
    schema = [(key, tuple(value.shape), str(value.dtype)) for key, value in checkpoint['model'].items()]
    del checkpoint, optimizer
    return state, schema


class DeliveryCheck:
    def __init__(self):
        self.lock = c.verify_lock()
        self.lock_sha = c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
        self.inventory = Inventory(self.lock_sha)
        self.units = {row['name']: row for row in c.units()}
        self.new = {name: row for name, row in self.units.items() if row['action'] == 'new_train'}
        require(len(self.new) == 24 and len(self.units) == 40, 'REGISTERED_MATRIX')
        self.auth = c.read(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')
        self.reuse = c.read(c.PUBLIC/'REUSE_AUTHENTICATION.json')
        self.bindings = c.read(c.PRIVATE/'REUSE_BINDINGS.json')
        self.references = {}
        self.checked = {}
        if PROGRESS.exists():
            prior = c.read(PROGRESS)
            require(prior['verifier_sha256'] == self.inventory.verifier_sha
                    and prior['lock_sha256'] == self.lock_sha, 'SOURCE_PROGRESS_IDENTITY')
            self.checked = prior['units']
            require(set(self.checked) <= set(self.new), 'SOURCE_PROGRESS_COHORT')
            for name, row in self.checked.items():
                self.inventory.add(c.PUBLIC/'fits'/(name+'.json'), 'new_fit_receipt', row['source_receipt_sha256'])
                self.inventory.add(c.PRIVATE/'bridge_receipts'/('fits_'+name+'.json'),
                                   'new_fit_transport_marker', row['fit_bridge_marker_sha256'])
                for filename, field in CORE:
                    self.inventory.add(c.PRIVATE/'fits'/name/filename, 'new_fit_core', row['core_sha256'][filename])
        for path, role in ((c.REPORT/'EXPERIMENT_LOCK.json', 'execution_lock'),
                           (c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json', 'input_authentication'),
                           (c.PUBLIC/'REUSE_AUTHENTICATION.json', 'reuse_authentication'),
                           (c.PRIVATE/'REUSE_BINDINGS.json', 'private_reuse_bindings'),
                           (c.PRIVATE/'BINDING.json', 'private_root_binding')):
            self.inventory.add(path, role)
        legacy = c.legacy_root()/'.cache/state_dynamics_shared_flow_v1'
        self.inventory.add(legacy/'DATA_AUTHENTICATION.json', 'old_frozen_data_authentication',
                           self.auth['legacy_data_authentication_sha256'])
        for fold in c.FOLDS:
            for filename, key in (('scaler.json', 'scaler_sha256'), ('aux_support.npz', 'aux_support_sha256')):
                self.inventory.add(legacy/'data'/fold/filename, 'frozen_scaler_or_auxiliary_support',
                                   self.auth['folds'][fold][key])
            require(c.read(legacy/'data'/fold/'scaler.json')['fit_role'] == 'source_train_only',
                    'SOURCE_ONLY_SCALER_FIT_ROLE')

    def reference(self, fold, role):
        key = fold, role
        if key not in self.references:
            if role == 'target':
                c.verify_source_seal()
            name = f'{fold}_O-NONE_seed3407'
            binding, auth = self.bindings[name], self.reuse[name]
            path = Path(binding[role+'_archive'])
            self.inventory.add(path, 'authenticated_reused_cohort_reference', auth[role+'_archive_sha256'])
            with np.load(path, allow_pickle=False) as archive:
                self.references[key] = {item: archive[item].copy() for item in SUPPORT_KEYS}
        return self.references[key]

    def check_support(self, archive, fold, role, is_new):
        reference = self.reference(fold, role)
        for key in SUPPORT_KEYS:
            np.testing.assert_array_equal(archive[key], reference[key])
        require(archive['score_mask'].dtype == archive['loss_mask'].dtype == np.bool_, 'BOOLEAN_SCORING_SUPPORT')
        if is_new:
            require('scaler_sha256' in archive and 'query_records' in archive, 'NEW_ARCHIVE_SCALER_QUERY_FIELDS')
        if 'scaler_sha256' in archive:
            require(str(archive['scaler_sha256']) == self.auth['folds'][fold]['scaler_sha256'],
                    'ARCHIVE_SOURCE_SCALER_IDENTITY')
        if 'query_records' in archive:
            np.testing.assert_array_equal(archive['query_records'], c.QUERY)
        size = len(reference['ids'])
        require(archive['queries'].shape == (size, 128)
                and archive['learned_anchor'].shape == (size,)
                and archive['prediction'].shape == (size, 5000), 'ARCHIVED_PREDICTION_GEOMETRY')
        require(all(np.isfinite(archive[key]).all() for key in ('queries', 'learned_anchor', 'prediction')),
                'NONFINITE_ARCHIVED_PREDICTION')

    def marker(self, name, kind, receipt_sha, core):
        path = c.PRIVATE/'bridge_receipts'/(kind+'_'+name+'.json')
        marker = c.read(path)
        require(marker['status'] == 'DOWNLOADED_HASH_VERIFIED' and marker['unit'] == name
                and marker['kind'] == kind and marker['receipt_sha256'] == receipt_sha
                and marker['private_entity_artifacts_retained'] is True and marker['member_count'] > 0
                and marker['verified_core_files'] == core, 'COMPLETED_TRANSPORT_MARKER_IDENTITY')
        return self.inventory.add(path, 'completed_transport_marker')

    def audit_fit(self, name):
        unit, root = self.new[name], c.PRIVATE/'fits'/name
        receipt_path = c.PUBLIC/'fits'/(name+'.json')
        receipt_sha = self.inventory.add(receipt_path, 'new_fit_receipt')
        receipt = c.read(receipt_path)
        cfg = self.lock['configurations'][unit['arm']]
        require(receipt['status'] == 'COMPLETE' and receipt['unit'] == unit
                and receipt['lock_sha256'] == self.lock_sha and receipt['configuration'] == cfg,
                'NEW_SOURCE_FIT_IDENTITY')
        initial = self.lock['initializations'][str(unit['seed'])]['initial_state_sha256']
        require(receipt['build']['initial_state_sha256'] == initial
                and receipt['build']['builder_arm'] == 'O-MULTI'
                and receipt['build']['loss_arm'] == unit['arm']
                and receipt['build']['new_parameters'] == 0, 'NEW_SOURCE_MODEL_INITIALIZATION')
        core = {filename: self.inventory.add(root/filename, 'new_fit_core', receipt[field])
                for filename, field in CORE}
        marker_sha = self.marker(name, 'fits', receipt_sha, core)
        begin = c.read(root/'BEGIN.json')
        self.inventory.add(root/'BEGIN.json', 'new_fit_begin_identity')
        require(begin['unit'] == unit and begin['lock_sha256'] == self.lock_sha
                and begin['configuration'] == cfg and begin['build']['initial_state_sha256'] == initial,
                'NEW_SOURCE_BEGIN_IDENTITY')
        history = c.read(root/'history.json')
        chosen, stale = _replay_selection(history, receipt, cfg)
        for row in history:
            for key in ('validation_archive_path', 'cell_archive_path'):
                path = (root/row[key]).resolve()
                require(path.is_relative_to(root.resolve()) and path.is_file(), 'FULL_SOURCE_VALIDATION_ENTITY_MISSING')
        expected_names = {f'{number:07d}.json' for number in range(1, receipt['attempts']+1)}
        require({path.name for path in (root/'steps').glob('*.json')} == expected_names,
                'STEP_FILENAME_CONTINUITY_ONLY')
        last, schema = _checkpoint(root/'last.pt', receipt['successful_updates'], unit,
                                    initial, self.lock_sha, cfg, history)
        selected, selected_schema = _checkpoint(root/'selected.pt', receipt['selected_update'], unit,
                                                initial, self.lock_sha, cfg, history)
        require(schema == selected_schema and last['best_update'] == selected['best_update']
                == receipt['selected_update'] and last['stale'] == stale,
                'SELECTED_RESUME_SCHEMA_AND_SELECTION')
        require(last['best_score'] == selected['best_score'] == chosen['source_validation']['full']['point_MAPE'],
                'SELECTED_RESUME_SAVED_BEST_SCORE')
        train_cells, schedule = _accounting(receipt, last)
        require(selected['samples'] == schedule['prefix_samples'][receipt['selected_update']]
                and all(row['sample_presentations'] == schedule['prefix_samples'][row['update']] for row in history),
                'HISTORY_AND_SELECTED_SAMPLE_GEOMETRY')
        require(receipt['scaler_sha256'] == self.auth['folds'][unit['fold']]['scaler_sha256'],
                'SOURCE_FIT_SCALER_IDENTITY')
        with np.load(root/'source_validation.npz', allow_pickle=False) as archive:
            self.check_support(archive, unit['fold'], 'source', True)
            independent, points = _point_mape(archive)
        difference = abs(independent-chosen['source_validation']['full']['point_MAPE'])
        require(difference <= 1e-8, 'SELECTED_SOURCE_POINT_MAPE_RECOMPUTATION')
        boundary = root/'boundaries'/f"{receipt['attempts']:07d}.json"
        self.inventory.add(boundary, 'final_source_checkpoint_boundary')
        require(c.read(boundary) == dict(attempt=receipt['attempts'], update=receipt['successful_updates'],
                checkpoint_sha256=receipt['resume_checkpoint_sha256']), 'FINAL_SOURCE_BOUNDARY_IDENTITY')
        recovery = root/'RECOVERY_ACCOUNTING.json'
        if recovery.exists():
            self.inventory.add(recovery, 'source_recovery_accounting')
            require(c.read(recovery) == receipt['recovery'], 'SOURCE_RECOVERY_ACCOUNTING')
        else:
            require(receipt['recovery']['materialized'] == receipt['recovery']['original_pending'] == 0,
                    'MISSING_NONZERO_RECOVERY_ACCOUNTING')
        return dict(status='PASS_CORE_ARTIFACTS_AND_RECEIPT_ACCOUNTING', unit=name,
            successful_updates=receipt['successful_updates'], attempts=receipt['attempts'],
            selected_update=receipt['selected_update'], training_cells_inferred_from_resume=train_cells,
            sample_presentations=receipt['sample_presentations'],
            main_forward_microbatches=receipt['training_main_forward_microbatches'],
            auxiliary_forward_microbatches=receipt['training_auxiliary_forward_microbatches'],
            main_future_label_visits=receipt['main_future_label_presentations'],
            main_anchor_label_visits=receipt['main_anchor_label_presentations'],
            auxiliary_future_label_visits=receipt['auxiliary_future_label_presentations'],
            auxiliary_anchor_label_visits=receipt['auxiliary_anchor_label_presentations'],
            cutoff_counts=receipt['auxiliary_cutoff_counts'],
            validation_scalars_replayed=len(history), selected_source_scoring_points=points,
            independent_selected_point_MAPE_difference=difference,
            step_filenames_verified=len(expected_names), step_files_parsed=0, step_files_hashed=0,
            core_sha256=core, source_receipt_sha256=receipt_sha, fit_bridge_marker_sha256=marker_sha,
            model_forwards=0, optimizer_calls=0, RAW_cache_archives_decoded=0)

    def save_progress(self):
        index_sha = self.inventory.flush()
        updates = sum(row['successful_updates'] for row in self.checked.values())
        require(updates <= 96000, 'TOTAL_NEW_UPDATE_CAP')
        c.write(PROGRESS, dict(status='PASS_ALL24_NEW_SOURCE_CORE_ARTIFACTS' if len(self.checked) == 24
                else 'PASS_AVAILABLE_SOURCE_FITS_REMAINDER_PENDING',
            new_source_fits_verified=len(self.checked), units=self.checked,
            successful_updates=updates, lock_sha256=self.lock_sha,
            private_core_file_index_sha256=index_sha, named_core_files_indexed=len(self.inventory.entries),
            verifier_sha256=self.inventory.verifier_sha, new_model_forwards=0, new_optimizer_calls=0,
            target_prediction_archives_decoded=0, RAW_cache_archives_decoded=0,
            step_files_parsed=0, step_files_hashed=0,
            source_history_scope='saved_scalar_selection_replay;full_snapshot_score_recomputation_delegated_to_server'))

    def final_ready(self):
        return (len(self.checked) == 24 and (c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json').exists()
                and (c.PUBLIC/'COMPLETE.json').exists()
                and all((c.PRIVATE/'bridge_receipts'/('evaluations_'+name+'.json')).exists() for name in self.units))

    def verify_reused_entities(self):
        names = {name for name, unit in self.units.items() if unit['action'] == 'reuse'}
        require(set(self.bindings) == set(self.reuse) == names and len(names) == 16, 'REUSED_COHORT_BINDINGS')
        for name in sorted(names):
            binding, auth = self.bindings[name], self.reuse[name]
            root = Path(binding['fit_root'])
            self.inventory.add(binding['fit_receipt_path'], 'reused_fit_receipt', auth['old_fit_receipt_sha256'])
            self.inventory.add(binding['evaluation_receipt_path'], 'reused_evaluation_receipt', auth['old_evaluation_receipt_sha256'])
            fit, evaluation = c.read(binding['fit_receipt_path']), c.read(binding['evaluation_receipt_path'])
            require(evaluation['status'] == 'COMPLETE' and evaluation['unit'] == auth['old_unit']
                    and fit['build']['initial_state_sha256'] == auth['initial_state_sha256'],
                    'REUSED_FULL_RECEIPT_IDENTITY')
            require(Path(binding['selected_path']).resolve() == (root/'selected.pt').resolve(),
                    'REUSED_SELECTED_BINDING_LOCATION')
            for filename, field in CORE[:3]:
                expected = fit[field]
                if filename == 'selected.pt':
                    require(expected == auth['selected_checkpoint_sha256'] == evaluation['selected_checkpoint_sha256'],
                            'REUSED_SELECTED_CHECKPOINT_IDENTITY')
                self.inventory.add(root/filename, 'reused_selected_resume_or_history', expected)
            for role in ('source', 'target'):
                require(Path(binding[role+'_archive']).is_file()
                        and evaluation['outputs'][role]['archive_sha256'] == auth[role+'_archive_sha256'],
                        'REUSED_ORIGINAL_PREDICTION_ENTITY_RETAINED')

    def verify_final(self):
        require(self.final_ready(), 'FINAL_DELIVERY_NOT_READY')
        c.verify_source_seal()
        seal_path, complete_path = c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json', c.PUBLIC/'COMPLETE.json'
        seal_sha = self.inventory.add(seal_path, 'new_source_selection_seal')
        complete_sha = self.inventory.add(complete_path, 'final_server_complete')
        complete = c.read(complete_path)
        updates = sum(row['successful_updates'] for row in self.checked.values())
        require(complete['status'] == 'COMPLETE_VERIFIED' and complete['new_training_completed'] == 24
                and complete['reused_units'] == 16 and complete['core_evaluation_units'] == 40
                and complete['successful_updates'] == updates and complete['failed_training'] == 0
                and complete['unstarted_authorized_training'] == 0
                and complete['lock_sha256'] == self.lock_sha
                and complete['source_selection_seal_sha256'] == seal_sha
                and complete['target_used_for_selection'] is False, 'FINAL_SERVER_COMPLETION_IDENTITY')
        self.verify_reused_entities()
        require({path.stem for path in (c.PUBLIC/'evaluation_receipts').glob('*.json')} == set(self.units),
                'FINAL_EVALUATION_RECEIPT_COHORT')
        count, new_count, reused_count, comparisons = 0, 0, 0, 0
        query_sha = __import__('hashlib').sha256(np.ascontiguousarray(c.QUERY).tobytes()).hexdigest()
        validations = 0
        for name, unit in self.units.items():
            path = c.PUBLIC/'evaluation_receipts'/(name+'.json')
            receipt_sha = self.inventory.add(path, 'core_evaluation_receipt')
            receipt = c.read(path)
            reused = unit['action'] == 'reuse'
            require(receipt['status'] == 'COMPLETE' and receipt['unit'] == unit
                    and receipt['lock_sha256'] == self.lock_sha
                    and receipt['source_selection_seal_sha256'] == seal_sha
                    and receipt['target_used_for_selection'] is False
                    and receipt['new_optimizer_updates'] == 0
                    and receipt['reused_archives'] is reused, 'FINAL_EVALUATION_IDENTITY')
            expected_weight = (self.reuse[name]['selected_checkpoint_sha256'] if reused
                               else c.read(c.PUBLIC/'fits'/(name+'.json'))['selected_checkpoint_sha256'])
            require(receipt['selected_checkpoint_sha256'] == expected_weight,
                    'FINAL_EVALUATION_SELECTED_CHECKPOINT')
            require(receipt['validation_snapshot_model_forward_calls'] == receipt['source_analysis_forward_calls'] == 0,
                    'UNREGISTERED_DIAGNOSTIC_FORWARD')
            if reused:
                require(receipt['validation_snapshots_replayed'] == 0 and receipt['main_prediction_forward_calls'] == 0,
                        'REUSED_UNIT_EXTRA_COMPUTE')
            else:
                expected_validations = self.checked[name]['validation_scalars_replayed']
                require(receipt['validation_snapshots_replayed'] == expected_validations
                        and receipt['maximum_restored_all_prediction_encoded_difference'] <= 1e-10,
                        'SERVER_FULL_HISTORY_REPLAY_AND_SELECTED_RESTORE')
                validations += expected_validations
            core = {}
            for role in ('source', 'target'):
                archive_path = c.PRIVATE/'evaluations'/name/(role+'.npz')
                output = receipt['outputs'][role]
                digest = self.inventory.add(archive_path, 'core_prediction_archive', output['archive_sha256'])
                core[role+'.npz'] = digest
                require(output['scaler_sha256'] == self.auth['folds'][unit['fold']]['scaler_sha256']
                        and output['query_records_sha256'] == query_sha, 'EVALUATION_SCALER_QUERY_BINDING')
                if reused:
                    require(digest == self.reuse[name][role+'_archive_sha256'], 'BYTE_IDENTICAL_OLD_ARCHIVE_REUSE')
                with np.load(archive_path, allow_pickle=False) as archive:
                    self.check_support(archive, unit['fold'], role, not reused)
                    require(output['cells'] == len(archive['ids']), 'EVALUATION_CELL_SUPPORT_COUNT')
                require((archive_path.parent/(role+'_cells.json')).is_file(), 'PER_CELL_ERROR_ENTITY_MISSING')
                comparisons += len(SUPPORT_KEYS)
                count += 1
                new_count += int(not reused)
                reused_count += int(reused)
            self.marker(name, 'evaluations', receipt_sha, core)
        require((count, new_count, reused_count) == (80, 48, 32), 'FINAL_PREDICTION_ARCHIVE_COUNTS')
        replay_path = c.PUBLIC/'INDEPENDENT_REPLAY.json'
        self.inventory.add(replay_path, 'server_independent_full_history_and_prediction_replay')
        replay = c.read(replay_path)
        require(replay['status'] == 'PASS' and replay['evaluation_units'] == 40
                and replay['expected_private_prediction_archives'] == 80
                and replay['validation_snapshots_replayed'] == validations
                and replay['new_selected_restore_max_encoded_difference'] <= 1e-10
                and replay['new_optimizer_updates'] == replay['source_analysis_forward_calls']
                == replay['validation_snapshot_model_forward_calls'] == 0, 'SERVER_INDEPENDENT_REPLAY_SUMMARY')
        index_sha = self.inventory.flush()
        result = dict(status='PASS', new_source_fits_verified=24, reused_core_units=16,
            core_evaluation_units=40, successful_updates=updates, maximum_new_successful_updates=96000,
            selected_and_resume_checkpoints_decoded=48, new_core_prediction_archives_SHA_verified=80,
            new_prediction_archives_with_embedded_scaler_query=48, byte_identical_reused_prediction_archives=32,
            source_selected_point_MAPE_recomputations=24,
            maximum_selected_source_point_MAPE_difference=max(
                row['independent_selected_point_MAPE_difference'] for row in self.checked.values()),
            source_history_scalar_selection_replays=sum(row['validation_scalars_replayed'] for row in self.checked.values()),
            source_history_snapshot_scores_independently_recomputed_by_server=validations,
            steps_checked_by_filename_continuity_only=sum(row['step_filenames_verified'] for row in self.checked.values()),
            step_files_parsed=0, step_files_hashed=0, local_full_history_snapshot_NPZ_decodes=0,
            cohort_support_reference='authenticated_reused_O_NONE_seed3407_per_fold_role',
            reference_prediction_archives_decoded=8, raw_cache_archives_decoded=0,
            support_array_comparisons=comparisons, cohort_labels_masks_anchor_support_equal_within_fold_role=True,
            local_frozen_scaler_files_SHA_verified=4, local_auxiliary_support_files_SHA_verified=4,
            reused_selected_resume_history_files_SHA_verified=48, reused_original_prediction_paths_retained=32,
            named_core_files_indexed=len(self.inventory.entries), private_core_file_index_sha256=index_sha,
            source_selection_seal_sha256=seal_sha, server_COMPLETE_sha256=complete_sha,
            server_independent_replay_sha256=c.sha(replay_path), lock_sha256=self.lock_sha,
            verifier_sha256=self.inventory.verifier_sha, new_model_forwards=0, new_optimizer_calls=0,
            proof_scope='core_identity_and_receipt_accounting;no_per_step_loss_or_gradient_replay;cohort_reference_not_RAW_cache_reaudit')
        c.write(FINAL, result)
        return result


def self_test():
    """Pure synthetic arithmetic/schema checks; no real artifact paths read."""
    schedule = _schedule(33, 5, 'O-AUX-FUTURE')
    require(schedule['samples'] == 98 and schedule['microbatches'] == 14
            and schedule['counts']['40'] == dict(attempts=2, samples=33)
            and schedule['counts']['60'] == dict(attempts=2, samples=33)
            and schedule['counts']['80'] == dict(attempts=1, samples=32), 'SYNTHETIC_BATCH_GEOMETRY')
    history = []
    for index in range(1, 26):
        history.append(dict(update=index*100, attempt=index*100,
            source_validation={'full': {'point_MAPE': .2 if index == 1 else .3}},
            selected=index == 1, stale=max(index-15, 0)))
    receipt = dict(validation_count=25, successful_updates=2500, selected_update=100,
                   cap_reached=False, patience_reached=True, source_validation=history[0]['source_validation'])
    require(_replay_selection(history, receipt, dict(checkpoint_tie_tolerance=1e-12))[1] == 10,
            'SYNTHETIC_SELECTION_RULE')
    mask = np.zeros((2, 5000), dtype=bool); mask[:, 100:104] = True
    archive = dict(prediction=np.full((2, 5000), .1), target_encoded=np.zeros((2, 5000)), score_mask=mask)
    result, points = _point_mape(archive)
    expected = float(100*abs(float(np.float32(.8)+np.float32(.2)*np.float32(.1))-float(np.float32(.8)))
                     /float(np.float32(.8)))
    require(points == 8 and abs(result-expected) <= 1e-12, 'SYNTHETIC_POINT_MAPE')
    _finite_tensors(dict(value=torch.tensor([0., 1.])))
    try:
        _finite_tensors(dict(value=torch.tensor([float('nan')])))
    except AssertionError:
        pass
    else:
        raise AssertionError('SYNTHETIC_NONFINITE_GUARD')
    print('LOCAL_DELIVERY_SYNTHETIC_CHECK_PASS 4 CHECKS; 0 MODEL_FORWARDS; 0 OPTIMIZER_CALLS', flush=True)


def main(once=False):
    audit = DeliveryCheck()
    while True:
        for name in audit.new:
            marker = c.PRIVATE/'bridge_receipts'/('fits_'+name+'.json')
            if name in audit.checked or not marker.exists():
                continue
            audit.checked[name] = audit.audit_fit(name)
            audit.save_progress()
            print('LOCAL_NEW_SOURCE_CORE_PASS', name, len(audit.checked), 'OF24', flush=True)
        audit.save_progress()
        if audit.final_ready():
            audit.verify_final()
            print('LOCAL_DELIVERY_PASS 24 NEW; 16 REUSED; 80 NPZ', flush=True)
            return
        if once:
            print('LOCAL_DELIVERY_PENDING', len(audit.checked), 'OF24_NEW_SOURCE_FITS', flush=True)
            return
        time.sleep(15)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true', help='Check only presently available completed units.')
    parser.add_argument('--self-test', action='store_true', help='Pure synthetic checks only; no real audit.')
    arguments = parser.parse_args()
    if arguments.self_test:
        self_test()
    else:
        try:
            main(arguments.once)
        except BaseException as error:
            c.write(c.PUBLIC/'LOCAL_DELIVERY_CHECK_FAILURE.json', dict(status='FAILED_RETAINED',
                exception_type=type(error).__name__, verifier_sha256=c.sha(Path(__file__)),
                new_model_forwards=0, new_optimizer_calls=0, RAW_cache_archives_decoded=0,
                step_files_parsed=0, step_files_hashed=0))
            raise

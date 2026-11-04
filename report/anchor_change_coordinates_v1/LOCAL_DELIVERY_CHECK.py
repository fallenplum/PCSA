"""One bounded final delivery check for the anchor/change experiment.

The checker waits for server COMPLETE and local bridge COMPLETE. It reads
selected/resume tensors, receipts, named core files and prediction archives.
Model execution, optimizer execution, RAW decoding and per-step body replay
are outside this check. Shared pure checkpoint/selection arithmetic is reused
from the hash-bound previous delivery checker.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import math
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.anchor_change_coordinates import common as c

HELPER = ROOT/'report/multiprefix_loss_attribution_v1/LOCAL_DELIVERY_CHECK.py'
HELPER_SHA = '2f764dc34981318949a8f91b7ee79f7b44ac2aa55d9ad251558e16d737ce8ebb'
if c.sha(HELPER) != HELPER_SHA:
    raise AssertionError('PREVIOUS_PURE_DELIVERY_HELPER_SHA_CHANGED')
_spec = importlib.util.spec_from_file_location('_anchor_coordinate_delivery_helpers', HELPER)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

SUPPORT = base.SUPPORT_KEYS
CORE = base.CORE
CUTOFFS = np.asarray([40, 60, 80, 100], dtype=np.int64)
FINAL = c.PUBLIC/'LOCAL_DELIVERY_VERIFICATION.json'
INDEX = c.PRIVATE/'LOCAL_CORE_FILE_INDEX.json'
require = base.require


class Inventory:
    def __init__(self):
        self.rows = {}

    def add(self, path, role, expected=None):
        path = Path(path).resolve()
        require(path.is_file(), 'NAMED_CORE_ENTITY_MISSING')
        stat = path.stat()
        previous = self.rows.get(str(path))
        if previous:
            require(previous['bytes'] == stat.st_size and previous['mtime_ns'] == stat.st_mtime_ns,
                    'CORE_ENTITY_CHANGED_DURING_FINAL_CHECK')
            digest = previous['sha256']
        else:
            digest = c.sha(path)
        after = path.stat()
        require((stat.st_size, stat.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                'CORE_ENTITY_CHANGED_DURING_SHA_READ')
        if expected is not None:
            require(digest == expected, 'CORE_ENTITY_SHA_MISMATCH')
        roles = set(previous['roles']) if previous else set()
        roles.add(role)
        self.rows[str(path)] = dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                                    sha256=digest, roles=sorted(roles))
        return digest


def support_equal(archive, reference):
    for key in SUPPORT:
        np.testing.assert_array_equal(archive[key], reference[key])
    require(archive['loss_mask'].dtype == archive['score_mask'].dtype == np.bool_,
            'PRIMARY_SUPPORT_BOOLEAN_MASKS')


def diagnostic_arrays(diagnostic, primary, capacity, scaler):
    """Check saved diagnostic coordinates against the corresponding main NPZ."""
    np.testing.assert_array_equal(diagnostic['cutoffs'], CUTOFFS)
    np.testing.assert_array_equal(diagnostic['ids'], primary['ids'])
    np.testing.assert_array_equal(diagnostic['domains'], primary['domains'])
    np.testing.assert_array_equal(diagnostic['query_records'], c.QUERY)
    require(str(diagnostic['scaler_sha256']) == scaler, 'DIAGNOSTIC_SCALER_IDENTITY')
    np.testing.assert_array_equal(diagnostic['target_queries'], primary['target_encoded'][:, c.QUERY-1])
    np.testing.assert_array_equal(diagnostic['future_mask'], primary['loss_mask'][:, c.QUERY-1])
    expected_labels = np.stack([primary['target_encoded'][:, int(k)-1] for k in CUTOFFS])
    expected_mask = np.stack([capacity[:, int(k)-1] == 1 for k in CUTOFFS])
    np.testing.assert_array_equal(diagnostic['anchor_truth'], expected_labels)
    np.testing.assert_array_equal(diagnostic['anchor_support'], expected_mask)
    np.testing.assert_array_equal(capacity[:, 99], primary['anchor_capacity_state'])
    count = len(primary['ids'])
    require(diagnostic['queries'].shape == (4, count, 128)
            and diagnostic['learned_anchor'].shape == (4, count)
            and diagnostic['future_mask'].dtype == diagnostic['anchor_support'].dtype == np.bool_,
            'DIAGNOSTIC_ARRAY_GEOMETRY')
    require(np.isfinite(diagnostic['queries']).all()
            and np.isfinite(diagnostic['learned_anchor']).all(), 'NONFINITE_DIAGNOSTIC_OUTPUT')
    query_difference = float(np.max(np.abs(diagnostic['queries'][-1].astype(np.float64)-primary['queries'])))
    anchor_difference = float(np.max(np.abs(diagnostic['learned_anchor'][-1].astype(np.float64)-primary['learned_anchor'])))
    require(max(query_difference, anchor_difference) <= 1e-6, 'K100_DIAGNOSTIC_PRIMARY_OUTPUT_IDENTITY')
    return query_difference, anchor_difference


def component_accounting(receipt, state):
    updates = receipt['successful_updates']
    require(receipt['attempts'] == updates and receipt['amp_skips'] == 0
            and 2500 <= updates <= 4000, 'NEW_TRAINING_UPDATE_BUDGET')
    require(state['epoch'] > 1, 'TRAIN_COUNT_NOT_INFERABLE_FROM_RESUME')
    numerator = state['samples']-state['cursor']
    require(numerator % (state['epoch']-1) == 0, 'RESUME_SAMPLE_EPOCH_GEOMETRY')
    cells = numerator//(state['epoch']-1)
    schedule = base._schedule(cells, updates, receipt['unit']['arm'])
    require(schedule['samples'] == receipt['sample_presentations']
            == receipt['successful_sample_presentations'] == receipt['auxiliary_input_presentations']
            == state['samples'] == state['successful_samples'] == state['aux_input_presentations'],
            'NEW_SAMPLE_PRESENTATIONS')
    require((schedule['epoch'], schedule['cursor']) == (state['epoch'], state['cursor'])
            and schedule['microbatches'] == receipt['training_main_forward_microbatches']
            == receipt['training_auxiliary_forward_microbatches'], 'NEW_FORWARD_AND_CURSOR_ACCOUNTING')
    require(receipt['auxiliary_future_supervision'] is True
            and receipt['auxiliary_anchor_supervision'] is True
            and receipt['auxiliary_anchor_support_loaded'] is True
            and receipt['independent_second_forward'] is True
            and receipt['additional_model_parameters'] == 0, 'COORDINATE_COMPONENT_FLAGS')
    future = receipt['auxiliary_future_label_presentations']
    anchors = receipt['auxiliary_anchor_label_presentations']
    paired = receipt['auxiliary_paired_query_label_presentations']
    fallback = receipt['auxiliary_fallback_query_label_presentations']
    require(0 < future == receipt['main_future_label_presentations'] <= 128*schedule['samples'],
            'FULL_FUTURE_SUPPORT_PRESERVED')
    require(0 <= anchors <= schedule['samples']
            and 0 < receipt['main_anchor_label_presentations'] <= schedule['samples'], 'ANCHOR_VISIT_BOUNDS')
    require(0 <= paired <= future and paired <= 128*anchors
            and fallback >= 0 and paired+fallback == future
            and receipt['auxiliary_point_anchor_label_presentations'] == paired,
            'PAIRED_FALLBACK_POINT_ANCHOR_COMPONENT_ACCOUNTING')
    ledger = receipt['per_cutoff_supervision']
    require(set(ledger) == set(schedule['counts']), 'CUTOFF_LEDGER_KEYS')
    require(receipt['auxiliary_cutoff_counts']
            == {key: row['attempts'] for key, row in schedule['counts'].items()}, 'SUCCESSFUL_UPDATE_CUTOFF_ROTATION')
    for key, row in ledger.items():
        require(row['attempts'] == schedule['counts'][key]['attempts']
                and row['samples'] == schedule['counts'][key]['samples']
                and 0 <= row['future_label_visits'] <= 128*row['samples']
                and 0 <= row['anchor_label_visits'] <= row['samples'], 'CUTOFF_COMPONENT_BOUNDS')
    require(sum(row['future_label_visits'] for row in ledger.values()) == future
            and sum(row['anchor_label_visits'] for row in ledger.values()) == anchors
            and sum(row['samples'] for row in ledger.values()) == schedule['samples']
            and sum(row['attempts'] for row in ledger.values()) == updates, 'CUTOFF_COMPONENT_TOTALS')
    return cells, schedule


class DeliveryCheck:
    def __init__(self):
        self.lock = c.verify_lock()
        c.verify_source_seal()
        self.lock_sha = c.sha(c.REPORT/'EXPERIMENT_LOCK.json')
        self.inventory = Inventory()
        self.units = {unit['name']: unit for unit in c.units()}
        self.new = {name: unit for name, unit in self.units.items() if unit['action'] == 'new_train'}
        require(len(self.units) == 32 and len(self.new) == 16, 'REGISTERED_CORE_MATRIX')
        self.auth = c.read(c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json')
        self.reuse = c.read(c.PUBLIC/'REUSE_AUTHENTICATION.json')
        self.bindings = c.read(c.PRIVATE/'REUSE_BINDINGS.json')
        self.capacity_bindings = c.read(c.PRIVATE/'CAPACITY_SUPPORT_BINDINGS.json')
        self.references, self.capacities, self.fits = {}, {}, {}
        self.missing_old_entities = []
        for path, role in ((c.REPORT/'EXPERIMENT_LOCK.json', 'scientific_lock'),
                (c.PUBLIC/'INPUT_REUSE_AUTHENTICATION.json', 'input_authentication'),
                (c.PUBLIC/'REUSE_AUTHENTICATION.json', 'reuse_authentication'),
                (c.PRIVATE/'REUSE_BINDINGS.json', 'private_reuse_binding'),
                (c.PRIVATE/'CAPACITY_SUPPORT_BINDINGS.json', 'private_capacity_support_binding'),
                (c.PRIVATE/'BINDING.json', 'private_root_binding')):
            self.inventory.add(path, role)
        self.inventory.add(HELPER, 'hash_bound_pure_checkpoint_selection_helpers', HELPER_SHA)
        legacy = c.legacy_root()/'.cache/state_dynamics_shared_flow_v1'
        self.inventory.add(legacy/'DATA_AUTHENTICATION.json', 'frozen_data_authentication',
                           self.auth['legacy_data_authentication_sha256'])
        for fold in c.FOLDS:
            for filename, key in (('scaler.json', 'scaler_sha256'), ('aux_support.npz', 'aux_support_sha256')):
                self.inventory.add(legacy/'data'/fold/filename, 'source_scaler_or_training_auxiliary_support',
                                   self.auth['folds'][fold][key])

    def reference(self, fold, role):
        key = fold, role
        if key not in self.references:
            name = f'{fold}_O-BOTH_seed3407'
            path = Path(self.bindings[name][role+'_archive'])
            self.inventory.add(path, 'authenticated_old_cohort_reference', self.reuse[name][role+'_archive_sha256'])
            with np.load(path, allow_pickle=False) as archive:
                self.references[key] = {name: archive[name].copy() for name in SUPPORT}
        return self.references[key]

    def capacity(self, fold, role, ids):
        key = fold, role
        if key not in self.capacities:
            name = fold+'/'+('val' if role == 'source' else 'test')
            auth = self.auth['capacity_support'][name]
            require(auth['source_capacity_states_sha256'] == self.auth['folds'][fold]['capacity_states_sha256'],
                    'CAPACITY_SUPPORT_FROZEN_PROVENANCE')
            path = Path(self.capacity_bindings[name])
            self.inventory.add(path, 'provided_prefix_capacity_support', auth['sha256'])
            with np.load(path, allow_pickle=False) as archive:
                state, names = archive['capacity_state'].copy(), archive['ids'].copy()
            require(list(state.shape) == auth['shape'] and state.shape[1] == 100, 'CAPACITY_SUPPORT_SHAPE')
            self.capacities[key] = state, names
        state, names = self.capacities[key]
        np.testing.assert_array_equal(names, ids)
        return state

    def main_arrays(self, archive, unit, role):
        support_equal(archive, self.reference(unit['fold'], role))
        count = len(archive['ids'])
        require(archive['queries'].shape == (count, 128)
                and archive['learned_anchor'].shape == (count,)
                and archive['prediction'].shape == (count, 5000), 'PRIMARY_PREDICTION_SHAPE')
        require(all(np.isfinite(archive[key]).all() for key in ('queries', 'learned_anchor', 'prediction')),
                'NONFINITE_PRIMARY_PREDICTION')
        if unit['action'] == 'new_train':
            require('scaler_sha256' in archive and 'query_records' in archive, 'NEW_PRIMARY_SCALER_QUERY_REQUIRED')
        if 'scaler_sha256' in archive:
            require(str(archive['scaler_sha256']) == self.auth['folds'][unit['fold']]['scaler_sha256'],
                    'PRIMARY_SCALER_IDENTITY')
        if 'query_records' in archive:
            np.testing.assert_array_equal(archive['query_records'], c.QUERY)

    def transport_marker(self, name, kind, receipt_sha, files):
        path = c.PRIVATE/'bridge_receipts'/(kind+'_'+name+'.json')
        marker = c.read(path)
        require(marker['status'] == 'DOWNLOADED_HASH_VERIFIED' and marker['unit'] == name
                and marker['kind'] == kind and marker['receipt_sha256'] == receipt_sha
                and marker['verified_core_files'] == files
                and marker['private_entity_artifacts_retained'] is True, 'COMPLETED_ENTITY_TRANSPORT_MARKER')
        self.inventory.add(path, 'completed_entity_transport_marker')

    def verify_fit(self, name, unit):
        root = c.PRIVATE/'fits'/name
        path = c.PUBLIC/'fits'/(name+'.json')
        receipt_sha = self.inventory.add(path, 'new_fit_receipt')
        receipt = c.read(path)
        cfg = self.lock['configurations'][unit['arm']]
        builder = c.builder_arm(unit)
        initial = self.lock['initializations'][builder+'/'+str(unit['seed'])]['initial_state_sha256']
        require(receipt['status'] == 'COMPLETE' and receipt['unit'] == unit
                and receipt['configuration'] == cfg and receipt['lock_sha256'] == self.lock_sha
                and receipt['build']['initial_state_sha256'] == initial
                and receipt['build']['builder_arm'] == builder and receipt['build']['new_parameters'] == 0,
                'NEW_FIT_EXECUTION_IDENTITY')
        hashes = {filename: self.inventory.add(root/filename, 'new_fit_core', receipt[field])
                  for filename, field in CORE}
        self.transport_marker(name, 'fits', receipt_sha, hashes)
        begin = c.read(root/'BEGIN.json')
        self.inventory.add(root/'BEGIN.json', 'new_fit_begin')
        require(begin['unit'] == unit and begin['configuration'] == cfg
                and begin['lock_sha256'] == self.lock_sha
                and begin['build']['initial_state_sha256'] == initial, 'NEW_FIT_BEGIN_IDENTITY')
        history = c.read(root/'history.json')
        chosen, stale = base._replay_selection(history, receipt, cfg)
        expected = {f'{step:07d}.json' for step in range(1, receipt['attempts']+1)}
        require({path.name for path in (root/'steps').glob('*.json')} == expected,
                'STEP_FILENAME_CONTINUITY')
        for row in history:
            for key in ('validation_archive_path', 'cell_archive_path'):
                source = (root/row[key]).resolve()
                require(source.is_relative_to(root.resolve()) and source.is_file(), 'VALIDATION_ENTITY_RETAINED')
        last, schema = base._checkpoint(root/'last.pt', receipt['successful_updates'], unit,
                                         initial, self.lock_sha, cfg, history)
        selected, other_schema = base._checkpoint(root/'selected.pt', receipt['selected_update'], unit,
                                                   initial, self.lock_sha, cfg, history)
        require(schema == other_schema and last['best_update'] == selected['best_update']
                == receipt['selected_update'] and last['stale'] == stale
                and last['best_score'] == selected['best_score']
                == chosen['source_validation']['full']['point_MAPE'], 'SELECTED_RESUME_SELECTION_IDENTITY')
        cells, schedule = component_accounting(receipt, last)
        require(selected['samples'] == schedule['prefix_samples'][receipt['selected_update']]
                and all(row['sample_presentations'] == schedule['prefix_samples'][row['update']] for row in history),
                'SELECTED_HISTORY_SAMPLE_GEOMETRY')
        with np.load(root/'source_validation.npz', allow_pickle=False) as archive:
            self.main_arrays(archive, unit, 'source')
            value, points = base._point_mape(archive)
        difference = abs(value-chosen['source_validation']['full']['point_MAPE'])
        require(difference <= 1e-8, 'SELECTED_SOURCE_POINT_MAPE')
        self.fits[name] = receipt
        return dict(unit=name, successful_updates=receipt['successful_updates'], selected_update=receipt['selected_update'],
                    source_receipt_sha256=receipt_sha, history_scalars_replayed=len(history),
                    step_filenames_verified=len(expected), selected_source_points=points,
                    selected_source_point_MAPE_difference=difference, inferred_train_cells=cells,
                    auxiliary_paired_query_visits=receipt['auxiliary_paired_query_label_presentations'],
                    auxiliary_fallback_query_visits=receipt['auxiliary_fallback_query_label_presentations'])

    def verify_old_controls(self):
        old = {name for name, unit in self.units.items() if unit['action'] == 'reuse'}
        require(set(self.reuse) == set(self.bindings) == old and len(old) == 16, 'OLD_CONTROL_COHORT')
        for name in sorted(old):
            binding, auth = self.bindings[name], self.reuse[name]
            self.inventory.add(binding['fit_receipt_path'], 'old_fit_receipt', auth['old_fit_receipt_sha256'])
            self.inventory.add(binding['evaluation_receipt_path'], 'old_evaluation_receipt', auth['old_evaluation_receipt_sha256'])
            fit, evaluation = c.read(binding['fit_receipt_path']), c.read(binding['evaluation_receipt_path'])
            require(evaluation['unit'] == auth['old_unit'] and evaluation['status'] == 'COMPLETE'
                    and fit['build']['initial_state_sha256'] == auth['initial_state_sha256'], 'OLD_CONTROL_FULL_RECEIPTS')
            if auth['selected_checkpoint_sha256'] is not None:
                require(fit['selected_checkpoint_sha256'] == evaluation['selected_checkpoint_sha256']
                        == auth['selected_checkpoint_sha256'], 'OLD_CONTROL_SELECTED_RECEIPT_BINDING')
            root = Path(binding['fit_root'])
            for filename, field in CORE[:3]:
                path = (Path(binding['selected_path']) if filename == 'selected.pt'
                        and binding.get('selected_path') else root/filename)
                if path.is_file():
                    self.inventory.add(path, 'retained_old_control_core', fit[field])
                else:
                    self.missing_old_entities.append(dict(unit=name, artifact=filename))
            for role in ('source', 'target'):
                require(evaluation['outputs'][role]['archive_sha256'] == auth[role+'_archive_sha256'],
                        'OLD_SCORE_ARCHIVE_BINDING')

    def verify_diagnostic(self, name, unit, role, primary, weight_sha):
        stem = name+'_'+role
        path = c.PUBLIC/'diagnostic_receipts'/(stem+'.json')
        receipt_sha = self.inventory.add(path, 'registered_diagnostic_receipt')
        receipt = c.read(path)
        marker_path = c.PRIVATE/'bridge_receipts'/('diagnostics_'+stem+'.json')
        self.inventory.add(marker_path, 'registered_diagnostic_transport_marker')
        marker = c.read(marker_path)
        require(receipt['unit'] == unit and receipt['role'] == role
                and receipt['lock_sha256'] == self.lock_sha
                and receipt['selected_checkpoint_sha256'] == weight_sha
                and receipt['new_optimizer_updates'] == receipt['gradient_backward_calls'] == 0,
                'DIAGNOSTIC_EXECUTION_IDENTITY')
        require(marker['unit'] == name and marker['role'] == role and marker['kind'] == 'diagnostics'
                and marker['receipt_sha256'] == receipt_sha, 'DIAGNOSTIC_TRANSPORT_IDENTITY')
        archive_path = c.PRIVATE/'diagnostics'/(stem+'.npz')
        if receipt['status'] != 'COMPLETE':
            require(unit['action'] == 'reuse' and receipt['status'] == 'NA_CHECKPOINT_UNAVAILABLE'
                    and marker['status'] == 'NA_NO_ARCHIVE' and marker['archive_sha256'] is None
                    and not archive_path.exists() and receipt['rows'] == []
                    and receipt['forward_microbatches'] == 0, 'EXPLICIT_OLD_DIAGNOSTIC_NA')
            return receipt, None
        require(marker['status'] == 'DOWNLOADED_HASH_VERIFIED'
                and marker['archive_sha256'] == receipt['archive_sha256']
                and marker['private_entity_artifact_retained'] is True, 'COMPLETE_DIAGNOSTIC_TRANSPORT')
        self.inventory.add(archive_path, 'registered_coordinate_diagnostic_archive', receipt['archive_sha256'])
        primary_role = 'source' if role == 'source' else 'target'
        state = self.capacity(unit['fold'], primary_role, primary['ids'])
        with np.load(archive_path, allow_pickle=False) as values:
            diagnostic = {key: values[key] for key in values.files}
        differences = diagnostic_arrays(diagnostic, primary, state,
                                       self.auth['folds'][unit['fold']]['scaler_sha256'])
        expected_rows = {(int(k), level) for k in CUTOFFS for level in ('query_weighted', 'cell_macro')}
        require({(row['cutoff'], row['level']) for row in receipt['rows']} == expected_rows
                and len(receipt['rows']) == 8, 'DIAGNOSTIC_AGGREGATION_ROWS')
        future = diagnostic['future_mask']
        for row in receipt['rows']:
            support = diagnostic['anchor_support'][int(np.where(CUTOFFS == row['cutoff'])[0][0])]
            pair = future & support[:, None]
            require(row['unit'] == name and row['role'] == role and row['fold'] == unit['fold']
                    and row['arm'] == unit['arm'] and row['seed'] == unit['seed']
                    and row['full_query_points'] == int(future.sum())
                    and row['paired_query_points'] == int(pair.sum())
                    and row['unpaired_future_points'] == int((future & ~support[:, None]).sum())
                    and row['anchor_cells'] == int(support.sum())
                    and row['future_supported_cells'] == int(future.any(1).sum())
                    and row['cells'] == len(primary['ids']), 'DIAGNOSTIC_RECORDED_SUPPORT_COUNTS')
        return receipt, differences

    def run(self):
        bridge_path, complete_path = c.PRIVATE/'LOCAL_BRIDGE_COMPLETE.json', c.PUBLIC/'COMPLETE.json'
        self.inventory.add(bridge_path, 'final_local_bridge')
        complete_sha = self.inventory.add(complete_path, 'server_complete')
        bridge, complete = c.read(bridge_path), c.read(complete_path)
        require(bridge['status'] == 'ALL_COMPLETED_UNIT_ARCHIVES_LOCAL'
                and bridge['fits'] == 16 and bridge['evaluations'] == 32
                and bridge['diagnostic_receipts'] == 64
                and bridge['complete_receipt_sha256'] == complete_sha, 'LOCAL_BRIDGE_COMPLETION')
        seal_sha = self.inventory.add(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json', 'new_source_selection_seal')
        require(complete['status'] == 'COMPLETE_VERIFIED' and complete['new_training_completed'] == 16
                and complete['reused_units'] == 16 and complete['core_evaluation_units'] == 32
                and complete['failed_training'] == complete['unstarted_authorized_training'] == 0
                and complete['lock_sha256'] == self.lock_sha
                and complete['source_selection_seal_sha256'] == seal_sha
                and complete['target_used_for_selection'] is False, 'SERVER_COMPLETION_IDENTITY')
        require({path.stem for path in (c.PUBLIC/'fits').glob('*.json')} == set(self.new), 'NEW_FIT_RECEIPT_COHORT')
        source = [self.verify_fit(name, unit) for name, unit in self.new.items()]
        updates = sum(row['successful_updates'] for row in source)
        require(updates == complete['successful_updates'] and updates <= 64000, 'TOTAL_NEW_UPDATE_CAP')
        self.verify_old_controls()
        require({path.stem for path in (c.PUBLIC/'evaluation_receipts').glob('*.json')} == set(self.units),
                'PRIMARY_EVALUATION_RECEIPT_COHORT')
        expected_diagnostics = {name+'_'+role for name in self.units for role in ('source', 'heldout')}
        require({path.stem for path in (c.PUBLIC/'diagnostic_receipts').glob('*.json')} == expected_diagnostics,
                'DIAGNOSTIC_RECEIPT_COHORT')
        query_sha = hashlib.sha256(np.ascontiguousarray(c.QUERY).tobytes()).hexdigest()
        diagnostics, differences = [], []
        primary_count, validations = 0, 0
        for name, unit in self.units.items():
            path = c.PUBLIC/'evaluation_receipts'/(name+'.json')
            receipt_sha = self.inventory.add(path, 'primary_evaluation_receipt')
            receipt = c.read(path)
            reused = unit['action'] == 'reuse'
            expected_weight = (self.reuse[name]['selected_checkpoint_sha256'] if reused
                               else self.fits[name]['selected_checkpoint_sha256'])
            require(receipt['status'] == 'COMPLETE' and receipt['unit'] == unit
                    and receipt['lock_sha256'] == self.lock_sha
                    and receipt['source_selection_seal_sha256'] == seal_sha
                    and receipt['selected_checkpoint_sha256'] == expected_weight
                    and receipt['target_used_for_selection'] is False and receipt['reused_archives'] is reused
                    and receipt['new_optimizer_updates'] == receipt['source_analysis_forward_calls']
                    == receipt['validation_snapshot_model_forward_calls'] == 0, 'PRIMARY_EVALUATION_IDENTITY')
            if reused:
                require(receipt['validation_snapshots_replayed'] == receipt['main_prediction_forward_calls'] == 0,
                        'BYTE_REUSE_EXTRA_COMPUTATION')
            else:
                require(receipt['validation_snapshots_replayed'] == self.fits[name]['validation_count']
                        and receipt['maximum_restored_all_prediction_encoded_difference'] <= 1e-10,
                        'SERVER_HISTORY_REPLAY_AND_SELECTED_RESTORE')
                validations += receipt['validation_snapshots_replayed']
            hashes = {}
            for role, diagnostic_role in (('source', 'source'), ('target', 'heldout')):
                archive_path = c.PRIVATE/'evaluations'/name/(role+'.npz')
                output = receipt['outputs'][role]
                hashes[role+'.npz'] = self.inventory.add(archive_path, 'primary_prediction_archive', output['archive_sha256'])
                require(output['scaler_sha256'] == self.auth['folds'][unit['fold']]['scaler_sha256']
                        and output['query_records_sha256'] == query_sha, 'PRIMARY_SCALER_QUERY_RECEIPT')
                if reused:
                    require(output['archive_sha256'] == self.reuse[name][role+'_archive_sha256'], 'OLD_PRIMARY_BYTES_REUSED')
                with np.load(archive_path, allow_pickle=False) as archive:
                    primary = {key: archive[key] for key in archive.files}
                self.main_arrays(primary, unit, role)
                require(output['cells'] == len(primary['ids']) and (archive_path.parent/(role+'_cells.json')).is_file(),
                        'PRIMARY_PER_CELL_ENTITY_RETAINED')
                diagnostic, delta = self.verify_diagnostic(name, unit, diagnostic_role, primary, expected_weight)
                diagnostics.append(diagnostic)
                if delta is not None:
                    differences.append(delta)
                primary_count += 1
            self.transport_marker(name, 'evaluations', receipt_sha, hashes)
        require(primary_count == 64, 'PRIMARY_ARCHIVE_COUNT')
        completed_diagnostics = sum(row['status'] == 'COMPLETE' for row in diagnostics)
        unavailable = 64-completed_diagnostics
        require(bridge['diagnostic_archives'] == completed_diagnostics
                and bridge['diagnostic_unavailable'] == unavailable
                and bridge['diagnostics_or_cutoff_transfers'] == completed_diagnostics
                and bridge['cutoff_transfers'] == 0, 'DIAGNOSTIC_BRIDGE_TOTALS')
        aggregate_path = c.PUBLIC/'COORDINATE_DIAGNOSTICS.json'
        self.inventory.add(aggregate_path, 'registered_diagnostic_consolidation')
        aggregate = c.read(aggregate_path)
        require(aggregate['lock_sha256'] == self.lock_sha
                and aggregate['rows'] == [row for receipt in diagnostics for row in receipt['rows']]
                and aggregate['status'] == ('COMPLETE_WITH_EXPLICIT_NA' if unavailable else 'COMPLETE'),
                'DIAGNOSTIC_CONSOLIDATION_IDENTITY')
        costs = aggregate['diagnostic_costs']
        require(costs['forward_microbatches'] == sum(row['forward_microbatches'] for row in diagnostics)
                and costs['optimizer_updates'] == costs['gradient_backward_calls'] == 0,
                'DIAGNOSTIC_COST_SUMMARY')
        replay_path = c.PUBLIC/'INDEPENDENT_REPLAY.json'
        self.inventory.add(replay_path, 'server_full_validation_score_replay')
        replay = c.read(replay_path)
        require(replay['status'] == 'PASS' and replay['evaluation_units'] == 32
                and replay['expected_private_prediction_archives'] == 64
                and replay['validation_snapshots_replayed'] == validations
                and replay['new_selected_restore_max_encoded_difference'] <= 1e-10
                and replay['new_optimizer_updates'] == replay['source_analysis_forward_calls']
                == replay['validation_snapshot_model_forward_calls'] == 0, 'SERVER_SCORE_REPLAY')
        verifier_sha = c.sha(Path(__file__))
        c.write(INDEX, dict(status='NAMED_CORE_FILES_INDEXED', entries=self.inventory.rows,
            file_count=len(self.inventory.rows), missing_old_control_entities=self.missing_old_entities,
            lock_sha256=self.lock_sha, verifier_sha256=verifier_sha, reused_helper_sha256=HELPER_SHA,
            step_file_bodies_read=0, step_file_hashes=0, RAW_archives_decoded=0))
        result = dict(status='PASS', new_source_fits_verified=16, reused_controls_authenticated=16,
            successful_updates=updates, maximum_new_successful_updates=64000,
            selected_resume_checkpoints_decoded=32, main_prediction_archives_SHA_verified=64,
            new_main_archives_with_embedded_scaler_query=32, old_main_archives_byte_identical=32,
            diagnostic_receipts_checked=64, diagnostic_archives_SHA_and_support_verified=completed_diagnostics,
            explicitly_unavailable_diagnostics=unavailable, capacity_support_archives_SHA_verified=len(self.capacities),
            maximum_K100_diagnostic_query_difference=max((row[0] for row in differences), default=0.),
            maximum_K100_diagnostic_anchor_difference=max((row[1] for row in differences), default=0.),
            K100_diagnostic_primary_comparison_tolerance=1e-6,
            selected_source_point_MAPE_recomputations=16,
            maximum_selected_source_point_MAPE_difference=max(row['selected_source_point_MAPE_difference'] for row in source),
            history_scalar_selection_replays=validations,
            history_snapshot_score_recomputation_delegated_to_authenticated_server=True,
            step_filenames_verified=sum(row['step_filenames_verified'] for row in source),
            step_file_bodies_read=0, step_file_hashes=0, RAW_archives_decoded=0,
            component_accounting='receipt_totals_bounds_and_batch_sizes_without_step_support_replay',
            cohort_reference='authenticated_O_BOTH_seed3407_per_fold_role',
            original_reference_archives_decoded=len(self.references),
            old_core_entities_missing=len(self.missing_old_entities),
            source_units=source, named_core_files_indexed=len(self.inventory.rows),
            private_core_file_index_sha256=c.sha(INDEX), lock_sha256=self.lock_sha,
            source_selection_seal_sha256=seal_sha, server_COMPLETE_sha256=complete_sha,
            local_bridge_complete_sha256=c.sha(bridge_path), verifier_sha256=verifier_sha,
            reused_pure_helper_sha256=HELPER_SHA, new_model_constructions=0,
            new_model_forwards=0, new_optimizer_calls=0)
        c.write(FINAL, result)
        return result


def self_test():
    count = 2
    target = np.zeros((count, 5000), dtype=np.float32)
    mask = np.zeros((count, 5000), dtype=bool)
    mask[:, 100:5000] = True
    primary = dict(ids=np.asarray(['synthetic_a', 'synthetic_b']), domains=np.asarray(['HUST', 'HUST']),
        target_encoded=target, loss_mask=mask, score_mask=mask.copy(), legacy_score_mask=mask.copy(),
        anchor_label_encoded=np.zeros(count), anchor_capacity_state=np.asarray([1, 0]),
        queries=np.zeros((count, 128)), learned_anchor=np.zeros(count), prediction=np.zeros((count, 5000)))
    capacity = np.ones((count, 100), dtype=np.int64)
    capacity[1, 99] = 0
    diagnostic = dict(cutoffs=CUTOFFS.copy(), ids=primary['ids'].copy(), domains=primary['domains'].copy(),
        query_records=c.QUERY.copy(), scaler_sha256=np.asarray('a'*64),
        target_queries=target[:, c.QUERY-1].copy(), future_mask=mask[:, c.QUERY-1].copy(),
        anchor_truth=np.stack([target[:, int(k)-1] for k in CUTOFFS]),
        anchor_support=np.stack([capacity[:, int(k)-1] == 1 for k in CUTOFFS]),
        queries=np.zeros((4, count, 128)), learned_anchor=np.zeros((4, count)))
    require(diagnostic_arrays(diagnostic, primary, capacity, 'a'*64) == (0., 0.), 'SYNTHETIC_DIAGNOSTIC_IDENTITY')
    rejected = 0
    for field in ('target_queries', 'anchor_truth', 'anchor_support', 'queries', 'learned_anchor'):
        bad = {key: value.copy() for key, value in diagnostic.items()}
        if field == 'anchor_support':
            bad[field][0, 0] = False
        elif field in ('queries', 'learned_anchor'):
            bad[field][-1].reshape(-1)[0] = .1
        else:
            bad[field].reshape(-1)[0] = 1.
        try:
            diagnostic_arrays(bad, primary, capacity, 'a'*64)
        except AssertionError:
            rejected += 1
        else:
            raise AssertionError('SYNTHETIC_DIAGNOSTIC_CORRUPTION_ACCEPTED')
    require(rejected == 5, 'SYNTHETIC_DIAGNOSTIC_REJECTION_COUNT')
    schedule = base._schedule(33, 5, 'P-COORD')
    require(schedule['samples'] == 98 and schedule['microbatches'] == 14
            and schedule['counts']['40'] == dict(attempts=2, samples=33), 'SYNTHETIC_BATCH_GEOMETRY')
    print('LOCAL_DELIVERY_SYNTHETIC_PASS 7_CASES MODEL_FORWARDS_0 OPTIMIZER_CALLS_0', flush=True)


def ready():
    return (c.PRIVATE/'LOCAL_BRIDGE_COMPLETE.json').exists() and (c.PUBLIC/'COMPLETE.json').exists()


def main(once=False):
    while not ready():
        if once:
            print('LOCAL_DELIVERY_WAITING_FOR_BOTH_COMPLETE_RECEIPTS', flush=True)
            return
        time.sleep(20)
    result = DeliveryCheck().run()
    print('LOCAL_DELIVERY_PASS', result['new_source_fits_verified'],
          result['main_prediction_archives_SHA_verified'], result['diagnostic_archives_SHA_and_support_verified'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--once', action='store_true')
    arguments = parser.parse_args()
    if arguments.self_test:
        self_test()
    else:
        try:
            main(arguments.once)
        except BaseException as error:
            c.write(c.PUBLIC/'LOCAL_DELIVERY_CHECK_FAILURE.json', dict(status='FAILED_RETAINED',
                exception_type=type(error).__name__, verifier_sha256=c.sha(Path(__file__)),
                new_model_constructions=0, new_model_forwards=0, new_optimizer_calls=0,
                RAW_archives_decoded=0, step_file_bodies_read=0, step_file_hashes=0))
            raise

"""Authenticated I/O-only checkpoint recovery; original frozen sources stay intact.

The sole runtime replacement serializes once and retries the atomic rename on
Windows PermissionError. It never re-enters an optimizer, restores RNG, changes
selection, promotes checkpoints, or settles budget reservations.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch

from . import common as c

RETRY_ATTEMPTS = 8
RETRY_SECONDS = .25
HELPER_PATH = 'scripts/condition_generalization/checkpoint_recovery.py'
TEST_PATH = 'tests/test_condition_generalization_checkpoint_recovery.py'
MANIFEST_NAME = 'ENGINEERING_REPAIR_MANIFEST.json'


def save_checkpoint_with_retry(path, state):
    """One serialization/fsync and at most eight atomic replacement attempts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    for attempt in range(RETRY_ATTEMPTS):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == RETRY_ATTEMPTS - 1:
                raise
            time.sleep(RETRY_SECONDS)


def validate_frozen_identity():
    """Authenticate original code/config/all derived inputs without decoding y."""
    lock = c.read(c.LOCK)
    c.require(len(lock['code_sha256']) == 31, 'ORIGINAL_31_SOURCE_LOCK_REQUIRED')
    for name, digest in lock['code_sha256'].items():
        path = (c.ROOT/name).resolve()
        c.require(path.is_relative_to(c.ROOT.resolve()) and c.sha(path) == digest,
                  'ORIGINAL_FROZEN_CODE_CHANGED_' + name)
    c.require(c.sha(c.CONFIG) == lock['config_sha256'], 'ORIGINAL_CONFIG_CHANGED')
    checks = {'DATA_MANIFEST.json': 'data_manifest_sha256', 'SPLITS.json': 'private_split_sha256',
        'CONDITION_CENSUS.json': 'private_census_sha256', 'CONDITION_SCHEMA.json': 'metadata_schema_sha256',
        'SPLIT_DESIGN_SUPPORT.json': 'split_design_support_sha256'}
    for name, key in checks.items():
        c.require(c.sha(c.PRIVATE/name) == lock[key], 'ORIGINAL_INPUT_IDENTITY_CHANGED_' + name)
    index = c.read(c.PRIVATE/'DATA_MANIFEST.json')
    c.require(index['lineage'] == lock['certified_lineage'], 'CERTIFIED_LINEAGE_CHANGED')
    c.require(set(index['splits']) == set(lock['split_manifest_sha256']), 'ORIGINAL_SPLIT_MATRIX_CHANGED')
    artifacts = {}
    for split, item in sorted(index['splits'].items()):
        path = c.authenticated(c.PRIVATE, item)
        c.require(item['sha256'] == lock['split_manifest_sha256'][split], 'ORIGINAL_SPLIT_MANIFEST_CHANGED')
        manifest = c.read(path)
        for field in ('prefix_scaler', 'metadata_scaler'):
            c.require(manifest[field]['sha256'] == lock['scalers'][split][field], 'ORIGINAL_SCALER_CHANGED')
            c.authenticated(c.PRIVATE, manifest[field])
        for role in ('train', 'val', 'test'):
            # Authentication streams bytes; no test target array is opened.
            c.authenticated(c.PRIVATE, manifest['roles'][role])
        artifacts[split] = {'manifest_sha256': item['sha256'],
            'role_sha256': {role: manifest['roles'][role]['sha256'] for role in ('train', 'val', 'test')},
            'scaler_sha256': dict(lock['scalers'][split])}
    return lock, {'lock_sha256': c.sha(c.LOCK), 'config_sha256': lock['config_sha256'],
        'original_code_sha256': dict(lock['code_sha256']),
        'input_identity_sha256': {name: lock[key] for name, key in checks.items()}, 'splits': artifacts}


def _policy():
    return {'runtime_module': 'scripts.condition_generalization.train', 'runtime_symbol': 'save_checkpoint',
        'replacement_symbol': 'save_checkpoint_with_retry', 'serialization_calls_per_checkpoint': 1,
        'atomic_replace_attempt_limit': RETRY_ATTEMPTS, 'permission_retry_interval_seconds': RETRY_SECONDS,
        'optimizer_reexecution': False, 'rng_operations': False, 'checkpoint_promotion': False,
        'budget_journal_mutation_by_helper': False, 'experiment_parameters_changed': False}


def register_manifest(path=None):
    lock, identity = validate_frozen_identity()
    path = Path(path or c.PUBLIC/MANIFEST_NAME)
    new_code = {name: c.sha(c.ROOT/name) for name in (HELPER_PATH, TEST_PATH)}
    payload = {'schema': 'condition-generalization-io-repair-v1', 'status': 'REGISTERED_IO_ONLY_REPAIR',
        'task_id': lock['task_id'], 'frozen_identity': identity, 'new_code_sha256': new_code,
        'policy': _policy(), 'reason': 'Windows reader temporarily denied atomic checkpoint replacement',
        'authorization': 'Original task sections 0 and 12 permit engineering repair and same-identity recovery',
        'original_frozen_sources_modified': False, 'original_execution_lock_modified': False}
    c.public_guard(payload)
    if path.exists():
        c.require(c.read(path) == payload, 'REPAIR_MANIFEST_ALREADY_REGISTERED_WITH_DIFFERENT_IDENTITY')
    else:
        c.write(path, payload, exclusive=True)
    return payload


def verify_manifest(path=None):
    lock, identity = validate_frozen_identity()
    manifest = c.read(path or c.PUBLIC/MANIFEST_NAME)
    c.require(manifest['schema'] == 'condition-generalization-io-repair-v1'
        and manifest['frozen_identity'] == identity, 'REPAIR_MANIFEST_FROZEN_IDENTITY_CHANGED')
    c.require(manifest['policy'] == _policy(), 'REPAIR_POLICY_CHANGED')
    c.require(set(manifest['new_code_sha256']) == {HELPER_PATH, TEST_PATH}, 'REPAIR_CODE_ALLOWLIST_CHANGED')
    for name, digest in manifest['new_code_sha256'].items():
        c.require(c.sha(c.ROOT/name) == digest, 'REPAIR_HELPER_OR_TEST_CHANGED_' + name)
    return lock, manifest


def inspect_checkpoint(path, unit_id, *, writers_stopped=False, manifest_path=None):
    """Read and authenticate a stopped writer's checkpoint; never promote it."""
    c.require(writers_stopped is True, 'CHECKPOINT_INSPECTION_REQUIRES_CONFIRMED_STOPPED_WRITERS')
    lock, manifest = verify_manifest(manifest_path)
    from . import train, data
    unit = next((u for u in lock['units'] if u['unit_id'] == unit_id), None)
    c.require(unit is not None, 'UNREGISTERED_CHECKPOINT_UNIT')
    path = Path(path).resolve()
    expected = (c.PRIVATE/'runs'/unit_id).resolve()
    c.require(path.parent == expected and path.name in ('resume.pt', 'resume.pt.tmp', 'selected.pt', 'selected.pt.tmp'),
              'CHECKPOINT_INSPECTION_OUTSIDE_UNIT')
    before = c.sha(path)
    state = torch.load(path, map_location='cpu', weights_only=False)
    train._validate_state(state, {'lock_sha256': c.sha(c.LOCK), 'unit': unit})
    c.require(c.sha(path) == before, 'CHECKPOINT_CHANGED_DURING_READ_ONLY_INSPECTION')
    split_manifest = data.load_manifest(unit['split'])
    ids = c.load_npz(c.authenticated(c.PRIVATE, split_manifest['roles']['train']), ('ids',))['ids']
    order = state['batch_order']
    c.require(order is not None and np.array_equal(np.sort(order), np.arange(len(ids))), 'SAVED_ACTUAL_ORDER_INVALID')
    c.require(0 <= state['next_batch_offset'] <= len(ids), 'SAVED_NEXT_BATCH_OFFSET_INVALID')
    c.require(state['effective_attempted_updates'] == state['successful_updates'] + state['effective_amp_skips'],
              'SAVED_EFFECTIVE_UPDATE_ACCOUNTING_CHANGED')
    ledger = c.PRIVATE/'optimizer_updates.jsonl'
    c.require(ledger.is_file(), 'EXISTING_BUDGET_JOURNAL_REQUIRED')
    # Existing-file construction only reads; no reconcile/settle/reserve is called.
    budget = train.UpdateBudget(ledger, c.sha(c.LOCK), [u['unit_id'] for u in lock['units']])
    token = state.get('pending_budget_token')
    reservation = budget.reservations.get(token) if token is not None else None
    c.require(reservation is not None and reservation['unit_id'] == unit_id,
              'CHECKPOINT_PENDING_RESERVATION_NOT_FOUND')
    c.require(reservation['effective_next_update'] == state['successful_updates']
        if state['pending_budget_successful'] else reservation['effective_next_update'] == state['successful_updates'] + 1,
        'CHECKPOINT_PENDING_STEP_MISMATCH')
    result = {'status': 'VALIDATED_NOT_PROMOTED', 'unit_id': unit_id, 'checkpoint_name': path.name,
        'checkpoint_sha256': before, 'lock_sha256': c.sha(c.LOCK),
        'repair_manifest_sha256': c.sha(manifest_path or c.PUBLIC/MANIFEST_NAME),
        'successful_updates': state['successful_updates'], 'effective_attempted_updates': state['effective_attempted_updates'],
        'effective_amp_skips': state['effective_amp_skips'], 'epoch': state['epoch'],
        'next_batch_offset': state['next_batch_offset'], 'train_cell_count': len(ids),
        'batch_order_sha256': c.array_sha({'batch_order': order}), 'last_eval_step': state['last_eval_step'],
        'best_step': state['best_step'], 'best_validation_event_id': state['best_validation_event_id'],
        'stale_count': state['stale_count'], 'model_state_sha256': state['model_state_sha256'],
        'optimizer_state_sha256': state['optimizer_state_sha256'], 'scaler_state_sha256': state['scaler_state_sha256'],
        'rng_state_sha256': state['rng_state_sha256'], 'pending_budget_token': token,
        'pending_budget_successful': state['pending_budget_successful'], 'reservation_outcome': reservation['outcome'],
        'unit_physical_cost': budget.unit_counts(unit_id), 'global_charged_updates': budget.charged_updates,
        'checkpoint_modified': False, 'budget_journal_modified': False, 'test_labels_read': False}
    return result


def run_recovered(manifest_path=None):
    lock, manifest = verify_manifest(manifest_path)
    from . import train, driver
    c.require(train.save_checkpoint.__module__ == train.__name__
        and train.save_checkpoint.__name__ == 'save_checkpoint', 'UNEXPECTED_PREEXISTING_RUNTIME_PATCH')
    original = train.save_checkpoint
    train.save_checkpoint = save_checkpoint_with_retry
    c.write(c.PRIVATE/'recovery'/'RUNTIME_IO_PATCH_ACTIVE.json', {'status': 'ACTIVE_IO_ONLY_RUNTIME_PATCH',
        'lock_sha256': c.sha(c.LOCK), 'repair_manifest_sha256': c.sha(manifest_path or c.PUBLIC/MANIFEST_NAME),
        'helper_sha256': manifest['new_code_sha256'][HELPER_PATH], 'policy': _policy()})
    try:
        return driver.run_all()
    finally:
        train.save_checkpoint = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('register', 'verify', 'inspect', 'run'))
    parser.add_argument('--manifest')
    parser.add_argument('--checkpoint')
    parser.add_argument('--unit')
    parser.add_argument('--writers-stopped', action='store_true')
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.stage == 'register':
        result = register_manifest(args.manifest)
    elif args.stage == 'verify':
        lock, manifest = verify_manifest(args.manifest)
        result = {'status': 'VERIFIED', 'lock_sha256': c.sha(c.LOCK), 'policy': manifest['policy']}
    elif args.stage == 'inspect':
        c.require(args.checkpoint and args.unit, 'INSPECTION_CHECKPOINT_AND_UNIT_REQUIRED')
        result = inspect_checkpoint(args.checkpoint, args.unit, writers_stopped=args.writers_stopped,
                                    manifest_path=args.manifest)
    else:
        run_recovered(args.manifest)
        return
    if args.output:
        output = Path(args.output).resolve()
        c.require(output.is_relative_to(c.PRIVATE.resolve()), 'AUDIT_OUTPUT_MUST_STAY_PRIVATE')
        c.write(output, result)
    import json
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()

"""Verify the one planned same-trajectory relocation without model execution.

Only retained JSON evidence is read. No checkpoint or gradient INTENT is loaded,
no dataset is read, and no model or optimizer is constructed. The pre-relocation
checkpoint and INTENT files were compacted normally; this audit authenticates
their saved hash references, not an independent numerical optimizer replay.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.multiprefix_signal_confirmation import common as c

UNIT = 'MATR_P-MULTI_seed2024'
OPERATION = c.PRIVATE/'operations'/(UNIT+'_GPU_RELOCATION.json')
RECOVERY = c.PRIVATE/'fits'/UNIT/'RECOVERY_ACCOUNTING.json'
OUTPUT = c.PUBLIC/'PLANNED_RELOCATION_VERIFICATION.json'
SUMMARY = c.PUBLIC/'PLANNED_RELOCATION_SUMMARY_VERIFICATION.json'
LEDGER = c.PUBLIC/'SOURCE_LEDGER_INDEPENDENT_AUDIT.json'
COMPLETED_STATUS = 'PLANNED_RELOCATION_COMPLETED_SAME_TRAINING_IDENTITY'
DRIVER_INCIDENT = c.PUBLIC/'resolved_incidents'/'PLANNED_GPU_RELOCATION_DRIVER_EXIT.json'
RESOLUTION = c.PUBLIC/'resolved_incidents'/'PLANNED_GPU_RELOCATION_RESOLUTION.json'


def require(condition, code):
    if not condition:
        raise AssertionError(code)


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(
        character in '0123456789abcdef' for character in value)


def audit_summary():
    """Check the saved operation and accounting, before the fit is available."""
    c.verify_lock()
    require({path.name for path in OPERATION.parent.glob('*_GPU_RELOCATION.json')}
            == {OPERATION.name}, 'EXPECTED_EXACTLY_ONE_PLANNED_RELOCATION')
    operation, recovery = c.read(OPERATION), c.read(RECOVERY)
    unit = next(row for row in c.units() if row['name'] == UNIT)
    require(unit['action'] == 'new_train' and operation['unit'] == unit,
            'RELOCATION_UNIT_IDENTITY')
    require(operation['status'] in ('SAME_TRAJECTORY_RESTARTED_ON_FASTER_GPU', COMPLETED_STATUS),
            'RELOCATION_OPERATION_STATUS')
    require(operation['lock_sha256'] == c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),
            'RELOCATION_LOCK_IDENTITY')
    for field in ('last_checkpoint_sha256', 'last_commit_sha256'):
        require(valid_sha(operation[field]), 'INVALID_SAVED_SHA256')
    required_flags = {
        'all_completed_INTENTs_replayed_without_training_forward': True,
        'new_initialization_training': False,
        'new_unique_training_trajectory': False,
        'scientific_configuration_changed': False,
        'scheduler_will_retain_original_nonzero_exit': True,
        'source_seal_requires_all20_receipts': True,
    }
    for field, expected in required_flags.items():
        require(operation[field] is expected, 'RELOCATION_OPERATION_FLAG')
    require(operation['maximum_unpersisted_training_batch_recomputation'] == 1
            and operation['maximum_incomplete_validation_recomputation'] == 1,
            'RECOMPUTATION_UPPER_BOUNDS')
    require(operation['ignored_incomplete_temporary_files'] == [],
            'UNEXPECTED_INCOMPLETE_INTENT_EVIDENCE')
    require(operation['old_gpu'] != operation['new_gpu']
            and all(0 <= operation[key] < 8 for key in ('old_gpu', 'new_gpu')),
            'RELOCATION_DEVICE_CHANGE')
    require(operation['restart_unix'] >= operation['started_unix'],
            'RELOCATION_TIME_ORDER')
    require(operation['old_pid'] != operation['resume_pid'],
            'RELOCATION_PROCESS_CHANGE')

    journal = operation['journal_sha256']
    expected_attempts = list(range(1101, 1119))
    require(set(journal) == {f'{attempt:07d}.pt' for attempt in expected_attempts}
            and all(valid_sha(digest) for digest in journal.values()),
            'SAVED_INTENT_HASH_RANGE')
    require(operation['last_committed_attempt'] == expected_attempts[-1],
            'LAST_COMMITTED_ATTEMPT')
    require(recovery == dict(materialized=18, original_pending=0,
                             physical_pending_step_state='NOT_APPLICABLE'),
            'RECOVERY_ACCOUNTING_MISMATCH')
    digest = hashlib.sha256(json.dumps(journal, sort_keys=True,
        separators=(',', ':')).encode('utf-8')).hexdigest()
    return dict(
        status='PASS_SAVED_SUMMARY_CONSISTENCY_ONLY', unit=UNIT,
        operation_status=operation['status'],
        planned_relocations=1, new_unique_training_trajectories=0,
        new_logical_optimizer_updates=0, physical_optimizer_replay_steps=18,
        original_pending_INTENTs=0,
        maximum_unpersisted_training_batch_recomputation=1,
        maximum_incomplete_validation_recomputation=1,
        pre_relocation_snapshot_attempt=1100,
        pre_relocation_last_committed_attempt=1118,
        saved_pre_relocation_INTENT_hashes=18,
        saved_INTENT_hash_mapping_sha256=digest,
        relocation_operation_sha256=c.sha(OPERATION),
        recovery_accounting_sha256=c.sha(RECOVERY),
        pre_relocation_last_checkpoint_sha256=operation['last_checkpoint_sha256'],
        pre_relocation_last_commit_sha256=operation['last_commit_sha256'],
        execution_lock_sha256=operation['lock_sha256'],
        new_model_forwards=0, new_optimizer_calls=0, target_arrays_read=0,
        verifier_sha256=c.sha(Path(__file__)))


def completed_evidence_ready():
    marker = c.PRIVATE/'bridge_receipts'/('fits_'+UNIT+'.json')
    if not marker.exists() or not LEDGER.exists() or not DRIVER_INCIDENT.exists() or not RESOLUTION.exists():
        return False
    return (c.read(LEDGER).get('status') == 'PASS_ALL_NEW_SOURCE_UNITS'
            and c.read(OPERATION).get('status') == COMPLETED_STATUS)


def audit_completed():
    """Link saved hashes to the final fit and the independent source ledger."""
    result = audit_summary()
    require(completed_evidence_ready(), 'COMPLETE_FIT_AND_SOURCE_LEDGER_PENDING')
    operation, recovery = c.read(OPERATION), c.read(RECOVERY)
    require(operation['status'] == COMPLETED_STATUS, 'COMPLETED_RELOCATION_OPERATION_REQUIRED')
    root = c.PRIVATE/'fits'/UNIT
    marker_path = c.PRIVATE/'bridge_receipts'/('fits_'+UNIT+'.json')
    marker = c.read(marker_path)
    require(marker['status'] == 'DOWNLOADED_HASH_VERIFIED'
            and marker['unit'] == UNIT and marker['kind'] == 'fits',
            'LOCAL_FIT_BRIDGE_MARKER')
    receipt_path = c.PUBLIC/'fits'/(UNIT+'.json')
    receipt = c.read(receipt_path)
    require(receipt['status'] == 'COMPLETE' and receipt['unit'] == operation['unit'],
            'FINAL_FIT_RECEIPT')
    require(receipt['lock_sha256'] == operation['lock_sha256']
            and receipt['recovery'] == recovery, 'FINAL_RECOVERY_IDENTITY')
    require(operation['source_fit_receipt_sha256'] == c.sha(receipt_path),
            'COMPLETED_OPERATION_SOURCE_RECEIPT_HASH')
    incident, resolution = c.read(DRIVER_INCIDENT), c.read(RESOLUTION)
    require(operation['original_scheduler_failure_sha256'] == c.sha(DRIVER_INCIDENT)
            and incident['status'] == 'FAILED_RETAINED'
            and incident['exception_type'] == 'RuntimeError'
            and incident['no_automatic_new_hypotheses'] is True,
            'ORIGINAL_DRIVER_FAILURE_PRESERVED')
    require(resolution['status'] == 'SAME_TRAJECTORY_RECOVERY_COMPLETED'
            and resolution['unit'] == operation['unit']
            and resolution['original_scheduler_failure_sha256'] == c.sha(DRIVER_INCIDENT)
            and resolution['private_operation_record_sha256'] == c.sha(OPERATION)
            and resolution['original_driver_nonzero_exit_preserved'] is True
            and resolution['all20_source_fit_receipts_present_before_pipeline_restart'] is True
            and resolution['scientific_training_failures_unresolved'] == 0
            and resolution['new_training_initializations'] == 0
            and resolution['additional_successful_updates'] == 0
            and resolution['maximum_unpersisted_training_batch_recomputation'] == 1
            and resolution['maximum_incomplete_validation_recomputation'] == 1
            and resolution['recovery'] == recovery,
            'COMPLETED_RELOCATION_RESOLUTION_IDENTITY')

    boundary = c.read(root/'boundaries'/'0001100.json')
    require(boundary == dict(attempt=1100, update=1100,
                             checkpoint_sha256=operation['last_checkpoint_sha256']),
            'PRE_RELOCATION_SNAPSHOT_BOUNDARY_REFERENCE')
    for attempt in range(1101, 1119):
        commit_path = root/'steps'/f'{attempt:07d}.json'
        commit = c.read(commit_path)
        require(commit['attempt'] == commit['update'] == attempt
                and commit['gradient_finite'] is True,
                'RETAINED_COMMIT_IDENTITY')
        require(commit['gradient_intent_sha256']
                == operation['journal_sha256'][f'{attempt:07d}.pt'],
                'SAVED_INTENT_TO_RETAINED_COMMIT_HASH')
        require(not commit.get('recovered_from_original_pending', False),
                'UNEXPECTED_ORIGINAL_PENDING_COMMIT')
    require(c.sha(root/'steps'/'0001118.json') == operation['last_commit_sha256'],
            'LAST_PRE_RELOCATION_COMMIT_FULL_FILE_HASH')

    # Broader BEGIN/init/continuous-step/support/RNG-schema/checkpoint checks are
    # provided by the unchanged source-ledger verifier, without another replay.
    ledger = c.read(LEDGER)
    require(ledger['verifier_sha256'] == c.sha(c.REPORT/'LOCAL_ARTIFACT_VERIFIER.py'),
            'SOURCE_LEDGER_VERIFIER_IDENTITY')
    expected = {row['name'] for row in c.units() if row['action'] == 'new_train'}
    require(len(expected) == 20 and set(ledger['units']) == expected
            and ledger['new_training_units_verified'] == 20,
            'SOURCE_LEDGER_COHORT')
    require(ledger['new_model_forwards'] == ledger['new_optimizer_calls']
            == ledger['target_arrays_read'] == 0
            and ledger['successful_updates'] <= 80000,
            'SOURCE_LEDGER_BUDGET')
    row = ledger['units'][UNIT]
    require(row['status'] == 'PASS'
            and row['source_receipt_sha256'] == c.sha(receipt_path),
            'SOURCE_LEDGER_UNIT_RECEIPT')
    require(row['attempts'] == row['step_records_verified']
            == row['successful_updates'] == receipt['attempts']
            == receipt['successful_updates'] and row['successful_updates'] >= 1200,
            'FINAL_CONTINUOUS_TRAJECTORY_ACCOUNTING')
    begin_path = root/'BEGIN.json'
    begin = c.read(begin_path)
    require(begin['unit'] == operation['unit']
            and begin['lock_sha256'] == operation['lock_sha256']
            and begin['build']['initial_state_sha256']
            == receipt['build']['initial_state_sha256'],
            'BEGIN_AND_INITIALIZATION_IDENTITY')

    event_path = c.PRIVATE/'SCHEDULER_EVENTS_train.json'
    events = [event for event in c.read(event_path) if event['unit'] == UNIT]
    starts = [event for event in events if event['event'] == 'START']
    exits = [event for event in events if event['event'] == 'EXIT']
    require(len(starts) == len(exits) == 1
            and starts[0]['pid'] == operation['old_pid']
            and starts[0]['gpu'] == exits[0]['gpu'] == operation['old_gpu']
            and exits[0]['returncode'] == -15
            and starts[0]['unix'] <= operation['started_unix'] <= exits[0]['unix'],
            'PLANNED_NONZERO_EXIT_RETAINED_IN_ORIGINAL_SCHEDULER')

    result.update(
        status='PASS', committed_intent_hashes_verified=18,
        full_pre_relocation_commit_files_verified=1,
        checkpoint_hash_reference_matched_to_retained_boundary=True,
        all_pre_relocation_commit_prefix_hashes_independently_available=False,
        pre_relocation_last_checkpoint_full_copy_retained=False,
        pre_relocation_INTENT_full_copies_retained=False,
        cross_gpu_bitwise_training_equivalence_proven=False,
        independent_optimizer_replay_executed=False,
        original_RNG_tensor_content_independently_replayed=False,
        proof_scope='saved_hash_references_and_final_source_ledger;not_numerical_cross_GPU_replay',
        physical_replay_cost_reported_separately_from_new_logical_updates=True,
        original_scheduler_nonzero_exit_retained=True,
        source_receipt_sha256=c.sha(receipt_path),
        source_ledger_audit_sha256=c.sha(LEDGER),
        local_fit_bridge_marker_sha256=c.sha(marker_path),
        retained_pre_relocation_boundary_sha256=c.sha(root/'boundaries'/'0001100.json'),
        final_BEGIN_sha256=c.sha(begin_path),
        scheduler_events_sha256=c.sha(event_path),
        original_scheduler_failure_sha256=c.sha(DRIVER_INCIDENT),
        planned_relocation_resolution_sha256=c.sha(RESOLUTION),
        completed_unit_successful_updates=row['successful_updates'],
        all20_successful_updates=ledger['successful_updates'])
    c.write(OUTPUT, result)
    return result


def main(wait=False, summary_only=False):
    summary = audit_summary()
    c.write(SUMMARY, summary)
    if summary_only:
        print('PLANNED_RELOCATION_SUMMARY_ONLY_PASS', UNIT,
              'PHYSICAL_REPLAY_18; FINAL_ARTIFACT_LINKS_PENDING', flush=True)
        return
    while not completed_evidence_ready():
        c.write(OUTPUT, dict(summary, status='WAITING_FOR_COMPLETE_FIT_AND_SOURCE_LEDGER'))
        if not wait:
            print('PLANNED_RELOCATION_FINAL_CHECK_PENDING', UNIT, flush=True)
            return
        time.sleep(15)
    audit_completed()
    print('PLANNED_RELOCATION_VERIFICATION_PASS', UNIT, 'PHYSICAL_REPLAY_18', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait', action='store_true', help='Wait for the completed fit and all20 source ledger.')
    parser.add_argument('--summary-only', action='store_true', help='Only check the two saved JSON summaries.')
    args = parser.parse_args()
    try:
        main(args.wait, args.summary_only)
    except BaseException as error:
        c.write(c.PUBLIC/'PLANNED_RELOCATION_AUDIT_FAILURE.json', dict(
            status='FAILED_RETAINED', unit=UNIT, exception_type=type(error).__name__,
            new_model_forwards=0, new_optimizer_calls=0, target_arrays_read=0,
            verifier_sha256=c.sha(Path(__file__))))
        raise

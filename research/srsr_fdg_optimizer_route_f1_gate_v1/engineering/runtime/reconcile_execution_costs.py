"""Read-only, post-drain accounting of source workers and persisted work.

Complete receipts and incomplete source checkpoints are cumulative per unit.
Worker attempts are counted separately. Resource-adoption snapshots annotate
the canonical attempt ledger and never create additional training attempts.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import importlib
import json
import math
from numbers import Integral, Real
from pathlib import Path
import re
import sys


STAGE = 'srsr_fdg_optimizer_route_f1_gate_v1'
COMPLETE_STATUS = 'COMPLETE_REGISTERED_SOURCE_AND_TARGET_EVALUATION'
SOURCE_PHASES = frozenset(('formal', 'tune', 'confirm_proxy', 'generic_tune', 'generic_proxy'))
LABELS = ('main_query_labels', 'main_anchor_labels', 'auxiliary_query_labels', 'auxiliary_anchor_labels')
COUNTERS = ('optimizer_updates', 'server_updates', 'gradient_equivalents', 'sample_presentations') + LABELS
COMMUNICATION = ('model_download_bytes', 'model_upload_bytes', 'control_download_bytes', 'control_upload_bytes')
MUTABLE_ATTEMPT_FIELDS = frozenset(('exit_code', 'completed_unix', 'finished_unix'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(float(value))


def counter(value):
    return int(value) if isinstance(value, Integral) and not isinstance(value, bool) and value >= 0 else None


def safe_unit(value):
    require(isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_.+\-]+', value), 'SAFE_SOURCE_UNIT_REQUIRED')
    return value


class Inputs:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.files = {}

    def path(self, value):
        path = Path(value).absolute()
        require(path.is_relative_to(self.root), 'COST_INPUT_OUTSIDE_REGISTERED_PROJECT')
        for candidate in (path,) + tuple(path.parents):
            if candidate == self.root or candidate.is_relative_to(self.root):
                require(not candidate.is_symlink(), 'COST_INPUT_SYMLINK_FORBIDDEN')
        return path

    def mark(self, value):
        path = self.path(value)
        name = path.relative_to(self.root).as_posix()
        checksum = sha(path)
        require(name not in self.files or self.files[name] == checksum, 'SOURCE_EVIDENCE_CHANGED_DURING_COST_READ')
        self.files[name] = checksum
        return path

    def read(self, value):
        path = self.mark(value)
        result = json.loads(path.read_text(encoding='utf-8-sig'))
        self.mark(path)
        return result

    def verify(self):
        for name, expected in self.files.items():
            require(sha(self.path(self.root / name)) == expected, 'SOURCE_EVIDENCE_CHANGED_DURING_COST_RECONCILIATION')


def collect_attempts(c, inputs, lock_sha):
    main = inputs.read(c.PRIVATE / 'CONTROLLER.json')
    require(main['status'] == 'ALL36_PRIMARY_SOURCE_REFITS_COMPLETE' and main.get('active_workers') == 0
            and main['lock_sha256'] == lock_sha,
            'PRIMARY_TRAINING_MUST_BE_DRAINED')
    ledgers = [('primary', main)]
    generic_path = c.PRIVATE / 'GENERIC_CONTROLLER.json'
    if generic_path.exists():
        generic = inputs.read(generic_path)
        require(generic['status'] == 'ALL_TRIGGERED_GENERIC_SOURCE_MODELS_COMPLETE'
                and generic.get('active_workers') == 0 and generic['identity']['lock_sha256'] == lock_sha,
                'GENERIC_TRAINING_MUST_BE_DRAINED')
        ledgers.append(('generic', generic))
    physical, raw = {}, []
    for ledger_name, ledger in ledgers:
        for index, original in enumerate(ledger.get('attempts', [])):
            unit = safe_unit(original['unit'])
            row = original['row']
            require(row['phase'] in SOURCE_PHASES and c.unit_name(row) == unit, 'REGISTERED_SOURCE_ATTEMPT_REQUIRED')
            entry = dict(original, ledger=ledger_name, ledger_index=index)
            raw.append(entry)
            start, pid = original.get('started_unix'), original.get('pid')
            observable_identity = finite(start) and isinstance(pid, Integral) and not isinstance(pid, bool) and pid > 0
            key = ('process', int(pid), float(start)) if observable_identity else ('unknown', ledger_name, index)
            physical.setdefault(key, []).append(entry)
    records = []
    for key, entries in physical.items():
        units = {entry['unit'] for entry in entries}
        require(len(units) == 1, 'ONE_PHYSICAL_SOURCE_WORKER_CANNOT_HAVE_MULTIPLE_REGISTERED_UNITS')
        starts = [float(entry['started_unix']) for entry in entries if finite(entry.get('started_unix'))]
        end_fields = [(field, float(entry[field])) for entry in entries for field in ('finished_unix', 'completed_unix')
                      if finite(entry.get(field))]
        ends = [value for _, value in end_fields]
        codes = {entry['exit_code'] for entry in entries if isinstance(entry.get('exit_code'), Integral)
                 and not isinstance(entry['exit_code'], bool)}
        start, end = min(starts) if starts else None, max(ends) if ends else None
        duration = end - start if start is not None and end is not None and end >= start else None
        records.append(dict(unit=entries[0]['unit'], row=entries[0]['row'], pid=entries[0].get('pid'),
            started_unix=start, end_observed_unix=end, endpoint_fields=sorted({name for name, _ in end_fields}),
            observed_worker_interval_seconds=duration, endpoint_observations=sorted(set(ends)),
            exit_code=next(iter(codes)) if len(codes) == 1 else None,
            exit_code_conflict=len(codes) > 1, observable_process_identity=key[0] == 'process',
            duplicate_ledger_records=len(entries) - 1, adopted=False,
            gpu=entries[0].get('gpu'), canonical_records=[dict(ledger=entry['ledger'], index=entry['ledger_index']) for entry in entries],
            row_identity_consistent=all(entry['row'] == entries[0]['row'] for entry in entries)))
    return main, records, raw, dict(primary_ledger_attempt_records=len(main.get('attempts', [])),
        generic_ledger_attempt_records=sum(len(ledger.get('attempts', [])) for name, ledger in ledgers if name == 'generic'),
        canonical_attempt_records=len(raw), deduplicated_attempt_records=len(records),
        duplicate_canonical_records_not_added=sum(row['duplicate_ledger_records'] for row in records),
        unidentified_process_records=sum(not row['observable_process_identity'] for row in records))


def annotate_adoption(c, inputs, main, attempts):
    path = c.PRIVATE / 'RESOURCE_MIGRATION.json'
    if not path.exists():
        return dict(resource_migration_present=False, snapshot_attempt_records_not_added=0, adopted_workers=0, anomalies=[])
    migration = inputs.read(path)
    relative = Path(migration['original_controller_snapshot'])
    require(not relative.is_absolute() and '..' not in relative.parts, 'SAFE_RESOURCE_SNAPSHOT_PATH_REQUIRED')
    snapshot_path = c.ROOT / relative
    snapshot = inputs.read(snapshot_path)
    require(sha(snapshot_path) == migration['original_controller_sha256'], 'RESOURCE_SNAPSHOT_SHA_CHANGED')
    before, after = snapshot['attempts'], main['attempts']
    anomalies = []
    if len(after) < len(before):
        anomalies.append('original_attempt_prefix_truncated')
    for first, second in zip(before, after):
        if any(second.get(name) != value for name, value in first.items() if name not in MUTABLE_ATTEMPT_FIELDS):
            anomalies.append('original_attempt_identity_rewritten')
    if migration.get('adopted_attempts_appended') != 0:
        anomalies.append('adopted_attempt_append_policy_unverified')
    active = {row['pid']: row for row in before if row.get('exit_code') is None}
    observations = migration.get('adopted_exit_observations', {})
    for attempt in attempts:
        original = active.get(attempt['pid'])
        if original is None or original['unit'] != attempt['unit'] or original.get('started_unix') != attempt['started_unix']:
            continue
        attempt['adopted'] = True
        observed = observations.get(attempt['unit'])
        if observed is not None:
            attempt['resource_exit_observation'] = {name: observed.get(name) for name in
                ('decoded_exit_code', 'raw_wait_status', 'observed_utc', 'evidence', 'start_ticks')}
            if attempt['exit_code'] is not None and observed.get('decoded_exit_code') != attempt['exit_code']:
                anomalies.append('canonical_and_resource_observed_exit_codes_disagree')
    return dict(resource_migration_present=True, snapshot_attempt_records_not_added=len(before),
        adopted_workers=sum(row['adopted'] for row in attempts), anomalies=sorted(set(anomalies)),
        snapshot_costs_added=0, adoption_does_not_reset_started_unix=True)


def extract_counters(value, *, complete):
    labels = value.get('label_presentations' if complete else 'labels', {})
    labels = labels if isinstance(labels, dict) else {}
    communication = value.get('communication', {})
    communication = communication if isinstance(communication, dict) else {}
    result = {name: counter(value.get(name)) for name in COUNTERS[:4]}
    result.update({name: counter(labels.get(name)) for name in LABELS})
    result.update({name: counter(communication.get(name)) for name in COMMUNICATION})
    return result


def source_history_lower_bounds(c, inputs, unit, row, ledger_names):
    candidates, evidence = [], []
    history = c.PRIVATE / 'fits' / unit / 'history.json'
    if history.exists():
        values = inputs.read(history)
        if isinstance(values, list):
            candidates.extend(item for item in values if isinstance(item, dict))
            evidence.append('source_history')
    for ledger_name in sorted(ledger_names):
        path = c.PRIVATE / ('generic_logs' if ledger_name == 'generic' else 'logs') / (unit + '.log')
        if not path.exists():
            continue
        inputs.mark(path)
        with path.open('r', encoding='utf-8', errors='replace') as stream:
            for line in stream:
                if not line.startswith('{'):
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(value, dict) and value.get('unit') == unit:
                    candidates.append(value)
        inputs.mark(path)
        evidence.append('source_worker_log')
    result = {name: None for name in COUNTERS + COMMUNICATION}
    for item in candidates:
        gradient, updates = counter(item.get('gradient_equivalents')), counter(item.get('optimizer_updates'))
        if gradient is not None:
            result['gradient_equivalents'] = max(result['gradient_equivalents'] or 0, gradient)
            result['sample_presentations'] = max(result['sample_presentations'] or 0, gradient * c.BATCH)
        if updates is not None:
            result['optimizer_updates'] = max(result['optimizer_updates'] or 0, updates)
        elif counter(item.get('round')) is not None and gradient is not None:
            clients = 9 if row['phase'] == 'formal' else 5
            expected = int(item['round']) * c.LOCAL_STEPS * clients
            if gradient == expected:
                updates = int(item['round']) * c.LOCAL_STEPS if row['arm'].startswith('CENT_') else gradient
                result['optimizer_updates'] = max(result['optimizer_updates'] or 0, updates)
    return result, evidence


def unit_cost(c, inputs, unit, attempts, lock_sha, checkpoint_loader=None):
    row = attempts[0]['row']
    require(all(item['row'] == row and item['row_identity_consistent'] for item in attempts),
            'SOURCE_UNIT_ROW_CHANGED_ACROSS_PHYSICAL_ATTEMPTS')
    path = c.PUBLIC / ('fits' if row['phase'] == 'formal' else 'proxies') / (unit + '.json')
    elapsed, anomalies, checkpoint_deserialized, checkpoint_attempted = None, [], False, False
    if path.exists():
        receipt = inputs.read(path)
        if receipt.get('status') == 'COMPLETE':
            require(receipt['unit'] == unit and receipt['lock_sha256'] == lock_sha
                    and all(receipt.get(name) == value for name, value in row.items()), 'SOURCE_COST_RECEIPT_IDENTITY_CHANGED')
            counters = extract_counters(receipt, complete=True)
            elapsed = receipt.get('training_seconds')
            elapsed = float(elapsed) if finite(elapsed) and elapsed >= 0 else None
            kind = 'complete_source_receipt'
        else:
            receipt = None
    else:
        receipt = None
    if receipt is None:
        counters, evidence = source_history_lower_bounds(c, inputs, unit, row,
            {record['ledger'] for item in attempts for record in item['canonical_records']})
        kind = 'source_history_or_log_lower_bound' if evidence else 'no_observable_source_counters'
        last = c.PRIVATE / 'fits' / unit / 'last.pt'
        if last.exists():
            inputs.mark(last)
            checkpoint_attempted = True
            try:
                if checkpoint_loader is None:
                    import torch
                    state = torch.load(last, map_location='cpu', weights_only=False)
                else:
                    state = checkpoint_loader(last)
                checkpoint_deserialized = True
                require(state['lock_sha256'] == lock_sha and state['row'] == row,
                        'PARTIAL_SOURCE_CHECKPOINT_IDENTITY_CHANGED')
                observed = extract_counters(state, complete=False)
                for name, value in observed.items():
                    if value is not None:
                        counters[name] = value if counters[name] is None else max(counters[name], value)
                seconds = state.get('elapsed_seconds')
                elapsed = float(seconds) if finite(seconds) and seconds >= 0 else None
                del state
                kind = 'persisted_source_last_checkpoint_lower_bound'
            except Exception as error:
                anomalies.append('partial_source_checkpoint_unreadable_' + type(error).__name__)
            inputs.mark(last)
        else:
            anomalies.append('partial_source_checkpoint_missing')
    failures = sum(item['exit_code'] not in (None, 0) for item in attempts)
    missing_exits = sum(item['exit_code'] is None for item in attempts)
    uncertain = kind != 'complete_source_receipt' or failures > 0 or missing_exits > 0 or len(attempts) > 1
    if counters['gradient_equivalents'] is not None and counters['sample_presentations'] is not None:
        if counters['sample_presentations'] != counters['gradient_equivalents'] * c.BATCH:
            anomalies.append('sample_counter_differs_from_registered_batch32_gradient_visits')
    if counters['main_query_labels'] is not None and counters['auxiliary_query_labels'] is not None:
        if counters['main_query_labels'] != counters['auxiliary_query_labels']:
            anomalies.append('main_and_auxiliary_query_label_counters_disagree')
    limits = c.ROUNDS * c.LOCAL_STEPS
    clients = 9 if row['phase'] == 'formal' else 5
    maximum_updates = limits if row['arm'].startswith('CENT_') else limits * clients
    if counters['optimizer_updates'] is not None and counters['optimizer_updates'] > maximum_updates:
        anomalies.append('persisted_optimizer_counter_exceeds_registered_unit_cap')
    intervals = [item['observed_worker_interval_seconds'] for item in attempts]
    observed_wall = sum(value for value in intervals if value is not None)
    if elapsed is not None and all(value is not None for value in intervals) and elapsed > observed_wall:
        anomalies.append('logged_training_timer_exceeds_observed_worker_intervals')
    return dict(unit=unit, row=row, counter_evidence=kind, counters=counters,
        recorded_training_seconds=elapsed, physical_attempts=len(attempts), failed_attempts=failures,
        unknown_exit_attempts=missing_exits, uncommitted_work_unobservable=uncertain,
        observed_worker_interval_seconds_sum=observed_wall, missing_worker_intervals=sum(value is None for value in intervals),
        observed_worker_minus_logged_training_seconds=(observed_wall - elapsed
            if elapsed is not None and all(value is not None for value in intervals) else None),
        partial_source_checkpoint_deserialized=checkpoint_deserialized,
        source_checkpoint_load_attempted=checkpoint_attempted, anomalies=anomalies)


def cumulative_summary(units):
    values = {}
    for name in COUNTERS + COMMUNICATION:
        observed = [row['counters'][name] for row in units if row['counters'][name] is not None]
        values[name] = dict(persisted_cumulative_lower_bound=sum(observed),
            units_with_observed_counter=len(observed), units_with_missing_counter=len(units) - len(observed),
            exact_physical_total=None if any(row['uncommitted_work_unobservable'] for row in units)
                or len(observed) != len(units) else sum(observed))
    return values


def union_seconds(intervals):
    result, end = 0., None
    for left, right in sorted(intervals):
        if end is None or left > end:
            result += right - left
        elif right > end:
            result += right - end
        end = max(right, end) if end is not None else right
    return result


def reconcile(c, checkpoint_loader=None):
    inputs = Inputs(c.ROOT)
    finish = inputs.read(c.PRIVATE / 'FINISH_STATUS.json')
    require(finish['status'] == COMPLETE_STATUS, 'FINAL_REGISTERED_FINISH_MUST_PRECEDE_COST_RECONCILIATION')
    c.verify_source_seal()
    lock_path = c.REPORT / 'EXPERIMENT_LOCK.json'
    lock_sha = sha(inputs.mark(lock_path))
    main, attempts, raw_attempts, attempt_summary = collect_attempts(c, inputs, lock_sha)
    adoption = annotate_adoption(c, inputs, main, attempts)
    by_unit = defaultdict(list)
    for attempt in attempts:
        by_unit[attempt['unit']].append(attempt)
    units = [unit_cost(c, inputs, unit, values, lock_sha, checkpoint_loader) for unit, values in sorted(by_unit.items())]
    complete = [row for row in units if row['counter_evidence'] == 'complete_source_receipt']
    incomplete = [row for row in units if row['counter_evidence'] != 'complete_source_receipt']
    intervals = [(row['started_unix'], row['end_observed_unix']) for row in attempts
                 if row['observed_worker_interval_seconds'] is not None]
    groups = []
    grouped = defaultdict(list)
    for row in units:
        grouped[row['row']['phase'], row['row']['arm'], row['row']['architecture']].append(row)
    for (phase, arm, architecture), rows in sorted(grouped.items()):
        groups.append(dict(phase=phase, arm=arm, architecture=architecture, model_units=len(rows),
            complete_receipts=sum(row['counter_evidence'] == 'complete_source_receipt' for row in rows),
            worker_interval_seconds_sum=sum(row['observed_worker_interval_seconds_sum'] for row in rows),
            complete_receipt_training_seconds=sum(row['recorded_training_seconds'] for row in rows
                if row['counter_evidence'] == 'complete_source_receipt' and row['recorded_training_seconds'] is not None),
            physical_attempts=sum(row['physical_attempts'] for row in rows),
            failed_attempts=sum(row['failed_attempts'] for row in rows), counters=cumulative_summary(rows)))
    previous_path = c.PUBLIC / 'TRAINING_COST_SUMMARY.json'
    previous = inputs.read(previous_path) if previous_path.exists() else None
    warnings = bool(adoption['anomalies']) or any(row['anomalies'] for row in units)
    missing = any(row['uncommitted_work_unobservable'] or row['missing_worker_intervals']
                  or row['recorded_training_seconds'] is None or any(value is None for value in row['counters'].values())
                  for row in units)
    summary = dict(status='POST_DRAIN_COST_RECONCILIATION_WITH_MISSING_EVIDENCE' if warnings or missing
        else 'COMPLETE_POST_DRAIN_SOURCE_COST_RECONCILIATION', scientific_lock_sha256=lock_sha,
        analysis_code_sha256=sha(Path(__file__)), finish_status_sha256=sha(c.PRIVATE / 'FINISH_STATUS.json'),
        scope='primary_and_conditional_generic_source_training_workers_only',
        drain_evidence='registered_finish_complete_and_both_canonical_controllers_record_zero_active_workers',
        missing_exit_codes_are_never_replaced_with_zero=True,
        attempt_accounting=dict(attempt_summary, adopted_workers=adoption['adopted_workers'],
            migration_snapshot_records_not_counted=adoption['snapshot_attempt_records_not_added'],
            exit_zero_observed=sum(row['exit_code'] == 0 for row in attempts),
            exit_nonzero_observed=sum(row['exit_code'] not in (None, 0) for row in attempts),
            unknown_or_conflicting_exit_status=sum(row['exit_code'] is None for row in attempts)),
        model_units=len(units), complete_source_receipts=len(complete), incomplete_source_units=len(incomplete),
        counters=cumulative_summary(units), complete_receipt_counters=cumulative_summary(complete),
        partial_or_failed_without_complete_receipt_counters=cumulative_summary(incomplete),
        timing=dict(observed_worker_intervals_seconds_sum=sum(row['observed_worker_interval_seconds'] for row in attempts
                if row['observed_worker_interval_seconds'] is not None),
            worker_intervals_missing=sum(row['observed_worker_interval_seconds'] is None for row in attempts),
            worker_interval_union_seconds=union_seconds(intervals),
            span_between_first_launch_and_last_recorded_exit_seconds=(max(right for _, right in intervals)
                - min(left for left, _ in intervals)) if intervals else None,
            complete_receipt_logged_training_seconds_sum=sum(row['recorded_training_seconds'] for row in complete
                if row['recorded_training_seconds'] is not None),
            partial_checkpoint_logged_training_seconds_lower_bound=sum(row['recorded_training_seconds'] for row in incomplete
                if row['recorded_training_seconds'] is not None),
            meaning='controller_started_unix_to_latest_observed_completed_or_finished_unix',
            primary_nominal_poll_seconds=15, generic_nominal_poll_seconds_at_most=30,
            exact_polling_error_bound_seconds=None, worker_launch_timestamp_is_after_Popen=True,
            polling_orchestration_startup_and_checkpoint_IO_cannot_be_separately_identified=True,
            logged_training_timer_excludes_last_checkpoint_write=True,
            observed_worker_wall_or_sum_is_exclusive_GPU_time=False),
        by_phase_arm_architecture=groups, previous_completed_only_training_cost_summary=previous,
        source_input_files=len(inputs.files), source_checkpoint_deserializations=sum(
            row['partial_source_checkpoint_deserialized'] for row in units),
        source_checkpoint_load_attempts=sum(row['source_checkpoint_load_attempted'] for row in units),
        unobserved_uncommitted_work_may_exist=missing,
        model_weights_modified=0, optimizer_updates_performed=0, target_arrays_or_checkpoints_read=0,
        selection_or_hyperparameter_changes=0, source_files_modified=0,
        limitations=['Persisted counters are cumulative per unit and are never summed once per resumed attempt.',
            'Missing or failed work after the last snapshot has no fabricated zero cost.',
            'Observed end timestamps contain polling and orchestration delay with no exact recorded bound.',
            'Training label counters exclude repeated source-validation scoring label accesses.',
            'Preparation, synthetic acceptance, source gradient diagnostics and target inference have separate ledgers.'])
    evidence = dict(summary_status=summary['status'], attempts=attempts, canonical_input_attempts=raw_attempts, units=units,
        resource_adoption=adoption, source_inputs_sha256=inputs.files,
        scientific_source_or_existing_receipts_modified=False)
    inputs.verify()
    path = c.PRIVATE / 'execution_cost_reconciliation/EVIDENCE.json'
    c.write(path, evidence)
    summary['private_evidence_sha256'] = sha(path)
    c.write(c.PUBLIC / 'EXECUTION_COST_RECONCILIATION.json', summary)
    return summary


def execute(root):
    root = Path(root).resolve()
    sys.path.insert(0, str(root))
    c = importlib.import_module('scripts.srsr_fdg_optimizer_gate_v1.common')
    require(c.ROOT.resolve() == root and c.STAGE == STAGE, 'REGISTERED_PROJECT_ROOT_REQUIRED')
    locking = importlib.import_module('scripts.common_flow_state_encoder_factorial.common')
    with locking.process_lock(c.PRIVATE / 'execution_cost_reconciliation.lock'):
        return reconcile(c)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    result = execute(args.root)
    print(json.dumps({key: result[key] for key in ('status', 'model_units', 'complete_source_receipts',
        'incomplete_source_units', 'source_checkpoint_deserializations', 'target_arrays_or_checkpoints_read')}))

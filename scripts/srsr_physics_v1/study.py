"""Resumable finite P1/P2/P3 study, followed by one sealed target evaluation."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import time
import traceback

import psutil

from . import data, runtime, scheduler
from .independent_replay import replay_archive


def _require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def _canonical_sha(value):
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _now():
    return datetime.now(timezone.utc).isoformat()


def _state(binding, phase, status='RUNNING', **details):
    public = Path(binding['public_root'])
    record = dict(status=status, phase=phase, updated_at_UTC=_now(), pid=os.getpid(),
                  execution_driver_sha256=data.sha(__file__), **details)
    data.write(public / 'STUDY_STATE.json', record)
    public.mkdir(parents=True, exist_ok=True)
    with (public / 'STUDY_EVENTS.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    print('STUDY_PHASE', phase, status, flush=True)
    return record


def wait_initial_queue(binding, pid):
    if pid is None or int(pid) <= 0:
        return
    _require(int(pid) != os.getpid(), 'INITIAL_QUEUE_PID_CANNOT_BE_STUDY_PID')
    try:
        process = psutil.Process(int(pid))
        command = ' '.join(process.cmdline())
        created = process.create_time()
    except psutil.NoSuchProcess:
        _state(binding, 'INITIAL_QUEUE_WAIT', 'DONE_WITH_EVIDENCE', initial_queue_pid=int(pid), process_already_exited=True)
        return
    _require('srsr_physics_v1' in command and ('scheduler' in command or 'queue' in command),
             'INITIAL_PID_IS_NOT_THE_REGISTERED_STUDY_QUEUE')
    last_notice = 0.
    while True:
        try:
            alive = process.is_running() and process.create_time() == created and process.status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            alive = False
        if not alive:
            break
        if time.monotonic() - last_notice >= 60:
            _state(binding, 'INITIAL_QUEUE_WAIT', initial_queue_pid=int(pid),
                   process_identity_sha256=_canonical_sha(dict(command=command, create_time=created)))
            last_notice = time.monotonic()
        time.sleep(5)
    _state(binding, 'INITIAL_QUEUE_WAIT', 'DONE_WITH_EVIDENCE', initial_queue_pid=int(pid), process_exited=True)


def _archive_queue_completion(binding, filename, phase, boundary):
    path = Path(binding['public_root']) / filename
    if not path.exists():
        return None
    digest = data.sha(path)
    destination = Path(binding['private_root']) / 'queue_history' / f'{phase}__{boundary}__{digest}.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        shutil.copy2(path, destination)
    _require(data.sha(destination) == digest, 'QUEUE_COMPLETION_HISTORY_COPY_CHANGED')
    return dict(sha256=digest, private_history_retained=True)


def _independent_replay(binding, unit, archive, receipt, cells=None, role='source'):
    result = replay_archive(archive, receipt, cells_path=cells, tolerance=1e-10)
    _require(result['status'] == 'PASS', 'INDEPENDENT_ARRAY_METRIC_REPLAY_FAILED_' + unit['name'])
    destination = Path(binding['public_root']) / 'independent_replay' / (unit['name'] + '__' + role + '.json')
    data.write(destination, result)
    return data.sha(destination)


def verify_fit(binding, spec, unit, lock_sha, *, replay=True):
    public, private = Path(binding['public_root']), Path(binding['private_root'])
    receipt_path = public / 'fits' / (unit['name'] + '.json')
    receipt = data.read(receipt_path)
    _require(receipt['status'] == 'DONE_WITH_EVIDENCE' and receipt['unit'] == unit,
             'FIT_RECEIPT_STATUS_OR_UNIT_CHANGED')
    _require(receipt['lock_sha256'] == lock_sha and receipt['target_used_for_selection'] is False,
             'FIT_LOCK_OR_SOURCE_ONLY_SELECTION_CHANGED')
    updates, selected = int(receipt['successful_updates']), int(receipt['selected_update'])
    _require(spec['training']['earliest_stop'] <= updates <= spec['training']['maximum_successful_updates'],
             'COMPLETED_FIT_SUCCESSFUL_UPDATE_BUDGET_INVALID')
    _require(0 < selected <= updates and selected % spec['training']['validation_every'] == 0,
             'SELECTED_UPDATE_NOT_REGISTERED_VALIDATION_CHECKPOINT')
    lock = data.read(binding['execution_lock'])
    expected = lock['initializations'][unit['arm'] + '/' + str(unit['seed'])]['initial_state_sha256']
    _require(receipt['build']['initial_state_sha256'] == expected, 'FIT_REGISTERED_INITIALIZER_CHANGED')
    directory = private / 'fits' / unit['name']
    for filename, field in (('selected.pt', 'selected_checkpoint_sha256'), ('last.pt', 'resume_checkpoint_sha256'),
                            ('source_validation.npz', 'validation_archive_sha256'), ('history.json', 'history_sha256'),
                            ('updates.jsonl', 'updates_sha256')):
        _require(data.sha(directory / filename) == receipt[field], 'FIT_ARTIFACT_SHA_CHANGED_' + filename)
    score = receipt['selected_source_validation']['full']['point_MAPE']
    _require(score is not None and math.isfinite(score), 'FIT_SOURCE_SELECTION_NOT_FINITE')
    replay_sha = _independent_replay(binding, unit, directory / 'source_validation.npz', receipt_path) if replay else None
    failure_path = public / 'failures' / (unit['name'] + '__fit.json')
    if failure_path.exists():
        data.write(public / 'resolved_fits' / (unit['name'] + '.json'),
                   dict(status='COMPLETED_UNDER_SAME_REGISTERED_UNIT', unit=unit,
                        prior_failure_sha256=data.sha(failure_path), failure_file_preserved=True,
                        fit_receipt_sha256=data.sha(receipt_path),
                        selected_checkpoint_sha256=receipt['selected_checkpoint_sha256'], lock_sha256=lock_sha))
    return dict(name=unit['name'], unit=unit, fit_receipt_sha256=data.sha(receipt_path),
                selected_checkpoint_sha256=receipt['selected_checkpoint_sha256'],
                successful_updates=updates, selected_update=selected, target_used_for_selection=False,
                independent_source_replay_sha256=replay_sha)


def verify_evaluation(binding, unit, role, lock_sha, *, replay=True):
    public, private = Path(binding['public_root']), Path(binding['private_root'])
    receipt_path = public / 'evaluations' / (unit['name'] + '__' + role + '.json')
    receipt = data.read(receipt_path)
    _require(receipt['status'] == 'DONE_WITH_EVIDENCE' and receipt['unit'] == unit and receipt['role'] == role,
             'EVALUATION_UNIT_ROLE_OR_STATUS_CHANGED')
    _require(receipt['lock_sha256'] == lock_sha and receipt['target_used_for_selection'] is False,
             'EVALUATION_LOCK_OR_SOURCE_ONLY_SELECTION_CHANGED')
    if unit['phase'] == 'historical_reuse':
        binding_name = f"FLOW__{unit['fold']}__seed{unit['seed']}"
        directory = private / 'reused_R0' / binding_name
        certificate_path = public / 'R0_source_certifications' / (binding_name + '.json')
        certificate = data.read(certificate_path)
        _require(receipt['selected_checkpoint_sha256'] == certificate['selected_checkpoint_sha256'] and
                 receipt['source_certificate_sha256'] == data.sha(certificate_path),
                 'REUSED_EVALUATION_SOURCE_CERTIFICATE_CHANGED')
        _require(receipt['source_seal_sha256'] == data.sha(public / 'ALL_SOURCE_SELECTIONS_SEALED.json'),
                 'REUSED_EVALUATION_SOURCE_SEAL_CHANGED')
    else:
        directory = private / 'evaluations' / unit['name']
        fit_receipt = data.read(public / 'fits' / (unit['name'] + '.json'))
        _require(receipt['selected_checkpoint_sha256'] == fit_receipt['selected_checkpoint_sha256'],
                 'EVALUATION_SELECTED_CHECKPOINT_DIFFERS_FROM_SOURCE_SELECTION')
    for filename, field in ((role + '.npz', 'prediction_archive_sha256'), (role + '_cells.json', 'per_cell_metrics_sha256')):
        _require(data.sha(directory / filename) == receipt[field], 'EVALUATION_ARTIFACT_SHA_CHANGED_' + filename)
    replay_sha = _independent_replay(binding, unit, directory / (role + '.npz'), receipt_path,
                                     directory / (role + '_cells.json'), role) if replay else None
    return dict(unit=unit, receipt_sha256=data.sha(receipt_path),
                prediction_archive_sha256=receipt['prediction_archive_sha256'],
                independent_replay_sha256=replay_sha)


def run_queue(binding_path, spec_path, spec, units, phase, *, mode='fit', role='inner', maximum_workers=8):
    binding = data.read(binding_path)
    lock_sha = runtime.authenticate(binding, spec_path)
    _require(len({unit['name'] for unit in units}) == len(units), 'DUPLICATE_REGISTERED_UNIT_IN_PHASE')
    completion_name = f'QUEUE_COMPLETION__{mode}__{role}__{len(units)}.json'
    before = _archive_queue_completion(binding, completion_name, phase, 'before')
    _state(binding, phase, registered_units=len(units), mode=mode, role=role)
    pending = []
    for unit in units:
        receipt = Path(binding['public_root']) / ('fits' if mode == 'fit' else 'evaluations') / (
            unit['name'] + ('.json' if mode == 'fit' else '__' + role + '.json'))
        if not receipt.exists():
            pending.append(unit)
        elif mode == 'fit':
            verify_fit(binding, spec, unit, lock_sha, replay=False)
        else:
            verify_evaluation(binding, unit, role, lock_sha, replay=False)
    queue_result = None
    if pending:
        # Archive both the full-phase name and the actual missing-subset name.
        subset_name = f'QUEUE_COMPLETION__{mode}__{role}__{len(pending)}.json'
        _archive_queue_completion(binding, subset_name, phase, 'pending_before')
        queue_result = scheduler.queue(binding_path, spec_path, pending, mode=mode, role=role,
                                       maximum_workers=maximum_workers)
        _archive_queue_completion(binding, subset_name, phase, 'pending_after')
    verified = [verify_fit(binding, spec, unit, lock_sha) if mode == 'fit'
                else verify_evaluation(binding, unit, role, lock_sha) for unit in units]
    after = _archive_queue_completion(binding, completion_name, phase, 'after')
    result = dict(status='DONE_WITH_EVIDENCE', phase=phase, mode=mode, role=role, units=verified,
                  lock_sha256=lock_sha, previous_completion_snapshot=before, completion_snapshot=after,
                  scheduled_missing_units=len(pending), reused_completed_units=len(units) - len(pending),
                  retry_counts={} if queue_result is None else queue_result['retries'])
    data.write(Path(binding['public_root']) / 'study_phases' / (phase + '.json'), result)
    _state(binding, phase, 'DONE_WITH_EVIDENCE', completed_units=len(verified))
    return result


def source_gates(binding, spec, arms, baseline, filename):
    public = Path(binding['public_root'])
    rows, metrics_by_arm = [], {}
    for arm in (baseline, *arms):
        values = []
        for context in spec['source_inner_contexts']:
            unit = next(unit for unit in spec['development_units'] if unit['context'] == context['name'] and unit['arm'] == arm)
            receipt = data.read(public / 'evaluations' / (unit['name'] + '__inner.json'))
            full = receipt['aggregate']['full']
            _require(set(full['sources']) == {context['inner']}, 'INNER_EVALUATION_SOURCE_DOMAIN_CHANGED')
            value = float(full['MAPE'])
            _require(math.isfinite(value), 'SOURCE_INNER_RISK_NOT_FINITE')
            values.append(dict(context=context['name'], inner_domain=context['inner'], MAPE=value,
                               cells=full['cells'], points=full['points'],
                               evaluation_receipt_sha256=data.sha(public / 'evaluations' / (unit['name'] + '__inner.json'))))
        metrics_by_arm[arm] = dict(macro_MAPE=sum(row['MAPE'] for row in values) / len(values), contexts=values)
    for arm in arms:
        differences = []
        for base, candidate in zip(metrics_by_arm[baseline]['contexts'], metrics_by_arm[arm]['contexts']):
            differences.append(dict(context=base['context'], inner_domain=base['inner_domain'],
                control_MAPE=base['MAPE'], candidate_MAPE=candidate['MAPE'],
                gain=base['MAPE'] - candidate['MAPE'],
                relative_increase=(candidate['MAPE'] - base['MAPE']) / base['MAPE'] if base['MAPE'] else None,
                control_cells=base['cells'], candidate_cells=candidate['cells'],
                control_points=base['points'], candidate_points=candidate['points']))
        gain = metrics_by_arm[baseline]['macro_MAPE'] - metrics_by_arm[arm]['macro_MAPE']
        nonworsening = sum(row['gain'] >= 0 for row in differences)
        rows.append(dict(candidate=arm, control=baseline, macro_MAPE_gain=gain,
                         nonworsening_contexts=nonworsening,
                         descriptive_directional_conditions_met=gain > 0 and nonworsening >= 3,
                         contexts=differences))
    result = dict(status='DONE_WITH_EVIDENCE', source_only=True, target_array_reads=0,
                  risk='equal_four_inner_domain_battery_MAPE', metrics_by_arm=metrics_by_arm,
                  comparisons=rows, execution_gate=False, scientific_significance_claim=False,
                  result_does_not_cancel_any_registered_run=True)
    data.write(public / filename, result)
    return result


def seal_p2(binding, spec, p1_units, device):
    from . import mechanism
    public = Path(binding['public_root'])
    _state(binding, 'P2_SOURCE_MECHANISM', expected_models=20)
    result = mechanism.run(binding, spec, p1_units, device=device)
    complete_path = public / 'P2_COMPLETE.json'
    _require(result['completed_models'] + result['failed_models'] == 20, 'P2_MODEL_ACCOUNTING_INCOMPLETE')
    scientific_failures = int(result.get('gradient_failures', 0))
    seal = dict(status='DONE_WITH_EVIDENCE' if result['failed_models'] == 0 else 'PARTIAL_WITH_RETAINED_FAILURES',
                lock_sha256=data.sha(binding['execution_lock']), P2_complete_sha256=data.sha(complete_path),
                P2_protocol_supplement_sha256=data.sha(Path(binding['runtime_root']) / 'P2_PROTOCOL_SUPPLEMENT.json'),
                expected_models=20, completed_models=result['completed_models'], failed_models=result['failed_models'],
                retained_gradient_diagnostic_failures=scientific_failures, target_array_reads=0, optimizer_updates=0,
                implementation_sha256=result['P2_code_sha256'],
                scientific_evidence_does_not_gate_P3=True, retained_failures=result['failures'])
    data.write(public / 'P2_SOURCE_SEALED.json', seal)
    _require(result['failed_models'] == 0, 'P2_ENGINEERING_FAILURES_RETAINED_REQUIRES_IMPLEMENTATION_REPAIR')
    _state(binding, 'P2_SOURCE_MECHANISM', 'DONE_WITH_EVIDENCE', completed_models=20,
           retained_gradient_diagnostic_failures=scientific_failures)
    return seal


def lock_p3_candidate(binding, spec, source_results):
    public = Path(binding['public_root'])
    candidates = spec['P3_confirmation']['candidates']
    scores = source_results['metrics_by_arm']
    best = min(scores[arm]['macro_MAPE'] for arm in candidates)
    tied = [arm for arm in candidates if scores[arm]['macro_MAPE'] <= best + spec['P3_confirmation']['tie_tolerance']]
    capacities = {}
    for arm in candidates:
        unit = next(unit for unit in spec['development_units'] if unit['arm'] == arm)
        metadata = data.read(public / 'fits' / (unit['name'] + '.json'))['build']
        capacities[arm] = metadata['nominal_trainable_parameters']
    chosen = min(tied, key=lambda arm: (capacities[arm], arm))
    confirmation = [dict(name=f'CONF__{fold}__{chosen}__{seed}', phase='confirmation', context=fold,
                         fold=fold, arm=chosen, seed=seed)
                    for seed in spec['P3_confirmation']['seeds'] for fold in spec['P3_confirmation']['folds']]
    _require(len(confirmation) == spec['P3_confirmation']['additional_fits'] == 30,
             'P3_CONFIRMATION_MATRIX_BUDGET_CHANGED')
    result = dict(status='FROZEN_SOURCE_ONLY_CANDIDATE', source_only=True,
                  lock_sha256=data.sha(binding['execution_lock']), selected_arm=chosen,
                  source_selection='equal_four_inner_domain_battery_MAPE',
                  candidates={arm: dict(macro_MAPE=scores[arm]['macro_MAPE'],
                                        nominal_trainable_parameters=capacities[arm]) for arm in candidates},
                  tie_tolerance=spec['P3_confirmation']['tie_tolerance'],
                  tie_break='nominal_trainable_parameters_then_lexicographic_arm',
                  source_gates_sha256=data.sha(public / 'P3_SOURCE_GATES.json'),
                  confirmation_units=confirmation, target_results_used=False, result_gate_required=False)
    destination = public / 'P3_CANDIDATE_LOCK.json'
    if destination.exists():
        _require(data.read(destination) == result, 'SEALED_P3_CANDIDATE_WOULD_CHANGE_ON_RESUME')
    else:
        data.write(destination, result)
    return result


def certify_reused(binding, rows, device):
    from . import reuse_r0
    public, private = Path(binding['public_root']), Path(binding['private_root'])
    summary_path = public / 'R0_SOURCE_CERTIFICATION.json'
    if summary_path.exists() and data.read(summary_path)['status'] == 'DONE_WITH_EVIDENCE':
        summary = data.read(summary_path)
    else:
        summary = reuse_r0.certify_all(binding, rows, device=device)
    _require(summary['accepted_units'] == 30 and summary['failed_units'] == 0 and len(summary['records']) == 30,
             'R0_SOURCE_CERTIFICATION_NOT_THIRTY_ACCEPTED')
    _require(summary['target_array_reads'] == 0 and summary['previous_target_receipts_opened'] == 0,
             'R0_SOURCE_CERTIFICATION_TARGET_ACCESS_FORBIDDEN')
    _require(summary['implementation_sha256'] == data.sha(reuse_r0.__file__), 'R0_CERTIFICATION_IMPLEMENTATION_CHANGED')
    by_binding = {row['name']: row for row in rows}
    results = []
    for certificate in summary['records']:
        name = certificate['binding_name']
        row = by_binding[name]
        certificate_path = public / 'R0_source_certifications' / (name + '.json')
        _require(data.read(certificate_path) == certificate and certificate['registered_tolerance_passed'],
                 'R0_SOURCE_CERTIFICATE_CHANGED')
        _require(certificate['lock_sha256'] == data.sha(binding['execution_lock']) and
                 certificate['target_array_reads'] == 0 and certificate['previous_target_receipts_opened'] == 0,
                 'R0_CERTIFICATE_LOCK_OR_TARGET_ACCESS_CHANGED')
        _require(certificate['binding_row_sha256'] == _canonical_sha(row), 'R0_SOURCE_BINDING_ROW_CHANGED')
        _require(certificate['selected_checkpoint_sha256'] == data.sha(reuse_r0._authenticated_path(binding, row, 'selected_checkpoint')),
                 'R0_CERTIFIED_SELECTED_CHECKPOINT_CHANGED')
        directory = private / 'reused_R0' / name
        _require(data.sha(directory / 'source.npz') == certificate['restored_source_archive_sha256'] and
                 data.sha(directory / 'source_cells.json') == certificate['per_cell_metrics_sha256'],
                 'R0_SOURCE_PREDICTION_OR_CELL_SUPPORT_CHANGED')
        replay_sha = _independent_replay(binding, certificate['unit'], directory / 'source.npz', certificate_path,
                                         directory / 'source_cells.json', 'source')
        results.append(dict(binding_name=name, unit=certificate['unit'],
                            source_certificate_sha256=data.sha(certificate_path),
                            selected_checkpoint_sha256=certificate['selected_checkpoint_sha256'],
                            independent_source_replay_sha256=replay_sha))
    return results


def seal_all_sources(binding, spec, spec_path, all_units, reused):
    public = Path(binding['public_root'])
    lock_sha = runtime.authenticate(binding, spec_path)
    _require(len(all_units) == len({unit['name'] for unit in all_units}) == 108 and len(reused) == 30,
             'FULL_STUDY_SOURCE_SELECTION_MATRIX_INCOMPLETE')
    candidate = data.read(public / 'P3_CANDIDATE_LOCK.json')
    expected = spec['development_units'] + spec['fixed_confirmation_units'] + candidate['confirmation_units']
    _require({unit['name']: unit for unit in all_units} == {unit['name']: unit for unit in expected},
             'FULL_SOURCE_SELECTION_MATRIX_IDENTITY_DIFFERS')
    records = [verify_fit(binding, spec, unit, lock_sha) for unit in all_units]
    p2 = data.read(public / 'P2_SOURCE_SEALED.json')
    _require(p2['status'] == 'DONE_WITH_EVIDENCE' and p2['completed_models'] == 20 and p2['target_array_reads'] == 0,
             'P2_SOURCE_DIAGNOSTICS_NOT_ENGINEERING_COMPLETE')
    _require(p2['lock_sha256'] == lock_sha and p2['P2_complete_sha256'] == data.sha(public / 'P2_COMPLETE.json'),
             'P2_COMPLETE_IDENTITY_CHANGED_AFTER_SEAL')
    supplement_path = Path(binding['runtime_root']) / 'P2_PROTOCOL_SUPPLEMENT.json'
    _require(p2['P2_protocol_supplement_sha256'] == data.sha(supplement_path),
             'P2_PROTOCOL_SUPPLEMENT_CHANGED_AFTER_SOURCE_DIAGNOSTICS')
    _require(sum(row['successful_updates'] for row in records) <= spec['counts']['maximum_successful_new_updates'],
             'GLOBAL_REGISTERED_UPDATE_BUDGET_EXCEEDED')
    result = dict(status='DONE_WITH_EVIDENCE', lock_sha256=lock_sha,
                  new_source_selections=records, reused_R0_source_certifications=reused,
                  R0_source_certification_sha256=data.sha(public / 'R0_SOURCE_CERTIFICATION.json'),
                  R0_source_bindings_sha256=data.sha(Path(binding['private_root']) / 'SOURCE_BINDINGS_FLOW.json'),
                  P2_source_seal_sha256=data.sha(public / 'P2_SOURCE_SEALED.json'),
                  P2_protocol_supplement_sha256=data.sha(supplement_path),
                  P3_candidate_lock_sha256=data.sha(public / 'P3_CANDIDATE_LOCK.json'),
                  new_fits=108, reused_models=30, target_array_reads_before_seal=0,
                  successful_new_updates=sum(row['successful_updates'] for row in records),
                  execution_driver_sha256=data.sha(__file__),
                  initialization_restore_amendment_sha256=data.sha(Path(binding['runtime_root']) / 'INITIALIZATION_RESTORE_AMENDMENT.json'))
    destination = public / 'ALL_SOURCE_SELECTIONS_SEALED.json'
    if destination.exists():
        _require(data.read(destination) == result, 'ALL_SOURCE_SELECTION_SEAL_WOULD_CHANGE_ON_RESUME')
    else:
        data.write(destination, result)
    _state(binding, 'ALL_SOURCE_SELECTIONS_SEALED', 'DONE_WITH_EVIDENCE', new_fits=108, reused_models=30)
    return result


def _reuse_target_complete(binding, rows, lock_sha):
    public = Path(binding['public_root'])
    summary_path = public / 'R0_TARGET_EVALUATION.json'
    if not summary_path.exists():
        return False
    summary = data.read(summary_path)
    _require(summary['status'] == 'DONE_WITH_EVIDENCE' and summary['units'] == 30,
             'REUSED_TARGET_EVALUATION_SUMMARY_INCOMPLETE')
    expected = {(row['fold'], int(row['seed'])) for row in rows}
    actual = {(row['unit']['fold'], int(row['unit']['seed'])) for row in summary['records']}
    _require(len(expected) == 30 and len(summary['records']) == 30 and actual == expected,
             'REUSED_TARGET_EVALUATION_ROWS_INCOMPLETE')
    for result in summary['records']:
        verify_evaluation(binding, result['unit'], 'test', lock_sha)
    return True


def run(binding_path, spec_path, initial_queue_pid=2671288, maximum_workers=8, diagnostic_device='cuda'):
    binding, spec = data.read(binding_path), data.read(spec_path)
    runtime.authenticate(binding, spec_path)
    wait_initial_queue(binding, initial_queue_pid)
    dev = spec['development_units']
    p1 = [unit for unit in dev if unit['arm'] in ('R0', 'R1', 'R2', 'R3', 'R4', 'N1', 'N2')]
    p3 = [unit for unit in dev if unit['arm'] in ('F1', 'F2', 'F3', 'F4', 'F5')]
    confirmed = spec['fixed_confirmation_units']
    _require(len(p1) == 28 and len(p3) == 20 and len(confirmed) == 30, 'REGISTERED_STUDY_MATRIX_COUNTS_CHANGED')
    run_queue(binding_path, spec_path, spec, p1, 'P1_DEVELOPMENT_TRAIN', maximum_workers=maximum_workers)
    run_queue(binding_path, spec_path, spec, p1, 'P1_DEVELOPMENT_INNER', mode='evaluate', maximum_workers=maximum_workers)
    source_gates(binding, spec, ('R1', 'R2', 'R3', 'R4', 'N1', 'N2'), 'R0', 'P1_SOURCE_GATES.json')
    run_queue(binding_path, spec_path, spec, confirmed, 'P1_FIXED_CONFIRMATION_TRAIN', maximum_workers=maximum_workers)
    seal_p2(binding, spec, p1, diagnostic_device)
    run_queue(binding_path, spec_path, spec, p3, 'P3_DEVELOPMENT_TRAIN', maximum_workers=maximum_workers)
    run_queue(binding_path, spec_path, spec, p3, 'P3_DEVELOPMENT_INNER', mode='evaluate', maximum_workers=maximum_workers)
    source_results = source_gates(binding, spec, ('F1', 'F2', 'F3', 'F4', 'F5'), 'R2', 'P3_SOURCE_GATES.json')
    candidate = lock_p3_candidate(binding, spec, source_results)
    extra = candidate['confirmation_units']
    run_queue(binding_path, spec_path, spec, extra, 'P3_SELECTED_CONFIRMATION_TRAIN', maximum_workers=maximum_workers)
    from . import reuse_r0
    rows = data.read(Path(binding['private_root']) / 'SOURCE_BINDINGS_FLOW.json')
    _state(binding, 'HISTORICAL_R0_SOURCE_CERTIFICATION', expected_models=30)
    reused = certify_reused(binding, rows, diagnostic_device)
    seal = seal_all_sources(binding, spec, spec_path, p1 + p3 + confirmed + extra, reused)
    run_queue(binding_path, spec_path, spec, confirmed + extra, 'UNIFIED_NEW_TARGET_EVALUATION',
              mode='evaluate', role='test', maximum_workers=maximum_workers)
    _state(binding, 'UNIFIED_REUSED_R0_TARGET_EVALUATION', expected_models=30)
    if not _reuse_target_complete(binding, rows, seal['lock_sha256']):
        reuse_r0.evaluate_all(binding, rows, device=diagnostic_device)
        _require(_reuse_target_complete(binding, rows, seal['lock_sha256']), 'REUSED_TARGET_EVALUATION_NOT_COMPLETE')
    data.write(Path(binding['public_root']) / 'TARGET_EVALUATION_MATRIX_COMPLETE.json',
               dict(status='DONE_WITH_EVIDENCE', new_target_units=60, reused_target_units=30, total_target_units=90,
                    source_seal_sha256=data.sha(Path(binding['public_root']) / 'ALL_SOURCE_SELECTIONS_SEALED.json'),
                    target_used_for_selection=False, lock_sha256=seal['lock_sha256']))
    _state(binding, 'FINAL_UNIFIED_ANALYSIS', target_evaluation_completed_units=90)
    module_name = __package__ + '.analysis'
    try:
        analysis = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name != module_name:
            raise
        return _state(binding, 'FINAL_UNIFIED_ANALYSIS', 'PENDING_FINAL_ANALYSIS_IMPLEMENTATION',
                      completed_new_fits=108, reused_models=30, target_evaluation_completed_units=90,
                      pending_component='analysis.run(binding,spec)', research_report_complete=False)
    _require(callable(getattr(analysis, 'run', None)), 'FINAL_ANALYSIS_RUN_ENTRY_REQUIRED')
    result = analysis.run(binding, spec)
    _require(isinstance(result, dict) and result.get('status') in ('DONE_WITH_EVIDENCE', 'PASS', 'COMPLETE'),
             'FINAL_ANALYSIS_AND_REPORTING_NOT_COMPLETE')
    return _state(binding, 'STUDY_COMPLETE', 'DONE_WITH_EVIDENCE', completed_new_fits=108, reused_models=30,
                  target_evaluation_completed_units=90, research_report_complete=True,
                  final_analysis_status=result['status'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--binding', required=True)
    parser.add_argument('--spec', required=True)
    parser.add_argument('--initial-queue-pid', type=int, default=2671288)
    parser.add_argument('--maximum-workers', type=int, default=8)
    parser.add_argument('--diagnostic-device', default='cuda')
    args = parser.parse_args()
    _require(1 <= args.maximum_workers <= 8, 'REGISTERED_GPU_WORKER_RANGE_ONE_TO_EIGHT')
    binding = data.read(args.binding)
    try:
        run(args.binding, args.spec, args.initial_queue_pid, args.maximum_workers, args.diagnostic_device)
    except BaseException as error:
        state_path = Path(binding['public_root']) / 'STUDY_STATE.json'
        prior_phase = data.read(state_path)['phase'] if state_path.exists() else 'INITIALIZATION'
        failure = dict(status='ENGINEERING_FAILURE_RETAINED', phase=prior_phase, type=type(error).__name__,
                       message=str(error), traceback=traceback.format_exc(), updated_at_UTC=_now(),
                       execution_driver_sha256=data.sha(__file__))
        digest = _canonical_sha(failure)
        data.write(Path(binding['private_root']) / 'study_failures' / (digest + '.json'), failure)
        _state(binding, prior_phase, 'ENGINEERING_FAILURE_RETAINED', exception_type=type(error).__name__,
               private_failure_sha256=digest, resume_same_registered_units=True)
        raise


if __name__ == '__main__':
    main()

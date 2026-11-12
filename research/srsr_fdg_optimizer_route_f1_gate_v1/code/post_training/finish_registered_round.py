"""Finish the registered source study, conditional controls and sealed evaluation.

This post-lock driver introduces no model or target-dependent choice. It waits
for all primary workers, verifies the pre-diagnostic driver registration, runs
the source mechanism analysis, and executes only triggered generic controls.
Original source diagnostic outputs remain unchanged.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time
import traceback


STAGE = 'srsr_fdg_optimizer_route_f1_gate_v1'
MODULE = 'scripts.srsr_fdg_optimizer_gate_v1'
MU_VALUES = (0.01, 0.1, 1.0)
DRIVERS = ('finish_registered_round.py', 'source_mechanism_runner.py', 'evaluate_completed.py')
SOURCE_OUTPUTS = ('SOURCE_MECHANISM_GATE_RECORDS.json', 'SOURCE_PSEUDO_UNSEEN_ASSOCIATION.json',
                  'F1_SOURCE_PRE_GENERIC_GATE.json', 'GENERIC_TRIGGER.json',
                  'SOURCE_MECHANISM_SOURCE_RISKS.csv', 'SOURCE_MECHANISM_ASSOCIATION_RECORDS.csv')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(part)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.incoming')
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def immutable_json(path, value):
    if Path(path).exists():
        previous = read(path)
        require(all(previous.get(key) == nested for key, nested in value.items()),
                'PREVIOUS_REGISTERED_SOURCE_ARTIFACT_CHANGED_' + Path(path).name)
        return previous
    result = dict(value, created_utc=utc())
    write(path, result)
    return result


def primary_ready(c):
    controller_path = c.PRIVATE / 'CONTROLLER.json'
    choices_path = c.PUBLIC / 'PRIMARY_SOURCE_CHOICES.json'
    if not controller_path.exists():
        return False
    controller = c.read(controller_path)
    require(controller['lock_sha256'] == c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'),
            'PRIMARY_CONTROLLER_SCIENTIFIC_LOCK_CHANGED')
    if controller['status'] == 'STOPPED_WITH_FAILURES':
        raise RuntimeError('PRIMARY_SOURCE_CONTROLLER_STOPPED_WITH_FAILURES')
    if controller['status'] != 'ALL36_PRIMARY_SOURCE_REFITS_COMPLETE' or not choices_path.exists():
        return False
    choices = c.read(choices_path)
    require(choices['status'] == 'ALL36_PRIMARY_REFITS_COMPLETE_WITH_SOURCE_CANDIDATE_ACCOUNTING'
            and choices['target_used_for_selection'] is False
            and choices['lock_sha256'] == controller['lock_sha256'], 'COMPLETE_PRIMARY_SOURCE_CHOICES_REQUIRED')
    require(len(choices['formal_units']) == len(choices['source_pairs']) == 36,
            'EXACT36_SOURCE_REFITS_AND_PAIRS_REQUIRED')
    require(controller.get('active_workers') == 0
            and all(item.get('exit_code') is not None for item in controller['attempts']),
            'ALL_PRIMARY_WORKER_EXITS_MUST_BE_RECORDED')
    return True


def verify_driver_registration(c, directory):
    path = c.REPORT / 'POST_TRAINING_DRIVER_SPEC.json'
    spec = c.read(path)
    require(spec['status'] == 'REGISTERED_BEFORE_SOURCE_DIAGNOSTICS'
            and spec['target_used_for_design'] is False, 'PRE_SOURCE_DRIVER_REGISTRATION_REQUIRED')
    for name in DRIVERS:
        require(spec['drivers'][name]['sha256'] == sha(directory / name),
                'REGISTERED_POST_LOCK_DRIVER_SHA_CHANGED_' + name)
    return path, spec


def source_diagnostics_ready(c):
    path = c.PUBLIC / 'SOURCE_ROUTE_DIAGNOSTICS.json'
    if not path.exists():
        return False
    receipt = c.read(path)
    require(receipt['status'] == 'COMPLETE_SOURCE_MECHANISM_ANALYSIS_BEFORE_TARGET'
            and receipt['contexts'] == 12 and receipt['target_data_reads'] == 0
            and receipt['identity']['scientific_lock_sha256'] == c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'),
            'COMPLETE_SOURCE_ONLY_MECHANISM_RECEIPT_REQUIRED')
    require(set(receipt['public_source_analysis_sha256']) == set(SOURCE_OUTPUTS),
            'EXACT_REGISTERED_SOURCE_DIAGNOSTIC_OUTPUT_SET_REQUIRED')
    for name, expected in receipt['public_source_analysis_sha256'].items():
        require(c.sha(c.PUBLIC / name) == expected, 'ORIGINAL_SOURCE_DIAGNOSTIC_OUTPUT_CHANGED_' + name)
    return True


def eligible_folds(trigger, folds):
    require(trigger.get('target_data_reads') == 0, 'SOURCE_ONLY_GENERIC_TRIGGER_REQUIRED')
    if not trigger['trigger']:
        return []
    require(trigger['status'] == 'RUN_PREDECLARED_SOURCE_GENERIC_CONTROLS'
            and trigger['convergence_unresolved'] is False, 'GENERIC_TRIGGER_CONTRADICTS_CONVERGENCE_GATE')
    eligible = trigger['joint_source_contexts_repeated_across_seeds']
    require(len(eligible) == len(set(eligible)) and set(eligible).issubset(folds)
            and len(eligible) >= trigger['minimum_repeated_contexts'], 'REGISTERED_REPEATED_GENERIC_FOLDS_REQUIRED')
    return sorted(eligible)


def generic_row(fold, arm, lr, *, seed=2024, phase='generic_proxy', mu=0.0):
    return dict(fold=fold, arm=arm, architecture='SR-111', lr=lr, seed=seed,
                phase=phase, server_lr=0.0, mu=mu)


def initial_generic_rows(eligible, choices, seeds):
    rows = []
    for fold in eligible:
        lr = choices[fold]['common_sgd_lr']
        rows.extend(generic_row(fold, 'FEDPROX', lr, phase='generic_tune', mu=mu) for mu in MU_VALUES)
        rows.extend(generic_row(fold, 'SCAFFOLD', lr, seed=seed) for seed in seeds)
    return rows


def complete_receipt(c, row):
    path = c.fit_path(row)
    if not path.exists():
        return None
    receipt = c.read(path)
    require(receipt['status'] == 'COMPLETE' and all(receipt[key] == value for key, value in row.items())
            and receipt['lock_sha256'] == c.sha(c.REPORT / 'EXPERIMENT_LOCK.json')
            and receipt['training_context'] == 'proxy' and receipt['target_labels_read'] == 0,
            'REGISTERED_GENERIC_SOURCE_RECEIPT_REQUIRED')
    require(math.isfinite(receipt['selected_source_score']), 'FINITE_GENERIC_SOURCE_SELECTION_SCORE_REQUIRED')
    directory = c.PRIVATE / 'fits' / receipt['unit']
    require(c.sha(directory / 'selected.pt') == receipt['selected_sha256'],
            'GENERIC_SELECTED_WEIGHT_SHA_CHANGED')
    return receipt


def generic_plan(c, eligible, choices):
    initial = initial_generic_rows(eligible, choices, c.SEEDS)
    rows = list(initial)
    selected_mu = {}
    for fold in eligible:
        candidates = [row for row in initial if row['fold'] == fold and row['arm'] == 'FEDPROX']
        receipts = [complete_receipt(c, row) for row in candidates]
        if any(value is None for value in receipts):
            continue
        selected = min(zip(receipts, candidates), key=lambda pair: (pair[0]['selected_source_score'], pair[1]['mu']))[1]
        selected_mu[fold] = selected['mu']
        rows.append(generic_row(fold, 'FEDPROX', choices[fold]['common_sgd_lr'],
                                seed=3407, mu=selected['mu']))
    require(len(rows) <= 18, 'AT_MOST18_REGISTERED_GENERIC_MODELS')
    return rows, selected_mu


def run_generic_controls(c, eligible, choices, gpus, slots_per_gpu, update_status, *, poll_seconds=15):
    path = c.PRIVATE / 'GENERIC_CONTROLLER.json'
    lock_sha = c.sha(c.REPORT / 'EXPERIMENT_LOCK.json')
    identity = dict(lock_sha256=lock_sha, eligible_folds=list(eligible),
                    primary_choices_sha256=c.sha(c.PUBLIC / 'PRIMARY_SOURCE_CHOICES.json'))
    state = c.read(path) if path.exists() else dict(status='RUNNING', identity=identity, attempts=[])
    require(state['identity'] == identity, 'GENERIC_CONTROLLER_IDENTITY_CHANGED')
    require(all(item.get('exit_code') is not None for item in state['attempts']),
            'GENERIC_RECOVERY_REQUIRES_VERIFIED_PRIOR_WORKER_EXIT_RECORDS')
    require(all(item['exit_code'] == 0 for item in state['attempts']),
            'GENERIC_PRIOR_WORKER_FAILURE_REQUIRES_ENGINEERING_RECOVERY')
    logs = c.PRIVATE / 'generic_logs'
    logs.mkdir(parents=True, exist_ok=True)
    slots = [(gpu, lane) for gpu in gpus for lane in range(slots_per_gpu)]
    active = {}
    while True:
        for slot, worker in list(active.items()):
            code = worker['process'].poll()
            if code is None:
                continue
            worker['stream'].close()
            attempt = state['attempts'][worker['attempt']]
            attempt.update(exit_code=code, completed_utc=utc(), completed_unix=time.time())
            del active[slot]
        failures = [item for item in state['attempts'] if item.get('exit_code') not in (None, 0)]
        if failures:
            state.update(status='STOPPED_WITH_FAILURES', active_workers=len(active), updated_utc=utc())
            c.write(path, state)
            # Existing authorized workers finish and are recorded before exiting.
            if active:
                time.sleep(poll_seconds)
                continue
            raise RuntimeError('REGISTERED_GENERIC_SOURCE_WORKER_FAILED')
        rows, selected_mu = generic_plan(c, eligible, choices)
        attempted = {item['unit'] for item in state['attempts']}
        pending = [row for row in rows if c.unit_name(row) not in attempted and complete_receipt(c, row) is None]
        pending.sort(key=lambda row: (row['fold'], row['phase'], row['arm'], row['seed'], row['mu']))
        for slot in slots:
            if slot in active or not pending:
                continue
            row = pending.pop(0)
            unit = c.unit_name(row)
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=str(slot[0]), OMP_NUM_THREADS='2',
                       MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
            stream = (logs / (unit + '.log')).open('ab')
            process = subprocess.Popen([sys.executable, '-u', '-m', MODULE + '.train',
                                        '--row-json', json.dumps(row, sort_keys=True)],
                                       cwd=c.ROOT, env=env, stdin=subprocess.DEVNULL,
                                       stdout=stream, stderr=subprocess.STDOUT)
            index = len(state['attempts'])
            state['attempts'].append(dict(unit=unit, row=row, gpu=slot[0], lane=slot[1], pid=process.pid,
                                          started_utc=utc(), started_unix=time.time(), exit_code=None))
            active[slot] = dict(process=process, stream=stream, attempt=index)
        complete = [complete_receipt(c, row) for row in rows]
        count = sum(value is not None for value in complete)
        state.update(selected_mu=selected_mu, active_workers=len(active), completed_models=count,
                     registered_rows=rows, updated_utc=utc())
        c.write(path, state)
        update_status('RUNNING_SOURCE_GENERIC_CONTROLS', generic_completed=count,
                      generic_active_workers=len(active), generic_selected_mu=selected_mu)
        if not active and not pending:
            require(len(rows) == 6 * len(eligible) and count == len(rows), 'COMPLETE_TRIGGERED_GENERIC_MATRIX_REQUIRED')
            state['status'] = 'ALL_TRIGGERED_GENERIC_SOURCE_MODELS_COMPLETE'
            c.write(path, state)
            return rows, selected_mu, [value for value in complete if value is not None]
        time.sleep(poll_seconds)


def final_gate_records(pre, association, generic_receipts, selected_mu, diagnostic_module):
    records = copy.deepcopy(pre['records'])
    lookup = {(item['fold'], item['seed'], item['arm'], item['mu']): item for item in generic_receipts}
    for record in records:
        fold, seed = record['fold'], record['seed']
        for arm, field in (('FEDPROX', 'fedprox_residual_gap_mape_pp'), ('SCAFFOLD', 'scaffold_residual_gap_mape_pp')):
            mu = selected_mu.get(fold) if arm == 'FEDPROX' else 0.0
            receipt = lookup.get((fold, seed, arm, mu))
            record[field] = (None if receipt is None else receipt['selected_source_score'] - record['strong_central_source_MAPE'])
        record['matched_generic_controls_available'] = all(record[field] is not None for field in
            ('fedprox_residual_gap_mape_pp', 'scaffold_residual_gap_mape_pp'))
        if record['matched_generic_controls_available']:
            record['best_generic_residual_gap_mape_pp'] = min(record['fedprox_residual_gap_mape_pp'],
                                                             record['scaffold_residual_gap_mape_pp'])
    defined = [record for record in records if record['selection_excess_cosine'] is not None
               and record['selection_batch_SD'] is not None]
    gate = diagnostic_module.f1_gate(defined, association)
    unresolved = any(row['convergence_unresolved'] for row in pre['convergence'])
    passed = gate['passed'] and not unresolved and len(defined) == len(records)
    gate.update(status='F1_SOURCE_GATE_MET' if passed else 'F1_SOURCE_GATE_NOT_MET',
                passed=passed, convergence_unresolved=unresolved,
                undefined_alignment_contexts=len(records) - len(defined),
                F1_admission=passed, new_selective_aggregation_models_started=0,
                target_data_reads=0, new_algorithm_training_authorized_by_this_driver=False)
    return records, gate


def seal_source(c, generic_receipts):
    choices = c.read(c.PUBLIC / 'PRIMARY_SOURCE_CHOICES.json')
    require(len(choices['formal_units']) == 36, 'ALL36_FORMAL_RECEIPTS_REQUIRED_FOR_SOURCE_SEAL')
    for name, expected in choices['formal_units'].items():
        require(c.sha(c.PUBLIC / 'fits' / (name + '.json')) == expected, 'PRIMARY_FORMAL_RECEIPT_CHANGED')
    names = list(SOURCE_OUTPUTS) + ['PRIMARY_SOURCE_CHOICES.json', 'SOURCE_MECHANISM_REGISTRATION.json',
        'SOURCE_ROUTE_DIAGNOSTICS.json', 'POST_TRAINING_DRIVER_AUTHENTICATION.json',
        'GENERIC_CONTROL_SUMMARY.json', 'SOURCE_MECHANISM_GATE_RECORDS_POST_GENERIC.json', 'F1_FINAL_SOURCE_GATE.json']
    names.extend('proxies/' + receipt['unit'] + '.json' for receipt in generic_receipts)
    for name in names:
        parsed = PurePosixPath(name)
        require(not parsed.is_absolute() and '..' not in parsed.parts, 'SAFE_PUBLIC_SOURCE_ANALYSIS_PATH_REQUIRED')
    proof = dict(status='ALL36_FORMAL_AND_REQUIRED_SOURCE_ANALYSES_SEALED',
                 lock_sha256=c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'), formal_receipts=choices['formal_units'],
                 source_analysis_files={name: c.sha(c.PUBLIC / name) for name in sorted(set(names))},
                 generic_models=len(generic_receipts), target_used_for_selection=False, target_data_reads_before_seal=0)
    return immutable_json(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json', proof)


def execute(root, gpus, slots_per_gpu=4, poll_seconds=30):
    root = Path(root).resolve()
    private = root / '.cache' / STAGE
    path = private / 'FINISH_STATUS.json'
    state = read(path) if path.exists() else dict(events=[], subprocess_attempts=[], helper_sha256=sha(__file__))
    require(state['helper_sha256'] == sha(__file__), 'REGISTERED_FINISH_HELPER_IDENTITY_CHANGED')

    def update_status(status, **fields):
        if state.get('status') != status:
            state['events'].append(dict(status=status, utc=utc()))
        state.update(status=status, updated_utc=utc(), **fields)
        write(path, state)

    update_status('WAITING_SOURCE')
    try:
        sys.path.insert(0, str(root))
        c = importlib.import_module(MODULE + '.common')
        require(c.ROOT.resolve() == root and c.STAGE == STAGE, 'EXPLICIT_REGISTERED_PROJECT_ROOT_REQUIRED')
        locking = importlib.import_module('scripts.common_flow_state_encoder_factorial.common')
        with locking.process_lock(private / 'registered_finisher.lock'):
            c.verify_lock()
            while not primary_ready(c):
                time.sleep(poll_seconds)
            directory = Path(__file__).resolve().parent
            require(sha(__file__) == state['helper_sha256'], 'RUNNING_FINISHER_CODE_CHANGED_DURING_WAIT')
            registration_path, registration = verify_driver_registration(c, directory)
            immutable_json(c.PUBLIC / 'POST_TRAINING_DRIVER_AUTHENTICATION.json', dict(
                status='POST_LOCK_DRIVERS_AUTHENTICATED_BEFORE_SOURCE_DIAGNOSTICS',
                registration_sha256=c.sha(registration_path), drivers=registration['drivers'],
                lock_sha256=c.sha(c.REPORT / 'EXPERIMENT_LOCK.json'), target_used_for_design=False))
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=str(gpus[0]), OMP_NUM_THREADS='2',
                       MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')

            def run_driver(name, status, extra=()):
                update_status(status)
                verify_driver_registration(c, directory)
                logs = private / 'finish_logs'
                logs.mkdir(parents=True, exist_ok=True)
                attempt = dict(driver=name, started_utc=utc(), started_unix=time.time(), exit_code=None)
                state['subprocess_attempts'].append(attempt)
                write(path, state)
                with (logs / (name + '.log')).open('ab') as stream:
                    process = subprocess.Popen([sys.executable, '-u', str(directory / name),
                                                '--root', str(root), '--device', 'cuda', *extra],
                                               cwd=root, env=env, stdin=subprocess.DEVNULL,
                                               stdout=stream, stderr=subprocess.STDOUT)
                    attempt['pid'] = process.pid
                    write(path, state)
                    attempt['exit_code'] = process.wait()
                attempt.update(completed_utc=utc(), completed_unix=time.time())
                write(path, state)
                require(attempt['exit_code'] == 0, 'REGISTERED_POST_LOCK_DRIVER_FAILED_' + name)

            if not source_diagnostics_ready(c):
                require(not (c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json').exists(),
                        'SOURCE_DIAGNOSTICS_MUST_PRECEDE_FIRST_SOURCE_SEAL')
                run_driver('source_mechanism_runner.py', 'RUNNING_SOURCE_MECHANISM_DIAGNOSTICS')
                require(source_diagnostics_ready(c), 'SOURCE_DIAGNOSTICS_DID_NOT_COMPLETE')
            trigger = c.read(c.PUBLIC / 'GENERIC_TRIGGER.json')
            eligible = eligible_folds(trigger, c.FOLDS)
            choices = c.read(c.PUBLIC / 'PRIMARY_SOURCE_CHOICES.json')
            if eligible:
                rows, selected_mu, receipts = run_generic_controls(c, eligible, choices['choices'], gpus,
                    slots_per_gpu, update_status, poll_seconds=min(poll_seconds, 30))
            else:
                rows, selected_mu, receipts = [], {}, []
            summary = dict(status='TRIGGERED_SOURCE_GENERIC_CONTROLS_COMPLETE' if eligible else 'SOURCE_GENERIC_CONTROLS_NOT_TRIGGERED',
                eligible_folds=eligible, selected_mu_seed2024=selected_mu, registered_models=len(rows),
                completed_models=len(receipts), maximum_models=18, target_evaluations=0,
                new_selective_aggregation_models=0, trigger_sha256=c.sha(c.PUBLIC / 'GENERIC_TRIGGER.json'),
                receipts={receipt['unit']: c.sha(c.fit_path(row)) for row, receipt in
                          ((row, complete_receipt(c, row)) for row in rows)},
                generic_optimizer_updates=sum(receipt['optimizer_updates'] for receipt in receipts),
                generic_gradient_batches=sum(receipt['gradient_equivalents'] for receipt in receipts),
                generic_sample_presentations=sum(receipt['sample_presentations'] for receipt in receipts),
                source_only=True, target_data_reads=0)
            immutable_json(c.PUBLIC / 'GENERIC_CONTROL_SUMMARY.json', summary)
            diagnostics = importlib.import_module(MODULE + '.diagnostics')
            pre = c.read(c.PUBLIC / 'SOURCE_MECHANISM_GATE_RECORDS.json')
            association = c.read(c.PUBLIC / 'SOURCE_PSEUDO_UNSEEN_ASSOCIATION.json')['association']
            records, final_gate = final_gate_records(pre, association, receipts, selected_mu, diagnostics)
            original_sha = c.sha(c.PUBLIC / 'SOURCE_MECHANISM_GATE_RECORDS.json')
            immutable_json(c.PUBLIC / 'SOURCE_MECHANISM_GATE_RECORDS_POST_GENERIC.json', dict(
                status='SOURCE_GATE_RECORDS_AFTER_REGISTERED_GENERIC_DECISION', records=records,
                original_pre_generic_records_sha256=original_sha,
                generic_summary_sha256=c.sha(c.PUBLIC / 'GENERIC_CONTROL_SUMMARY.json'),
                convergence=pre['convergence'], source_only=True, target_data_reads=0))
            immutable_json(c.PUBLIC / 'F1_FINAL_SOURCE_GATE.json', dict(final_gate,
                original_pre_generic_records_sha256=original_sha,
                post_generic_records_sha256=c.sha(c.PUBLIC / 'SOURCE_MECHANISM_GATE_RECORDS_POST_GENERIC.json')))
            update_status('SEALING_ALL_SOURCE_EVIDENCE', generic_completed=len(receipts), F1_admission=final_gate['passed'])
            require(primary_ready(c) and source_diagnostics_ready(c), 'SOURCE_IDENTITIES_CHANGED_BEFORE_SEAL')
            seal_source(c, receipts)
            c.verify_source_seal()
            eval_registration = c.PUBLIC / 'EVALUATION_POST_LOCK_SPEC.json'
            immutable_json(eval_registration, dict(analysis_code_sha256=c.sha(directory / 'evaluate_completed.py'),
                source_seal_sha256=c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json'),
                tracks=['proxy_round_primary', 'seen_validation_secondary'], target_used_for_selection=False,
                bootstrap_replicates=10000, bootstrap_seed=20261113,
                driver_registration_sha256=c.sha(registration_path)))
            final_path = c.PUBLIC / 'FINAL_RESULTS.json'
            if not final_path.exists():
                run_driver('evaluate_completed.py', 'RUNNING_SEALED_SOURCE_AND_TARGET_EVALUATION',
                           ('--registration', str(eval_registration)))
            final = c.read(final_path)
            require(final['status'] == 'COMPLETE_36_FORMAL_MODELS_BOTH_SOURCE_SELECTED_TRACKS'
                    and final['source_replays'] == final['target_evaluations'] == 72
                    and final['analysis_code_sha256'] == c.sha(directory / 'evaluate_completed.py')
                    and final['source_seal_sha256'] == c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json')
                    and final['target_used_for_selection'] is False,
                    'ALL72_REGISTERED_SOURCE_AND_TARGET_TRACK_EVALUATIONS_REQUIRED')
            update_status('COMPLETE_REGISTERED_SOURCE_AND_TARGET_EVALUATION', formal_models=36,
                          source_replays=72, target_evaluations=72, generic_completed=len(receipts),
                          F1_admission=final_gate['passed'], final_results_sha256=c.sha(final_path))
            return state
    except BaseException as error:
        state['failure'] = dict(type=type(error).__name__, message=str(error), utc=utc())
        private.mkdir(parents=True, exist_ok=True)
        with (private / 'FINISH_FAILURES.log').open('a', encoding='utf-8') as stream:
            stream.write(utc() + '\n' + traceback.format_exc() + '\n')
        update_status('BLOCKED', failure=state['failure'])
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--gpus', type=int, nargs='+', required=True)
    parser.add_argument('--slots-per-gpu', type=int, choices=range(1, 7), default=4)
    parser.add_argument('--poll-seconds', type=int, default=30)
    args = parser.parse_args()
    require(args.poll_seconds in range(1, 61) and len(args.gpus) == len(set(args.gpus))
            and all(value >= 0 for value in args.gpus), 'VALID_EXPLICIT_GPUS_AND_BOUNDED_POLL_REQUIRED')
    result = execute(args.root, args.gpus, args.slots_per_gpu, args.poll_seconds)
    print(json.dumps({key: value for key, value in result.items() if key not in ('events', 'subprocess_attempts')}))

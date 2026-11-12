"""Finite source-only tuning, paired refits, and append-only worker accounting."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

from . import common as c

SGD_LRS = (.003, .01)
ADAM_LRS = (.0001, .0003)
SERVER_LRS = (.01, .1)


def row(fold, arm, architecture, lr, *, seed=2024, phase='tune', server_lr=0., mu=0., **extra):
    return dict(fold=fold, arm=arm, architecture=architecture, lr=lr, seed=seed,
                phase=phase, server_lr=server_lr, mu=mu, **extra)


def initial_tuners(fold):
    result = [row(fold, arm, architecture, lr) for architecture in ('SR-000', 'SR-111')
              for arm in ('CENT_SGD', 'FEDAVG') for lr in SGD_LRS]
    result.extend(row(fold, 'CENT_ADAM0', 'SR-111', lr) for lr in ADAM_LRS)
    return result


def read_complete(item):
    path = c.fit_path(item)
    if not path.exists():
        return None
    value = c.read(path)
    assert value['status'] == 'COMPLETE' and all(value[key] == nested for key, nested in item.items())
    assert value['lock_sha256'] == c.sha(c.REPORT / 'EXPERIMENT_LOCK.json')
    return value


def best_candidate(items):
    eligible = [(read_complete(item)['selected_source_score'], item['lr'], item.get('server_lr', 0.), item)
                for item in items if read_complete(item) is not None]
    return min(eligible, key=lambda value: value[:3])[-1] if eligible else None


def source_plan(choices, done_or_failed):
    pending, source_pairs = [], []
    for fold in c.FOLDS:
        initial = initial_tuners(fold)
        pending.extend(item for item in initial if not done_or_failed(item))
        if not all(done_or_failed(item) for item in initial):
            continue
        candidates = []
        for lr in SGD_LRS:
            group = [item for item in initial if item['arm'] in ('CENT_SGD', 'FEDAVG') and item['lr'] == lr]
            if all(read_complete(item) is not None for item in group):
                candidates.append((sum(read_complete(item)['selected_source_score'] for item in group) / 4., lr))
        if not candidates:
            choices[fold] = dict(status='BLOCKED_ALL_COMMON_SGD_LR_QUARTETS_FAILED')
            continue
        _, lr = min(candidates)
        adam = best_candidate([item for item in initial if item['arm'] == 'CENT_ADAM0'])
        if adam is None:
            choices[fold] = dict(status='BLOCKED_ALL_CENTRAL_ADAM_CANDIDATES_FAILED')
            continue
        fedadam = [row(fold, 'FEDADAM', 'SR-111', lr, server_lr=value) for value in SERVER_LRS]
        pending.extend(item for item in fedadam if not done_or_failed(item))
        if not all(done_or_failed(item) for item in fedadam):
            continue
        selected_fedadam = best_candidate(fedadam)
        if selected_fedadam is None:
            choices[fold] = dict(status='BLOCKED_ALL_FEDADAM_CANDIDATES_FAILED')
            continue
        selected = []
        for arm, architecture in c.MAIN_CELLS:
            if arm == 'CENT_ADAM0':
                selected.append(adam)
            elif arm == 'FEDADAM':
                selected.append(selected_fedadam)
            else:
                selected.append(row(fold, arm, architecture, lr))
        choices[fold] = dict(status='SOURCE_ONLY_HYPERPARAMETERS_SELECTED', common_sgd_lr=lr,
                             adam_lr=adam['lr'], server_lr=selected_fedadam['server_lr'],
                             selection_seed=2024, source_hyperparameter_rows=selected)
        for original in selected:
            for seed in c.SEEDS:
                proxy = original if seed == 2024 else dict(original, phase='confirm_proxy', seed=seed)
                if not done_or_failed(proxy):
                    pending.append(proxy)
                    continue
                receipt = read_complete(proxy)
                if receipt is None:
                    continue
                formal = dict(proxy, phase='formal', selected_round=receipt['best_round'],
                              source_proxy_receipt_sha256=c.sha(c.fit_path(proxy)),
                              source_proxy_unit=c.unit_name(proxy))
                source_pairs.append((proxy, formal))
                if not done_or_failed(formal):
                    pending.append(formal)
    unique = {c.unit_name(item): item for item in pending}
    return list(unique.values()), source_pairs


def schedule(gpus, slots_per_gpu=4):
    lock_sha = c.verify_lock()
    path = c.PRIVATE / 'CONTROLLER.json'
    state = c.read(path) if path.exists() else dict(status='RUNNING', attempts=[], choices={}, lock_sha256=lock_sha)
    assert state['lock_sha256'] == lock_sha
    # An existing live controller owns its workers. Recovery requires verified exits.
    unfinished = [item for item in state['attempts'] if item.get('exit_code') is None]
    assert not unfinished, 'VERIFY_AND_RECORD_PRIOR_WORKER_EXITS_BEFORE_CONTROLLER_RECOVERY'
    active = {}
    slots = [(gpu, lane) for gpu in gpus for lane in range(slots_per_gpu)]
    logs = c.PRIVATE / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    while True:
        for slot, worker in list(active.items()):
            code = worker['process'].poll()
            if code is None:
                continue
            worker['stream'].close()
            state['attempts'][worker['attempt']].update(exit_code=code, completed_unix=time.time())
            del active[slot]

        def done_or_failed(item):
            name = c.unit_name(item)
            return c.fit_path(item).exists() or any(attempt['unit'] == name and attempt['exit_code'] is not None
                                                   for attempt in state['attempts'])

        pending, pairs = source_plan(state['choices'], done_or_failed)
        attempted = {attempt['unit'] for attempt in state['attempts']}
        pending = [item for item in pending if c.unit_name(item) not in attempted]
        pending.sort(key=lambda item: (item['phase'] == 'formal', item['architecture'], item['arm'],
                                       item['lr'], item['fold'], item['seed']))
        for slot in slots:
            if slot in active or not pending:
                continue
            item = pending.pop(0)
            name = c.unit_name(item)
            environment = os.environ.copy()
            environment['CUDA_VISIBLE_DEVICES'] = str(slot[0])
            environment.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
            command = [sys.executable, '-u', '-m', 'scripts.srsr_fdg_optimizer_gate_v1.train',
                       '--row-json', json.dumps(item, sort_keys=True)]
            stream = (logs / (name + '.log')).open('ab')
            process = subprocess.Popen(command, cwd=c.ROOT, env=environment, stdin=subprocess.DEVNULL,
                                       stdout=stream, stderr=subprocess.STDOUT)
            attempt = len(state['attempts'])
            state['attempts'].append(dict(unit=name, row=item, gpu=slot[0], lane=slot[1], pid=process.pid,
                                          started_unix=time.time(), exit_code=None))
            active[slot] = dict(process=process, row=item, stream=stream, attempt=attempt)
        formal = [read_complete(item) for _, item in pairs if read_complete(item) is not None]
        state.update(completed_formal=len(formal), visible_source_proxies=len(list((c.PUBLIC / 'proxies').glob('*.json'))),
                     active_workers=len(active), updated_unix=time.time())
        c.write(path, state)
        if not active and not pending:
            state['status'] = 'ALL36_PRIMARY_SOURCE_REFITS_COMPLETE' if len(formal) == 36 else 'STOPPED_WITH_FAILURES'
            c.write(path, state)
            if len(formal) == 36:
                c.write(c.PUBLIC / 'PRIMARY_SOURCE_CHOICES.json', dict(
                    status='ALL36_PRIMARY_REFITS_COMPLETE_WITH_SOURCE_CANDIDATE_ACCOUNTING', choices=state['choices'],
                    formal_units={item['unit']: c.sha(c.PUBLIC / 'fits' / (item['unit'] + '.json')) for item in formal},
                    source_pairs=[dict(proxy=c.unit_name(proxy), formal=c.unit_name(item)) for proxy, item in pairs],
                    lock_sha256=lock_sha, target_used_for_selection=False))
            print(json.dumps(dict(status=state['status'], formal=len(formal))), flush=True)
            return state
        time.sleep(15)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', type=int, nargs='+', required=True)
    parser.add_argument('--slots-per-gpu', type=int, default=4, choices=range(1, 7))
    args = parser.parse_args()
    schedule(args.gpus, args.slots_per_gpu)

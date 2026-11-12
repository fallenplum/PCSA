"""Bounded source-only pilot selection followed by all registered formal fits."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

from . import common as c

LEARNING_RATES = (.001, .003, .01)
PROXIMAL_COEFFICIENTS = (.01, .1, 1.)


def unit(phase, arm, fold, lr, mu=0.):
    name = f'{phase}__{arm}__{fold}__seed2024__lr{lr:g}__mu{mu:g}'
    return dict(name=name, phase=phase, arm=arm, fold=fold, lr=lr, mu=mu)


def receipt_path(row):
    return c.PUBLIC / ('pilots' if row['phase'] == 'pilot' else 'fits') / (row['name'] + '.json')


def schedule(gpus, slots_per_gpu=2):
    c.verify_lock()
    slots = [(gpu, lane) for gpu in gpus for lane in range(slots_per_gpu)]
    state_path = c.PRIVATE / 'CONTROLLER.json'
    state = c.read(state_path) if state_path.exists() else dict(attempts=[], choices={}, status='RUNNING')
    active = {}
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
        pending = []
        for fold in c.FOLDS:
            lr_pilots = [unit('pilot', arm, fold, lr) for lr in LEARNING_RATES
                         for arm in ('CENTRAL', 'FEDAVG')]
            attempts = {r['name'] for r in state['attempts']}
            ready = all(receipt_path(row).exists() or row['name'] in attempts
                        and not any(w['row']['name'] == row['name'] for w in active.values())
                        for row in lr_pilots)
            if not ready:
                pending.extend(row for row in lr_pilots if not receipt_path(row).exists()
                               and row['name'] not in attempts)
                continue
            choice = state['choices'].setdefault(fold, {})
            if 'learning_rate' not in choice:
                eligible = []
                for lr in LEARNING_RATES:
                    paths = [receipt_path(unit('pilot', arm, fold, lr)) for arm in ('CENTRAL', 'FEDAVG')]
                    if all(path.exists() for path in paths):
                        values = [c.read(path)['selected_source_point_MAPE'] for path in paths]
                        eligible.append((sum(values) / 2., lr))
                if not eligible:
                    choice['blocked'] = 'ALL_SOURCE_ONLY_LEARNING_RATE_PAIRS_FAILED'
                    continue
                score, lr = min(eligible)
                choice.update(learning_rate=lr, paired_source_pilot_score=score)
                c.write(state_path, state)
            lr = choice['learning_rate']
            mu_pilots = [unit('pilot', 'FEDPROX', fold, lr, mu) for mu in PROXIMAL_COEFFICIENTS]
            mu_ready = all(receipt_path(row).exists() or row['name'] in attempts
                           and not any(w['row']['name'] == row['name'] for w in active.values())
                           for row in mu_pilots)
            if not mu_ready:
                pending.extend(row for row in mu_pilots if not receipt_path(row).exists()
                               and row['name'] not in attempts)
                continue
            if 'proximal_mu' not in choice:
                eligible = [(c.read(receipt_path(row))['selected_source_point_MAPE'], row['mu'])
                            for row in mu_pilots if receipt_path(row).exists()]
                if not eligible:
                    choice['blocked'] = 'ALL_SOURCE_ONLY_PROXIMAL_PILOTS_FAILED'
                    continue
                score, mu = min(eligible)
                choice.update(proximal_mu=mu, proximal_source_pilot_score=score)
            formal = [unit('formal', arm, fold, lr, choice['proximal_mu'] if arm == 'FEDPROX' else 0.)
                      for arm in c.ARMS]
            pending.extend(row for row in formal if not receipt_path(row).exists() and row['name'] not in attempts)
        c.write(state_path, state)
        for slot in slots:
            if slot in active or not pending:
                continue
            row = pending.pop(0)
            environment = os.environ.copy()
            environment['CUDA_VISIBLE_DEVICES'] = str(slot[0])
            command = [sys.executable, '-u', '-m', 'scripts.srsr_fdg_f0_v1.train',
                       '--phase', row['phase'], '--arm', row['arm'], '--fold', row['fold'],
                       '--lr', str(row['lr']), '--mu', str(row['mu'])]
            log = logs / (row['name'] + '.log')
            stream = log.open('ab')
            process = subprocess.Popen(command, cwd=c.ROOT, env=environment,
                                       stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
            attempt = len(state['attempts'])
            state['attempts'].append(dict(**row, gpu=slot[0], slot=slot[1], pid=process.pid,
                                          started_unix=time.time(), exit_code=None))
            active[slot] = dict(process=process, row=row, stream=stream, attempt=attempt)
            c.write(state_path, state)
        if not active and not pending:
            completed = list((c.PUBLIC / 'fits').glob('*.json'))
            state['status'] = 'ALL15_FORMAL_SOURCE_FITS_COMPLETE' if len(completed) == 15 else 'STOPPED_WITH_FAILURES'
            c.write(state_path, state)
            if len(completed) == 15:
                c.write(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json', dict(
                    status='ALL15_FORMAL_SOURCE_SELECTIONS_SEALED',
                    receipts={path.stem: c.sha(path) for path in sorted(completed)},
                    target_used_for_selection=False, lock_sha256=c.sha(c.REPORT / 'EXPERIMENT_LOCK.json')))
            print(json.dumps(dict(status=state['status'], formal_fits=len(completed))), flush=True)
            return state
        time.sleep(15)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', nargs='+', type=int, required=True)
    parser.add_argument('--slots-per-gpu', type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    schedule(args.gpus, args.slots_per_gpu)

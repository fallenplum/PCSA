"""Bounded per-GPU jobs, source replay gate, then target evaluation."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import psutil
from . import common as c


def gpu_rows():
    text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu',
                                    '--format=csv,noheader,nounits'], text=True)
    return [dict(zip(('index', 'free', 'util'), map(int, line.split(',')))) for line in text.strip().splitlines()]


def running_process(entry):
    try:
        process = psutil.Process(entry['pid'])
        return process.is_running() and abs(process.create_time() - entry['birth']) < 0.01 and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def expected_receipt(unit, phase):
    folder = 'source_replay_receipts' if phase == 'source' else 'evaluation_receipts'
    return c.PUBLIC / folder / (unit['name'] + '.json')


def run_phase(phase, gpus, workers, per_gpu):
    path = c.PRIVATE / ('CONTROLLER_' + phase.upper() + '.json')
    old = c.read(path) if path.exists() else {}
    active = {row['name']: row for row in old.get('active', []) if running_process(row)}
    failed = dict(old.get('failed', {}))
    events = old.get('events', [])
    own = {}
    while True:
        for name, entry in list(active.items()):
            if running_process(entry):
                continue
            process = own.pop(name, None)
            code = process.wait() if process is not None else None
            del active[name]
            unit = next(row for row in c.units() if row['name'] == name)
            if not expected_receipt(unit, phase).exists():
                failed[name] = dict(returncode=code, unix=time.time(), phase=phase)
            events.append(dict(event='FINISH', name=name, returncode=code, unix=time.time()))
        pending = [row for row in c.units() if not expected_receipt(row, phase).exists()
                   and row['name'] not in active and row['name'] not in failed]
        if not pending and not active:
            break
        for gpu in sorted(gpu_rows(), key=lambda row: (row['util'], -row['free'])):
            if gpu['index'] not in gpus or gpu['free'] < 5000:
                continue
            if sum(row['gpu'] == gpu['index'] for row in active.values()) >= per_gpu or len(active) >= workers:
                continue
            if psutil.virtual_memory().available < 10 * 2**30 or shutil.disk_usage(c.ROOT).free < 3 * 2**30:
                continue
            if not pending:
                break
            unit = pending.pop(0)
            name = unit['name']
            log = c.PRIVATE / 'logs' / (name + '_' + phase + '.log')
            log.parent.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu['index']), OMP_NUM_THREADS='2',
                       MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', PYTHONUNBUFFERED='1')
            command = [sys.executable, '-m', 'scripts.viq10lodo_srsr_head_anchor_v1.worker', '--phase', phase, '--name', name]
            with log.open('a') as output:
                process = subprocess.Popen(command, cwd=c.ROOT, env=env, stdin=subprocess.DEVNULL,
                                           stdout=output, stderr=subprocess.STDOUT)
            entry = dict(name=name, pid=process.pid, birth=psutil.Process(process.pid).create_time(), gpu=gpu['index'])
            active[name], own[name] = entry, process
            events.append(dict(event='START', phase=phase, unix=time.time(), **entry))
        complete = sum(expected_receipt(row, phase).exists() for row in c.units())
        state = dict(status='RUNNING_' + phase.upper(), phase=phase, complete=complete,
                     active=list(active.values()), pending=len(pending), failed=failed, events=events, unix=time.time())
        c.write(path, state)
        time.sleep(20)
    c.write(path, dict(status='COMPLETE' if not failed else 'FAILED', phase=phase,
        complete=sum(expected_receipt(row, phase).exists() for row in c.units()), active=[], failed=failed, events=events, unix=time.time()))
    if failed:
        raise RuntimeError('REGISTERED_UNIT_FAILURES_RETAINED:' + ','.join(failed))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', type=int, nargs='+', default=list(range(8)))
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--per-gpu', type=int, default=2)
    args = parser.parse_args()
    with c.process_lock(c.PRIVATE / 'CONTROLLER_LOCK'):
        c.verify_lock()
        run_phase('source', args.gpus, args.workers, args.per_gpu)
        from .evaluate import seal_source
        seal_source()
        run_phase('target', args.gpus, args.workers, args.per_gpu)
        receipts = {row['name']: c.sha(expected_receipt(row, 'target')) for row in c.units()}
        c.write(c.PUBLIC / 'MATRIX_COMPLETE.json', dict(status='COMPLETE', new_fits=176,
            source_replays=176, target_evaluations=176, reused_units=94, primary_evaluation_units=270, units=c.units(),
            source_selection_seal_sha256=c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json'),
            target_receipt_sha256=receipts, target_used_for_selection=False, unix=time.time()))


if __name__ == '__main__':
    main()

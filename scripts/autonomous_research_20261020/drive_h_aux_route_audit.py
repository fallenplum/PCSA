"""Source-only bounded scheduler with per-unit safe PCSA publication.

No held scoring, label preparation, fit restart, or recovery is implemented.
Publication failure stops new launches while existing optimizers finish locally.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
import h_aux_route_common as c
import run_h_aux_route_audit as runner

BRANCH = 'codex/autonomous-research-20261020'
REMOTE = 'https://github.com/fallenplum/PCSA.git'
GIT = ['git', '-c', 'http.version=HTTP/1.1', '-c', 'http.sslBackend=schannel',
       '-c', 'http.sslVersion=tlsv1.2']


def git(arguments, *, check=True):
    return subprocess.run([*GIT, *arguments], cwd=ROOT, check=check,
                          capture_output=True, text=True, encoding='utf-8', timeout=120)


def publish(paths, message):
    c.need(git(['branch', '--show-current']).stdout.strip() == BRANCH, 'WRONG_ROUTE_PUBLICATION_BRANCH')
    prefix = c.PUBLIC.resolve()
    relative = []
    for path in paths:
        path = Path(path).resolve()
        c.need(path.is_relative_to(prefix) and path.suffix in ('.json', '.csv') and path.is_file(),
               'ROUTE_PUBLICATION_ALLOWLIST_REFUSED')
        relative.append(path.relative_to(ROOT).as_posix())
    c.need(bool(relative), 'NO_ROUTE_PUBLICATION_FILES')
    git(['add', '--', *relative])
    staged = git(['diff', '--cached', '--name-only']).stdout.splitlines()
    c.need(not set(staged) - set(relative), 'UNRELATED_FILES_STAGED_FOR_PUBLICATION')
    git(['diff', '--cached', '--check'])
    changed = git(['diff', '--cached', '--quiet'], check=False).returncode
    if changed == 1:
        git(['commit', '-m', message])
    else:
        c.need(changed == 0, 'CANNOT_INSPECT_ROUTE_STAGING')
    head = git(['rev-parse', 'HEAD']).stdout.strip()
    git(['push', REMOTE, f'HEAD:refs/heads/{BRANCH}'])
    remote = git(['ls-remote', REMOTE, f'refs/heads/{BRANCH}']).stdout.split()
    c.need(len(remote) == 2 and remote[0] == head, 'PCSA_REMOTE_HEAD_NOT_VERIFIED')
    c.jwrite(c.PRIVATE / 'LAST_PUBLICATION.json', {'remote_head': head,
             'files': {name: c.sha(ROOT / name) for name in relative},
             'remote_repository': 'fallenplum/PCSA', 'branch': BRANCH})
    return head


def available_memory_gib():
    if os.name != 'nt':
        return None
    import ctypes
    class Memory(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in ('total', 'available', 'page_total', 'page_available',
                                                  'virtual_total', 'virtual_available', 'ext')]
    value = Memory()
    value.length = ctypes.sizeof(value)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):
        return None
    return value.available / 2 ** 30


def run(workers=4):
    lock, lock_sha = c.verify_lock()
    memory = available_memory_gib()
    permitted = 4 if memory is not None and memory >= 6 and (os.cpu_count() or 1) >= 8 else (
        2 if memory is not None and memory >= 3 else 1)
    c.need(workers in (1, 2, 4), 'WORKERS_MUST_BE_ONE_TWO_OR_FOUR')
    workers = min(workers, permitted)
    c.jwrite(c.PRIVATE / 'SCHEDULER_RESOURCE.json', {'logical_cpus': os.cpu_count(),
             'available_memory_GiB': memory, 'workers': workers, 'torch_threads_per_worker': 1,
             'blas_threads_per_worker': 1, 'device': 'CPU_FP32'})
    queue, completed = [], []
    for unit in c.units():
        if c.receipt_path(unit).exists():
            runner.checked_receipt(unit, lock_sha)
            completed.append(unit)
        else:
            c.need(not (c.private_run(unit) / 'CLAIM.json').exists(),
                   'PARTIAL_ROUTE_FIT_REQUIRES_INVESTIGATION_NO_RETRY')
            queue.append(unit)
    # This never restarts an existing fit. It can publish completed local fits
    # after a publication-only interruption, then launch only untouched units.
    for start in range(0, len(completed), 8):
        paths = [p for unit in completed[start:start + 8] for p in
                 (c.receipt_path(unit), c.receipt_path(unit).parent / 'execution_receipt.json')]
        publish(paths, 'Publish completed H auxiliary-route receipts without refitting')
    active, error = {}, None
    try:
        while queue or active:
            while queue and len(active) < workers and error is None:
                unit = queue.pop(0)
                log = c.PRIVATE / 'logs' / (unit['unit_id'] + '.log')
                log.parent.mkdir(parents=True, exist_ok=True)
                stream = log.open('xb')
                process = subprocess.Popen([sys.executable, str(Path(runner.__file__).resolve()),
                                            'unit', '--index', str(c.units().index(unit))],
                                           cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
                active[process.pid] = (process, unit, stream)
            c.jwrite(c.PRIVATE / 'LIVE_HANDLES.json', {'parent_pid': os.getpid(),
                     'children': [{'pid': pid, 'unit': value[1]} for pid, value in active.items()]})
            finished = [(pid, row) for pid, row in active.items() if row[0].poll() is not None]
            paths = []
            for pid, (process, unit, stream) in finished:
                stream.close()
                del active[pid]
                if process.returncode != 0:
                    error = 'SOURCE_ROUTE_FIT_FAILED_NO_AUTOMATIC_RETRY'
                    continue
                runner.checked_receipt(unit, lock_sha)
                paths.extend((c.receipt_path(unit), c.receipt_path(unit).parent / 'execution_receipt.json'))
            if finished:
                status = runner.snapshot(lock_sha)
                print(json.dumps(status), flush=True)
                if paths and error is None:
                    try:
                        publish([*paths, c.PUBLIC / 'RUN_STATUS.json'],
                                f"H auxiliary-route source completion {status['completed_units']}/192")
                    except BaseException as failure:
                        error = 'PUBLICATION_FAILED_NO_NEW_FITS'
                        c.jwrite(c.PRIVATE / 'PUBLICATION_FAILURE.json',
                                 {'type': type(failure).__name__, 'message': str(failure)})
            if error and not active:
                raise RuntimeError(error)
            if active:
                time.sleep(1)
        runner.completion_barrier(lock, lock_sha)
        runner.snapshot(lock_sha)
        barrier = c.PUBLIC / 'SOURCE_COMPLETION.json'
        head = publish([c.PUBLIC / 'RUN_STATUS.json', barrier],
                       'Freeze all 192 H auxiliary-route fits and unscored held predictions')
        c.jwrite(c.PRIVATE / 'SOURCE_COMPLETION_PUBLICATION.json',
                 {'sha256': c.sha(barrier), 'remote_head': head})
        c.jwrite(c.PRIVATE / 'LIVE_HANDLES.json', {'parent_pid': os.getpid(), 'children': [], 'status': 'COMPLETE'})
        print(json.dumps({'status': 'COMPLETE_SOURCE_UNSCORED', 'completed_units': 192,
                          'held_scores_computed': 0, 'remote_head': head}), flush=True)
    finally:
        if active:
            c.jwrite(c.PRIVATE / 'DETACHED_HANDLES.json', {'reason': 'inspect live processes before any restart',
                     'children': [{'pid': pid, 'unit': row[1]} for pid, row in active.items()]})
        c.IO.write_receipt(c.PRIVATE / 'DRIVER_IO_RECEIPT.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    run(args.workers)

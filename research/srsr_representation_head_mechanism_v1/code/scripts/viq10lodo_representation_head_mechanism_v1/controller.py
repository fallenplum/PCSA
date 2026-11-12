"""Resource-aware phase scheduler with bounded retries and owned-PID recovery."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

from . import common as c


PHASES = ('cache-source', 'source', 'cache-target', 'target')
WORKER_MODULE = 'scripts.viq10lodo_representation_head_mechanism_v1.worker'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def phase_units(phase):
    require(phase in PHASES, 'REGISTERED_CONTROLLER_PHASE_REQUIRED')
    rows = c.encoder_units() if phase.startswith('cache-') else c.units()
    expected = 90 if phase.startswith('cache-') else 360
    require(len(rows) == len({row['name'] for row in rows}) == expected, 'COMPLETE_REGISTERED_PHASE_MATRIX_REQUIRED')
    return rows


def phase_gate(phase):
    if phase == 'source':
        c.verify_lock()
    elif phase in ('cache-target', 'target'):
        c.verify_source_seal()


def gpu_rows():
    output = subprocess.check_output(['nvidia-smi',
        '--query-gpu=index,memory.free,utilization.gpu', '--format=csv,noheader,nounits'],
        text=True, timeout=15)
    result = []
    for line in output.strip().splitlines():
        values = [int(part.strip()) for part in line.split(',')]
        require(len(values) == 3 and all(value >= 0 for value in values), 'VALID_GPU_TELEMETRY_REQUIRED')
        result.append(dict(index=values[0], free_mib=values[1], utilization=values[2]))
    return result


def host_resources():
    return dict(available_ram_bytes=int(psutil.virtual_memory().available),
                free_disk_bytes=int(shutil.disk_usage(c.ROOT).free))


def worker_arguments(phase, name, attempt):
    return ['-m', WORKER_MODULE, '--phase', phase, '--name', name, '--attempt', str(attempt)]


def owned_process(entry):
    """A live PID alone never establishes ownership or task identity."""
    try:
        process = psutil.Process(int(entry['pid']))
        if (not process.is_running() or process.status() == psutil.STATUS_ZOMBIE
                or abs(process.create_time() - float(entry['birth'])) >= 0.01):
            return False
        expected = worker_arguments(entry['phase'], entry['name'], entry['attempt'])
        return process.cmdline()[1:] == expected and Path(process.cwd()).resolve() == c.ROOT.resolve()
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return False


def recover_started_worker(name, phase, attempt):
    """Recover the brief launch-to-PID-persistence interval without signalling."""
    expected = worker_arguments(phase, name, attempt['attempt'])
    found = []
    for process in psutil.process_iter(['pid', 'cmdline']):
        if (process.info['cmdline'] or [])[1:] != expected:
            continue
        entry = dict(name=name, phase=phase, attempt=attempt['attempt'], pid=process.pid,
            birth=process.create_time(), gpu=attempt['gpu'], began_unix=attempt['began_unix'])
        if owned_process(entry):
            found.append(entry)
    require(len(found) <= 1, 'MULTIPLE_OWNED_WORKERS_FOR_ONE_LAUNCH_INTENT')
    return found[0] if found else None


def verified_completion(unit, phase):
    """Read completion metadata and hashes without decoding prediction arrays."""
    proofs = []
    if phase.startswith('cache-'):
        roles = ('train', 'val') if phase == 'cache-source' else ('test',)
        for role in roles:
            archive, receipt_path = c.cache_paths(unit['encoder'], unit['fold'], unit['seed'], role)
            if not receipt_path.exists():
                return None
            receipt = c.read(receipt_path)
            require(receipt['status'] == 'COMPLETE_FROZEN_REPRESENTATION_CACHE'
                    and receipt['unit'] == unit and receipt['role'] == role
                    and receipt['collector_code_sha256'] == c.sha(Path(__file__).with_name('collector.py'))
                    and receipt['model_frozen_eval'] is True
                    and receipt['optimizer_updates'] == 0
                    and receipt['selected_state_before'] == receipt['selected_state_after'],
                    'INVALID_FROZEN_CACHE_COMPLETION')
            require(c.sha(archive) == receipt['archive_sha256'], 'FROZEN_CACHE_ARCHIVE_SHA_CHANGED')
            for key in ('reference_prediction', 'flow_diagnostic_cache'):
                if key in receipt:
                    artifact = receipt[key]
                    require(c.sha(c.ROOT / artifact['path']) == artifact['sha256'],
                            'FROZEN_DERIVED_ARTIFACT_SHA_CHANGED')
            proofs.append(dict(role=role, receipt_sha256=c.sha(receipt_path),
                               archive_sha256=receipt['archive_sha256']))
        return dict(status='VERIFIED_COMPLETION', phase=phase, receipts=proofs)
    folder, role = ('source_replay_receipts', 'source') if phase == 'source' else ('evaluation_receipts', 'target')
    path = c.PUBLIC / folder / (unit['name'] + '.json')
    if not path.exists():
        return None
    receipt = c.read(path)
    expected = 'COMPLETE_SOURCE_ONLY' if phase == 'source' else 'COMPLETE'
    require(receipt['status'] == expected and receipt['unit'] == unit
            and receipt['new_optimizer_updates'] == 0 and receipt['target_used_for_selection'] is False,
            'INVALID_NEURAL_PHASE_COMPLETION')
    fit_path = c.PUBLIC / 'fits' / (unit['name'] + '.json')
    fit = c.read(fit_path)
    require(fit['status'] == 'COMPLETE' and fit['unit'] == unit
            and receipt['lock_sha256'] == fit['lock_sha256']
            and receipt['evaluator_sha256'] == c.sha(Path(__file__).with_name('evaluate.py'))
            and receipt['selected_checkpoint_sha256'] == fit['selected_checkpoint_sha256']
            and receipt['selected_update'] == fit['selected_update'], 'PHASE_SELECTED_IDENTITY_CHANGED')
    require(c.sha(c.PRIVATE / 'fits' / unit['name'] / 'selected.pt') == fit['selected_checkpoint_sha256'],
            'PHASE_SELECTED_CHECKPOINT_SHA_CHANGED')
    if phase == 'source':
        require(receipt['fit_receipt_sha256'] == c.sha(fit_path) and receipt['target_scored'] is False,
                'SOURCE_REPLAY_FIT_BINDING_CHANGED')
    else:
        require(receipt['source_selection_seal_sha256'] == c.sha(c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json'),
                'TARGET_SOURCE_SEAL_BINDING_CHANGED')
    archive = c.PRIVATE / 'evaluations' / unit['name'] / (role + '.npz')
    require(c.sha(archive) == receipt['outputs'][role]['archive_sha256'], 'PHASE_PREDICTION_ARCHIVE_SHA_CHANGED')
    return dict(status='VERIFIED_COMPLETION', phase=phase, receipt_sha256=c.sha(path),
                archive_sha256=receipt['outputs'][role]['archive_sha256'],
                selected_checkpoint_sha256=fit['selected_checkpoint_sha256'])


def choose_gpu(rows, active, gpus, per_gpu, minimum_free_mib):
    candidates = [row for row in rows if row['index'] in gpus and row['free_mib'] >= minimum_free_mib
                  and sum(entry['gpu'] == row['index'] for entry in active.values()) < per_gpu]
    return min(candidates, key=lambda row: (row['utilization'], -row['free_mib'], row['index'])) if candidates else None


class PhaseController:
    def __init__(self, phase, *, gpus=tuple(range(8)), workers=16, per_gpu=2,
                 min_free_mib=3000, min_ram_gib=10, min_disk_gib=4, poll_seconds=2, max_attempts=2):
        require(1 <= workers <= 16 and per_gpu in (1, 2) and 1 <= max_attempts <= 2,
                'BOUNDED_WORKER_AND_RETRY_COUNTS_REQUIRED')
        require(min_free_mib >= 3000 and min_ram_gib >= 10 and min_disk_gib >= 4
                and 0 < poll_seconds <= 2, 'REGISTERED_RESOURCE_FLOORS_REQUIRED')
        require(bool(gpus) and all(isinstance(gpu, int) and gpu >= 0 for gpu in gpus),
                'EXPLICIT_NONNEGATIVE_GPU_INDICES_REQUIRED')
        self.phase, self.gpus = phase, tuple(dict.fromkeys(gpus))
        self.workers, self.per_gpu, self.min_free_mib = workers, per_gpu, min_free_mib
        self.min_ram_bytes, self.min_disk_bytes = int(min_ram_gib * 2**30), int(min_disk_gib * 2**30)
        self.poll_seconds, self.max_attempts = poll_seconds, max_attempts
        self.path = c.PRIVATE / ('CONTROLLER_' + phase.upper().replace('-', '_') + '.json')
        self.active, self.children = {}, {}

    def persist(self, status='RUNNING'):
        self.state.update(status=status, phase=self.phase, active=list(self.active.values()),
            complete=sum(row['status'] == 'COMPLETE' for row in self.state['units'].values()),
            failed=sum(row['status'] in ('FAILED', 'INVALID_RECEIPT') for row in self.state['units'].values()),
            pending=sum(row['status'] == 'PENDING' for row in self.state['units'].values()),
            unix=time.time(), workers=self.workers, per_gpu=self.per_gpu, gpus=list(self.gpus),
            min_free_mib=self.min_free_mib, min_available_ram_bytes=self.min_ram_bytes,
            min_free_disk_bytes=self.min_disk_bytes, max_attempts=self.max_attempts,
            controller_code_sha256=c.sha(Path(__file__)),
            worker_code_sha256=c.sha(Path(__file__).with_name('worker.py')))
        c.write(self.path, self.state)

    def finish(self, unit, code, reason):
        name = unit['name']
        row = self.state['units'][name]
        attempt = row['attempts'][-1]
        attempt.update(returncode=code, ended_unix=time.time(), finish_reason=reason)
        try:
            proof = verified_completion(unit, self.phase)
        except Exception as error:
            attempt.update(status='INVALID_RECEIPT', exception=type(error).__name__, message=str(error))
            row['status'] = 'INVALID_RECEIPT'
            return
        if proof is not None:
            attempt['status'] = 'COMPLETE' if code in (0, None) else 'COMPLETE_WITH_NONZERO_PROCESS_EXIT'
            row.update(status='COMPLETE', completion=proof)
        else:
            attempt['status'] = 'FAILED_ATTEMPT'
            row['status'] = 'PENDING' if len(row['attempts']) < self.max_attempts else 'FAILED'

    def launch(self, unit, gpu):
        name = unit['name']
        row = self.state['units'][name]
        attempt = len(row['attempts']) + 1
        log = c.PRIVATE / 'logs' / self.phase / name / ('attempt_' + str(attempt).zfill(3) + '.log')
        log.parent.mkdir(parents=True, exist_ok=True)
        record = dict(attempt=attempt, status='STARTING', gpu=gpu, began_unix=time.time(),
                      log=log.relative_to(c.ROOT).as_posix())
        row['attempts'].append(record)
        row['status'] = 'STARTING'
        self.persist()
        try:
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2',
                MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2', PYTHONUNBUFFERED='1')
            command = [sys.executable, *worker_arguments(self.phase, name, attempt)]
            with log.open('xb') as stream:
                process = subprocess.Popen(command, cwd=c.ROOT, env=environment, stdin=subprocess.DEVNULL,
                    stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            birth = psutil.Process(process.pid).create_time()
            entry = dict(name=name, phase=self.phase, attempt=attempt, pid=process.pid,
                         birth=birth, gpu=gpu, began_unix=record['began_unix'])
            self.active[name], self.children[name] = entry, process
            record.update(status='RUNNING', pid=process.pid, birth=birth)
            row['status'] = 'RUNNING'
        except Exception as error:
            record.update(status='FAILED_TO_START', exception=type(error).__name__, message=str(error), ended_unix=time.time())
            row['status'] = 'PENDING' if attempt < self.max_attempts else 'FAILED'
        self.persist()

    def run(self):
        phase_gate(self.phase)
        registered = phase_units(self.phase)
        mapping = {unit['name']:unit for unit in registered}
        c.PRIVATE.mkdir(parents=True, exist_ok=True)
        with c.process_lock(self.path.with_suffix('.lock')):
            self.state = c.read(self.path) if self.path.exists() else dict(units={}, incidents=[])
            require(set(self.state['units']).issubset(mapping), 'CONTROLLER_REGISTERED_UNITS_CHANGED')
            prior_active = {entry['name']:entry for entry in self.state.get('active', [])}
            for unit in registered:
                name = unit['name']
                row = self.state['units'].setdefault(name, dict(status='PENDING', attempts=[]))
                if name in prior_active and owned_process(prior_active[name]):
                    self.active[name] = prior_active[name]
                    row['status'] = 'RUNNING'
                    continue
                if row['status'] == 'STARTING' and row['attempts']:
                    recovered = recover_started_worker(name, self.phase, row['attempts'][-1])
                    if recovered is not None:
                        self.active[name] = recovered
                        row['attempts'][-1].update(status='RUNNING', pid=recovered['pid'],
                            birth=recovered['birth'], launch_intent_recovered=True)
                        row['status'] = 'RUNNING'
                        continue
                try:
                    proof = verified_completion(unit, self.phase)
                except Exception as error:
                    row.update(status='INVALID_RECEIPT', receipt_error=dict(exception=type(error).__name__, message=str(error)))
                    continue
                if proof is not None:
                    row.update(status='COMPLETE', completion=proof)
                elif row['status'] in ('RUNNING', 'STARTING'):
                    self.finish(unit, None, 'PREVIOUS_WORKER_NO_LONGER_OWNED_OR_RUNNING')
            self.persist()
            try:
                while True:
                    for name, entry in list(self.active.items()):
                        child = self.children.get(name)
                        code = child.poll() if child is not None else None
                        if code is None and owned_process(entry):
                            continue
                        self.active.pop(name)
                        self.children.pop(name, None)
                        self.finish(mapping[name], code, 'WORKER_PROCESS_FINISHED')
                    # Pick up independently completed units, including manual pilots.
                    for unit in registered:
                        row = self.state['units'][unit['name']]
                        if row['status'] != 'PENDING':
                            continue
                        try:
                            proof = verified_completion(unit, self.phase)
                            if proof is not None:
                                row.update(status='COMPLETE', completion=proof)
                        except Exception as error:
                            row.update(status='INVALID_RECEIPT', receipt_error=dict(exception=type(error).__name__, message=str(error)))
                    pending = [unit for unit in registered if self.state['units'][unit['name']]['status'] == 'PENDING']
                    if not pending and not self.active:
                        status = 'COMPLETE' if all(row['status'] == 'COMPLETE' for row in self.state['units'].values()) else 'FAILED'
                        self.persist(status)
                        return self.state
                    resources = host_resources()
                    self.state['host_resources'] = resources
                    if (resources['available_ram_bytes'] >= self.min_ram_bytes
                            and resources['free_disk_bytes'] >= self.min_disk_bytes):
                        try:
                            rows = gpu_rows()
                            self.state['GPU_telemetry'] = [dict(row) for row in rows]
                            while pending and len(self.active) < self.workers:
                                gpu = choose_gpu(rows, self.active, self.gpus, self.per_gpu, self.min_free_mib)
                                if gpu is None:
                                    break
                                unit = pending.pop(0)
                                self.launch(unit, gpu['index'])
                                gpu['free_mib'] -= self.min_free_mib
                        except (subprocess.SubprocessError, OSError, ValueError) as error:
                            self.state['incidents'].append(dict(kind='RESOURCE_TELEMETRY',
                                exception=type(error).__name__, message=str(error), unix=time.time()))
                    self.persist()
                    time.sleep(self.poll_seconds)
            except BaseException:
                self.persist('INTERRUPTED_WITH_OWNED_WORKERS_RETAINED')
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=PHASES, required=True)
    parser.add_argument('--gpus', type=int, nargs='+', default=list(range(8)))
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--per-gpu', type=int, default=2)
    parser.add_argument('--min-free-mib', type=int, default=3000)
    parser.add_argument('--poll-seconds', type=float, default=2)
    parser.add_argument('--max-attempts', type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    state = PhaseController(args.phase, gpus=args.gpus, workers=args.workers,
        per_gpu=args.per_gpu, min_free_mib=args.min_free_mib,
        poll_seconds=args.poll_seconds, max_attempts=args.max_attempts).run()
    print(state['status'], args.phase, state['complete'], state['failed'], flush=True)
    raise SystemExit(0 if state['status'] == 'COMPLETE' else 1)


if __name__ == '__main__':
    main()

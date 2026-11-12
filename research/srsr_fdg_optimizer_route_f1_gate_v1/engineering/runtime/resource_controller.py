"""Linux-only resource expansion using the unchanged frozen source planner.

Only the previous coordinator receives signals. Existing training workers keep
running, retain their original attempt entries and are observed through /proc.
This helper starts only source units that have never appeared in the attempt
ledger. Registered scientific code, configurations and budgets are unchanged.
"""
from __future__ import annotations

import argparse
import copy
import ctypes
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time
import traceback


MODULE = 'scripts.srsr_fdg_optimizer_gate_v1'
STAGE = 'srsr_fdg_optimizer_route_f1_gate_v1'
SLEEP_WAIT_CHANNELS = frozenset(('hrtimer_nanosleep', '__hrtimer_nanosleep', 'do_nanosleep'))
MUTABLE_ATTEMPT_FIELDS = frozenset(('exit_code', 'completed_unix'))


def pidfd_syscall(number, *arguments):
    """Linux x86_64 pidfd compatibility for Python builds lacking wrappers.

    Numbers 424 and 434 are fixed by Linux's x86_64 syscall table. Errors,
    including ENOSYS, propagate without falling back to numeric-PID signals.
    """
    require(sys.platform == 'linux' and os.uname().machine == 'x86_64'
            and ctypes.sizeof(ctypes.c_void_p) == 8, 'PIDFD_SYSCALL_COMPAT_REQUIRES_LINUX_X86_64')
    libc = ctypes.CDLL(None, use_errno=True)
    call = libc.syscall
    call.restype = ctypes.c_long
    call.argtypes = [ctypes.c_long]
    result = call(ctypes.c_long(number), *arguments)
    if result == -1:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return int(result)


def pidfd_open(pid):
    native = getattr(os, 'pidfd_open', None)
    if callable(native):
        return native(pid, 0)
    return pidfd_syscall(434, ctypes.c_int(pid), ctypes.c_uint(0))


def pidfd_send_signal(fd, signum):
    native = getattr(signal, 'pidfd_send_signal', None)
    if callable(native):
        return native(fd, signum, None, 0)
    return pidfd_syscall(424, ctypes.c_int(fd), ctypes.c_int(signum),
                         ctypes.c_void_p(None), ctypes.c_uint(0))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha_bytes(payload):
    return hashlib.sha256(payload).hexdigest()


def sha(path):
    return sha_bytes(Path(path).read_bytes())


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def atomic_bytes(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.incoming')
    temporary.write_bytes(payload)
    temporary.replace(path)


def write(path, value):
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, sort_keys=True,
                                  indent=2, allow_nan=False) + '\n').encode('utf-8'))


def proc_stat(pid):
    text = (Path('/proc') / str(pid) / 'stat').read_text()
    right = text.rfind(')')
    require(right > text.find('('), 'PROC_STAT_COMM_PARSE_FAILED')
    fields = text[right + 2:].split()
    require(len(fields) >= 50, 'LINUX_PROC_STAT_EXIT_CODE_FIELD52_REQUIRED')
    return dict(pid=int(text[:text.find('(')].strip()), state=fields[0], ppid=int(fields[1]),
                start_ticks=int(fields[19]), raw_wait_status=int(fields[49]))


def argv_for(pid):
    return [os.fsdecode(value) for value in (Path('/proc') / str(pid) / 'cmdline').read_bytes().split(b'\0') if value]


def module_command(argv, module):
    return any(value == '-m' and index + 1 < len(argv) and argv[index + 1] == module
               for index, value in enumerate(argv))


def default_sigterm(pid):
    rows = (Path('/proc') / str(pid) / 'status').read_text().splitlines()
    flags = {row.split(':', 1)[0]: row.split(':', 1)[1].strip()
             for row in rows if row.startswith(('SigCgt:', 'SigIgn:'))}
    mask = 1 << (signal.SIGTERM - 1)
    return not ((int(flags['SigCgt'], 16) | int(flags['SigIgn'], 16)) & mask)


class ParentReference:
    """A pidfd binds coordinator signals to the verified process identity."""
    def __init__(self, pid, root, module):
        require(sys.platform == 'linux', 'LINUX_PIDFD_SIGNAL_APIS_REQUIRED')
        before = proc_stat(pid)
        argv = argv_for(pid)
        require(module_command(argv, module), 'EXPECTED_COORDINATOR_MODULE_REQUIRED')
        require((Path('/proc') / str(pid) / 'cwd').resolve() == Path(root).resolve(),
                'EXPECTED_COORDINATOR_PROJECT_CWD_REQUIRED')
        require(default_sigterm(pid), 'COORDINATOR_SIGTERM_MUST_HAVE_DEFAULT_DISPOSITION')
        self.pid, self.fd = pid, pidfd_open(pid)
        after = proc_stat(pid)
        require(after['start_ticks'] == before['start_ticks'], 'COORDINATOR_PID_REUSED_DURING_AUTHENTICATION')
        self.identity = dict(after, argv=argv,
            pidfd_open_backend='python_native' if callable(getattr(os, 'pidfd_open', None)) else 'linux_x86_64_syscall434',
            pidfd_signal_backend='python_native' if callable(getattr(signal, 'pidfd_send_signal', None)) else 'linux_x86_64_syscall424')
        self.stopped = False
        self.released = False

    def send(self, signum):
        pidfd_send_signal(self.fd, signum)

    def stop_in_sleep(self, *, wait_seconds=60):
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            current = proc_stat(self.pid)
            require(current['start_ticks'] == self.identity['start_ticks'], 'COORDINATOR_PROCESS_IDENTITY_CHANGED')
            channel = (Path('/proc') / str(self.pid) / 'wchan').read_text().strip()
            if current['state'] == 'S' and channel in SLEEP_WAIT_CHANNELS:
                self.send(signal.SIGSTOP)
                self.stopped = True
                stopped_deadline = time.monotonic() + 5
                while time.monotonic() < stopped_deadline:
                    if proc_stat(self.pid)['state'] in ('T', 't'):
                        return dict(pre_stop_state=current, pre_stop_wchan=channel,
                                    stop_confirmed_utc=utc(), coordinator_only_signal=True)
                    time.sleep(.01)
                raise RuntimeError('COORDINATOR_SIGSTOP_WAS_NOT_CONFIRMED')
            time.sleep(.05)
        raise RuntimeError('COORDINATOR_NANOSLEEP_WINDOW_NOT_OBSERVED')

    def resume(self):
        if self.stopped and not self.released:
            self.send(signal.SIGCONT)
            self.stopped = False

    def terminate_and_continue(self, adopted):
        require(self.stopped and not self.released
                and all(worker.returncode is not None for worker in adopted),
                'ALL_ADOPTED_WORKER_EXITS_MUST_BE_OBSERVED_BEFORE_COORDINATOR_RELEASE')
        current = proc_stat(self.pid)
        require(current['start_ticks'] == self.identity['start_ticks'] and current['state'] in ('T', 't')
                and default_sigterm(self.pid), 'STOPPED_DEFAULT_SIGTERM_COORDINATOR_REQUIRED')
        self.send(signal.SIGTERM)
        self.send(signal.SIGCONT)
        poller = select.poll()
        poller.register(self.fd, select.POLLIN)
        require(bool(poller.poll(5000)), 'PREVIOUS_COORDINATOR_EXIT_NOT_CONFIRMED')
        self.released, self.stopped = True, False
        return dict(status='OLD_COORDINATOR_EXIT_CONFIRMED_AFTER_TERM_THEN_CONT',
                    coordinator_pid=self.pid, adopted_worker_exit_codes=[worker.returncode for worker in adopted],
                    adopted_worker_exit_observations=[worker.exit_observation for worker in adopted],
                    training_workers_signaled=0, completed_utc=utc())

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def worker_identity(pid, parent_pid, row, module):
    before = proc_stat(pid)
    argv = argv_for(pid)
    require(before['state'] != 'Z' and before['ppid'] == parent_pid and module_command(argv, module),
            'LIVE_OLD_COORDINATOR_TRAIN_WORKER_REQUIRED')
    require('--row-json' in argv and json.loads(argv[argv.index('--row-json') + 1]) == row,
            'WORKER_COMMAND_AND_REGISTERED_SOURCE_ROW_DIFFER')
    after = proc_stat(pid)
    require(after['start_ticks'] == before['start_ticks'] and after['ppid'] == parent_pid,
            'TRAIN_WORKER_PID_IDENTITY_CHANGED')
    return dict(after, argv=argv, row=copy.deepcopy(row))


class ExistingProcess:
    """Observe true exit status while its stopped parent retains the zombie."""
    def __init__(self, identity, parent):
        self.identity = copy.deepcopy(identity)
        self.pid = identity['pid']
        self.parent = parent
        self.returncode = None
        self.exit_observation = None

    def poll(self):
        if self.returncode is not None:
            return self.returncode
        current_parent = proc_stat(self.parent.pid)
        require(current_parent['start_ticks'] == self.parent.identity['start_ticks']
                and current_parent['state'] in ('T', 't'), 'ORIGINAL_COORDINATOR_MUST_REMAIN_STOPPED')
        try:
            current = proc_stat(self.pid)
        except FileNotFoundError as error:
            raise RuntimeError('ADOPTED_WORKER_DISAPPEARED_WITHOUT_OBSERVED_EXIT_STATUS') from error
        require(current['start_ticks'] == self.identity['start_ticks'] and current['ppid'] == self.parent.pid,
                'ADOPTED_WORKER_PID_OR_PARENT_IDENTITY_CHANGED')
        if current['state'] == 'Z':
            self.returncode = os.waitstatus_to_exitcode(current['raw_wait_status'])
            self.exit_observation = dict(current, decoded_exit_code=self.returncode, observed_utc=utc(),
                evidence='linux_proc_stat_field52_with_original_parent_stopped')
        return self.returncode


def children_of(pid):
    content = (Path('/proc') / str(pid) / 'task' / str(pid) / 'children').read_text()
    return {int(value) for value in content.split()}


def freeze_snapshot(c, parent, *, worker_module=MODULE + '.train', attempts=3, wait_seconds=60):
    """Pause only at a consistent parent-sleep/ledger/actual-child boundary."""
    path = c.PRIVATE / 'CONTROLLER.json'
    events = []
    for index in range(attempts):
        require(not (c.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json').exists()
                and not (c.PUBLIC / 'SOURCE_FORWARD_REPLAYS_SEALED.json').exists()
                and not (c.PUBLIC / 'PRIMARY_SOURCE_CHOICES.json').exists(),
                'RESOURCE_EXPANSION_MUST_PRECEDE_SOURCE_AND_TARGET_SEALS')
        before = c.read(path)
        require(before['status'] == 'RUNNING', 'RUNNING_ORIGINAL_SOURCE_CONTROLLER_REQUIRED')
        identities = {}
        try:
            for attempt in before['attempts']:
                if attempt.get('exit_code') is None:
                    identities[attempt['pid']] = worker_identity(attempt['pid'], parent.pid, attempt['row'], worker_module)
            window = parent.stop_in_sleep(wait_seconds=wait_seconds)
            payload = path.read_bytes()
            state = json.loads(payload)
            require(state['status'] == 'RUNNING', 'RUNNING_CONTROLLER_REQUIRED_AT_FROZEN_BOUNDARY')
            require(default_sigterm(parent.pid), 'FROZEN_COORDINATOR_SIGTERM_DISPOSITION_CHANGED')
            active = [attempt for attempt in state['attempts'] if attempt.get('exit_code') is None]
            pids = {attempt['pid'] for attempt in active}
            require(pids == children_of(parent.pid), 'ACTUAL_PARENT_CHILD_SET_AND_ACTIVE_LEDGER_DIFFER')
            for attempt in active:
                identity = identities.get(attempt['pid'])
                require(identity is not None and identity['row'] == attempt['row'],
                        'WORKER_SPAWNED_OR_CHANGED_DURING_FREEZE_WINDOW')
                current = proc_stat(attempt['pid'])
                require(current['start_ticks'] == identity['start_ticks'] and current['ppid'] == parent.pid,
                        'ACTIVE_WORKER_MISSING_OR_REAPED_BEFORE_FROZEN_LEDGER')
            events.append(dict(attempt=index + 1, status='CONSISTENT_SLEEP_BOUNDARY_CAPTURED', **window))
            return payload, state, {pid: identities[pid] for pid in pids}, events
        except (FileNotFoundError, ProcessLookupError, ValueError, RuntimeError) as error:
            events.append(dict(attempt=index + 1, status='INCONSISTENT_BOUNDARY_RETRY',
                               error_type=type(error).__name__, error=str(error), utc=utc()))
            parent.resume()
            if index + 1 == attempts:
                raise RuntimeError('THREE_FREEZE_WINDOWS_FAILED_OLD_COORDINATOR_RESUMED/' + json.dumps(events)) from error
            time.sleep(.1)
    raise RuntimeError('NO_VALID_FROZEN_CONTROLLER_BOUNDARY')


def preserve_attempt_prefix(original, current):
    require(len(current) >= len(original), 'ORIGINAL_ATTEMPT_PREFIX_WAS_TRUNCATED')
    for before, after in zip(original, current):
        require(all(after.get(key) == value for key, value in before.items() if key not in MUTABLE_ATTEMPT_FIELDS),
                'ORIGINAL_ATTEMPT_OR_STARTED_UNIX_WAS_REWRITTEN')
        if before.get('exit_code') is not None:
            require(all(after.get(key) == value for key, value in before.items()),
                    'ORIGINAL_COMPLETED_ATTEMPT_WAS_REWRITTEN')


def locked_code_proof(c, old_controller):
    lock_sha = c.verify_lock()
    lock = c.read(c.REPORT / 'EXPERIMENT_LOCK.json')
    require(len(lock['code_sha256']) == 204, 'EXACT204_SCIENTIFIC_SOURCE_IDENTITIES_REQUIRED')
    relative = Path(old_controller.__file__).resolve().relative_to(c.ROOT).as_posix()
    require(relative in lock['code_sha256'] and c.sha(c.ROOT / relative) == lock['code_sha256'][relative],
            'FROZEN_PRIMARY_CONTROLLER_SOURCE_CHANGED')
    return dict(lock_sha256=lock_sha, scientific_source_files=204,
                controller_source=relative, controller_source_sha256=lock['code_sha256'][relative])


def coordinate(c, planner, parent, state, identities, gpus, slots_per_gpu, migration, *, poll_seconds=15):
    original = copy.deepcopy(state['attempts'])
    active, adopted = {}, []
    for index, attempt in enumerate(state['attempts']):
        if attempt.get('exit_code') is not None:
            continue
        slot = (attempt['gpu'], attempt['lane'])
        require(slot[0] in gpus and slot[1] in range(slots_per_gpu) and slot not in active,
                'EXPANDED_GPU_SLOTS_MUST_PRESERVE_EACH_ORIGINAL_WORKER_SLOT')
        worker = ExistingProcess(identities[attempt['pid']], parent)
        active[slot] = dict(process=worker, stream=None, attempt=index, adopted=True)
        adopted.append(worker)
    slots = [(gpu, lane) for gpu in gpus for lane in range(slots_per_gpu)]
    logs = c.PRIVATE / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    fatal = None
    while True:
        try:
            for slot, worker in list(active.items()):
                code = worker['process'].poll()
                if code is None:
                    continue
                if worker['stream'] is not None:
                    worker['stream'].close()
                state['attempts'][worker['attempt']].update(exit_code=code, completed_unix=time.time())
                if worker['adopted']:
                    unit = state['attempts'][worker['attempt']]['unit']
                    migration.setdefault('adopted_exit_observations', {})[unit] = worker['process'].exit_observation
                    write(c.PRIVATE / 'RESOURCE_MIGRATION.json', migration)
                del active[slot]
            if not parent.released and all(worker.returncode is not None for worker in adopted):
                migration['old_coordinator_release'] = parent.terminate_and_continue(adopted)
                write(c.PRIVATE / 'RESOURCE_MIGRATION.json', migration)
            if fatal is None:
                def done_or_failed(item):
                    name = c.unit_name(item)
                    return c.fit_path(item).exists() or any(attempt['unit'] == name and attempt['exit_code'] is not None
                                                           for attempt in state['attempts'])
                pending, pairs = planner.source_plan(state['choices'], done_or_failed)
                attempted = {attempt['unit'] for attempt in state['attempts']}
                pending = [item for item in pending if c.unit_name(item) not in attempted]
                pending.sort(key=lambda item: (item['phase'] == 'formal', item['architecture'], item['arm'],
                                               item['lr'], item['fold'], item['seed']))
                for slot in slots:
                    if slot in active or not pending:
                        continue
                    item = pending.pop(0)
                    name = c.unit_name(item)
                    env = os.environ.copy()
                    env.update(CUDA_VISIBLE_DEVICES=str(slot[0]), OMP_NUM_THREADS='2',
                               MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
                    command = [sys.executable, '-u', '-m', MODULE + '.train', '--row-json', json.dumps(item, sort_keys=True)]
                    stream = (logs / (name + '.log')).open('ab')
                    process = subprocess.Popen(command, cwd=c.ROOT, env=env, stdin=subprocess.DEVNULL,
                                               stdout=stream, stderr=subprocess.STDOUT)
                    index = len(state['attempts'])
                    state['attempts'].append(dict(unit=name, row=item, gpu=slot[0], lane=slot[1], pid=process.pid,
                                                  started_unix=time.time(), exit_code=None))
                    active[slot] = dict(process=process, stream=stream, attempt=index, adopted=False)
                formal = [planner.read_complete(item) for _, item in pairs if planner.read_complete(item) is not None]
            else:
                pending, formal, pairs = [], [], []
            preserve_attempt_prefix(original, state['attempts'])
            state.update(completed_formal=len(formal),
                         visible_source_proxies=len(list((c.PUBLIC / 'proxies').glob('*.json'))),
                         active_workers=len(active), updated_unix=time.time(),
                         resource_migration_sha256=sha(c.PRIVATE / 'RESOURCE_MIGRATION.json'))
            if fatal is not None:
                state['resource_failure'] = fatal
                state['status'] = 'DRAINING_AFTER_RESOURCE_COORDINATOR_FAILURE'
            c.write(c.PRIVATE / 'CONTROLLER.json', state)
            if not active and not pending:
                state['status'] = ('ALL36_PRIMARY_SOURCE_REFITS_COMPLETE' if len(formal) == 36 and fatal is None
                                   else 'STOPPED_WITH_FAILURES')
                c.write(c.PRIVATE / 'CONTROLLER.json', state)
                if len(formal) == 36 and fatal is None:
                    c.write(c.PUBLIC / 'PRIMARY_SOURCE_CHOICES.json', dict(
                        status='ALL36_PRIMARY_REFITS_COMPLETE_WITH_SOURCE_CANDIDATE_ACCOUNTING', choices=state['choices'],
                        formal_units={item['unit']:c.sha(c.PUBLIC / 'fits' / (item['unit'] + '.json')) for item in formal},
                        source_pairs=[dict(proxy=c.unit_name(proxy), formal=c.unit_name(item)) for proxy, item in pairs],
                        lock_sha256=state['lock_sha256'], target_used_for_selection=False))
                return state
            time.sleep(poll_seconds)
        except Exception as error:
            if fatal is not None:
                raise
            fatal = dict(type=type(error).__name__, message=str(error), utc=utc(), traceback=traceback.format_exc())
            write(c.PRIVATE / 'RESOURCE_CONTROLLER_FAILURE.json', fatal)
            # Do not interrupt active neural jobs after a coordinator failure.


def execute(root, old_pid, gpus, slots_per_gpu):
    require(sys.platform == 'linux', 'RESOURCE_ADOPTION_REQUIRES_LINUX_PROC')
    root = Path(root).resolve()
    sys.path.insert(0, str(root))
    c = importlib.import_module(MODULE + '.common')
    planner = importlib.import_module(MODULE + '.controller')
    locking = importlib.import_module('scripts.common_flow_state_encoder_factorial.common')
    require(c.ROOT.resolve() == root and c.STAGE == STAGE, 'EXPLICIT_FROZEN_PROJECT_ROOT_REQUIRED')
    with locking.process_lock(c.PRIVATE / 'resource_controller.lock'):
        code = locked_code_proof(c, planner)
        parent = ParentReference(old_pid, root, MODULE + '.controller')
        committed = False
        try:
            payload, state, identities, events = freeze_snapshot(c, parent)
            require(state['lock_sha256'] == code['lock_sha256'], 'FROZEN_CONTROLLER_LOCK_IDENTITY_DIFFERS')
            require(Path(sys.executable).resolve() == (Path('/proc') / str(old_pid) / 'exe').resolve(),
                    'NEW_AND_PREVIOUS_COORDINATOR_PYTHON_EXECUTABLES_DIFFER')
            occupied = [(attempt['gpu'], attempt['lane']) for attempt in state['attempts'] if attempt.get('exit_code') is None]
            require(len(occupied) == len(set(occupied)) and all(gpu in gpus and lane in range(slots_per_gpu)
                    for gpu, lane in occupied), 'EXPANSION_MUST_PRESERVE_ALL_ORIGINAL_WORKER_SLOTS')
            migration_id = f"parent{old_pid}_start{parent.identity['start_ticks']}_{time.time_ns()}"
            snapshot = c.PRIVATE / 'resource_migration' / migration_id / 'CONTROLLER.before.json'
            atomic_bytes(snapshot, payload)
            migration = dict(status='PREVIOUS_COORDINATOR_STOPPED_WORKERS_UNINTERRUPTED', migration_id=migration_id,
                **code, helper_sha256=sha(__file__), original_controller_sha256=sha_bytes(payload),
                original_controller_snapshot=snapshot.relative_to(c.ROOT).as_posix(),
                previous_coordinator=parent.identity, freeze_events=events,
                active_worker_identities=identities, original_attempts=len(state['attempts']),
                adopted_workers=len(identities), adopted_attempts_appended=0,
                expanded_gpus=list(gpus), slots_per_gpu=slots_per_gpu,
                training_workers_signaled=0, source_scientific_code_modified=False,
                model_input_loss_sampling_selection_and_update_budgets_changed=False, started_utc=utc())
            write(c.PRIVATE / 'RESOURCE_MIGRATION.json', migration)
            committed = True
            result = coordinate(c, planner, parent, state, identities, gpus, slots_per_gpu, migration)
            migration.update(status='RESOURCE_COORDINATOR_FINISHED', completed_utc=utc(),
                             final_controller_status=result['status'], final_attempts=len(result['attempts']))
            write(c.PRIVATE / 'RESOURCE_MIGRATION.json', migration)
            result['resource_migration_sha256'] = sha(c.PRIVATE / 'RESOURCE_MIGRATION.json')
            c.write(c.PRIVATE / 'CONTROLLER.json', result)
            return dict(status=result['status'], completed_formal=result['completed_formal'],
                        original_attempts=migration['original_attempts'], adopted_workers=len(identities),
                        attempts=len(result['attempts']), training_workers_signaled=0)
        finally:
            if not committed:
                parent.resume()
            parent.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--adopt-controller-pid', type=int, required=True)
    parser.add_argument('--gpus', type=int, nargs='+', required=True)
    parser.add_argument('--slots-per-gpu', type=int, choices=range(1, 7), default=4)
    args = parser.parse_args()
    require(len(args.gpus) == len(set(args.gpus)) and all(gpu >= 0 for gpu in args.gpus), 'EXPLICIT_UNIQUE_GPU_SLOTS_REQUIRED')
    print(json.dumps(execute(args.root, args.adopt_controller_pid, args.gpus, args.slots_per_gpu)))

"""Move checkpoint I/O between owned storage without changing a training step.

The frozen trainer continues using its original fits pathname. Linux
RENAME_EXCHANGE swaps that pathname with an owned symlink only while every
writer is paused and holds no writable descriptor or shared writable mapping.
After any worker resumes, restoration copies the latest tree again.
"""
from __future__ import annotations

import argparse
import ctypes
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import sys
import tempfile
import time
import uuid


STAGE = 'srsr_fdg_optimizer_route_f1_gate_v1'
TRAIN_MODULE = 'scripts.srsr_fdg_optimizer_gate_v1.train'
COUNTERS = ('round', 'step', 'client', 'optimizer_updates', 'gradient_equivalents',
            'server_updates', 'sample_presentations', 'best_round', 'seen_validation_best_round')
PIDFD_HELPER_SHA = 'd05e3b0198f2fc482ce4370effbb311a4e37467af8bbde9461bbe96109d86a40'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def durable_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.incoming')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    sync_directory(path.parent)


def load_pidfd_helper():
    path = Path(__file__).resolve().with_name('resource_controller.py')
    require(sha(path) == PIDFD_HELPER_SHA, 'REGISTERED_PIDFD_COMPAT_HELPER_REQUIRED')
    spec = importlib.util.spec_from_file_location('checkpoint_storage_pidfd_helper', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def exchange(first, second):
    """Both namespace entries reside on one filesystem, without a missing gap."""
    require(sys.platform == 'linux' and os.uname().machine == 'x86_64'
            and ctypes.sizeof(ctypes.c_void_p) == 8, 'RENAME_EXCHANGE_REQUIRES_LINUX_X86_64')
    libc = ctypes.CDLL(None, use_errno=True)
    call = libc.syscall
    call.argtypes, call.restype = [ctypes.c_long], ctypes.c_long
    result = call(ctypes.c_long(316), ctypes.c_int(-100), ctypes.c_char_p(os.fsencode(first)),
                  ctypes.c_int(-100), ctypes.c_char_p(os.fsencode(second)), ctypes.c_uint(2))
    if result == -1:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    sync_directory(Path(first).parent)


def node(path):
    path = Path(path)
    if not path.exists() and not path.is_symlink():
        return dict(exists=False)
    info = path.lstat()
    return dict(exists=True, device=info.st_dev, inode=info.st_ino, mode=stat.S_IFMT(info.st_mode),
                kind='symlink' if path.is_symlink() else 'directory' if path.is_dir() else 'file',
                target=os.readlink(path) if path.is_symlink() else None)


def same_node(first, second):
    fields = ('device', 'inode', 'mode', 'kind')
    return bool(first.get('exists') and second.get('exists')
                and all(first.get(key) == second.get(key) for key in fields))


def namespace_position(fits, staging, before_fits, before_staging):
    current_fits, current_stage = node(fits), node(staging)
    if same_node(current_fits, before_fits) and same_node(current_stage, before_staging):
        return 'ORIGINAL'
    if same_node(current_fits, before_staging) and same_node(current_stage, before_fits):
        return 'EXCHANGED'
    return 'REQUIRES_INSPECTION'


def inventory(directory):
    directory = Path(directory)
    require(directory.is_dir() and not directory.is_symlink(), 'PHYSICAL_CHECKPOINT_DIRECTORY_REQUIRED')
    files, directories = {}, []
    for parent, subdirs, names in os.walk(directory, followlinks=False):
        parent = Path(parent)
        require(not parent.is_symlink(), 'CHECKPOINT_TREE_SYMLINK_FORBIDDEN')
        for name in subdirs:
            require(not (parent / name).is_symlink(), 'CHECKPOINT_TREE_SYMLINK_FORBIDDEN')
            directories.append((parent / name).relative_to(directory).as_posix())
        for name in names:
            path = parent / name
            before = path.lstat()
            require(stat.S_ISREG(before.st_mode) and not path.is_symlink(), 'REGULAR_CHECKPOINT_MEMBERS_REQUIRED')
            digest = sha(path)
            after = path.stat()
            require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                    == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns),
                    'CHECKPOINT_CHANGED_DURING_QUIESCENT_MANIFEST')
            files[path.relative_to(directory).as_posix()] = dict(bytes=after.st_size, sha256=digest)
    return dict(files=dict(sorted(files.items())), directories=sorted(directories),
                total_bytes=sum(value['bytes'] for value in files.values()))


def copy_tree(source, destination, manifest):
    source, destination = Path(source), Path(destination)
    destination.mkdir(parents=True, mode=0o700, exist_ok=False)
    for name in manifest['directories']:
        (destination / name).mkdir(parents=True, exist_ok=True)
    for name, proof in manifest['files'].items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with (source / name).open('rb') as incoming, target.open('xb') as output:
            shutil.copyfileobj(incoming, output, 1024 * 1024)
            output.flush()
            os.fsync(output.fileno())
        require(target.stat().st_size == proof['bytes'] and sha(target) == proof['sha256'],
                'CHECKPOINT_COPY_SHA_OR_BYTES_DIFFER')
    for parent, _, _ in os.walk(destination, topdown=False):
        sync_directory(parent)
    require(inventory(destination) == manifest and inventory(source) == manifest,
            'COMPLETE_QUIESCENT_CHECKPOINT_TREE_REQUIRED')


def checkpoint_counters(directory):
    import torch
    result = {}
    for path in sorted(Path(directory).glob('*/last.pt')):
        # These are authenticated, locally generated checkpoint files.
        saved = torch.load(path, map_location='cpu', weights_only=False)
        result[path.parent.name] = {key:saved.get(key) for key in COUNTERS}
    return result


def write_handles(pid, roots):
    """Detect writable descriptors and writable shared file-backed mappings."""
    roots = [str(Path(path).resolve()) for path in roots]
    matches = []
    folder = Path('/proc') / str(pid)
    for fd in (folder / 'fd').iterdir():
        try:
            target = os.readlink(fd).removesuffix(' (deleted)')
            flags_text = (folder / 'fdinfo' / fd.name).read_text()
        except FileNotFoundError:
            continue
        belongs = any(target == root or target.startswith(root + '/') for root in roots)
        flags = next((int(line.split()[1], 8) for line in flags_text.splitlines() if line.startswith('flags:')), None)
        if belongs and flags is not None and flags & os.O_ACCMODE:
            matches.append(dict(kind='writable_fd', fd=int(fd.name), target=target, flags=flags))
    for line in (folder / 'maps').read_text().splitlines():
        values = line.split(None, 5)
        if len(values) == 6 and 'w' in values[1] and values[1].endswith('s'):
            target = values[5].removesuffix(' (deleted)')
            if any(target == root or target.startswith(root + '/') for root in roots):
                matches.append(dict(kind='writable_shared_mapping', target=target, permissions=values[1]))
    return matches


class ProcessReference:
    def __init__(self, pid, role, root, pidfd, journal, *, row=None, expected_parent=None,
                 worker_module=TRAIN_MODULE, scripts=None):
        self.pid, self.role, self.p, self.journal = pid, role, pidfd, journal
        before = pidfd.proc_stat(pid)
        argv = pidfd.argv_for(pid)
        if role == 'worker':
            require(pidfd.module_command(argv, worker_module) and '--row-json' in argv
                    and json.loads(argv[argv.index('--row-json') + 1]) == row
                    and before['ppid'] in expected_parent, 'EXACT_CHECKPOINT_WRITER_ROW_AND_PARENT_REQUIRED')
            require((Path('/proc') / str(pid) / 'cwd').resolve() == Path(root).resolve(), 'TRAINING_WRITER_PROJECT_CWD_REQUIRED')
        else:
            require('--root' in argv and Path(argv[argv.index('--root') + 1]).resolve() == Path(root).resolve(),
                    'COORDINATOR_OR_FINISHER_ROOT_ARGUMENT_REQUIRED')
            expected = 'finish_registered_round.py' if role == 'finisher' else 'resource_controller.py'
            script = next((value for value in argv if Path(value).name == expected), None)
            require(script is not None and scripts is not None, 'EXPECTED_STORAGE_COORDINATOR_SCRIPT_REQUIRED')
            script = Path(script) if Path(script).is_absolute() else (Path('/proc') / str(pid) / 'cwd').resolve() / script
            require(script.resolve() == Path(scripts[role]['path']).resolve()
                    and sha(script) == scripts[role]['sha256'], 'EXACT_AUTHENTICATED_COORDINATOR_SCRIPT_PATH_AND_SHA_REQUIRED')
        self.fd = pidfd.pidfd_open(pid)
        after = pidfd.proc_stat(pid)
        require(after['start_ticks'] == before['start_ticks'], 'STORAGE_PROCESS_PID_REUSED')
        self.identity = dict(after, argv=argv, role=role)
        self.paused_by_us = False
        self.was_stopped = after['state'] in ('T', 't')

    def current(self):
        now = self.p.proc_stat(self.pid)
        require(now['start_ticks'] == self.identity['start_ticks'], 'STORAGE_PROCESS_IDENTITY_CHANGED')
        return now

    def pause(self, *, sleep_window=False, timeout=60):
        if self.current()['state'] == 'Z':
            self.journal('PROCESS_EXITED_BEFORE_STOP_NO_SIGNAL', identity=self.identity)
            return
        if self.was_stopped:
            self.journal('ALREADY_STOPPED_PROCESS_LEFT_OWNED_BY_ORIGINAL_PROTOCOL', identity=self.identity)
            return
        deadline = time.monotonic() + timeout
        if sleep_window:
            while time.monotonic() < deadline:
                now = self.current()
                channel = (Path('/proc') / str(self.pid) / 'wchan').read_text().strip()
                if now['state'] == 'S' and channel in self.p.SLEEP_WAIT_CHANNELS:
                    break
                time.sleep(.03)
            else:
                raise RuntimeError('STORAGE_COORDINATOR_NANOSLEEP_WINDOW_NOT_FOUND')
        self.journal('SIGSTOP_REQUESTED', identity=self.identity, observed=self.current())
        self.p.pidfd_send_signal(self.fd, signal.SIGSTOP)
        self.paused_by_us = True
        while time.monotonic() < deadline:
            now = self.current()
            if now['state'] in ('T', 't'):
                self.journal('SIGSTOP_CONFIRMED_T', identity=self.identity, observed=now)
                return
            time.sleep(.01)
        raise RuntimeError('WORKER_STOP_NOT_CONFIRMED_T_INCLUDING_PENDING_D_STATE')

    def resume(self):
        if not self.paused_by_us:
            return
        self.journal('SIGCONT_REQUESTED', identity=self.identity, observed=self.current())
        self.p.pidfd_send_signal(self.fd, signal.SIGCONT)
        self.paused_by_us = False
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            now = self.current()
            if now['state'] not in ('T', 't'):
                self.journal('SIGCONT_OBSERVED_NOT_T', identity=self.identity, observed=now)
                return
            time.sleep(.01)
        raise RuntimeError('STORAGE_PROCESS_CONTINUATION_NOT_CONFIRMED')

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


class Storage:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.private = self.root / '.cache' / STAGE
        self.fits = self.private / 'fits'
        self.state_path = self.private / 'LOCAL_CHECKPOINT_STORAGE.json'
        self.journal_path = self.private / 'LOCAL_CHECKPOINT_STORAGE_JOURNAL.jsonl'
        self.p = load_pidfd_helper()

    @contextmanager
    def operation_lock(self):
        import fcntl
        self.private.mkdir(parents=True, exist_ok=True)
        with (self.private / 'local_checkpoint_storage.lock').open('a+b') as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError('ANOTHER_CHECKPOINT_STORAGE_OPERATION_IS_ACTIVE') from error
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)

    def scripts(self):
        folder = Path(__file__).resolve().parent
        registered = read(self.root / 'report' / STAGE / 'POST_TRAINING_DRIVER_SPEC.json')
        return dict(coordinator=dict(path=str(folder / 'resource_controller.py'), sha256=PIDFD_HELPER_SHA),
                    finisher=dict(path=str(folder / 'finish_registered_round.py'),
                        sha256=registered['drivers']['finish_registered_round.py']['sha256']))

    def journal(self, event, **fields):
        value = dict(event=event, utc=utc(), unix=time.time(), **fields)
        self.private.mkdir(parents=True, exist_ok=True)
        with self.journal_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())

    def science(self):
        path = self.root / 'report' / STAGE / 'EXPERIMENT_LOCK.json'
        lock = read(path)
        require(len(lock['code_sha256']) == 204, 'EXACT204_UNCHANGED_SCIENTIFIC_FILES_REQUIRED')
        for relative, expected in lock['code_sha256'].items():
            require(sha(self.root / relative) == expected, 'FROZEN_SCIENTIFIC_SOURCE_CHANGED')
        initializations = {relative:sha(self.root / relative) for relative in lock['artifact_sha256']
                           if 'initializations/' in relative}
        require(len(initializations) == 2 and all(lock['artifact_sha256'][name] == digest
                for name, digest in initializations.items()), 'BOTH_ORIGINAL_INITIALIZATIONS_MUST_MATCH')
        registered = read(self.root / 'report' / STAGE / 'POST_TRAINING_DRIVER_SPEC.json')
        drivers = Path(__file__).resolve().parent
        for name, entry in registered['drivers'].items():
            require(sha(drivers / name) == entry['sha256'], 'REGISTERED_POST_TRAINING_DRIVER_CHANGED')
        return dict(lock_sha256=sha(path), code_files=204, initialization_sha256=initializations,
                    post_training_driver_sha256={name:entry['sha256'] for name, entry in registered['drivers'].items()})

    def prepare(self, fast_base, max_tree_bytes, reserve_bytes):
        with self.operation_lock():
            return self._prepare(fast_base, max_tree_bytes, reserve_bytes)

    def _prepare(self, fast_base, max_tree_bytes, reserve_bytes):
        require(max_tree_bytes > 0 and reserve_bytes > 0, 'POSITIVE_STORAGE_ESTIMATE_AND_RESERVE_REQUIRED')
        require(not self.state_path.exists(), 'EXISTING_STORAGE_PLAN_USE_STATUS_OR_RESTORE')
        require(self.fits.is_dir() and not self.fits.is_symlink(), 'ORIGINAL_PHYSICAL_FITS_REQUIRED')
        proof = self.science()
        fast_base = Path(fast_base).resolve()
        require(fast_base.is_dir() and os.access(fast_base, os.W_OK), 'AUTHORIZED_LOCAL_STORAGE_BASE_REQUIRED')
        require(shutil.disk_usage(fast_base).free >= max_tree_bytes + reserve_bytes,
                'LOCAL_STORAGE_MAX_TREE_PLUS_RESERVE_CAPACITY_REQUIRED')
        target = Path(tempfile.mkdtemp(prefix='pcsa_checkpoint_io_', dir=fast_base))
        require(target.stat().st_uid == os.geteuid() and target.stat().st_dev != self.fits.stat().st_dev,
                'OWNED_DIFFERENT_DEVICE_LOCAL_CHECKPOINT_STORAGE_REQUIRED')
        probe = self.private / ('io_exchange_probe_' + uuid.uuid4().hex)
        probe.mkdir(mode=0o700)
        first, second = probe / 'physical', probe / 'link'
        first.mkdir()
        (first / 'marker').write_bytes(b'OWNED_RENAME_EXCHANGE_PROBE')
        second.symlink_to(target, target_is_directory=True)
        try:
            exchange(first, second)
            require(first.is_symlink() and (second / 'marker').read_bytes() == b'OWNED_RENAME_EXCHANGE_PROBE',
                    'SAME_FILESYSTEM_EXCHANGE_PROBE_FAILED')
            exchange(first, second)
            require(second.is_symlink() and (first / 'marker').exists(), 'EXCHANGE_PROBE_REVERSAL_FAILED')
        finally:
            # These paths contain only the helper's fixed owned probe members.
            for path in (first, second):
                if path.is_symlink():
                    path.unlink()
                elif path.is_dir() and (path / 'marker').is_file():
                    require((path / 'marker').read_bytes() == b'OWNED_RENAME_EXCHANGE_PROBE', 'OWNED_PROBE_MARKER_REQUIRED')
                    (path / 'marker').unlink()
                    path.rmdir()
            if probe.is_dir() and not any(probe.iterdir()):
                probe.rmdir()
        state = dict(status='PREPARED', version=1, helper_sha256=sha(__file__),
            pidfd_helper_sha256=PIDFD_HELPER_SHA, fast_root=str(target), fast_fits=str(target / 'fits'),
            fits=str(self.fits), max_tree_bytes=max_tree_bytes, reserve_bytes=reserve_bytes,
            science=proof, created_utc=utc(), operations=[])
        durable_json(self.state_path, state)
        self.journal('LOCAL_SSD_PLAN_PREPARED', fast_root=str(target), reserve_bytes=reserve_bytes,
                     max_tree_bytes=max_tree_bytes, original_fits_node=node(self.fits))
        return state

    def pause_writers(self, coordinator_pids, finisher_pid, *, worker_module=TRAIN_MODULE, retry_seconds=.05):
        refs, workers = [], []
        try:
            for pid, role in [(finisher_pid, 'finisher')] + [(pid, 'coordinator') for pid in coordinator_pids]:
                if pid is None or not (Path('/proc') / str(pid)).exists():
                    continue
                ref = ProcessReference(pid, role, self.root, self.p, self.journal, scripts=self.scripts())
                refs.append(ref)
                ref.pause(sleep_window=True)
            controller_paths = [self.private / 'CONTROLLER.json', self.private / 'GENERIC_CONTROLLER.json']
            active = [attempt for path in controller_paths if path.exists()
                      for attempt in read(path)['attempts'] if attempt.get('exit_code') is None]
            primary = read(controller_paths[0]) if controller_paths[0].exists() else {}
            if primary.get('status') == 'RUNNING':
                require(any(ref.role == 'coordinator' and ref.current()['state'] in ('T', 't') for ref in refs),
                        'RUNNING_PRIMARY_REQUIRES_AUTHENTICATED_PAUSED_CURRENT_COORDINATOR')
            if active:
                require(finisher_pid is not None and any(ref.role == 'finisher' for ref in refs),
                        'ACTIVE_TRAINING_REQUIRES_QUIESCENT_FINISHER')
            parents = {ref.pid for ref in refs}
            migration_path = self.private / 'RESOURCE_MIGRATION.json'
            if migration_path.exists() and not read(migration_path).get('old_coordinator_release'):
                previous = read(migration_path)['previous_coordinator']
                try:
                    now = self.p.proc_stat(previous['pid'])
                    require(now['start_ticks'] == previous['start_ticks'] and now['state'] in ('T', 't', 'Z'),
                            'ORIGINAL_RESOURCE_PARENT_IDENTITY_OR_PAUSE_CHANGED')
                    parents.add(previous['pid'])
                except FileNotFoundError:
                    pass
            active_pids = {attempt['pid'] for attempt in active}
            for parent in parents:
                for child in self.p.children_of(parent):
                    if self.p.proc_stat(child)['state'] != 'Z':
                        require(child in active_pids, 'UNTRACKED_LIVE_CHILD_WHILE_STORAGE_COORDINATORS_PAUSED')
            for attempt in active:
                now = self.p.proc_stat(attempt['pid'])
                if now['state'] == 'Z':
                    self.journal('ALREADY_EXITED_SOURCE_WORKER_NO_SIGNAL', unit=attempt['unit'], observed=now)
                    continue
                ref = ProcessReference(attempt['pid'], 'worker', self.root, self.p, self.journal,
                    row=attempt['row'], expected_parent=parents, worker_module=worker_module)
                workers.append(ref)
                ref.pause()
                for retry in range(100):
                    handles = write_handles(ref.pid, [self.fits])
                    if not handles:
                        break
                    require(not ref.was_stopped, 'FOREIGN_PAUSED_WORKER_HAS_WRITE_HANDLE')
                    self.journal('WRITABLE_FIT_HANDLE_CONT_RETRY', identity=ref.identity, handles=handles, retry=retry)
                    ref.resume()
                    time.sleep(retry_seconds)
                    ref.pause()
                else:
                    raise RuntimeError('CHECKPOINT_WRITER_NEVER_REACHED_CLOSED_FD_BOUNDARY')
            # Coordinators remain stopped, so their active worker ledger cannot grow.
            for ref in workers:
                require(ref.current()['state'] in ('T', 't', 'Z') and not write_handles(ref.pid, [self.fits]),
                        'ALL_FITS_WRITERS_MUST_BE_T_AND_WITHOUT_WRITABLE_HANDLES')
            require(all(not write_handles(ref.pid, [self.fits]) for ref in refs),
                    'QUIESCENT_COORDINATORS_MUST_NOT_OWN_WRITABLE_FITS_HANDLES')
            return refs, workers
        except BaseException:
            self.resume_all(refs, workers)
            raise

    def resume_all(self, refs, workers):
        failures = []
        for ref in workers + list(reversed(refs)):
            try:
                ref.resume()
            except BaseException as error:
                try:
                    observed = ref.current()
                except BaseException as observation_error:
                    observed = dict(error=repr(observation_error))
                failures.append(dict(pid=ref.pid, identity=ref.identity, observed=observed,
                                     paused_by_us=ref.paused_by_us, error=repr(error)))
            finally:
                ref.close()
        require(not failures, 'SOME_EXACT_PID_CONTINUATIONS_REQUIRE_ENGINEERING_RECOVERY/' + json.dumps(failures))

    def fail_closed(self, state, operation, error, refs, workers, *, secondary=None):
        observed = []
        for ref in workers + refs:
            try:
                current = ref.current()
            except BaseException as observation_error:
                current = dict(error=repr(observation_error))
            observed.append(dict(identity=ref.identity, observed=current, paused_by_us=ref.paused_by_us))
        failure = dict(operation=operation, primary_error=repr(error), secondary_error=repr(secondary),
            fits_node=node(self.fits), process_observations=observed, utc=utc(),
            recovery_requires_namespace_and_exact_PID_inspection=True)
        state.update(status='FAIL_CLOSED_ENGINEERING_RECOVERY_REQUIRED', failure=failure)
        try:
            durable_json(self.state_path, state)
        except BaseException:
            durable_json(Path(state['fast_root']) / 'IO_FAILURE_FALLBACK.json', state)
        return failure

    def transfer(self, operation, coordinator_pids, finisher_pid, *, fail_after_exchange=False):
        with self.operation_lock():
            return self._transfer(operation, coordinator_pids, finisher_pid, fail_after_exchange=fail_after_exchange)

    def _transfer(self, operation, coordinator_pids, finisher_pid, *, fail_after_exchange=False):
        state = read(self.state_path)
        require(state['helper_sha256'] == sha(__file__), 'STORAGE_HELPER_IDENTITY_CHANGED')
        require(operation in ('migrate', 'restore'), 'REGISTERED_STORAGE_OPERATION_REQUIRED')
        require(state['science'] == self.science(), 'SCIENTIFIC_IDENTITIES_CHANGED_BEFORE_STORAGE_OPERATION')
        fast = Path(state['fast_fits'])
        moving_to_ssd = operation == 'migrate'
        if moving_to_ssd:
            require(state['status'] in ('PREPARED', 'ROLLED_BACK_BEFORE_RESUME') and not self.fits.is_symlink(),
                    'INITIAL_PHYSICAL_FITS_REQUIRED')
            destination = fast
            if destination.exists():
                require(state['status'] == 'ROLLED_BACK_BEFORE_RESUME', 'FRESH_EMPTY_LOCAL_TARGET_REQUIRED')
                destination = fast.parent / ('fits_retry_' + uuid.uuid4().hex)
                state['fast_fits'] = str(destination)
                durable_json(self.state_path, state)
        else:
            require(self.fits.is_symlink() and self.fits.resolve() == fast.resolve(), 'REGISTERED_ACTIVE_LOCAL_FITS_REQUIRED')
            destination = self.private / ('fits_restore_' + uuid.uuid4().hex)
        if finisher_pid is None:
            finish = read(self.private / 'FINISH_STATUS.json')
            require(finish['status'] == 'COMPLETE_REGISTERED_SOURCE_AND_TARGET_EVALUATION',
                    'OMITTED_FINISHER_PID_REQUIRES_COMPLETED_DRAINED_RESEARCH')
        refs, workers = self.pause_writers(coordinator_pids, finisher_pid)
        switched, resume_issued = False, False
        staging = None
        current_operation = dict(operation=operation, started_utc=utc(), resumed_any_worker=False)
        try:
            source = self.fits if moving_to_ssd else fast
            manifest = inventory(source)
            require(manifest['total_bytes'] <= state['max_tree_bytes'], 'REGISTERED_MAXIMUM_FITS_TREE_SIZE_EXCEEDED')
            require(shutil.disk_usage(destination.parent).free >= manifest['total_bytes'] + state['reserve_bytes'],
                    'DESTINATION_COPY_AND_RESERVED_SPACE_REQUIRED')
            counters = checkpoint_counters(source)
            copy_tree(source, destination, manifest)
            copied_counters = checkpoint_counters(destination)
            require(copied_counters == counters, 'COPIED_LAST_CHECKPOINT_COUNTERS_DIFFER')
            if moving_to_ssd:
                staging = self.private / ('fits_original_' + uuid.uuid4().hex)
                staging.symlink_to(destination, target_is_directory=True)
            else:
                staging = destination
            current_operation.update(manifest=manifest, checkpoint_counters=counters,
                post_copy_checkpoint_counters=copied_counters, checkpoint_counter_replay_identical=True,
                source_node=node(self.fits), staging_node=node(staging), staging=str(staging),
                destination=str(destination), paused_processes=[ref.identity for ref in workers + refs])
            state['operations'].append(current_operation)
            state['status'] = 'EXCHANGE_PREPARED'
            durable_json(self.state_path, state)
            self.journal('EXCHANGE_PREPARED_DURABLE', operation=operation, fits_node=node(self.fits),
                         staging_node=node(staging), manifest_sha256=sha_json(manifest))
            exchange(self.fits, staging)
            switched = True
            require(namespace_position(self.fits, staging, current_operation['source_node'],
                    current_operation['staging_node']) == 'EXCHANGED', 'EXACT_EXCHANGED_DEVICE_INODE_MODE_IDENTITIES_REQUIRED')
            if moving_to_ssd:
                require(self.fits.is_symlink() and self.fits.resolve() == destination.resolve()
                        and inventory(staging) == manifest, 'MIGRATION_EXCHANGE_TOPOLOGY_OR_BACKUP_DIFFERS')
            else:
                require(not self.fits.is_symlink() and inventory(self.fits) == manifest
                        and staging.is_symlink(), 'RESTORE_EXCHANGE_TOPOLOGY_DIFFERS')
            require(checkpoint_counters(self.fits) == counters and self.science() == state['science'],
                    'POST_EXCHANGE_CHECKPOINT_COUNTERS_OR_SCIENCE_DIFFER')
            self.journal('EXCHANGE_CONFIRMED_BEFORE_ANY_CONT', operation=operation,
                         fits_node=node(self.fits), staging_node=node(staging))
            if fail_after_exchange:
                raise RuntimeError('SYNTHETIC_FAILURE_AFTER_EXCHANGE_BEFORE_CONT')
            # This marker is persisted before the first CONT. Its conservative
            # value forbids exchanging an obsolete backup back into service.
            current_operation['resumed_any_worker'] = True
            current_operation['completed_before_resume_utc'] = utc()
            state['status'] = 'ACTIVE_LOCAL_SSD' if moving_to_ssd else 'RESTORED_PHYSICAL_FITS'
            durable_json(self.state_path, state)
            resume_issued = True
            if not moving_to_ssd:
                require(staging.is_symlink() and staging.resolve() == fast.resolve(), 'ONLY_REGISTERED_RESTORE_SYMLINK_CAN_BE_REMOVED')
                staging.unlink()
                sync_directory(staging.parent)
            resume_refs, resume_workers = refs, workers
            refs, workers = [], []
            try:
                self.resume_all(resume_refs, resume_workers)
            except BaseException as resume_error:
                self.fail_closed(state, operation, resume_error, resume_refs, resume_workers)
                raise
            self.journal('STORAGE_OPERATION_ALL_OWNED_PROCESSES_RESUMED', operation=operation,
                         fits_node=node(self.fits), old_backups_are_obsolete_after_cont=moving_to_ssd)
            return state
        except BaseException as error:
            try:
                self.journal('STORAGE_OPERATION_FAILURE', operation=operation, error=repr(error),
                             switched=switched, resume_issued=resume_issued, fits_node=node(self.fits))
            except BaseException as journal_error:
                self.fail_closed(state, operation, error, refs, workers, secondary=journal_error)
                raise RuntimeError('FAIL_CLOSED_STORAGE_FAILURE_JOURNAL_UNAVAILABLE') from error
            if staging is not None and 'source_node' in current_operation:
                position = namespace_position(self.fits, staging, current_operation['source_node'],
                                              current_operation['staging_node'])
                if position == 'REQUIRES_INSPECTION' and not resume_issued:
                    self.fail_closed(state, operation, error, refs, workers)
                    raise RuntimeError('FAIL_CLOSED_AMBIGUOUS_EXCHANGE_TOPOLOGY') from error
                switched = position == 'EXCHANGED'
            if switched and not resume_issued:
                try:
                    exchange(self.fits, staging)
                except BaseException as rollback_error:
                    self.fail_closed(state, operation, error, refs, workers, secondary=rollback_error)
                    raise RuntimeError('FAIL_CLOSED_ROLLBACK_IO_FAILURE') from error
                switched = False
                state['status'] = 'ROLLED_BACK_BEFORE_RESUME' if moving_to_ssd else 'ACTIVE_LOCAL_SSD'
                current_operation['rolled_back_before_resume'] = True
                if staging.is_symlink():
                    staging.unlink()
                durable_json(self.state_path, state)
                self.journal('EXCHANGE_ROLLED_BACK_BEFORE_ANY_CONT', fits_node=node(self.fits))
            if not switched and not resume_issued:
                if staging is not None and staging.is_symlink():
                    require(staging.resolve() == destination.resolve(), 'OWNED_UNCOMMITTED_STAGING_LINK_REQUIRED')
                    staging.unlink()
                state['status'] = 'ROLLED_BACK_BEFORE_RESUME' if moving_to_ssd else 'ACTIVE_LOCAL_SSD'
                durable_json(self.state_path, state)
            if refs or workers:
                resume_refs, resume_workers = refs, workers
                refs, workers = [], []
                try:
                    self.resume_all(resume_refs, resume_workers)
                except BaseException as resume_error:
                    self.fail_closed(state, operation, error, resume_refs, resume_workers, secondary=resume_error)
                    raise RuntimeError('FAIL_CLOSED_SOME_PROCESSES_REQUIRE_EXACT_PID_CONTINUATION') from error
            raise

    def status(self):
        state = read(self.state_path)
        fast_root = Path(state['fast_root'])
        available = shutil.disk_usage(fast_root).free
        observed_topology = 'NO_EXCHANGE_OPERATION_RECORDED'
        if state['operations']:
            last = state['operations'][-1]
            current_fits, current_stage = node(self.fits), node(last['staging'])
            def identity(value):
                return tuple(value.get(key) for key in ('device', 'inode', 'mode', 'kind'))
            if identity(current_fits) == identity(last['source_node']) and identity(current_stage) == identity(last['staging_node']):
                observed_topology = 'ORIGINAL_NAMESPACE_TOPOLOGY'
            elif identity(current_fits) == identity(last['staging_node']) and identity(current_stage) == identity(last['source_node']):
                observed_topology = 'EXCHANGED_NAMESPACE_TOPOLOGY'
            elif (state['status'] == 'RESTORED_PHYSICAL_FITS' and current_fits.get('kind') == 'directory'
                  and identity(current_fits) == identity(last['staging_node']) and not current_stage['exists']):
                observed_topology = 'RESTORED_PHYSICAL_DIRECTORY_STAGING_SYMLINK_REMOVED'
            elif (state['status'] == 'ROLLED_BACK_BEFORE_RESUME'
                  and identity(current_fits) == identity(last['source_node']) and not current_stage['exists']):
                observed_topology = 'ROLLED_BACK_ORIGINAL_DIRECTORY_STAGING_SYMLINK_REMOVED'
            else:
                observed_topology = 'TOPOLOGY_REQUIRES_ENGINEERING_INSPECTION'
        return dict(status=state['status'], fits_node=node(self.fits), fast_fits_node=node(state['fast_fits']),
                    local_free_bytes=available, reserve_bytes=state['reserve_bytes'],
                    needs_safe_restore=available < state['reserve_bytes'],
                    observed_namespace_topology=observed_topology,
                    operations=len(state['operations']), scientific_code_changes=0,
                    background_mirror_processes_started=0)


def sha_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('prepare', 'migrate', 'restore', 'status'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--fast-base', type=Path, default=Path('/tmp'))
    parser.add_argument('--max-tree-bytes', type=int, default=1536 * 1024 * 1024)
    parser.add_argument('--reserve-bytes', type=int, default=1024 * 1024 * 1024)
    parser.add_argument('--coordinator-pids', type=int, nargs='*', default=[])
    parser.add_argument('--finisher-pid', type=int)
    args = parser.parse_args()
    require(sys.platform == 'linux', 'CHECKPOINT_STORAGE_REPAIR_REQUIRES_LINUX')
    require(args.reserve_bytes >= 1024 * 1024 * 1024, 'PRODUCTION_LOCAL_STORAGE_RESERVE_AT_LEAST_ONE_GIB')
    storage = Storage(args.root)
    if args.operation == 'prepare':
        result = storage.prepare(args.fast_base, args.max_tree_bytes, args.reserve_bytes)
    elif args.operation in ('migrate', 'restore'):
        result = storage.transfer(args.operation, args.coordinator_pids, args.finisher_pid)
    else:
        result = storage.status()
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))

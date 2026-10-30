"""Private, opt-in recovery of confirmed RUN_STATUS replace interruptions.

Frozen scientific modules and LOCK are never edited. The only installed
compatibility hook retries PermissionError for the reconstructable status JSON.
Running without --execute cannot start training or a model forward.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import ctypes
from ctypes import wintypes
import json
import msvcrt
import os
from pathlib import Path
import sys
import time
import traceback
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.mamba_flow_fair_confirmation import common as c

EXPECTED_LOCK = 'db0530e2daac9999279ad2965447c9c9bf2d73d6a909fb362d3f7deb26938594'
DELAYS = (.02, .05, .1, .25, .5)


@contextlib.contextmanager
def shared_read_handle(path):
    """Request read/write/delete sharing; OS replacement remains best effort."""
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
        wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = (wintypes.HANDLE,)
    close.restype = wintypes.BOOL
    handle = create(str(Path(path).resolve()), 0x80000000, 0x1 | 0x2 | 0x4,
        None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield handle, kernel
    finally:
        close(handle)


def read_hot_json(path):
    """Read one complete JSON version without denying FILE_SHARE_DELETE."""
    with shared_read_handle(path) as (handle, kernel):
        read = kernel.ReadFile
        read.argtypes = (wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID)
        read.restype = wintypes.BOOL
        result = []
        buffer = ctypes.create_string_buffer(65536)
        count = wintypes.DWORD()
        while True:
            if not read(handle, buffer, len(buffer), ctypes.byref(count), None):
                raise ctypes.WinError(ctypes.get_last_error())
            if not count.value:
                break
            result.append(buffer.raw[:count.value])
    return json.loads(b''.join(result).decode('utf-8-sig'))


def telemetry_writer(original, telemetry_path, event_directory, delays=DELAYS, sleeper=time.sleep):
    telemetry_path = Path(telemetry_path).resolve()
    events = []

    def write(path, value, **kwargs):
        if Path(path).resolve() != telemetry_path:
            return original(path, value, **kwargs)
        failures = []
        payload_sha = c.canonical_sha(value)
        for attempt in range(len(delays)+1):
            try:
                answer = original(path, value, **kwargs)
            except PermissionError as error:
                failures.append(dict(attempt=attempt+1, error_type=type(error).__name__,
                    private_error=str(error)))
                if attempt < len(delays):
                    sleeper(delays[attempt])
                    continue
                outcome = 'TELEMETRY_DROPPED_REBUILDABLE'
                answer = None
            else:
                if not failures:
                    return answer
                outcome = 'TELEMETRY_WRITE_RECOVERED'
            event = dict(status=outcome, attempts=attempt+1, retry_count=attempt,
                failures=failures, payload_sha256=payload_sha, original_payload=copy.deepcopy(value),
                original_kwargs=kwargs, target='RUN_STATUS.json', recorded_unix=c.now(),
                scientific_artifact_exceptions_suppressed=False)
            events.append(event)
            # Unique private event names do not replace a hot/public file.
            event_path = Path(event_directory)/(str(time.time_ns())+'_'+uuid.uuid4().hex[:8]+'.json')
            original(event_path, event)
            print(outcome, 'attempts', attempt+1, 'payload_sha256', payload_sha, flush=True)
            return answer
    return write, events


def permitted_status_failure(private, public, unit):
    c.require(private.get('unit') == public.get('unit') == unit, 'INCIDENT_UNIT_IDENTITY_CHANGED')
    trace = private.get('traceback', '')
    text = private.get('error', '')
    c.require(public.get('error_type') == 'PermissionError'
        and 'PermissionError' in trace and 'driver.py' in trace
        and "status('SOURCE_TRAINING'" in trace
        and 'RUN_STATUS.json' in trace and 'os.replace' in trace
        and 'RUN_STATUS.json' in text
        and 'NONFINITE' not in trace, 'ONLY_CONFIRMED_STATUS_PERMISSION_INCIDENT_CAN_RECOVER')


def selftest():
    import tempfile
    with tempfile.TemporaryDirectory(prefix='telemetry_io_', dir=c.PRIVATE) as temporary:
        root = Path(temporary)
        target = root/'RUN_STATUS.json'
        payload = dict(status='SYNTHETIC', updates=7, nested=dict(value=3))
        original = c.write
        seen, waits = [], []
        def flaky(path, value, **kwargs):
            if Path(path).resolve() == target.resolve():
                seen.append((copy.deepcopy(value), dict(kwargs)))
                if len(seen) < 3:
                    raise PermissionError(5, 'SYNTHETIC_SHARING_VIOLATION')
            return original(path, value, **kwargs)
        wrapped, events = telemetry_writer(flaky, target, root/'events', delays=(.01, .02), sleeper=waits.append)
        wrapped(target, payload)
        assert len(seen) == 3 and waits == [.01, .02]
        assert all(value == payload and kwargs == {} for value, kwargs in seen)
        assert original is c.write and c.read(target) == payload
        assert events[0]['status'] == 'TELEMETRY_WRITE_RECOVERED'
        seen.clear()
        def always_denied(path, value, **kwargs):
            if Path(path).resolve() == target.resolve():
                seen.append(copy.deepcopy(value))
                raise PermissionError(5, 'SYNTHETIC_ALWAYS_DENIED')
            return original(path, value, **kwargs)
        wrapped, events = telemetry_writer(always_denied, target, root/'events', delays=(0., 0.), sleeper=lambda _: None)
        wrapped(target, payload)
        assert seen == [payload]*3 and events[0]['status'] == 'TELEMETRY_DROPPED_REBUILDABLE'
        assert events[0]['retry_count'] == 2
        def unrelated_error(path, value, **kwargs):
            raise RuntimeError('SCIENTIFIC_ERROR_MUST_PROPAGATE')
        wrapped, _ = telemetry_writer(unrelated_error, target, root/'events')
        for path in (target, root/'history.json'):
            try:
                wrapped(path, payload)
            except RuntimeError:
                pass
            else:
                raise AssertionError('NON_PERMISSION_ERROR_WAS_SWALLOWED')
        wrapped, _ = telemetry_writer(always_denied, root/'OTHER_STATUS.json', root/'events')
        try:
            wrapped(target, payload)
        except PermissionError:
            pass
        else:
            raise AssertionError('NON_STATUS_PERMISSION_WAS_SWALLOWED')
        assert read_hot_json(target) == payload
        # Requesting FILE_SHARE_DELETE is verified by the explicit CreateFileW
        # flags above. It does not guarantee that os.replace is accepted on
        # this Windows/filesystem/security stack; retain the observed limit.
        held_open_replace_supported = True
        held_open_replace_error = None
        with shared_read_handle(target):
            try:
                original(target, dict(payload, updates=8))
            except PermissionError as error:
                held_open_replace_supported = False
                held_open_replace_error = dict(error_type=type(error).__name__,
                    winerror=getattr(error, 'winerror', None), private_error=str(error))
        # The short-lived reader is now closed; an ordinary write must work.
        original(target, dict(payload, updates=8))
        assert read_hot_json(target)['updates'] == 8
        unit = c.units()[0]
        private = dict(unit=unit, error='[WinError 5] RUN_STATUS.json.tmp -> RUN_STATUS.json',
            traceback="driver.py on_step=status('SOURCE_TRAINING',unit) RUN_STATUS.json os.replace PermissionError")
        public = dict(unit=unit, error_type='PermissionError')
        permitted_status_failure(private, public, unit)
        for pp, uu in ((dict(private, traceback=private['traceback']+' NONFINITE'), public),
                (private, dict(public, error_type='RuntimeError'))):
            try:
                permitted_status_failure(pp, uu, unit)
            except RuntimeError:
                pass
            else:
                raise AssertionError('NONTELEMETRY_INCIDENT_ACCEPTED')
    proof = dict(status='PASS', checks=12, optimizer_attempts=0, model_forwards=0,
        real_data_seen=False, script_sha256=c.sha(__file__),
        exact_payload_and_path_preserved=True, only_status_PermissionError_retried=True,
        nontelemetry_and_nonpermission_exceptions_propagated=True,
        FILE_SHARE_DELETE_flags_requested=True, hot_reader_value_verified=True,
        held_open_os_replace_supported=held_open_replace_supported,
        held_open_os_replace_error=held_open_replace_error,
        ordinary_write_after_reader_close_verified=True,
        atomic_replace_guaranteed_by_reader=False,
        created_unix=c.now())
    c.write(c.PRIVATE/'TELEMETRY_IO_SELFTEST.json', proof)
    print(json.dumps(proof, ensure_ascii=False), flush=True)


def archive_resolved_failure(unit, captured, receipt):
    for role, source in captured['files'].items():
        path = Path(source['path'])
        expected_root = c.PUBLIC if role == 'public' else c.PRIVATE
        destination = expected_root/'resolved_incidents'/(unit['name']+'_'+source['sha256'][:12]+'.json')
        c.require(path.resolve().is_relative_to(expected_root.resolve())
            and destination.resolve().is_relative_to(expected_root.resolve()), 'INCIDENT_MOVE_OUTSIDE_STAGE')
        c.require(c.sha(path) == source['sha256'], 'ORIGINAL_INCIDENT_CHANGED_DURING_RECOVERY')
        destination.parent.mkdir(parents=True, exist_ok=True)
        c.require(not destination.exists(), 'RESOLVED_INCIDENT_ALREADY_ARCHIVED')
        path.replace(destination)
    summary = dict(status='RESOLVED_TELEMETRY_IO_WITHOUT_NEW_TRAJECTORY', unit=unit,
        original_public_failure_sha256=captured['files']['public']['sha256'],
        original_private_failure_sha256=captured['files']['private']['sha256'],
        selected_checkpoint_sha256=receipt['selected_checkpoint_sha256'],
        successful_updates_completed=receipt['optimizer_updates'],
        recovery_accounting=receipt['recovery_accounting'],
        scientific_code_or_protocol_changed=False, seed_changed=False,
        original_incident_bytes_retained=True, resolved_unix=c.now())
    c.write(c.PUBLIC/'resolved_incidents'/(unit['name']+'_resolution.json'), summary)


def execute(former_pid, allowed_units):
    import psutil
    from scripts.mamba_flow_fair_confirmation import driver, data, train
    c.require(c.sha(c.LOCK) == EXPECTED_LOCK, 'FROZEN_FAIR_LOCK_CHANGED')
    driver.verify_lock()
    # This check is to be run from the host/escalated process view. The byte
    # lock below independently prevents overlap even in a restricted PID view.
    c.require(former_pid is not None and not psutil.pid_exists(int(former_pid)), 'FORMER_DRIVER_STILL_RUNNING')
    handle = (c.PRIVATE/'SINGLE_DRIVER.lock').open('a+b')
    handle.seek(0)
    if not handle.read(1):
        handle.write(b'0')
        handle.flush()
    handle.seek(0)
    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    original_write = c.write
    record = None
    try:
        driver.verify_lock()
        previous = read_hot_json(c.PRIVATE/'LIVE_EXECUTION.json')
        c.require(int(previous['pid']) == int(former_pid) and previous['status'] != 'RUNNING',
            'FORMER_DRIVER_HAS_NOT_RECORDED_EXIT')
        units = {u['name']: u for u in c.units()}
        c.require(set(allowed_units) <= set(units) and allowed_units, 'EXPLICIT_KNOWN_RECOVERY_UNITS_REQUIRED')
        failures = {p.stem: p for p in (c.PUBLIC/'failures').glob('*.json')}
        c.require(set(failures) == set(allowed_units), 'UNAPPROVED_OR_UNRESOLVED_FAILURE_SCOPE')
        c.require(not (c.PUBLIC/'SOURCE_SELECTION_SEAL.json').exists()
            and not (c.PUBLIC/'TARGET_RESULTS.json').exists(), 'RECOVERY_MUST_PRECEDE_NEW_TARGET_READOUT')
        before_begins = sorted(p.parent.name for p in (c.PRIVATE/'fits').glob('*/BEGIN.json'))
        c.require(set(before_begins) == set(units), 'ALL12_ORIGINAL_TRAJECTORIES_MUST_ALREADY_BE_STARTED')
        for name, unit in units.items():
            if name not in failures:
                result = c.read(c.PUBLIC/'fits'/(name+'.json'))
                c.require(result['status'] == 'COMPLETE' and result['lock_sha256'] == EXPECTED_LOCK,
                    'UNFAILED_SOURCE_TRAJECTORY_NOT_COMPLETE')
        incidents = {}
        for name in allowed_units:
            unit = units[name]
            private_path, public_path = c.PRIVATE/'failures'/(name+'.json'), failures[name]
            private, public = c.read(private_path), c.read(public_path)
            permitted_status_failure(private, public, unit)
            c.require((c.PRIVATE/'fits'/name/'last.pt').exists(), 'RECOVERY_REQUIRES_ORIGINAL_DURABLE_SNAPSHOT')
            incidents[name] = dict(files=dict(private=dict(path=str(private_path), sha256=c.sha(private_path)),
                public=dict(path=str(public_path), sha256=c.sha(public_path))), original_unit=unit)
        original_write(c.PRIVATE/'execution_history'/f'driver_{former_pid}_original_exit.json', previous)
        wrapped, events = telemetry_writer(original_write, c.PUBLIC/'RUN_STATUS.json', c.PRIVATE/'telemetry_io_incidents')
        c.write = wrapped
        record = dict(status='RUNNING_TELEMETRY_RECOVERY', pid=os.getpid(), former_pid=former_pid,
            started_unix=c.now(), lock_sha256=EXPECTED_LOCK, launcher_sha256=c.sha(__file__),
            single_driver_lock_held=True, recovered_original_trajectory_names=allowed_units,
            scientific_functions_monkeypatched=False, only_reconstructable_status_writer_wrapped=True)
        c.write(c.PRIVATE/'LIVE_EXECUTION.json', record)
        c.write(c.PRIVATE/'TELEMETRY_RECOVERY_INCIDENT_IDENTITIES.json', incidents)
        driver.settings()
        for name in allowed_units:
            unit = units[name]
            driver.verify_lock()
            tr, va = data.load(unit['fold'], 'train'), data.load(unit['fold'], 'val')
            result = train.fit(unit, tr, va, EXPECTED_LOCK,
                on_validation=lambda u, row: driver.status('SOURCE_TRAINING', u['name'], row),
                on_step=lambda u, row: driver.status('SOURCE_TRAINING', u['name'], row)
                    if row['attempt'] % 10 == 0 else None)
            c.require(result['status'] == 'COMPLETE', 'RECOVERED_TRAJECTORY_NOT_COMPLETE')
            archive_resolved_failure(unit, incidents[name], result)
            del tr, va
        c.require(sorted(p.parent.name for p in (c.PRIVATE/'fits').glob('*/BEGIN.json')) == before_begins,
            'RECOVERY_CREATED_AN_EXTRA_TRAJECTORY')
        driver.verify_lock()
        result = driver.run_all()
        record.update(status='EXITED_SUCCESS', result_status=result['status'], finished_unix=c.now(),
            telemetry_incident_count=len(events), new_logical_trajectory_count=0)
        c.write(c.PRIVATE/'LIVE_EXECUTION.json', record)
        print('FINITE_FAIR_STUDY_RETURNED', result['status'], flush=True)
    except BaseException as error:
        if record is not None:
            record.update(status='EXITED_EXCEPTION', error_type=type(error).__name__,
                private_error=str(error), finished_unix=c.now())
            c.write(c.PRIVATE/'LIVE_EXECUTION.json', record)
        traceback.print_exc()
        raise
    finally:
        c.write = original_write
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        handle.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--selftest', action='store_true')
    parser.add_argument('--read-hot-json')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--former-pid', type=int)
    parser.add_argument('--recover-unit', action='append', default=[])
    args = parser.parse_args()
    if args.selftest:
        selftest()
    elif args.read_hot_json:
        print(json.dumps(read_hot_json(args.read_hot_json), ensure_ascii=False), flush=True)
    elif args.execute:
        execute(args.former_pid, args.recover_unit)
    else:
        print('PLAN_ONLY: wait for the original driver exit; host/escalated view required; '
            'acquire SINGLE_DRIVER.lock; authenticate status-only PermissionError incidents; '
            'resume existing checkpoint/journal; archive original failure bytes only after COMPLETE; '
            'invoke unchanged locked driver for source seal, target, replay and report.', flush=True)


if __name__ == '__main__':
    main()

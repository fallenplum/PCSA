"""Real Linux parent/child fixtures for coordinator-only resource adoption."""
from __future__ import annotations

import copy
import errno
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('fdg_resource_tested', HERE / 'resource_controller.py')
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
FIXTURE_RESULTS = []

WORKER_CODE = '''import argparse,json,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--row-json');a=p.parse_args();row=json.loads(a.row_json)
while not Path(row['go_file']).exists():time.sleep(.01)
time.sleep(.05 if row['code']==0 else .1)
sys.exit(row['code'])
'''

PARENT_CODE = '''import argparse,json,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--state');p.add_argument('--go');a=p.parse_args()
children=[];attempts=[]
for index,code in enumerate((0,3)):
 row={'unit':'SYNTHETIC_'+str(index),'code':code,'go_file':a.go}
 child=subprocess.Popen([sys.executable,'-u','-m','resource_fixture_worker','--row-json',json.dumps(row)])
 children.append(child)
 attempts.append({'unit':row['unit'],'row':row,'gpu':index,'lane':0,'pid':child.pid,'started_unix':time.time(),'exit_code':None})
state={'status':'RUNNING','attempts':attempts,'choices':{},'lock_sha256':'SYNTHETIC_LOCK','active_workers':2}
Path(a.state).write_text(json.dumps(state))
while True:time.sleep(30)
'''


@unittest.skipUnless(sys.platform == 'linux', 'requires real Linux pidfd and /proc')
class ResourceMigrationChecks(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='resource_migration_synthetic_', dir=HERE))
        self.private, self.public = self.root / 'private', self.root / 'public'
        self.private.mkdir()
        self.public.mkdir()
        (self.root / 'resource_fixture_parent.py').write_text(PARENT_CODE)
        (self.root / 'resource_fixture_worker.py').write_text(WORKER_CODE)
        self.state_path = self.private / 'CONTROLLER.json'
        self.go = self.root / 'go.txt'
        env = os.environ.copy()
        env['PYTHONPATH'] = str(self.root)
        self.parent = subprocess.Popen([sys.executable, '-u', '-m', 'resource_fixture_parent',
            '--state', str(self.state_path), '--go', str(self.go)], cwd=self.root, env=env,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        deadline = time.monotonic() + 10
        while not self.state_path.exists() and time.monotonic() < deadline:
            self.assertIsNone(self.parent.poll())
            time.sleep(.01)
        self.assertTrue(self.state_path.exists())
        self.reference = r.ParentReference(self.parent.pid, self.root, 'resource_fixture_parent')
        self.c = types.SimpleNamespace(ROOT=self.root, PRIVATE=self.private, PUBLIC=self.public,
            read=r.read, write=r.write, sha=r.sha, unit_name=lambda row:row['unit'],
            fit_path=lambda row:self.public / 'fits' / (row['unit'] + '.json'))

    def tearDown(self):
        self.go.write_text('go')
        if self.reference is not None:
            if not self.reference.released:
                self.reference.resume()
        if self.parent.poll() is None:
            self.parent.terminate()
        self.parent.wait(timeout=10)
        if self.parent.stderr is not None:
            self.parent.stderr.close()
        if self.reference is not None:
            self.reference.close()
        assert self.root.parent == HERE and self.root.name.startswith('resource_migration_synthetic_')
        # The only descendants are two tiny fixture workers that finish after go.
        time.sleep(.2)
        shutil.rmtree(self.root)

    def test_01_live_adoption_reads_true_zero_and_three_exit_and_never_respawns(self):
        payload, state, identities, events = r.freeze_snapshot(self.c, self.reference,
            worker_module='resource_fixture_worker', wait_seconds=5)
        original = copy.deepcopy(state['attempts'])
        self.assertEqual(len(identities), 2)
        self.assertIn(r.proc_stat(self.parent.pid)['state'], ('T', 't'))
        self.assertEqual(set(identities), r.children_of(self.parent.pid))
        migration = dict(status='SYNTHETIC_FROZEN', original_controller_sha256=r.sha_bytes(payload))
        r.write(self.private / 'RESOURCE_MIGRATION.json', migration)
        self.go.write_text('go')
        planner = types.SimpleNamespace(
            source_plan=lambda choices, predicate:([attempt['row'] for attempt in original], []),
            read_complete=lambda row:None)
        with patch.object(r.subprocess, 'Popen', side_effect=AssertionError('DUPLICATE_WORKER_SPAWN')):
            result = r.coordinate(self.c, planner, self.reference, state, identities,
                                  [0, 1, 6, 2, 4, 7], 4, migration, poll_seconds=.02)
        self.assertEqual(len(result['attempts']), 2)
        self.assertEqual([attempt['exit_code'] for attempt in result['attempts']], [0, 3])
        self.assertEqual([attempt['started_unix'] for attempt in result['attempts']],
                         [attempt['started_unix'] for attempt in original])
        r.preserve_attempt_prefix(original, result['attempts'])
        self.assertTrue(self.reference.released)
        self.assertEqual(self.parent.wait(timeout=5), -signal.SIGTERM)
        self.assertEqual(migration['old_coordinator_release']['training_workers_signaled'], 0)
        self.assertEqual([row['raw_wait_status'] for row in
            migration['old_coordinator_release']['adopted_worker_exit_observations']], [0, 3 << 8])
        FIXTURE_RESULTS.append(dict(case='live_zero_three', real_child_exit_codes=[0,3],
            pidfd_open_backend=self.reference.identity['pidfd_open_backend'],
            pidfd_signal_backend=self.reference.identity['pidfd_signal_backend'],
            old_coordinator_exit_code=-signal.SIGTERM, duplicate_spawns=0,
            original_attempt_count=2, final_attempt_count=2,
            original_started_unix_preserved=True, worker_signals=0,
            consistent_snapshot_sha256=r.sha_bytes(payload), freeze_events=events))

    def test_02_extra_unrecorded_child_refuses_migration_and_resumes_old_parent(self):
        original = r.read(self.state_path)
        stale = copy.deepcopy(original)
        stale['attempts'] = stale['attempts'][:1]
        r.write(self.state_path, stale)
        with self.assertRaisesRegex(RuntimeError, 'THREE_FREEZE_WINDOWS_FAILED_OLD_COORDINATOR_RESUMED'):
            r.freeze_snapshot(self.c, self.reference, worker_module='resource_fixture_worker', wait_seconds=5)
        self.assertFalse(self.reference.stopped)
        self.assertNotIn(r.proc_stat(self.parent.pid)['state'], ('T', 't'))
        self.assertIsNone(self.parent.poll())
        self.assertEqual(len(r.children_of(self.parent.pid)), 2)
        FIXTURE_RESULTS.append(dict(case='extra_unrecorded_child', migration_refused=True,
            pidfd_open_backend=self.reference.identity['pidfd_open_backend'],
            pidfd_signal_backend=self.reference.identity['pidfd_signal_backend'],
            old_coordinator_resumed=True, workers_still_owned_by_old_parent=2, worker_signals=0))

    def test_03_attempt_prefix_rewrite_is_rejected(self):
        original = r.read(self.state_path)['attempts']
        altered = copy.deepcopy(original)
        altered[0]['started_unix'] += 1
        with self.assertRaisesRegex(ValueError, 'STARTED_UNIX_WAS_REWRITTEN'):
            r.preserve_attempt_prefix(original, altered)
        altered = copy.deepcopy(original)
        altered.append(dict(unit='SYNTHETIC_NEW', started_unix=1))
        r.preserve_attempt_prefix(original, altered)


class RawSyscallResourceMigrationChecks(ResourceMigrationChecks):
    """Run the same real fixtures with both optional Python APIs hidden."""
    def setUp(self):
        self.compat_patches = [patch.object(r.os, 'pidfd_open', None, create=True),
                               patch.object(r.signal, 'pidfd_send_signal', None, create=True)]
        for replacement in self.compat_patches:
            replacement.start()
        try:
            super().setUp()
        except BaseException:
            for replacement in reversed(self.compat_patches):
                replacement.stop()
            raise
        self.assertEqual(self.reference.identity['pidfd_open_backend'], 'linux_x86_64_syscall434')
        self.assertEqual(self.reference.identity['pidfd_signal_backend'], 'linux_x86_64_syscall424')

    def tearDown(self):
        try:
            super().tearDown()
        finally:
            for replacement in reversed(self.compat_patches):
                replacement.stop()


class PidfdCompatibilityErrors(unittest.TestCase):
    def test_kernel_enosys_is_propagated_without_numeric_pid_signal(self):
        failure = OSError(errno.ENOSYS, 'SYNTHETIC_UNSUPPORTED_KERNEL_PIDFD')
        with patch.object(r.os, 'pidfd_open', None, create=True), \
             patch.object(r.signal, 'pidfd_send_signal', None, create=True), \
             patch.object(r, 'pidfd_syscall', side_effect=failure), \
             patch.object(r.os, 'kill', side_effect=AssertionError('NUMERIC_PID_SIGNAL_FORBIDDEN')):
            for action in (lambda:r.pidfd_open(123), lambda:r.pidfd_send_signal(7, signal.SIGSTOP)):
                with self.assertRaises(OSError) as caught:
                    action()
                self.assertEqual(caught.exception.errno, errno.ENOSYS)

    @unittest.skipUnless(sys.platform == 'linux', 'Linux architecture guard')
    def test_non_x86_64_raw_syscall_abi_is_refused(self):
        with patch.object(r.os, 'uname', return_value=types.SimpleNamespace(machine='aarch64')):
            with self.assertRaisesRegex(ValueError, 'LINUX_X86_64'):
                r.pidfd_syscall(434)


if __name__ == '__main__':
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls) for cls in
        (ResourceMigrationChecks, RawSyscallResourceMigrationChecks, PidfdCompatibilityErrors))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    passed = result.wasSuccessful() and not result.skipped and len(FIXTURE_RESULTS) == 4
    receipt = dict(status='PASS_REAL_LINUX_RESOURCE_ADOPTION_FIXTURE' if passed else 'FAIL_OR_LINUX_FIXTURE_NOT_EXECUTED',
        tests_run=result.testsRun, skipped=len(result.skipped), failures=len(result.failures), errors=len(result.errors),
        real_linux_fixture_executed=sys.platform == 'linux', fixture_results=FIXTURE_RESULTS,
        forced_missing_native_pidfd_APIs_fixture_executed=any(
            row.get('pidfd_open_backend') == 'linux_x86_64_syscall434' for row in FIXTURE_RESULTS),
        real_neural_training_updates=0, real_server_accesses=0, real_training_processes_signaled=0,
        helper_sha256=r.sha(HERE / 'resource_controller.py'), test_sha256=r.sha(Path(__file__)))
    r.write(HERE / 'RESOURCE_CONTROLLER_LINUX_ACCEPTANCE.json', receipt)
    print(json.dumps(receipt))
    raise SystemExit(0 if passed else 1)

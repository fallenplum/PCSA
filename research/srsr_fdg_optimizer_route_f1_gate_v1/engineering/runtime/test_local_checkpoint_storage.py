"""Real Linux I/O fixtures, with JSON counters standing in for opaque weights."""
from __future__ import annotations

import importlib.util
import json
import mmap
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('local_checkpoint_storage_tested', HERE / 'local_checkpoint_storage.py')
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)
FIXTURE_RESULTS = []

COORDINATOR = '''import argparse,json,os,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root');p.add_argument('--mode');a=p.parse_args();root=Path(a.root)
row={'unit':'SYNTHETIC_UNIT','root':a.root,'mode':a.mode}
child=subprocess.Popen([sys.executable,'-u','-m','scripts.srsr_fdg_optimizer_gate_v1.train','--row-json',json.dumps(row)])
state={'status':'RUNNING','attempts':[{'unit':row['unit'],'row':row,'gpu':0,'lane':0,'pid':child.pid,'started_unix':time.time(),'exit_code':None}]}
folder=root/'.cache'/'srsr_fdg_optimizer_route_f1_gate_v1';folder.mkdir(parents=True,exist_ok=True)
(folder/'CONTROLLER.json').write_text(json.dumps(state))
while True:time.sleep(30)
'''

FINISHER = '''import argparse,time
p=argparse.ArgumentParser();p.add_argument('--root');p.parse_args()
while True:time.sleep(30)
'''

WORKER = '''import argparse,json,os,random,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--row-json');a=p.parse_args();row=json.loads(a.row_json);root=Path(row['root'])
fits=root/'.cache'/'srsr_fdg_optimizer_route_f1_gate_v1'/'fits'/'SYNTHETIC_UNIT';fits.mkdir(parents=True,exist_ok=True)
rng=random.Random(77)
state={'round':0,'step':0,'optimizer_updates':0,'value':None}
(fits/'last.pt').write_text(json.dumps(state))
state={'round':1,'step':1,'optimizer_updates':1,'value':rng.random()}
with (fits/'last.pt.incoming').open('w') as stream:
 json.dump(state,stream);stream.flush()
 if row['mode']=='hold_fd':
  (root/'fd_open.ready').write_text(str(os.getpid()))
  while not (root/'fd_release.go').exists():time.sleep(.01)
(root/'incoming_closed.ready').write_text(str(os.getpid()))
while not (root/'rename.go').exists():time.sleep(.01)
os.replace(fits/'last.pt.incoming',fits/'last.pt')
state={'round':1,'step':2,'optimizer_updates':2,'value':rng.random()}
(fits/'last.pt.incoming').write_text(json.dumps(state))
os.replace(fits/'last.pt.incoming',fits/'last.pt')
(root/'finished.ready').write_text(json.dumps({'pid':os.getpid(),'state':state}))
'''


def wait_file(path, timeout=15):
    deadline = time.monotonic() + timeout
    while not Path(path).exists() and time.monotonic() < deadline:
        time.sleep(.01)
    if not Path(path).exists():
        raise RuntimeError('SYNTHETIC_FIXTURE_FILE_NOT_CREATED_' + Path(path).name)


def json_counters(directory):
    return {path.parent.name:{key:json.loads(path.read_text()).get(key) for key in s.COUNTERS}
            for path in Path(directory).glob('*/last.pt')}


@unittest.skipUnless(sys.platform == 'linux', 'requires real Linux process and filesystem semantics')
class LocalStorageFixtures(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='pcsa_io_source_', dir='/tmp'))
        self.fast = Path(tempfile.mkdtemp(prefix='pcsa_io_fixture_fast_', dir='/dev/shm'))
        self.private = self.root / '.cache' / s.STAGE
        self.fits = self.private / 'fits'
        self.fits.mkdir(parents=True)
        package = self.root / 'scripts/srsr_fdg_optimizer_gate_v1'
        package.mkdir(parents=True)
        (package / '__init__.py').write_text('')
        (package.parent / '__init__.py').write_text('')
        (package / 'train.py').write_text(WORKER)
        (self.root / 'resource_controller.py').write_text(COORDINATOR)
        (self.root / 'finish_registered_round.py').write_text(FINISHER)
        self.mode = 'hold_fd' if self._testMethodName == 'test_03_writable_fd_requires_cont_retry_before_copy' else 'closed'
        env = os.environ.copy()
        env['PYTHONPATH'] = str(self.root)
        self.coordinator = subprocess.Popen([sys.executable, str(self.root / 'resource_controller.py'),
            '--root', str(self.root), '--mode', self.mode], cwd=self.root, env=env,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.finisher = subprocess.Popen([sys.executable, str(self.root / 'finish_registered_round.py'),
            '--root', str(self.root)], cwd=self.root, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        wait_file(self.private / 'CONTROLLER.json')
        wait_file(self.root / ('fd_open.ready' if self.mode == 'hold_fd' else 'incoming_closed.ready'))
        self.worker_pid = s.read(self.private / 'CONTROLLER.json')['attempts'][0]['pid']
        self.storage = s.Storage(self.root)
        self.original_start = self.storage.p.proc_stat(self.worker_pid)['start_ticks']
        self.proof = dict(synthetic=True, real_scientific_code_files_verified=0)
        self.science_patch = patch.object(s.Storage, 'science', return_value=self.proof)
        self.counter_patch = patch.object(s, 'checkpoint_counters', side_effect=json_counters)
        self.scripts_patch = patch.object(s.Storage, 'scripts', return_value=dict(
            coordinator=dict(path=str(self.root / 'resource_controller.py'), sha256=s.sha(self.root / 'resource_controller.py')),
            finisher=dict(path=str(self.root / 'finish_registered_round.py'), sha256=s.sha(self.root / 'finish_registered_round.py'))))
        self.science_patch.start()
        self.counter_patch.start()
        self.scripts_patch.start()
        self.storage.prepare(self.fast, 1024 * 1024, 1024 * 1024)

    def tearDown(self):
        (self.root / 'fd_release.go').write_text('release')
        (self.root / 'rename.go').write_text('go')
        # Fixture cleanup targets only the three identities created in setUp.
        for pid in (self.worker_pid, self.coordinator.pid, self.finisher.pid):
            try:
                fd = self.storage.p.pidfd_open(pid)
                self.storage.p.pidfd_send_signal(fd, 18)
                os.close(fd)
            except (ProcessLookupError, FileNotFoundError):
                pass
        for process in (self.coordinator, self.finisher):
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=10)
        self.science_patch.stop()
        self.counter_patch.stop()
        self.scripts_patch.stop()
        assert self.root.parent == Path('/tmp') and self.root.name.startswith('pcsa_io_source_')
        assert self.fast.parent == Path('/dev/shm') and self.fast.name.startswith('pcsa_io_fixture_fast_')
        time.sleep(.2)
        shutil.rmtree(self.root)
        shutil.rmtree(self.fast)

    def migrate(self, **extra):
        return self.storage.transfer('migrate', [self.coordinator.pid], self.finisher.pid, **extra)

    def finish_worker(self):
        (self.root / 'rename.go').write_text('go')
        wait_file(self.root / 'finished.ready')
        completed = s.read(self.root / 'finished.ready')
        self.assertEqual(completed['pid'], self.worker_pid)
        self.assertEqual(self.storage.p.proc_stat(self.worker_pid)['start_ticks'], self.original_start)
        self.assertEqual(completed['state']['optimizer_updates'], 2)
        rng = random.Random(77)
        rng.random()
        self.assertEqual(completed['state']['value'], rng.random())
        return completed

    def test_01_same_pid_continues_closed_incoming_then_restores_latest_tree(self):
        initial = s.inventory(self.fits)
        payload = (self.private / 'CONTROLLER.json').read_bytes()
        self.assertIn('SYNTHETIC_UNIT/last.pt.incoming', initial['files'])
        migrated = self.migrate()
        self.assertTrue(self.fits.is_symlink())
        self.assertEqual(s.inventory(Path(migrated['fast_fits'])), initial)
        self.assertEqual(migrated['operations'][0]['checkpoint_counters']['SYNTHETIC_UNIT']['step'], 0)
        self.finish_worker()
        self.assertEqual(json.loads((self.fits / 'SYNTHETIC_UNIT/last.pt').read_text())['step'], 2)
        restored = self.storage.transfer('restore', [self.coordinator.pid], self.finisher.pid)
        self.assertFalse(self.fits.is_symlink())
        self.assertEqual(restored['status'], 'RESTORED_PHYSICAL_FITS')
        self.assertEqual(json.loads((self.fits / 'SYNTHETIC_UNIT/last.pt').read_text())['step'], 2)
        self.assertFalse(any(path.is_symlink() for path in self.private.rglob('*')))
        self.assertEqual((self.private / 'CONTROLLER.json').read_bytes(), payload)
        self.assertEqual(self.storage.status()['observed_namespace_topology'], 'RESTORED_PHYSICAL_DIRECTORY_STAGING_SYMLINK_REMOVED')
        FIXTURE_RESULTS.append(dict(case='same_pid_pending_atomic_rename_latest_restore',
            same_pid=True, same_start_ticks=True, no_update_replay=True, original_step=0,
            continuation_step=2, restored_step=2, original_ledger_bytes_unchanged=True,
            checkpoint_SHA_copy_exact=True, final_private_tree_symlinks=0))

    def test_02_rollback_before_any_cont_restores_physical_namespace(self):
        before = s.inventory(self.fits)
        with self.assertRaisesRegex(RuntimeError, 'SYNTHETIC_FAILURE_AFTER_EXCHANGE'):
            self.migrate(fail_after_exchange=True)
        self.assertFalse(self.fits.is_symlink())
        self.assertEqual(s.inventory(self.fits), before)
        self.assertEqual(s.read(self.storage.state_path)['status'], 'ROLLED_BACK_BEFORE_RESUME')
        self.assertFalse(any(path.is_symlink() for path in self.private.rglob('*')))
        self.finish_worker()
        FIXTURE_RESULTS.append(dict(case='failure_after_exchange_before_cont', rollback_exact=True,
            original_namespace_physical=True, same_pid_continuation_step=2, no_update_replay=True))

    def test_03_writable_fd_requires_cont_retry_before_copy(self):
        self.assertTrue(s.write_handles(self.worker_pid, [self.fits]))
        errors = []
        def release_after_guard():
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                if self.storage.journal_path.exists() and 'WRITABLE_FIT_HANDLE_CONT_RETRY' in self.storage.journal_path.read_text():
                    (self.root / 'fd_release.go').write_text('release')
                    return
                time.sleep(.01)
            errors.append('FD_RETRY_NOT_OBSERVED')
        release = threading.Thread(target=release_after_guard)
        release.start()
        self.migrate()
        release.join(timeout=20)
        self.assertFalse(errors)
        events = [json.loads(line)['event'] for line in self.storage.journal_path.read_text().splitlines()]
        self.assertIn('WRITABLE_FIT_HANDLE_CONT_RETRY', events)
        self.assertIn('SIGSTOP_CONFIRMED_T', events)
        self.assertIn('SIGCONT_OBSERVED_NOT_T', events)
        self.finish_worker()
        self.storage.transfer('restore', [self.coordinator.pid], self.finisher.pid)
        FIXTURE_RESULTS.append(dict(case='active_writable_fd', copy_refused_until_FD_closed=True,
            exact_pid_CONT_retry=True, continued_step=2, final_physical_fits=True))

    def test_04_shared_writable_mapping_is_detected(self):
        path = self.fits / 'mapping.bin'
        with path.open('w+b') as stream:
            stream.write(b'\0' * mmap.PAGESIZE)
            stream.flush()
            with mmap.mmap(stream.fileno(), mmap.PAGESIZE, access=mmap.ACCESS_WRITE):
                handles = s.write_handles(os.getpid(), [self.fits])
                self.assertTrue(any(row['kind'] == 'writable_shared_mapping' for row in handles))

    def test_05_post_exchange_directory_sync_failure_uses_actual_inode_topology(self):
        before = s.inventory(self.fits)
        real_sync = s.sync_directory
        fired = [False]
        def failing_sync(path):
            if not fired[0] and Path(path) == self.private and self.fits.is_symlink():
                fired[0] = True
                raise OSError(5, 'SYNTHETIC_POST_EXCHANGE_FSYNC_FAILURE')
            return real_sync(path)
        with patch.object(s, 'sync_directory', side_effect=failing_sync):
            with self.assertRaisesRegex(OSError, 'POST_EXCHANGE_FSYNC'):
                self.migrate()
        self.assertTrue(fired[0])
        self.assertFalse(self.fits.is_symlink())
        self.assertEqual(s.inventory(self.fits), before)
        self.assertEqual(s.read(self.storage.state_path)['status'], 'ROLLED_BACK_BEFORE_RESUME')
        self.finish_worker()
        FIXTURE_RESULTS.append(dict(case='post_syscall_fsync_failure_migrate',
            actual_inode_topology_detected=True, rollback_before_cont=True, same_pid_continued=True))

    def test_06_restore_post_exchange_sync_failure_preserves_latest_ssd(self):
        self.migrate()
        self.finish_worker()
        real_sync = s.sync_directory
        fired = [False]
        def failing_sync(path):
            if not fired[0] and Path(path) == self.private and not self.fits.is_symlink():
                fired[0] = True
                raise OSError(5, 'SYNTHETIC_RESTORE_POST_EXCHANGE_FSYNC_FAILURE')
            return real_sync(path)
        with patch.object(s, 'sync_directory', side_effect=failing_sync):
            with self.assertRaisesRegex(OSError, 'RESTORE_POST_EXCHANGE'):
                self.storage.transfer('restore', [self.coordinator.pid], self.finisher.pid)
        self.assertTrue(fired[0])
        self.assertTrue(self.fits.is_symlink())
        self.assertEqual(json.loads((self.fits / 'SYNTHETIC_UNIT/last.pt').read_text())['step'], 2)
        self.storage.transfer('restore', [self.coordinator.pid], self.finisher.pid)
        self.assertFalse(self.fits.is_symlink())
        self.assertEqual(json.loads((self.fits / 'SYNTHETIC_UNIT/last.pt').read_text())['step'], 2)
        FIXTURE_RESULTS.append(dict(case='post_syscall_fsync_failure_restore',
            latest_ssd_preserved=True, final_latest_physical_restore=True, stale_original_backup_not_used=True))

    def test_07_exclusive_operation_lock_refuses_concurrent_transfer(self):
        with self.storage.operation_lock():
            with self.assertRaisesRegex(RuntimeError, 'ANOTHER_CHECKPOINT_STORAGE_OPERATION'):
                self.migrate()

    def test_08_running_primary_cannot_omit_current_coordinator(self):
        with self.assertRaisesRegex(ValueError, 'PAUSED_CURRENT_COORDINATOR'):
            self.storage.transfer('migrate', [], self.finisher.pid)
        self.assertFalse(self.fits.is_symlink())
        self.assertNotIn(self.storage.p.proc_stat(self.finisher.pid)['state'], ('T', 't'))

    def test_09_failed_worker_cont_retains_identity_without_double_close(self):
        original_resume = s.ProcessReference.resume
        fired = [False]
        def failed_once(ref):
            if ref.role == 'worker' and not fired[0]:
                fired[0] = True
                raise RuntimeError('SYNTHETIC_EXACT_WORKER_CONT_FAILURE')
            return original_resume(ref)
        with patch.object(s.ProcessReference, 'resume', failed_once):
            with self.assertRaisesRegex(ValueError, 'EXACT_PID_CONTINUATIONS') as caught:
                self.migrate()
        self.assertNotIn('Bad file descriptor', str(caught.exception))
        self.assertTrue(self.fits.is_symlink())
        state = s.read(self.storage.state_path)
        self.assertEqual(state['status'], 'FAIL_CLOSED_ENGINEERING_RECOVERY_REQUIRED')
        affected = [row for row in state['failure']['process_observations']
                    if row['identity']['pid'] == self.worker_pid]
        self.assertEqual(len(affected), 1)
        self.assertIn(affected[0]['observed']['state'], ('T', 't'))
        self.assertEqual(affected[0]['identity']['start_ticks'], self.original_start)
        # Explicit fixture recovery authenticates the same PID before CONT.
        self.assertEqual(self.storage.p.proc_stat(self.worker_pid)['start_ticks'], self.original_start)
        fd = self.storage.p.pidfd_open(self.worker_pid)
        self.storage.p.pidfd_send_signal(fd, 18)
        os.close(fd)
        self.finish_worker()
        self.storage.transfer('restore', [self.coordinator.pid], self.finisher.pid)
        FIXTURE_RESULTS.append(dict(case='worker_cont_failure', original_error_preserved=True,
            no_double_fd_close=True, paused_PID_identity_retained=True, latest_namespace_not_rolled_back=True))

    def test_10_same_basename_with_wrong_script_sha_is_rejected(self):
        expected = self.storage.scripts()
        expected['finisher']['sha256'] = '0' * 64
        with patch.object(s.Storage, 'scripts', return_value=expected):
            with self.assertRaisesRegex(ValueError, 'SCRIPT_PATH_AND_SHA'):
                self.migrate()
        self.assertFalse(self.fits.is_symlink())


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(LocalStorageFixtures))
    passed = result.wasSuccessful() and not result.skipped and len(FIXTURE_RESULTS) == 6
    receipt = dict(status='PASS_REAL_LINUX_LOCAL_CHECKPOINT_IO_FIXTURES' if passed else 'FAIL_OR_LINUX_FIXTURE_MISSING',
        tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
        fixture_results=FIXTURE_RESULTS, tensor_format='JSON_fixture_counters_with_real_atomic_file_operations',
        real_neural_training_updates=0, real_server_accesses=0, real_models_or_battery_data_read=0,
        scientific_code_files_modified=0, registered_post_training_drivers_modified=0,
        helper_sha256=s.sha(HERE / 'local_checkpoint_storage.py'), test_sha256=s.sha(Path(__file__)))
    durable = HERE / 'LOCAL_CHECKPOINT_STORAGE_LINUX_ACCEPTANCE.json'
    s.durable_json(durable, receipt)
    print(json.dumps(receipt))
    raise SystemExit(0 if passed else 1)

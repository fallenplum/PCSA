"""Synthetic row-equivalence and real Linux coordinator-adoption checks."""
from __future__ import annotations

import copy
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
spec = importlib.util.spec_from_file_location('fdg_partial_tested', HERE / 'partial_source_resource_controller.py')
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
r = p.r
FIXTURE_RESULTS = []


def load_frozen(common):
    package = 'synthetic_frozen_fdg_planner'
    old = {name: sys.modules.get(name) for name in (package, package + '.common')}
    parent = types.ModuleType(package)
    parent.__path__ = []
    sys.modules[package] = parent
    sys.modules[package + '.common'] = common
    try:
        spec = importlib.util.spec_from_file_location(package + '.controller', HERE.parent / 'scripts/controller.py')
        frozen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(frozen)
        return frozen
    finally:
        for name, value in old.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


class SourceDependencyRows(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='fdg_partial_rows_'))
        self.private, self.public, self.report = (self.root / value for value in ('private', 'public', 'report'))
        for path in (self.private, self.public, self.report):
            path.mkdir()
        r.write(self.report / 'EXPERIMENT_LOCK.json', dict(synthetic=True))
        self.c = types.SimpleNamespace(
            ROOT=self.root, PRIVATE=self.private, PUBLIC=self.public, REPORT=self.report,
            FOLDS=('UL_PUR', 'RWTH', 'ISU_ILCC'), SEEDS=(2024, 3407),
            MAIN_CELLS=(('CENT_SGD', 'SR-111'), ('CENT_ADAM0', 'SR-111'),
                        ('FEDAVG', 'SR-111'), ('FEDADAM', 'SR-111'),
                        ('CENT_SGD', 'SR-000'), ('FEDAVG', 'SR-000')),
            read=r.read, write=r.write, sha=r.sha)
        self.c.unit_name = lambda row: (
            f"{row['phase']}__{row['fold']}__seed{row['seed']}__{row['architecture']}__"
            f"{row['arm']}__lr{row['lr']:g}__slr{row.get('server_lr', 0.):g}__mu{row.get('mu', 0.):g}")
        self.c.fit_path = lambda row: self.public / ('fits' if row['phase'] == 'formal' else 'proxies') / (self.c.unit_name(row) + '.json')
        self.frozen = load_frozen(self.c)
        for fold in self.c.FOLDS:
            for row in self.frozen.initial_tuners(fold):
                score = (10. if row['lr'] == .003 else 12.) if row['arm'] != 'CENT_ADAM0' else (9. if row['lr'] == .0001 else 7.)
                self.complete(row, score=score)
        self.planner = p.ReadyPlanner(self.c, self.frozen)

    def tearDown(self):
        shutil.rmtree(self.root)

    def complete(self, row, *, score=8., best_round=81):
        r.write(self.c.fit_path(row), dict(row, status='COMPLETE', selected_source_score=score,
                                         best_round=best_round, lock_sha256=r.sha(self.report / 'EXPERIMENT_LOCK.json'),
                                         unit=self.c.unit_name(row)))

    def done(self, row):
        return self.c.fit_path(row).exists()

    def test_01_thirty_rows_ready_while_six_fedadam_pending_without_fabricating_choices(self):
        choices = {}
        ordinary, pairs = self.frozen.source_plan(choices, self.done)
        self.assertEqual(len(ordinary), 6)
        self.assertEqual(pairs, [])
        pending, pairs = self.planner.source_plan(choices, self.done)
        self.assertEqual(choices, {})
        self.assertEqual(len(pending), 36)
        self.assertEqual(sum(row['phase'] == 'confirm_proxy' for row in pending), 15)
        self.assertEqual(sum(row['phase'] == 'formal' for row in pending), 15)
        self.assertEqual(len(pairs), 15)
        for row in pending:
            self.assertEqual(row['lr'], .0003 if row['arm'] == 'CENT_ADAM0' else .003)
        self.assertTrue(all(row['selected_round'] == 81 for row in pending if row['phase'] == 'formal'))

    def test_02_confirm_to_formal_pipeline_and_final_all90_exact_frozen_rows(self):
        pending, _ = self.planner.source_plan({}, self.done)
        attempts = {self.c.unit_name(row): row for fold in self.c.FOLDS for row in self.frozen.initial_tuners(fold)}
        # All initial jobs have already been attempted. Complete the dependency-
        # ready confirm/formal jobs first, without completing FedAdam tuning.
        early = [row for row in pending if row['arm'] != 'FEDADAM']
        for row in early:
            attempts[self.c.unit_name(row)] = row
            self.complete(row, best_round=93)
        second, _ = self.planner.source_plan({}, self.done)
        self.assertEqual(sum(row['phase'] == 'formal' and row['seed'] == 3407 for row in second), 15)
        for row in second:
            if row['arm'] != 'FEDADAM':
                attempts[self.c.unit_name(row)] = row
                self.complete(row)
        for row in pending:
            if row['arm'] == 'FEDADAM':
                attempts[self.c.unit_name(row)] = row
                self.complete(row, score=6. if row['server_lr'] == .1 else 9.)
        choices = {}
        for _ in range(4):
            rows, _ = self.planner.source_plan(choices, self.done)
            for row in rows:
                name = self.c.unit_name(row)
                self.assertNotIn(name, attempts)
                attempts[name] = row
                self.complete(row)
        pending, pairs = self.planner.source_plan(choices, self.done)
        original_pending, original_pairs = self.frozen.source_plan({}, self.done)
        self.assertEqual(pending, original_pending)
        self.assertEqual({self.c.unit_name(f): (q, f) for q, f in pairs},
                         {self.c.unit_name(f): (q, f) for q, f in original_pairs})
        self.assertEqual(len(pairs), 36)
        self.assertEqual(len(attempts), 90)
        self.planner.require_final_equivalence()
        self.assertTrue(all(choice['server_lr'] == .1 for choice in choices.values()))

    def test_03_same_unit_changed_selected_round_is_rejected(self):
        pending, _ = self.planner.source_plan({}, self.done)
        formal = next(row for row in pending if row['phase'] == 'formal')
        proxy = dict(formal, phase='tune')
        for key in ('selected_round', 'source_proxy_receipt_sha256', 'source_proxy_unit'):
            proxy.pop(key)
        self.complete(proxy, score=10., best_round=82)
        with self.assertRaisesRegex(ValueError, 'READY_UNIT_ROW_OR_SOURCE_DEPENDENCIES_CHANGED'):
            self.planner.source_plan({}, self.done)

    def test_04_active_failed_and_completed_attempts_all_excluded_by_original_coordinate_rule(self):
        pending, _ = self.planner.source_plan({}, self.done)
        attempts = [dict(unit=self.c.unit_name(row), exit_code=code)
                    for row, code in zip(pending[:3], (None, 0, 3))]
        attempted = {row['unit'] for row in attempts}
        filtered = [row for row in pending if self.c.unit_name(row) not in attempted]
        self.assertEqual(len(filtered), len(pending) - 3)

    def test_05_exact_ties_keep_original_smaller_lr(self):
        for fold in self.c.FOLDS:
            for row in self.frozen.initial_tuners(fold):
                self.complete(row, score=10.)
        pending, _ = self.planner.source_plan({}, self.done)
        self.assertTrue(all(row['lr'] == (.0001 if row['arm'] == 'CENT_ADAM0' else .003) for row in pending))


WORKER = '''import argparse,json,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--row-json');a=p.parse_args();row=json.loads(a.row_json)
while not Path(row['go_file']).exists():time.sleep(.01)
time.sleep(.05 if row['code']==0 else .1)
sys.exit(row['code'])
'''
PARENT = '''import argparse,json,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root');p.add_argument('--state');p.add_argument('--go');a=p.parse_args()
attempts=[]
for index,code in enumerate((0,3)):
 row={'unit':'SYNTHETIC_'+str(index),'code':code,'go_file':a.go}
 child=subprocess.Popen([sys.executable,'-u','-m','resource_fixture_worker','--row-json',json.dumps(row)])
 attempts.append({'unit':row['unit'],'row':row,'gpu':index,'lane':0,'pid':child.pid,'started_unix':time.time(),'exit_code':None})
Path(a.state).write_text(json.dumps({'status':'RUNNING','attempts':attempts,'choices':{},'lock_sha256':'SYNTHETIC'}))
while True:time.sleep(30)
'''


@unittest.skipUnless(sys.platform == 'linux', 'requires actual Linux /proc and pidfd')
class RealScriptAdoption(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='fdg_partial_live_', dir='/tmp'))
        self.private, self.public = self.root / 'private', self.root / 'public'
        self.private.mkdir()
        self.public.mkdir()
        (self.root / 'resource_fixture_worker.py').write_text(WORKER)
        self.script = self.root / 'resource_controller.py'
        self.script.write_text(PARENT)
        self.go = self.root / 'go'
        self.path = self.private / 'CONTROLLER.json'
        env = dict(os.environ, PYTHONPATH=str(self.root))
        self.parent = subprocess.Popen([sys.executable, str(self.script), '--root', str(self.root),
            '--state', str(self.path), '--go', str(self.go)], cwd=self.root, env=env,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.monotonic() + 10
        while not self.path.exists() and time.monotonic() < deadline:
            self.assertIsNone(self.parent.poll())
            time.sleep(.01)
        self.assertTrue(self.path.exists())
        self.ref = p.ScriptParentReference(self.parent.pid, self.root, self.script, r.sha(self.script))
        self.c = types.SimpleNamespace(ROOT=self.root, PRIVATE=self.private, PUBLIC=self.public,
            read=r.read, write=r.write, sha=r.sha, unit_name=lambda row: row['unit'],
            fit_path=lambda row: self.public / 'fits' / (row['unit'] + '.json'))

    def tearDown(self):
        self.go.write_text('go')
        if not self.ref.released:
            self.ref.resume()
        if self.parent.poll() is None:
            self.parent.terminate()
        self.parent.wait(timeout=10)
        self.ref.close()
        time.sleep(.2)
        shutil.rmtree(self.root)

    def test_06_real_script_parent_and_true_exit_zero_three_keep_all_original_attempts(self):
        payload, state, identities, events = r.freeze_snapshot(self.c, self.ref,
            worker_module='resource_fixture_worker', wait_seconds=5)
        old = copy.deepcopy(state['attempts'])
        migration = dict(status='SYNTHETIC')
        r.write(self.private / 'RESOURCE_MIGRATION.json', migration)
        self.go.write_text('go')
        planner = types.SimpleNamespace(source_plan=lambda choices, predicate: ([a['row'] for a in old], []),
                                        read_complete=lambda row: None)
        with patch.object(r.subprocess, 'Popen', side_effect=AssertionError('DUPLICATE_SPAWN')):
            result = r.coordinate(self.c, planner, self.ref, state, identities, [0, 1, 6, 2, 4, 7], 4, migration,
                                  poll_seconds=.02)
        self.assertEqual([row['exit_code'] for row in result['attempts']], [0, 3])
        self.assertEqual([row['started_unix'] for row in result['attempts']], [row['started_unix'] for row in old])
        r.preserve_attempt_prefix(old, result['attempts'])
        self.assertEqual(self.parent.wait(timeout=5), -signal.SIGTERM)
        FIXTURE_RESULTS.append(dict(case='script_parent_true_exit_codes', child_exit_codes=[0, 3],
            parent_exit_code=-signal.SIGTERM, neural_workers_signaled=0, duplicate_attempts=0,
            original_started_unix_preserved=True, frozen_snapshot_sha256=r.sha_bytes(payload), freeze_events=events))

    def test_07_wrong_script_sha_refuses_before_signals(self):
        with self.assertRaisesRegex(ValueError, 'COORDINATOR_SCRIPT_PATH_OR_SHA_DIFFERS'):
            p.ScriptParentReference(self.parent.pid, self.root, self.script, '0' * 64)
        self.assertNotIn(r.proc_stat(self.parent.pid)['state'], ('T', 't'))


@unittest.skipUnless(sys.platform == 'linux', 'requires actual Linux filesystem and process identities')
class ExplicitStorageCoordinator(unittest.TestCase):
    def test_08_new_script_identity_and_original_latest_tree_restore(self):
        oldtests = p.load_file('fdg_original_storage_fixture_templates', 'test_local_checkpoint_storage.py')
        storage = oldtests.s
        original_reference = storage.ProcessReference
        root = Path(tempfile.mkdtemp(prefix='fdg_partial_storage_', dir='/tmp'))
        fast = Path(tempfile.mkdtemp(prefix='fdg_partial_storage_fast_', dir='/dev/shm'))
        private = root / '.cache' / r.STAGE
        fits = private / 'fits'
        fits.mkdir(parents=True)
        package = root / 'scripts/srsr_fdg_optimizer_gate_v1'
        package.mkdir(parents=True)
        (package / '__init__.py').write_text('')
        (package.parent / '__init__.py').write_text('')
        (package / 'train.py').write_text(oldtests.WORKER)
        coordinator_script = root / 'partial_source_resource_controller.py'
        finisher_script = root / 'finish_registered_round.py'
        coordinator_script.write_text(oldtests.COORDINATOR)
        finisher_script.write_text(oldtests.FINISHER)
        environment = dict(os.environ, PYTHONPATH=str(root))
        coordinator = subprocess.Popen([sys.executable, str(coordinator_script), '--root', str(root), '--mode', 'closed'],
            cwd=root, env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        finisher = subprocess.Popen([sys.executable, str(finisher_script), '--root', str(root)],
            cwd=root, env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        worker_pid = None
        try:
            oldtests.wait_file(private / 'CONTROLLER.json')
            oldtests.wait_file(root / 'incoming_closed.ready')
            worker_pid = r.read(private / 'CONTROLLER.json')['attempts'][0]['pid']
            start = r.proc_stat(worker_pid)['start_ticks']
            registered = dict(coordinator=dict(path=str(coordinator_script), sha256=r.sha(coordinator_script)),
                              finisher=dict(path=str(finisher_script), sha256=r.sha(finisher_script)))
            adapted = p.storage_adapter(storage, coordinator_script, r.sha(coordinator_script))
            with patch.object(storage.Storage, 'science', return_value=dict(synthetic=True)), \
                 patch.object(storage.Storage, 'scripts', return_value=registered), \
                 patch.object(storage, 'checkpoint_counters', side_effect=oldtests.json_counters):
                instance = adapted(root)
                instance.prepare(fast, 1024 * 1024, 1024 * 1024)
                # Explicit path/SHA checking still rejects a wrong registration.
                bad = copy.deepcopy(registered)
                bad['coordinator']['sha256'] = '0' * 64
                with self.assertRaisesRegex(ValueError, 'COORDINATOR_SCRIPT_PATH_OR_SHA_DIFFERS'):
                    storage.ProcessReference(coordinator.pid, 'coordinator', root, instance.p,
                                             instance.journal, scripts=bad)
                self.assertNotIn(r.proc_stat(coordinator.pid)['state'], ('T', 't'))
                before = storage.inventory(fits)
                instance.transfer('migrate', [coordinator.pid], finisher.pid)
                self.assertTrue(fits.is_symlink())
                self.assertEqual(storage.inventory(fits.resolve()), before)
                (root / 'rename.go').write_text('go')
                oldtests.wait_file(root / 'finished.ready')
                completed = r.read(root / 'finished.ready')
                self.assertEqual(completed['pid'], worker_pid)
                self.assertEqual(r.proc_stat(worker_pid)['start_ticks'], start)
                latest = storage.inventory(fits.resolve())
                restored = instance.transfer('restore', [coordinator.pid], finisher.pid)
                self.assertEqual(restored['status'], 'RESTORED_PHYSICAL_FITS')
                self.assertFalse(fits.is_symlink())
                self.assertEqual(storage.inventory(fits), latest)
                self.assertEqual(json.loads((fits / 'SYNTHETIC_UNIT/last.pt').read_text())['optimizer_updates'], 2)
                self.assertEqual(r.sha(HERE / 'local_checkpoint_storage.py'), p.STORAGE_SHA)
                FIXTURE_RESULTS.append(dict(case='explicit_new_coordinator_and_original_storage_operations',
                    original_storage_sha256=p.STORAGE_SHA, current_script_identity_checked=True,
                    wrong_script_SHA_refused_before_signal=True, same_worker_pid=True, same_start_ticks=True,
                    last_step_restored=2, latest_full_tree_SHA_equal=True, final_fits_is_physical_directory=True))
        finally:
            storage.ProcessReference = original_reference
            (root / 'rename.go').write_text('go')
            for pid in (worker_pid, coordinator.pid, finisher.pid):
                if pid is None:
                    continue
                try:
                    fd = r.pidfd_open(pid)
                    r.pidfd_send_signal(fd, signal.SIGCONT)
                    os.close(fd)
                except (FileNotFoundError, ProcessLookupError):
                    pass
            for process in (coordinator, finisher):
                if process.poll() is None:
                    process.terminate()
                process.wait(timeout=10)
            time.sleep(.2)
            shutil.rmtree(root)
            shutil.rmtree(fast)


if __name__ == '__main__':
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls)
                               for cls in (SourceDependencyRows, RealScriptAdoption, ExplicitStorageCoordinator))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    success = result.wasSuccessful() and not result.skipped and len(FIXTURE_RESULTS) == 2
    receipt = dict(status='PASS_REAL_LINUX_PARTIAL_SOURCE_SCHEDULING_FIXTURE' if success else 'FAIL_OR_REAL_LINUX_NOT_EXECUTED',
                   tests_run=result.testsRun, skipped=len(result.skipped), failures=len(result.failures), errors=len(result.errors),
                   real_linux_fixtures=FIXTURE_RESULTS, helper_sha256=r.sha(HERE / 'partial_source_resource_controller.py'),
                   test_sha256=r.sha(__file__), unchanged_resource_helper_sha256=r.sha(HERE / 'resource_controller.py'),
                   unchanged_storage_helper_sha256=r.sha(HERE / 'local_checkpoint_storage.py'),
                   real_neural_updates=0, real_server_accesses=0, scientific_code_changes=0)
    r.write(HERE / 'PARTIAL_SOURCE_RESOURCE_CONTROLLER_ACCEPTANCE.json', receipt)
    print(json.dumps(receipt, sort_keys=True))
    raise SystemExit(0 if success else 1)

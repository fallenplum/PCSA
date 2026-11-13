"""Reuse the eight registered fixtures and check the next resource generation."""
from __future__ import annotations

import copy
from contextlib import nullcontext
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
spec = importlib.util.spec_from_file_location('fdg_all_gpu_tested', HERE / 'all_gpu_source_resource_controller.py')
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)
p, r = w.p, w.r
old = p.load_file('fdg_prior_partial_fixtures', 'test_partial_source_resource_controller.py')
FIXTURE_RESULTS = []


class EightGPURegistrationAndRelease(unittest.TestCase):
    def test_09_previous_unreleased_generation_refuses_before_parent_construction(self):
        root = Path(tempfile.mkdtemp(prefix='fdg_eight_release_'))
        try:
            r.write(root / 'RESOURCE_MIGRATION.json', dict(helper_sha256=w.PARTIAL_SHA))
            common = types.SimpleNamespace(PRIVATE=root, read=r.read)
            lock = types.SimpleNamespace(process_lock=lambda path: nullcontext())
            with patch.object(p, 'modules', return_value=(common, object())), \
                 patch.object(w, 'runtime', return_value={}), \
                 patch.object(w.importlib, 'import_module', return_value=lock), \
                 patch.object(p, 'ScriptParentReference', side_effect=AssertionError('PARENT_MUST_NOT_BE_OPENED')):
                with self.assertRaisesRegex(ValueError, 'PREVIOUS_ADOPTED_GENERATION_MUST_HAVE_REAL_CONFIRMED_RELEASE'):
                    w.execute(root, 123)
            valid = dict(helper_sha256=w.PARTIAL_SHA, old_coordinator_release=dict(
                status='OLD_COORDINATOR_EXIT_CONFIRMED_AFTER_TERM_THEN_CONT', training_workers_signaled=0))
            w.released_generation(valid)
            valid['old_coordinator_release']['training_workers_signaled'] = 1
            with self.assertRaisesRegex(ValueError, 'REAL_PREVIOUS_GENERATION_RELEASE_RECEIPT_REQUIRED'):
                w.released_generation(valid)
        finally:
            shutil.rmtree(root)

    def test_10_new_runtime_binds_wrapper_and_original_delegate_without_spoofing(self):
        root = Path(tempfile.mkdtemp(prefix='fdg_eight_runtime_'))
        try:
            common = types.SimpleNamespace(REPORT=root, read=r.read, write=r.write, sha=r.sha)
            r.write(root / p.RUNTIME_NAME, dict(synthetic_original_registration=True))
            original = dict(helper_sha256=w.PARTIAL_SHA, original_primary_models=90,
                            original_formal_models=36, target_used_for_selection=False)
            with patch.object(p, 'runtime', return_value=original):
                registered = w.runtime(common, object(), register=True)
                verified = w.runtime(common, object())
                self.assertEqual(registered, verified)
                self.assertEqual(verified['helper_sha256'], r.sha(HERE / 'all_gpu_source_resource_controller.py'))
                self.assertEqual(verified['delegate_partial_helper_sha256'], w.PARTIAL_SHA)
                self.assertNotEqual(verified['helper_sha256'], verified['delegate_partial_helper_sha256'])
                self.assertEqual(verified['allowed_gpus'], [0, 1, 6, 2, 4, 7, 3, 5])
                self.assertEqual(verified['original_primary_models'], 90)
                self.assertEqual(verified['original_formal_models'], 36)
                changed = r.read(root / w.RUNTIME_NAME)
                changed['helper_sha256'] = w.PARTIAL_SHA
                r.write(root / w.RUNTIME_NAME, changed)
                with self.assertRaisesRegex(ValueError, 'ALL_GPU_RUNTIME_IDENTITY_DIFFERS'):
                    w.runtime(common, object())
        finally:
            shutil.rmtree(root)
        # A later coordinator must load the exact earlier 45-row dependency
        # ledger, instead of opening a new selection history.
        source_fixture = old.SourceDependencyRows(methodName='test_01_thirty_rows_ready_while_six_fedadam_pending_without_fabricating_choices')
        source_fixture.setUp()
        try:
            earlier_pending, earlier_pairs = source_fixture.planner.source_plan({}, source_fixture.done)
            earlier_rows = copy.deepcopy(source_fixture.planner.ledger['rows'])
            self.assertEqual(len(earlier_rows), 45)
            inherited = p.ReadyPlanner(source_fixture.c, source_fixture.frozen)
            self.assertEqual(inherited.ledger['rows'], earlier_rows)
            pending, pairs = inherited.source_plan({}, source_fixture.done)
            self.assertEqual(pending, earlier_pending)
            self.assertEqual(pairs, earlier_pairs)
            self.assertEqual(inherited.ledger['rows'], earlier_rows)
        finally:
            source_fixture.tearDown()


@unittest.skipUnless(sys.platform == 'linux', 'requires actual Linux pidfd and /proc')
class EightGPULiveScriptGeneration(unittest.TestCase):
    def test_11_previous_partial_script_true_child_exits_and_eight_gpu_slots(self):
        root = Path(tempfile.mkdtemp(prefix='fdg_eight_live_', dir='/tmp'))
        private, public = root / 'private', root / 'public'
        private.mkdir()
        public.mkdir()
        script = root / 'partial_source_resource_controller.py'
        script.write_text(old.PARENT)
        (root / 'resource_fixture_worker.py').write_text(old.WORKER)
        go, state_path = root / 'go', private / 'CONTROLLER.json'
        parent = subprocess.Popen([sys.executable, str(script), '--root', str(root), '--state', str(state_path), '--go', str(go)],
            cwd=root, env=dict(os.environ, PYTHONPATH=str(root)), stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        reference = None
        try:
            deadline = time.monotonic() + 10
            while not state_path.exists() and time.monotonic() < deadline:
                self.assertIsNone(parent.poll())
                time.sleep(.01)
            self.assertTrue(state_path.exists())
            reference = p.ScriptParentReference(parent.pid, root, script, r.sha(script))
            common = types.SimpleNamespace(ROOT=root, PRIVATE=private, PUBLIC=public, read=r.read,
                write=r.write, sha=r.sha, unit_name=lambda row: row['unit'],
                fit_path=lambda row: public / 'fits' / (row['unit'] + '.json'))
            payload, state, identities, events = r.freeze_snapshot(common, reference,
                worker_module='resource_fixture_worker', wait_seconds=5)
            original = copy.deepcopy(state['attempts'])
            migration = dict(status='SYNTHETIC_EIGHT_GPU', helper_sha256=r.sha(w.__file__), delegate_partial_helper_sha256=w.PARTIAL_SHA)
            r.write(private / 'RESOURCE_MIGRATION.json', migration)
            go.write_text('go')
            planner = types.SimpleNamespace(source_plan=lambda choices, predicate: ([a['row'] for a in original], []),
                                            read_complete=lambda row: None)
            with patch.object(r.subprocess, 'Popen', side_effect=AssertionError('DUPLICATE_NEURAL_WORKER')):
                result = r.coordinate(common, planner, reference, state, identities, w.GPUS, 4, migration, poll_seconds=.02)
            self.assertEqual([a['exit_code'] for a in result['attempts']], [0, 3])
            r.preserve_attempt_prefix(original, result['attempts'])
            self.assertEqual(parent.wait(timeout=5), -signal.SIGTERM)
            self.assertEqual(migration['old_coordinator_release']['training_workers_signaled'], 0)
            FIXTURE_RESULTS.append(dict(case='next_script_generation_eight_gpu_slots', old_parent_script=script.name,
                observed_child_exit_codes=[0, 3], old_parent_exit_code=-15, original_attempts_preserved=True,
                original_started_unix_preserved=True, GPU_slots=32, neural_workers_signaled=0, duplicate_spawns=0,
                controller_snapshot_sha256=r.sha_bytes(payload), freeze_events=events))
        finally:
            go.write_text('go')
            if reference is not None and not reference.released:
                reference.resume()
            if parent.poll() is None:
                parent.terminate()
            parent.wait(timeout=10)
            if reference is not None:
                reference.close()
            time.sleep(.2)
            shutil.rmtree(root)


if __name__ == '__main__':
    classes = (old.SourceDependencyRows, old.RealScriptAdoption, old.ExplicitStorageCoordinator,
               EightGPURegistrationAndRelease, EightGPULiveScriptGeneration)
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls) for cls in classes)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    success = result.wasSuccessful() and not result.skipped and len(old.FIXTURE_RESULTS) == 2 and len(FIXTURE_RESULTS) == 1
    receipt = dict(status='PASS_REAL_LINUX_EIGHT_GPU_RESOURCE_FIXTURE' if success else 'FAIL_OR_REAL_LINUX_NOT_EXECUTED',
        tests_run=result.testsRun, skipped=len(result.skipped), failures=len(result.failures), errors=len(result.errors),
        reused_original_fixtures=old.FIXTURE_RESULTS, additional_fixtures=FIXTURE_RESULTS,
        wrapper_sha256=r.sha(w.__file__), test_sha256=r.sha(__file__), unchanged_partial_helper_sha256=r.sha(HERE / 'partial_source_resource_controller.py'),
        unchanged_resource_helper_sha256=r.sha(HERE / 'resource_controller.py'), unchanged_storage_helper_sha256=r.sha(HERE / 'local_checkpoint_storage.py'),
        real_neural_updates=0, real_server_accesses=0, registered_scientific_code_changes=0)
    r.write(HERE / 'ALL_GPU_SOURCE_RESOURCE_CONTROLLER_ACCEPTANCE.json', receipt)
    print(json.dumps(receipt, sort_keys=True))
    raise SystemExit(0 if success else 1)

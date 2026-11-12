"""Mock-only scheduling, recovery, receipt and phase-dispatch acceptance."""
from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import common as c
from . import controller as control
from . import worker


@contextlib.contextmanager
def no_lock(path):
    yield


class ControllerChecks(unittest.TestCase):
    def setUp(self):
        base = Path(__file__).resolve().parents[2] / 'private/synthetic_controller'
        base.mkdir(parents=True, exist_ok=True)
        self.base = base
        self.temporary = tempfile.TemporaryDirectory(prefix='fixture_', dir=base)
        self.root = Path(self.temporary.name)
        assert self.root.resolve().is_relative_to(base.resolve())
        self.patches = []
        for name, value in dict(ROOT=self.root, PRIVATE=self.root / '.cache', PUBLIC=self.root / 'results',
                                process_lock=no_lock).items():
            item = patch.object(c, name, value)
            item.start()
            self.patches.append(item)
        self.units = [dict(name='synthetic_' + str(index).zfill(3), encoder='FLOW',
            fold='synthetic_' + str(index).zfill(3), seed=31415) for index in range(90)]
        self.done, self.registry, self.launches = {}, {}, []

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        assert Path(self.temporary.name).resolve().is_relative_to(self.base.resolve())
        self.temporary.cleanup()

    def process_info(self, pid):
        process = self.registry[pid]
        return SimpleNamespace(is_running=lambda: process.returncode is None,
            status=lambda: 'running' if process.returncode is None else control.psutil.STATUS_ZOMBIE,
            create_time=lambda: process.birth, cmdline=lambda: list(process.command), cwd=lambda: str(process.cwd))

    def test_full90_resource_limits_finite_retries_and_resume(self):
        test = self

        class FakeProcess:
            def __init__(self, command, **kwargs):
                self.command, self.cwd, self.returncode = command, kwargs['cwd'], None
                self.pid, self.birth = 1000 + len(test.launches), 5000.0 + len(test.launches)
                self.name = command[command.index('--name') + 1]
                self.attempt = int(command[command.index('--attempt') + 1])
                self.gpu = int(kwargs['env']['CUDA_VISIBLE_DEVICES'])
                test.registry[self.pid] = self
                test.launches.append(self)

            def poll(self):
                if self.returncode is None:
                    failed = self.name == 'synthetic_001' or (self.name == 'synthetic_000' and self.attempt == 1)
                    self.returncode = 1 if failed else 0
                    if not failed:
                        test.done[self.name] = dict(status='VERIFIED_COMPLETION')
                return self.returncode

        resources = []
        sleep_launch_counts = []

        def host():
            index = len(resources)
            result = dict(available_ram_bytes=(9 if index == 0 else 20) * 2**30,
                          free_disk_bytes=(3 if index == 1 else 8) * 2**30)
            resources.append(result)
            return result

        rows = [dict(index=0, free_mib=2999, utilization=0),
                dict(index=1, free_mib=20000, utilization=10),
                dict(index=2, free_mib=30000, utilization=30),
                dict(index=3, free_mib=12000, utilization=0)]
        snapshots = []
        original_persist = control.PhaseController.persist

        def persist(manager, status='RUNNING'):
            snapshots.append(dict(active=len(manager.active), per_gpu={gpu:sum(
                row['gpu'] == gpu for row in manager.active.values()) for gpu in range(4)}))
            return original_persist(manager, status)

        with patch.object(c, 'encoder_units', lambda:list(self.units)), \
             patch.object(control, 'verified_completion', lambda unit,phase:self.done.get(unit['name'])), \
             patch.object(control, 'host_resources', host), \
             patch.object(control, 'gpu_rows', lambda:[dict(row) for row in rows]), \
             patch.object(control.psutil, 'Process', self.process_info), \
             patch.object(control.subprocess, 'Popen', FakeProcess), \
             patch.object(control.time, 'sleep', lambda seconds:sleep_launch_counts.append(len(self.launches))), \
             patch.object(control.PhaseController, 'persist', persist):
            state = control.PhaseController('cache-source', gpus=[0, 1, 2, 3], workers=6).run()
            self.assertEqual(state['status'], 'FAILED')
            self.assertEqual(state['complete'], 89)
            self.assertEqual(state['failed'], 1)
            self.assertEqual(len(self.launches), 92)
            self.assertEqual(sleep_launch_counts[:2], [0, 0])
            self.assertEqual(self.launches[0].gpu, 3)
            self.assertTrue(all(process.gpu != 0 for process in self.launches))
            self.assertTrue(all(snapshot['active'] <= 6 for snapshot in snapshots))
            self.assertTrue(all(max(snapshot['per_gpu'].values()) <= 2 for snapshot in snapshots))
            self.assertEqual(len(state['units']['synthetic_000']['attempts']), 2)
            self.assertEqual(len(state['units']['synthetic_001']['attempts']), 2)
            self.assertEqual(len(list((c.PRIVATE / 'logs').rglob('*.log'))), 92)
            resumed = control.PhaseController('cache-source', gpus=[0, 1, 2, 3], workers=6).run()
            self.assertEqual(resumed['complete'], 89)
            self.assertEqual(len(self.launches), 92)

    def test_pid_birth_command_cwd_and_launch_intent_ownership(self):
        unit = self.units[0]
        command = ['python', *control.worker_arguments('cache-source', unit['name'], 1)]
        process = SimpleNamespace(command=command, cwd=self.root, returncode=None, birth=99.0)
        self.registry[800] = process
        entry = dict(pid=800, birth=99.0, phase='cache-source', name=unit['name'], attempt=1,
                     gpu=2, began_unix=1.0)
        candidate = SimpleNamespace(info=dict(pid=800, cmdline=command), pid=800, create_time=lambda:99.0)
        with patch.object(control.psutil, 'Process', self.process_info), \
             patch.object(control.psutil, 'process_iter', lambda attrs:[candidate]):
            self.assertTrue(control.owned_process(entry))
            self.assertFalse(control.owned_process(dict(entry, birth=98.0)))
            process.command = ['python', '-m', 'foreign.module']
            self.assertFalse(control.owned_process(entry))
            process.command = command
            process.cwd = self.root / 'other_project'
            self.assertFalse(control.owned_process(entry))
            process.cwd = self.root
            recovered = control.recover_started_worker(unit['name'], 'cache-source',
                dict(attempt=1, gpu=2, began_unix=1.0))
            self.assertEqual(recovered['pid'], 800)
            self.assertEqual(recovered['birth'], 99.0)
            process.returncode = 0
            self.assertFalse(control.owned_process(entry))

    def test_light_cache_receipt_checks_status_code_and_every_archive_hash(self):
        unit = self.units[0]
        self.assertIsNone(control.verified_completion(unit, 'cache-source'))
        for role in ('train', 'val'):
            archive, path = c.cache_paths(unit['encoder'], unit['fold'], unit['seed'], role)
            archive.parent.mkdir(parents=True, exist_ok=True)
            archive.write_bytes(('opaque_synthetic_archive_' + role).encode())
            c.write(path, dict(status='COMPLETE_FROZEN_REPRESENTATION_CACHE', unit=unit, role=role,
                collector_code_sha256=c.sha(Path(control.__file__).with_name('collector.py')),
                model_frozen_eval=True, optimizer_updates=0, selected_state_before='a' * 64,
                selected_state_after='a' * 64, archive_sha256=c.sha(archive)))
        result = control.verified_completion(unit, 'cache-source')
        self.assertEqual(len(result['receipts']), 2)
        archive.write_bytes(b'changed_synthetic_bytes')
        with self.assertRaisesRegex(ValueError, 'FROZEN_CACHE_ARCHIVE_SHA_CHANGED'):
            control.verified_completion(unit, 'cache-source')

    def test_phase_gates_and_worker_dispatch_without_model_execution(self):
        from . import collector, evaluate, prepare, train
        calls = []
        unit = self.units[0]
        with patch.object(c, 'verify_lock', lambda:calls.append('lock')), \
             patch.object(c, 'verify_source_seal', lambda:calls.append('seal')), \
             patch.object(collector, 'collect', lambda unit,role:calls.append('collect_' + role)), \
             patch.object(prepare, 'supervision', lambda fold,role:calls.append('supervision_' + role)), \
             patch.object(train, 'fit', lambda unit:calls.append('fit')), \
             patch.object(evaluate, 'replay_source', lambda unit:calls.append('source_replay')), \
             patch.object(evaluate, 'evaluate_target', lambda unit:calls.append('target')):
            worker.run(unit, 'cache-source')
            self.assertEqual(calls, ['collect_train', 'collect_val'])
            calls.clear()
            worker.run(unit, 'source')
            self.assertEqual(calls, ['lock', 'fit', 'source_replay'])
            calls.clear()
            worker.run(unit, 'cache-target')
            self.assertEqual(calls, ['seal', 'supervision_test', 'collect_test'])
            calls.clear()
            worker.run(unit, 'target')
            self.assertEqual(calls, ['seal', 'target'])
            calls.clear()
            control.phase_gate('source')
            control.phase_gate('cache-target')
            control.phase_gate('target')
            self.assertEqual(calls, ['lock', 'seal', 'seal'])
        with self.assertRaisesRegex(ValueError, 'REGISTERED_RESOURCE_FLOORS_REQUIRED'):
            control.PhaseController('cache-source', min_free_mib=2999)
        with self.assertRaisesRegex(ValueError, 'BOUNDED_WORKER_AND_RETRY_COUNTS_REQUIRED'):
            control.PhaseController('cache-source', workers=17)


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ControllerChecks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = dict(status='PASS' if result.wasSuccessful() else 'FAIL', tests=result.testsRun,
        failures=len(result.failures), errors=len(result.errors),
        scheduling_fixture_units=90, mocked_launch_attempts=92,
        expected_fixture_completed=89, expected_fixture_terminal_failed=1,
        real_Popen_calls=0, real_nvidia_smi_calls=0, real_training_or_prediction_calls=0,
        battery_arrays_decoded=0, optimizer_updates=0,
        checks=['RAM10GiB_and_disk4GiB_floors', 'GPU3000MiB_floor',
            'utilization_then_free_memory_priority', 'global_and_per_GPU_limits',
            'bounded_two_attempts_with_separate_logs', 'terminal_failure_not_retried_on_resume',
            'PID_birth_command_and_cwd_ownership', 'launch_intent_recovery',
            'receipt_status_and_code_and_archive_SHA', 'four_worker_phase_dispatches'],
        controller_sha256=hashlib.sha256(Path(control.__file__).read_bytes()).hexdigest(),
        worker_sha256=hashlib.sha256(Path(worker.__file__).read_bytes()).hexdigest(),
        test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    destination = Path(__file__).resolve().parents[2] / 'analysis' / 'CONTROLLER_SYNTHETIC_ACCEPTANCE.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    raise SystemExit(0 if result.wasSuccessful() else 1)

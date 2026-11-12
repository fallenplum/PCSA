"""Synthetic source-cost checks with no real experiment or target access."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
import torch


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('cost_reconciliation_tested', HERE / 'reconcile_execution_costs.py')
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
HELPER_SHA = r.sha(HERE / 'reconcile_execution_costs.py')
TEST_SHA = r.sha(Path(__file__))


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')


class CostReconciliationChecks(unittest.TestCase):
    def setUp(self):
        self.base = Path(tempfile.mkdtemp(prefix='rc_ds_', dir=HERE))
        root = self.base / 'project'
        self.c = SimpleNamespace(ROOT=root, PRIVATE=root / '.cache' / r.STAGE,
            PUBLIC=root / 'results' / r.STAGE, REPORT=root / 'report' / r.STAGE,
            ROUNDS=200, LOCAL_STEPS=20, BATCH=32, write=put,
            unit_name=lambda row: row['synthetic_unit'], verify_source_seal=lambda: None)
        put(self.c.REPORT / 'EXPERIMENT_LOCK.json', dict(synthetic=True))
        self.lock = r.sha(self.c.REPORT / 'EXPERIMENT_LOCK.json')
        put(self.c.PRIVATE / 'FINISH_STATUS.json', dict(status=r.COMPLETE_STATUS))
        self.primary = dict(status='ALL36_PRIMARY_SOURCE_REFITS_COMPLETE', active_workers=0,
                            lock_sha256=self.lock, attempts=[])

    def tearDown(self):
        assert self.base.resolve().parent == HERE.resolve() and self.base.name.startswith('rc_ds_')
        shutil.rmtree(self.base)

    def attempt(self, unit, *, start=100., end=110., code=0, pid=1001, arm='CENT_SGD', phase='tune',
                endpoint='completed_unix'):
        row = dict(synthetic_unit=unit, phase=phase, arm=arm, architecture='SR-111', fold='UL_PUR', seed=2024)
        result = dict(unit=unit, row=row, pid=pid, gpu=0, lane=0, started_unix=start, exit_code=code)
        if end is not None:
            result[endpoint] = end
        return result

    def receipt(self, attempt, *, updates=10, gradient=50, seconds=3.):
        counts = dict(optimizer_updates=updates, server_updates=0, gradient_equivalents=gradient,
            sample_presentations=gradient * 32,
            label_presentations=dict(main_query_labels=gradient * 5, auxiliary_query_labels=gradient * 5,
                main_anchor_labels=gradient * 32, auxiliary_anchor_labels=gradient * 16),
            communication={key: 0 for key in r.COMMUNICATION})
        value = dict(attempt['row'], status='COMPLETE', unit=attempt['unit'], lock_sha256=self.lock,
                     training_seconds=seconds, **counts)
        folder = self.c.PUBLIC / ('fits' if attempt['row']['phase'] == 'formal' else 'proxies')
        put(folder / (attempt['unit'] + '.json'), value)
        return value

    def commit_main(self):
        put(self.c.PRIVATE / 'CONTROLLER.json', self.primary)

    def test_01_complete_workers_preserve_logged_compute_and_observed_wall_separately(self):
        first = self.attempt('u0')
        second = self.attempt('u1', start=105., end=125., pid=1002, arm='FEDAVG', phase='formal')
        self.primary['attempts'] = [first, second]
        self.receipt(first, updates=10, gradient=50, seconds=3.)
        self.receipt(second, updates=20, gradient=20, seconds=4.)
        self.commit_main()
        def forbidden_loader(path):
            raise AssertionError('Complete receipts require no checkpoint load')
        result = r.reconcile(self.c, forbidden_loader)
        self.assertEqual(result['status'], 'COMPLETE_POST_DRAIN_SOURCE_COST_RECONCILIATION')
        self.assertEqual(result['timing']['observed_worker_intervals_seconds_sum'], 30.)
        self.assertEqual(result['timing']['worker_interval_union_seconds'], 25.)
        self.assertEqual(result['timing']['complete_receipt_logged_training_seconds_sum'], 7.)
        self.assertEqual(result['counters']['optimizer_updates']['exact_physical_total'], 30)
        self.assertEqual(result['counters']['sample_presentations']['persisted_cumulative_lower_bound'], 70 * 32)
        self.assertEqual(result['source_checkpoint_load_attempts'], 0)
        self.assertEqual(result['target_arrays_or_checkpoints_read'], 0)

    def test_02_failed_candidate_source_last_counters_are_lower_bounds(self):
        complete = self.attempt('u0')
        failed = self.attempt('p1', start=101., end=109., code=1, pid=1003)
        self.primary['attempts'] = [complete, failed]
        self.receipt(complete)
        self.commit_main()
        folder = self.c.PRIVATE / 'fits/p1'
        put(folder / 'history.json', [dict(round=1, optimizer_updates=2, gradient_equivalents=10)])
        state = dict(row=failed['row'], lock_sha256=self.lock, optimizer_updates=4, server_updates=0,
            gradient_equivalents=20, sample_presentations=640, elapsed_seconds=2.,
            labels=dict(main_query_labels=100, auxiliary_query_labels=100,
                main_anchor_labels=640, auxiliary_anchor_labels=320),
            communication={key: 0 for key in r.COMMUNICATION}, synthetic_source_tensor=torch.ones(2))
        torch.save(state, folder / 'last.pt')
        result = r.reconcile(self.c)
        self.assertEqual(result['status'], 'POST_DRAIN_COST_RECONCILIATION_WITH_MISSING_EVIDENCE')
        self.assertEqual(result['attempt_accounting']['exit_nonzero_observed'], 1)
        self.assertEqual(result['counters']['optimizer_updates']['persisted_cumulative_lower_bound'], 14)
        self.assertIsNone(result['counters']['optimizer_updates']['exact_physical_total'])
        self.assertEqual(result['source_checkpoint_deserializations'], 1)
        self.assertEqual(result['partial_or_failed_without_complete_receipt_counters']['main_query_labels']['persisted_cumulative_lower_bound'], 100)

    def test_03_conditional_generic_ledger_is_included_and_live_workers_block_execution(self):
        first = self.attempt('u0')
        generic = self.attempt('g0', pid=1004, arm='FEDPROX', phase='generic_proxy',
                               start=111., end=126., endpoint='finished_unix')
        self.primary['attempts'] = [first]
        self.receipt(first)
        self.receipt(generic, updates=5, gradient=5, seconds=2.)
        self.commit_main()
        value = dict(status='ALL_TRIGGERED_GENERIC_SOURCE_MODELS_COMPLETE', active_workers=0,
                     identity=dict(lock_sha256=self.lock), attempts=[generic])
        put(self.c.PRIVATE / 'GENERIC_CONTROLLER.json', value)
        result = r.reconcile(self.c)
        self.assertEqual(result['attempt_accounting']['generic_ledger_attempt_records'], 1)
        self.assertEqual(result['counters']['optimizer_updates']['persisted_cumulative_lower_bound'], 15)
        self.assertEqual(result['timing']['observed_worker_intervals_seconds_sum'], 25.)
        value['active_workers'] = 1
        put(self.c.PRIVATE / 'GENERIC_CONTROLLER.json', value)
        with self.assertRaisesRegex(ValueError, 'GENERIC_TRAINING_MUST_BE_DRAINED'):
            r.reconcile(self.c)

    def test_04_adopted_original_prefix_and_duplicate_records_are_not_double_counted(self):
        first, second = self.attempt('u0'), self.attempt('u1', pid=1002, start=105., end=125.)
        self.primary['attempts'] = [first, second, copy.deepcopy(first)]
        self.receipt(first, updates=10)
        self.receipt(second, updates=20)
        self.commit_main()
        original = dict(self.primary, attempts=copy.deepcopy([first, second]))
        original['attempts'][0]['exit_code'] = None
        original['attempts'][0].pop('completed_unix')
        snapshot = self.c.PRIVATE / 'resource_migration/synthetic/CONTROLLER.before.json'
        put(snapshot, original)
        put(self.c.PRIVATE / 'RESOURCE_MIGRATION.json', dict(
            original_controller_snapshot=snapshot.relative_to(self.c.ROOT).as_posix(),
            original_controller_sha256=r.sha(snapshot), adopted_attempts_appended=0,
            adopted_exit_observations=dict(u0=dict(decoded_exit_code=0, raw_wait_status=0,
                                                  observed_utc='SYNTHETIC_TIMESTAMP'))))
        result = r.reconcile(self.c)
        self.assertEqual(result['attempt_accounting']['canonical_attempt_records'], 3)
        self.assertEqual(result['attempt_accounting']['deduplicated_attempt_records'], 2)
        self.assertEqual(result['attempt_accounting']['adopted_workers'], 1)
        self.assertEqual(result['attempt_accounting']['migration_snapshot_records_not_counted'], 2)
        self.assertEqual(result['timing']['observed_worker_intervals_seconds_sum'], 30.)
        self.assertEqual(result['counters']['optimizer_updates']['persisted_cumulative_lower_bound'], 30)

    def test_05_missing_exit_and_work_counters_remain_missing(self):
        complete = self.attempt('u0')
        unknown = self.attempt('p1', code=None, end=None, pid=1005)
        self.primary['attempts'] = [complete, unknown]
        self.receipt(complete)
        self.commit_main()
        result = r.reconcile(self.c)
        self.assertEqual(result['attempt_accounting']['exit_zero_observed'], 1)
        self.assertEqual(result['attempt_accounting']['unknown_or_conflicting_exit_status'], 1)
        self.assertEqual(result['timing']['worker_intervals_missing'], 1)
        partial = result['partial_or_failed_without_complete_receipt_counters']['optimizer_updates']
        self.assertEqual(partial['units_with_missing_counter'], 1)
        self.assertIsNone(partial['exact_physical_total'])
        put(self.c.PRIVATE / 'FINISH_STATUS.json', dict(status='RUNNING_SOURCE'))
        with self.assertRaisesRegex(ValueError, 'FINAL_REGISTERED_FINISH'):
            r.reconcile(self.c)


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(CostReconciliationChecks))
    receipt = dict(status='PASS' if result.wasSuccessful() else 'FAIL', tests_run=result.testsRun,
        failures=len(result.failures), errors=len(result.errors), synthetic_only=True,
        real_training_or_target_data_read=0, optimizer_updates_performed=0,
        helper_sha256=HELPER_SHA, test_sha256=TEST_SHA,
        helper_unchanged_during_test=HELPER_SHA == r.sha(HERE / 'reconcile_execution_costs.py'),
        test_unchanged_during_test=TEST_SHA == r.sha(Path(__file__)))
    if not receipt['helper_unchanged_during_test'] or not receipt['test_unchanged_during_test']:
        receipt['status'] = 'FAIL_CODE_CHANGED_DURING_SYNTHETIC_QA'
    put(HERE / 'EXECUTION_COST_RECONCILIATION_SYNTHETIC_ACCEPTANCE.json', receipt)
    raise SystemExit(0 if receipt['status'] == 'PASS' else 1)

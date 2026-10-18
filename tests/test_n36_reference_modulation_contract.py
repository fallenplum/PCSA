"""Zero-update fail-closed tests for the new formal data/execution boundary."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import prepare_n36_reference_modulation as prep
import run_n36_reference_modulation as run


class ReferenceContractTests(unittest.TestCase):
    def test_01_old_frozen_code_and_acceptance_unchanged(self):
        self.assertEqual(len(prep.verify_old()['source_code_sha256']), 52)

    def test_02_condition_file_mutation_is_rejected(self):
        parent = ROOT / '.cache/n36_reference_modulation'
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as directory:
            private = Path(directory)
            path = private / 'condition_stats/test.npz'
            path.parent.mkdir()
            np.savez_compressed(path, physical_mean=np.zeros(3), physical_std=np.ones(3),
                                condition_mean=np.zeros(53), condition_std=np.ones(53))
            task = run.TASKS[0]
            lock = {'condition_statistics': {run.taskname(task): {'path': run.rel(path), 'sha256': run.sha(path)}}}
            with patch.object(run, 'PRIVATE', private):
                values, _, _ = run.condition_statistics(task, lock)
                self.assertEqual(values['condition_mean'].shape, (53,))
                np.savez_compressed(path, physical_mean=np.ones(3), physical_std=np.ones(3),
                                    condition_mean=np.zeros(53), condition_std=np.ones(53))
                with self.assertRaisesRegex(RuntimeError, 'HASH_CHANGED'):
                    run.condition_statistics(task, lock)

    def test_03_unregistered_condition_path_is_rejected(self):
        task = run.TASKS[0]
        lock = {'condition_statistics': {run.taskname(task): {'path': 'configs/N36_LOCK.json', 'sha256': 'x'}}}
        with self.assertRaisesRegex(RuntimeError, 'MISSING_OR_UNREGISTERED'):
            run.condition_statistics(task, lock)

    def test_04_inner_stops_before_loading_numerical_rows(self):
        unit = {'unit_id': 'test', 'arm': 'A', 'seed': 42, 'task': run.TASKS[0]}
        with patch.object(run, 'source_barrier', side_effect=RuntimeError('SOURCE_NOT_COMPLETE')) as barrier:
            with patch.object(run, 'get_data') as load:
                with self.assertRaisesRegex(RuntimeError, 'SOURCE_NOT_COMPLETE'):
                    run.evaluate_inner(unit, {}, 'dummy', torch.device('cpu'))
                barrier.assert_called_once()
                load.assert_not_called()

    def test_05_fit_population_scaler_and_constant_features(self):
        raw = np.tile(np.arange(4, dtype=np.float64)[:, None], (1, 53))
        raw[:, 0] = 7
        mean, std = prep.fit_condition_moments(raw)
        self.assertEqual(float(mean[0]), 7.)
        self.assertEqual(float(std[0]), 1.)
        self.assertAlmostEqual(float(std[1]), float(np.std(np.arange(4), ddof=0)), places=6)
        self.assertTrue(np.all(np.isfinite((raw - mean)/std)))
        with self.assertRaisesRegex(RuntimeError, 'INVALID_SOURCE_TRAIN'):
            prep.fit_condition_moments(np.full((2, 53), np.nan))

    def test_06_training_contract_and_matrix_unchanged(self):
        old = json.loads((ROOT / 'configs/N36_MECHANISM_EXECUTION_LOCK.json').read_text(encoding='utf-8'))
        self.assertEqual(run.TRAINING_CONTRACT, old['training_contract'])
        self.assertEqual(list(run.TASKS), old['tasks'])
        self.assertEqual(list(run.SEEDS), old['seeds'])
        self.assertEqual(run.ARMS, ('A', 'B', 'C', 'D'))


if __name__ == '__main__':
    unittest.main()

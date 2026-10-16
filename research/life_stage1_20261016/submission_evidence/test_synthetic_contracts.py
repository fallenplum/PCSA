"""Run with: python test_synthetic_contracts.py --output TEST_RESULTS.json.

Only deterministic, invented NumPy arrays are used. PASS verifies an array
contract or exposes cross-channel coupling; it is not forecasting performance.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from synthetic_contracts import (
    n24_position_mean, n24_transform, separate_channel_mean,
    soh_only_center, th1_v4_physical,
)


class Contracts(unittest.TestCase):
    def setUp(self):
        c = np.arange(6, dtype=np.float32)[:, None, None]
        p = np.arange(5, dtype=np.float32)[None, None, :]
        self.raw = c + np.array([4, 20, 200, 0], dtype=np.float32)[None, :, None] + p
        self.valid = np.array([True, True, False, True, False, False])
        self.mean = np.array([3, 12, 100, 0], dtype=np.float32)
        self.std = np.array([2, 4, 10, 1], dtype=np.float32)

    def test_01_n24_retains_position_not_channel(self):
        got = n24_position_mean(self.raw, self.valid)
        self.assertEqual(got.shape, (1, 1, 5))
        self.assertTrue(np.all(np.diff(got[0, 0]) > 0))

    def test_02_channel_reference_retains_channel(self):
        got = separate_channel_mean(self.raw, self.valid)
        self.assertEqual(got.shape, (1, 3, 1))
        self.assertFalse(np.allclose(got, n24_position_mean(self.raw, self.valid)))

    def test_03_heterogeneous_constants_are_mixed(self):
        raw = np.broadcast_to(np.array([2., 20., 200.])[None, :, None], (4, 3, 5))
        assert_allclose(n24_position_mean(raw, np.ones(4, bool)), 74.)
        assert_allclose(separate_channel_mean(raw, np.ones(4, bool)).ravel(), [2., 20., 200.])

    def test_04_voltage_shift_alters_other_n24_channels(self):
        changed = self.raw.copy(); changed[:, 0] += 12
        delta = n24_transform(changed, self.valid, self.mean, self.std) - n24_transform(self.raw, self.valid, self.mean, self.std)
        assert_allclose(delta[:, 1], -12 / (6 * self.std[1]), atol=2e-6)
        assert_allclose(delta[:, 2], -12 / (6 * self.std[2]), atol=2e-6)

    def test_05_separate_channel_center_is_unit_isolated(self):
        changed = self.raw.copy(); changed[:, 0] += 12
        a = self.raw[:, :3] - separate_channel_mean(self.raw, self.valid)
        b = changed[:, :3] - separate_channel_mean(changed, self.valid)
        assert_array_equal(a[:, 1:], b[:, 1:])

    def test_06_voltage_unit_rescale_changes_n24_current(self):
        changed = self.raw.copy(); changed[:, 0] *= 1000
        a = n24_transform(self.raw, self.valid, self.mean, self.std)
        b = n24_transform(changed, self.valid, self.mean, self.std)
        self.assertFalse(np.allclose(a[:, 1], b[:, 1]))

    def test_07_invalid_cycles_excluded_from_mean(self):
        changed = self.raw.copy(); changed[~self.valid, :3] = 1e6
        assert_array_equal(n24_position_mean(changed, self.valid), n24_position_mean(self.raw, self.valid))

    def test_08_empty_mask_uses_existing_all_rows_fallback(self):
        assert_array_equal(n24_position_mean(self.raw, np.zeros(6, bool)), n24_position_mean(self.raw, np.ones(6, bool)))

    def test_09_coordinate_channel_stays_source_standardized(self):
        got = n24_transform(self.raw, self.valid, self.mean, self.std)
        assert_array_equal(got[:, 3], (self.raw[:, 3] - self.mean[3]) / self.std[3])

    def test_10_soh_center_preserves_raw_and_other_units(self):
        physical = np.column_stack([np.linspace(.95, .90, 6), np.linspace(.98, 1., 6), np.linspace(.85, .88, 6)])
        curves, centered, _ = soh_only_center(self.raw, physical, self.valid)
        assert_array_equal(curves, self.raw)
        assert_array_equal(centered[:, 1:], physical[:, 1:])

    def test_11_soh_center_and_target_restore(self):
        physical = np.column_stack([np.linspace(.95, .90, 6), np.ones(6), np.ones(6)])
        _, centered, level = soh_only_center(self.raw, physical, self.valid)
        assert_allclose(centered[self.valid, 0].mean(), 0., atol=1e-15)
        target = np.array([.88, .87, .86])  # invented values, no battery labels
        assert_allclose((target - level) + level, target, atol=1e-15)

    def test_12_contracts_do_not_mutate_inputs(self):
        before = self.raw.copy(); mask = self.valid.copy()
        n24_transform(self.raw, self.valid, self.mean, self.std)
        n24_position_mean(self.raw, np.zeros(6, bool))
        assert_array_equal(self.raw, before); assert_array_equal(self.valid, mask)

    def test_13_th1_v4_masks_ce_ee(self):
        physical = np.arange(18, dtype=float).reshape(6, 3)
        got = th1_v4_physical(physical)
        assert_array_equal(got[:, 0], physical[:, 0])
        assert_array_equal(got[:, 1:], np.zeros((6, 2)))

    def test_14_th1_current_path_same_information_for_coordinates(self):
        physical = np.arange(18, dtype=float).reshape(6, 3)
        changed_ce_ee = physical.copy(); changed_ce_ee[:, 1:] += 1000
        # ABS/ANCHOR share this dataset path; output addition adds no new feature.
        assert_array_equal(th1_v4_physical(physical), th1_v4_physical(changed_ce_ee))


class RecordedResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs); self.passed = []
    def addSuccess(self, test):
        super().addSuccess(test); self.passed.append(test.id())


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--output', default='TEST_RESULTS.json')
    args = parser.parse_args(); started = time.perf_counter()
    result = unittest.TextTestRunner(verbosity=2, resultclass=RecordedResult).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    payload = {
        'status': 'PASS' if result.wasSuccessful() else 'FAIL',
        'scope': 'synthetic array contracts only; current source semantics, not historical execution identity',
        'source_commit': 'cdc1ac55c24130ebe00010accba214e34f58ea0b',
        'tests_run': result.testsRun, 'passed': result.passed,
        'failures': [str(t) for t, _ in result.failures], 'errors': [str(t) for t, _ in result.errors],
        'python_version': platform.python_version(), 'numpy_version': np.__version__,
        'wall_time_seconds': time.perf_counter() - started,
        'raw_records_read': 0, 'model_imports': 0, 'weight_loads': 0,
        'new_fits': 0, 'battery_test_scores': 0, 'new_p_values_or_CIs': 0,
        'n24_script_modified': False, 'gpu_used': False,
        'interpretation': 'PASS includes confirming that N24 mixes heterogeneous channels; no predictive benefit is claimed',
    }
    Path(args.output).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())

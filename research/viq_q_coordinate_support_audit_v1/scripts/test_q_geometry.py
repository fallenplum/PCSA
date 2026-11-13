"""Synthetic input-only regressions for Q coordinates, mask gaps and support."""
from __future__ import annotations

import json
import unittest

import numpy as np

import q_geometry as qg


def curve(q):
    q = np.asarray(q, dtype=np.float64)
    values = np.zeros((150, 3), dtype=np.float64)
    values[:, 0], values[:, 1] = 3.7, 1.
    values[:len(q), 2] = q
    mask = np.arange(150) < len(q)
    return values, mask


class QGeometryTests(unittest.TestCase):
    def test_increasing_and_decreasing_keep_signed_coordinate(self):
        increasing = qg.record_geometry(*curve([2, 3, 5]))
        decreasing = qg.record_geometry(*curve([5, 3, 2]))
        self.assertEqual(increasing['metrics']['direction'], 'increasing')
        self.assertEqual(decreasing['metrics']['direction'], 'decreasing')
        self.assertEqual(increasing['supports']['shifted'], [(0., 3.)])
        self.assertEqual(increasing['supports']['relative_range'], [(0., 1.)])
        self.assertEqual(decreasing['supports']['relative_range'], [(-1., 0.)])
        self.assertEqual(decreasing['metrics']['Q_net'], -3.)

    def test_translation_and_common_positive_scaling(self):
        first = qg.record_geometry(*curve([2., 2.5, 4.]))
        translated = qg.record_geometry(*curve([102., 102.5, 104.]))
        scaled = qg.record_geometry(*curve([6., 7.5, 12.]))
        for name in ('shifted', 'relative_range', 'relative_endpoint_sensitivity'):
            np.testing.assert_allclose(first['supports'][name], translated['supports'][name])
        np.testing.assert_allclose(first['supports']['relative_range'], scaled['supports']['relative_range'])
        self.assertEqual(scaled['metrics']['raw_support_length'], 3 * first['metrics']['raw_support_length'])

    def test_mask_gap_remains_unsupported(self):
        values, mask = curve([0, 1, 2, 3, 4, 5])
        mask[2:4] = False
        result = qg.record_geometry(values, mask)
        self.assertEqual(result['supports']['raw'], [(0., 1.), (4., 5.)])
        self.assertEqual(result['metrics']['raw_support_length'], 2.)
        self.assertEqual(result['metrics']['Q_range'], 5.)
        self.assertEqual(result['metrics']['mask_runs'], 2)
        self.assertEqual(result['metrics']['adjacent_edges'], 2)
        self.assertEqual(result['metrics']['Q_total_variation'], 2.)

    def test_isolated_points_have_range_and_no_continuous_length(self):
        values, mask = curve([0, 1, 2])
        mask[1] = False
        result = qg.record_geometry(values, mask)
        self.assertTrue(result['metrics']['range_valid'])
        self.assertEqual(result['metrics']['direction'], 'no_adjacent_edges')
        self.assertIsNone(result['metrics']['Q_total_variation'])
        self.assertEqual(result['supports']['relative_range'], [])
        self.assertIsNone(qg.coverage_stats([[], []])['intersection_over_mean'])

    def test_turn_keeps_range_and_endpoint_sensitivity_is_na(self):
        result = qg.record_geometry(*curve([0, 1, 0]))
        self.assertEqual(result['metrics']['direction'], 'mixed')
        self.assertEqual(result['metrics']['direction_reversals'], 1)
        self.assertEqual(result['metrics']['Q_range'], 1.)
        self.assertEqual(result['metrics']['Q_net'], 0.)
        self.assertEqual(result['supports']['relative_range'], [(0., 1.)])
        self.assertIsNone(result['supports']['relative_endpoint_sensitivity'])

    def test_direction_reversal_does_not_cross_a_mask_gap(self):
        values, mask = curve([0, 1, 5, 4, 3])
        mask[2] = False
        result = qg.record_geometry(values, mask)
        self.assertEqual(result['metrics']['direction'], 'mixed')
        self.assertEqual(result['metrics']['direction_reversals'], 0)
        self.assertEqual(result['metrics']['positive_edges'], 1)
        self.assertEqual(result['metrics']['negative_edges'], 1)

    def test_masked_nan_and_huge_values_do_not_enter_arithmetic(self):
        values, mask = curve([0., 1., 2.])
        expected = qg.record_geometry(values, mask)
        values[~mask] = np.nan
        values[-1] = [1e300, -1e300, 1e300]
        with np.errstate(all='raise'):
            result = qg.record_geometry(values, mask)
        self.assertEqual(result['supports'], expected['supports'])
        self.assertEqual(result['coordinate_bounds'], expected['coordinate_bounds'])
        self.assertEqual(result['metrics']['masked_nonfinite_points'], 146)

    def test_mask_true_nonfinite_viq_excluded_with_count(self):
        values, mask = curve([0., 1., 2., 3.])
        values[1, 0] = np.nan
        result = qg.record_geometry(values, mask)
        self.assertEqual(result['metrics']['orig_mask_nonfinite_points'], 1)
        self.assertEqual(result['metrics']['valid_points'], 3)
        self.assertEqual(result['supports']['raw'], [(2., 3.)])
        self.assertEqual(result['metrics']['first_valid_index'], 0)

    def test_empty_and_constant_curves_are_retained(self):
        empty = qg.record_geometry(*curve([]))
        constant = qg.record_geometry(*curve([.3, .3, .3]))
        self.assertEqual(empty['metrics']['direction'], 'no_valid_points')
        self.assertIsNone(empty['metrics']['Q_start'])
        self.assertEqual(constant['metrics']['direction'], 'flat')
        self.assertEqual(constant['coordinate_bounds']['raw'], (.3, .3))
        self.assertEqual(constant['coordinate_bounds']['shifted'], (0., 0.))
        for name in qg.COORDINATES:
            self.assertIsNone(constant['supports'][name])
        json.dumps(empty, allow_nan=False)
        json.dumps(constant, allow_nan=False)

    def test_small_nonzero_edges_keep_geometry_separate_from_direction_tolerance(self):
        result = qg.record_geometry(*curve([0., 6e-9, 12e-9]))
        self.assertTrue(result['metrics']['range_valid'])
        self.assertEqual(result['metrics']['direction'], 'flat')
        self.assertEqual(result['metrics']['flat_edges'], 2)
        self.assertEqual(result['metrics']['nonzero_adjacent_edges'], 2)
        self.assertEqual(result['supports']['relative_range'], [(0., 1.)])

    def test_equal_relative_bounds_do_not_force_equal_VIQ(self):
        left, mask = curve([0, 1, 2])
        right = left.copy()
        right[:, 0] += .8
        right[:, 1] *= 3
        a, b = qg.record_geometry(left, mask), qg.record_geometry(right, mask)
        self.assertEqual(a['coordinate_bounds']['relative_range'], b['coordinate_bounds']['relative_range'])
        self.assertFalse(np.array_equal(left[mask], right[mask]))

    def test_interval_union_intersection_and_input_validation(self):
        self.assertEqual(qg.union_intervals([(4, 5), (0, 1), (1, 2), (.5, 1.5), (3, 3)]),
                         [(0., 2.), (4., 5.)])
        self.assertEqual(qg.intersection_intervals([(0, 1)], [(1, 2)]), [])
        self.assertEqual(qg.intersection_intervals([(0, 2), (4, 5)], [(1, 4.5)]), [(1., 2.), (4., 4.5)])
        for parts in [[(2, 1)], [(np.nan, 1)], [(0, np.inf)]]:
            with self.assertRaises(ValueError):
                qg.union_intervals(parts)

    def test_empty_units_and_requested_slots_stay_in_denominator(self):
        supports = [[(0, 1)]] * 3
        result = qg.coverage_stats(supports, requested_count=100)
        self.assertEqual(result['available_records'], 3)
        self.assertEqual(result['coverage80_available_length'], 1.)
        self.assertEqual(result['coverage80_requested_length'], 0.)
        self.assertEqual(result['coverage100_requested_length'], 0.)
        including_empty = qg.coverage_stats([[(0, 1)], []], requested_count=2)
        self.assertEqual(including_empty['available_records'], 2)
        self.assertEqual(including_empty['mean_support_length'], .5)
        self.assertEqual(including_empty['intersection_length'], 0.)
        self.assertEqual(including_empty['pairwise_jaccard_mean'], 0.)
        self.assertEqual(including_empty['pairwise_jaccard_valid_pairs'], 1)

    def test_zero_and_single_unit_comparability_is_na(self):
        for supports in ([], [[]], [[], []], [[(0, 1)]]):
            result = qg.coverage_stats(supports)
            self.assertIsNone(result['intersection_over_mean'])
        self.assertIsNone(qg.coverage_stats([])['mean_support_length'])
        self.assertEqual(qg.coverage_stats([[], []])['mean_support_length'], 0.)
        self.assertEqual(qg.pairwise_jaccard([[], []]), (None, 0, 1))

    def test_coverage80_ceil_threshold_and_overlap_counts_units_once(self):
        supports = [[(0, 1)], [(0, 1)], [(0, 1)], [(0, 1)], []]
        self.assertEqual(qg.coverage_intervals(supports, 4), [(0., 1.)])
        self.assertEqual(qg.coverage_intervals(supports, 5), [])
        result = qg.coverage_stats(supports, requested_count=5)
        self.assertEqual(result['coverage80_available_length'], 1.)
        self.assertEqual(result['coverage80_requested_length'], 1.)
        self.assertEqual(qg.coverage_intervals([[(0, 2), (.5, 1.5)], []], 2), [])

    def test_all_pairwise_intersections_positive_with_empty_joint_intersection(self):
        supports = [[(0, 1), (4, 5)], [(0, 1), (2, 3)], [(2, 3), (4, 5)]]
        self.assertEqual(qg.coverage_intervals(supports, 3), [])
        mean, valid, total = qg.pairwise_jaccard(supports)
        self.assertAlmostEqual(mean, 1 / 3)
        self.assertEqual((valid, total), (3, 3))
        self.assertEqual(qg.coverage_stats(supports)['intersection_length'], 0.)

    def test_cell_equal_and_record_pooled_means_have_different_denominators(self):
        cell_a = np.ones(100)
        cell_b = np.asarray([10.])
        self.assertEqual(np.mean([cell_a.mean(), cell_b.mean()]), 5.5)
        self.assertAlmostEqual(np.r_[cell_a, cell_b].mean(), 110 / 101)

    def test_main_coordinate_eligibility_matches_and_no_inputs_mutate(self):
        for q in ([], [0.], [0., 0.], [0., 1.], [1., 0., 2.], [0., 1., 0.]):
            values, mask = curve(q)
            before_values, before_mask = values.copy(), mask.copy()
            result = qg.record_geometry(values, mask)
            states = [result['supports'][name] is not None for name in qg.COORDINATES[:3]]
            self.assertEqual(states, [result['metrics']['range_valid']] * 3)
            np.testing.assert_array_equal(values, before_values)
            np.testing.assert_array_equal(mask, before_mask)
            json.dumps(result, allow_nan=False)


if __name__ == '__main__':
    unittest.main()

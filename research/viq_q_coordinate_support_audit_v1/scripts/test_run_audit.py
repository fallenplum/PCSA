"""Regression tests for pairing, early/late eligibility and battery weighting."""
import unittest
from unittest.mock import patch

import numpy as np

import run_audit as audit


def cell(offset=0., available=100):
    values = np.zeros((100, 2, 150, 3), np.float64)
    values[..., 0] = np.linspace(3., 4., 150)
    values[:, 0, :, 1] = 1.
    values[:, 1, :, 1] = -1.
    values[..., 2] = offset + np.linspace(0., 1., 150)
    mask = np.ones((100, 2, 150), bool)
    mask[available:] = False
    return values, mask


class IntegrationTests(unittest.TestCase):
    def test_early_late_requires_three_observed_records(self):
        values, mask = cell()
        mask[:] = False
        mask[[0, 1, 80, 81, 82]] = True
        records, phases, coverages, populations = audit.process_cell(('toy', 'toy', values, mask))
        self.assertEqual(len(records), 200)
        for row in coverages:
            self.assertEqual(row['available_records'], 5)
            self.assertEqual(row['early_available_records'], 2)
            self.assertEqual(row['late_available_records'], 3)
            self.assertIsNone(row['early_late_80_available_jaccard'])
            self.assertIsNone(row['early80_available_length'])
            self.assertEqual(row['late80_available_length'], 1.)
            self.assertEqual(row['coverage80_requested_length'], 0.)
        self.assertTrue(all(row['observed_records'] == 5 for row in phases))
        self.assertTrue(all(len(row['support']) == 1 for row in populations))

    def test_single_observation_cv_is_not_stability_evidence(self):
        _, phases, _, _ = audit.process_cell(('single', 'toy', *cell(available=1)))
        for row in phases:
            self.assertEqual(row['observed_records'], 1)
            self.assertIsNone(row['Q_range_CV'])

    def test_battery_weighting_and_public_deidentification(self):
        first = audit.process_cell(('id1', 'toy', *cell(offset=0., available=10)))
        second = audit.process_cell(('id2', 'toy', *cell(offset=10., available=100)))
        combined = [left + right for left, right in zip(first, second)]
        with patch.object(audit, 'COUNTS', {'toy': 2}):
            tables = audit.aggregate(*combined)
        for row in tables['DOMAIN_PHASE_Q']:
            self.assertEqual(row['batteries'], 2)
            self.assertEqual(row['requested_record_slots'], 200)
            self.assertEqual(row['observed_record_slots'], 110)
            self.assertEqual(row['Q_start_cell_median_median'], 5.)
        for table in tables.values():
            for row in table:
                self.assertNotIn('cell_id', row)

    def test_all_missing_and_constant_phases_remain(self):
        values, mask = cell()
        values[..., 2] = 5.
        mask[:, 1] = False
        values[:, 1] = np.nan
        records, phases, coverages, populations = audit.process_cell(('id', 'toy', values, mask))
        self.assertEqual(len(records), 200)
        self.assertEqual(phases[0]['observed_records'], 100)
        self.assertEqual(phases[0]['range_valid_records'], 0)
        self.assertEqual(phases[1]['observed_records'], 0)
        self.assertTrue(all(row['available_records'] == 0 for row in coverages))
        self.assertTrue(all(row['intersection_over_mean'] is None for row in coverages))
        with patch.object(audit, 'COUNTS', {'toy': 1}):
            tables = audit.aggregate(records, phases, coverages, populations)
        self.assertTrue(tables['DOMAIN_COMMON_INTERVALS'])
        for row in tables['DOMAIN_COMMON_INTERVALS']:
            self.assertIsNone(row['lower'])
            if row['population'] == 'all_frozen_cells':
                self.assertEqual(row['length'], 0.)
                self.assertEqual(row['support_status'], 'EMPTY_COMMON_SUPPORT')
            else:
                self.assertIsNone(row['length'])
                self.assertIsNone(row['required_cells'])
                self.assertEqual(row['support_status'], 'NO_ELIGIBLE_CELLS')


if __name__ == '__main__':
    unittest.main()

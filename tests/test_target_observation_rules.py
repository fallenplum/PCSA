"""Prediction-free synthetic capacity support and source-association checks."""
import unittest
import warnings

import numpy as np

from scripts.target_observation_validity.observation import RULE_CONFIG, classify_record


def record(current, capacity, time=None, voltage=None):
    n = len(current)
    return dict(current_in_A=current, discharge_capacity_in_Ah=capacity,
                time_in_s=list(range(n)) if time is None else time,
                voltage_in_V=[3.7] * n if voltage is None else voltage)


class ObservationRuleTests(unittest.TestCase):
    def test_real_low_capacity_and_partial_discharge_are_not_health_filtered(self):
        value = classify_record(record([-.1, -.1, -.1], [0., .001, .002]), 1., .5)
        self.assertEqual(value["capacity_observation_state"], "supported")
        self.assertEqual(value["record_local_capacity_ratio"], .004)
        self.assertEqual(value["measurement_semantics"], "operational_capacity_proxy")
        # Same quantized maximum in a different record is not a copy criterion.
        again = classify_record(record([-.2, -.2], [0., .002]), 1., .5)
        self.assertEqual(again["capacity_observation_state"], "supported")

    def test_zero_placeholder_and_charge_only_capacity_carry_are_invalid(self):
        for row in (record([0., 0., 0.], [0., 0., 0.]),
                    record([.1, .1, 0.], [1., 1., 1.])):
            with self.subTest(row=row):
                self.assertEqual(classify_record(row, 1., 1.)["capacity_observation_state"], "invalid")

    def test_low_rate_or_zero_counter_with_discharge_remains_uncertain(self):
        low_rate = classify_record(record([-.005, -.005], [0., .1]), 1., 1.)
        self.assertEqual(low_rate["capacity_observation_state"], "uncertain")
        self.assertEqual(low_rate["reason"], "only_below_engineering_threshold_negative_current")
        constant = classify_record(record([-.2, -.2], [0., 0.]), 1., 1.)
        self.assertEqual(constant["capacity_observation_state"], "uncertain")

    def test_continuous_rest_peak_is_supported_but_phase_and_gap_are_not_bridged(self):
        row = record([-.1, -.1, 0., 0.], [0., 1., 1.1, 1.1])
        result = classify_record(row, 1., 1.)
        self.assertEqual(result["capacity_observation_state"], "supported")
        self.assertEqual(result["capacity_max_association"], "continuous_noncharging_tail_after_discharge")
        for changed in (record([-.1, -.1, .1, 0.], [0., 1., 1.1, 1.1]),
                        record([-.1, -.1, 0., 0.], [0., 1., 1.1, 1.1], time=[0., 1., 100., 101.])):
            with self.subTest(changed=changed):
                self.assertEqual(classify_record(changed, 1., 1.)["capacity_observation_state"], "uncertain")

    def test_one_time_defect_does_not_discard_other_supported_run(self):
        row = record([.1, .1, -.2, -.2, -.2], [0., 0., 0., .5, 1.], time=[0., 0., 1., 2., 3.])
        value = classify_record(row, 1., 1.)
        self.assertEqual(value["capacity_observation_state"], "supported")
        self.assertEqual(value["nonpositive_time_edges"], 1)
        unlinked_max = record([.1, -.2, -.2, -.2], [2., 0., .5, 1.])
        self.assertEqual(classify_record(unlinked_max, 1., 1.)["capacity_observation_state"], "uncertain")

    def test_missing_or_nonfinite_sources_do_not_enter_invalid_arithmetic(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            row = record([-.1, -.1, 0., 0.], [0., 1., 1., 1.], time=[0., 1., np.inf, np.inf])
            self.assertEqual(classify_record(row, 1., 1.)["capacity_observation_state"], "supported")
            bad = classify_record(record([-.1, -.1], [0., np.nan]), 1., 1.)
            self.assertEqual(bad["capacity_observation_state"], "invalid")
        self.assertEqual(classify_record({}, 1., 1.)["capacity_observation_state"], "uncertain")
        self.assertEqual(classify_record(record([-.1, -.1], [0., 1.]), None, 1.)["capacity_observation_state"], "uncertain")
        with self.assertRaises(ValueError):
            classify_record(record([-.1, -.1], [0., 1.]), 1., 1., config=dict(RULE_CONFIG, phase_current_threshold_C=.1))


if __name__ == "__main__":
    unittest.main()

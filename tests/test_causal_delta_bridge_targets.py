"""Synthetic label-bridge contracts; zero real data, models or optimizer steps."""
import unittest
import warnings

import numpy as np

from scripts.causal_delta_bridge.targets import (
    DECLARED_CLEANED, INVALID_VALUE, UNOBSERVED_DERIVED,
    UPSTREAM_CLEANING_UNKNOWN, bridge_target,
)


class ExactTargetBridgeTests(unittest.TestCase):
    def test_explicit_cycle_join_preserves_gaps_and_excludes_unobserved_tail(self):
        proc = {"cycle_numbers": [2, 3, 100, 101, 103, 104],
                "SOH": [1., .99, .98, .97, .96, .95]}
        value = bridge_target(proc, [2, 3, 100, 101, 103])
        self.assertEqual(np.flatnonzero(value["target_mask"]).tolist(), [100, 102])
        self.assertFalse(value["observed_support"][103])
        self.assertTrue(value["provenance"][103] & UNOBSERVED_DERIVED)
        self.assertEqual(value["processed_ordinal_index"][100], 3)
        self.assertEqual(value["processed_ordinal_index"][101], -1)
        self.assertAlmostEqual(value["metadata"]["origin_processed_SOH100"], .98, places=6)
        self.assertEqual(value["metadata"]["old_ordinal_prefix_new_canonical_future_points"], 2)
        self.assertEqual(value["metadata"]["unsupported_tail_rows"], 1)

    def test_canonical_future_does_not_reuse_ordinal_mask(self):
        cycles = np.arange(2, 152)
        soh = np.linspace(1., .8, len(cycles)).astype(np.float32)
        legacy = np.zeros(5000, dtype=np.float32)
        legacy[:len(soh)] = (soh - np.float32(.8)) / np.float32(.2)
        mask = np.zeros(5000, dtype=np.uint8)
        mask[100:len(soh)] = 1
        value = bridge_target({"cycle_numbers": cycles, "SOH": soh}, cycles,
                              legacy_encoded=legacy, legacy_mask=mask)
        self.assertTrue(value["target_mask"][100])  # cycle101, old ordinal99.
        self.assertEqual(value["metadata"]["old_ordinal_prefix_new_canonical_future_points"], 1)
        self.assertTrue(value["metadata"]["legacy_lineage"]["encoded_values_exact"])
        changed = legacy.copy()
        changed[102] += np.float32(1e-6)
        with self.assertRaisesRegex(ValueError, "NOT_EXACT"):
            bridge_target({"cycle_numbers": cycles, "SOH": soh}, cycles,
                          legacy_encoded=changed, legacy_mask=mask)
        wrong_mask = mask.copy()
        wrong_mask[99] = 1
        with self.assertRaisesRegex(ValueError, "MASK_CHANGED"):
            bridge_target({"cycle_numbers": cycles, "SOH": soh}, cycles,
                          legacy_encoded=legacy, legacy_mask=wrong_mask)

    def test_limit_is_coordinate_based_not_array_length_or_eol(self):
        value = bridge_target({"cycle_numbers": [100, 101, 102, 5001],
                               "SOH": [1., .99, .98, .79]}, [100, 101, 102, 5001])
        self.assertEqual(value["target_encoded"].shape, (5000,))
        self.assertEqual(np.flatnonzero(value["target_mask"]).tolist(), [100, 101])
        self.assertEqual(value["metadata"]["truncated_processed_rows_after_max_cycle"], 1)
        self.assertEqual(value["metadata"]["legacy_array_length_endpoint"], 4)
        self.assertEqual(value["metadata"]["legacy_last_supplied_cycle"], 5001)
        self.assertEqual(value["metadata"]["processed_threshold_first_crossing_cycle"], 5001)
        self.assertNotEqual(value["metadata"]["endpoint_semantics"], "VERIFIED_EOL")

    def test_ambiguous_and_noncanonical_mapping_fails_without_row_fallback(self):
        for cycles in ([100, 100], [0, 1], [100.5, 101], [101, 100], [100, np.nan]):
            with self.subTest(cycles=cycles), self.assertRaises(ValueError):
                bridge_target({"cycle_numbers": cycles, "SOH": [1., .99]}, [100, 101])
        with self.assertRaisesRegex(ValueError, "DUPLICATE"):
            bridge_target({"cycle_numbers": [100, 101], "SOH": [1., .99]}, [100, 100])
        with self.assertRaisesRegex(ValueError, "LENGTH"):
            bridge_target({"cycle_numbers": [100], "SOH": [1., .99]}, [100, 101])
        with self.assertRaisesRegex(ValueError, "EXPLICIT"):
            bridge_target({"SOH": [1., .99]}, [100, 101])

    def test_nonfinite_labels_are_masked_before_arithmetic_and_identity_retained(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            value = bridge_target({"cycle_numbers": [100, 101, 102],
                                   "SOH": [1., np.nan, np.inf]}, [100, 101, 102])
        self.assertFalse(value["target_mask"].any())
        self.assertTrue(np.isfinite(value["target_encoded"]).all())
        self.assertEqual(value["metadata"]["nonfinite_processed_rows_excluded"], 2)
        self.assertTrue(value["provenance"][100] & INVALID_VALUE)
        self.assertFalse(value["metadata"]["has_scored_future"])

    def test_cleaning_evidence_does_not_certify_upstream_or_move_anchor(self):
        proc = {"cycle_numbers": [100, 101], "SOH": [.95, .94],
                "SOH_original": [.96, .94], "anomalies": [{"start_idx": 0, "end_idx": 0}]}
        value = bridge_target(proc, [100, 101])
        self.assertTrue(value["provenance"][99] & DECLARED_CLEANED)
        self.assertTrue(value["provenance"][99] & UPSTREAM_CLEANING_UNKNOWN)
        self.assertEqual(value["metadata"]["upstream_cleaning_unknown_rows"], 2)
        self.assertAlmostEqual(float(value["target_encoded"][100]), (.94-.8)/.2, places=6)
        self.assertAlmostEqual(value["metadata"]["origin_processed_SOH100"], .95, places=6)

    def test_no_future_and_empty_products_remain_explicit_not_zero_risk(self):
        value = bridge_target({"cycle_numbers": [1, 100], "SOH": [1., .99]}, [1, 100])
        self.assertFalse(value["target_mask"].any())
        self.assertEqual(value["metadata"]["scored_future_points"], 0)
        empty = bridge_target({"cycle_numbers": np.array([], dtype=np.int64), "SOH": []},
                              np.array([], dtype=np.int64))
        self.assertFalse(empty["metadata"]["has_scored_future"])
        self.assertIsNone(empty["metadata"]["origin_processed_SOH100"])
        self.assertIsNone(empty["metadata"]["legacy_last_supplied_cycle"])


if __name__ == "__main__":
    unittest.main()

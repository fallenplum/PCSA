"""Synthetic prefix/cohort-boundary checks; no arrays from actual batteries."""
from __future__ import annotations

import copy
import unittest

import numpy as np

from scripts.causal_delta_bridge import legacy_c_primitives as legacy
from scripts.causal_delta_bridge import prefix


def record(cycle: int, *, soh: float = .95, voltage: float = 3.7):
    return {"cycle_number": cycle, "time_in_s": np.arange(8, dtype=float),
            "voltage_in_V": np.full(8, voltage),
            "current_in_A": np.array([1., 1., 1., 0., -1., -1., -1., -1.]),
            "charge_capacity_in_Ah": np.array([0., .4, .8, .8, .8, .8, .8, .8]),
            "discharge_capacity_in_Ah": np.array([0., 0., 0., 0., .1, .4, .7, soh])}


def raw(cycles=range(1, 102)):
    return {"nominal_capacity_in_Ah": 1., "SOC_interval": [0., 1.],
            "cycle_data": [record(c) for c in cycles], "EOL": 12345, "SOH": [object()]}


def same_arrays(test, a, b):
    test.assertEqual(set(a), set(b))
    for key in a:
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)


def c_cache(product):
    selected = legacy.extract_prefix_records(product, 100)
    values = legacy.prefix_features(product)
    receipt = {"nominal_capacity_Ah": 1., "DoD": 1., "downstream_prefix_only": True,
               "nominal_override_applied": False,
               "supplied_record_coordinates": legacy.record_coordinates(selected)}
    return values, receipt


class CanonicalPrefixTests(unittest.TestCase):
    def test_fixed_primitives_source_identity(self):
        prefix.verify_pinned_primitives()

    def test_real_slots_missing_preserved_anchor_uses_cycle100(self):
        product = raw([c for c in range(2, 107) if c not in (17, 18, 57)])
        product["cycle_data"][next(i for i, r in enumerate(product["cycle_data"]) if r["cycle_number"] == 100)]["discharge_capacity_in_Ah"][-1] = .91
        value = prefix.build_prefix(product)
        a = value["arrays"]
        self.assertTrue(value["metadata"]["eligible"])
        self.assertEqual(value["metadata"]["selected_record_count"], 96)
        self.assertEqual(value["metadata"]["missing_canonical_slots"], [1, 17, 18, 57])
        self.assertEqual(a["source_record_index"][99], 95)
        self.assertAlmostEqual(float(a["anchor_encoded"]), (.91 - .8) / .2, places=5)
        self.assertFalse(a["soh_mask"][0])
        self.assertTrue(a["soh_mask"][99])

    def test_future_numeric_capacity_eol_and_suffix_length_have_no_effect(self):
        product = raw(); before = prefix.build_prefix(product)
        changed = copy.deepcopy(product)
        changed["cycle_data"][-1] = {"cycle_number": 101, "discharge_capacity_in_Ah": object(),
                                    "voltage_in_V": object(), "time_in_s": object()}
        changed["cycle_data"].append(object())
        changed["EOL"], changed["SOH"] = object(), object()
        after = prefix.build_prefix(changed)
        same_arrays(self, before["arrays"], after["arrays"])
        self.assertEqual(before["metadata"], after["metadata"])
        truncated = copy.deepcopy(product); truncated["cycle_data"] = truncated["cycle_data"][:100]
        same_arrays(self, before["arrays"], prefix.build_prefix(truncated)["arrays"])

    def test_positive_integer_coordinate_no_implicit_zero_base(self):
        for cycles in ([0, 1, 100], [1, 2.5, 100], [True, 100], ["1", 100], [1, 1, 100], [2, 1, 100]):
            with self.subTest(cycles=cycles), self.assertRaises(prefix.PrefixContractError):
                prefix.build_prefix(raw(cycles))

    def test_no_latest_valid_anchor_substitution(self):
        value = prefix.build_prefix(raw(range(1, 100)))
        self.assertFalse(value["metadata"]["eligible"])
        self.assertEqual(float(value["arrays"]["anchor_encoded"]), 0.)
        product = raw(); product["cycle_data"][99]["discharge_capacity_in_Ah"][:] = np.nan
        value = prefix.build_prefix(product)
        self.assertFalse(value["metadata"]["eligible"])
        self.assertTrue(value["arrays"]["soh_mask"][98])
        self.assertFalse(value["arrays"]["soh_mask"][99])

    def test_soh_and_raw_masks_are_separate(self):
        product = raw([1, 100, 101]); product["cycle_data"][0]["voltage_in_V"][:] = np.nan
        a = prefix.build_prefix(product)["arrays"]
        self.assertTrue(a["soh_mask"][0]); self.assertFalse(a["point_mask"][0].any())
        self.assertTrue(a["soh_mask"][99])
        self.assertFalse(a["soh_mask"][1:99].any())

    def test_phase_source_indices_and_values_reconstruct_exact_support(self):
        product = raw([1, 100]); a = prefix.build_prefix(product)["arrays"]
        for slot in (0, 99):
            r = product["cycle_data"][int(a["source_record_index"][slot])]
            for phase, capacity in enumerate(("charge_capacity_in_Ah", "discharge_capacity_in_Ah")):
                take = a["point_mask"][slot, phase]
                lo, hi, alpha = (a[k][slot, phase, take] for k in ("left", "right", "weight"))
                self.assertTrue(take.any())
                self.assertTrue(np.all(np.asarray(r["current_in_A"])[lo] > .01) if phase == 0
                                else np.all(np.asarray(r["current_in_A"])[lo] < -.01))
                channels = np.stack((r["voltage_in_V"], r["current_in_A"], r[capacity]))
                rebuilt = (channels[:, lo] * (1 - alpha) + channels[:, hi] * alpha).astype(np.float32)
                np.testing.assert_allclose(a["RAW"][slot, phase][:, take], rebuilt, atol=1e-7, rtol=1e-7)

    def test_cache_reindex_is_exact_to_new_record_local_primitive(self):
        product = raw([c for c in range(2, 111) if c not in (5, 17, 57)])
        cached, receipt = c_cache(product)
        actual = prefix.build_prefix_from_c_cache(cached, receipt)
        expected = prefix.build_prefix(product)
        same_arrays(self, actual["arrays"], expected["arrays"])
        self.assertTrue(actual["metadata"]["cached_out_of_prefix_values_may_have_been_materialized"])
        changed = copy.deepcopy(cached)
        for index, cycle in enumerate(receipt["supplied_record_coordinates"]["supplied_cycle_number"]):
            if cycle > 100:
                for key in ("RAW", "soh_real", "weight", "grid_time"):
                    changed[key][index] = np.nan
        same_arrays(self, actual["arrays"], prefix.build_prefix_from_c_cache(changed, receipt)["arrays"])

    def test_cache_point_channel_mismatch_rejected(self):
        cached, receipt = c_cache(raw())
        cached["observed"] = np.broadcast_to(cached["point_valid"][:, :, None, :], cached["RAW"].shape).copy()
        cached["observed"][0, 0, 0, 0] ^= True
        with self.assertRaises(prefix.PrefixContractError):
            prefix.build_prefix_from_c_cache(cached, receipt)

    def test_masks_exclude_invalid_nan_and_anchor_is_not_standardized(self):
        a = prefix.build_prefix(raw([1, 100]))["arrays"]
        b = copy.deepcopy(a)
        b["soh_real"][~b["soh_mask"]] = np.nan
        b["RAW"][~np.broadcast_to(b["point_mask"][:, :, None, :], b["RAW"].shape)] = np.nan
        first, second = prefix.fit_source_scaler([a]), prefix.fit_source_scaler([b])
        self.assertEqual(first, second)
        self.assertEqual(first["soh_count"], 2)
        output = prefix.apply_source_scaler(b, second)
        self.assertTrue(np.isfinite(output["RAW"]).all())
        self.assertTrue(np.isfinite(output["S"]).all())
        self.assertEqual(float(output["z100"]), float(a["anchor_encoded"]))
        self.assertTrue(np.all(output["physical"][:, 1:] == 0.))
        self.assertTrue(np.all(output["S"][~output["soh_mask"]] == 0.))

    def test_observed_nan_fails_and_scaler_has_no_delta_normalization(self):
        a = prefix.build_prefix(raw([1, 100]))["arrays"]
        self.assertFalse(prefix.fit_source_scaler([a])["delta_specific_scaler"])
        a["soh_real"][0] = np.nan
        with self.assertRaises(prefix.PrefixContractError):
            prefix.fit_source_scaler([a])


if __name__ == "__main__":
    unittest.main()

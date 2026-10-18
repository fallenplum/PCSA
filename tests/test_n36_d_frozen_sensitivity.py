"""Synthetic acceptance only: no optimizer, real corpus or existing predictions."""
from pathlib import Path
import inspect
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import diagnose_n36_d_frozen_sensitivity as audit


class MatchingTests(unittest.TestCase):
    def test_domain_self_exclusion_and_singleton(self):
        z = np.zeros((3, 8))
        donors, distance = audit.donor_map(z, np.ones((3, 100)), ["a", "b", "c"], ["x", "x", "y"])
        np.testing.assert_array_equal(donors, [1, 0, -1])
        self.assertTrue(np.isnan(distance[2]))

    def test_lexicographic_tie_not_input_order(self):
        z = np.zeros((3, 8))
        donors, _ = audit.donor_map(z, np.ones((3, 100)), ["z", "b", "a"], ["x"] * 3)
        self.assertEqual(donors[0], 2)

    def test_distance_uses_all_eight_soh_coordinates(self):
        z = np.zeros((3, 8)); z[1, 7] = 2; z[2, 7] = 1
        donors, distances = audit.donor_map(z, np.ones((3, 100)), ["a", "b", "c"], ["x"] * 3)
        self.assertEqual(donors[0], 2)
        self.assertEqual(distances[0], 1 / 8)

    def test_recipient_support_must_be_covered(self):
        z = np.zeros((2, 8)); masks = np.ones((2, 100)); masks[1, 3] = 0
        donors, _ = audit.donor_map(z, masks, ["a", "b"], ["x", "x"])
        np.testing.assert_array_equal(donors, [-1, 0])

    def test_no_label_or_future_matching_argument(self):
        self.assertEqual(tuple(inspect.signature(audit.donor_map).parameters), ("soh_z", "masks", "ids", "domains"))

    def test_duplicate_identity_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "DUPLICATE"):
            audit.donor_map(np.zeros((2, 8)), np.ones((2, 100)), ["a", "a"], ["x", "x"])


class DistributionTests(unittest.TestCase):
    def test_source_mean_is_zero_z_and_range_fraction(self):
        values = np.zeros((2, 45)); values[1, :9] = 2
        result = audit.reference_deviation(values, np.zeros(45), np.ones(45), -np.ones(45), np.ones(45))
        self.assertEqual(result["reference_rms_z"][0], 0)
        self.assertAlmostEqual(result["reference_outside_source_range_fraction"][1], .2)
        self.assertEqual(result["reference_max_abs_z"][1], 2)

    def test_nonpositive_source_standard_deviation_rejected(self):
        with self.assertRaisesRegex(ValueError, "INVALID_SOURCE"):
            audit.reference_deviation(np.zeros((1, 45)), np.zeros(45), np.zeros(45), np.zeros(45), np.ones(45))


class ModelInterventionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model, _, _ = audit.prior.build("D", 42, torch.device("cpu"))
        cls.model.eval()
        torch.manual_seed(181)
        with torch.no_grad():
            # Artificial nonzero trained-like up matrix; no optimizer or data.
            cls.model.interaction_up.weight.normal_(0, .1)
        cls.wrapper = audit.FrozenDIntervention(cls.model).eval()
        cls.curves = torch.randn(2, 100, 4, 300) * .1
        cls.physical = torch.randn(2, 100, 3) * .1
        cls.mask = torch.ones(2, 100, dtype=torch.bool)
        cls.mask[1, 12] = False
        cls.anchor = torch.tensor([.4, .6])

    def forward(self, **kwargs):
        with torch.inference_mode():
            return self.wrapper(self.curves, self.physical, self.mask, self.anchor, **kwargs)

    def test_original_matches_actual_d_and_unchanged_state(self):
        before = audit.prior.original.thash(self.model.state_dict())
        with torch.inference_mode():
            expected, _ = self.model(self.curves, self.physical, self.mask, self.anchor)
        actual, _ = self.forward()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(before, audit.prior.original.thash(self.model.state_dict()))

    def test_mean_reference_keeps_soh_and_delta_exact(self):
        _, original = self.forward()
        _, replaced = self.forward(mode="source_mean_reference")
        self.assertTrue(torch.equal(replaced["condition_input"][:, :45], torch.zeros(2, 45)))
        torch.testing.assert_close(replaced["condition_input"][:, 45:], original["condition_input"][:, 45:], rtol=0, atol=0)
        torch.testing.assert_close(replaced["z_delta_unmodulated"], original["z_delta_unmodulated"], rtol=0, atol=0)

    def test_donor_replaces_only_reference_and_affects_prediction(self):
        original_prediction, original = self.forward()
        override = original["condition_input"][:, :45].flip(0) + 1
        replaced_prediction, replaced = self.forward(mode="matched_reference", reference_z=override)
        torch.testing.assert_close(replaced["condition_input"][:, :45], override, rtol=0, atol=0)
        torch.testing.assert_close(replaced["condition_input"][:, 45:], original["condition_input"][:, 45:], rtol=0, atol=0)
        torch.testing.assert_close(replaced["z_delta_unmodulated"], original["z_delta_unmodulated"], rtol=0, atol=0)
        self.assertGreater(float((replaced_prediction - original_prediction).abs().max()), 1e-8)

    def test_residual_off_equals_zero_up_with_all_other_d_weights(self):
        expected, reps = self.forward(mode="residual_off")
        self.assertTrue(torch.equal(reps["modulation_residual"], torch.zeros_like(reps["modulation_residual"])))
        saved = self.model.interaction_up.weight.detach().clone()
        try:
            with torch.no_grad():
                self.model.interaction_up.weight.zero_()
            with torch.inference_mode():
                actual, _ = self.model(self.curves, self.physical, self.mask, self.anchor)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        finally:
            with torch.no_grad():
                self.model.interaction_up.weight.copy_(saved)

    def test_invalid_donor_and_weight_freezing_without_changing_flags(self):
        self.assertTrue(all(p.requires_grad for p in self.model.parameters()))
        prediction, _ = self.forward()
        self.assertFalse(prediction.requires_grad)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        with self.assertRaisesRegex(ValueError, "REQUIRED"):
            self.forward(mode="matched_reference")

    def test_invalid_mask_nan_slots_are_safe(self):
        curves, physical = self.curves.clone(), self.physical.clone()
        curves[1, 12] = float("nan"); physical[1, 12] = float("nan")
        with torch.inference_mode():
            actual, _ = self.wrapper(curves, physical, self.mask, self.anchor)
        expected, _ = self.forward()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class DecompositionTests(unittest.TestCase):
    def test_full_identity_window_cross_and_support(self):
        target = np.zeros(5000); mask = np.zeros(5000, dtype=bool); mask[100:201] = True
        prediction = np.zeros(5000); prediction[100:150] = .5; prediction[150:201] = -.25
        rows = {r["slice"]: r for r in audit.decomposition.decompose_one(prediction, target, mask)}
        full, near = rows["full_future"], rows["window_100_150"]
        self.assertAlmostEqual(full["mse"], full["level_mse"] + full["shape_mse"], places=14)
        self.assertAlmostEqual(near["mse"], near["level_mse"] + near["shape_mse"] + near["cross_mse"], places=14)
        self.assertEqual(rows["tau50"]["valid_points"], 1)
        self.assertEqual(rows["tau200"]["valid_points"], 0)


if __name__ == "__main__":
    unittest.main()

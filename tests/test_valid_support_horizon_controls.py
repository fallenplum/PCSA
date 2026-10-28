"""Synthetic tests for the fixed source-only low-dimensional controls."""
import unittest

import numpy as np

from scripts.causal_delta_bridge.metrics import dense_from_queries
from scripts.valid_support_horizon import controls
from scripts.valid_support_horizon.common import query_cycles


class HorizonControlsTests(unittest.TestCase):
    def fixture(self, points=(100, 170, 350, 700)):
        n = np.zeros((2, 1, 128))
        d = np.ones_like(n)
        mask = np.zeros((1, 5000), dtype=bool)
        mask[:, list(points)] = True
        return n, d, np.zeros(mask.shape), mask, ["source"]

    def test_equal_seed_domain_battery_point_weights_and_empty_battery(self):
        mask = np.zeros((4, 5000), dtype=bool)
        mask[0, 100:102] = True
        mask[1, 100] = True
        mask[2, 100:104] = True
        weights = controls.hierarchical_point_weights(mask, ["X", "X", "Y", "Z"])
        np.testing.assert_allclose(weights.sum(axis=(1, 2)), [.5, .5])
        np.testing.assert_allclose(weights.sum(axis=2), [[.125, .125, .25, 0]] * 2)
        self.assertAlmostEqual(weights[0, 0, 100], .0625)

    def test_weighted_median_midpoint_and_exact_rational_boundary(self):
        values = np.array([0.] * 3 + [2.])
        denominators = np.array([6, 6, 6, 2])
        result = controls.weighted_median_midpoint(values, 1. / denominators,
                                                   integer_denominators=denominators)
        self.assertEqual(result, 1.)
        self.assertEqual(controls.weighted_median_midpoint([1., 2., 9.], [.2, .6, .2]), 2.)

    def test_seed_risks_are_not_prediction_ensemble(self):
        n, _, y, mask, domains = self.fixture()
        n[0] = -1.
        n[1] = 1.
        dense = np.stack([dense_from_queries(q) for q in n])
        risk = controls.source_risk(dense, y, mask, domains)
        self.assertAlmostEqual(risk["source_risk"], .2)
        self.assertAlmostEqual(np.mean(dense, axis=0)[mask].mean(), 0.)

    def test_offset_fit_uses_hierarchy_instead_of_pooled_points(self):
        n = np.zeros((2, 4, 128))
        y = np.zeros((4, 5000))
        mask = np.zeros_like(y, dtype=bool)
        mask[0:2, 100] = True
        mask[2, 100:200] = True
        y[1, 100] = 1.
        y[2, 100:200] = 10.
        selection = controls.fit_source_controls(n, n, y, mask, ["X", "X", "Y", "Z"], role="source_val")
        # Weighted residuals have masses .25 at 0, .25 at .2, .5 at 2.
        self.assertAlmostEqual(selection["methods"]["C_N"]["offset_native"], 1.1)
        self.assertEqual(selection["unsupported_batteries"], 1)

    def test_native_offset_translates_to_encoded_query_without_extra_anchor(self):
        n, d, y, mask, domains = self.fixture()
        n[:] = 3.
        d[:] = 4.
        y[mask] = 3.3
        selection = controls.fit_source_controls(n, d, y, mask, domains, role="source_val")
        self.assertAlmostEqual(selection["methods"]["C_N"]["offset_native"], .06)
        predictions = controls.apply_controls(n[0], d[0], selection)
        np.testing.assert_allclose(predictions["C_N"], 3.3)
        np.testing.assert_allclose(predictions["C_D"], 3.3)
        self.assertEqual(len(selection["g_candidates"]), 5)

    def test_varying_fusion_is_at_queries_before_interpolation(self):
        n, d, _, _, _ = self.fixture()
        d[:] = np.linspace(0., 12., 128) ** 2
        q = controls.fuse_queries(n[0], d[0], 0., 1.)
        dense_correct = dense_from_queries(q)
        dense_d = dense_from_queries(d[0])
        dense_wrong = controls.span_weights(np.arange(1, 5001))[None, :] * dense_d
        self.assertGreater(np.max(np.abs(dense_correct[:, 100:] - dense_wrong[:, 100:])), 1e-6)
        np.testing.assert_array_equal(dense_correct[:, query_cycles() - 1], q)

    def test_H_can_select_near_larger_than_far(self):
        n, d, _, mask, domains = self.fixture()
        target_q = controls.fuse_queries(n[0], d[0], 1., 0.)
        y = dense_from_queries(target_q)
        selection = controls.fit_source_controls(n, d, y, mask, domains, role="source_val")
        h = selection["methods"]["H"]
        self.assertFalse(h["degenerate"])
        self.assertEqual((h["lambda_near"], h["lambda_far"]), (1., 0.))
        self.assertEqual(len(selection["h_candidates"]), 25)
        self.assertAlmostEqual(h["source_risk"], 0.)

    def test_rank_and_coverage_degenerations_have_different_reasons(self):
        n, _, y, mask, domains = self.fixture()
        rank = controls.fit_source_controls(n, n, y, mask, domains, role="source_val")
        self.assertIn("两参数不可分别识别", rank["methods"]["H"]["degeneration_reason"])
        n, d, y, mask, domains = self.fixture(points=(300, 700))
        coverage = controls.fit_source_controls(n, d, y, mask, domains, role="source_val")
        self.assertTrue(coverage["identifiability"]["gram_full_rank"])
        self.assertIn("按预定覆盖保护退化", coverage["methods"]["H"]["degeneration_reason"])
        self.assertNotIn("两参数不可分别识别", coverage["methods"]["H"]["degeneration_reason"])
        self.assertEqual(coverage["methods"]["H"]["lambda_near"], coverage["methods"]["G"]["lambda"])
        self.assertEqual(coverage["methods"]["H"]["lambda_far"], coverage["methods"]["G"]["lambda"])

    def test_ties_use_global_minimum_and_prefer_constant_then_N(self):
        candidates = [
            {"lambda_near": 0., "lambda_far": 1., "source_risk": 1.},
            {"lambda_near": .25, "lambda_far": .25, "source_risk": 1. + 5e-13},
            {"lambda_near": 0., "lambda_far": 0., "source_risk": 1. + 9e-13}]
        selected = controls.select_fusion_candidate(candidates, horizon=True)
        self.assertEqual((selected["lambda_near"], selected["lambda_far"]), (0., 0.))
        g = controls.select_fusion_candidate([
            {"lambda": 1., "source_risk": 1.}, {"lambda": 0., "source_risk": 1. + 5e-13}], horizon=False)
        self.assertEqual(g["lambda"], 0.)

    def test_source_role_guard_and_off_support_nonfinite_labels(self):
        n, d, y, mask, domains = self.fixture()
        with self.assertRaisesRegex(RuntimeError, "SOURCE_VALIDATION_ROLE"):
            controls.fit_source_controls(n, d, y, mask, domains, role="inner")
        y[~mask] = np.nan
        selection = controls.fit_source_controls(n, d, y, mask, domains, role="source_val")
        self.assertEqual(selection["methods"]["N"]["source_risk"], 0.)


if __name__ == "__main__":
    unittest.main()

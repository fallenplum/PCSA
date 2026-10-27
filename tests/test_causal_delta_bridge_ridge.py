"""Synthetic Ridge checks; no research labels, model forward or optimizer."""
from __future__ import annotations

import json
import unittest

import numpy as np
import torch

from scripts.causal_delta_bridge import ridge


def pack(count=7, seed=85):
    generator = np.random.default_rng(seed)
    result = dict(RAW=generator.normal(size=(count, 100, 2, 3, 150)).astype(np.float32),
        S=generator.normal(size=(count, 100)).astype(np.float32),
        soh_mask=np.ones((count, 100), dtype=np.bool_),
        point_mask=np.ones((count, 100, 2, 150), dtype=np.bool_),
        anchor=generator.uniform(.4, 1., count).astype(np.float32))
    result["soh_mask"][0, 17] = False
    result["S"][0, 17] = np.nan
    result["point_mask"][0, :5, 0, :10] = False
    valid = np.broadcast_to(result["point_mask"][:, :, :, None], result["RAW"].shape)
    result["RAW"][~valid] = np.nan
    return result


def supervised(features):
    count = len(features["anchor"])
    indices = ridge.query_cycles().numpy() - 1
    target = np.full((count, 5000), np.nan, dtype=np.float64)
    mask = np.zeros((count, 5000), dtype=np.bool_)
    signal = .1 * features["common"][:, 2] - .07 * features["common"][:, 6]
    for query, index in enumerate(indices):
        rows = np.ones(count, dtype=np.bool_)
        if query % 4 == 1:
            rows[-2:] = False
        elif query % 4 == 2:
            rows[1:] = False
        elif query % 4 == 3:
            rows[:] = False
        mask[:, index] = rows
        target[rows, index] = features["anchor"][rows] + signal[rows] + query * .001
    return target, mask


class CausalDeltaBridgeRidgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_fixed_axes_blocks_bins_and_common_dimensions(self):
        source = pack(2)
        source["point_mask"][:] = True
        source["soh_mask"][:] = True
        source["S"][:] = .2
        raw = source["RAW"]
        for cycle in range(100):
            for phase in range(2):
                for channel in range(3):
                    for interval in range(15):
                        raw[:, cycle, phase, channel, interval * 10:(interval + 1) * 10] = (
                            1000 * (cycle // 25) + 100 * phase + 10 * channel + interval)
        features = ridge.extract_features(source)
        self.assertEqual(features["common"].shape, (2, 520))
        expected = np.empty((4, 2, 3, 15))
        for block in range(4):
            for phase in range(2):
                for channel in range(3):
                    expected[block, phase, channel] = 1000 * block + 100 * phase + 10 * channel + np.arange(15)
        self.assertTrue(np.array_equal(features["absolute"][0].reshape(4, 2, 3, 15), expected))
        reference = expected[0]
        self.assertTrue(np.array_equal(features["delta"][0].reshape(4, 2, 3, 15), expected - reference))
        self.assertTrue(np.all(features["common"][:, 100:] == 1))

    def test_reference_holes_mask_later_records_and_ratios_use_same_support(self):
        source = pack(2)
        features = ridge.extract_features(source)
        # Cell0 lacks early reference in the first charge bin even though later
        # records have observed points there: no later slot supplies the reference.
        self.assertTrue(np.all(features["absolute"][0].reshape(4, 2, 3, 15)[:, 0, :, 0] == 0))
        self.assertTrue(np.all(features["delta"][0].reshape(4, 2, 3, 15)[:, 0, :, 0] == 0))
        self.assertTrue(np.all(~features["summary_supported"][0].reshape(4, 2, 3, 15)[:, 0, :, 0]))
        self.assertTrue(np.all(features["common"][0, 400:].reshape(4, 2, 15)[:, 0, 0] == 0))
        self.assertAlmostEqual(features["common"][0, 200:400].reshape(100, 2)[40, 0], 140 / 150)

    def test_summary_scaler_uses_only_supported_absolute_and_is_shared(self):
        features = ridge.extract_features(pack(5))
        scaler = ridge.fit_shared_scaler(features)
        expected = features["absolute"]
        support = features["summary_supported"]
        for column in (0, 45, 100, 359):
            values = expected[support[:, column], column]
            self.assertAlmostEqual(scaler["raw_mean"][column], values.mean())
            self.assertAlmostEqual(scaler["raw_population_std"][column], values.std(ddof=0))
        aa = ridge.transform_features(features, scaler, "A")
        dd = ridge.transform_features(features, scaler, "D")
        ss = ridge.transform_features(features, scaler, "S")
        self.assertTrue(np.array_equal(aa[:, :520], ss))
        self.assertTrue(np.array_equal(dd[:, :520], ss))
        expected_delta = np.where(support, (features["delta"] - scaler["raw_mean"]) / scaler["raw_scale"], 0)
        self.assertTrue(np.array_equal(dd[:, 520:], expected_delta))
        self.assertEqual(ss[0, 17], 0.)
        self.assertNotEqual(ss[0, 117], 0.)  # Missingness zero retains its column transform.

    def test_scaler_serialization_and_no_validation_refit(self):
        train = ridge.extract_features(pack(5))
        scaler = ridge.fit_shared_scaler(train)
        digest = ridge.scaler_hash(scaler)
        roundtrip = ridge.deserialize_scaler(json.loads(json.dumps(ridge.serialize_scaler(scaler))))
        self.assertEqual(digest, ridge.scaler_hash(roundtrip))
        val = ridge.extract_features(pack(2, 949))
        ridge.transform_features(val, roundtrip, "D")
        self.assertEqual(digest, ridge.scaler_hash(roundtrip))
        bad = ridge.serialize_scaler(scaler)
        bad["fit_role"] = "validation"
        with self.assertRaisesRegex(ValueError, "EXACT_SHARED_SOURCE_SCALER"):
            ridge.deserialize_scaler(bad)

    def test_alpha_grid_fits_match_independent_linear_solves(self):
        train = ridge.extract_features(pack())
        scaler = ridge.fit_shared_scaler(train)
        target, mask = supervised(train)
        validation = ridge.extract_features(pack(3, 818))
        for variant in ("S", "A", "D"):
            fitted = ridge.fit_alpha_grid(train, target, mask, variant=variant, scaler=scaler)
            xx = ridge.transform_features(train, scaler, variant)
            vv = ridge.transform_features(validation, scaler, variant)
            self.assertEqual(fitted["factorizations"], 2)
            self.assertEqual(len(fitted["solver_groups"]), 4)
            for alpha in (1e-4, .1, 10000.):
                actual = ridge.predict_queries(fitted, validation, alpha)
                for query in (0, 1, 2, 3):
                    index = fitted["query_indices"][query]
                    rows = mask[:, index]
                    if not rows.any():
                        expected = validation["anchor"]
                    else:
                        x = xx[rows]
                        y = target[rows, index] - train["anchor"][rows]
                        xc = x - x.mean(axis=0)
                        yc = y - y.mean()
                        # Separate ordinary linear solve, not the grouped eigh
                        # implementation used by the code being validated.
                        dual = np.linalg.solve(xc @ xc.T + alpha * np.eye(len(x)), yc)
                        beta = xc.T @ dual
                        intercept = y.mean() - x.mean(axis=0) @ beta
                        expected = validation["anchor"] + vv @ beta + intercept
                    np.testing.assert_allclose(actual[:, query], expected, rtol=2e-6, atol=3e-8)

    def test_zero_source_queries_anchor_and_one_source_intercept(self):
        train = ridge.extract_features(pack())
        target, mask = supervised(train)
        fitted = ridge.fit_alpha_grid(train, target, mask, variant="D", scaler=ridge.fit_shared_scaler(train))
        self.assertEqual(fitted["source_zero_query_count"], 32)
        self.assertEqual(int(fitted["source_support"][2]), 1)
        self.assertTrue(np.all(fitted["coefficients"][:, 2] == 0))
        self.assertTrue(np.all(fitted["coefficients"][:, 3] == 0))
        self.assertTrue(np.all(fitted["intercepts"][:, 3] == 0))
        actual = ridge.predict_queries(fitted, train, 1.)
        np.testing.assert_array_equal(actual[:, 3], train["anchor"])
        expected_residual = target[0, fitted["query_indices"][2]] - train["anchor"][0]
        np.testing.assert_allclose(actual[:, 2] - train["anchor"], expected_residual, rtol=0, atol=2e-16)

    def test_more_rows_than_features_primal_branch_matches_direct_solve(self):
        generator = np.random.default_rng(557)
        count = 522
        common = np.concatenate((generator.normal(size=(count, 100)), np.ones((count, 100)),
                                 generator.uniform(size=(count, 320))), axis=1)
        features = dict(schema=ridge.FEATURE_SCHEMA, common=common,
            absolute=generator.normal(size=(count, 360)), delta=generator.normal(size=(count, 360)),
            summary_supported=np.ones((count, 360), dtype=np.bool_),
            soh_mask=np.ones((count, 100), dtype=np.bool_), anchor=generator.normal(size=count))
        scaler = ridge.fit_shared_scaler(features)
        xx = ridge.transform_features(features, scaler, "S")
        index = ridge.query_cycles().numpy()[0] - 1
        target = np.full((count, 5000), np.nan, dtype=np.float64)
        mask = np.zeros((count, 5000), dtype=np.bool_)
        mask[:, index] = True
        target[:, index] = features["anchor"] + .2 * common[:, 0] - .05 * common[:, 399]
        fitted = ridge.fit_alpha_grid(features, target, mask, variant="S", scaler=scaler)
        self.assertTrue(any(item["solver"] == "CENTERED_PRIMAL_EIGH" for item in fitted["solver_groups"]))
        alpha = 10.
        response = target[:, index] - features["anchor"]
        xc, yc = xx - xx.mean(axis=0), response - response.mean()
        beta = np.linalg.solve(xc.T @ xc + alpha * np.eye(520), xc.T @ yc)
        expected = features["anchor"] + xx @ beta + response.mean() - xx.mean(axis=0) @ beta
        actual = ridge.predict_queries(fitted, features, alpha)
        np.testing.assert_allclose(actual[:, 0], expected, rtol=1e-11, atol=2e-12)

    def test_prefix_extra_fields_never_read_and_batching_repeats_exactly(self):
        class Guarded(dict):
            def __getitem__(self, key):
                if key not in ("RAW", "S", "soh_mask", "point_mask", "anchor"):
                    raise AssertionError("Unexpected feature input: " + key)
                return super().__getitem__(key)
        source = pack(3)
        guarded = Guarded(source, target_encoded=object(), ids=object(), future_length=object())
        whole = ridge.extract_features(guarded)
        repeated = ridge.extract_features(guarded)
        one = ridge.extract_features({key: value[:1] for key, value in source.items()})
        for name in ("common", "absolute", "delta", "summary_supported", "soh_mask", "anchor"):
            self.assertTrue(np.array_equal(whole[name], repeated[name]), name)
            self.assertTrue(np.array_equal(whole[name][:1], one[name]), name)

    def test_invalid_masks_labels_and_unregistered_alpha_fail(self):
        train = ridge.extract_features(pack(3))
        scaler = ridge.fit_shared_scaler(train)
        target, mask = supervised(train)
        bad = target.copy()
        bad[0, ridge.query_cycles().numpy()[0] - 1] = np.nan
        with self.assertRaisesRegex(ValueError, "NONFINITE_SUPPORTED_SOURCE_TARGET"):
            ridge.fit_alpha_grid(train, bad, mask, variant="S", scaler=scaler)
        fitted = ridge.fit_alpha_grid(train, target, mask, variant="S", scaler=scaler)
        with self.assertRaisesRegex(ValueError, "ALPHA_NOT_IN_FIXED_GRID"):
            ridge.predict_queries(fitted, train, .03)
        broken = pack(3)
        broken["point_mask"] = broken["point_mask"].astype(np.float64)
        broken["point_mask"][0, 0, 0, 0] = .5
        with self.assertRaisesRegex(ValueError, "POINT_MASK_NON_BINARY"):
            ridge.extract_features(broken)


if __name__ == "__main__":
    unittest.main()

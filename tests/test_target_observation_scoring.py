"""Synthetic-only tests: no processed battery assets or model are opened."""
from __future__ import annotations

import ast
import math
from pathlib import Path
import unittest
from unittest import mock

import numpy as np

from scripts.target_observation_validity import scoring as s


def archive(native, errors, positions, domains=None):
    native = np.asarray(native, dtype=np.float64)
    errors = np.asarray(errors, dtype=np.float64)
    count = len(native)
    target = np.zeros((count, 5000), dtype=np.float64)
    prediction = np.zeros_like(target)
    mask = np.zeros_like(target, dtype=np.bool_)
    for i in range(count):
        mask[i, positions[i]] = True
        target[i, positions[i]] = (native[i] - .8) / .2
        prediction[i, positions[i]] = target[i, positions[i]] + errors[i] / .2
    return {"target_encoded": target, "prediction": prediction, "target_mask": mask,
        "ids": np.asarray(["synthetic_" + str(i) for i in range(count)]),
        "domains": np.asarray(domains or ["D0"] * count),
        "provenance": np.full_like(target, 8, dtype=np.uint8)}


def metadata(model="NEURAL_N", seed=42, task="test", phase="inner"):
    return dict(model=model, seed=seed, task=task, phase=phase)


class ObservationScoringTests(unittest.TestCase):
    def test_masks_do_not_equate_positive_with_capacity_observed(self):
        a = archive([[.5, .005, .8, .7, .6]], [[0.] * 5], [[100, 101, 102, 103, 104]])
        state = np.zeros_like(a["target_mask"], dtype=np.uint8)
        state[0, [100, 101, 102, 103]] = [2, 1, 3, 1]
        masks = s.make_masks(a["target_mask"], a["target_encoded"], state)
        self.assertEqual(np.flatnonzero(masks["L"][0]).tolist(), [100, 101, 102, 103, 104])
        self.assertEqual(np.flatnonzero(masks["L0"][0]).tolist(), [100, 102, 103, 104])
        self.assertEqual(np.flatnonzero(masks["V"][0]).tolist(), [101, 103])
        self.assertEqual(np.flatnonzero(masks["U"][0]).tolist(), [102])
        origin = np.full_like(state, 6)
        rows = s.score_archive(a, state, "V", value_origin=origin, metadata=metadata())
        full = next(row for row in rows if row["window"] == "full")
        unknown = next(row for row in rows if row["window"] == "value_origin_unknown")
        self.assertEqual(full["points"], unknown["points"])

    def test_nonpositive_V_has_primary_risk_but_separate_percentage_support(self):
        a = archive([[0., -.2, .05, .5]], [[.1, -.1, .1, -.1]], [[100, 101, 102, 103]])
        state = np.ones_like(a["target_mask"], dtype=np.uint8)
        def full(contract):
            return s.score_archive(a, state, contract, metadata=metadata())[0]
        l, old, valid = full("L"), full("L0"), full("V")
        self.assertAlmostEqual(valid["mae"], .1)
        self.assertEqual((valid["points"], valid["mape_points"], valid["nonpositive_points"]), (4, 2, 2))
        self.assertAlmostEqual(valid["mape"], 110.)
        self.assertAlmostEqual(valid["mape_positive_small_contribution"], 100.)
        self.assertAlmostEqual(valid["mape_positive_large_contribution"], 10.)
        self.assertEqual(valid["mape_nonpositive_contribution"], 0.)
        self.assertEqual(old["points"], 2)
        self.assertGreater(l["mape"], 2e6)
        self.assertAlmostEqual(l["mape"], sum(l[key] for key in
            ("mape_positive_small_contribution", "mape_positive_large_contribution", "mape_nonpositive_contribution")))

    def test_full_bias_and_window_residual_keep_cross_term(self):
        a = archive([[.8, .8]], [[.1, .3]], [[100, 500]])
        state = np.ones_like(a["target_mask"], dtype=np.uint8)
        rows = {r["window"]: r for r in s.score_archive(a, state, "V", metadata=metadata())}
        self.assertAlmostEqual(rows["full"]["bias"], .2)
        self.assertAlmostEqual(rows["near"]["bias"], .1)
        self.assertAlmostEqual(rows["near"]["level_mse"], .04)
        self.assertAlmostEqual(rows["near"]["shape_mse"], .01)
        self.assertAlmostEqual(rows["near"]["cross_term"], -.04)
        for row in rows.values():
            if row["points"]:
                self.assertAlmostEqual(row["mse"], row["level_mse"] + row["shape_mse"] + row["cross_term"])

    def test_domain_macro_is_not_battery_pooling(self):
        a = archive([[.8], [.8], [.8]], [[.1], [.1], [.4]], [[100], [100], [100]], ["one", "one", "two"])
        state = np.ones_like(a["target_mask"], dtype=np.uint8)
        _, units = s.aggregate_rows(s.score_archive(a, state, "V", metadata=metadata()))
        full = next(row for row in units if row["window"] == "full")
        self.assertAlmostEqual(full["mae"], .25)
        self.assertNotAlmostEqual(full["mae"], .2)
        self.assertEqual((full["batteries"], full["points"], full["supported_domains"]), (3, 3, 2))

    def test_joint_members_from_V_not_model_or_legacy_far(self):
        a = archive([[.8, .8], [.8, .8], [.8, .8]], [[.1, .1]] * 3,
                    [[100, 500], [100, 500], [200, 500]])
        state = np.ones_like(a["target_mask"], dtype=np.uint8)
        state[1, 500] = 2
        members = s.joint_population(s.make_masks(a["target_mask"], a["target_encoded"], state)["V"])
        self.assertEqual(members.tolist(), [True, False, False])
        _, units = s.aggregate_rows(s.score_archive(a, state, "V", population="B_joint", members=members,
                                                  metadata=metadata()))
        for row in units:
            if row["window"] in ("near", "far"):
                self.assertEqual((row["population_batteries"], row["batteries"], row["points"]), (1, 1, 1))

    def test_query_intersection_union_and_inactive_exact_knot_neighbor(self):
        table = [{"query_cycle": int(cycle), "by_domain": {}, "domain_count": 0, "battery_count": 0}
                 for cycle in s.c.query_cycles()]
        table[0].update(by_domain={"a": 1, "b": 1}, domain_count=2, battery_count=2)
        table[1].update(by_domain={"b": 1, "c": 1}, domain_count=2, battery_count=2)
        info = s.source_interval_support(table)
        first, second, third = s.c.query_indices()[:3]
        middle = int(first + 1)
        self.assertEqual((info["n_domains_intersection"][middle], info["n_domains_union"][middle]), (1, 3))
        self.assertEqual(info["n_domains_active_union"][first], 2)
        self.assertEqual(info["n_domains_active_union"][second], 2)
        self.assertTrue(info["exact_query_knot"][third])
        self.assertTrue(info["left_only"][third])
        self.assertTrue(info["active_none"][third])
        self.assertEqual(info["weight_left"][third], 0.)

    def _matrix(self):
        rows = []
        state = np.ones((1, 5000), dtype=np.uint8)
        for model in (*s.NN_MODELS, *s.RIDGE_MODELS):
            seeds = s.c.SEEDS if model in s.NN_MODELS else (None,)
            for index, seed in enumerate(seeds):
                error = [-.3, .1, .2][index] if model == "NEURAL_N" else .05
                a = archive([[.8, .8]], [[error, error]], [[100, 500]])
                rows.extend(s.score_archive(a, state, "V", metadata=metadata(model, seed)))
        return rows

    def test_seed_average_uses_risks_not_predictions_and_counts_once(self):
        rows = self._matrix()
        _, units = s.aggregate_rows(rows)
        overall = s.overall_rows(units)
        n = next(r for r in overall if r["model"] == "NEURAL_N" and r["scope"] == "equal_seed_mean" and r["window"] == "full")
        self.assertAlmostEqual(n["mae"], .2)
        self.assertEqual((n["batteries"], n["points"], n["seed_count"]), (1, 2, 3))
        ridge = next(r for r in overall if r["model"] == "RIDGE_S" and r["scope"] == "equal_seed_mean" and r["window"] == "full")
        self.assertEqual(ridge["seed_count"], 1)
        pairs = s.seed_mean_pairs(rows)
        d = next(r for r in pairs if r["candidate"] == "NEURAL_D" and r["reference"] == "NEURAL_N" and r["window"] == "full")
        self.assertAlmostEqual(d["mae_delta"], -.15)
        summaries = s.paired_summaries(pairs)
        d = next(r for r in summaries if r["candidate"] == "NEURAL_D" and r["reference"] == "NEURAL_N" and r["window"] == "full")
        self.assertEqual(d["mae_improvement_fraction"], 1.)

    def test_paired_bootstrap_is_fixed_and_has_no_seed_pseudoreplication(self):
        pairs = s.seed_mean_pairs(self._matrix())
        first, second = s.bootstrap_pairs(pairs), s.bootstrap_pairs(pairs)
        self.assertEqual(first, second)
        full = next(r for r in first if r["candidate"] == "NEURAL_D" and r["reference"] == "NEURAL_N" and r["window"] == "full")
        self.assertEqual((full["paired_unique_batteries"], full["resamples"], full["seed"]), (1, 2000, 3407))
        self.assertAlmostEqual(full["conditional_percentile_95_low"], -.15)
        self.assertAlmostEqual(full["conditional_percentile_95_high"], -.15)
        self.assertFalse(full["development_selection_corrected"])
        with self.assertRaisesRegex(RuntimeError, "FIXED_BOOTSTRAP"):
            s.bootstrap_pairs(pairs, resamples=1999)

    def test_legacy_L_formula_and_replay_gate_independent_numpy(self):
        a = archive([[.8, .02, 0.]], [[.1, .01, .3]], [[100, 300, 700]])
        state = np.zeros_like(a["target_mask"], dtype=np.uint8)
        rows = s.score_archive(a, state, "L", metadata=metadata())
        _, units = s.aggregate_rows(rows)
        expected = {}
        for name, (start, stop) in s.WINDOWS.items():
            active = a["target_mask"][0, start:stop]
            error = .2 * (a["prediction"][0, start:stop] - a["target_encoded"][0, start:stop])[active]
            truth = (.8 + .2 * a["target_encoded"][0, start:stop])[active]
            expected[name] = dict(batteries=int(len(error) > 0), unsupported_batteries=int(len(error) == 0),
                points=len(error), domains=int(len(error) > 0),
                mae=float(np.abs(error).mean()) if len(error) else None,
                rmse=math.sqrt(float(np.mean(error ** 2))) if len(error) else None,
                mape=float(100 * np.mean(np.abs(error) / np.maximum(np.abs(truth), 1e-6))) if len(error) else None)
        self.assertEqual(max(s._compare_L(units, expected)), 0.)
        expected["full"]["mae"] += .01
        with self.assertRaisesRegex(RuntimeError, "ORIGINAL_L_METRIC"):
            s._compare_L(units, expected)

    def test_independent_dense_replays_integer_knots_exactly(self):
        q = np.arange(256, dtype=np.float32).reshape(2, 128)
        dense = s.dense_from_queries(q)
        self.assertTrue(np.array_equal(dense[:, s.c.query_indices()], q))
        self.assertFalse(dense[:, :100].any())
        j = int(s.c.query_indices()[25] + 1)
        left, right = s.c.query_indices()[25:27]
        expected = q[:, 25].astype(np.float64) * (1 - (j - left) / (right - left)) + q[:, 26].astype(np.float64) * ((j - left) / (right - left))
        np.testing.assert_array_equal(dense[:, j], expected)

    def test_source_has_no_predictor_training_or_torch_import(self):
        source = Path(s.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        names = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        names += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
        self.assertFalse(any(name and any(part in name for part in ("torch", "ridge_runs", "train", "model")) for name in names))
        self.assertNotIn("\r\n", Path(s.__file__).read_bytes().decode())

    def test_explicit_effective_census_path_stays_private_and_is_not_defaulted(self):
        private = Path(s.__file__).resolve().parents[2] / ".cache/synthetic_census_only"
        index = {"status": "COMPLETE", "rules_sha256": "synthetic_effective_rule", "cells": {}}
        def read(path):
            return {"cells": {}} if Path(path).name == "P0_DATA_MANIFEST.json" else index
        with mock.patch.object(s.c, "PRIVATE", private), mock.patch.object(s.c, "read", side_effect=read), \
                mock.patch.object(s.c, "verify_rule_lock", return_value={}), \
                mock.patch.object(s.c, "sha", return_value="synthetic_base_rule"), \
                mock.patch.object(s, "verify_effective_contract", return_value={
                    "rules_sha256": "synthetic_effective_rule", "implementation_correction_sha256": "synthetic_correction"}) as verifier:
            loaded = s._load_census("corrected/ACTIVE_CENSUS.json")
            self.assertEqual(loaded[2], (private / "corrected/ACTIVE_CENSUS.json").resolve())
            self.assertEqual(loaded[1], "synthetic_effective_rule")
            verifier.assert_called_once_with(index)
            self.assertEqual(loaded[3:], ({}, {}))
            with self.assertRaisesRegex(RuntimeError, "EFFECTIVE_CENSUS_MUST_REMAIN_PRIVATE"):
                s._load_census(private.parent / "escaped.json")


if __name__ == "__main__":
    unittest.main()

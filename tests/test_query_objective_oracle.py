"""Synthetic-only unittest checks; no datasets, weights, torch, or optimizers."""
import unittest
from unittest.mock import patch
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from scripts.query_objective_audit_20261027.oracle import (
    error_decomposition, interpolation_matrix,
    masked_least_squares_oracle, sampled_node_oracle)
from scripts.query_objective_audit_20261027 import analysis


class InterpolationTests(unittest.TestCase):
    def test_actual_irregular_positions_and_legacy_extrapolation(self):
        nodes = np.array([1.0, 2.75, 6.0])
        query = np.array([-1.0, 1.0, 2.0, 2.75, 5.0, 6.0, 8.0])
        matrix = interpolation_matrix(nodes, query)
        np.testing.assert_allclose(matrix.sum(axis=1), 1.0, atol=1e-15)
        np.testing.assert_allclose(matrix @ (2.0 * nodes + 3.0), 2.0 * query + 3.0,
                                   atol=5e-15)
        np.testing.assert_array_equal(matrix[1], [1, 0, 0])
        np.testing.assert_array_equal(matrix[3], [0, 1, 0])

    def test_invalid_coordinates_are_rejected(self):
        for nodes in ([0], [0, 0, 1], [2, 1], [0, np.nan]):
            with self.subTest(nodes=nodes), self.assertRaises(ValueError):
                interpolation_matrix(nodes, [0, 1])
        with self.assertRaises(ValueError):
            interpolation_matrix([0, 1], [0, 0])
        with self.assertRaises(TypeError):
            interpolation_matrix([0 + 1j, 1], [0, 1])


class SampledOracleTests(unittest.TestCase):
    def setUp(self):
        self.query = np.arange(11, dtype=float)
        self.nodes = np.array([0.0, 5.0, 10.0])
        self.sample = np.array([0, 5, 10])
        self.valid = np.ones((1, 11), dtype=bool)
        self.truth = (0.9 - self.query * 0.01)[None, :]

    def sample_oracle(self, truth=None, valid=None, score=None, nodes=None, indices=None):
        return sampled_node_oracle(
            self.truth if truth is None else truth,
            self.valid if valid is None else valid,
            self.valid if score is None else score,
            self.nodes if nodes is None else nodes,
            self.query, self.sample if indices is None else indices)

    def test_linear_and_piecewise_linear_kink_are_exact(self):
        result = self.sample_oracle()
        np.testing.assert_allclose(result.prediction_native, self.truth, atol=2e-16)
        self.assertEqual(result.per_sample[0]["coverage"], 1.0)
        kink = (0.9 - 0.01 * np.abs(self.query - 5))[None, :]
        result = self.sample_oracle(truth=kink)
        np.testing.assert_allclose(result.prediction_native, kink, atol=2e-16)
        self.assertFalse(result.metadata["deployable"])
        self.assertFalse(result.metadata["is_optimal_representation_bound"])

    def test_missing_sampled_node_cannot_be_an_effective_observation(self):
        valid = self.valid.copy()
        valid[0, 5] = False
        truth = self.truth.copy()
        truth[~valid] = np.nan
        result = self.sample_oracle(truth=truth, valid=valid, score=valid)
        self.assertEqual(result.per_sample[0]["requested_points"], 10)
        self.assertEqual(result.per_sample[0]["scored_points"], 0)
        self.assertEqual(result.per_sample[0]["coverage"], 0.0)
        self.assertTrue(np.isnan(result.prediction_native).all())

    def test_internal_gap_blocks_closed_interval_even_with_valid_nodes(self):
        valid = self.valid.copy()
        valid[0, 2] = False
        truth = self.truth.copy()
        truth[~valid] = np.nan
        result = self.sample_oracle(truth=truth, valid=valid, score=valid)
        expected = np.zeros((1, 11), dtype=bool)
        expected[0, 6:] = True
        np.testing.assert_array_equal(result.evaluation_mask, expected)
        self.assertEqual(result.per_sample[0]["valid_sampled_nodes"], 3)
        self.assertEqual(result.per_sample[0]["gap_crossing_points"], 5)

    def test_terminal_tail_coverage_is_reported_not_filled(self):
        valid = self.valid.copy()
        valid[0, 8:] = False
        truth = self.truth.copy()
        truth[~valid] = np.nan
        requested = valid.copy()
        original = requested.copy()
        result = self.sample_oracle(truth=truth, valid=valid, score=requested)
        np.testing.assert_array_equal(requested, original)
        np.testing.assert_array_equal(result.requested_score_mask, original)
        self.assertEqual(result.per_sample[0]["requested_points"], 8)
        self.assertEqual(result.per_sample[0]["scored_points"], 6)
        self.assertEqual(result.per_sample[0]["coverage"], 0.75)
        self.assertTrue(np.isnan(result.prediction_native[0, 6:]).all())

    def test_outside_node_grid_is_explicitly_unsupported(self):
        result = self.sample_oracle(nodes=np.array([2., 5., 8.]), indices=np.array([2, 5, 8]))
        self.assertEqual(result.per_sample[0]["outside_node_grid_points"], 4)
        self.assertEqual(result.per_sample[0]["scored_points"], 7)

    def test_sample_indices_are_explicit_and_checked(self):
        with self.assertRaises(TypeError):
            self.sample_oracle(indices=np.array([0., 5., 10.]))
        with self.assertRaises(ValueError):
            self.sample_oracle(indices=np.array([0, 10, 5]))
        with self.assertRaises(ValueError):
            self.sample_oracle(indices=np.array([0, 5, 11]))


class LeastSquaresOracleTests(unittest.TestCase):
    def setUp(self):
        self.query = np.arange(11, dtype=float)
        self.valid = np.ones((1, 11), dtype=bool)
        self.nodes = np.array([0., 5., 10.])
        self.truth = (0.9 - .01 * self.query)[None, :]

    def ls_oracle(self, truth=None, valid=None, score=None, nodes=None):
        return masked_least_squares_oracle(
            self.truth if truth is None else truth,
            self.valid if valid is None else valid,
            self.valid if score is None else score,
            self.nodes if nodes is None else nodes, self.query)

    def test_full_rank_linear_exact_and_score_mask_unchanged(self):
        score = self.valid.copy()
        score[:, :2] = False
        original = score.copy()
        first = self.ls_oracle(score=score)
        second = self.ls_oracle(score=score)
        np.testing.assert_array_equal(score, original)
        np.testing.assert_array_equal(first.evaluation_mask, original)
        np.testing.assert_array_equal(first.prediction_native, second.prediction_native)
        self.assertEqual(first.per_sample[0]["rank"], 3)
        self.assertLess(first.per_sample[0]["rmse"], 1e-14)

    def test_kink_without_knot_has_nonzero_bound_below_sampled_error(self):
        nodes = np.array([0., 10.])
        truth = (0.9 - .01 * np.abs(self.query - 5))[None, :]
        sampled = sampled_node_oracle(truth, self.valid, self.valid, nodes,
                                      self.query, np.array([0, 10]))
        result = self.ls_oracle(truth=truth, nodes=nodes)
        self.assertGreater(result.per_sample[0]["rmse"], 0.0)
        self.assertLessEqual(result.per_sample[0]["rmse"], sampled.per_sample[0]["rmse"])
        self.assertTrue(result.metadata["is_rmse_representation_lower_bound"])
        self.assertFalse(result.metadata["is_mae_or_mape_lower_bound"])

    def test_rank_deficient_single_point_minimum_norm_is_disclosed(self):
        score = np.zeros_like(self.valid)
        score[0, 4] = True
        result = self.ls_oracle(score=score)
        self.assertEqual(result.per_sample[0]["rank"], 1)
        self.assertEqual(result.per_sample[0]["rank_deficit"], 2)
        self.assertTrue(result.per_sample[0]["rank_deficient"])
        self.assertEqual(result.per_sample[0]["support"], 1)
        self.assertLess(result.per_sample[0]["rmse"], 1e-14)

    def test_original_tail_support_is_not_cropped_by_ls(self):
        valid = self.valid.copy()
        valid[:, 8:] = False
        truth = self.truth.copy()
        truth[~valid] = np.nan
        result = self.ls_oracle(truth=truth, valid=valid, score=valid)
        np.testing.assert_array_equal(result.evaluation_mask, valid)
        self.assertEqual(result.per_sample[0]["scored_points"], 8)
        self.assertLess(result.per_sample[0]["rmse"], 1e-14)

    def test_no_support_does_not_invoke_lstsq_or_invent_zero_risk(self):
        score = np.zeros_like(self.valid)
        with patch("numpy.linalg.lstsq", side_effect=AssertionError("No solve allowed")):
            result = self.ls_oracle(score=score)
        self.assertIsNone(result.per_sample[0]["rmse"])
        self.assertIsNone(result.per_sample[0]["coverage"])
        self.assertFalse(result.per_sample[0]["lstsq_called"])
        self.assertEqual(result.per_sample[0]["rank"], 0)
        self.assertTrue(np.isnan(result.prediction_native).all())


class ErrorAndValidationTests(unittest.TestCase):
    def test_native_mse_identity_and_invalid_nan_exclusion(self):
        truth = np.array([[0.8, 0.7, np.nan]])
        prediction = np.array([[1.8, 3.7, np.nan]])
        mask = np.array([[True, True, False]])
        row = error_decomposition(prediction, truth, mask)[0]
        self.assertEqual(row["support"], 2)
        self.assertAlmostEqual(row["bias"], 2.0)
        self.assertAlmostEqual(row["level_mse"], 4.0)
        self.assertAlmostEqual(row["centered_mse"], 1.0)
        self.assertAlmostEqual(row["mse"], 5.0)
        self.assertAlmostEqual(row["mse_identity_error"], 0.0, places=14)

    def test_nonfinite_valid_values_and_score_on_invalid_label_are_rejected(self):
        target = np.array([[0.9, np.nan, 0.8]])
        valid = np.ones((1, 3), dtype=bool)
        for function in (sampled_node_oracle, masked_least_squares_oracle):
            arguments = [target, valid, valid, [0., 2.], [0., 1., 2.]]
            if function is sampled_node_oracle:
                arguments.append(np.array([0, 2]))
            with self.subTest(function=function.__name__), self.assertRaises(ValueError):
                function(*arguments)
        with self.assertRaises(ValueError):
            error_decomposition(np.array([[np.inf]]), np.array([[.8]]), np.array([[True]]))
        valid[0, 1] = False
        with self.assertRaises(ValueError):
            masked_least_squares_oracle(target, valid, np.ones_like(valid), [0., 2.], [0., 1., 2.])

    def test_mask_types_shapes_and_empty_metrics_are_explicit(self):
        target = np.array([[.9, .8]])
        with self.assertRaises(TypeError):
            error_decomposition(target, target, np.ones_like(target))
        with self.assertRaises(ValueError):
            error_decomposition(target, target[:, :1], np.ones_like(target, dtype=bool))
        row = error_decomposition(target, target, np.zeros_like(target, dtype=bool))[0]
        self.assertEqual(row["support"], 0)
        self.assertIsNone(row["mse"])
        self.assertIsNone(row["bias"])


class SyntheticAnalysisTests(unittest.TestCase):
    """Only freshly generated tiny synthetic cohorts; never repository data."""

    @staticmethod
    def fixture(source_root):
        grid = np.linspace(100., 4999., 128, dtype=np.float32)
        absolute = np.arange(5000, dtype=float)
        target = ((.95 - .00005 * absolute - .8) / .2).astype(np.float32)[None, :]
        mask = np.zeros((1, 5000), dtype=bool)
        mask[:, 100:240] = True
        entries = []
        for task in analysis.TASKS:
            for seed in analysis.SEEDS:
                for objective in analysis.OBJECTIVES:
                    shift = .08 if objective == "MSE" else .04
                    queries = ((.95 - .00005 * grid.astype(float) - .8) / .2 + shift).astype(np.float32)[None, :]
                    prediction = target.copy()
                    prediction[:, 100:] = np.interp(absolute[100:], grid.astype(float), queries[0].astype(float)).astype(np.float32)
                    values = dict(queries=queries, prediction=prediction, target=target.copy(),
                                  mask=mask.copy(), original_target_mask=mask.copy(),
                                  ids=np.array(["private-physical-battery"]), domains=np.array(["DEMO_SOURCE"]),
                                  anchor_encoded=target[:, 99].copy(), query_positions=grid.copy())
                    unit_id = f"{task}__BS_MLP__seed{seed}"
                    relative = Path(".cache") / "synthetic" / objective / unit_id / analysis.SOURCE_PACK_NAME
                    path = source_root / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(path, **values)
                    summary = analysis.legacy.independent_metrics(values)[0]
                    entries.append(dict(objective=objective, task=task, seed=seed, unit_id=unit_id,
                                        pack_relative=relative.as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                        count=1, expected_grid=grid.tolist(), reference_summary=summary))
        return entries

    def test_synthetic_sixteen_pack_analysis_is_private_and_zero_training(self):
        with tempfile.TemporaryDirectory(prefix="qo_", dir=Path(__file__).resolve().parents[1]) as directory:
            root = Path(directory).resolve()
            self.assertTrue(root.is_relative_to(Path(__file__).resolve().parents[1]))
            source, private = root / "source", root / "private"
            entries = self.fixture(source)
            before = set(sys.modules)
            real_np_load = np.load
            with patch.object(analysis.np, "load", wraps=real_np_load) as opened:
                result = analysis.analyze(entries, source, private)
            self.assertEqual(opened.call_count, 16)
            self.assertEqual(set(result), {"results", "tables"})
            summary = result["results"]
            self.assertEqual(summary["oracle_linear_solves"], 4)
            self.assertEqual(summary["unique_physical_batteries"], 1)
            self.assertEqual(summary["repeated_physical_batteries_across_tasks"], 1)
            self.assertEqual(summary["model_forwards"], 0)
            self.assertEqual(summary["optimizer_updates"], 0)
            self.assertEqual(summary["outer_array_reads"], 0)
            self.assertEqual(summary["inner_array_reads"], 0)
            self.assertNotIn("torch", set(sys.modules) - before)
            self.assertEqual(summary["numerical_verification"]["reference_summaries_verified"], 16)
            self.assertEqual(summary["numerical_verification"]["ls_space_bound_checks"], 16)
            public = json.dumps(result, allow_nan=False)
            for forbidden in ("private-physical-battery", str(source), str(private), "battery_id"):
                self.assertNotIn(forbidden, public)
            self.assertEqual(len(summary["private_artifact_hashes"]), 6)
            for artifact in summary["private_artifact_hashes"]:
                self.assertEqual(hashlib.sha256((private / artifact["filename"]).read_bytes()).hexdigest(), artifact["sha256"])
            coverage = result["tables"]["ORACLE_COVERAGE.csv"]
            self.assertTrue(all(row["sampled_points"] < row["requested_points"] for row in coverage))
            self.assertTrue(all(row["ls_rank_deficient_batteries"] == 1 for row in coverage))
            # Missing far support remains explicit, rather than becoming 0 risk.
            far = [row for row in result["tables"]["DOMAINS.csv"] if row["horizon"] == "500_5000"]
            self.assertTrue(far)
            self.assertTrue(all(row["batteries"] == 0 and row["mae"] is None for row in far))

    def test_non_source_filename_and_incomplete_matrix_fail_before_npz_open(self):
        with tempfile.TemporaryDirectory(prefix="qo_", dir=Path(__file__).resolve().parents[1]) as directory:
            root = Path(directory).resolve()
            self.assertTrue(root.is_relative_to(Path(__file__).resolve().parents[1]))
            entries = self.fixture(root / "source")
            for problem in ("filename", "duplicate"):
                altered = [dict(row) for row in entries]
                if problem == "filename":
                    altered[0]["pack_relative"] = ".cache/inner_predictions_labels_masks.npz"
                else:
                    altered[-1] = dict(altered[0])
                with self.subTest(problem=problem), patch.object(analysis.np, "load", side_effect=AssertionError("must not open")):
                    with self.assertRaises(RuntimeError):
                        analysis.analyze(altered, root / "source", root / f"private_{problem}")

    def test_rebound_hash_cannot_hide_cross_objective_target_mismatch(self):
        with tempfile.TemporaryDirectory(prefix="qo_", dir=Path(__file__).resolve().parents[1]) as directory:
            root = Path(directory).resolve()
            self.assertTrue(root.is_relative_to(Path(__file__).resolve().parents[1]))
            source = root / "source"
            entries = self.fixture(source)
            item = entries[0]
            path = source / item["pack_relative"]
            with np.load(path, allow_pickle=False) as archive:
                values = {key: np.array(archive[key], copy=True) for key in archive.files}
            values["target"][0, 110] += .01
            np.savez_compressed(path, **values)
            item["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            item["reference_summary"] = analysis.legacy.independent_metrics(values)[0]
            with self.assertRaisesRegex(RuntimeError, "COHORT_TARGET_MASK_GRID_OR_ANCHOR_CHANGED"):
                analysis.analyze(entries, source, root / "private")

    def test_bound_rcond_is_explicit(self):
        valid = np.ones((1, 3), dtype=bool)
        result = masked_least_squares_oracle([[.9, .8, .7]], valid, valid, [0., 2.], [0., 1., 2.])
        self.assertEqual(result.per_sample[0]["lstsq_rcond"], np.finfo(float).eps * 3)


if __name__ == "__main__":
    unittest.main()

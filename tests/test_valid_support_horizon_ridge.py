"""Necessary source-selection checks; synthetic values only."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.valid_support_horizon import ridge


class HorizonRidgeTests(unittest.TestCase):
    def validation(self):
        # Three long batteries in one domain, one short battery in another.
        # Their different target scales also distinguish MAE from MAPE.
        native = np.array([.1, .1, .1, 1.])
        target = np.repeat(((native - .8) / .2)[:, None], 5000, axis=1)
        mask = np.zeros((4, 5000), dtype=np.bool_)
        mask[:3, 100:200], mask[3, 100] = True, True
        return {"target_encoded": target, "target_mask": mask,
                "ids": np.array(["a", "b", "c", "d"]),
                "domains": np.array(["domain_1", "domain_1", "domain_1", "domain_2"])}

    def test_selection_uses_native_mae_with_equal_domains_not_points_or_mape(self):
        validation = self.validation()

        def prediction(_fit, _features, alpha):
            # First: domain MAEs .01/.10 -> .055; MAPE 10%/10%.
            # Second: domain MAEs .06/0 -> .030; MAPE 60%/0%.
            errors = np.array([.01, .01, .01, .1]) if alpha == ridge.ALPHA_GRID[0] else np.array([.06, .06, .06, 0.])
            values = validation["target_encoded"][:, 100] + errors / .2
            return np.repeat(values[:, None], 128, axis=1)

        with patch.object(ridge.original, "predict_queries", side_effect=prediction):
            alpha, candidates, retained = ridge.select_alpha({}, {}, validation, np.ones(128, dtype=np.int64))
        self.assertEqual(alpha, ridge.ALPHA_GRID[1])
        self.assertAlmostEqual(candidates[0]["source_validation"]["full"]["mae"], .055)
        self.assertAlmostEqual(retained[2]["full"]["mae"], .03)
        self.assertLess(candidates[0]["source_validation"]["full"]["mape"],
                        candidates[1]["source_validation"]["full"]["mape"])

    def test_exact_ties_keep_earliest_fixed_alpha(self):
        validation = self.validation()
        queries = np.repeat(validation["target_encoded"][:, 100, None], 128, axis=1)
        with patch.object(ridge.original, "predict_queries", return_value=queries):
            alpha, candidates, _ = ridge.select_alpha({}, {}, validation, np.ones(128, dtype=np.int64))
        self.assertEqual(alpha, ridge.ALPHA_GRID[0])
        self.assertEqual([item["strict_improvement"] for item in candidates], [True] + [False] * 8)

    def test_unchanged_query_context_reuses_all_coefficients_without_fit(self):
        parent = ridge.c.ROOT / ".cache" / "ridge_synthetic_tests"
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as temporary:
            directory = Path(temporary)
            old = directory / "old_fit.pkl"
            old.write_bytes(b"authenticated synthetic coefficient bytes")
            destination = directory / "retained_fit.pkl"
            mask = np.zeros((2, 5000), dtype=np.bool_)
            mask[:, ridge.c.query_indices()[:2]] = True
            fake = {"variant": "S", "shared_scaler_sha256": "scaler_digest",
                    "source_support": mask[:, ridge.c.query_indices()].sum(axis=0)}
            receipt = {"private_artifact_sha256": {"fit.pkl": ridge.c.sha(old)}}
            with patch.object(ridge.original, "fit_alpha_grid", side_effect=AssertionError("REFIT_FORBIDDEN")) as fit, \
                 patch.object(ridge.original, "scaler_hash", return_value="scaler_digest"), \
                 patch.object(ridge, "_load_fit", return_value=fake):
                _, record = ridge._prepare_fit(ridge.c.TASKS[0], "S", {},
                    {"target_mask": mask}, {}, old, receipt, destination)
            self.assertEqual(destination.read_bytes(), old.read_bytes())
            self.assertEqual(record["ridge_fit_invocations"], 0)
            self.assertEqual(record["factorizations"], 0)
            self.assertEqual(record["alpha_coefficient_sets"], 9)
            fit.assert_not_called()


if __name__ == "__main__":
    unittest.main()

"""Synthetic statistics and independent-array tests. Target files stay unopened."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.viq10lodo import common as c
from scripts.viq10lodo import independent_review as independent
from scripts.viq10lodo import report
from scripts.signal_only_4lodo_epo import metrics


class IndependentArrayTests(unittest.TestCase):
    def archive(self):
        query = np.linspace(-.5, .7, 128)[None].repeat(2, axis=0)
        target = np.zeros((2, 5000), np.float32)
        mask = np.zeros((2, 5000), bool)
        mask[:, 100:] = True
        target[~mask] = np.nan
        return dict(queries=query, prediction=metrics.dense_from_queries(query),
                    target_encoded=target, score_mask=mask, query_records=c.QUERY.copy(),
                    ids=np.asarray(["synthetic_a", "synthetic_b"]),
                    domains=np.asarray(["HUST", "RWTH"]))

    def test_independent_interpolation_and_six_window_risks_match_production(self):
        archive = self.archive()
        rows = independent.array_rows(archive)
        actual = independent.aggregate_archive_rows(rows)
        expected, _ = metrics.score(archive["prediction"], archive["target_encoded"],
                                    archive["score_mask"], archive["domains"], archive["ids"])
        differences = []
        independent._compare(actual, expected, differences)
        self.assertGreater(len(differences), 100)
        self.assertLess(max(differences), 1e-8)

    def test_source_supervised_stencil_uses_only_needed_query_nodes(self):
        support = np.zeros(128, bool)
        support[:2] = True
        dense = independent.supervised_stencil(support)
        self.assertTrue(dense[c.QUERY[0] - 1])
        self.assertTrue(dense[c.QUERY[1] - 1])
        self.assertTrue(dense[c.QUERY[1] - 2])
        self.assertFalse(dense[c.QUERY[1]])
        self.assertFalse(dense[-1])
        rows = independent.array_rows(self.archive(), query_support=support)
        for identity in ("synthetic_a", "synthetic_b"):
            full = [row for row in rows if row["battery_id"] == identity and row["window"] == "full"]
            all_points = next(row["points"] for row in full if row["support_group"] == "all")
            parts = sum(row["points"] for row in full if row["support_group"] != "all")
            self.assertEqual(all_points, parts)

    def test_preseal_review_stops_before_array_reads(self):
        from unittest.mock import patch
        with patch.object(c, "verify_lock", return_value={}), \
             patch.object(c, "verify_source_seal", side_effect=RuntimeError("synthetic_not_sealed")), \
             patch.object(np, "load") as load:
            with self.assertRaisesRegex(RuntimeError, "not_sealed"):
                independent.run()
            load.assert_not_called()


class PairedStatisticsTests(unittest.TestCase):
    def rows(self):
        result = []
        for fold_index, fold in enumerate(c.FOLDS):
            for cell in range(2):
                for seed_index, seed in enumerate(c.SEEDS):
                    for arm_index, arm in enumerate(c.ARMS):
                        for window in independent.WINDOWS:
                            risk = fold_index + cell * .2 + seed_index * .3 + arm_index
                            result.append(dict(
                                arm=arm, fold=fold, battery_id=f"synthetic_{fold}_{cell}",
                                seed=seed, window=window, support_group="all", points=100,
                                MAPE=risk, MAE=risk / 100, RMSE=risk / 80,
                                signed_bias=risk / 200, level_MSE=risk**2 / 40000,
                                centered_MSE=risk**2 / 40000))
        return result

    def test_same_cell_seeds_averaged_before_domain_bootstrap(self):
        averaged = report.seed_average(self.rows())
        result = report.paired_bootstrap(averaged)
        self.assertEqual(result["repeats"], 10000)
        self.assertEqual(result["seed"], 20261107)
        for index, row in enumerate(result["comparisons"]):
            expected = index + 1
            self.assertAlmostEqual(row["risks"]["MAPE"]["baseline_minus_SR111"], expected)
            np.testing.assert_allclose(row["risks"]["MAPE"]["interval95"], [expected, expected])
            np.testing.assert_allclose(row["risks"]["MAPE"]["interval98_75_Bonferroni4"], [expected, expected])

    def test_seed_missingness_is_rejected_and_no_seed_as_independent_cell(self):
        with self.assertRaisesRegex(ValueError, "TWO_SEEDS"):
            report.seed_average(self.rows()[:-1])
        averaged = report.seed_average(self.rows())
        summary = report.summarize(averaged)
        full = [row for row in summary if row["window"] == "full"]
        self.assertTrue(all(row["cells"] == 20 for row in full))
        self.assertTrue(all(row["domain_count"] == 10 for row in full))

    def test_improvement_near_far_and_ten_leave_one_domain_rows(self):
        averaged = report.seed_average(self.rows())
        counts, private = report.paired_improvements(averaged)
        self.assertEqual(len(counts), 4 * 11)
        self.assertTrue(all(row["improved_fraction"] == 1. for row in counts))
        near_far, private_near_far = report.near_far_tradeoffs(private)
        self.assertEqual(len(near_far), 4 * 11)
        self.assertTrue(all(row["categories"] == {"near_gain_far_gain": row["paired_cells"]}
                            for row in near_far))
        self.assertTrue(any("battery_id" in row for row in private_near_far))
        deletions = report.leave_one_domain(averaged)
        self.assertEqual(len(deletions), 10)
        self.assertTrue(all(row["remaining_domains"] == 9 for row in deletions))

    def test_generate_reads_bootstrap_parameters_only_from_spec(self):
        from unittest.mock import MagicMock, patch
        frozen = {"statistics": {"battery_bootstrap": {"random_seed": 8675309, "replicates": 17}}}
        with patch.object(c, "read", return_value=frozen) as read, \
             patch.object(c, "write"), \
             patch.multiple(c, PRIVATE=MagicMock(), PUBLIC=MagicMock(), REPORT=MagicMock()), \
             patch.object(report.independent, "run", return_value=({}, self.rows(), [])), \
             patch.object(report, "execution_costs", return_value=[]), \
             patch.object(report, "render", return_value="synthetic"), \
             patch.object(report, "paired_bootstrap", wraps=report.paired_bootstrap) as bootstrap:
            result = report.generate()
        read.assert_called_once_with(c.SPEC)
        self.assertEqual(bootstrap.call_args.kwargs, {"repeats": 17, "seed": 8675309})
        self.assertEqual(result["bootstrap"]["repeats"], 17)
        self.assertEqual(result["bootstrap"]["seed"], 8675309)

    def test_render_preserves_negative_comparison_and_has_no_private_ids(self):
        averaged = report.seed_average(self.rows())
        tables = report.summarize(self.rows()) + report.summarize(averaged)
        counts, private = report.paired_improvements(averaged)
        near_far, _ = report.near_far_tradeoffs(private)
        bootstrap = report.paired_bootstrap(averaged, repeats=100)
        bootstrap["comparisons"][0]["risks"]["MAPE"] = dict(
            baseline_minus_SR111=-.5, interval95=[-.9, -.1], interval98_75_Bonferroni4=[-1., 0.])
        summary = dict(
            risk_tables=tables, bootstrap=bootstrap, near_far=near_far,
            independent_review=dict(
                source_query_support={fold: dict(source_cells=3, unsupported_query_records=[5000])
                                      for fold in c.FOLDS},
                evaluation_units=100, metric_numbers_compared=100,
                maximum_absolute_metric_difference=0.))
        text = report.render(summary)
        self.assertIn("-0.500000", text)
        self.assertIn("98.75%", text)
        self.assertIn("UL_PUR", text)
        self.assertNotIn("synthetic_HUST", text)


if __name__ == "__main__":
    unittest.main()

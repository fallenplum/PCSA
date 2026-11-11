"""Synthetic checks for seed-paired global battery risk aggregation."""

import unittest

import numpy as np

from scoring import SEEDS, average_seeds, global_battery_equal, overall, public_aggregate


class BatteryEqualTests(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for identity, domain, errors in (("cell1", "A", [1., 3., 5.]),
                                         ("cell2", "B", [9., 11., 13.]),
                                         ("cell3", "B", [19., 21., 23.])):
            for seed, error in zip(SEEDS, errors):
                self.rows.append(dict(model="synthetic", domain=domain, id=identity,
                    window="full", seed=seed, points=2, MAPE=error,
                    MAE=error, RMSE=error, mse=error**2))

    def test_mean_seed_risks_then_equal_cells(self):
        averaged = average_seeds(self.rows)
        result = global_battery_equal(averaged)[0]
        self.assertEqual((result["domains"], result["cells"], result["points"]), (2, 3, 6))
        self.assertAlmostEqual(result["MAPE"], (3+11+21)/3)
        self.assertAlmostEqual(result["mean_cell_RMSE"], (3+11+21)/3)
        self.assertAlmostEqual(result["sqrt_mean_cell_MSE"], np.sqrt(np.mean([row["mse"] for row in self.rows])))
        domain_equal = overall(public_aggregate(averaged))[0]
        self.assertAlmostEqual(domain_equal["MAPE"], (3+(11+21)/2)/2)
        self.assertNotEqual(result["MAPE"], domain_equal["MAPE"])
        self.assertNotEqual(result["mean_cell_RMSE"], result["sqrt_mean_cell_MSE"])

    def test_unpaired_seed_rows_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "EXPECTS_SEED_AVERAGED"):
            global_battery_equal(self.rows)

    def test_duplicate_cell_rejected(self):
        averaged = average_seeds(self.rows)
        with self.assertRaisesRegex(RuntimeError, "DUPLICATE_CELL"):
            global_battery_equal(averaged + averaged[:1])


if __name__ == "__main__":
    unittest.main()

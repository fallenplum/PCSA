"""Aggregate-only self-comparison and synthetic protocol-contrast checks."""

import csv
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from compare_source_adaptation_budgets import ARMS, FILES, compare, run


ROOT = Path(__file__).resolve().parent


def edit_rows(path, operation):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    result = operation(rows)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows if result is None else result)


class BudgetComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT)
        self.root = Path(self.temporary.name)
        self.old, self.new = self.root/"old", self.root/"new"
        for directory in (self.old, self.new):
            directory.mkdir()
            for filename in FILES.values():
                shutil.copyfile(ROOT/"existing_validated"/filename, directory/filename)

    def tearDown(self):
        self.temporary.cleanup()

    def test_existing_self_comparison_zero_every_level_no_arrays(self):
        with patch("numpy.load", side_effect=AssertionError("ARRAY_READ_FORBIDDEN")):
            outputs = compare(self.old, self.old)
        self.assertEqual({key:len(value) for key,value in outputs.items()},
            dict(domain_seed=612, domain=204, domain_equal=24, battery_equal=24, seed_overall=144))
        self.assertTrue(all(row["new_minus_old_"+metric] == 0 for rows in outputs.values()
            for row in rows for metric in ("MAPE","MAE","RMSE")))

    def test_new_minus_old_and_direction_preserve_both_budgets(self):
        factors = dict(zip(ARMS,(1.01,.99,1.,.5)))
        def scale(rows):
            for row in rows:
                if row["model"] in factors:
                    for metric in ("MAPE","MAE","RMSE","mean_cell_RMSE"):
                        if metric in row:
                            row[metric] = str(float(row[metric])*factors[row["model"]])
                    if "sqrt_mean_cell_MSE" in row:
                        row["sqrt_mean_cell_MSE"] = "999.0"
        for filename in FILES.values():
            edit_rows(self.new/filename, scale)
        outputs = compare(self.old,self.new)
        for rows in outputs.values():
            for row in rows:
                factor = factors[row["model"]]
                for metric in ("MAPE","MAE","RMSE"):
                    self.assertAlmostEqual(row["new_"+metric],row["old_"+metric]*factor,places=10)
                    self.assertAlmostEqual(row["new_minus_old_"+metric],row["new_"+metric]-row["old_"+metric],places=14)
                    expected = "worsened" if factor>1 else "improved" if factor<1 else "unchanged"
                    self.assertEqual(row["direction_"+metric],expected)
        self.assertTrue(all(row["new_RMSE"]<999. for row in outputs["battery_equal"]))

    def test_support_change_rejected(self):
        def mutate(rows):
            row = next(row for row in rows if row["model"] in ARMS)
            row["points"] = str(int(row["points"])+1)
        edit_rows(self.new/FILES["domain_seed"],mutate)
        with self.assertRaisesRegex(RuntimeError,"SUPPORT_CHANGED"):
            compare(self.old,self.new)

    def test_missing_seed_unit_rejected(self):
        def remove(rows):
            index = next(index for index,row in enumerate(rows) if row["model"] in ARMS and row["window"]=="full")
            return rows[:index]+rows[index+1:]
        edit_rows(self.new/FILES["domain_seed"],remove)
        with self.assertRaisesRegex(RuntimeError,"ALL4_MODELS_10FOLDS_3SEEDS"):
            compare(self.old,self.new)

    def test_inconsistent_seed_average_rejected(self):
        def mutate(rows):
            row=next(row for row in rows if row["model"] in ARMS)
            row["MAPE"]=str(float(row["MAPE"])+1.)
        edit_rows(self.new/FILES["domain"],mutate)
        with self.assertRaisesRegex(RuntimeError,"DOMAIN_SEED_RECONSTRUCTION_FAILED"):
            compare(self.old,self.new)

    def test_battery_RMSE_mapping_and_crosslevel_reconstruction(self):
        def mutate(rows):
            row=next(row for row in rows if row["model"] in ARMS)
            row["mean_cell_RMSE"]=str(float(row["mean_cell_RMSE"])+1.)
        edit_rows(self.new/FILES["battery_equal"],mutate)
        with self.assertRaisesRegex(RuntimeError,"OVERALL_RECONSTRUCTION_FAILED"):
            compare(self.old,self.new)

    def test_self_check_marked_no_new_results(self):
        result=run(self.old,self.old,self.root/"output")
        self.assertEqual(result["status"],"PASS_SELF_COMPARISON_NO_NEW_RESULTS")
        self.assertTrue(result["self_comparison"])
        self.assertEqual((result["target_arrays_read"],result["optimizer_updates"]),(0,0))


if __name__ == "__main__":
    unittest.main()

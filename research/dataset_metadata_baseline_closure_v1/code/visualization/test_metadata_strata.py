"""Synthetic pairing, provenance and small-group publication checks."""

from copy import deepcopy
import unittest

from metadata_strata import FIELDS, analyse, field_identity, metadata_covariation, metadata_index, selected_models
from scoring import SEEDS, average_seeds


class MetadataStrataTests(unittest.TestCase):
    def setUp(self):
        self.models = ["SR-111", "Base1", "Base2", "Base3", "Base4", "Base5"]
        self.cells = []
        for index in range(3):
            self.cells.append(dict(cell_file=f"private_synthetic_{index}", domain="CALCE", metadata={
                "temperature_setpoint_C": dict(value=25 if index < 2 else None,
                    status="known" if index < 2 else "missing", origin="official metadata"),
                "chemistry": dict(value="A" if index < 2 else "B", status="known",
                    origin="local preprocessing static assignment, actual raw pickle not re-deserialized"),
                "nominal_capacity_Ah": dict(value=1.1, status="known", origin="primary source"),
            }))
        self.metadata = metadata_index(dict(cells=self.cells))
        risks = []
        for model in self.models:
            for index, cell in enumerate(self.cells):
                delta = 0. if model == "SR-111" else (1. if index != 1 else -1.)
                for seed, error in zip(SEEDS, (2., 4., 6.)):
                    value = error + index + delta
                    risks.append(dict(model=model, domain="CALCE", id=cell["cell_file"], window="full",
                        seed=seed, points=3, MAPE=value, MAE=value/100, RMSE=value/100, mse=(value/100)**2))
        self.averaged = average_seeds(risks)

    def test_paired_seed_risk_and_improvement_fraction(self):
        risks, pairs, _, joined, private = analyse(self.averaged, self.metadata, self.models)
        row = next(row for row in pairs if row["scope"] == "within_domain" and row["field"] == "temperature_setpoint_C"
                   and row["value"] == "25" and row["window"] == "full" and row["baseline"] == "Base1")
        self.assertEqual(row["cells"], 2)
        self.assertEqual(row["mean_gain_MAPE"], 0.)
        self.assertEqual(row["improvement_fraction_MAPE"], .5)
        self.assertEqual((len(joined), len(private)), (18, 15))

    def test_singleton_no_outcome_value_or_improvement_count(self):
        risks, pairs, _, _, _ = analyse(self.averaged, self.metadata, self.models)
        for row in risks:
            if row["cells"] < 2:
                self.assertIsNone(row["MAPE"])
                self.assertIsNone(row["MAE"])
                self.assertIsNone(row["mean_cell_RMSE"])
        for row in pairs:
            if row["cells"] < 2:
                self.assertIsNone(row["mean_gain_MAPE"])
                self.assertIsNone(row["improvement_fraction_MAPE"])
                self.assertIsNone(row["improved_cells_MAPE"])
        self.assertTrue(all("id" not in row for row in risks+pairs))

    def test_constant_domain_factor_marked_not_distinguishable(self):
        _, _, variation, _, _ = analyse(self.averaged, self.metadata, self.models)
        capacity = next(row for row in variation if row["field"] == "nominal_capacity_Ah")
        self.assertEqual(capacity["distinct_known_values"], 1)
        self.assertEqual(capacity["interpretation"], "CANNOT_DISTINGUISH_THIS_FACTOR_WITHIN_DOMAIN")

    def test_status_origin_and_numeric_normalization_retained(self):
        self.assertEqual(field_identity(dict(value=25., status="known"))["value"], field_identity(dict(value=25, status="known"))["value"])
        self.assertEqual(field_identity(dict(value=None, status="missing"))["value"], "UNKNOWN")
        self.assertEqual(field_identity(dict(value=[25,30], status="conflict"))["provenance"], "conflict")
        self.assertEqual(self.metadata[self.cells[0]["cell_file"]]["fields"]["chemistry"]["provenance"], "code_derived")

    def test_wrong_domain_and_missing_model_cell_rejected(self):
        wrong = deepcopy(self.averaged)
        wrong[0]["domain"] = "HUST"
        with self.assertRaisesRegex(RuntimeError, "EXACT_JOIN"):
            analyse(wrong, self.metadata, self.models)
        with self.assertRaisesRegex(RuntimeError, "MODEL_SUPPORT"):
            analyse(self.averaged[:-1], self.metadata, self.models)

    def test_top5_comes_from_current_ranked_manifest(self):
        summary = dict(figure_models=self.models, ranking=[dict(model=name, rank=index, selected_for_figures=True)
            for index, name in enumerate(self.models[1:], 1)])
        self.assertEqual(selected_models(summary), self.models)
        summary["figure_models"] = [self.models[0]] + list(reversed(self.models[1:]))
        with self.assertRaisesRegex(RuntimeError, "PREDEFINED_TOP5"):
            selected_models(summary)

    def test_one_to_one_metadata_confounds_are_explicit(self):
        cells = deepcopy(self.cells[:2])
        for index, cell in enumerate(cells):
            cell["metadata"]["temperature_setpoint_C"]["value"] = (25,45)[index]
            cell["metadata"]["chemistry"]["value"] = ("A","B")[index]
            cell["metadata"]["nominal_capacity_Ah"]["value"] = (1.1,2.2)[index]
        rows, confounds = metadata_covariation(metadata_index(dict(cells=cells)))
        self.assertEqual(sum(row["cells"] for row in rows), 2)
        self.assertEqual(len(confounds), 3)
        self.assertTrue(all(row["distinct_pairs"] == 2 for row in confounds))


if __name__ == "__main__":
    unittest.main()

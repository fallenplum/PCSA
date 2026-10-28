"""Guard the actual protocol/identity/metadata leakage risks on synthetic data."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from condition_generalization.metadata import (
    normalize_matr_policy, build_metadata_schema, fit_metadata_scaler,
    encode_metadata, build_condition_census, MATR_CONTINUATIONS,
)
from condition_generalization.splits import generate_splits, assert_split_invariants


def synthetic_rows():
    return [{"battery_id": f"cell{g:02d}_{c}", "source_dataset": "ISU_ILCC",
             "physical_cell_id": f"physical{g:02d}_{c}", "split_group_id": f"pair{g:02d}",
             "original_experiment_group": f"G{g}", "protocol_family": "CC_CV", "cathode_family": "NMC",
             "charge_rate_1_C": .5 + g / 10, "charge_rate_2_C": None, "switch_soc": None,
             "fast_charge_end_soc": None, "discharge_rate_C": .5 + (g % 5) / 10,
             "nominal_capacity_Ah": .25, "second_stage_absent": 1., "second_stage_unknown": 0.,
             "eligible": True}
            for g in range(30) for c in range(3)]


class MetadataSplitTests(unittest.TestCase):
    def test_decimal_policy_and_effective_stage_semantics(self):
        one = normalize_matr_policy("7C(40%)-7.0C")
        two = normalize_matr_policy("7.0C(0%)-7C")
        three = normalize_matr_policy("7C(80%)-5C")
        self.assertEqual(one["fast_charge_policy_key"], two["fast_charge_policy_key"])
        self.assertEqual(one["fast_charge_policy_key"], three["fast_charge_policy_key"])
        self.assertIsNone(one["switch_soc"])
        self.assertIsNone(one["charge_rate_2_C"])
        self.assertNotEqual(one["fast_charge_policy_key"], normalize_matr_policy("7.1C(40%)-7C")["fast_charge_policy_key"])
        parsed = normalize_matr_policy("6C(50%)-4C")
        self.assertEqual(parsed["effective_stages"][1]["end_soc"], "0.8")
        self.assertEqual(parsed["switch_soc"], .5)
        for invalid in ("4-5-6-7", "6C(50%)-4C-new", "VarCharge", "6C(90%)-4C"):
            with self.assertRaises(ValueError):
                normalize_matr_policy(invalid)

    def test_author_pair_binds_different_G_and_MATR_requires_original_policy(self):
        workspace = Path(__file__).resolve().parents[1]
        temporary_parent = (workspace / ".cache" / "condition_generalization_test_tmp").resolve()
        self.assertTrue(temporary_parent.is_relative_to(workspace))
        temporary_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_parent) as directory:
            directory = Path(directory)
            table = "Group#,Charging C-rate,Charging Current,Discharging C-rate,Discharging Current\n"
            table += "".join(f"{g},0.5,0.125,0.5,0.125\n" for g in range(1, 65))
            csv_path = directory / "rates.csv"
            csv_path.write_text(table, encoding="utf-8")
            archive = [{"battery_id": f"ISU-ILCC_G{g}C1.pkl", "domain": "ISU_ILCC",
                        "raw_sha256": str(g) * 64, "charge_max_rate_C": .5, "discharge_max_rate_C": .5,
                        "nominal_capacity_in_Ah": .25, "cathode_material": "NMC",
                        "SOC_interval": [.123 * g, 1], "future_y": [g * 999]} for g in (1, 2, 3)]
            archive.append({"battery_id": "MATR_b2c7.pkl", "domain": "MATR", "raw_sha256": "z" * 64,
                            "charge_protocol": [{"rate_in_C": 3.6, "end_soc": 80.}]})
            path = directory / "archive.json"
            path.write_text(json.dumps(archive), encoding="utf-8")
            with patch("condition_generalization.metadata.ISU_CSV_SHA256", hashlib.sha256(csv_path.read_bytes()).hexdigest()):
                rows, schema = build_condition_census(path, csv_path, eligible_ids=[r["battery_id"] for r in archive])
            isu = [r for r in rows if r["source_dataset"] == "ISU_ILCC"]
            self.assertEqual(len({r["split_group_id"] for r in isu}), 1)
            self.assertEqual(len({r["physical_cell_id"] for r in isu}), 3)
            matr = next(r for r in rows if r["source_dataset"] == "MATR")
            self.assertEqual(matr["physical_cell_id"], "MATR/b1c0")
            self.assertIn("MISSING_ORIGINAL_POLICY_STRING", matr["exclusion_reason"])
            self.assertFalse(schema["M_available"])
            self.assertEqual(len(MATR_CONTINUATIONS), 5)

    def test_metadata_scaler_is_train_only_and_disabled_M_zeroes_everything(self):
        rows = synthetic_rows()
        schema = build_metadata_schema(rows)
        train, heldout = rows[:60], copy.deepcopy(rows[60:])
        before = fit_metadata_scaler(train, schema)
        for row in heldout:
            row["charge_rate_1_C"], row["future_y"] = 1e9, [-9999.]
        after = fit_metadata_scaler(train, schema)
        self.assertEqual(before, after)
        self.assertTrue(np.array_equal(encode_metadata(heldout, before, enabled=False),
                                       np.zeros((len(heldout), before["dimension"]), dtype=np.float32)))
        self.assertNotIn("nominal_capacity_Ah", schema["numeric_fields"])
        self.assertFalse(set(schema["numeric_fields"]) & {"SOC_interval", "future_y", "DoD"})

    def test_dual_split_invariants_determinism_and_future_independence(self):
        rows = synthetic_rows()
        splits, support = generate_splits(rows, candidate_budget=64)
        self.assertEqual(support["status"], "DUAL_G")
        self.assertEqual(support["global_search"]["selected_candidate_index"],
                         support["global_search"]["earliest_feasible_candidate_index"])
        assert_split_invariants(splits, rows)
        changed = copy.deepcopy(rows)
        for row in changed:
            row.update(future_y=[-1e30], EOL=-9999, legacy_model_test_error=1e99)
        repeated, repeated_support = generate_splits(changed, candidate_budget=64)
        self.assertEqual(splits, repeated)
        self.assertEqual(support, repeated_support)
        bad = copy.deepcopy(splits)
        a, b = bad["G1"]["train"][0], bad["G1"]["test"][0]
        rows_by_id = {r["battery_id"]: r for r in rows}
        rows_by_id[a]["physical_cell_id"] = rows_by_id[b]["physical_cell_id"]
        with self.assertRaises(AssertionError):
            assert_split_invariants(bad, rows)

    def test_insufficient_support_is_explicit_and_does_not_substitute_R(self):
        splits, support = generate_splits(synthetic_rows()[:24], candidate_budget=16)
        self.assertEqual(splits, {})
        self.assertEqual(support["status"], "NO_VALID_G")
        self.assertEqual(support["source_search"]["ISU_ILCC"]["status"], "BELOW_MINIMUM_SOURCE_SUPPORT")

    def test_two_sources_share_one_global_candidate_index(self):
        rows = synthetic_rows()
        other = copy.deepcopy(rows)
        for row in other:
            row["source_dataset"] = "MATR"
            for field in ("battery_id", "physical_cell_id", "split_group_id"):
                row[field] = "other_" + row[field]
        splits, support = generate_splits(rows + other, candidate_budget=64)
        self.assertEqual(support["included_sources"], ["ISU_ILCC", "MATR"])
        chosen = support["global_search"]["selected_candidate_index"]
        self.assertEqual(support["global_search"]["candidate_count"], 64)
        self.assertTrue(all(s["selected_candidate_index"] == chosen for s in support["source_search"].values()))
        assert_split_invariants(splits, rows + other)


if __name__ == "__main__":
    unittest.main()

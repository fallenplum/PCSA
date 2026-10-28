"""Support identity checks, without a predictor, fitting, or real battery data."""
import unittest
from unittest import mock
from pathlib import Path
import tempfile
import numpy as np

from scripts.target_observation_validity import common as c
from scripts.target_observation_validity import impact


def fixture():
    mask = np.zeros((2, 5000), dtype=bool)
    mask[:, 100:1000] = True
    pack = {"ids": np.asarray(["synthetic-a", "synthetic-b"]),
            "domains": np.asarray(["domain-a", "domain-b"]),
            "target_encoded": np.zeros((2, 5000), dtype=np.float32), "target_mask": mask}
    state = np.where(mask, 1, 0).astype(np.uint8)
    return pack, state


class TargetObservationImpactTests(unittest.TestCase):
    def test_query_448_positive_copied_label_changes_training_identity(self):
        pack, state = fixture()
        before = impact.compare_role_support(pack, state)
        self.assertIn(448, c.query_cycles())
        state[0, 447] = 2
        after = impact.compare_role_support(pack, state)
        self.assertEqual(after["query_removed_points"], 1)
        self.assertNotEqual(after["query_effective_supervision_old_sha256"],
                            after["query_effective_supervision_new_sha256"])
        self.assertEqual(after["target_values_old_sha256"], after["target_values_new_sha256"])
        choice = impact.unit_disposition({"train": after, "val": before})
        self.assertEqual(choice["primary_disposition"], impact.REFIT)
        self.assertEqual(choice["permitted_current_use"], impact.SENSITIVITY)

    def test_nonquery_only_change_leaves_training_but_changes_selection(self):
        pack, state = fixture()
        before = impact.compare_role_support(pack, state)
        self.assertNotIn(449, c.query_cycles())
        state[0, 448] = 2
        after = impact.compare_role_support(pack, state)
        self.assertEqual(after["query_removed_points"], 0)
        self.assertNotEqual(after["dense_mask_old_sha256"], after["dense_mask_new_sha256"])
        choice = impact.unit_disposition({"train": after, "val": after})
        self.assertEqual(choice["primary_disposition"], impact.RESELECT)
        self.assertFalse(choice["all_epoch_zero_fit_reselection_available"])
        ridge_choice = impact.unit_disposition({"train": after, "val": after}, "RIDGE")
        self.assertTrue(ridge_choice["all_alpha_zero_fit_reselection_available_if_train_unchanged"])
        self.assertEqual(impact.unit_disposition({"train": after, "val": before})["primary_disposition"], impact.REUSE)

    def test_supported_zero_not_filtered_and_uncertain_separated(self):
        pack, state = fixture()
        pack["target_encoded"][0, 100] = -4  # decoded SOH=0; support is supplied externally.
        state[1, 100] = 3
        result = impact.compare_role_support(pack, state)
        self.assertEqual(result["windows"]["full"]["supported_points"], 1799)
        self.assertEqual(result["windows"]["full"]["uncertain_points"], 1)
        self.assertEqual(result["query_removed_points"], 1)
        self.assertEqual(result["query_invalid_points"], 0)
        self.assertEqual(result["query_uncertain_points"], 1)

    def test_no_unclassified_legacy_point_or_nonfinite_supported_value(self):
        pack, state = fixture()
        state[0, 150] = 0
        with self.assertRaisesRegex(RuntimeError, "NO_CLASSIFICATION"):
            impact.compare_role_support(pack, state)
        state[0, 150] = 1
        pack["target_encoded"][0, 150] = np.nan
        with self.assertRaisesRegex(RuntimeError, "NONFINITE"):
            impact.compare_role_support(pack, state)

    def test_effective_hash_ignores_unselected_fill_values(self):
        pack, state = fixture()
        before = impact.compare_role_support(pack, state)
        pack["target_encoded"][:, 2000:] = np.nan
        after = impact.compare_role_support(pack, state)
        self.assertEqual(before["query_effective_supervision_old_sha256"],
                         after["query_effective_supervision_old_sha256"])
        self.assertEqual(before["dense_effective_supervision_old_sha256"],
                         after["dense_effective_supervision_old_sha256"])
        self.assertNotEqual(before["target_values_old_sha256"], after["target_values_old_sha256"])

    def test_domain_support_change_has_both_count_and_source_identity(self):
        pack, state = fixture()
        state[0, 447] = 2
        result = impact.compare_role_support(pack, state)
        index = int(np.flatnonzero(c.query_cycles() == 448)[0])
        self.assertEqual(result["source_query_support_old"][index]["domain_count"], 2)
        self.assertEqual(result["source_query_support_new"][index]["domain_count"], 1)
        self.assertEqual(result["source_query_support_new"][index]["by_domain"]["domain-a"], 0)

    def test_training_change_has_priority_over_validation_and_ridge_reselection(self):
        pack, state = fixture()
        state[0, 100] = 3
        result = impact.compare_role_support(pack, state)
        choice = impact.unit_disposition({"train": result, "val": result}, "RIDGE")
        self.assertEqual(choice["primary_disposition"], impact.REFIT)
        self.assertFalse(choice["all_alpha_zero_fit_reselection_available_if_train_unchanged"])
        self.assertFalse(choice["refit_performed"])
        self.assertFalse(choice["reselection_performed"])

    def test_post_terminal_counts_use_real_coordinates_and_fixed_query_range(self):
        state = np.zeros(5000, dtype=np.uint8)
        state[447] = 2  # 448 belongs to the retained prefix of the old endpoint.
        state[448] = 2  # 449 is an invalid, nonquery record after endpoint448.
        state[486] = 1  # 487 is a fixed query and supported recovery candidate.
        state[500] = 3
        result = impact.endpoint_support_counts(state, 448)
        self.assertEqual(result["within_range_records"], 3)
        self.assertEqual(result["supported"], 1)
        self.assertEqual(result["invalid"], 1)
        self.assertEqual(result["uncertain"], 1)
        self.assertEqual(result["recoverable_query_candidate_count"], 1)
        beyond = impact.endpoint_support_counts(state, 5001)
        self.assertEqual(beyond["within_range_records"], 0)

    def test_unknown_endpoint_remains_unknown_rather_than_zero(self):
        result = impact.endpoint_support_counts(np.zeros(5000, dtype=np.uint8), None)
        self.assertFalse(result["legacy_endpoint_coordinate_known"])
        self.assertIsNone(result["recoverable_dense_candidate_count"])

    def test_public_coordinate_evidence_excludes_individual_capacity_values(self):
        case = {"case": "Z", "battery_id": "synthetic-private-id",
                "local_three_records": [{"cycle": 447},
                    {"cycle": 448, "record_index": 447, "record_local_maxQd_SOH": 0.,
                     "signals": {"discharge_samples_below_minus_001C": 0}}, {"cycle": 449}],
                "processed_three_values": [0.944474311111112, 0.944474311111112, 0.]}
        temporary_root = c.PRIVATE / "test_tmp"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as tmp:
            self.assertTrue(Path(tmp).resolve().is_relative_to(temporary_root.resolve()))
            old, new = Path(tmp) / "old", Path(tmp) / "new"
            c.write(old / "ZERO_TERMINAL_LABEL_PROVENANCE.json", {"cases": [case]})
            with mock.patch.object(c, "OLD_PRIVATE", old), mock.patch.object(c, "PRIVATE", new), \
                    mock.patch.object(c, "task_manifest", return_value={"eligible_ids": {"train": [case["battery_id"]]}}):
                public = impact._known_coordinate_check({})
                private = c.read(new / "KNOWN_TERMINAL_COORDINATE_EVIDENCE.json")
        row = public["cases"][0]
        self.assertTrue(row["query_membership"])
        self.assertTrue(row["processed_positive"])
        self.assertTrue(row["no_discharge"])
        self.assertNotIn("processed_value", row)
        self.assertNotIn("record_local_capacity_ratio", row)
        self.assertNotIn("synthetic-private-id", str(public))
        self.assertEqual(private["cases"][0]["processed_value"], case["processed_three_values"][-2])


if __name__ == "__main__":
    unittest.main()

"""Synthetic endpoint and train-boundary tests; no real PKLs are opened."""
import unittest
from unittest.mock import patch

from replay_train_labels import (SOURCES, audit_record, capacities_from_cycles,
    capacity_soh, classify, compare, parse_splits, replay_soh,
    select_training_records, summarize)


def split_text():
    return "class split_recorder:\n" + "\n".join(
        f"    {s}_{p}_files = ['{s}_{p}.pkl']"
        for s in SOURCES for p in ("train", "val", "test"))


class EndpointTests(unittest.TestCase):
    def test_official_upper_boundary_is_excluded(self):
        self.assertEqual(classify(0.825), "excluded")
        self.assertEqual(classify(0.824999), "extrapolated")
        self.assertEqual(classify(0.8), "observed")

    def test_partial_soc_span_and_zero_span_fallback(self):
        self.assertAlmostEqual(capacity_soh([0.1], 0.25, [0.3, 0.8])[0], 0.8)
        self.assertAlmostEqual(capacity_soh([0.2], 0.25, [0.4, 0.4])[0], 0.8)

    def test_initial_reference_does_not_apply_span_twice(self):
        official = capacity_soh([0.138, 0.1105], 0.25, [0.443, 1])
        initial = capacity_soh([0.138, 0.1105], 0.25, [0.443, 1], "initial_diagnostic")
        self.assertLess(official[1], 0.8)
        self.assertGreater(initial[1], 0.8)
        self.assertEqual(initial[0], 1.0)

    def test_first_crossing_survives_later_recovery(self):
        branch, life, _ = replay_soh([1.0, 0.79, 0.9, 0.78])
        self.assertEqual((branch, life), ("observed", 2))

    def test_endpoint_uses_retained_positions(self):
        q = capacities_from_cycles([
            {"cycle_number": 3, "discharge_capacity_in_Ah": [0, 1.0]},
            {"cycle_number": 99, "discharge_capacity_in_Ah": [0, 0.79]},
        ])
        self.assertEqual(replay_soh(q)[1], 2)

    def test_inverse_ols_and_integer_truncation(self):
        s = [0.84 - 0.0011 * i for i in range(20)]
        branch, life, value = replay_soh(s)
        self.assertEqual(branch, "extrapolated")
        self.assertAlmostEqual(value, 1 + (0.84 - 0.8) / 0.0011)
        self.assertEqual(life, 37)

    def test_extrapolation_is_not_forced_after_record_end(self):
        branch, life, _ = replay_soh([0.81] * 20)
        self.assertEqual(branch, "extrapolated")
        self.assertEqual(life, 10)

    def test_nonfinite_and_short_extrapolation_fail_explicitly(self):
        with self.assertRaises(ValueError):
            replay_soh([float("nan")])
        with self.assertRaises(ValueError):
            replay_soh([0.81] * 19)


class BoundaryTests(unittest.TestCase):
    def test_split_parser_never_executes_dynamic_expression(self):
        text = split_text().replace("['HUST_train.pkl']", "__import__('os').getcwd()")
        with self.assertRaises(ValueError):
            parse_splits(text)

    def test_training_heldout_overlap_is_rejected(self):
        text = split_text().replace("['HUST_test.pkl']", "['HUST_train.pkl']")
        with self.assertRaises(ValueError):
            parse_splits(text)

    def test_only_training_rows_are_selected(self):
        splits = parse_splits(split_text())
        rows = [{"source_folder": s, "path": f"{s}/{s}_{p}.pkl"}
                for s in SOURCES for p in ("train", "val", "test")]
        selected = select_training_records(rows, splits)
        self.assertEqual(sum(map(len, selected.values())), 3)
        self.assertTrue(all("_train.pkl" in r["path"] for rr in selected.values() for r in rr))

    def test_missing_training_record_is_not_a_complete_result(self):
        with self.assertRaises(ValueError):
            select_training_records([], parse_splits(split_text()))

    def test_metadata_mode_cannot_open_a_pkl(self):
        row = {"source_folder": "HUST", "path": "HUST/a.pkl"}
        detail = {"label_candidates": [["labels.json", 25]],
                  "final_soh": 0.81, "observed_threshold_ordinal": None}
        with patch("pathlib.Path.open", side_effect=AssertionError("PKL access forbidden")):
            result = audit_record(row, detail)
        self.assertEqual(result["comparison"], "pending_pkl")
        self.assertFalse(result["pkl_read"])

    def test_comparison_counts_are_disjoint(self):
        self.assertEqual(compare(10, 10, "observed"), "exact")
        self.assertEqual(compare(10, 11, "observed"), "off_by_one")
        self.assertEqual(compare(10, 12, "observed"), "mismatch_gt1")
        self.assertEqual(compare(10, None, "excluded"), "excluded_with_stored_label")

    def test_mixed_reference_diagnostic_does_not_replace_official_result(self):
        records = [dict(branch="observed", comparison="mismatch_gt1", pkl_read=True,
                        initial_branch="observed", initial_comparison="exact"),
                   dict(branch="observed", comparison="exact", pkl_read=True,
                        initial_branch="observed", initial_comparison="mismatch_gt1")]
        result = summarize(records)
        self.assertEqual(result["comparisons_disjoint"], {"mismatch_gt1": 1, "exact": 1})
        self.assertEqual(result["initial_diagnostic"]["comparisons_disjoint"],
                         {"exact": 1, "mismatch_gt1": 1})


if __name__ == "__main__":
    unittest.main()

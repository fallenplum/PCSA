"""Synthetic checks for the fixed-support derived near/tail join."""
import unittest

from anchor_off_near_tail import ARMS, METRICS, READOUTS, aggregate, pair_rows


def synthetic(fold="HUST", role="target"):
    rows = []
    for model in ARMS:
        for identity, differences in (("synthetic_a", (-0.1, 0.1)), ("synthetic_b", (-0.1, -0.1))):
            for window, difference in zip(("near", "tail"), differences):
                for readout in READOUTS:
                    value = 1.0 if readout == "original" else 1.0 + difference
                    rows.append(dict(role=role, model=model, evaluation_fold=fold, domain="MATR" if role == "source" else fold,
                        id=identity, window=window, readout=readout, points=100,
                        **{metric: value for metric in METRICS}))
    return rows


class FixedNearTailJoinChecks(unittest.TestCase):
    def test_fixed_intersection_and_conflict_signs(self):
        paired = pair_rows(synthetic())
        self.assertEqual(len(paired), 4)
        summaries = aggregate(paired, ("model",), "target")
        for row in summaries:
            self.assertEqual(row["paired_cells"], 2)
            self.assertEqual(row["directional_conflict_MAE"], 0.5)
            self.assertEqual(row["both_improve_when_removed_MAE"], 0.5)
        rows = synthetic()
        rows = [row for row in rows if not(row["model"] == ARMS[1] and row["id"] == "synthetic_a"
                                          and row["window"] == "tail")]
        self.assertEqual(len(pair_rows(rows)), 2)

    def test_source_same_identity_retains_fold_context(self):
        paired = pair_rows(synthetic("HUST", "source") + synthetic("CALCE", "source"))
        self.assertEqual(len(paired), 8)
        for row in aggregate(paired, ("model",), "source"):
            self.assertEqual(row["paired_cell_contexts"], 4)

    def test_cross_arm_point_support_mismatch_rejected(self):
        rows = synthetic()
        rows[0]["points"] = 99
        with self.assertRaisesRegex(ValueError, "FIXED_CROSS_ARM_SUPPORT_CHANGED"):
            pair_rows(rows)


if __name__ == "__main__":
    unittest.main()

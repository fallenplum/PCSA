"""Synthetic hierarchy and matched-battery scoring checks, without training."""
import json
import unittest

from scripts.c_v1_head_controls_20261027 import finalize as f


def rows():
    values = []
    for arm in f.ARMS:
        for task in f.TASKS:
            for seed in f.SEEDS:
                for horizon in f.legacy.WINDOWS:
                    for domain, battery, mae in (("A", "synthetic_a", 1.), ("A", "synthetic_b", 3.), ("B", "synthetic_c", 10.)):
                        shift = {"POOL_NODES": 0., "TOKEN_QUERY": -.5, "POOL_FUNCTION": 1.}[arm]
                        values.append({"arm": arm, "task": task, "seed": seed, "horizon": horizon,
                            "domain": domain, "battery_id": battery, "support": 7,
                            **{m: mae + shift for m in f.METRICS}})
    return values


class HeadFinalizationTests(unittest.TestCase):
    def test_domains_are_equal_weight_and_seeds_are_not_extra_batteries(self):
        units, domains, tasks, seeds, overall = f.aggregate(rows())
        baseline = next(r for r in overall if r["arm"] == "POOL_NODES" and r["horizon"] == "full")
        self.assertEqual(baseline["mae"], 6.)  # ((1+3)/2 + 10)/2, not 14/3.
        unit = next(r for r in units if r["arm"] == "POOL_NODES" and r["horizon"] == "full")
        self.assertEqual(unit["batteries"], 3)
        self.assertEqual(unit["points"], 21)
        self.assertNotIn("battery_id", json.dumps({"units": units, "domains": domains, "overall": overall}))

    def test_seed_risks_are_averaged_before_improvement_direction(self):
        values = rows()
        for row in values:
            if row["arm"] == "TOKEN_QUERY":
                row["mae"] = (0.5 if row["seed"] == 42 else 30.)
        public, private = f.paired(values)
        pair = next(r for r in private if r["candidate"] == "TOKEN_QUERY" and r["battery_id"] == "synthetic_a")
        self.assertEqual(pair["candidate_mae"], 15.25)
        self.assertFalse(pair["improved"])
        summary = next(r for r in public if r["candidate"] == "TOKEN_QUERY" and r["horizon"] == "full")
        self.assertEqual(summary["paired_battery_appearances"], 3)
        self.assertEqual(summary["improved_appearances"], 0)
        self.assertNotIn("battery_id", json.dumps(public))

    def test_missing_seed_is_rejected(self):
        values = [r for r in rows() if not (r["arm"] == "POOL_FUNCTION" and r["seed"] == 3407)]
        with self.assertRaisesRegex(RuntimeError, "BOTH_SEEDS_REQUIRED"):
            f.aggregate(values)

    def test_no_support_is_unknown_risk_not_zero(self):
        values = rows()
        for row in values:
            if row["horizon"] == "500_5000":
                row["support"] = 0
                row.update({m: None for m in f.METRICS})
        *_, overall = f.aggregate(values)
        for row in overall:
            if row["horizon"] == "500_5000":
                self.assertEqual(row["supported_tasks"], 0)
                self.assertIsNone(row["mae"])


if __name__ == "__main__":
    unittest.main()

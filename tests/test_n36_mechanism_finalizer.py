"""Hand-constructed prediction arrays; no real results, model or optimizer."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import finalize_n36_mechanism_attribution as final


def synthetic():
    y = np.zeros((2, 501), dtype=np.float32)
    p = np.ones_like(y)
    p[1] = 0.5
    mask = np.zeros_like(y, dtype=bool)
    mask[:, [100, 101, 149, 150, 199, 299, 499, 500]] = True
    p[0, 149] = 2
    p[0, 150] = 3
    return p, y, mask, np.asarray(["TOY_A", "TOY_B"]), np.asarray(["D1", "D2"])


class FinalizerAcceptance(unittest.TestCase):
    def test_01_independent_units_mask_and_tau_boundary(self):
        p, y, mask, ids, domains = synthetic()
        rows = final.independent_rows(p, y, mask, ids, domains)
        self.assertEqual(rows[0]["valid_points"], 8)
        self.assertAlmostEqual(rows[0]["mae"], (1 * 6 + 2 + 3) / 8 * 0.2)
        self.assertAlmostEqual(rows[0]["rmse"], np.sqrt((1 * 6 + 4 + 9) / 8) * 0.2)
        self.assertAlmostEqual(rows[0]["tau50_mape_percent"], 50)
        self.assertNotEqual(rows[0]["tau50_mape_percent"], 75)
        self.assertAlmostEqual(rows[1]["mape_percent"], 12.5)
        summary = final.independent_summary(rows)
        self.assertAlmostEqual(summary["dataset_macro_mape_percent"], (rows[0]["mape_percent"] + 12.5) / 2)
        self.assertEqual(summary["tau400_valid_battery_count"], 2)
        self.assertEqual(summary["window_500_5000_valid_points"], 2)

    def test_02_support_and_nan_are_not_silent_zero(self):
        p, y, mask, ids, domains = synthetic()
        mask[:, 499] = False
        rows = final.independent_rows(p, y, mask, ids, domains)
        summary = final.independent_summary(rows)
        self.assertTrue(np.isnan(summary["tau400_mape_percent"]))
        self.assertEqual(summary["tau400_valid_battery_count"], 0)
        clean = {k: None if isinstance(v, float) and np.isnan(v) else v for k, v in summary.items()}
        final.assert_summary(summary, clean)
        wrong = dict(clean, battery_count=3)
        with self.assertRaisesRegex(RuntimeError, "SUPPORT_MISMATCH"):
            final.assert_summary(summary, wrong)
        wrong = dict(clean, dataset_macro_mape_percent=summary["dataset_macro_mape_percent"] + 0.001)
        with self.assertRaisesRegex(RuntimeError, "RECOMPUTATION_FAILED"):
            final.assert_summary(summary, wrong)

    def test_03_unsupported_label_nan_and_prefix_mask_guard(self):
        p, y, mask, ids, domains = synthetic()
        y[:, 20] = np.nan
        final.independent_rows(p, y, mask, ids, domains)
        mask[:, 20] = True
        with self.assertRaisesRegex(RuntimeError, "HISTORY_ENTERED"):
            final.independent_rows(p, y, mask, ids, domains)
        mask[:, 20] = False
        y[0, 100] = np.nan
        with self.assertRaisesRegex(RuntimeError, "NONFINITE_SUPPORTED_TARGET"):
            final.independent_rows(p, y, mask, ids, domains)

    def test_04_cohort_fingerprint_is_order_invariant_and_label_sensitive(self):
        _, y, mask, ids, domains = synthetic()
        expected = final.cohort_hash(y, mask, ids, domains)
        self.assertEqual(expected, final.cohort_hash(y[::-1], mask[::-1], ids[::-1], domains[::-1]))
        changed = y.copy()
        changed[0, 101] += 0.1
        self.assertNotEqual(expected, final.cohort_hash(changed, mask, ids, domains))

    def test_05_cross_seed_battery_fraction_counts_batteries_once(self):
        values = {("R0", 42): (10, 10), ("R0", 3407): (10, 10),
                  ("R1", 42): (10, 5), ("R1", 3407): (1, 8),
                  ("R2", 42): (7, 7), ("R2", 3407): (7, 7),
                  ("R3", 42): (9, 6), ("R3", 3407): (3, 6)}
        rows = {}
        for key, pair in values.items():
            rows[key] = [{"dataset": "D1", "battery_id": bid,
                          **{m: float(value) for m in final.PAIRED_METRICS}}
                         for bid, value in zip(("TOY_A", "TOY_B"), pair)]
        public, private = final.paired_battery_summaries(rows)
        aggregate = next(r for r in public if r["candidate"] == "R3" and r["control"] == "R1" and
                         r["domain"] == "ALL_FOUR_INNER_DOMAINS" and r["metric"] == "mape_percent" and
                         r["seed_pairing"] == "mean_two_seeds_same_battery")
        self.assertEqual(aggregate["paired_battery_count"], 2)
        self.assertEqual(aggregate["improved_batteries"], 1)
        self.assertEqual(aggregate["worsened_batteries"], 1)
        self.assertEqual(aggregate["improved_fraction"], 0.5)
        self.assertFalse(any("battery_id" in r for r in public))
        self.assertTrue(all("battery_id" in r for r in private))

    def test_06_counterexample_and_horizon_conflict_retained(self):
        rows = []
        for candidate, control in final.COMPARISONS:
            for domain in ("D1", "D2", "D3", "D4"):
                for seed in final.SEEDS:
                    row = {"phase": "inner", "candidate": candidate, "control": control,
                           "evaluated_domain": domain, "seed": seed, "battery_count": 2,
                           **{f"gain_{m}": 1.0 for m in final.PAIRED_METRICS}}
                    row["gain_tau50_mape_percent"] = -0.1
                    if domain == "D4":
                        row["gain_mape_percent"] = -0.5
                    rows.append(row)
        summary = final.comparison_summary(rows)
        for comparison in summary["comparisons"]:
            self.assertEqual(comparison["positive_domain_count"], 3)
            self.assertEqual(len(comparison["negative_domain_seed_pairs"]), 2)
            self.assertIn(50, comparison["tau_conflicts_with_positive_primary"])
            self.assertAlmostEqual(comparison["metrics"]["mape_percent"]["mean_gain"], 0.625)

    def test_07_common_training_order_prefix(self):
        parent = ROOT / ".cache/n36_mechanism_attribution/test_tmp"
        parent.mkdir(parents=True, exist_ok=True)
        self.assertTrue(parent.resolve().is_relative_to(ROOT.resolve()))
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            root = Path(tmp)
            self.assertTrue(root.resolve().is_relative_to(parent.resolve()))
            units = [{"arm": arm, "seed": 42, "task": {"id": "TOY_TASK"}} for arm in final.ARMS]
            receipts = []
            for arm, epochs in zip(final.ARMS, (3, 2, 4, 3)):
                path = root / arm / "training_order_hashes.csv"
                path.parent.mkdir()
                with path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=("epoch", "source_order_sha256", "sample_count"))
                    writer.writeheader()
                    writer.writerows({"epoch": i, "source_order_sha256": str(i), "sample_count": 2} for i in range(1, epochs + 1))
                receipts.append({"epochs_ran": epochs, "train_count": 2})
            api = SimpleNamespace(private_run=lambda u: root / u["arm"], taskname=lambda t: t["id"])
            evidence = final.verify_training_orders(api, units, receipts)
            self.assertEqual(evidence[0]["common_epochs_checked"], 2)
            path = root / "R1/training_order_hashes.csv"
            path.write_text(path.read_text(encoding="utf-8").replace("1,1,2", "1,DIFFERENT,2"), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "ORDER_PREFIX_MISMATCH"):
                final.verify_training_orders(api, units, receipts)

    def test_08_incomplete_inner_barrier_prevents_prediction_read(self):
        lock = {"source_code_sha256": {"scripts/finalize_n36_mechanism_attribution.py": "TOY_SHA"},
                "debug_optimizer_updates": 0, "units": [{"unit_id": str(i)} for i in range(32)]}
        def blocked(*args):
            raise RuntimeError("MISSING_INNER_RECEIPT")
        api = SimpleNamespace(LOCK=Path("TOY_LOCK"), verify_lock=lambda p: (lock, "TOY_LOCK_SHA"),
                              sha=lambda p: "TOY_SHA", source_barrier=lambda *a: [{}] * 32,
                              checked_receipt=blocked)
        with patch.dict(sys.modules, {"run_n36_mechanism_attribution": api}), patch.object(np, "load") as read:
            with self.assertRaisesRegex(RuntimeError, "MISSING_INNER_RECEIPT"):
                final.finalize()
            read.assert_not_called()

    def test_09_report_diagnostic_missing_tau_is_explicit(self):
        comparison_rows = []
        for candidate, control in final.COMPARISONS:
            for domain in ("D1", "D2", "D3", "D4"):
                for seed in final.SEEDS:
                    comparison_rows.append({"phase": "inner", "candidate": candidate, "control": control,
                                            "evaluated_domain": domain, "seed": seed, "battery_count": 2,
                                            **{f"gain_{m}": 1.0 for m in final.PAIRED_METRICS}})
        comparisons = final.comparison_summary(comparison_rows)
        rows = {(arm, seed): [{"dataset": "D1", "battery_id": bid,
                              **{m: 1.0 for m in final.PAIRED_METRICS}} for bid in ("TOY_A", "TOY_B")]
                for arm in final.ARMS for seed in final.SEEDS}
        improvement, _ = final.paired_battery_summaries(rows)
        counts = {"formal_complete": 32, "formal_failed": 0, "formal_not_started": 0, "debug_optimizer_updates": 0}
        arms = [{"phase": "inner", "arm": arm, "mape_percent": 1, "mae": 0.01, "rmse": 0.02} for arm in final.ARMS]
        summary = {"dataset_macro_mape_percent": 1, "mae": 0.01, "rmse": 0.02, "battery_count": 2,
                   **{f"tau{t}_mape_percent": None for t in final.TAUS},
                   **{f"tau{t}_valid_battery_count": 0 for t in final.TAUS}}
        diagnostic = {"status": "COMPLETE", "results": [{"task": {"outer_fold": "TOY_OUTER", "inner_holdout": "TOY_INNER"},
                         "status": "COMPLETE", "seed": 42, "cohort_count": 2, "diagnosable_count": 2,
                         "undiagnosable_count": 0, "success_fraction": 1, "distance_mean": 0.2, "distance_max": 0.3,
                         "prefix_feature_change_mean_absolute": [0, 0, 0], "original_same_subset": summary,
                         "mismatched_same_subset": summary, "mismatch_minus_original_mape_pp": 0}]}
        text = final.report_text(arms, comparisons, improvement, counts, "TOY_LOCK", diagnostic)
        self.assertIn("τ50=无支持", text)
        self.assertIn("四臂共享风险不意味着风险必然抵消", text)
        missing = final.report_text(arms, comparisons, improvement, counts, "TOY_LOCK")
        self.assertIn("未完成，不记为零变化", missing)

    def test_10_complete_synthetic_matrix_writes_only_aggregate_public_artifacts(self):
        parent = ROOT / ".cache/n36_mechanism_attribution/test_tmp"
        parent.mkdir(parents=True, exist_ok=True)
        self.assertTrue(parent.resolve().is_relative_to(ROOT.resolve()))
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            sandbox = Path(tmp)
            self.assertTrue(sandbox.resolve().is_relative_to(parent.resolve()))
            tasks = [{"outer_fold": f"TOY_OUTER_{i}", "inner_holdout": f"D{i}"} for i in range(4)]
            units, receipts = [], {}
            name = lambda task: f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"
            private = lambda u: sandbox / "private" / u["arm"] / name(u["task"]) / f"seed{u['seed']}"
            def sha(path):
                return hashlib.sha256(Path(path).read_bytes()).hexdigest()
            def jwrite(path, value):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
            for arm in final.ARMS:
                for task in tasks:
                    for seed in final.SEEDS:
                        unit = {"unit_id": f"{arm}_{task['inner_holdout']}_{seed}", "arm": arm, "task": task, "seed": seed}
                        units.append(unit)
                        directory = private(unit)
                        directory.mkdir(parents=True)
                        (directory / "training_order_hashes.csv").write_text(
                            "epoch,source_order_sha256,sample_count\n1,TOY_HASH_1,2\n2,TOY_HASH_2,2\n", encoding="utf-8")
                        for phase in ("source_validation", "inner"):
                            p, y, mask, _, _ = synthetic()
                            p *= (4 - final.ARMS.index(arm)) / 4
                            domain = task["inner_holdout"] if phase == "inner" else "TOY_SOURCE"
                            ids = np.asarray([f"TOY_{domain}_A", f"TOY_{domain}_B"])
                            domains = np.asarray([domain, domain])
                            folder = directory / phase
                            folder.mkdir()
                            np.savez_compressed(folder / "predictions_labels_masks.npz", prediction=p, target=y,
                                                mask=mask, battery_id=ids, dataset=domains)
                            summary = final.independent_summary(final.independent_rows(p, y, mask, ids, domains))
                            receipt_phase = "source" if phase == "source_validation" else "inner"
                            receipts[(unit["unit_id"], receipt_phase)] = {
                                "status": "COMPLETE", "epochs_ran": 2, "train_count": 2, "optimizer_updates": 4,
                                phase: {"overall": summary, "by_domain": {domain: summary}}}
            source_sha = sha(ROOT / "scripts/finalize_n36_mechanism_attribution.py")
            lock = {"units": units, "debug_optimizer_updates": 0,
                    "source_code_sha256": {"scripts/finalize_n36_mechanism_attribution.py": source_sha}}
            api = SimpleNamespace(ROOT=sandbox, LOCK=Path("TOY_LOCK"), PUBLIC=sandbox / "public", PRIVATE=sandbox / "private",
                                  verify_lock=lambda p: (lock, "TOY_LOCK_SHA"), sha=sha, taskname=name, private_run=private,
                                  source_barrier=lambda *a: [receipts[(u["unit_id"], "source")] for u in units],
                                  checked_receipt=lambda u, s, phase: receipts[(u["unit_id"], phase)], jwrite=jwrite)
            with patch.dict(sys.modules, {"run_n36_mechanism_attribution": api}):
                result = final.finalize()
            self.assertEqual(result["counts"]["formal_complete"], 32)
            self.assertEqual(len(result["unit_recomputations"]), 64)
            self.assertEqual(result["correspondence_diagnostic"]["status"], "NOT_PRESENT_NOT_A_NEGATIVE_RESULT")
            for artifact in api.PUBLIC.glob("*"):
                self.assertNotIn("TOY_D0_A", artifact.read_text(encoding="utf-8"))
                self.assertNotIn("TOY_SOURCE_A", artifact.read_text(encoding="utf-8"))
            self.assertTrue((sandbox / "report/n36_mechanism_attribution/RETROSPECTIVE_REPORT.md").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)

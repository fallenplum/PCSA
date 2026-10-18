"""Synthetic saved arrays and receipts; no model, real labels or optimizer."""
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
import finalize_n36_reference_modulation as final


def synthetic():
    target = np.zeros((2, 501), dtype=np.float32)
    prediction = np.ones_like(target)
    prediction[1] = 0.5
    prediction[0, 149] = 2
    prediction[0, 150] = 3
    mask = np.zeros_like(target, dtype=bool)
    mask[:, [100, 101, 149, 150, 199, 299, 499, 500]] = True
    return prediction, target, mask, np.array(["TOY_A", "TOY_B"]), np.array(["D1", "D2"])


def fake_matrix(sandbox):
    tasks = [{"outer_fold": f"TOY_OUT_{i}", "inner_holdout": f"D{i}"} for i in range(4)]
    name = lambda t: f"outer_{t['outer_fold']}__inner_{t['inner_holdout']}"
    private = lambda u: sandbox / "private" / u["arm"] / name(u["task"]) / f"seed{u['seed']}"
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value
    def jwrite(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(clean(value), allow_nan=False), encoding="utf-8", newline="\n")
    units, receipts = [], {}
    for arm in final.ARMS:
        for task in tasks:
            for seed in final.SEEDS:
                u = {"unit_id": f"{arm}_{task['inner_holdout']}_{seed}", "arm": arm, "task": task, "seed": seed}
                units.append(u)
                directory = private(u)
                directory.mkdir(parents=True)
                (directory / "training_order_hashes.csv").write_text(
                    "epoch,source_order_sha256,sample_count\n1,TOY_HASH_1,2\n2,TOY_HASH_2,2\n", encoding="utf-8")
                ledger = {"lock_sha256": "TOY_LOCK_SHA", "attempts": [{"attempt": 1, "status": "COMPLETE",
                    "optimizer_step_attempts": 4, "successful_optimizer_updates": 3, "amp_skipped_steps": 1}]}
                jwrite(directory / "attempt_ledger.json", ledger)
                for phase in ("source_validation", "inner"):
                    prediction, target, mask, _, _ = synthetic()
                    prediction *= (4 - final.ARMS.index(arm)) / 4
                    domain = task["inner_holdout"] if phase == "inner" else "TOY_SOURCE"
                    ids = np.array([f"TOY_{domain}_A", f"TOY_{domain}_B"])
                    domains = np.array([domain, domain])
                    folder = directory / phase
                    folder.mkdir()
                    np.savez_compressed(folder / "predictions_labels_masks.npz", prediction=prediction, target=target,
                                        mask=mask, battery_id=ids, dataset=domains)
                    summary = final.independent_summary(final.independent_rows(prediction, target, mask, ids, domains))
                    receipt = {"status": "COMPLETE", "epochs_ran": 2, "train_count": 2,
                               "optimizer_updates": 3, "optimizer_step_attempts_total": 4,
                               "effective_optimizer_step_attempts": 4, "amp_skipped_steps_effective": 1,
                               "amp_skipped_steps_total": 1, "successful_optimizer_updates_total": 3,
                               "discarded_or_replayed_step_attempts": 0, "attempt_count": 1,
                               "conditional_gradient_path": {"required": [], "nonzero": [], "passed": True},
                               phase: {"overall": summary, "by_domain": {domain: summary}}}
                    receipts[(u["unit_id"], "source" if phase == "source_validation" else "inner")] = receipt
    source_sha = sha(ROOT / "scripts/finalize_n36_reference_modulation.py")
    lock = {"units": units, "debug_optimizer_updates": 0, "synthetic_optimizer_updates": 3,
            "scope": "RETROSPECTIVE_EXISTING_L_REFERENCE_MODULATION_ONLY",
            "source_code_sha256": {"scripts/finalize_n36_reference_modulation.py": source_sha}}
    api = SimpleNamespace(ROOT=sandbox, LOCK=Path("TOY_LOCK"), PRIVATE=sandbox / "private", PUBLIC=sandbox / "public",
                          sha=sha, jwrite=jwrite, taskname=name, private_run=private,
                          verify_lock=lambda p: (lock, "TOY_LOCK_SHA"),
                          source_barrier=lambda *a: [receipts[(u["unit_id"], "source")] for u in units],
                          checked_receipt=lambda u, s, p: receipts[(u["unit_id"], p)])
    return api, lock, receipts


class ReferenceFinalizerAcceptance(unittest.TestCase):
    def sandbox(self):
        parent = ROOT / ".cache/n36_reference_modulation/test_tmp"
        parent.mkdir(parents=True, exist_ok=True)
        self.assertTrue(parent.resolve().is_relative_to(ROOT.resolve()))
        return tempfile.TemporaryDirectory(dir=parent)

    def test_01_original_units_support_and_tau99_plus_tau(self):
        p, y, mask, ids, domains = synthetic()
        rows = final.enrich_rows(p, y, mask, ids, domains)
        self.assertEqual(rows[0]["valid_points"], 8)
        self.assertAlmostEqual(rows[0]["tau50_mape_percent"], 50)
        self.assertNotEqual(rows[0]["tau50_mape_percent"], 75)
        self.assertAlmostEqual(rows[0]["mae"], (6 + 2 + 3) / 8 * 0.2)
        self.assertAlmostEqual(rows[0]["rmse"], np.sqrt((6 + 4 + 9) / 8) * 0.2)
        self.assertAlmostEqual(rows[1]["mape_percent"], 12.5)
        summary = final.independent_summary(rows)
        final.assert_summary(summary, summary)

    def test_02_level_shape_pure_offset_and_shape(self):
        p, y, mask, ids, domains = synthetic()
        p[0] = 0.5
        p[1] = 0
        p[1, 100], p[1, 101] = -1, 1
        rows = final.level_shape_rows(p, y, mask, ids, domains)
        self.assertAlmostEqual(rows[0]["signed_bias_real_soh"], 0.1)
        self.assertAlmostEqual(rows[0]["level_mse"], 0.01)
        self.assertAlmostEqual(rows[0]["shape_mse"], 0)
        self.assertAlmostEqual(rows[1]["level_mse"], 0)
        self.assertAlmostEqual(rows[1]["shape_mse"], 0.01)
        for row in rows:
            self.assertAlmostEqual(row["mse"], row["level_mse"] + row["shape_mse"])

    def test_03_missing_support_nan_and_prefix_mask_guards(self):
        p, y, mask, ids, domains = synthetic()
        y[:, 20] = np.nan
        mask[:, 499] = False
        rows = final.enrich_rows(p, y, mask, ids, domains)
        summary = final.independent_summary(rows)
        self.assertTrue(np.isnan(summary["tau400_mape_percent"]))
        self.assertEqual(summary["tau400_valid_battery_count"], 0)
        mask[:, 20] = True
        with self.assertRaisesRegex(RuntimeError, "HISTORY_ENTERED"):
            final.enrich_rows(p, y, mask, ids, domains)
        mask[:, 20] = False
        y[0, 100] = np.nan
        with self.assertRaisesRegex(RuntimeError, "NONFINITE_SUPPORTED_TARGET"):
            final.enrich_rows(p, y, mask, ids, domains)

    def test_04_seed_biases_squared_before_average(self):
        p, y, mask, ids, domains = synthetic()
        p[:] = 1
        positive = final.level_shape_rows(p, y, mask, ids, domains)[0]
        negative = final.level_shape_rows(-p, y, mask, ids, domains)[0]
        aggregate = final.component_summary([positive, negative])
        self.assertAlmostEqual(aggregate["signed_bias_real_soh"], 0)
        self.assertAlmostEqual(aggregate["abs_bias_real_soh"], 0.2)
        self.assertAlmostEqual(aggregate["level_mse"], 0.04)
        self.assertAlmostEqual(aggregate["rms_bias_real_soh"], 0.2)

    def test_05_cohort_fingerprint_order_invariance_label_sensitivity(self):
        _, y, mask, ids, domains = synthetic()
        h = final.cohort_hash(y, mask, ids, domains)
        self.assertEqual(h, final.cohort_hash(y[::-1], mask[::-1], ids[::-1], domains[::-1]))
        y[0, 101] += 0.1
        self.assertNotEqual(h, final.cohort_hash(y, mask, ids, domains))

    def test_06_paired_seed_average_counts_each_battery_once(self):
        metrics = {}
        for arm in final.ARMS:
            for seed in final.SEEDS:
                values = (10, 10)
                if arm == "D":
                    values = (9, 1) if seed == 42 else (12, 1)
                metrics[(arm, seed)] = [{"dataset": "D1", "battery_id": bid,
                                         **{m: value for m in final.PAIRED_METRICS}}
                                        for bid, value in zip(("TOY_A", "TOY_B"), values)]
        public, private = final.paired_battery_summaries(metrics)
        row = next(r for r in public if r["candidate"] == "D" and r["control"] == "C" and
                   r["seed_pairing"] == "mean_two_seeds_same_battery" and r["domain"] == "ALL_FOUR_INNER_DOMAINS" and r["metric"] == "mape_percent")
        self.assertEqual(row["paired_battery_count"], 2)
        self.assertEqual(row["improved_batteries"], 1)
        self.assertEqual(row["worsened_batteries"], 1)
        self.assertEqual(row["improved_fraction"], 0.5)
        self.assertFalse(any("battery_id" in r for r in public))
        self.assertTrue(all("battery_id" in r for r in private))

    def test_07_domain_counterexample_and_horizon_conflict(self):
        rows = []
        for cand, ctrl in final.COMPARISONS:
            for domain in ("D0", "D1", "D2", "D3"):
                for seed in final.SEEDS:
                    row = {"phase": "inner", "candidate": cand, "control": ctrl, "evaluated_domain": domain,
                           "seed": seed, "battery_count": 2, **{f"gain_{m}": 1.0 for m in final.PAIRED_METRICS}}
                    row["gain_tau50_mape_percent"] = -0.2
                    if domain == "D3":
                        row["gain_mape_percent"] = -0.5
                    rows.append(row)
        result = final.comparison_summary(rows)
        for comp in result["comparisons"]:
            self.assertEqual(comp["positive_domain_count"], 3)
            self.assertEqual(len(comp["negative_domain_seed_pairs"]), 2)
            self.assertIn(50, comp["tau_conflicts_with_positive_primary"])
            self.assertAlmostEqual(comp["metrics"]["mape_percent"]["mean_gain"], 0.625)
            self.assertFalse(comp["automatic_promotion_or_additional_training"])

    def test_08_incomplete_inner_barrier_blocks_prediction_read(self):
        lock = {"source_code_sha256": {"scripts/finalize_n36_reference_modulation.py": "TOY_SHA"},
                "units": [{"unit_id": str(i)} for i in range(32)]}
        def blocked(*args):
            raise RuntimeError("MISSING_INNER_RECEIPT")
        api = SimpleNamespace(LOCK=Path("TOY"), verify_lock=lambda p: (lock, "TOY_LOCK_SHA"), sha=lambda p: "TOY_SHA",
                              source_barrier=lambda *a: [{}] * 32, checked_receipt=blocked)
        with patch.dict(sys.modules, {"run_n36_reference_modulation": api}), patch.object(np, "load") as read:
            with self.assertRaisesRegex(RuntimeError, "MISSING_INNER_RECEIPT"):
                final.finalize()
            read.assert_not_called()

    def test_09_complete_matrix_public_privacy_exact_components_and_accounting(self):
        with self.sandbox() as tmp:
            api, lock, _ = fake_matrix(Path(tmp))
            with patch.dict(sys.modules, {"run_n36_reference_modulation": api}):
                result = final.finalize()
            self.assertEqual(result["counts"]["formal_complete"], 32)
            self.assertEqual(result["counts"]["inner_assessments_complete"], 32)
            self.assertEqual(result["counts"]["actual_optimizer_step_attempts"], 128)
            self.assertEqual(result["counts"]["effective_successful_optimizer_updates"], 96)
            self.assertEqual(result["counts"]["actual_amp_skipped_steps"], 32)
            self.assertEqual(result["counts"]["debug_optimizer_updates"], 0)
            self.assertEqual(result["counts"]["synthetic_optimizer_updates"], 3)
            self.assertEqual(len(result["unit_recomputations"]), 64)
            self.assertEqual(len(result["training_order_prefix_checks"]), 8)
            self.assertFalse(result["automatic_promotion_or_extra_training"])
            for artifact in api.PUBLIC.glob("*"):
                text = artifact.read_text(encoding="utf-8")
                self.assertNotIn("TOY_D0_A", text)
                self.assertNotIn("TOY_SOURCE_A", text)
                self.assertNotIn(str(Path(tmp)), text)
            report = api.ROOT / "report/n36_reference_modulation/RESULTS_REPORT.md"
            self.assertTrue(report.is_file())
            self.assertIn("MSE 份额不作为 MAPE 收益份额", report.read_text(encoding="utf-8"))
            self.assertIn("风险不假定抵消", report.read_text(encoding="utf-8"))

    def test_10_training_order_and_accounting_corruption_stop(self):
        with self.sandbox() as tmp:
            api, lock, receipts = fake_matrix(Path(tmp))
            sources = [receipts[(u["unit_id"], "source")] for u in lock["units"]]
            final.verify_training_orders(api, lock["units"], sources)
            final.execution_accounting(api, lock, "TOY_LOCK_SHA", sources)
            path = api.private_run(lock["units"][0]) / "training_order_hashes.csv"
            original = path.read_text(encoding="utf-8")
            path.write_text(original.replace("TOY_HASH_1", "DIFFERENT"), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "ORDER_PREFIX_MISMATCH"):
                final.verify_training_orders(api, lock["units"], sources)
            sources[0]["optimizer_step_attempts_total"] = 5
            with self.assertRaisesRegex(RuntimeError, "RECEIPT_ATTEMPT_ACCOUNTING_MISMATCH"):
                final.execution_accounting(api, lock, "TOY_LOCK_SHA", sources)


if __name__ == "__main__":
    unittest.main(verbosity=2)

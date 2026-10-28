"""Synthetic contracts only: no actual source/inner arrays or weights opened."""
from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

import numpy as np

from scripts.valid_support_horizon import decision as d
from scripts.valid_support_horizon import readout as r


def archive(task, error):
    domain = task.split("__inner_", 1)[1]
    target = np.zeros((1, 5000), dtype=np.float64)
    mask = np.zeros_like(target, dtype=np.bool_)
    mask[0, [100, 500]] = True
    prediction = np.zeros_like(target)
    prediction[mask] = error / .2
    return dict(prediction=prediction, target_encoded=target, target_mask=mask,
                ids=np.asarray(["synthetic_" + domain]), domains=np.asarray([domain]))


def matrix(errors=None):
    errors = dict(N=.1, A=.105, D=.097, **{"Ridge-S": .12, "Ridge-A": .13, "Ridge-D": .11},
                  C_N=.093, C_D=.092, G=.095, H=.09) if errors is None else errors
    rows = []
    for task in r.TASKS:
        for model in r.MODELS:
            for seed in (r.SEEDS if model in r.SEEDED else (None,)):
                value = errors[model]
                if isinstance(value, dict):
                    value = value[seed]
                rows.extend(r.score_archive(archive(task, value), task=task, model=model, seed=seed,
                                            target_support="V1.1"))
    domains, contexts = r.aggregate_rows(rows)
    return rows, domains, r.overall_rows(contexts)


def receipts(*, epochs=45, best=40):
    return [dict(task=task, arm=arm, seed=seed, status="COMPLETE", epochs_ran=epochs, best_epoch=best)
            for task in r.TASKS for arm in ("N", "A", "D") for seed in r.SEEDS]


def controls(*, degenerate=False):
    return {task: {"H": dict(degenerate=degenerate, reason="synthetic_rank_failure" if degenerate else None,
                            lambda_near=0, lambda_far=1)} for task in r.TASKS}


class ReadoutTests(unittest.TestCase):
    def test_V_certification_is_required_and_support_state_is_respected(self):
        task = r.TASKS[0]
        a = archive(task, .1)
        with self.assertRaisesRegex(RuntimeError, "V1_1_SUPPORT"):
            r.score_archive(a, task=task, model="N", seed=42)
        state = np.ones((1, 5000), dtype=np.uint8)
        state[0, 500] = 3
        rows = r.score_archive(a, state, task=task, model="N", seed=42)
        full = next(row for row in rows if row["population"] == "all" and row["window"] == "full")
        joint = next(row for row in rows if row["population"] == "B_joint" and row["window"] == "full")
        self.assertEqual(full["points"], 1)
        self.assertFalse(joint["in_population"])
        with self.assertRaisesRegex(RuntimeError, "TWO_SEEDS"):
            r.score_archive(a, task=task, model="N", seed=2024, target_support="V1.1")

    def test_two_seed_risks_are_averaged_counts_are_not_doubled(self):
        errors = {model: .05 for model in r.MODELS}
        errors["N"] = {42: -.3, 3407: .1}
        rows, _, overall = matrix(errors)
        full = next(row for row in overall if row["model"] == "N" and row["population"] == "all"
                    and row["window"] == "full" and row["seed"] == "mean" and row["sensitivity"] == "four_domains")
        self.assertAlmostEqual(full["mae"], .2)
        self.assertEqual((full["batteries"], full["points"], full["seed_count"]), (4, 8, 2))
        paired = r.seed_mean_pairs(rows)
        pair = next(row for row in paired if row["candidate"] == "D" and row["reference"] == "N"
                    and row["window"] == "full" and row["population"] == "all")
        self.assertAlmostEqual(pair["mae_delta"], -.15)

    def test_fixed_bootstrap_drops_Tongji_as_prespecified_and_keeps_clusters(self):
        paired = r.seed_mean_pairs(matrix()[0])
        first, second = r.bootstrap_pairs(paired), r.bootstrap_pairs(paired)
        self.assertEqual(first, second)
        record = next(row for row in first if row["candidate"] == "D" and row["reference"] == "N"
                      and row["window"] == "far" and row["population"] == "B_joint"
                      and row["sensitivity"] == "exclude_Tongji")
        self.assertEqual((record["paired_unique_batteries"], record["seed"], record["resamples"]), (3, 3407, 2000))
        self.assertNotIn("Tongji", record["domains"])
        self.assertAlmostEqual(record["mean_delta"], -.003)
        self.assertFalse(record["development_selection_corrected"])
        with self.assertRaisesRegex(RuntimeError, "FIXED_BOOTSTRAP"):
            r.bootstrap_pairs(paired, resamples=1999)

    def test_source_barrier_bytes_and_exact_counts_gate_archive_reading(self):
        private = Path(r.__file__).resolve().parents[2] / ".cache/valid_support_horizon_study_20261028"
        private.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=private) as directory:
            self.assertTrue(Path(directory).resolve().is_relative_to(private.resolve()))
            path = Path(directory) / "seal.json"
            r.write_json(path, dict(status="COMPLETE", source_selection_complete=True, neural_fits=24,
                ridge_reselected_groups=6, ridge_refit_groups=6, control_contexts=4))
            r.validate_source_barrier(path, r.sha(path))
            digest = r.sha(path)
            r.write_json(path, dict(status="COMPLETE", source_selection_complete=True, neural_fits=23))
            with self.assertRaisesRegex(RuntimeError, "BARRIER_BYTES"):
                r.validate_source_barrier(path, digest)
            with self.assertRaisesRegex(RuntimeError, "SOURCE_MATRIX"):
                r.validate_source_barrier(path, r.sha(path))

    def test_sealed_end_to_end_archive_readout_and_idempotent_completion(self):
        private = Path(r.__file__).resolve().parents[2] / ".cache/valid_support_horizon_study_20261028"
        private.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=private) as directory:
            temporary = Path(directory).resolve()
            self.assertTrue(temporary.is_relative_to(private.resolve()))
            barrier = temporary / "seal.json"
            r.write_json(barrier, dict(status="COMPLETE", source_selection_complete=True, neural_fits=24,
                ridge_reselected_groups=6, ridge_refit_groups=6, control_contexts=4))
            specs = []
            for task in r.TASKS:
                for model in r.MODELS:
                    for seed in (r.SEEDS if model in r.SEEDED else (None,)):
                        a = archive(task, .1)
                        a["queries"] = np.full((1, 128), .5)
                        a["prediction"] = r.old.dense_from_queries(a["queries"])
                        a["provenance"] = np.zeros((1, 5000), dtype=np.uint8)
                        a["anchor"] = np.zeros(1)
                        a["query_cycles"] = r.old.c.query_cycles()
                        a["query_indices"] = r.old.c.query_indices()
                        path = temporary / f"prediction_{len(specs)}.npz"
                        np.savez_compressed(path, **a)
                        specs.append(dict(task=task, model=model, seed=seed, path=path,
                                          sha256=r.sha(path), target_support="V1.1"))
            arguments = dict(source_barrier_path=barrier, source_barrier_sha256=r.sha(barrier),
                output_dir=temporary / "public", report_dir=temporary / "report",
                private_dir=temporary / "private", neural_receipts=receipts(), control_selections=controls())
            first = r.run_readout(specs, **arguments)
            self.assertEqual(first["archive_count"], 68)
            self.assertEqual(first["inner_development_readouts"], 1)
            self.assertEqual(first, r.run_readout(specs, **arguments))
            self.assertTrue((temporary / "report/MAIN_RESEARCH_REPORT.md").exists())
            self.assertNotIn("battery_id", (temporary / "public/INNER_BY_DOMAIN_SEED.csv").read_text(encoding="utf-8"))
            with self.assertRaisesRegex(RuntimeError, "PREDICTION_IDENTITIES_CHANGED"):
                changed = [dict(spec) for spec in specs]
                changed[0]["sha256"] = "changed"
                r.run_readout(changed, **arguments)


class DecisionTests(unittest.TestCase):
    def decide(self, errors=None, *, units=None, selections=None):
        _, domains, overall = matrix(errors)
        return d.decide(overall, domains, neural_receipts=receipts() if units is None else units,
                        control_selections=controls() if selections is None else selections,
                        common_support_valid=True)

    def test_A_and_B_simultaneously_choose_B_and_record_both(self):
        result = self.decide()
        self.assertEqual(result["primary_exit"], "B")
        self.assertTrue(result["both_A_and_B_thresholds_met"])
        self.assertTrue(result["B"]["extra_span_value_supported"])

    def test_ordinary_calibration_is_not_relabelled_span_mechanism(self):
        errors = {model: .1 for model in r.MODELS}
        errors.update(D=.097, G=.095, H=.09, C_N=.085, C_D=.086)
        result = self.decide(errors)
        self.assertEqual(result["primary_exit"], "B")
        self.assertTrue(result["ordinary_calibration_sufficient"])
        self.assertFalse(result["B"]["extra_span_value_supported"])
        self.assertIn("普通校准足够", result["interpretation"])

    def test_negative_C_and_last_five_epoch_budget_limit_are_distinct(self):
        errors = {model: .1 for model in r.MODELS}
        errors.update(D=.11, C_N=.095, C_D=.096)
        result = self.decide(errors)
        self.assertEqual(result["primary_exit"], "C")
        units = receipts(epochs=80, best=75)
        self.assertEqual(self.decide(errors, units=units)["primary_exit"], "C")
        units[0]["best_epoch"] = 76
        self.assertEqual(self.decide(errors, units=units)["primary_exit"], "UNRESOLVED_BUDGET_LIMITED")

    def test_A_arm_budget_limit_does_not_invalidate_N_D_question(self):
        errors = {model: .1 for model in r.MODELS}
        errors.update(D=.11, C_N=.095, C_D=.096)
        units = receipts()
        unit = next(unit for unit in units if unit["arm"] == "A")
        unit.update(epochs_ran=80, best_epoch=80)
        result = self.decide(errors, units=units)
        self.assertEqual(result["primary_exit"], "C")
        self.assertEqual(len(result["all_budget_limited_units"]), 1)
        self.assertEqual(result["N_D_budget_limited_units"], [])

    def test_H_degeneracy_limits_only_affected_question(self):
        errors = {model: .1 for model in r.MODELS}
        errors.update(D=.11, C_N=.095, C_D=.096)
        result = self.decide(errors, selections=controls(degenerate=True))
        self.assertEqual(result["primary_exit"], "UNRESOLVED_H_SOURCE_SUPPORT")
        self.assertNotEqual(result["primary_exit"], "C")

    def test_missing_neural_configuration_cannot_issue_complete_exit(self):
        result = self.decide(units=receipts()[:-1])
        self.assertEqual(result["status"], "PARTIAL")
        self.assertEqual(result["primary_exit"], "UNRESOLVED_INCOMPLETE")

    def test_A_exact_threshold_and_symmetric_calibration_penalty(self):
        errors = {model: .1 for model in r.MODELS}
        errors.update(D=.098, C_N=.095, C_D=.096)
        result = self.decide(errors)
        self.assertEqual(result["primary_exit"], "A")
        self.assertAlmostEqual(result["A"]["full_relative_gain"], .02)
        self.assertIsNone(result["calibration_effects"]["fraction_of_D_penalty_removed_by_symmetric_calibration"])

    def test_actual_training_receipt_epoch_spelling_and_budget_consistency(self):
        units = receipts(epochs=80, best=76)
        for unit in units:
            unit["completed_epochs"] = unit.pop("epochs_ran")
            unit["budget_limited"] = True
        result = self.decide(units=units)
        self.assertEqual(result["primary_exit"], "UNRESOLVED_BUDGET_LIMITED")
        units[0]["budget_limited"] = False
        with self.assertRaisesRegex(ValueError, "BUDGET_LIMITED_FLAG"):
            self.decide(units=units)


if __name__ == "__main__":
    unittest.main()

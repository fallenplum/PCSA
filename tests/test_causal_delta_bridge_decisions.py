"""Synthetic resource gates; no predictor, arrays, files or optimizer steps."""
import copy
import unittest

from scripts.causal_delta_bridge.decisions import (
    ARMS, P2_EVIDENCE_KEYS, RIDGES, TASKS, WINDOWS, decide_p1, p2_entry_decision,
)


def summary(task, *, mape=10., mae=.1, rmse=.12, near=None, far=None):
    domain = task.split("__inner_")[1]
    result = {}
    for window in WINDOWS:
        value = near if window == "near" and near is not None else far if window == "far" and far is not None else mae
        fields = dict(mape=mape, mae=value, rmse=rmse)
        result[window] = dict(batteries=2, points=10, domains=1, unsupported_batteries=0,
                              by_domain={domain: dict(batteries=2, points=10, **fields)}, **fields)
    return result


def neural(stage="p1a", *, d_mape=9., d_mae=.1, d_near=None, d_far=None):
    seeds = (42, 3407) if stage == "p1a" else (42, 3407, 2024)
    return [dict(task=t, seed=s, arm=a, numerical_valid=True, data_valid=True,
                 summary=summary(t, mape=d_mape if a == "D" else 10.,
                                 mae=d_mae if a == "D" else .1,
                                 near=d_near if a == "D" else None,
                                 far=d_far if a == "D" else None))
            for t in TASKS for s in seeds for a in ARMS]


def ridges(*, mape=11., mae=.11):
    return [dict(task=t, variant=a, summary=summary(t, mape=mape, mae=mae))
            for t in TASKS for a in RIDGES]


def change_metric(record, window, metric, value):
    record["summary"][window][metric] = value
    next(iter(record["summary"][window]["by_domain"].values()))[metric] = value


def unsupported(record, window):
    domain = record["task"].split("__inner_")[1]
    fields = dict(mape=None, mae=None, rmse=None)
    record["summary"][window] = dict(batteries=0, points=0, domains=0, unsupported_batteries=2,
                                     by_domain={domain: dict(batteries=0, points=0, **fields)}, **fields)


class P1DecisionTests(unittest.TestCase):
    def test_p1a_inclusive_risk_limits_and_strict_positive_gain(self):
        values = neural(d_mape=9.99, d_mae=.102, d_near=.11, d_far=.11)
        result = decide_p1(values, ridges())
        self.assertTrue(result["extension_allowed"])
        self.assertEqual(result["additional_neural_fits"], 12)
        self.assertFalse(result["p1_delta_go"])
        self.assertFalse(result["p2_entry"]["all_four_conditions_met"])
        for row in values:
            if row["arm"] == "D":
                change_metric(row, "full", "mape", 10.)
        no_gain = decide_p1(values, ridges())
        self.assertFalse(no_gain["extension_allowed"])
        self.assertIn("positive_full_MAPE_gain_D_vs_N", no_gain["failed_checks"])

    def test_above_limits_or_explicit_invalidity_veto_expansion(self):
        for kwargs in (dict(d_mae=.1020001), dict(d_near=.110001), dict(d_far=.110001)):
            with self.subTest(kwargs=kwargs):
                self.assertFalse(decide_p1(neural(**kwargs), ridges())["extension_allowed"])
        values = neural()
        values[0]["numerical_valid"] = False
        result = decide_p1(values, ridges())
        self.assertFalse(result["extension_allowed"])
        self.assertFalse(result["checks"]["data_and_numerical_validity"])

    def test_p1a_seed_conflict_allowed_but_p1b_requires_all_three(self):
        values = neural()
        for row in values:
            if row["arm"] == "D":
                change_metric(row, "full", "mape", 11. if row["seed"] == 42 else 8.)
        self.assertTrue(decide_p1(values, ridges())["extension_allowed"])
        values = neural("p1b")
        for row in values:
            if row["arm"] == "D":
                change_metric(row, "full", "mape", 11. if row["seed"] == 42 else 8.)
        result = decide_p1(values, ridges(), stage="p1b")
        self.assertFalse(result["p1_delta_go"])
        self.assertFalse(result["checks"]["all_three_seeds_D_better_than_N"])

    def test_p1b_exact_relative_threshold_and_five_percent_risk_boundary(self):
        values = neural("p1b", d_mape=9.8, d_near=.105, d_far=.105)
        result = decide_p1(values, ridges(), stage="p1b")
        self.assertTrue(result["p1_delta_go"])
        self.assertEqual(result["comparisons"]["D_vs_N"]["full"]["MAPE_relative_gain"], .02)
        self.assertFalse(result["extension_allowed"])
        self.assertEqual(result["additional_neural_fits"], 0)
        # Independent equality case for the one-percent D-vs-A threshold.
        values = neural("p1b", d_mape=9.9)
        for row in values:
            if row["arm"] == "N":
                change_metric(row, "full", "mape", 20.)
        result = decide_p1(values, ridges(), stage="p1b")
        self.assertTrue(result["p1_delta_go"])
        self.assertEqual(result["comparisons"]["D_vs_A"]["full"]["MAPE_relative_gain"], .01)

    def test_p1b_must_improve_three_of_four_domains_not_only_mean(self):
        values = neural("p1b")
        for row in values:
            if row["arm"] == "D":
                change_metric(row, "full", "mape", 10.1 if row["task"] in TASKS[:2] else 8.)
        result = decide_p1(values, ridges(), stage="p1b")
        self.assertGreater(result["comparisons"]["D_vs_N"]["full"]["MAPE_relative_gain"], .02)
        self.assertFalse(result["checks"]["at_least_three_domains_D_better_than_N"])
        self.assertFalse(result["p1_delta_go"])
        self.assertEqual(set(result["leave_one_inner_domain_out"]), {t.split("__inner_")[1] for t in TASKS})

    def test_unsupported_whole_risk_group_is_na_not_pass(self):
        values, controls = neural(), ridges()
        for row in [*values, *controls]:
            unsupported(row, "far")
        result = decide_p1(values, controls)
        self.assertIsNone(result["overall"]["D"]["far"]["mae"])
        self.assertFalse(result["extension_allowed"])
        self.assertIn("far_MAE_guard_D_vs_N", result["failed_checks"])

    def test_partial_window_support_uses_common_available_domains(self):
        values, controls = neural(), ridges()
        for row in [*values, *controls]:
            if row["task"] == TASKS[0]:
                unsupported(row, "near")
        result = decide_p1(values, controls)
        self.assertEqual(result["overall"]["D"]["near"]["supported_domains"], 3)
        self.assertTrue(result["extension_allowed"])

    def test_missing_duplicate_wrong_seed_domain_and_support_fail_closed(self):
        values = neural()
        for mutated in (values[:-1], values + [copy.deepcopy(values[0])]):
            with self.assertRaises(ValueError):
                decide_p1(mutated, ridges())
        changed = copy.deepcopy(values)
        changed[0]["seed"] = 2024
        with self.assertRaises(ValueError):
            decide_p1(changed, ridges())
        changed = copy.deepcopy(values)
        changed[0]["summary"]["near"]["by_domain"] = {"wrong": next(iter(changed[0]["summary"]["near"]["by_domain"].values()))}
        with self.assertRaises(ValueError):
            decide_p1(changed, ridges())
        changed = copy.deepcopy(values)
        changed[0]["summary"]["near"]["points"] = 11
        next(iter(changed[0]["summary"]["near"]["by_domain"].values()))["points"] = 11
        with self.assertRaisesRegex(ValueError, "SUPPORT_CHANGED"):
            decide_p1(changed, ridges())

    def test_equal_domains_not_battery_pooled_and_seed_not_sample_count(self):
        values, controls = neural(), ridges()
        for row in [*values, *controls]:
            for window in WINDOWS:
                if row["task"] == TASKS[0]:
                    row["summary"][window]["batteries"] = 1000
                    row["summary"][window]["points"] = 1000
                    by = next(iter(row["summary"][window]["by_domain"].values()))
                    by["batteries"] = by["points"] = 1000
            if row.get("arm") == "D":
                change_metric(row, "full", "mape", 8. if row["task"] == TASKS[0] else 10.)
        result = decide_p1(values, controls)
        self.assertEqual(result["overall"]["D"]["full"]["mape"], 9.5)
        self.assertTrue(result["seed_is_not_independent_battery"])

    def test_strong_ridge_and_tradeoff_do_not_revoke_delta_go(self):
        result = decide_p1(neural("p1b"), ridges(mape=8., mae=.08), stage="p1b")
        self.assertTrue(result["p1_delta_go"])
        self.assertEqual(result["ridge"]["neural_advantage_label"], "neural_advantage_not_established")
        result = decide_p1(neural("p1b"), ridges(mape=10., mae=.09), stage="p1b")
        self.assertTrue(result["p1_delta_go"])
        self.assertEqual(result["ridge"]["neural_advantage_label"], "metric_tradeoff")
        result = decide_p1(neural("p1b"), ridges(mape=10., mae=.1), stage="p1b")
        self.assertEqual(result["ridge"]["neural_advantage_label"], "neural_candidate_competitive")
        self.assertEqual(result["ridge"]["strongest_variant"], "S")

    def test_ridge_identity_completeness_and_no_neural_seed_duplication(self):
        result = decide_p1(neural(), [])
        self.assertTrue(result["extension_allowed"])
        self.assertEqual(result["ridge"]["neural_advantage_label"], "not_assessed")
        with self.assertRaisesRegex(ValueError, "RIDGE"):
            decide_p1(neural("p1b"), [], stage="p1b")
        with self.assertRaisesRegex(ValueError, "RIDGE"):
            decide_p1(neural(), ridges()[:-1])
        values = ridges()
        values[0]["seed"] = 42
        with self.assertRaisesRegex(ValueError, "SEED"):
            decide_p1(neural(), values)

    def test_p2_requires_three_external_evidence_records_and_never_launches(self):
        result = decide_p1(neural("p1b"), ridges(), stage="p1b")
        entry = result["p2_entry"]
        self.assertTrue(entry["conditions"]["stable_legal_prefix_delta_increment"]["met"])
        self.assertFalse(entry["all_four_conditions_met"])
        self.assertEqual(set(entry["missing_conditions"]), set(P2_EVIDENCE_KEYS))
        evidence = {k: {"met": True, "evidence": ["synthetic_registered_evidence"]} for k in P2_EVIDENCE_KEYS}
        complete = p2_entry_decision(result, evidence=evidence)
        self.assertTrue(complete["all_four_conditions_met"])
        self.assertFalse(complete["training_authorized_by_this_inventory"])
        self.assertFalse(complete["automatic_P2_training"])
        evidence[P2_EVIDENCE_KEYS[0]]["evidence"] = []
        self.assertFalse(p2_entry_decision(result, evidence=evidence)["all_four_conditions_met"])
        with self.assertRaises(ValueError):
            p2_entry_decision(result, evidence={P2_EVIDENCE_KEYS[0]: True})


if __name__ == "__main__":
    unittest.main()

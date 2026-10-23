"""Pure synthetic scalar tests; no labels, arrays, models, or optimizer use."""
from copy import deepcopy
from itertools import product

import pytest

from scripts.hcr_v1.analysis import ARMS, FOLDS, SEEDS, analyze, bootstrap_intervals


def fixture_units(*, factors=None, near=.01, cohorts=None, values=None):
    factors = factors or {"A00": 1., "A10": .96, "A01": .99, "A11": .92, "A_native_anchor": 1.}
    cohorts = cohorts or {fold: [("a", "D1"), ("b", "D2")] for fold in FOLDS}
    values = values or {"a": 100., "b": 100.}
    folds = {fold: {"source_domains": ["D1", "D2"],
                   "validation_cells": [{"battery_id": uid, "domain": domain} for uid, domain in cohorts[fold]]}
             for fold in FOLDS}
    units = []
    for arm, fold, seed in product(ARMS, FOLDS, SEEDS):
        factor = factors.get((arm, fold, seed), factors.get(arm, 1.))
        cells = [{"battery_id": uid, "domain": domain, "support": 1000, "near_support": 100,
                  "mape": values[uid] * factor, "mae": values[uid] * factor / 1000,
                  "rmse": values[uid] * factor / 500, "bias": -.01 * factor,
                  "centered_rmse": .02 * factor, "near_mae": near}
                 for uid, domain in cohorts[fold]]
        units.append({"arm": arm, "fold": fold, "seed": seed, "stable": True,
                      "evaluation_identity": {"ordered_ids": fold, "mask": "synthetic_fixed_mask"},
                      "cells": cells})
    return units, folds


def test_complete_matrix_both_engineering_gates_and_private_ids_separated():
    units, folds = fixture_units()
    public, private = analyze(units, folds)
    assert public["decision"] == "CANDIDATE_A11"
    assert public["comparisons"]["H1_feedback"]["passed"]
    assert public["comparisons"]["H2_loss_dynamic"]["passed"]
    assert len(public["unit_summaries"]) == 20
    assert public["unique_physical_validation_batteries"] == 2
    assert public["fold_seed_battery_appearances_per_arm"] == 8
    assert len(private) == 5 * 4 * 2
    assert all("battery_id" in row for row in private)
    assert "battery_id" not in str(public)
    assert not public["bootstrap_computed_by_analyze"]


def test_unique_battery_main_avoids_duplicate_fold_weight_and_averages_seed_first():
    cohorts = {FOLDS[0]: [("a", "D1"), ("b", "D1"), ("c", "D2")],
               FOLDS[1]: [("a", "D1"), ("c", "D2")]}
    units, folds = fixture_units(cohorts=cohorts, values={"a": 0., "b": 10., "c": 100.})
    public, _ = analyze(units, folds)
    main = next(r for r in public["main_unique_battery_summaries"] if r["arm"] == "A00")
    assert main["metrics"]["mape"] == 52.5
    assert main["possible_batteries"] == 3
    assert public["fold_seed_battery_appearances_per_arm"] == 10
    assert len(public["leave_one_source_domain_influence"]) == 10


def test_gate_uses_mean_task_relative_improvements_not_ratio_of_means():
    units, folds = fixture_units()
    for unit in units:
        base = 100. if unit["fold"] == FOLDS[0] else 1000.
        ratio = .96 if unit["fold"] == FOLDS[0] else 1.
        for cell in unit["cells"]:
            cell["mape"] = base * (ratio if unit["arm"] == "A10" else 1.)
    public, _ = analyze(units, folds)
    gate = public["comparisons"]["H1_feedback"]
    assert gate["mean_task_relative_mape_improvement"] == .02
    assert gate["checks"]["mean_relative_improvement_at_least_2pct"]
    assert not gate["checks"]["at_least_three_of_four_tasks_improve"]
    assert not gate["passed"]


def test_exact_two_percent_threshold_has_no_near_threshold_epsilon():
    units, folds = fixture_units(factors={"A00": 1., "A10": .98, "A11": .98,
                                          "A01": 1., "A_native_anchor": 1.})
    public, _ = analyze(units, folds)
    assert public["comparisons"]["H1_feedback"]["passed"]
    assert public["decision"] == "CANDIDATE_A10"


@pytest.mark.parametrize("factor,expected", [(.985001, "STOP_HCR_V1"),
                                             (.985, "INCONCLUSIVE"),
                                             (.981, "INCONCLUSIVE"),
                                             (.98, "CANDIDATE_A10")])
def test_registered_near_threshold_band_labels_only_and_does_not_change_pass(factor, expected):
    units, folds = fixture_units(factors={"A00": 1., "A10": factor, "A11": factor,
                                          "A01": 1., "A_native_anchor": 1.})
    public, _ = analyze(units, folds)
    gate = public["comparisons"]["H1_feedback"]
    assert public["decision"] == expected
    assert gate["near_threshold_label_applies"] == (expected == "INCONCLUSIVE")
    assert gate["passed"] == (expected == "CANDIDATE_A10")
    if gate["near_threshold_label_applies"]:
        assert not gate["checks"]["mean_relative_improvement_at_least_2pct"]
        assert gate["other_gates_passed_excluding_mean_relative_threshold"]
        assert gate["classification"] == "INCONCLUSIVE"
        assert gate["inconclusive_reasons"] == [
            "REGISTERED_1P5_TO_2P0_PCT_BAND_WITH_ALL_OTHER_GATES_PASSED"]


def test_near_band_requires_every_other_gate_and_is_not_a_generic_auxiliary_band():
    units, folds = fixture_units(factors={"A00": 1., "A10": .985, "A11": .985,
                                          "A01": 1., "A_native_anchor": 1.})
    for unit in units:
        if unit["arm"] == "A10":
            unit["stable"] = False
    public, _ = analyze(units, folds)
    assert public["decision"] == "STOP_HCR_V1"
    assert not public["comparisons"]["H1_feedback"]["near_threshold_label_applies"]
    units, folds = fixture_units(factors={"A00": 1., "A10": 1., "A11": 1.,
                                          "A01": .985, "A_native_anchor": 1.})
    public, _ = analyze(units, folds)
    assert public["decision"] == "STOP_HCR_V1"
    assert not public["comparisons"]["loss_static"]["near_threshold_label_applies"]


def test_one_primary_pass_is_preserved_but_other_near_band_keeps_overall_inconclusive():
    units, folds = fixture_units(factors={"A00": 1., "A10": .96, "A11": .94464,
                                          "A01": 1., "A_native_anchor": 1.})
    public, _ = analyze(units, folds)
    assert public["comparisons"]["H1_feedback"]["passed"]
    assert public["comparisons"]["H2_loss_dynamic"]["near_threshold_label_applies"]
    assert not public["comparisons"]["H2_loss_dynamic"]["passed"]
    assert public["decision"] == "INCONCLUSIVE"
    assert public["decision_sources"]["H1_classification"] == "PASS"


def test_opposed_seed_directions_are_inconclusive_without_new_epsilon():
    factors = {arm: 1. for arm in ARMS}
    for fold, seed in product(FOLDS, SEEDS):
        for arm in ("A10", "A11"):
            factors[(arm, fold, seed)] = .95 if seed == 42 else 1.01
    units, folds = fixture_units(factors=factors)
    public, _ = analyze(units, folds)
    assert public["comparisons"]["H1_feedback"]["seed_directions_opposed"]
    assert public["decision"] == "INCONCLUSIVE"


def test_near_safety_requires_harm_over_both_relative_and_absolute_limits():
    units, folds = fixture_units(factors={"A00": 1., "A10": .96, "A11": .96,
                                          "A01": 1., "A_native_anchor": 1.})
    for unit in units:
        if unit["arm"] == "A10":
            for cell in unit["cells"]:
                cell["near_mae"] = .011
    public, _ = analyze(units, folds)
    assert not public["comparisons"]["H1_feedback"]["near_safety_failed"]
    for unit in units:
        if unit["arm"] == "A10":
            for cell in unit["cells"]:
                cell["near_mae"] = .013
    public, _ = analyze(units, folds)
    assert public["comparisons"]["H1_feedback"]["near_safety_failed"]
    assert all(row["near_safety_failed"] for row in public["comparisons"]["H1_feedback"]["tasks"])


def test_fold_risk_flag_cannot_be_hidden_by_other_fold_gains():
    factors = {arm: 1. for arm in ARMS}
    factors[("A10", FOLDS[0], 42)] = 1.11
    factors[("A10", FOLDS[0], 2024)] = .995
    for seed in SEEDS:
        factors[("A10", FOLDS[1], seed)] = .8
    units, folds = fixture_units(factors=factors)
    public, _ = analyze(units, folds)
    gate = public["comparisons"]["H1_feedback"]
    assert gate["checks"]["mean_relative_improvement_at_least_2pct"]
    assert gate["checks"]["at_least_three_of_four_tasks_improve"]
    assert gate["checks"]["both_seed_means_strictly_positive"]
    assert not gate["checks"]["no_fold_mean_relative_harm_over_5pct"]
    assert not gate["passed"]


def test_bridge_degradation_alert_pauses_even_when_two_core_gates_pass():
    units, folds = fixture_units(factors={"A00": 1.2, "A10": 1.15, "A01": 1.2,
                                          "A11": 1.1, "A_native_anchor": 1.})
    public, _ = analyze(units, folds)
    assert public["comparisons"]["H1_feedback"]["passed"]
    assert public["comparisons"]["H2_loss_dynamic"]["passed"]
    assert public["bridge_warning"]["triggered"]
    assert public["decision"] == "PAUSE_QUERY_RECONSTRUCTION_ALERT"


@pytest.mark.parametrize("mutation,reason", [
    ("signature", "IDENTITY"), ("support", "SUPPORT"), ("duplicate", "DUPLICATE"),
    ("missing", "20_UNIT"), ("nan", "NONFINITE"), ("cohort", "COHORT"),
])
def test_identity_support_and_finite_contract_fail_closed(mutation, reason):
    units, folds = fixture_units()
    if mutation == "signature":
        units[1]["evaluation_identity"]["mask"] = "different_mask_same_count"
    elif mutation == "support":
        units[1]["cells"][0]["support"] += 1
    elif mutation == "duplicate":
        units.append(deepcopy(units[0]))
    elif mutation == "missing":
        units.pop()
    elif mutation == "nan":
        units[0]["cells"][0]["mape"] = float("nan")
    else:
        units[0]["cells"].pop()
    with pytest.raises(ValueError, match=reason):
        analyze(units, folds)


def test_missing_near_evidence_remains_none_and_inconclusive():
    units, folds = fixture_units(factors={arm: 1. for arm in ARMS})
    for unit in units:
        for cell in unit["cells"]:
            cell["near_support"] = 0
            cell["near_mae"] = None
    public, _ = analyze(units, folds)
    assert public["decision"] == "INCONCLUSIVE"
    assert public["comparisons"]["H1_feedback"]["near_four_task_mean_baseline_mae"] is None


def test_zero_full_support_does_not_become_zero_error_or_a_pass():
    units, folds = fixture_units()
    for unit in units:
        for cell in unit["cells"]:
            cell["support"] = cell["near_support"] = 0
            for metric in ("mape", "mae", "rmse", "bias", "centered_rmse", "near_mae"):
                cell[metric] = None
    public, _ = analyze(units, folds)
    assert public["decision"] == "INCONCLUSIVE"
    assert all(row["metrics"]["mape"] is None for row in public["unit_summaries"])
    assert bootstrap_intervals(units, folds)["status"] == "INSUFFICIENT_SUPPORT"


def test_stability_flag_blocks_the_relevant_gate_and_null_result_stops():
    units, folds = fixture_units(factors={arm: 1. for arm in ARMS})
    public, _ = analyze(units, folds)
    assert public["decision"] == "STOP_HCR_V1"
    units, folds = fixture_units()
    units[4]["stable"] = False
    public, _ = analyze(units, folds)
    assert not public["comparisons"]["H1_feedback"]["checks"]["numerically_stable"]


def test_paired_battery_fraction_is_distinct_from_equal_domain_macro_fraction():
    cohorts = {fold: [("a", "D1"), ("b", "D1"), ("c", "D2")] for fold in FOLDS}
    units, folds = fixture_units(cohorts=cohorts, values={"a": 100., "b": 100., "c": 100.})
    for unit in units:
        if unit["arm"] == "A10":
            for cell in unit["cells"]:
                cell["mape"] = 99. if cell["domain"] == "D1" else 101.
    public, _ = analyze(units, folds)
    paired = public["comparisons"]["H1_feedback"]["unique_battery_main_pair"]
    assert paired["mape_battery_improved_fraction"] == 2 / 3
    assert paired["mape_domain_macro_improved_fraction"] == .5


def test_bootstrap_samples_unique_battery_clusters_and_is_deterministic_descriptive_only():
    units, folds = fixture_units()
    first = bootstrap_intervals(units, folds)
    second = bootstrap_intervals(units, folds)
    assert first == second
    assert first["replicates"] == 2000 and first["seed"] == 20261023
    assert first["unique_supported_batteries"] == 2
    assert not first["used_for_gate"]
    interval = next(row for row in first["intervals"] if row["comparison"] == "H1_feedback"
                    and row["metric"] == "mape" and row["statistic"] == "relative_improvement")
    assert interval["valid_replicates"] == 2000
    assert interval["lower_95"] == interval["upper_95"] == .04


def test_bootstrap_carries_duplicate_fold_seed_predictions_as_one_battery_cluster():
    cohorts = {fold: [("a", "D1"), ("b", "D1")] for fold in FOLDS}
    units, folds = fixture_units(cohorts=cohorts)
    for unit in units:
        if unit["arm"] == "A10":
            for cell in unit["cells"]:
                cell["mape"] = 90. if cell["battery_id"] == "a" else 110.
    result = bootstrap_intervals(units, folds)
    interval = next(row for row in result["intervals"] if row["comparison"] == "H1_feedback"
                    and row["metric"] == "mape" and row["statistic"] == "relative_improvement")
    # Sampling two independent physical clusters produces AA/AB/BA/BB, with
    # gains +.1/0/0/-.1. Treating eight fold/seed appearances independently
    # would narrow this interval and violate the registered sampling unit.
    assert interval["lower_95"] == -.1
    assert interval["upper_95"] == .1
    assert result["unique_supported_batteries"] == 2

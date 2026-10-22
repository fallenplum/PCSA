"""Artificial score rows only: no arrays, predictions, fits, or optimizers."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest


PATH = Path(__file__).resolve().parents[1] / "scripts/autonomous_research_20261020/reference_transfer_analysis.py"
SPEC = importlib.util.spec_from_file_location("reference_transfer_analysis_tested", PATH)
a = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(a)


def fixture(value=None, count=None):
    folds, records = [], []
    base = {"H": .12, "H_STRONG": .11, "HM": .1, "HMR": .09, "RIDGE": .115}
    for ti, task in enumerate(a.TASKS):
        for di in range(10):
            if di in (2 * ti, 2 * ti + 1):
                continue
            fid, domain = f"F{len(folds)+1:03d}", f"D{di}"
            n = count(ti, di) if count else 2
            ids = [f"{task}_{domain}_cell{i}" for i in range(n)]
            folds.append({"fold_id": fid, "task": task, "held_domain": domain,
                          "role_counts": {"held": n}})
            for group in a.GROUPS:
                for seed in ((None,) if group == "RIDGE" else a.SEEDS):
                    cells = []
                    for ci, uid in enumerate(ids):
                        full = value(group, seed, ti, di, ci, "full") if value else base[group]
                        for h, (start, stop) in a.WINDOWS.items():
                            v = value(group, seed, ti, di, ci, h) if value else base[group]
                            cells.append({"battery_id": uid, "domain": domain, "horizon": h,
                                          "support": stop - start, "mae": v, "rmse": v,
                                          "mape": 100 * v, "bias": v, "mse": v * v,
                                          "level_mse": full * full,
                                          "residual_mse": (v - full) ** 2,
                                          "cross_term": 2 * full * (v - full),
                                          "negative_prediction_fraction": 0.})
                    records.append({"fold_id": fid, "task": task, "held_domain": domain,
                                    "group": group, "seed": seed, "cells": cells})
    return records, folds


def test_complete_matrix_pass_and_ridge_not_duplicated_as_seeds():
    records, folds = fixture()
    result = a.analyze(records, folds)
    assert result["gate"]["decision"] == "PASS_STATIC_REFERENCE_TRANSFER"
    assert all(result["gate"]["checks"].values())
    assert result["support"]["total_records"] == 288
    assert result["support"]["neural_records"] == 256
    assert result["support"]["selected_ridge_records"] == 32
    assert result["support"]["source_model_fit_budget"] == 416
    assert set(result["by_seed"]["RIDGE"]) == {"NONE"}
    for group in a.GROUPS:
        full = result["overall"][group]["full"]
        assert full["cohort_battery_occurrences"] == 64
        assert full["record_risks_expected"] == (32 if group == "RIDGE" else 64)
    pair = result["comparisons"]["HMR_vs_RIDGE"]
    assert pair["by_seed"]["42"]["full"]["control_seed"] is None
    assert pair["overall"]["full"]["relative_mae_gain"] == pytest.approx((.115 - .09) / .115)
    assert set(result["comparisons"]) == {"HMR_vs_HM", "HM_vs_H", "HMR_vs_H", "HMR_vs_H_STRONG", "HMR_vs_RIDGE"}
    assert set(result["overall"]["HMR"]) == set(a.WINDOWS)
    assert result["support"]["pointwise_mask_identity_verified_by_this_module"] is False


def test_equal_cells_then_fold_then_task_and_distinct_domain_weighting():
    def value(g, seed, ti, di, ci, h):
        return .02 * (ti + 1) + .001 * di + .0001 * ci
    records, folds = fixture(value, count=lambda ti, di: 1 if ti == 0 else 3)
    result = a.analyze(records, folds)
    task_expected = []
    for ti, task in enumerate(a.TASKS):
        domains = [d for d in range(10) if d not in (2 * ti, 2 * ti + 1)]
        cell_mean_offset = 0. if ti == 0 else .0001
        expected = .02 * (ti + 1) + .001 * sum(domains) / 8 + cell_mean_offset
        task_expected.append(expected)
        assert result["by_task"][task]["H"]["full"]["mae"] == pytest.approx(expected)
    assert result["overall"]["H"]["full"]["mae"] == pytest.approx(sum(task_expected) / 4)
    # D0 occurs in tasks1/2/3: their repeated domain risks are averaged, not
    # weighted as additional domains or by their battery/point counts.
    assert result["by_domain"]["D0"]["H"]["full"]["mae"] == pytest.approx((.04 + .06 + .08) / 3 + .0001)


def test_seed_mean_risks_before_improvement_indicator_not_prediction_ensemble():
    def value(g, seed, ti, di, ci, h):
        if g == "HMR":
            return .04 if seed == 42 else .14
        return .1 if g == "HM" else .2
    records, folds = fixture(value)
    result = a.analyze(records, folds)
    full = result["comparisons"]["HMR_vs_HM"]["overall"]["full"]
    assert full["candidate_mae"] == pytest.approx(.09)
    assert full["paired_seed_mean"]["fraction_task_fold_equal"] == 1.
    assert full["paired_seed_mean"]["improved_battery_occurrences"] == 64
    assert result["gate"]["checks"]["both_seed_overall_full_MAE_gain_positive_vs_HM"] is False
    assert result["gate"]["decision"] == "STOP_STATIC_REFERENCE_TRANSFER"


def test_exact_relative_gain_and_near_harm_gate_boundaries():
    def values(candidate=97., near=105.):
        def value(g, seed, ti, di, ci, h):
            if g == "HM":
                return 100.
            if g == "HMR":
                return near if h == "near_100_150" else candidate
            return 110.
        return value
    records, folds = fixture(values())
    result = a.analyze(records, folds)
    assert result["gate"]["checks"]["HMR_vs_HM_full_relative_MAE_gain_at_least_3pct"]
    assert result["gate"]["checks"]["near_MAE_at_most_5pct_harm_vs_HM"]
    records, folds = fixture(values(candidate=97.0001, near=105.0001))
    result = a.analyze(records, folds)
    assert not result["gate"]["checks"]["HMR_vs_HM_full_relative_MAE_gain_at_least_3pct"]
    assert not result["gate"]["checks"]["near_MAE_at_most_5pct_harm_vs_HM"]
    assert a.relative_gain(0., 0.) == 0.
    assert a.relative_gain(0., 1.) is None
    assert a.relative_gain(float("nan"), 0.) is None


def test_battery_fraction_point55_and_distinct_domain_direction_threshold():
    def fraction_value(g, seed, ti, di, ci, h):
        if g == "HMR":
            return .05 if ci < 11 else .11
        return .1 if g == "HM" else .2
    records, folds = fixture(fraction_value, count=lambda ti, di: 20)
    result = a.analyze(records, folds)
    assert result["comparisons"]["HMR_vs_HM"]["overall"]["full"]["paired_seed_mean"]["fraction_task_fold_equal"] == pytest.approx(.55)
    assert result["gate"]["checks"]["seed_mean_battery_improvement_fraction_at_least_055_vs_HM"]
    def by_domain(n):
        def value(g, seed, ti, di, ci, h):
            if g == "HMR":
                return .05 if di < n else .11
            return .1 if g == "HM" else .2
        return value
    for n in (5, 6):
        records, folds = fixture(by_domain(n))
        result = a.analyze(records, folds)
        assert result["gate"]["favorable_distinct_domains"] == n
        assert result["gate"]["checks"]["at_least_6_of_10_distinct_domains_positive_vs_HM"] is (n == 6)


def test_original_full_bias_window_cross_term_retained_and_macro_rmse_is_mean():
    def value(g, seed, ti, di, ci, h):
        full = .1 if ci == 0 else .3
        return full * 2 if h == "near_100_150" else full
    records, folds = fixture(value)
    result = a.analyze(records, folds)
    full, near = (result["overall"]["HM"][h] for h in ("full", "near_100_150"))
    assert full["rmse"] == pytest.approx(.2)
    assert full["mse"] == pytest.approx(.05)
    assert full["rmse"] != pytest.approx(full["mse"] ** .5)
    assert near["level_mse"] == full["level_mse"]
    assert near["cross_term"] == pytest.approx(.1)
    assert near["mse"] == pytest.approx(near["level_mse"] + near["residual_mse"] + near["cross_term"])


def test_unsupported_cells_retained_and_empty_required_fold_stops():
    records, folds = fixture()
    # Every group/seed keeps one unsupported cell; remaining support suffices.
    for record in records:
        for row in record["cells"]:
            if row["battery_id"].endswith("cell0"):
                row["support"] = 0
                for metric in a.METRICS:
                    row.pop(metric)
    result = a.analyze(records, folds)
    assert result["gate"]["decision"] == "PASS_STATIC_REFERENCE_TRANSFER"
    assert result["overall"]["HMR"]["full"]["unsupported_battery_occurrences"] == 32
    for record in records:
        for row in record["cells"]:
            row["support"] = 0
            for metric in a.METRICS:
                row.pop(metric, None)
    result = a.analyze(records, folds)
    assert result["overall"]["HMR"]["full"]["mae"] is None
    assert result["gate"]["decision"] == "STOP_STATIC_REFERENCE_TRANSFER"
    assert not result["gate"]["checks"]["full_and_near_nonempty_in_every_fold_group_seed"]


def test_missing_duplicate_mismatched_nonfinite_or_illegal_rows_fail_closed():
    records, folds = fixture()
    mutations = [
        lambda rs: rs.pop(),
        lambda rs: rs.__setitem__(1, copy.deepcopy(rs[0])),
        lambda rs: rs[0]["cells"][0].__setitem__("support", 3),
        lambda rs: rs[0]["cells"][0].__setitem__("domain", "wrong_domain"),
        lambda rs: rs[0]["cells"][0].__setitem__("mae", float("nan")),
        lambda rs: rs[0]["cells"][0].__setitem__("support", True),
        lambda rs: rs[0]["cells"].pop(),
        lambda rs: next(r for r in rs if r["group"] == "RIDGE").__setitem__("seed", 42),
    ]
    for mutation in mutations:
        changed = copy.deepcopy(records)
        mutation(changed)
        with pytest.raises(a.AnalysisError):
            a.analyze(changed, folds)


def test_pure_analysis_does_not_mutate_inputs_and_is_json_safe_without_ids():
    records, folds = fixture()
    before = copy.deepcopy((records, folds))
    result = a.analyze(records, folds)
    assert (records, folds) == before
    serialized = json.dumps(result, allow_nan=False)
    assert records[0]["cells"][0]["battery_id"] not in serialized
    assert "ci_lower" not in serialized

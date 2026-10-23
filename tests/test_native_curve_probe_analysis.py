"""Artificial risk tables only: no data, model, fitting or optimizer calls."""
import copy

import pytest

from scripts.autonomous_research_20261020.native_curve_probe_analysis import (
    AnalysisError, GROUPS, METRICS, TASKS, WINDOWS, summarize,
)


def fixture(seeds=(42,)):
    folds, records = [], []
    for ti, task in enumerate(TASKS):
        for di in range(8):
            domain = f"toy_domain_{(ti + di) % 10}"
            uid = domain + "_cell"
            fold = {"fold_id": f"F{len(folds)+1:03d}", "task": task,
                    "held_domain": domain, "roles": {"held": [uid]}}
            folds.append(fold)
            for group in GROUPS:
                for seed in ((None,) if group == "RIDGE" else seeds):
                    rows = []
                    for window in WINDOWS:
                        supported = window in ("full", "near_100_150")
                        value = .95 if group == "F" else 1.
                        metric = {m: value for m in METRICS}
                        metric.update(rmse=1.1 if group == "F" else 1.2,
                                      negative_prediction_fraction=0.)
                        if window == "near_100_150":
                            metric.update(mae=.099 if group == "F" else .1)
                        rows.append({"battery_id": uid, "domain": domain, "horizon": window,
                                     "support": int(supported),
                                     **(metric if supported else {m: None for m in METRICS})})
                    records.append({"fold_id": fold["fold_id"], "task": task,
                                    "held_domain": domain, "group": group, "seed": seed, "cells": rows})
    return folds, records


def test_positive_toy_gate_and_ridge_is_reported():
    folds, records = fixture()
    result = summarize(records, folds, seeds=(42,))
    assert result["gate"]["status"] == "PASS"
    assert len(result["gate"]["simultaneously_favorable_domains"]) == 10
    assert result["full"]["RIDGE"]["mae"] == 1.
    assert result["battery_pairs"]["H_STRONG"]["macro_fraction"] == 1.
    assert result["windows"]["tau400"]["F"]["mae"] is None
    assert result["support"]["full"]["unique_battery_count"] == 10
    assert result["support"]["full"]["task_fold_battery_appearances"] == 32
    assert result["support"]["full"]["point_occurrences_across_task_folds"] == 32
    assert result["support"]["tau400"]["supported_folds"] == 0
    assert result["domains_windows"]["toy_domain_0"]["near_100_150"]["metrics"]["F"]["mae"] == .099


def test_near_harm_cannot_be_hidden_by_full_gain():
    folds, records = fixture()
    for r in records:
        if r["group"] == "F":
            next(x for x in r["cells"] if x["horizon"] == "near_100_150")["mae"] = .103
    result = summarize(records, folds, seeds=(42,))
    assert result["gate"]["status"] == "FAIL"
    assert not result["gate"]["checks"]["near_nonharm_vs_H_STRONG"]


def test_fine_must_beat_coarse_not_only_old_history():
    folds, records = fixture()
    for r in records:
        if r["group"] == "C":
            next(x for x in r["cells"] if x["horizon"] == "full")["mae"] = .94
    result = summarize(records, folds, seeds=(42,))
    assert result["gate"]["status"] == "FAIL"
    assert not result["gate"]["checks"]["full_gain_vs_C"]


def test_seed_average_precedes_battery_indicator_and_bad_seed_is_visible():
    folds, records = fixture((42, 3407))
    for r in records:
        if r["group"] == "F":
            next(x for x in r["cells"] if x["horizon"] == "full")["mae"] = (
                .80 if r["seed"] == 42 else 1.10)
    combined = summarize(records, folds, seeds=(42, 3407))
    assert combined["battery_pairs"]["H_STRONG"]["macro_fraction"] == 1.
    assert combined["gate"]["status"] == "FAIL"
    assert not combined["gate"]["checks"]["each_registered_seed_passes"]
    second = [r for r in records if r["seed"] in (None, 3407)]
    assert summarize(second, folds, seeds=(3407,))["gate"]["status"] == "FAIL"


def test_macro_battery_rate_is_not_raw_appearance_fraction():
    folds, records = fixture()
    original_uid = folds[0]["roles"]["held"][0]
    uids = [original_uid + f"_{i}" for i in range(100)]
    folds[0]["roles"]["held"] = uids
    for record in records:
        if record["fold_id"] == folds[0]["fold_id"]:
            record["cells"] = [dict(row, battery_id=uid) for uid in uids for row in record["cells"]]
        if record["group"] == "F":
            for row in record["cells"]:
                if row["horizon"] == "full":
                    row["mae"] = .5 if record["fold_id"] == folds[0]["fold_id"] else 1.01
    result = summarize(records, folds, seeds=(42,))
    paired = result["battery_pairs"]["H_STRONG"]
    assert paired["macro_fraction"] == 1 / 32
    assert paired["raw_appearance_fraction"] == 100 / 131
    assert paired["raw_appearance_fraction"] > .55
    assert result["gate"]["status"] == "FAIL"


@pytest.mark.parametrize("fault", ["missing_record", "duplicate_record", "support", "nan", "seed", "domain"])
def test_invalid_or_unpaired_tables_are_rejected(fault):
    folds, records = fixture()
    if fault == "missing_record":
        records.pop()
    elif fault == "duplicate_record":
        records[-1] = copy.deepcopy(records[0])
    elif fault == "support":
        records[-1]["cells"][0]["support"] = 0
    elif fault == "nan":
        records[-1]["cells"][0]["mae"] = float("nan")
    elif fault == "seed":
        records[-1]["seed"] = 2024
    elif fault == "domain":
        records[-1]["held_domain"] = "other_domain"
    with pytest.raises(AnalysisError):
        summarize(records, folds, seeds=(42,))

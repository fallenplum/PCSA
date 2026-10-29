"""Aggregate-only synthesis tests; no battery arrays, solvers or neural models."""
from copy import deepcopy
from itertools import product

import pytest

from scripts.source_transfer_failure_v1 import report


def risk(value):
    return {"status": "COMPLETE", "mae": value, "rmse": value * 1.1, "bias": -value / 10,
            "registered_batteries": 4, "batteries": 4, "groups": 2, "points": 40,
            "group_risks": [{"anonymous_protocol_group": "anonymous_" + str(i), "source_dataset": "ISU_ILCC",
                          "registered_batteries": 2, "population_batteries": 2, "unsupported_batteries": 0,
                          "batteries": 2, "points": 20, "mae": value, "rmse": value * 1.1,
                          "bias": -value / 10} for i in range(2)]}


@pytest.fixture
def aggregates(tmp_path, monkeypatch):
    c = report.c
    for name, value in (("ROOT", tmp_path), ("PUBLIC", tmp_path / "results"),
                        ("REPORT", tmp_path / "report"), ("PRIVATE", tmp_path / ".cache"),
                        ("LOCK", tmp_path / "report/EXPERIMENT_LOCK.json"),
                        ("PREANALYSIS_LOCK", tmp_path / "report/PREANALYSIS_RULES.json")):
        monkeypatch.setattr(c, name, value)
    for name in ("load_npz", "load_role", "load_native"):
        monkeypatch.setattr(c, name, lambda *a, **k: pytest.fail("report decoded arrays or labels"))
    lock = {"status": "FROZEN", "source_only": True}
    c.write(c.LOCK, lock)
    c.write(c.PREANALYSIS_LOCK, {"sources_separate": True, "new_neural_training": 0})
    prefix = []
    for split, role in product(("G1", "G2", "MG1", "MG2"), ("train", "val", "test")):
        stats = {"n": 4, "mean": .95, "median": .95, "min": .9, "max": 1.}
        prefix.append({"source": "MATR" if split.startswith("MG") else "ISU_ILCC", "split": split,
                       "role": role, "scope": "role", "canonical_cells": 4, "physical_cells": 4,
                       "groups": 2, "SOH100": stats, "SOH100_minus_SOH1": dict(stats, mean=-.02),
                       "valid_prefix_SOH": dict(stats, mean=100), "nominal_capacity_Ah": dict(stats, mean=2.),
                       "SOH_denominator_Ah": dict(stats, mean=1.8), "RAW_coverage": []})
    support = []
    for split in ("G1", "G2", "MG1", "MG2"):
        source = "MATR" if split.startswith("MG") else "ISU_ILCC"
        support.append({"source": source, "split": split, "query_rows": [
            {"cycle": 101, "n_train": 4, "n_val": 4, "n_test": 4}], "segments": [
                {"source": source, "split": split, "role": role, "segment": segment,
                 "status": "NOT_ESTIMABLE" if segment == "1501_5000" else "ESTIMABLE",
                 "dense_cells": 0 if segment == "1501_5000" else 4,
                 "dense_groups": 0 if segment == "1501_5000" else 2,
                 "dense_points": 0 if segment == "1501_5000" else 40,
                 "canonical_query_nodes": 10, "supervised_query_nodes": 0 if segment == "1501_5000" else 10,
                 "supervised_query_cells_nodes": 0 if segment == "1501_5000" else 40,
                 "points_nearest_canonical_query_has_no_training_support": 0, "points_beyond_max_trained_query": 0}
                for role, segment in product(("train", "val", "test"), ("101_200", "1501_5000"))]})
    score = {"status": "COMPLETE", "overall": [], "by_split_seed": [], "paired_comparisons": [], "unavailable": []}
    for source, role, model in product(("ISU_ILCC", "MATR"), ("source_validation", "historical_test"),
                                      ("Ridge_S_A", "Ridge_RAW_A")):
        score["overall"].append({"source": source, "role": role, "model": model, "window": "full",
                                 "population": "all", "mae": .03 if model == "Ridge_S_A" else .02,
                                 "rmse": .04, "bias": -.001, "splits": ["G1", "G2"], "seeds": [None],
                                 "battery_role_occurrences_not_independent_cells": 8, "point_role_occurrences": 80,
                                 "unsupported_split_seed_units": 0})
        score["by_split_seed"].append({"source": source, "role": role, "split": "G1", "model": model,
            "seed": None, "window": "full", "population": "all", "status": "ESTIMABLE",
            "registered_batteries": 4, "batteries": 4, "registered_groups": 2, "groups": 2, "points": 40,
            "mae": .02, "rmse": .03, "bias": -.001})
    decomp = {"status": "COMPLETE", "rows": [
        {"source": "MATR", "role": "source_validation", "split": "MG2", "model": "Ridge_RAW_A",
         "seed": None, "window": "full", "status": "NOT_ESTIMABLE", "cells": 1,
         "common_points": 0, "reason": "singleton"}], "MAE_components_additive": False}
    values = ({"status": "COMPLETE", "prefix": prefix, "support": support}, score, decomp)
    for name, value in zip(report.P0_FILES, values):
        c.write(c.PUBLIC / name, value)
    marker = {"status": "COMPLETE", "rules_sha256": c.sha(c.PREANALYSIS_LOCK),
              "scored_prediction_archives": 48, "old_selected_coefficient_replays_supplied": 8,
              "public_sha256": {name: c.sha(c.PUBLIC / name) for name in report.P0_FILES}}
    c.write(c.PUBLIC / "SOURCE_ARTIFACTS.json", {"status": "COMPLETE", "documents": [{}] * 30,
            "roles": [{}] * 12, "coefficients": [{}] * 16, "selected_neural_artifacts": [{}] * 64, "unavailable": []})
    windows = ("full", "101_200", "201_500", "501_800", "801_1000", "1001_1500", "gt1500")
    units = []
    for split, seed, family in product(("G1", "G2"), (19, 41, 73, 103), ("S", "RAW")):
        units.append({"unit_id": f"{split}_{seed}_{family}", "split": split, "subset_seed": seed,
                      "family": family, "status": "COMPLETE", "lock_sha256": c.sha(c.LOCK),
                      "new_Ridge_grids": 1, "train_cells": 39, "train_groups": 12, "selected_alpha": 1.,
                      "coefficient_sha256": "coefficient_" + split + str(seed) + family,
                      "scaler_context_sha256": "context_" + split + str(seed),
                      "source_query_support": [39] * 128,
                      "validation": {w: risk(.04 if family == "S" else .02) for w in windows}})
    baselines = [{"split": split, "family": family, "status": "COMPLETE", "train_cells": 99,
                  "train_groups": 30, "selected_alpha": 1., "new_Ridge_grids": 0,
                  "validation": {w: risk(.035 if family == "S" else .021) for w in windows}}
                 for split, family in product(("G1", "G2"), ("S", "RAW"))]
    p1 = {"units": units, "full_baselines": baselines,
          "ledger": {"status": "COMPLETE", "new_Ridge_grids": 16, "preprocessor_contexts": 8,
                     "actual_eigh_factorizations": 100, "query_rhs_solves": 1000,
                     "new_neural_training": 0, "physical_optimizer_updates": 0}}
    return lock, marker, p1


def test_complete_report_preserves_all_contexts_denominators_and_no_architecture(aggregates):
    lock, p0, p1 = aggregates
    done = report.generate(lock, p0, p1)
    assert done["status"] == "COMPLETE" and done["decision"] == "NO_JUSTIFIED_ARCHITECTURE_NEXT"
    decision = report.c.read(report.c.PUBLIC / "DECISION.json")
    assert decision["counts"]["new_Ridge_grids"] == 16 and decision["counts"]["preprocessor_contexts"] == 8
    assert decision["counts"]["new_neural_training"] == 0 and decision["counts"]["physical_optimizer_updates"] == 0
    assert decision["hypotheses"]["H_sample"]["positive_contexts"] == 8
    assert decision["new_architecture_hypothesis"] is None and not decision["new_architecture_or_training_authorized"]
    rows, pairs, query_support = report.p1_tables(p1)
    assert len(rows) == 140 and len(pairs) == 168 and len(query_support) == 1024
    text = (report.c.REPORT / "SOURCE_CONTRACT.md").read_text(encoding="utf-8")
    assert "BatteryLife是另一仓库" in text and "非纯SOH" in text and "V/A/Ah" in text
    assert "DoD" in text and "JOINT_FIXED" in text and "不是重新认证的物理cycle" in text
    main = (report.c.REPORT / "MAIN_REPORT.md").read_text(encoding="utf-8")
    assert "historical_test" in main and "source_validation" in main and "NOT_ESTIMABLE" in main
    assert b"\r" not in (report.c.REPORT / "MAIN_REPORT.md").read_bytes()


def test_saved_P0_tampering_blocks_report(aggregates):
    lock, p0, p1 = aggregates
    path = report.c.PUBLIC / "P0_DATA_SUPPORT.json"
    path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="P0_AGGREGATE_CHANGED"):
        report.generate(lock, p0, p1)


def test_group_support_mismatch_never_yields_fabricated_improvement(aggregates):
    lock, p0, p1 = aggregates
    raw = next(r for r in p1["units"] if r["family"] == "RAW")
    raw["validation"]["full"]["group_risks"][0]["points"] = 19
    done = report.generate(lock, p0, p1)
    decision = report.c.read(report.c.PUBLIC / "DECISION.json")
    assert done["decision"] == "NO_JUSTIFIED_ARCHITECTURE_NEXT"
    assert decision["hypotheses"]["H_sample"]["eligible_contexts"] == 7
    _, pairs, _ = report.p1_tables(p1)
    bad = next(r for r in pairs if r["comparison"] == "SUBSET_RAW_VS_S" and r["window"] == "full"
               and r["split"] == raw["split"] and r["subset_seed"] == raw["subset_seed"])
    assert bad["status"] == "EXECUTION_LIMITED" and bad["gain"] is None and bad["improved_groups"] is None


def test_missing_saved_group_risks_are_not_rebuilt_as_cells(aggregates):
    _, _, p1 = aggregates
    for r in p1["units"]:
        for summary in r["validation"].values():
            summary.pop("group_risks")
    _, pairs, _ = report.p1_tables(p1)
    evidence = report.sample_evidence(pairs)
    assert evidence["status"] == "EXECUTION_OR_GROUP_EVIDENCE_LIMITED" and evidence["eligible_contexts"] == 0
    assert all(r["individual_battery_improvement_not_reconstructed"] for r in pairs)


def test_historical_test_scores_cannot_change_sample_or_architecture_decision(aggregates):
    lock, p0, p1 = aggregates
    report.generate(lock, p0, p1)
    first = report.c.read(report.c.PUBLIC / "DECISION.json")
    path = report.c.PUBLIC / "P0_PREDICTION_SCORES.json"
    scores = report.c.read(path)
    for row in scores["overall"] + scores["by_split_seed"]:
        if row["role"] == "historical_test":
            row["mae"] = 999.
    report.c.write(path, scores)
    p0["public_sha256"][path.name] = report.c.sha(path)
    report.generate(lock, p0, p1)
    second = report.c.read(report.c.PUBLIC / "DECISION.json")
    assert first["hypotheses"]["H_sample"] == second["hypotheses"]["H_sample"]
    assert first["decision"] == second["decision"] and second["new_architecture_hypothesis"] is None


def test_unstarted_grid_is_partial_and_not_silently_removed(aggregates):
    lock, p0, p1 = aggregates
    p1["units"].pop()
    p1["ledger"].update(status="EXECUTION_LIMITED", new_Ridge_grids=15)
    done = report.generate(lock, p0, p1)
    assert done["status"] == "PARTIAL"
    assert done["counts"]["not_started_grids"] == 1 and done["counts"]["completed_grids"] == 15


def test_native_paired_summary_is_cross_checked_without_decoding_predictions(aggregates):
    lock, p0, p1 = aggregates
    _, pairs, _ = report.p1_tables(p1)
    native = pairs[0]
    mapping = {"SUBSET_RAW_VS_S": "RAW_minus_S", "SUBSET_RAW_VS_FULL_RAW": "subset_RAW_minus_full_RAW",
               "SUBSET_S_VS_FULL_S": "subset_S_minus_full_S"}
    saved = {"status": "COMPLETE", "split": native["split"], "subset_seed": native["subset_seed"],
             "window": native["window"], "comparison": mapping[native["comparison"]],
             "gain_mae": native["gain"], "candidate_mae": native["candidate_mae"],
             "baseline_mae": native["control_mae"], "supported_groups": native["groups"],
             "improved_groups": native["improved_groups"], "batteries": native["batteries"], "points": native["points"]}
    p1["paired_summary"] = [saved]
    assert report.generate(lock, p0, p1)["status"] == "COMPLETE"
    saved["gain_mae"] += .001
    with pytest.raises(RuntimeError, match="P1_SAVED_GROUP_SUMMARY_DISAGREES"):
        report.generate(lock, p0, p1)


def certified_exports(p0):
    c = report.c
    contents = {
        "SOURCE_SUPPORT.csv": b"full_support_denominator\n72\n",
        "TRAIN_VAL_SHIFT.csv": b"full_prefix_trait\n" + b"recorded\n" * 708,
        "ISU_DOWNSAMPLE_RIDGE.csv": b"all_alpha_candidate\n" + b"candidate\n" * 1260,
    }
    for name, raw in contents.items():
        (c.PUBLIC / name).write_bytes(raw)
    c.write(c.PUBLIC / "EXTRA_PUBLIC_INPUT.json", {"authenticated": True})
    marker = {"status": "COMPLETE", "P1_exported": True,
              "source_public_json_sha256": {**p0["public_sha256"],
                  "EXTRA_PUBLIC_INPUT.json": c.sha(c.PUBLIC / "EXTRA_PUBLIC_INPUT.json")},
              "outputs": {name: {"sha256": c.sha(c.PUBLIC / name), "rows": len(raw.splitlines()) - 1}
                          for name, raw in contents.items()}}
    c.write(c.PUBLIC / "CSV_EXPORTS.json", marker)
    return contents


def test_report_preserves_certified_richer_csv_bytes_and_final_hashes(aggregates):
    lock, p0, p1 = aggregates
    original = certified_exports(p0)
    marker_bytes = (report.c.PUBLIC / "CSV_EXPORTS.json").read_bytes()
    done = report.generate(lock, p0, p1)
    for name, raw in original.items():
        assert (report.c.PUBLIC / name).read_bytes() == raw
        assert done["aggregate_csv_sha256"][name] == report.c.sha(report.c.PUBLIC / name)
        assert name in done["preserved_certified_csvs"]
    assert (report.c.PUBLIC / "CSV_EXPORTS.json").read_bytes() == marker_bytes
    assert done["csv_exports_marker_sha256"] == report.c.sha(report.c.PUBLIC / "CSV_EXPORTS.json")
    assert (report.c.PUBLIC / "P1_PAIRED_GROUP_COMPARISONS.csv").exists()


@pytest.mark.parametrize("kind", ["output", "source"])
def test_changed_certified_export_or_source_blocks_report(aggregates, kind):
    lock, p0, p1 = aggregates
    certified_exports(p0)
    path = report.c.PUBLIC / ("TRAIN_VAL_SHIFT.csv" if kind == "output" else "EXTRA_PUBLIC_INPUT.json")
    path.write_bytes(b"changed\n")
    with pytest.raises(RuntimeError, match="CSV_EXPORT_OUTPUT_CHANGED" if kind == "output" else "CSV_EXPORT_SOURCE_CHANGED"):
        report.generate(lock, p0, p1)
    assert not (report.c.PUBLIC / "DECISION.json").exists()

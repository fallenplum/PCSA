"""Artificial fixed-cell risks only; no arrays, models, labels, or training."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "scripts/autonomous_research_20261020"
spec = importlib.util.spec_from_file_location("independent_reference_aggregation",
    FOLDER / "verify_reference_transfer_aggregation.py")
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


def fixture_records(*, varied=False):
    folds, records = [], []
    for task_index, task in enumerate(v.TASKS):
        for offset in range(8):
            number = len(folds)
            domain = f"synthetic_domain{(task_index+offset)%10}"
            fold = {"fold_id": f"F{number+1:03d}", "task": task, "held_domain": domain}
            folds.append(fold)
            n = 1 + number % 3 if varied else (2 if number == 0 else 1)
            ids = [f"{domain}_cell{cell}" for cell in range(n)]
            for group in v.GROUPS:
                for seed in ((None,) if group == "RIDGE" else v.SEEDS):
                    rows = []
                    for cell, uid in enumerate(ids):
                        for window, (start, stop) in v.WINDOWS.items():
                            support = min(4, stop-start)
                            if varied and (window == "tau400" or
                                    window == "tau200" and (number+cell)%2):
                                support = 0
                            risk = {"H": 4., "H_STRONG": 3.5, "HM": 2.,
                                    "HMR": 1., "RIDGE": 3.}[group]
                            if varied:
                                risk *= (1+task_index*.13+offset*.07+cell*.11)
                                risk *= 1.03 if seed == 3407 else 1.
                            metrics = {"mae": risk, "mape": 100*risk, "rmse": risk,
                                "bias": .1*risk, "mse": risk*risk,
                                "level_mse": .01*risk*risk,
                                "residual_mse": .99*risk*risk, "cross_term": 0.,
                                "negative_prediction_fraction": 0.}
                            rows.append({"battery_id": uid, "domain": domain,
                                "horizon": window, "support": support,
                                **(metrics if support else {key: None for key in v.METRICS})})
                    records.append({**fold, "group": group, "seed": seed, "cells": rows})
    return records, folds


def test_explicit_hand_weights_do_not_pool_cells_or_duplicate_ridge():
    records, folds = fixture_records()
    for record in records:
        for row in record["cells"]:
            if record["group"] == "H":
                # First fold: two cells 1 and 3 -> mean 2. Other 31 folds: 0.
                row["mae"] = (1. if row["battery_id"].endswith("cell0") else 3.) if record["fold_id"] == "F001" else 0.
            if record["group"] == "HMR":
                # First fold loses after averaging seed risks (.5+2)/2>1.
                row["mae"] = (2. if record["seed"] == 3407 else .5) if record["fold_id"] == "F001" else .5
            if record["group"] == "HM":
                row["mae"] = 1.
    result = v.recompute(records, folds)
    assert result["overall"]["H"]["full"]["mae"] == pytest.approx(2./32)
    assert result["overall"]["H"]["full"]["mae"] != pytest.approx(4./33)
    assert result["by_task"][v.TASKS[0]]["H"]["full"]["mae"] == pytest.approx(2./8)
    assert result["by_seed"]["H"]["42"]["full"]["mae"] == pytest.approx(2./32)
    fraction = result["comparisons"]["HMR_vs_HM"]["overall"]["full"]["paired_seed_mean"]
    assert fraction["fraction_task_fold_equal"] == pytest.approx(31./32)
    assert fraction["improved_battery_occurrences"] == 31
    assert fraction["paired_battery_occurrences"] == 33
    ridge = result["overall"]["RIDGE"]["full"]
    assert ridge["record_risks_expected"] == 32
    assert ridge["cohort_battery_occurrences"] == 33
    assert set(result["by_seed"]["RIDGE"]) == {"NONE"}
    assert result["overall"]["HMR"]["full"]["record_risks_expected"] == 64


def test_all_aggregate_comparison_gate_fields_agree_with_extra_production_crosscheck():
    # Production code is used only here, never by the independent verifier.
    production_spec = importlib.util.spec_from_file_location("artificial_production_analysis",
        FOLDER / "reference_transfer_analysis.py")
    production = importlib.util.module_from_spec(production_spec)
    production_spec.loader.exec_module(production)
    records, folds = fixture_records(varied=True)
    independently = v.recompute(records, folds)
    original = production.analyze(records, folds)
    checks = v.compare_recomputed(independently, original)
    assert checks["compared_fields"] > 10000
    assert checks["maximum_absolute_difference"] < 1e-10
    assert independently["gate"]["decision"] == "PASS_STATIC_REFERENCE_TRANSFER"
    assert independently["overall"]["H"]["tau400"]["mae"] is None
    assert independently["overall"]["H"]["tau400"]["folds_supported"] == 0
    assert (independently["overall"]["H"]["tau200"]["points_without_seed_duplication"] <
            independently["overall"]["H"]["full"]["points_without_seed_duplication"])
    assert v.recompute(records) == independently  # Metadata derivation needs no manifest read.
    # This file must remain independent of the original implementation at runtime.
    text = (FOLDER / "verify_reference_transfer_aggregation.py").read_text(encoding="utf-8")
    assert "import reference_transfer_analysis" not in text
    assert "np" not in vars(v) and "torch" not in vars(v)


def test_empty_required_fold_stops_and_mismatched_support_seed_or_nonfinite_rejects():
    records, folds = fixture_records()
    for record in records:
        if record["fold_id"] == "F001":
            for row in record["cells"]:
                if row["horizon"] == "near_100_150":
                    row.update(support=0, **{metric: None for metric in v.METRICS})
    result = v.recompute(records, folds)
    assert result["gate"]["decision"] == "STOP_STATIC_REFERENCE_TRANSFER"
    assert not result["gate"]["checks"]["full_and_near_nonempty_in_every_fold_group_seed"]
    assert result["overall"]["HMR"]["near_100_150"]["folds_supported"] == 31
    assert result["overall"]["HMR"]["near_100_150"]["unsupported_battery_occurrences"] == 2
    cases = [
        lambda data: data.pop(),
        lambda data: data[0]["cells"][0].update(support=3),
        lambda data: data[-1].update(seed=42),
        lambda data: data[0]["cells"][0].update(mae=float("nan")),
    ]
    for mutate in cases:
        changed = copy.deepcopy(records)
        mutate(changed)
        with pytest.raises(v.VerificationError):
            v.recompute(changed, folds)


def test_comparison_is_exact_for_counts_none_and_gate_but_numeric_with_fixed_tolerance():
    expected = {"stats": {"count": 1, "supported": True, "risk": .5, "empty": None}}
    value = copy.deepcopy(expected)
    value["stats"]["risk"] += 1e-13
    assert v.compare_recomputed(expected, value)["maximum_absolute_difference"] > 0
    for key, bad in (("count", 1.0), ("supported", 1), ("risk", float("nan")),
                     ("risk", .51), ("empty", 0.)):
        changed = copy.deepcopy(expected)
        changed["stats"][key] = bad
        with pytest.raises(v.VerificationError):
            v.compare_recomputed(expected, changed)
    assert v.compare_recomputed(expected, dict(expected, unrelated_provenance="allowed"))["compared_fields"] == 4


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_saved_json_entry_is_completion_and_hash_gated_and_does_not_overwrite(tmp_path, monkeypatch):
    private, public = tmp_path / "private", tmp_path / "public"
    records, folds = fixture_records(varied=True)
    original = v.recompute(records, folds)
    original.update(lock_sha256="artificial original scientific lock")
    _write(private / "HELD_CELL_RECORDS.json", records)
    _write(public / "RESULTS.json", original)
    _write(public / "GATE_DECISION.json", original["gate"])
    done = {"status": "COMPLETE", "lock_sha256": original["lock_sha256"],
        "decision": original["gate"]["decision"], "output_sha256": {
            "RESULTS.json": _sha(public / "RESULTS.json"),
            "GATE_DECISION.json": _sha(public / "GATE_DECISION.json")}}
    done_path = public / "FINALIZATION_DONE.json"
    _write(done_path, dict(done, status="RUNNING"))
    read_paths = []
    real_read = v._read

    def logged_read(path):
        path = Path(path)
        assert path.suffix == ".json" and path.resolve().is_relative_to(tmp_path.resolve())
        read_paths.append(path.name)
        return real_read(path)

    monkeypatch.setattr(v, "_read", logged_read)
    with pytest.raises(v.VerificationError, match="COMPLETE_FINALIZATION_REQUIRED"):
        v.verify_saved(private_root=private, public_root=public)
    assert read_paths == ["FINALIZATION_DONE.json"]
    _write(done_path, done)
    (public / "RESULTS.json").write_text("tampered", encoding="utf-8")
    read_paths.clear()
    with pytest.raises(v.VerificationError, match="BOUND_PUBLIC_RESULT_CHANGED"):
        v.verify_saved(private_root=private, public_root=public)
    assert "HELD_CELL_RECORDS.json" not in read_paths
    _write(public / "RESULTS.json", original)
    read_paths.clear()
    before = {name: _sha(public / name) for name in ("RESULTS.json", "GATE_DECISION.json", "FINALIZATION_DONE.json")}
    receipt = v.verify_saved(private_root=private, public_root=public)
    assert receipt["status"] == "PASS" and receipt["records"] == 288
    assert receipt["compared_fields"] > 10000
    assert receipt["model_fits"] == receipt["model_forwards"] == receipt["optimizer_updates"] == 0
    assert receipt["target_or_prediction_arrays_decoded"] == 0
    assert not receipt["prior_cell_records_manifest_binding_asserted"]
    assert set(read_paths) == {"FINALIZATION_DONE.json", "RESULTS.json", "GATE_DECISION.json", "HELD_CELL_RECORDS.json"}
    assert before == {name: _sha(public / name) for name in before}
    assert "synthetic_domain" not in (public / "AGGREGATION_RECOMPUTATION.json").read_text(encoding="utf-8")
    assert "private" not in receipt["input_sha256"]
    with pytest.raises(v.VerificationError, match="DO_NOT_OVERWRITE"):
        v.verify_saved(private_root=private, public_root=public)

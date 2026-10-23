"""Only synthetic arrays/metadata; never run a real finalizer or read labels."""
from __future__ import annotations

import copy
import io
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.autonomous_research_20261020 import finalize_native_curve_probe_formal as f


def toy_barrier():
    units = [{"unit_id": f"toy-{i}", "phase": "P0", "seed": 42} for i in range(96)]
    barrier = {"status": "COMPLETE_96_NATIVE_CURVE_SOURCE_UNSCORED", "phase": "P0", "seed": 42,
        "lock_sha256": "a" * 64, "completed_new_fits": 96, "completed_units": 96,
        "completed_formal_fits": 96, "failed_units": 0, "formal_epochs": 192, "optimizer_steps": 384,
        "held_label_decodes": 0, "held_scores_computed": 0, "inner_evaluations": 0, "outer_evaluations": 0,
        "units": [{"unit": unit, "source_receipt_sha256": "b" * 64,
                   "held_prediction_sha256": "c" * 64, "selected_checkpoint_sha256": "d" * 64}
                  for unit in units]}
    return barrier, {"sha256": "e" * 64, "remote_head": "f" * 40}, units


def check_barrier(barrier, publication, units):
    return f.validate_phase_barrier(barrier, phase="P0", lock_sha="a" * 64,
                                  barrier_sha="e" * 64, publication=publication, units=units)


def test_registered_new_phase_barrier_is_not_the_old_open_barrier():
    barrier, publication, units = toy_barrier()
    assert check_barrier(barrier, publication, units) is None
    for old_status in ("COMPLETE_288_UNITS_416_FITS_UNSCORED", "COMPLETE_192_NEW_64_REUSED_UNSCORED"):
        altered = dict(barrier, status=old_status)
        with pytest.raises(RuntimeError, match="NEW_PHASE_SOURCE_BARRIER"):
            check_barrier(altered, publication, units)


@pytest.mark.parametrize("fault", ["false_count", "partial_unit", "failed", "wrong_seed", "unpublished", "early_label", "hash", "missing_accounting"])
def test_partial_false_complete_or_unpublished_barriers_fail(fault):
    barrier, publication, units = toy_barrier()
    if fault == "false_count":
        barrier["units"].pop()
    elif fault == "partial_unit":
        barrier["completed_units"] = 95
    elif fault == "failed":
        barrier["failed_units"] = 1
    elif fault == "wrong_seed":
        barrier["seed"] = 3407
    elif fault == "unpublished":
        publication["sha256"] = "0" * 64
    elif fault == "early_label":
        barrier["held_label_decodes"] = 1
    elif fault == "hash":
        barrier["units"][0]["held_prediction_sha256"] = "not-a-digest"
    elif fault == "missing_accounting":
        del barrier["optimizer_steps"]
    with pytest.raises(RuntimeError):
        check_barrier(barrier, publication, units)


def test_formal_entrypoint_cannot_bypass_actual_common_execution_guard(monkeypatch):
    calls = []
    def refuse(*args, **kwargs):
        calls.append("actual_new_source_execution_guard")
        raise RuntimeError("PROCESS_EXIT_0_AND_PUBLISHED_96_UNITS_REQUIRED")
    common = SimpleNamespace(verify_lock=lambda: ({}, "a" * 64),
        assert_phase_authorized=lambda *args: None, verify_source_barrier=refuse)
    monkeypatch.setattr(f, "_common", lambda: common)
    monkeypatch.setattr(f, "_load_held_labels_after_new_barrier",
                        lambda *args: calls.append("forbidden_label_read"))
    with pytest.raises(RuntimeError, match="PROCESS_EXIT_0"):
        f.finalize("P0")
    assert calls == ["actual_new_source_execution_guard"]


def test_p1_without_qualified_p0_never_reaches_barrier_or_labels(monkeypatch):
    calls = []
    def refuse(*args):
        calls.append("p0_gate_execution_and_publication_guard")
        raise RuntimeError("P0_NOT_QUALIFIED")
    common = SimpleNamespace(verify_lock=lambda: ({}, "a" * 64), assert_phase_authorized=refuse,
                             verify_source_barrier=lambda *args: calls.append("forbidden_barrier"))
    monkeypatch.setattr(f, "_common", lambda: common)
    monkeypatch.setattr(f, "_load_held_labels_after_new_barrier",
                        lambda *args: calls.append("forbidden_label_read"))
    with pytest.raises(RuntimeError, match="P0_NOT_QUALIFIED"):
        f.finalize("P1")
    assert calls == ["p0_gate_execution_and_publication_guard"]


def test_source_counters_are_independently_summed_before_labels():
    attempt = {"formal_fit_attempts": 1, "completed_formal_fits": 1,
               "completed_epochs": 2, "optimizer_steps": 4}
    receipts = [{"attempt": dict(attempt)} for _ in range(96)]
    barrier = {"accounting": {key: value * 96 for key, value in attempt.items()},
               "formal_epochs": 192, "optimizer_steps": 384, "optimizer_updates": 384}
    assert f.verify_source_accounting(barrier, receipts) == barrier["accounting"]
    barrier["formal_epochs"] += 1
    with pytest.raises(RuntimeError, match="COUNTER_TOTALS"):
        f.verify_source_accounting(barrier, receipts)


def arrays():
    history = np.linspace(1., .7, 100, dtype=np.float32)[None]
    prefix = {"ids": np.asarray(["toy-cell"]), "domains": np.asarray(["toy-domain"]),
              "soh_encoded": history, "z100": history[:, 99].copy(), "role": "source-held-inputs"}
    labels = {"ids": prefix["ids"].copy(), "domains": prefix["domains"].copy(),
              "target": np.zeros((1, 5000), np.float32), "mask": np.zeros((1, 5000), bool)}
    labels["mask"][:, :100] = True  # Still never scored as future.
    labels["mask"][:, [100, 101, 149, 150, 4999]] = True
    labels["target"][0, 101] = np.float32((.005 - .8) / .2)  # Excluded original real-unit rule.
    labels["target"][0, 200] = np.nan  # Masked invalid value, not an observation.
    return prefix, labels


def test_exact_source_held_role_and_pointwise_label_schema():
    prefix, labels = arrays()
    binding = f.verify_label_values(labels, prefix)
    assert binding["supported_points"] == 4
    assert all(len(binding[key]) == 64 for key in
               ("target_sha256", "original_mask_sha256", "scoring_support_sha256", "ordered_ids_sha256"))
    poisoned = dict(prefix, role="inner")
    with pytest.raises(RuntimeError, match="HELD_INPUT_ONLY_ROLE"):
        f.verify_label_values(labels, poisoned)
    changed = dict(labels, ids=np.asarray(["another-cell"]))
    with pytest.raises(RuntimeError, match="COHORT_OR_ORDER"):
        f.verify_label_values(changed, prefix)
    changed = dict(labels, mask=labels["mask"].astype(np.int8))
    with pytest.raises(RuntimeError, match="TARGET_MASK_SCHEMA"):
        f.verify_label_values(changed, prefix)


def prediction_pack(prefix):
    old, _ = f._scorers()
    base = np.linspace(.7, -.3, 128, dtype=np.float32)[None]
    residual = np.linspace(0., .2, 128, dtype=np.float32)[None]
    queries = base + residual
    pack = {"queries": queries, "base_queries": base, "residual_queries": residual,
            "prediction": old.dense_from_queries(queries, prefix["soh_encoded"]),
            "base_prediction": old.dense_from_queries(base, prefix["soh_encoded"]),
            "ids": prefix["ids"].copy(), "domains": prefix["domains"].copy(),
            "anchor_encoded": prefix["z100"].copy(), "soh_encoded": prefix["soh_encoded"].copy(),
            "query_positions": old.query_positions().numpy().copy()}
    return old, pack


def test_saved_query_fused_dense_and_history_are_exact_without_model_calls():
    prefix, _ = arrays()
    old, pack = prediction_pack(prefix)
    f.verify_saved_prediction(pack, prefix, old=old)
    background = {key: pack[key] for key in f.BACKGROUND_FIELDS}
    f.verify_saved_prediction(background, prefix, background=True, old=old)
    for field in ("queries", "prediction", "anchor_encoded", "soh_encoded", "query_positions"):
        altered = copy.deepcopy(pack)
        altered[field].flat[-1] += np.float32(.1)
        with pytest.raises(RuntimeError):
            f.verify_saved_prediction(altered, prefix, old=old)
    altered = dict(pack, target=np.zeros((1, 5000), np.float32))
    with pytest.raises(RuntimeError, match="TARGET_FREE"):
        f.verify_saved_prediction(altered, prefix, old=old)


def test_original_nine_metrics_independently_recomputed_on_synthetic_arrays():
    _, labels = arrays()
    old, independent = f._scorers()
    prediction = np.zeros((1, 5000), np.float32)
    prediction[0, [100, 149, 150, 4999]] = [.1, -.2, .3, .6]
    counts = {"scored_prediction_records": 0, "independent_metric_checks": 0,
              "maximum_independent_absolute_difference": 0.}
    fold = {"fold_id": "toy-fold", "task": "toy-task", "held_domain": "toy-domain"}
    record = f.metric_record(fold, "F", 42, prediction, labels, counts, old=old, independent=independent)
    full = next(row for row in record["cells"] if row["horizon"] == "full")
    near = next(row for row in record["cells"] if row["horizon"] == "near_100_150")
    assert full["support"] == 4 and near["support"] == 2
    assert all(key in full for key in f.analysis.METRICS)
    assert abs(near["mse"] - near["level_mse"] - near["residual_mse"] - near["cross_term"]) < 1e-12
    assert near["cross_term"] != 0
    assert counts["independent_metric_checks"] > 0
    assert counts["maximum_independent_absolute_difference"] < 1e-12
    assert f.INDEPENDENT_TOLERANCE["absolute"] == 1e-12


@pytest.mark.parametrize("fault", ["support", "metric"])
def test_changed_pointwise_support_or_metric_formula_is_rejected(fault):
    _, labels = arrays()
    old, independent = f._scorers()
    def bad_score(prediction, value):
        summary, rows, valid = old.score_predictions(prediction, value)
        if fault == "support":
            valid[0, 100] = False
        else:
            next(row for row in rows if row["horizon"] == "full")["mse"] += .1
        return summary, rows, valid
    bad = SimpleNamespace(score_predictions=bad_score)
    counts = {"scored_prediction_records": 0, "independent_metric_checks": 0,
              "maximum_independent_absolute_difference": 0.}
    fold = {"fold_id": "toy-fold", "task": "toy-task", "held_domain": "toy-domain"}
    with pytest.raises(RuntimeError):
        f.metric_record(fold, "F", 42, np.zeros((1, 5000), np.float32), labels, counts,
                        old=bad, independent=independent)
    assert counts["scored_prediction_records"] == 0


def test_ridge_is_not_duplicated_as_an_independent_seed():
    previous, current = [], []
    for i in range(32):
        ridge = {"fold_id": f"toy-{i}", "group": "RIDGE", "seed": None, "cells": [{"mae": .1}]}
        previous.extend([copy.deepcopy(ridge), {"fold_id": f"toy-{i}", "group": "F", "seed": 42}])
        current.extend([copy.deepcopy(ridge), {"fold_id": f"toy-{i}", "group": "F", "seed": 3407}])
    combined = f.combine_phase_records(previous, current)
    assert len(combined) == 96
    assert sum(row["group"] == "RIDGE" for row in combined) == 32
    current[0]["cells"][0]["mae"] = .2
    with pytest.raises(RuntimeError, match="RIDGE_COHORT"):
        f.combine_phase_records(previous, current)


def test_p0_failure_does_not_promote_coarse_and_p1_checks_cannot_be_averaged_away():
    result = {"seeds": [42], "gate": {"status": "FAIL", "checks": {"full_gain_vs_C": False}}}
    assert f.phase_decision("P0", result) == "STOP_NATIVE_CURVE_INFORMATION_P0"
    result = {"seeds": [42, 3407], "gate": {"status": "FAIL", "checks": {
        "full_gain_vs_C": True, "each_registered_seed_passes": False}}}
    assert f.phase_decision("P1", result) == "STOP_NATIVE_CURVE_INFORMATION_P1"
    result["gate"]["status"] = "PASS"
    with pytest.raises(RuntimeError, match="STATUS_AND_CHECKS"):
        f.phase_decision("P1", result)


def test_transaction_claim_is_exclusive_without_filesystem_io():
    class Sink(io.StringIO):
        def close(self):
            pass
    class Parent:
        def mkdir(self, **kwargs):
            pass
    class Claim:
        parent = Parent()
        claimed = False
        def open(self, mode, **kwargs):
            assert mode == "x"
            if self.claimed:
                raise FileExistsError("already claimed; no retry")
            self.claimed = True
            return Sink()
    claim = Claim()
    f._exclusive_claim(claim, {"status": "CLAIMED"})
    with pytest.raises(FileExistsError):
        f._exclusive_claim(claim, {"status": "CLAIMED"})

"""Synthetic preparation/cache checks, without real reads, fits or steps."""
from copy import deepcopy
from dataclasses import replace
import json

import numpy as np
import pytest

from scripts.hcr_v1 import data, prepare_formal as prepare, source_batches, train


def test_units_are_exact_twenty_with_private_unique_outputs():
    units = prepare._units()
    assert len(units) == len({unit["unit_id"] for unit in units}) == 20
    assert {(unit["fold"], unit["arm"], unit["seed"]) for unit in units} == {
        (fold, arm, seed) for fold in ("HUST", "Stanford_2")
        for arm in ("A00", "A10", "A01", "A11", "A_native_anchor") for seed in (42, 2024)}
    assert all(unit["output"] == "outputs/hcr_v1/P2/" + unit["unit_id"] for unit in units)


def p1_values():
    result = {"status": "PASS_HCR_P1_FUNCTIONAL_SOURCE_AND_HARDWARE", "new_formal_fits": 0,
        "outer_numeric_rows_decoded": 0, "val_numeric_rows_decoded": 0,
        "P1_weights_reusable_for_formal": False, "microbatch": 256, "query_chunk_size": 1000,
        "effective_batch": 512, "amp_fp16": True, "use_checkpoint": True,
        "optimizer_step_attempts": 44, "optimizer_steps": 44, "checkpoint_successor_equal": True,
        "resource_probes": [{"microbatch": size, "status": "PASS", "acceptable": True,
            "optimizer_updates": 0, "peak_reserved_bytes": 1024} for size in (32, 64, 128, 256)],
        "arms": {arm: {"peak_reserved_bytes": 1024} for arm in prepare.ARMS}}
    lock = {"status": "FROZEN_HCR_P1_MAX_200_UPDATES", "max_optimizer_step_attempts": 200}
    ledger = {"maximum": 200, "attempts": 44, "completed": 44, "failed": 0, "skipped": 0}
    return result, lock, ledger


def test_p1_pass_requires_actual_budget_runtime_and_restore():
    result, lock, ledger = p1_values()
    prepare._check_p1_values(result, lock, ledger)
    for key, value in (("status", "NOT_RUN"), ("microbatch", 128), ("outer_numeric_rows_decoded", 1),
                       ("checkpoint_successor_equal", False), ("P1_weights_reusable_for_formal", True)):
        changed = deepcopy(result)
        changed[key] = value
        with pytest.raises(ValueError):
            prepare._check_p1_values(changed, lock, ledger)
    with pytest.raises(ValueError, match="BUDGET"):
        prepare._check_p1_values(result, lock, {**ledger, "attempts": 201})
    changed = deepcopy(result)
    changed["resource_probes"][-1]["peak_reserved_bytes"] = 5 * 2**30
    with pytest.raises(ValueError, match="RESOURCE"):
        prepare._check_p1_values(changed, lock, ledger)


def test_finalization_metadata_retains_zero_validation_source_domain():
    roles = data.SourceRoles("HUST", (0, 1), (2,), (0, 1, 2),
        ("private0", "private1", "private2", "outer"), ("small", "large", "large", "HUST"), "split")
    metadata = prepare._fold_metadata({"HUST": roles})
    assert metadata == {"HUST": {"source_domains": ["large", "small"],
        "validation_cells": [{"battery_id": "private2", "domain": "large"}]}}
    assert prepare.canonical_sha256(metadata) == prepare.canonical_sha256(json.loads(json.dumps(metadata)))
    changed = deepcopy(metadata)
    changed["HUST"]["validation_cells"][0]["battery_id"] = "another"
    assert prepare.canonical_sha256(changed) != prepare.canonical_sha256(metadata)


def test_cache_roundtrip_has_only_source_rows_and_fingerprint(monkeypatch, tmp_path):
    monkeypatch.setattr(prepare, "ROOT", tmp_path)
    n = 2
    arrays = source_batches.SourceArrays((1, 3), np.zeros((n, 100, 3, 300), np.float32),
        np.ones((n, 100, 1), np.float32), np.ones((n, 5000), np.float32), np.ones((n, 5000), bool),
        ("source1", "source3"), ("a", "b"), np.full(n, 5000, np.int64))
    roles = data.SourceRoles("HUST", (1,), (3,), (1, 3),
        ("outer0", "source1", "outer2", "source3"), ("HUST", "a", "HUST", "b"), "split")
    entry = prepare._save_cache("HUST", arrays, roles)
    prepare._verify_cache_entry("HUST", entry)
    assert entry["fingerprint"] == train.source_arrays_fingerprint(arrays)
    assert entry["source_batteries"] == 2
    with np.load(tmp_path / entry["arrays"], allow_pickle=False) as cache:
        assert np.array_equal(cache["rows"], [1, 3])
        assert tuple(cache["names"]) == arrays.names
        assert np.array_equal(cache["Y"], arrays.Y)
    role_back = prepare._roles_from_json(json.loads((tmp_path / entry["roles"]).read_text()))
    assert role_back == roles
    with (tmp_path / entry["arrays"]).open("ab") as stream:
        stream.write(b"modified")
    with pytest.raises(ValueError, match="CACHE_CHANGED"):
        prepare._verify_cache_entry("HUST", entry)


def test_relative_paths_and_exclusive_writes_do_not_escape_or_overwrite(monkeypatch, tmp_path):
    monkeypatch.setattr(prepare, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="OUTSIDE"):
        prepare._path("../escaped.json")
    with pytest.raises(ValueError, match="RELATIVE"):
        prepare._path("C" + ":" + "\\private\\file.json")
    prepare._write_new("outputs/test.json", {"value": 1})
    with pytest.raises(FileExistsError):
        prepare._write_new("outputs/test.json", {"value": 2})
    assert json.loads((tmp_path / "outputs/test.json").read_text()) == {"value": 1}


def test_freeze_refuses_changed_prerequisite_before_model_construction(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("model initialization must not run")
    def changed(*args, **kwargs):
        raise ValueError("SOURCE_CHANGED")
    monkeypatch.setattr(prepare, "_initialization_metadata", forbidden)
    monkeypatch.setattr(prepare, "_verify_read_lock", changed)
    with pytest.raises(ValueError, match="SOURCE_CHANGED"):
        prepare.freeze()


def test_read_source_claim_is_before_any_original_source_decode(monkeypatch):
    calls = []
    monkeypatch.setattr(prepare, "_verify_read_lock", lambda **kwargs: ({}, {}))
    def fail_claim(*args, **kwargs):
        calls.append("claim")
        raise FileExistsError("already claimed")
    monkeypatch.setattr(prepare, "_write_new", fail_claim)
    monkeypatch.setattr(prepare.data, "sha", lambda path: "hash")
    monkeypatch.setattr(prepare.data, "source_roles", lambda *args: calls.append("decode"))
    with pytest.raises(FileExistsError):
        prepare.read_source()
    assert calls == ["claim"]


def test_initialization_metadata_has_trainer_compatibility_keys_without_real_models(monkeypatch):
    current = {"seed": None}
    constructions = []

    class MockParameter:
        def __init__(self, count):
            self.count = count
        def numel(self):
            return self.count

    class MockModel:
        def __init__(self, config, mode, *, bridge):
            self.seed, self.mode, self.bridge = current["seed"], mode, bridge
            constructions.append((self.seed, mode, bridge))
        def parameters(self):
            return (MockParameter(11 if self.bridge else 7),)

    def seed(value):
        current["seed"] = value

    def fingerprint(model, *, common_history=False):
        component = "history" if common_history else ("bridge" if model.bridge else "core")
        return f"mock-seed-{model.seed}-{component}"

    monkeypatch.setattr(train, "_seed_all", seed)
    monkeypatch.setattr(train, "HCRConfig", lambda: object())
    monkeypatch.setattr(train, "HCRModel", MockModel)
    monkeypatch.setattr(train, "state_fingerprint", fingerprint)
    result = prepare._initialization_metadata()
    assert len(constructions) == result["CPU_model_constructions"] == 10
    assert result["parameter_counts"] == result["parameters"] == {
        arm: 11 if arm == "A_native_anchor" else 7 for arm in prepare.ARMS}
    assert result["common_history_initial_state_sha256"] == {
        str(value): f"mock-seed-{value}-history" for value in (42, 2024)}
    for value in (42, 2024):
        for arm in prepare.ARMS:
            assert result["common_history_sha256"][str(value)][arm] == (
                result["common_history_initial_state_sha256"][str(value)])
            assert result["initial_state_sha256"][str(value)][arm] == (
                f"mock-seed-{value}-{'bridge' if arm == 'A_native_anchor' else 'core'}")
    assert result["model_forwards"] == result["optimizer_updates"] == 0

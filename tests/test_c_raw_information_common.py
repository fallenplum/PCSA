"""Synthetic source-contract checks; no real arrays or optimizer updates."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/autonomous_research_20261020"))
import c_raw_information_common as common
import prepare_c_raw_information as preparation


def features():
    return np.random.default_rng(527).normal(size=(7, 670)).astype(np.float32)


def test_scaler_preserves_history_and_uses_training_only():
    train = features()
    train[:, 109] = 2.
    scaler = common.derived_scaler(train)
    transformed = common.apply_scaler(train, scaler)
    assert np.array_equal(transformed[:, :100], train[:, :100])
    assert not scaler["keep"][109]
    assert scaler["keep"][:100].all()
    assert np.allclose(transformed[:, 100:109].mean(0), 0., atol=1e-7)
    assert np.allclose(transformed[:, 100:109].std(0), 1., atol=1e-7)
    before = {key: value.copy() for key, value in scaler.items()}
    validation = features() + 100.
    common.apply_scaler(validation, scaler)
    assert all(np.array_equal(scaler[key], before[key]) for key in before)
    # Validation variation never rescues a source-constant column.
    assert np.ptp(validation[:, 109]) > 0 and not scaler["keep"][109]


def test_constant_history_column_can_drop_without_changing_other_history():
    train = features()
    train[:, 3] = 10.
    scaler = common.derived_scaler(train)
    assert not scaler["keep"][3]
    result = common.apply_scaler(train, scaler)
    assert np.array_equal(result[:, :100], train[:, :100])
    train[:, :100] = 0.
    with pytest.raises(RuntimeError, match="ALL_HISTORY_COLUMNS"):
        common.derived_scaler(train)


@pytest.mark.parametrize("wrong", [np.zeros((3, 669), np.float32),
                                     np.zeros((3, 670), np.float64),
                                     np.zeros((1, 670), np.float32)])
def test_scaler_rejects_wrong_schema(wrong):
    with pytest.raises(RuntimeError): common.derived_scaler(wrong)


def test_nonfinite_features_fail_closed():
    train = features()
    scaler = common.derived_scaler(train)
    train[0, 1] = np.nan
    with pytest.raises(RuntimeError): common.derived_scaler(train)
    with pytest.raises(RuntimeError): common.apply_scaler(train, scaler)


def test_unit_list_has_exact_source_budget_and_initial_common_head():
    units = common.units()
    assert len(units) == len({item["unit_id"] for item in units}) == 32
    assert {item["seed"] for item in units} == {42, 3407}
    assert {item["group"] for item in units} == {"H", "HM", "HMR", "HMRD"}
    for seed in common.SEEDS:
        identities = [common.initial_identity(d, seed) for d in common.DIMENSIONS.values()]
        assert len({item["head_sha256"] for item in identities}) == 1
        assert all(abs(item["parameters"] - 93344) / 93344 <= .005 for item in identities)
        assert len({item["state_sha256"] for item in identities}) == 4


def test_inner_outer_unregistered_paths_rejected_before_data_access(monkeypatch):
    def forbidden(*args, **kwargs): raise AssertionError("Data access is forbidden")
    monkeypatch.setattr(np, "load", forbidden)
    for role in ("inner", "outer", "test", "../val"):
        with pytest.raises(RuntimeError, match="ONLY_REGISTERED_SOURCE_TRAIN_VAL"):
            preparation.load_role({}, common.TASKS[0], role)
    with pytest.raises(RuntimeError, match="ONLY_REGISTERED_SOURCE_TRAIN_VAL"):
        preparation.load_role({}, "unregistered", "train")
    unit = {"unit_id": "fake", "task": "outer", "group": "H", "seed": 42}
    with pytest.raises(RuntimeError): common.load_unit_data({"units": []}, unit)
    with pytest.raises(RuntimeError): common.build_for_unit({"units": []}, unit)


def test_legacy_source_path_refuses_inner_or_escape(tmp_path):
    task = common.TASKS[0]
    entry = {"train": {"path": f"{task}/train.npz"}}
    assert common.old.source_path(tmp_path, task, "train", entry) == tmp_path / task / "train.npz"
    entry["train"]["path"] = f"{task}/inner.npz"
    with pytest.raises(RuntimeError): common.old.source_path(tmp_path, task, "train", entry)
    entry["train"]["path"] = "../train.npz"
    with pytest.raises(RuntimeError): common.old.source_path(tmp_path, task, "train", entry)


def test_derived_cache_retains_anchor_targets_and_shared_support(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "PRIVATE", tmp_path)
    unit = common.units()[0]
    directory = tmp_path / "data" / unit["task"]
    directory.mkdir(parents=True)
    (directory / "derived_scaler.npz").write_bytes(b"synthetic_scaler_only")
    (directory / "original_C_scaler.json").write_text("{}", encoding="utf-8")
    task = {"task": unit["task"], "group_columns": {"H": list(range(100))}, "roles": {},
            "derived_scaler_sha256": common.sha(directory / "derived_scaler.npz"),
            "original_C_scaler_sha256": common.sha(directory / "original_C_scaler.json")}
    for role in ("train", "val"):
        history = np.random.default_rng(49).normal(size=(2, 100)).astype(np.float32)
        values = {"S": history, "soh_encoded": history + .5, "z100": history[:, -1] + .5,
                  "target": np.zeros((2, 5000), np.float32), "mask": np.ones((2, 5000), bool),
                  "ids": np.array([role + "_a", role + "_b"]), "domains": np.array(["d", "d"]),
                  "features": np.tile(history, (1, 7))[:, :670]}
        np.savez(directory / f"{role}.npz", **values)
        task["roles"][role] = {"count": 2, "sha256": common.sha(directory / f"{role}.npz")}
    lock = {"units": common.units(), "input_manifest": [task]}
    train, val = common.load_unit_data(lock, unit)
    assert train["S"].shape == val["S"].shape == (2, 100)
    assert np.array_equal(train["S"], val["S"])
    assert np.array_equal(train["z100"], train["soh_encoded"][:, -1])
    assert np.array_equal(train["target"], val["target"])
    assert np.array_equal(train["mask"], val["mask"])
    assert train["role"] == "source-train" and val["role"] == "source-val"
    (directory / "derived_scaler.npz").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="LOCKED_LOCAL_SCALER_COPY_CHANGED"):
        common.load_unit_data(lock, unit)

"""Artificial arrays/manual statistics only; no data IO, fit, torch or optimizer."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from scripts.autonomous_research_20261020 import native_curve_prefix_features as f


def prefix(identity="synthetic-a", role="fit", *, missing=False):
    record = np.arange(100, dtype=np.float32)
    coordinate = np.arange(150, dtype=np.float32)
    raw = np.broadcast_to(record[:, None, None, None] * np.float32(.03)
                          + coordinate[None, None, None, :] * np.float32(.01),
                          (100, 2, 3, 150)).copy()
    point = np.full((100, 2, 150), not missing, dtype=np.bool_)
    real = (np.float32(1.) - record * np.float32(.001)).astype(np.float32)
    return {"battery_id": identity, "fold_role": role, "RAW": raw,
            "point_valid": point,
            "coverage": point.reshape(100, 2, 15, 10).mean(-1).astype(np.float32),
            "soh_real": real,
            "soh_encoded": ((real - np.float32(.8)) / np.float32(.2)).astype(np.float32)}


def scaler():
    upstream, _ = f.reference._pure_modules()
    # Hand-written fixtures: these statistics are not fitted to any array.
    return {"fit_role": "train", "rules": upstream.C_RULES["version"],
            "train_ids_sha256": "ab" * 32, "soh_mean": .91, "soh_std": .07,
            "raw_mean": [[.2, .4, .6], [.8, 1., 1.2]],
            "raw_std": [[.3, .5, .7], [.9, 1.1, 1.3]],
            "raw_count": [[300, 300, 300], [300, 300, 300]], "std_floor": 1e-6}


def test_exact_upstream_values_and_old_history_anchor_without_any_fit(monkeypatch):
    supplied = scaler()
    upstream, _ = f.reference._pure_modules()
    def forbidden(*args, **kwargs):
        raise AssertionError("No source or derived statistical fit is allowed")
    monkeypatch.setattr(upstream, "fit_source_scaler", forbidden)
    monkeypatch.setattr(f.reference, "fit_training_prefixes", forbidden)
    rows = [prefix(), prefix("synthetic-b", "held")]
    got = f.transform_native_prefixes(rows, supplied)
    direct = [upstream.apply_source_scaler(row, supplied) for row in rows]
    assert set(got) == set(f.OUTPUT_FIELDS)
    for key in f.OUTPUT_FIELDS:
        assert np.array_equal(got[key], np.stack([r[key] for r in direct]))
    derived = {"source_scaler": supplied, "derived_mean": np.zeros(400, np.float64),
               "derived_std": np.ones(400, np.float64), "keep": np.ones(400, bool)}
    old = f.reference.transform_prefixes(rows, derived)
    for key in ("S", "soh_encoded", "z100"):
        assert np.array_equal(got[key], old[key])
    assert np.array_equal(got["S"], old["features"][:, :100])
    assert np.array_equal(got["z100"], rows[0]["soh_encoded"][99:100].repeat(2))


def test_shapes_exact_dtypes_and_input_scaler_immutability():
    rows, supplied = [prefix()], scaler()
    before_rows, before_scaler = copy.deepcopy(rows), copy.deepcopy(supplied)
    got = f.transform_native_prefixes(rows, supplied)
    shapes = {"RAW": (1, 100, 2, 3, 150), "point_valid": (1, 100, 2, 150),
              "coverage": (1, 100, 2, 15), "S": (1, 100),
              "soh_encoded": (1, 100), "z100": (1,)}
    for key, shape in shapes.items():
        assert got[key].shape == shape
        assert got[key].dtype == (np.bool_ if key == "point_valid" else np.float32)
    assert supplied == before_scaler
    for key in f.reference.PREFIX_FIELDS:
        assert np.array_equal(rows[0][key], before_rows[0][key])
        if key in got:
            assert not np.shares_memory(rows[0][key], got[key])
    got["RAW"][:] = -123
    got["S"][:] = 123
    got["soh_encoded"][:] = 456
    got["point_valid"][:] = False
    for key in f.reference.PREFIX_FIELDS:
        assert np.array_equal(rows[0][key], before_rows[0][key])
    assert supplied == before_scaler


@pytest.mark.parametrize("fully_missing", [False, True])
def test_masked_nan_infinity_and_all_missing_are_safe(fully_missing):
    row = prefix(missing=fully_missing)
    if not fully_missing:
        row["point_valid"][:8, :, ::2] = False
    row["coverage"] = row["point_valid"].reshape(100, 2, 15, 10).mean(-1).astype(np.float32)
    observed = np.broadcast_to(row["point_valid"][:, :, None, :], row["RAW"].shape)
    row["RAW"][~observed] = np.nan
    row["RAW"][0, 0, :, 0] = np.inf
    before = row["RAW"].copy()
    got = f.transform_native_prefixes([row], scaler())
    assert np.isfinite(got["RAW"]).all()
    assert (got["RAW"][0][~observed] == 0).all()
    assert np.array_equal(row["RAW"], before, equal_nan=True)
    assert np.array_equal(got["z100"], got["soh_encoded"][:, 99])
    if fully_missing:
        assert not got["RAW"].any()
        assert not got["coverage"].any()
        assert np.isfinite(got["S"]).all()


def test_extra_future_metadata_and_clock_fields_are_not_read():
    class Poison:
        def __array__(self, *args, **kwargs):
            raise AssertionError("Unapproved future/clock/identity metadata decoded")
    a = prefix()
    baseline = f.transform_native_prefixes([a], scaler())
    for key in ("target", "future_RAW", "future_mask", "future_length", "grid_time",
                "domain", "chemistry", "EOL", "source_target"):
        a[key] = Poison()
    changed = f.transform_native_prefixes([a], scaler())
    for key in baseline:
        assert np.array_equal(baseline[key], changed[key])
    a["battery_id"] = "synthetic-renamed"
    a["fold_role"] = "selection"
    renamed = f.transform_native_prefixes([a], scaler())
    assert all(np.array_equal(changed[key], renamed[key]) for key in changed)


@pytest.mark.parametrize("field", f.reference.PREFIX_FIELDS)
def test_missing_required_prefix_field_fails(field):
    row = prefix()
    del row[field]
    with pytest.raises(f.ReferenceContextError, match="MISSING_PREFIX_FIELD"):
        f.transform_native_prefixes([row], scaler())


@pytest.mark.parametrize("length", [99, 101])
def test_exact_100_record_schema_fails_for_other_lengths(length):
    row = prefix()
    row["RAW"] = np.resize(row["RAW"], (length, 2, 3, 150))
    with pytest.raises(f.ReferenceContextError, match="EXPECTED_RAW_100"):
        f.transform_native_prefixes([row], scaler())


@pytest.mark.parametrize("field,value,message", [
    ("fit_role", "held", "RULES_MISMATCH"),
    ("rules", "unregistered", "RULES_MISMATCH"),
    ("train_ids_sha256", "x" * 64, "SHA256_REQUIRED"),
    ("train_ids_sha256", "ab" * 31, "SHA256_REQUIRED"),
    ("raw_std", [[0., .5, .7], [.9, 1.1, 1.3]], "RAW_STATISTICS"),
    ("raw_std", [[np.nan] * 3] * 2, "RAW_STATISTICS"),
    ("raw_mean", [[np.inf] * 3] * 2, "RAW_STATISTICS"),
    ("raw_mean", [[1e300] * 3] * 2, "FINITE_FLOAT32"),
    ("raw_count", [[-1] * 3] * 2, "RAW_STATISTICS"),
    ("raw_count", [[3.] * 3] * 2, "RAW_STATISTICS"),
    ("soh_std", 0., "CAPACITY_STATISTICS"),
    ("soh_std", True, "NUMERIC_SCALARS"),
    ("soh_mean", "0.9", "NUMERIC_SCALARS"),
    ("soh_mean", np.nan, "CAPACITY_STATISTICS"),
    ("std_floor", 1e-4, "CAPACITY_STATISTICS"),
])
def test_invalid_source_identity_or_scale_fails(field, value, message):
    supplied = scaler()
    supplied[field] = value
    with pytest.raises(f.ReferenceContextError, match=message):
        f.transform_native_prefixes([prefix()], supplied)


def test_extra_scaler_fields_or_derived_scaler_are_rejected():
    supplied = scaler()
    supplied["future_mean"] = 5.
    with pytest.raises(f.ReferenceContextError, match="EXACT_SCHEMA"):
        f.transform_native_prefixes([prefix()], supplied)
    with pytest.raises(f.ReferenceContextError, match="EXACT_SCHEMA"):
        f.transform_native_prefixes([prefix()], {"source_scaler": scaler()})


def test_observed_nan_and_invalid_mask_history_fail():
    mutations = [
        ("RAW", lambda value: np.full_like(value, np.nan), "OBSERVED_RAW"),
        ("point_valid", lambda value: value.astype(np.int8), "BOOLEAN"),
        ("coverage", lambda value: value * np.float32(.8), "COVERAGE"),
        ("soh_encoded", lambda value: value + np.float32(.1), "AFFINE"),
        ("soh_real", lambda value: np.full_like(value, np.nan), "CAPACITY"),
    ]
    for field, operation, message in mutations:
        row = prefix()
        row[field] = operation(row[field])
        with pytest.raises(f.ReferenceContextError, match=message):
            f.transform_native_prefixes([row], scaler())


def test_duplicate_or_invalid_identity_role_and_empty_rows_fail():
    for rows, message in [([], "NONEMPTY"), ([prefix(), prefix()], "DUPLICATE"),
                          ([prefix(role="outer")], "ROLE"),
                          ([prefix(identity="")], "BATTERY_ID")]:
        with pytest.raises(f.ReferenceContextError, match=message):
            f.transform_native_prefixes(rows, scaler())


def test_no_data_file_io_after_pure_code_binding(monkeypatch):
    supplied = scaler()
    modules = f.reference._pure_modules()
    monkeypatch.setattr(f.reference, "_pure_modules", lambda: modules)
    def forbidden(*args, **kwargs):
        raise AssertionError("Data IO or fitting is forbidden")
    monkeypatch.setattr(np, "load", forbidden)
    monkeypatch.setattr(np, "save", forbidden)
    monkeypatch.setattr(np, "savez", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(Path, "read_bytes", forbidden)
    monkeypatch.setattr(Path, "read_text", forbidden)
    monkeypatch.setattr(modules[0], "fit_source_scaler", forbidden)
    got = f.transform_native_prefixes([prefix()], supplied)
    assert np.isfinite(got["RAW"]).all()

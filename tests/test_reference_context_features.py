"""Artificial prefix arrays only; no real caches, labels, fit, or optimizer."""
import copy
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest


PATH = Path(__file__).resolve().parents[1] / "scripts/autonomous_research_20261020/reference_context_features.py"
SPEC = importlib.util.spec_from_file_location("reference_context_features_tested", PATH)
f = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(f)


def row(uid="a", role="fit", offset=0., missing=False):
    t = np.arange(100, dtype=np.float32)
    p = np.arange(150, dtype=np.float32)
    raw = np.broadcast_to(t[:, None, None, None] * .03 + p[None, None, None, :] * .01,
                          (100, 2, 3, 150)).copy()
    raw += np.float32(offset)
    point = np.full((100, 2, 150), not missing, dtype=bool)
    real = (1. + np.float32(offset) * .001 - t * np.float32(.001)).astype(np.float32)
    return {"battery_id": uid, "fold_role": role, "RAW": raw,
            "point_valid": point,
            "coverage": point.reshape(100, 2, 15, 10).mean(-1).astype(np.float32),
            "soh_real": real, "soh_encoded": ((real - np.float32(.8)) / np.float32(.2)).astype(np.float32)}


def test_frozen_sources_and_exact_old_hmr400_comparison():
    rows = [row("a"), row("b", offset=2.)]
    scaler = f.fit_training_prefixes(rows)
    up, old = f._pure_modules()
    assert hashlib.sha256(f.SOURCE_PATH.read_bytes()).hexdigest() == f.SOURCE_SHA256
    assert hashlib.sha256(f.SUMMARY_PATH.read_bytes()).hexdigest() == f.SUMMARY_SHA256
    direct_scaler = up.fit_source_scaler(rows, [r["battery_id"] for r in rows])
    assert scaler["source_scaler"] == direct_scaler
    standardized = [up.apply_source_scaler(r, direct_scaler) for r in rows]
    raw = {key: np.stack([r[key] for r in standardized]) for key in ("RAW", "point_valid", "coverage", "S")}
    expected = old.extract_features(raw["RAW"], raw["point_valid"], raw["coverage"], raw["S"])["HMR"]
    expected = ((expected.astype(np.float64) - scaler["derived_mean"]) / scaler["derived_std"]).astype(np.float32)
    actual = f.transform_prefixes(rows, scaler)
    assert np.array_equal(actual["features"], expected)
    assert actual["features"].shape == (2, 400)
    assert np.array_equal(actual["features"][:, :100], actual["S"])
    assert np.array_equal(actual["z100"], actual["soh_encoded"][:, 99])
    assert all(v.dtype == np.float32 for v in actual.values())
    assert scaler["derived_mean"].dtype == scaler["derived_std"].dtype == np.float64
    assert scaler["keep"].dtype == np.bool_


def test_scaler_fit_role_identity_and_source_hash_guards(tmp_path, monkeypatch):
    for role in ("selection", "held", "source-train"):
        with pytest.raises(f.ReferenceContextError, match="ROLE"):
            f.fit_training_prefixes([row(role=role)])
    with pytest.raises(f.ReferenceContextError, match="DUPLICATE"):
        f.fit_training_prefixes([row(), row()])
    bad = tmp_path / "bad_hcld_data.py"
    bad.write_text("raise AssertionError('must not import changed code')", encoding="utf-8")
    monkeypatch.setattr(f, "SOURCE_PATH", bad)
    with pytest.raises(f.ReferenceContextError, match="SHA256"):
        f.fit_training_prefixes([row()])


def test_masked_nan_safe_and_fixed_first_five_reference_no_valid_backfill():
    a, b = row("a", missing=True), row("b", offset=1.)
    a["RAW"][:] = np.nan
    a["point_valid"][5:] = True
    a["RAW"][5:] = 7.
    a["coverage"] = a["point_valid"].reshape(100, 2, 15, 10).mean(-1).astype(np.float32)
    before = a["RAW"].copy()
    scaler = f.fit_training_prefixes([a, b])
    result = f.transform_prefixes([a], scaler)
    assert all(np.isfinite(v).all() for v in result.values())
    assert np.array_equal(a["RAW"], before, equal_nan=True)
    up, old = f._pure_modules()
    standardized = up.apply_source_scaler(a, scaler["source_scaler"])
    expected = old.extract_features(*(standardized[k][None] for k in ("RAW", "point_valid", "coverage", "S")))["HMR"]
    assert not expected[0, 310:].any()  # No reference among the fixed first five slots.
    expected = ((expected.astype(np.float64) - scaler["derived_mean"]) / scaler["derived_std"]).astype(np.float32)
    assert np.array_equal(result["features"], expected)


def test_selection_held_changes_cannot_mutate_fit_statistics_or_train_features():
    fit_rows = [row("a"), row("b", offset=2.)]
    scaler = f.fit_training_prefixes(fit_rows)
    before_scaler = copy.deepcopy(scaler)
    before = f.transform_prefixes(fit_rows, scaler)
    held = row("c", role="held", offset=900.)
    selection = row("d", role="selection", offset=-50.)
    f.transform_prefixes([held, selection], scaler)
    after = f.transform_prefixes(fit_rows, scaler)
    assert scaler["source_scaler"] == before_scaler["source_scaler"]
    for key in ("derived_mean", "derived_std", "keep"):
        assert np.array_equal(scaler[key], before_scaler[key])
    for key in before:
        assert np.array_equal(before[key], after[key])
    assert f.fit_training_prefixes(fit_rows)["source_scaler"] == before_scaler["source_scaler"]


def test_no_future_or_identity_output_and_h_never_restandardized():
    class Poison:
        def __array__(self, *args, **kwargs):
            raise AssertionError("future value decoded")
    rows = [row("a"), row("b", offset=2.)]
    for r in rows:
        r["target"] = Poison()
        r["future_RAW"] = Poison()
        r["domain"] = "never a deployment feature"
    scaler = f.fit_training_prefixes(rows)
    result = f.transform_prefixes(rows, scaler)
    assert set(result) == {"S", "features", "soh_encoded", "z100"}
    assert np.array_equal(scaler["derived_mean"][:100], np.zeros(100))
    assert np.array_equal(scaler["derived_std"][:100], np.ones(100))
    assert np.array_equal(result["features"][:, :100], result["S"])
    assert not scaler["keep"][100:310].any()  # All support columns are constant in these fixtures.
    assert (scaler["derived_std"][~scaler["keep"]] == 1.).all()


def test_schema_dtype_coverage_capacity_encoding_and_observed_nan_rejected():
    changes = [
        ("RAW", lambda v: v.astype(np.float64), "FLOAT32"),
        ("RAW", lambda v: np.concatenate((v, v[:1])), "EXPECTED_RAW"),
        ("point_valid", lambda v: v.astype(np.int8), "BOOLEAN"),
        ("coverage", lambda v: v * np.float32(.9), "COVERAGE"),
        ("soh_encoded", lambda v: v + np.float32(.1), "AFFINE"),
        ("soh_real", lambda v: np.full_like(v, np.nan), "CAPACITY"),
    ]
    for key, transform, message in changes:
        r = row()
        r[key] = transform(r[key])
        with pytest.raises(f.ReferenceContextError, match=message):
            f.fit_training_prefixes([r])
    r = row()
    r["RAW"][0, 0, 0, 0] = np.nan
    with pytest.raises(f.ReferenceContextError, match="OBSERVED_RAW"):
        f.fit_training_prefixes([r])


def test_scaler_roundtrip_restores_exact_outputs_and_invalid_scaler_fails(tmp_path):
    import json
    rows = [row("a"), row("b", offset=2.)]
    scaler = f.fit_training_prefixes(rows)
    path = tmp_path / "derived.npz"
    np.savez(path, **{k: scaler[k] for k in ("derived_mean", "derived_std", "keep")})
    with np.load(path, allow_pickle=False) as values:
        restored = {k: values[k] for k in values.files}
    restored["source_scaler"] = json.loads(json.dumps(scaler["source_scaler"]))
    before, after = f.transform_prefixes(rows, scaler), f.transform_prefixes(rows, restored)
    assert all(np.array_equal(before[k], after[k]) for k in before)
    bad = copy.deepcopy(restored)
    bad["derived_mean"][0] = 1.
    with pytest.raises(f.ReferenceContextError, match="RESTANDARDIZED"):
        f.transform_prefixes(rows, bad)


def test_observations_reference_changes_affect_reference_but_not_h():
    train = [row("a"), row("b", offset=2.)]
    scaler = f.fit_training_prefixes(train)
    original = row("held", role="held", offset=1.)
    changed = copy.deepcopy(original)
    changed["RAW"][:5] += np.float32(3.)
    a, b = f.transform_prefixes([original], scaler), f.transform_prefixes([changed], scaler)
    assert np.array_equal(a["S"], b["S"])
    assert np.array_equal(a["features"][:, :310], b["features"][:, :310])
    assert not np.array_equal(a["features"][:, 310:], b["features"][:, 310:])


def test_native_valid_float64_capacity_can_round_to_float32_threshold():
    # Upstream accepts the original float64 value before saving float32.
    native_valid = np.nextafter(np.float64(.01), np.float64(np.inf))
    assert native_valid > np.float64(.01)
    saved = np.float32(native_valid)
    assert saved == np.float32(.01)
    r = row()
    r["soh_real"][:] = saved
    r["soh_encoded"] = ((r["soh_real"] - np.float32(.8)) / np.float32(.2)).astype(np.float32)
    scaler = f.fit_training_prefixes([r])
    transformed = f.transform_prefixes([r], scaler)
    assert np.isfinite(transformed["features"]).all()
    assert transformed["z100"][0] == r["soh_encoded"][99]
    # Below-threshold cached values still fail; source validity itself is
    # established by the separately bound native provenance, not by this API.
    r["soh_real"][:] = np.nextafter(saved, np.float32(-np.inf))
    r["soh_encoded"] = ((r["soh_real"] - np.float32(.8)) / np.float32(.2)).astype(np.float32)
    with pytest.raises(f.ReferenceContextError, match="CAPACITY"):
        f.fit_training_prefixes([r])

"""Artificial C-prefix feature contracts only; no data, fitting, or models."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest


P = Path(__file__).resolve().parents[1] / "scripts/autonomous_research_20261020/c_raw_information_features.py"
SPEC = importlib.util.spec_from_file_location("c_raw_information_features_artificial", P)
f = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(f)


def fixture(n=1, valid=True):
    raw = np.zeros((n, 100, 2, 3, 150), dtype=np.float32)
    point = np.full((n, 100, 2, 150), valid, dtype=bool)
    s = np.broadcast_to(np.arange(100, dtype=np.float32), (n, 100)).copy()
    return raw, point, coverage(point), s


def coverage(point):
    return point.reshape(len(point), 100, 2, 15, 10).mean(-1).astype(np.float32)


def parts(result):
    return result["HM"][:, 100:], result["HMR"][:, 310:], result["HMRD"][:, 400:]


def test_dimensions_shared_prefix_and_explicit_coverage_block_layout():
    raw, point, cov, s = fixture(2)
    out = f.extract_features(raw, point, cov, s)
    assert set(out) == {"H", "HM", "HMR", "HMRD"}
    for name, width in (("H", 100), ("HM", 310), ("HMR", 400), ("HMRD", 670)):
        assert out[name].shape == (2, width) and out[name].dtype == np.float32
        assert np.array_equal(out[name][:, :100], s)
    assert np.array_equal(out["HMR"][:, :310], out["HM"])
    assert np.array_equal(out["HMRD"][:, :400], out["HMR"])
    m, r, d = parts(out)
    assert np.array_equal(m[:, :90], np.ones((2, 90)))
    assert np.array_equal(m[:, 90:120], np.zeros((2, 30)))
    assert np.array_equal(m[:, 120:], np.ones((2, 90)))
    assert not r.any() and not d.any()
    out["H"][0, 0] = -100
    assert s[0, 0] == 0  # No returned writable view of the input.


def test_invalid_raw_is_masked_before_arithmetic_and_not_mutated():
    raw, point, _, s = fixture(valid=False)
    raw[:] = np.nan
    raw[:, :, 1] = np.inf
    point[:, [0, 99], 0, :10] = True
    raw[:, [0, 99], 0, :, :10] = 0.
    before = raw.copy()
    out = f.extract_features(raw, point, coverage(point), s)
    assert all(np.isfinite(value).all() for value in out.values())
    assert np.array_equal(raw, before, equal_nan=True)
    m, r, d = parts(out)
    assert m[0, 0] == pytest.approx(.02)
    assert m[0, 30] == pytest.approx(.2)
    assert m[0, 60] == pytest.approx(.1)
    assert m[0, 120] == 1.
    assert not r.any() and not d.any()


def test_no_early_reference_never_borrows_first_later_valid_records():
    raw, point, _, s = fixture(valid=False)
    point[:, 5:] = True
    raw[:, 5:] = 7.
    out = f.extract_features(raw, point, coverage(point), s)
    m, r, d = parts(out)
    assert np.allclose(m[:, :30], .95)
    assert not m[:, 30:60].any()
    assert np.allclose(m[:, 60:90], 1.)
    assert (m[:, 90:120] > 0).all()
    assert not m[:, 120:].any()  # No reference/comparable-point support.
    assert not r.any() and not d.any()


def test_record_bin_means_and_ols_use_actual_indices_and_supported_records():
    raw, point, _, s = fixture(valid=False)
    for t in (0, 4, 50, 99):
        point[:, t, 0, :10] = True
        raw[:, t, 0, :, :10] = float(t)
    m, r, d = parts(f.extract_features(raw, point, coverage(point), s))
    assert r[0, 0] == 2.  # first five fixed slots: values 0,4 -> winsor mean 2.
    assert d[0, 0] == pytest.approx(36.25)
    assert d[0, 90] == pytest.approx(97.)
    assert d[0, 180] == pytest.approx(1.)
    assert not d[0, 1:15].any()  # Unsupported neighboring patch remains zero.
    expected_cov_slope = sum((t - 49.5) * (1. if t in (0, 4, 50, 99) else 0.) for t in range(100)) / sum((t - 49.5) ** 2 for t in range(100))
    assert m[0, 90] == pytest.approx(expected_cov_slope)


def test_reference_is_winsorized_per_point_before_patch_averaging():
    raw, point, _, s = fixture(valid=False)
    point[:, :, 0, :2] = True
    raw[:, 0, 0, :, 0] = 100.
    raw[:, 4, 0, :, 1] = 100.
    _, r, d = parts(f.extract_features(raw, point, coverage(point), s))
    assert r[0, 0] == 0.  # Each point has four zeros; pointwise q25=q75=0.
    assert d[0, 0] == 1.  # Two per-record patch means 50 among 100 records.
    # Averaging first would produce [50,0,0,0,50] and reference 20: prohibited.
    assert r[0, 0] != 20.


def test_delta_bin_mean_does_not_weight_records_by_point_count():
    raw, point, _, s = fixture(valid=False)
    point[:, 0, 0, :10] = True
    point[:, 50, 0, :1] = True
    point[:, 99, 0, :10] = True
    raw[:, 50, 0, :, :1] = 100.
    m, r, d = parts(f.extract_features(raw, point, coverage(point), s))
    assert r[0, 0] == 0.
    assert d[0, 0] == pytest.approx(100. / 3.)
    assert d[0, 90] == 0.
    assert m[0, 150] == pytest.approx(.021)


def test_single_supported_record_and_fully_missing_rows_are_retained():
    raw, point, _, s = fixture(n=2, valid=False)
    raw[0] = np.nan
    point[1, 0, 1, 20:30] = True
    raw[1, 0, 1, :, 20:30] = 7.
    out = f.extract_features(raw, point, coverage(point), s)
    m, r, d = parts(out)
    assert len(out["HMRD"]) == 2
    assert not m[0].any() and not r[0].any() and not d[0].any()
    assert r[1, 45 + 2] == 7.  # phase1, channel0, patch2.
    assert not d[1].any()  # Delta zero at the only record; slope defined zero.


def test_zero_observations_do_not_create_missingness_and_blocks_are_independent():
    raw, point, cov, s = fixture()
    good = f.extract_features(raw, point, cov, s)
    bad_point = np.zeros_like(point)
    missing = f.extract_features(raw, bad_point, coverage(bad_point), s)
    assert np.array_equal(good["H"], missing["H"])
    assert not np.array_equal(good["HM"], missing["HM"])
    assert not parts(good)[1].any() and not parts(missing)[1].any()
    changed_s = s + np.float32(3.)
    changed = f.extract_features(raw, point, cov, changed_s)
    assert np.array_equal(changed["HMRD"][:, 100:], good["HMRD"][:, 100:])


def test_absolute_reference_and_late_changes_have_separate_features_no_second_scaler():
    raw, point, cov, s = fixture(n=2)
    raw[0] = 2.
    raw[1] = 9.
    original = f.extract_features(raw, point, cov, s)
    changed_raw = raw.copy()
    changed_raw[0, 90:100] += 4.
    changed = f.extract_features(changed_raw, point, cov, s)
    assert np.array_equal(changed["HMRD"][1], original["HMRD"][1])
    m, r, d = parts(changed)
    assert np.all(r[0] == 2.) and np.all(r[1] == 9.)
    assert d[0, 0] == pytest.approx(.4) and d[0, 90] == 4.
    doubled = f.extract_features(changed_raw * 2, point, cov, s)
    assert np.array_equal(parts(doubled)[0], m)
    assert np.allclose(parts(doubled)[1], r * 2)
    assert np.allclose(parts(doubled)[2], d * 2)


@pytest.mark.parametrize("location", [(0, 0, 0, 0, 0), (0, 99, 1, 2, 149)])
def test_valid_nonfinite_raw_rejected(location):
    raw, point, cov, s = fixture()
    raw[location] = np.nan
    with pytest.raises(f.FeatureContractError, match="NONFINITE_VALID_RAW"):
        f.extract_features(raw, point, cov, s)


def test_coverage_must_match_exactly_and_history_must_be_finite():
    raw, point, cov, s = fixture()
    changed = cov.copy()
    changed[0, 0, 0, 0] = np.nextafter(np.float32(1.), np.float32(0.))
    with pytest.raises(f.FeatureContractError, match="COVERAGE_POINT_VALID_MISMATCH"):
        f.extract_features(raw, point, changed, s)
    s[0, 0] = np.inf
    with pytest.raises(f.FeatureContractError, match="NONFINITE_S"):
        f.extract_features(raw, point, cov, s)


def test_no_tail_records_wrong_dtype_or_missing_dimensions_accepted():
    raw, point, cov, s = fixture()
    with pytest.raises(f.FeatureContractError, match="N_100_2_3_150_RAW"):
        f.extract_features(np.concatenate((raw, raw[:, :1]), axis=1), point, cov, s)
    with pytest.raises(f.FeatureContractError, match="FLOAT32"):
        f.extract_features(raw.astype(np.float64), point, cov, s)
    with pytest.raises(f.FeatureContractError, match="BOOLEAN"):
        f.extract_features(raw, point.astype(np.int8), cov, s)
    with pytest.raises(f.FeatureContractError, match="POINT_VALID"):
        f.extract_features(raw, point[:, :, :1], cov, s)


def test_finite_raw_that_overflows_float32_features_is_not_silently_supported():
    raw, point, cov, s = fixture()
    raw[:, :5] = -np.finfo(np.float32).max
    raw[:, 90:] = np.finfo(np.float32).max
    with pytest.raises(f.FeatureContractError, match="NONFINITE_OUTPUT_FEATURE"):
        f.extract_features(raw, point, cov, s)

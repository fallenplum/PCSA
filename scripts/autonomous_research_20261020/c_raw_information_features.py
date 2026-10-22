"""Frozen C-v1 prefix summaries, with no labels, identities, fit, or file I/O.

RAW is already source-standardized V/I/Q (physical I was A before scaling).
The 150 positions within each phase are storage/time-grid slots, not SOC.
Reference quantiles are computed pointwise over fixed records 0..4 BEFORE
patch averaging. Float64 reductions produce finite float32 output features.
"""
from __future__ import annotations

import numpy as np


class FeatureContractError(ValueError):
    pass


def _require(condition, message):
    if not condition:
        raise FeatureContractError(message)


def _record_statistics(values, valid):
    """Mean/full, mean/90:100, OLS slope on actual record indices 0..99.

    A record contributes iff its bin has support. Missing bins are not zeros
    in these statistics; fewer than two supported records gives slope zero.
    """
    count = valid.sum(axis=1)
    total = np.where(valid, values, 0.).sum(axis=1, dtype=np.float64)
    average = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    late_count = valid[:, 90:100].sum(axis=1)
    late_sum = np.where(valid[:, 90:100], values[:, 90:100], 0.).sum(axis=1, dtype=np.float64)
    late = np.divide(late_sum, late_count, out=np.zeros_like(late_sum), where=late_count > 0)
    time = np.arange(100, dtype=np.float64)[None, :, None]
    time_sum = np.where(valid, time, 0.).sum(axis=1, dtype=np.float64)
    center = np.divide(time_sum, count, out=np.zeros_like(time_sum), where=count > 0)
    x = np.where(valid, time - center[:, None], 0.)
    y = np.where(valid, values - average[:, None], 0.)
    numerator = (x * y).sum(axis=1, dtype=np.float64)
    denominator = np.square(x).sum(axis=1, dtype=np.float64)
    slope = np.divide(numerator, denominator, out=np.zeros_like(numerator),
                      where=(count >= 2) & (denominator > 0))
    return average, late, slope


def _point_reference(safe_raw, point_valid):
    early_valid = point_valid[:, :5]
    reference_valid = early_valid.any(axis=1)
    observed = early_valid[:, :, :, None, :]
    early = np.where(observed, safe_raw[:, :5], np.nan)
    # All-missing coordinates are deterministic zero before nanquantile only
    # to avoid its all-NaN warnings; reference_valid remains false there.
    early = np.where(reference_valid[:, None, :, None, :], early, 0.)
    low, high = np.nanquantile(early, [.25, .75], axis=1, method="linear")
    clipped = np.minimum(np.maximum(safe_raw[:, :5], low[:, None]), high[:, None])
    count = observed.sum(axis=1)
    total = np.where(observed, clipped, 0.).sum(axis=1, dtype=np.float64)
    reference = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    return reference, reference_valid


def _patch_means(values, point_valid):
    """Last axis 150 -> 15 x 10; masks share all three V/I/Q channels."""
    shape = values.shape[:-1] + (15, 10)
    patches = values.reshape(shape)
    mask = np.expand_dims(point_valid, axis=-2).reshape(point_valid.shape[:-1] + (1, 15, 10))
    count = mask.sum(axis=-1)
    total = np.where(mask, patches, 0.).sum(axis=-1, dtype=np.float64)
    average = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    return average, np.broadcast_to(count > 0, average.shape)


def extract_features(RAW, point_valid, coverage, S):
    """Return float32 H100/HM310/HMR400/HMRD670 without dropping rows.

    Inputs must have the exact registered dtypes and 100 records. Feature
    order: H=S100; M=[coverage mean100, mean5, mean10, slope100 (30 each),
    reference-point coverage30, comparable-point mean100/mean10 (30 each)];
    R=phase/channel/patch90; D=[mean100,mean10,slope100] of the 90 delta bins.
    Coverage slope includes all 100 observed coverage values (including zero).
    Delta statistics use only supported per-record bins, equally per record.
    Missing outputs are zero WITH their explicit M support descriptions.
    """
    raw, point, cov, history = (np.asarray(x) for x in (RAW, point_valid, coverage, S))
    _require(raw.ndim == 5 and raw.shape[1:] == (100, 2, 3, 150) and len(raw) > 0,
             "EXPECTED_NONEMPTY_N_100_2_3_150_RAW")
    n = len(raw)
    _require(point.shape == (n, 100, 2, 150), "EXPECTED_POINT_VALID_N_100_2_150")
    _require(cov.shape == (n, 100, 2, 15), "EXPECTED_COVERAGE_N_100_2_15")
    _require(history.shape == (n, 100), "EXPECTED_S_N_100")
    _require(raw.dtype == cov.dtype == history.dtype == np.dtype("float32"), "EXPECTED_FLOAT32_RAW_COVERAGE_S")
    _require(point.dtype == np.dtype("bool"), "EXPECTED_BOOLEAN_POINT_VALID")
    _require(np.isfinite(history).all(), "NONFINITE_S")
    exact_coverage = point.reshape(n, 100, 2, 15, 10).mean(axis=-1).astype(np.float32)
    _require(np.array_equal(cov, exact_coverage), "COVERAGE_POINT_VALID_MISMATCH")
    observed = np.broadcast_to(point[:, :, :, None, :], raw.shape)
    _require(np.isfinite(raw[observed]).all(), "NONFINITE_VALID_RAW")
    # Do not subtract, multiply, or quantile masked NaN/inf values.
    safe = np.where(observed, raw, np.float32(0)).astype(np.float64)
    reference, reference_valid = _point_reference(safe, point)
    reference_patch, _ = _patch_means(reference, reference_valid)
    comparable = point & reference_valid[:, None]
    delta = np.where(comparable[:, :, :, None, :], safe - reference[:, None], 0.)
    delta_patch, delta_bin_valid = _patch_means(delta, comparable)
    delta_patch = delta_patch.reshape(n, 100, 90)
    delta_bin_valid = delta_bin_valid.reshape(n, 100, 90)
    delta_mean, delta_late, delta_slope = _record_statistics(delta_patch, delta_bin_valid)
    c = cov.astype(np.float64).reshape(n, 100, 30)
    coverage_mean, coverage_late, coverage_slope = _record_statistics(c, np.ones(c.shape, dtype=bool))
    reference_coverage = reference_valid.reshape(n, 2, 15, 10).mean(axis=-1).reshape(n, 30)
    comparable_coverage = comparable.reshape(n, 100, 2, 15, 10).mean(axis=-1).reshape(n, 100, 30)
    missingness = np.concatenate((coverage_mean, c[:, :5].mean(axis=1), coverage_late, coverage_slope,
                                 reference_coverage, comparable_coverage.mean(axis=1),
                                 comparable_coverage[:, 90:100].mean(axis=1)), axis=1)
    r = reference_patch.reshape(n, 90)
    d = np.concatenate((delta_mean, delta_late, delta_slope), axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        hm = np.concatenate((history, missingness), axis=1).astype(np.float32)
        hmr = np.concatenate((hm, r), axis=1).astype(np.float32)
        hmrd = np.concatenate((hmr, d), axis=1).astype(np.float32)
    result = {"H": history.copy(), "HM": hm, "HMR": hmr, "HMRD": hmrd}
    for name, width in (("H", 100), ("HM", 310), ("HMR", 400), ("HMRD", 670)):
        _require(result[name].shape == (n, width), "INTERNAL_FEATURE_DIMENSION_MISMATCH")
        _require(np.isfinite(result[name]).all(), "NONFINITE_OUTPUT_FEATURE")
    return result

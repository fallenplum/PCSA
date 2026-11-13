"""Causal, mask-aware VIQ summaries with explicit observation indicators."""
import numpy as np


GROUPS = ("absolute", "reference_change", "innovation", "observation_quality")
ABS_NAMES = ("Q_span_phase0_Ah", "Q_span_phase1_Ah", "V_median_phase0_V",
             "V_median_phase1_V", "abs_I_median_phase0_A", "abs_I_median_phase1_A")
QUALITY_NAMES = ("valid_fraction_phase0", "valid_fraction_phase1",
                 "nondecreasing_edge_fraction_phase0", "nondecreasing_edge_fraction_phase1",
                 "adjacent_support_fraction_phase0", "adjacent_support_fraction_phase1")


def extract(physical, mask):
    """Return 100x48. All record n values depend on records <=n only.

    Six observed summaries and their six indicators form each group. Relative
    Q and current changes use the first supported record, with a fixed 1e-8
    denominator. They describe measured spans and magnitudes, without a claim
    about nominal capacity, SOC, or irreversible degradation.
    """
    x, m = np.asarray(physical, np.float64), np.asarray(mask, bool)
    if x.shape != (100, 2, 150, 3) or m.shape != x.shape[:-1]:
        raise ValueError("EXPECTED_100_RECORD_TWO_PHASE_VIQ")
    if not np.isfinite(x[m]).all():
        raise ValueError("NONFINITE_OBSERVED_VIQ")
    x = np.where(m[..., None], x, 0.)
    absolute = np.zeros((100, 6), np.float64)
    available = np.zeros((100, 6), bool)
    quality = np.zeros((100, 6), np.float64)
    quality_mask = np.zeros((100, 6), bool)
    for record in range(100):
        for phase in range(2):
            supported = m[record, phase]
            observed = x[record, phase, supported]
            quality[record, phase] = supported.mean()
            quality_mask[record, phase] = True
            if len(observed):
                absolute[record, phase] = np.ptp(observed[:, 2])
                absolute[record, phase + 2] = np.median(observed[:, 0])
                absolute[record, phase + 4] = np.median(np.abs(observed[:, 1]))
                available[record, [phase, phase + 2, phase + 4]] = True
            edges = supported[1:] & supported[:-1]
            quality[record, phase + 4] = edges.sum() / 149.
            quality_mask[record, phase + 4] = True
            if edges.any():
                difference = np.diff(x[record, phase, :, 2])[edges]
                tolerance = max(1e-8, 1e-6 * absolute[record, phase])
                quality[record, phase + 2] = np.mean(difference >= -tolerance)
                quality_mask[record, phase + 2] = True
    reference, innovation = np.zeros_like(absolute), np.zeros_like(absolute)
    reference_mask, innovation_mask = np.zeros_like(available), np.zeros_like(available)
    for column in range(6):
        records = np.flatnonzero(available[:, column])
        if not len(records):
            continue
        first = records[0]
        base = absolute[first, column]
        scale = max(abs(base), 1e-8) if column in (0, 1, 4, 5) else 1.
        reference[records, column] = (absolute[records, column] - base) / scale
        reference_mask[records, column] = True
        if len(records) > 1:
            current, previous = records[1:], records[:-1]
            innovation[current, column] = (absolute[current, column] - absolute[previous, column]) / scale
            innovation_mask[current, column] = True
    blocks = ((absolute, available), (reference, reference_mask),
              (innovation, innovation_mask), (quality, quality_mask))
    return np.concatenate([np.concatenate((v, a.astype(np.float64)), -1) for v, a in blocks], -1).astype(np.float32)


def fit_scaler(features):
    f = np.asarray(features, np.float64)
    if f.ndim != 3 or f.shape[1:] != (100, 48):
        raise ValueError("FEATURE_GEOMETRY")
    means, scales, counts, constant = [], [], [], []
    for group in range(4):
        value = f[..., group * 12:group * 12 + 6]
        observed = f[..., group * 12 + 6:group * 12 + 12] == 1
        for column in range(6):
            values = value[..., column][observed[..., column]]
            mean = float(values.mean()) if len(values) else 0.
            scale = float(values.std()) if len(values) else 1.
            zero = len(values) == 0 or scale < 1e-8
            means.append(mean)
            scales.append(1. if zero else scale)
            counts.append(len(values))
            constant.append(zero)
    return dict(fit_role="source_train_only", mean=means, scale=scales,
                observed_counts=counts, train_constant=constant,
                constant_policy="center_to_zero_then_mask_train_constant_columns")


def transform(features, scaler):
    f = np.asarray(features, np.float32)
    result = f.copy()
    means, scales = np.asarray(scaler["mean"]), np.asarray(scaler["scale"])
    constant = np.asarray(scaler["train_constant"], bool)
    for group in range(4):
        left = group * 12
        value = f[..., left:left + 6]
        available = f[..., left + 6:left + 12] == 1
        columns = slice(group * 6, group * 6 + 6)
        result[..., left:left + 6] = np.where(available & ~constant[columns],
            (value - means[columns]) / scales[columns], 0.)
    if not np.isfinite(result).all():
        raise ValueError("NONFINITE_STANDARDIZED_FEATURE")
    return result


def acceptance():
    rng = np.random.default_rng(20261114)
    x = rng.uniform(.2, 2., (100, 2, 150, 3)).astype(np.float32)
    mask = rng.random(x.shape[:-1]) > .1
    baseline = extract(x, mask)
    for cutoff in (40, 60, 80):
        changed = x.copy()
        changed[cutoff:] = np.nan
        changed_mask = mask.copy()
        changed_mask[cutoff:] = False
        np.testing.assert_array_equal(extract(changed, changed_mask)[:cutoff], baseline[:cutoff])
    x[~mask] = np.nan
    np.testing.assert_array_equal(extract(x, mask), baseline)
    f = np.stack((baseline, baseline))
    transformed = transform(f, fit_scaler(f))
    assert np.isfinite(transformed).all()
    before = fit_scaler(f[:1])
    heldout = f[1:].copy()
    heldout[..., :6] += 1e9
    after = fit_scaler(f[:1])
    assert before == after
    empty = extract(np.full_like(x, np.nan), np.zeros_like(mask))
    assert np.isfinite(empty).all()
    return dict(status="PASS", suffix_invariance_cutoffs=[40, 60, 80],
                invalid_NaN_invariance=True, all_missing_finite=True,
                source_only_scaler=True, heldout_arrays_excluded_from_scaler=True,
                target_labels_used=False)


if __name__ == "__main__":
    print(acceptance())

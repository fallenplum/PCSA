"""Mask-aware ICA/DVA observations with versioned fail-closed qualification.

VIQ is supplied in V/A/Ah and provided-point order. Native negative Q direction
is uncertified here. This qualification cannot identify time reversal without
independent timing/direction evidence. Moving average remains the default.
"""
from __future__ import annotations

from collections import Counter
import numpy as np

VERSION = 'VIQ_PHYSICS_48_V2_GUARDED_20261114'
GROUPS = ('observed_curve', 'ICA', 'DVA', 'voltage_response_proxy')
FEATURE_NAMES = (
    ('Qspan_p0_Ah','Qspan_p1_Ah','Vspan_p0_V','Vspan_p1_V','V_at_half_throughput_p0_V','V_at_half_throughput_p1_V'),
    ('ICA_peak_relV_p0','ICA_peak_relV_p1','ICA_peak_height_p0_Ah_per_V','ICA_peak_height_p1_Ah_per_V','ICA_width_p0_V','ICA_width_p1_V'),
    ('DVA_peak_relQ_p0','DVA_peak_relQ_p1','DVA_peak_height_p0_V_per_Ah','DVA_peak_height_p1_V_per_Ah','DVA_width_p0_relQ','DVA_width_p1_relQ'),
    ('pair_gap_at_q25_V','pair_gap_at_q50_V','pair_gap_at_q75_V','pair_gap_mean_abs_V','VI_step_proxy_p0_V_per_A','VI_step_proxy_p1_V_per_A'),
)
THRESHOLDS = dict(
    minimum_segment_points=30, current_cv_max=.08, monotone_fraction=.92,
    minimum_voltage_span_V=.04, minimum_capacity_span_Ah=1e-6,
    minimum_current_A=1e-9, interpolation_points=81, moving_average_window=7,
    interior_fraction_low=.12, interior_fraction_high=.88,
    minimum_relative_prominence=.10, noise_MAD_multiplier=3.,
    current_jump_relative_max=.08, sg_window=7, sg_polyorder=2,
    noise_MAD_definition='raw_derivative_minus_SG7_poly2_high_frequency_residual',
)
DIRECTION_POLICY = 'nondecreasing_observed_Q_only;native_negative_direction_uncertified'
FLOAT32_MAX = float(np.finfo(np.float32).max)
DIAGNOSTIC_PERTURBATION = dict(seed=20261114, voltage_jitter_std_V=1e-4,
                               capacity_jitter_fraction_of_span=1e-4,
                               methods=['ma_linear', 'pchip_ma', 'pchip_sg7'])


def _runs(valid):
    valid = np.asarray(valid, bool)
    starts = np.flatnonzero(valid & ~np.r_[False, valid[:-1]])
    ends = np.flatnonzero(valid & ~np.r_[valid[1:], False]) + 1
    return list(zip(starts, ends))


def _median_abs_dev(values):
    values = np.asarray(values, np.float64)
    return float(np.median(np.abs(values - np.median(values))))


def _capacity_direction_reason(capacity):
    tolerance = max(1e-9, float(np.ptp(capacity)) * 1e-6)
    if capacity[-1] < capacity[0] - tolerance:
        return 'Q_NEGATIVE_DIRECTION_UNCERTIFIED'
    if np.any(np.diff(capacity) < -tolerance):
        return 'Q_REVERSAL_OR_RESET'
    return 'AVAILABLE'


def _segment_reason(segment, min_pts, cc_cv_max, monotone_fraction):
    if len(segment) < min_pts:
        return 'INSUFFICIENT_CONTIGUOUS_POINTS'
    if not np.isfinite(segment).all():
        return 'NONFINITE_OBSERVED_SEGMENT'
    voltage, current, capacity = segment.T
    median_current = float(np.median(np.abs(current)))
    if median_current <= THRESHOLDS['minimum_current_A']:
        return 'CURRENT_TOO_SMALL'
    if np.std(current) / (median_current + 1e-9) > cc_cv_max:
        return 'CURRENT_CV_TOO_HIGH'
    if np.ptp(voltage) < THRESHOLDS['minimum_voltage_span_V']:
        return 'INSUFFICIENT_VOLTAGE_SPAN'
    if np.ptp(capacity) < THRESHOLDS['minimum_capacity_span_Ah']:
        return 'INSUFFICIENT_CAPACITY_SPAN'
    capacity_diff = np.diff(capacity)
    direction_reason = _capacity_direction_reason(capacity)
    if direction_reason != 'AVAILABLE':
        return direction_reason
    if np.mean(capacity_diff > 0) < monotone_fraction:
        return 'Q_NOT_NEAR_MONOTONE'
    voltage_diff = np.diff(voltage)
    if max(np.mean(voltage_diff > 0), np.mean(voltage_diff < 0)) < monotone_fraction:
        return 'V_NOT_NEAR_MONOTONE'
    return 'AVAILABLE'


def _select_cc_segment(phase, valid, min_pts=30, cc_cv_max=.08, monotone_fraction=.92):
    """Split observed runs only at registered current jumps; keep original gates."""
    phase, valid = np.asarray(phase, np.float64), np.asarray(valid, bool)
    runs = _runs(valid)
    failures, candidates = [], []
    for lo, hi in runs:
        run = phase[lo:hi]
        if not np.isfinite(run).all():
            failures.append('NONFINITE_OBSERVED_SEGMENT')
            continue
        if len(run) >= min_pts and np.ptp(run[:, 2]) >= THRESHOLDS['minimum_capacity_span_Ah']:
            direction_reason = _capacity_direction_reason(run[:, 2])
            if direction_reason != 'AVAILABLE':
                failures.append(direction_reason)
                continue
        current = phase[lo:hi, 1]
        magnitude = np.maximum(np.maximum(np.abs(current[:-1]), np.abs(current[1:])), 1e-9)
        jumps = np.flatnonzero(np.abs(np.diff(current)) > THRESHOLDS['current_jump_relative_max'] * magnitude) + lo + 1
        boundaries = [lo, *jumps.tolist(), hi]
        for start, end in zip(boundaries, boundaries[1:]):
            segment = phase[start:end]
            reason = _segment_reason(segment, min_pts, cc_cv_max, monotone_fraction)
            if reason == 'AVAILABLE':
                candidates.append((float(np.ptp(segment[:, 2])), len(segment), -start, start, end))
            else:
                failures.append(reason)
    diagnostic = dict(start=-1, end=-1, valid_points=int(valid.sum()),
                      contiguous_run_count=len(runs), segment_failure_counts=dict(Counter(failures)))
    if not candidates:
        counts = Counter(failures)
        reason = counts.most_common(1)[0][0] if counts else 'NO_OBSERVED_POINTS'
        return None, dict(diagnostic, reason=reason)
    _, _, _, start, end = max(candidates)
    start, end = int(start), int(end)
    return phase[start:end], dict(diagnostic, start=start, end=end, reason='AVAILABLE')


def _clean_cc_segment(phase, valid, min_pts=30, cc_cv_max=.08, monotone_fraction=.92):
    return _select_cc_segment(phase, valid, min_pts, cc_cv_max, monotone_fraction)[0]


def _interpolation_points(axis, values):
    axis, values = np.asarray(axis, np.float64), np.asarray(values, np.float64)
    if len(axis) < 30 or not np.isfinite(axis).all() or not np.isfinite(values).all() or np.ptp(axis) <= 1e-9:
        return None
    # Geometric-axis ordering leaves the input record and point order intact.
    if axis[-1] < axis[0]:
        axis, values = axis[::-1], values[::-1]
    if np.mean(np.diff(axis) >= -1e-9) < .92:
        return None
    keep = np.r_[True, np.diff(axis) > max(1e-11, float(np.ptp(axis)) * 1e-6)]
    axis, values = axis[keep], values[keep]
    if len(axis) < 20 or np.any(np.diff(axis) <= 0):
        return None
    return axis, values


def _interp_monotone(axis, values, n=81):
    points = _interpolation_points(axis, values)
    if points is None:
        return None
    axis, values = points
    grid = np.linspace(axis[0], axis[-1], n)
    return grid, np.interp(grid, axis, values)


def _smooth(values, window=7):
    padding = window // 2
    return np.convolve(np.pad(values, (padding, padding), mode='edge'), np.ones(window) / window, mode='valid')


def _peak_details(grid, signal, noise_MAD=0., min_relative_prominence=.10):
    values = _smooth(signal, 7)
    if not np.isfinite(values).all():
        return None, 'NONFINITE_DERIVATIVE', {}
    count = len(values)
    lo, hi = int(.12 * count), int(.88 * count)
    maxima = np.flatnonzero((values[1:-1] > values[:-2]) & (values[1:-1] >= values[2:])) + 1
    maxima = maxima[(maxima >= lo) & (maxima < hi)]
    if not len(maxima):
        return None, 'NO_INTERIOR_PEAK', {}
    baseline = float(np.median(values[lo:hi]))
    candidate = int(maxima[np.argmax(values[maxima] - baseline)])
    prominence = float(values[candidate] - baseline)
    noise_floor = THRESHOLDS['noise_MAD_multiplier'] * noise_MAD
    diagnostic = dict(prominence=prominence, noise_MAD=float(noise_MAD), noise_floor=float(noise_floor))
    if prominence <= max(1e-12, min_relative_prominence * float(np.ptp(values[lo:hi]))):
        return None, 'INSUFFICIENT_PEAK_PROMINENCE', diagnostic
    if prominence <= noise_floor:
        return None, 'PEAK_BELOW_NOISE_FLOOR', diagnostic
    half = baseline + prominence / 2.
    left, right = candidate, candidate
    while left > 0 and values[left] > half:
        left -= 1
    while right < count - 1 and values[right] > half:
        right += 1
    if left == 0 or right == count - 1:
        return None, 'PEAK_WIDTH_TOUCHES_ENDPOINT', diagnostic
    result = (float(grid[candidate]), float(values[candidate]), float(grid[right] - grid[left]))
    return result, 'AVAILABLE', diagnostic


def _dominant_peak(grid, signal, min_relative_prominence=.10):
    return _peak_details(grid, signal, min_relative_prominence=min_relative_prominence)[0]


def _curve_geom(segment):
    if segment is None:
        return None
    voltage, _, capacity = segment.T
    aligned = _interp_monotone(capacity, voltage)
    if aligned is None:
        return None
    midpoint = .5 * (aligned[0][0] + aligned[0][-1])
    return float(np.ptp(capacity)), float(np.ptp(voltage)), float(np.interp(midpoint, *aligned))


def _derivative_details(segment, which, method='ma_linear'):
    if segment is None:
        return None, 'NO_QUALIFIED_CC_SEGMENT', {}
    voltage, _, capacity = segment.T
    axis, values = (voltage, capacity) if which == 'ICA' else (capacity, voltage)
    points = _interpolation_points(axis, values)
    if points is None:
        return None, 'MONOTONE_INTERPOLATION_UNAVAILABLE', {}
    axis, values = points
    grid = np.linspace(axis[0], axis[-1], THRESHOLDS['interpolation_points'])
    if method == 'ma_linear':
        sample = np.interp(grid, axis, values)
        derivative = np.gradient(_smooth(sample, 7), grid)
    else:
        from scipy.interpolate import PchipInterpolator
        sample = PchipInterpolator(axis, values, extrapolate=False)(grid)
        if method == 'pchip_ma':
            derivative = np.gradient(_smooth(sample, 7), grid)
        elif method == 'pchip_sg7':
            from scipy.signal import savgol_filter
            derivative = savgol_filter(sample, 7, 2, deriv=1, delta=float(grid[1] - grid[0]), mode='interp')
        else:
            raise ValueError('UNREGISTERED_DERIVATIVE_DIAGNOSTIC_METHOD')
    raw_derivative = np.gradient(sample, grid)
    lo, hi = int(.12 * len(grid)), int(.88 * len(grid))
    from scipy.signal import savgol_filter
    local_trend = savgol_filter(raw_derivative, 7, 2, mode='interp')
    noise = _median_abs_dev((raw_derivative - local_trend)[lo:hi])
    peak, reason, diagnostic = _peak_details(grid, np.abs(derivative), noise)
    if peak is None:
        return None, reason, diagnostic
    location, height, width = peak
    coordinate_span = float(grid[-1] - grid[0])
    result = ((location - grid[0]) / coordinate_span, height,
              width if which == 'ICA' else width / coordinate_span)
    return result, reason, diagnostic


def _derivative_peak(segment, which):
    return _derivative_details(segment, which)[0]


def compare_derivative_methods(phase, valid):
    """Source-only matched numerical comparison without method selection."""
    segment, diagnostic = _select_cc_segment(phase, valid)
    results = {}
    for method in ('ma_linear', 'pchip_ma', 'pchip_sg7'):
        results[method] = {}
        for which in ('ICA', 'DVA'):
            values, reason, quality = _derivative_details(segment, which, method)
            results[method][which] = dict(values=values, reason=reason, quality=quality)
    return dict(version=VERSION, segment=diagnostic, methods=results)


def compare_fixed_perturbations(phase, valid):
    """Apply the same registered source-only perturbations to all three methods."""
    phase, valid = np.asarray(phase, np.float64), np.asarray(valid, bool)
    rng = np.random.default_rng(DIAGNOSTIC_PERTURBATION['seed'])
    voltage_jitter, capacity_jitter = phase.copy(), phase.copy()
    voltage_jitter[valid, 0] += rng.normal(0., DIAGNOSTIC_PERTURBATION['voltage_jitter_std_V'], int(valid.sum()))
    span = float(np.ptp(phase[valid, 2])) if valid.any() else 0.
    capacity_jitter[valid, 2] += rng.normal(0., span * DIAGNOSTIC_PERTURBATION['capacity_jitter_fraction_of_span'], int(valid.sum()))
    cases = {'original': phase, 'voltage_jitter': voltage_jitter, 'capacity_jitter': capacity_jitter}
    return dict(version=VERSION, plan=dict(DIAGNOSTIC_PERTURBATION),
                cases={name: compare_derivative_methods(values, valid) for name, values in cases.items()},
                method_selection_performed=False)


def _assign_triplet(output, reasons, record, group, phase, values, reason):
    columns = (phase, 2 + phase, 4 + phase)
    if values is not None and not all(np.isfinite(value) and abs(value) <= FLOAT32_MAX for value in values):
        values, reason = None, 'FEATURE_NOT_FINITE_FLOAT32'
    reasons[record, group, list(columns)] = reason
    if values is not None:
        output[record, group, list(columns)] = values
        output[record, group, [6 + column for column in columns]] = 1.


def extract_with_diagnostics(physical, mask, *, certified_phase_soc_alignment=False,
                             certified_fast_step_response=False):
    """Return features and per-value reasons. G3 is disabled by this contract."""
    if certified_phase_soc_alignment or certified_fast_step_response:
        raise ValueError('G3_CERTIFICATION_NOT_REGISTERED_IN_FIXED_CONTRACT')
    values = np.asarray(physical, np.float64)
    original_mask = np.asarray(mask)
    if values.shape != (100, 2, 150, 3) or original_mask.shape != (100, 2, 150):
        raise ValueError('EXPECTED_VIQ_100_2_150_3_AND_MASK')
    if not np.isin(original_mask, (False, True)).all():
        raise ValueError('BINARY_POINT_MASK_REQUIRED')
    observed = original_mask.astype(bool)
    if not np.isfinite(values[observed]).all():
        raise ValueError('NONFINITE_OBSERVED_VIQ')
    values = np.where(observed[..., None], values, 0.)
    output = np.zeros((100, 4, 12), np.float32)
    reasons = np.full((100, 4, 6), 'NO_OBSERVED_POINTS', dtype='<U64')
    reasons[:, 3, :4] = 'G3_SOC_ALIGNMENT_UNCERTIFIED'
    reasons[:, 3, 4:] = 'G3_FAST_TIMING_UNCERTIFIED'
    start = np.full((100, 2), -1, np.int16)
    end = np.full_like(start, -1)
    points = observed.sum(-1).astype(np.int16)
    run_counts = np.zeros((100, 2), np.int16)
    segment_failures, peak_quality = [], []
    for record in range(100):
        for phase in range(2):
            segment, detail = _select_cc_segment(values[record, phase], observed[record, phase])
            start[record, phase], end[record, phase] = detail['start'], detail['end']
            run_counts[record, phase] = detail['contiguous_run_count']
            segment_failures.append(dict(record=record, phase=phase, **detail))
            if segment is None:
                for group in range(3):
                    _assign_triplet(output, reasons, record, group, phase, None, detail['reason'])
                continue
            geometry = _curve_geom(segment)
            _assign_triplet(output, reasons, record, 0, phase, geometry,
                            'AVAILABLE' if geometry is not None else 'MONOTONE_INTERPOLATION_UNAVAILABLE')
            for group, which in ((1, 'ICA'), (2, 'DVA')):
                peak, reason, quality = _derivative_details(segment, which)
                _assign_triplet(output, reasons, record, group, phase, peak, reason)
                peak_quality.append(dict(record=record, phase=phase, group=which, **quality))
    diagnostic = dict(version=VERSION, reasons=reasons, segment_start=start, segment_end=end,
                      valid_points=points, contiguous_run_count=run_counts,
                      segment_diagnostics=segment_failures, peak_quality=peak_quality,
                      thresholds=dict(THRESHOLDS), direction_policy=DIRECTION_POLICY,
                      G3_certified=False, model_time_input=False)
    return output.reshape(100, 48), diagnostic


def extract(physical, mask, *, certified_phase_soc_alignment=False, certified_fast_step_response=False):
    return extract_with_diagnostics(physical, mask,
        certified_phase_soc_alignment=certified_phase_soc_alignment,
        certified_fast_step_response=certified_fast_step_response)[0]


def _feature_array(features):
    values = np.asarray(features, np.float64)
    if values.ndim not in (2, 3) or values.shape[-2:] != (100, 48):
        raise ValueError('FEATURE_SHAPE_100_48_REQUIRED')
    grouped = values.reshape(*values.shape[:-1], 4, 12)
    if not np.isin(grouped[..., 6:], (0., 1.)).all():
        raise ValueError('BINARY_FEATURE_AVAILABILITY_REQUIRED')
    if not np.isfinite(grouped[..., :6][grouped[..., 6:] == 1]).all():
        raise ValueError('NONFINITE_AVAILABLE_FEATURE')
    return grouped


def fit_scaler(batch_features):
    values = np.asarray(batch_features)
    if values.ndim != 3:
        raise ValueError('EXPECTED_BATCH_100_48')
    grouped = _feature_array(values)
    medians, scales = np.zeros((4, 6)), np.ones((4, 6))
    counts = np.zeros((4, 6), np.int64)
    for group in range(4):
        for column in range(6):
            supported = grouped[:, :, group, 6 + column] == 1
            observed = grouped[:, :, group, column][supported]
            counts[group, column] = len(observed)
            if len(observed):
                medians[group, column] = np.median(observed)
                lower, upper = np.percentile(observed, (25, 75))
                scale = (upper - lower) / 1.349
                if scale > 1e-8:
                    scales[group, column] = scale
    return dict(version=VERSION, median=medians.tolist(), robust_scale=scales.tolist(),
                source_train_count=counts.tolist(), fit_role='source_train_only')


def transform(features, scaler):
    if scaler.get('version') != VERSION:
        raise ValueError('FEATURE_SCALER_VERSION_MISMATCH')
    grouped = _feature_array(features)
    median, scale = np.asarray(scaler['median'], np.float64), np.asarray(scaler['robust_scale'], np.float64)
    if median.shape != (4, 6) or scale.shape != (4, 6) or not np.isfinite(median).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('INVALID_SOURCE_FEATURE_SCALER')
    result = grouped.copy()
    observed = grouped[..., 6:] == 1
    safe = np.where(observed, grouped[..., :6], median)
    result[..., :6] = np.where(observed, (safe - median) / scale, 0.)
    if not np.isfinite(result).all() or np.any(np.abs(result) > FLOAT32_MAX):
        raise ValueError('NONFINITE_STANDARDIZED_FEATURE')
    return result.reshape(np.asarray(features).shape).astype(np.float32)


def coverage(features):
    grouped = _feature_array(features)
    return {GROUPS[group]: {'per_column_valid_fraction':
        np.mean(grouped[..., group, 6:] == 1, axis=tuple(range(grouped.ndim - 2))).tolist()}
        for group in range(4)}

"""Prefix-local VIQ response descriptors on authenticated V2-qualified segments.

Coordinates are retained records and observed charge progress. Phase roles,
SOC, physical cycle numbering and electrochemical state are not certified.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from scripts.srsr_physics_v2 import features as qualification


VERSION = 'VIQ_RESPONSE_CORE12_AREA2_SHAPE150_V1_20261114'
QUALIFICATION_SHA256 = '77d1eeb6703f83868b3e5c6c7b3600957ee6d05c5aa4a27d68f8032f789a1925'
if hashlib.sha256(Path(qualification.__file__).read_bytes()).hexdigest() != QUALIFICATION_SHA256:
    raise RuntimeError('AUTHENTICATED_V2_QUALIFICATION_SOURCE_SHA_MISMATCH')

CORE_COMPONENTS = ('observed_segment_charge_span_Ah', 'segment_energy_throughput_proxy_Wh',
                   'voltage_at_progress025_V', 'voltage_at_progress050_V',
                   'voltage_at_progress075_V', 'absolute_progress_slope_IQR_V')
CORE_NAMES = tuple(f'p{phase}_{name}' for phase in range(2) for name in CORE_COMPONENTS)
SIGNATURE_NAMES = ('S_xi', 'S_V', 'S_xi_xi', 'S_xi_V', 'S_V_xi', 'S_V_V')
SIGNATURE_AREA_NAMES = ('signed_charge_progress_area_p0_V', 'signed_charge_progress_area_p1_V')
SHAPE_CHANNELS = ('endpoint_normalized_voltage', 'current_over_segment_median_absolute_current',
                  'relative_observed_charge_progress')
GRID_POINTS = 150
ZERO_DENOMINATOR_THRESHOLD = 1e-12
DEFAULT_METHOD = 'linear_ma7'
DIAGNOSTIC_METHODS = ('linear_ma7', 'pchip_ma7', 'pchip_sg7')
PERTURBATION_PLAN = dict(seed=20261114, voltage_jitter_std_V=1e-4,
                         capacity_jitter_fraction_of_span=1e-4)
FLOAT32_MAX = float(np.finfo(np.float32).max)


def _signature_second_order(charge_progress, voltage):
    """Six nonempty tensor-signature coordinates of the observed polygonal path."""
    path = np.column_stack((charge_progress, voltage)).astype(np.float64)
    increments = np.diff(path, axis=0)
    previous = np.cumsum(increments, axis=0) - increments
    level_one = increments.sum(axis=0)
    level_two = (np.einsum('ni,nj->ij', previous, increments)
                 + .5 * np.einsum('ni,nj->ij', increments, increments))
    return np.asarray((level_one[0], level_one[1], level_two[0, 0],
                       level_two[0, 1], level_two[1, 0], level_two[1, 1]), dtype=np.float64)


def _finite_float32(values):
    return bool(np.isfinite(values).all() and np.all(np.abs(values) <= FLOAT32_MAX))


def _response_phase(phase, valid, method=DEFAULT_METHOD):
    if method not in DIAGNOSTIC_METHODS:
        raise ValueError('UNREGISTERED_RESPONSE_NUMERICAL_METHOD')
    segment, detail = qualification._select_cc_segment(phase, valid)
    if segment is None:
        return None, detail
    voltage, current, capacity = segment.T
    delta_q = float(capacity[-1] - capacity[0])
    delta_v = float(voltage[-1] - voltage[0])
    median_current = float(np.median(np.abs(current)))
    if delta_q <= ZERO_DENOMINATOR_THRESHOLD:
        return None, dict(detail, reason='RESPONSE_NONPOSITIVE_ENDPOINT_CHARGE_SPAN')
    if abs(delta_v) <= ZERO_DENOMINATOR_THRESHOLD:
        return None, dict(detail, reason='RESPONSE_ZERO_ENDPOINT_VOLTAGE_SPAN')
    if median_current <= ZERO_DENOMINATOR_THRESHOLD:
        return None, dict(detail, reason='RESPONSE_ZERO_CURRENT_NORMALIZER')
    points = qualification._interpolation_points(capacity, voltage)
    current_points = qualification._interpolation_points(capacity, current)
    if points is None or current_points is None:
        return None, dict(detail, reason='RESPONSE_MONOTONE_INTERPOLATION_UNAVAILABLE')
    axis, observed_voltage = points
    if not np.array_equal(axis, current_points[0]):
        raise RuntimeError('VOLTAGE_CURRENT_INTERPOLATION_SUPPORT_DIFFERS')
    progress = (axis - capacity[0]) / delta_q
    grid = np.linspace(0., 1., GRID_POINTS, dtype=np.float64)
    if progress[0] != 0. or progress[-1] < 1. - ZERO_DENOMINATOR_THRESHOLD:
        return None, dict(detail, reason='RESPONSE_ENDPOINT_INTERPOLATION_SUPPORT_MISSING')
    if method == 'linear_ma7':
        grid_voltage = np.interp(grid, progress, observed_voltage)
        grid_current = np.interp(grid, progress, current_points[1])
        landmarks = np.interp((.25, .5, .75), progress, observed_voltage)
    else:
        from scipy.interpolate import PchipInterpolator
        v_interpolation = PchipInterpolator(progress, observed_voltage, extrapolate=False)
        i_interpolation = PchipInterpolator(progress, current_points[1], extrapolate=False)
        grid_voltage, grid_current = v_interpolation(grid), i_interpolation(grid)
        landmarks = v_interpolation((.25, .5, .75))
    if method == 'pchip_sg7':
        from scipy.signal import savgol_filter
        slope = savgol_filter(grid_voltage, 7, 2, deriv=1,
                              delta=float(grid[1] - grid[0]), mode='interp')
    else:
        slope = np.gradient(qualification._smooth(grid_voltage, 7), grid)
    lower, upper = np.percentile(np.abs(slope), (25, 75))
    energy = float(np.sum(.5 * (voltage[1:] + voltage[:-1]) * np.diff(capacity)))
    core = np.asarray((delta_q, energy, *landmarks, upper - lower), dtype=np.float64)
    original_progress = (capacity - capacity[0]) / delta_q
    signature = _signature_second_order(original_progress, voltage)
    area = float(.5 * (signature[3] - signature[4]))
    shape = np.column_stack(((grid_voltage - voltage[0]) / delta_v,
                             grid_current / median_current, grid))
    if not all(_finite_float32(value) for value in (core, signature, shape, np.asarray(area))):
        return None, dict(detail, reason='RESPONSE_NOT_FINITE_FLOAT32')
    endpoint_area = .5 * (voltage[-1] + voltage[0]) - energy / delta_q
    identities = np.asarray((signature[0] - 1., signature[2] - .5,
                             signature[3] + signature[4] - signature[0] * signature[1],
                             signature[5] - .5 * signature[1] ** 2,
                             area - endpoint_area), dtype=np.float64)
    return dict(core=core, signature=signature, area=area, shape=shape,
                signature_identity_residuals=identities), dict(detail, reason='AVAILABLE')


def _validated_inputs(physical_viq, point_mask):
    values, original_mask = np.asarray(physical_viq, np.float64), np.asarray(point_mask)
    if values.shape != (100, 2, 150, 3) or original_mask.shape != (100, 2, 150):
        raise ValueError('EXPECTED_PHYSICAL_VIQ_100_2_150_3_AND_POINT_MASK')
    if not np.isin(original_mask, (False, True)).all():
        raise ValueError('BINARY_POINT_MASK_REQUIRED')
    observed = original_mask.astype(bool)
    if not np.isfinite(values[observed]).all():
        raise ValueError('NONFINITE_OBSERVED_PHYSICAL_VIQ')
    return np.where(observed[..., None], values, 0.), observed


def extract_response_bundle(physical_viq, point_mask):
    """Return model arrays and complete reasons without changing the raw R view."""
    values, observed = _validated_inputs(physical_viq, point_mask)
    core = np.zeros((100, 12), np.float32)
    core_mask = np.zeros_like(core, bool)
    area = np.zeros((100, 2), np.float32)
    area_mask = np.zeros_like(area, bool)
    shape = np.zeros((100, 2, 150, 3), np.float32)
    shape_mask = np.zeros((100, 2, 150), bool)
    reasons = np.full((100, 2), 'NO_OBSERVED_POINTS', dtype='<U64')
    start, end = np.full((100, 2), -1, np.int16), np.full((100, 2), -1, np.int16)
    signature = np.zeros((100, 2, 6), np.float32)
    signature_full_mask = np.zeros_like(signature, bool)
    identity_residuals = np.zeros((100, 2, 5), np.float64)
    phase_details = []
    for record in range(100):
        for phase in range(2):
            result, detail = _response_phase(values[record, phase], observed[record, phase])
            reasons[record, phase] = detail['reason']
            start[record, phase], end[record, phase] = detail['start'], detail['end']
            phase_details.append(dict(record=record, phase=phase, **detail))
            if result is None:
                continue
            columns = slice(6 * phase, 6 * (phase + 1))
            core[record, columns], core_mask[record, columns] = result['core'], True
            area[record, phase], area_mask[record, phase] = result['area'], True
            shape[record, phase], shape_mask[record, phase] = result['shape'], True
            signature[record, phase], signature_full_mask[record, phase] = result['signature'], True
            identity_residuals[record, phase] = result['signature_identity_residuals']
    diagnostics = dict(version=VERSION, qualification_source_sha256=QUALIFICATION_SHA256,
        qualification_version=qualification.VERSION, qualification_thresholds=dict(qualification.THRESHOLDS),
        core_names=list(CORE_NAMES), core_layout='phase_major_six_values_per_phase',
        core_reasons=np.repeat(reasons, 6, axis=1), phase_reason=reasons,
        signature_reasons=reasons.copy(), shape_reasons=reasons.copy(),
        segment_start=start, segment_end=end, phase_details=phase_details,
        signature_full=signature, signature_full_mask=signature_full_mask,
        signature_names=list(SIGNATURE_NAMES), signature_path='original_qualified_polygonal_xi_and_voltage_V',
        signature_identity_residuals_FP64=identity_residuals,
        signature_identity_names=['S_xi_minus_1','S_xi_xi_minus_half',
                                 'S_xi_V_plus_S_V_xi_minus_S_xi_times_S_V',
                                 'S_V_V_minus_half_S_V_squared','signed_area_minus_endpoint_energy_identity'],
        signature_retained_for_model='half_S_xi_V_minus_S_V_xi_per_phase_unit_V',
        signature_redundancy='Sxi=1;Sxixi=1/2;SV=endpoint_dV;SVV=SV^2/2;SxiV+SVxi=SV',
        signature_area_energy_identity='area=(V_end+V_start)/2-E_Q/delta_Q',
        shape_channels=list(SHAPE_CHANNELS), shape_grid_points=GRID_POINTS,
        shape_grid='uniform_charge_progress_0_to_1_not_SOC',
        exact_nonzero_normalizers=True, additive_denominator_epsilon=0.,
        zero_denominator_rejection_threshold=ZERO_DENOMINATOR_THRESHOLD,
        slope_estimator='IQR_abs_gradient_of_MA7_linear_interpolated_V_on_150_uniform_xi_points',
        computation_dtype='float64', model_arrays_dtype='float32',
        ICA_DVA_reextracted=False, raw_input_modified=False,
        coordinate='retained_record_and_charge_progress', independent_physical_state_identification=False)
    return dict(core=core, core_mask=core_mask, signature_area=area, signature_mask=area_mask,
                shape_viq=shape, shape_mask=shape_mask, diagnostics=diagnostics)


def compare_response_numerics(phase, point_mask):
    """Fixed source-only alternatives. The registered default is never selected here."""
    phase, valid = np.asarray(phase, np.float64), np.asarray(point_mask)
    if phase.shape != (150, 3) or valid.shape != (150,):
        raise ValueError('EXPECTED_ONE_PHASE_150_3_AND_MASK_150')
    if not np.isin(valid, (False, True)).all():
        raise ValueError('BINARY_POINT_MASK_REQUIRED')
    valid = valid.astype(bool)
    if not np.isfinite(phase[valid]).all():
        raise ValueError('NONFINITE_OBSERVED_PHYSICAL_VIQ')
    phase = np.where(valid[:, None], phase, 0.)
    rng = np.random.default_rng(PERTURBATION_PLAN['seed'])
    voltage_jitter, capacity_jitter = phase.copy(), phase.copy()
    voltage_jitter[valid, 0] += rng.normal(0., PERTURBATION_PLAN['voltage_jitter_std_V'], int(valid.sum()))
    span = float(np.ptp(phase[valid, 2])) if valid.any() else 0.
    capacity_jitter[valid, 2] += rng.normal(0., span * PERTURBATION_PLAN['capacity_jitter_fraction_of_span'], int(valid.sum()))
    cases = {'original': phase, 'voltage_jitter': voltage_jitter, 'capacity_jitter': capacity_jitter}
    compared = {}
    for case, values in cases.items():
        compared[case] = {}
        for method in DIAGNOSTIC_METHODS:
            result, detail = _response_phase(values, valid, method)
            compared[case][method] = dict(reason=detail['reason'], segment=detail,
                core=result['core'].tolist() if result is not None else None,
                signature_area=result['area'] if result is not None else None,
                shape_maximum_absolute_value=float(np.max(np.abs(result['shape']))) if result is not None else None)
    return dict(version=VERSION, default_method=DEFAULT_METHOD, methods=list(DIAGNOSTIC_METHODS),
                perturbation_plan=dict(PERTURBATION_PLAN), cases=compared,
                method_selection_performed=False, labels_used=False)

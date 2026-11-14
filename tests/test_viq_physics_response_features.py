import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.viq_physics_response import features
from scripts.srsr_physics_v2 import features as qualification


def phase_curve(power=2., descending=False):
    progress = np.linspace(0., 1., 150)
    voltage = 3.2 + .7 * progress + .15 * progress ** power
    if descending:
        voltage = 4.2 - .7 * progress - .15 * progress ** power
    return np.column_stack((voltage, np.full(150, -1.5 if descending else 1.5), .2 + 1.2 * progress))


def prefix_input():
    physical = np.zeros((100, 2, 150, 3), np.float64)
    physical[:, 0] = phase_curve()
    physical[:, 1] = phase_curve(descending=True)
    return physical, np.ones((100, 2, 150), bool)


def single_phase(phase, valid=None):
    physical = np.full((100, 2, 150, 3), np.nan)
    mask = np.zeros((100, 2, 150), bool)
    physical[0, 0] = phase
    mask[0, 0] = True if valid is None else valid
    return physical, mask


def assert_model_arrays_equal(first, second, stop=100):
    for name in ('core', 'core_mask', 'signature_area', 'signature_mask', 'shape_viq', 'shape_mask'):
        np.testing.assert_array_equal(first[name][:stop], second[name][:stop])


def test_qualification_source_exact_identity():
    assert hashlib.sha256(Path(qualification.__file__).read_bytes()).hexdigest() == features.QUALIFICATION_SHA256


def test_core_layout_units_shape_and_signed_signature_identities():
    physical, mask = prefix_input()
    before = physical.copy()
    bundle = features.extract_response_bundle(physical, mask)
    assert bundle['core'].shape == (100, 12)
    assert bundle['signature_area'].shape == (100, 2)
    assert bundle['shape_viq'].shape == physical.shape
    for key in ('core', 'signature_area', 'shape_viq'):
        assert bundle[key].dtype == np.float32 and np.isfinite(bundle[key]).all()
    for key in ('core_mask', 'signature_mask', 'shape_mask'):
        assert bundle[key].dtype == bool and bundle[key].all()
    for phase in range(2):
        curve = physical[0, phase]
        expected_energy = np.sum(.5 * (curve[1:, 0] + curve[:-1, 0]) * np.diff(curve[:, 2]))
        base = 6 * phase
        np.testing.assert_allclose(bundle['core'][0, base], 1.2, atol=1e-7)
        np.testing.assert_allclose(bundle['core'][0, base+1], expected_energy, rtol=1e-7)
        np.testing.assert_array_equal(bundle['shape_viq'][0, phase, [0, -1], 0], [0., 1.])
        np.testing.assert_array_equal(bundle['shape_viq'][0, phase, [0, -1], 2], [0., 1.])
        np.testing.assert_allclose(bundle['shape_viq'][0, phase, :, 1], 1. if phase == 0 else -1.)
    assert bundle['signature_area'][0, 0] > 0 and bundle['signature_area'][0, 1] < 0
    assert np.max(np.abs(bundle['diagnostics']['signature_identity_residuals_FP64'])) < 2e-14
    np.testing.assert_array_equal(physical, before)


@pytest.mark.parametrize('cutoff', (40, 60, 80, 100))
def test_prefix_suffix_isolation(cutoff):
    physical, mask = prefix_input()
    full = features.extract_response_bundle(physical, mask)
    physical[cutoff:] = np.nan
    mask[cutoff:] = False
    changed = features.extract_response_bundle(physical, mask)
    assert_model_arrays_equal(full, changed, cutoff)


@pytest.mark.parametrize('invalid_value', (np.nan, np.finfo(np.float32).max, -np.finfo(np.float32).max, np.inf))
def test_invalid_point_content_is_never_used(invalid_value):
    physical, mask = prefix_input()
    mask[:, :, 60:90] = False
    expected = features.extract_response_bundle(physical, mask)
    physical[~mask] = invalid_value
    with np.errstate(invalid='raise', over='raise', divide='raise'):
        actual = features.extract_response_bundle(physical, mask)
    assert_model_arrays_equal(expected, actual)
    start, end = actual['diagnostics']['segment_start'], actual['diagnostics']['segment_end']
    assert np.all((end <= 60) | (start >= 90))


@pytest.mark.parametrize('case', ('all_missing', 'zero_current', 'flat_Q', 'flat_V', 'reset', 'reversed', 'short_fragments', 'voltage_endpoint_zero'))
def test_unsupported_phases_fail_closed(case):
    phase, valid = phase_curve(), np.ones(150, bool)
    if case == 'all_missing':
        valid[:] = False
    elif case == 'zero_current':
        phase[:, 1] = 0.
    elif case == 'flat_Q':
        phase[:, 2] = .2
    elif case == 'flat_V':
        phase[:, 0] = 3.5
    elif case == 'reset':
        phase[75:, 2] -= .7
    elif case == 'reversed':
        phase = phase[::-1].copy()
    elif case == 'short_fragments':
        valid[::15] = False
    else:
        phase[:, 0] = 3. + .001 * np.arange(150)
        phase[-1, 0] = 3.
    result = features.extract_response_bundle(*single_phase(phase, valid))
    for name in ('core', 'core_mask', 'signature_area', 'signature_mask', 'shape_viq', 'shape_mask'):
        assert not np.any(result[name])
    reason = result['diagnostics']['phase_reason'][0, 0]
    assert reason != 'AVAILABLE'
    if case == 'reset':
        assert reason == 'Q_REVERSAL_OR_RESET'
    if case == 'reversed':
        assert reason == 'Q_NEGATIVE_DIRECTION_UNCERTIFIED'
    if case == 'voltage_endpoint_zero':
        assert reason == 'RESPONSE_ZERO_ENDPOINT_VOLTAGE_SPAN'


def test_current_step_and_reset_support_remain_original_qualified_segment():
    phase = phase_curve()
    phase[75:, 1] = 3.
    result = features.extract_response_bundle(*single_phase(phase))
    start, end = (result['diagnostics'][name][0, 0] for name in ('segment_start', 'segment_end'))
    assert end <= 75 or start >= 75
    assert np.ptp(phase[start:end, 1]) == 0
    np.testing.assert_allclose(result['core'][0, 0], phase[end-1, 2]-phase[start, 2], rtol=1e-7)
    assert result['shape_mask'][0, 0].all()
    phase[75:, 2] -= .7
    failed = features.extract_response_bundle(*single_phase(phase))
    assert not failed['core_mask'].any()


def test_capacity_and_current_common_scaling_preserves_shape_and_signature():
    physical, mask = prefix_input()
    expected = features.extract_response_bundle(physical, mask)
    changed = physical.copy()
    changed[..., 1:] *= 2.
    actual = features.extract_response_bundle(changed, mask)
    np.testing.assert_allclose(actual['signature_area'], expected['signature_area'], atol=2e-7)
    np.testing.assert_allclose(actual['shape_viq'], expected['shape_viq'], atol=2e-7)
    for phase in range(2):
        base = 6*phase
        np.testing.assert_allclose(actual['core'][:, base:base+2], expected['core'][:, base:base+2]*2, rtol=1e-7)
        np.testing.assert_allclose(actual['core'][:, base+2:base+6], expected['core'][:, base+2:base+6], atol=2e-7)


def test_voltage_affine_transformation_keeps_normalized_shape_with_correct_units():
    physical, mask = prefix_input()
    expected = features.extract_response_bundle(physical, mask)
    changed = physical.copy()
    changed[..., 0] = 2.*changed[..., 0] + 1.
    actual = features.extract_response_bundle(changed, mask)
    np.testing.assert_allclose(actual['shape_viq'], expected['shape_viq'], atol=2e-7)
    np.testing.assert_allclose(actual['signature_area'], 2.*expected['signature_area'], atol=2e-7)
    for phase in range(2):
        base=6*phase
        np.testing.assert_allclose(actual['core'][:, base+1], 2.*expected['core'][:, base+1]+expected['core'][:, base], rtol=1e-7)
        np.testing.assert_allclose(actual['core'][:, base+2:base+5], 2.*expected['core'][:, base+2:base+5]+1, rtol=1e-7)
        np.testing.assert_allclose(actual['core'][:, base+5], 2.*expected['core'][:, base+5], atol=2e-7)


def test_linear_curve_has_zero_area_without_inventing_peak_information():
    result = features.extract_response_bundle(*single_phase(phase_curve(power=1.)))
    assert result['signature_mask'][0, 0]
    assert abs(float(result['signature_area'][0, 0])) < 1e-13
    assert float(result['core'][0, 5]) < 1e-12


def test_fixed_noise_and_numerical_methods_are_explicit_without_selection():
    phase = phase_curve()
    phase[:, 0] += np.random.default_rng(20261114).normal(0., 1e-4, 150)
    result = features.compare_response_numerics(phase, np.ones(150, bool))
    assert set(result['methods']) == {'linear_ma7', 'pchip_ma7', 'pchip_sg7'}
    assert set(result['cases']) == {'original', 'voltage_jitter', 'capacity_jitter'}
    assert result['method_selection_performed'] is False
    for case in result['cases'].values():
        for method in case.values():
            assert method['reason'] == 'AVAILABLE'
            assert np.isfinite(method['core']).all()
    json.dumps(result, allow_nan=False)


def test_invalid_shapes_masks_and_observed_nan_raise():
    physical, mask = prefix_input()
    with pytest.raises(ValueError, match='EXPECTED_PHYSICAL'):
        features.extract_response_bundle(physical[:99], mask[:99])
    invalid_mask = mask.astype(int)
    invalid_mask[0, 0, 0] = 2
    with pytest.raises(ValueError, match='BINARY_POINT'):
        features.extract_response_bundle(physical, invalid_mask)
    physical[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match='NONFINITE_OBSERVED'):
        features.extract_response_bundle(physical, mask)

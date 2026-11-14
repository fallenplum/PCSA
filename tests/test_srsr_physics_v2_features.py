import numpy as np
import json
import pytest
from scripts.srsr_physics_v2.features import (
    extract, extract_with_diagnostics, fit_scaler, transform, coverage,
    compare_derivative_methods, compare_fixed_perturbations, THRESHOLDS,
)

def fixture():
    arr=np.full((100,2,150,3),np.nan)
    mask=np.zeros((100,2,150),dtype=bool)
    q=np.linspace(0,1.2,150)
    for n in range(100):
        for p in range(2):
            v=(3.2+.75*q+.025*np.sin(9*np.pi*q)) if p==0 else (4.3-.75*q+.025*np.sin(9*np.pi*q))
            arr[n,p,:,0]=v+0.0001*n
            arr[n,p,:,1]=1. if p==0 else -1.
            arr[n,p,:,2]=q
            mask[n,p,:]=True
    return arr,mask

def test_shape_and_missing():
    a,m=fixture()
    f=extract(a,m)
    assert f.shape==(100,48)
    assert np.isfinite(f).all()
    assert np.all(f.reshape(100,4,12)[:,3,6:10]==0)  # no SOC-certified polarization
    assert np.all(f.reshape(100,4,12)[:,3,10:12]==0) # no time-certified resistance

def test_prefix_invariance():
    a,m=fixture();full=extract(a,m)
    for k in (40,60,80):
        b=a.copy();bm=m.copy()
        b[k:]=np.nan;bm[k:]=False
        np.testing.assert_array_equal(extract(b,bm)[:k],full[:k])

def test_mask_cannot_peek_at_invalid_content():
    a,m=fixture();m[:10,0,30:60]=False
    b=a.copy();b[~m]=1e10
    np.testing.assert_array_equal(extract(a,m),extract(b,m))

def test_all_missing():
    a=np.full((100,2,150,3),np.nan);m=np.zeros((100,2,150),bool)
    f=extract(a,m)
    assert np.all(f==0)
    assert np.isfinite(f).all()

def test_robust_scaler():
    a,m=fixture();f=extract(a,m);two=np.stack([f,f]);s=fit_scaler(two)
    x=transform(two,s)
    assert x.shape==two.shape and np.isfinite(x).all()
    assert s['version'].startswith('VIQ_PHYSICS')
    assert 'ICA' in coverage(f)


def single_phase(phase, valid=None):
    physical = np.full((100, 2, 150, 3), np.nan)
    mask = np.zeros((100, 2, 150), bool)
    physical[0, 0] = phase
    mask[0, 0] = True if valid is None else valid
    return physical, mask


def smooth_phase():
    capacity = np.linspace(0., 1.2, 150)
    voltage = 3.2 + .75 * capacity + .025 * np.sin(9 * np.pi * capacity)
    return np.stack((voltage, np.ones(150), capacity), -1)


def test_known_smooth_signal_has_real_supported_peaks():
    physical, mask = fixture()
    features = extract(physical, mask).reshape(100, 4, 12)
    assert np.all(features[:, :3, 6:] == 1)
    assert np.all(features[:, 1:3, 2:4] > 0)


@pytest.mark.parametrize('case', ['reversed', 'reset', 'flat_voltage', 'flat_capacity', 'unordered_voltage'])
def test_unsupported_shapes_are_missing_with_specific_reasons(case):
    phase = smooth_phase()
    if case == 'reversed':
        phase = phase[::-1].copy()
        expected = 'Q_NEGATIVE_DIRECTION_UNCERTIFIED'
    elif case == 'reset':
        phase[75:, 2] -= .7
        expected = 'Q_REVERSAL_OR_RESET'
    elif case == 'flat_voltage':
        phase[:, 0] = 3.7
        expected = 'INSUFFICIENT_VOLTAGE_SPAN'
    elif case == 'flat_capacity':
        phase[:, 2] = .4
        expected = 'INSUFFICIENT_CAPACITY_SPAN'
    else:
        phase[:, 0] = np.random.default_rng(20261114).permutation(phase[:, 0])
        expected = 'V_NOT_NEAR_MONOTONE'
    features, diagnostic = extract_with_diagnostics(*single_phase(phase))
    assert np.all(features.reshape(100, 4, 12)[0, :3, 6:] == 0)
    assert diagnostic['reasons'][0, 1, 0] == expected
    assert np.isfinite(features).all()


@pytest.mark.parametrize('amplitude', [1e-4, 5e-4, 1e-3])
def test_noise_on_peak_free_linear_curve_does_not_create_ica_or_dva(amplitude):
    phase = smooth_phase()
    phase[:, 0] = 3.2 + .75 * phase[:, 2]
    phase[:, 0] += np.random.default_rng(20261114).normal(0., amplitude, 150)
    features, diagnostic = extract_with_diagnostics(*single_phase(phase))
    grouped = features.reshape(100, 4, 12)
    assert np.all(grouped[0, 0, [6, 8, 10]] == 1)
    assert np.all(grouped[0, 1:3, 6:] == 0)
    assert diagnostic['reasons'][0, 1, 0] == 'PEAK_BELOW_NOISE_FLOOR'


def test_current_step_is_never_crossed_by_selected_cc_segment():
    phase = smooth_phase()
    phase[75:, 1] = 2.
    features, diagnostic = extract_with_diagnostics(*single_phase(phase))
    start, end = diagnostic['segment_start'][0, 0], diagnostic['segment_end'][0, 0]
    assert end <= 75 or start >= 75
    assert end - start >= THRESHOLDS['minimum_segment_points']
    assert np.ptp(phase[start:end, 1]) == 0
    np.testing.assert_allclose(features[0, 0], np.ptp(phase[start:end, 2]))
    assert features[0, 0] < np.ptp(phase[:, 2])


def test_q_reset_cannot_be_hidden_at_current_step_boundary():
    phase = smooth_phase()
    phase[75:, 1] = 2.
    phase[75:, 2] -= .7
    features, diagnostic = extract_with_diagnostics(*single_phase(phase))
    assert np.all(features.reshape(100, 4, 12)[0, :3, 6:] == 0)
    assert diagnostic['reasons'][0, 1, 0] == 'Q_REVERSAL_OR_RESET'


def test_short_current_plateaus_and_mask_fragments_are_unavailable():
    phase = smooth_phase()
    phase[:, 1] = np.where((np.arange(150) // 15) % 2, 2., 1.)
    output = extract(*single_phase(phase)).reshape(100, 4, 12)
    assert np.all(output[0, :3, 6:] == 0)
    valid = np.ones(150, bool)
    valid[::15] = False
    features, diagnostic = extract_with_diagnostics(*single_phase(smooth_phase(), valid))
    assert np.all(features.reshape(100, 4, 12)[0, :3, 6:] == 0)
    assert diagnostic['reasons'][0, 0, 0] == 'INSUFFICIENT_CONTIGUOUS_POINTS'


def test_long_mask_runs_remain_separate_and_input_is_not_modified():
    phase = smooth_phase()
    valid = np.ones(150, bool)
    valid[60:90] = False
    physical, mask = single_phase(phase, valid)
    before = physical.copy()
    _, diagnostic = extract_with_diagnostics(physical, mask)
    start, end = diagnostic['segment_start'][0, 0], diagnostic['segment_end'][0, 0]
    assert end <= 60 or start >= 90
    assert mask[0, 0, start:end].all()
    np.testing.assert_array_equal(physical, before)


def test_per_value_reasons_agree_with_observation_indicators():
    features, diagnostic = extract_with_diagnostics(*fixture())
    available = features.reshape(100, 4, 12)[..., 6:] == 1
    np.testing.assert_array_equal(available, diagnostic['reasons'] == 'AVAILABLE')
    assert diagnostic['reasons'].shape == (100, 4, 6)
    assert diagnostic['segment_start'].shape == (100, 2)
    json.dumps(diagnostic['thresholds'], allow_nan=False)


def test_invalid_infinite_points_are_cleared_before_numerical_operations():
    physical, mask = single_phase(smooth_phase())
    mask[0, 0, 50:60] = False
    expected = extract(physical, mask)
    physical[~mask] = np.inf
    with np.errstate(invalid='raise', over='raise', divide='raise'):
        np.testing.assert_array_equal(extract(physical, mask), expected)


def test_nonfinite_observed_value_and_invalid_masks_fail_closed():
    physical, mask = single_phase(smooth_phase())
    physical[0, 0, 25, 0] = np.nan
    with pytest.raises(ValueError, match='NONFINITE_OBSERVED'):
        extract(physical, mask)
    physical, mask = single_phase(smooth_phase())
    invalid = mask.astype(int)
    invalid[0, 0, 0] = 2
    with pytest.raises(ValueError, match='BINARY_POINT_MASK'):
        extract(physical, invalid)


def test_g3_requires_a_new_independent_certification_contract():
    physical, mask = fixture()
    with pytest.raises(ValueError, match='G3_CERTIFICATION_NOT_REGISTERED'):
        extract(physical, mask, certified_phase_soc_alignment=True)
    with pytest.raises(ValueError, match='G3_CERTIFICATION_NOT_REGISTERED'):
        extract(physical, mask, certified_fast_step_response=True)


def test_capacity_unit_scaling_has_expected_derivative_dimensions():
    physical, mask = single_phase(smooth_phase())
    expected = extract(physical, mask).reshape(100, 4, 12)
    changed = physical.copy()
    changed[0, 0, :, 2] *= 2.
    actual = extract(changed, mask).reshape(100, 4, 12)
    np.testing.assert_array_equal(actual[..., 6:], expected[..., 6:])
    np.testing.assert_allclose(actual[0, 0, 0], 2 * expected[0, 0, 0], rtol=1e-5)
    np.testing.assert_allclose(actual[0, 1, 2], 2 * expected[0, 1, 2], rtol=1e-5)
    np.testing.assert_allclose(actual[0, 2, 2], expected[0, 2, 2] / 2., rtol=1e-5)
    np.testing.assert_allclose(actual[0, 1, [0, 4]], expected[0, 1, [0, 4]], rtol=1e-5)
    np.testing.assert_allclose(actual[0, 2, [0, 4]], expected[0, 2, [0, 4]], rtol=1e-5)


def test_voltage_unit_scaling_has_expected_derivative_dimensions():
    physical, mask = single_phase(smooth_phase())
    expected = extract(physical, mask).reshape(100, 4, 12)
    changed = physical.copy()
    changed[0, 0, :, 0] *= 2.
    actual = extract(changed, mask).reshape(100, 4, 12)
    np.testing.assert_array_equal(actual[..., 6:], expected[..., 6:])
    np.testing.assert_allclose(actual[0, 1, 2], expected[0, 1, 2] / 2., rtol=1e-5)
    np.testing.assert_allclose(actual[0, 1, 4], 2 * expected[0, 1, 4], rtol=1e-5)
    np.testing.assert_allclose(actual[0, 2, 2], 2 * expected[0, 2, 2], rtol=1e-5)


def test_matched_methods_keep_explicit_failures_and_json_units():
    phase = smooth_phase()
    result = compare_derivative_methods(phase, np.ones(150, bool))
    assert set(result['methods']) == {'ma_linear', 'pchip_ma', 'pchip_sg7'}
    for methods in result['methods'].values():
        for record in methods.values():
            assert record['reason'] == 'AVAILABLE'
            assert np.isfinite(record['values']).all()
    json.dumps(result, allow_nan=False)
    perturbations = compare_fixed_perturbations(phase, np.ones(150, bool))
    assert set(perturbations['cases']) == {'original', 'voltage_jitter', 'capacity_jitter'}
    assert perturbations['method_selection_performed'] is False
    json.dumps(perturbations, allow_nan=False)


def test_transform_ignores_unavailable_numeric_content_without_refitting():
    features = extract(*fixture())
    scaler = fit_scaler(features[None])
    before = json.dumps(scaler, sort_keys=True)
    changed = features.reshape(100, 4, 12).copy()
    changed[..., :6][changed[..., 6:] == 0] = np.nan
    np.testing.assert_array_equal(transform(changed.reshape(100, 48), scaler), transform(features, scaler))
    assert before == json.dumps(scaler, sort_keys=True)
    changed[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match='NONFINITE_AVAILABLE'):
        fit_scaler(changed.reshape(1, 100, 48))

"""Regressions for a fixed-scaler GlobalRef without training or target reads."""
from pathlib import Path

import numpy as np
import pytest

from scripts.sr_module_ablation import common as c
from scripts.sr_module_ablation import views
from scripts.self_reference_selection.views import construct_views, reference_scale
from scripts.signal_only_4lodo_epo.data import signal_statistics, scaler_from_statistics, standardize


def example(cells=1):
    rng = np.random.default_rng(20261108)
    physical = rng.normal(size=(cells, 100, 2, 150, 3)).astype(np.float32) * .03
    physical[..., 0] += 3.6
    physical[..., 1] += .4
    physical[..., 2] = np.linspace(0, 2, 150, dtype=np.float32)
    mask = np.ones(physical.shape[:-1], bool)
    original = dict(schema='CHANNEL_POOLED_SOURCE_TRAIN_AFFINE_V1',
        fit_role='source_train_only', mean=[3.5, .2, .7], scale=[.3, 1.5, .8])
    reference = dict(mean=[0., .1, .3], scale=[1., .4, .7])
    return physical, mask, original, reference


def test_fixed_global_denominator_keeps_R_voltage_and_existing_scaler():
    physical, mask, original, reference = example()
    raw, normalized, metadata = views.construct_global_views(
        physical, mask, original, reference, 1.25)
    np.testing.assert_array_equal(raw, standardize(physical, mask, original))
    np.testing.assert_array_equal(normalized[..., 0], raw[..., 0])
    expected = ((physical[..., 1:3].astype(np.float64) / 1.25 -
                 np.asarray(reference['mean'])[1:3]) / np.asarray(reference['scale'])[1:3])
    np.testing.assert_array_equal(normalized[..., 1:3], expected.astype(np.float32))
    assert metadata[0]['applied_scale'] == 1.25
    assert not np.array_equal(normalized[..., 1:3], raw[..., 1:3])


def test_single_and_batched_global_views_are_identical():
    physical, mask, original, reference = example()
    batched = views.construct_global_views(physical, mask, original, reference, 1.)
    single = views.construct_global_views(physical[0], mask[0], original, reference, 1.)
    np.testing.assert_array_equal(single[0], batched[0][0])
    np.testing.assert_array_equal(single[1], batched[1][0])
    assert single[2] == batched[2][0]


def test_matching_global_and_individual_denominators_restore_original_view():
    physical, mask, original, reference = example()
    individual = construct_views(physical, mask, original, reference)
    q = individual[2][0]['scale']
    global_view = views.construct_global_views(physical, mask, original, reference, q)
    np.testing.assert_array_equal(global_view[1], individual[1])


def test_reference_validity_uses_only_first_twenty_and_keeps_fallback():
    physical, mask, original, reference = example()
    mask[:, :20] = False
    physical[:, :20] = np.nan
    raw, normalized, metadata = views.construct_global_views(
        physical, mask, original, reference, 2.)
    assert not metadata[0]['valid'] and metadata[0]['applied_scale'] == 0.
    np.testing.assert_array_equal(normalized, raw)
    assert np.isfinite(normalized).all()
    mask[:, :20] = True
    with pytest.raises(AssertionError):
        views.construct_global_views(physical, mask, original, reference, 2.)


@pytest.mark.parametrize('value', [0., -1., np.nan, np.inf])
def test_invalid_global_denominators_are_rejected(value):
    physical, mask, original, reference = example()
    with pytest.raises(AssertionError, match='POSITIVE_GLOBAL_REFERENCE_REQUIRED'):
        views.construct_global_views(physical, mask, original, reference, value)


def test_refitting_global_scaler_cancels_global_denominator():
    physical, mask, _, _ = example(3)
    original = scaler_from_statistics([signal_statistics(a, m) for a, m in zip(physical, mask)])
    quotient = physical.astype(np.float64)
    quotient[..., 1:3] /= 1.73205
    refitted = scaler_from_statistics([signal_statistics(a, m) for a, m in zip(quotient, mask)])
    raw = standardize(physical, mask, original)
    normalized = standardize(quotient, mask, refitted)
    np.testing.assert_allclose(normalized, raw, rtol=0, atol=3e-7)


def test_valid_subset_refit_retains_population_difference_after_cancellation():
    physical, mask, _, _ = example(3)
    physical[2, ..., 1:3] += 4.
    quotient = physical.astype(np.float64)
    quotient[..., 1:3] /= 2.
    subset_global = scaler_from_statistics([signal_statistics(a, m)
        for a, m in zip(quotient[:2], mask[:2])])
    subset_raw = scaler_from_statistics([signal_statistics(a, m)
        for a, m in zip(physical[:2], mask[:2])])
    all_raw = scaler_from_statistics([signal_statistics(a, m) for a, m in zip(physical, mask)])
    global_values = standardize(quotient, mask, subset_global)
    subset_values = standardize(physical, mask, subset_raw)
    all_values = standardize(physical, mask, all_raw)
    np.testing.assert_allclose(global_values[..., 1:3], subset_values[..., 1:3], rtol=0, atol=3e-7)
    assert np.max(np.abs(global_values[..., 1:3] - all_values[..., 1:3])) > .1


@pytest.fixture
def private_inputs(tmp_path, monkeypatch):
    physical, mask, original, reference = example(4)
    for index, multiplier in enumerate((.5, 1., 5., 9.)):
        physical[index, ..., 2] *= multiplier
    mask[0, 20:] = False
    mask[3, :20] = False
    names = np.asarray(['synthetic_a', 'synthetic_b', 'synthetic_c', 'synthetic_fallback'])
    archive = tmp_path / 'source.npz'
    np.savez_compressed(archive, ids=names, raw=standardize(physical, mask, original),
        point_mask=mask, future_unreadable=np.asarray([dict(protected=True)], dtype=object))
    monkeypatch.setattr(c, 'ROOT', tmp_path)
    monkeypatch.setattr(c, 'PRIVATE', tmp_path / '.cache')
    monkeypatch.setattr(c, 'PUBLIC', tmp_path / 'results')
    monkeypatch.setattr(c, 'FOLDS', ('HUST',))
    monkeypatch.setattr(c, 'original_data_path', lambda fold, role: archive)
    monkeypatch.setattr(c, 'scalers', lambda fold: (original, reference))
    positions = {name: index for index, name in enumerate(names)}
    monkeypatch.setattr(c, 'physical_cell', lambda name: (
        physical[positions[name]].copy(), mask[positions[name]].copy()))
    return physical, mask, archive


def test_global_median_is_battery_equal_valid_train_only(private_inputs):
    physical, mask, _ = private_inputs
    expected = np.median([reference_scale(a, m)['scale'] for a, m in zip(physical[:3], mask[:3])])
    result = views.fit_global_scale('HUST')
    assert result['global_scale'] == expected
    assert result['reference_valid_train_cells'] == 3 and result['total_train_cells'] == 4
    assert result['reference_scaler_refitted'] is False
    assert views.fit_global_scale('HUST') == result


def test_prepare_role_checks_original_R_and_reuses_authenticated_view(private_inputs):
    _, _, source = private_inputs
    receipt = views.prepare_role('HUST', 'train')
    assert receipt['original_R_exact'] and receipt['original_mask_exact']
    assert receipt['fallback_cells'] == 1
    with np.load(c.PRIVATE / 'views/HUST/train.npz', allow_pickle=False) as archive:
        assert archive['reference'].dtype == np.float32
        with np.load(source, allow_pickle=False) as old:
            np.testing.assert_array_equal(archive['ids'], old['ids'])
            np.testing.assert_array_equal(archive['reference'][3], old['raw'][3])
        assert str(archive['global_scale_sha256']) == receipt['global_scale_sha256']
    assert views.prepare_role('HUST', 'train') == receipt


def test_target_gate_precedes_all_data_access(private_inputs, monkeypatch):
    calls = []
    def deny():
        calls.append('seal')
        raise RuntimeError('SOURCE_NOT_SEALED')
    monkeypatch.setattr(c, 'verify_source_seal', deny)
    monkeypatch.setattr(c, 'original_data_path', lambda *args: calls.append('data'))
    with pytest.raises(RuntimeError, match='SOURCE_NOT_SEALED'):
        views.prepare_role('HUST', 'test')
    assert calls == ['seal']


def test_cached_archive_corruption_is_rejected(private_inputs):
    views.prepare_role('HUST', 'train')
    path = c.PRIVATE / 'views/HUST/train.npz'
    with path.open('ab') as stream:
        stream.write(b'corruption')
    with pytest.raises(AssertionError):
        views.prepare_role('HUST', 'train')

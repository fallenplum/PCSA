import numpy as np
import pytest
from scripts.physical_cycle100.contract import (
    DataContractError, align_capacity_observations, align_prefix,
    anchor_supervision, check_prefix_dependencies, physical_slot_indices,
)
from scripts.physical_cycle100 import gate


def test_missing_cycles_stay_empty_and_future_rows_never_backfill():
    np.testing.assert_array_equal(physical_slot_indices([0, 1, 3, 101], 4), [1, -1, 2, -1])


@pytest.mark.parametrize('numbers', [[1, 1], [2, 1], [1., 2.], [True, False], [-1, 1]])
def test_ambiguous_or_untyped_maps_are_rejected(numbers):
    with pytest.raises(DataContractError):
        physical_slot_indices(numbers, 100)


def test_future_and_formation_nans_cannot_enter_selected_prefix():
    values = np.ones((4, 2, 150, 3))
    mask = np.ones((4, 2, 150), bool)
    expected, support, mapping = align_prefix(values, mask, [0, 1, 3, 101], 4)
    values[[0, 3]] = np.nan
    actual, actual_support, actual_mapping = align_prefix(values, mask, [0, 1, 3, 101], 4)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual_support, support)
    np.testing.assert_array_equal(actual_mapping, mapping)
    assert not support[[1, 3]].any()


def test_invalid_points_are_cleared_before_arithmetic():
    values = np.full((1, 2, 150, 3), np.nan)
    mask = np.zeros((1, 2, 150), bool)
    output, support, _ = align_prefix(values, mask, [1], 100)
    assert np.isfinite(output).all() and not output.any() and not support.any()


def test_nan_observed_prefix_is_rejected():
    values = np.full((1, 2, 150, 3), np.nan)
    with pytest.raises(DataContractError):
        align_prefix(values, np.ones(values.shape[:-1], bool), [1], 100)


@pytest.mark.parametrize('dependency', [[101], [-1]])
def test_future_filter_or_unknown_donor_blocks_acceptance(dependency):
    with pytest.raises(DataContractError):
        check_prefix_dependencies(np.array([0]), np.ones((1, 2, 150), bool), dependency, 1, [1])


def test_unobserved_slots_do_not_create_fake_dependencies():
    check_prefix_dependencies(np.array([0, -1]), np.array([[[True]], [[False]]]), [1], 2, [1, 2])


def test_label_alignment_does_not_fill_missing_anchor_from_next_cycle():
    encoded, state = align_capacity_observations(
        np.array([.7, .6, .5]), np.array([1, 1, 1], np.uint8), [1, 99, 101])
    assert anchor_supervision(encoded, state, 100) == (0., False)
    assert state[100] == 1 and encoded[100] == .5
    assert state[99] == 0 and encoded[98] == .6


def test_masked_raw_value_still_requires_legal_provenance():
    with pytest.raises(DataContractError):
        check_prefix_dependencies(np.array([0]), np.zeros((1, 2, 150), bool), [101], 1, [1])


def test_future_dependent_absence_cannot_authorize_empty_slot():
    with pytest.raises(DataContractError, match='FUTURE_MASK_DECISION_DEPENDENCY'):
        check_prefix_dependencies(np.array([-1]), np.zeros((1, 2, 150), bool),
                                  np.array([], np.int64), 1, [101])


def test_unconfirmed_nan_label_cannot_enter_numeric_target_array():
    encoded, state = align_capacity_observations(
        np.array([np.nan]), np.array([3], np.uint8), [1])
    assert np.isfinite(encoded).all() and state[0] == 3 and encoded[0] == 0


def test_json_receipts_cannot_open_gate_without_real_raw_reconstruction(monkeypatch):
    monkeypatch.setattr(gate, 'verify_frozen_inputs', lambda: None)
    with pytest.raises(DataContractError, match='RAW_RECONSTRUCTION_AND_ARRAY_REPLAY_NOT_AVAILABLE'):
        gate.require_data_acceptance()

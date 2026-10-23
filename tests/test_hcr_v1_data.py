"""Synthetic selective-reader boundary regressions; no real corpus is opened."""
import io
import zipfile
import numpy as np
import pytest
from scripts.hcr_v1 import data


def test_selective_rows_preserve_requested_order_and_reject_other_fields(tmp_path):
    path = tmp_path / "synthetic.npz"
    values = np.arange(24, dtype=np.float32).reshape(4, 2, 3)
    np.savez_compressed(path, cycle_curve_data=values, private_future_temperature=values)
    header = data.archive_headers(path)
    assert header["cycle_curve_data"]["shape"] == [4, 2, 3]
    result = data.read_rows(path, "cycle_curve_data", [3, 1])
    assert np.array_equal(result, values[[3, 1]])
    with pytest.raises(ValueError, match="ALLOWLISTED"):
        data.read_rows(path, "private_future_temperature", [0])
    with pytest.raises(ValueError, match="UNIQUE"):
        data.read_rows(path, "cycle_curve_data", [0, 0])


def test_unsupported_dtype_or_layout_fails_closed(tmp_path):
    path = tmp_path / "synthetic.npz"
    np.savez_compressed(path, cycle_curve_data=np.array([object()], dtype=object))
    with pytest.raises(ValueError, match="NONOBJECT"):
        data.archive_headers(path)


def test_mask_holes_are_reported_not_repaired(tmp_path):
    path = tmp_path / "synthetic.npz"
    mask = np.ones((2, 5000), dtype=bool)
    mask[:, :100] = False
    mask[1, 200] = False
    np.savez_compressed(path, cycle_attn_mask=np.ones((2, 100), dtype=bool), trajectory_mask=mask)
    roles = data.SourceRoles("domain", (0,), (1,), (0, 1), ("private0", "private1"), ("a", "b"), "hash")
    result, failed = data.source_mask_qualification(path, roles)
    assert result["status"] == "STOP_STORED_MASK_CONTRACT_INCONSISTENCY"
    assert failed == ["private1"]
    assert result["outer_numeric_rows_decoded"] == result["target_values_decoded"] == 0


def test_real_zero_suffix_and_one_source_skip_are_handled(tmp_path):
    path = tmp_path / "synthetic.npz"
    mask = np.zeros((3, 5000), dtype=bool)
    mask[0, 100:102] = True
    mask[1, 100:] = True
    mask[2, 100:103] = True
    prefix = np.ones((3, 100), dtype=bool)
    prefix[1, :] = False  # Deliberately invalid excluded outer row is not qualified.
    np.savez_compressed(path, cycle_attn_mask=prefix, trajectory_mask=mask)
    roles = data.SourceRoles("domain", (0,), (2,), (0, 2), ("a", "outer", "c"), ("a", "b", "c"), "hash")
    result, failed = data.source_mask_qualification(path, roles)
    assert not failed
    assert result["source_batteries"] == result["contiguous_trajectory_mask_rows"] == 2
    assert "not_K_less_100_target_validity" in result["scope"]


def test_mask_from_zero_is_not_the_original_k100_producer_contract(tmp_path):
    path = tmp_path / "synthetic.npz"
    mask = np.zeros((1, 5000), dtype=bool)
    mask[0, :200] = True
    np.savez_compressed(path, cycle_attn_mask=np.ones((1, 100), dtype=bool), trajectory_mask=mask)
    roles = data.SourceRoles("domain", (0,), (), (0,), ("private0",), ("a",), "hash")
    result, failed = data.source_mask_qualification(path, roles)
    assert result["status"] == "STOP_STORED_MASK_CONTRACT_INCONSISTENCY"
    assert failed == ["private0"]

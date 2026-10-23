"""Synthetic old-corpus adapter equivalence, not real-data qualification."""
import numpy as np
import pytest
from scripts.hcr_v1 import data
from scripts.hcr_v1 import source_batches as s


def _fixture(tmp_path, mismatch=False):
    path = tmp_path / "synthetic.npz"
    Y = np.linspace(1., -.5, 5000, dtype=np.float32)[None, :]
    S = Y[:, :100].copy()
    if mismatch:
        S[0, 5] += .01
    mask = np.zeros((1, 5000), dtype=bool)
    mask[:, 100:200] = True
    np.savez_compressed(path, cycle_curve_data=np.ones((1, 100, 4, 300), dtype=np.float16),
                        cycle_attn_mask=np.ones((1, 100), dtype=bool), soh_input=S,
                        soh_trajectory=Y, trajectory_mask=mask)
    roles = data.SourceRoles("source", (0,), (), (0,), ("private",), ("d",), "sha")
    return path, roles


def test_all_k_support_and_units_match_old_adapter_without_forward_labels(tmp_path):
    path, roles = _fixture(tmp_path)
    arrays = s.load_source(path, roles)
    batch = s.sample_batch(arrays, [0, 9, 49, 99])
    assert batch["K"].tolist() == [1, 10, 50, 100]
    assert batch["X"].shape == (4, 100, 3, 300)
    assert batch["S"][0, 0, 0].item() == pytest.approx(1.)
    assert batch["S"][0, 1:].count_nonzero() == 0
    for k, row in zip(batch["K"], batch["V"]):
        future = row & (np.arange(5000) >= int(k))
        assert int(future.sum()) == 200 - int(k)


def test_early_target_inconsistency_stops_before_all_k_training(tmp_path):
    path, roles = _fixture(tmp_path, mismatch=True)
    with pytest.raises(ValueError, match="EARLY_TARGETS_DIFFER"):
        s.load_source(path, roles)


def test_cannot_request_a_row_outside_source_membership(tmp_path):
    path, roles = _fixture(tmp_path)
    with pytest.raises(ValueError, match="SOURCE_ROWS_ONLY"):
        s.load_source(path, roles, rows=[1])

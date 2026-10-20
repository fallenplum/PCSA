"""Artificial Ah fixtures only; no data IO, model inference or optimizer use."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from kim_operation_metrics import aggregate_cells, cell_metrics, combine_seed_metrics, paired_comparison


def fixture(errors, groups=None):
    errors = np.asarray(errors, dtype=float)
    if errors.ndim == 1:
        errors = np.repeat(errors[:, None], 20, axis=1)
    n = len(errors)
    target = np.full((n, 20), 2.0)
    meta = [{"uid": f"synthetic_{i}", "group": (groups or [str(j) for j in range(n)])[i],
             "fold": 0, "first_category": "L"} for i in range(n)]
    return target + errors, target, np.ones_like(target, dtype=bool), meta


def test_group_weighting_and_root_mean_mse():
    records = cell_metrics(*fixture([1, 3, 10], ["a", "a", "b"]))
    agg = aggregate_cells(records)
    assert agg["mae"] == 6
    assert agg["mse"] == 52.5
    assert agg["rmse"] == math.sqrt(52.5)
    assert agg["supported_cells"] == 3 and agg["supported_groups"] == 2
    assert agg["scored_points"] == 60
    assert agg["shape"]["level_mse"] == 52.5
    assert agg["shape"]["residual_mse"] == 0


def test_fixed_windows_center_their_own_errors_and_decompose():
    args = fixture(np.arange(20, dtype=float)[None, :])
    full = cell_metrics(*args)[0]
    near = cell_metrics(*args, window="near")[0]
    middle = cell_metrics(*args, window="middle")[0]
    far = cell_metrics(*args, window="far")[0]
    assert full["bias"] == 9.5 and near["bias"] == 0.5 and far["bias"] == 13.5
    assert near["support_slots"] == [1, 2]
    assert middle["support_slots"] == list(range(3, 9))
    assert far["support_slots"] == list(range(9, 21))
    for row in (full, near, middle, far):
        assert row["mse"] == pytest.approx(row["level_mse"] + row["residual_mse"] + row["cross_term"])


def test_masked_nonfinite_allowed_but_valid_nonfinite_rejected():
    pred, target, mask, meta = fixture([1])
    pred[0, 0] = np.nan; target[0, 0] = np.nan; mask[0, 0] = False
    assert cell_metrics(pred, target, mask, meta)[0]["support"] == 19
    mask[0, 0] = True
    with pytest.raises(ValueError, match="finite"):
        cell_metrics(pred, target, mask, meta)
    with pytest.raises(ValueError, match="boolean"):
        cell_metrics(np.ones((1, 20)), np.ones((1, 20)), np.ones((1, 20)), meta)


def test_zero_denominator_fails_and_no_support_is_retained():
    pred, target, mask, meta = fixture([1])
    target[0, 0] = 0
    with pytest.raises(ValueError, match="positive"):
        cell_metrics(pred, target, mask, meta)
    mask[:] = False
    record = cell_metrics(pred, target, mask, meta)
    assert record[0]["mae"] is None and record[0]["support"] == 0
    agg = aggregate_cells(record)
    assert agg["registered_cells"] == 1 and agg["supported_cells"] == 0 and agg["mae"] is None
    assert paired_comparison(record, record, nboot=20)["status"] == "NO_SCORING_SUPPORT"


def test_one_point_does_not_invent_shape_support():
    pred, target, mask, meta = fixture([1])
    mask[:] = False; mask[0, 0] = True
    records = cell_metrics(pred, target, mask, meta)
    assert records[0]["mae"] == 1 and records[0]["bias"] == 1
    assert records[0]["level_mse"] is None and records[0]["residual_mse"] is None
    assert aggregate_cells(records)["shape"]["supported_cells"] == 0


def test_pairing_requires_positions_targets_and_identical_cohort():
    pred, target, mask, meta = fixture([1])
    mask[0, 0] = False
    base = cell_metrics(pred, target, mask, meta)
    other_mask = mask.copy(); other_mask[0, 0] = True; other_mask[0, 1] = False
    with pytest.raises(ValueError, match="support"):
        paired_comparison(cell_metrics(pred, target, other_mask, meta), base, nboot=20)
    with pytest.raises(ValueError, match="targets"):
        paired_comparison(cell_metrics(pred, target + 0.1, mask, meta), base, nboot=20)
    with pytest.raises(ValueError, match="cohorts"):
        paired_comparison([], base, nboot=20)
    with pytest.raises(ValueError, match="duplicate"):
        cell_metrics(*fixture([1, 2])[:3], [meta[0], meta[0]])


def test_paired_group_bootstrap_reproducible_and_group_equal():
    args = fixture([1, 1, 1], ["a", "a", "b"])
    new = cell_metrics(*args)
    pred, target, mask, meta = args
    base = cell_metrics(pred + np.array([1, 1, 3])[:, None], target, mask, meta)
    result = paired_comparison(new, base, seed=2024, nboot=1000)
    assert result["absolute_gain"] == 2
    assert result["new_mae"] == 1 and result["baseline_mae"] == 3
    assert result["relative_gain_percent"] == pytest.approx(100 * 2 / 3)
    assert result["improved_cells"] == 3 and result["paired_groups"] == 2
    assert result["absolute_gain_ci95"] == [1.0, 3.0]
    assert result == paired_comparison(new[::-1], base[::-1], seed=2024, nboot=1000)


def test_seed_reduction_is_risk_mean_not_prediction_ensemble():
    plus = cell_metrics(*fixture([1]))
    minus = cell_metrics(*fixture([-1]))
    records = combine_seed_metrics({42: plus, 3407: minus})
    assert len(records) == 1 and records[0]["seed_count"] == 2
    assert records[0]["mae"] == 1 and records[0]["mse"] == 1
    assert records[0]["bias"] == 0 and records[0]["level_mse"] == 1
    assert records[0]["mse"] == records[0]["level_mse"] + records[0]["residual_mse"]
    assert aggregate_cells(records)["supported_cells"] == 1
    with pytest.raises(ValueError, match="seed sets"):
        paired_comparison(records, combine_seed_metrics({2024: plus}), nboot=20)


def test_zero_control_risk_is_unresolved_not_infinite_gain():
    perfect = cell_metrics(*fixture([0]))
    result = paired_comparison(perfect, perfect, nboot=20)
    assert result["status"] == "INCONCLUSIVE_ZERO_CONTROL_RISK"
    assert result["relative_gain_percent"] is None and result["absolute_gain"] == 0

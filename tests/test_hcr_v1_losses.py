"""Synthetic-only HCR loss tests; no data, model fitting, or optimizer steps."""

from __future__ import annotations

import pytest
import torch

from src.models.hcr_v1.losses import (
    loss_denominators,
    loss_sums,
    merge_loss_sums,
    reduce_loss_sums,
)


def test_point_matches_original_pooled_masked_mse_in_encoded_units():
    target = torch.tensor([[1.0, 0.98, 0.94, 0.91], [1.1, 1.0, 0.9, 0.8]])
    pred = target + torch.tensor([[7.0, 0.02, -0.04, 0.06], [9.0, 8.0, 0.08, 0.0]])
    valid = torch.tensor([[True, True, True, True], [True, True, True, False]])
    prefix = torch.tensor([1, 2])
    future = valid & (torch.arange(4)[None, :] >= prefix[:, None])
    pred_encoded, target_encoded = (pred - 0.8) / 0.2, (target - 0.8) / 0.2
    old = ((pred_encoded * future - target_encoded * future).square().sum() / future.sum())
    stats = loss_sums(pred, None, target, valid, prefix, scales=(1,))
    reduced = reduce_loss_sums(stats)
    torch.testing.assert_close(reduced["point"], old, atol=1e-6, rtol=1e-6)
    assert stats.point_count.item() == 4
    # The point objective is not the equal mean of per-battery losses.
    per_battery = ((pred_encoded - target_encoded).square() * future).sum(1) / future.sum(1)
    assert not torch.isclose(old, per_battery.mean())


def test_mixed_prefix_masks_anchor_and_all_history_in_every_loss():
    target = torch.zeros(2, 6)
    pred = torch.tensor([[99.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                         [99.0, 99.0, 99.0, 99.0, 99.0, 0.2]])
    stats = loss_sums(pred, None, target, torch.ones(2, 6, dtype=torch.bool),
                      torch.tensor([1, 5]), scales=(1, 2))
    assert stats.point_count.item() == 6
    assert stats.delta_counts.tolist() == [4, 3]
    torch.testing.assert_close(stats.point_sum, torch.tensor(56.0))


def test_continuous_segment_requirement_rejects_pairs_crossing_a_gap():
    target = torch.zeros(1, 8)
    valid = torch.tensor([[False, True, True, False, True, True, True, True]])
    stats = loss_sums(target.clone(), [], target, valid, torch.tensor([1]), scales=(1, 2, 3, 7))
    # Valid runs have lengths two and four. Endpoint-only masking would admit
    # additional invalid cross-gap pairs for scales two and three.
    assert stats.point_count.item() == 6
    assert stats.delta_counts.tolist() == [4, 2, 1, 0]


def test_signed_decrease_then_rebound_is_unpenalized_when_exact():
    target = torch.tensor([[1.0, 0.9, 0.8, 0.85, 0.95, 0.97]])
    valid = torch.ones_like(target, dtype=torch.bool)
    exact = reduce_loss_sums(loss_sums(target.clone(), None, target, valid,
                                      torch.tensor([1]), scales=(1, 2, 3)), lambda_delta=0.1)
    assert exact["delta"].item() == 0.0
    wrong = target.clone()
    wrong[0, 3:] = torch.tensor([0.75, 0.70, 0.65])
    incorrect = reduce_loss_sums(loss_sums(wrong, None, target, valid,
                                          torch.tensor([1]), scales=(1, 2, 3)))
    assert incorrect["delta"].item() > 0.0


def test_huber_definition_is_not_smooth_l1_and_averages_active_scales():
    target = torch.zeros(1, 4)
    pred = torch.tensor([[0.0, 0.0, 0.01, 0.04]])
    stats = loss_sums(pred, None, target, torch.ones(1, 4, dtype=torch.bool),
                      torch.tensor([1]), scales=(1, 2, 100))
    # At scale 1: encoded differences .05,.15 => Huber .00125,.01.
    # At scale 2: encoded difference .2 => Huber .015.
    expected = torch.tensor((((0.00125 + 0.01) / 2) + 0.015) / 2)
    reduced = reduce_loss_sums(stats)
    torch.testing.assert_close(reduced["delta"], expected)
    assert stats.delta_counts.tolist() == [2, 1, 0]
    assert reduced["active_scales"].item() == 2


def test_mid_layer_average_and_total_weights_have_exact_definitions():
    target = torch.zeros(1, 4)
    pred = torch.full((1, 4), 0.2, requires_grad=True)
    mid1 = torch.full((1, 4), 0.4, requires_grad=True)
    mid2 = torch.full((1, 4), 0.6, requires_grad=True)
    stats = loss_sums(pred, [mid1, mid2], target, torch.ones_like(target, dtype=torch.bool),
                      torch.tensor([1]), scales=(1,))
    reduced = reduce_loss_sums(stats, eta_mid=0.1, lambda_delta=0.1)
    torch.testing.assert_close(reduced["point"], torch.tensor(1.0))
    torch.testing.assert_close(reduced["mid"], torch.tensor(6.5))
    torch.testing.assert_close(reduced["total"], torch.tensor(1.65))
    reduced["total"].backward()
    assert torch.isfinite(pred.grad).all() and pred.grad[0, 0].item() == 0.0
    assert mid1.grad[:, 1:].abs().sum() > 0
    assert mid2.grad[:, 1:].abs().sum() > 0
    tensor_stats = loss_sums(pred.detach(), torch.stack([mid1.detach(), mid2.detach()], 1),
                             target, torch.ones_like(target, dtype=torch.bool),
                             torch.tensor([1]), scales=(1,))
    torch.testing.assert_close(tensor_stats.mid_sums, stats.mid_sums.detach())


def test_effective_batch_counts_merge_and_gradient_accumulation_match_full_batch():
    target = torch.zeros(2, 7)
    valid = torch.tensor([[False, True, True, False, False, False, False],
                          [False, True, True, True, True, True, True]])
    prefix = torch.tensor([1, 1])
    base = torch.tensor([[0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0],
                         [0.0, 0.1, 0.2, 0.4, 0.3, 0.2, 0.1]])
    full_pred = base.clone().requires_grad_()
    full_mid = (base + 0.1).unsqueeze(1).clone().requires_grad_()
    full_stats = loss_sums(full_pred, full_mid, target, valid, prefix, scales=(1, 2, 5))
    full = reduce_loss_sums(full_stats, lambda_delta=0.1)
    full["total"].backward()
    local_pred = base.clone().requires_grad_()
    local_mid = (base + 0.1).unsqueeze(1).clone().requires_grad_()
    denominators = loss_denominators(valid, prefix, mid_layers=1, scales=(1, 2, 5))
    parts = []
    contributions = []
    for index in range(2):
        part = loss_sums(local_pred[index:index + 1], local_mid[index:index + 1],
                         target[index:index + 1], valid[index:index + 1],
                         prefix[index:index + 1], scales=(1, 2, 5))
        parts.append(part)
        local = reduce_loss_sums(part, denominators=denominators, lambda_delta=0.1)
        contributions.append(local["total"].detach())
        local["total"].backward()
    torch.testing.assert_close(sum(contributions), full["total"].detach())
    torch.testing.assert_close(local_pred.grad, full_pred.grad)
    torch.testing.assert_close(local_mid.grad, full_mid.grad)
    merged = merge_loss_sums(parts)
    torch.testing.assert_close(merged.point_sum, full_stats.point_sum)
    torch.testing.assert_close(merged.delta_sums, full_stats.delta_sums)
    torch.testing.assert_close(reduce_loss_sums(merged, lambda_delta=0.1)["total"], full["total"])
    naive = sum(reduce_loss_sums(part, lambda_delta=0.1)["total"].detach() for part in parts) / 2
    assert not torch.isclose(naive, full["total"].detach())


def test_all_missing_nan_padding_has_differentiable_zero_and_no_pairs():
    pred = torch.full((2, 5), float("nan"), requires_grad=True)
    mid = torch.full((2, 1, 5), float("nan"), requires_grad=True)
    target = torch.full((2, 5), float("nan"))
    stats = loss_sums(pred, mid, target, torch.zeros(2, 5, dtype=torch.bool),
                      torch.tensor([1, 5]), scales=(1, 10))
    reduced = reduce_loss_sums(stats, lambda_delta=0.1)
    assert reduced["total"].item() == 0.0
    assert stats.delta_counts.tolist() == [0, 0]
    assert reduced["active_scales"].item() == 0
    reduced["total"].backward()
    assert torch.equal(pred.grad, torch.zeros_like(pred))
    assert torch.equal(mid.grad, torch.zeros_like(mid))


def test_native_differences_are_promoted_before_subtraction():
    pred = torch.tensor([[1.0, 1.0001, 1.0002]], dtype=torch.float64, requires_grad=True)
    target = torch.ones_like(pred)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        stats = loss_sums(pred, None, target, torch.ones(1, 3, dtype=torch.bool),
                          torch.tensor([1]), scales=(1,))
        reduced = reduce_loss_sums(stats, lambda_delta=0.1)
    assert stats.point_sum.dtype == torch.float32
    assert stats.delta_sums.dtype == torch.float32
    assert reduced["total"].dtype == torch.float32
    assert stats.point_sum.item() > 0.0
    reduced["total"].backward()
    assert torch.isfinite(pred.grad).all()


@pytest.mark.parametrize("bad_mid", [torch.zeros(2, 3), torch.zeros(1, 3, 2), [torch.zeros(1, 3, 1)]])
def test_mid_shapes_cannot_broadcast(bad_mid):
    with pytest.raises((ValueError, TypeError)):
        loss_sums(torch.zeros(1, 3), bad_mid, torch.zeros(1, 3),
                  torch.ones(1, 3, dtype=torch.bool), torch.tensor([1]))


def test_invalid_contracts_and_nonfinite_supervised_values_fail_closed():
    pred, target = torch.zeros(1, 3), torch.zeros(1, 3)
    valid, prefix = torch.ones(1, 3, dtype=torch.bool), torch.tensor([1])
    with pytest.raises(ValueError, match="broadcast"):
        loss_sums(pred, None, target, valid[:, :, None], prefix)
    with pytest.raises(TypeError, match="boolean"):
        loss_sums(pred, None, target, valid.float(), prefix)
    with pytest.raises(ValueError, match="prefix_lengths"):
        loss_sums(pred, None, target, valid, torch.tensor([0]))
    with pytest.raises(ValueError, match="nonfinite"):
        loss_sums(pred, None, torch.tensor([[0.0, float("nan"), 0.0]]), valid, prefix)
    with pytest.raises(ValueError, match="duplicates"):
        loss_sums(pred, None, target, valid, prefix, scales=(1, 1))
    with pytest.raises(ValueError, match="positive"):
        loss_sums(pred, None, target, valid, prefix, huber_delta=0.0)
    stats = loss_sums(pred, None, target, valid, prefix, scales=(1,))
    too_small = loss_denominators(torch.zeros_like(valid), prefix, mid_layers=0, scales=(1,))
    with pytest.raises(ValueError, match="smaller"):
        reduce_loss_sums(stats, denominators=too_small)

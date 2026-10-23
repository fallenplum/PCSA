"""Native-SOH HCR losses with explicit, mergeable supervision counts.

Query chunks must be concatenated before calling :func:`loss_sums`: merging
chunks would omit differences whose endpoints belong to different chunks.
``merge_loss_sums`` merges complete-query microbatches, not query chunks.
For memory-bounded gradient accumulation, obtain denominators from the complete
effective batch, then backpropagate each microbatch's ``total`` with those same
denominators. Do not divide those contributions by the accumulation factor.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch


DEFAULT_SCALES = (1, 10, 50, 100, 500)
SOH_SCALE = 0.2


@dataclass(frozen=True)
class LossDenominators:
    """Counts across one complete effective batch; no model outputs required."""

    point_count: torch.Tensor
    delta_counts: torch.Tensor
    mid_layers: int
    scales: tuple[int, ...]


@dataclass(frozen=True)
class LossSums:
    """Differentiable FP32 numerators and their local supervision counts."""

    point_sum: torch.Tensor
    mid_sums: torch.Tensor
    delta_sums: torch.Tensor
    denominators: LossDenominators

    @property
    def point_count(self) -> torch.Tensor:
        return self.denominators.point_count

    @property
    def delta_counts(self) -> torch.Tensor:
        return self.denominators.delta_counts

    @property
    def scales(self) -> tuple[int, ...]:
        return self.denominators.scales


def _scales_tuple(scales: Sequence[int]) -> tuple[int, ...]:
    result = tuple(scales)
    if any(isinstance(s, bool) or not isinstance(s, int) or s <= 0 for s in result):
        raise ValueError("scales must contain positive integers")
    if len(set(result)) != len(result):
        raise ValueError("scales must not contain duplicates")
    return result


def _future_mask(valid: torch.Tensor, prefix_lengths: torch.Tensor) -> torch.Tensor:
    if valid.ndim != 2 or valid.shape[0] < 1 or valid.shape[1] < 1:
        raise ValueError("valid must have nonempty shape [B,T]")
    if valid.dtype != torch.bool:
        raise TypeError("valid must be boolean, not floating weights")
    if prefix_lengths.shape != (valid.shape[0],):
        raise ValueError("prefix_lengths must have shape [B]")
    if prefix_lengths.device != valid.device:
        raise ValueError("prefix_lengths and valid must use the same device")
    if prefix_lengths.dtype not in (
        torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8
    ):
        raise TypeError("prefix_lengths must have an integer dtype")
    if bool(((prefix_lengths < 1) | (prefix_lengths > valid.shape[1])).any().item()):
        raise ValueError("prefix_lengths must lie in [1,T]")
    positions = torch.arange(valid.shape[1], device=valid.device)
    return valid & (positions.unsqueeze(0) >= prefix_lengths.unsqueeze(1))


def _pair_masks(future: torch.Tensor, scales: tuple[int, ...]) -> list[torch.Tensor]:
    """Require every label in the closed interval [t,t+s], including endpoints."""
    batch, length = future.shape
    bad_prefix = torch.cat(
        [torch.zeros((batch, 1), dtype=torch.int64, device=future.device),
         (~future).to(torch.int64).cumsum(dim=1)], dim=1
    )
    result = []
    for scale in scales:
        if scale >= length:
            result.append(torch.zeros((batch, 0), dtype=torch.bool, device=future.device))
        else:
            invalid = bad_prefix[:, scale + 1:] - bad_prefix[:, :length - scale]
            result.append(invalid == 0)
    return result


def loss_denominators(
    valid: torch.Tensor,
    prefix_lengths: torch.Tensor,
    *,
    mid_layers: int,
    scales: Sequence[int] = DEFAULT_SCALES,
) -> LossDenominators:
    """Count future points and continuous-segment pairs before model forward."""
    if isinstance(mid_layers, bool) or not isinstance(mid_layers, int) or mid_layers < 0:
        raise ValueError("mid_layers must be a nonnegative integer")
    scales = _scales_tuple(scales)
    future = _future_mask(valid, prefix_lengths)
    pairs = _pair_masks(future, scales)
    counts = torch.stack([pair.sum(dtype=torch.int64) for pair in pairs]) if pairs else (
        torch.empty(0, dtype=torch.int64, device=valid.device)
    )
    return LossDenominators(future.sum(dtype=torch.int64), counts, mid_layers, scales)


def _mid_tensor(
    mid_native: torch.Tensor | Sequence[torch.Tensor] | None,
    prediction: torch.Tensor,
) -> torch.Tensor:
    batch, length = prediction.shape
    if mid_native is None:
        return prediction.new_empty((batch, 0, length), dtype=torch.float32)
    if isinstance(mid_native, torch.Tensor):
        mid = mid_native
        if mid.ndim != 3 or mid.shape[0] != batch or mid.shape[2] != length:
            raise ValueError("mid_native tensor must have exact shape [B,L-1,T]")
    elif isinstance(mid_native, (tuple, list)):
        for item in mid_native:
            if not isinstance(item, torch.Tensor) or item.shape != prediction.shape:
                raise ValueError("every mid_native list element must have exact shape [B,T]")
            if item.device != prediction.device or not item.is_floating_point():
                raise ValueError("intermediate predictions must be floating tensors on prediction device")
        mid = torch.stack(list(mid_native), dim=1) if mid_native else (
            prediction.new_empty((batch, 0, length), dtype=torch.float32)
        )
    else:
        raise TypeError("mid_native must be a tensor, a list/tuple, or None")
    if mid.device != prediction.device or not mid.is_floating_point():
        raise ValueError("mid_native must be floating point on prediction device")
    return mid.float()


def loss_sums(
    prediction_native: torch.Tensor,
    mid_native: torch.Tensor | Sequence[torch.Tensor] | None,
    target_native: torch.Tensor,
    valid: torch.Tensor,
    prefix_lengths: torch.Tensor,
    *,
    scales: Sequence[int] = DEFAULT_SCALES,
    huber_delta: float = 0.1,
) -> LossSums:
    """Return FP32 loss numerators; targets are never model-forward inputs.

    All differences are formed *after* promoting native SOH to FP32. Invalid
    target/prediction entries are removed before subtraction, so NaN padding
    cannot contaminate the reduction. Nonfinite supervised values fail closed.
    The Huber definition is 0.5*e**2 inside delta and
    delta*(abs(e)-0.5*delta) outside; it is not SmoothL1(beta=delta).
    """
    if prediction_native.ndim != 2 or not prediction_native.is_floating_point():
        raise ValueError("prediction_native must be floating point with shape [B,T]")
    if target_native.shape != prediction_native.shape or not target_native.is_floating_point():
        raise ValueError("target_native must have exact floating shape [B,T]")
    if valid.shape != prediction_native.shape:
        raise ValueError("valid must have exact shape [B,T]; implicit broadcasting is forbidden")
    if target_native.device != prediction_native.device or valid.device != prediction_native.device:
        raise ValueError("predictions, targets, and valid must use the same device")
    if isinstance(huber_delta, bool) or not math.isfinite(huber_delta) or huber_delta <= 0:
        raise ValueError("huber_delta must be finite and positive")
    scales = _scales_tuple(scales)
    future = _future_mask(valid, prefix_lengths)
    pred = prediction_native.float()
    target = target_native.detach().float()
    mid = _mid_tensor(mid_native, pred)
    for value in (pred, target):
        if not bool(torch.isfinite(value[future]).all().item()):
            raise ValueError("nonfinite supervised prediction/target")
    mid_mask = future.unsqueeze(1).expand_as(mid)
    if not bool(torch.isfinite(mid[mid_mask]).all().item()):
        raise ValueError("nonfinite supervised intermediate prediction")
    pred = torch.where(future, pred, torch.zeros_like(pred))
    target = torch.where(future, target, torch.zeros_like(target))
    mid = torch.where(mid_mask, mid, torch.zeros_like(mid))
    error = (pred - target) / SOH_SCALE
    point_sum = error.square().sum(dtype=torch.float32)
    mid_errors = (mid - target.unsqueeze(1)) / SOH_SCALE
    # For a missing point both terms have already been replaced with zero.
    mid_sums = mid_errors.square().sum(dim=(0, 2), dtype=torch.float32)
    pairs = _pair_masks(future, scales)
    delta_sums = []
    for scale, pair in zip(scales, pairs):
        if scale >= pred.shape[1]:
            delta_sums.append(point_sum * 0.0)
            continue
        delta_error = ((pred[:, scale:] - pred[:, :-scale]) -
                       (target[:, scale:] - target[:, :-scale])) / SOH_SCALE
        delta_error = torch.where(pair, delta_error, torch.zeros_like(delta_error))
        absolute = delta_error.abs()
        huber = torch.where(
            absolute <= huber_delta,
            0.5 * delta_error.square(),
            huber_delta * (absolute - 0.5 * huber_delta),
        )
        delta_sums.append(huber.sum(dtype=torch.float32))
    delta_sums_tensor = torch.stack(delta_sums) if delta_sums else pred.new_empty((0,))
    counts = torch.stack([pair.sum(dtype=torch.int64) for pair in pairs]) if pairs else (
        torch.empty(0, dtype=torch.int64, device=pred.device)
    )
    result = LossSums(
        point_sum,
        mid_sums,
        delta_sums_tensor,
        LossDenominators(future.sum(dtype=torch.int64), counts, mid.shape[1], scales),
    )
    if any(not bool(torch.isfinite(value).all().item()) for value in (
        result.point_sum, result.mid_sums, result.delta_sums
    )):
        raise ValueError("loss numerator overflowed or became nonfinite")
    return result


def merge_loss_sums(parts: Sequence[LossSums]) -> LossSums:
    """Merge complete-query microbatches without changing point/pair weights."""
    if not parts:
        raise ValueError("at least one LossSums object is required")
    first = parts[0]
    for part in parts:
        if (part.scales != first.scales or
                part.denominators.mid_layers != first.denominators.mid_layers or
                part.point_sum.device != first.point_sum.device):
            raise ValueError("microbatches must share scales, mid layers, and device")
    return LossSums(
        torch.stack([part.point_sum for part in parts]).sum(dtype=torch.float32),
        torch.stack([part.mid_sums for part in parts]).sum(dim=0, dtype=torch.float32),
        torch.stack([part.delta_sums for part in parts]).sum(dim=0, dtype=torch.float32),
        LossDenominators(
            torch.stack([part.point_count for part in parts]).sum(dtype=torch.int64),
            torch.stack([part.delta_counts for part in parts]).sum(dim=0, dtype=torch.int64),
            first.denominators.mid_layers,
            first.scales,
        ),
    )


def reduce_loss_sums(
    sums: LossSums,
    *,
    denominators: LossDenominators | None = None,
    eta_mid: float = 0.1,
    lambda_delta: float = 0.0,
) -> dict[str, torch.Tensor | tuple[int, ...]]:
    """Normalize local numerators by local or whole-effective-batch counts.

    The latter returns a *contribution*, not a microbatch mean. Summing these
    contributions (or their gradients) yields the effective-batch objective.
    Scale averaging uses the effective batch's active scales, even when a
    particular local microbatch has no pairs for one of those scales.
    """
    for name, value in (("eta_mid", eta_mid), ("lambda_delta", lambda_delta)):
        if isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    counts = denominators if denominators is not None else sums.denominators
    if (counts.scales != sums.scales or counts.mid_layers != sums.denominators.mid_layers or
            counts.point_count.shape != () or counts.delta_counts.shape != sums.delta_counts.shape or
            counts.point_count.dtype != torch.int64 or counts.delta_counts.dtype != torch.int64 or
            counts.point_count.device != sums.point_sum.device or
            counts.delta_counts.device != sums.point_sum.device):
        raise ValueError("normalization counts must match scales, layers, shapes, dtype, and device")
    if bool((counts.point_count < sums.point_count).item()) or bool(
        (counts.delta_counts < sums.delta_counts).any().item()
    ):
        raise ValueError("global normalization counts cannot be smaller than local counts")
    point_denominator = counts.point_count.clamp_min(1).to(torch.float32)
    point = sums.point_sum / point_denominator
    mid = ((sums.mid_sums / point_denominator).mean() if counts.mid_layers else
           sums.point_sum * 0.0)
    active = counts.delta_counts > 0
    scale_means = sums.delta_sums / counts.delta_counts.clamp_min(1).to(torch.float32)
    delta = torch.where(active, scale_means, torch.zeros_like(scale_means)).sum() / (
        active.sum().clamp_min(1).to(torch.float32)
    )
    total = point + eta_mid * mid + lambda_delta * delta
    return {
        "total": total,
        "point": point,
        "mid": mid,
        "delta": delta,
        "point_count": counts.point_count,
        "local_point_count": sums.point_count,
        "delta_counts": counts.delta_counts,
        "local_delta_counts": sums.delta_counts,
        "active_scales": active.sum(),
        "scales": counts.scales,
    }

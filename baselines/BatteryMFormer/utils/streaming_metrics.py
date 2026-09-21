"""Streaming masked trajectory metrics without full GPU-to-CPU transfers."""

from __future__ import annotations

import torch


STAT_ABS_SUM = 0
STAT_SQ_SUM = 1
STAT_APE_SUM = 2
STAT_VALID_COUNT = 3
STAT_APE_COUNT = 4
STAT_COUNT = 5


@torch.no_grad()
def masked_metric_batch_statistics(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    eol_threshold: float,
) -> torch.Tensor:
    """Return per-sample sufficient statistics for MAPE, MAE and RMSE.

    Elementwise arithmetic intentionally stays in the model output dtype.  The
    compact per-sample statistics are promoted only when they are accumulated,
    avoiding the large per-batch prediction/target/mask copies used previously.
    """
    pred = pred.detach()
    target = target.detach()
    mask = mask.detach()
    if pred.ndim == 0:
        pred = pred.reshape(1, 1)
        target = target.reshape(1, 1)
        mask = mask.reshape(1, 1)
    elif pred.ndim == 1:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
        mask = mask.unsqueeze(0)

    scale = pred.new_tensor(1.0 - eol_threshold)
    offset = pred.new_tensor(eol_threshold)
    pred_real = pred * scale + offset
    target_real = target * scale + offset
    valid = mask > 0
    valid_for_mape = valid & (target_real > 0.01)

    error = pred_real - target_real
    abs_error = error.abs()
    valid_weight = valid.to(abs_error.dtype)
    ape_weight = valid_for_mape.to(abs_error.dtype)
    flat = lambda value: value.reshape(value.shape[0], -1)

    # Keep the large reductions in float32 for GPU throughput and parity with
    # the former NumPy float32 metric path.  Only five values per sample leave
    # this function.
    zero = torch.zeros((), dtype=abs_error.dtype, device=abs_error.device)
    safe_target = torch.where(valid_for_mape, target_real, torch.ones_like(target_real))
    abs_sum = flat(torch.where(valid, abs_error, zero)).sum(dim=1)
    sq_sum = flat(torch.where(valid, error.square(), zero)).sum(dim=1)
    ape_sum = flat(
        torch.where(valid_for_mape, abs_error / safe_target, zero)
    ).sum(dim=1)
    valid_count = flat(valid_weight).sum(dim=1)
    ape_count = flat(ape_weight).sum(dim=1)
    return torch.stack(
        (abs_sum, sq_sum, ape_sum, valid_count, ape_count), dim=1
    )


@torch.no_grad()
def add_masked_metric_statistics_(
    totals: torch.Tensor,
    batch_statistics: torch.Tensor,
) -> None:
    """Accumulate compact batch statistics in float64 for epoch stability."""
    totals.add_(batch_statistics.to(dtype=torch.float64).sum(dim=0))


def metrics_from_statistics(totals: torch.Tensor) -> tuple[float, float, float]:
    """Return ``(mape_percent, rmse, mae)`` from five scalar totals."""
    values = totals.detach().to(device="cpu", dtype=torch.float64).numpy()
    valid_count = values[STAT_VALID_COUNT]
    ape_count = values[STAT_APE_COUNT]
    if valid_count <= 0:
        return 0.0, 0.0, 0.0
    mae = values[STAT_ABS_SUM] / valid_count
    rmse = (values[STAT_SQ_SUM] / valid_count) ** 0.5
    mape = 0.0 if ape_count <= 0 else 100.0 * values[STAT_APE_SUM] / ape_count
    return float(mape), float(rmse), float(mae)


def new_metric_totals(device: torch.device | str) -> torch.Tensor:
    """Allocate the five-scalar epoch accumulator on the compute device."""
    return torch.zeros(STAT_COUNT, dtype=torch.float64, device=device)

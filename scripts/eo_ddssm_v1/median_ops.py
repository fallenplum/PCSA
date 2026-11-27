"""Finite-masked median primitive for EO-DDSSM V1 static and dynamic references."""
from __future__ import annotations

import torch

MAX_REF_CURVES = 5


def supported_median(values: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute differentiable masked median over the 5 reference curve slots.

    All entries of ``values`` (including masked-out slots) must be finite so
    invalid placeholders cannot inject NaN/Inf gradients through ``where``.
    A knot is supported only when at least 3 of the 5 slots are valid; even
    supported counts (4) average the two middle sorted values.
    """
    if values.shape != mask.shape or values.ndim < 1 or values.shape[-1] != MAX_REF_CURVES or mask.dtype != torch.bool:
        raise ValueError("invalid reference interface")
    if not torch.isfinite(values).all():
        raise ValueError("nonfinite median input")

    x = torch.where(mask, values, torch.zeros_like(values))
    order = torch.argsort(x, dim=-1, stable=True)
    x = x.gather(-1, order)
    m = mask.gather(-1, order)
    # Place valid slots first while preserving ascending order within valid slots.
    valid_first = torch.argsort((~m).to(torch.int64), dim=-1, stable=True)
    x = x.gather(-1, valid_first)
    n = mask.sum(dim=-1)
    lo = ((n - 1).clamp_min(0) // 2).unsqueeze(-1)
    hi = (n // 2).unsqueeze(-1)
    y = 0.5 * x.gather(-1, lo).squeeze(-1) + 0.5 * x.gather(-1, hi).squeeze(-1)
    supported = n >= 3
    return torch.where(supported, y, torch.zeros_like(y)), supported


def supported_median_curve_axis(values: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply ``supported_median`` along curve slot axis ``dim=2`` of ``[B,2,5,G]``."""
    if values.ndim != 4 or values.shape[1:3] != (2, MAX_REF_CURVES) or mask.shape != values.shape:
        raise ValueError("expected shape [B,2,5,G] with matching bool mask")
    return supported_median(values.movedim(2, -1), mask.movedim(2, -1))

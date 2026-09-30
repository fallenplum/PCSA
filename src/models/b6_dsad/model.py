"""Residual-space dual decoder mixing primitive for B6."""
from __future__ import annotations

import torch


def mix_residuals(b0_residual: torch.Tensor, b5_residual: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Mix two residual trajectories; the SOH anchor is added by the branches."""
    if b0_residual.shape != b5_residual.shape:
        raise ValueError("B0 and B5 residual shapes differ")
    return (1.0 - alpha.reshape(-1, 1)) * b0_residual + alpha.reshape(-1, 1) * b5_residual

"""Trainable smooth functional basis for B5."""

from __future__ import annotations

import torch
from torch import nn


class CubicSplineFunctionalBasis(nn.Module):
    """Rank-8 functions represented by fixed absolute-horizon splines."""

    def __init__(self, spline_matrix: torch.Tensor, rank: int = 8) -> None:
        super().__init__()
        if spline_matrix.ndim != 2 or spline_matrix.shape[1] != 64:
            raise ValueError("B5 locks a [horizon,64] cubic-spline matrix")
        if rank != 8:
            raise ValueError("B5 locks rank=8")
        self.rank = int(rank)
        self.horizon = int(spline_matrix.shape[0])
        self.control_points = nn.Parameter(torch.zeros(rank, 64, dtype=torch.float32))
        self.register_buffer("spline_matrix", spline_matrix.detach().float().clone(), persistent=True)

    def forward(self) -> torch.Tensor:
        return self.control_points @ self.spline_matrix.transpose(0, 1)

    def orthogonality_penalty(self) -> torch.Tensor:
        basis = self()
        identity = torch.eye(self.rank, device=basis.device, dtype=basis.dtype)
        return (basis @ basis.transpose(0, 1) - identity).square().sum()

    def smoothness_penalty(self) -> torch.Tensor:
        return torch.diff(self(), n=2, dim=1).square().mean()

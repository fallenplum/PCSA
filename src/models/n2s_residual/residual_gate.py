from __future__ import annotations

import torch
from torch import nn


class StaticResidualScale(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(128))

    def forward(self, h_base: torch.Tensor, residual: torch.Tensor, residual_pre: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale = torch.sigmoid(self.logits).view(1, 1, 128)
        return scale * residual, scale.expand(h_base.shape[0], h_base.shape[1], -1)


class DynamicResidualGate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128 + 64 + 1, 64), nn.GELU(), nn.Linear(64, 128))

    def forward(self, h_base: torch.Tensor, residual: torch.Tensor, residual_pre: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gate = torch.sigmoid(self.net(torch.cat([h_base, residual_pre, q], dim=-1)))
        return gate * residual, gate

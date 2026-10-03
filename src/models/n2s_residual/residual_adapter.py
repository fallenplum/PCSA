from __future__ import annotations

import torch
from torch import nn


class ResidualAdapter(nn.Module):
    """512-D shared-conv side representation mapped to a zero-start residual."""

    def __init__(self) -> None:
        super().__init__()
        self.pre = nn.Linear(512, 64)
        self.activation = nn.GELU()
        self.out = nn.Linear(64, 128)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pre = self.activation(self.pre(features))
        return self.out(pre), pre

    def zero_initialized(self) -> bool:
        return bool(torch.equal(self.out.weight.detach(), torch.zeros_like(self.out.weight)) and torch.equal(self.out.bias.detach(), torch.zeros_like(self.out.bias)))

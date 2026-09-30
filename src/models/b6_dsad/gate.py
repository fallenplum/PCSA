"""Tiny fixed B6 prefix-conditioned mixing gate."""
from __future__ import annotations

import torch
from torch import nn


class DSADGate(nn.Module):
    def __init__(self, input_dim: int = 144) -> None:
        super().__init__()
        if input_dim != 144:
            raise ValueError("B6 gate input is locked to 144")
        self.net = nn.Sequential(
            nn.LayerNorm(144),
            nn.Linear(144, 32),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[-1] != 144:
            raise ValueError("expected [batch,144] gate features")
        return self.net(x).squeeze(-1)


def trainable_parameter_count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)

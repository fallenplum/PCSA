from __future__ import annotations

import torch
from torch import nn


class CausalStateObservationEncoder(nn.Module):
    """Two-layer unidirectional GRU for [q, chi, relative_cycle]."""

    def __init__(self) -> None:
        super().__init__()
        self.input = nn.Sequential(nn.Linear(3, 32), nn.GELU())
        self.gru = nn.GRU(32, 64, num_layers=2, dropout=0.10, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gru(self.input(x))[0]


class EEContextEncoder(nn.Module):
    """One-layer GRU for masked standardized EE context."""

    def __init__(self) -> None:
        super().__init__()
        self.gru = nn.GRU(3, 16, num_layers=1, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gru(x)[1][-1]

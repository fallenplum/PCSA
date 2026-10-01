from __future__ import annotations

import torch
from torch import nn


class AssimilatedStateHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_head = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))
        self.chi_head = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))
        self.z_head = nn.Sequential(nn.Linear(64, 8), nn.Tanh())

    def forward(self, h: torch.Tensor):
        q = self.q_head(h).squeeze(-1)
        chi = self.chi_head(h).squeeze(-1)
        z_b = self.z_head(h[:, -1])
        return q, chi, z_b

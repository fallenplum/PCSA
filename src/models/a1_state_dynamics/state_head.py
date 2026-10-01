from __future__ import annotations

import torch
from torch import nn


class PartiallyIdentifiableStateHead(nn.Module):
    """Supervised q/chi coordinates plus unresolved latent z."""

    def __init__(self, z_dim: int = 8) -> None:
        super().__init__()
        if z_dim != 8:
            raise ValueError("A1 locks z_dim=8 for the full model")
        self.q_head = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))
        self.chi_head = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))
        self.z_head = nn.Linear(64, z_dim)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.q_head(h).squeeze(-1), self.chi_head(h).squeeze(-1), self.z_head(h)


class ObservedOnlyStateHead(nn.Module):
    """P1B Z0 state head with no unresolved latent state."""

    def __init__(self) -> None:
        super().__init__()
        self.q_head = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))
        self.chi_head = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.q_head(h).squeeze(-1), self.chi_head(h).squeeze(-1), h.new_zeros((*h.shape[:-1], 0))

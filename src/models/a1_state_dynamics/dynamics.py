from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class PhysicsStructuredDynamics(nn.Module):
    """Autonomous state dynamics with nonnegative degradation and recovery rates."""

    def __init__(self, state_dim: int = 10, context_dim: int = 16, recovery: bool = True) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.context_dim = context_dim
        self.recovery = recovery
        in_dim = state_dim + context_dim
        self.d_net = nn.Sequential(nn.Linear(in_dim, 64), nn.GELU(), nn.Linear(64, 1))
        if recovery:
            self.r_net = nn.Sequential(nn.Linear(in_dim, 64), nn.GELU(), nn.Linear(64, 1))
        else:
            self.r_net = None
        other_dim = state_dim - 1
        self.other_net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, other_dim)
        )

    def rates(self, state: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([state, context], dim=-1)
        d = F.softplus(self.d_net(x))
        r = F.softplus(self.r_net(x)) if self.r_net is not None else torch.zeros_like(d)
        return d.squeeze(-1), r.squeeze(-1)

    def forward(self, state: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state, context], dim=-1)
        d, r = self.rates(state, context)
        other = 2.0 * torch.tanh(self.other_net(x) / 2.0)
        qdot = (-d + r).unsqueeze(-1)
        return torch.cat([qdot, other], dim=-1)

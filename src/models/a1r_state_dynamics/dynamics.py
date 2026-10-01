from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from typing import List, Tuple


class PhysicalCycleDynamics(nn.Module):
    """Vector field ds/dn in physical battery-cycle units."""

    def __init__(self, q_rate_scale: float, chi_rate_scale: float, recovery: bool = True) -> None:
        super().__init__()
        self.register_buffer("q_rate_scale", torch.tensor(float(q_rate_scale), dtype=torch.float32))
        self.register_buffer("chi_rate_scale", torch.tensor(float(chi_rate_scale), dtype=torch.float32))
        self.recovery = recovery
        self.d_net = nn.Sequential(nn.Linear(26, 64), nn.GELU(), nn.Linear(64, 1))
        self.r_net = nn.Sequential(nn.Linear(26, 64), nn.GELU(), nn.Linear(64, 1)) if recovery else None
        self.chi_net = nn.Sequential(nn.Linear(26, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.normal_(self.d_net[-1].weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.d_net[-1].bias, -2.0)
        if self.r_net is not None:
            nn.init.normal_(self.r_net[-1].weight, mean=0.0, std=1e-3)
            nn.init.constant_(self.r_net[-1].bias, -2.0)
        nn.init.normal_(self.chi_net[-1].weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.chi_net[-1].bias, 0.0)

    @torch.jit.export
    def rates(self, state: torch.Tensor, context: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.cat([state, context], dim=-1)
        d = self.q_rate_scale * F.softplus(self.d_net(x).float()).squeeze(-1)
        r = torch.zeros_like(d) if self.r_net is None else self.q_rate_scale * F.softplus(self.r_net(x).float()).squeeze(-1)
        chi_dot = self.chi_rate_scale * torch.tanh(self.chi_net(x).float()).squeeze(-1)
        return d, r, chi_dot

    def forward(self, state: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        d, r, chi_dot = self.rates(state, context)
        return torch.stack([-d + r, chi_dot], dim=-1)

    @torch.jit.export
    def rollout(self, initial_state: torch.Tensor, context: torch.Tensor, hmax: int = 5000, anchors: int = 128, max_step: int = 10) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Scripted RK4 rollout; all loop bounds are physical-cycle quantities."""
        n_future = hmax - 100
        tau = torch.linspace(1.0, float(n_future), anchors, device=initial_state.device, dtype=torch.float32)
        state = initial_state.float()
        states = torch.jit.annotate(List[torch.Tensor], [])
        rates = torch.jit.annotate(List[torch.Tensor], [])
        previous = 0.0
        for i in range(anchors):
            current = tau[i]
            delta = current - previous
            n_steps = int(torch.ceil(delta / float(max_step)).item())
            h = delta / float(n_steps)
            for _ in range(n_steps):
                k1 = self(state, context)
                k2 = self(state + 0.5 * h * k1, context)
                k3 = self(state + 0.5 * h * k2, context)
                k4 = self(state + h * k3, context)
                state = state + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            d, r, chi_dot = self.rates(state, context)
            states.append(state)
            rates.append(torch.stack([d, r, chi_dot], dim=-1))
            previous = current
        return torch.stack(states, dim=1), torch.stack(rates, dim=1), tau

from __future__ import annotations

import torch
from torch import nn

from src.models.degradation_queryformer.model import deterministic_linear_interpolate
from .dynamics import PhysicsStructuredDynamics
from .encoders import CausalStateObservationEncoder, EEContextEncoder
from .rk4 import rk4_step, rollout_fixed_rk4
from .state_head import ObservedOnlyStateHead, PartiallyIdentifiableStateHead


class A1StateDynamics(nn.Module):
    """Full A1 model; future initial q is always the predicted q state."""

    def __init__(self, z_dim: int = 8, recovery: bool = True, include_chi: bool = True) -> None:
        super().__init__()
        if z_dim != 8:
            raise ValueError("A1 full model fixes z_dim=8")
        if not include_chi:
            raise ValueError("Use the dedicated P1B no-chi model when include_chi=False")
        self.include_chi = include_chi
        self.state_encoder = CausalStateObservationEncoder()
        self.state_head = PartiallyIdentifiableStateHead(z_dim=z_dim)
        self.context_encoder = EEContextEncoder()
        self.dynamics = PhysicsStructuredDynamics(state_dim=2 + z_dim, recovery=recovery)

    def encode(self, obs: torch.Tensor, context: torch.Tensor):
        h = self.state_encoder(obs)
        q_hat, chi_hat, z = self.state_head(h)
        c = self.context_encoder(context)
        state_seq = torch.cat([q_hat.unsqueeze(-1), chi_hat.unsqueeze(-1), z], dim=-1)
        return h, state_seq, c

    def forward(self, obs: torch.Tensor, context: torch.Tensor, hmax: int = 5000, anchors: int = 128):
        h, state_seq, c = self.encode(obs, context)
        initial_state = state_seq[:, -1, :]
        future_states, rates = rollout_fixed_rk4(self.dynamics, initial_state, c, hmax=hmax, anchors=anchors)
        q_full = deterministic_linear_interpolate(future_states[..., 0], hmax)
        return {"h": h, "state_seq": state_seq, "context": c, "future_states": future_states, "future_q": q_full, "rates": rates}

    def prefix_step(self, state_seq: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """One observed-cycle RK4 step using the same autonomous field."""
        return rk4_step(self.dynamics, state_seq, context, 1.0 / 5000.0)


class DirectAbsoluteTrajectory(nn.Module):
    """Matched absolute decoder with the same causal state/context encoders."""

    def __init__(self) -> None:
        super().__init__()
        self.state_encoder = CausalStateObservationEncoder()
        self.state_head = PartiallyIdentifiableStateHead(z_dim=8)
        self.context_encoder = EEContextEncoder()
        self.trajectory_head = nn.Sequential(nn.Linear(80, 128), nn.GELU(), nn.Dropout(0.10), nn.Linear(128, 128))

    def encode(self, obs: torch.Tensor, context: torch.Tensor):
        h = self.state_encoder(obs)
        q_hat, chi_hat, z = self.state_head(h)
        c = self.context_encoder(context)
        return h, torch.cat([q_hat.unsqueeze(-1), chi_hat.unsqueeze(-1), z], dim=-1), c

    def forward(self, obs: torch.Tensor, context: torch.Tensor, hmax: int = 5000):
        h, state_seq, c = self.encode(obs, context)
        anchors = self.trajectory_head(torch.cat([h[:, -1], c], dim=-1))
        q_full = deterministic_linear_interpolate(anchors, hmax)
        return {"h": h, "state_seq": state_seq, "context": c, "future_states": None, "future_q": q_full, "rates": None, "anchors": anchors}

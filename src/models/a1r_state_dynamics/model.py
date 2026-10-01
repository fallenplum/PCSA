from __future__ import annotations

import torch
from torch import nn

from src.models.degradation_queryformer.model import deterministic_linear_interpolate
from .dynamics import PhysicalCycleDynamics
from .encoders import CausalStateObservationEncoder, EEContextEncoder
from .rk4 import rollout_physical_cycles, rk4_step
from .state_head import AssimilatedStateHead


class _SharedA1R(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.state_encoder = CausalStateObservationEncoder()
        self.state_head = AssimilatedStateHead()
        self.context_encoder = EEContextEncoder()

    def encode(self, obs: torch.Tensor, ee_context: torch.Tensor):
        h = self.state_encoder(obs)
        q_hat, chi_hat, z_b = self.state_head(h)
        ee = self.context_encoder(ee_context)
        context = torch.cat([z_b, ee], dim=-1)
        return h, q_hat, chi_hat, z_b, ee, context


class DirectStateAbsoluteR(_SharedA1R):
    """M0 matched direct absolute decoder with explicit qK/chiK access."""

    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Sequential(nn.Linear(26, 128), nn.GELU(), nn.Dropout(0.10), nn.Linear(128, 128))

    def forward(self, obs, ee_context, chi_last=None):
        h, q_hat, chi_hat, z_b, ee, context = self.encode(obs, ee_context)
        qk = obs[:, -1, 0]
        chik = obs[:, -1, 1] if chi_last is None else chi_last
        anchors = self.head(torch.cat([qk.unsqueeze(-1), chik.unsqueeze(-1), z_b, ee], dim=-1))
        future_q = deterministic_linear_interpolate(anchors, 4900)
        return {"h": h, "q_hat": q_hat, "chi_hat": chi_hat, "z_b": z_b, "ee": ee, "context": context, "future_states": None, "future_q": future_q, "future_tau": None, "rates": None, "anchors": anchors, "init_state": torch.stack([qk, chik], dim=-1)}


class StateDynamicsR(_SharedA1R):
    """M1 predicted-state or M2 observed-state assimilated dynamics."""

    def __init__(self, q_rate_scale: float, chi_rate_scale: float, init_mode: str = "predicted", recovery: bool = True) -> None:
        super().__init__()
        if init_mode not in {"predicted", "observed"}:
            raise ValueError(init_mode)
        self.init_mode = init_mode
        self.dynamics = torch.jit.script(PhysicalCycleDynamics(q_rate_scale, chi_rate_scale, recovery=recovery))

    def forward(self, obs, ee_context, chi_last=None):
        h, q_hat, chi_hat, z_b, ee, context = self.encode(obs, ee_context)
        if self.init_mode == "predicted":
            init = torch.stack([q_hat[:, -1], chi_hat[:, -1]], dim=-1).float()
        else:
            chik = obs[:, -1, 1] if chi_last is None else chi_last
            init = torch.stack([obs[:, -1, 0], chik], dim=-1).float()
        states, rates, tau = self.dynamics.rollout(init, context)
        future_q = deterministic_linear_interpolate(states[..., 0], 4900)
        return {"h": h, "q_hat": q_hat, "chi_hat": chi_hat, "z_b": z_b, "ee": ee, "context": context, "future_states": states, "future_q": future_q, "future_tau": tau, "rates": rates, "anchors": states[..., 0], "init_state": init}

    def observed_rate(self, obs, context):
        return self.dynamics(obs[..., :2], context)

    def one_cycle(self, state, context):
        return rk4_step(self.dynamics, state, context, 1.0)

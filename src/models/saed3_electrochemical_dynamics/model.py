"""Electrochemical degradation-dynamics model.

This module is deliberately a single, predeclared architecture rather than a
search space.  It keeps the three axes explicit:

* a within-cycle convolutional encoder produces local curve-region tokens;
* two mechanism-oriented streams evolve those tokens along the cycle axis;
* a shared future transition operator predicts a degradation rate and
  integrates it from the observed SOH anchor.

The names ``thermodynamic`` and ``kinetic`` describe learned partitions.  They
are not claims that the latent variables identify microscopic mechanisms.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class SAED3Output:
    trajectory_queries: torch.Tensor
    rate_queries: torch.Tensor
    interval_queries: torch.Tensor
    mechanism_weights: torch.Tensor
    thermodynamic_history: torch.Tensor
    kinetic_history: torch.Tensor
    degradation_state: torch.Tensor


class WithinCycleElectrochemicalEncoder(nn.Module):
    """Encode each cycle into local within-cycle curve-region tokens."""

    def __init__(self, in_channels: int, physical_dim: int, d_model: int, local_bins: int) -> None:
        super().__init__()
        self.local_bins = int(local_bins)
        self.curve = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=9, stride=4, padding=4),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=7, stride=4, padding=3),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(self.local_bins),
        )
        self.curve_projection = nn.Linear(64, d_model)
        self.physical_projection = nn.Sequential(
            nn.Linear(physical_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.local_position = nn.Parameter(torch.zeros(1, 1, self.local_bins, d_model))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, curves: torch.Tensor, physical: torch.Tensor) -> torch.Tensor:
        batch, cycles, channels, length = curves.shape
        local = self.curve(curves.reshape(batch * cycles, channels, length))
        local = local.transpose(1, 2)
        local = self.curve_projection(local).reshape(batch, cycles, self.local_bins, -1)
        local = local + self.physical_projection(physical).unsqueeze(2)
        return self.norm(local + self.local_position[:, :, : self.local_bins])


class _TemporalMechanismStream(nn.Module):
    """Cross-cycle evolution encoder for one learned mechanism stream."""

    def __init__(self, d_model: int, n_heads: int, hidden_dim: int, layers: int, context_cycles: int, dropout: float) -> None:
        super().__init__()
        self.evolution_projection = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.position = nn.Parameter(torch.zeros(1, context_cycles, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, cycle_tokens: torch.Tensor, cycle_mask: torch.Tensor) -> torch.Tensor:
        difference = torch.zeros_like(cycle_tokens)
        difference[:, 1:] = cycle_tokens[:, 1:] - cycle_tokens[:, :-1]
        evolution = self.evolution_projection(torch.cat([cycle_tokens, difference], dim=-1))
        evolution = evolution + self.position[:, : cycle_tokens.shape[1]]
        return self.norm(self.temporal(evolution, src_key_padding_mask=~cycle_mask.bool()))


class SAED3ElectrochemicalDynamicsModel(nn.Module):
    """State-anchored electrochemical degradation-dynamics forecaster.

    The input contains only the first 100 observed cycles and source-train
    normalized physical features.  The current encoded SOH is used as the
    reconstruction boundary condition; no future target or EOL quantity is
    consumed.
    """

    def __init__(
        self,
        *,
        in_channels: int = 4,
        physical_dim: int = 3,
        d_model: int = 128,
        local_bins: int = 8,
        context_cycles: int = 100,
        history_layers: int = 2,
        n_heads: int = 8,
        hidden_dim: int = 256,
        transition_hidden: int = 256,
        dropout: float = 0.1,
        query_count: int = 128,
        horizon: int = 5000,
    ) -> None:
        super().__init__()
        self.context_cycles = int(context_cycles)
        self.horizon = int(horizon)
        self.query_count = int(query_count)
        self.d_model = int(d_model)
        self.local_bins = int(local_bins)
        self.encoder = WithinCycleElectrochemicalEncoder(in_channels, physical_dim, d_model, local_bins)
        self.mechanism_router = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 2),
        )
        self.thermodynamic_stream = _TemporalMechanismStream(d_model, n_heads, hidden_dim, history_layers, context_cycles, dropout)
        self.kinetic_stream = _TemporalMechanismStream(d_model, n_heads, hidden_dim, history_layers, context_cycles, dropout)
        self.degradation_state_projection = nn.Sequential(
            nn.Linear(4 * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.state_embedding = nn.Sequential(
            nn.Linear(1, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.horizon_embedding = nn.Sequential(
            nn.Linear(2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.transition = nn.Sequential(
            nn.Linear(2 * d_model, transition_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(transition_hidden, d_model),
        )
        self.transition_norm = nn.LayerNorm(d_model)
        self.rate_head = nn.Sequential(
            nn.Linear(2 * d_model, transition_hidden),
            nn.GELU(),
            nn.Linear(transition_hidden, 1),
        )
        # A fixed encoded-SOH rate scale keeps the initial trajectory near the
        # anchor while allowing the shared operator to learn longer-horizon
        # degradation.  It is a protocol constant, not a tuned cell parameter.
        self.rate_scale = 0.002
        nn.init.constant_(self.rate_head[-1].bias, -4.0)
        positions = torch.linspace(float(context_cycles), float(horizon - 1), query_count)
        self.register_buffer("query_positions", positions, persistent=True)

    def _future_features(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        positions = self.query_positions.to(device=device, dtype=dtype)
        scaled = positions / float(max(self.horizon - 1, 1))
        return torch.stack([scaled, scaled.square()], dim=-1)

    @staticmethod
    def _masked_mean(tokens: torch.Tensor, cycle_mask: torch.Tensor) -> torch.Tensor:
        weights = cycle_mask.to(tokens.dtype).unsqueeze(-1)
        return (tokens * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

    @staticmethod
    def _last_valid(tokens: torch.Tensor, cycle_mask: torch.Tensor) -> torch.Tensor:
        last_index = cycle_mask.to(torch.long).sum(dim=1).clamp_min(1) - 1
        batch_index = torch.arange(tokens.shape[0], device=tokens.device)
        return tokens[batch_index, last_index]

    def encode_history(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor) -> tuple[torch.Tensor, ...]:
        local = self.encoder(curves, physical)
        router_logits = self.mechanism_router(local)
        mechanism_weights = torch.softmax(router_logits, dim=-1)
        thermo_local = local * mechanism_weights[..., 0:1]
        kinetic_local = local * mechanism_weights[..., 1:2]
        thermo_cycle = thermo_local.mean(dim=2)
        kinetic_cycle = kinetic_local.mean(dim=2)
        thermo_history = self.thermodynamic_stream(thermo_cycle, cycle_mask)
        kinetic_history = self.kinetic_stream(kinetic_cycle, cycle_mask)
        summary_parts = (
            self._masked_mean(thermo_history, cycle_mask),
            self._masked_mean(kinetic_history, cycle_mask),
            self._last_valid(thermo_history, cycle_mask),
            self._last_valid(kinetic_history, cycle_mask),
        )
        degradation_state = self.degradation_state_projection(torch.cat(summary_parts, dim=-1))
        return degradation_state, mechanism_weights, thermo_history, kinetic_history

    def forward(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor | None, anchor_soh: torch.Tensor) -> SAED3Output:
        if cycle_mask is None:
            cycle_mask = torch.ones(curves.shape[:2], dtype=torch.bool, device=curves.device)
        degradation_state, mechanism_weights, thermo_history, kinetic_history = self.encode_history(curves, physical, cycle_mask)
        state = degradation_state + self.state_embedding(anchor_soh.to(degradation_state.dtype).reshape(-1, 1))
        future_features = self._future_features(curves.device, degradation_state.dtype)
        horizon_embed = self.horizon_embedding(future_features).unsqueeze(0).expand(curves.shape[0], -1, -1)
        positions = self.query_positions.to(device=curves.device, dtype=degradation_state.dtype)
        previous = torch.cat([positions.new_tensor([float(self.context_cycles)]), positions[:-1]])
        intervals = positions - previous
        intervals = intervals.clamp_min(0.0)
        delta_tau = intervals / float(max(self.horizon - 1, 1))
        latent = state
        cumulative = torch.zeros(curves.shape[0], device=curves.device, dtype=degradation_state.dtype)
        predictions = []
        rates = []
        for index in range(self.query_count):
            h = horizon_embed[:, index]
            latent_delta = torch.tanh(self.transition(torch.cat([latent, h], dim=-1))) * delta_tau[index]
            latent = self.transition_norm(latent + latent_delta)
            rate_input = torch.cat([latent, h + self.state_embedding(anchor_soh.to(degradation_state.dtype).reshape(-1, 1))], dim=-1)
            rate = torch.sigmoid(self.rate_head(rate_input).squeeze(-1)) * self.rate_scale
            cumulative = cumulative + rate * intervals[index]
            predictions.append(anchor_soh.to(degradation_state.dtype) - cumulative)
            rates.append(rate)
        trajectory = torch.stack(predictions, dim=-1)
        rate_queries = torch.stack(rates, dim=-1)
        return SAED3Output(
            trajectory_queries=trajectory,
            rate_queries=rate_queries,
            interval_queries=intervals,
            mechanism_weights=mechanism_weights,
            thermodynamic_history=thermo_history,
            kinetic_history=kinetic_history,
            degradation_state=degradation_state,
        )


"""SAED-1 phenotype/evolution decomposition with matched correction capacity."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from src.models.n1_history_query.model import N1HistoryQueryModel


class AuxProfileEncoder(nn.Module):
    """Dropout-free profile encoder; coordinate is an explicit fourth input."""

    def __init__(self, d_model: int = 128) -> None:
        super().__init__()
        self.curve = nn.Sequential(
            nn.Conv1d(4, 32, kernel_size=9, stride=4, padding=4),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=7, stride=4, padding=3),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(8),
        )
        self.projection = nn.Sequential(
            nn.Linear(64 * 8, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(self, physical: torch.Tensor, coordinate: torch.Tensor) -> torch.Tensor:
        if physical.ndim != 3 or coordinate.ndim != 3:
            raise ValueError("profile inputs must be [B,3,300] and [B,1,300]")
        if physical.shape[0] != coordinate.shape[0] or physical.shape[-1] != coordinate.shape[-1]:
            raise ValueError("profile physical/coordinate shape mismatch")
        return self.projection(self.curve(torch.cat([physical, coordinate], dim=1)).flatten(1))


@dataclass
class SAED1Output:
    trajectory_queries: torch.Tensor
    base_queries: torch.Tensor
    correction: torch.Tensor
    phenotype: torch.Tensor
    evolution: torch.Tensor
    interaction: torch.Tensor


class SAED1Model(nn.Module):
    """Locked A0 path plus a zero-gated phenotype/evolution correction branch."""

    def __init__(
        self,
        *,
        d_model: int = 128,
        history_layers: int = 4,
        n_heads: int = 8,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        query_count: int = 128,
        context_cycles: int = 100,
        horizon: int = 5000,
    ) -> None:
        super().__init__()
        self.base = N1HistoryQueryModel(
            "N1-C0_DIRECT",
            d_model=d_model,
            history_layers=history_layers,
            n_heads=n_heads,
            hidden_dim=hidden_dim,
            dropout=dropout,
            query_count=query_count,
            context_cycles=context_cycles,
            horizon=horizon,
        )
        self.phenotype_encoder = AuxProfileEncoder(d_model)
        self.evolution_encoder = AuxProfileEncoder(d_model)
        self.evolution_temporal = nn.GRU(d_model, d_model, num_layers=2, batch_first=True, dropout=0.0)
        self.interaction = nn.Sequential(
            nn.Linear(4 * d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.horizon_embedding = nn.Sequential(
            nn.Linear(2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.correction_head = nn.Sequential(
            nn.Linear(2 * d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.alpha = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def forward(
        self,
        curves: torch.Tensor,
        physical: torch.Tensor,
        cycle_mask: torch.Tensor,
        phenotype_input: torch.Tensor,
        phenotype_coordinate: torch.Tensor,
        evolution_input: torch.Tensor,
        evolution_coordinate: torch.Tensor,
    ) -> SAED1Output:
        # Keep the complete A0 path first.  The auxiliary branch has no dropout,
        # so its deterministic transforms cannot alter A0's stochastic order.
        base_output = self.base(curves, physical, cycle_mask)
        z_phen = self.phenotype_encoder(phenotype_input, phenotype_coordinate)
        batch, cycles, channels, length = evolution_input.shape
        flat_evo = evolution_input.reshape(batch * cycles, channels, length)
        flat_coord = evolution_coordinate.reshape(batch * cycles, 1, length)
        tokens = self.evolution_encoder(flat_evo, flat_coord).reshape(batch, cycles, -1)
        temporal, _hidden = self.evolution_temporal(tokens)
        weights = cycle_mask.to(temporal.dtype).unsqueeze(-1)
        z_evo = (temporal * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        z_int = self.interaction(torch.cat([z_phen, z_evo, z_phen * z_evo, (z_phen - z_evo).abs()], dim=-1))
        positions = self.base.query_positions.to(device=curves.device, dtype=curves.dtype)
        scaled = positions / float(max(self.base.horizon - 1, 1))
        horizon = self.horizon_embedding(torch.stack([scaled, scaled.square()], dim=-1)).unsqueeze(0).expand(batch, -1, -1)
        correction = self.correction_head(torch.cat([z_int.unsqueeze(1).expand(-1, horizon.shape[1], -1), horizon], dim=-1)).squeeze(-1)
        queries = base_output.trajectory_queries + self.alpha.to(base_output.trajectory_queries.dtype) * correction
        return SAED1Output(queries, base_output.trajectory_queries, correction, z_phen, z_evo, z_int)

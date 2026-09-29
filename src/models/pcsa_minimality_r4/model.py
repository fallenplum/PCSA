"""Prompt-defined minimal anchored trajectory model for PCSA R4 M3.

The model intentionally accepts only frozen backbone tokens, a visible-cycle
mask, and an optional current-SOH anchor.  It has no physical descriptor,
state, pattern, stage-pyramid, latent-delta, or dual-coordinate branch.
"""
from __future__ import annotations

import torch
from torch import nn

from src.models.degradation_queryformer.model import deterministic_linear_interpolate


class MinimalAnchoredTrajectoryModel(nn.Module):
    """z_t + ordinary Transformer + masked mean + anchor MLP."""

    def __init__(
        self,
        moirai_dim: int,
        hidden_dim: int = 128,
        horizon: int = 5000,
        anchor_count: int = 128,
        temporal_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.anchor_count = anchor_count
        self.moirai_projection = nn.Sequential(
            nn.LayerNorm(moirai_dim),
            nn.Linear(moirai_dim, hidden_dim),
            nn.GELU(),
        )
        self.cycle_position = nn.Parameter(torch.zeros(1, 100, hidden_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            layer,
            num_layers=temporal_layers,
            enable_nested_tensor=False,
        )
        self.anchor_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, anchor_count),
        )
        nn.init.normal_(self.cycle_position, std=0.02)

    def forward(
        self,
        moirai_features: torch.Tensor,
        cycle_mask: torch.Tensor,
        trajectory_baseline: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tokens = self.moirai_projection(moirai_features.float())
        tokens = tokens + self.cycle_position[:, : tokens.shape[1]]
        tokens = tokens.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        tokens = self.temporal_encoder(
            tokens,
            src_key_padding_mask=~cycle_mask,
        )
        tokens = tokens.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        denominator = cycle_mask.sum(dim=1, keepdim=True).clamp_min(1)
        pooled = tokens.sum(dim=1) / denominator.to(tokens)
        anchors = self.anchor_head(pooled)
        trajectory = deterministic_linear_interpolate(
            anchors.unsqueeze(1), self.horizon
        ).squeeze(1)
        if trajectory_baseline is not None:
            trajectory = trajectory + trajectory_baseline.reshape(-1, 1)
        return trajectory

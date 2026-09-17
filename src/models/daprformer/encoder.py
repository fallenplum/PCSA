from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn


class BatteryEncoder(nn.Module, ABC):
    """Common interface for early-cycle battery encoders."""

    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        metadata: torch.Tensor | None,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return battery embedding [B, d] and cycle tokens [B, K, d]."""


class ResidualPointConv(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(1, hidden_dim)
        self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(self.norm(x))
        x = torch.nn.functional.gelu(x)
        x = self.dropout(self.conv2(x))
        return residual + x


class CycleConvTransformerEncoder(BatteryEncoder):
    """Encode each raw cycle with point convolutions, then model cycle dynamics."""

    def __init__(
        self,
        input_channels: int,
        hidden_dim: int,
        max_cycles: int,
        cycle_layers: int,
        n_heads: int,
        dropout: float,
        metadata_dim: int = 0,
    ) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.hidden_dim = hidden_dim
        self.metadata_dim = metadata_dim
        self.point_projection = nn.Linear(input_channels * 2, hidden_dim)
        self.point_blocks = nn.Sequential(
            ResidualPointConv(hidden_dim, dropout),
            ResidualPointConv(hidden_dim, dropout),
        )
        self.point_score = nn.Linear(hidden_dim, 1)
        self.cycle_pool = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
        )
        self.cycle_position = nn.Parameter(torch.zeros(1, max_cycles, hidden_dim))
        cycle_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.cycle_transformer = nn.TransformerEncoder(cycle_layer, num_layers=cycle_layers)
        self.final_pool = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3 + metadata_dim),
            nn.Linear(hidden_dim * 3 + metadata_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        nn.init.normal_(self.cycle_position, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        metadata: torch.Tensor | None,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError(f"Expected X [B,K,L,C], got {tuple(x.shape)}")
        if valid_mask.shape != x.shape:
            raise ValueError("valid_mask must have the same shape as X")
        batch, cycles, points, channels = x.shape
        if channels != self.input_channels:
            raise ValueError(f"Expected {self.input_channels} channels, got {channels}")

        features = torch.cat([x, valid_mask.to(dtype=x.dtype)], dim=-1)
        point_tokens = self.point_projection(features)
        point_tokens = point_tokens.view(batch * cycles, points, self.hidden_dim).transpose(1, 2)
        point_tokens = self.point_blocks(point_tokens).transpose(1, 2)

        point_valid = valid_mask.any(dim=-1).view(batch * cycles, points)
        scores = self.point_score(point_tokens).squeeze(-1)
        scores = scores.masked_fill(~point_valid, -1e4)
        weights = torch.softmax(scores, dim=-1)
        weights = weights * point_valid.to(dtype=weights.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        attended = torch.sum(point_tokens * weights.unsqueeze(-1), dim=1)
        masked_tokens = point_tokens.masked_fill(~point_valid.unsqueeze(-1), -1e4)
        maximum = masked_tokens.amax(dim=1)
        maximum = torch.where(torch.isfinite(maximum) & (maximum > -1e3), maximum, torch.zeros_like(maximum))
        cycle_tokens = self.cycle_pool(torch.cat([attended, maximum], dim=-1)).view(batch, cycles, -1)

        cycle_valid = valid_mask.any(dim=(-1, -2))
        cycle_tokens = cycle_tokens + self.cycle_position[:, :cycles, :]
        cycle_tokens = self.cycle_transformer(cycle_tokens, src_key_padding_mask=~cycle_valid)
        cycle_weight = cycle_valid.to(dtype=cycle_tokens.dtype)
        mean_pool = (cycle_tokens * cycle_weight.unsqueeze(-1)).sum(dim=1)
        mean_pool = mean_pool / cycle_weight.sum(dim=1, keepdim=True).clamp_min(1.0)
        max_pool = cycle_tokens.masked_fill(~cycle_valid.unsqueeze(-1), -1e4).amax(dim=1)
        max_pool = torch.where(max_pool > -1e3, max_pool, torch.zeros_like(max_pool))
        last_index = cycle_valid.to(torch.int64).sum(dim=1).clamp_min(1) - 1
        last_pool = cycle_tokens[torch.arange(batch, device=x.device), last_index]

        pooled = [mean_pool, max_pool, last_pool]
        if self.metadata_dim:
            if metadata is None or metadata.shape != (batch, self.metadata_dim):
                raise ValueError(f"metadata must have shape {(batch, self.metadata_dim)}")
            pooled.append(metadata)
        z = self.final_pool(torch.cat(pooled, dim=-1))
        return z, cycle_tokens

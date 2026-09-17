from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class RawCurveShapeEncoder(nn.Module):
    """Hierarchically encode intra-cycle shapes and cross-cycle evolution."""

    def __init__(
        self,
        hidden_dim: int = 64,
        shape_dim: int = 48,
        pooled_points: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.shape_dim = shape_dim
        self.pooled_points = pooled_points
        cycle_feature_dim = 4 * (pooled_points + 2)
        self.cycle_projection = nn.Sequential(
            nn.LayerNorm(cycle_feature_dim),
            nn.Linear(cycle_feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            layer, num_layers=2, enable_nested_tensor=False
        )
        self.attention = nn.Linear(hidden_dim, 1)
        self.shape_projection = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3),
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, shape_dim),
            nn.Tanh(),
        )

    @staticmethod
    def canonicalize_source(source: torch.Tensor) -> torch.Tensor:
        """Map BatteryLife [B,K,L,7] tensors to V/I/Q/SOC channels."""
        voltage = source[..., 0]
        current = source[..., 1]
        capacity = source[..., 2] + source[..., 3]
        minimum = capacity.amin(dim=-1, keepdim=True)
        span = (capacity.amax(dim=-1, keepdim=True) - minimum).clamp_min(1e-6)
        soc = (capacity - minimum) / span
        return torch.stack([voltage, current, capacity, soc], dim=2)

    def _cycle_features(self, curves: torch.Tensor) -> torch.Tensor:
        batch, cycles, channels, points = curves.shape
        values = curves.float().reshape(batch * cycles * channels, 1, points)
        mean = values.mean(dim=-1)
        std = values.std(dim=-1, unbiased=False).clamp_min(1e-5)
        normalized = (values - mean.unsqueeze(-1)) / std.unsqueeze(-1)
        pooled = F.adaptive_avg_pool1d(normalized, self.pooled_points).squeeze(1)
        scale = torch.cat(
            [torch.sign(mean) * torch.log1p(mean.abs()), torch.log1p(std)], dim=-1
        )
        features = torch.cat([pooled, scale], dim=-1)
        return features.reshape(batch, cycles, channels * (self.pooled_points + 2))

    def encode_tokens(
        self, curves: torch.Tensor, cycle_mask: torch.Tensor
    ) -> torch.Tensor:
        valid = cycle_mask.bool()
        tokens = self.cycle_projection(self._cycle_features(curves))
        positions = torch.linspace(0.0, 1.0, tokens.shape[1], device=tokens.device)
        sinusoid = torch.sin(
            positions.reshape(1, -1, 1)
            * torch.arange(1, self.hidden_dim + 1, device=tokens.device).reshape(1, 1, -1)
        )
        tokens = self.temporal_encoder(
            tokens + 0.05 * sinusoid,
            src_key_padding_mask=~valid,
        )
        return tokens

    def pool_tokens(
        self, tokens: torch.Tensor, cycle_mask: torch.Tensor
    ) -> torch.Tensor:
        valid = cycle_mask.bool()
        weights = self.attention(tokens).squeeze(-1).masked_fill(~valid, -1e4)
        weights = torch.softmax(weights.float(), dim=-1).to(tokens)
        attentive = (tokens * weights.unsqueeze(-1)).sum(dim=1)
        mean = (tokens * valid.unsqueeze(-1)).sum(dim=1) / valid.sum(
            dim=1, keepdim=True
        ).clamp_min(1)
        last_index = valid.sum(dim=1).long().clamp_min(1) - 1
        last = tokens[torch.arange(len(tokens), device=tokens.device), last_index]
        return self.shape_projection(torch.cat([attentive, mean, last], dim=-1))

    def forward(self, curves: torch.Tensor, cycle_mask: torch.Tensor) -> torch.Tensor:
        return self.pool_tokens(self.encode_tokens(curves, cycle_mask), cycle_mask)

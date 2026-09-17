from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class PDCTOutput:
    eol_quantiles_standardized: torch.Tensor
    trajectory_anchor_quantiles: torch.Tensor
    scale_weights: torch.Tensor
    trend_weights: torch.Tensor


class CausalPrefixBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        n_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(hidden_dim)
        self.attention = nn.MultiheadAttention(
            hidden_dim,
            n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.feedforward_norm = nn.LayerNorm(hidden_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        normalized = self.attention_norm(tokens)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            key_padding_mask=~mask,
            need_weights=False,
        )
        tokens = tokens + attended
        tokens = tokens + self.feedforward(self.feedforward_norm(tokens))
        return tokens.masked_fill(~mask.unsqueeze(-1), 0.0)


class MultiScalePrefixMemory(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        windows: tuple[int, ...] = (5, 25, 100),
    ) -> None:
        super().__init__()
        self.windows = windows
        self.scale_embedding = nn.Parameter(
            torch.empty(1, len(windows), hidden_dim)
        )
        self.router = nn.Sequential(
            nn.LayerNorm(hidden_dim * (len(windows) + 1)),
            nn.Linear(hidden_dim * (len(windows) + 1), hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, len(windows)),
        )
        nn.init.normal_(self.scale_embedding, std=0.02)

    @staticmethod
    def _window_pool(
        tokens: torch.Tensor,
        mask: torch.Tensor,
        window: int,
    ) -> torch.Tensor:
        count = mask.sum(dim=1, keepdim=True)
        rank = mask.cumsum(dim=1)
        selected = mask & (rank > (count - window).clamp_min(0))
        weights = selected.to(tokens).unsqueeze(-1)
        return (tokens * weights).sum(dim=1) / weights.sum(
            dim=1
        ).clamp_min(1.0)

    def forward(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled = torch.stack(
            [
                self._window_pool(tokens, mask, window)
                for window in self.windows
            ],
            dim=1,
        )
        pooled = pooled + self.scale_embedding
        last_index = mask.sum(dim=1).clamp_min(1) - 1
        batch_index = torch.arange(len(tokens), device=tokens.device)
        last = tokens[batch_index, last_index]
        weights = torch.softmax(
            self.router(torch.cat([last, pooled.flatten(1)], dim=-1)),
            dim=-1,
        )
        fused = (pooled * weights.unsqueeze(-1)).sum(dim=1)
        return fused, pooled, weights


class ProbabilisticDegradationCoordinateTransformer(nn.Module):
    def __init__(
        self,
        backbone_dim: int = 768,
        physical_dim: int = 3,
        hidden_dim: int = 192,
        anchor_count: int = 128,
        prefix_layers: int = 2,
        decoder_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.15,
        use_eol_condition: bool = True,
        adaptive_trend: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.anchor_count = anchor_count
        self.use_eol_condition = use_eol_condition
        self.adaptive_trend = adaptive_trend
        self.backbone_projection = nn.Sequential(
            nn.LayerNorm(backbone_dim),
            nn.Linear(backbone_dim, hidden_dim),
        )
        self.physical_projection = nn.Sequential(
            nn.LayerNorm(physical_dim),
            nn.Linear(physical_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.position_embedding = nn.Parameter(
            torch.empty(1, 100, hidden_dim)
        )
        self.prefix_blocks = nn.ModuleList(
            [
                CausalPrefixBlock(hidden_dim, n_heads, dropout)
                for _ in range(prefix_layers)
            ]
        )
        self.scale_memory = MultiScalePrefixMemory(hidden_dim)
        self.eol_head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )
        if adaptive_trend:
            self.trend_router = nn.Sequential(
                nn.LayerNorm(hidden_dim * 2),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 4),
            )
            nn.init.zeros_(self.trend_router[-1].weight)
            self.trend_router[-1].bias.data.copy_(
                torch.tensor([-2.0, 2.0, -2.0, -2.0])
            )
        else:
            self.trend_router = None
        coordinate_dim = 7
        self.coordinate_projection = nn.Sequential(
            nn.Linear(coordinate_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.trajectory_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=decoder_layers,
        )
        self.trajectory_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )
        self.register_buffer(
            "anchor_coordinates",
            torch.linspace(0.0, 1.0, anchor_count),
            persistent=True,
        )
        self.register_buffer(
            "trend_powers",
            torch.tensor([0.5, 1.0, 2.0, 4.0]),
            persistent=True,
        )
        nn.init.normal_(self.position_embedding, std=0.01)
        nn.init.zeros_(self.eol_head[-1].weight)
        nn.init.zeros_(self.eol_head[-1].bias)
        nn.init.constant_(self.eol_head[-1].bias[1:], -1.5)
        nn.init.zeros_(self.trajectory_head[-1].weight)
        nn.init.zeros_(self.trajectory_head[-1].bias)
        nn.init.constant_(self.trajectory_head[-1].bias[1:], -2.5)

    @staticmethod
    def _noncrossing(
        raw: torch.Tensor,
    ) -> torch.Tensor:
        median = raw[..., 0]
        lower = median - F.softplus(raw[..., 1])
        upper = median + F.softplus(raw[..., 2])
        return torch.stack([lower, median, upper], dim=-1)

    def forward(
        self,
        backbone: torch.Tensor,
        physical: torch.Tensor,
        prefix_mask: torch.Tensor,
        current_soh_normalized: torch.Tensor,
    ) -> PDCTOutput:
        prefix_mask = prefix_mask.bool()
        tokens = (
            self.backbone_projection(backbone.float())
            + self.physical_projection(physical.float())
            + self.position_embedding[:, : backbone.shape[1]]
        )
        tokens = tokens.masked_fill(~prefix_mask.unsqueeze(-1), 0.0)
        for block in self.prefix_blocks:
            tokens = block(tokens, prefix_mask)
        fused, scale_tokens, scale_weights = self.scale_memory(
            tokens,
            prefix_mask,
        )
        last_index = prefix_mask.sum(dim=1).clamp_min(1) - 1
        batch_index = torch.arange(len(tokens), device=tokens.device)
        last = tokens[batch_index, last_index]
        eol_raw = self.eol_head(torch.cat([last, fused], dim=-1))
        eol_quantiles = self._noncrossing(eol_raw)

        coordinates = self.anchor_coordinates.to(tokens)
        coordinates = coordinates.view(1, -1).expand(len(tokens), -1)
        eol_condition = (
            eol_quantiles[:, 1:2]
            if self.use_eol_condition
            else torch.zeros_like(eol_quantiles[:, 1:2])
        )
        eol_condition = eol_condition.expand(-1, self.anchor_count)
        current = current_soh_normalized.float().unsqueeze(1).expand(
            -1,
            self.anchor_count,
        )
        coordinate_features = torch.stack(
            [
                coordinates,
                torch.sin(torch.pi * coordinates),
                torch.cos(torch.pi * coordinates),
                torch.sin(2.0 * torch.pi * coordinates),
                torch.cos(2.0 * torch.pi * coordinates),
                eol_condition,
                current,
            ],
            dim=-1,
        )
        queries = self.coordinate_projection(coordinate_features)
        memory = torch.cat([tokens, scale_tokens], dim=1)
        scale_mask = torch.ones(
            len(tokens),
            scale_tokens.shape[1],
            dtype=torch.bool,
            device=tokens.device,
        )
        memory_mask = torch.cat([prefix_mask, scale_mask], dim=1)
        decoded = self.trajectory_decoder(
            queries,
            memory,
            memory_key_padding_mask=~memory_mask,
        )
        raw_shape = self.trajectory_head(decoded)
        if self.trend_router is None:
            trend_weights = torch.zeros(
                len(tokens),
                4,
                dtype=tokens.dtype,
                device=tokens.device,
            )
            trend_weights[:, 1] = 1.0
            baseline = current * (1.0 - coordinates)
            median = baseline + 0.75 * torch.tanh(raw_shape[..., 0])
            lower = median - F.softplus(raw_shape[..., 1])
            upper = median + F.softplus(raw_shape[..., 2])
        else:
            trend_weights = torch.softmax(
                self.trend_router(torch.cat([last, fused], dim=-1)),
                dim=-1,
            )
            remaining = (1.0 - coordinates).unsqueeze(-1)
            trend_basis = current.unsqueeze(-1) * remaining.pow(
                self.trend_powers.to(tokens)
            )
            baseline = (
                trend_basis * trend_weights.unsqueeze(1)
            ).sum(dim=-1)
            endpoint_envelope = 4.0 * coordinates * (1.0 - coordinates)
            median = baseline + (
                0.35
                * endpoint_envelope
                * torch.tanh(raw_shape[..., 0])
            )
            lower = median - (
                endpoint_envelope * F.softplus(raw_shape[..., 1])
            )
            upper = median + (
                endpoint_envelope * F.softplus(raw_shape[..., 2])
            )
        trajectory_quantiles = torch.stack(
            [lower, median, upper],
            dim=-1,
        )
        return PDCTOutput(
            eol_quantiles_standardized=eol_quantiles,
            trajectory_anchor_quantiles=trajectory_quantiles,
            scale_weights=scale_weights,
            trend_weights=trend_weights,
        )


def interpolate_quantile_anchors(
    anchors: torch.Tensor,
    coordinate: torch.Tensor,
) -> torch.Tensor:
    if coordinate.ndim == 2:
        coordinate = coordinate.unsqueeze(-1).expand(-1, -1, 3)
    elif coordinate.ndim != 3 or coordinate.shape[-1] != 3:
        raise ValueError(
            "coordinate must have shape [batch, points] or "
            "[batch, points, 3]"
        )
    coordinate = coordinate.clamp(0.0, 1.0)
    position = coordinate * (anchors.shape[1] - 1)
    left = position.floor().long()
    right = (left + 1).clamp_max(anchors.shape[1] - 1)
    fraction = position - left.to(position)
    left_value = anchors.gather(1, left)
    right_value = anchors.gather(1, right)
    return left_value + fraction * (right_value - left_value)

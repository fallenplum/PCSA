"""B3 Horizon-Conditioned Query Decoder (HCQD).

The prefix encoder is the locked B0 encoder copied verbatim at the module
operation level: frozen Moirai tokens are projected, position encoded, and
processed by the same two-layer pre-norm Transformer.  B3 replaces only the
masked-mean/one-shot anchor head with fixed horizon queries and one
pre-norm cross-attention block.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from src.models.degradation_queryformer.model import deterministic_linear_interpolate


class HorizonConditionedQueryDecoder(nn.Module):
    """B0 prefix encoder followed by the locked one-block HCQD decoder."""

    def __init__(
        self,
        moirai_dim: int,
        hidden_dim: int = 128,
        horizon: int = 5000,
        anchor_count: int = 128,
        temporal_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.2,
        num_frequencies: int = 16,
        cross_attention_layers: int = 1,
    ) -> None:
        super().__init__()
        if hidden_dim != 128:
            raise ValueError("B3 locks hidden_dim=128")
        if horizon != 5000 or anchor_count != 128:
            raise ValueError("B3 locks horizon=5000 and anchor_count=128")
        if temporal_layers != 2 or n_heads != 4:
            raise ValueError("B3 locks a 2-layer, 4-head B0 prefix encoder")
        if num_frequencies != 16 or cross_attention_layers != 1:
            raise ValueError("B3-v1 locks 16 Fourier frequencies and one cross-attention block")

        self.horizon = horizon
        self.anchor_count = anchor_count
        self.hidden_dim = hidden_dim
        self.num_frequencies = num_frequencies
        self.cross_attention_layers = cross_attention_layers

        # This prefix encoder is the B0 contract.  Do not change its width,
        # depth, heads, dropout, projection, or positional embedding.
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
        nn.init.normal_(self.cycle_position, std=0.02)

        # The query coordinates are exactly the anchor locations implied by
        # B0's align-corners=True interpolation from 128 anchors to horizon
        # points.  They are fixed absolute positions and never use battery
        # lifetime, target masks, or any battery-specific quantity.
        coordinates = torch.linspace(0.0, float(horizon - 1), anchor_count, dtype=torch.float32)
        coordinates = coordinates / float(horizon - 1)
        frequencies = torch.pow(2.0, torch.arange(num_frequencies, dtype=torch.float32))
        angles = coordinates[:, None] * math.pi * frequencies[None, :]
        fourier = torch.stack([torch.sin(angles), torch.cos(angles)], dim=-1).reshape(anchor_count, -1)
        self.register_buffer("horizon_coordinates", coordinates, persistent=True)
        self.register_buffer("horizon_fourier", fourier, persistent=True)

        self.query_projection = nn.Linear(num_frequencies * 2, hidden_dim)
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.memory_norm = nn.LayerNorm(hidden_dim)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder_ffn_norm = nn.LayerNorm(hidden_dim)
        self.decoder_ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )
        self.scalar_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.use_trajectory_baseline = True
        self.collect_diagnostics = False
        self._last_diagnostics: dict[str, torch.Tensor] | None = None
        self._last_attention_weights: torch.Tensor | None = None

    def encode_prefix(
        self,
        moirai_features: torch.Tensor,
        cycle_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return the complete B0-compatible prefix memory H[1:K]."""

        if moirai_features.ndim != 3 or cycle_mask.ndim != 2:
            raise ValueError("Expected [batch, cycles, moirai_dim] and [batch, cycles]")
        if moirai_features.shape[:2] != cycle_mask.shape:
            raise ValueError("Feature and prefix mask shapes must match")
        if moirai_features.shape[1] > self.cycle_position.shape[1]:
            raise ValueError("B3 supports at most 100 cycle tokens")
        cycle_mask = cycle_mask.bool()
        tokens = self.moirai_projection(moirai_features.float())
        tokens = tokens + self.cycle_position[:, : tokens.shape[1]]
        tokens = tokens.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        tokens = self.temporal_encoder(tokens, src_key_padding_mask=~cycle_mask)
        tokens = tokens.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        return tokens

    @staticmethod
    def _normalized_entropy(weights: torch.Tensor, valid_count: torch.Tensor) -> torch.Tensor:
        """Entropy normalized to [0, 1] by the visible-prefix support."""

        entropy = -(weights.float().clamp_min(1e-12).log() * weights.float()).sum(dim=-1)
        denominator = valid_count.float().clamp_min(2).log()
        return entropy / denominator

    def _make_diagnostics(
        self,
        attention_weights: torch.Tensor,
        query_output: torch.Tensor,
        cross_output: torch.Tensor,
        cycle_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # attention_weights: [B, heads, M, K]
        weights = attention_weights.float().mean(dim=1)
        valid_count = cycle_mask.sum(dim=1, keepdim=True).expand(-1, self.anchor_count)
        entropy = self._normalized_entropy(weights, valid_count)
        first = weights[..., :25].sum(dim=-1)
        middle = weights[..., 25:75].sum(dim=-1)
        last = weights[..., 75:100].sum(dim=-1)
        groups = (
            slice(0, self.anchor_count // 3),
            slice(self.anchor_count // 3, 2 * self.anchor_count // 3),
            slice(2 * self.anchor_count // 3, self.anchor_count),
        )
        pairwise = torch.nn.functional.normalize(query_output.float(), dim=-1)
        pairwise = torch.matmul(pairwise, pairwise.transpose(1, 2))
        upper = torch.triu(pairwise, diagonal=1)
        pairwise_mean = upper.sum(dim=(-1, -2)) / float(self.anchor_count * (self.anchor_count - 1) / 2)
        return {
            "attention_entropy_per_query": entropy.mean(dim=0),
            "mean_attention_entropy": entropy.mean(),
            "attention_mass_first25_cycles": first.mean(dim=0),
            "attention_mass_middle50_cycles": middle.mean(dim=0),
            "attention_mass_last25_cycles": last.mean(dim=0),
            "query_output_norm": query_output.float().norm(dim=-1).mean(dim=0),
            "cross_attention_output_norm": cross_output.float().norm(dim=-1).mean(dim=0),
            "query_output_pairwise_cosine": pairwise_mean.mean(),
            "short_attention_entropy": entropy[:, groups[0]].mean(),
            "mid_attention_entropy": entropy[:, groups[1]].mean(),
            "long_attention_entropy": entropy[:, groups[2]].mean(),
            "short_last25_mass": last[:, groups[0]].mean(),
            "mid_last25_mass": last[:, groups[1]].mean(),
            "long_last25_mass": last[:, groups[2]].mean(),
        }

    def forward(
        self,
        moirai_features: torch.Tensor,
        cycle_mask: torch.Tensor,
        trajectory_baseline: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cycle_mask = cycle_mask.bool()
        memory = self.encode_prefix(moirai_features, cycle_mask)
        query_seed = self.query_projection(self.horizon_fourier).unsqueeze(0)
        query_seed = query_seed.expand(memory.shape[0], -1, -1)
        normalized_query = self.query_norm(query_seed)
        normalized_memory = self.memory_norm(memory)
        cross_output, attention_weights = self.cross_attention(
            normalized_query,
            normalized_memory,
            normalized_memory,
            key_padding_mask=~cycle_mask,
            need_weights=bool(self.collect_diagnostics),
            average_attn_weights=False,
        )
        query_output = query_seed + cross_output
        query_output = query_output + self.decoder_ffn(self.decoder_ffn_norm(query_output))
        anchors = self.scalar_head(query_output).squeeze(-1)
        trajectory = deterministic_linear_interpolate(anchors.unsqueeze(1), self.horizon).squeeze(1)
        if trajectory_baseline is not None:
            trajectory = trajectory + trajectory_baseline.reshape(-1, 1)
        if self.collect_diagnostics:
            if attention_weights is None:
                raise RuntimeError("B3 diagnostics require attention weights")
            self._last_attention_weights = attention_weights.detach()
            self._last_diagnostics = self._make_diagnostics(
                attention_weights, query_output, cross_output, cycle_mask
            )
        return trajectory

    def pop_diagnostics(self) -> dict[str, Any] | None:
        if self._last_diagnostics is None:
            return None
        result: dict[str, Any] = {}
        for key, value in self._last_diagnostics.items():
            result[key] = value.detach().cpu().tolist() if value.ndim else float(value.detach().cpu())
        self._last_diagnostics = None
        self._last_attention_weights = None
        return result


def trainable_parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)

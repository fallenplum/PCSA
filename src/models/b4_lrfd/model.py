"""B4 LRFD model with the B0 prefix encoder and a frozen residual basis.

The B4 model is deliberately small: it copies the B0 projection, positional
embedding, two-layer temporal encoder, and masked-mean pooling, then replaces
the 128-anchor trajectory head with an 8-coefficient head followed by a
source-train-fitted frozen basis.  No future label, EOL, dataset or metadata
is accepted by ``forward``.
"""

from __future__ import annotations

import torch
from torch import nn


class LowRankFunctionalDecoder(nn.Module):
    """B0 prefix encoder plus a frozen low-rank residual reconstruction."""

    def __init__(
        self,
        moirai_dim: int,
        hidden_dim: int = 128,
        horizon: int = 5000,
        rank: int = 8,
        temporal_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.2,
        mean_residual: torch.Tensor | None = None,
        basis: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if hidden_dim != 128 or horizon != 5000 or rank != 8:
            raise ValueError("B4-v1 locks hidden_dim=128, horizon=5000, rank=8")
        if temporal_layers != 2 or n_heads != 4:
            raise ValueError("B4-v1 copies the B0 2-layer, 4-head encoder")
        if mean_residual is None:
            mean_residual = torch.zeros(horizon, dtype=torch.float32)
        if basis is None:
            basis = torch.zeros(rank, horizon, dtype=torch.float32)
        if tuple(mean_residual.shape) != (horizon,):
            raise ValueError(f"mean_residual must have shape [{horizon}]")
        if tuple(basis.shape) != (rank, horizon):
            raise ValueError(f"basis must have shape [{rank}, {horizon}]")

        self.horizon = horizon
        self.rank = rank
        self.hidden_dim = hidden_dim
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
        self.coefficient_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, rank),
        )
        self.register_buffer("mean_residual", mean_residual.detach().float().clone(), persistent=True)
        self.register_buffer("basis", basis.detach().float().clone(), persistent=True)
        self.use_trajectory_baseline = True
        nn.init.normal_(self.cycle_position, std=0.02)

    def encode_prefix(self, moirai_features: torch.Tensor, cycle_mask: torch.Tensor) -> torch.Tensor:
        if moirai_features.ndim != 3 or cycle_mask.ndim != 2:
            raise ValueError("Expected [batch, cycles, moirai_dim] and [batch, cycles]")
        if moirai_features.shape[:2] != cycle_mask.shape:
            raise ValueError("Feature and prefix mask shapes must match")
        if moirai_features.shape[1] > self.cycle_position.shape[1]:
            raise ValueError("B4 supports at most 100 cycle tokens")
        cycle_mask = cycle_mask.bool()
        tokens = self.moirai_projection(moirai_features.float())
        tokens = tokens + self.cycle_position[:, : tokens.shape[1]]
        tokens = tokens.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        tokens = self.temporal_encoder(tokens, src_key_padding_mask=~cycle_mask)
        tokens = tokens.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        return tokens

    def pooled_prefix(self, moirai_features: torch.Tensor, cycle_mask: torch.Tensor) -> torch.Tensor:
        tokens = self.encode_prefix(moirai_features, cycle_mask)
        denominator = cycle_mask.bool().sum(dim=1, keepdim=True).clamp_min(1)
        return tokens.sum(dim=1) / denominator.to(tokens)

    def predict_coefficients(self, moirai_features: torch.Tensor, cycle_mask: torch.Tensor) -> torch.Tensor:
        return self.coefficient_head(self.pooled_prefix(moirai_features, cycle_mask))

    def forward(
        self,
        moirai_features: torch.Tensor,
        cycle_mask: torch.Tensor,
        trajectory_baseline: torch.Tensor | None = None,
    ) -> torch.Tensor:
        coefficients = self.predict_coefficients(moirai_features, cycle_mask)
        residual = self.mean_residual.unsqueeze(0) + coefficients @ self.basis
        if trajectory_baseline is not None:
            residual = residual + trajectory_baseline.reshape(-1, 1)
        return residual


def trainable_parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)

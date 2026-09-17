"""Compact causal adapter over battery-adapted Moirai cycle tokens."""

from __future__ import annotations

import torch
from torch import nn


class CausalTokenResidualAdapter(nn.Module):
    """Predict a bounded future-trajectory correction at every prefix."""

    def __init__(
        self,
        foundation_dim: int = 1152,
        projection_dim: int = 32,
        hidden_dim: int = 64,
        anchors: int = 32,
        correction_bound: float = 0.08,
        use_causal_gru: bool = True,
        state_architecture: str | None = None,
    ) -> None:
        super().__init__()
        self.token_projection = nn.Sequential(
            nn.LayerNorm(foundation_dim),
            nn.Linear(foundation_dim, projection_dim),
            nn.GELU(),
        )
        if state_architecture is None:
            state_architecture = "gru" if use_causal_gru else "mlp"
        if state_architecture not in {"gru", "mlp", "matched_mlp"}:
            raise ValueError(
                f"Unknown causal state architecture: {state_architecture}"
            )
        self.state_architecture = state_architecture
        self.use_causal_gru = state_architecture == "gru"
        self.causal_state: nn.Module
        if state_architecture == "gru":
            self.causal_state = nn.GRU(
                projection_dim,
                hidden_dim,
                batch_first=True,
            )
        elif state_architecture == "mlp":
            self.causal_state = nn.Sequential(
                nn.Linear(projection_dim, hidden_dim),
                nn.GELU(),
            )
        else:
            self.causal_state = nn.Sequential(
                nn.Linear(projection_dim, 193),
                nn.GELU(),
                nn.Linear(193, hidden_dim),
                nn.GELU(),
            )
        self.residual_decoder = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.08),
            nn.Linear(hidden_dim, anchors),
        )
        self.correction_bound = correction_bound
        self.anchors = anchors

    def forward(self, cycle_tokens: torch.Tensor) -> torch.Tensor:
        tokens = self.token_projection(cycle_tokens)
        if self.use_causal_gru:
            state, _ = self.causal_state(tokens)
        else:
            state = self.causal_state(tokens)
        return self.correction_bound * torch.tanh(self.residual_decoder(state))

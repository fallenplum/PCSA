"""N3 history-backbone comparison with a frozen N1A-V4 cycle/decoder contract."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from src.models.n1_history_query.model import N1HistoryQueryModel
from .multiscale_temporal_backbone import MultiscaleTemporalBackbone
from .capacity_matched_residual import CapacityMatchedResidualMultiscale
from .mamba2_backbone import Mamba2HistoryBackbone


@dataclass
class N3Output:
    trajectory_queries: torch.Tensor
    history: torch.Tensor


class N3HistoryModel(nn.Module):
    def __init__(self, variant: str, d_model: int = 128, dropout: float = 0.1,
                 context_cycles: int = 100, horizon: int = 5000, query_count: int = 128) -> None:
        super().__init__()
        if variant not in {"N3-H0_TRANSFORMER", "N3-H1_MAMBA2", "N3-H2_MULTISCALE", "N3R-H2R_CAPACITY_MATCHED"}:
            raise ValueError(f"unsupported trainable N3 variant: {variant}")
        self.variant = variant
        self.context_cycles = context_cycles
        self.horizon = horizon
        self.query_count = query_count
        base = N1HistoryQueryModel(
            "N1-C0_DIRECT", d_model=d_model, history_layers=4, n_heads=8,
            hidden_dim=256, dropout=dropout, query_count=query_count,
            context_cycles=context_cycles, horizon=horizon,
        )
        self.cycle_encoder = base.cycle_encoder
        self.position = base.position
        self.register_buffer("query_positions", base.query_positions.detach().clone(), persistent=True)
        self.direct_head = base.direct_head
        if variant == "N3-H0_TRANSFORMER":
            self.history_blocks = base.history_blocks
            self.history_norm = base.history_norm
            self.multiscale = None
            self.mamba = None
        elif variant == "N3-H1_MAMBA2":
            self.history_blocks = None
            self.history_norm = None
            self.multiscale = None
            self.mamba = Mamba2HistoryBackbone(d_model, layers=4, dropout=dropout)
            # Keep the inherited tensor only for checkpoint compatibility. It
            # is not part of H1's forward path and must not be optimized.
            self.position.requires_grad_(False)
        elif variant == "N3-H2_MULTISCALE":
            self.history_blocks = None
            self.history_norm = None
            self.multiscale = MultiscaleTemporalBackbone(d_model, dropout)
            self.mamba = None
        else:
            self.history_blocks = None
            self.history_norm = None
            self.multiscale = CapacityMatchedResidualMultiscale(d_model, dropout, blocks=3)
            self.mamba = None

    def forward(self, curves: torch.Tensor, physical: torch.Tensor,
                cycle_mask: torch.Tensor | None = None) -> N3Output:
        history = self.cycle_encoder(curves, physical)
        if self.variant == "N3-H0_TRANSFORMER":
            history = history + self.position[:, :curves.shape[1]]
            padding = None if cycle_mask is None else ~cycle_mask.bool()
            for block in self.history_blocks:
                history, _, _ = block(history, padding)
            history = self.history_norm(history)
        elif self.variant == "N3-H1_MAMBA2":
            history = self.mamba(history, cycle_mask)
        else:
            history = history + self.position[:, :curves.shape[1]]
            history = self.multiscale(history, cycle_mask)
        if cycle_mask is None:
            pooled = history.mean(dim=1)
        else:
            weights = cycle_mask.to(history.dtype).unsqueeze(-1)
            pooled = (history * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        trajectory_queries = self.direct_head(pooled)
        return N3Output(trajectory_queries, history)


def build_n3_model(variant: str, config: dict) -> N3HistoryModel:
    return N3HistoryModel(
        variant, d_model=int(config["d_model"]), dropout=float(config["dropout"]),
        context_cycles=int(config["context_cycles"]), horizon=int(config["horizon"]),
        query_count=int(config["query_count"]),
    )

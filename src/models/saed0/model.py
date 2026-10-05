"""SAED-0 reference-relative branch and baseline-preserving M1 model.

The absolute-history path is the locked T1 N1-C0 backbone.  M1 adds only a
reference-relative branch and a scalar gate initialized to zero, so the
forward graph is exactly the T1 path at initialization.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from src.models.n1_history_query.model import CycleEncoder, N1HistoryQueryModel


@dataclass
class SAEDOutput:
    trajectory_queries: torch.Tensor
    absolute_history: torch.Tensor
    relative_history: torch.Tensor
    fused_history: torch.Tensor
    relative_gate: torch.Tensor


class RelativeEvolutionEncoder(nn.Module):
    """Small cycle-local convolution plus temporal Transformer branch."""

    def __init__(
        self,
        *,
        d_model: int,
        context_cycles: int,
        n_heads: int,
        hidden_dim: int,
        dropout: float,
        temporal_layers: int = 2,
    ) -> None:
        super().__init__()
        self.cycle_encoder = CycleEncoder(in_channels=4, physical_dim=0, d_model=d_model)
        self.position = nn.Parameter(torch.zeros(1, context_cycles, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(encoder_layer, num_layers=temporal_layers)
        self.norm = nn.LayerNorm(d_model)
        self.projection = nn.Linear(d_model, d_model)

    def forward(self, relative_curves: torch.Tensor, cycle_mask: torch.Tensor) -> torch.Tensor:
        batch, cycles, _channels, _length = relative_curves.shape
        empty_physical = relative_curves.new_zeros(batch, cycles, 0)
        tokens = self.cycle_encoder(relative_curves, empty_physical)
        tokens = tokens + self.position[:, :cycles]
        padding = ~cycle_mask.bool()
        tokens = self.temporal(tokens, src_key_padding_mask=padding)
        return self.projection(self.norm(tokens))


class SAEDM1Model(nn.Module):
    """T1 A1 anchor model plus a gated relative-evolution branch.

    ``reference_mode`` is either ``self`` (first-five-cycle battery reference)
    or ``global`` (source-train global reference supplied per fold).
    """

    def __init__(
        self,
        *,
        reference_mode: str,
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
        if reference_mode not in {"self", "global"}:
            raise ValueError(f"unsupported reference_mode={reference_mode}")
        self.reference_mode = reference_mode
        self.context_cycles = int(context_cycles)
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
        self.relative_encoder = RelativeEvolutionEncoder(
            d_model=d_model,
            context_cycles=context_cycles,
            n_heads=n_heads,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        # A scalar gate is deliberately exactly zero at initialization.
        self.relative_gate = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def relative_curves(
        self,
        curves: torch.Tensor,
        cycle_mask: torch.Tensor,
        global_reference: torch.Tensor | None = None,
    ) -> torch.Tensor:
        valid_first = cycle_mask[:, :5].bool()
        if not bool(valid_first.all()):
            raise ValueError("SAED M1 requires five available reference cycles")
        if self.reference_mode == "self":
            reference = curves[:, :5].mean(dim=1)
        else:
            if global_reference is None:
                raise ValueError("global reference is required for global mode")
            reference = global_reference.to(device=curves.device, dtype=curves.dtype).unsqueeze(0)
        return curves - reference.unsqueeze(1)

    def forward(
        self,
        curves: torch.Tensor,
        physical: torch.Tensor,
        cycle_mask: torch.Tensor,
        global_reference: torch.Tensor | None = None,
    ) -> SAEDOutput:
        # This is the N1-C0 path written explicitly so the zero-gated equality
        # can be tested without changing the baseline model implementation.
        absolute = self.base.cycle_encoder(curves, physical) + self.base.position[:, :curves.shape[1]]
        relative = self.relative_encoder(self.relative_curves(curves, cycle_mask, global_reference), cycle_mask)
        fused = absolute + self.relative_gate.to(absolute.dtype) * relative
        padding = ~cycle_mask.bool()
        for block in self.base.history_blocks:
            fused, _balance, _probs = block(fused, padding)
        fused = self.base.history_norm(fused)
        weights = cycle_mask.to(fused.dtype).unsqueeze(-1)
        pooled = (fused * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        queries = self.base.direct_head(pooled)
        return SAEDOutput(queries, absolute, relative, fused, self.relative_gate)


def copy_base_state(base: N1HistoryQueryModel, model: SAEDM1Model) -> None:
    """Copy only the locked A0 path for the initialization equality test."""
    missing, unexpected = model.base.load_state_dict(base.state_dict(), strict=False)
    if missing or unexpected:
        raise RuntimeError(f"unexpected base state mismatch: missing={missing}, unexpected={unexpected}")

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.models.moirai_battery_adapter.model import (
    MoiraiBatteryAdapter,
    PrefixDegradationPattern,
)


class DegradationStateResidualCorrector(nn.Module):
    """Correct a frozen PCSA trajectory with causal multi-scale evidence."""

    def __init__(
        self,
        base_model: MoiraiBatteryAdapter,
        hidden_dim: int = 128,
        evidence_dim: int = 96,
        anchor_count: int = 32,
        horizon: int = 5000,
        dropout: float = 0.15,
        max_shape_residual: float = 0.15,
        max_log_warp: float = 0.12,
        mode: str = "multiscale_state",
    ) -> None:
        super().__init__()
        if mode not in {"representation_only", "multiscale_state"}:
            raise ValueError(f"Unknown corrector mode: {mode}")
        if anchor_count < 2:
            raise ValueError("anchor_count must be at least 2")
        self.base_model = base_model
        self.mode = mode
        self.horizon = horizon
        self.anchor_count = anchor_count
        self.max_shape_residual = max_shape_residual
        self.max_log_warp = max_log_warp
        self.pattern = PrefixDegradationPattern()

        self.evidence_projection = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, evidence_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.scale_embedding = nn.Parameter(
            torch.zeros(1, 4, evidence_dim)
        )
        self.pattern_projection = nn.Sequential(
            nn.LayerNorm(self.pattern.output_dim + 1),
            nn.Linear(self.pattern.output_dim + 1, evidence_dim),
            nn.GELU(),
        )
        self.query = nn.Parameter(torch.zeros(1, 1, evidence_dim))
        self.cross_attention = nn.MultiheadAttention(
            evidence_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True,
        )
        self.evidence_norm = nn.LayerNorm(evidence_dim)
        self.evidence_ffn = nn.Sequential(
            nn.Linear(evidence_dim, evidence_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(evidence_dim * 2, evidence_dim),
        )
        decoder_input_dim = hidden_dim + evidence_dim
        self.shape_head = nn.Sequential(
            nn.LayerNorm(decoder_input_dim),
            nn.Linear(decoder_input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, anchor_count - 1),
        )
        self.warp_head = nn.Sequential(
            nn.LayerNorm(decoder_input_dim),
            nn.Linear(decoder_input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.gate_head = nn.Sequential(
            nn.LayerNorm(decoder_input_dim),
            nn.Linear(decoder_input_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 2),
        )
        nn.init.normal_(self.scale_embedding, std=0.02)
        nn.init.normal_(self.query, std=0.02)
        nn.init.zeros_(self.shape_head[-1].weight)
        nn.init.zeros_(self.shape_head[-1].bias)
        nn.init.zeros_(self.warp_head[-1].weight)
        nn.init.zeros_(self.warp_head[-1].bias)
        nn.init.zeros_(self.gate_head[-1].weight)
        nn.init.constant_(self.gate_head[-1].bias, -2.0)

        self.use_trajectory_baseline = True
        self.last_shape_residual: torch.Tensor | None = None
        self.last_log_warp: torch.Tensor | None = None
        self.last_correction_gate: torch.Tensor | None = None
        self.last_evidence_attention: torch.Tensor | None = None
        self.last_base_prediction: torch.Tensor | None = None
        self.freeze_base()

    def freeze_base(self) -> None:
        self.base_model.eval()
        for parameter in self.base_model.parameters():
            parameter.requires_grad_(False)

    def train(
        self,
        mode: bool = True,
    ) -> DegradationStateResidualCorrector:
        super().train(mode)
        self.base_model.eval()
        return self

    @staticmethod
    def _masked_mean(
        tokens: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        weights = mask.unsqueeze(-1).to(tokens)
        return (tokens * weights).sum(dim=1) / weights.sum(
            dim=1
        ).clamp_min(1.0)

    def _multiscale_tokens(
        self,
        tokens: torch.Tensor,
        cycle_mask: torch.Tensor,
        representation: torch.Tensor,
    ) -> torch.Tensor:
        if self.mode == "representation_only":
            return representation.unsqueeze(1).expand(-1, 4, -1)
        count = cycle_mask.sum(dim=1, keepdim=True)
        rank = cycle_mask.cumsum(dim=1)
        short_mask = cycle_mask & (rank > (count - 10).clamp_min(0))
        medium_mask = cycle_mask & (rank > (count - 50).clamp_min(0))
        long_summary = self._masked_mean(tokens, cycle_mask)
        short_summary = self._masked_mean(tokens, short_mask)
        medium_summary = self._masked_mean(tokens, medium_mask)
        last_index = count.squeeze(1).clamp_min(1) - 1
        batch_index = torch.arange(len(tokens), device=tokens.device)
        delta = tokens[batch_index, last_index] - tokens[:, 0]
        return torch.stack(
            [short_summary, medium_summary, long_summary, delta],
            dim=1,
        )

    def _future_coordinates(
        self,
        cycle_mask: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        context = cycle_mask.sum(dim=1).clamp_min(1).to(dtype)
        context_coordinate = (
            (context - 1.0) / float(self.horizon - 1)
        ).unsqueeze(1)
        coordinates = torch.linspace(
            0.0,
            1.0,
            self.horizon,
            device=cycle_mask.device,
            dtype=dtype,
        ).unsqueeze(0)
        relative = (
            (coordinates - context_coordinate)
            / (1.0 - context_coordinate).clamp_min(1e-6)
        )
        future_mask = coordinates >= context_coordinate
        return (
            relative.clamp(0.0, 1.0),
            future_mask,
            context_coordinate,
        )

    @staticmethod
    def _sample_curve(
        curve: torch.Tensor,
        coordinates: torch.Tensor,
    ) -> torch.Tensor:
        grid_x = coordinates * 2.0 - 1.0
        grid = torch.stack(
            [grid_x, torch.zeros_like(grid_x)],
            dim=-1,
        )
        return F.grid_sample(
            curve[:, None, None, :],
            grid.unsqueeze(1),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )[:, 0, 0]

    def _warp_future(
        self,
        base: torch.Tensor,
        relative: torch.Tensor,
        future_mask: torch.Tensor,
        context_coordinate: torch.Tensor,
        log_warp: torch.Tensor,
    ) -> torch.Tensor:
        source_relative = (
            relative / torch.exp(log_warp).unsqueeze(1)
        ).clamp(0.0, 1.0)
        source_absolute = (
            context_coordinate
            + source_relative * (1.0 - context_coordinate)
        )
        warped_future = self._sample_curve(base, source_absolute)
        warped_future = torch.where(
            log_warp.unsqueeze(1).abs() < 1e-8,
            base,
            warped_future,
        )
        return torch.where(future_mask, warped_future, base)

    def forward(
        self,
        moirai_features: torch.Tensor,
        physical_features: torch.Tensor,
        cycle_mask: torch.Tensor,
        trajectory_baseline: torch.Tensor,
    ) -> torch.Tensor:
        cycle_mask = cycle_mask.bool()
        with torch.no_grad():
            base = self.base_model(
                moirai_features,
                physical_features,
                cycle_mask,
                trajectory_baseline,
            ).detach()
            representation = self.base_model.last_representation
            tokens = self.base_model.last_cycle_tokens
            if representation is None or tokens is None:
                raise RuntimeError("Base model did not expose latent states")
            representation = representation.detach()
            tokens = tokens.detach()

        evidence_tokens = self._multiscale_tokens(
            tokens,
            cycle_mask,
            representation,
        )
        evidence_tokens = (
            self.evidence_projection(evidence_tokens)
            + self.scale_embedding
        )
        context_fraction = (
            cycle_mask.sum(dim=1, keepdim=True).to(physical_features)
            / 100.0
        )
        if self.mode == "multiscale_state":
            pattern = self.pattern(physical_features, cycle_mask)
        else:
            pattern = torch.zeros(
                len(physical_features),
                self.pattern.output_dim,
                device=physical_features.device,
                dtype=physical_features.dtype,
            )
        query_condition = self.pattern_projection(
            torch.cat([pattern, context_fraction], dim=-1)
        ).unsqueeze(1)
        query = self.query.expand(len(base), -1, -1) + query_condition
        evidence, attention = self.cross_attention(
            query,
            evidence_tokens,
            evidence_tokens,
            need_weights=True,
            average_attn_weights=True,
        )
        evidence = evidence.squeeze(1)
        evidence = evidence + self.evidence_ffn(
            self.evidence_norm(evidence)
        )
        decoder_input = torch.cat([representation, evidence], dim=-1)
        gates = torch.sigmoid(self.gate_head(decoder_input))

        shape_anchors = self.max_shape_residual * torch.tanh(
            self.shape_head(decoder_input)
        )
        shape_anchors = torch.cat(
            [torch.zeros_like(shape_anchors[:, :1]), shape_anchors],
            dim=1,
        )
        canonical_shape = F.interpolate(
            shape_anchors.unsqueeze(1),
            size=self.horizon,
            mode="linear",
            align_corners=True,
        ).squeeze(1)
        relative, future_mask, context_coordinate = self._future_coordinates(
            cycle_mask,
            base.dtype,
        )
        shape_residual = self._sample_curve(
            canonical_shape,
            relative,
        )
        shape_residual = (
            gates[:, :1] * shape_residual * future_mask.to(base)
        )

        log_warp = (
            gates[:, 1]
            * self.max_log_warp
            * torch.tanh(self.warp_head(decoder_input).squeeze(-1))
        )
        warped = self._warp_future(
            base,
            relative,
            future_mask,
            context_coordinate,
            log_warp,
        )
        self.last_shape_residual = shape_residual
        self.last_log_warp = log_warp
        self.last_correction_gate = gates
        self.last_evidence_attention = attention.squeeze(1).detach()
        self.last_base_prediction = base
        return warped + shape_residual

    def correction_regularizer(self) -> torch.Tensor:
        if self.last_shape_residual is None or self.last_log_warp is None:
            return self.query.sum() * 0.0
        return (
            self.last_shape_residual.square().mean()
            + self.last_log_warp.square().mean()
        )

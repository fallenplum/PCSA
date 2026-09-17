from __future__ import annotations

import torch
from torch import nn

from src.models.moirai_battery_adapter import MoiraiBatteryAdapter


class CausalTokenSummary(nn.Module):
    """Compress visible cycle tokens without reading masked future cycles."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
        )
        self.summary = nn.Sequential(
            nn.LayerNorm(hidden_dim * 5),
            nn.Linear(hidden_dim * 5, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    @staticmethod
    def summarize_projected(
        tokens: torch.Tensor,
        cycle_mask: torch.Tensor,
    ) -> torch.Tensor:
        mask = cycle_mask.unsqueeze(-1)
        weights = mask.to(tokens)
        count = weights.sum(dim=1).clamp_min(1.0)
        mean = (tokens * weights).sum(dim=1) / count
        first = tokens[:, 0]
        last_index = cycle_mask.sum(dim=1).clamp_min(1) - 1
        batch_index = torch.arange(len(tokens), device=tokens.device)
        last = tokens[batch_index, last_index]

        pair_mask = (cycle_mask[:, 1:] & cycle_mask[:, :-1]).unsqueeze(-1)
        difference = tokens[:, 1:] - tokens[:, :-1]
        difference_mean = (
            difference * pair_mask.to(tokens)
        ).sum(dim=1) / pair_mask.sum(dim=1).clamp_min(1).to(tokens)

        rank = cycle_mask.cumsum(dim=1)
        recent_start = (cycle_mask.sum(dim=1, keepdim=True) * 3 + 3) // 4
        recent_mask = cycle_mask & (rank >= recent_start)
        recent_weights = recent_mask.unsqueeze(-1).to(tokens)
        recent = (tokens * recent_weights).sum(dim=1) / recent_weights.sum(
            dim=1
        ).clamp_min(1.0)
        return torch.cat([mean, first, last, difference_mean, recent], dim=-1)

    def forward(
        self,
        features: torch.Tensor,
        cycle_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.projection(features.float())
        tokens = tokens.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        return self.summary(
            self.summarize_projected(tokens, cycle_mask)
        ), tokens


class ProtocolResponseLatent(nn.Module):
    """Encode TiRex response tokens after protocol-conditioned modulation."""

    def __init__(
        self,
        response_dim: int,
        protocol_dim: int,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.response = CausalTokenSummary(
            response_dim,
            hidden_dim,
            dropout,
        )
        self.protocol = CausalTokenSummary(
            protocol_dim,
            hidden_dim,
            dropout,
        )
        self.modulation = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
        )
        self.output = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(
        self,
        response_features: torch.Tensor,
        protocol_features: torch.Tensor,
        cycle_mask: torch.Tensor,
    ) -> torch.Tensor:
        _, response_tokens = self.response(response_features, cycle_mask)
        protocol_summary, protocol_tokens = self.protocol(
            protocol_features,
            cycle_mask,
        )
        scale, shift = self.modulation(protocol_tokens).chunk(2, dim=-1)
        conditioned = response_tokens * (
            1.0 + 0.25 * torch.tanh(scale)
        ) + 0.1 * shift
        conditioned = conditioned.masked_fill(
            ~cycle_mask.unsqueeze(-1),
            0.0,
        )
        response_summary = self.response.summary(
            self.response.summarize_projected(conditioned, cycle_mask)
        )
        return self.output(
            torch.cat([response_summary, protocol_summary], dim=-1)
        )


class CrossBackboneLatentFusion(nn.Module):
    """Fuse independent TSFM hypotheses before one shared trajectory decoder."""

    def __init__(
        self,
        base_model: MoiraiBatteryAdapter,
        response_dim: int,
        protocol_dim: int,
        chronos_dim: int,
        hidden_dim: int,
        dropout: float,
        use_tirex: bool = True,
        use_chronos: bool = True,
        residual_radius: float = 0.5,
    ) -> None:
        super().__init__()
        if not use_tirex and not use_chronos:
            raise ValueError("At least one auxiliary backbone is required")
        if base_model.trajectory_decoder != "dual_coordinate":
            raise ValueError("Latent fusion requires the dual-coordinate head")
        self.base_model = base_model
        self.use_tirex = use_tirex
        self.use_chronos = use_chronos
        self.residual_radius = residual_radius
        self.tirex_encoder = (
            ProtocolResponseLatent(
                response_dim,
                protocol_dim,
                hidden_dim,
                dropout,
            )
            if use_tirex
            else None
        )
        self.chronos_encoder = (
            CausalTokenSummary(
                chronos_dim,
                hidden_dim,
                dropout,
            )
            if use_chronos
            else None
        )
        self.tirex_alignment = (
            self._alignment(hidden_dim, dropout)
            if use_tirex
            else None
        )
        self.chronos_alignment = (
            self._alignment(hidden_dim, dropout)
            if use_chronos
            else None
        )
        source_count = int(use_tirex) + int(use_chronos)
        self.source_logits = nn.Parameter(torch.full((source_count,), -2.0))
        self.last_source_scales: torch.Tensor | None = None
        self.last_tirex_residual: torch.Tensor | None = None
        self.last_chronos_residual: torch.Tensor | None = None
        self.last_branch_predictions: dict[str, torch.Tensor] = {}
        self.freeze_base()

    @staticmethod
    def _alignment(hidden_dim: int, dropout: float) -> nn.Sequential:
        module = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3),
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        nn.init.zeros_(module[-1].weight)
        nn.init.zeros_(module[-1].bias)
        return module

    def freeze_base(self) -> None:
        self.base_model.eval()
        for parameter in self.base_model.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> CrossBackboneLatentFusion:
        super().train(mode)
        self.base_model.eval()
        return self

    def _decode(
        self,
        representation: torch.Tensor,
        baseline: torch.Tensor,
    ) -> torch.Tensor:
        prediction, _ = self.base_model.head(representation, baseline)
        return prediction

    def forward(
        self,
        moirai_features: torch.Tensor,
        response_features: torch.Tensor,
        protocol_features: torch.Tensor,
        chronos_features: torch.Tensor,
        physical_features: torch.Tensor,
        cycle_mask: torch.Tensor,
        trajectory_baseline: torch.Tensor,
    ) -> torch.Tensor:
        cycle_mask = cycle_mask.bool()
        with torch.no_grad():
            self.base_model(
                moirai_features,
                physical_features,
                cycle_mask,
                trajectory_baseline,
            )
            base_representation = self.base_model.last_representation
            if base_representation is None:
                raise RuntimeError("Base model did not expose its representation")
            base_representation = base_representation.detach()

        residuals: list[torch.Tensor] = []
        names: list[str] = []
        self.last_tirex_residual = None
        self.last_chronos_residual = None
        self.last_branch_predictions = {}
        if self.tirex_encoder is not None:
            tirex = self.tirex_encoder(
                response_features,
                protocol_features,
                cycle_mask,
            )
            assert self.tirex_alignment is not None
            tirex_residual = self.residual_radius * torch.tanh(
                self.tirex_alignment(
                    torch.cat(
                        [
                            base_representation,
                            tirex,
                            tirex - base_representation,
                        ],
                        dim=-1,
                    )
                )
            )
            residuals.append(tirex_residual)
            names.append("tirex")
            self.last_tirex_residual = tirex_residual
        if self.chronos_encoder is not None:
            chronos, _ = self.chronos_encoder(
                chronos_features,
                cycle_mask,
            )
            assert self.chronos_alignment is not None
            chronos_residual = self.residual_radius * torch.tanh(
                self.chronos_alignment(
                    torch.cat(
                        [
                            base_representation,
                            chronos,
                            chronos - base_representation,
                        ],
                        dim=-1,
                    )
                )
            )
            residuals.append(chronos_residual)
            names.append("chronos")
            self.last_chronos_residual = chronos_residual

        scales = torch.sigmoid(self.source_logits)
        fused = base_representation
        for index, (name, residual) in enumerate(zip(names, residuals)):
            self.last_branch_predictions[name] = self._decode(
                base_representation + residual,
                trajectory_baseline,
            )
            fused = fused + scales[index] * residual
        self.last_source_scales = scales.detach()
        return self._decode(fused, trajectory_baseline)

    def residual_regularizer(self) -> torch.Tensor:
        values = [
            value.square().mean()
            for value in (
                self.last_tirex_residual,
                self.last_chronos_residual,
            )
            if value is not None
        ]
        if not values:
            return self.source_logits.sum() * 0.0
        return torch.stack(values).mean()

    def residual_similarity(self) -> torch.Tensor:
        if (
            self.last_tirex_residual is None
            or self.last_chronos_residual is None
        ):
            return self.source_logits.sum() * 0.0
        tirex = nn.functional.normalize(
            self.last_tirex_residual,
            dim=-1,
        )
        chronos = nn.functional.normalize(
            self.last_chronos_residual,
            dim=-1,
        )
        return (tirex * chronos).sum(dim=-1).square().mean()

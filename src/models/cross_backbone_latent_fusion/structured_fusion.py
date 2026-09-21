from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.models.cross_backbone_latent_fusion.model import (
    CausalTokenSummary,
    ProtocolResponseLatent,
)
from src.models.moirai_battery_adapter import MoiraiBatteryAdapter


class StructuredShapeScaleFusion(nn.Module):
    """Assign TiRex to shape correction and Chronos to lifetime-axis warping."""

    def __init__(
        self,
        base_model: MoiraiBatteryAdapter,
        response_dim: int,
        protocol_dim: int,
        chronos_dim: int,
        hidden_dim: int,
        horizon: int,
        anchor_count: int,
        dropout: float,
        max_log_warp: float = 0.25,
        max_shape_residual: float = 0.5,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.use_tirex = True
        self.use_chronos = True
        self.horizon = horizon
        self.max_log_warp = max_log_warp
        self.max_shape_residual = max_shape_residual
        self.tirex_encoder = ProtocolResponseLatent(
            response_dim,
            protocol_dim,
            hidden_dim,
            dropout,
        )
        self.chronos_encoder = CausalTokenSummary(
            chronos_dim,
            hidden_dim,
            dropout,
        )
        self.shape_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, anchor_count),
        )
        self.warp_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.shape_logit = nn.Parameter(torch.tensor(-2.0))
        nn.init.zeros_(self.shape_head[-1].weight)
        nn.init.zeros_(self.shape_head[-1].bias)
        nn.init.zeros_(self.warp_head[-1].weight)
        nn.init.zeros_(self.warp_head[-1].bias)
        self.last_source_scales: torch.Tensor | None = None
        self.last_tirex_residual: torch.Tensor | None = None
        self.last_chronos_residual: torch.Tensor | None = None
        self.last_branch_predictions: dict[str, torch.Tensor] = {}
        self.last_log_warp: torch.Tensor | None = None
        self.freeze_base()

    def freeze_base(self) -> None:
        self.base_model.eval()
        for parameter in self.base_model.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> StructuredShapeScaleFusion:
        super().train(mode)
        self.base_model.eval()
        return self

    def _warp(
        self,
        trajectory: torch.Tensor,
        log_warp: torch.Tensor,
    ) -> torch.Tensor:
        scale = torch.exp(log_warp).unsqueeze(1)
        coordinates = torch.linspace(
            0.0,
            1.0,
            self.horizon,
            device=trajectory.device,
            dtype=trajectory.dtype,
        ).unsqueeze(0)
        source = (coordinates / scale).clamp(0.0, 1.0)
        grid_x = source * 2.0 - 1.0
        grid = torch.stack([grid_x, torch.zeros_like(grid_x)], dim=-1)
        return F.grid_sample(
            trajectory[:, None, None, :],
            grid.unsqueeze(1),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )[:, 0, 0]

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
            base = self.base_model(
                moirai_features,
                physical_features,
                cycle_mask,
                trajectory_baseline,
            ).detach()
        tirex = self.tirex_encoder(
            response_features,
            protocol_features,
            cycle_mask,
        )
        chronos, _ = self.chronos_encoder(
            chronos_features,
            cycle_mask,
        )
        shape_anchors = self.max_shape_residual * torch.tanh(
            self.shape_head(tirex)
        )
        shape_residual = F.interpolate(
            shape_anchors.unsqueeze(1),
            size=self.horizon,
            mode="linear",
            align_corners=True,
        ).squeeze(1)
        shape_scale = torch.sigmoid(self.shape_logit)
        shape_residual = shape_scale * shape_residual
        log_warp = self.max_log_warp * torch.tanh(
            self.warp_head(chronos).squeeze(-1)
        )
        warped = self._warp(base, log_warp)
        warp_residual = warped - base
        self.last_tirex_residual = shape_residual
        self.last_chronos_residual = warp_residual
        self.last_log_warp = log_warp
        self.last_source_scales = torch.stack(
            [shape_scale, torch.exp(log_warp).mean()]
        ).detach()
        self.last_branch_predictions = {
            "tirex": base + shape_residual,
            "chronos": warped,
        }
        return warped + shape_residual

    def residual_regularizer(self) -> torch.Tensor:
        if (
            self.last_tirex_residual is None
            or self.last_log_warp is None
        ):
            return self.shape_logit * 0.0
        return (
            self.last_tirex_residual.square().mean()
            + self.last_log_warp.square().mean()
        )

    def residual_similarity(self) -> torch.Tensor:
        if (
            self.last_tirex_residual is None
            or self.last_chronos_residual is None
        ):
            return self.shape_logit * 0.0
        tirex = F.normalize(self.last_tirex_residual, dim=-1)
        chronos = F.normalize(self.last_chronos_residual, dim=-1)
        return (tirex * chronos).sum(dim=-1).square().mean()


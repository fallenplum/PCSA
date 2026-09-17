from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.models.moirai_battery_adapter.model import (
    MoiraiBatteryAdapter,
    PrefixDegradationPattern,
)


class CausalDualViewFusion(nn.Module):
    """Fuse state and pattern trajectory views with a constrained gate."""

    def __init__(
        self,
        state_model: MoiraiBatteryAdapter,
        pattern_model: MoiraiBatteryAdapter,
        max_cycles: int = 100,
        gate_radius: float = 0.25,
    ) -> None:
        super().__init__()
        if not 0.0 < gate_radius <= 0.5:
            raise ValueError("gate_radius must be in (0, 0.5]")
        self.state_model = state_model
        self.pattern_model = pattern_model
        self.max_cycles = max_cycles
        self.gate_radius = gate_radius
        self.pattern = PrefixDegradationPattern()
        self.fusion_gate = nn.Linear(self.pattern.output_dim + 1, 1)
        nn.init.zeros_(self.fusion_gate.weight)
        nn.init.zeros_(self.fusion_gate.bias)
        self.use_trajectory_baseline = True
        self.last_fusion_gate: torch.Tensor | None = None
        self.last_coordinate_gate: torch.Tensor | None = None

    def freeze_experts(self) -> None:
        for model in (self.state_model, self.pattern_model):
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad = False

    def train(self, mode: bool = True) -> CausalDualViewFusion:
        super().train(mode)
        self.state_model.eval()
        self.pattern_model.eval()
        return self

    def forward(
        self,
        moirai_features: torch.Tensor,
        physical_features: torch.Tensor,
        cycle_mask: torch.Tensor,
        trajectory_baseline: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if trajectory_baseline is None:
            raise ValueError("Dual-view fusion requires current SOH baseline")
        with torch.no_grad():
            state_prediction = self.state_model(
                moirai_features,
                physical_features,
                cycle_mask,
                trajectory_baseline,
            )
            state_coordinate_gate = self.state_model.last_coordinate_gate
            pattern_prediction = self.pattern_model(
                moirai_features,
                physical_features,
                cycle_mask,
                trajectory_baseline,
            )
            pattern_coordinate_gate = self.pattern_model.last_coordinate_gate
        visible_pattern = self.pattern(physical_features, cycle_mask)
        context_fraction = (
            cycle_mask.sum(dim=1, keepdim=True).to(visible_pattern)
            / float(self.max_cycles)
        )
        raw_gate = self.fusion_gate(
            torch.cat([visible_pattern, context_fraction], dim=-1)
        )
        state_weight = (
            0.5 + self.gate_radius * torch.tanh(raw_gate)
        )
        self.last_fusion_gate = state_weight
        if (
            state_coordinate_gate is not None
            and pattern_coordinate_gate is not None
        ):
            self.last_coordinate_gate = (
                state_weight * state_coordinate_gate
                + (1.0 - state_weight) * pattern_coordinate_gate
            )
        else:
            self.last_coordinate_gate = None
        return (
            state_weight * state_prediction
            + (1.0 - state_weight) * pattern_prediction
        )


class CausalDualViewResidualFusion(CausalDualViewFusion):
    """Keep equal dual-view fusion and learn a bounded trajectory residual."""

    def __init__(
        self,
        state_model: MoiraiBatteryAdapter,
        pattern_model: MoiraiBatteryAdapter,
        max_cycles: int = 100,
        residual_anchor_count: int = 32,
        residual_scale: float = 0.25,
    ) -> None:
        super().__init__(
            state_model=state_model,
            pattern_model=pattern_model,
            max_cycles=max_cycles,
            gate_radius=0.25,
        )
        for parameter in self.fusion_gate.parameters():
            parameter.requires_grad = False
        residual_input_dim = self.pattern.output_dim + 2
        self.residual_anchor_count = residual_anchor_count
        self.residual_scale = residual_scale
        self.residual_head = nn.Sequential(
            nn.LayerNorm(residual_input_dim),
            nn.Linear(residual_input_dim, 64),
            nn.GELU(),
            nn.Linear(64, residual_anchor_count),
        )
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)
        self.last_fusion_residual: torch.Tensor | None = None

    def forward(
        self,
        moirai_features: torch.Tensor,
        physical_features: torch.Tensor,
        cycle_mask: torch.Tensor,
        trajectory_baseline: torch.Tensor | None = None,
    ) -> torch.Tensor:
        equal_prediction = super().forward(
            moirai_features,
            physical_features,
            cycle_mask,
            trajectory_baseline,
        )
        visible_pattern = self.pattern(physical_features, cycle_mask)
        context_fraction = (
            cycle_mask.sum(dim=1, keepdim=True).to(visible_pattern)
            / float(self.max_cycles)
        )
        last_index = cycle_mask.sum(dim=1).clamp_min(1) - 1
        last_soh = physical_features[
            torch.arange(len(physical_features), device=physical_features.device),
            last_index,
            :1,
        ]
        residual_anchors = self.residual_scale * torch.tanh(
            self.residual_head(
                torch.cat(
                    [visible_pattern, context_fraction, last_soh],
                    dim=-1,
                )
            )
        )
        residual = F.interpolate(
            residual_anchors.unsqueeze(1),
            size=equal_prediction.shape[1],
            mode="linear",
            align_corners=True,
        ).squeeze(1)
        self.last_fusion_residual = residual
        return equal_prediction + residual

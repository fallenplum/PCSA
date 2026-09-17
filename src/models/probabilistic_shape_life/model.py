from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from src.models.moirai_battery_adapter import MoiraiBatteryAdapter


NORMAL_QUANTILES = (-1.2815515655446004, 0.0, 1.2815515655446004)


@dataclass
class ShapeLifeOutput:
    trajectory: torch.Tensor
    base_trajectory: torch.Tensor
    factorized_trajectory: torch.Tensor
    shape_mean: torch.Tensor
    shape_log_variance: torch.Tensor
    life_mean: torch.Tensor
    life_log_variance: torch.Tensor
    eol_quantiles: torch.Tensor
    fusion_weight: torch.Tensor


class ProbabilisticShapeLifeAdapter(nn.Module):
    """Predict distributions over full degradation shape and lifetime."""

    def __init__(
        self,
        base_model: MoiraiBatteryAdapter,
        hidden_dim: int,
        shape_points: int,
        horizon: int,
        log_eol_mean: float,
        log_eol_std: float,
        dropout: float,
        probabilistic: bool,
        max_fusion_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.shape_points = shape_points
        self.horizon = horizon
        self.probabilistic = probabilistic
        self.max_fusion_weight = max_fusion_weight
        self.register_buffer(
            "log_eol_mean",
            torch.tensor(float(log_eol_mean)),
        )
        self.register_buffer(
            "log_eol_std",
            torch.tensor(float(log_eol_std)),
        )
        shape_outputs = shape_points * (2 if probabilistic else 1)
        life_outputs = 2 if probabilistic else 1
        self.shape_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, shape_outputs),
        )
        self.life_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, life_outputs),
        )
        self.fusion_logit = nn.Parameter(torch.tensor(0.0))
        self.freeze_base()

    def freeze_base(self) -> None:
        self.base_model.eval()
        for parameter in self.base_model.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> ProbabilisticShapeLifeAdapter:
        super().train(mode)
        self.base_model.eval()
        return self

    def _factorized_trajectory(
        self,
        shape: torch.Tensor,
        standardized_log_eol: torch.Tensor,
    ) -> torch.Tensor:
        log_eol = (
            standardized_log_eol * self.log_eol_std + self.log_eol_mean
        )
        eol = torch.exp(log_eol).clamp(2.0, float(self.horizon))
        cycles = torch.arange(
            1,
            self.horizon + 1,
            device=shape.device,
            dtype=shape.dtype,
        ).unsqueeze(0)
        relative = (cycles / eol.unsqueeze(1)).clamp(0.0, 1.0)
        grid_x = relative * 2.0 - 1.0
        grid = torch.stack([grid_x, torch.zeros_like(grid_x)], dim=-1)
        return F.grid_sample(
            shape[:, None, None, :],
            grid.unsqueeze(1),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )[:, 0, 0]

    def forward(
        self,
        moirai_features: torch.Tensor,
        physical_features: torch.Tensor,
        cycle_mask: torch.Tensor,
        trajectory_baseline: torch.Tensor,
    ) -> ShapeLifeOutput:
        with torch.no_grad():
            base_trajectory = self.base_model(
                moirai_features,
                physical_features,
                cycle_mask,
                trajectory_baseline,
            ).detach()
            representation = self.base_model.last_representation
            if representation is None:
                raise RuntimeError("Base model did not expose its representation")
            representation = representation.detach()

        shape_parameters = self.shape_head(representation)
        life_parameters = self.life_head(representation)
        if self.probabilistic:
            shape_mean, shape_log_variance = shape_parameters.chunk(2, dim=-1)
            life_mean, life_log_variance = life_parameters.chunk(2, dim=-1)
            shape_log_variance = shape_log_variance.clamp(-6.0, 3.0)
            life_log_variance = life_log_variance.clamp(-6.0, 3.0)
        else:
            shape_mean = shape_parameters
            life_mean = life_parameters
            shape_log_variance = torch.zeros_like(shape_mean)
            life_log_variance = torch.zeros_like(life_mean)
        life_mean = life_mean.squeeze(-1)
        life_log_variance = life_log_variance.squeeze(-1)
        factorized = self._factorized_trajectory(shape_mean, life_mean)
        fusion_weight = self.max_fusion_weight * torch.tanh(
            self.fusion_logit
        )
        trajectory = base_trajectory + fusion_weight * (
            factorized - base_trajectory
        )

        standard_deviation = (
            torch.exp(0.5 * life_log_variance).clamp_min(1e-4)
            if self.probabilistic
            else torch.zeros_like(life_mean)
        )
        quantile_z = life_mean.new_tensor(NORMAL_QUANTILES).unsqueeze(0)
        standardized_quantiles = (
            life_mean.unsqueeze(1)
            + standard_deviation.unsqueeze(1) * quantile_z
        )
        eol_quantiles = torch.exp(
            standardized_quantiles * self.log_eol_std + self.log_eol_mean
        ).clamp(2.0, float(self.horizon))
        return ShapeLifeOutput(
            trajectory=trajectory,
            base_trajectory=base_trajectory,
            factorized_trajectory=factorized,
            shape_mean=shape_mean,
            shape_log_variance=shape_log_variance,
            life_mean=life_mean,
            life_log_variance=life_log_variance,
            eol_quantiles=eol_quantiles,
            fusion_weight=fusion_weight,
        )


def weighted_shape_loss(
    mean: torch.Tensor,
    log_variance: torch.Tensor,
    target: torch.Tensor,
    reliability: torch.Tensor,
    probabilistic: bool,
) -> torch.Tensor:
    if probabilistic:
        loss = 0.5 * (
            (target - mean).square() * torch.exp(-log_variance)
            + log_variance
        )
    else:
        loss = (target - mean).square()
    weights = reliability.to(loss).clamp_min(0.0)
    return (loss * weights).sum() / weights.sum().clamp_min(1.0)


def life_loss(
    mean: torch.Tensor,
    log_variance: torch.Tensor,
    target: torch.Tensor,
    probabilistic: bool,
) -> torch.Tensor:
    if probabilistic:
        return 0.5 * (
            (target - mean).square() * torch.exp(-log_variance)
            + log_variance
        ).mean()
    return (target - mean).square().mean()

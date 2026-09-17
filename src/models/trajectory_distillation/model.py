from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from src.models.daprformer.encoder import BatteryEncoder
from src.models.daprformer.model import NonCrossingQuantileHead


class ResidualAdapter(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.residual = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.gelu(self.input_projection(x))
        return hidden + self.residual(hidden)


class TrajectoryDecoder(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int,
        grid_points: int,
        trajectory_channels: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.grid_points = grid_points
        self.trajectory_channels = trajectory_channels
        self.net = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, grid_points * trajectory_channels),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        decoded = self.net(latent)
        return decoded.view(len(latent), self.grid_points, self.trajectory_channels)


@dataclass
class TrajectoryTeacherOutput:
    latent: torch.Tensor
    trajectory: torch.Tensor
    eol_quantiles: torch.Tensor


class TrajectoryTeacher(nn.Module):
    """Trajectory-supervised adapter over frozen pooled Moirai representations."""

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int,
        latent_dim: int,
        grid_points: int,
        trajectory_channels: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.adapter = ResidualAdapter(feature_dim, hidden_dim, dropout)
        self.latent_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim),
            nn.Tanh(),
        )
        self.decoder = TrajectoryDecoder(
            latent_dim,
            hidden_dim,
            grid_points,
            trajectory_channels,
            dropout,
        )
        self.eol_head = NonCrossingQuantileHead(latent_dim, dropout)

    def forward(self, moirai_features: torch.Tensor) -> TrajectoryTeacherOutput:
        latent = self.latent_head(self.adapter(moirai_features))
        return TrajectoryTeacherOutput(
            latent=latent,
            trajectory=self.decoder(latent),
            eol_quantiles=self.eol_head(latent),
        )


@dataclass
class TrajectoryStudentOutput:
    latent_mean: torch.Tensor
    latent_log_variance: torch.Tensor
    trajectory: torch.Tensor
    eol_quantiles: torch.Tensor
    cycle_tokens: torch.Tensor


class BatteryTrajectoryStudent(nn.Module):
    """Battery-specific early-curve encoder predicting teacher trajectory representations."""

    def __init__(
        self,
        encoder: BatteryEncoder,
        encoder_dim: int,
        latent_dim: int,
        decoder: TrajectoryDecoder,
        dropout: float,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.latent_distribution = nn.Sequential(
            nn.LayerNorm(encoder_dim),
            nn.Dropout(dropout),
            nn.Linear(encoder_dim, latent_dim * 2),
        )
        self.decoder = decoder
        for parameter in self.decoder.parameters():
            parameter.requires_grad_(False)
        self.eol_head = NonCrossingQuantileHead(encoder_dim, dropout)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> TrajectoryStudentOutput:
        embedding, cycle_tokens = self.encoder(x, None, valid_mask)
        distribution = self.latent_distribution(embedding)
        latent_mean, latent_log_variance = distribution.chunk(2, dim=-1)
        latent_log_variance = latent_log_variance.clamp(-6.0, 3.0)
        return TrajectoryStudentOutput(
            latent_mean=latent_mean,
            latent_log_variance=latent_log_variance,
            trajectory=self.decoder(latent_mean),
            eol_quantiles=self.eol_head(embedding),
            cycle_tokens=cycle_tokens,
        )


def masked_trajectory_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    valid = mask.bool() & torch.isfinite(target)
    if not bool(valid.any()):
        return prediction.new_zeros(())
    return F.smooth_l1_loss(prediction[valid], target[valid])


def gaussian_distillation_loss(
    student_mean: torch.Tensor,
    student_log_variance: torch.Tensor,
    teacher_latent: torch.Tensor,
) -> torch.Tensor:
    variance = torch.exp(student_log_variance).clamp_min(1e-6)
    nll = 0.5 * (
        (teacher_latent.detach() - student_mean).square() / variance
        + student_log_variance
    )
    cosine = 1.0 - F.cosine_similarity(student_mean, teacher_latent.detach(), dim=-1)
    return nll.mean() + cosine.mean()

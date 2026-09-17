from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from src.models.daprformer.encoder import BatteryEncoder
from src.models.daprformer.model import NonCrossingQuantileHead
from src.models.trajectory_distillation.model import ResidualAdapter, TrajectoryDecoder


def weighted_mean(loss: torch.Tensor, sample_weight: torch.Tensor | None) -> torch.Tensor:
    if loss.ndim != 1:
        raise ValueError("weighted_mean expects one loss value per sample")
    if sample_weight is None:
        return loss.mean()
    weight = sample_weight.to(loss).clamp_min(0.0)
    return (loss * weight).sum() / weight.sum().clamp_min(1e-6)


def gaussian_distillation_loss(
    student_mean: torch.Tensor,
    student_log_variance: torch.Tensor,
    teacher_latent: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    variance = torch.exp(student_log_variance).clamp_min(1e-6)
    nll = 0.5 * (
        (teacher_latent.detach() - student_mean).square() / variance
        + student_log_variance
    )
    cosine = 1.0 - F.cosine_similarity(
        student_mean,
        teacher_latent.detach(),
        dim=-1,
    )
    return weighted_mean(nll.mean(dim=-1) + cosine, sample_weight)


def deterministic_distillation_loss(
    student_mean: torch.Tensor,
    teacher_latent: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    squared_error = (student_mean - teacher_latent.detach()).square().mean(dim=-1)
    cosine = 1.0 - F.cosine_similarity(
        student_mean,
        teacher_latent.detach(),
        dim=-1,
    )
    return weighted_mean(squared_error + cosine, sample_weight)


def cross_covariance_loss(
    shape_latent: torch.Tensor,
    life_latent: torch.Tensor,
) -> torch.Tensor:
    if len(shape_latent) < 2:
        return shape_latent.new_zeros(())
    shape = shape_latent - shape_latent.mean(dim=0, keepdim=True)
    life = life_latent - life_latent.mean(dim=0, keepdim=True)
    shape = F.normalize(shape, dim=0)
    life = F.normalize(life, dim=0)
    cross_covariance = shape.transpose(0, 1) @ life
    return cross_covariance.square().mean()


@dataclass
class FactorizedTeacherOutput:
    shape_latent: torch.Tensor
    life_latent: torch.Tensor
    trajectory: torch.Tensor
    eol_quantiles: torch.Tensor


class FactorizedTrajectoryTeacher(nn.Module):
    """Separate Moirai views for degradation shape and absolute lifespan."""

    def __init__(
        self,
        shape_feature_dim: int,
        life_feature_dim: int,
        hidden_dim: int,
        shape_dim: int,
        life_dim: int,
        grid_points: int,
        trajectory_channels: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.shape_adapter = ResidualAdapter(shape_feature_dim, hidden_dim, dropout)
        self.life_adapter = ResidualAdapter(life_feature_dim, hidden_dim, dropout)
        self.shape_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, shape_dim),
            nn.Tanh(),
        )
        self.life_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, life_dim),
            nn.Tanh(),
        )
        self.decoder = TrajectoryDecoder(
            shape_dim,
            hidden_dim,
            grid_points,
            trajectory_channels,
            dropout,
        )
        self.eol_head = NonCrossingQuantileHead(life_dim, dropout)

    def forward(
        self,
        shape_features: torch.Tensor,
        life_features: torch.Tensor,
    ) -> FactorizedTeacherOutput:
        shape_latent = self.shape_head(self.shape_adapter(shape_features))
        life_latent = self.life_head(self.life_adapter(life_features))
        return FactorizedTeacherOutput(
            shape_latent=shape_latent,
            life_latent=life_latent,
            trajectory=self.decoder(shape_latent),
            eol_quantiles=self.eol_head(life_latent),
        )


@dataclass
class FactorizedStudentOutput:
    embedding: torch.Tensor
    shape_mean: torch.Tensor
    shape_log_variance: torch.Tensor
    life_mean: torch.Tensor
    life_log_variance: torch.Tensor
    trajectory: torch.Tensor
    eol_quantiles: torch.Tensor
    cycle_tokens: torch.Tensor


class FactorizedTrajectoryStudent(nn.Module):
    """Early-curve student with probabilistic shape and lifespan latents."""

    def __init__(
        self,
        encoder: BatteryEncoder,
        encoder_dim: int,
        shape_dim: int,
        life_dim: int,
        decoder: TrajectoryDecoder,
        dropout: float,
        detach_eol_encoder: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.shape_distribution = nn.Sequential(
            nn.LayerNorm(encoder_dim),
            nn.Dropout(dropout),
            nn.Linear(encoder_dim, shape_dim * 2),
        )
        self.life_distribution = nn.Sequential(
            nn.LayerNorm(encoder_dim),
            nn.Dropout(dropout),
            nn.Linear(encoder_dim, life_dim * 2),
        )
        self.decoder = copy.deepcopy(decoder)
        for parameter in self.decoder.parameters():
            parameter.requires_grad_(False)
        self.eol_head = NonCrossingQuantileHead(encoder_dim + life_dim, dropout)
        self.detach_eol_encoder = detach_eol_encoder

    def train(self, mode: bool = True) -> FactorizedTrajectoryStudent:
        super().train(mode)
        self.decoder.eval()
        return self

    def life_outputs(
        self,
        embedding: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        life_mean, life_log_variance = self.life_distribution(embedding).chunk(
            2,
            dim=-1,
        )
        life_log_variance = life_log_variance.clamp(-6.0, 3.0)
        eol_quantiles = self.eol_head(torch.cat([embedding, life_mean], dim=-1))
        return life_mean, life_log_variance, eol_quantiles

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> FactorizedStudentOutput:
        embedding, cycle_tokens = self.encoder(x, None, valid_mask)
        shape_mean, shape_log_variance = self.shape_distribution(embedding).chunk(2, dim=-1)
        life_embedding = embedding.detach() if self.detach_eol_encoder else embedding
        life_mean, life_log_variance, eol_quantiles = self.life_outputs(life_embedding)
        shape_log_variance = shape_log_variance.clamp(-6.0, 3.0)
        return FactorizedStudentOutput(
            embedding=embedding,
            shape_mean=shape_mean,
            shape_log_variance=shape_log_variance,
            life_mean=life_mean,
            life_log_variance=life_log_variance,
            trajectory=self.decoder(shape_mean),
            eol_quantiles=eol_quantiles,
            cycle_tokens=cycle_tokens,
        )

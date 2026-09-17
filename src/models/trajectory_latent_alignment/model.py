from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class TrajectoryAutoencoderOutput:
    latent: torch.Tensor
    shape_latent: torch.Tensor
    life_latent: torch.Tensor
    shape_reconstruction: torch.Tensor
    life_reconstruction: torch.Tensor


class ResidualConvBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.depthwise = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=channels,
        )
        self.pointwise = nn.Conv1d(channels, channels, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        residual = values
        values = self.norm(values)
        values = self.depthwise(values)
        values = self.pointwise(F.gelu(values))
        return residual + self.dropout(values)


class FullTrajectoryLatentAutoencoder(nn.Module):
    """Define shape and lifespan latents from a complete degradation path."""

    def __init__(
        self,
        shape_points: int = 64,
        shape_dim: int = 48,
        life_dim: int = 16,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.shape_points = shape_points
        self.shape_dim = shape_dim
        self.life_dim = life_dim
        self.latent_dim = shape_dim + life_dim
        self.shape_stem = nn.Conv1d(2, hidden_dim, kernel_size=5, padding=2)
        self.shape_blocks = nn.Sequential(
            ResidualConvBlock(hidden_dim, 3, dropout),
            ResidualConvBlock(hidden_dim, 7, dropout),
            ResidualConvBlock(hidden_dim, 15, dropout),
        )
        self.shape_encoder = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, shape_dim),
            nn.Tanh(),
        )
        self.life_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, life_dim),
            nn.Tanh(),
        )
        self.shape_decoder = nn.Sequential(
            nn.LayerNorm(self.latent_dim),
            nn.Linear(self.latent_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, shape_points),
        )
        self.life_decoder = nn.Sequential(
            nn.LayerNorm(self.latent_dim),
            nn.Linear(self.latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def encode(
        self,
        shape: torch.Tensor,
        life: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        delta = F.pad(shape[:, 1:] - shape[:, :-1], (1, 0))
        features = self.shape_stem(torch.stack([shape, delta], dim=1))
        features = self.shape_blocks(features)
        pooled = torch.cat(
            [features.mean(dim=-1), features.amax(dim=-1)],
            dim=-1,
        )
        shape_latent = self.shape_encoder(pooled)
        life_latent = self.life_encoder(life.unsqueeze(-1))
        latent = torch.cat([shape_latent, life_latent], dim=-1)
        return latent, shape_latent, life_latent

    def decode(
        self,
        latent: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shape = self.shape_decoder(latent)
        life = self.life_decoder(latent).squeeze(-1)
        return shape, life

    def forward(
        self,
        shape: torch.Tensor,
        life: torch.Tensor,
    ) -> TrajectoryAutoencoderOutput:
        latent, shape_latent, life_latent = self.encode(shape, life)
        shape_reconstruction, life_reconstruction = self.decode(latent)
        return TrajectoryAutoencoderOutput(
            latent=latent,
            shape_latent=shape_latent,
            life_latent=life_latent,
            shape_reconstruction=shape_reconstruction,
            life_reconstruction=life_reconstruction,
        )


class PrefixTrajectoryLatentEncoder(nn.Module):
    """Map frozen PCSA prefix tokens to the full-trajectory latent space."""

    def __init__(
        self,
        hidden_dim: int = 128,
        shape_dim: int = 48,
        life_dim: int = 16,
        query_count: int = 4,
        n_heads: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.shape_dim = shape_dim
        self.life_dim = life_dim
        self.latent_dim = shape_dim + life_dim
        self.query_count = query_count
        self.memory_norm = nn.LayerNorm(hidden_dim)
        self.latent_queries = nn.Parameter(
            torch.empty(1, query_count, hidden_dim)
        )
        nn.init.normal_(self.latent_queries, std=0.02)
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim,
            n_heads,
            dropout=dropout,
            batch_first=True,
        )
        mixer_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.query_mixer = nn.TransformerEncoder(
            mixer_layer,
            num_layers=1,
            enable_nested_tensor=False,
        )
        fusion_dim = hidden_dim * (query_count + 1)
        self.fusion = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.GELU(),
        )
        self.shape_projection = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, shape_dim),
            nn.Tanh(),
        )
        self.life_projection = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, life_dim),
            nn.Tanh(),
        )

    def forward(
        self,
        global_representation: torch.Tensor,
        cycle_tokens: torch.Tensor,
        cycle_mask: torch.Tensor,
        stage_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        memory = torch.cat([cycle_tokens, stage_tokens], dim=1)
        memory = self.memory_norm(memory)
        stage_mask = torch.ones(
            stage_tokens.shape[:2],
            dtype=torch.bool,
            device=stage_tokens.device,
        )
        memory_mask = torch.cat([cycle_mask, stage_mask], dim=1)
        queries = self.latent_queries.expand(len(memory), -1, -1)
        attended, attention = self.cross_attention(
            queries,
            memory,
            memory,
            key_padding_mask=~memory_mask,
            need_weights=True,
            average_attn_weights=True,
        )
        query_tokens = self.query_mixer(queries + attended)
        fused = self.fusion(
            torch.cat(
                [global_representation, query_tokens.flatten(1)],
                dim=-1,
            )
        )
        shape_latent = self.shape_projection(fused)
        life_latent = self.life_projection(fused)
        return torch.cat([shape_latent, life_latent], dim=-1), attention

    def trainable_parameter_count(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )


def latent_alignment_loss(
    student_latent: torch.Tensor,
    teacher_latent: torch.Tensor,
    relational_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    teacher_latent = teacher_latent.detach()
    squared = (student_latent - teacher_latent).square().mean()
    cosine = (
        1.0
        - F.cosine_similarity(student_latent, teacher_latent, dim=-1)
    ).mean()
    student_distance = 1.0 - (
        F.normalize(student_latent, dim=-1)
        @ F.normalize(student_latent, dim=-1).transpose(0, 1)
    )
    teacher_distance = 1.0 - (
        F.normalize(teacher_latent, dim=-1)
        @ F.normalize(teacher_latent, dim=-1).transpose(0, 1)
    )
    relational = (student_distance - teacher_distance).square().mean()
    total = squared + cosine + relational_weight * relational
    return total, {
        "latent_squared": squared,
        "latent_cosine": cosine,
        "latent_relational": relational,
    }

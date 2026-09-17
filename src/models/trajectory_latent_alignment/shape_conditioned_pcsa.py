from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from src.models.moirai_battery_adapter import MoiraiBatteryAdapter


@dataclass
class ShapeConditionedOutput:
    trajectory: torch.Tensor
    base_trajectory: torch.Tensor
    representation: torch.Tensor
    shape_latent: torch.Tensor
    standardized_eol_quantiles: torch.Tensor
    eol_quantiles: torch.Tensor
    query_attention: torch.Tensor
    residual_scale: torch.Tensor


class PrefixShapeLatentEncoder(nn.Module):
    """Infer complete-trajectory shape coordinates from visible PCSA tokens."""

    def __init__(
        self,
        hidden_dim: int = 128,
        shape_dim: int = 48,
        query_count: int = 4,
        n_heads: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.shape_dim = shape_dim
        self.query_count = query_count
        self.memory_norm = nn.LayerNorm(hidden_dim)
        self.queries = nn.Parameter(
            torch.empty(1, query_count, hidden_dim)
        )
        nn.init.normal_(self.queries, std=0.02)
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim,
            n_heads,
            dropout=dropout,
            batch_first=True,
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.query_mixer = nn.TransformerEncoder(
            layer,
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

    def forward(
        self,
        global_representation: torch.Tensor,
        cycle_tokens: torch.Tensor,
        cycle_mask: torch.Tensor,
        stage_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        memory = self.memory_norm(
            torch.cat([cycle_tokens, stage_tokens], dim=1)
        )
        stage_mask = torch.ones(
            stage_tokens.shape[:2],
            dtype=torch.bool,
            device=stage_tokens.device,
        )
        memory_mask = torch.cat([cycle_mask, stage_mask], dim=1)
        queries = self.queries.expand(len(memory), -1, -1)
        attended, attention = self.cross_attention(
            queries,
            memory,
            memory,
            key_padding_mask=~memory_mask,
            need_weights=True,
            average_attn_weights=True,
        )
        queries = self.query_mixer(queries + attended)
        fused = self.fusion(
            torch.cat(
                [global_representation, queries.flatten(1)],
                dim=-1,
            )
        )
        return self.shape_projection(fused), attention


class ShapeConditionedPCSA(nn.Module):
    """Condition a strong PCSA continuation decoder on trajectory shape."""

    def __init__(
        self,
        base_model: MoiraiBatteryAdapter,
        hidden_dim: int = 128,
        shape_dim: int = 48,
        query_count: int = 4,
        n_heads: int = 4,
        dropout: float = 0.15,
        log_eol_mean: float = 6.5,
        log_eol_std: float = 0.7,
        horizon: int = 5000,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        for parameter in self.base_model.parameters():
            parameter.requires_grad_(False)
        self.base_model.eval()
        self.decoder = copy.deepcopy(base_model.head)
        self.shape_encoder = PrefixShapeLatentEncoder(
            hidden_dim=hidden_dim,
            shape_dim=shape_dim,
            query_count=query_count,
            n_heads=n_heads,
            dropout=dropout,
        )
        self.shape_residual = nn.Sequential(
            nn.LayerNorm(shape_dim),
            nn.Linear(shape_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        nn.init.zeros_(self.shape_residual[-1].weight)
        nn.init.zeros_(self.shape_residual[-1].bias)
        self.residual_logit = nn.Parameter(torch.tensor(-1.4))
        self.eol_head = nn.Sequential(
            nn.LayerNorm(hidden_dim + shape_dim),
            nn.Linear(hidden_dim + shape_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 3),
        )
        with torch.no_grad():
            self.eol_head[-1].bias.zero_()
            self.eol_head[-1].bias[1:].fill_(-0.43)
        self.register_buffer(
            "log_eol_mean",
            torch.tensor(float(log_eol_mean)),
        )
        self.register_buffer(
            "log_eol_std",
            torch.tensor(float(log_eol_std)),
        )
        self.horizon = horizon

    def train(self, mode: bool = True) -> ShapeConditionedPCSA:
        super().train(mode)
        self.base_model.eval()
        return self

    def forward(
        self,
        moirai_features: torch.Tensor,
        physical_features: torch.Tensor,
        cycle_mask: torch.Tensor,
        trajectory_baseline: torch.Tensor,
    ) -> ShapeConditionedOutput:
        with torch.no_grad():
            base_trajectory = self.base_model(
                moirai_features,
                physical_features,
                cycle_mask,
                trajectory_baseline=trajectory_baseline,
            ).detach()
            base_representation = self.base_model.last_representation
            cycle_tokens = self.base_model.last_cycle_tokens
            stage_tokens = self.base_model.last_stage_tokens
            if (
                base_representation is None
                or cycle_tokens is None
                or stage_tokens is None
            ):
                raise RuntimeError("PCSA did not expose prefix token states")
            base_representation = base_representation.detach()
            cycle_tokens = cycle_tokens.detach()
            stage_tokens = stage_tokens.detach()

        shape_latent, attention = self.shape_encoder(
            base_representation,
            cycle_tokens,
            cycle_mask,
            stage_tokens,
        )
        residual_scale = 0.5 * torch.sigmoid(self.residual_logit)
        representation = (
            base_representation
            + residual_scale * self.shape_residual(shape_latent)
        )
        prediction = self.decoder(representation, trajectory_baseline)
        trajectory = prediction[0] if isinstance(prediction, tuple) else prediction

        center, lower_raw, upper_raw = self.eol_head(
            torch.cat([representation, shape_latent], dim=-1)
        ).unbind(dim=-1)
        standardized_quantiles = torch.stack(
            [
                center - F.softplus(lower_raw),
                center,
                center + F.softplus(upper_raw),
            ],
            dim=-1,
        )
        eol_quantiles = torch.exp(
            standardized_quantiles * self.log_eol_std + self.log_eol_mean
        ).clamp(2.0, float(self.horizon))
        return ShapeConditionedOutput(
            trajectory=trajectory,
            base_trajectory=base_trajectory,
            representation=representation,
            shape_latent=shape_latent,
            standardized_eol_quantiles=standardized_quantiles,
            eol_quantiles=eol_quantiles,
            query_attention=attention,
            residual_scale=residual_scale,
        )

    def trainable_parameter_count(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )


def shape_latent_alignment_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    relational_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    target = target.detach()
    squared = (prediction - target).square().mean()
    cosine = (
        1.0 - F.cosine_similarity(prediction, target, dim=-1)
    ).mean()
    prediction_distance = 1.0 - (
        F.normalize(prediction, dim=-1)
        @ F.normalize(prediction, dim=-1).transpose(0, 1)
    )
    target_distance = 1.0 - (
        F.normalize(target, dim=-1)
        @ F.normalize(target, dim=-1).transpose(0, 1)
    )
    relational = (prediction_distance - target_distance).square().mean()
    total = squared + cosine + relational_weight * relational
    return total, {
        "shape_latent_squared": squared,
        "shape_latent_cosine": cosine,
        "shape_latent_relational": relational,
    }

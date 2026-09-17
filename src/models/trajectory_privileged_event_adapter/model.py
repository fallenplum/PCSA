from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from src.models.moirai_battery_adapter import MoiraiBatteryAdapter


NORMAL_QUANTILES = (-1.2815515655446004, 0.0, 1.2815515655446004)


@dataclass
class EventAdapterOutput:
    trajectory: torch.Tensor
    base_trajectory: torch.Tensor
    representation: torch.Tensor
    shape_mean: torch.Tensor
    shape_log_variance: torch.Tensor
    life_mean: torch.Tensor
    life_log_variance: torch.Tensor
    eol_quantiles: torch.Tensor
    event_prediction: torch.Tensor
    event_attention: torch.Tensor
    residual_scale: torch.Tensor


class TemporalScaleBranch(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        kernel_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.depthwise = nn.Conv1d(
            hidden_dim,
            hidden_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=hidden_dim,
        )
        self.pointwise = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        values = self.norm(tokens).masked_fill(
            ~mask.unsqueeze(-1),
            0.0,
        )
        values = self.depthwise(values.transpose(1, 2))
        values = self.pointwise(F.gelu(values)).transpose(1, 2)
        values = self.dropout(values)
        return values.masked_fill(~mask.unsqueeze(-1), 0.0)


class TrajectoryPrivilegedEventAdapter(nn.Module):
    """Adapt PCSA tokens using multi-scale event queries and privileged targets."""

    def __init__(
        self,
        base_model: MoiraiBatteryAdapter,
        hidden_dim: int,
        shape_points: int,
        event_count: int,
        horizon: int,
        log_eol_mean: float,
        log_eol_std: float,
        n_heads: int = 4,
        dropout: float = 0.15,
        kernels: tuple[int, ...] = (3, 9, 25),
        train_decoder: bool = True,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        for parameter in self.base_model.parameters():
            parameter.requires_grad_(False)
        self.base_model.eval()
        self.decoder = copy.deepcopy(base_model.head)
        if not train_decoder:
            for parameter in self.decoder.parameters():
                parameter.requires_grad_(False)
        self.horizon = horizon
        self.shape_points = shape_points
        self.event_count = event_count
        self.register_buffer(
            "log_eol_mean",
            torch.tensor(float(log_eol_mean)),
        )
        self.register_buffer(
            "log_eol_std",
            torch.tensor(float(log_eol_std)),
        )
        self.scale_branches = nn.ModuleList(
            [
                TemporalScaleBranch(hidden_dim, kernel, dropout)
                for kernel in kernels
            ]
        )
        self.scale_fusion = nn.Sequential(
            nn.LayerNorm(hidden_dim * (len(kernels) + 1)),
            nn.Linear(hidden_dim * (len(kernels) + 1), hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        temporal_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_mixer = nn.TransformerEncoder(
            temporal_layer,
            num_layers=1,
            enable_nested_tensor=False,
        )
        self.event_queries = nn.Parameter(
            torch.zeros(1, event_count, hidden_dim)
        )
        self.event_cross_attention = nn.MultiheadAttention(
            hidden_dim,
            n_heads,
            dropout=dropout,
            batch_first=True,
        )
        event_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.event_mixer = nn.TransformerEncoder(
            event_layer,
            num_layers=1,
            enable_nested_tensor=False,
        )
        self.representation_residual = nn.Sequential(
            nn.LayerNorm(hidden_dim * (event_count + 1)),
            nn.Linear(hidden_dim * (event_count + 1), hidden_dim * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 3, hidden_dim),
        )
        nn.init.zeros_(self.representation_residual[-1].weight)
        nn.init.zeros_(self.representation_residual[-1].bias)
        self.residual_logit = nn.Parameter(torch.tensor(-1.4))
        self.shape_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, shape_points * 2),
        )
        self.life_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )
        self.event_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.normal_(self.event_queries, std=0.02)

    def train(
        self,
        mode: bool = True,
    ) -> TrajectoryPrivilegedEventAdapter:
        super().train(mode)
        self.base_model.eval()
        return self

    def forward(
        self,
        moirai_features: torch.Tensor,
        physical_features: torch.Tensor,
        cycle_mask: torch.Tensor,
        trajectory_baseline: torch.Tensor,
    ) -> EventAdapterOutput:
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
                raise RuntimeError("Base model did not expose token states")
            base_representation = base_representation.detach()
            cycle_tokens = cycle_tokens.detach()
            stage_tokens = stage_tokens.detach()

        scale_tokens = [
            branch(cycle_tokens, cycle_mask)
            for branch in self.scale_branches
        ]
        tokens = cycle_tokens + self.scale_fusion(
            torch.cat([cycle_tokens, *scale_tokens], dim=-1)
        )
        tokens = self.temporal_mixer(
            tokens,
            src_key_padding_mask=~cycle_mask,
        ).masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        memory = torch.cat([tokens, stage_tokens], dim=1)
        memory_mask = torch.cat(
            [
                cycle_mask,
                torch.ones(
                    stage_tokens.shape[:2],
                    dtype=torch.bool,
                    device=cycle_mask.device,
                ),
            ],
            dim=1,
        )
        queries = self.event_queries.expand(len(tokens), -1, -1)
        attended, attention = self.event_cross_attention(
            queries,
            memory,
            memory,
            key_padding_mask=~memory_mask,
            need_weights=True,
            average_attn_weights=True,
        )
        event_tokens = self.event_mixer(queries + attended)
        residual = self.representation_residual(
            torch.cat(
                [base_representation, event_tokens.flatten(1)],
                dim=-1,
            )
        )
        residual_scale = 0.5 * torch.sigmoid(self.residual_logit)
        representation = base_representation + residual_scale * residual
        prediction = self.decoder(representation, trajectory_baseline)
        if isinstance(prediction, tuple):
            trajectory, _ = prediction
        else:
            trajectory = prediction

        shape_parameters = self.shape_head(representation)
        shape_mean, shape_log_variance = shape_parameters.chunk(2, dim=-1)
        shape_log_variance = shape_log_variance.clamp(-6.0, 3.0)
        life_parameters = self.life_head(representation)
        life_mean, life_log_variance = life_parameters.chunk(2, dim=-1)
        life_mean = life_mean.squeeze(-1)
        life_log_variance = life_log_variance.squeeze(-1).clamp(-6.0, 3.0)
        life_std = torch.exp(0.5 * life_log_variance).clamp_min(1e-4)
        quantile_z = life_mean.new_tensor(NORMAL_QUANTILES).unsqueeze(0)
        standardized_quantiles = (
            life_mean.unsqueeze(1)
            + life_std.unsqueeze(1) * quantile_z
        )
        eol_quantiles = torch.exp(
            standardized_quantiles * self.log_eol_std + self.log_eol_mean
        ).clamp(2.0, float(self.horizon))
        event_prediction = self.event_head(event_tokens).squeeze(-1)
        return EventAdapterOutput(
            trajectory=trajectory,
            base_trajectory=base_trajectory,
            representation=representation,
            shape_mean=shape_mean,
            shape_log_variance=shape_log_variance,
            life_mean=life_mean,
            life_log_variance=life_log_variance,
            eol_quantiles=eol_quantiles,
            event_prediction=event_prediction,
            event_attention=attention,
            residual_scale=residual_scale,
        )

    def trainable_parameter_count(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

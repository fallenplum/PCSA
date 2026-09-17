from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from src.models.moirai_battery_adapter import MoiraiBatteryAdapter
from src.models.moirai_battery_adapter.model import PrefixDegradationPattern
from src.models.trajectory_privileged_event_adapter.model import (
    NORMAL_QUANTILES,
    TemporalScaleBranch,
)


@dataclass
class ConservativeResidualOutput:
    trajectory: torch.Tensor
    base_trajectory: torch.Tensor
    correction: torch.Tensor
    representation: torch.Tensor
    base_representation: torch.Tensor
    event_prediction: torch.Tensor
    event_attention: torch.Tensor
    shape_mean: torch.Tensor
    shape_log_variance: torch.Tensor
    life_mean: torch.Tensor
    life_log_variance: torch.Tensor
    eol_quantiles: torch.Tensor
    expert_weights: torch.Tensor
    expert_entropy: torch.Tensor
    expert_similarity: torch.Tensor
    correction_gate: torch.Tensor
    pretrained_shape: torch.Tensor | None
    pretrained_life: torch.Tensor | None
    pretrained_events: torch.Tensor | None


class LowRankResidualExpert(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        rank: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.down = nn.Linear(hidden_dim, rank)
        self.up = nn.Linear(rank, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.up(self.dropout(F.gelu(self.down(self.norm(values)))))


class ConservativePrivilegedResidualAdapter(nn.Module):
    """Apply a bounded, trajectory-privileged correction to a frozen PCSA."""

    def __init__(
        self,
        base_model: MoiraiBatteryAdapter,
        hidden_dim: int,
        shape_points: int,
        event_count: int,
        horizon: int,
        log_eol_mean: float,
        log_eol_std: float,
        expert_count: int = 4,
        expert_rank: int = 16,
        n_heads: int = 4,
        dropout: float = 0.12,
        kernels: tuple[int, ...] = (3, 9, 25),
        max_correction: float = 0.35,
        max_gate: float = 0.4,
        state_bottleneck: bool = False,
        representation_router: bool = False,
        trajectory_pretraining: bool = False,
    ) -> None:
        super().__init__()
        if expert_count < 1:
            raise ValueError("expert_count must be positive")
        if expert_rank < 1:
            raise ValueError("expert_rank must be positive")
        self.base_model = base_model
        self.base_model.eval()
        for parameter in self.base_model.parameters():
            parameter.requires_grad_(False)
        self.hidden_dim = hidden_dim
        self.horizon = horizon
        self.event_count = event_count
        self.shape_points = shape_points
        self.max_correction = max_correction
        self.max_gate = max_gate
        self.state_bottleneck = state_bottleneck
        self.representation_router = representation_router
        self.trajectory_pretraining = trajectory_pretraining
        self.pattern = PrefixDegradationPattern()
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
            dim_feedforward=hidden_dim * 2,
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
        self.query_condition = nn.Sequential(
            nn.LayerNorm(self.pattern.output_dim + 1),
            nn.Linear(
                self.pattern.output_dim + 1,
                hidden_dim * event_count,
            ),
        )
        self.event_attention = nn.MultiheadAttention(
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
        self.event_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        self.state_source_fusion = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        state_output_dim = shape_points * 2 + 2 + event_count
        self.state_bottleneck_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, state_output_dim),
        )
        self.state_encoder = nn.Sequential(
            nn.LayerNorm(shape_points + 1 + event_count),
            nn.Linear(shape_points + 1 + event_count, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        adapter_input_width = hidden_dim * (3 if state_bottleneck else 2)
        self.adapter_fusion = nn.Sequential(
            nn.LayerNorm(adapter_input_width),
            nn.Linear(adapter_input_width, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.shared_adapter = LowRankResidualExpert(
            hidden_dim,
            expert_rank,
            dropout,
        )
        self.experts = nn.ModuleList(
            [
                LowRankResidualExpert(hidden_dim, expert_rank, dropout)
                for _ in range(expert_count)
            ]
        )
        condition_dim = self.pattern.output_dim + 1
        router_input_dim = condition_dim
        if representation_router:
            router_input_dim += hidden_dim
        self.router = nn.Sequential(
            nn.LayerNorm(router_input_dim),
            nn.Linear(router_input_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, expert_count),
        )
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        self.local_gate = nn.Sequential(
            nn.LayerNorm(hidden_dim + condition_dim),
            nn.Linear(hidden_dim + condition_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        nn.init.zeros_(self.local_gate[-1].weight)
        nn.init.zeros_(self.local_gate[-1].bias)
        self.global_gate_logit = nn.Parameter(torch.tensor(-2.2))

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
            nn.Linear(hidden_dim, 2),
        )
        if state_bottleneck:
            for head in (self.shape_head, self.life_head, self.event_head):
                for parameter in head.parameters():
                    parameter.requires_grad_(False)
        else:
            modules_to_freeze = [self.state_source_fusion, self.state_encoder]
            if not trajectory_pretraining:
                modules_to_freeze.append(self.state_bottleneck_head)
            for module in modules_to_freeze:
                for parameter in module.parameters():
                    parameter.requires_grad_(False)
        nn.init.normal_(self.event_queries, std=0.02)

    def train(
        self,
        mode: bool = True,
    ) -> ConservativePrivilegedResidualAdapter:
        super().train(mode)
        self.base_model.eval()
        return self

    def _decode(
        self,
        representation: torch.Tensor,
        trajectory_baseline: torch.Tensor,
    ) -> torch.Tensor:
        prediction = self.base_model.head(
            representation,
            trajectory_baseline,
        )
        return prediction[0] if isinstance(prediction, tuple) else prediction

    def forward(
        self,
        moirai_features: torch.Tensor,
        physical_features: torch.Tensor,
        cycle_mask: torch.Tensor,
        trajectory_baseline: torch.Tensor,
    ) -> ConservativeResidualOutput:
        cycle_mask = cycle_mask.bool()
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
                raise RuntimeError("Base model did not expose latent states")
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
        pattern = self.pattern(physical_features, cycle_mask)
        context_fraction = (
            cycle_mask.sum(dim=1, keepdim=True).to(pattern) / 100.0
        )
        condition = torch.cat([pattern, context_fraction], dim=-1)
        conditioned_queries = self.query_condition(condition).reshape(
            len(tokens),
            self.event_count,
            self.hidden_dim,
        )
        queries = self.event_queries.expand(len(tokens), -1, -1)
        queries = queries + 0.1 * torch.tanh(conditioned_queries)
        attended, attention = self.event_attention(
            queries,
            memory,
            memory,
            key_padding_mask=~memory_mask,
            need_weights=True,
            average_attn_weights=True,
        )
        event_tokens = self.event_mixer(queries + attended)
        event_summary = event_tokens.mean(dim=1)
        if self.state_bottleneck:
            state_source = self.state_source_fusion(
                torch.cat([base_representation, event_summary], dim=-1)
            )
            state_parameters = self.state_bottleneck_head(state_source)
            cursor = 0
            shape_mean = state_parameters[:, cursor : cursor + self.shape_points]
            cursor += self.shape_points
            shape_log_variance = state_parameters[
                :, cursor : cursor + self.shape_points
            ].clamp(-6.0, 3.0)
            cursor += self.shape_points
            life_mean = state_parameters[:, cursor]
            life_log_variance = state_parameters[:, cursor + 1].clamp(-6.0, 3.0)
            cursor += 2
            event_prediction = state_parameters[:, cursor : cursor + self.event_count]
            state_embedding = self.state_encoder(
                torch.cat([shape_mean, life_mean.unsqueeze(-1), event_prediction], dim=-1)
            )
            adapter_input = self.adapter_fusion(
                torch.cat(
                    [base_representation, event_summary, state_embedding], dim=-1
                )
            )
        else:
            adapter_input = self.adapter_fusion(
                torch.cat([base_representation, event_summary], dim=-1)
            )
        pretrained_shape = None
        pretrained_life = None
        pretrained_events = None
        if self.trajectory_pretraining and not self.state_bottleneck:
            pretrained_parameters = self.state_bottleneck_head(adapter_input)
            cursor = 0
            pretrained_shape = pretrained_parameters[
                :, cursor : cursor + self.shape_points
            ]
            cursor += self.shape_points * 2
            pretrained_life = pretrained_parameters[:, cursor]
            cursor += 2
            pretrained_events = pretrained_parameters[
                :, cursor : cursor + self.event_count
            ]
        router_input = condition
        if self.representation_router:
            router_input = torch.cat([condition, event_summary], dim=-1)
        expert_weights = torch.softmax(self.router(router_input), dim=-1)
        expert_outputs = torch.stack(
            [expert(adapter_input) for expert in self.experts],
            dim=1,
        )
        expert_residual = (
            expert_outputs * expert_weights.unsqueeze(-1)
        ).sum(dim=1)
        if expert_outputs.shape[1] > 1:
            normalized_experts = F.normalize(expert_outputs, dim=-1, eps=1e-6)
            similarity = torch.matmul(
                normalized_experts,
                normalized_experts.transpose(1, 2),
            ).square()
            off_diagonal = ~torch.eye(
                expert_outputs.shape[1],
                dtype=torch.bool,
                device=expert_outputs.device,
            )
            expert_similarity = similarity[:, off_diagonal].mean()
        else:
            expert_similarity = expert_outputs.new_zeros(())
        representation_residual = (
            self.shared_adapter(adapter_input) + expert_residual
        )
        representation = base_representation + representation_residual
        candidate = self._decode(representation, trajectory_baseline)
        raw_correction = candidate - base_trajectory
        bounded_correction = self.max_correction * torch.tanh(
            raw_correction / self.max_correction
        )
        local_multiplier = 0.5 + torch.sigmoid(
            self.local_gate(torch.cat([event_summary, condition], dim=-1))
        )
        correction_gate = (
            self.max_gate
            * torch.sigmoid(self.global_gate_logit)
            * local_multiplier
        )
        correction = correction_gate * bounded_correction
        trajectory = base_trajectory + correction

        if not self.state_bottleneck:
            shape_parameters = self.shape_head(representation)
            shape_mean, shape_log_variance = shape_parameters.chunk(2, dim=-1)
            shape_log_variance = shape_log_variance.clamp(-6.0, 3.0)
            life_parameters = self.life_head(representation)
            life_mean, life_log_variance = life_parameters.chunk(2, dim=-1)
            life_mean = life_mean.squeeze(-1)
            life_log_variance = life_log_variance.squeeze(-1).clamp(-6.0, 3.0)
            event_prediction = self.event_head(event_tokens).squeeze(-1)
        life_std = torch.exp(0.5 * life_log_variance).clamp_min(1e-4)
        quantile_z = life_mean.new_tensor(NORMAL_QUANTILES).unsqueeze(0)
        standardized_quantiles = (
            life_mean.unsqueeze(1)
            + life_std.unsqueeze(1) * quantile_z
        )
        eol_quantiles = torch.exp(
            standardized_quantiles * self.log_eol_std + self.log_eol_mean
        ).clamp(2.0, float(self.horizon))
        entropy = -(
            expert_weights.clamp_min(1e-8)
            * expert_weights.clamp_min(1e-8).log()
        ).sum(dim=-1)
        return ConservativeResidualOutput(
            trajectory=trajectory,
            base_trajectory=base_trajectory,
            correction=correction,
            representation=representation,
            base_representation=base_representation,
            event_prediction=event_prediction,
            event_attention=attention,
            shape_mean=shape_mean,
            shape_log_variance=shape_log_variance,
            life_mean=life_mean,
            life_log_variance=life_log_variance,
            eol_quantiles=eol_quantiles,
            expert_weights=expert_weights,
            expert_entropy=entropy,
            expert_similarity=expert_similarity,
            correction_gate=correction_gate.squeeze(-1),
            pretrained_shape=pretrained_shape,
            pretrained_life=pretrained_life,
            pretrained_events=pretrained_events,
        )

    def trainable_parameter_count(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

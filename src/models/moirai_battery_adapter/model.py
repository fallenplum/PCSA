from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.models.degradation_queryformer.model import (
    StagePyramidPool,
    TrajectoryHead,
    deterministic_linear_interpolate,
)


class MultiScaleDegradationState(nn.Module):
    """Build causal, mostly relative battery-state features."""

    def __init__(self, max_cycles: int = 100) -> None:
        super().__init__()
        self.max_cycles = max_cycles
        self.output_dim = 11

    @staticmethod
    def _lag_difference(
        values: torch.Tensor,
        lag: int,
    ) -> torch.Tensor:
        cycles = values.shape[1]
        index = torch.arange(cycles, device=values.device)
        previous_index = (index - lag).clamp_min(0)
        return values - values[:, previous_index]

    def forward(
        self,
        physical: torch.Tensor,
        cycle_mask: torch.Tensor,
    ) -> torch.Tensor:
        physical = physical.float().clamp(-5.0, 5.0)
        physical = physical.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        short = self._lag_difference(physical, lag=5).clamp(-5.0, 5.0)
        medium = self._lag_difference(physical, lag=25).clamp(-5.0, 5.0)
        first = physical[:, :1]
        long = (physical - first).clamp(-5.0, 5.0)
        rank = cycle_mask.cumsum(dim=1).to(physical)
        budget = cycle_mask.sum(dim=1, keepdim=True).clamp_min(1).to(physical)
        progress = (rank / budget).unsqueeze(-1)
        # Absolute CE/EE levels are omitted because they strongly identify sources.
        state = torch.cat(
            [
                physical[..., :1],
                short,
                medium,
                long,
                progress,
            ],
            dim=-1,
        )
        return state.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)


class PrefixDegradationPattern(nn.Module):
    """Summarize structural degradation patterns from the visible prefix."""

    def __init__(self) -> None:
        super().__init__()
        self.output_dim = 12

    @staticmethod
    def _masked_mean(
        values: torch.Tensor,
        mask: torch.Tensor,
        dim: int,
    ) -> torch.Tensor:
        weights = mask.to(values)
        return (values * weights).sum(dim=dim) / weights.sum(
            dim=dim
        ).clamp_min(1.0)

    def forward(
        self,
        physical: torch.Tensor,
        cycle_mask: torch.Tensor,
    ) -> torch.Tensor:
        values = physical.float().clamp(-5.0, 5.0)
        valid = cycle_mask.unsqueeze(-1)
        values = values.masked_fill(~valid, 0.0)
        count = cycle_mask.sum(dim=1, keepdim=True).clamp_min(1).to(values)
        rank = cycle_mask.cumsum(dim=1).to(values)
        time = (rank - 1.0) / (count - 1.0).clamp_min(1.0)
        time = time.unsqueeze(-1).masked_fill(~valid, 0.0)

        mean_x = self._masked_mean(values, valid, dim=1)
        mean_t = self._masked_mean(time, valid, dim=1)
        centered_x = (values - mean_x.unsqueeze(1)).masked_fill(~valid, 0.0)
        centered_t = (time - mean_t.unsqueeze(1)).masked_fill(~valid, 0.0)
        covariance = self._masked_mean(
            centered_x * centered_t,
            valid,
            dim=1,
        )
        time_variance = self._masked_mean(
            centered_t.square(),
            valid,
            dim=1,
        )
        value_variance = self._masked_mean(
            centered_x.square(),
            valid,
            dim=1,
        )
        slope = covariance / time_variance.clamp_min(1e-6)

        last_index = cycle_mask.sum(dim=1).clamp_min(1) - 1
        batch_index = torch.arange(len(values), device=values.device)
        endpoint_delta = values[batch_index, last_index] - values[:, 0]

        pair_mask = (cycle_mask[:, 1:] & cycle_mask[:, :-1]).unsqueeze(-1)
        differences = values[:, 1:] - values[:, :-1]
        difference_rms = torch.sqrt(
            self._masked_mean(
                differences.square(),
                pair_mask,
                dim=1,
            ).clamp_min(0.0)
        )
        recovery_fraction = self._masked_mean(
            (differences[..., :1] > 0.0).to(values),
            pair_mask,
            dim=1,
        )

        linearity = covariance.square() / (
            time_variance * value_variance
        ).clamp_min(1e-6)
        residual = centered_x[..., :1] - (
            slope[..., :1].unsqueeze(1) * centered_t
        )
        residual_pairs = residual[:, 1:] * residual[:, :-1]
        residual_energy = residual.square()
        residual_acf1 = self._masked_mean(
            residual_pairs,
            pair_mask,
            dim=1,
        ) / self._masked_mean(
            residual_energy,
            valid,
            dim=1,
        ).clamp_min(1e-6)

        enough_context = (cycle_mask.sum(dim=1) > 1).unsqueeze(-1)
        pattern = torch.cat(
            [
                slope,
                endpoint_delta,
                difference_rms,
                linearity[..., :1],
                residual_acf1,
                recovery_fraction,
            ],
            dim=-1,
        )
        return torch.where(
            enough_context,
            pattern,
            torch.zeros_like(pattern),
        ).clamp(-5.0, 5.0)


class DegradationPrototypeQuery(nn.Module):
    """Query visible cycle memory with ordered degradation prototypes."""

    def __init__(
        self,
        hidden_dim: int,
        pattern_dim: int,
        n_heads: int,
        dropout: float,
        prototype_count: int = 5,
    ) -> None:
        super().__init__()
        self.prototype_count = prototype_count
        self.prototypes = nn.Parameter(
            torch.zeros(1, prototype_count, hidden_dim)
        )
        self.pattern_condition = nn.Sequential(
            nn.LayerNorm(pattern_dim),
            nn.Linear(pattern_dim, hidden_dim * prototype_count),
        )
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.memory_norm = nn.LayerNorm(hidden_dim)
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim,
            n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.feedforward_norm = nn.LayerNorm(hidden_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )
        self.stage_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
        )
        self.residual_projection = nn.Sequential(
            nn.LayerNorm(hidden_dim * prototype_count),
            nn.Linear(hidden_dim * prototype_count, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.residual_gate = nn.Sequential(
            nn.LayerNorm(pattern_dim),
            nn.Linear(pattern_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        nn.init.normal_(self.prototypes, std=0.02)
        nn.init.zeros_(self.residual_projection[-1].weight)
        nn.init.zeros_(self.residual_projection[-1].bias)
        nn.init.zeros_(self.residual_gate[-2].weight)
        nn.init.constant_(self.residual_gate[-2].bias, -2.0)

    def forward(
        self,
        memory: torch.Tensor,
        memory_mask: torch.Tensor,
        pattern: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        batch = len(memory)
        conditioned = self.pattern_condition(pattern).reshape(
            batch,
            self.prototype_count,
            -1,
        )
        queries = self.prototypes.expand(batch, -1, -1)
        queries = queries + 0.1 * torch.tanh(conditioned)
        attended, attention = self.cross_attention(
            self.query_norm(queries),
            self.memory_norm(memory),
            self.memory_norm(memory),
            key_padding_mask=~memory_mask,
            need_weights=True,
            average_attn_weights=True,
        )
        prototypes = queries + attended
        prototypes = prototypes + self.feedforward(
            self.feedforward_norm(prototypes)
        )
        stage_prediction = self.stage_head(prototypes).squeeze(-1)
        residual = self.residual_projection(prototypes.flatten(1))
        gate = self.residual_gate(pattern)
        return residual, gate, stage_prediction, attention


class DegradationConditionedBlock(nn.Module):
    """Transformer block modulated by causal degradation-state features."""

    def __init__(
        self,
        hidden_dim: int,
        state_dim: int,
        n_heads: int,
        dropout: float,
        state_modulation_scope: str = "both",
    ) -> None:
        super().__init__()
        if state_modulation_scope not in {"none", "attention", "ffn", "both"}:
            raise ValueError(
                f"Unknown state_modulation_scope: {state_modulation_scope}"
            )
        self.state_modulation_scope = state_modulation_scope
        self.attention_norm = nn.LayerNorm(hidden_dim)
        self.attention = nn.MultiheadAttention(
            hidden_dim,
            n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.feedforward_norm = nn.LayerNorm(hidden_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )
        self.condition = nn.Sequential(
            nn.LayerNorm(state_dim),
            nn.Linear(state_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim * 4),
        )
        self.dropout = nn.Dropout(dropout)
        nn.init.zeros_(self.condition[-1].weight)
        nn.init.zeros_(self.condition[-1].bias)
        if state_modulation_scope == "none":
            for parameter in self.condition.parameters():
                parameter.requires_grad_(False)

    @staticmethod
    def _modulate(
        values: torch.Tensor,
        scale: torch.Tensor,
        shift: torch.Tensor,
    ) -> torch.Tensor:
        return values * (1.0 + 0.5 * torch.tanh(scale)) + shift

    def forward(
        self,
        tokens: torch.Tensor,
        state: torch.Tensor,
        cycle_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.state_modulation_scope == "none":
            attention_input = self.attention_norm(tokens)
        else:
            attention_scale, attention_shift, ffn_scale, ffn_shift = (
                self.condition(state).chunk(4, dim=-1)
            )
            attention_input = self.attention_norm(tokens)
            if self.state_modulation_scope in {"attention", "both"}:
                attention_input = self._modulate(
                    attention_input,
                    attention_scale,
                    attention_shift,
                )
        attended, _ = self.attention(
            attention_input,
            attention_input,
            attention_input,
            key_padding_mask=~cycle_mask,
            need_weights=False,
        )
        tokens = tokens + self.dropout(attended)
        ffn_input = self.feedforward_norm(tokens)
        if self.state_modulation_scope in {"ffn", "both"}:
            ffn_input = self._modulate(
                ffn_input,
                ffn_scale,
                ffn_shift,
            )
        tokens = tokens + self.feedforward(ffn_input)
        return tokens.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)


class ProtocolConditionedResponseFusion(nn.Module):
    """Inject TiRex response tokens after modulation by protocol tokens."""

    def __init__(
        self,
        moirai_dim: int,
        response_dim: int,
        protocol_dim: int,
        hidden_dim: int,
        n_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.moirai_projection = nn.Sequential(
            nn.LayerNorm(moirai_dim),
            nn.Linear(moirai_dim, hidden_dim),
        )
        self.response_projection = nn.Sequential(
            nn.LayerNorm(response_dim),
            nn.Linear(response_dim, hidden_dim),
        )
        self.protocol_projection = nn.Sequential(
            nn.LayerNorm(protocol_dim),
            nn.Linear(protocol_dim, hidden_dim),
            nn.GELU(),
        )
        self.protocol_modulation = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
        )
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim,
            n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.aligned_fusion = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3),
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.response_gate = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3),
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.output_projection = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        nn.init.zeros_(self.protocol_modulation[-1].weight)
        nn.init.zeros_(self.protocol_modulation[-1].bias)
        nn.init.zeros_(self.response_gate[-2].weight)
        nn.init.constant_(self.response_gate[-2].bias, -2.0)
        nn.init.zeros_(self.output_projection[-1].weight)
        nn.init.zeros_(self.output_projection[-1].bias)

    def forward(
        self,
        moirai_features: torch.Tensor,
        response_features: torch.Tensor,
        protocol_features: torch.Tensor,
        cycle_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        moirai = self.moirai_projection(moirai_features.float())
        response = self.response_projection(response_features.float())
        protocol = self.protocol_projection(protocol_features.float())
        scale, shift = self.protocol_modulation(protocol).chunk(2, dim=-1)
        conditioned_response = response * (
            1.0 + 0.5 * torch.tanh(scale)
        ) + 0.1 * shift
        conditioned_response = conditioned_response.masked_fill(
            ~cycle_mask.unsqueeze(-1),
            0.0,
        )
        attended, attention = self.cross_attention(
            moirai,
            conditioned_response,
            conditioned_response,
            key_padding_mask=~cycle_mask,
            need_weights=True,
            average_attn_weights=True,
        )
        aligned_inputs = torch.cat(
            [
                moirai,
                conditioned_response,
                conditioned_response - moirai,
            ],
            dim=-1,
        )
        aligned = self.aligned_fusion(aligned_inputs)
        gate = self.response_gate(
            torch.cat([moirai, conditioned_response, protocol], dim=-1)
        )
        residual = gate * self.output_projection(
            torch.cat([attended, aligned], dim=-1)
        )
        residual = residual.masked_fill(
            ~cycle_mask.unsqueeze(-1),
            0.0,
        )
        return residual, gate, attention


class FutureDegradationQueryDecoder(nn.Module):
    """Decode ordered future anchors by querying early degradation memory."""

    def __init__(
        self,
        hidden_dim: int,
        anchor_count: int,
        horizon: int,
        n_heads: int,
        dropout: float,
        layers: int,
        zero_init: bool,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.future_queries = nn.Parameter(
            torch.zeros(1, anchor_count, hidden_dim)
        )
        coordinates = torch.linspace(0.0, 1.0, anchor_count)
        coordinate_features = torch.stack(
            [
                coordinates,
                coordinates.square(),
                torch.sqrt(coordinates.clamp_min(1e-6)),
            ],
            dim=-1,
        )
        self.register_buffer(
            "coordinate_features",
            coordinate_features,
            persistent=False,
        )
        self.coordinate_projection = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.global_projection = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=layers,
        )
        self.output = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.normal_(self.future_queries, std=0.02)
        if zero_init:
            nn.init.zeros_(self.output[-1].weight)
            nn.init.zeros_(self.output[-1].bias)

    def forward(
        self,
        memory: torch.Tensor,
        memory_mask: torch.Tensor,
        global_representation: torch.Tensor,
    ) -> torch.Tensor:
        batch = len(memory)
        queries = self.future_queries.expand(batch, -1, -1)
        queries = queries + self.coordinate_projection(
            self.coordinate_features.to(queries)
        )
        queries = queries + self.global_projection(
            global_representation
        ).unsqueeze(1)
        decoded = self.decoder(
            tgt=queries,
            memory=memory,
            memory_key_padding_mask=~memory_mask,
        )
        anchors = self.output(decoded).squeeze(-1)
        return deterministic_linear_interpolate(
            anchors.unsqueeze(1), self.horizon
        ).squeeze(1)


class ShapeScaleTrajectoryDecoder(nn.Module):
    """Disentangle relative degradation shape from absolute lifetime scale."""

    def __init__(
        self,
        hidden_dim: int,
        anchor_count: int,
        horizon: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.shape_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, anchor_count),
        )
        self.life_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.register_buffer(
            "base_shape",
            torch.linspace(1.0, 0.0, anchor_count),
            persistent=False,
        )
        nn.init.zeros_(self.shape_head[-1].weight)
        nn.init.zeros_(self.shape_head[-1].bias)
        nn.init.zeros_(self.life_head[-1].weight)
        nn.init.constant_(self.life_head[-1].bias, -2.08)

    def forward(
        self,
        representation: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shape = self.base_shape.to(representation) + self.shape_head(
            representation
        )
        life = 100.0 + 4900.0 * torch.sigmoid(
            self.life_head(representation).squeeze(-1)
        )
        absolute_cycle = torch.arange(
            self.horizon,
            dtype=representation.dtype,
            device=representation.device,
        ).unsqueeze(0)
        relative_cycle = (absolute_cycle / life.unsqueeze(1)).clamp(0.0, 1.0)
        grid_x = relative_cycle * 2.0 - 1.0
        grid = torch.stack([grid_x, torch.zeros_like(grid_x)], dim=-1)
        sampled = F.grid_sample(
            shape[:, None, None, :],
            grid.unsqueeze(1),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return sampled[:, 0, 0], life


class DualCoordinateTrajectoryHead(nn.Module):
    """Blend absolute and current-state residual trajectory coordinates."""

    def __init__(
        self,
        hidden_dim: int,
        anchor_count: int,
        horizon: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.absolute_head = TrajectoryHead(
            hidden_dim=hidden_dim,
            pred_len=horizon,
            anchor_count=anchor_count,
            decoder="anchor",
            dropout=dropout,
            linear_initialization=False,
        )
        self.residual_head = TrajectoryHead(
            hidden_dim=hidden_dim,
            pred_len=horizon,
            anchor_count=anchor_count,
            decoder="anchor",
            dropout=dropout,
            linear_initialization=False,
        )
        self.gate_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, anchor_count),
        )
        nn.init.zeros_(self.residual_head.net[-1].weight)
        nn.init.zeros_(self.residual_head.net[-1].bias)
        nn.init.zeros_(self.gate_head[-1].weight)
        nn.init.zeros_(self.gate_head[-1].bias)

    def forward(
        self,
        representation: torch.Tensor,
        current_soh: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        absolute = self.absolute_head(representation)
        residual = self.residual_head(representation)
        residual = residual + current_soh.reshape(-1, 1)
        gate_anchors = torch.sigmoid(self.gate_head(representation))
        gate = deterministic_linear_interpolate(
            gate_anchors.unsqueeze(1), self.horizon
        ).squeeze(1)
        return (1.0 - gate) * absolute + gate * residual, gate


class MoiraiBatteryAdapter(nn.Module):
    """Fuse frozen Moirai cycle representations with battery physical tokens."""

    def __init__(
        self,
        moirai_dim: int,
        physical_dim: int,
        hidden_dim: int,
        horizon: int,
        anchor_count: int,
        pyramid_bins: tuple[int, ...],
        temporal_layers: int,
        n_heads: int,
        dropout: float,
        residual_zero_init: bool = False,
        adapter_variant: str = "legacy",
        trajectory_decoder: str = "anchor_mlp",
        trajectory_decoder_layers: int = 2,
        token_normalization: str = "none",
        descriptor_auxiliary: bool = False,
        response_dim: int = 0,
        protocol_dim: int = 0,
        pattern_mode: str = "on",
        state_modulation_scope: str = "both",
        use_state_summary: bool | None = None,
        state_feature_mask: tuple[bool, ...] | list[bool] | None = None,
        state_mode: str = "true",
        state_summary_mode: str | None = None,
        state_summary_slot: bool | None = None,
        stage_pooling: str = "pyramid",
        latent_delta_mode: str = "both",
        first_delta_mode: str = "true",
        previous_delta_mode: str = "true",
    ) -> None:
        super().__init__()
        if adapter_variant not in {
            "legacy",
            "feature_matched_generic",
            "stage_conditioned",
            "stage_conditioned_summary",
            "stage_conditioned_pattern",
            "stage_conditioned_prototype",
        }:
            raise ValueError(f"Unknown adapter variant: {adapter_variant}")
        self.adapter_variant = adapter_variant
        if pattern_mode not in {"on", "off"}:
            raise ValueError(f"Unknown pattern_mode: {pattern_mode}")
        if state_modulation_scope not in {"none", "attention", "ffn", "both"}:
            raise ValueError(
                f"Unknown state_modulation_scope: {state_modulation_scope}"
            )
        if use_state_summary is not None and not isinstance(use_state_summary, bool):
            raise ValueError("use_state_summary must be bool or None")
        if state_mode not in {"true", "off", "mean", "shuffled"}:
            raise ValueError(f"Unknown state_mode: {state_mode}")
        if state_summary_mode is not None and state_summary_mode not in {
            "true", "off", "mean", "shuffled"
        }:
            raise ValueError(f"Unknown state_summary_mode: {state_summary_mode}")
        if stage_pooling not in {"pyramid", "mean"}:
            raise ValueError(f"Unknown stage_pooling: {stage_pooling}")
        if latent_delta_mode not in {"absolute", "first", "previous", "both"}:
            raise ValueError(f"Unknown latent_delta_mode: {latent_delta_mode}")
        if first_delta_mode not in {
            "true",
            "train_mean",
            "zero",
            "global_mean",
            "time_permuted_mean",
            "aligned_frozen_mean",
        }:
            raise ValueError(f"Unknown first_delta_mode: {first_delta_mode}")
        if previous_delta_mode not in {
            "true",
            "train_mean",
            "zero",
            "global_mean",
            "time_permuted_mean",
            "aligned_frozen_mean",
        }:
            raise ValueError(
                f"Unknown previous_delta_mode: {previous_delta_mode}"
            )
        if state_feature_mask is None:
            state_feature_mask = (True,) * 11
        if len(state_feature_mask) != 11:
            raise ValueError("state_feature_mask must contain exactly 11 booleans")
        self.pattern_mode = pattern_mode
        self.state_modulation_scope = state_modulation_scope
        self.state_mode = state_mode
        self.stage_pooling = stage_pooling
        self.latent_delta_mode = latent_delta_mode
        self.first_delta_mode = first_delta_mode
        self.previous_delta_mode = previous_delta_mode
        self.first_delta_profile: torch.Tensor | None = None
        self.previous_delta_profile: torch.Tensor | None = None
        self.state_summary_mode = state_summary_mode or (
            "true" if use_state_summary is not False else "off"
        )
        self.state_profile: torch.Tensor | None = None
        self.register_buffer(
            "state_feature_mask",
            torch.tensor(state_feature_mask, dtype=torch.bool),
            # Keep historical Full checkpoints loadable without a new key.
            persistent=False,
        )
        if trajectory_decoder not in {
            "anchor_mlp",
            "future_query",
            "shape_scale",
            "dual_coordinate",
        }:
            raise ValueError(
                f"Unknown trajectory decoder: {trajectory_decoder}"
            )
        self.trajectory_decoder = trajectory_decoder
        self.functional_ablation = "none"
        if token_normalization not in {"none", "prefix_revin"}:
            raise ValueError(
                f"Unknown token normalization: {token_normalization}"
            )
        self.token_normalization = token_normalization
        self.descriptor_auxiliary = descriptor_auxiliary
        if (response_dim > 0) != (protocol_dim > 0):
            raise ValueError(
                "response_dim and protocol_dim must be enabled together"
            )
        self.protocol_response_fusion = (
            ProtocolConditionedResponseFusion(
                moirai_dim=moirai_dim,
                response_dim=response_dim,
                protocol_dim=protocol_dim,
                hidden_dim=hidden_dim,
                n_heads=n_heads,
                dropout=dropout,
            )
            if response_dim > 0
            else None
        )
        self.moirai_projection = nn.Sequential(
            nn.LayerNorm(moirai_dim),
            nn.Linear(moirai_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        generic_variants = {"legacy", "feature_matched_generic"}
        if adapter_variant in generic_variants:
            self.physical_projection: nn.Module | None = nn.Sequential(
                nn.LayerNorm(physical_dim),
                nn.Linear(physical_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.physical_gate: nn.Module | None = nn.Sequential(
                nn.LayerNorm(hidden_dim * 2),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Sigmoid(),
            )
        else:
            self.physical_projection = None
            self.physical_gate = None
        delta_width = {
            "absolute": 1,
            "first": 2,
            "previous": 2,
            "both": 3,
        }[latent_delta_mode]
        self.delta_projection = nn.Sequential(
            nn.LayerNorm(hidden_dim * delta_width),
            nn.Linear(hidden_dim * delta_width, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cycle_position = nn.Parameter(
            torch.zeros(1, 100, hidden_dim)
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder: nn.Module | None
        if adapter_variant in generic_variants:
            self.temporal_encoder = nn.TransformerEncoder(
                layer,
                num_layers=temporal_layers,
                enable_nested_tensor=False,
            )
        else:
            self.temporal_encoder = None
        self.degradation_state = MultiScaleDegradationState(max_cycles=100)
        self.degradation_pattern = PrefixDegradationPattern()
        self.use_pattern_summary = adapter_variant in {
            "feature_matched_generic",
            "stage_conditioned_pattern",
        }
        self.pattern_fusion_slot = self.use_pattern_summary and pattern_mode == "on"
        # Pattern-off is a clean 11D path.  A 23D state with twelve zeros
        # would change LayerNorm statistics and confound this ablation.
        self._conditioned_state_uses_pattern = (
            self.use_pattern_summary and pattern_mode == "on"
        )
        conditioned_state_dim = self.degradation_state.output_dim + (
            self.degradation_pattern.output_dim
            if self._conditioned_state_uses_pattern
            else 0
        )
        self._conditioned_state_dim = conditioned_state_dim
        self.conditioned_layers = nn.ModuleList(
            [
                DegradationConditionedBlock(
                    hidden_dim=hidden_dim,
                    state_dim=conditioned_state_dim,
                    n_heads=n_heads,
                    dropout=dropout,
                    state_modulation_scope=state_modulation_scope,
                )
                for _ in range(
                    temporal_layers
                    if adapter_variant.startswith("stage_conditioned")
                    else 0
                )
            ]
        )
        self.pyramid = StagePyramidPool(
            hidden_dim=hidden_dim,
            bins=pyramid_bins,
            n_heads=n_heads,
            dropout=dropout,
        )
        pooled_count = sum(pyramid_bins)
        default_use_state_summary = adapter_variant in {
            "feature_matched_generic",
            "stage_conditioned_summary",
            "stage_conditioned_pattern",
            "stage_conditioned_prototype",
        }
        self.use_state_summary = (
            default_use_state_summary
            if use_state_summary is None
            else use_state_summary
        )
        # Keep a fixed fusion slot for the stage-conditioned pattern skeleton
        # so summary-off remains a functional bypass rather than a width change.
        self.state_summary_slot = (
            self.use_state_summary
            or (
                adapter_variant == "stage_conditioned_pattern"
                and state_summary_slot is not False
            )
        ) if state_summary_slot is None else bool(state_summary_slot)
        self.state_summary_projection = (
            nn.Sequential(
                nn.LayerNorm(self.degradation_state.output_dim * 2),
                nn.Linear(
                    self.degradation_state.output_dim * 2,
                    hidden_dim,
                ),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            if self.state_summary_slot
            else None
        )
        self.pattern_summary_projection = (
            nn.Sequential(
                nn.LayerNorm(self.degradation_pattern.output_dim),
                nn.Linear(
                    self.degradation_pattern.output_dim,
                    hidden_dim,
                ),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            if self.use_pattern_summary
            else None
        )
        self.absolute_summary_projection = (
            nn.Sequential(
                nn.LayerNorm(hidden_dim * 2),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            if token_normalization == "prefix_revin"
            else None
        )
        self.prototype_query = (
            DegradationPrototypeQuery(
                hidden_dim=hidden_dim,
                pattern_dim=self.degradation_pattern.output_dim,
                n_heads=n_heads,
                dropout=dropout,
                prototype_count=5,
            )
            if adapter_variant == "stage_conditioned_prototype"
            else None
        )
        fusion_token_count = (
            pooled_count
            + 1
            + int(self.state_summary_slot)
            + int(self.pattern_fusion_slot)
            + int(self.absolute_summary_projection is not None)
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(hidden_dim * fusion_token_count),
            nn.Linear(
                hidden_dim * fusion_token_count,
                hidden_dim * 2,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        if trajectory_decoder == "anchor_mlp":
            self.head: nn.Module = TrajectoryHead(
                hidden_dim=hidden_dim,
                pred_len=horizon,
                anchor_count=anchor_count,
                decoder="anchor",
                dropout=dropout,
                linear_initialization=False,
            )
            if residual_zero_init:
                nn.init.zeros_(self.head.net[-1].weight)
                nn.init.zeros_(self.head.net[-1].bias)
        elif trajectory_decoder == "future_query":
            self.head = FutureDegradationQueryDecoder(
                hidden_dim=hidden_dim,
                anchor_count=anchor_count,
                horizon=horizon,
                n_heads=n_heads,
                dropout=dropout,
                layers=trajectory_decoder_layers,
                zero_init=residual_zero_init,
            )
        elif trajectory_decoder == "shape_scale":
            self.head = ShapeScaleTrajectoryDecoder(
                hidden_dim=hidden_dim,
                anchor_count=anchor_count,
                horizon=horizon,
                dropout=dropout,
            )
        else:
            self.head = DualCoordinateTrajectoryHead(
                hidden_dim=hidden_dim,
                anchor_count=anchor_count,
                horizon=horizon,
                dropout=dropout,
            )
        self.descriptor_head = (
            nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 4),
            )
            if descriptor_auxiliary
            else None
        )
        self.last_physical_gate: torch.Tensor | None = None
        self.last_cycle_attention: torch.Tensor | None = None
        self.last_life_prediction: torch.Tensor | None = None
        self.last_descriptor_prediction: torch.Tensor | None = None
        self.last_coordinate_gate: torch.Tensor | None = None
        self.last_pattern_summary: torch.Tensor | None = None
        self.last_prototype_gate: torch.Tensor | None = None
        self.last_prototype_prediction: torch.Tensor | None = None
        self.last_prototype_attention: torch.Tensor | None = None
        self.last_protocol_response_gate: torch.Tensor | None = None
        self.last_protocol_response_attention: torch.Tensor | None = None
        self.last_protocol_response_residual: torch.Tensor | None = None
        self.last_representation: torch.Tensor | None = None
        self.last_cycle_tokens: torch.Tensor | None = None
        self.last_stage_tokens: torch.Tensor | None = None
        nn.init.normal_(self.cycle_position, std=0.02)
        if (
            (not self.use_state_summary or self.state_summary_mode == "off")
            and self.state_summary_projection is not None
        ):
            for parameter in self.state_summary_projection.parameters():
                parameter.requires_grad_(False)
        if self.pattern_mode == "off" and self.pattern_summary_projection is not None:
            for parameter in self.pattern_summary_projection.parameters():
                parameter.requires_grad_(False)

    def configure_functional_ablation(self, mode: str) -> None:
        """Configure an explicit mechanism-removal ablation.

        The modules are retained in the state dict so clean Full-PCSA
        checkpoints remain structurally compatible. Removed branches are both
        bypassed in ``forward`` and frozen, so they neither carry information
        nor receive optimization updates.
        """
        allowed = {
            "none",
            "no_pattern",
            "no_stage",
            "absolute_only",
            "relative_only",
            "no_anchor",
        }
        if mode not in allowed:
            raise ValueError(f"Unknown functional ablation: {mode}")
        if mode != "none" and (
            self.adapter_variant != "stage_conditioned_pattern"
            or self.trajectory_decoder != "dual_coordinate"
        ):
            raise ValueError(
                "Functional ablations require stage_conditioned_pattern "
                "with the dual_coordinate decoder"
            )
        self.functional_ablation = mode
        if mode == "no_pattern":
            self.pattern_mode = "off"
            if self.pattern_summary_projection is not None:
                for parameter in self.pattern_summary_projection.parameters():
                    parameter.requires_grad_(False)
        elif mode == "no_stage":
            for module in (self.conditioned_layers, self.pyramid):
                for parameter in module.parameters():
                    parameter.requires_grad_(False)
        elif mode == "absolute_only":
            assert isinstance(self.head, DualCoordinateTrajectoryHead)
            for module in (self.head.residual_head, self.head.gate_head):
                for parameter in module.parameters():
                    parameter.requires_grad_(False)
        elif mode == "relative_only":
            assert isinstance(self.head, DualCoordinateTrajectoryHead)
            for module in (self.head.absolute_head, self.head.gate_head):
                for parameter in module.parameters():
                    parameter.requires_grad_(False)

    def set_state_profile(self, profile: torch.Tensor) -> None:
        """Attach a source-train-only [context, cycle, 11] mean profile."""
        if profile.ndim != 3 or profile.shape[0] != profile.shape[1]:
            raise ValueError("state profile must have shape [cycles, cycles, 11]")
        if profile.shape[-1] != self.degradation_state.output_dim:
            raise ValueError("state profile must contain 11 state features")
        self.state_profile = profile.detach().clone()

    def set_latent_delta_profiles(
        self,
        first_profile: torch.Tensor | None,
        previous_profile: torch.Tensor | None,
    ) -> None:
        """Attach source-train-only [context, cycle, hidden] delta profiles.

        The profiles are controls for the matched-information R5 audit. They
        are detached from the graph and therefore provide no gradient path.
        Both profiles must keep the same [K, T, hidden] shape; the projection
        input width remains the configured 384 for ``latent_delta_mode=both``.
        """
        profiles = [profile for profile in (first_profile, previous_profile) if profile is not None]
        if not profiles:
            self.first_delta_profile = None
            self.previous_delta_profile = None
            return
        reference = profiles[0]
        if reference.ndim != 3 or reference.shape[0] != reference.shape[1]:
            raise ValueError(
                "latent delta profiles must have shape [context, cycle, hidden]"
            )
        if reference.shape[-1] != self.delta_projection[0].normalized_shape[0] // 3:
            raise ValueError("latent delta profile width must equal hidden_dim")
        for profile in profiles[1:]:
            if profile.shape != reference.shape:
                raise ValueError("latent delta profiles must have identical shapes")
        profile_device = next(self.parameters()).device
        self.first_delta_profile = (
            first_profile.detach().to(profile_device).clone()
            if first_profile is not None
            else None
        )
        self.previous_delta_profile = (
            previous_profile.detach().to(profile_device).clone()
            if previous_profile is not None
            else None
        )

    def _latent_delta_profile_for_prefix(
        self,
        cycle_mask: torch.Tensor,
        profile: torch.Tensor,
    ) -> torch.Tensor:
        context = cycle_mask.sum(dim=1).clamp_min(1).long() - 1
        if profile.shape[1] != cycle_mask.shape[1]:
            raise ValueError("latent delta profile cycle width does not match input")
        return profile.to(dtype=torch.float32)[context].masked_fill(
            ~cycle_mask.unsqueeze(-1), 0.0
        )

    def _profile_for_prefix(self, cycle_mask: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        if self.state_profile is None:
            raise ValueError("mean state mode requires set_state_profile")
        context = cycle_mask.sum(dim=1).clamp_min(1).long() - 1
        if state.shape[1] != self.state_profile.shape[1]:
            raise ValueError("state profile cycle width does not match input")
        return self.state_profile.to(state)[context].masked_fill(
            ~cycle_mask.unsqueeze(-1), 0.0
        )

    def forward(
        self,
        moirai_features: torch.Tensor,
        physical_features: torch.Tensor,
        cycle_mask: torch.Tensor,
        trajectory_baseline: torch.Tensor | None = None,
        response_features: torch.Tensor | None = None,
        protocol_features: torch.Tensor | None = None,
        pattern_override: torch.Tensor | None = None,
        state_override: torch.Tensor | None = None,
        summary_state_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cycle_mask = cycle_mask.bool()
        absolute_moirai = self.moirai_projection(moirai_features.float())
        absolute_summary: torch.Tensor | None = None
        if self.token_normalization == "prefix_revin":
            token_float = cycle_mask.unsqueeze(-1).to(absolute_moirai)
            count = token_float.sum(dim=1, keepdim=True).clamp_min(1.0)
            prefix_mean = (
                absolute_moirai * token_float
            ).sum(dim=1, keepdim=True) / count
            prefix_variance = (
                (absolute_moirai - prefix_mean).square() * token_float
            ).sum(dim=1, keepdim=True) / count
            normalized_moirai = (
                absolute_moirai - prefix_mean
            ) / torch.sqrt(prefix_variance + 1e-4)
            enough_context = (cycle_mask.sum(dim=1) > 1)[:, None, None]
            moirai = torch.where(
                enough_context,
                normalized_moirai,
                absolute_moirai,
            )
            assert self.absolute_summary_projection is not None
            absolute_summary = self.absolute_summary_projection(
                torch.cat(
                    [
                        absolute_moirai[:, 0],
                        prefix_mean.squeeze(1),
                    ],
                    dim=-1,
                )
            )
        else:
            moirai = absolute_moirai
        masked_physical = physical_features.float().masked_fill(
            ~cycle_mask.unsqueeze(-1),
            0.0,
        )
        state: torch.Tensor | None = None
        pattern_summary: torch.Tensor | None = None
        if self.adapter_variant in {"legacy", "feature_matched_generic"}:
            assert self.physical_projection is not None
            assert self.physical_gate is not None
            physical = self.physical_projection(masked_physical)
            gate = self.physical_gate(torch.cat([moirai, physical], dim=-1))
            cycle_tokens = moirai + gate * physical
        else:
            gate = torch.zeros_like(moirai)
            cycle_tokens = moirai
        self.last_protocol_response_gate = None
        self.last_protocol_response_attention = None
        self.last_protocol_response_residual = None
        if self.protocol_response_fusion is not None:
            if response_features is None or protocol_features is None:
                raise ValueError(
                    "Protocol-response fusion requires both feature tensors"
                )
            auxiliary, response_gate, response_attention = (
                self.protocol_response_fusion(
                    moirai_features,
                    response_features,
                    protocol_features,
                    cycle_mask,
                )
            )
            cycle_tokens = cycle_tokens + auxiliary
            self.last_protocol_response_gate = response_gate.detach()
            self.last_protocol_response_attention = (
                response_attention.detach()
            )
            self.last_protocol_response_residual = auxiliary
        cycle_tokens = cycle_tokens.masked_fill(
            ~cycle_mask.unsqueeze(-1),
            0.0,
        )
        first = cycle_tokens[:, :1].expand_as(cycle_tokens)
        previous = torch.cat(
            [cycle_tokens[:, :1], cycle_tokens[:, :-1]],
            dim=1,
        )
        delta_parts = [cycle_tokens]
        if self.latent_delta_mode in {"first", "both"}:
            first_delta = cycle_tokens - first
            if self.first_delta_mode != "true":
                if self.first_delta_profile is None:
                    raise ValueError(
                        "non-true first_delta_mode requires a source-train profile"
                    )
                first_delta = self._latent_delta_profile_for_prefix(
                    cycle_mask,
                    self.first_delta_profile,
                ).to(cycle_tokens)
            delta_parts.append(first_delta)
        if self.latent_delta_mode in {"previous", "both"}:
            previous_delta = cycle_tokens - previous
            if self.previous_delta_mode != "true":
                if self.previous_delta_profile is None:
                    raise ValueError(
                        "previous_delta_mode=train_mean requires a source-train profile"
                    )
                previous_delta = self._latent_delta_profile_for_prefix(
                    cycle_mask,
                    self.previous_delta_profile,
                ).to(cycle_tokens)
            delta_parts.append(previous_delta)
        tokens = self.delta_projection(torch.cat(delta_parts, dim=-1))
        tokens = tokens + self.cycle_position[:, : tokens.shape[1]]
        tokens = tokens.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        if self.adapter_variant in {"legacy", "feature_matched_generic"}:
            assert self.temporal_encoder is not None
            tokens = self.temporal_encoder(
                tokens,
                src_key_padding_mask=~cycle_mask,
            )
        if self.adapter_variant != "legacy":
            state = self.degradation_state(masked_physical, cycle_mask)
            state = state * self.state_feature_mask.to(state).view(1, 1, -1)
            true_state = state
            if state_override is not None:
                if state_override.shape != state.shape:
                    raise ValueError(
                        "state_override must match the computed visible state shape"
                    )
                state = state_override.to(state)
            elif self.state_mode == "mean":
                state = self._profile_for_prefix(cycle_mask, state)
            elif self.state_mode == "off":
                state = torch.zeros_like(state)
            elif self.state_mode == "shuffled":
                # Batch order is deterministic for validation/test; training
                # remains a split-local derangement without label access.
                state = torch.roll(state, shifts=1, dims=0)
            elif self.state_mode not in {"true"}:
                raise ValueError(
                    f"state_mode={self.state_mode} requires state_override"
                )
            conditioned_state = state
            if (
                (self.use_pattern_summary or self.prototype_query is not None)
                and self.pattern_mode == "on"
            ):
                pattern_summary = self.degradation_pattern(
                    masked_physical,
                    cycle_mask,
                )
                if pattern_override is not None:
                    if pattern_override.shape != pattern_summary.shape:
                        raise ValueError(
                            "pattern_override must match the computed visible "
                            "pattern shape"
                        )
                    pattern_summary = pattern_override.to(pattern_summary)
                if self.functional_ablation == "no_pattern":
                    pattern_summary = torch.zeros_like(pattern_summary)
            if self._conditioned_state_uses_pattern:
                pattern_for_condition = (
                    pattern_summary
                    if pattern_summary is not None
                    else torch.zeros(
                        state.shape[0],
                        self.degradation_pattern.output_dim,
                        device=state.device,
                        dtype=state.dtype,
                    )
                )
                conditioned_state = torch.cat(
                    [
                        state,
                        pattern_for_condition.unsqueeze(1).expand(
                            -1,
                            state.shape[1],
                            -1,
                        ),
                    ],
                    dim=-1,
                )
            elif self._conditioned_state_dim != state.shape[-1]:
                raise RuntimeError(
                    "conditioned state width does not match the configured LayerNorm path"
                )
            if self.functional_ablation != "no_stage":
                for layer_block in self.conditioned_layers:
                    tokens = layer_block(
                        tokens,
                        conditioned_state,
                        cycle_mask,
                    )
        tokens = tokens.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        if self.stage_pooling == "mean" or self.functional_ablation == "no_stage":
            denominator = cycle_mask.sum(dim=1, keepdim=True).clamp_min(1)
            identical_stage = tokens.sum(dim=1) / denominator.to(tokens)
            stages = identical_stage.unsqueeze(1).expand(
                -1, self.pyramid.total_tokens, -1
            )
            uniform_attention = cycle_mask.to(tokens) / denominator.to(tokens)
            attention = uniform_attention.unsqueeze(1).expand(
                -1, self.pyramid.total_tokens, -1
            )
        else:
            stages, attention = self.pyramid(tokens, cycle_mask)
        mean_token = tokens.sum(dim=1) / cycle_mask.sum(
            dim=1,
            keepdim=True,
        ).clamp_min(1).to(tokens)
        if self.state_summary_slot:
            if self.use_state_summary and self.state_summary_mode != "off":
                assert state is not None
                assert self.state_summary_projection is not None
                summary_state = true_state
                if summary_state_override is not None:
                    summary_state = summary_state_override.to(state)
                elif self.state_summary_mode == "mean":
                    # The summary control is independent of the modulation
                    # control.  In particular, NoMod_M-Sum deliberately sets
                    # state_mode="off" while retaining a source-train mean
                    # summary.  Looking up the profile from ``state`` here
                    # would silently turn that matched control into an all
                    # zero summary.  Use the unmodified observable state as
                    # the shape/device reference instead.
                    summary_state = self._profile_for_prefix(
                        cycle_mask,
                        true_state,
                    )
                elif self.state_summary_mode == "shuffled":
                    summary_state = torch.roll(true_state, shifts=1, dims=0)
                if summary_state.shape != state.shape:
                    raise ValueError(
                        "summary_state_override must match the computed visible state shape"
                    )
                state_summary = self._summarize_state(summary_state, cycle_mask)
            else:
                state_summary = torch.zeros_like(mean_token)
        else:
            state_summary = None
        if self.pattern_fusion_slot:
            if self.pattern_mode == "off" or pattern_summary is None:
                pattern_token = torch.zeros_like(mean_token)
            else:
                assert self.pattern_summary_projection is not None
                pattern_token = self.pattern_summary_projection(pattern_summary)
        else:
            pattern_token = None
        representation = self.fusion(
            torch.cat(
                [
                    stages.flatten(1),
                    mean_token,
                    *([state_summary] if state_summary is not None else []),
                    *([pattern_token] if pattern_token is not None else []),
                    *(
                        [absolute_summary]
                        if absolute_summary is not None
                        else []
                    ),
                ],
                dim=-1,
            )
        )
        self.last_prototype_gate = None
        self.last_prototype_prediction = None
        self.last_prototype_attention = None
        if self.prototype_query is not None:
            if pattern_summary is None:
                raise RuntimeError(
                    "Prototype query requires a visible-prefix pattern"
                )
            prototype_memory = torch.cat([tokens, stages], dim=1)
            prototype_memory_mask = torch.cat(
                [
                    cycle_mask,
                    torch.ones(
                        stages.shape[:2],
                        dtype=torch.bool,
                        device=stages.device,
                    ),
                ],
                dim=1,
            )
            (
                prototype_residual,
                prototype_gate,
                prototype_prediction,
                prototype_attention,
            ) = self.prototype_query(
                prototype_memory,
                prototype_memory_mask,
                pattern_summary,
            )
            representation = (
                representation + prototype_gate * prototype_residual
            )
            self.last_prototype_gate = prototype_gate
            self.last_prototype_prediction = prototype_prediction
            self.last_prototype_attention = prototype_attention.detach()
        self.last_representation = representation
        self.last_cycle_tokens = tokens
        self.last_stage_tokens = stages
        self.last_physical_gate = gate.detach()
        self.last_cycle_attention = attention.detach()
        self.last_life_prediction = None
        self.last_coordinate_gate = None
        if pattern_summary is not None:
            self.last_pattern_summary = pattern_summary.detach()
        elif self.functional_ablation == "no_pattern" and self.use_pattern_summary:
            # Preserve the historical diagnostic contract while the actual
            # pattern paths remain bypassed and frozen.
            self.last_pattern_summary = torch.zeros(
                len(tokens),
                self.degradation_pattern.output_dim,
                device=tokens.device,
                dtype=tokens.dtype,
            )
        else:
            self.last_pattern_summary = None
        self.last_descriptor_prediction = (
            self.descriptor_head(representation)
            if self.descriptor_head is not None
            else None
        )
        if self.trajectory_decoder == "anchor_mlp":
            trajectory = self.head(representation)
        elif self.trajectory_decoder == "future_query":
            memory_parts = [tokens, stages]
            memory_masks = [
                cycle_mask,
                torch.ones(
                    stages.shape[:2],
                    dtype=torch.bool,
                    device=stages.device,
                ),
            ]
            if state_summary is not None:
                memory_parts.append(state_summary.unsqueeze(1))
                memory_masks.append(
                    torch.ones(
                        (len(tokens), 1),
                        dtype=torch.bool,
                        device=tokens.device,
                    )
                )
            trajectory = self.head(
                torch.cat(memory_parts, dim=1),
                torch.cat(memory_masks, dim=1),
                representation,
            )
        elif self.trajectory_decoder == "shape_scale":
            trajectory, self.last_life_prediction = self.head(representation)
        else:
            if (
                trajectory_baseline is None
                and self.functional_ablation != "no_anchor"
            ):
                raise ValueError(
                    "dual_coordinate decoder requires current SOH baseline"
                )
            assert isinstance(self.head, DualCoordinateTrajectoryHead)
            if self.functional_ablation == "absolute_only":
                trajectory = self.head.absolute_head(representation)
                self.last_coordinate_gate = torch.zeros_like(trajectory)
            elif self.functional_ablation == "relative_only":
                assert trajectory_baseline is not None
                trajectory = self.head.residual_head(representation)
                trajectory = trajectory + trajectory_baseline.reshape(-1, 1)
                self.last_coordinate_gate = torch.ones_like(trajectory)
            else:
                decoder_baseline = (
                    torch.zeros(
                        len(representation),
                        dtype=representation.dtype,
                        device=representation.device,
                    )
                    if self.functional_ablation == "no_anchor"
                    else trajectory_baseline
                )
                assert decoder_baseline is not None
                trajectory, self.last_coordinate_gate = self.head(
                    representation,
                    decoder_baseline,
                )
        if (
            trajectory_baseline is not None
            and self.trajectory_decoder != "dual_coordinate"
        ):
            trajectory = trajectory + trajectory_baseline.reshape(-1, 1)
        return trajectory

    def _summarize_state(
        self,
        state: torch.Tensor | None,
        cycle_mask: torch.Tensor,
    ) -> torch.Tensor:
        if state is None or self.state_summary_projection is None:
            raise RuntimeError("State summary requested without state features")
        mean = state.sum(dim=1) / cycle_mask.sum(
            dim=1,
            keepdim=True,
        ).clamp_min(1).to(state)
        last_index = cycle_mask.sum(dim=1).clamp_min(1) - 1
        last = state[
            torch.arange(len(state), device=state.device),
            last_index,
        ]
        return self.state_summary_projection(torch.cat([mean, last], dim=-1))


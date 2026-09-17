from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import nn
from uni2ts.common.torch_util import packed_causal_attention_mask
from uni2ts.model.moirai_moe import MoiraiMoEModule


@dataclass
class HierarchicalDegradationOutput:
    trajectory: torch.Tensor
    eol: torch.Tensor
    representation: torch.Tensor
    cycle_tokens: torch.Tensor
    coordinate_weights: torch.Tensor
    structured_trajectory: torch.Tensor


class MoiraiChannelCycleEncoder(nn.Module):
    """Encode every raw channel before fusing a cycle representation."""

    def __init__(self, module: MoiraiMoEModule, patch_size: int = 16) -> None:
        super().__init__()
        self.module = module
        self.patch_size = int(patch_size)
        self.statistics_projection = nn.Sequential(
            nn.LayerNorm(6),
            nn.Linear(6, int(module.d_model)),
            nn.GELU(),
            nn.Linear(int(module.d_model), int(module.d_model)),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.ndim != 3:
            raise ValueError("values must have shape [batch, points, channels]")
        batch, points, channels = values.shape
        differences = values[:, 1:] - values[:, :-1]
        statistics = torch.stack(
            [
                values.mean(dim=1),
                values.std(dim=1, unbiased=False),
                values.amin(dim=1),
                values.amax(dim=1),
                values[:, -1] - values[:, 0],
                differences.square().mean(dim=1).sqrt(),
            ],
            dim=-1,
        ).clamp(-8.0, 8.0)
        pad = (-points) % self.patch_size
        if pad:
            values = F.pad(values, (0, 0, 0, pad), value=0.0)
        padded_points = values.shape[1]
        token_steps = padded_points // self.patch_size
        target = rearrange(
            values,
            "b (seq p) c -> b (c seq) p",
            p=self.patch_size,
        )
        observed = torch.ones_like(target, dtype=torch.bool)
        if pad:
            valid = torch.ones(
                (batch, padded_points, channels),
                dtype=torch.bool,
                device=values.device,
            )
            valid[:, -pad:] = False
            observed = rearrange(
                valid,
                "b (seq p) c -> b (c seq) p",
                p=self.patch_size,
            )
        sample_id = repeat(
            torch.ones(
                (batch, token_steps),
                dtype=torch.long,
                device=values.device,
            ),
            "b seq -> b (c seq)",
            c=channels,
        )
        time_id = repeat(
            torch.arange(token_steps, device=values.device),
            "seq -> b c seq",
            b=batch,
            c=channels,
        ).reshape(batch, channels * token_steps)
        variate_id = repeat(
            torch.arange(channels, device=values.device),
            "c -> b c seq",
            b=batch,
            seq=token_steps,
        ).reshape(batch, channels * token_steps)
        patch_size = torch.full_like(sample_id, self.patch_size)
        loc, scale = self.module.scaler(
            target,
            observed,
            sample_id,
            variate_id,
        )
        scaled = (target - loc) / scale
        representation = F.silu(self.module.in_proj(scaled, patch_size))
        representation = self.module.feat_proj(representation, patch_size)
        representation = representation + self.module.res_proj(
            scaled,
            patch_size,
        )
        encoded = self.module.encoder(
            representation,
            packed_causal_attention_mask(sample_id, time_id),
            time_id=time_id,
            var_id=variate_id,
        )
        encoded = encoded.reshape(batch, channels, token_steps, -1)
        token_valid = observed.any(dim=-1).reshape(
            batch,
            channels,
            token_steps,
        )
        weights = token_valid.to(encoded).unsqueeze(-1)
        encoded = (encoded * weights).sum(dim=2) / weights.sum(
            dim=2
        ).clamp_min(1.0)
        return encoded + self.statistics_projection(statistics.float()).to(encoded)


class CausalPhysicalPattern(nn.Module):
    """Summarize visible SOH/CE/EE levels and rates without identity labels."""

    def __init__(self, physical_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.physical_dim = int(physical_dim)
        self.projection = nn.Sequential(
            nn.LayerNorm(physical_dim * 3),
            nn.Linear(physical_dim * 3, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.multiscale_projection = nn.Sequential(
            nn.LayerNorm(physical_dim * 4),
            nn.Linear(physical_dim * 4, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        nn.init.zeros_(self.multiscale_projection[-1].weight)
        nn.init.zeros_(self.multiscale_projection[-1].bias)

    @staticmethod
    def _window_slope(
        physical: torch.Tensor,
        positions: torch.Tensor,
        mask: torch.Tensor,
        window: int,
    ) -> torch.Tensor:
        selected = physical.shape[1]
        counts = mask.sum(dim=1)
        start = (counts - window).clamp_min(0).unsqueeze(1)
        indices = torch.arange(selected, device=physical.device).unsqueeze(0)
        window_mask = mask & (indices >= start)
        weights = window_mask.unsqueeze(-1).to(physical)
        count = weights.sum(dim=1).clamp_min(1.0)
        mean_x = (physical * weights).sum(dim=1) / count
        mean_t = (
            positions * window_mask.to(positions)
        ).sum(dim=1, keepdim=True) / window_mask.sum(
            dim=1, keepdim=True
        ).clamp_min(1)
        centered_t = (positions - mean_t).unsqueeze(-1)
        variance_t = (centered_t.square() * weights).sum(dim=1).clamp_min(1e-5)
        slope = (
            centered_t * (physical - mean_x.unsqueeze(1)) * weights
        ).sum(dim=1) / variance_t
        enough = (window_mask.sum(dim=1) > 1).unsqueeze(-1)
        return torch.where(enough, slope, torch.zeros_like(slope))

    def forward(
        self,
        physical: torch.Tensor,
        positions: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        valid = mask.unsqueeze(-1)
        weights = valid.to(physical)
        count = weights.sum(dim=1).clamp_min(1.0)
        mean_x = (physical * weights).sum(dim=1) / count
        mean_t = (positions * mask.to(positions)).sum(dim=1, keepdim=True)
        mean_t = mean_t / mask.sum(dim=1, keepdim=True).clamp_min(1)
        centered_t = (positions - mean_t).unsqueeze(-1)
        centered_x = physical - mean_x.unsqueeze(1)
        variance_t = (
            centered_t.square() * weights
        ).sum(dim=1).clamp_min(1e-5)
        slope = (centered_t * centered_x * weights).sum(dim=1) / variance_t

        last_index = mask.long().sum(dim=1).clamp_min(1) - 1
        batch_index = torch.arange(len(mask), device=mask.device)
        endpoint = physical[batch_index, last_index] - physical[:, 0]
        pair_mask = mask[:, 1:] & mask[:, :-1]
        delta = physical[:, 1:] - physical[:, :-1]
        delta_weight = pair_mask.unsqueeze(-1).to(delta)
        rms = torch.sqrt(
            (delta.square() * delta_weight).sum(dim=1)
            / delta_weight.sum(dim=1).clamp_min(1.0)
        )
        pattern = torch.cat([slope, endpoint, rms], dim=-1).clamp(-8.0, 8.0)
        enough = (mask.sum(dim=1) > 1).unsqueeze(-1)
        pattern = torch.where(enough, pattern, torch.zeros_like(pattern))
        short_slope = self._window_slope(physical, positions, mask, window=5)
        medium_slope = self._window_slope(physical, positions, mask, window=25)
        multiscale = torch.cat(
            [
                short_slope,
                medium_slope,
                short_slope - slope,
                medium_slope - slope,
            ],
            dim=-1,
        ).clamp(-8.0, 8.0)
        return self.projection(pattern) + self.multiscale_projection(multiscale)


class StructuredDualCoordinateDecoder(nn.Module):
    """Fuse absolute, current-state residual, and knee-aware coordinates."""

    def __init__(
        self,
        hidden_dim: int,
        anchor_count: int = 128,
        horizon: int = 5000,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.anchor_count = int(anchor_count)
        self.horizon = int(horizon)
        self.absolute_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, anchor_count),
        )
        self.residual_head = nn.Sequential(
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
        self.shape_parameter_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 6),
        )
        self.global_coordinate_logits = nn.Parameter(
            torch.tensor([0.0, 0.0, -0.7])
        )
        self.coordinate_offset = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 3),
        )
        coordinates = torch.linspace(0.0, float(horizon - 1), anchor_count)
        self.register_buffer("anchor_cycles", coordinates, persistent=False)
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)
        nn.init.zeros_(self.coordinate_offset[-1].weight)
        nn.init.zeros_(self.coordinate_offset[-1].bias)
        nn.init.zeros_(self.life_head[-1].weight)
        nn.init.constant_(self.life_head[-1].bias, -1.5)
        nn.init.zeros_(self.shape_parameter_head[-1].weight)
        with torch.no_grad():
            self.shape_parameter_head[-1].bias.copy_(
                torch.tensor([0.0, -1.5, 0.0, -2.0, 0.4, -1.0])
            )

    def forward(
        self,
        representation: torch.Tensor,
        current_soh: torch.Tensor,
        context_cycles: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        absolute = self.absolute_head(representation)
        residual = current_soh.unsqueeze(1) + self.residual_head(representation)
        eol = 100.0 + 4900.0 * torch.sigmoid(
            self.life_head(representation).squeeze(-1)
        )
        raw = self.shape_parameter_head(representation)
        linear = F.softplus(raw[:, 0]).unsqueeze(1)
        knee_amplitude = F.softplus(raw[:, 1]).unsqueeze(1)
        knee_location = (0.35 + 0.45 * torch.sigmoid(raw[:, 2])).unsqueeze(1)
        recovery_amplitude = (0.15 * torch.tanh(raw[:, 3])).unsqueeze(1)
        recovery_location = (0.15 + 0.70 * torch.sigmoid(raw[:, 4])).unsqueeze(1)
        recovery_width = (0.03 + 0.17 * torch.sigmoid(raw[:, 5])).unsqueeze(1)

        cycles = self.anchor_cycles.to(representation).unsqueeze(0)
        remaining = (eol - context_cycles.float()).clamp_min(20.0).unsqueeze(1)
        relative = ((cycles - context_cycles.float().unsqueeze(1)) / remaining).clamp(
            min=0.0,
            max=1.5,
        )
        knee_temperature = 0.08
        knee = F.softplus(
            (relative - knee_location) / knee_temperature
        ) * knee_temperature
        recovery = torch.exp(
            -0.5 * ((relative - recovery_location) / recovery_width).square()
        )
        structured = (
            current_soh.unsqueeze(1)
            - linear * relative
            - knee_amplitude * knee
            + recovery_amplitude * recovery
        )
        offsets = 0.5 * torch.tanh(self.coordinate_offset(representation))
        weights = torch.softmax(
            self.global_coordinate_logits.unsqueeze(0) + offsets,
            dim=-1,
        )
        anchors = (
            weights[:, 0:1] * absolute
            + weights[:, 1:2] * residual
            + weights[:, 2:3] * structured
        )
        trajectory = F.interpolate(
            anchors.unsqueeze(1),
            size=self.horizon,
            mode="linear",
            align_corners=True,
        ).squeeze(1)
        structured_full = F.interpolate(
            structured.unsqueeze(1),
            size=self.horizon,
            mode="linear",
            align_corners=True,
        ).squeeze(1)
        return trajectory, eol, weights, structured_full


class HierarchicalDegradationHead(nn.Module):
    """Fuse channel, cycle, degradation-rate, and physical-state levels."""

    def __init__(
        self,
        channel_dim: int,
        physical_dim: int = 3,
        hidden_dim: int = 160,
        n_heads: int = 4,
        temporal_layers: int = 2,
        anchor_count: int = 128,
        horizon: int = 5000,
        dropout: float = 0.15,
        channel_count: int = 4,
    ) -> None:
        super().__init__()
        self.channel_count = int(channel_count)
        self.channel_projection = nn.Sequential(
            nn.LayerNorm(channel_dim),
            nn.Linear(channel_dim, hidden_dim),
        )
        self.channel_type = nn.Parameter(
            torch.empty(1, 1, channel_count, hidden_dim)
        )
        channel_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.channel_mixer = nn.TransformerEncoder(
            channel_layer,
            num_layers=1,
            enable_nested_tensor=False,
        )
        self.channel_fusion = nn.Sequential(
            nn.LayerNorm(hidden_dim * (channel_count + 1)),
            nn.Linear(hidden_dim * (channel_count + 1), hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.physical_projection = nn.Sequential(
            nn.LayerNorm(physical_dim),
            nn.Linear(physical_dim, hidden_dim),
            nn.GELU(),
        )
        self.position_projection = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.cycle_fusion = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4),
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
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
        self.temporal_encoder = nn.TransformerEncoder(
            temporal_layer,
            num_layers=temporal_layers,
            enable_nested_tensor=False,
        )
        self.summary_query = nn.Parameter(torch.empty(1, 1, hidden_dim))
        self.summary_attention = nn.MultiheadAttention(
            hidden_dim,
            n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.physical_pattern = CausalPhysicalPattern(
            physical_dim=physical_dim,
            hidden_dim=hidden_dim,
        )
        self.representation_fusion = nn.Sequential(
            nn.LayerNorm(hidden_dim * 5),
            nn.Linear(hidden_dim * 5, hidden_dim * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 3, hidden_dim),
        )
        self.decoder = StructuredDualCoordinateDecoder(
            hidden_dim=hidden_dim,
            anchor_count=anchor_count,
            horizon=horizon,
            dropout=dropout,
        )
        nn.init.normal_(self.channel_type, std=0.02)
        nn.init.normal_(self.summary_query, std=0.02)

    @staticmethod
    def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.unsqueeze(-1).to(values)
        return (values * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

    def encode_channels(self, channel_tokens: torch.Tensor) -> torch.Tensor:
        """Fuse four same-cycle channel tokens without cross-cycle mixing."""

        if channel_tokens.shape[2] != self.channel_count:
            raise ValueError("Unexpected raw channel count")
        batch, selected, channels, _ = channel_tokens.shape
        channel = self.channel_projection(channel_tokens.float())
        channel = channel + self.channel_type[:, :, :channels]
        channel = self.channel_mixer(channel.reshape(batch * selected, channels, -1))
        channel = channel.reshape(batch, selected, channels, -1)
        return self.channel_fusion(
            torch.cat([channel.flatten(2), channel.mean(dim=2)], dim=-1)
        )

    def forward_from_cycle_absolute(
        self,
        cycle_absolute: torch.Tensor,
        physical: torch.Tensor,
        positions: torch.Tensor,
        cycle_mask: torch.Tensor,
        current_soh: torch.Tensor,
        context_cycles: torch.Tensor,
    ) -> HierarchicalDegradationOutput:
        """Predict from independently encoded cycles, enabling compact caches."""

        cycle_mask = cycle_mask.bool()
        batch = cycle_absolute.shape[0]
        previous = torch.cat([cycle_absolute[:, :1], cycle_absolute[:, :-1]], dim=1)
        gaps = torch.cat(
            [positions[:, :1].clamp_min(1.0 / 99.0), positions[:, 1:] - positions[:, :-1]],
            dim=1,
        ).clamp_min(1.0 / 99.0)
        velocity = (cycle_absolute - previous) / gaps.unsqueeze(-1)
        velocity[:, 0] = 0.0
        physical_token = self.physical_projection(physical.float())
        position_features = torch.stack(
            [
                positions,
                positions.square(),
                torch.sqrt(positions.clamp_min(0.0)),
                gaps,
            ],
            dim=-1,
        )
        position_token = self.position_projection(position_features)
        tokens = self.cycle_fusion(
            torch.cat(
                [cycle_absolute, velocity, physical_token, position_token],
                dim=-1,
            )
        )
        tokens = tokens.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        tokens = self.temporal_encoder(
            tokens,
            src_key_padding_mask=~cycle_mask,
        )
        tokens = tokens.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        mean_token = self._masked_mean(tokens, cycle_mask)
        velocity_token = self._masked_mean(velocity, cycle_mask)
        last_index = cycle_mask.long().sum(dim=1).clamp_min(1) - 1
        batch_index = torch.arange(batch, device=tokens.device)
        last_token = tokens[batch_index, last_index]
        query = self.summary_query.expand(batch, -1, -1)
        attended, _ = self.summary_attention(
            query,
            tokens,
            tokens,
            key_padding_mask=~cycle_mask,
            need_weights=False,
        )
        pattern_token = self.physical_pattern(physical, positions, cycle_mask)
        representation = self.representation_fusion(
            torch.cat(
                [
                    mean_token,
                    last_token,
                    attended.squeeze(1),
                    velocity_token,
                    pattern_token,
                ],
                dim=-1,
            )
        )
        trajectory, eol, weights, structured = self.decoder(
            representation,
            current_soh,
            context_cycles,
        )
        return HierarchicalDegradationOutput(
            trajectory=trajectory,
            eol=eol,
            representation=representation,
            cycle_tokens=tokens,
            coordinate_weights=weights,
            structured_trajectory=structured,
        )

    def forward(
        self,
        channel_tokens: torch.Tensor,
        physical: torch.Tensor,
        positions: torch.Tensor,
        cycle_mask: torch.Tensor,
        current_soh: torch.Tensor,
        context_cycles: torch.Tensor,
    ) -> HierarchicalDegradationOutput:
        cycle_absolute = self.encode_channels(channel_tokens)
        return self.forward_from_cycle_absolute(
            cycle_absolute,
            physical,
            positions,
            cycle_mask,
            current_soh,
            context_cycles,
        )


class HierarchicalDegradationTSFM(nn.Module):
    """End-to-end raw-cycle TSFM with a single degradation trajectory head."""

    def __init__(
        self,
        module: MoiraiMoEModule,
        patch_size: int = 16,
        physical_dim: int = 3,
        hidden_dim: int = 160,
        n_heads: int = 4,
        temporal_layers: int = 2,
        anchor_count: int = 128,
        horizon: int = 5000,
        dropout: float = 0.15,
        channel_count: int = 4,
    ) -> None:
        super().__init__()
        self.cycle_encoder = MoiraiChannelCycleEncoder(module, patch_size)
        self.head = HierarchicalDegradationHead(
            channel_dim=int(module.d_model),
            physical_dim=physical_dim,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            temporal_layers=temporal_layers,
            anchor_count=anchor_count,
            horizon=horizon,
            dropout=dropout,
            channel_count=channel_count,
        )

    def forward(
        self,
        curves: torch.Tensor,
        physical: torch.Tensor,
        positions: torch.Tensor,
        cycle_mask: torch.Tensor,
        current_soh: torch.Tensor,
        context_cycles: torch.Tensor,
    ) -> HierarchicalDegradationOutput:
        batch, selected, points, channels = curves.shape
        channel_tokens = self.cycle_encoder(
            curves.reshape(batch * selected, points, channels)
        ).reshape(batch, selected, channels, -1)
        return self.head(
            channel_tokens,
            physical,
            positions,
            cycle_mask,
            current_soh,
            context_cycles,
        )

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def log_eol_huber_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    return F.smooth_l1_loss(
        torch.log(prediction.clamp_min(2.0)),
        torch.log(target.clamp_min(2.0)),
    )


def masked_future_mape_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    prediction_real = prediction.float() * 0.2 + 0.8
    target_real = target.float() * 0.2 + 0.8
    percentage = (prediction_real - target_real).abs() / target_real.clamp_min(0.01)
    return percentage[mask.bool()].mean()

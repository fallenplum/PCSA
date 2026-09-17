from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from models.BatteryMFormer import Model as BatteryMFormerModel
from models.BatteryMFormer import SOCPatchEncoder


class HierarchicalMultiscaleSOCPatchEncoder(nn.Module):
    """Preserve SOC locality while exposing distinct degradation time scales."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        fixed_len: int,
        max_cycles: int,
        dropout: float,
        patch_len: int,
        stride: int,
        input_channels: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_cycles = max_cycles
        self.num_patches = math.floor((fixed_len - patch_len) / stride) + 1
        self.patch_embedding = nn.Conv1d(
            input_channels,
            d_model,
            kernel_size=patch_len,
            stride=stride,
            bias=False,
        )
        self.patch_norm = nn.LayerNorm(d_model)
        hidden = max(d_ff, d_model)
        self.level_projection = self._projection(d_model * 2, hidden, d_model, dropout)
        self.trend_projection = self._projection(d_model * 3, hidden, d_model, dropout)
        self.dynamics_projection = self._projection(d_model * 2, hidden, d_model, dropout)
        self.attention_score = nn.Sequential(
            nn.LayerNorm(d_model + 3),
            nn.Linear(d_model + 3, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.attention_projection = self._projection(d_model, hidden, d_model, dropout)
        self.token_type = nn.Parameter(torch.zeros(1, 1, 4, d_model))
        self.soc_position = nn.Parameter(torch.zeros(1, self.num_patches, 1, d_model))
        nn.init.normal_(self.token_type, std=0.02)
        nn.init.normal_(self.soc_position, std=0.02)

    @staticmethod
    def _projection(in_dim: int, hidden: int, out_dim: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    @staticmethod
    def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask[:, None, :, None].to(values)
        return (values * weights).sum(dim=2) / weights.sum(dim=2).clamp_min(1.0)

    @staticmethod
    def _window_slope(values: torch.Tensor, mask: torch.Tensor, window: int) -> torch.Tensor:
        batch, _, cycles, _ = values.shape
        counts = mask.sum(dim=1)
        positions = torch.arange(cycles, device=values.device).expand(batch, -1)
        selected = mask & (positions >= (counts - window).clamp_min(0).unsqueeze(1))
        weights = selected[:, None, :, None].to(values)
        time = positions[:, None, :, None].to(values)
        denominator = weights.sum(dim=2).clamp_min(1.0)
        mean_time = (time * weights).sum(dim=2) / denominator
        mean_value = (values * weights).sum(dim=2) / denominator
        centered_time = time - mean_time.unsqueeze(2)
        covariance = (
            centered_time * (values - mean_value.unsqueeze(2)) * weights
        ).sum(dim=2)
        variance = (centered_time.square() * weights).sum(dim=2).clamp_min(1.0)
        slope = covariance / variance
        enough = selected.sum(dim=1).view(batch, 1, 1) > 1
        return torch.where(enough, slope, torch.zeros_like(slope))

    def forward(self, x: torch.Tensor, curve_attn_mask: torch.Tensor) -> torch.Tensor:
        batch, cycles, channels, points = x.shape
        if cycles != self.max_cycles:
            raise ValueError(f"Expected {self.max_cycles} cycle positions, got {cycles}")
        patch = self.patch_embedding(x.reshape(batch * cycles, channels, points))
        patch = patch.view(batch, cycles, self.d_model, self.num_patches)
        patch = patch.permute(0, 3, 1, 2)
        patch = self.patch_norm(patch)
        mask = curve_attn_mask.bool()
        patch = patch.masked_fill(~mask[:, None, :, None], 0.0)

        count = mask.sum(dim=1).clamp_min(1)
        batch_index = torch.arange(batch, device=x.device)
        current = patch[batch_index, :, count - 1]
        mean = self._masked_mean(patch, mask)
        level_token = self.level_projection(torch.cat([mean, current], dim=-1))

        short = self._window_slope(patch, mask, 5)
        medium = self._window_slope(patch, mask, 25)
        global_slope = self._window_slope(patch, mask, self.max_cycles)
        trend_token = self.trend_projection(torch.cat([short, medium, global_slope], dim=-1))

        pair_mask = mask[:, 1:] & mask[:, :-1]
        deltas = patch[:, :, 1:] - patch[:, :, :-1]
        pair_weights = pair_mask[:, None, :, None].to(deltas)
        volatility = torch.sqrt(
            (deltas.square() * pair_weights).sum(dim=2)
            / pair_weights.sum(dim=2).clamp_min(1.0)
        )
        endpoint = current - patch[:, :, 0]
        dynamics_token = self.dynamics_projection(torch.cat([volatility, endpoint], dim=-1))

        positions = torch.arange(cycles, device=x.device).expand(batch, -1)
        fraction = (positions + 1).to(x) / count.unsqueeze(1).to(x)
        recency = (count.unsqueeze(1) - 1 - positions).clamp_min(0).to(x)
        recency = recency / count.unsqueeze(1).to(x)
        valid_fraction = mask.to(x)
        temporal = torch.stack([fraction, recency, valid_fraction], dim=-1)
        temporal = temporal[:, None].expand(-1, self.num_patches, -1, -1)
        scores = self.attention_score(torch.cat([patch, temporal], dim=-1)).squeeze(-1)
        scores = scores.masked_fill(~mask[:, None], torch.finfo(scores.dtype).min)
        weights = scores.softmax(dim=2)
        attended = (patch * weights.unsqueeze(-1)).sum(dim=2)
        attention_token = self.attention_projection(attended)

        tokens = torch.stack(
            [level_token, trend_token, dynamics_token, attention_token],
            dim=2,
        )
        tokens = tokens + self.token_type + self.soc_position
        self.last_structured_tokens = tokens
        return tokens.flatten(1, 2)


class ResidualHierarchicalSOCPatchEncoder(SOCPatchEncoder):
    """Identity-safe multiscale adapter around the released SOC encoder."""

    def __init__(
        self,
        n_heads: int,
        d_model: int,
        d_ff: int,
        fixed_len: int,
        max_cycles: int,
        dropout: float,
        e_layers: int,
        patch_len: int,
        cnn_channels: int,
        stride: int,
        input_channels: int = 4,
    ) -> None:
        super().__init__(
            n_heads,
            d_model,
            d_ff,
            fixed_len,
            max_cycles,
            dropout,
            e_layers,
            patch_len,
            cnn_channels,
            stride,
            input_channels,
        )
        self.multiscale = HierarchicalMultiscaleSOCPatchEncoder(
            d_model=d_model,
            d_ff=d_ff,
            fixed_len=fixed_len,
            max_cycles=max_cycles,
            dropout=dropout,
            patch_len=patch_len,
            stride=stride,
            input_channels=input_channels,
        )
        self.residual_fusion = nn.Sequential(
            nn.LayerNorm(d_model * 4),
            nn.Linear(d_model * 4, max(d_ff, d_model)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(d_ff, d_model), d_model),
        )
        self.residual_gate = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid(),
        )
        nn.init.zeros_(self.residual_fusion[-1].weight)
        nn.init.zeros_(self.residual_fusion[-1].bias)

    def forward(self, x: torch.Tensor, curve_attn_mask: torch.Tensor) -> torch.Tensor:
        baseline = super().forward(x, curve_attn_mask)
        multiscale = self.multiscale(x, curve_attn_mask)
        batch = x.shape[0]
        multiscale = multiscale.view(
            batch,
            self.num_patches,
            4 * self.d_model,
        )
        correction = self.residual_fusion(multiscale)
        current = multiscale.view(
            batch,
            self.num_patches,
            4,
            self.d_model,
        )[:, :, 0]
        gate = self.residual_gate(torch.cat([baseline, current], dim=-1))
        return baseline + gate * correction


class Model(BatteryMFormerModel):
    """BatteryMFormer with explicit SOC-local, multiscale degradation tokens."""

    def __init__(self, configs) -> None:
        super().__init__(configs)
        self.soc_patch_encoder = ResidualHierarchicalSOCPatchEncoder(
            n_heads=configs.n_heads,
            d_model=configs.d_model,
            d_ff=configs.d_ffs,
            fixed_len=configs.charge_discharge_length,
            max_cycles=configs.early_cycle_threshold,
            dropout=configs.dropout,
            e_layers=configs.e_layers2,
            patch_len=configs.kernel_size,
            cnn_channels=configs.cnn_channels,
            stride=configs.stride,
            input_channels=4,
        )
        residual_anchors = int(getattr(configs, "hms_residual_anchors", 64))
        self.hms_max_residual = float(getattr(configs, "hms_max_residual", 0.12))
        adapter_dim = configs.d_model * 4
        self.hms_trajectory_head = nn.Sequential(
            nn.LayerNorm(adapter_dim),
            nn.Linear(adapter_dim, max(configs.d_ffs, configs.d_model)),
            nn.GELU(),
            nn.Dropout(configs.dropout),
            nn.Linear(max(configs.d_ffs, configs.d_model), residual_anchors),
        )
        nn.init.zeros_(self.hms_trajectory_head[-1].weight)
        nn.init.zeros_(self.hms_trajectory_head[-1].bias)
        if bool(getattr(configs, "hms_freeze_base", False)):
            for parameter in self.parameters():
                parameter.requires_grad = False
            for module in (
                self.soc_patch_encoder.multiscale,
                self.soc_patch_encoder.residual_fusion,
                self.soc_patch_encoder.residual_gate,
                self.hms_trajectory_head,
            ):
                for parameter in module.parameters():
                    parameter.requires_grad = True

    def forward(self, *args, **kwargs):
        result = super().forward(*args, **kwargs)
        structured = self.soc_patch_encoder.multiscale.last_structured_tokens
        representation = structured.mean(dim=1).flatten(1)
        anchors = self.hms_max_residual * torch.tanh(
            self.hms_trajectory_head(representation)
        )
        residual = F.interpolate(
            anchors.unsqueeze(1),
            size=self.pred_len,
            mode="linear",
            align_corners=True,
        ).squeeze(1)
        if self.training:
            output, *auxiliary = result
            return (output + residual, *auxiliary)
        if isinstance(result, tuple):
            output, *auxiliary = result
            return (output + residual, *auxiliary)
        return result + residual

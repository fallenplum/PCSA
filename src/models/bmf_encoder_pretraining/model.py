from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


ENCODER_PREFIXES = (
    "intra_embed.",
    "intra_MLP.",
    "soc_patch_encoder.",
    "feature_embed.",
    "source_norm.",
)


def encoder_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
        if key.startswith(ENCODER_PREFIXES)
    }


class BatteryMFormerEncoderPretrainer(nn.Module):
    """Pretrain the released BMF input encoders with battery-native targets."""

    def __init__(
        self,
        backbone: nn.Module,
        trajectory_points: int = 128,
        velocity_dim: int = 6,
        pooled_points: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.pooled_points = pooled_points
        d_model = backbone.d_model
        representation_dim = 3 * d_model
        self.trajectory_head = nn.Sequential(
            nn.LayerNorm(representation_dim),
            nn.Linear(representation_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, trajectory_points),
        )
        self.velocity_head = nn.Sequential(
            nn.LayerNorm(representation_dim),
            nn.Linear(representation_dim, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, velocity_dim),
        )
        self.life_head = nn.Sequential(
            nn.LayerNorm(representation_dim),
            nn.Linear(representation_dim, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.reconstruction_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 4 * (pooled_points + 2)),
        )
        for parameter in backbone.parameters():
            parameter.requires_grad = False
        for name, parameter in backbone.named_parameters():
            if name.startswith(ENCODER_PREFIXES):
                parameter.requires_grad = True

    def _cycle_features(self, curves: torch.Tensor) -> torch.Tensor:
        batch, cycles, channels, points = curves.shape
        values = curves.float().reshape(batch * cycles * channels, 1, points)
        mean = values.mean(dim=-1)
        std = values.std(dim=-1, unbiased=False).clamp_min(1e-5)
        normalized = (values - mean.unsqueeze(-1)) / std.unsqueeze(-1)
        pooled = F.adaptive_avg_pool1d(normalized, self.pooled_points).squeeze(1)
        scale = torch.cat(
            [torch.sign(mean) * torch.log1p(mean.abs()), torch.log1p(std)], dim=-1
        )
        return torch.cat([pooled, scale], dim=-1).reshape(
            batch, cycles, channels * (self.pooled_points + 2)
        )

    def forward(
        self,
        curves: torch.Tensor,
        cycle_mask: torch.Tensor,
        soh_input: torch.Tensor,
        cycle_features: torch.Tensor,
        reconstruction_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        clean_features = self._cycle_features(curves).detach()
        encoded_curves = curves
        if reconstruction_mask is not None:
            encoded_curves = curves.masked_fill(
                reconstruction_mask[:, :, None, None], 0.0
            )
        cycle_tokens = self.backbone.intra_embed(
            self.backbone.intra_flatten(encoded_curves)
        )
        for block in self.backbone.intra_MLP:
            cycle_tokens = block(cycle_tokens)
        manual = torch.cat([soh_input.unsqueeze(-1), cycle_features], dim=-1)
        cycle_tokens = cycle_tokens + self.backbone.feature_embed(manual)
        patch_tokens = self.backbone.soc_patch_encoder(encoded_curves, cycle_mask)
        valid = cycle_mask.bool()
        valid_float = valid.unsqueeze(-1).to(cycle_tokens)
        mean = (cycle_tokens * valid_float).sum(dim=1) / valid_float.sum(
            dim=1
        ).clamp_min(1)
        last_index = valid.sum(dim=1).long().clamp_min(1) - 1
        last = cycle_tokens[
            torch.arange(len(cycle_tokens), device=cycle_tokens.device), last_index
        ]
        patch_mean = patch_tokens.mean(dim=1)
        representation = torch.cat([mean, last, patch_mean], dim=-1)
        return {
            "trajectory": self.trajectory_head(representation),
            "velocity": self.velocity_head(representation),
            "log_life": self.life_head(representation).squeeze(-1),
            "reconstruction": self.reconstruction_head(cycle_tokens),
            "reconstruction_target": clean_features,
            "representation": representation,
        }

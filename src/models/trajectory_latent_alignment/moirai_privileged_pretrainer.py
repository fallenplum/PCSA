from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import nn
from uni2ts.common.torch_util import packed_causal_attention_mask
from uni2ts.model.moirai_moe import MoiraiMoEModule

from src.models.moirai_battery_adapter.lora import (
    set_conditioned_lora_context,
)


@dataclass
class PrivilegedPretrainOutput:
    reconstruction: torch.Tensor
    reconstruction_target: torch.Tensor
    reconstruction_mask: torch.Tensor
    velocity: torch.Tensor
    shape_latent: torch.Tensor
    life_latent: torch.Tensor


class MoiraiTrajectoryPrivilegedPretrainer(nn.Module):
    """Continue Battery-LoRA training with prefix-to-trajectory supervision."""

    def __init__(
        self,
        module: MoiraiMoEModule,
        patch_size: int = 16,
        mask_ratio: float = 0.3,
        selected_cycles: int = 4,
        shape_dim: int = 48,
        life_dim: int = 16,
        dropout: float = 0.1,
        prefix_layers: int = 1,
        compact_latent_heads: bool = False,
    ) -> None:
        super().__init__()
        self.module = module
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.selected_cycles = selected_cycles
        hidden = int(module.d_model)
        self.reconstruction_head = nn.Linear(hidden, patch_size)
        self.velocity_head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 3),
        )
        self.cycle_position = nn.Sequential(
            nn.Linear(1, hidden),
            nn.Tanh(),
        )
        if prefix_layers:
            layer = nn.TransformerEncoderLayer(
                d_model=hidden,
                nhead=4,
                dim_feedforward=hidden * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.prefix_encoder = nn.TransformerEncoder(
                layer,
                num_layers=prefix_layers,
                enable_nested_tensor=False,
            )
        else:
            self.prefix_encoder = nn.Identity()
        if compact_latent_heads:
            self.shape_head = nn.Sequential(
                nn.LayerNorm(hidden * 3),
                nn.Linear(hidden * 3, shape_dim),
                nn.Tanh(),
            )
            self.life_head = nn.Sequential(
                nn.LayerNorm(hidden * 3),
                nn.Linear(hidden * 3, life_dim),
                nn.Tanh(),
            )
        else:
            self.shape_head = nn.Sequential(
                nn.LayerNorm(hidden * 3),
                nn.Linear(hidden * 3, hidden * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden * 2, shape_dim),
                nn.Tanh(),
            )
            self.life_head = nn.Sequential(
                nn.LayerNorm(hidden * 3),
                nn.Linear(hidden * 3, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, life_dim),
                nn.Tanh(),
            )

    def _encode_curves(
        self,
        values: torch.Tensor,
        mask_tokens: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, time_steps, channels = values.shape
        pad = (-time_steps) % self.patch_size
        if pad:
            values = F.pad(values, (0, 0, 0, pad), value=0.0)
            time_steps = values.shape[1]
        token_steps = time_steps // self.patch_size
        target = rearrange(
            values,
            "b (seq p) c -> b (c seq) p",
            p=self.patch_size,
        )
        observed = torch.ones_like(target, dtype=torch.bool)
        if pad:
            valid = torch.ones(
                (batch, time_steps, channels),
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
        token_mask = torch.zeros(
            scaled.shape[:2],
            dtype=torch.bool,
            device=values.device,
        )
        if mask_tokens:
            token_mask = torch.rand_like(token_mask, dtype=torch.float32) < (
                self.mask_ratio
            )
            token_mask[:, 0] = True
        masked = scaled.masked_fill(token_mask.unsqueeze(-1), 0.0)
        representation = F.silu(
            self.module.in_proj(masked, patch_size)
        )
        representation = self.module.feat_proj(
            representation,
            patch_size,
        )
        representation = representation + self.module.res_proj(
            masked,
            patch_size,
        )
        encoded = self.module.encoder(
            representation,
            packed_causal_attention_mask(sample_id, time_id),
            time_id=time_id,
            var_id=variate_id,
        )
        token_valid = observed.any(dim=-1) & ~token_mask
        weights = token_valid.to(encoded)
        pooled = (encoded * weights.unsqueeze(-1)).sum(dim=1)
        pooled = pooled / weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        return self.reconstruction_head(encoded), scaled, token_mask, pooled

    def forward(
        self,
        values: torch.Tensor,
        cycle_positions: torch.Tensor,
        mask_tokens: bool = True,
        lora_condition: torch.Tensor | None = None,
    ) -> PrivilegedPretrainOutput:
        batch, selected, points, channels = values.shape
        if lora_condition is not None:
            if lora_condition.shape[:2] != (batch, selected):
                raise ValueError("LoRA condition must match batch and cycles")
            set_conditioned_lora_context(
                self.module,
                lora_condition.reshape(batch * selected, -1),
            )
        try:
            reconstruction, target, token_mask, pooled = self._encode_curves(
                values.reshape(batch * selected, points, channels),
                mask_tokens=mask_tokens,
            )
        finally:
            if lora_condition is not None:
                set_conditioned_lora_context(self.module, None)
        velocity = self.velocity_head(pooled).reshape(batch, selected, 3)
        cycle_tokens = pooled.reshape(batch, selected, -1)
        cycle_tokens = cycle_tokens + self.cycle_position(
            cycle_positions.unsqueeze(-1)
        )
        cycle_tokens = self.prefix_encoder(cycle_tokens)
        prefix = torch.cat(
            [
                cycle_tokens.mean(dim=1),
                cycle_tokens.amax(dim=1),
                cycle_tokens[:, -1],
            ],
            dim=-1,
        )
        return PrivilegedPretrainOutput(
            reconstruction=reconstruction,
            reconstruction_target=target,
            reconstruction_mask=token_mask,
            velocity=velocity,
            shape_latent=self.shape_head(prefix),
            life_latent=self.life_head(prefix),
        )

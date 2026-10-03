"""Capacity-matched recent/local plus long-history temporal backbone."""
from __future__ import annotations

import torch
from torch import nn


class ExpandedTemporalBranch(nn.Module):
    """Depthwise temporal mixing with a 128 -> 256 -> 128 channel bottleneck."""

    def __init__(self, channels: int, dilations: tuple[int, ...]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for dilation in dilations:
            layers.extend([
                nn.Conv1d(channels, channels, 3, dilation=dilation,
                          padding=dilation, groups=channels),
                nn.GELU(),
            ])
        layers.extend([
            nn.Conv1d(channels, 256, 1), nn.GELU(),
            nn.Conv1d(256, channels, 1),
        ])
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CapacityMatchedResidualBlock(nn.Module):
    """Recent/local + long/global branches with learned channel mixing."""

    def __init__(self, d_model: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.local = ExpandedTemporalBranch(d_model, (1,))
        self.global_branch = ExpandedTemporalBranch(d_model, (8, 16))
        self.channel_mix = nn.Conv1d(2 * d_model, d_model, 1)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, e: torch.Tensor, cycle_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # e: [B,T,D], branches operate on [B,D,T].
        x = e.transpose(1, 2)
        local = self.local(x)
        global_ = self.global_branch(x)
        mixed = self.channel_mix(torch.cat([local, global_], dim=1)).transpose(1, 2)
        out = e + self.dropout(mixed)
        out = self.norm(out)
        if cycle_mask is not None:
            out = out * cycle_mask.to(out.dtype).unsqueeze(-1)
        diagnostics = {
            "local_residual_norm": (local.transpose(1, 2)).norm(dim=-1).mean().detach(),
            "global_residual_norm": (global_.transpose(1, 2)).norm(dim=-1).mean().detach(),
        }
        return out, diagnostics


class CapacityMatchedResidualMultiscale(nn.Module):
    """Three residual blocks; total history parameters are close to H0."""

    def __init__(self, d_model: int = 128, dropout: float = 0.1, blocks: int = 3) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([
            CapacityMatchedResidualBlock(d_model, dropout) for _ in range(blocks)
        ])
        self.last_diagnostics: dict[str, torch.Tensor] = {}

    def forward(self, e: torch.Tensor, cycle_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = e
        local_norms, global_norms = [], []
        for block in self.blocks:
            h, diag = block(h, cycle_mask)
            local_norms.append(diag["local_residual_norm"])
            global_norms.append(diag["global_residual_norm"])
        self.last_diagnostics = {
            "local_residual_norm": torch.stack(local_norms).detach(),
            "global_residual_norm": torch.stack(global_norms).detach(),
        }
        return h

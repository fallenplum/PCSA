from __future__ import annotations

import torch
from torch import nn

from .residual_adapter import ResidualAdapter
from .residual_gate import DynamicResidualGate, StaticResidualScale


def delta_view(curves: torch.Tensor) -> torch.Tensor:
    if tuple(curves.shape[1:]) != (100, 4, 300):
        raise ValueError("N2S delta view requires [B,100,4,300]")
    reference = curves[:, :5, :3].mean(dim=1, keepdim=True)
    return torch.cat([curves[:, :, :3] - reference, curves[:, :, 3:4]], dim=2)


class BaselinePreservingCycleEncoder(nn.Module):
    """Exact N1-C0 cycle path plus a zero-initialized deformation residual."""

    def __init__(self, variant: str) -> None:
        super().__init__()
        if variant not in {"N2S-S1_ABS_RESID", "N2S-S2_DELTA_RESID", "N2S-S3_STATIC_DELTA", "N2S-S4_DYNAMIC_DELTA"}:
            raise ValueError(variant)
        self.variant = variant
        # These names and layers are identical to n1_history_query.CycleEncoder.
        self.curve = nn.Sequential(
            nn.Conv1d(4, 32, kernel_size=9, stride=4, padding=4),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=7, stride=4, padding=3),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(8),
        )
        self.projection = nn.Sequential(
            nn.Linear(64 * 8 + 3, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.residual_adapter = ResidualAdapter()
        self.static_scale = StaticResidualScale() if variant == "N2S-S3_STATIC_DELTA" else None
        self.dynamic_gate = DynamicResidualGate() if variant == "N2S-S4_DYNAMIC_DELTA" else None
        self.last_diagnostics: dict[str, torch.Tensor] | None = None

    def _conv_features(self, curves: torch.Tensor) -> torch.Tensor:
        batch, cycles, channels, length = curves.shape
        if (cycles, channels, length) != (100, 4, 300):
            raise ValueError("N2S requires [B,100,4,300] legal prefix curves")
        encoded = self.curve(curves.reshape(batch * cycles, channels, length)).flatten(1)
        return encoded.reshape(batch, cycles, 512)

    def forward(self, curves: torch.Tensor, physical: torch.Tensor) -> torch.Tensor:
        z_abs = self._conv_features(curves)
        h_base = self.projection(torch.cat([z_abs, physical], dim=-1))
        if self.variant == "N2S-S1_ABS_RESID":
            side_curves = curves
        else:
            side_curves = delta_view(curves)
        z_side = self._conv_features(side_curves)
        residual, residual_pre = self.residual_adapter(z_side)
        q = physical[..., :1]
        if self.static_scale is not None:
            applied, gate = self.static_scale(h_base, residual, residual_pre, q)
        elif self.dynamic_gate is not None:
            applied, gate = self.dynamic_gate(h_base, residual, residual_pre, q)
        else:
            applied, gate = residual, torch.ones_like(residual)
        self.last_diagnostics = {
            "h_base": h_base.detach(),
            "residual": residual.detach(),
            "residual_pre": residual_pre.detach(),
            "residual_applied": applied.detach(),
            "gate": gate.detach(),
            "side_input": side_curves.detach(),
        }
        return h_base + applied

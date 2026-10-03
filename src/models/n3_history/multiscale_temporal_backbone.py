"""Battery multiscale temporal backbone used by N3-H2."""
from __future__ import annotations

import torch
from torch import nn


class DepthwisePointwise(nn.Module):
    def __init__(self, channels: int, dilation: int, pointwise: bool = True) -> None:
        super().__init__()
        padding = dilation
        self.depthwise = nn.Conv1d(
            channels, channels, kernel_size=3, dilation=dilation,
            padding=padding, groups=channels,
        )
        self.pointwise = nn.Conv1d(channels, channels, kernel_size=1) if pointwise else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class MultiscaleTemporalBackbone(nn.Module):
    def __init__(self, d_model: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.short = nn.Sequential(
            DepthwisePointwise(d_model, 1, pointwise=True), nn.GELU(),
        )
        self.medium = nn.Sequential(
            DepthwisePointwise(d_model, 2, pointwise=False), nn.GELU(),
            DepthwisePointwise(d_model, 4, pointwise=True),
        )
        self.long = nn.Sequential(
            DepthwisePointwise(d_model, 8, pointwise=False), nn.GELU(),
            DepthwisePointwise(d_model, 16, pointwise=True),
        )
        self.scale_logits = nn.Parameter(torch.zeros(3))
        self.norm = nn.LayerNorm(d_model)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, d_model),
        )
        self.last_diagnostics: dict[str, torch.Tensor] = {}

    @staticmethod
    def _apply_branch(branch: nn.Module, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # Window diagnostics must prevent absent cycles from entering temporal
        # computation, including intermediate convolution bias activations.
        for layer in branch:
            if isinstance(layer, DepthwisePointwise):
                x = layer.depthwise(x)
                if mask is not None:
                    x = x * mask
                x = layer.pointwise(x)
            else:
                x = layer(x)
            if mask is not None:
                x = x * mask
        return x.transpose(1, 2)

    def forward(self, e: torch.Tensor, cycle_mask: torch.Tensor | None = None) -> torch.Tensor:
        # e is [B,T,D]; convolutions operate on [B,D,T].
        mask = None if cycle_mask is None else cycle_mask.to(e.dtype).unsqueeze(1)
        if mask is not None:
            e = e * mask.transpose(1, 2)
        x = e.transpose(1, 2)
        h_short = e + self._apply_branch(self.short, x, mask)
        h_medium = e + self._apply_branch(self.medium, x, mask)
        h_long = e + self._apply_branch(self.long, x, mask)
        alpha = torch.softmax(self.scale_logits, dim=0)
        mixed = alpha[0] * h_short + alpha[1] * h_medium + alpha[2] * h_long
        mixed = self.norm(mixed)
        output = mixed + self.ffn(self.ffn_norm(mixed))
        if mask is not None:
            output = output * mask.transpose(1, 2)
        self.last_diagnostics = {
            "alpha": alpha.detach(),
            "short_residual_norm": (h_short - e).norm(dim=-1).mean().detach(),
            "medium_residual_norm": (h_medium - e).norm(dim=-1).mean().detach(),
            "long_residual_norm": (h_long - e).norm(dim=-1).mean().detach(),
        }
        return output

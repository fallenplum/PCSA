"""Shared global Conv/projection dual views for R1/R2/R3."""
import torch
from torch import nn
from .global_conv_encoder import GlobalConvMorphologyEncoder, SharedMorphologyProjection
from .adaptive_fusion import GlobalAdaptiveFusion


def delta_view(curves):
    if tuple(curves.shape[1:]) != (100, 4, 300):
        raise ValueError("delta view requires [B,100,4,300]")
    reference = curves[:, :5, :3].mean(dim=1, keepdim=True)
    return torch.cat([curves[:, :, :3] - reference, curves[:, :, 3:4]], dim=2)


class DualGlobalEncoder(nn.Module):
    def __init__(self, adaptive=False):
        super().__init__()
        self.adaptive = adaptive
        self.conv = GlobalConvMorphologyEncoder()
        self.morphology_proj = SharedMorphologyProjection()
        self.type_absolute = nn.Parameter(torch.zeros(64))
        self.type_second = nn.Parameter(torch.zeros(64))
        nn.init.normal_(self.type_absolute, std=0.02)
        nn.init.normal_(self.type_second, std=0.02)
        self.fusion = GlobalAdaptiveFusion() if adaptive else nn.Sequential(nn.Linear(129, 128), nn.LayerNorm(128))
        self.last_diagnostics = None

    def forward(self, curves, physical):
        absolute = self.morphology_proj(self.conv(curves)) + self.type_absolute
        second_input = curves if not self.adaptive and getattr(self, "control_absolute", False) else curves
        if hasattr(self, "deformation") and self.deformation:
            second_input = delta_view(curves)
        second = self.morphology_proj(self.conv(second_input)) + self.type_second
        q = physical[..., :1]
        if self.adaptive:
            history, gate = self.fusion(absolute, second, q)
        else:
            history = self.fusion(torch.cat([absolute, second, q], dim=-1))
            gate = None
        self.last_diagnostics = {"absolute": absolute.detach(), "second": second.detach()}
        if gate is not None:
            self.last_diagnostics["gate"] = gate.detach()
        return history

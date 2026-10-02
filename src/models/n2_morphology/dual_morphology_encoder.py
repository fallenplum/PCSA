"""Shared absolute/deformation branches and the mandatory dual-absolute control."""
import torch
from torch import nn
from .local_patch_encoder import LocalPatchEncoder
from .adaptive_fusion import AdaptiveFusion


def delta_view(curves):
    if curves.shape[1:] != (100, 4, 300):
        raise ValueError('reference must be constructed from the legal 100-cycle prefix')
    reference = curves[:, :5, :3].mean(dim=1, keepdim=True)
    return torch.cat([curves[:, :, :3] - reference, curves[:, :, 3:4]], dim=2)


class DualMorphologyEncoder(nn.Module):
    def __init__(self, dual_absolute=False, adaptive=False, dropout=0.1):
        super().__init__()
        self.dual_absolute = dual_absolute
        self.adaptive = adaptive
        self.patch = LocalPatchEncoder(dropout)
        self.type_absolute = nn.Parameter(torch.zeros(64))
        self.type_second = nn.Parameter(torch.zeros(64))
        nn.init.normal_(self.type_absolute, std=0.02)
        nn.init.normal_(self.type_second, std=0.02)
        self.fusion = AdaptiveFusion() if adaptive else nn.Sequential(nn.Linear(129, 128), nn.LayerNorm(128))
        self.last_diagnostics = None

    def forward(self, curves, physical):
        absolute = self.patch(curves, self.type_absolute)
        second_input = curves if self.dual_absolute else delta_view(curves)
        second = self.patch(second_input, self.type_second)
        q = physical[..., :1]
        if self.adaptive:
            history, gate = self.fusion(absolute, second, q)
        else:
            history = self.fusion(torch.cat([absolute, second, q], dim=-1))
            gate = None
        diagnostics = {'absolute': absolute.detach(), 'second': second.detach()}
        if gate is not None:
            diagnostics['gate'] = gate.detach()
        self.last_diagnostics = diagnostics
        return history

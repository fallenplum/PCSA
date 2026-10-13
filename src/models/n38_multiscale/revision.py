"""The single registered N38 revision: preserve the original curve encoder."""
import torch
from torch import nn
from torch.nn import functional as F
from .model import CurveScaleBlock, CrossScaleInteraction, N38Model


class PreservingEncoder(nn.Module):
    def __init__(self, original, single=False):
        super().__init__()
        self.original = original
        self.reduce = nn.Conv1d(64, 32, 1)
        self.curve_block = CurveScaleBlock(single=single)
        self.pool = nn.AdaptiveAvgPool1d(8)
        self.patch_position = nn.Parameter(torch.zeros(1, 1, 8, 32))
        self.interaction = CrossScaleInteraction(single=single)
        self.correction = nn.Linear(8 * 32, 128)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def forward(self, curves, physical, mask):
        b, k, c, length = curves.shape
        x = curves.reshape(b * k, c, length)
        # Exact original Conv/GELU/Conv/GELU, no change to pooling or readout.
        for layer in list(self.original.curve.children())[:4]:
            x = layer(x)
        original_pool = self.original.curve[4](x).flatten(1).reshape(b, k, -1)
        baseline = self.original.projection(torch.cat([original_pool, physical], -1))
        p = self.pool(self.curve_block(F.gelu(self.reduce(x))))
        p = p.transpose(1, 2).reshape(b, k, 8, 32) + self.patch_position
        p = p * mask[:, :, None, None].to(p.dtype)
        p, gate = self.interaction(p, mask)
        correction = self.correction(p.reshape(b, k, -1)) * mask[:, :, None].to(p.dtype)
        return baseline + correction, {'scale_gate': gate,
                                       'encoder_correction': correction}


class RevisedModel(N38Model):
    def __init__(self, cell, base):
        nn.Module.__init__(self)
        self.cell, self.base = cell, base
        self.base.cycle_encoder = PreservingEncoder(base.cycle_encoder, single=cell == 'A3R')

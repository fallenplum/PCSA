"""Curve-local multiscale filtering and mask-aware cross-cycle scale exchange.

All variants retain the original four history blocks and anchored direct head.
No physical resampling, reference curve, future metadata, or auxiliary loss.
"""
import torch
from torch import nn
from torch.nn import functional as F


class CurveScaleBlock(nn.Module):
    def __init__(self, width=32, single=False):
        super().__init__()
        kernels = (9, 9, 9) if single else (3, 7, 15)
        self.depth = nn.ModuleList([nn.Conv1d(width, width, k, padding=k // 2,
                                             groups=width) for k in kernels])
        self.mix = nn.Conv1d(3 * width, width, 1)
        self.norm1 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Conv1d(width, 2 * width, 1), nn.GELU(),
                                 nn.Conv1d(2 * width, width, 1))
        self.norm2 = nn.LayerNorm(width)

    def forward(self, x):
        x = self.norm1((x + self.mix(torch.cat([F.gelu(d(x)) for d in self.depth], 1)))
                       .transpose(1, 2)).transpose(1, 2)
        return self.norm2((x + self.ffn(x)).transpose(1, 2)).transpose(1, 2)


class CycleScaleBlock(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.depth = nn.Conv1d(width, width, 5, padding=2, groups=width)
        self.point = nn.Linear(width, width)
        self.norm1 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(),
                                 nn.Linear(2 * width, width))
        self.norm2 = nn.LayerNorm(width)

    def forward(self, x, mask):
        b, k, p, w = x.shape
        x = x * mask[:, :, None, None].to(x.dtype)
        seq = x.permute(0, 2, 3, 1).reshape(b * p, w, k)
        y = self.depth(seq).reshape(b, p, w, k).permute(0, 3, 1, 2)
        x = self.norm1(x + self.point(F.gelu(y)))
        return self.norm2(x + self.ffn(x)) * mask[:, :, None, None].to(x.dtype)


def down(x, mask, factor):
    if factor == 1:
        return x, mask
    b, k, p, w = x.shape
    assert k % factor == 0
    weights = mask.reshape(b, k // factor, factor).to(x.dtype)
    v = x.reshape(b, k // factor, factor, p, w)
    v = (v * weights[:, :, :, None, None]).sum(2)
    v = v / weights.sum(2)[:, :, None, None].clamp_min(1)
    return v, weights.sum(2) > 0


def up(x, length):
    if x.shape[1] == length:
        return x
    b, k, p, w = x.shape
    seq = x.permute(0, 2, 3, 1).reshape(b * p, w, k)
    seq = F.interpolate(seq, size=length, mode='linear', align_corners=False)
    return seq.reshape(b, p, w, length).permute(0, 3, 1, 2)


class CrossScaleInteraction(nn.Module):
    def __init__(self, width=32, single=False):
        super().__init__()
        self.factors = (1, 1, 1) if single else (1, 5, 20)
        self.temporal = nn.ModuleList([CycleScaleBlock(width) for _ in range(3)])
        self.bottom = nn.ModuleList([nn.Linear(width, width) for _ in range(2)])
        self.top = nn.ModuleList([nn.Linear(width, width) for _ in range(2)])
        self.gate = nn.Linear(3 * width, 3)
        self.norm = nn.LayerNorm(width)

    def forward(self, x, mask):
        scales = [down(x, mask, f) for f in self.factors]
        y = [block(v, m) for block, (v, m) in zip(self.temporal, scales)]
        for i in (0, 1):
            ratio = self.factors[i + 1] // self.factors[i]
            transferred, _ = down(y[i], scales[i][1], ratio)
            y[i + 1] = (y[i + 1] + self.bottom[i](transferred)) * scales[i + 1][1][:, :, None, None]
        for i in (1, 0):
            y[i] = (y[i] + self.top[i](up(y[i + 1], y[i].shape[1]))) * scales[i][1][:, :, None, None]
        aligned = [up(v, x.shape[1]) for v in y]
        gate = self.gate(torch.cat(aligned, -1)).softmax(-1)
        mixed = (torch.stack(aligned, -2) * gate[..., None]).sum(-2)
        return self.norm(x + mixed) * mask[:, :, None, None], gate


class HierarchicalCurveEncoder(nn.Module):
    def __init__(self, cell):
        super().__init__()
        self.cell = cell
        self.stem = nn.Conv1d(4, 32, 9, stride=4, padding=4)
        self.curve_blocks = nn.Sequential(CurveScaleBlock(single=cell == 'A3'),
                                          CurveScaleBlock(single=cell == 'A3'))
        self.pool = nn.AdaptiveAvgPool1d(8)
        self.patch_position = nn.Parameter(torch.zeros(1, 1, 8, 32))
        if cell in ('A2', 'A3'):
            self.interaction = CrossScaleInteraction(single=cell == 'A3')
        self.projection = nn.Sequential(nn.Linear(8 * 32 + 3, 128),
                                        nn.LayerNorm(128), nn.GELU())

    def forward(self, curves, physical, mask):
        b, k, c, length = curves.shape
        x = self.pool(self.curve_blocks(F.gelu(self.stem(curves.reshape(b * k, c, length)))))
        x = x.transpose(1, 2).reshape(b, k, 8, 32) + self.patch_position
        x = x * mask[:, :, None, None].to(x.dtype)
        reps = {'curve_patch': x}
        if hasattr(self, 'interaction'):
            x, gate = self.interaction(x, mask)
            reps['scale_gate'] = gate
            reps['interaction_patch'] = x
        z = self.projection(torch.cat([x.reshape(b, k, -1), physical], -1))
        return z * mask[:, :, None].to(z.dtype), reps


class N38Model(nn.Module):
    def __init__(self, cell, base):
        super().__init__()
        self.cell = cell
        self.base = base
        if cell != 'A0':
            self.base.cycle_encoder = HierarchicalCurveEncoder(cell)

    @property
    def query_positions(self):
        return self.base.query_positions

    def forward(self, curves, physical, mask, anchor):
        if self.cell == 'A0':
            z = self.base.cycle_encoder(curves, physical)
            reps = {}
        else:
            z, reps = self.base.cycle_encoder(curves, physical, mask)
        h = z + self.base.position[:, :curves.shape[1]]
        for block in self.base.history_blocks:
            h, _, _ = block(h, ~mask.bool())
        h = self.base.history_norm(h)
        w = mask[:, :, None].to(h.dtype)
        pooled = (h * w).sum(1) / w.sum(1).clamp_min(1)
        reps['history_pooled'] = pooled
        return self.base.direct_head(pooled) + anchor.float()[:, None], reps

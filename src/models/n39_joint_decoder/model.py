"""N39: future-coordinate decoding and explicit future-token interaction.

The original cycle encoder, four history blocks, pooling, anchor, query grid,
loss and evaluation stay intact. Future tokens contain predictions/features,
never future observations. No basis expansion or trajectory smoothing loss.
"""
import torch
from torch import nn


def coordinate_features(positions):
    # Index 99 is the observed anchor; index 100 is the first future cycle.
    h = (positions.float() - 99.).clamp_min(0)
    u = h / 4900.
    return torch.stack([u, u.square(), torch.log1p(h) / torch.log(h.new_tensor(4901.))], -1)


class FutureInteractionBlock(nn.Module):
    def __init__(self, width=96, heads=4, dropout=.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(2 * width, width))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        u = self.norm1(x)
        a, _ = self.attention(u, u, u, need_weights=False)
        x = x + self.dropout(a)
        return x + self.dropout(self.ffn(self.norm2(x)))


class HistoryConditionedImplicitDecoder(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        self.history_projection = nn.Linear(128, width)
        self.coordinate_embedding = nn.Sequential(nn.Linear(3, width), nn.GELU(), nn.Linear(width, width))
        self.history_film = nn.Linear(128, 2 * width)
        self.input_norm = nn.LayerNorm(width)
        self.node_norm = nn.LayerNorm(width)
        self.node_ffn = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(),
                                      nn.Dropout(.1), nn.Linear(2 * width, width))
        self.readout = nn.Linear(width, 1)

    def node_features(self, pooled, positions):
        c = self.history_projection(pooled)[:, None, :]
        e = self.coordinate_embedding(coordinate_features(positions))[None, :, :]
        gamma, beta = self.history_film(pooled).chunk(2, -1)
        x = self.input_norm(c + e)
        x = (1. + .1 * gamma.tanh()[:, None, :]) * x + beta[:, None, :]
        return x + self.node_ffn(self.node_norm(x))

    def decode_features(self, x):
        return self.readout(x).squeeze(-1)

    def forward(self, pooled, positions):
        return self.decode_features(self.node_features(pooled, positions))


class JointTrajectoryDecoder(HistoryConditionedImplicitDecoder):
    def __init__(self, width=96, blocks=2):
        super().__init__(width)
        self.joint_blocks = nn.ModuleList([FutureInteractionBlock(width) for _ in range(blocks)])

    def decode_features(self, x):
        for block in self.joint_blocks:
            x = block(x)
        return self.readout(x).squeeze(-1)


def enhanced_mlp(target_params):
    # All capacity participates in forward/backward. No dummy padding tensors.
    hidden1 = 384
    hidden2 = max(1, round((target_params - 129 * hidden1 - 128) / (hidden1 + 129)))
    return nn.Sequential(nn.Linear(128, hidden1), nn.GELU(), nn.Dropout(.1),
                         nn.Linear(hidden1, hidden2), nn.GELU(), nn.Dropout(.1),
                         nn.Linear(hidden2, 128))


class N39Model(nn.Module):
    def __init__(self, cell, base):
        super().__init__()
        self.cell = cell
        self.base = base
        if cell == 'D1':
            base.direct_head = HistoryConditionedImplicitDecoder()
        elif cell == 'D2':
            base.direct_head = JointTrajectoryDecoder()
        elif cell == 'D3':
            # Analytic parameter count: same width and two joint blocks as D2.
            base.direct_head = enhanced_mlp(234049)
        elif cell != 'D0':
            raise ValueError(cell)

    @property
    def query_positions(self):
        return self.base.query_positions

    def forward(self, curves, physical, mask, anchor):
        h = self.base.cycle_encoder(curves, physical) + self.base.position[:, :curves.shape[1]]
        for block in self.base.history_blocks:
            h, _, _ = block(h, ~mask.bool())
        h = self.base.history_norm(h)
        w = mask[:, :, None].to(h.dtype)
        pooled = (h * w).sum(1) / w.sum(1).clamp_min(1)
        if self.cell in ('D1', 'D2'):
            residual = self.base.direct_head(pooled, self.query_positions)
        else:
            residual = self.base.direct_head(pooled)
        return residual + anchor.float()[:, None], {'history_pooled': pooled}

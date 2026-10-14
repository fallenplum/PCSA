"""One N39 revision: coarse-trajectory-conditioned joint implicit refinement."""
import torch
from torch import nn
from .model import HistoryConditionedImplicitDecoder, FutureInteractionBlock


def trajectory_preview(coarse):
    left = torch.cat([coarse[:, :1], coarse[:, :-1]], 1)
    right = torch.cat([coarse[:, 1:], coarse[:, -1:]], 1)
    return torch.stack([coarse, coarse - left, right - coarse], -1)


class CoarseJointImplicitDecoder(nn.Module):
    def __init__(self, coarse_head):
        super().__init__()
        self.coarse = coarse_head
        self.implicit = HistoryConditionedImplicitDecoder()
        self.preview_embedding = nn.Linear(3, 96)
        self.joint_blocks = nn.ModuleList([FutureInteractionBlock()])
        nn.init.zeros_(self.implicit.readout.weight)
        nn.init.zeros_(self.implicit.readout.bias)

    def node_features(self, pooled, positions, coarse=None):
        if coarse is None:
            coarse = self.coarse(pooled)
        return self.implicit.node_features(pooled, positions) + self.preview_embedding(trajectory_preview(coarse))

    def decode_features(self, nodes):
        for block in self.joint_blocks:
            nodes = block(nodes)
        return self.implicit.readout(nodes).squeeze(-1)

    def forward(self, pooled, positions):
        coarse = self.coarse(pooled)
        return coarse + self.decode_features(self.node_features(pooled, positions, coarse))


class CoarseMatchedMLPDecoder(nn.Module):
    def __init__(self, coarse_head):
        super().__init__()
        self.coarse = coarse_head
        self.correction = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Dropout(.1),
                                        nn.Linear(256, 243), nn.GELU(), nn.Dropout(.1),
                                        nn.Linear(243, 128))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, pooled, positions):
        coarse = self.coarse(pooled)
        return coarse + self.correction(torch.cat([pooled, coarse], -1))


class N39RevisionModel(nn.Module):
    def __init__(self, cell, base):
        super().__init__()
        self.cell, self.base = cell, base
        if cell == 'D1R':
            base.direct_head = CoarseJointImplicitDecoder(base.direct_head)
        elif cell == 'D3R':
            base.direct_head = CoarseMatchedMLPDecoder(base.direct_head)
        else:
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
        return self.base.direct_head(pooled, self.query_positions) + anchor.float()[:, None], {'history_pooled': pooled}

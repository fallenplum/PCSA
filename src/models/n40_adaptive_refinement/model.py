"""Prefix-only conditional feature generation over the two N39 refiners.

No dataset IDs, target mask, future measurements or lifetime enter forward.
The original coarse head is registered once. All correction readouts start zero.
"""
import torch
from torch import nn
from src.models.n39_joint_decoder.model import coordinate_features
from src.models.n39_joint_decoder.revision import (
    CoarseJointImplicitDecoder, CoarseMatchedMLPDecoder, trajectory_preview)


class PrefixRouter(nn.Module):
    def __init__(self, hidden=8):
        super().__init__()
        self.history = nn.Linear(128, hidden)
        self.time = nn.Linear(3, hidden)
        self.logits = nn.Linear(hidden, 2)
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)

    def forward(self, pooled, positions):
        context = torch.tanh(self.history(pooled)[:, None, :]
                             + self.time(coordinate_features(positions))[None, :, :])
        return self.logits(context).softmax(-1)


class DualRefinementDecoder(nn.Module):
    def __init__(self, coarse_head, joint, mlp, dynamic):
        super().__init__()
        self.coarse = coarse_head
        # Reuse each N39 module, without registering two copies of the coarse head.
        self.implicit = joint.implicit
        self.preview_embedding = joint.preview_embedding
        self.joint_blocks = joint.joint_blocks
        self.mlp = mlp.correction
        self.dynamic = dynamic
        self.joint_scale = nn.Parameter(.02 * torch.randn(96))
        self.joint_shift = nn.Parameter(.02 * torch.randn(96))
        self.mlp_scale = nn.Parameter(.02 * torch.randn(243))
        self.mlp_shift = nn.Parameter(.02 * torch.randn(243))
        if dynamic:
            self.router = PrefixRouter()
        else:
            self.static_logits = nn.Parameter(torch.zeros(2))

    def gates(self, pooled, positions):
        if self.dynamic:
            return self.router(pooled, positions)
        return self.static_logits.softmax(-1)[None, None, :].expand(
            pooled.shape[0], positions.numel(), 2)

    def components(self, pooled, positions):
        coarse = self.coarse(pooled)
        gates = self.gates(pooled, positions)
        signed = 2. * gates - 1.
        nodes = self.implicit.node_features(pooled, positions)
        nodes = nodes + self.preview_embedding(trajectory_preview(coarse))
        gj = signed[..., :1]
        nodes = nodes * (1. + .1 * gj * self.joint_scale.tanh())
        nodes = nodes + .1 * gj * self.joint_shift.tanh()
        for block in self.joint_blocks:
            nodes = block(nodes)
        delta_joint = self.implicit.readout(nodes).squeeze(-1)
        # Routing changes the pre-GELU feature, rather than just its final value.
        pre = self.mlp[:4](torch.cat([pooled, coarse], -1))
        gm = signed[..., 1:]
        feature = pre[:, None, :] * (1. + .1 * gm * self.mlp_scale.tanh())
        feature = self.mlp[4](feature + .1 * gm * self.mlp_shift.tanh())
        # Share the dropout mask across queries, as in the original vector MLP.
        feature = feature * self.mlp[5](torch.ones_like(pre))[:, None, :]
        delta_mlp = torch.einsum('bqd,qd->bq', feature, self.mlp[6].weight)
        delta_mlp = delta_mlp + self.mlp[6].bias
        return coarse, delta_joint, delta_mlp, gates

    def forward(self, pooled, positions):
        coarse, joint, mlp, gates = self.components(pooled, positions)
        return coarse + gates[..., 0] * joint + gates[..., 1] * mlp


def matched_correction(coarse_head, target_decoder_params):
    coarse_count = sum(p.numel() for p in coarse_head.parameters())
    hidden1 = 384
    hidden2 = round((target_decoder_params - coarse_count - 257 * hidden1 - 128)
                    / (hidden1 + 129))
    head = CoarseMatchedMLPDecoder(coarse_head)
    head.correction = nn.Sequential(nn.Linear(256, hidden1), nn.GELU(), nn.Dropout(.1),
        nn.Linear(hidden1, hidden2), nn.GELU(), nn.Dropout(.1), nn.Linear(hidden2, 128))
    nn.init.zeros_(head.correction[-1].weight)
    nn.init.zeros_(head.correction[-1].bias)
    return head


class AdaptiveRefinementModel(nn.Module):
    def __init__(self, base, decoder):
        super().__init__()
        self.base = base
        base.direct_head = decoder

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
        residual = self.base.direct_head(pooled, self.query_positions)
        return residual + anchor.float()[:, None], {'history_pooled': pooled}

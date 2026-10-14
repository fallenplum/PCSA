"""N41 ablations of N40 E3; only the trajectory refinement decoder changes."""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from src.models.n39_joint_decoder.model import coordinate_features
from src.models.n39_joint_decoder.revision import trajectory_preview


class PointwiseQKV(nn.Module):
    """Exactly the MHA parameter shapes/count, without any token-to-token edge."""
    def __init__(self, attention):
        super().__init__()
        self.in_proj_weight = nn.Parameter(attention.in_proj_weight.detach().clone())
        self.in_proj_bias = nn.Parameter(attention.in_proj_bias.detach().clone())
        self.out_proj = copy.deepcopy(attention.out_proj)

    def forward(self, query, key, value, need_weights=False):
        q, k, v = F.linear(query, self.in_proj_weight, self.in_proj_bias).chunk(3, -1)
        u = torch.sigmoid(q * k / math.sqrt(q.shape[-1])) * v
        return self.out_proj(u), None


class NoPreviewDecoder(nn.Module):
    """Drop the joint coarse preview, keep the same active 3->96 projection."""
    def __init__(self, full):
        super().__init__()
        self.full = full

    def forward(self, pooled, positions):
        d = self.full
        coarse = d.coarse(pooled)
        gates = d.gates(pooled, positions)
        signed = 2 * gates - 1
        nodes = d.implicit.node_features(pooled, positions)
        # Coordinates replace the preview; no predicted SOH enters this input.
        nodes = nodes + d.preview_embedding(coordinate_features(positions))[None]
        nodes = nodes * (1 + .1 * signed[..., :1] * d.joint_scale.tanh())
        nodes = nodes + .1 * signed[..., :1] * d.joint_shift.tanh()
        for block in d.joint_blocks:
            nodes = block(nodes)
        joint = d.implicit.readout(nodes).squeeze(-1)
        pre = d.mlp[:4](torch.cat([pooled, coarse], -1))
        feat = pre[:, None] * (1 + .1 * signed[..., 1:] * d.mlp_scale.tanh())
        feat = d.mlp[4](feat + .1 * signed[..., 1:] * d.mlp_shift.tanh())
        feat = feat * d.mlp[5](torch.ones_like(pre))[:, None]
        mlp = torch.einsum('bqd,qd->bq', feat, d.mlp[6].weight) + d.mlp[6].bias
        return coarse + gates[..., 0] * joint + gates[..., 1] * mlp


class HomogeneousDecoder(nn.Module):
    """Independent, near-exact-capacity dual joint or dual vector-MLP control."""
    def __init__(self, coarse, branches, kind):
        super().__init__()
        self.coarse = coarse
        self.kind = kind
        self.branches = nn.ModuleList(branches)
        self.static_logits = nn.Parameter(torch.zeros(2))
        width = 96 if kind == 'joint' else 243
        self.scales = nn.ParameterList([nn.Parameter(.02 * torch.randn(width)) for _ in range(2)])
        self.shifts = nn.ParameterList([nn.Parameter(.02 * torch.randn(width)) for _ in range(2)])

    def forward(self, pooled, positions):
        coarse = self.coarse(pooled)
        weights = self.static_logits.softmax(-1)
        outputs = []
        for index, branch in enumerate(self.branches):
            signed = 2 * weights[index] - 1
            if self.kind == 'joint':
                x = branch.implicit.node_features(pooled, positions)
                x = x + branch.preview_embedding(trajectory_preview(coarse))
                x = x * (1 + .1 * signed * self.scales[index].tanh())
                x = x + .1 * signed * self.shifts[index].tanh()
                for block in branch.joint_blocks:
                    x = block(x)
                out = branch.implicit.readout(x).squeeze(-1)
            else:
                pre = branch.correction[:4](torch.cat([pooled, coarse], -1))
                x = pre * (1 + .1 * signed * self.scales[index].tanh())
                x = branch.correction[4](x + .1 * signed * self.shifts[index].tanh())
                x = branch.correction[5](x)
                out = branch.correction[6](x)
            outputs.append(out)
        return coarse + weights[0] * outputs[0] + weights[1] * outputs[1]


class FixedHalfDecoder(nn.Module):
    """Fix both fusion weights to .5; absent static modulation is not counted."""
    def __init__(self, full):
        super().__init__()
        self.coarse = full.coarse
        self.implicit = full.implicit
        self.preview_embedding = full.preview_embedding
        self.joint_blocks = full.joint_blocks
        self.mlp = full.mlp

    def forward(self, pooled, positions):
        coarse = self.coarse(pooled)
        x = self.implicit.node_features(pooled, positions)
        x = x + self.preview_embedding(trajectory_preview(coarse))
        for block in self.joint_blocks:
            x = block(x)
        joint = self.implicit.readout(x).squeeze(-1)
        mlp = self.mlp(torch.cat([pooled, coarse], -1))
        return coarse + .5 * joint + .5 * mlp

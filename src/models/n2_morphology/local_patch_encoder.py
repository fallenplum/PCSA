"""Shared 12 x 25 localized curve encoder; no target-dependent inputs."""
import torch
from torch import nn


class LocalPatchEncoder(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(100, 64), nn.GELU(), nn.LayerNorm(64))
        self.patch_position = nn.Parameter(torch.zeros(1, 12, 64))
        layer = nn.TransformerEncoderLayer(64, 4, 128, dropout, activation='gelu', batch_first=True, norm_first=True)
        self.interaction = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.pool_query = nn.Parameter(torch.zeros(1, 1, 64))
        nn.init.normal_(self.patch_position, std=0.02)
        nn.init.normal_(self.pool_query, std=0.02)

    def patchify(self, curves):
        b, k, c, length = curves.shape
        if (k, c, length) != (100, 4, 300):
            raise ValueError('N2 requires exactly [B,100,4,300] legal prefix curves')
        return curves.reshape(b, k, c, 12, 25).permute(0, 1, 3, 2, 4).contiguous()

    def forward(self, curves, type_embedding=None):
        patches = self.patchify(curves)
        b, k = curves.shape[:2]
        tokens = self.projection(patches.reshape(b * k, 12, 100)) + self.patch_position
        if type_embedding is not None:
            tokens = tokens + type_embedding.reshape(1, 1, 64)
        tokens = self.interaction(tokens)
        # Learned single-query attention pooling over localized morphology.
        weights = torch.softmax((tokens * self.pool_query).sum(-1) / 8.0, dim=-1)
        return (tokens * weights[..., None]).sum(1).reshape(b, k, 64)


class AbsoluteCycleEncoder(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.patch = LocalPatchEncoder(dropout)
        self.to_history = nn.Linear(64, 128)
        self.fusion = nn.Sequential(nn.Linear(129, 128), nn.LayerNorm(128), nn.GELU())
        self.last_diagnostics = None

    def forward(self, curves, physical):
        absolute = self.patch(curves)
        self.last_diagnostics = {'absolute': absolute.detach()}
        return self.fusion(torch.cat([self.to_history(absolute), physical[..., :1]], -1))

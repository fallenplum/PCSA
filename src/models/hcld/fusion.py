"""Health/horizon queries read all available evolution tokens."""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
from .regions import safe_attention
from .soh import query_grid


def masked_region_mean(tokens: torch.Tensor, valid: torch.Tensor):
    safe = torch.where(valid[..., None], tokens, torch.zeros_like(tokens))
    return safe.sum(1) / valid.sum(1).clamp_min(1).to(tokens.dtype)[:, None]


class HealthHorizonFusion(nn.Module):
    def __init__(self, quality=False, dropout=.1):
        super().__init__()
        self.query_mlp = nn.Sequential(nn.Linear(131, 64), nn.GELU(), nn.Linear(64, 64))
        self.key_projection = nn.Linear(64, 64)
        self.value_projection = nn.Linear(64, 64)
        self.output_projection = nn.Linear(64, 64)
        self.correction_mlp = nn.Sequential(nn.Linear(192, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1))
        nn.init.normal_(self.correction_mlp[-1].weight, std=1e-3)
        nn.init.zeros_(self.correction_mlp[-1].bias)
        if quality:
            self.b_raw = nn.Parameter(torch.tensor(math.log(math.expm1(1.))))
        else:
            self.register_parameter("b_raw", None)
        h = query_grid() - 99.
        self.register_buffer("horizon_features", torch.stack((h / 5000., torch.log1p(h) / math.log(5001.), h / (h + 100.)), -1))

    @property
    def beta(self):
        return F.softplus(self.b_raw) if self.b_raw is not None else 0.

    def forward(self, hS, tokens, valid, coverage):
        b = hS.shape[0]
        inp = torch.cat((hS[:, None, :].expand(b, 128, 128), self.horizon_features[None].expand(b, 128, 3)), -1)
        query = self.query_mlp(inp)
        q = query.reshape(b, 128, 4, 16).transpose(1, 2)
        keys = self.key_projection(tokens).reshape(b, 16, 4, 16).transpose(1, 2)
        values = self.value_projection(tokens).reshape(b, 16, 4, 16).transpose(1, 2)
        logits = (q @ keys.transpose(-1, -2)) / 4.
        if self.b_raw is not None:
            logits = logits + self.beta * coverage.clamp_min(1e-3).log()[:, None, None, :]
        weights = safe_attention(logits, valid[:, None, None, :])
        attended = self.output_projection((weights @ values).transpose(1, 2).reshape(b, 128, 64))
        correction = self.correction_mlp(torch.cat((query, attended, query * attended), -1))[..., 0]
        correction = torch.where(valid.any(-1)[:, None], correction, torch.zeros_like(correction))
        return correction, weights


class RAWAnchorHead(nn.Module):
    def __init__(self, dropout=.1):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 128))

    def forward(self, tokens, valid, anchor):
        return self.head(masked_region_mean(tokens, valid)) + anchor[:, None]


class ConcatenationHead(nn.Module):
    def __init__(self, dropout=.1):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(192, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 128))

    def forward(self, hS, tokens, valid, anchor):
        return self.head(torch.cat((hS, masked_region_mean(tokens, valid)), -1)) + anchor[:, None]

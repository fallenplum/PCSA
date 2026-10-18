"""Multi-key content reading and its active-capacity fixed-region control."""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class RegionOutput:
    tokens: torch.Tensor       # B,100,16,64
    valid: torch.Tensor        # B,100,16
    coverage: torch.Tensor     # B,100,16; measured observed coverage
    attention: torch.Tensor    # B,100,2,4,8,15


def safe_attention(logits: torch.Tensor, key_valid: torch.Tensor) -> torch.Tensor:
    """Zero for empty rows; no all-minus-infinity softmax is evaluated."""
    valid = torch.broadcast_to(key_valid, logits.shape)
    any_key = valid.any(-1, keepdim=True)
    masked = logits.masked_fill(~valid, float("-inf"))
    safe_logits = torch.where(any_key, masked, torch.zeros_like(masked))
    weights = safe_logits.softmax(-1)
    return torch.where(valid & any_key, weights, torch.zeros_like(weights))


def attention_diagnostics(attention: torch.Tensor, tokens: torch.Tensor, valid: torch.Tensor):
    a = attention.detach()
    rows = a.sum(-1) > 0
    entropy = -(a * a.clamp_min(1e-12).log()).sum(-1)
    entropy_mean = entropy[rows].mean() if rows.any() else a.new_zeros(())
    # Correlation is across representation channels of each valid region pair.
    z = tokens.detach()
    centered = z - z.mean(-1, keepdim=True)
    scale = centered.square().sum(-1).sqrt()
    normalized = centered / scale.clamp_min(1e-12)[..., None]
    correlations = normalized @ normalized.transpose(-1, -2)
    pair = valid[..., :, None] & valid[..., None, :] & (scale > 1e-12)[..., :, None] & (scale > 1e-12)[..., None, :]
    upper = torch.ones((16, 16), device=z.device, dtype=torch.bool).triu(1)
    pair = pair & upper
    corr_mean = correlations[pair].mean() if pair.any() else z.new_zeros(())
    return {"region_attention_entropy": entropy_mean, "region_correlation": corr_mean,
            "region_attention_valid_rows": rows.sum(), "region_valid_fraction": valid.float().mean()}


class ContentRegionReader(nn.Module):
    def __init__(self, quality: bool = False):
        super().__init__()
        self.region_queries = nn.Parameter(torch.empty(2, 8, 64))
        nn.init.normal_(self.region_queries, std=.02)
        self.query_projection = nn.Linear(64, 64, bias=False)
        self.key_projection = nn.Linear(64, 64, bias=False)
        self.value_projection = nn.Linear(64, 64, bias=False)
        self.output_projection = nn.Linear(64, 64, bias=False)
        if quality:
            self.b_raw = nn.Parameter(torch.tensor(math.log(math.expm1(1.))))
        else:
            self.register_parameter("b_raw", None)

    @property
    def beta(self):
        return F.softplus(self.b_raw) if self.b_raw is not None else 0.

    def forward(self, tokens: torch.Tensor, coverage: torch.Tensor, valid: torch.Tensor):
        b, k, p, j, d = tokens.shape
        if (k, p, j, d) != (100, 2, 15, 64) or coverage.shape != tokens.shape[:-1] or valid.shape != coverage.shape:
            raise ValueError("Region reading requires phase-local 15-key,64-dim patches")
        q = self.query_projection(self.region_queries).reshape(2, 8, 4, 16).permute(0, 2, 1, 3)
        keys = self.key_projection(tokens).reshape(b, k, p, j, 4, 16).permute(0, 1, 2, 4, 3, 5)
        values = self.value_projection(tokens).reshape(b, k, p, j, 4, 16).permute(0, 1, 2, 4, 3, 5)
        logits = (q[None, None] @ keys.transpose(-1, -2)) / 4.
        if self.b_raw is not None:
            logits = logits + self.beta * coverage.clamp_min(1e-3).log()[:, :, :, None, None, :]
        weights = safe_attention(logits, valid[:, :, :, None, None, :])
        read = (weights @ values).permute(0, 1, 2, 4, 3, 5).reshape(b, k, p, 8, 64)
        read = self.output_projection(read)  # Deliberately no query residual and no output bias.
        phase_valid = valid.any(-1)
        region_valid = phase_valid[..., None].expand(b, k, p, 8)
        read = torch.where(region_valid[..., None], read, torch.zeros_like(read))
        measured_coverage = coverage.mean(-1)[..., None].expand(b, k, p, 8)
        return RegionOutput(read.reshape(b, k, 16, 64), region_valid.reshape(b, k, 16),
                            measured_coverage.reshape(b, k, 16), weights)


def fixed_region_weights() -> torch.Tensor:
    centers = torch.linspace(0., 14., 8)
    width = centers[1] - centers[0]
    weights = (1. - (torch.arange(15)[None, :] - centers[:, None]).abs() / width).clamp_min(0.)
    return weights / weights.sum(-1, keepdim=True)


class FixedRegionReader(nn.Module):
    """Fixed triangular regions, with a fully used MLP capacity compensation.

    Content attention without quality has 17,408 parameters. This residual MLP
    and channel scale have 17,414 (six more, 0.035%); all enter the forward path.
    """
    def __init__(self):
        super().__init__()
        self.register_buffer("weights", fixed_region_weights())
        self.compensation = nn.Sequential(nn.Linear(64, 134), nn.GELU(), nn.Linear(134, 64))
        self.scale = nn.Parameter(torch.ones(64))

    def forward(self, tokens: torch.Tensor, coverage: torch.Tensor, valid: torch.Tensor):
        b, k, p, j, d = tokens.shape
        raw_weights = self.weights[None, None, None] * valid[..., None, :]
        denom = raw_weights.sum(-1, keepdim=True)
        weights = raw_weights / denom.clamp_min(1e-12)
        read = weights @ tokens
        region_valid = denom[..., 0] > 0
        read = read + self.compensation(read) * self.scale
        read = torch.where(region_valid[..., None], read, torch.zeros_like(read))
        cov = (self.weights[None, None, None] * coverage[..., None, :]).sum(-1)
        attention = weights[:, :, :, None].expand(b, k, p, 4, 8, j)
        return RegionOutput(read.reshape(b, k, 16, d), region_valid.reshape(b, k, 16),
                            cov.reshape(b, k, 16), attention)

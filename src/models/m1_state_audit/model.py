"""M1 controls. Official SSD scan remains mandatory, including the reset control.

AuditSplitMamba2 forward is adapted from state-spaces/mamba's Mamba2 forward,
Copyright (c) 2024, Tri Dao, licensed under Apache-2.0. Modifications: shared
contiguous conv input, restricted configuration, optional scan-only seq_idx.
See THIRD_PARTY_M1.md and licenses/MAMBA_APACHE_2_0.txt.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange
from mamba_ssm.modules.mamba2 import Mamba2
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
from causal_conv1d import causal_conv1d_fn
from src.models.m0_anchored_mamba2 import M0Model
from src.models.m0_anchored_mamba2.model import M0Output, validate_mask


def trend_features(prefix):
    """Exact N13 three-channel transform in encoded SOH, at forecast origin K100."""
    if prefix.shape[1] != 100: raise ValueError("requires visible K100 SOH")
    def slope(start, stop):
        y = prefix[:, start:stop].float()
        x = torch.arange(stop - start, device=y.device, dtype=y.dtype)
        x = x - x.mean()
        return ((y - y.mean(1, keepdim=True)) * x).sum(1) / (x.square().sum() + 1e-8)
    recent, medium, previous = slope(80, 100), slope(50, 100), slope(60, 80)
    return torch.stack((recent * 1000, medium * 1000, (recent - previous) * 1000), -1)


class AuditSplitMamba2(Mamba2):
    """Common official nonfused path with an explicit convolution input layout.

    Adapted from Apache-2.0 licensed official Mamba2 nonfused forward. The
    general cache/distributed/partial-SSM branches are explicitly unsupported.
    A contiguous channel-first convolution input avoids the packed projection
    stride incompatibility in causal-conv1d 1.7. Normal and reset variants use
    this exact path; only the scan sequence identifiers differ.
    """
    reset_ssm = False
    def forward(self, u, inference_params=None, **kwargs):
        if inference_params is not None or kwargs or self.process_group is not None:
            raise ValueError("M1 supports ordinary full-prefix audit only")
        if not (self.d_ssm == self.d_inner and self.rmsnorm and not self.D_has_hdim):
            raise ValueError("unexpected official Mamba configuration")
        projected = self.in_proj(u)
        z, xbc, dt = torch.split(projected, [self.d_ssm, self.d_ssm + 2 * self.ngroups * self.d_state, self.nheads], -1)
        xbc = causal_conv1d_fn(xbc.transpose(1, 2).contiguous(), rearrange(self.conv1d.weight, "d 1 w -> d w"),
            bias=self.conv1d.bias, activation=self.activation).transpose(1, 2)
        x, b, c = torch.split(xbc, [self.d_ssm, self.ngroups * self.d_state, self.ngroups * self.d_state], -1)
        reset_ids = (torch.arange(u.shape[1], device=u.device, dtype=torch.int32)[None].expand(u.shape[0], -1).contiguous()
            if self.reset_ssm else None)
        dt_kwargs = {} if self.dt_limit == (0., float("inf")) else {"dt_limit": self.dt_limit}
        y = mamba_chunk_scan_combined(rearrange(x, "b l (h p) -> b l h p", p=self.headdim), dt,
            -torch.exp(self.A_log.float()), rearrange(b, "b l (g n) -> b l g n", g=self.ngroups),
            rearrange(c, "b l (g n) -> b l g n", g=self.ngroups), chunk_size=self.chunk_size,
            D=self.D, z=None, dt_bias=self.dt_bias, dt_softplus=True, seq_idx=reset_ids, **dt_kwargs)
        y = self.norm(rearrange(y, "b l h p -> b l (h p)"), z)
        return self.out_proj(y)


class ResetOnlyMamba2(AuditSplitMamba2):
    """Keep continuous local convolution; reset only official SSD each cycle."""
    reset_ssm = True


class TokenBlock(nn.Module):
    def __init__(self, hidden, local=False):
        super().__init__(); self.norm = nn.LayerNorm(128)
        self.conv = nn.Conv1d(128, 128, 4, groups=128) if local else None
        self.ff = nn.Sequential(nn.Linear(128, hidden), nn.GELU(), nn.Dropout(.1), nn.Linear(hidden, 128))
        self.drop = nn.Dropout(.1)
    def forward(self, x):
        h = self.norm(x)
        if self.conv is not None: h = F.gelu(self.conv(F.pad(h.transpose(1, 2), (3, 0))).transpose(1, 2))
        return x + self.drop(self.ff(h))


class TokenStack(nn.Module):
    def __init__(self, hidden, local=False):
        super().__init__(); self.blocks = nn.ModuleList([TokenBlock(hidden, local) for _ in range(4)])
        self.norm = nn.LayerNorm(128)
    def forward(self, x, mask):
        validate_mask(mask); weight = mask.unsqueeze(-1); x = torch.where(weight, x, 0.)
        for block in self.blocks: x = torch.where(weight, block(x), 0.)
        return torch.where(weight, self.norm(x), 0.)


class TrendReadout(nn.Module):
    def __init__(self, multiplicative=False):
        super().__init__(); self.multiplicative = multiplicative
        self.body = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Dropout(.1))
        self.output = nn.Linear(16, 256)
        nn.init.zeros_(self.output.weight); nn.init.zeros_(self.output.bias)
    def forward(self, h, trend):
        a, b = self.output(self.body(trend.to(h.dtype))).chunk(2, -1)
        # Both controls have two active feature branches. Only the first
        # branch's interaction with the pooled representation differs.
        return h + ((a * h if self.multiplicative else a) + torch.tanh(b)) / 2**.5


class M1Model(nn.Module):
    def __init__(self, variant, capacity):
        super().__init__(); self.variant = variant; self.base = M0Model("R2")
        saved_rng = torch.get_rng_state()
        if variant == "TOKEN_MLP": self.base.mamba = TokenStack(capacity[variant], False)
        elif variant == "LOCAL_CONV": self.base.mamba = TokenStack(capacity[variant], True)
        else:
            for block in self.base.mamba.blocks:
                block.mixer.use_mem_eff_path = False
                block.mixer.__class__ = ResetOnlyMamba2 if variant == "R2_NO_SSM" else AuditSplitMamba2
                if variant == "R2_NO_SSM":
                    # Per-cycle reset makes A_log causally inactive (16 values).
                    block.mixer.A_log.requires_grad_(False)
        self.adapter = TrendReadout(variant.startswith("FILM")) if variant.startswith(("ADD", "FILM")) else None
        torch.set_rng_state(saved_rng)
    @property
    def query_positions(self): return self.base.query_positions
    def encode_history(self, *args): return self.base.encode_history(*args)
    def forward(self, curves, physical, mask, prefix, feature_override=None):
        validate_mask(mask)
        if not mask[:, 99].all(): raise ValueError("SOH100 must be observable")
        history = self.encode_history(curves, physical, mask)
        weight = mask.unsqueeze(-1).to(history.dtype)
        pooled = (history * weight).sum(1) / weight.sum(1).clamp_min(1)
        if self.adapter is not None:
            features = trend_features(prefix) if feature_override is None else feature_override
            if self.variant.endswith("ZERO"): features = torch.zeros_like(features)
            pooled = self.adapter(pooled, features)
        return M0Output(self.base.core.direct_head(pooled) + prefix[:, 99, None].to(pooled.dtype), history)
    def full_trajectory(self, output): return self.base.full_trajectory(output)

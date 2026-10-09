"""M6 gate-information controls.

All four controls retain k=4 local mixing, the same reset SSD scan, and the
same anchored R2 graph.  The only changed path is how the post-SSM gate is
formed; capacity compensation is explicit and counted per mixer block.
"""
from __future__ import annotations
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from causal_conv1d import causal_conv1d_fn
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
from src.models.m0_anchored_mamba2 import M0Model
from src.models.m4_local_mixing.model import compensator

VARIANTS = ("DYNAMIC_SILU", "STATIC_SILU", "DYNAMIC_SIGMOID", "NO_GATE_MLP")


def spec(name):
    if name not in VARIANTS:
        raise ValueError(name)
    return {
        "dynamic": name in ("DYNAMIC_SILU", "DYNAMIC_SIGMOID"),
        "activation": "sigmoid" if name == "DYNAMIC_SIGMOID" else "silu",
        "gate": name != "NO_GATE_MLP",
    }


class GateInformationMixer(nn.Module):
    def __init__(self, original, variant, layer):
        super().__init__()
        self.variant, self.control = variant, spec(variant)
        self.d_ssm, self.d_state = original.d_ssm, original.d_state
        self.nheads, self.headdim, self.chunk_size = original.nheads, original.headdim, original.chunk_size
        assert (self.d_ssm, self.d_state, self.nheads, original.ngroups) == (256, 64, 4, 1)
        rows = list(range(644)) if self.control["dynamic"] else list(range(256, 644))
        self.in_proj = nn.Linear(128, len(rows), bias=False)
        with torch.no_grad():
            self.in_proj.weight.copy_(original.in_proj.weight[rows])
        self.conv_weight = nn.Parameter(original.conv1d.weight[:, 0].detach().clone())
        self.conv_bias = nn.Parameter(original.conv1d.bias.detach().clone())
        self.A_log = nn.Parameter(original.A_log.detach().clone(), requires_grad=False)
        self.D = nn.Parameter(original.D.detach().clone())
        self.dt_bias = nn.Parameter(original.dt_bias.detach().clone())
        self.norm, self.out_proj = copy.deepcopy(original.norm), copy.deepcopy(original.out_proj)
        self.compensator = None
        if variant == "STATIC_SILU":
            # 256 static gate coordinates + 2*128*127 MLP weights = 32,768.
            self.static_z = nn.Parameter(torch.zeros(256))
            self.compensator = compensator(127, torch.initial_seed() + 700004 + 100 * layer)
        elif variant == "NO_GATE_MLP":
            # Remove the 256*128 z projection and replace it exactly.
            self.compensator = compensator(128, torch.initial_seed() + 700004 + 100 * layer)
        assert self.active_gate_compensation() == (0 if self.control["dynamic"] else 32768)

    def active_gate_compensation(self):
        if self.variant == "STATIC_SILU":
            return self.static_z.numel() + sum(p.numel() for p in self.compensator.parameters())
        if self.variant == "NO_GATE_MLP":
            return sum(p.numel() for p in self.compensator.parameters())
        return 0

    def terms(self, u):
        if self.control["dynamic"]:
            z, xbc, dt = self.in_proj(u).split([256, 384, 4], -1)
        else:
            xbc, dt = self.in_proj(u).split([384, 4], -1)
            z = None
        xbc = causal_conv1d_fn(xbc.transpose(1, 2).contiguous(), self.conv_weight,
                               bias=self.conv_bias, activation="silu").transpose(1, 2)
        b, c = xbc[:, :, 256:].split(64, -1)
        return z, xbc[:, :, :256], b, c, F.softplus((dt + self.dt_bias).float())

    def forward(self, u, inference_params=None, **kwargs):
        if inference_params is not None or kwargs:
            raise ValueError("M6 is a full-prefix development audit only")
        z, x, b, c, delta = self.terms(u)
        seq = torch.arange(u.shape[1], device=u.device, dtype=torch.int32)[None].expand(u.shape[0], -1).contiguous()
        y = mamba_chunk_scan_combined(x.reshape(*x.shape[:2], 4, 64), delta,
            -torch.exp(self.A_log.float()), b[:, :, None], c[:, :, None],
            chunk_size=self.chunk_size, D=self.D, z=None, dt_bias=None,
            dt_softplus=False, seq_idx=seq).flatten(-2)
        if self.variant == "DYNAMIC_SILU":
            result = self.out_proj(self.norm(y, z))
        elif self.variant == "DYNAMIC_SIGMOID":
            # The installed RMSNormGated always applies SiLU internally;
            # passing z=None and gating before ordinary RMSNorm isolates the
            # activation while keeping the original projected gate capacity.
            result = self.out_proj(self.norm(y * torch.sigmoid(z), None))
        elif self.variant == "STATIC_SILU":
            result = self.out_proj(self.norm(y, self.static_z.expand_as(y)))
        else:
            result = self.out_proj(self.norm(y, None))
        if self.compensator is not None:
            result = result + self.compensator(u)
        return result


class M6Model(nn.Module):
    def __init__(self, variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.base = M0Model("R2")
        rng = torch.get_rng_state()
        for i, block in enumerate(self.base.mamba.blocks):
            block.mixer = GateInformationMixer(block.mixer, variant, i)
        torch.set_rng_state(rng)

    def forward(self, *args):
        return self.base(*args)

    def full_trajectory(self, output):
        return self.base.full_trajectory(output)

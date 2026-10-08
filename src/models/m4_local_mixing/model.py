"""Retrained, capacity-matched local Mamba2 mechanism controls.

All variants retain the official SSD kernel with a separate sequence ID for
every cycle. The scan-only reset adaptation follows the Apache-2.0 M1 code;
see THIRD_PARTY_M1.md and licenses/MAMBA_APACHE_2_0.txt.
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

VARIANTS = tuple(f"L{l}_B{b}_D{d}" for l in (1, 0) for b in (1, 0) for d in (1, 0)) + ("BC_ADD", "DELTA_SIGMOID")


def spec(variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    if variant in ("BC_ADD", "DELTA_SIGMOID"):
        return {"local": True, "bc": "add" if variant == "BC_ADD" else "product",
                "delta": "sigmoid" if variant == "DELTA_SIGMOID" else "selective"}
    l, b, d = (int(s[1]) for s in variant.split("_"))
    return {"local": bool(l), "bc": "product" if b else "static",
            "delta": "selective" if d else "static"}


def compensator(hidden, seed):
    # Component-specific RNG preserves common compensators across the factorial.
    with torch.random.fork_rng(devices=[]):
        mlp = nn.Sequential(nn.Linear(128, hidden, bias=False), nn.SiLU(),
                            nn.Linear(hidden, 128, bias=False))
        # A local CPU generator never reseeds CUDA training dropout. This also
        # reproduces the V1 CPU weight draws without its global manual_seed.
        generator = torch.Generator(device="cpu").manual_seed(seed)
        for layer in (mlp[0], mlp[2]):
            nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5), generator=generator)
        return mlp


class LocalSelectiveMixer(nn.Module):
    def __init__(self, original, variant, layer):
        super().__init__()
        self.control = spec(variant)
        self.d_ssm, self.d_state = original.d_ssm, original.d_state
        self.nheads, self.headdim = original.nheads, original.headdim
        self.chunk_size = original.chunk_size
        assert self.d_ssm == 256 and self.d_state == 64 and self.nheads == 4
        assert original.ngroups == 1 and original.rmsnorm and not original.D_has_hdim
        dynamic_bc = self.control["bc"] != "static"
        dynamic_dt = self.control["delta"] != "static"
        rows = list(range(512))
        if dynamic_bc:
            rows += list(range(512, 640))
        if dynamic_dt:
            rows += list(range(640, 644))
        self.in_proj = nn.Linear(128, len(rows), bias=False)
        with torch.no_grad():
            self.in_proj.weight.copy_(original.in_proj.weight[rows])
        channels = 384 if dynamic_bc else 256
        self.conv_weight = nn.Parameter(original.conv1d.weight[:channels, 0].detach().clone() if self.control["local"]
                                        else original.conv1d.weight[:channels, 0, -1:].detach().clone())
        self.conv_bias = nn.Parameter(original.conv1d.bias[:channels].detach().clone())
        self.A_log = nn.Parameter(original.A_log.detach().clone(), requires_grad=False)
        self.D = nn.Parameter(original.D.detach().clone())
        self.dt_bias = nn.Parameter(original.dt_bias.detach().clone())
        self.norm, self.out_proj = copy.deepcopy(original.norm), copy.deepcopy(original.out_proj)
        self.compensators = nn.ModuleDict()
        seed = torch.initial_seed() + 100000 + 100 * layer
        if not self.control["local"]:
            # k4->k1 loses 3*channels parameters. h4 is fixed without labels.
            self.compensators["local"] = compensator(4, seed + 1)
        if not dynamic_bc:
            # Scalar static gain avoids pretending 128 constant B/C coordinates
            # have 128 independent degrees of freedom when only their dot matters.
            zero_bc = F.silu(original.conv1d.bias[256:].detach())
            self.bc_gain = nn.Parameter((zero_bc[:64] * zero_bc[64:]).sum().reshape(1))
            self.compensators["bc"] = compensator(66, seed + 2)
        if not dynamic_dt:
            self.compensators["delta"] = compensator(2, seed + 3)

    def terms(self, u):
        dynamic_bc = self.control["bc"] != "static"
        dynamic_dt = self.control["delta"] != "static"
        sizes = [256, 384 if dynamic_bc else 256] + ([4] if dynamic_dt else [])
        pieces = self.in_proj(u).split(sizes, -1)
        z, xbc = pieces[:2]
        if self.control["local"]:
            xbc = causal_conv1d_fn(xbc.transpose(1, 2).contiguous(), self.conv_weight,
                                  bias=self.conv_bias, activation="silu").transpose(1, 2)
        else:
            xbc = F.silu(xbc * self.conv_weight[:, 0] + self.conv_bias)
        x = xbc[:, :, :256]
        if self.control["bc"] == "product":
            b, c = xbc[:, :, 256:].split(64, -1)
        else:
            if dynamic_bc:
                bb, cc = xbc[:, :, 256:].split(64, -1)
                # All projected coordinates are active; no B*C bilinear product.
                gain = (F.silu(bb) + F.silu(cc)).sum(-1, keepdim=True) / (128 ** .5)
            else:
                gain = self.bc_gain.to(x.dtype).expand(*x.shape[:2], 1)
            zeros = torch.zeros(*x.shape[:2], 63, device=x.device, dtype=x.dtype)
            b = torch.cat((gain, zeros), -1)
            c = torch.cat((torch.ones_like(gain), zeros), -1)
        if not dynamic_dt:
            dt = self.dt_bias.expand(*x.shape[:2], 4)
        else:
            dt = pieces[2] + self.dt_bias
        delta = torch.sigmoid(dt.float()) if self.control["delta"] == "sigmoid" else F.softplus(dt.float())
        return z, x, b, c, delta

    def forward(self, u, inference_params=None, **kwargs):
        if inference_params is not None or kwargs:
            raise ValueError("M4 is full-prefix development audit only")
        z, x, b, c, delta = self.terms(u)
        seq = torch.arange(u.shape[1], device=u.device, dtype=torch.int32)[None].expand(u.shape[0], -1).contiguous()
        y = mamba_chunk_scan_combined(x.reshape(*x.shape[:2], 4, 64), delta,
            -torch.exp(self.A_log.float()), b[:, :, None], c[:, :, None],
            chunk_size=self.chunk_size, D=self.D, z=None, dt_bias=None,
            dt_softplus=False, seq_idx=seq)
        result = self.out_proj(self.norm(y.flatten(-2), z))
        for mlp in self.compensators.values():
            result = result + mlp(u)
        return result


class M4Model(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.base = M0Model("R2")
        rng = torch.get_rng_state()
        for i, block in enumerate(self.base.mamba.blocks):
            block.mixer = LocalSelectiveMixer(block.mixer, variant, i)
        torch.set_rng_state(rng)

    def forward(self, *args):
        return self.base(*args)

    def full_trajectory(self, output):
        return self.base.full_trajectory(output)

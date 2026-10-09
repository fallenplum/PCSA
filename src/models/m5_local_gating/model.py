"""Local x z-gating audit, retrained controls on the frozen M4 reset scan.

Gated RMSNorm is RMSNorm(y * SiLU(z)); ungated is the SAME official
normalization kernel with z=None. This does not ablate RMSNorm itself.
"""
import torch
from torch import nn
from torch.nn import functional as F
from causal_conv1d import causal_conv1d_fn
from src.models.m0_anchored_mamba2 import M0Model
from src.models.m4_local_mixing.model import LocalSelectiveMixer, compensator

VARIANTS = ("A", "B", "C", "D")


def spec(variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    return {"local": variant in ("A", "C"), "z_gate": variant in ("A", "B"),
            "bc": "product", "delta": "selective"}


class LocalGatingMixer(LocalSelectiveMixer):
    def __init__(self, original, variant, layer):
        control = spec(variant)
        super().__init__(original, "L1_B1_D1" if control["local"] else "L0_B1_D1", layer)
        self.gate_enabled = control["z_gate"]
        assert not self.norm.norm_before_gate and self.norm.group_size == 256
        if not self.gate_enabled:
            # Remove all 256*128 z input weights. No dead trainable gate rows.
            projection = nn.Linear(128, 388, bias=False)
            with torch.no_grad():
                projection.weight.copy_(self.in_proj.weight[256:])
            self.in_proj = projection
            # Exactly replace 32,768 weights/block with a token-only MLP.
            self.compensators["gate"] = compensator(128, torch.initial_seed() + 100004 + 100 * layer)

    def terms(self, u):
        if self.gate_enabled:
            return super().terms(u)
        xbc, dt = self.in_proj(u).split([384, 4], -1)
        if self.control["local"]:
            xbc = causal_conv1d_fn(xbc.transpose(1, 2).contiguous(), self.conv_weight,
                                  bias=self.conv_bias, activation="silu").transpose(1, 2)
        else:
            xbc = F.silu(xbc * self.conv_weight[:, 0] + self.conv_bias)
        b, c = xbc[:, :, 256:].split(64, -1)
        return None, xbc[:, :, :256], b, c, F.softplus((dt + self.dt_bias).float())


class M5Model(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.base = M0Model("R2")
        rng = torch.get_rng_state()
        for i, block in enumerate(self.base.mamba.blocks):
            block.mixer = LocalGatingMixer(block.mixer, variant, i)
        torch.set_rng_state(rng)

    def forward(self, *args):
        return self.base(*args)

    def full_trajectory(self, output):
        return self.base.full_trajectory(output)

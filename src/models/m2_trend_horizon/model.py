"""N13 correction transferred to immutable anchored M1 backbones.

Correction dropout has a checkpointed independent RNG stream, preserving the
backbone's initialization and dropout path for audit of historical B0 reuse.
"""
import torch
from torch import nn
from src.models.m1_state_audit import M1Model, trend_features
from src.models.m0_anchored_mamba2.model import M0Output


class TrendCorrection(nn.Module):
    def __init__(self, input_dim=5, hidden_dim=32, dropout=.1):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.output = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.output.weight); nn.init.zeros_(self.output.bias)
    def forward(self, features):
        return self.output(self.body(features)).squeeze(-1)


class M2Model(nn.Module):
    def __init__(self, variant, seed):
        super().__init__()
        if variant not in ('B0', 'B1', 'B2', 'B3'): raise ValueError(variant)
        self.variant = variant; self.seed = seed
        self.base = M1Model('R2_SPLIT' if variant == 'B3' else 'R2_NO_SSM', {})
        saved = torch.get_rng_state()
        self.correction = None if variant == 'B0' else TrendCorrection()
        torch.set_rng_state(saved)
        self.register_buffer('query_tau', torch.linspace(0., 1., 128), persistent=False)
        self.correction_rng = None
    @property
    def query_positions(self): return self.base.query_positions
    def correction_features(self, prefix, dtype):
        trend = trend_features(prefix).to(dtype)
        if self.variant == 'B1': trend = torch.zeros_like(trend)
        tau = self.query_tau.to(dtype).unsqueeze(0).expand(prefix.shape[0], -1)
        return torch.cat((trend[:, None].expand(-1, 128, -1), torch.stack((tau, tau.square()), -1)), -1)
    def forward(self, curves, physical, mask, prefix):
        output = self.base(curves, physical, mask, prefix)
        if self.correction is None: return output
        features = self.correction_features(prefix, curves.dtype).reshape(-1, 5)
        if self.training:
            if curves.device.type != 'cuda': raise ValueError('formal training requires official CUDA kernels')
            device = curves.device.index
            if self.correction_rng is None:
                self.correction_rng = torch.Generator(device=curves.device).manual_seed(self.seed + 13000).get_state()
            with torch.random.fork_rng(devices=[device]):
                torch.cuda.set_rng_state(self.correction_rng, device)
                correction = self.correction(features)
                self.correction_rng = torch.cuda.get_rng_state(device)
        else:
            correction = self.correction(features)
        # Add to the immutable already-anchored M1 result. No anchor subtraction
        # or re-addition: zero correction retains bitwise FP16 baseline output.
        return M0Output(output.trajectory_queries + correction.reshape(prefix.shape[0], 128), output.history)
    def full_trajectory(self, output): return self.base.full_trajectory(output)

"""FE-ANCHOR: a disclosed task adaptation, NOT a bitwise official reproduction.

Uses observed SOH only. Shared time-function + centered learned time bases;
coefficients are inferred from all legal first-100 SOH observations. This is
included to confront the direct Function Encoder prior art, not claim novelty.
"""
from __future__ import annotations

import math
import torch
from torch import Tensor, nn
from .n46_model import infer_coefficients


class AnchoredTimeFE(nn.Module):
    def __init__(self, rank: int = 4, ridge: float = 1e-3) -> None:
        super().__init__()
        if rank < 1 or ridge <= 0:
            raise ValueError('Invalid rank or ridge')
        self.rank, self.ridge = rank, ridge
        self.mean_net = nn.Sequential(nn.Linear(3, 64), nn.Tanh(), nn.Linear(64, 64),
                                      nn.Tanh(), nn.Linear(64, 1))
        self.basis_net = nn.Sequential(nn.Linear(3, 64), nn.Tanh(), nn.Linear(64, 64),
                                       nn.Tanh(), nn.Linear(64, rank), nn.Tanh())

    @staticmethod
    def time_features(t: Tensor) -> Tensor:
        return torch.stack((t / 5000., torch.log1p(t) / math.log(5001.), t / (t + 100.)), -1)

    def forward(self, encoded_soh_prefix: Tensor, observed: Tensor) -> dict[str, Tensor]:
        if encoded_soh_prefix.ndim != 2 or encoded_soh_prefix.shape[1] != 100:
            raise ValueError('Need exactly the observed SOH prefix')
        mask = observed.bool() & torch.isfinite(encoded_soh_prefix)
        if not bool(mask[:, 99].all()):
            raise ValueError('Missing cycle-100 SOH')
        b = encoded_soh_prefix.shape[0]
        device = encoded_soh_prefix.device
        with torch.autocast(device_type=device.type, enabled=False):
            ts = torch.arange(1, 101, device=device, dtype=torch.float32)
            tq = torch.linspace(101, 5000, 128, device=device)
            x0 = self.time_features(ts[-1:])
            xs, xq = self.time_features(ts), self.time_features(tq)
            anchor = encoded_soh_prefix[:, 99].float()[:, None]
            mean_s = anchor + (self.mean_net(xs) - self.mean_net(x0)).T
            mean_q = anchor + (self.mean_net(xq) - self.mean_net(x0)).T
            a = ((self.basis_net(xs) - self.basis_net(x0)) / math.sqrt(self.rank))[None].expand(b, -1, -1)
            phi = ((self.basis_net(xq) - self.basis_net(x0)) / math.sqrt(self.rank))[None].expand(b, -1, -1)
            residual = torch.where(mask, encoded_soh_prefix.float() - mean_s.detach(), 0.)
            # The anchor row contains a deterministic zero, not an extra datum.
            mask = mask.clone(); mask[:, 99] = False
            c, info = infer_coefficients(a, residual, mask, torch.eye(100, device=device), self.ridge)
            return {'mean_queries': mean_q, 'mean_prefix': mean_s,
                    'adapted_queries': mean_q.detach() + torch.einsum('bqr,br->bq', phi, c),
                    'prefix_mask': mask, 'coefficients': c, 'diagnostics_df': info['effective_df']}

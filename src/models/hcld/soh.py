"""Observed-SOH direct baseline and fixed future-node coordinates."""
from __future__ import annotations
import torch
from torch import nn


def query_grid() -> torch.Tensor:
    """Zero-based floating record coordinates; the observed anchor is index 99."""
    return torch.linspace(100., 4999., 128, dtype=torch.float32)


def validate_soh(S: torch.Tensor, z100: torch.Tensor) -> torch.Tensor:
    if S.ndim != 2 or S.shape[1] != 100 or not S.is_floating_point():
        raise ValueError("S must be floating [B,100]")
    if z100.ndim == 2 and z100.shape[1] == 1:
        z100 = z100[:, 0]
    if z100.shape != (S.shape[0],) or not z100.is_floating_point():
        raise ValueError("z100 must be floating [B] or [B,1]")
    if S.device != z100.device or S.dtype != z100.dtype:
        raise ValueError("S and z100 must share device and floating dtype")
    if not torch.isfinite(S).all() or not torch.isfinite(z100).all():
        raise ValueError("Observed SOH and anchor must be finite")
    return z100


class SOHBranch(nn.Module):
    def __init__(self, dropout: float = .1):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(100, 128), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Linear(128, 128)

    def forward(self, S: torch.Tensor, z100: torch.Tensor):
        anchor = validate_soh(S, z100)
        features = self.encoder(S)
        return features, self.head(features) + anchor[:, None]

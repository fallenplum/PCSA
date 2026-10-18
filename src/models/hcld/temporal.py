"""Representation differences before record-position encoding; one shared encoder."""
from __future__ import annotations
import math
from dataclasses import dataclass
import torch
from torch import nn


def evolution_difference(Z: torch.Tensor, valid: torch.Tensor):
    safe = torch.where(valid[..., None], Z, torch.zeros_like(Z))
    delta_valid = torch.zeros_like(valid)
    delta_valid[:, 1:] = valid[:, 1:] & valid[:, :-1]
    delta = torch.zeros_like(safe)
    delta[:, 1:] = torch.where(delta_valid[:, 1:, :, None], safe[:, 1:] - safe[:, :-1],
                               torch.zeros_like(safe[:, 1:]))
    return safe, delta, delta_valid


def sinusoidal_records(length=100, dim=64):
    positions = torch.arange(length, dtype=torch.float32)[:, None]
    frequency = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.) / dim))
    out = torch.zeros(length, dim)
    out[:, 0::2] = torch.sin(positions * frequency)
    out[:, 1::2] = torch.cos(positions * frequency)
    return out


@dataclass
class TemporalOutput:
    tokens: torch.Tensor
    valid: torch.Tensor
    coverage: torch.Tensor
    delta: torch.Tensor
    delta_valid: torch.Tensor


class LocalTemporalEncoder(nn.Module):
    def __init__(self, dropout=.1):
        super().__init__()
        self.evolution_projection = nn.Sequential(nn.Linear(130, 64), nn.GELU())
        self.register_buffer("record_position", sinusoidal_records())
        layer = nn.TransformerEncoderLayer(64, 4, 128, dropout=dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.pool_projection = nn.Sequential(nn.Linear(128, 64), nn.GELU())

    def forward(self, Z: torch.Tensor, valid: torch.Tensor, coverage: torch.Tensor):
        b, k, r, d = Z.shape
        if (k, r, d) != (100, 16, 64) or valid.dtype != torch.bool or valid.shape != Z.shape[:-1]:
            raise ValueError("Temporal interface is [B,100,16,64] with bool validity")
        safe, delta, delta_valid = evolution_difference(Z, valid)
        features = self.evolution_projection(torch.cat((safe, delta, valid[..., None].to(Z.dtype),
                                                       delta_valid[..., None].to(Z.dtype)), -1))
        features = features + self.record_position[None, :, None, :]
        features = torch.where(valid[..., None], features, torch.zeros_like(features))
        sequences = features.permute(0, 2, 1, 3).reshape(b * r, k, d)
        sequence_valid = valid.permute(0, 2, 1).reshape(b * r, k)
        nonempty = sequence_valid.any(-1)
        encoded = torch.zeros_like(sequences)
        # Empty rows never enter attention (including in backward).
        if nonempty.any():
            encoded[nonempty] = self.encoder(sequences[nonempty], src_key_padding_mask=~sequence_valid[nonempty])
        count = sequence_valid.sum(-1).clamp_min(1).to(Z.dtype)
        mean = torch.where(sequence_valid[..., None], encoded, torch.zeros_like(encoded)).sum(1) / count[:, None]
        indices = torch.arange(k, device=Z.device)[None].expand(b * r, k)
        last_idx = torch.where(sequence_valid, indices, torch.zeros_like(indices)).max(-1).values
        last = encoded[torch.arange(b * r, device=Z.device), last_idx]
        pooled = self.pool_projection(torch.cat((mean, last), -1))
        pooled = torch.where(nonempty[:, None], pooled, torch.zeros_like(pooled))
        return TemporalOutput(pooled.reshape(b, r, d), nonempty.reshape(b, r),
                              coverage.mean(1), delta, delta_valid)

"""Phase-local VIQ patches; standardization belongs to source-only data code."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn


@dataclass
class PatchOutput:
    tokens: torch.Tensor
    coverage: torch.Tensor
    valid: torch.Tensor


def extract_patches(RAW: torch.Tensor, observed: torch.Tensor):
    if RAW.ndim != 5 or RAW.shape[1:] != (100, 2, 3, 150) or not RAW.is_floating_point():
        raise ValueError("RAW must be floating [B,100,2,3,150]")
    if observed.dtype != torch.bool or observed.shape != RAW.shape or observed.device != RAW.device:
        raise ValueError("observed must be bool, same device and shape as RAW")
    # NaN * zero is NaN: remove invalid values BEFORE any arithmetic.
    safe = torch.where(observed, RAW, torch.zeros((), device=RAW.device, dtype=RAW.dtype))
    if not torch.isfinite(safe).all():
        raise ValueError("Nonfinite value marked observed in RAW")
    b = RAW.shape[0]
    values = safe.reshape(b, 100, 2, 3, 15, 10).permute(0, 1, 2, 4, 3, 5).reshape(b, 100, 2, 15, 30)
    flags = observed.reshape(b, 100, 2, 3, 15, 10).permute(0, 1, 2, 4, 3, 5).reshape(b, 100, 2, 15, 30)
    coverage = flags.to(RAW.dtype).mean(-1)
    return values, coverage, flags.any(-1)


class VIQPatchEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(31, 64), nn.GELU(), nn.Linear(64, 64))
        self.phase_embedding = nn.Parameter(torch.empty(2, 64))
        self.position_embedding = nn.Parameter(torch.empty(15, 64))
        nn.init.normal_(self.phase_embedding, std=.02)
        nn.init.normal_(self.position_embedding, std=.02)

    def forward(self, RAW: torch.Tensor, observed: torch.Tensor) -> PatchOutput:
        values, coverage, valid = extract_patches(RAW, observed)
        tokens = self.project(torch.cat((values, coverage[..., None]), -1))
        tokens = tokens + self.phase_embedding[None, None, :, None] + self.position_embedding[None, None, None]
        tokens = torch.where(valid[..., None], tokens, torch.zeros_like(tokens))
        return PatchOutput(tokens, coverage, valid)

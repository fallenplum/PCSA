from __future__ import annotations

import torch
from torch import nn


class ZeroInitResidualAdapter(nn.Module):
    """The preregistered 512 -> 64 -> 128 readout adapter."""

    def __init__(self, d_model: int = 128, hidden: int = 64) -> None:
        super().__init__()
        self.in_proj = nn.Linear(4 * d_model, hidden)
        self.act = nn.GELU()
        self.out_proj = nn.Linear(hidden, d_model)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.act(self.in_proj(features)))


def adapter_output_is_zero(adapter: ZeroInitResidualAdapter) -> bool:
    return bool(
        torch.count_nonzero(adapter.out_proj.weight.detach()).item() == 0
        and torch.count_nonzero(adapter.out_proj.bias.detach()).item() == 0
    )

from __future__ import annotations

import torch
from torch import nn


class GlobalConvexHypothesisPool(nn.Module):
    """A learnable convex combination shared by all prediction hypotheses."""

    def __init__(self, initial_weights: torch.Tensor) -> None:
        super().__init__()
        weights = initial_weights.detach().float().clamp_min(1e-8)
        weights = weights / weights.sum()
        self.logits = nn.Parameter(weights.log())

    @property
    def weights(self) -> torch.Tensor:
        return torch.softmax(self.logits, dim=0)

    def forward(self, hypotheses: torch.Tensor) -> torch.Tensor:
        if hypotheses.shape[1] != len(self.logits):
            raise ValueError(
                f"expected {len(self.logits)} experts, got {hypotheses.shape[1]}"
            )
        shape = (1, -1, *([1] * (hypotheses.ndim - 2)))
        return (hypotheses * self.weights.view(shape)).sum(dim=1)

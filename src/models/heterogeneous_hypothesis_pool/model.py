from __future__ import annotations

import torch
from torch import nn


class GlobalConvexHypothesisPool(nn.Module):
    """Validation-calibrated convex pool of causal trajectory hypotheses."""

    def __init__(self, initial_weights: torch.Tensor) -> None:
        super().__init__()
        if initial_weights.ndim != 1 or len(initial_weights) < 2:
            raise ValueError("initial_weights must be a vector with at least two experts")
        weights = initial_weights.float().clamp_min(1e-8)
        weights = weights / weights.sum()
        self.logits = nn.Parameter(weights.log())

    @property
    def weights(self) -> torch.Tensor:
        return torch.softmax(self.logits, dim=0)

    def forward(self, hypotheses: torch.Tensor) -> torch.Tensor:
        if hypotheses.ndim < 2:
            raise ValueError("hypotheses must include batch and expert dimensions")
        if hypotheses.shape[1] != len(self.logits):
            raise ValueError(
                f"expected {len(self.logits)} experts, got {hypotheses.shape[1]}"
            )
        view_shape = [1, len(self.logits), *([1] * (hypotheses.ndim - 2))]
        return (hypotheses * self.weights.view(*view_shape)).sum(dim=1)


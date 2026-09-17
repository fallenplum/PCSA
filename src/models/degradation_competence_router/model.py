from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DegradationCompetenceRouter(nn.Module):
    """Correct and route heterogeneous trajectory hypotheses.

    The router never consumes family or dataset identifiers. It predicts a
    signed bias and a residual scale for every expert from causal degradation
    state and the experts' own trajectory hypotheses.
    """

    def __init__(
        self,
        input_dim: int,
        expert_count: int,
        output_anchor_count: int,
        correction_anchor_count: int = 32,
        hidden_dim: int = 96,
        dropout: float = 0.10,
        route_radius: float = 1.0,
        max_bias: float = 0.25,
        feature_mean: torch.Tensor | None = None,
        feature_std: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.expert_count = expert_count
        self.output_anchor_count = output_anchor_count
        self.correction_anchor_count = correction_anchor_count
        self.route_radius = route_radius
        self.max_bias = max_bias
        if feature_mean is None:
            feature_mean = torch.zeros(input_dim)
        if feature_std is None:
            feature_std = torch.ones(input_dim)
        self.register_buffer("feature_mean", feature_mean.float())
        self.register_buffer(
            "feature_std",
            feature_std.float().clamp_min(1e-6),
        )
        self.global_logits = nn.Parameter(torch.zeros(expert_count))
        self.base_log_scale = nn.Parameter(
            torch.full((expert_count,), -2.3)
        )
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                hidden_dim,
                2 * expert_count * correction_anchor_count,
            ),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def _expand(
        self,
        values: torch.Tensor,
        output_anchor_count: int,
    ) -> torch.Tensor:
        batch, experts, anchors = values.shape
        expanded = F.interpolate(
            values.reshape(batch * experts, 1, anchors),
            size=output_anchor_count,
            mode="linear",
            align_corners=True,
        )
        return expanded.reshape(batch, experts, output_anchor_count)

    def forward(
        self,
        predictions: torch.Tensor,
        gate_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        normalized = (gate_features - self.feature_mean) / self.feature_std
        raw = self.network(normalized).reshape(
            len(predictions),
            2,
            self.expert_count,
            self.correction_anchor_count,
        )
        output_anchor_count = predictions.shape[-1]
        bias = self.max_bias * torch.tanh(
            self._expand(raw[:, 0], output_anchor_count)
        )
        log_scale_delta = 1.5 * torch.tanh(
            self._expand(raw[:, 1], output_anchor_count)
        )
        log_scale = (
            self.base_log_scale.view(1, -1, 1) + log_scale_delta
        ).clamp(-5.0, 1.0)
        corrected = predictions - bias
        route_logits = (
            self.global_logits.view(1, -1, 1)
            - self.route_radius * log_scale
        )
        weights = torch.softmax(route_logits, dim=1)
        combined = (weights * corrected).sum(dim=1)
        return {
            "combined": combined,
            "corrected": corrected,
            "weights": weights,
            "bias": bias,
            "log_scale": log_scale,
            "log_scale_delta": log_scale_delta,
        }

    def regularization(self, output: dict[str, torch.Tensor]) -> torch.Tensor:
        bias = output["bias"]
        scale = output["log_scale_delta"]
        bias_smooth = (bias[..., 1:] - bias[..., :-1]).square().mean()
        scale_smooth = (scale[..., 1:] - scale[..., :-1]).square().mean()
        magnitude = bias.square().mean() + 0.02 * scale.square().mean()
        return bias_smooth + 0.25 * scale_smooth + 0.1 * magnitude

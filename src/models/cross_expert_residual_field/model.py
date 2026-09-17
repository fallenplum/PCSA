from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def masked_mape(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    target_real = target.float() * 0.2 + 0.8
    error = (prediction.float() - target.float()).abs() * 0.2
    if not mask.any():
        return prediction.sum() * 0.0
    return (error / target_real.clamp_min(0.01))[mask].mean()


class CrossExpertResidualField(nn.Module):
    """Route heterogeneous hypotheses at each forecast position.

    The final reliability and residual layers are zero initialized, so the
    untrained network exactly reproduces the fixed convex foundation prior.
    """

    def __init__(
        self,
        expert_count: int,
        representation_dim: int,
        physical_dim: int,
        anchor_count: int,
        base_weights: list[float],
        hidden_dim: int = 96,
        heads: int = 4,
        dropout: float = 0.1,
        router_radius: float = 1.0,
        max_residual: float = 0.05,
    ) -> None:
        super().__init__()
        if len(base_weights) != expert_count:
            raise ValueError("base weights must align with experts")
        weights = torch.tensor(base_weights, dtype=torch.float32)
        weights = weights / weights.sum()
        self.register_buffer("base_weights", weights)
        self.register_buffer("base_logits", weights.clamp_min(1e-6).log())
        positions = torch.linspace(0.0, 1.0, anchor_count)
        self.register_buffer("positions", positions)
        self.expert_count = expert_count
        self.anchor_count = anchor_count
        self.router_radius = router_radius
        self.max_residual = max_residual

        self.expert_projection = nn.Sequential(
            nn.LayerNorm(representation_dim + 4),
            nn.Linear(representation_dim + 4, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        expert_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.expert_mixer = nn.TransformerEncoder(
            expert_layer,
            num_layers=1,
            enable_nested_tensor=False,
        )
        self.physical_projection = nn.Sequential(
            nn.LayerNorm(physical_dim),
            nn.Linear(physical_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.position_projection = nn.Sequential(
            nn.Linear(3, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
        )
        self.geometry_projection = nn.Sequential(
            nn.LayerNorm(5),
            nn.Linear(5, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
        )
        router_width = hidden_dim * 2 + hidden_dim
        self.reliability = nn.Sequential(
            nn.LayerNorm(router_width),
            nn.Linear(router_width, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.reliability[-1].weight)
        nn.init.zeros_(self.reliability[-1].bias)

        residual_width = hidden_dim + hidden_dim // 2 + 3
        self.residual_field = nn.Sequential(
            nn.LayerNorm(residual_width),
            nn.Linear(residual_width, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        nn.init.zeros_(self.residual_field[-1].weight)
        nn.init.zeros_(self.residual_field[-1].bias)

    def _geometry(self, hypotheses: torch.Tensor) -> torch.Tensor:
        velocity = F.pad(hypotheses[..., 1:] - hypotheses[..., :-1], (1, 0))
        curvature = F.pad(velocity[..., 1:] - velocity[..., :-1], (1, 0))
        mean = hypotheses.mean(dim=1, keepdim=True)
        spread = hypotheses.std(dim=1, keepdim=True, unbiased=False)
        return torch.stack(
            [
                hypotheses,
                velocity,
                curvature,
                hypotheses - mean,
                spread.expand_as(hypotheses),
            ],
            dim=-1,
        )

    def forward(
        self,
        representations: torch.Tensor,
        physical_pattern: torch.Tensor,
        hypotheses: torch.Tensor,
        contexts: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        hypotheses = hypotheses.float()
        representation = representations.float()
        level_mean = hypotheses.mean(dim=-1)
        level_std = hypotheses.std(dim=-1, unbiased=False)
        slope = hypotheses[..., -1] - hypotheses[..., 0]
        variation = (hypotheses[..., 1:] - hypotheses[..., :-1]).abs().mean(dim=-1)
        expert_stats = torch.stack([level_mean, level_std, slope, variation], dim=-1)
        expert_tokens = self.expert_projection(
            torch.cat([representation, expert_stats], dim=-1)
        )
        expert_tokens = self.expert_mixer(expert_tokens)
        physical_token = self.physical_projection(physical_pattern.float())
        global_token = expert_tokens.mean(dim=1) + physical_token

        context_fraction = contexts.float().clamp(1.0, 100.0) / 100.0
        position = self.positions.view(1, self.anchor_count).expand(len(hypotheses), -1)
        lead = (position - context_fraction.unsqueeze(1)).clamp_min(0.0)
        position_features = torch.stack(
            [position, lead, context_fraction.unsqueeze(1).expand_as(position)], dim=-1
        )
        position_token = self.position_projection(position_features)
        geometry_token = self.geometry_projection(self._geometry(hypotheses))
        batch, experts, anchors, _ = geometry_token.shape
        router_input = torch.cat(
            [
                expert_tokens.unsqueeze(2).expand(-1, -1, anchors, -1),
                global_token.unsqueeze(1).unsqueeze(2).expand(-1, experts, anchors, -1),
                geometry_token,
                position_token.unsqueeze(1).expand(-1, experts, -1, -1),
            ],
            dim=-1,
        )
        delta_logits = self.router_radius * torch.tanh(
            self.reliability(router_input).squeeze(-1)
        )
        weights = torch.softmax(
            self.base_logits.view(1, experts, 1) + delta_logits,
            dim=1,
        )
        routed = (weights * hypotheses).sum(dim=1)
        base = (
            self.base_weights.view(1, experts, 1) * hypotheses
        ).sum(dim=1)
        spread = hypotheses.std(dim=1, unbiased=False)
        routed_velocity = F.pad(routed[:, 1:] - routed[:, :-1], (1, 0))
        residual_input = torch.cat(
            [
                global_token.unsqueeze(1).expand(-1, anchors, -1),
                position_token,
                routed.unsqueeze(-1),
                spread.unsqueeze(-1),
                routed_velocity.unsqueeze(-1),
            ],
            dim=-1,
        )
        residual = self.max_residual * torch.tanh(
            self.residual_field(residual_input).squeeze(-1)
        )
        prediction = routed + residual
        return {
            "prediction": prediction,
            "base_prediction": base,
            "routed_prediction": routed,
            "weights": weights,
            "residual": residual,
        }

    def objective(
        self,
        output: dict[str, torch.Tensor],
        target: torch.Tensor,
        mask: torch.Tensor,
        shrinkage_weight: float,
        smoothness_weight: float,
        residual_weight: float,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        task = masked_mape(output["prediction"], target, mask)
        base = self.base_weights.view(1, -1, 1)
        shrinkage = (output["weights"] - base).square().mean()
        smoothness = (
            output["weights"][..., 1:] - output["weights"][..., :-1]
        ).square().mean()
        residual = output["residual"].square().mean()
        loss = (
            task
            + shrinkage_weight * shrinkage
            + smoothness_weight * smoothness
            + residual_weight * residual
        )
        return loss, {
            "task": task.detach(),
            "shrinkage": shrinkage.detach(),
            "smoothness": smoothness.detach(),
            "residual": residual.detach(),
        }

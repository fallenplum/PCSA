from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


EVENT_NAMES = (
    "activation",
    "linear_fade",
    "knee",
    "late_acceleration",
    "recovery",
)


def masked_trajectory_mape(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """MAPE in physical SOH coordinates for normalized trajectories."""
    target_real = target * 0.2 + 0.8
    percentage = (
        (prediction - target).abs() * 0.2 / target_real.clamp_min(0.01)
    )
    if not mask.any():
        return prediction.sum() * 0.0
    return percentage[mask].mean()


class HypothesisGeometryEncoder(nn.Module):
    """Encode one causal trajectory hypothesis as level/velocity/curvature."""

    def __init__(self, hidden_dim: int, anchor_count: int) -> None:
        super().__init__()
        self.anchor_count = anchor_count
        self.projection = nn.Sequential(
            nn.LayerNorm(3),
            nn.Linear(3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.position = nn.Parameter(torch.empty(1, anchor_count, hidden_dim))
        nn.init.normal_(self.position, std=0.02)

    def forward(self, hypothesis: torch.Tensor) -> torch.Tensor:
        level = F.adaptive_avg_pool1d(
            hypothesis.float().unsqueeze(1),
            self.anchor_count,
        ).squeeze(1)
        velocity = F.pad(level[:, 1:] - level[:, :-1], (1, 0))
        curvature = F.pad(velocity[:, 1:] - velocity[:, :-1], (1, 0))
        geometry = torch.stack([level, velocity, curvature], dim=-1)
        return self.projection(geometry) + self.position


class IndependentEventResidualHead(nn.Module):
    """Refine one expert while retaining its independent representation/head."""

    def __init__(
        self,
        representation_dim: int,
        physical_pattern_dim: int,
        hidden_dim: int,
        heads: int,
        hypothesis_anchors: int,
        correction_anchors: int,
        dropout: float,
        max_correction: float,
    ) -> None:
        super().__init__()
        self.correction_anchors = correction_anchors
        self.max_correction = max_correction
        self.hypothesis_encoder = HypothesisGeometryEncoder(
            hidden_dim=hidden_dim,
            anchor_count=hypothesis_anchors,
        )
        self.context_projection = nn.Sequential(
            nn.LayerNorm(representation_dim + physical_pattern_dim),
            nn.Linear(representation_dim + physical_pattern_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.event_queries = nn.Parameter(
            torch.empty(1, len(EVENT_NAMES), hidden_dim)
        )
        nn.init.normal_(self.event_queries, std=0.02)
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.event_mixer = nn.TransformerEncoder(
            layer,
            num_layers=1,
            enable_nested_tensor=False,
        )
        self.correction = nn.Sequential(
            nn.LayerNorm(hidden_dim * len(EVENT_NAMES)),
            nn.Linear(hidden_dim * len(EVENT_NAMES), hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, correction_anchors),
        )
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(
        self,
        representation: torch.Tensor,
        physical_pattern: torch.Tensor,
        hypothesis: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        memory = self.hypothesis_encoder(hypothesis)
        context = self.context_projection(
            torch.cat([representation.float(), physical_pattern.float()], dim=-1)
        )
        queries = self.event_queries.expand(len(hypothesis), -1, -1)
        queries = queries + context.unsqueeze(1)
        attended, attention = self.cross_attention(
            queries,
            memory,
            memory,
            need_weights=True,
            average_attn_weights=True,
        )
        events = self.event_mixer(queries + attended)
        anchors = self.max_correction * torch.tanh(
            self.correction(events.flatten(1))
        )
        residual = F.interpolate(
            anchors.unsqueeze(1),
            size=hypothesis.shape[-1],
            mode="linear",
            align_corners=True,
        ).squeeze(1)
        return residual, attention


class FixedShrinkageEventAdapter(nn.Module):
    """Independent physical-event adapters with a fixed convex fusion prior.

    The model deliberately has no sample-dependent router. Each branch keeps
    its own foundation representation and trajectory hypothesis. Zero
    initialization makes epoch zero exactly equal to the locked convex prior.
    """

    def __init__(
        self,
        representation_dims: list[int],
        physical_pattern_dim: int,
        base_weights: list[float],
        hidden_dim: int = 96,
        heads: int = 4,
        hypothesis_anchors: int = 32,
        correction_anchors: int = 32,
        dropout: float = 0.10,
        max_correction: float = 0.10,
    ) -> None:
        super().__init__()
        if len(representation_dims) != len(base_weights):
            raise ValueError("Representation dimensions and weights must align")
        weights = torch.tensor(base_weights, dtype=torch.float32)
        if torch.any(weights < 0) or float(weights.sum()) <= 0.0:
            raise ValueError("Base weights must be non-negative and non-zero")
        self.register_buffer("base_weights", weights / weights.sum())
        self.branches = nn.ModuleList(
            [
                IndependentEventResidualHead(
                    representation_dim=dimension,
                    physical_pattern_dim=physical_pattern_dim,
                    hidden_dim=hidden_dim,
                    heads=heads,
                    hypothesis_anchors=hypothesis_anchors,
                    correction_anchors=correction_anchors,
                    dropout=dropout,
                    max_correction=max_correction,
                )
                for dimension in representation_dims
            ]
        )
        self.last_attention: torch.Tensor | None = None

    @property
    def expert_count(self) -> int:
        return len(self.branches)

    def forward(
        self,
        representations: torch.Tensor,
        physical_pattern: torch.Tensor,
        hypotheses: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if hypotheses.ndim != 3:
            raise ValueError("Hypotheses must have shape [batch, expert, horizon]")
        if representations.shape[:2] != hypotheses.shape[:2]:
            raise ValueError("Representations and hypotheses must align")
        if hypotheses.shape[1] != self.expert_count:
            raise ValueError("Unexpected expert count")
        residuals = []
        attentions = []
        for index, branch in enumerate(self.branches):
            residual, attention = branch(
                representations[:, index],
                physical_pattern,
                hypotheses[:, index],
            )
            residuals.append(residual)
            attentions.append(attention)
        stacked_residuals = torch.stack(residuals, dim=1)
        corrected = hypotheses.float() + stacked_residuals
        weights = self.base_weights.view(1, -1, 1)
        combined = (corrected * weights).sum(dim=1)
        base_combined = (hypotheses.float() * weights).sum(dim=1)
        self.last_attention = torch.stack(attentions, dim=1).detach()
        return {
            "combined": combined,
            "base_combined": base_combined,
            "corrected": corrected,
            "residuals": stacked_residuals,
            "attention": self.last_attention,
        }

    def objective(
        self,
        output: dict[str, torch.Tensor],
        target: torch.Tensor,
        mask: torch.Tensor,
        member_weight: float,
        utility_weight: float,
        smoothness_weight: float,
        magnitude_weight: float,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ensemble = masked_trajectory_mape(output["combined"], target, mask)
        member_losses = torch.stack(
            [
                masked_trajectory_mape(output["corrected"][:, index], target, mask)
                for index in range(self.expert_count)
            ]
        )
        member = (member_losses * self.base_weights).sum()
        base_loss = masked_trajectory_mape(
            output["base_combined"], target, mask
        ).detach()
        leave_in_losses = []
        for index in range(self.expert_count):
            candidate = (
                output["base_combined"]
                + self.base_weights[index] * output["residuals"][:, index]
            )
            leave_in_losses.append(masked_trajectory_mape(candidate, target, mask))
        leave_in = torch.stack(leave_in_losses)
        utility = F.relu(leave_in - base_loss).mean()
        residuals = output["residuals"]
        smoothness = (residuals[..., 1:] - residuals[..., :-1]).square().mean()
        magnitude = residuals.square().mean()
        loss = (
            ensemble
            + member_weight * member
            + utility_weight * utility
            + smoothness_weight * smoothness
            + magnitude_weight * magnitude
        )
        return loss, {
            "ensemble": ensemble.detach(),
            "member": member.detach(),
            "utility": utility.detach(),
            "smoothness": smoothness.detach(),
            "magnitude": magnitude.detach(),
            "base": base_loss,
            "member_losses": member_losses.detach(),
        }

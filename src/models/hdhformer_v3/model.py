from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.models.hdhformer_v2.model import (
    EVENT_NAMES,
    HypothesisGeometryEncoder,
    masked_trajectory_mape,
)


class GeometryEventPrior(nn.Module):
    """Derive causal event-location priors from an expert's own hypothesis."""

    def __init__(self, anchor_count: int, temperature: float = 0.35) -> None:
        super().__init__()
        self.anchor_count = anchor_count
        self.temperature = temperature

    @staticmethod
    def _window(
        position: torch.Tensor,
        left: float,
        right: float,
        sharpness: float = 30.0,
    ) -> torch.Tensor:
        return torch.sigmoid(sharpness * (position - left)) * torch.sigmoid(
            sharpness * (right - position)
        )

    def forward(self, hypothesis: torch.Tensor) -> torch.Tensor:
        level = F.adaptive_avg_pool1d(
            hypothesis.float().unsqueeze(1), self.anchor_count
        ).squeeze(1)
        velocity = F.pad(level[:, 1:] - level[:, :-1], (1, 0))
        curvature = F.pad(velocity[:, 1:] - velocity[:, :-1], (1, 0))
        velocity_scale = velocity.abs().mean(dim=1, keepdim=True).clamp_min(1e-4)
        curvature_scale = curvature.abs().mean(dim=1, keepdim=True).clamp_min(1e-4)
        velocity_z = velocity / velocity_scale
        curvature_z = curvature / curvature_scale
        position = torch.linspace(
            0.0, 1.0, self.anchor_count, device=hypothesis.device
        ).view(1, -1)

        activation = -0.5 * ((position - 0.04) / 0.06).square()
        linear_window = self._window(position, 0.08, 0.65)
        linear = (
            -curvature_z.abs()
            - 0.15 * F.relu(velocity_z)
            + torch.log(linear_window.clamp_min(1e-6))
        )
        knee_window = self._window(position, 0.15, 0.88)
        knee = (
            1.5 * F.relu(-curvature_z)
            + 0.25 * F.relu(-velocity_z)
            + torch.log(knee_window.clamp_min(1e-6))
        )
        knee_prior = torch.softmax(knee / self.temperature, dim=-1)
        knee_center = (knee_prior * position).sum(dim=-1, keepdim=True)
        post_knee = torch.sigmoid(35.0 * (position - knee_center))
        late = (
            F.relu(-velocity_z)
            + 0.5 * F.relu(-curvature_z)
            + torch.log(post_knee.clamp_min(1e-6))
        )
        recovery_window = self._window(position, 0.08, 0.98)
        recovery = (
            2.0 * F.relu(velocity_z)
            + 0.5 * F.relu(curvature_z)
            + torch.log(recovery_window.clamp_min(1e-6))
        )
        logits = torch.stack(
            [activation.expand_as(level), linear, knee, late, recovery], dim=1
        )
        return torch.softmax(logits / self.temperature, dim=-1)


class GeometryGuidedEventResidualHead(nn.Module):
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
        event_temperature: float,
    ) -> None:
        super().__init__()
        self.max_correction = max_correction
        self.hypothesis_encoder = HypothesisGeometryEncoder(
            hidden_dim=hidden_dim, anchor_count=hypothesis_anchors
        )
        self.event_prior = GeometryEventPrior(
            anchor_count=hypothesis_anchors,
            temperature=event_temperature,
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
            hidden_dim, heads, dropout=dropout, batch_first=True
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
            layer, num_layers=1, enable_nested_tensor=False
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        memory = self.hypothesis_encoder(hypothesis)
        prior = self.event_prior(hypothesis)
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
        return residual, attention, prior


class FixedShrinkageGeometryAdapter(nn.Module):
    """Independent heads with hypothesis-derived event localization targets."""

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
        max_correction: float = 0.05,
        event_temperature: float = 0.35,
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
                GeometryGuidedEventResidualHead(
                    representation_dim=dimension,
                    physical_pattern_dim=physical_pattern_dim,
                    hidden_dim=hidden_dim,
                    heads=heads,
                    hypothesis_anchors=hypothesis_anchors,
                    correction_anchors=correction_anchors,
                    dropout=dropout,
                    max_correction=max_correction,
                    event_temperature=event_temperature,
                )
                for dimension in representation_dims
            ]
        )
        self.last_attention: torch.Tensor | None = None
        self.last_event_priors: torch.Tensor | None = None

    @property
    def expert_count(self) -> int:
        return len(self.branches)

    def forward(
        self,
        representations: torch.Tensor,
        physical_pattern: torch.Tensor,
        hypotheses: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        residuals = []
        attentions = []
        priors = []
        for index, branch in enumerate(self.branches):
            residual, attention, prior = branch(
                representations[:, index],
                physical_pattern,
                hypotheses[:, index],
            )
            residuals.append(residual)
            attentions.append(attention)
            priors.append(prior)
        residuals_tensor = torch.stack(residuals, dim=1)
        attention_tensor = torch.stack(attentions, dim=1)
        prior_tensor = torch.stack(priors, dim=1)
        corrected = hypotheses.float() + residuals_tensor
        weights = self.base_weights.view(1, -1, 1)
        combined = (corrected * weights).sum(dim=1)
        base_combined = (hypotheses.float() * weights).sum(dim=1)
        self.last_attention = attention_tensor.detach()
        self.last_event_priors = prior_tensor.detach()
        return {
            "combined": combined,
            "base_combined": base_combined,
            "corrected": corrected,
            "residuals": residuals_tensor,
            "attention": attention_tensor,
            "event_priors": prior_tensor,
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
        event_alignment_weight: float = 0.02,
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
        utility = F.relu(torch.stack(leave_in_losses) - base_loss).mean()
        residuals = output["residuals"]
        smoothness = (residuals[..., 1:] - residuals[..., :-1]).square().mean()
        magnitude = residuals.square().mean()
        prior = output["event_priors"].clamp_min(1e-7)
        attention = output["attention"].clamp_min(1e-7)
        event_alignment = (
            prior * (prior.log() - attention.log())
        ).sum(dim=-1).mean()
        loss = (
            ensemble
            + member_weight * member
            + utility_weight * utility
            + smoothness_weight * smoothness
            + magnitude_weight * magnitude
            + event_alignment_weight * event_alignment
        )
        return loss, {
            "ensemble": ensemble.detach(),
            "member": member.detach(),
            "utility": utility.detach(),
            "smoothness": smoothness.detach(),
            "magnitude": magnitude.detach(),
            "event_alignment": event_alignment.detach(),
            "base": base_loss,
            "member_losses": member_losses.detach(),
        }

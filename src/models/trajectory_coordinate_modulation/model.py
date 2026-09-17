from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn

from src.models.moirai_battery_adapter import MoiraiBatteryAdapter


class TrajectoryCoordinateModulatedAdapter(nn.Module):
    """Predict full-trajectory coordinates and use them inside a shared decoder."""

    def __init__(
        self,
        base: MoiraiBatteryAdapter,
        descriptor_dim: int,
        prototype_coordinates: torch.Tensor,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        prototype_temperature: float = 0.7,
        enable_modulation: bool = True,
        enable_prototypes: bool = True,
        confidence_mode: str = "full",
    ) -> None:
        super().__init__()
        if base.trajectory_decoder != "dual_coordinate":
            raise ValueError("v1 requires the matched dual-coordinate decoder")
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.base.eval()
        self.trajectory_head = copy.deepcopy(base.head)
        # Keep the predictor fixed so gains are attributable to representation
        # modulation rather than additional decoder fitting.
        for parameter in self.trajectory_head.parameters():
            parameter.requires_grad_(False)
        self.descriptor_dim = descriptor_dim
        self.prototype_temperature = prototype_temperature
        self.enable_modulation = enable_modulation
        self.enable_prototypes = enable_prototypes
        if confidence_mode not in {
            "full", "learned_only", "uncertainty_only", "fixed_one"
        }:
            raise ValueError(f"Unknown confidence mode: {confidence_mode}")
        self.confidence_mode = confidence_mode
        self.register_buffer(
            "prototype_coordinates",
            prototype_coordinates.float().clone(),
        )
        prototype_count = len(prototype_coordinates)
        self.state_distribution = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, descriptor_dim * 2),
        )
        self.prototype_values = nn.Parameter(
            torch.zeros(prototype_count, hidden_dim)
        )
        nn.init.normal_(self.prototype_values, std=0.02)
        self.modulation = nn.Sequential(
            nn.LayerNorm(descriptor_dim + hidden_dim),
            nn.Linear(descriptor_dim + hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
        )
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)
        self.confidence_head = nn.Sequential(
            nn.LayerNorm(descriptor_dim),
            nn.Linear(descriptor_dim, 1),
            nn.Sigmoid(),
        )
        self.last_descriptor_mean: torch.Tensor | None = None
        self.last_descriptor_log_variance: torch.Tensor | None = None
        self.last_prototype_attention: torch.Tensor | None = None
        self.last_modulation_confidence: torch.Tensor | None = None
        self.last_coordinate_gate: torch.Tensor | None = None

    def train(self, mode: bool = True) -> "TrajectoryCoordinateModulatedAdapter":
        super().train(mode)
        self.base.eval()
        return self

    def forward(
        self,
        moirai_features: torch.Tensor,
        physical_features: torch.Tensor,
        cycle_mask: torch.Tensor,
        trajectory_baseline: torch.Tensor,
    ) -> torch.Tensor:
        self.base(
            moirai_features,
            physical_features,
            cycle_mask,
            trajectory_baseline=trajectory_baseline,
        )
        representation = self.base.last_representation
        if representation is None:
            raise RuntimeError("Base adapter did not expose its representation")
        mean, log_variance = self.state_distribution(representation).chunk(2, dim=-1)
        log_variance = log_variance.clamp(-5.0, 3.0)
        distance = (
            mean.unsqueeze(1) - self.prototype_coordinates.unsqueeze(0)
        ).square().mean(dim=-1)
        attention = torch.softmax(
            -distance / self.prototype_temperature,
            dim=-1,
        )
        prototype = attention @ self.prototype_values
        if not self.enable_prototypes:
            prototype = torch.zeros_like(prototype)
        gamma, beta = self.modulation(
            torch.cat([mean, prototype], dim=-1)
        ).chunk(2, dim=-1)
        uncertainty_confidence = torch.exp(
            -0.5 * F.softplus(log_variance).mean(dim=-1, keepdim=True)
        )
        learned_confidence = self.confidence_head(mean)
        if self.confidence_mode == "full":
            confidence = uncertainty_confidence * learned_confidence
        elif self.confidence_mode == "learned_only":
            confidence = learned_confidence
        elif self.confidence_mode == "uncertainty_only":
            confidence = uncertainty_confidence
        else:
            confidence = torch.ones_like(learned_confidence)
        modulated = (
            representation
            + confidence * (0.1 * torch.tanh(gamma) * representation + beta)
            if self.enable_modulation
            else representation
        )
        trajectory, coordinate_gate = self.trajectory_head(
            modulated,
            trajectory_baseline,
        )
        self.last_descriptor_mean = mean
        self.last_descriptor_log_variance = log_variance
        self.last_prototype_attention = attention.detach()
        self.last_modulation_confidence = confidence.detach()
        self.last_coordinate_gate = coordinate_gate.detach()
        return trajectory


def geometry_relational_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    if len(prediction) < 2:
        return prediction.new_zeros(())
    prediction_distance = torch.cdist(prediction, prediction)
    target_distance = torch.cdist(target.detach(), target.detach())
    scale = target_distance[target_distance > 0].mean().clamp_min(1e-6)
    return F.smooth_l1_loss(prediction_distance / scale, target_distance / scale)

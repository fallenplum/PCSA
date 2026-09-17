from __future__ import annotations

import torch
from torch import nn


class KnowledgeGuidedRouter(nn.Module):
    """Route heterogeneous frozen experts from visible and metadata evidence."""

    def __init__(
        self,
        data_dim: int,
        metadata_dim: int,
        base_weights: torch.Tensor,
        mode: str,
        hidden_dim: int = 48,
        radius: float = 0.7,
    ) -> None:
        super().__init__()
        if mode not in {"data", "metadata", "knowledge"}:
            raise ValueError(f"Unsupported router mode: {mode}")
        self.mode = mode
        self.radius = radius
        self.register_buffer(
            "base_logits",
            base_weights.float().clamp_min(1e-6).log(),
        )
        input_dim = {
            "data": data_dim,
            "metadata": metadata_dim,
            "knowledge": data_dim + metadata_dim,
        }[mode]
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, len(base_weights)),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(
        self,
        data_features: torch.Tensor,
        metadata_features: torch.Tensor,
    ) -> torch.Tensor:
        if self.mode == "data":
            features = data_features
        elif self.mode == "metadata":
            features = metadata_features
        else:
            features = torch.cat([data_features, metadata_features], dim=-1)
        delta = self.radius * torch.tanh(self.network(features))
        return torch.softmax(self.base_logits + delta, dim=-1)


class CapabilityPrototypeRouter(nn.Module):
    """Route by expert-error prototypes with explicit global shrinkage."""

    def __init__(
        self,
        base_weights: torch.Tensor,
        feature_mean: torch.Tensor,
        feature_std: torch.Tensor,
        prototypes: torch.Tensor,
        prototype_costs: torch.Tensor,
        prototype_temperature: float,
        expert_temperature: float,
        shrinkage: float,
        mode: str = "knowledge",
    ) -> None:
        super().__init__()
        if mode not in {"data", "knowledge"}:
            raise ValueError(f"Unsupported capability mode: {mode}")
        if prototype_temperature <= 0 or expert_temperature <= 0:
            raise ValueError("temperatures must be positive")
        if not 0 <= shrinkage <= 1:
            raise ValueError("shrinkage must be in [0, 1]")
        if prototypes.ndim != 2:
            raise ValueError("prototypes must be [P, D]")
        if prototype_costs.shape != (len(prototypes), len(base_weights)):
            raise ValueError("prototype costs must be [P, M]")
        self.register_buffer("base_weights", base_weights.float())
        self.register_buffer("feature_mean", feature_mean.float())
        self.register_buffer("feature_std", feature_std.float().clamp_min(1e-6))
        self.register_buffer("prototypes", prototypes.float())
        self.register_buffer("prototype_costs", prototype_costs.float())
        self.prototype_temperature = float(prototype_temperature)
        self.expert_temperature = float(expert_temperature)
        self.shrinkage = float(shrinkage)
        self.mode = mode

    def capability(
        self,
        data_features: torch.Tensor,
        metadata_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = (
            data_features
            if self.mode == "data"
            else torch.cat([data_features, metadata_features], dim=-1)
        )
        normalized = (features - self.feature_mean) / self.feature_std
        distance = (
            normalized.unsqueeze(1) - self.prototypes.unsqueeze(0)
        ).square().mean(dim=-1)
        assignment = torch.softmax(
            -distance / self.prototype_temperature,
            dim=-1,
        )
        predicted_cost = assignment @ self.prototype_costs
        return predicted_cost, assignment

    def forward(
        self,
        data_features: torch.Tensor,
        metadata_features: torch.Tensor,
    ) -> torch.Tensor:
        predicted_cost, _ = self.capability(data_features, metadata_features)
        adaptive = torch.softmax(
            self.base_weights.clamp_min(1e-6).log()
            - predicted_cost / self.expert_temperature,
            dim=-1,
        )
        return (
            (1.0 - self.shrinkage) * self.base_weights.unsqueeze(0)
            + self.shrinkage * adaptive
        )


def soft_oracle_weights(
    expert_errors: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    centered = expert_errors - expert_errors.min(dim=-1, keepdim=True).values
    return torch.softmax(-centered / temperature, dim=-1)

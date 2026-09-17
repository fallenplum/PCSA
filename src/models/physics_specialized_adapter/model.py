from __future__ import annotations

import torch
from torch import nn


class BottleneckAdapter(nn.Module):
    def __init__(self, dimension: int, bottleneck: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(dimension),
            nn.Linear(dimension, bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck, dimension),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, representation: torch.Tensor) -> torch.Tensor:
        return self.network(representation)


class RepresentationAdapterBank(nn.Module):
    """Adapt a frozen battery representation with fixed physical routing."""

    def __init__(
        self,
        base_head: nn.Module,
        representation_dim: int,
        bottleneck: int,
        expert_count: int,
        dropout: float,
        metadata_mean: torch.Tensor | None = None,
        metadata_std: torch.Tensor | None = None,
        prototypes: torch.Tensor | None = None,
        prototype_temperature: float = 0.3,
        top_k: int = 2,
        max_residual_scale: float = 0.25,
    ) -> None:
        super().__init__()
        if expert_count <= 0:
            raise ValueError("expert_count must be positive")
        if prototype_temperature <= 0:
            raise ValueError("prototype_temperature must be positive")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        self.base_head = base_head
        for parameter in self.base_head.parameters():
            parameter.requires_grad = False
        self.base_head.eval()
        self.experts = nn.ModuleList(
            [
                BottleneckAdapter(representation_dim, bottleneck, dropout)
                for _ in range(expert_count)
            ]
        )
        self.expert_count = expert_count
        self.prototype_temperature = prototype_temperature
        self.top_k = min(top_k, expert_count)
        self.max_residual_scale = max_residual_scale
        self.residual_logit = nn.Parameter(torch.tensor(-1.4))
        if expert_count == 1:
            metadata_mean = torch.zeros(1)
            metadata_std = torch.ones(1)
            prototypes = torch.zeros(1, 1)
        if metadata_mean is None or metadata_std is None or prototypes is None:
            raise ValueError("Physical experts require metadata prototypes")
        if len(prototypes) != expert_count:
            raise ValueError("Prototype count must match expert count")
        self.register_buffer("metadata_mean", metadata_mean.float())
        self.register_buffer("metadata_std", metadata_std.float().clamp_min(1e-6))
        self.register_buffer("prototypes", prototypes.float())
        self.last_router_weights: torch.Tensor | None = None
        self.last_adapter_residual: torch.Tensor | None = None
        self.last_coordinate_gate: torch.Tensor | None = None

    def train(self, mode: bool = True) -> RepresentationAdapterBank:
        super().train(mode)
        self.base_head.eval()
        return self

    def route(self, metadata: torch.Tensor) -> torch.Tensor:
        if self.expert_count == 1:
            return torch.ones(
                (len(metadata), 1),
                dtype=metadata.dtype,
                device=metadata.device,
            )
        normalized = (metadata - self.metadata_mean) / self.metadata_std
        distance = (
            normalized.unsqueeze(1) - self.prototypes.unsqueeze(0)
        ).square().mean(dim=-1)
        nearest = distance.topk(self.top_k, largest=False, dim=-1).indices
        allowed = torch.zeros_like(distance, dtype=torch.bool)
        allowed.scatter_(1, nearest, True)
        logits = (-distance / self.prototype_temperature).masked_fill(
            ~allowed,
            float("-inf"),
        )
        return torch.softmax(logits, dim=-1)

    def forward(
        self,
        representation: torch.Tensor,
        metadata: torch.Tensor,
        current_soh: torch.Tensor,
    ) -> torch.Tensor:
        weights = self.route(metadata)
        residuals = torch.stack(
            [expert(representation) for expert in self.experts],
            dim=1,
        )
        residual = torch.einsum("bm,bmd->bd", weights, residuals)
        scale = self.max_residual_scale * torch.sigmoid(self.residual_logit)
        adapted = representation + scale * residual
        self.last_router_weights = weights
        self.last_adapter_residual = residual
        prediction = self.base_head(adapted, current_soh)
        if isinstance(prediction, tuple):
            prediction, self.last_coordinate_gate = prediction
        return prediction

    def trainable_parameter_count(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )


class PhysicsConditionedRepresentationAdapter(nn.Module):
    """Continuously modulate one shared adapter with physical metadata."""

    def __init__(
        self,
        base_head: nn.Module,
        representation_dim: int,
        bottleneck: int,
        metadata_dim: int,
        dropout: float,
        metadata_mean: torch.Tensor,
        metadata_std: torch.Tensor,
        max_residual_scale: float = 0.25,
    ) -> None:
        super().__init__()
        self.base_head = base_head
        for parameter in self.base_head.parameters():
            parameter.requires_grad = False
        self.base_head.eval()
        self.representation_norm = nn.LayerNorm(representation_dim)
        self.down = nn.Linear(representation_dim, bottleneck)
        self.dropout = nn.Dropout(dropout)
        self.conditioner = nn.Sequential(
            nn.LayerNorm(metadata_dim),
            nn.Linear(metadata_dim, bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, 2 * bottleneck),
        )
        self.up = nn.Linear(bottleneck, representation_dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        nn.init.zeros_(self.conditioner[-1].weight)
        nn.init.zeros_(self.conditioner[-1].bias)
        self.max_residual_scale = max_residual_scale
        self.residual_logit = nn.Parameter(torch.tensor(-1.4))
        self.expert_count = 1
        self.register_buffer("metadata_mean", metadata_mean.float())
        self.register_buffer("metadata_std", metadata_std.float().clamp_min(1e-6))
        self.last_router_weights: torch.Tensor | None = None
        self.last_adapter_residual: torch.Tensor | None = None
        self.last_coordinate_gate: torch.Tensor | None = None
        self.last_film_scale: torch.Tensor | None = None

    def train(
        self, mode: bool = True
    ) -> PhysicsConditionedRepresentationAdapter:
        super().train(mode)
        self.base_head.eval()
        return self

    def forward(
        self,
        representation: torch.Tensor,
        metadata: torch.Tensor,
        current_soh: torch.Tensor,
    ) -> torch.Tensor:
        normalized_metadata = (
            metadata - self.metadata_mean
        ) / self.metadata_std
        scale_shift = self.conditioner(normalized_metadata)
        film_scale, film_shift = scale_shift.chunk(2, dim=-1)
        hidden = torch.nn.functional.gelu(
            self.down(self.representation_norm(representation))
        )
        hidden = hidden * (1.0 + 0.25 * torch.tanh(film_scale)) + film_shift
        residual = self.up(self.dropout(hidden))
        scale = self.max_residual_scale * torch.sigmoid(self.residual_logit)
        adapted = representation + scale * residual
        self.last_router_weights = torch.ones(
            (len(representation), 1),
            dtype=representation.dtype,
            device=representation.device,
        )
        self.last_adapter_residual = residual
        self.last_film_scale = film_scale
        prediction = self.base_head(adapted, current_soh)
        if isinstance(prediction, tuple):
            prediction, self.last_coordinate_gate = prediction
        return prediction

    def trainable_parameter_count(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

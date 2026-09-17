from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .encoder import BatteryEncoder


@dataclass
class DAPRFormerOutput:
    quantiles: torch.Tensor
    battery_embedding: torch.Tensor
    cycle_tokens: torch.Tensor
    router_probabilities: torch.Tensor | None
    top_indices: torch.Tensor | None
    top_weights: torch.Tensor | None
    expert_outputs: torch.Tensor | None


class DegradationAdapter(nn.Module):
    def __init__(self, hidden_dim: int, bottleneck_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_dim, hidden_dim),
        )
        nn.init.normal_(self.net[-1].weight, std=0.02)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class NonCrossingQuantileHead(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        raw = self.net(z)
        median = raw[:, 0]
        lower = median - torch.nn.functional.softplus(raw[:, 1])
        upper = median + torch.nn.functional.softplus(raw[:, 2])
        return torch.stack([lower, median, upper], dim=-1)


class DAPRFormer(nn.Module):
    """Shared battery encoder with optional single or dynamically routed adapters."""

    def __init__(
        self,
        encoder: BatteryEncoder,
        hidden_dim: int,
        mode: str,
        num_experts: int,
        expert_bottleneck: int,
        top_k: int,
        dropout: float,
        router_metadata_dim: int = 0,
        router_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if mode not in {
            "single_encoder",
            "single_adapter",
            "uniform_experts",
            "daprformer",
            "prototype_experts",
        }:
            raise ValueError(f"Unknown mode: {mode}")
        if mode in {"daprformer", "prototype_experts"} and not (1 <= top_k <= num_experts):
            raise ValueError("top_k must be between 1 and num_experts")
        if mode == "prototype_experts" and router_metadata_dim < 1:
            raise ValueError("prototype_experts requires degradation descriptor metadata")
        self.encoder = encoder
        self.mode = mode
        self.num_experts = num_experts
        self.top_k = top_k
        self.router_metadata_dim = router_metadata_dim
        self.router_temperature = router_temperature

        if mode == "single_adapter":
            self.single_adapter = DegradationAdapter(hidden_dim, expert_bottleneck, dropout)
        else:
            self.single_adapter = None
        if mode in {"uniform_experts", "daprformer", "prototype_experts"}:
            self.experts = nn.ModuleList(
                [DegradationAdapter(hidden_dim, expert_bottleneck, dropout) for _ in range(num_experts)]
            )
        else:
            self.experts = nn.ModuleList()
        if mode == "daprformer":
            router_input = hidden_dim + router_metadata_dim
            self.router = nn.Sequential(
                nn.LayerNorm(router_input),
                nn.Linear(router_input, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_experts),
            )
        else:
            self.router = None
        if mode == "prototype_experts":
            self.register_buffer(
                "prototypes",
                torch.zeros(num_experts, router_metadata_dim),
                persistent=True,
            )
        else:
            self.register_buffer("prototypes", None, persistent=False)
        self.head = NonCrossingQuantileHead(hidden_dim, dropout)

    def set_prototypes(self, prototypes: torch.Tensor) -> None:
        if self.mode != "prototype_experts" or self.prototypes is None:
            raise RuntimeError("Prototypes can only be set for prototype_experts")
        expected = (self.num_experts, self.router_metadata_dim)
        if tuple(prototypes.shape) != expected:
            raise ValueError(f"Expected prototype shape {expected}, got {tuple(prototypes.shape)}")
        self.prototypes.copy_(prototypes.to(device=self.prototypes.device, dtype=self.prototypes.dtype))

    def forward(
        self,
        x: torch.Tensor,
        metadata: torch.Tensor | None,
        valid_mask: torch.Tensor,
    ) -> DAPRFormerOutput:
        z, cycle_tokens = self.encoder(x, metadata, valid_mask)
        router_probabilities = None
        top_indices = None
        top_weights = None
        expert_outputs = None

        if self.mode == "single_adapter":
            z_final = z + self.single_adapter(z)
        elif self.mode == "uniform_experts":
            expert_outputs = torch.stack([expert(z) for expert in self.experts], dim=1)
            z_final = z + expert_outputs.mean(dim=1)
        elif self.mode in {"daprformer", "prototype_experts"}:
            router_inputs = [z]
            if self.mode == "daprformer" and self.router_metadata_dim:
                if metadata is None:
                    raise ValueError("Router metadata is enabled but metadata is missing")
                router_inputs.append(metadata)
            if self.mode == "prototype_experts":
                if metadata is None or metadata.shape[1] != self.router_metadata_dim:
                    raise ValueError(
                        f"metadata must have shape [B,{self.router_metadata_dim}] for prototype routing"
                    )
                assert self.prototypes is not None
                distances = torch.cdist(metadata, self.prototypes, p=2)
                relative_distances = distances - distances.mean(dim=-1, keepdim=True)
                relative_scale = relative_distances.std(dim=-1, keepdim=True).clamp_min(1e-6)
                logits = -(relative_distances / relative_scale) / self.router_temperature
            else:
                assert self.router is not None
                logits = self.router(torch.cat(router_inputs, dim=-1)) / self.router_temperature
            router_probabilities = torch.softmax(logits, dim=-1)
            top_weights, top_indices = torch.topk(router_probabilities, k=self.top_k, dim=-1)
            top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            expert_outputs = torch.stack([expert(z) for expert in self.experts], dim=1)
            selected = torch.gather(
                expert_outputs,
                dim=1,
                index=top_indices.unsqueeze(-1).expand(-1, -1, expert_outputs.shape[-1]),
            )
            z_expert = torch.sum(selected * top_weights.unsqueeze(-1), dim=1)
            z_final = z + z_expert
        else:
            z_final = z

        return DAPRFormerOutput(
            quantiles=self.head(z_final),
            battery_embedding=z,
            cycle_tokens=cycle_tokens,
            router_probabilities=router_probabilities,
            top_indices=top_indices,
            top_weights=top_weights,
            expert_outputs=expert_outputs,
        )

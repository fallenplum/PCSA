"""Causal multi-hypothesis distillation model for battery trajectories."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class CausalDepthwiseBlock(nn.Module):
    def __init__(self, dimension: int, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.depthwise = nn.Conv1d(
            dimension,
            dimension,
            kernel_size=kernel_size,
            groups=dimension,
        )
        self.pointwise = nn.Conv1d(dimension, dimension, kernel_size=1)
        self.norm = nn.LayerNorm(dimension)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        values = tokens.transpose(1, 2)
        values = F.pad(values, (self.kernel_size - 1, 0))
        values = self.pointwise(self.depthwise(values)).transpose(1, 2)
        return self.norm(tokens + F.gelu(values))


class CausalHypothesisDistiller(nn.Module):
    """Compress heterogeneous trajectory hypotheses into one causal model."""

    def __init__(
        self,
        foundation_dim: int,
        physics_dim: int,
        anchors: int,
        experts: int,
        hidden_dim: int = 128,
        correction_bound: float = 0.08,
        task_residual_scale: float = 0.25,
        use_physics: bool = True,
        use_multiscale: bool = True,
        use_raw: bool = True,
        use_hypotheses: bool = True,
    ) -> None:
        super().__init__()
        foundation_hidden = hidden_dim - 32
        self.foundation_projection = nn.Sequential(
            nn.LayerNorm(foundation_dim),
            nn.Linear(foundation_dim, foundation_hidden),
            nn.GELU(),
        )
        self.raw_projection = nn.Sequential(
            nn.Linear(4, 32),
            nn.GELU(),
            nn.LayerNorm(32),
        )
        self.multiscale = nn.ModuleList(
            [CausalDepthwiseBlock(hidden_dim, kernel) for kernel in (3, 7, 15)]
        )
        self.recurrent = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.physics_projection = nn.Sequential(
            nn.Linear(physics_dim, 32),
            nn.GELU(),
            nn.LayerNorm(32),
        )
        fused_dim = hidden_dim + 32
        self.fusion_gate = nn.Sequential(nn.Linear(fused_dim, hidden_dim), nn.Sigmoid())
        self.physics_to_state = nn.Linear(32, hidden_dim)
        self.shared_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.08),
        )
        self.hypothesis_head = nn.Linear(hidden_dim, anchors * experts)
        self.task_head = nn.Linear(hidden_dim, anchors)
        self.anchors = anchors
        self.experts = experts
        self.correction_bound = correction_bound
        self.task_residual_scale = task_residual_scale
        self.use_physics = use_physics
        self.use_multiscale = use_multiscale
        self.use_raw = use_raw
        self.use_hypotheses = use_hypotheses

    def forward(
        self,
        foundation_tokens: torch.Tensor,
        raw_cycle_features: torch.Tensor,
        physics_features: torch.Tensor,
        teacher_weights: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        foundation = self.foundation_projection(foundation_tokens)
        if self.use_raw:
            raw = self.raw_projection(raw_cycle_features)
        else:
            raw = foundation.new_zeros(*foundation.shape[:-1], 32)
        tokens = torch.cat([foundation, raw], dim=-1)
        if self.use_multiscale:
            multiscale = torch.stack([block(tokens) for block in self.multiscale]).mean(0)
            tokens = tokens + multiscale
        state, _ = self.recurrent(tokens)
        if self.use_physics:
            physics = self.physics_projection(physics_features)
            gate_input = torch.cat([state, physics], dim=-1)
            gate = self.fusion_gate(gate_input)
            state = state + gate * self.physics_to_state(physics)
        else:
            gate = torch.zeros_like(state)
        state = self.shared_head(state)
        hypotheses = self.correction_bound * torch.tanh(
            self.hypothesis_head(state).view(
                state.shape[0], state.shape[1], self.anchors, self.experts
            )
        )
        distilled = torch.einsum("btae,e->bta", hypotheses, teacher_weights)
        task_residual = self.correction_bound * torch.tanh(self.task_head(state))
        correction = (
            distilled + self.task_residual_scale * task_residual
            if self.use_hypotheses
            else task_residual
        )
        return {
            "hypothesis_deltas": hypotheses,
            "distilled_correction": distilled,
            "task_residual": task_residual,
            "correction": correction,
            "physics_gate": gate,
        }

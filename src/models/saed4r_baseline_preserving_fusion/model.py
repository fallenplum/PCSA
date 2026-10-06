"""Baseline-preserving global/local correction for the SAED4 repair.

The original H0 path is kept literally: the N1-C0 cycle encoder, four
Transformer history blocks, masked mean pooling, and ``direct_head`` are used
to produce the anchored trajectory.  B1/B2/B3 only add a zero-initialized
correction.  B1 reads the H0 summary through a generic capacity branch, B2
reads the electrochemical history through the local branch, and B3 applies a
learned horizon gate to the same local correction.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from src.models.n1_history_query import N1HistoryQueryModel
from src.models.saed3_electrochemical_dynamics.attribution import (
    ElectrochemicalDualAxisEncoder,
    ExactN1HistoryEncoder,
)
from src.models.saed4_horizon_fusion.model import GenericAuxiliaryCapacity


@dataclass
class BaselinePreservingOutput:
    trajectory_queries: torch.Tensor
    baseline_queries: torch.Tensor
    global_summary: torch.Tensor
    auxiliary_summary: torch.Tensor
    correction: torch.Tensor
    fusion_gate: torch.Tensor


class CorrectionField(nn.Module):
    """Shared correction capacity; the last projection is exactly zeroed."""

    def __init__(self, d_model: int = 128, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * d_model + 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, global_summary: torch.Tensor, auxiliary_summary: torch.Tensor, horizon_features: torch.Tensor) -> torch.Tensor:
        batch, query_count, _ = horizon_features.shape
        g = global_summary.unsqueeze(1).expand(-1, query_count, -1)
        a = auxiliary_summary.unsqueeze(1).expand(-1, query_count, -1)
        return self.net(torch.cat([g, a, horizon_features], dim=-1)).squeeze(-1)


class HorizonGate(nn.Module):
    """A gate with the same input/capacity in every cell; disabled in B1/B2."""

    def __init__(self, d_model: int = 128, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * d_model + 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, global_summary: torch.Tensor, auxiliary_summary: torch.Tensor, horizon_features: torch.Tensor) -> torch.Tensor:
        batch, query_count, _ = horizon_features.shape
        g = global_summary.unsqueeze(1).expand(-1, query_count, -1)
        a = auxiliary_summary.unsqueeze(1).expand(-1, query_count, -1)
        return torch.sigmoid(self.net(torch.cat([g, a, horizon_features], dim=-1))).squeeze(-1)


class BaselinePreservingFusionModel(nn.Module):
    """B1/B2/B3 with an unchanged H0 direct anchored main path."""

    GENERIC_INIT_SEED = 171015
    LOCAL_INIT_SEED = 171011
    CORRECTION_INIT_SEED = 171016
    GATE_INIT_SEED = 171017

    def __init__(self, cell: str, *, context_cycles: int = 100, horizon: int = 5000, query_count: int = 128) -> None:
        super().__init__()
        if cell not in {"B1", "B2", "B3"}:
            raise ValueError("cell must be B1/B2/B3")
        self.cell = cell
        self.context_cycles = int(context_cycles)
        self.horizon = int(horizon)
        self.query_count = int(query_count)
        self.base = N1HistoryQueryModel("N1-C0_DIRECT", query_count=query_count, context_cycles=context_cycles, horizon=horizon)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        # This is the complete H0 direct path, including the original direct head.
        for module in (self.base.cycle_encoder, self.base.history_blocks, self.base.history_norm, self.base.direct_head):
            for parameter in module.parameters():
                parameter.requires_grad_(True)
        self.base.position.requires_grad_(True)
        self.global_encoder = ExactN1HistoryEncoder(self.base)
        if cell == "B1":
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.GENERIC_INIT_SEED)
                self.auxiliary_encoder = GenericAuxiliaryCapacity()
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.LOCAL_INIT_SEED)
                self.auxiliary_encoder = ElectrochemicalDualAxisEncoder(context_cycles=context_cycles)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.CORRECTION_INIT_SEED)
            self.correction_field = CorrectionField()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.GATE_INIT_SEED)
            self.horizon_gate = HorizonGate()

    @staticmethod
    def h0_summary(base: N1HistoryQueryModel, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor) -> torch.Tensor:
        history = base.cycle_encoder(curves, physical) + base.position[:, : curves.shape[1]]
        padding = ~cycle_mask.bool()
        for block in base.history_blocks:
            history, _balance, _probs = block(history, padding)
        history = base.history_norm(history)
        weights = cycle_mask.to(history.dtype).unsqueeze(-1)
        return (history * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

    def horizon_features(self, dtype: torch.dtype, device: torch.device, batch_size: int) -> torch.Tensor:
        positions = self.base.query_positions.to(device=device, dtype=dtype)
        scaled = (positions - float(self.context_cycles)) / float(max(self.horizon - self.context_cycles, 1))
        return torch.stack([scaled, scaled.square()], dim=-1).unsqueeze(0).expand(batch_size, -1, -1)

    def forward(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor, anchor_soh: torch.Tensor) -> BaselinePreservingOutput:
        global_summary = self.h0_summary(self.base, curves, physical, cycle_mask)
        if self.cell == "B1":
            auxiliary_summary = self.auxiliary_encoder(global_summary)
        else:
            auxiliary_summary, _router = self.auxiliary_encoder(curves, physical, cycle_mask)
        baseline_residual = self.base.direct_head(global_summary)
        features = self.horizon_features(global_summary.dtype, global_summary.device, global_summary.shape[0])
        correction = self.correction_field(global_summary, auxiliary_summary, features)
        if self.cell == "B3":
            gate = self.horizon_gate(global_summary, auxiliary_summary, features)
        else:
            gate = torch.ones_like(correction)
        trajectory = anchor_soh.to(baseline_residual.dtype).unsqueeze(-1) + baseline_residual + gate * correction
        return BaselinePreservingOutput(trajectory, baseline_residual, global_summary, auxiliary_summary, correction, gate)


def active_parameter_count(model: BaselinePreservingFusionModel) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


def component_hash(module: nn.Module) -> str:
    import hashlib

    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()

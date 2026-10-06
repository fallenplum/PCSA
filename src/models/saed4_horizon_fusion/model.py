"""Horizon-adaptive global/local fusion for the SAED4 attribution audit.

F0, F1 and F2 share the same global H0 path, fusion projection, gate MLP and
direct anchored horizon decoder.  F0 replaces the H1 local encoder with a
generic summary-only capacity branch whose active parameter count is exactly
the H1 encoder count.  F1 passes zero horizon features to the gate (static
fusion); F2 passes the physical horizon features (adaptive fusion).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from src.models.n1_history_query import N1HistoryQueryModel
from src.models.saed3_electrochemical_dynamics.attribution import (
    ElectrochemicalDualAxisEncoder,
    ExactN1HistoryEncoder,
)


@dataclass
class SAED4Output:
    trajectory_queries: torch.Tensor
    global_summary: torch.Tensor
    local_summary: torch.Tensor
    fusion_gate: torch.Tensor
    mechanism_weights: torch.Tensor | None = None
    irreversible_rate: torch.Tensor | None = None
    recovery: torch.Tensor | None = None


class GenericAuxiliaryCapacity(nn.Module):
    """Summary-only generic branch matched to the H1 encoder parameter count."""

    TARGET_PARAMETER_COUNT = 722_850

    def __init__(self, d_model: int = 128, hidden_dim: int = 539) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
        )
        base_count = sum(parameter.numel() for parameter in self.net.parameters())
        extra_count = self.TARGET_PARAMETER_COUNT - base_count
        if base_count != 720_771 or extra_count != 2_079:
            raise AssertionError(f"generic branch count drift: base={base_count}, extra={extra_count}")
        self.extra_bias = nn.Parameter(torch.zeros(extra_count))
        basis = torch.zeros(extra_count, d_model)
        # The extra scalars are folded through a fixed, deterministic basis.
        # This keeps the exact parameter budget while making every scalar part
        # of the forward graph even though the output width is only d_model.
        row = torch.arange(extra_count)
        col = row.remainder(d_model)
        scale = 1.0 / (1.0 + torch.div(row, d_model, rounding_mode="floor").to(torch.float32))
        basis[row, col] = scale
        self.register_buffer("extra_basis", basis, persistent=True)
        if sum(parameter.numel() for parameter in self.parameters()) != self.TARGET_PARAMETER_COUNT:
            raise AssertionError("generic auxiliary parameter count drift")

    def forward(self, summary: torch.Tensor) -> torch.Tensor:
        return self.net(summary) + torch.matmul(self.extra_bias, self.extra_basis).unsqueeze(0)


class HorizonFusion(nn.Module):
    """Projection and gate shared by static and adaptive fusion cells."""

    def __init__(self, d_model: int = 128, hidden_dim: int = 128) -> None:
        super().__init__()
        self.local_projection = nn.Linear(d_model, d_model)
        self.gate = nn.Sequential(
            nn.Linear(2 * d_model + 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, global_summary: torch.Tensor, local_summary: torch.Tensor, horizon_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        projected = self.local_projection(local_summary)
        batch, query_count, _ = horizon_features.shape
        global_expanded = global_summary.unsqueeze(1).expand(-1, query_count, -1)
        local_expanded = local_summary.unsqueeze(1).expand(-1, query_count, -1)
        gate_input = torch.cat([global_expanded, local_expanded, horizon_features], dim=-1)
        gate = torch.sigmoid(self.gate(gate_input))
        fused = global_expanded + gate * projected.unsqueeze(1)
        return fused, gate


class DirectAnchoredHorizonDecoder(nn.Module):
    """Direct anchored readout with a shared horizon-conditioned query head."""

    def __init__(self, d_model: int = 128, hidden_dim: int = 256, query_count: int = 128, context_cycles: int = 100, horizon: int = 5000, dropout: float = 0.1) -> None:
        super().__init__()
        self.query_count = int(query_count)
        self.context_cycles = int(context_cycles)
        self.horizon = int(horizon)
        positions = torch.linspace(float(context_cycles), float(horizon - 1), query_count, dtype=torch.float32)
        self.register_buffer("query_positions", positions, persistent=True)
        self.horizon_embedding = nn.Sequential(nn.Linear(2, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.head = nn.Sequential(
            nn.Linear(2 * d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def horizon_features(self, dtype: torch.dtype, device: torch.device, batch_size: int, query_count: int | None = None) -> torch.Tensor:
        positions = self.query_positions.to(device=device, dtype=dtype)
        scaled = positions / float(max(self.horizon - 1, 1))
        features = torch.stack([scaled, scaled.square()], dim=-1)
        if query_count is not None and int(query_count) != features.shape[0]:
            raise ValueError("query count mismatch")
        return features.unsqueeze(0).expand(batch_size, -1, -1)

    def forward(self, fused: torch.Tensor, anchor_soh: torch.Tensor) -> torch.Tensor:
        features = self.horizon_features(fused.dtype, fused.device, fused.shape[0], fused.shape[1])
        horizon_embedding = self.horizon_embedding(features)
        residual = self.head(torch.cat([fused, horizon_embedding], dim=-1)).squeeze(-1)
        return anchor_soh.to(residual.dtype).unsqueeze(-1) + residual


class SAED4HorizonFusionModel(nn.Module):
    """F0/F1/F2 model with equal active parameter counts."""

    GLOBAL_INIT_SEED = 170910
    LOCAL_INIT_SEED = 170911
    GENERIC_INIT_SEED = 170915
    FUSION_DECODER_INIT_SEED = 170914

    def __init__(self, cell: str, *, context_cycles: int = 100, horizon: int = 5000, query_count: int = 128) -> None:
        super().__init__()
        if cell not in {"F0", "F1", "F2"}:
            raise ValueError("cell must be F0/F1/F2")
        self.cell = cell
        self.decoder = "D0"
        self.context_cycles = int(context_cycles)
        self.horizon = int(horizon)
        self.query_count = int(query_count)
        self.base = N1HistoryQueryModel("N1-C0_DIRECT", query_count=query_count, context_cycles=context_cycles, horizon=horizon)
        # The exact H0 encoder path is trainable; unused N1 readouts/heads are
        # frozen so active parameter counts and optimizer state are explicit.
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        for module in (self.base.cycle_encoder, self.base.history_blocks, self.base.history_norm):
            for parameter in module.parameters():
                parameter.requires_grad_(True)
        self.base.position.requires_grad_(True)
        self.global_encoder = ExactN1HistoryEncoder(self.base)
        if cell == "F0":
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.GENERIC_INIT_SEED)
                self.local_encoder = GenericAuxiliaryCapacity()
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.LOCAL_INIT_SEED)
                self.local_encoder = ElectrochemicalDualAxisEncoder(context_cycles=context_cycles)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.FUSION_DECODER_INIT_SEED)
            self.fusion = HorizonFusion()
            self.direct_decoder = DirectAnchoredHorizonDecoder(query_count=query_count, context_cycles=context_cycles, horizon=horizon)

    @staticmethod
    def _h0_summary(base: N1HistoryQueryModel, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor) -> torch.Tensor:
        history = base.cycle_encoder(curves, physical) + base.position[:, : curves.shape[1]]
        padding = ~cycle_mask.bool()
        for block in base.history_blocks:
            history, _balance, _probs = block(history, padding)
        history = base.history_norm(history)
        weights = cycle_mask.to(history.dtype).unsqueeze(-1)
        return (history * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

    def _horizon_features(self, dtype: torch.dtype, device: torch.device, batch_size: int, adaptive: bool) -> torch.Tensor:
        features = self.direct_decoder.horizon_features(dtype, device, batch_size, self.query_count)
        if not adaptive:
            return torch.zeros_like(features)
        return features

    def forward(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor, anchor_soh: torch.Tensor) -> SAED4Output:
        global_summary = self._h0_summary(self.base, curves, physical, cycle_mask)
        if self.cell == "F0":
            local_summary = self.local_encoder(global_summary)
            mechanism_weights = None
        else:
            local_summary, mechanism_weights = self.local_encoder(curves, physical, cycle_mask)
        features = self._horizon_features(global_summary.dtype, global_summary.device, global_summary.shape[0], adaptive=self.cell == "F2")
        fused, gate = self.fusion(global_summary, local_summary, features)
        trajectory = self.direct_decoder(fused, anchor_soh)
        return SAED4Output(trajectory, global_summary, local_summary, gate, mechanism_weights=mechanism_weights)


def active_parameter_count(model: SAED4HorizonFusionModel) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


def component_hash(module: nn.Module) -> str:
    import hashlib

    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()

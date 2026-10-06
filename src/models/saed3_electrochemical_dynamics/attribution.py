"""Strictly matched history/decoder attribution models for SAED3.

H0 is built from the exact N1-C0 object used by T1.  Its direct head is
therefore initialized by the same RNG path and is used unchanged for H0D0.
H1 and D1 are initialized from fixed, isolated RNG streams so that changing
the other axis cannot change their initial weights.  The D1 operator starts
at the observed cycle-100 boundary, integrates from cycle 100 to the first
future point (cycle 101), and uses a signed bounded recovery term without an
unregistered horizon ramp.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from src.models.n1_history_query import N1HistoryQueryModel
from .model import WithinCycleElectrochemicalEncoder, _TemporalMechanismStream


@dataclass
class AttributionOutput:
    trajectory_queries: torch.Tensor
    history_summary: torch.Tensor
    mechanism_weights: torch.Tensor | None
    irreversible_rate: torch.Tensor | None
    recovery: torch.Tensor | None


class ExactN1HistoryEncoder(nn.Module):
    """N1-C0 history path, retaining the full original object for audit."""

    def __init__(self, base: N1HistoryQueryModel) -> None:
        super().__init__()
        self.base = base

    def forward(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor) -> torch.Tensor:
        history = self.base.cycle_encoder(curves, physical) + self.base.position[:, : curves.shape[1]]
        padding = ~cycle_mask.bool()
        for block in self.base.history_blocks:
            history, _balance, _probs = block(history, padding)
        history = self.base.history_norm(history)
        weights = cycle_mask.to(history.dtype).unsqueeze(-1)
        return (history * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


class ElectrochemicalDualAxisEncoder(nn.Module):
    """Within-cycle local curve regions followed by two cross-cycle streams."""

    def __init__(self, d_model: int = 128, local_bins: int = 8, context_cycles: int = 100, history_layers: int = 2, n_heads: int = 8, hidden_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = WithinCycleElectrochemicalEncoder(4, 3, d_model, local_bins)
        self.router = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 2))
        self.thermodynamic_stream = _TemporalMechanismStream(d_model, n_heads, hidden_dim, history_layers, context_cycles, dropout)
        self.kinetic_stream = _TemporalMechanismStream(d_model, n_heads, hidden_dim, history_layers, context_cycles, dropout)
        self.summary_projection = nn.Sequential(nn.Linear(4 * d_model, d_model), nn.LayerNorm(d_model), nn.GELU())

    @staticmethod
    def _masked_mean(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.to(tokens.dtype).unsqueeze(-1)
        return (tokens * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

    @staticmethod
    def _last_valid(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        index = mask.to(torch.long).sum(dim=1).clamp_min(1) - 1
        batch = torch.arange(tokens.shape[0], device=tokens.device)
        return tokens[batch, index]

    def forward(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        local = self.encoder(curves, physical)
        weights = torch.softmax(self.router(local), dim=-1)
        thermo = self.thermodynamic_stream((local * weights[..., 0:1]).mean(dim=2), cycle_mask)
        kinetic = self.kinetic_stream((local * weights[..., 1:2]).mean(dim=2), cycle_mask)
        summary = self.summary_projection(torch.cat([
            self._masked_mean(thermo, cycle_mask),
            self._masked_mean(kinetic, cycle_mask),
            self._last_valid(thermo, cycle_mask),
            self._last_valid(kinetic, cycle_mask),
        ], dim=-1))
        return summary, weights


class CapacityMatchedH0Adapter(nn.Module):
    """Generic zero-start capacity branch used for H1D0 parameter matching.

    The branch sees only the original H0 pooled summary.  It does not add a
    second view of the battery signal or a new target.  Its parameter count is
    exactly 97,986, which is the active-parameter gap between H1D0 and H0D0 in
    the locked SAED3R screen.  The final projection and the small extra bias
    vector are zero initialized, so the initial forward pass is exactly the
    original H0 path.  The fixed basis only embeds the 69 extra scalar
    parameters into the 128-dimensional summary and has no trainable state.
    """

    EXTRA_PARAMETER_COUNT = 97_986

    def __init__(self, d_model: int = 128, hidden_dim: int = 381) -> None:
        super().__init__()
        self.up = nn.Linear(d_model, hidden_dim, bias=True)
        self.down = nn.Linear(hidden_dim, d_model, bias=False)
        # 257*381 + 69 = 97,986; the 257 factor is the parameter count per
        # hidden unit for Linear(128,381,bias=True)+Linear(381,128,bias=False).
        extra_count = self.EXTRA_PARAMETER_COUNT - sum(p.numel() for p in self.up.parameters()) - sum(p.numel() for p in self.down.parameters())
        if extra_count != 69:
            raise AssertionError(f"unexpected parameter-match remainder: {extra_count}")
        self.extra_bias = nn.Parameter(torch.zeros(extra_count))
        basis = torch.zeros(extra_count, d_model)
        basis[:, :extra_count] = torch.eye(extra_count, dtype=basis.dtype)
        self.register_buffer("extra_basis", basis, persistent=True)
        nn.init.zeros_(self.down.weight)
        if sum(p.numel() for p in self.parameters()) != self.EXTRA_PARAMETER_COUNT:
            raise AssertionError("capacity adapter parameter count drift")

    def forward(self, summary: torch.Tensor) -> torch.Tensor:
        correction = self.down(F.gelu(self.up(summary)))
        correction = correction + torch.matmul(self.extra_bias, self.extra_basis).unsqueeze(0)
        return summary + correction


class SignedDynamicsDecoder(nn.Module):
    """Signed degradation operator: SOH = anchor - L_irr + R_rev."""

    def __init__(self, d_model: int = 128, hidden_dim: int = 256, query_count: int = 128, context_cycles: int = 100, horizon: int = 5000, dropout: float = 0.1) -> None:
        super().__init__()
        self.query_count = int(query_count)
        self.context_cycles = int(context_cycles)
        self.horizon = int(horizon)
        self.state_embedding = nn.Sequential(nn.Linear(1, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.horizon_embedding = nn.Sequential(nn.Linear(2, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.transition = nn.Sequential(nn.Linear(2 * d_model, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, d_model))
        self.transition_norm = nn.LayerNorm(d_model)
        self.irreversible_head = nn.Sequential(nn.Linear(2 * d_model, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
        self.recovery_head = nn.Sequential(nn.Linear(2 * d_model, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
        self.irreversible_scale = 0.002
        self.recovery_epsilon = 0.05
        nn.init.constant_(self.irreversible_head[-1].bias, -4.0)
        # Query index 100 is cycle 101; the integration boundary is observed
        # cycle 100 (index 99), so the first interval is exactly one cycle.
        positions = torch.linspace(float(context_cycles), float(horizon - 1), query_count, dtype=torch.float32)
        self.register_buffer("query_positions", positions, persistent=True)

    def forward(self, summary: torch.Tensor, anchor_soh: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        anchor = anchor_soh.to(summary.dtype)
        state_anchor = self.state_embedding(anchor.reshape(-1, 1))
        latent = summary + state_anchor
        positions = self.query_positions.to(device=summary.device, dtype=torch.float32)
        scaled = positions / float(max(self.horizon - 1, 1))
        features = torch.stack([scaled, scaled.square()], dim=-1)
        horizon = self.horizon_embedding(features.to(summary.dtype)).unsqueeze(0).expand(summary.shape[0], -1, -1)
        previous = torch.cat([positions.new_tensor([float(self.context_cycles - 1)]), positions[:-1]])
        intervals = (positions - previous).clamp_min(0.0)
        irreversible = torch.zeros(summary.shape[0], device=summary.device, dtype=summary.dtype)
        predictions: list[torch.Tensor] = []
        irreversible_rates: list[torch.Tensor] = []
        recoveries: list[torch.Tensor] = []
        for index in range(self.query_count):
            h = horizon[:, index]
            latent = self.transition_norm(latent + torch.tanh(self.transition(torch.cat([latent, h], dim=-1))) * (intervals[index].to(summary.dtype) / float(max(self.horizon - 1, 1))))
            head_input = torch.cat([latent, h + state_anchor], dim=-1)
            irr_rate = F.softplus(self.irreversible_head(head_input).squeeze(-1)) * self.irreversible_scale
            irreversible = irreversible + irr_rate * intervals[index].to(summary.dtype)
            recovery = self.recovery_epsilon * torch.tanh(self.recovery_head(head_input).squeeze(-1))
            predictions.append(anchor - irreversible + recovery)
            irreversible_rates.append(irr_rate)
            recoveries.append(recovery)
        return torch.stack(predictions, dim=-1), torch.stack(irreversible_rates, dim=-1), torch.stack(recoveries, dim=-1)


class AttributionModel(nn.Module):
    """Matched H/D cell with exact H0 construction and paired initial states."""

    H1_INIT_SEED = 170911
    D1_INIT_SEED = 170912
    H0PM_INIT_SEED = 170913

    def __init__(self, history: str, decoder: str, *, base: N1HistoryQueryModel | None = None, context_cycles: int = 100, horizon: int = 5000, query_count: int = 128, device: torch.device | None = None) -> None:
        super().__init__()
        if history not in {"H0", "H0PM", "H1"} or decoder not in {"D0", "D1"}:
            raise ValueError("history must be H0/H0PM/H1 and decoder must be D0/D1")
        self.history = history
        self.decoder = decoder
        self.context_cycles = int(context_cycles)
        self.horizon = int(horizon)
        self.query_count = int(query_count)
        if base is None:
            base = N1HistoryQueryModel("N1-C0_DIRECT", query_count=query_count, context_cycles=context_cycles, horizon=horizon)
        self.base = base
        self.h0_encoder = ExactN1HistoryEncoder(base)
        self.h0_capacity_adapter = None
        if history == "H1":
            # Isolate H1's initialization so H1D0 and H1D1 share it exactly.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.H1_INIT_SEED)
                self.h1_encoder = ElectrochemicalDualAxisEncoder(context_cycles=context_cycles)
            self.direct_head = deepcopy(base.direct_head)
        else:
            self.h1_encoder = None
            self.direct_head = base.direct_head
            if history == "H0PM":
                # Isolate the generic capacity branch so its initialization is
                # shared across seeds while H0's original path remains seed-
                # controlled by the ordinary N1 construction.
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(self.H0PM_INIT_SEED)
                    self.h0_capacity_adapter = CapacityMatchedH0Adapter()
        if decoder == "D1":
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.D1_INIT_SEED)
                self.future_decoder = SignedDynamicsDecoder(context_cycles=context_cycles, horizon=horizon, query_count=query_count)
        else:
            self.future_decoder = None

    def history_summary(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.history in {"H0", "H0PM"}:
            summary = self.h0_encoder(curves, physical, cycle_mask)
            if self.history == "H0PM":
                assert self.h0_capacity_adapter is not None
                summary = self.h0_capacity_adapter(summary)
            return summary, None
        assert self.h1_encoder is not None
        return self.h1_encoder(curves, physical, cycle_mask)

    def forward(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor, anchor_soh: torch.Tensor) -> AttributionOutput:
        summary, weights = self.history_summary(curves, physical, cycle_mask)
        if self.decoder == "D0":
            trajectory = self.direct_head(summary) + anchor_soh.to(summary.dtype).unsqueeze(-1)
            return AttributionOutput(trajectory, summary, weights, None, None)
        assert self.future_decoder is not None
        trajectory, irreversible, recovery = self.future_decoder(summary, anchor_soh)
        return AttributionOutput(trajectory, summary, weights, irreversible, recovery)


def module_hash(module: nn.Module) -> str:
    """Small structural hash helper used by the runner's matching audit."""
    import hashlib
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8")); digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()

"""Relative Degradation Dynamics Encoder (B1).

The implementation is deliberately self contained.  It accepts only frozen
Moirai cycle tokens, a visible prefix mask, and the current visible SOH
anchor.  The only representation change relative to the Minimal-REL-TRUE B0
head is prefix-normalized multi-scale relative dynamics followed by a gated
fusion before the unchanged temporal encoder and anchor decoder.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn


_INTERPOLATION_CACHE: dict[tuple[str, str, int, int], torch.Tensor] = {}


def _deterministic_linear_interpolate(values: torch.Tensor, size: int) -> torch.Tensor:
    """Interpolate anchors with a fixed matrix multiply.

    The native CUDA interpolation backward is not available under the strict
    deterministic setting used by the experiment.  This is the same
    align-corners=True construction used by the locked B0 decoder, kept local
    so the B1 module has no dependency on another model family.
    """

    source = values.shape[-1]
    if source == size:
        return values
    key = (str(values.device), str(values.dtype), source, size)
    cached = _INTERPOLATION_CACHE.get(key)
    if cached is not None:
        return torch.matmul(values, cached.transpose(0, 1))
    positions = torch.linspace(0.0, float(source - 1), size, dtype=torch.float64)
    left = positions.floor().long()
    right = positions.ceil().long()
    fraction = positions - left.to(torch.float64)
    weights = torch.zeros(size, source, dtype=torch.float32)
    rows = torch.arange(size)
    weights[rows, left] += (1.0 - fraction).to(torch.float32)
    weights[rows, right] += fraction.to(torch.float32)
    weights = weights.to(device=values.device, dtype=values.dtype)
    _INTERPOLATION_CACHE[key] = weights
    return torch.matmul(values, weights.transpose(0, 1))


class RDEAnchoredTrajectoryModel(nn.Module):
    """B1 RDE encoder with the B0 SOH anchor and trajectory decoder."""

    scales = (1, 5, 20)

    def __init__(
        self,
        moirai_dim: int,
        hidden_dim: int = 128,
        horizon: int = 5000,
        anchor_count: int = 128,
        temporal_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.2,
        scale_attention_dim: int = 32,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if hidden_dim != 128:
            raise ValueError("B1 locks hidden_dim=128")
        if temporal_layers != 2 or n_heads != 4:
            raise ValueError("B1 locks a 2-layer, 4-head temporal encoder")
        if scale_attention_dim != 32:
            raise ValueError("B1 locks scale_attention_dim=32")
        self.horizon = horizon
        self.anchor_count = anchor_count
        self.hidden_dim = hidden_dim
        self.scale_attention_dim = scale_attention_dim
        self.eps = eps
        self.use_trajectory_baseline = True

        # This projection is byte-for-byte the B0 projection contract.
        self.moirai_projection = nn.Sequential(
            nn.LayerNorm(moirai_dim),
            nn.Linear(moirai_dim, hidden_dim),
            nn.GELU(),
        )

        # RDE scale routing.  Values are separate per scale as required by
        # the locked definition; the query projection is shared.
        self.scale_query = nn.Linear(hidden_dim, scale_attention_dim)
        self.scale_keys = nn.ModuleList(
            [nn.Linear(hidden_dim, scale_attention_dim) for _ in self.scales]
        )
        self.scale_values = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for _ in self.scales]
        )
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)

        # The remainder is the B0 temporal encoder and anchor decoder.
        self.cycle_position = nn.Parameter(torch.zeros(1, 100, hidden_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            layer,
            num_layers=temporal_layers,
            enable_nested_tensor=False,
        )
        self.anchor_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, anchor_count),
        )
        nn.init.normal_(self.cycle_position, std=0.02)
        self._last_diagnostics: dict[str, torch.Tensor] | None = None

    def _prefix_normalize(
        self,
        state: torch.Tensor,
        cycle_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Normalize each sample using only visible positions in float32."""

        state32 = state.float()
        weights = cycle_mask.to(dtype=torch.float32).unsqueeze(-1)
        count = weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean = (state32 * weights).sum(dim=1, keepdim=True) / count
        centered = state32 - mean
        variance = (centered.square() * weights).sum(dim=1, keepdim=True) / count
        normalized = centered / (variance + self.eps).sqrt()
        return normalized * weights

    def _relative_dynamics(
        self,
        normalized: torch.Tensor,
        cycle_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return fused dynamics and valid-scale attention in float32."""

        batch, cycles, _ = normalized.shape
        query = self.scale_query(normalized).float()
        deltas: list[torch.Tensor] = []
        valids: list[torch.Tensor] = []
        logits: list[torch.Tensor] = []
        values: list[torch.Tensor] = []
        for scale, key_layer, value_layer in zip(
            self.scales, self.scale_keys, self.scale_values
        ):
            previous = torch.zeros_like(normalized)
            valid = torch.zeros(batch, cycles, dtype=torch.bool, device=normalized.device)
            if scale < cycles:
                previous[:, scale:] = normalized[:, :-scale]
                valid[:, scale:] = cycle_mask[:, scale:] & cycle_mask[:, :-scale]
            delta = (normalized - previous) / float(scale)
            delta = delta * valid.unsqueeze(-1).to(delta)
            key = key_layer(delta).float()
            value = value_layer(delta).float()
            energy = (query * key).sum(dim=-1) / math.sqrt(self.scale_attention_dim)
            deltas.append(delta)
            valids.append(valid)
            logits.append(energy)
            values.append(value)

        valid_stack = torch.stack(valids, dim=-1)
        logits_stack = torch.stack(logits, dim=-1)
        # A finite floor avoids an all -inf softmax for context=1.  The
        # explicit mask and renormalization then make all-invalid positions
        # exactly zero and ensure invalid scales receive no mass.
        masked_logits = logits_stack.masked_fill(~valid_stack, -1e9)
        alpha = torch.softmax(masked_logits, dim=-1).float()
        alpha = alpha * valid_stack.to(alpha)
        alpha = alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        fused = torch.stack(
            [alpha[..., index].unsqueeze(-1) * values[index] for index in range(len(self.scales))],
            dim=0,
        ).sum(dim=0)
        fused = fused * cycle_mask.unsqueeze(-1).to(fused)
        return fused, alpha

    @staticmethod
    def _diagnostic_summary(
        normalized: torch.Tensor,
        dynamics: torch.Tensor,
        gate: torch.Tensor,
        cycle_mask: torch.Tensor,
        alpha: torch.Tensor,
        valid_scales: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        visible = cycle_mask
        visible_f = visible.to(torch.float32)
        visible_count = visible_f.sum().clamp_min(1.0)
        state_norm = normalized.float().norm(dim=-1)
        dynamics_norm = dynamics.float().norm(dim=-1)
        ratio = dynamics_norm / state_norm.clamp_min(1e-8)
        values: dict[str, torch.Tensor] = {
            "mean_gate": (gate.float().mean(dim=-1) * visible_f).sum() / visible_count,
            "gate_std": gate.float()[visible].std(unbiased=False)
            if bool(visible.any())
            else gate.new_zeros((), dtype=torch.float32),
            "state_norm": (state_norm * visible_f).sum() / visible_count,
            "dynamics_norm": (dynamics_norm * visible_f).sum() / visible_count,
            "dynamics_to_state_norm_ratio": (ratio * visible_f).sum() / visible_count,
            "visible_count": visible_count,
        }
        for index, scale in enumerate(RDEAnchoredTrajectoryModel.scales):
            valid = valid_scales[..., index].to(torch.float32)
            count = valid.sum().clamp_min(1.0)
            values[f"mean_alpha_s{scale}"] = (alpha[..., index] * valid).sum() / count
            values[f"valid_scale_count_s{scale}"] = valid.sum()
        return values

    def forward(
        self,
        moirai_features: torch.Tensor,
        cycle_mask: torch.Tensor,
        trajectory_baseline: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if moirai_features.ndim != 3 or cycle_mask.ndim != 2:
            raise ValueError("Expected [batch, cycles, 1152] features and [batch, cycles] mask")
        if moirai_features.shape[:2] != cycle_mask.shape:
            raise ValueError("Feature and mask prefixes must have matching shape")
        if moirai_features.shape[1] > self.cycle_position.shape[1]:
            raise ValueError("B1 supports at most 100 cycle tokens")

        state = self.moirai_projection(moirai_features.float()).float()
        normalized = self._prefix_normalize(state, cycle_mask.bool())
        dynamics, alpha = self._relative_dynamics(normalized, cycle_mask.bool())
        gate = torch.sigmoid(self.gate(torch.cat([normalized, dynamics], dim=-1)).float())
        fused = normalized + gate * dynamics
        fused = fused * cycle_mask.unsqueeze(-1).to(fused)
        self._last_diagnostics = self._diagnostic_summary(
            normalized,
            dynamics,
            gate,
            cycle_mask.bool(),
            alpha,
            self._valid_scale_mask(cycle_mask.bool()),
        )

        tokens = fused.to(dtype=state.dtype) + self.cycle_position[:, : moirai_features.shape[1]]
        tokens = tokens.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        tokens = self.temporal_encoder(tokens, src_key_padding_mask=~cycle_mask.bool())
        tokens = tokens.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        denominator = cycle_mask.sum(dim=1, keepdim=True).clamp_min(1)
        pooled = tokens.sum(dim=1) / denominator.to(tokens)
        anchors = self.anchor_head(pooled)
        trajectory = _deterministic_linear_interpolate(
            anchors.unsqueeze(1), self.horizon
        ).squeeze(1)
        if trajectory_baseline is not None:
            trajectory = trajectory + trajectory_baseline.reshape(-1, 1)
        return trajectory

    def _valid_scale_mask(self, cycle_mask: torch.Tensor) -> torch.Tensor:
        """Build the exact t-s validity mask used by the scale router."""

        batch, cycles = cycle_mask.shape
        masks: list[torch.Tensor] = []
        for scale in self.scales:
            valid = torch.zeros(batch, cycles, dtype=torch.bool, device=cycle_mask.device)
            if scale < cycles:
                valid[:, scale:] = cycle_mask[:, scale:] & cycle_mask[:, :-scale]
            masks.append(valid)
        return torch.stack(masks, dim=-1)

    def pop_diagnostics(self) -> dict[str, float] | None:
        if self._last_diagnostics is None:
            return None
        result: dict[str, float] = {}
        for key, value in self._last_diagnostics.items():
            result[key] = float(value.detach().cpu())
        self._last_diagnostics = None
        return result


def trainable_parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class FoundationSOCHierarchyOutput:
    trajectory: torch.Tensor
    residual: torch.Tensor
    residual_anchors: torch.Tensor
    local_gate: torch.Tensor
    cycle_attention: torch.Tensor


class SOCRegionEncoder(nn.Module):
    """Encode aligned charge/discharge SOC regions within each cycle."""

    def __init__(
        self,
        region_dim: int,
        hidden_dim: int,
        regions: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.regions = regions
        self.input_projection = nn.Sequential(
            nn.LayerNorm(region_dim),
            nn.Linear(region_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.region_position = nn.Parameter(
            torch.zeros(1, 1, regions, hidden_dim)
        )
        self.phase_embedding = nn.Embedding(2, hidden_dim)
        nn.init.normal_(self.region_position, std=0.02)

    def forward(self, regions: torch.Tensor) -> torch.Tensor:
        if regions.shape[-2] != self.regions:
            raise ValueError(
                f"Expected {self.regions} SOC regions, got {regions.shape[-2]}"
            )
        tokens = self.input_projection(regions.float())
        phase = torch.arange(self.regions, device=regions.device)
        phase = (phase >= self.regions // 2).long()
        return (
            tokens
            + self.region_position
            + self.phase_embedding(phase)[None, None]
        )


class FoundationSOCHierarchyAdapter(nn.Module):
    """Identity-safe hierarchy adapter over a frozen trajectory predictor.

    The frozen base prediction is supplied by the caller. This module only
    learns a bounded, smooth correction from causal foundation-cycle tokens,
    SOC-local curve regions, and cycle-level physical state.
    """

    def __init__(
        self,
        foundation_dim: int,
        region_dim: int,
        physical_dim: int,
        hidden_dim: int = 96,
        regions: int = 12,
        n_heads: int = 4,
        temporal_layers: int = 2,
        residual_anchors: int = 64,
        horizon: int = 5000,
        dropout: float = 0.15,
        max_residual: float = 0.18,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.residual_anchors = residual_anchors
        self.max_residual = max_residual

        self.foundation_projection = nn.Sequential(
            nn.LayerNorm(foundation_dim),
            nn.Linear(foundation_dim, hidden_dim),
        )
        self.soc_encoder = SOCRegionEncoder(
            region_dim=region_dim,
            hidden_dim=hidden_dim,
            regions=regions,
            dropout=dropout,
        )
        if hidden_dim % n_heads:
            raise ValueError("hidden_dim must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.local_query = nn.Linear(hidden_dim, hidden_dim)
        self.local_key = nn.Linear(hidden_dim, hidden_dim)
        self.local_value = nn.Linear(hidden_dim, hidden_dim)
        self.local_output = nn.Linear(hidden_dim, hidden_dim)
        self.local_dropout = nn.Dropout(dropout)
        self.local_gate = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )
        self.physical_state = nn.Sequential(
            nn.LayerNorm(physical_dim * 3),
            nn.Linear(physical_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.cycle_position = nn.Parameter(torch.zeros(1, 100, hidden_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 3,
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
        self.cycle_score = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.summary = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4),
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
        )
        self.anchor_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, residual_anchors),
        )
        nn.init.zeros_(self.anchor_head[-1].weight)
        nn.init.zeros_(self.anchor_head[-1].bias)
        nn.init.normal_(self.cycle_position, std=0.02)

    @staticmethod
    def _causal_physical_state(
        physical: torch.Tensor,
        cycle_mask: torch.Tensor,
    ) -> torch.Tensor:
        values = physical.float().masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        first = values[:, :1].expand_as(values)
        previous = torch.cat([values[:, :1], values[:, :-1]], dim=1)
        return torch.cat([values, values - first, values - previous], dim=-1)

    def forward(
        self,
        base_trajectory: torch.Tensor,
        foundation_cycle_tokens: torch.Tensor,
        soc_regions: torch.Tensor,
        physical_features: torch.Tensor,
        cycle_mask: torch.Tensor,
    ) -> FoundationSOCHierarchyOutput:
        cycle_mask = cycle_mask.bool()
        batch, cycles, regions, _ = soc_regions.shape
        foundation = self.foundation_projection(foundation_cycle_tokens.float())
        local = self.soc_encoder(soc_regions)
        query = self.local_query(foundation).reshape(
            batch, cycles, self.n_heads, self.head_dim
        )
        key = self.local_key(local).reshape(
            batch, cycles, regions, self.n_heads, self.head_dim
        )
        value = self.local_value(local).reshape(
            batch, cycles, regions, self.n_heads, self.head_dim
        )
        local_attention = torch.einsum(
            "bchd,bcrhd->bchr", query, key
        ) / math.sqrt(self.head_dim)
        local_attention = self.local_dropout(local_attention.softmax(dim=-1))
        local_summary = torch.einsum(
            "bchr,bcrhd->bchd", local_attention, value
        ).reshape(batch, cycles, -1)
        local_summary = self.local_output(local_summary)
        gate = self.local_gate(torch.cat([foundation, local_summary], dim=-1))
        state = self.physical_state(
            self._causal_physical_state(physical_features, cycle_mask)
        )
        tokens = foundation + gate * local_summary + state
        tokens = tokens + self.cycle_position[:, :cycles]
        tokens = tokens.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        tokens = self.temporal_encoder(
            tokens,
            src_key_padding_mask=~cycle_mask,
        )
        tokens = tokens.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)

        count = cycle_mask.sum(dim=1, keepdim=True).clamp_min(1)
        mean = tokens.sum(dim=1) / count.to(tokens)
        last_index = count.squeeze(1) - 1
        last = tokens[torch.arange(batch, device=tokens.device), last_index]
        first = tokens[:, 0]
        scores = self.cycle_score(tokens).squeeze(-1)
        scores = scores.masked_fill(~cycle_mask, torch.finfo(scores.dtype).min)
        attention = scores.softmax(dim=1)
        attended = torch.einsum("bc,bch->bh", attention, tokens)
        representation = self.summary(torch.cat([first, mean, last, attended], dim=-1))

        anchors = self.max_residual * torch.tanh(self.anchor_head(representation))
        residual = F.interpolate(
            anchors.unsqueeze(1),
            size=self.horizon,
            mode="linear",
            align_corners=True,
        ).squeeze(1)
        trajectory = base_trajectory.float() + residual
        visible_gate = gate.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        return FoundationSOCHierarchyOutput(
            trajectory=trajectory,
            residual=residual,
            residual_anchors=anchors,
            local_gate=visible_gate,
            cycle_attention=attention,
        )


@dataclass
class MultiFoundationSOCHierarchyOutput:
    trajectory: torch.Tensor
    fixed_trajectory: torch.Tensor
    mixture_trajectory: torch.Tensor
    residual: torch.Tensor
    member_weights: torch.Tensor
    residual_anchors: torch.Tensor


class MultiFoundationSOCHierarchyAdapter(nn.Module):
    """Stagewise credibility correction over a fixed foundation ensemble."""

    def __init__(
        self,
        member_count: int,
        foundation_dim: int,
        region_dim: int,
        physical_dim: int,
        fixed_weights: tuple[float, ...],
        hidden_dim: int = 96,
        regions: int = 12,
        n_heads: int = 4,
        temporal_layers: int = 2,
        mixture_anchors: int = 32,
        residual_anchors: int = 64,
        horizon: int = 5000,
        dropout: float = 0.15,
        max_residual: float = 0.12,
        max_logit_shift: float = 1.25,
    ) -> None:
        super().__init__()
        if len(fixed_weights) != member_count:
            raise ValueError("fixed_weights must match member_count")
        weights = torch.tensor(fixed_weights, dtype=torch.float32)
        weights = weights / weights.sum()
        self.member_count = member_count
        self.horizon = horizon
        self.max_residual = max_residual
        self.max_logit_shift = max_logit_shift
        self.register_buffer("fixed_weights", weights)
        self.register_buffer("fixed_logits", weights.log())

        self.member_projection = nn.Sequential(
            nn.LayerNorm(foundation_dim),
            nn.Linear(foundation_dim, hidden_dim),
            nn.GELU(),
        )
        self.member_embedding = nn.Parameter(
            torch.zeros(1, 1, member_count, hidden_dim)
        )
        self.member_attention = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        nn.init.zeros_(self.member_attention[-1].weight)
        nn.init.zeros_(self.member_attention[-1].bias)
        self.soc_encoder = SOCRegionEncoder(
            region_dim=region_dim,
            hidden_dim=hidden_dim,
            regions=regions,
            dropout=dropout,
        )
        self.local_query = nn.Linear(hidden_dim, hidden_dim)
        self.local_key = nn.Linear(hidden_dim, hidden_dim)
        self.local_value = nn.Linear(hidden_dim, hidden_dim)
        self.local_gate = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )
        self.physical_state = nn.Sequential(
            nn.LayerNorm(physical_dim * 3),
            nn.Linear(physical_dim * 3, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.cycle_position = nn.Parameter(torch.zeros(1, 100, hidden_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 3,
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
        self.cycle_score = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.summary = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4),
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
        )
        self.weight_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, mixture_anchors * member_count),
        )
        self.credibility_head = nn.Sequential(
            nn.LayerNorm(4),
            nn.Linear(4, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, mixture_anchors),
        )
        self.residual_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, residual_anchors),
        )
        nn.init.zeros_(self.weight_head[-1].weight)
        nn.init.zeros_(self.weight_head[-1].bias)
        nn.init.zeros_(self.credibility_head[-1].weight)
        nn.init.zeros_(self.credibility_head[-1].bias)
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)
        nn.init.normal_(self.member_embedding, std=0.02)
        nn.init.normal_(self.cycle_position, std=0.02)
        self.mixture_anchors = mixture_anchors

    def forward(
        self,
        member_trajectories: torch.Tensor,
        foundation_cycle_tokens: torch.Tensor,
        soc_regions: torch.Tensor,
        physical_features: torch.Tensor,
        cycle_mask: torch.Tensor,
        raw_soh: torch.Tensor | None = None,
    ) -> MultiFoundationSOCHierarchyOutput:
        cycle_mask = cycle_mask.bool()
        batch, cycles, members, _ = foundation_cycle_tokens.shape
        if members != self.member_count:
            raise ValueError("Unexpected foundation member count")
        member_tokens = self.member_projection(foundation_cycle_tokens.float())
        member_tokens = member_tokens + self.member_embedding
        member_logits = self.member_attention(member_tokens).squeeze(-1)
        member_logits = member_logits + self.fixed_logits[None, None]
        member_cycle_weights = member_logits.softmax(dim=-1)
        foundation = torch.einsum(
            "bcm,bcmh->bch", member_cycle_weights, member_tokens
        )

        local = self.soc_encoder(soc_regions)
        query = self.local_query(foundation)
        key = self.local_key(local)
        value = self.local_value(local)
        local_attention = torch.einsum("bch,bcrh->bcr", query, key)
        local_attention = local_attention / math.sqrt(query.shape[-1])
        local_attention = local_attention.softmax(dim=-1)
        local_summary = torch.einsum("bcr,bcrh->bch", local_attention, value)
        gate = self.local_gate(torch.cat([foundation, local_summary], dim=-1))
        state = FoundationSOCHierarchyAdapter._causal_physical_state(
            physical_features, cycle_mask
        )
        tokens = foundation + gate * local_summary + self.physical_state(state)
        tokens = tokens + self.cycle_position[:, :cycles]
        tokens = tokens.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        tokens = self.temporal_encoder(tokens, src_key_padding_mask=~cycle_mask)
        tokens = tokens.masked_fill(~cycle_mask.unsqueeze(-1), 0.0)
        count = cycle_mask.sum(dim=1, keepdim=True).clamp_min(1)
        mean = tokens.sum(dim=1) / count.to(tokens)
        last_index = count.squeeze(1) - 1
        last = tokens[torch.arange(batch, device=tokens.device), last_index]
        scores = self.cycle_score(tokens).squeeze(-1)
        scores = scores.masked_fill(~cycle_mask, torch.finfo(scores.dtype).min)
        cycle_attention = scores.softmax(dim=1)
        attended = torch.einsum("bc,bch->bh", cycle_attention, tokens)
        representation = self.summary(
            torch.cat([tokens[:, 0], mean, last, attended], dim=-1)
        )

        logit_shift = self.weight_head(representation).reshape(
            batch, self.member_count, self.mixture_anchors
        )
        if raw_soh is not None:
            observed = raw_soh.float()
            member_prefix = member_trajectories[:, :, :cycles].float()
            visible = cycle_mask[:, None].to(member_prefix)
            count_float = visible.sum(dim=-1).clamp_min(1.0)
            error = member_prefix - observed[:, None]
            mean_absolute = (error.abs() * visible).sum(dim=-1) / count_float
            last_index = cycle_mask.sum(dim=1).clamp_min(1) - 1
            recent_start = (last_index - 4).clamp_min(0)
            positions = torch.arange(cycles, device=cycle_mask.device)
            recent = cycle_mask & (positions[None] >= recent_start[:, None])
            recent_float = recent[:, None].to(member_prefix)
            recent_count = recent_float.sum(dim=-1).clamp_min(1.0)
            recent_absolute = (
                error.abs() * recent_float
            ).sum(dim=-1) / recent_count
            gather_last = last_index[:, None, None].expand(-1, self.member_count, 1)
            gather_start = recent_start[:, None, None].expand(-1, self.member_count, 1)
            last_error = error.gather(2, gather_last).squeeze(-1)
            member_slope = (
                member_prefix.gather(2, gather_last)
                - member_prefix.gather(2, gather_start)
            ).squeeze(-1)
            observed_slope = observed.gather(1, last_index[:, None]).squeeze(1)
            observed_slope = observed_slope - observed.gather(
                1, recent_start[:, None]
            ).squeeze(1)
            slope_error = member_slope - observed_slope[:, None]
            credibility = torch.stack(
                [mean_absolute, recent_absolute, last_error, slope_error],
                dim=-1,
            ).clamp(-5.0, 5.0)
            logit_shift = logit_shift + self.credibility_head(credibility)
        logit_shift = self.max_logit_shift * torch.tanh(logit_shift)
        logit_shift = F.interpolate(
            logit_shift,
            size=self.horizon,
            mode="linear",
            align_corners=True,
        )
        member_weights = (
            self.fixed_logits[None, :, None] + logit_shift
        ).softmax(dim=1)
        fixed_trajectory = torch.einsum(
            "m,bmh->bh", self.fixed_weights, member_trajectories.float()
        )
        mixture_trajectory = torch.einsum(
            "bmh,bmh->bh", member_weights, member_trajectories.float()
        )
        residual_anchors = self.max_residual * torch.tanh(
            self.residual_head(representation)
        )
        residual = F.interpolate(
            residual_anchors.unsqueeze(1),
            size=self.horizon,
            mode="linear",
            align_corners=True,
        ).squeeze(1)
        return MultiFoundationSOCHierarchyOutput(
            trajectory=mixture_trajectory + residual,
            fixed_trajectory=fixed_trajectory,
            mixture_trajectory=mixture_trajectory,
            residual=residual,
            member_weights=member_weights,
            residual_anchors=residual_anchors,
        )

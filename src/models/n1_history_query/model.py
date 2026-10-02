"""Matched N1 history/query models.

The module deliberately keeps C0--C3 in one implementation so that the
incremental comparisons change only the requested component:

* C0: direct pooled history trajectory head;
* C1: future-cycle query cross-attention;
* C2: C1 plus q/chi/dq latent readouts;
* C3: C2 plus top-2 sparse experts in the history blocks.

All candidates predict an absolute encoded SOH trajectory.  No q_K skip,
residual anchor, EOL input, or battery-specific time normalization is used.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


def interpolate_queries(query_values: torch.Tensor, query_positions: torch.Tensor, horizon: int = 5000) -> torch.Tensor:
    """Linearly interpolate global-cycle query values onto [0, horizon).

    ``query_positions`` is shared across the batch and is expressed in physical
    cycle indices.  It never depends on EOL or a battery-specific lifetime.
    """
    if query_values.ndim != 2 or query_positions.ndim != 1:
        raise ValueError("query_values must be [B,Q] and query_positions [Q]")
    if query_values.shape[1] != query_positions.numel():
        raise ValueError("query/query-position length mismatch")
    positions = torch.arange(horizon, device=query_values.device, dtype=query_positions.dtype)
    right = torch.searchsorted(query_positions, positions).clamp(1, query_positions.numel() - 1)
    left = right - 1
    denom = (query_positions[right] - query_positions[left]).clamp_min(1e-6)
    weight = (positions - query_positions[left]) / denom
    left_values = query_values[:, left]
    right_values = query_values[:, right]
    result = left_values + weight.unsqueeze(0) * (right_values - left_values)
    return result


class CycleEncoder(nn.Module):
    def __init__(self, in_channels: int, physical_dim: int, d_model: int) -> None:
        super().__init__()
        self.curve = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=9, stride=4, padding=4),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=7, stride=4, padding=3),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(8),
        )
        self.projection = nn.Sequential(
            nn.Linear(64 * 8 + physical_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(self, curves: torch.Tensor, physical: torch.Tensor) -> torch.Tensor:
        batch, cycles, channels, length = curves.shape
        encoded = self.curve(curves.reshape(batch * cycles, channels, length)).flatten(1)
        encoded = encoded.reshape(batch, cycles, -1)
        return self.projection(torch.cat([encoded, physical], dim=-1))


class SparseMoE(nn.Module):
    def __init__(self, d_model: int, hidden: int, num_experts: int = 4, top_k: int = 2) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, d_model))
            for _ in range(num_experts)
        ])
        self.last_probs: torch.Tensor | None = None
        self.last_topk: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.router(x)
        probs = F.softmax(logits, dim=-1)
        top_values, top_indices = torch.topk(probs, self.top_k, dim=-1)
        top_values = top_values / top_values.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        output = torch.zeros_like(x)
        for expert_id, expert in enumerate(self.experts):
            selected = (top_indices == expert_id)
            if not selected.any():
                continue
            expert_value = expert(x)
            weight = (selected * top_values).sum(dim=-1, keepdim=True)
            output = output + weight * expert_value
        assignment = F.one_hot(top_indices, num_classes=self.num_experts).float().sum(dim=-2)
        assignment = assignment / float(self.top_k)
        importance = probs.mean(dim=(0, 1))
        load = assignment.mean(dim=(0, 1))
        load_balance = self.num_experts * torch.sum(importance * load)
        self.last_probs = probs.detach()
        self.last_topk = top_indices.detach()
        return output, load_balance, probs


class HistoryBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, hidden: int, dropout: float, use_moe: bool) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.use_moe = use_moe
        if use_moe:
            self.ff = SparseMoE(d_model, hidden, num_experts=4, top_k=2)
        else:
            self.ff = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d_model))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        normalized = self.norm1(x)
        attended, _ = self.attn(normalized, normalized, normalized, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.dropout(attended)
        normalized = self.norm2(x)
        if self.use_moe:
            ff, balance, probs = self.ff(normalized)
        else:
            ff = self.ff(normalized)
            balance = x.new_zeros(())
            probs = x.new_zeros((*x.shape[:2], 1))
        return x + self.dropout(ff), balance, probs


@dataclass
class N1Output:
    trajectory_queries: torch.Tensor
    history: torch.Tensor
    semantics: torch.Tensor
    moe_balance: torch.Tensor
    router_probs: torch.Tensor


class N1HistoryQueryModel(nn.Module):
    def __init__(
        self,
        candidate: str,
        in_channels: int = 4,
        physical_dim: int = 3,
        d_model: int = 128,
        history_layers: int = 4,
        n_heads: int = 8,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        query_count: int = 128,
        context_cycles: int = 100,
        horizon: int = 5000,
    ) -> None:
        super().__init__()
        if candidate not in {"N1-C0_DIRECT", "N1-C1_FQD", "N1-C2_DSFQD", "N1-C3_MOE_DSFQD"}:
            raise ValueError(f"unknown N1 candidate: {candidate}")
        self.candidate = candidate
        self.context_cycles = context_cycles
        self.horizon = horizon
        self.query_count = query_count
        self.use_query = candidate != "N1-C0_DIRECT"
        self.use_semantics = candidate in {"N1-C2_DSFQD", "N1-C3_MOE_DSFQD"}
        self.use_moe = candidate == "N1-C3_MOE_DSFQD"
        self.cycle_encoder = CycleEncoder(in_channels, physical_dim, d_model)
        self.position = nn.Parameter(torch.zeros(1, context_cycles, d_model))
        self.history_blocks = nn.ModuleList([
            HistoryBlock(d_model, n_heads, hidden_dim, dropout, self.use_moe)
            for _ in range(history_layers)
        ])
        self.history_norm = nn.LayerNorm(d_model)
        positions = torch.linspace(float(context_cycles), float(horizon - 1), query_count)
        self.register_buffer("query_positions", positions, persistent=True)
        self.time_embedding = nn.Sequential(nn.Linear(2, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.query_attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.query_norm = nn.LayerNorm(d_model)
        self.direct_head = nn.Sequential(nn.Linear(d_model, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, query_count))
        self.absolute_head = nn.Sequential(nn.Linear(d_model, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1))
        self.semantic_heads = nn.ModuleDict({name: nn.Linear(d_model, 1) for name in ("q", "chi", "dq")})

    def _time_features(self, positions: torch.Tensor) -> torch.Tensor:
        scaled = positions / float(max(self.horizon - 1, 1))
        return torch.stack([scaled, scaled.square()], dim=-1)

    def forward(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor | None = None) -> N1Output:
        history = self.cycle_encoder(curves, physical) + self.position[:, :curves.shape[1]]
        padding = None if cycle_mask is None else ~cycle_mask.bool()
        balances = []
        routers = []
        for block in self.history_blocks:
            history, balance, probs = block(history, padding)
            balances.append(balance)
            routers.append(probs)
        history = self.history_norm(history)
        if self.use_query:
            query_positions = self.query_positions.to(history.dtype)
            query = self.time_embedding(self._time_features(query_positions).to(history.device)).unsqueeze(0).expand(history.shape[0], -1, -1)
            queried, _ = self.query_attention(query, history, history, key_padding_mask=padding, need_weights=False)
            queried = self.query_norm(queried)
            trajectory_queries = self.absolute_head(queried).squeeze(-1)
        else:
            if cycle_mask is None:
                pooled = history.mean(dim=1)
            else:
                weights = cycle_mask.to(history.dtype).unsqueeze(-1)
                pooled = (history * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
            trajectory_queries = self.direct_head(pooled)
        if self.use_semantics:
            semantics = torch.cat([self.semantic_heads[name](history) for name in ("q", "chi", "dq")], dim=-1)
        else:
            semantics = history.new_zeros(history.shape[0], history.shape[1], 3)
        if routers:
            router_probs = torch.cat([p.unsqueeze(1) for p in routers], dim=1)
            moe_balance = torch.stack(balances).mean()
        else:
            router_probs = history.new_zeros(history.shape[0], 0, history.shape[1], 1)
            moe_balance = history.new_zeros(())
        return N1Output(trajectory_queries, history, semantics, moe_balance, router_probs)

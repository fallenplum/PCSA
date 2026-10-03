from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from src.models.n1_history_query.model import N1HistoryQueryModel
from .residual_adapter import ZeroInitResidualAdapter


N4_VARIANTS = (
    "N4-R0_MEAN",
    "N4-R1_GLOBAL_CTRL",
    "N4-R2_RECENT_SUMMARY",
    "N4-R3_RECENT_GLOBAL_CONTRAST",
)
AdapterVariant = Literal["N4-R1_GLOBAL_CTRL", "N4-R2_RECENT_SUMMARY", "N4-R3_RECENT_GLOBAL_CONTRAST"]


@dataclass
class N4Output:
    trajectory_queries: torch.Tensor
    history: torch.Tensor
    s_global: torch.Tensor
    s_50: torch.Tensor
    s_25: torch.Tensor
    s_k: torch.Tensor
    residual: torch.Tensor
    readout: torch.Tensor


def _masked_mean(history: torch.Tensor, mask: torch.Tensor, width: int | None = None) -> torch.Tensor:
    """Mean over the last valid tokens, never over padding."""
    batch, length, _ = history.shape
    mask = mask.bool()
    if width is not None:
        positions = torch.arange(length, device=history.device).unsqueeze(0).expand(batch, -1)
        valid_count = mask.sum(dim=1, keepdim=True)
        first = (valid_count - min(width, length)).clamp_min(0)
        selected = mask & (positions >= first)
    else:
        selected = mask
    weights = selected.to(history.dtype).unsqueeze(-1)
    return (history * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def compute_history_summaries(
    history: torch.Tensor,
    cycle_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    if history.ndim != 3 or history.shape[-1] != 128:
        raise ValueError(f"expected history [B,L,128], got {tuple(history.shape)}")
    if cycle_mask is None:
        cycle_mask = torch.ones(history.shape[:2], dtype=torch.bool, device=history.device)
    cycle_mask = cycle_mask.bool()
    global_summary = _masked_mean(history, cycle_mask)
    summary_50 = _masked_mean(history, cycle_mask, width=50)
    summary_25 = _masked_mean(history, cycle_mask, width=25)
    valid_count = cycle_mask.sum(dim=1).clamp_min(1)
    last_index = valid_count - 1
    batch_index = torch.arange(history.shape[0], device=history.device)
    summary_k = history[batch_index, last_index]
    return {"s_global": global_summary, "s_50": summary_50, "s_25": summary_25, "s_k": summary_k}


class LockedTransformerReadout(nn.Module):
    """N4 readout candidates around the exact N1A-V4/S0 H0 graph."""

    def __init__(self, variant: str, d_model: int = 128, dropout: float = 0.1,
                 context_cycles: int = 100, horizon: int = 5000, query_count: int = 128) -> None:
        super().__init__()
        if variant not in N4_VARIANTS:
            raise ValueError(f"unsupported N4 variant: {variant}")
        self.variant = variant
        self.core = N1HistoryQueryModel(
            "N1-C0_DIRECT", d_model=d_model, history_layers=4, n_heads=8,
            hidden_dim=256, dropout=dropout, query_count=query_count,
            context_cycles=context_cycles, horizon=horizon,
        )
        self.adapter = None if variant == "N4-R0_MEAN" else ZeroInitResidualAdapter(d_model=d_model)

    @property
    def query_positions(self) -> torch.Tensor:
        return self.core.query_positions

    @property
    def cycle_encoder(self) -> nn.Module:
        return self.core.cycle_encoder

    @property
    def direct_head(self) -> nn.Module:
        return self.core.direct_head

    def core_state(self) -> dict[str, torch.Tensor]:
        """Only the locked active H0 path, excluding N4 side modules."""
        prefixes = ("cycle_encoder.", "position", "history_blocks.", "history_norm.", "direct_head.")
        return {name: value.detach().cpu().clone() for name, value in self.core.state_dict().items()
                if name.startswith(prefixes)}

    def _history(self, curves: torch.Tensor, physical: torch.Tensor,
                 cycle_mask: torch.Tensor | None) -> torch.Tensor:
        history = self.core.cycle_encoder(curves, physical)
        history = history + self.core.position[:, :curves.shape[1]]
        padding = None if cycle_mask is None else ~cycle_mask.bool()
        for block in self.core.history_blocks:
            history, _, _ = block(history, padding)
        return self.core.history_norm(history)

    def forward(
        self,
        curves: torch.Tensor,
        physical: torch.Tensor,
        cycle_mask: torch.Tensor | None = None,
        component_mask: str | None = None,
    ) -> N4Output:
        history = self._history(curves, physical, cycle_mask)
        summaries = compute_history_summaries(history, cycle_mask)
        s_global = summaries["s_global"]
        if self.variant == "N4-R0_MEAN":
            residual = torch.zeros_like(s_global)
        elif self.variant == "N4-R1_GLOBAL_CTRL":
            residual = self.adapter(torch.cat([s_global, s_global, s_global, s_global], dim=-1))
        elif self.variant == "N4-R2_RECENT_SUMMARY":
            residual = self.adapter(torch.cat([s_global, summaries["s_50"], summaries["s_25"], summaries["s_k"]], dim=-1))
        else:
            d_50 = summaries["s_50"] - s_global
            d_25 = summaries["s_25"] - s_global
            d_k = summaries["s_k"] - s_global
            if component_mask == "ZERO_D50":
                d_50 = torch.zeros_like(d_50)
            elif component_mask == "ZERO_D25":
                d_25 = torch.zeros_like(d_25)
            elif component_mask == "ZERO_DK":
                d_k = torch.zeros_like(d_k)
            elif component_mask == "ZERO_ALL_CONTRAST":
                d_50 = torch.zeros_like(d_50)
                d_25 = torch.zeros_like(d_25)
                d_k = torch.zeros_like(d_k)
            elif component_mask not in (None, "FULL_R3"):
                raise ValueError(component_mask)
            residual = self.adapter(torch.cat([s_global, d_50, d_25, d_k], dim=-1))
        readout = s_global + residual
        trajectory_queries = self.core.direct_head(readout)
        return N4Output(
            trajectory_queries=trajectory_queries,
            history=history,
            s_global=s_global,
            s_50=summaries["s_50"],
            s_25=summaries["s_25"],
            s_k=summaries["s_k"],
            residual=residual,
            readout=readout,
        )


def build_n4_model(variant: str, config: dict) -> LockedTransformerReadout:
    return LockedTransformerReadout(
        variant=variant,
        d_model=int(config["d_model"]),
        dropout=float(config["dropout"]),
        context_cycles=int(config["context_cycles"]),
        horizon=int(config["horizon"]),
        query_count=int(config["query_count"]),
    )

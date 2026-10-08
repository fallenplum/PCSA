"""M0: the audited T1 graph, changing only its history mixer.

Official Mamba2 is mandatory. No replacement implementation is available.
Masks must be a nonempty contiguous prefix; gaps are rejected explicitly.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from functools import partial

import numpy as np
import torch
from torch import nn

from src.models.n1_history_query.model import N1HistoryQueryModel, interpolate_queries


def query_indices() -> np.ndarray:
    return np.rint(np.linspace(100, 4999, 128)).astype(np.int64)


def validate_mask(mask: torch.Tensor) -> None:
    if mask.ndim != 2 or not mask.bool().any(dim=1).all():
        raise ValueError("cycle mask must contain a nonempty prefix")
    if ((~mask[:, :-1].bool()) & mask[:, 1:].bool()).any():
        raise ValueError("non-contiguous cycle mask is not supported")


def masked_future_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # Convert BEFORE subtraction, multiplication or reduction. Masked NaN and
    # large sentinels must not enter the arithmetic or the backward graph.
    valid = mask.bool()
    error = torch.where(valid, pred.float(), 0.0) - torch.where(valid, target.float(), 0.0)
    return error.square().sum(dtype=torch.float32) / valid.sum(dtype=torch.float32).clamp_min(1)


class OfficialResidualMamba2(nn.Module):
    def __init__(self, expand: int = 2, d_state: int = 64) -> None:
        super().__init__()
        try:
            cls = importlib.import_module("mamba_ssm.modules.mamba2").Mamba2
            block = importlib.import_module("mamba_ssm.modules.block").Block
            init = importlib.import_module("mamba_ssm.models.mixer_seq_simple")._init_weights
        except (ImportError, AttributeError) as exc:
            raise RuntimeError("BLOCKED_OFFICIAL_MAMBA2_DEPENDENCY; no fallback") from exc
        self.blocks = nn.ModuleList([
            block(128, mixer_cls=partial(cls, layer_idx=i, d_state=d_state,
                  d_conv=4, expand=expand, headdim=64, use_mem_eff_path=True),
                  mlp_cls=nn.Identity, norm_cls=nn.LayerNorm,
                  fused_add_norm=False, residual_in_fp32=False)
            for i in range(4)
        ])
        self.dropout = nn.Dropout(0.1)
        self.norm = nn.LayerNorm(128)
        self.apply(partial(init, n_layer=4, n_residuals_per_layer=1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        validate_mask(mask)
        weight = mask.unsqueeze(-1)
        x = torch.where(weight, x, 0.0)
        residual = None
        for block in self.blocks:
            x, residual = block(x, residual=residual)
            x = torch.where(weight, self.dropout(x), 0.0)
            residual = torch.where(weight, residual, 0.0)
        x = self.norm((x + residual).to(self.norm.weight.dtype))
        return torch.where(weight, x, 0.0)


@dataclass
class M0Output:
    trajectory_queries: torch.Tensor
    history: torch.Tensor


class M0Model(nn.Module):
    def __init__(self, variant: str, capacity: dict | None = None) -> None:
        super().__init__()
        if variant not in {"R0", "R1", "R2", "R3"}:
            raise ValueError(variant)
        self.variant = variant
        # Construct the entire original N1 model first, preserving exactly its
        # initialization order (including historically inactive query heads).
        self.core = N1HistoryQueryModel("N1-C0_DIRECT", d_model=128,
            history_layers=4, n_heads=8, hidden_dim=256, dropout=0.1,
            query_count=128, context_cycles=100, horizon=5000)
        rng_state = torch.get_rng_state()
        inactive = ("time_embedding.", "query_attention.", "query_norm.",
                    "absolute_head.", "semantic_heads.")
        for name, p in self.core.named_parameters():
            if name.startswith(inactive):
                p.requires_grad_(False)
        if variant != "R0":
            self.core.history_blocks = nn.ModuleList()
            self.core.history_norm = nn.Identity()
            self.core.position.requires_grad_(variant == "R2")
            self.mamba = OfficialResidualMamba2(**(capacity if variant == "R3" else {}))
        else:
            self.mamba = None
        # Mixer construction must not alter shared training RNG state.
        torch.set_rng_state(rng_state)

    @property
    def query_positions(self) -> torch.Tensor:
        return self.core.query_positions

    def forward(self, curves: torch.Tensor, physical: torch.Tensor,
                cycle_mask: torch.Tensor, soh_prefix: torch.Tensor) -> M0Output:
        validate_mask(cycle_mask)
        if curves.shape[1] != 100 or soh_prefix.shape[1] != 100:
            raise ValueError("M0 requires the first 100 observable cycles")
        if not cycle_mask[:, 99].all():
            raise ValueError("cycle 100 anchor must be observed")
        history = self.encode_history(curves, physical, cycle_mask)
        weight = cycle_mask.to(history.dtype).unsqueeze(-1)
        pooled = (history * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1)
        residual = self.core.direct_head(pooled)
        return M0Output(residual + soh_prefix[:, 99].to(residual.dtype).unsqueeze(-1), history)

    def encode_history(self, curves: torch.Tensor, physical: torch.Tensor,
                       mask: torch.Tensor) -> torch.Tensor:
        validate_mask(mask)
        weight = mask.unsqueeze(-1)
        curves = torch.where(weight.unsqueeze(-1), curves, 0.0)
        physical = torch.where(weight, physical, 0.0)
        x = self.core.cycle_encoder(curves, physical)
        if self.variant in {"R0", "R2"}:
            x = x + self.core.position[:, :x.shape[1]]
        if self.variant == "R0":
            for block in self.core.history_blocks:
                x, _, _ = block(x, ~mask.bool())
            return self.core.history_norm(x)
        return self.mamba(x, mask)

    def full_trajectory(self, output: M0Output) -> torch.Tensor:
        return interpolate_queries(output.trajectory_queries.float(), self.query_positions.float(), 5000)

"""Minimal local-cycle branch for the N32 attribution experiment.

The module deliberately wraps the already locked SADT path.  The local branch
is inserted after ``CycleEncoder`` and before the original positional encoding
and Transformer history blocks.  It never changes the decoder or the SOH100
anchor.  ABS and DELTA candidates share every layer except the deterministic
input transform, while K1/K5 differ only in the depthwise cycle kernel.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn


class LocalPatchCycleEncoder(nn.Module):
    """Encode fixed 15x20 V/I/Q patches and optionally mix along cycles."""

    def __init__(self, kernel_size: int = 1, patch_count: int = 15, patch_size: int = 20, width: int = 32, d_model: int = 128) -> None:
        super().__init__()
        if kernel_size not in (1, 5):
            raise ValueError("N32 only permits cycle kernels 1 and 5")
        if patch_count * patch_size != 300:
            raise ValueError("N32 local patches must cover all 300 samples")
        self.kernel_size = int(kernel_size)
        self.patch_count = int(patch_count)
        self.patch_size = int(patch_size)
        self.width = int(width)
        self.patch_projection = nn.Linear(3 * patch_size, width)
        self.patch_norm = nn.LayerNorm(width)
        padding = 2 if kernel_size == 5 else 0
        self.cycle_mixer = nn.Conv1d(width, width, kernel_size=kernel_size, padding=padding, groups=width, bias=True)
        self.cycle_norm = nn.LayerNorm(width)
        self.output_projection = nn.Linear(width, d_model)
        # The local path is a zero-start residual.  In addition to the outer
        # W_zero in N32LocalCycleModel, this keeps the branch's own output
        # zero at initialization and makes its early optimization auditable.
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def patch_features(self, local_curves: torch.Tensor) -> torch.Tensor:
        """Return [B,100,15,32] patch features before cycle mixing."""
        if local_curves.ndim != 4 or local_curves.shape[2] != 3 or local_curves.shape[3] != 300:
            raise ValueError(f"expected [B,100,3,300], got {tuple(local_curves.shape)}")
        b, cycles, _, _ = local_curves.shape
        # The input is contiguous after the explicit cast/clone in the Dataset.
        patches = local_curves.reshape(b, cycles, 3, self.patch_count, self.patch_size)
        patches = patches.permute(0, 1, 3, 2, 4).reshape(b, cycles, self.patch_count, 3 * self.patch_size)
        return torch.nn.functional.gelu(self.patch_norm(self.patch_projection(patches)))

    def forward(self, local_curves: torch.Tensor, cycle_mask: torch.Tensor | None = None) -> torch.Tensor:
        z = self.patch_features(local_curves)
        b, cycles, patches, width = z.shape
        # Each patch has its own length-100 sequence, with the width channels
        # mixed depthwise.  K1 is pointwise in cycle; K5 sees only +/-2 cycles.
        seq = z.permute(0, 2, 3, 1).reshape(b * patches, width, cycles)
        mixed = self.cycle_mixer(seq).reshape(b, patches, width, cycles).permute(0, 3, 1, 2)
        z = self.cycle_norm(z + mixed)
        if cycle_mask is not None:
            z = z * cycle_mask.to(z.dtype).view(b, cycles, 1, 1)
        pooled = z.mean(dim=2)
        return self.output_projection(pooled)


class N32LocalCycleModel(nn.Module):
    """B0 SADT or one of the four zero-start local-cycle variants."""

    CELLS = {"B0_SADT", "C1_ABS_K1", "C2_ABS_K5", "C3_DELTA_K1", "C4_DELTA_K5"}

    def __init__(self, cell: str, base: nn.Module, d_model: int = 128) -> None:
        super().__init__()
        if cell not in self.CELLS:
            raise ValueError(cell)
        self.cell = cell
        self.base = base
        self.d_model = int(d_model)
        self.use_local = cell != "B0_SADT"
        if self.use_local:
            kernel = 5 if cell.endswith("K5") else 1
            self.local_encoder = LocalPatchCycleEncoder(kernel_size=kernel, d_model=d_model)
        positions = self.base.query_positions.detach().float()
        self.register_buffer("query_positions_copy", positions, persistent=True)

    @property
    def query_positions(self) -> torch.Tensor:
        return self.base.query_positions

    def _delta_input(self, curves: torch.Tensor, cycle_mask: torch.Tensor) -> torch.Tensor:
        # The canonical tensors are already source-train standardized by the
        # Dataset.  Cast before subtraction: this prevents a second float16
        # quantization step, but cannot recover information lost on disk.
        x = curves[:, :, :3, :].float()
        first = x[:, :5]
        first_mask = cycle_mask[:, :5].to(x.dtype).view(x.shape[0], 5, 1, 1)
        ref = (first * first_mask).sum(dim=1, keepdim=True) / first_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        return (x - ref).float()

    def transformer_tokens(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_base = self.base.cycle_encoder(curves, physical)
        if not self.use_local:
            h_in = h_base
            local = torch.zeros_like(h_base)
        else:
            local_input = curves[:, :, :3, :].float()
            if self.cell.startswith("C3") or self.cell.startswith("C4"):
                local_input = self._delta_input(curves, cycle_mask)
            h_local = self.local_encoder(local_input, cycle_mask)
            # The final Linear(32,128) inside LocalPatchCycleEncoder is the
            # prescribed W_zero.  It is zero initialized, while its input is
            # nonzero, so the projection itself receives a finite gradient on
            # the first update (unlike stacking two zero projections).
            local = h_local
            h_in = h_base + local
        history = h_in + self.base.position[:, :curves.shape[1]]
        padding = ~cycle_mask.bool()
        for block in self.base.history_blocks:
            history, _, _ = block(history, padding)
        history = self.base.history_norm(history)
        return history, local

    @staticmethod
    def _pool(history: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.to(history.dtype).unsqueeze(-1)
        return (history * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

    def forward(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor, anchor: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        history, local = self.transformer_tokens(curves, physical, cycle_mask)
        pooled = self._pool(history, cycle_mask)
        raw_queries = self.base.direct_head(pooled)
        queries = raw_queries + anchor.to(raw_queries.dtype).unsqueeze(-1)
        diagnostics = {
            "local_token_norm_ratio": float((local.float().norm(dim=-1).mean() / history.float().norm(dim=-1).mean().clamp_min(1e-8)).detach().cpu()),
            "local_projection_norm": float(self.local_encoder.output_projection.weight.float().norm().detach().cpu()) if self.use_local else 0.0,
            "local_branch_norm": float(local.float().norm(dim=-1).mean().detach().cpu()),
            "history_norm": float(history.float().norm(dim=-1).mean().detach().cpu()),
            "initial_equivalence_path": not self.use_local,
        }
        return queries, diagnostics


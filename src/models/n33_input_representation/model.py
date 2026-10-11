"""N33 input representation attribution under the exact SADT path.

The four candidate branches share one parameterized patch encoder.  Only the
observable curve transform (absolute vs first-five-cycle delta) and whether
patch-specific position information is retained are changed.  The no-position
control still carries an equal-sized parameter bank, but uses its mean across
patches, so every patch receives the same bias and no patch identity survives.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn


class N33PatchEncoder(nn.Module):
    """Shared local representation encoder with a position-preserving control."""

    def __init__(
        self,
        position_mode: str = "pos",
        patch_count: int = 15,
        patch_size: int = 20,
        width: int = 32,
        d_model: int = 128,
    ) -> None:
        super().__init__()
        if position_mode not in {"pos", "none"}:
            raise ValueError("N33 position_mode must be 'pos' or 'none'")
        if patch_count * patch_size != 300:
            raise ValueError("N33 patches must cover all 300 curve samples")
        self.position_mode = position_mode
        self.patch_count = int(patch_count)
        self.patch_size = int(patch_size)
        self.width = int(width)
        self.patch_projection = nn.Linear(3 * patch_size, width)
        self.patch_norm = nn.LayerNorm(width)
        # The same bank exists in both controls.  In ``none`` mode it is
        # averaged over patches before broadcast, so it cannot encode patch id.
        self.patch_position = nn.Parameter(torch.zeros(1, patch_count, width))
        nn.init.normal_(self.patch_position, mean=0.0, std=0.02)
        self.cycle_pointwise = nn.Conv1d(width, width, kernel_size=1, groups=width, bias=True)
        self.cycle_norm = nn.LayerNorm(width)
        self.output_projection = nn.Linear(width, d_model)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def patch_features(self, curves: torch.Tensor) -> torch.Tensor:
        if curves.ndim != 4 or curves.shape[2:] != (3, 300):
            raise ValueError(f"expected [B,100,3,300], got {tuple(curves.shape)}")
        b, cycles, _, _ = curves.shape
        patches = curves.reshape(b, cycles, 3, self.patch_count, self.patch_size)
        patches = patches.permute(0, 1, 3, 2, 4).reshape(b, cycles, self.patch_count, 3 * self.patch_size)
        return torch.nn.functional.gelu(self.patch_norm(self.patch_projection(patches)))

    def hidden_representation(self, curves: torch.Tensor, cycle_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Return the pre-projection local representation used by audits.

        The public correction projection is zero-initialized so every candidate
        starts exactly at B0.  Position sensitivity therefore cannot be tested
        on ``forward`` before training; this helper exposes the non-zero hidden
        representation without changing the trained model path.
        """
        z = self.patch_features(curves)
        if self.position_mode == "pos":
            position = self.patch_position
        else:
            position = self.patch_position.mean(dim=1, keepdim=True)
        z = z + position.to(z.dtype)
        b, cycles, patches, width = z.shape
        sequence = z.permute(0, 2, 3, 1).reshape(b * patches, width, cycles)
        mixed = self.cycle_pointwise(sequence)
        mixed = mixed.reshape(b, patches, width, cycles).permute(0, 3, 1, 2)
        z = self.cycle_norm(z + mixed)
        if cycle_mask is not None:
            z = z * cycle_mask.to(z.dtype).view(b, cycles, 1, 1)
        pooled = z.mean(dim=2)
        return pooled

    def forward(self, curves: torch.Tensor, cycle_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.output_projection(self.hidden_representation(curves, cycle_mask))


class N33InputRepresentationModel(nn.Module):
    """B0 SADT plus equal-capacity representation variants."""

    CELLS = {
        "B0_SADT",
        "M0_NULL_POS",
        "C1_ABS_POS",
        "C2_ABS_NOPOS",
        "C3_DELTA_POS",
        "C4_DELTA_NOPOS",
    }

    def __init__(self, cell: str, base: nn.Module, d_model: int = 128) -> None:
        super().__init__()
        if cell not in self.CELLS:
            raise ValueError(cell)
        self.cell = cell
        self.base = base
        self.d_model = int(d_model)
        self.use_local = cell != "B0_SADT"
        if self.use_local:
            self.position_mode = "none" if cell.endswith("NOPOS") else "pos"
            self.local_encoder = N33PatchEncoder(position_mode=self.position_mode, d_model=d_model)
        self.register_buffer("query_positions_copy", self.base.query_positions.detach().float(), persistent=True)

    @property
    def query_positions(self) -> torch.Tensor:
        return self.base.query_positions

    def _delta_input(self, curves: torch.Tensor, cycle_mask: torch.Tensor) -> torch.Tensor:
        x = curves[:, :, :3, :].float()
        first = x[:, :5]
        first_mask = cycle_mask[:, :5].to(x.dtype).view(x.shape[0], 5, 1, 1)
        reference = (first * first_mask).sum(dim=1, keepdim=True) / first_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        return (x - reference).float()

    def transformer_tokens(
        self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_base = self.base.cycle_encoder(curves, physical)
        if not self.use_local:
            h_in = h_base
            local = torch.zeros_like(h_base)
        else:
            if self.cell == "M0_NULL_POS":
                local_input = torch.zeros_like(curves[:, :, :3, :], dtype=torch.float32)
            elif self.cell.startswith("C3") or self.cell.startswith("C4"):
                local_input = self._delta_input(curves, cycle_mask)
            else:
                local_input = curves[:, :, :3, :].float()
            local = self.local_encoder(local_input, cycle_mask)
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

    def forward(
        self,
        curves: torch.Tensor,
        physical: torch.Tensor,
        cycle_mask: torch.Tensor,
        anchor: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        history, local = self.transformer_tokens(curves, physical, cycle_mask)
        pooled = self._pool(history, cycle_mask)
        raw_queries = self.base.direct_head(pooled)
        queries = raw_queries + anchor.to(raw_queries.dtype).unsqueeze(-1)
        diagnostics: dict[str, Any] = {
            "local_token_norm_ratio": float((local.float().norm(dim=-1).mean() / history.float().norm(dim=-1).mean().clamp_min(1e-8)).detach().cpu()),
            "local_projection_norm": float(self.local_encoder.output_projection.weight.float().norm().detach().cpu()) if self.use_local else 0.0,
            "local_branch_norm": float(local.float().norm(dim=-1).mean().detach().cpu()),
            "history_norm": float(history.float().norm(dim=-1).mean().detach().cpu()),
            "initial_equivalence_path": not self.use_local,
        }
        return queries, diagnostics

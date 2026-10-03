"""Verified Mamba2 dependency gate.

This module intentionally does not provide a homemade SSM fallback. N3-H1 is
valid only when the actual mamba_ssm Mamba2 implementation is importable.
"""
from __future__ import annotations

import importlib
import importlib.metadata
from functools import partial

import torch
from torch import nn


def audit_mamba_environment() -> dict:
    spec = importlib.util.find_spec("mamba_ssm")
    if spec is None:
        return {
            "available": False,
            "status": "NOT_RUN_DEPENDENCY_FAILURE",
            "reason": "mamba_ssm is not importable; no homemade replacement was used",
        }
    try:
        version = importlib.metadata.version("mamba-ssm")
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
    try:
        module = importlib.import_module("mamba_ssm.modules.mamba2")
        cls = getattr(module, "Mamba2", None)
        return {
            "available": cls is not None,
            "status": "PASS" if cls is not None else "NOT_RUN_DEPENDENCY_FAILURE",
            "version": version,
            "module_path": getattr(module, "__file__", None),
            "class_path": "mamba_ssm.modules.mamba2.Mamba2" if cls is not None else None,
            "reason": None if cls is not None else "Mamba2 class is unavailable",
        }
    except Exception as exc:  # pragma: no cover - environment-specific
        return {
            "available": False,
            "status": "NOT_RUN_DEPENDENCY_FAILURE",
            "version": version,
            "reason": repr(exc),
        }


class Mamba2HistoryBackbone(nn.Module):
    """Actual mamba_ssm Mamba2 stack used by the N3-H1 experiment.

    The input and output contract remains ``[batch, cycles, d_model]``.  No
    learned positional embedding is added here: Mamba2 receives the ordered
    cycle sequence directly, matching the H1 protocol.
    """

    def __init__(self, d_model: int = 128, layers: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        audit = audit_mamba_environment()
        if not audit["available"]:
            raise RuntimeError(f"N3-H1 requires actual mamba_ssm Mamba2: {audit}")
        module = importlib.import_module("mamba_ssm.modules.mamba2")
        cls = getattr(module, "Mamba2")
        block_module = importlib.import_module("mamba_ssm.modules.block")
        block_cls = getattr(block_module, "Block")
        init_module = importlib.import_module("mamba_ssm.models.mixer_seq_simple")
        init_weights = getattr(init_module, "_init_weights")
        self.blocks = nn.ModuleList([
            block_cls(
                d_model,
                mixer_cls=partial(
                    cls,
                    layer_idx=i,
                    d_state=64,
                    d_conv=4,
                    expand=2,
                    headdim=64,
                    use_mem_eff_path=True,
                ),
                mlp_cls=nn.Identity,
                norm_cls=nn.LayerNorm,
                fused_add_norm=False,
                residual_in_fp32=False,
            )
            for i in range(layers)
        ])
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
        # Use the same output-projection rescaling as the official MixerModel.
        self.apply(partial(init_weights, n_layer=layers, n_residuals_per_layer=1))

    def forward(
        self,
        embeddings: torch.Tensor,
        cycle_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        history = embeddings
        mask = None if cycle_mask is None else cycle_mask.to(history.dtype).unsqueeze(-1)
        if mask is not None:
            history = history * mask
        residual = None
        for block in self.blocks:
            history, residual = block(history, residual=residual)
            history = self.dropout(history)
            if mask is not None:
                history = history * mask
        residual = (history + residual) if residual is not None else history
        return self.norm(residual.to(dtype=self.norm.weight.dtype))

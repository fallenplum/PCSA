"""Verified Mamba2 dependency gate.

This module intentionally does not provide a homemade SSM fallback. N3-H1 is
valid only when the actual mamba_ssm Mamba2 implementation is importable.
"""
from __future__ import annotations

import importlib
import importlib.metadata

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

    def __init__(self, d_model: int = 128, layers: int = 4) -> None:
        super().__init__()
        audit = audit_mamba_environment()
        if not audit["available"]:
            raise RuntimeError(f"N3-H1 requires actual mamba_ssm Mamba2: {audit}")
        module = importlib.import_module("mamba_ssm.modules.mamba2")
        cls = getattr(module, "Mamba2")
        self.blocks = nn.ModuleList([
            cls(
                d_model=d_model,
                d_state=64,
                d_conv=4,
                expand=2,
                headdim=64,
                use_mem_eff_path=True,
            )
            for _ in range(layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        embeddings: torch.Tensor,
        cycle_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        history = embeddings
        mask = None if cycle_mask is None else cycle_mask.to(history.dtype).unsqueeze(-1)
        if mask is not None:
            history = history * mask
        for block in self.blocks:
            history = block(history)
            if mask is not None:
                history = history * mask
        return self.norm(history)

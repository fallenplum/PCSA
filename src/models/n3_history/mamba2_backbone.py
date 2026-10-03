"""Verified Mamba2 dependency gate.

This module intentionally does not provide a homemade SSM fallback. N3-H1 is
valid only when the actual mamba_ssm Mamba2 implementation is importable.
"""
from __future__ import annotations

import importlib
import importlib.metadata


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

"""Leakage-safe B4 target-geometry analysis utilities."""

from .geometry_metrics import (
    K,
    HMAX,
    RANKS,
    FoldArrays,
    load_fold_arrays,
    fit_masked_basis,
    evaluate_rank_grid,
    fit_oracle_coefficients,
    trajectory_metrics,
)

__all__ = [
    "K",
    "HMAX",
    "RANKS",
    "FoldArrays",
    "load_fold_arrays",
    "fit_masked_basis",
    "evaluate_rank_grid",
    "fit_oracle_coefficients",
    "trajectory_metrics",
]

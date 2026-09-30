"""Descriptive normalized-life PCA audit.

This module uses true EOL only inside the explicitly labelled descriptive
analysis.  Its coordinates are never passed to a deployment model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .geometry_metrics import NORMALIZED_LIFE_RANKS, K


def resample_normalized_life(residual: np.ndarray, mask: np.ndarray, indices: np.ndarray, points: int = 64) -> np.ndarray:
    rows: list[np.ndarray] = []
    for battery in indices:
        valid = np.flatnonzero(mask[battery] & (np.arange(mask.shape[1]) >= K))
        if len(valid) < 2:
            raise ValueError(f"battery {battery} has fewer than two future points")
        values = residual[battery, valid]
        source_u = np.linspace(0.0, 1.0, len(values), dtype=np.float64)
        target_u = np.linspace(0.0, 1.0, points, dtype=np.float64)
        rows.append(np.interp(target_u, source_u, values))
    if not rows:
        raise ValueError("no normalized-life rows")
    return np.vstack(rows)


def fit_pca(train_rows: np.ndarray) -> dict[str, Any]:
    mean = train_rows.mean(axis=0)
    centered = train_rows - mean
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    eigenvalues = singular * singular
    total = float(eigenvalues.sum())
    cumulative = np.cumsum(eigenvalues) / max(total, 1e-12)
    return {"mean": mean, "components": vt, "eigenvalues": eigenvalues, "train_cumulative_evr": cumulative}


def project_reconstruct(rows: np.ndarray, fit: dict[str, Any], rank: int) -> np.ndarray:
    centered = rows - fit["mean"][None, :]
    components = fit["components"][:rank]
    return fit["mean"][None, :] + (centered @ components.T) @ components


def pca_evr(rows: np.ndarray, reconstruction: np.ndarray, mean: np.ndarray) -> float:
    sse = float(((rows - reconstruction) ** 2).sum())
    baseline = float(((rows - mean[None, :]) ** 2).sum())
    return float(1.0 - sse / max(baseline, 1e-12))


def run_normalized_life_audit(residual: np.ndarray, mask: np.ndarray, train_indices: np.ndarray, val_indices: np.ndarray) -> dict[str, Any]:
    train_rows = resample_normalized_life(residual, mask, train_indices)
    val_rows = resample_normalized_life(residual, mask, val_indices)
    fit = fit_pca(train_rows)
    ranks: dict[str, Any] = {}
    for rank in NORMALIZED_LIFE_RANKS:
        train_reconstruction = project_reconstruct(train_rows, fit, rank)
        val_reconstruction = project_reconstruct(val_rows, fit, rank)
        ranks[str(rank)] = {
            "train_cumulative_evr": float(fit["train_cumulative_evr"][rank - 1]),
            "validation_reconstruction_evr": pca_evr(val_rows, val_reconstruction, fit["mean"]),
            "train_reconstruction_evr": pca_evr(train_rows, train_reconstruction, fit["mean"]),
        }
    def threshold_rank(values: list[float], threshold: float) -> int | None:
        for rank, value in zip(NORMALIZED_LIFE_RANKS, values):
            if value >= threshold:
                return rank
        return None
    train_values = [ranks[str(rank)]["train_cumulative_evr"] for rank in NORMALIZED_LIFE_RANKS]
    val_values = [ranks[str(rank)]["validation_reconstruction_evr"] for rank in NORMALIZED_LIFE_RANKS]
    return {
        "scope": "DESCRIPTIVE_ONLY_TRUE_EOL_USED",
        "coordinate": "normalized_life_u_in_[0,1]",
        "points": 64,
        "fit_scope": "source_train_only",
        "ranks": ranks,
        "rank_for_train_90": threshold_rank(train_values, 0.90),
        "rank_for_train_95": threshold_rank(train_values, 0.95),
        "rank_for_train_98": threshold_rank(train_values, 0.98),
        "rank_for_validation_90": threshold_rank(val_values, 0.90),
        "rank_for_validation_95": threshold_rank(val_values, 0.95),
        "rank_for_validation_98": threshold_rank(val_values, 0.98),
        "mean": fit["mean"],
        "components": fit["components"][:16],
    }

"""Post-hoc oracle mixture diagnostics and source-train scalar controls."""
from __future__ import annotations

import numpy as np

from .metric_harmonization import battery_equal_mape, per_battery_mape


def hard_oracle(b0: np.ndarray, b5: np.ndarray, target: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e0 = per_battery_mape(b0, target, mask)
    e5 = per_battery_mape(b5, target, mask)
    choose_b5 = e5 < e0
    return np.where(choose_b5[:, None], b5, b0), choose_b5


def convex_alpha_mse(b0: np.ndarray, b5: np.ndarray, target: np.ndarray, mask: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
    out = np.zeros(b0.shape[0], dtype=np.float64)
    for i in range(b0.shape[0]):
        valid = mask[i]
        f = b0[i, valid]
        s = b5[i, valid]
        y = target[i, valid]
        delta = s - f
        out[i] = np.clip(np.sum((y - f) * delta) / (np.sum(delta * delta) + epsilon), 0.0, 1.0)
    return out


def convex_alpha_mape(b0: np.ndarray, b5: np.ndarray, target: np.ndarray, mask: np.ndarray, grid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    if grid is None:
        grid = np.arange(0.0, 1.0001, 0.01)
    alphas = np.zeros(b0.shape[0], dtype=np.float64)
    errors = np.zeros(b0.shape[0], dtype=np.float64)
    for i in range(b0.shape[0]):
        candidates = np.stack([(1.0 - a) * b0[i] + a * b5[i] for a in grid])
        m = np.repeat(mask[i][None, :], len(grid), axis=0)
        scores = per_battery_mape(candidates, np.repeat(target[i][None, :], len(grid), axis=0), m)
        j = int(np.nanargmin(scores))
        alphas[i], errors[i] = float(grid[j]), float(scores[j])
    return alphas, errors


def global_scalar_from_oof(b0: np.ndarray, b5: np.ndarray, target: np.ndarray, mask: np.ndarray, grid: np.ndarray | None = None) -> tuple[float, dict[str, float]]:
    """Select one alpha by source-train OOF battery-equal MAPE."""
    if grid is None:
        grid = np.arange(0.0, 1.0001, 0.05)
    scores = []
    for alpha in grid:
        mix = (1.0 - alpha) * b0 + alpha * b5
        scores.append(battery_equal_mape(mix, target, mask))
    j = int(np.argmin(scores))
    return float(grid[j]), {"alpha": float(grid[j]), "source_train_oof_battery_equal_mape_percent": float(scores[j]), "grid_min": float(grid[0]), "grid_max": float(grid[-1])}

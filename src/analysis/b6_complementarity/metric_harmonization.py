"""Locked paper-style development metrics for B6.

All primary values are computed per battery first, then averaged within a
fold.  Point-weighted aggregates are retained only as diagnostics.
"""
from __future__ import annotations

import numpy as np


def per_battery_mape(prediction: np.ndarray, target: np.ndarray, mask: np.ndarray) -> np.ndarray:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if prediction.shape != target.shape or prediction.shape != mask.shape:
        raise ValueError("prediction, target, mask must have identical shapes")
    actual_pred = 0.8 + 0.2 * prediction
    actual_target = 0.8 + 0.2 * target
    out = np.full(prediction.shape[0], np.nan, dtype=np.float64)
    for i in range(prediction.shape[0]):
        valid = mask[i]
        if not valid.any():
            continue
        out[i] = np.mean(np.abs(actual_pred[i, valid] - actual_target[i, valid]) / np.maximum(actual_target[i, valid], 0.01)) * 100.0
    return out


def battery_equal_mape(prediction: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    values = per_battery_mape(prediction, target, mask)
    return float(np.nanmean(values))


def paper_style_metrics(prediction: np.ndarray, target: np.ndarray, mask: np.ndarray) -> dict[str, float | int]:
    values = per_battery_mape(prediction, target, mask)
    point_values = np.abs((0.8 + 0.2 * prediction) - (0.8 + 0.2 * target)) / np.maximum(0.8 + 0.2 * target, 0.01) * 100.0
    return {
        "battery_equal_mape_percent": float(np.nanmean(values)),
        "point_weighted_mape_percent_diagnostic": float(point_values[mask].mean()),
        "battery_count": int(np.isfinite(values).sum()),
    }

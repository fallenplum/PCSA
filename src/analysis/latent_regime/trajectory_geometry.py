"""Deterministic geometry helpers for the B2 representation audit."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from scipy.stats import spearmanr


def cosine_distance(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Return pairwise cosine distance with zero-vector protection."""

    query = np.asarray(query, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    q_norm = np.linalg.norm(query, axis=-1, keepdims=True)
    r_norm = np.linalg.norm(reference, axis=-1, keepdims=True)
    q = query / np.maximum(q_norm, 1e-12)
    r = reference / np.maximum(r_norm, 1e-12)
    distance = 1.0 - q @ r.T
    return np.clip(distance, 0.0, 2.0)


def trajectory_l1(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Return mean absolute distance over the normalized 64-point horizon."""

    q = np.asarray(query, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    if q.ndim == 1:
        q = q[None, :]
    if r.ndim == 1:
        r = r[None, :]
    return np.mean(np.abs(q[:, None, :] - r[None, :, :]), axis=-1)


def trajectory_l2(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Return root mean square distance over the normalized horizon."""

    q = np.asarray(query, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    if q.ndim == 1:
        q = q[None, :]
    if r.ndim == 1:
        r = r[None, :]
    return np.sqrt(np.mean((q[:, None, :] - r[None, :, :]) ** 2, axis=-1))


def spearman(x: Iterable[float], y: Iterable[float]) -> float:
    """Return a finite Spearman coefficient or NaN for a constant input."""

    x_array = np.asarray(list(x), dtype=np.float64)
    y_array = np.asarray(list(y), dtype=np.float64)
    valid = np.isfinite(x_array) & np.isfinite(y_array)
    if int(valid.sum()) < 3:
        return float("nan")
    if np.unique(x_array[valid]).size < 2 or np.unique(y_array[valid]).size < 2:
        return float("nan")
    return float(spearmanr(x_array[valid], y_array[valid]).statistic)


def interpolate_normalized(values: np.ndarray, length: int) -> np.ndarray:
    """Interpolate a normalized trajectory to a requested integer horizon."""

    values = np.asarray(values, dtype=np.float64)
    if length <= 0:
        return np.zeros(0, dtype=np.float64)
    if values.size == 0:
        return np.zeros(length, dtype=np.float64)
    if values.size == 1:
        return np.repeat(values, length)
    source = np.linspace(0.0, 1.0, values.size)
    target = np.linspace(0.0, 1.0, length)
    return np.interp(target, source, values)


def physical_soh(normalized_soh: np.ndarray) -> np.ndarray:
    """Convert the repository's normalized SOH back to the metric scale."""

    return np.asarray(normalized_soh, dtype=np.float64) * 0.2 + 0.8


def mape_percent(prediction: np.ndarray, target: np.ndarray) -> float:
    """Compute the locked physical-SOH MAPE in percent."""

    pred = physical_soh(prediction)
    truth = physical_soh(target)
    if pred.size == 0:
        return float("nan")
    return float(np.mean(np.abs(pred - truth) / np.maximum(np.abs(truth), 0.01)) * 100.0)

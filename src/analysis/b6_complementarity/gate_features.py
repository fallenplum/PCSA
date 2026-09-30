"""Prefix-only B6 gate feature construction."""
from __future__ import annotations

import numpy as np


def disagreement_features(b0_prediction: np.ndarray, b5_prediction: np.ndarray) -> np.ndarray:
    """Inputs are residuals on all 5000 fixed coordinates, without EOL masks."""
    if b0_prediction.shape != b5_prediction.shape:
        raise ValueError("branch prediction shapes differ")
    if b0_prediction.ndim != 2 or b0_prediction.shape[1] != 5000:
        raise ValueError("B6 disagreement summaries require fixed Hmax=5000")
    delta = b5_prediction.astype(np.float64) - b0_prediction.astype(np.float64)
    h = delta.shape[1]
    thirds = np.array_split(np.arange(h), 3)
    cosine = np.sum(b0_prediction * b5_prediction, axis=1) / (np.linalg.norm(b0_prediction, axis=1) * np.linalg.norm(b5_prediction, axis=1) + 1e-12)
    return np.column_stack([
        np.mean(np.abs(delta), axis=1),
        np.sqrt(np.mean(delta * delta, axis=1)),
        np.max(np.abs(delta), axis=1),
        delta[:, -1],
        np.mean(delta[:, thirds[0]], axis=1),
        np.mean(delta[:, thirds[1]], axis=1),
        np.mean(delta[:, thirds[2]], axis=1),
        cosine,
    ]).astype(np.float32)


def build_gate_features(b0_prefix: np.ndarray, b5_coefficients: np.ndarray, b0_prediction: np.ndarray, b5_prediction: np.ndarray) -> np.ndarray:
    if b0_prefix.ndim != 2 or b0_prefix.shape[1] != 128:
        raise ValueError("B0 prefix representation must be [N,128]")
    if b5_coefficients.ndim != 2 or b5_coefficients.shape[1] != 8:
        raise ValueError("B5 coefficients must be [N,8]")
    return np.column_stack([b0_prefix, b5_coefficients, disagreement_features(b0_prediction, b5_prediction)]).astype(np.float32)

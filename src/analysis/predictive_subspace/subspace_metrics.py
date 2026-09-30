"""Metrics for comparing B4 and B5 functional subspaces."""

from __future__ import annotations

import numpy as np
from scipy.linalg import subspace_angles


def row_orthonormal_basis(functions: np.ndarray) -> np.ndarray:
    """Return an orthonormal row basis for ``[rank, horizon]`` functions."""

    values = np.asarray(functions, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("functions must be two-dimensional")
    _u, _s, vt = np.linalg.svd(values, full_matrices=False)
    rank = min(values.shape)
    return vt[:rank]


def principal_angle_summary(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float | list[float]]:
    """Compute principal angles and projection distance between row spaces."""

    ref = row_orthonormal_basis(reference)
    cand = row_orthonormal_basis(candidate)
    angles = np.rad2deg(subspace_angles(ref.T, cand.T))
    ref_projection = ref.T @ ref
    cand_projection = cand.T @ cand
    distance = float(np.linalg.norm(ref_projection - cand_projection, ord="fro"))
    return {
        "principal_angles_degrees": angles.astype(float).tolist(),
        "largest_principal_angle_degrees": float(np.max(angles)) if angles.size else 0.0,
        "mean_principal_angle_degrees": float(np.mean(angles)) if angles.size else 0.0,
        "projection_matrix_frobenius_distance": distance,
        "reference_rank": int(ref.shape[0]),
        "candidate_rank": int(cand.shape[0]),
    }


def basis_smoothness(functions: np.ndarray) -> dict[str, float]:
    """Return second-difference smoothness summaries."""

    values = np.asarray(functions, dtype=np.float64)
    second = np.diff(values, n=2, axis=1)
    squared = np.square(second)
    return {
        "second_difference_squared_sum": float(squared.sum()),
        "second_difference_squared_mean": float(squared.mean()) if squared.size else 0.0,
        "row_l2_mean": float(np.linalg.norm(values, axis=1).mean()),
    }

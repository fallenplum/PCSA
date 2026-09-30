"""Fixed absolute-horizon cubic B-spline basis used by B5.

The spline grid is defined on the fixed output offset ``0..HMAX-1``.  It
never uses a battery-specific endpoint or any future label, so the same matrix
can be used at deployment for every battery.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline


def build_cubic_spline_matrix(horizon: int = 5000, control_points: int = 64) -> np.ndarray:
    """Return ``[horizon, control_points]`` cubic B-spline evaluations.

    A clamped knot vector is constructed on the absolute normalized horizon
    ``[0, 1]``.  The matrix is deterministic and contains no data-dependent
    coordinates.
    """

    horizon = int(horizon)
    control_points = int(control_points)
    degree = 3
    if horizon < 2 or control_points <= degree:
        raise ValueError("horizon and control_points are too small for cubic splines")
    interior_count = control_points - degree - 1
    interior = np.linspace(0.0, 1.0, interior_count + 2, dtype=np.float64)[1:-1]
    knots = np.concatenate(
        [np.zeros(degree + 1, dtype=np.float64), interior, np.ones(degree + 1, dtype=np.float64)]
    )
    x = np.linspace(0.0, 1.0, horizon, dtype=np.float64)
    matrix = np.empty((horizon, control_points), dtype=np.float64)
    for index in range(control_points):
        coefficients = np.zeros(control_points, dtype=np.float64)
        coefficients[index] = 1.0
        matrix[:, index] = BSpline(knots, coefficients, degree, extrapolate=False)(x)
    if not np.isfinite(matrix).all():
        raise FloatingPointError("cubic spline matrix contains non-finite values")
    return matrix.astype(np.float32)

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


WINDOWS = (3, 5, 10, 20, 50)
TAUS = (25.0, 100.0, 500.0, 2000.0)


def _slope(values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    x = np.arange(len(values), dtype=np.float64)
    return float(np.polyfit(x, values, 1)[0])


def _window_stats(values: np.ndarray, context: int) -> list[float]:
    stats: list[float] = []
    prefix = values[:context]
    for window in WINDOWS:
        segment = prefix[-min(window, context) :]
        stats.extend((float(segment.mean()), _slope(segment), float(segment.std())))
    return stats


def residual_state_features(
    prediction: np.ndarray,
    observed_trajectory: np.ndarray,
    context_cycles: np.ndarray,
) -> np.ndarray:
    """Build identity-free states using only observations before context."""

    prediction = np.asarray(prediction, dtype=np.float64)
    observed = np.asarray(observed_trajectory, dtype=np.float64)
    contexts = np.asarray(context_cycles, dtype=np.int64)
    if prediction.shape != observed.shape or prediction.ndim != 2:
        raise ValueError("prediction and observed_trajectory must be equal [N, T] arrays")
    if len(contexts) != len(prediction):
        raise ValueError("context_cycles must contain one value per sample")

    rows: list[list[float]] = []
    horizon = prediction.shape[1]
    for row, context_value in enumerate(contexts):
        context = int(context_value)
        if not 1 <= context <= horizon:
            raise ValueError(f"context {context} is outside [1, {horizon}]")
        target_prefix = observed[row, :context]
        prediction_prefix = prediction[row, :context]
        residual_prefix = target_prefix - prediction_prefix
        rows.append(
            [
                np.log1p(context) / np.log1p(horizon),
                context / float(horizon),
                float(target_prefix[-1]),
                float(prediction_prefix[-1]),
                *_window_stats(residual_prefix, context),
                *_window_stats(target_prefix, context),
                *_window_stats(prediction_prefix, context),
            ]
        )
    return np.asarray(rows, dtype=np.float64)


def _future_basis(context: int, horizon: int) -> np.ndarray:
    distance = np.maximum(np.arange(horizon, dtype=np.float64) - context + 1.0, 0.0)
    normalized = distance / max(float(horizon - context), 1.0)
    columns = [np.ones(horizon, dtype=np.float64)]
    columns.extend(np.exp(-distance / tau) for tau in TAUS)
    columns.extend(
        (
            normalized,
            normalized * np.exp(-distance / 100.0),
            normalized * np.exp(-distance / 500.0),
        )
    )
    basis = np.stack(columns, axis=1)
    basis[:context] = 0.0
    return basis


def oracle_residual_coefficients(
    residual: np.ndarray,
    masks: np.ndarray,
    contexts: np.ndarray,
    ridge_alpha: float = 1e-3,
) -> np.ndarray:
    """Project future residuals onto the fixed transport basis for supervision."""

    residual = np.asarray(residual, dtype=np.float64)
    masks = np.asarray(masks, dtype=bool)
    contexts = np.asarray(contexts, dtype=np.int64)
    coefficients = []
    for row, context_value in enumerate(contexts):
        context = int(context_value)
        basis = _future_basis(context, residual.shape[1])
        valid = masks[row].copy()
        valid[:context] = False
        design = basis[valid]
        target = residual[row, valid]
        if len(target) == 0:
            coefficients.append(np.zeros(basis.shape[1], dtype=np.float64))
            continue
        gram = design.T @ design
        rhs = design.T @ target
        coefficients.append(
            np.linalg.solve(gram + ridge_alpha * np.eye(gram.shape[0]), rhs)
        )
    return np.asarray(coefficients, dtype=np.float64)


def decode_correction(
    coefficients: np.ndarray,
    contexts: np.ndarray,
    horizon: int,
    max_correction: float = 0.2,
) -> np.ndarray:
    coefficients = np.asarray(coefficients, dtype=np.float64)
    contexts = np.asarray(contexts, dtype=np.int64)
    correction = np.zeros((len(coefficients), horizon), dtype=np.float64)
    for row, context_value in enumerate(contexts):
        correction[row] = _future_basis(
            int(context_value), horizon
        ) @ coefficients[row]
    return np.clip(correction, -max_correction, max_correction).astype(np.float32)


@dataclass
class MultiScaleResidualTransport:
    """Map causal prefix states to a bounded low-rank future correction."""

    ridge_alpha: float = 10.0
    teacher_alpha: float = 1e-3
    max_correction: float = 0.2

    def __post_init__(self) -> None:
        if self.ridge_alpha <= 0 or self.teacher_alpha <= 0:
            raise ValueError("ridge penalties must be positive")
        if self.max_correction <= 0:
            raise ValueError("max_correction must be positive")
        self.scaler = StandardScaler()
        self.regressor = Ridge(alpha=self.ridge_alpha)

    def fit(
        self,
        prediction: np.ndarray,
        observed_trajectory: np.ndarray,
        context_cycles: np.ndarray,
        masks: np.ndarray,
    ) -> "MultiScaleResidualTransport":
        prediction = np.asarray(prediction, dtype=np.float64)
        observed = np.asarray(observed_trajectory, dtype=np.float64)
        contexts = np.asarray(context_cycles, dtype=np.int64)
        features = residual_state_features(prediction, observed, contexts)
        target_coefficients = oracle_residual_coefficients(
            observed - prediction, masks, contexts, self.teacher_alpha
        )
        self.regressor.fit(self.scaler.fit_transform(features), target_coefficients)
        return self

    def predict_correction(
        self,
        prediction: np.ndarray,
        observed_trajectory: np.ndarray,
        context_cycles: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        prediction = np.asarray(prediction, dtype=np.float64)
        observed = np.asarray(observed_trajectory, dtype=np.float64)
        contexts = np.asarray(context_cycles, dtype=np.int64)
        features = residual_state_features(prediction, observed, contexts)
        coefficients = self.regressor.predict(self.scaler.transform(features))
        correction = decode_correction(
            coefficients, contexts, prediction.shape[1], self.max_correction
        )
        return correction, coefficients.astype(np.float32)

    def adapt(
        self,
        prediction: np.ndarray,
        observed_trajectory: np.ndarray,
        context_cycles: np.ndarray,
        strength: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not 0.0 <= strength <= 1.0:
            raise ValueError("strength must be in [0, 1]")
        correction, coefficients = self.predict_correction(
            prediction, observed_trajectory, context_cycles
        )
        adapted = np.asarray(prediction, dtype=np.float32) + strength * correction
        return adapted, coefficients

"""Generic smooth controls and deployment-valid SOH-only controls."""

from __future__ import annotations

from typing import Any

import numpy as np

from .geometry_metrics import K, trajectory_metrics


def _fit_polynomial(x: np.ndarray, y: np.ndarray, degree: int, ridge: float = 1e-6, scale: float = float(K)) -> np.ndarray:
    scale = max(float(scale), 1.0)
    z = x / scale
    design = np.vstack([z ** power for power in range(degree + 1)]).T
    penalty = ridge * np.eye(degree + 1)
    penalty[0, 0] = 0.0
    return np.linalg.solve(design.T @ design + penalty, design.T @ y)


def _predict_polynomial(coef: np.ndarray, x: np.ndarray, scale: float = float(K)) -> np.ndarray:
    scale = max(float(scale), 1.0)
    z = x / scale
    return sum(coef[power] * z ** power for power in range(len(coef)))


def polynomial_oracle_controls(residual: np.ndarray, target: np.ndarray, mask: np.ndarray, anchor: np.ndarray) -> dict[str, Any]:
    rows: dict[str, dict[str, list[float]]] = {
        name: {"mape": [], "mae": [], "rmse": [], "residual_mae": [], "residual_rmse": []}
        for name in ("C0", "C1", "C2", "C3")
    }
    for row in range(len(residual)):
        valid = np.flatnonzero(mask[row])
        x = valid.astype(np.float64) - (K - 1)
        target_residual = residual[row, valid]
        predictions = {"C0": np.zeros_like(target_residual)}
        for degree in (1, 2, 3):
            predictions[f"C{degree}"] = _predict_polynomial(_fit_polynomial(x, target_residual, degree, scale=float(K)), x, scale=float(K))
        target_soh = target[row, valid]
        for name, pred_residual in predictions.items():
            metrics = trajectory_metrics(
                target_soh[None, :],
                (anchor[row] + pred_residual)[None, :],
                np.ones((1, len(valid)), dtype=bool),
            )
            for metric_name in ("mape", "mae", "rmse", "residual_mae", "residual_rmse"):
                rows[name][metric_name].append(metrics[metric_name])
    return {
        "scope": "VALIDATION_TARGET_SPACE_ORACLE_CONTROL",
        "coefficients_fit_on_validation_future_labels": True,
        "controls": {
            name: {
                "mape_percent_battery_equal": float(np.mean(values["mape"])) if values["mape"] else float("nan"),
                "mae_battery_equal": float(np.mean(values["mae"])) if values["mae"] else float("nan"),
                "rmse_battery_equal": float(np.mean(values["rmse"])) if values["rmse"] else float("nan"),
                "residual_mae_battery_equal": float(np.mean(values["residual_mae"])) if values["residual_mae"] else float("nan"),
                "residual_rmse_battery_equal": float(np.mean(values["residual_rmse"])) if values["residual_rmse"] else float("nan"),
            }
            for name, values in rows.items()
        },
    }


def deployment_soh_controls(soh_input: np.ndarray, target: np.ndarray, mask: np.ndarray, anchor: np.ndarray) -> dict[str, Any]:
    predictions: dict[str, list[np.ndarray]] = {"S0_PERSISTENCE": [], "S1_RECENT_LINEAR": [], "S2_RECENT_QUADRATIC": []}
    explosion: dict[str, list[dict[str, float]]] = {key: [] for key in predictions}
    for row in range(len(soh_input)):
        valid = np.flatnonzero(mask[row])
        future_offset = valid.astype(np.float64) - (K - 1)
        predictions["S0_PERSISTENCE"].append(np.full(len(valid), anchor[row], dtype=np.float64))
        for name, width, degree in (("S1_RECENT_LINEAR", 20, 1), ("S2_RECENT_QUADRATIC", 50, 2)):
            observed_x = np.arange(K - width, K, dtype=np.float64)
            observed_y = soh_input[row, K - width:K]
            coef = _fit_polynomial(observed_x, observed_y, degree, scale=float(K))
            predictions[name].append(_predict_polynomial(coef, valid.astype(np.float64), scale=float(K)))
        for name, values in predictions.items():
            current = values[-1]
            explosion[name].append({"max_abs_prediction": float(np.max(np.abs(current))), "min_prediction": float(np.min(current)), "max_prediction": float(np.max(current))})
    metrics: dict[str, Any] = {"scope": "DEPLOYMENT_VALID_PREFIX_ONLY_NO_FUTURE_LABELS_NO_EOL_NO_CLIPPING", "controls": {}, "explosion_diagnostics": explosion}
    for name, values in predictions.items():
        max_len = max(len(value) for value in values)
        pred_matrix = np.zeros((len(values), max_len), dtype=np.float64)
        target_matrix = np.zeros_like(pred_matrix)
        mask_matrix = np.zeros_like(pred_matrix, dtype=bool)
        for i, value in enumerate(values):
            length = len(value)
            pred_matrix[i, :length] = value
            valid = np.flatnonzero(mask[i])
            target_matrix[i, :length] = target[i, valid]
            mask_matrix[i, :length] = True
        metric = trajectory_metrics(target_matrix, pred_matrix, mask_matrix)
        metrics["controls"][name] = metric
    return metrics


def coefficient_structure(train_coefficients: np.ndarray, validation_coefficients: np.ndarray) -> dict[str, Any]:
    def summarize(values: np.ndarray) -> dict[str, Any]:
        covariance = np.cov(values, rowvar=False) if len(values) > 1 else np.zeros((values.shape[1], values.shape[1]))
        eigenvalues = np.linalg.eigvalsh(covariance).clip(min=0.0)
        effective_rank = float((eigenvalues.sum() ** 2) / max((eigenvalues ** 2).sum(), 1e-12))
        correlation = np.corrcoef(values, rowvar=False) if len(values) > 1 else np.eye(values.shape[1])
        correlation = np.nan_to_num(correlation, nan=0.0)
        return {
            "mean": values.mean(axis=0),
            "std": values.std(axis=0),
            "pairwise_correlation": correlation,
            "covariance_effective_rank": effective_rank,
            "near_zero_std_count": int((values.std(axis=0) < 1e-4).sum()),
        }
    return {"train": summarize(train_coefficients), "validation_oracle": summarize(validation_coefficients)}

from __future__ import annotations

import numpy as np


QUANTILES = np.asarray([0.1, 0.5, 0.9], dtype=np.float64)


def probabilistic_eol_metrics(y_true: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    error = y_true[:, None] - prediction
    pinball = np.maximum(QUANTILES * error, (QUANTILES - 1.0) * error)
    empirical = np.asarray([(y_true <= prediction[:, i]).mean() for i in range(3)])
    return {
        "n": int(len(y_true)),
        "eol_mae_median": float(np.mean(np.abs(y_true - prediction[:, 1]))),
        "eol_rmse_median": float(np.sqrt(np.mean((y_true - prediction[:, 1]) ** 2))),
        "pinball_loss": float(pinball.mean()),
        "picp_10_90": float(np.mean((y_true >= prediction[:, 0]) & (y_true <= prediction[:, 2]))),
        "mpiw_10_90": float(np.mean(prediction[:, 2] - prediction[:, 0])),
        "crps_approx": float(2.0 * pinball.mean()),
        "calibration_error": float(np.mean(np.abs(empirical - QUANTILES))),
        "quantile_crossing_rate": float(np.mean(np.any(np.diff(prediction, axis=1) < 0, axis=1))),
    }

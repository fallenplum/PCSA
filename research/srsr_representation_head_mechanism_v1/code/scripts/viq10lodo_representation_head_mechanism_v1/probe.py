"""Fixed FP64 linear anchor probe with train-only feature normalization."""
from __future__ import annotations

import numpy as np


FEATURES = 128
RIDGE_LAMBDA = 1e-3
CONSTANT_COLUMN_THRESHOLD = 1e-8


def feature_matrix(features):
    value = np.asarray(features, dtype=np.float64)
    if value.ndim != 2 or value.shape[1] != FEATURES or not len(value):
        raise ValueError("NONEMPTY_SUMMARY128_MATRIX_REQUIRED")
    return value


def standardized(features, model):
    """Clear inactive columns before any arithmetic, including held-out NaNs."""
    value = feature_matrix(features)
    active = np.asarray(model["active_columns"], dtype=np.bool_)
    mean = np.asarray(model["feature_mean"], dtype=np.float64)
    scale = np.asarray(model["feature_scale"], dtype=np.float64)
    if active.shape != (FEATURES,) or mean.shape != (FEATURES,) or scale.shape != (FEATURES,):
        raise ValueError("RIDGE_PROBE_NORMALIZATION_GEOMETRY_CHANGED")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError("FINITE_POSITIVE_TRAIN_FITTED_SCALER_REQUIRED")
    safe = np.where(active[None], value, 0.0)
    if not np.isfinite(safe).all():
        raise ValueError("NONFINITE_ACTIVE_PROBE_FEATURE")
    result = np.zeros_like(value)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result[:, active] = (safe[:, active] - mean[active]) / scale[active]
    if not np.isfinite(result).all():
        raise ValueError("NONFINITE_STANDARDIZED_PROBE_FEATURE")
    return result


def fit(features, target, mask=None):
    """Minimize mean squared error + 1e-3 ||w||²; intercept is unpenalized.

    Normalization uses only training rows with legal anchor supervision. The
    mask comes from the frozen anchor capacity-state rule supplied by callers.
    """
    value = feature_matrix(features)
    label = np.asarray(target, dtype=np.float64)
    if label.shape != (len(value),):
        raise ValueError("ONE_ANCHOR_LABEL_PER_TRAINING_SUMMARY_REQUIRED")
    support = np.ones(len(value), dtype=np.bool_) if mask is None else np.asarray(mask)
    if support.dtype != np.bool_ or support.shape != label.shape or not support.any():
        raise ValueError("NONEMPTY_BOOLEAN_LEGAL_ANCHOR_SUPPORT_REQUIRED")
    x, y = value[support], label[support]
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("FINITE_LEGAL_TRAINING_PROBE_VALUES_REQUIRED")
    with np.errstate(over="raise", invalid="raise"):
        mean = x.mean(axis=0)
        centered = x - mean
        deviation = np.sqrt(np.mean(centered * centered, axis=0))
    if not np.isfinite(mean).all() or not np.isfinite(deviation).all():
        raise ValueError("FINITE_TRAIN_ONLY_PROBE_STATISTICS_REQUIRED")
    active = deviation > CONSTANT_COLUMN_THRESHOLD
    model = dict(feature_mean=mean, feature_std=deviation,
                 feature_scale=np.where(active, deviation, 1.0), active_columns=active,
                 coefficient=np.zeros(FEATURES, dtype=np.float64),
                 intercept=np.float64(y.mean()), training_rows=np.int64(len(y)),
                 ridge_lambda=np.float64(RIDGE_LAMBDA),
                 constant_column_threshold=np.float64(CONSTANT_COLUMN_THRESHOLD),
                 input_features=np.int64(FEATURES), active_features=np.int64(active.sum()))
    z = standardized(x, model)
    if active.any():
        # Recenter the FP64 standardized matrix to keep the intercept exactly
        # unpenalized even when finite-precision means have a small residual.
        z_active = z[:, active]
        z_mean = z_active.mean(axis=0)
        z_centered = z_active - z_mean
        y_mean = y.mean()
        gram = (z_centered.T @ z_centered) / len(y)
        gram.flat[::len(gram) + 1] += RIDGE_LAMBDA
        rhs = (z_centered.T @ (y - y_mean)) / len(y)
        weight = np.linalg.solve(gram, rhs)
        model["coefficient"][active] = weight
        model["intercept"] = np.float64(y_mean - z_mean @ weight)
    prediction = predict(model, x)
    model["training_MSE"] = np.float64(np.mean((prediction - y) ** 2))
    model["ridge_penalty"] = np.float64(RIDGE_LAMBDA * np.sum(model["coefficient"] ** 2))
    model["objective"] = model["training_MSE"] + model["ridge_penalty"]
    if not all(np.isfinite(model[key]).all() for key in ("coefficient", "intercept", "objective")):
        raise ValueError("NONFINITE_FITTED_RIDGE_PROBE")
    return model


def predict(model, features):
    if float(model["ridge_lambda"]) != RIDGE_LAMBDA:
        raise ValueError("FROZEN_PROBE_REGULARIZATION_CHANGED")
    if float(model["constant_column_threshold"]) != CONSTANT_COLUMN_THRESHOLD:
        raise ValueError("FROZEN_PROBE_CONSTANT_COLUMN_RULE_CHANGED")
    coefficient = np.asarray(model["coefficient"], dtype=np.float64)
    intercept = np.asarray(model["intercept"], dtype=np.float64)
    active = np.asarray(model["active_columns"], dtype=np.bool_)
    if coefficient.shape != (FEATURES,) or intercept.shape != () or not np.isfinite(coefficient).all():
        raise ValueError("FINITE_FIXED_LINEAR_PROBE_REQUIRED")
    if not np.isfinite(intercept) or np.any(coefficient[~active] != 0.0):
        raise ValueError("INACTIVE_PROBE_COLUMNS_MUST_HAVE_ZERO_COEFFICIENTS")
    result = standardized(features, model) @ coefficient + intercept
    if not np.isfinite(result).all():
        raise ValueError("NONFINITE_PROBE_PREDICTION")
    return result

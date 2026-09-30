"""Core leakage-safe target-geometry calculations for B4."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


K = 100
HMAX = 5000
RANKS = (1, 2, 3, 5, 8, 16, 32)
NORMALIZED_LIFE_RANKS = (1, 2, 3, 5, 8, 16)


@dataclass(frozen=True)
class FoldArrays:
    fold: str
    feature_path: Path
    features: np.ndarray
    cycle_mask: np.ndarray
    trajectory: np.ndarray
    trajectory_mask: np.ndarray
    soh_input: np.ndarray
    train_indices: np.ndarray
    val_indices: np.ndarray
    residual: np.ndarray
    future_mask: np.ndarray
    anchor: np.ndarray


def _feature_key(data: np.lib.npyio.NpzFile) -> str:
    return "backbone_cycle_features" if "backbone_cycle_features" in data.files else "moirai_cycle_features"


def load_fold_arrays(fold: str, feature_path: Path) -> FoldArrays:
    data = np.load(feature_path, allow_pickle=False)
    features = data[_feature_key(data)]
    split = data["split"]
    cycle_mask = data["cycle_attn_mask"].astype(bool)
    trajectory = data["soh_trajectory"].astype(np.float64)
    trajectory_mask = data["trajectory_mask"].astype(bool)
    soh_input = data["soh_input"].astype(np.float64)
    if trajectory.shape != (len(split), HMAX) or trajectory_mask.shape != trajectory.shape:
        raise ValueError(f"{fold}: expected trajectory arrays [N,{HMAX}], got {trajectory.shape}")
    if soh_input.shape[1] < K:
        raise ValueError(f"{fold}: SOH prefix has fewer than K={K} observations")
    future_mask = trajectory_mask.copy()
    if bool(future_mask[:, :K].any()):
        raise ValueError(f"{fold}: trajectory mask leaks a target at or before the K prefix")
    if not bool(future_mask[:, K:].any(axis=1).all()):
        raise ValueError(f"{fold}: at least one battery has no valid future target after K")
    anchor = soh_input[:, K - 1].copy()
    residual = trajectory - anchor[:, None]
    residual[~future_mask] = 0.0
    return FoldArrays(
        fold=fold,
        feature_path=feature_path,
        features=features,
        cycle_mask=cycle_mask,
        trajectory=trajectory,
        trajectory_mask=trajectory_mask,
        soh_input=soh_input,
        train_indices=np.flatnonzero(split == "train"),
        val_indices=np.flatnonzero(split == "val"),
        residual=residual,
        future_mask=future_mask,
        anchor=anchor,
    )


def _weighted_mean(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    weight = mask.astype(np.float64)
    denominator = weight.sum(axis=0)
    result = np.divide((values * weight).sum(axis=0), denominator, out=np.zeros(values.shape[1], dtype=np.float64), where=denominator > 0)
    return result


def _smooth_basis_rows(basis: np.ndarray, support: np.ndarray, smooth_lambda: float = 1e-4) -> np.ndarray:
    """Apply the prompt's second-difference penalty deterministically."""

    horizon = basis.shape[1]
    if smooth_lambda <= 0 or horizon < 3:
        return basis
    d2 = sparse.diags((np.ones(horizon - 2), -2.0 * np.ones(horizon - 2), np.ones(horizon - 2)), (0, 1, 2), shape=(horizon - 2, horizon), format="csc")
    system = sparse.eye(horizon, format="csc") + smooth_lambda * (d2.T @ d2)
    solver = splu(system)
    result = np.vstack([solver.solve(row.astype(np.float64)) for row in basis])
    result[:, ~support] = 0.0
    return result


def fit_masked_basis(train_residual: np.ndarray, train_mask: np.ndarray, max_rank: int = 32, seed: int = 2024) -> dict[str, Any]:
    """Fit a deterministic masked low-rank basis using source-train only.

    The EM/SVD iterations optimize the observed masked reconstruction.  The
    final basis is smoothed with the explicit second-difference penalty and
    then re-normalized on the source-train valid support.  No validation or
    test array is passed to this function.
    """

    if train_residual.ndim != 2 or train_mask.shape != train_residual.shape:
        raise ValueError("residual and mask must have the same [N,H] shape")
    if max_rank > min(train_residual.shape):
        raise ValueError("max_rank exceeds the available matrix dimensions")
    if not np.isfinite(train_residual[train_mask]).all():
        raise ValueError("source-train residual contains non-finite valid values")
    mu = _weighted_mean(train_residual, train_mask)
    centered = np.where(train_mask, train_residual - mu[None, :], 0.0)
    support = train_mask.any(axis=0)
    filled = centered.copy()
    previous = None
    for _ in range(20):
        left, singular, vt = np.linalg.svd(filled, full_matrices=False)
        rank = min(max_rank, vt.shape[0])
        reconstruction = ((left[:, :rank] * singular[:rank][None, :]) @ vt[:rank]).copy()
        filled_next = np.where(train_mask, centered, reconstruction)
        if previous is not None and np.max(np.abs(filled_next - previous)) < 1e-9:
            filled = filled_next
            break
        previous = filled
        filled = filled_next
    _, singular, vt = np.linalg.svd(filled, full_matrices=False)
    basis = vt[:max_rank].copy()
    basis = _smooth_basis_rows(basis, support)
    norms = np.sqrt((basis[:, support] ** 2).sum(axis=1))
    norms = np.maximum(norms, 1e-12)
    basis /= norms[:, None]
    return {
        "mean_residual": mu,
        "basis": basis,
        "source_support": support,
        "initial_singular_values": singular[:max_rank],
        "seed": int(seed),
        "algorithm": "deterministic_masked_em_svd_plus_second_difference_smoothing",
        "smooth_lambda": 1e-4,
        "mean_fit_source_only": True,
    }


def fit_coefficients(residual: np.ndarray, mask: np.ndarray, mean_residual: np.ndarray, basis: np.ndarray, ridge: float = 1e-4) -> np.ndarray:
    rank = basis.shape[0]
    coefficients = np.zeros((residual.shape[0], rank), dtype=np.float64)
    eye = np.eye(rank, dtype=np.float64)
    for row in range(residual.shape[0]):
        valid = mask[row]
        if not valid.any():
            continue
        design = basis[:, valid].T
        target = residual[row, valid] - mean_residual[valid]
        gram = design.T @ design + ridge * eye
        coefficients[row] = np.linalg.solve(gram, design.T @ target)
    return coefficients


def fit_oracle_coefficients(residual: np.ndarray, mask: np.ndarray, mean_residual: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return fit_coefficients(residual, mask, mean_residual, basis, ridge=1e-6)


def reconstruct(mean_residual: np.ndarray, basis: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    return mean_residual[None, :] + coefficients @ basis


def _evr(residual: np.ndarray, mask: np.ndarray, prediction: np.ndarray, mean_residual: np.ndarray) -> dict[str, float]:
    valid = mask.astype(bool)
    error = np.where(valid, residual - prediction, 0.0)
    baseline_error = np.where(valid, residual - mean_residual[None, :], 0.0)
    sse = float((error * error).sum())
    baseline_sse = float((baseline_error * baseline_error).sum())
    weighted = 1.0 - sse / max(baseline_sse, 1e-12)
    battery_values: list[float] = []
    for row in range(residual.shape[0]):
        row_mask = valid[row]
        if not row_mask.any():
            continue
        row_sse = float(((residual[row, row_mask] - prediction[row, row_mask]) ** 2).sum())
        row_baseline = float(((residual[row, row_mask] - mean_residual[row_mask]) ** 2).sum())
        battery_values.append(1.0 - row_sse / max(row_baseline, 1e-12))
    return {
        "weighted_evr": float(weighted),
        "per_battery_equal_evr": float(np.mean(battery_values)) if battery_values else float("nan"),
        "sse": sse,
        "baseline_sse": baseline_sse,
    }


def trajectory_metrics(target_trajectory: np.ndarray, prediction: np.ndarray, mask: np.ndarray, scale: float = 0.2, offset: float = 0.8) -> dict[str, float]:
    """Return B0-compatible actual-SOH MAPE/MAE/RMSE and residual metrics."""

    values: list[dict[str, float]] = []
    for target, pred, valid in zip(target_trajectory, prediction, mask):
        if not valid.any():
            continue
        diff = (pred[valid] - target[valid]) * scale
        target_real = target[valid] * scale + offset
        values.append(
            {
                "mape": float(100.0 * np.mean(np.abs(diff) / np.maximum(target_real, 0.01))),
                "mae": float(np.mean(np.abs(diff))),
                "rmse": float(np.sqrt(np.mean(diff * diff))),
                "residual_mae": float(np.mean(np.abs((pred[valid] - target[valid])))),
                "residual_rmse": float(np.sqrt(np.mean((pred[valid] - target[valid]) ** 2))),
                "count": float(valid.sum()),
            }
        )
    if not values:
        return {"mape": float("nan"), "mae": float("nan"), "rmse": float("nan"), "residual_mae": float("nan"), "residual_rmse": float("nan"), "battery_equal_mape": float("nan"), "battery_equal_mae": float("nan"), "battery_equal_rmse": float("nan")}
    counts = np.asarray([item["count"] for item in values], dtype=np.float64)
    result = {}
    for key in ("mape", "mae", "rmse", "residual_mae", "residual_rmse"):
        result[key] = float(np.average([item[key] for item in values], weights=counts if key != "mape" else counts))
    result.update(
        {
            "battery_equal_mape": float(np.mean([item["mape"] for item in values])),
            "battery_equal_mae": float(np.mean([item["mae"] for item in values])),
            "battery_equal_rmse": float(np.mean([item["rmse"] for item in values])),
        }
    )
    return result


def evaluate_rank_grid(fold_data: FoldArrays, fit: dict[str, Any]) -> dict[str, Any]:
    train_residual = fold_data.residual[fold_data.train_indices]
    train_mask = fold_data.future_mask[fold_data.train_indices]
    val_residual = fold_data.residual[fold_data.val_indices]
    val_mask = fold_data.future_mask[fold_data.val_indices]
    train_target = fold_data.trajectory[fold_data.train_indices]
    val_target = fold_data.trajectory[fold_data.val_indices]
    train_anchor = fold_data.anchor[fold_data.train_indices]
    val_anchor = fold_data.anchor[fold_data.val_indices]
    mean_residual = fit["mean_residual"]
    basis = fit["basis"]
    output: dict[str, Any] = {"ranks": {}, "train_coefficients": {}, "validation_oracle_coefficients": {}}
    for rank in RANKS:
        phi = basis[:rank]
        train_coeff = fit_coefficients(train_residual, train_mask, mean_residual, phi, ridge=1e-4)
        val_coeff = fit_oracle_coefficients(val_residual, val_mask, mean_residual, phi)
        train_reconstructed = reconstruct(mean_residual, phi, train_coeff)
        val_reconstructed = reconstruct(mean_residual, phi, val_coeff)
        train_evr = _evr(train_residual, train_mask, train_reconstructed, mean_residual)
        val_evr = _evr(val_residual, val_mask, val_reconstructed, mean_residual)
        train_prediction = train_anchor[:, None] + train_reconstructed
        val_prediction = val_anchor[:, None] + val_reconstructed
        train_metrics = trajectory_metrics(train_target, train_prediction, train_mask)
        val_metrics = trajectory_metrics(val_target, val_prediction, val_mask)
        output["ranks"][str(rank)] = {
            "train_evr": train_evr,
            "validation_evr": val_evr,
            "train_oracle_mape_percent": train_metrics["battery_equal_mape"],
            "validation_oracle_mape_percent": val_metrics["battery_equal_mape"],
            "validation_oracle_mape_weighted_percent": val_metrics["mape"],
            "validation_oracle_mae": val_metrics["battery_equal_mae"],
            "validation_oracle_rmse": val_metrics["battery_equal_rmse"],
            "validation_oracle_residual_mae": val_metrics["residual_mae"],
            "validation_oracle_residual_rmse": val_metrics["residual_rmse"],
            "oracle_labels_used": True,
            "oracle_label_scope": "ORACLE_TARGET_SPACE_ONLY_VALIDATION_FUTURE_LABELS_USED_FOR_COEFFICIENT_FIT_NOT_A_DEPLOYMENT_MODEL",
        }
        if rank == 8:
            output["train_coefficients"] = train_coeff
            output["validation_oracle_coefficients"] = val_coeff
            output["rank8_train_reconstructed"] = train_reconstructed
            output["rank8_validation_reconstructed"] = val_reconstructed
    return output

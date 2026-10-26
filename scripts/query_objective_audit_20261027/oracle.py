"""Pure, offline native-unit diagnostics for a fixed linear node decoder.

No model, dataset reader, optimizer, fitting of deployable parameters, or grid
selection lives here.  Both oracles use future labels and are NOT deployable
predictors.  Callers must supply the actual decoder positions, actual label
coordinates, frozen score mask, and (for the sampled oracle) actual sample
indices.  This module never guesses a 128-point grid or rounds coordinates.

The least-squares oracle is an RMSE representation bound in the supplied
linear-decoder space, not an MAE/MAPE bound and not an information bound.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np


@dataclass(frozen=True)
class OracleResult:
    """Private diagnostic arrays and label-free summaries of their support.

    ``requested_score_mask`` is an unchanged copy of the caller's mask.
    ``evaluation_mask`` is exactly that mask for LS, and its explicitly
    reported covered subset for sampled-node interpolation.  Unsupported
    sampled predictions are NaN rather than invented observations.
    """

    method: str
    prediction_native: np.ndarray
    evaluation_mask: np.ndarray
    requested_score_mask: np.ndarray
    node_values_native: np.ndarray
    per_sample: tuple[dict[str, Any], ...]
    metadata: dict[str, Any]


def _real_array(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "fiu":
        raise TypeError(f"{name} must be a real numeric array")
    return array.astype(np.float64, copy=False)


def _coordinates(value: Any, name: str, *, minimum_length: int) -> np.ndarray:
    array = _real_array(value, name)
    if array.ndim != 1 or array.size < minimum_length:
        raise ValueError(f"{name} must be a nonempty one-dimensional coordinate array")
    if not np.isfinite(array).all() or (array.size > 1 and not (np.diff(array) > 0).all()):
        raise ValueError(f"{name} must be finite and strictly increasing")
    return array


def _brackets(positions: np.ndarray, evaluation_positions: np.ndarray):
    # Same bracketing convention as the legacy searchsorted/clamped decoder.
    right = np.searchsorted(positions, evaluation_positions, side="left")
    right = np.clip(right, 1, positions.size - 1)
    left = right - 1
    return left, right


def interpolation_matrix(positions: Any, evaluation_positions: Any) -> np.ndarray:
    """Return float64 A[T,Q] for the supplied fixed piecewise-linear decoder.

    Exact knot coordinates are preserved.  Outside the knot range, the first
    or last segment is linearly extrapolated, matching the legacy decoder.
    No clipping, resampling, inferred lifetime, or coordinate rounding occurs.
    The strict sampled oracle separately marks out-of-grid queries unsupported.
    """
    nodes = _coordinates(positions, "positions", minimum_length=2)
    query = _coordinates(evaluation_positions, "evaluation_positions", minimum_length=1)
    left, right = _brackets(nodes, query)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        weight = (query - nodes[left]) / (nodes[right] - nodes[left])
        matrix = np.zeros((query.size, nodes.size), dtype=np.float64)
        matrix[np.arange(query.size), left] = 1.0 - weight
        matrix[np.arange(query.size), right] = weight
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite interpolation matrix")
    return matrix


def _target_and_masks(target_native: Any, label_valid: Any, score_mask: Any):
    target = _real_array(target_native, "target_native")
    valid = np.asarray(label_valid)
    score = np.asarray(score_mask)
    if target.ndim != 2 or min(target.shape) < 1:
        raise ValueError("target_native must have nonempty shape [B,T]")
    if valid.dtype != np.bool_ or score.dtype != np.bool_:
        raise TypeError("label_valid and score_mask must be boolean")
    if valid.shape != target.shape or score.shape != target.shape:
        raise ValueError("Masks must have exactly the target shape")
    if (score & ~valid).any():
        raise ValueError("Original score mask includes an invalid label")
    if not np.isfinite(target[valid]).all():
        raise ValueError("Nonfinite label at a label_valid position")
    return target, valid.copy(), score.copy()


def error_decomposition(prediction_native: Any, target_native: Any,
                        score_mask: Any) -> tuple[dict[str, Any], ...]:
    """Per-sample native errors on an unchanged boolean score mask.

    MSE = bias**2 + centered_MSE, up to reported float64 rounding.  MAE is
    reported for description only; it does not obey that additive identity.
    Empty support returns None metrics.  NaN outside support is permitted;
    nonfinite valid predictions/targets/errors are rejected, never masked later.
    No across-battery, across-domain, or across-seed aggregation is performed.
    """
    prediction = _real_array(prediction_native, "prediction_native")
    target = _real_array(target_native, "target_native")
    mask = np.asarray(score_mask)
    if prediction.ndim != 2 or min(prediction.shape) < 1 or target.shape != prediction.shape:
        raise ValueError("Predictions and targets must have exact nonempty shape [B,T]")
    if mask.dtype != np.bool_:
        raise TypeError("score_mask must be boolean")
    if mask.shape != prediction.shape:
        raise ValueError("score_mask must have exactly the prediction shape")
    if not np.isfinite(prediction[mask]).all() or not np.isfinite(target[mask]).all():
        raise ValueError("Nonfinite scored prediction or label")
    output = []
    keys = ("mae", "mse", "rmse", "bias", "level_mse", "centered_mse",
            "centered_rmse", "mse_identity_error")
    for row in range(prediction.shape[0]):
        count = int(mask[row].sum())
        if count == 0:
            output.append({"support": 0, **dict.fromkeys(keys, None)})
            continue
        with np.errstate(over="raise", invalid="raise"):
            error = prediction[row, mask[row]] - target[row, mask[row]]
            if not np.isfinite(error).all():
                raise ValueError("Nonfinite native error")
            bias = math.fsum(error.tolist()) / count
            square = np.square(error)
            centered = np.square(error - bias)
            mse = math.fsum(square.tolist()) / count
            level = bias * bias
            centered_mse = math.fsum(centered.tolist()) / count
            mae = math.fsum(np.abs(error).tolist()) / count
        values = (bias, mse, level, centered_mse, mae)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Nonfinite native error reduction")
        output.append({"support": count, "mae": mae, "mse": mse,
                       "rmse": math.sqrt(mse), "bias": bias, "level_mse": level,
                       "centered_mse": centered_mse,
                       "centered_rmse": math.sqrt(centered_mse),
                       "mse_identity_error": mse - (level + centered_mse)})
    return tuple(output)


def _layout(target: np.ndarray, positions: Any, evaluation_positions: Any):
    nodes = _coordinates(positions, "positions", minimum_length=2)
    queries = _coordinates(evaluation_positions, "evaluation_positions", minimum_length=1)
    if queries.size != target.shape[1]:
        raise ValueError("evaluation_positions length must match target T")
    return nodes, queries, interpolation_matrix(nodes, queries)


def sampled_node_oracle(target_native: Any, label_valid: Any, score_mask: Any,
                        positions: Any, evaluation_positions: Any,
                        node_sample_indices: Any) -> OracleResult:
    """Reconstruct from truth at the caller's actual frozen sample indices.

    This is a sampled-label reconstruction diagnostic, NOT the optimal error
    bound.  A scored query is covered only if (1) it is inside the node grid,
    (2) BOTH bracketing sampled labels are valid, and (3) every stored label
    between those sample indices, inclusive, is valid.  This intentionally
    conservative two-endpoint rule also applies at exact knots, where one
    interpolation coefficient is zero.  Tail gaps are not filled or hidden.

    The requested score mask is preserved.  Coverage and excluded counts are
    reported per sample.  Exclusion reason counts may overlap and are NOT a
    partition.  Any comparison to a learned model must use evaluation_mask on
    both sides; these covered-subset metrics cannot replace full-mask results.
    """
    target, valid, requested = _target_and_masks(target_native, label_valid, score_mask)
    nodes, queries, matrix = _layout(target, positions, evaluation_positions)
    sample = np.asarray(node_sample_indices)
    if sample.ndim != 1 or sample.shape != nodes.shape or sample.dtype.kind not in "iu":
        raise TypeError("node_sample_indices must be an integer [Q] array")
    if (sample >= target.shape[1]).any() or (sample < 0).any() or (np.diff(sample.astype(np.int64)) < 0).any():
        raise ValueError("node_sample_indices must be in range and nondecreasing")
    sample = sample.astype(np.int64, copy=False)
    left, right = _brackets(nodes, queries)
    sampled_valid = valid[:, sample]
    both_endpoints = sampled_valid[:, left] & sampled_valid[:, right]
    invalid_prefix = np.concatenate(
        (np.zeros((target.shape[0], 1), dtype=np.int64),
         (~valid).astype(np.int64).cumsum(axis=1)), axis=1)
    gap_free = (invalid_prefix[:, sample[right] + 1] - invalid_prefix[:, sample[left]]) == 0
    inside = (queries >= nodes[0]) & (queries <= nodes[-1])
    covered = requested & both_endpoints & gap_free & inside[None, :]
    node_values = np.where(sampled_valid, target[:, sample], np.nan)
    safe_values = np.where(sampled_valid, target[:, sample], 0.0)
    with np.errstate(over="raise", invalid="raise"):
        prediction = safe_values @ matrix.T
    prediction = np.where(covered, prediction, np.nan)
    decomposition = error_decomposition(prediction, target, covered)
    summaries = []
    for row, metrics in enumerate(decomposition):
        wanted = int(requested[row].sum())
        count = int(covered[row].sum())
        summaries.append({**metrics, "requested_points": wanted, "scored_points": count,
                          "coverage": count / wanted if wanted else None,
                          "valid_sampled_nodes": int(sampled_valid[row].sum()),
                          "missing_bracket_node_points": int((requested[row] & ~both_endpoints[row]).sum()),
                          "gap_crossing_points": int((requested[row] & both_endpoints[row] & ~gap_free[row]).sum()),
                          "outside_node_grid_points": int((requested[row] & ~inside).sum())})
    return OracleResult("sampled_truth_node_reconstruction", prediction, covered, requested,
                        node_values, tuple(summaries),
                        {"uses_future_labels": True, "deployable": False,
                         "is_optimal_representation_bound": False,
                         "strict_support": "both_endpoints_and_closed_interval_valid_inside_node_grid",
                         "error_unit": "native", "arithmetic": "float64"})


def masked_least_squares_oracle(target_native: Any, label_valid: Any, score_mask: Any,
                                positions: Any, evaluation_positions: Any) -> OracleResult:
    """Fit only offline oracle node values on EXACTLY the original score mask.

    NumPy lstsq with explicit eps64*max(n_valid,Q) returns the minimum-norm
    solution if rank deficient (the current float64 rcond=None convention).
    Predictions have the same fixed decoder space, including its extrapolation
    convention.  The per-battery RMSE is its representation lower bound on this
    mask, up to numerical error.  No claim is made about optimal MAE/MAPE,
    forecasting information, unseen points, or the learned model's attainability.
    """
    target, valid, requested = _target_and_masks(target_native, label_valid, score_mask)
    nodes, queries, matrix = _layout(target, positions, evaluation_positions)
    prediction = np.full(target.shape, np.nan, dtype=np.float64)
    node_values = np.full((target.shape[0], nodes.size), np.nan, dtype=np.float64)
    diagnostics = []
    outside = (queries < nodes[0]) | (queries > nodes[-1])
    for row in range(target.shape[0]):
        mask = requested[row]
        count = int(mask.sum())
        if count:
            rcond = float(np.finfo(np.float64).eps * max(count, nodes.size))
            coefficients, _, rank, singular_values = np.linalg.lstsq(matrix[mask], target[row, mask], rcond=rcond)
            with np.errstate(over="raise", invalid="raise"):
                prediction[row] = matrix @ coefficients
            if not np.isfinite(coefficients).all() or not np.isfinite(prediction[row, mask]).all():
                raise ValueError("Nonfinite least-squares solution or scored reconstruction")
            node_values[row] = coefficients
            rank = int(rank)
            singular = singular_values.tolist()
        else:
            rank, singular, rcond = 0, [], None
        diagnostics.append({"requested_points": count, "scored_points": count,
                            "coverage": 1.0 if count else None,
                            "rank": rank, "node_count": int(nodes.size),
                            "rank_deficient": rank < nodes.size,
                            "rank_deficit": int(nodes.size) - rank,
                            "lstsq_rcond": rcond,
                            "singular_values": singular,
                            "out_of_grid_scored_points": int((mask & outside).sum()),
                            "lstsq_called": bool(count)})
    decomposition = error_decomposition(prediction, target, requested)
    summaries = tuple({**metrics, **diagnostic} for metrics, diagnostic in zip(decomposition, diagnostics))
    return OracleResult("masked_least_squares_representation_oracle", prediction,
                        requested.copy(), requested, node_values, summaries,
                        {"uses_future_labels": True, "deployable": False,
                         "is_rmse_representation_lower_bound": True,
                         "is_mae_or_mape_lower_bound": False,
                         "objective": "native_point_MSE_per_sample_on_unchanged_score_mask",
                         "rank_deficient_rule": "minimum_norm_lstsq_rcond_eps64_times_max_valid_rows_or_nodes",
                         "error_unit": "native", "arithmetic": "float64"})

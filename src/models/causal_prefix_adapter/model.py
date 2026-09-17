from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PrefixAdapterConfig:
    """Low-dimensional causal adaptation state for a trajectory hypothesis."""

    strength: float
    bias_tau: float
    slope_strength: float
    window: int
    max_correction: float = 0.5

    def __post_init__(self) -> None:
        if self.strength < 0:
            raise ValueError("strength must be non-negative")
        if self.bias_tau <= 0:
            raise ValueError("bias_tau must be positive")
        if self.window <= 0:
            raise ValueError("window must be positive")
        if self.max_correction <= 0:
            raise ValueError("max_correction must be positive")


@dataclass(frozen=True)
class PrefixCompetenceConfig:
    """Bayesian-style expert trust update from visible-prefix evidence."""

    temperature: float
    evidence_strength: float
    window: int

    def __post_init__(self) -> None:
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if self.evidence_strength < 0:
            raise ValueError("evidence_strength must be non-negative")
        if self.window <= 0:
            raise ValueError("window must be positive")


def fuse_by_prefix_competence(
    expert_predictions: np.ndarray,
    observed_trajectory: np.ndarray,
    context_cycles: np.ndarray,
    prior_weights: np.ndarray,
    config: PrefixCompetenceConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Update expert trust using errors restricted to each visible prefix."""

    experts = np.asarray(expert_predictions, dtype=np.float32)
    observed = np.asarray(observed_trajectory, dtype=np.float32)
    contexts = np.asarray(context_cycles, dtype=np.int64)
    prior = np.asarray(prior_weights, dtype=np.float64)
    if experts.ndim != 3:
        raise ValueError("expert_predictions must be [N, M, T]")
    if observed.shape != (experts.shape[0], experts.shape[2]):
        raise ValueError("observed_trajectory must be [N, T]")
    if prior.shape != (experts.shape[1],):
        raise ValueError("prior_weights must contain one value per expert")
    if np.any(prior < 0) or float(prior.sum()) <= 0:
        raise ValueError("prior_weights must be non-negative with positive sum")

    prior = np.clip(prior / prior.sum(), 1e-4, None)
    prior = prior / prior.sum()
    errors = np.zeros((len(experts), experts.shape[1]), dtype=np.float32)
    for row, context_value in enumerate(contexts):
        context = int(context_value)
        if not 1 <= context <= experts.shape[2]:
            raise ValueError("context is outside the trajectory horizon")
        width = min(config.window, context)
        target = observed[row, context - width : context]
        errors[row] = np.mean(
            np.abs(experts[row, :, context - width : context] - target[None]),
            axis=-1,
        )
    logits = (
        np.log(prior)[None]
        - config.evidence_strength * errors / config.temperature
    )
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    weights /= weights.sum(axis=1, keepdims=True)
    fused = np.sum(weights[:, :, None] * experts, axis=1)
    return fused.astype(np.float32), weights.astype(np.float32), errors


def adapt_from_observed_prefix(
    prediction: np.ndarray,
    observed_trajectory: np.ndarray,
    context_cycles: np.ndarray,
    config: PrefixAdapterConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Adapt only the unobserved suffix from residual state in the visible prefix.

    `observed_trajectory` may contain the complete trajectory in an offline
    benchmark, but this function reads only positions strictly before each
    sample's context boundary. The returned state is [bias, slope].
    """

    prediction = np.asarray(prediction, dtype=np.float32)
    observed_trajectory = np.asarray(observed_trajectory, dtype=np.float32)
    context_cycles = np.asarray(context_cycles, dtype=np.int64)
    if prediction.shape != observed_trajectory.shape:
        raise ValueError("prediction and observed_trajectory must have equal shape")
    if prediction.ndim != 2 or len(context_cycles) != len(prediction):
        raise ValueError("expected [N, T] trajectories and N context values")

    adapted = prediction.copy()
    states = np.zeros((len(prediction), 2), dtype=np.float32)
    horizon = prediction.shape[1]
    for row, context_value in enumerate(context_cycles):
        context = int(context_value)
        if not 1 <= context <= horizon:
            raise ValueError(f"context {context} is outside [1, {horizon}]")
        width = min(config.window, context)
        residual = (
            observed_trajectory[row, context - width : context]
            - prediction[row, context - width : context]
        )
        bias = float(residual.mean())
        slope = (
            float(np.polyfit(np.arange(width), residual, 1)[0])
            if width >= 3
            else 0.0
        )
        states[row] = (bias, slope)
        future = np.arange(horizon - context, dtype=np.float32)
        correction = (
            bias + config.slope_strength * slope * (future + 1.0)
        ) * np.exp(-future / config.bias_tau)
        correction = np.clip(
            correction,
            -config.max_correction,
            config.max_correction,
        )
        adapted[row, context:] += config.strength * correction
    return adapted, states
